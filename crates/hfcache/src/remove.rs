//! Deleting from the cache. Everything here is permanent, so everything here
//! first makes sure of where it is: inside one repository's own folder, which
//! is a real folder directly inside the cache.
//!
//! The one thing removed outside that folder is a payload in
//! `huggingface_hub`'s shared store that only the deleted blobs linked to (see
//! `shared`), and the repository's (empty) lock files under `.locks/`.

use std::fs;
use std::path::Path;

use llmpull_core::{Error, Result};

use crate::layout::Layout;
use crate::scan::{self, Blob, Repo, Snapshot};
use crate::shared;

/// The repository's folder is where a repository of this cache belongs and is not a link elsewhere.
fn check_repo(layout: &Layout, repo: &Repo) -> Result<()> {
    let expected = layout.repo_dir(&repo.id);
    let real_folder = fs::symlink_metadata(&repo.dir).is_ok_and(|meta| meta.file_type().is_dir());
    if repo.dir != expected || repo.dir.parent() != Some(layout.root()) || !real_folder {
        return Err(Error::other(format!("{} is not a repository folder of the cache at {}", repo.dir.display(), layout.root().display())));
    }
    Ok(())
}

fn check_inside(folder: &Path, path: &Path) -> Result<()> {
    if path.parent() != Some(folder) {
        return Err(Error::other(format!("{} is not directly inside {}", path.display(), folder.display())));
    }
    Ok(())
}

/// Delete files from the repository's `blobs/` folder, and what they alone
/// kept alive in the shared store.
pub(crate) fn remove_blobs(layout: &Layout, repo: &Repo, blobs: &[&Blob]) -> Result<()> {
    check_repo(layout, repo)?;
    let folder = repo.dir.join("blobs");
    for blob in blobs {
        check_inside(&folder, &blob.path)?;
    }
    for blob in blobs {
        fs::remove_file(&blob.path)?;
    }
    for payload in blobs.iter().filter_map(|blob| blob.shared.as_deref()) {
        shared::sweep(payload, layout);
    }
    Ok(())
}

/// Delete snapshots, then the blobs no remaining snapshot links to.
pub(crate) fn remove_snapshots(layout: &Layout, repo: &Repo, snapshots: &[&Snapshot]) -> Result<()> {
    check_repo(layout, repo)?;
    let folder = repo.dir.join("snapshots");
    for snapshot in snapshots {
        check_inside(&folder, &snapshot.dir)?;
    }
    let going: Vec<&str> = snapshots.iter().map(|snapshot| snapshot.commit.as_str()).collect();
    let kept = Repo::blobs_of(repo.snapshots.iter().filter(|snapshot| !going.contains(&snapshot.commit.as_str())));
    let released = Repo::blobs_of(snapshots.iter().copied());
    let orphaned: Vec<&Blob> = repo.blobs.iter().filter(|blob| released.contains(blob.name.as_str()) && !kept.contains(blob.name.as_str())).collect();

    for snapshot in snapshots {
        // A snapshot holds links, and removing it removes the links, not what they point at.
        fs::remove_dir_all(&snapshot.dir)?;
        // The file list `hf download` kept for that commit goes with it.
        let _ = fs::remove_file(repo.dir.join("trees").join(format!("{}.json", snapshot.commit)));
    }
    remove_blobs(layout, repo, &orphaned)
}

/// Delete a repository: its folder, its lock files, and the shared-store
/// payloads only it used. Refused while something is downloading into it.
pub(crate) fn remove_repo(layout: &Layout, repo: &Repo) -> Result<()> {
    check_repo(layout, repo)?;
    if scan::is_busy(layout, repo) {
        return Err(Error::other(format!("{} is being downloaded; cancel that first", repo.id)));
    }
    let payloads: Vec<&Path> = repo.blobs.iter().filter_map(|blob| blob.shared.as_deref()).collect();
    fs::remove_dir_all(&repo.dir)?;
    // Empty files that only mean something while the repository exists.
    let _ = fs::remove_dir_all(layout.locks_dir(&repo.id));
    for payload in payloads {
        shared::sweep(payload, layout);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::BlobLock;
    use crate::scan::tests::{COMMIT, FakeRepo, NEWER};
    use crate::scan::{read_repo, scan};

    const REPO: &str = "mlx-community/Tiny-4bit";

    fn read(layout: &Layout) -> Repo {
        read_repo(layout, &Layout::folder_name(REPO)).unwrap()
    }

    #[test]
    fn removes_a_repository_and_nothing_else() {
        let dir = tempfile::tempdir().unwrap();
        let layout = Layout::new(dir.path());
        FakeRepo::new(&layout, REPO).mlx_model(COMMIT);
        let other = FakeRepo::new(&layout, "adefossez/HTDemucs-6s");
        other.file(COMMIT, "5c90dfd2.safetensors", b"weights");
        BlobLock::try_acquire(&layout.lock_path(REPO, "feed")).unwrap();
        BlobLock::try_acquire(&layout.lock_path("adefossez/HTDemucs-6s", "feed")).unwrap();

        remove_repo(&layout, &read(&layout)).unwrap();
        assert!(!layout.repo_dir(REPO).exists() && !layout.locks_dir(REPO).exists());
        assert!(layout.snapshot_dir("adefossez/HTDemucs-6s", COMMIT).join("5c90dfd2.safetensors").exists());
        assert!(layout.lock_path("adefossez/HTDemucs-6s", "feed").exists());
    }

    #[test]
    fn frees_shared_payloads_only_it_used() {
        let dir = tempfile::tempdir().unwrap();
        let layout = Layout::new(dir.path());
        let repo = FakeRepo::new(&layout, REPO);
        repo.mlx_model(COMMIT);
        let own = shared::tests::publish(&layout, REPO, "own", &"1a".repeat(32), b"only here");
        let both = shared::tests::publish(&layout, REPO, "both", &"2b".repeat(32), b"in two repositories");
        shared::tests::publish(&layout, "adefossez/HTDemucs-6s", "theirs", &"2b".repeat(32), b"in two repositories");

        remove_repo(&layout, &read(&layout)).unwrap();
        assert!(!own.exists(), "nothing else linked to it");
        assert!(both.exists(), "another repository still does");
        assert_eq!(fs::read(layout.blob_path("adefossez/HTDemucs-6s", "theirs")).unwrap(), b"in two repositories");
    }

    #[test]
    fn refuses_while_a_download_is_running() {
        let dir = tempfile::tempdir().unwrap();
        let layout = Layout::new(dir.path());
        FakeRepo::new(&layout, REPO).mlx_model(COMMIT);
        let held = BlobLock::try_acquire(&layout.lock_path(REPO, "feed")).unwrap();
        let message = remove_repo(&layout, &read(&layout)).unwrap_err().to_string();
        assert!(message.contains("is being downloaded"), "{message}");
        assert!(layout.repo_dir(REPO).exists());
        drop(held);
        remove_repo(&layout, &read(&layout)).unwrap();
    }

    #[test]
    fn refuses_what_is_not_in_the_cache() {
        let dir = tempfile::tempdir().unwrap();
        let layout = Layout::new(dir.path().join("cache"));
        let elsewhere = Layout::new(dir.path().join("elsewhere"));
        FakeRepo::new(&elsewhere, REPO).mlx_model(COMMIT);
        fs::create_dir_all(layout.root()).unwrap();

        // A repository read from another cache.
        let foreign = read(&elsewhere);
        assert!(remove_repo(&layout, &foreign).is_err());
        // A blob that is not in the repository's blobs folder.
        let mut repo = read(&elsewhere);
        repo.blobs[0].path = dir.path().join("elsewhere/CACHEDIR.TAG");
        let blobs: Vec<&Blob> = repo.blobs.iter().collect();
        assert!(remove_blobs(&elsewhere, &repo, &blobs).is_err());
        assert_eq!(read(&elsewhere).blobs.len(), repo.blobs.len(), "nothing is removed when one of them is refused");
        assert_eq!(scan(&elsewhere).unwrap().models.len(), 1);
    }

    #[test]
    fn old_snapshots_take_only_their_own_blobs() {
        let dir = tempfile::tempdir().unwrap();
        let layout = Layout::new(dir.path());
        let fake = FakeRepo::new(&layout, REPO);
        fake.mlx_model(COMMIT);
        let old_only = fake.file(COMMIT, "old-notes.txt", b"superseded");
        // The newer commit shares every blob of the old one except its config and that note.
        let old = read(&layout);
        for entry in &old.snapshot(COMMIT).unwrap().files {
            if entry.path != "config.json" && entry.path != "old-notes.txt" {
                fake.link(NEWER, &entry.path, entry.blob.as_deref().unwrap());
            }
        }
        fake.file(NEWER, "config.json", br#"{"model_type": "llama", "quantization": {"group_size": 64, "bits": 4}}"#);
        fake.main(NEWER);
        fs::create_dir_all(layout.repo_dir(REPO).join("trees")).unwrap();
        fs::write(layout.repo_dir(REPO).join("trees").join(format!("{COMMIT}.json")), b"{}").unwrap();

        let repo = read(&layout);
        let blobs_before = repo.blobs.len();
        remove_snapshots(&layout, &repo, &[repo.snapshot(COMMIT).unwrap()]).unwrap();

        let after = read(&layout);
        assert_eq!(after.snapshots.len(), 1);
        assert_eq!(after.blobs.len(), blobs_before - 2, "the old config and the old note");
        assert!(!layout.blob_path(REPO, &old_only).exists());
        assert!(!layout.repo_dir(REPO).join("trees").join(format!("{COMMIT}.json")).exists());
        assert_eq!(scan(&layout).unwrap().models[0].installed.health, llmpull_core::Health::Ok);
    }
}
