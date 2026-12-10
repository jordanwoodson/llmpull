//! `huggingface_hub`'s cache-wide blob store (2.x, `utils/_shared_blobs.py`).
//!
//! Files that `hf download` fetches over Xet are not kept in the repository's
//! own `blobs/` folder: the bytes go to `<cache>/blobs/<2 hex>/<xet hash>`, and
//! `models--…/blobs/<sha256>` is a symlink to them, so that two repositories
//! with the same file share one copy. Next to each payload is
//! `<xet hash>.refs`, a list of the repository blobs that link to it, and
//! `<xet hash>.lock`.
//!
//! llmpull downloads over plain HTTPS and so never adds to the store, exactly
//! as `huggingface_hub` does not when it falls back to HTTP. But it must read
//! through it (a model's size, its health) and, when it deletes a repository
//! whose blobs live there, collect the payloads nothing links to any more —
//! or deleting a model would free nothing. That is done the way
//! `sweep_shared_blob` does it: the manifest is only a hint, every entry in it
//! is checked against the disk, and anything missing or unreadable means the
//! payload is left where it is.

use std::fs::{self, OpenOptions};
use std::io;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::layout::{self, Layout};

const STORE_DIR: &str = "blobs";
const MARKER: &str = ".huggingface-shared-blobs";
/// The only layout this code knows; a store marked otherwise is left alone.
const MARKER_CONTENT: &str = "1\n";
/// Folders of the cache that hold repositories, as `huggingface_hub` names them.
const REPO_PREFIXES: [&str; 4] = ["models--", "datasets--", "spaces--", "kernels--"];

fn store_dir(layout: &Layout) -> PathBuf {
    layout.root().join(STORE_DIR)
}

fn is_regular_file(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|meta| meta.file_type().is_file())
}

/// Whether the cache has a store this code understands.
fn is_store(layout: &Layout) -> bool {
    let dir = store_dir(layout);
    fs::symlink_metadata(&dir).is_ok_and(|meta| meta.file_type().is_dir())
        && is_regular_file(&dir.join(MARKER))
        && fs::read_to_string(dir.join(MARKER)).is_ok_and(|text| text == MARKER_CONTENT)
}

fn is_xet_hash(name: &str) -> bool {
    layout::is_sha256(name)
}

/// The store payload a repository blob links to; `None` when the blob is an
/// ordinary file, or a link to anywhere else.
pub(crate) fn target(blob: &Path, layout: &Layout) -> Option<PathBuf> {
    link_into_store(blob, layout).ok().flatten().filter(|payload| is_regular_file(payload))
}

/// As `target`, without asking whether the payload exists, and telling a
/// blob that is not a link (`Ok(None)`) from one that could not be read.
fn link_into_store(blob: &Path, layout: &Layout) -> io::Result<Option<PathBuf>> {
    match fs::symlink_metadata(blob) {
        Ok(meta) if meta.file_type().is_symlink() => {}
        Ok(_) => return Ok(None),
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error),
    }
    let destination = layout::link_destination(blob)?;
    let Ok(inside) = destination.strip_prefix(store_dir(layout)) else { return Ok(None) };
    let parts: Vec<&str> = inside.iter().filter_map(|part| part.to_str()).collect();
    match parts.as_slice() {
        [prefix, name] if is_xet_hash(name) && name.starts_with(prefix) && prefix.len() == 2 => Ok(Some(destination)),
        _ => Ok(None),
    }
}

/// The repository blobs a payload's manifest lists that really do link to it.
/// `None` when the manifest is missing or anything about it cannot be read:
/// the caller must then keep the payload.
fn live_references(payload: &Path, layout: &Layout) -> Option<Vec<PathBuf>> {
    let manifest = layout::sibling(payload, ".refs");
    if !is_regular_file(&manifest) {
        return None;
    }
    let mut references = Vec::new();
    for line in fs::read_to_string(manifest).ok()?.lines() {
        // Each line is '<repository folder>/blobs/<name>', relative to the cache.
        let parts: Vec<&str> = line.split('/').collect();
        let [folder, "blobs", name] = parts.as_slice() else { continue };
        if !REPO_PREFIXES.iter().any(|prefix| folder.len() > prefix.len() && folder.starts_with(prefix))
            || !layout::is_safe_repo_path(line)
            || name.is_empty()
        {
            continue;
        }
        let candidate = layout.root().join(line);
        match link_into_store(&candidate, layout) {
            Ok(Some(destination)) if destination == payload => references.push(candidate),
            Ok(_) => {}
            Err(_) => return None,
        }
    }
    references.sort();
    references.dedup();
    Some(references)
}

/// Whether any repository in the cache has a blob linking to the payload,
/// listed in its manifest or not. `huggingface_hub` trusts the manifest; this
/// looks for itself as well, so a manifest that lost a line can never cost
/// another model its weights. `None` when a folder could not be read: the
/// caller must then keep the payload.
fn linked_from_any_repository(payload: &Path, layout: &Layout) -> Option<bool> {
    for entry in fs::read_dir(layout.root()).ok()? {
        let entry = entry.ok()?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        if !REPO_PREFIXES.iter().any(|prefix| name.starts_with(prefix)) {
            continue;
        }
        let blobs = match fs::read_dir(entry.path().join("blobs")) {
            Ok(blobs) => blobs,
            Err(error) if matches!(error.kind(), io::ErrorKind::NotFound | io::ErrorKind::NotADirectory) => continue,
            Err(_) => return None,
        };
        for blob in blobs {
            match link_into_store(&blob.ok()?.path(), layout) {
                Ok(Some(destination)) if destination == payload => return Some(true),
                Ok(_) => {}
                Err(_) => return None,
            }
        }
    }
    Some(false)
}

/// Delete a payload if no repository links to it any more, and tidy its
/// manifest otherwise. Returns the bytes freed. Never fails: whatever cannot
/// be established leaves the payload in place.
pub(crate) fn sweep(payload: &Path, layout: &Layout) -> u64 {
    let well_formed = payload.strip_prefix(store_dir(layout)).is_ok_and(|inside| {
        let parts: Vec<&str> = inside.iter().filter_map(|part| part.to_str()).collect();
        matches!(parts.as_slice(), [prefix, name] if is_xet_hash(name) && name.starts_with(prefix) && prefix.len() == 2)
    });
    if !well_formed || !is_store(layout) {
        return 0;
    }
    let Some(_lock) = lock_payload(payload) else { return 0 };
    let Some(references) = live_references(payload, layout) else { return 0 };
    let manifest = layout::sibling(payload, ".refs");
    if !references.is_empty() {
        let _ = rewrite_manifest(&manifest, &references, layout);
        return 0;
    }
    if linked_from_any_repository(payload, layout) != Some(false) {
        return 0;
    }
    let Ok(meta) = fs::symlink_metadata(payload) else { return 0 };
    if !meta.file_type().is_file() || fs::remove_file(payload).is_err() {
        return 0;
    }
    let _ = fs::remove_file(manifest);
    // The lock file stays, as huggingface_hub leaves it: another process may be waiting on it.
    meta.len()
}

/// The lock `huggingface_hub` holds while it links to, publishes or collects
/// a payload. Tried for a few seconds: giving up only leaks the payload.
fn lock_payload(payload: &Path) -> Option<fs::File> {
    let file = OpenOptions::new().create(true).truncate(false).write(true).open(layout::sibling(payload, ".lock")).ok()?;
    for _ in 0..20 {
        match file.try_lock() {
            Ok(()) => return Some(file),
            Err(fs::TryLockError::WouldBlock) => std::thread::sleep(Duration::from_millis(100)),
            Err(fs::TryLockError::Error(_)) => return None,
        }
    }
    None
}

fn rewrite_manifest(manifest: &Path, references: &[PathBuf], layout: &Layout) -> io::Result<()> {
    let mut content = String::new();
    for reference in references {
        if let Some(relative) = reference.strip_prefix(layout.root()).ok().and_then(Path::to_str) {
            content.push_str(relative);
            content.push('\n');
        }
    }
    layout::write_atomic(manifest, content.as_bytes())?;
    // Other users of a shared cache append to it.
    fs::set_permissions(manifest, fs::Permissions::from_mode(0o666))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Put `bytes` in the store under `hash` and link `repo`'s blob `name` to
    /// it, the way `publish_blob_to_shared_store` leaves things.
    pub(crate) fn publish(layout: &Layout, repo: &str, name: &str, hash: &str, bytes: &[u8]) -> PathBuf {
        let dir = store_dir(layout);
        fs::create_dir_all(dir.join(&hash[..2])).unwrap();
        fs::write(dir.join(MARKER), MARKER_CONTENT).unwrap();
        let payload = dir.join(&hash[..2]).join(hash);
        fs::write(&payload, bytes).unwrap();
        let blob = layout.blob_path(repo, name);
        fs::create_dir_all(blob.parent().unwrap()).unwrap();
        std::os::unix::fs::symlink(format!("../../blobs/{}/{hash}", &hash[..2]), &blob).unwrap();
        let mut manifest = fs::read_to_string(layout::sibling(&payload, ".refs")).unwrap_or_default();
        manifest.push_str(&format!("{}/blobs/{name}\n", Layout::folder_name(repo)));
        fs::write(layout::sibling(&payload, ".refs"), manifest).unwrap();
        payload
    }

    fn hash(digit: char) -> String {
        std::iter::repeat_n(digit, 64).collect()
    }

    #[test]
    fn finds_the_payload_behind_a_blob() {
        let dir = tempfile::tempdir().unwrap();
        let layout = Layout::new(dir.path());
        let payload = publish(&layout, "a/b", "weights", &hash('3'), b"12345");
        assert_eq!(target(&layout.blob_path("a/b", "weights"), &layout), Some(payload));

        let plain = layout.blob_path("a/b", "plain");
        fs::write(&plain, b"x").unwrap();
        assert_eq!(target(&plain, &layout), None);
        let elsewhere = layout.blob_path("a/b", "elsewhere");
        std::os::unix::fs::symlink("../../outside", &elsewhere).unwrap();
        assert_eq!(target(&elsewhere, &layout), None);
    }

    #[test]
    fn a_payload_goes_only_when_nothing_links_to_it() {
        let dir = tempfile::tempdir().unwrap();
        let layout = Layout::new(dir.path());
        let payload = publish(&layout, "a/b", "weights", &hash('3'), b"12345");
        publish(&layout, "c/d", "same", &hash('3'), b"12345");

        fs::remove_dir_all(layout.repo_dir("a/b")).unwrap();
        assert_eq!(sweep(&payload, &layout), 0, "c/d still links to it");
        assert!(payload.exists());
        assert_eq!(fs::read_to_string(layout::sibling(&payload, ".refs")).unwrap(), "models--c--d/blobs/same\n");

        fs::remove_dir_all(layout.repo_dir("c/d")).unwrap();
        assert_eq!(sweep(&payload, &layout), 5);
        assert!(!payload.exists() && !layout::sibling(&payload, ".refs").exists());
    }

    #[test]
    fn doubt_keeps_the_payload() {
        let dir = tempfile::tempdir().unwrap();
        let layout = Layout::new(dir.path());
        let payload = publish(&layout, "a/b", "weights", &hash('3'), b"12345");
        fs::remove_dir_all(layout.repo_dir("a/b")).unwrap();

        // No manifest: nobody can say who links to it.
        let manifest = layout::sibling(&payload, ".refs");
        let saved = fs::read(&manifest).unwrap();
        fs::remove_file(&manifest).unwrap();
        assert_eq!(sweep(&payload, &layout), 0);
        fs::write(&manifest, saved).unwrap();

        // A manifest that lost its line for a repository that still links to the payload.
        publish(&layout, "c/d", "same", &hash('3'), b"12345");
        fs::write(&manifest, "").unwrap();
        assert_eq!(sweep(&payload, &layout), 0, "c/d links to it, whatever the manifest says");
        assert!(payload.exists());
        fs::remove_dir_all(layout.repo_dir("c/d")).unwrap();

        // A store with a marker this code doesn't know.
        fs::write(store_dir(&layout).join(MARKER), "2\n").unwrap();
        assert_eq!(sweep(&payload, &layout), 0);
        fs::write(store_dir(&layout).join(MARKER), MARKER_CONTENT).unwrap();

        // A path that is not a payload of this store.
        assert_eq!(sweep(&dir.path().join("models--c--d/blobs/x"), &layout), 0);
        assert!(payload.exists());

        // Held by someone else: left for them.
        let other = OpenOptions::new().write(true).create(true).truncate(false).open(layout::sibling(&payload, ".lock")).unwrap();
        other.lock().unwrap();
        // (The wait is a few seconds; a held lock is the rare case.)
        assert_eq!(sweep(&payload, &layout), 0);
        drop(other);
        assert_eq!(sweep(&payload, &layout), 5);
    }
}
