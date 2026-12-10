//! The health check: what is wrong or left over in the MLX repositories of
//! the cache, and the fix for each. Repositories that are not MLX models are
//! never examined, with one exception: a folder holding nothing but a download
//! llmpull itself started and did not finish, which its own record identifies.
//!
//! A repository something is downloading into right now is skipped whole:
//! half-arrived files are not leftovers.

use std::path::PathBuf;

use llmpull_core::store::Cache;
use llmpull_core::{Error, Finding, Health, Installed, Result, Runtime, Severity, fmt};

use crate::download::Record;
use crate::layout::Layout;
use crate::remove;
use crate::scan::{self, Blob, Repo, Snapshot};

/// The problems this check knows, and the word for each in a finding's id.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Problem {
    /// The model's current snapshot is not all there.
    Incomplete,
    /// A download llmpull started was stopped before it finished.
    Interrupted,
    /// Partial files nothing is writing.
    Partials,
    /// Finished blobs no snapshot links to.
    Orphans,
    /// Snapshots that `main` has moved on from.
    OldSnapshots,
}

impl Problem {
    const ALL: [Problem; 5] = [Problem::Incomplete, Problem::Interrupted, Problem::Partials, Problem::Orphans, Problem::OldSnapshots];

    fn word(self) -> &'static str {
        match self {
            Problem::Incomplete => "incomplete",
            Problem::Interrupted => "interrupted",
            Problem::Partials => "partials",
            Problem::Orphans => "orphans",
            Problem::OldSnapshots => "old-snapshots",
        }
    }

    /// 'hf:partials:org/name': the same for the same problem from one check to the next.
    fn id(self, repo: &str) -> String {
        format!("{}:{}:{repo}", Runtime::HfCache.id(), self.word())
    }

    fn of_id(id: &str) -> Option<(Problem, &str)> {
        let (word, repo) = id.strip_prefix(Runtime::HfCache.id())?.strip_prefix(':')?.split_once(':')?;
        Some((Problem::ALL.into_iter().find(|problem| problem.word() == word)?, repo))
    }
}

/// What was found in one repository.
#[derive(Default)]
struct Report<'a> {
    /// What the current snapshot lacks, in the words of the model's health.
    incomplete: Option<&'a str>,
    /// The record of an unfinished llmpull download, with what it left.
    interrupted: Option<(Record, Vec<&'a Blob>)>,
    partials: Vec<&'a Blob>,
    orphans: Vec<&'a Blob>,
    old_snapshots: Vec<&'a Snapshot>,
    /// Bytes only the old snapshots hold on to.
    old_bytes: u64,
}

/// Examine a repository. `installed` is its description when it is an MLX
/// model; without one, only an interrupted download is looked for.
fn examine<'a>(layout: &Layout, repo: &'a Repo, installed: Option<&'a Installed>, record: Option<Record>) -> Report<'a> {
    let mut report = Report::default();
    if scan::is_busy(layout, repo) {
        return report;
    }
    let linked = Repo::blobs_of(&repo.snapshots);
    let leftovers = |partial: bool| {
        repo.blobs
            .iter()
            .filter(move |blob| blob.partial == partial)
            .filter(|blob| partial || !linked.contains(blob.name.as_str()))
            .collect::<Vec<_>>()
    };

    // A record whose snapshot has its config is of a download that did finish.
    let unfinished = record.filter(|record| repo.snapshot(&record.commit).is_none_or(|snapshot| snapshot.entry("config.json").is_none()));
    let mut left = leftovers(true);
    left.extend(leftovers(false));
    // A download that failed before anything arrived left nothing to report,
    // unless what it left is an empty folder where no model is.
    let nothing_else = repo.snapshots.iter().all(|snapshot| snapshot.files.is_empty());
    match unfinished {
        Some(record) if !left.is_empty() || nothing_else => report.interrupted = Some((record, left)),
        Some(_) => {}
        None if installed.is_some() => {
            report.partials = leftovers(true);
            report.orphans = leftovers(false);
        }
        None => {}
    }

    let (Some(installed), Some(current)) = (installed, repo.current()) else { return report };
    if let Health::Broken(problem) = &installed.health {
        report.incomplete = Some(problem);
    }
    // Superseded: not the snapshot in use, and no branch or tag names it.
    report.old_snapshots = repo
        .snapshots
        .iter()
        .filter(|snapshot| snapshot.commit != current.commit && !repo.refs.values().any(|commit| *commit == snapshot.commit))
        .collect();
    let kept = Repo::blobs_of(repo.snapshots.iter().filter(|snapshot| !report.old_snapshots.iter().any(|old| old.commit == snapshot.commit)));
    let released = Repo::blobs_of(report.old_snapshots.iter().copied());
    report.old_bytes =
        repo.blobs.iter().filter(|blob| released.contains(blob.name.as_str()) && !kept.contains(blob.name.as_str())).map(|blob| blob.size).sum();
    report
}

fn count(number: usize, one: &str, many: &str) -> String {
    if number == 1 { format!("1 {one}") } else { format!("{number} {many}") }
}

fn bytes_of(blobs: &[&Blob]) -> u64 {
    blobs.iter().map(|blob| blob.size).sum()
}

fn paths_of(blobs: &[&Blob]) -> Vec<PathBuf> {
    blobs.iter().map(|blob| blob.path.clone()).collect()
}

fn findings(repo: &Repo, report: &Report<'_>) -> Vec<Finding> {
    let finding = |problem: Problem, severity: Severity, title: String, detail: &str, paths: Vec<PathBuf>, bytes: u64, fix: &str| Finding {
        runtime: Runtime::HfCache,
        id: problem.id(&repo.id),
        severity,
        title,
        detail: detail.to_string(),
        paths,
        bytes,
        fix: fix.to_string(),
    };
    let mut found = Vec::new();

    if let Some(problem) = report.incomplete {
        found.push(finding(
            Problem::Incomplete,
            Severity::Error,
            format!("{}: {problem}", repo.id),
            "mlx-lm cannot load it as it is. Downloading it again fetches only what is missing; the fix here removes it instead.",
            vec![repo.dir.clone()],
            repo.disk_bytes(),
            "Delete the model (its whole folder in the cache)",
        ));
    }
    if let Some((record, left)) = &report.interrupted {
        let kept = bytes_of(left);
        let title = match (kept.min(record.total_bytes) * 100).checked_div(record.total_bytes) {
            _ if kept == 0 => format!("{}: download stopped before anything arrived", repo.id),
            Some(percent) => format!("{}: download stopped at {percent}% ({} kept)", repo.id, fmt::human_bytes(kept)),
            None => format!("{}: download stopped ({} kept)", repo.id, fmt::human_bytes(kept)),
        };
        found.push(finding(
            Problem::Interrupted,
            Severity::Warning,
            title,
            "Downloading it again continues from what is there.",
            vec![repo.dir.clone()],
            kept,
            "Delete what was downloaded",
        ));
    }
    if !report.partials.is_empty() {
        found.push(finding(
            Problem::Partials,
            Severity::Warning,
            format!(
                "{}: {} left by an interrupted download ({})",
                repo.id,
                count(report.partials.len(), "partial file", "partial files"),
                fmt::human_bytes(bytes_of(&report.partials))
            ),
            "Nothing is writing them. llmpull continues a download from its own partial files; huggingface_hub never returns to the ones it leaves.",
            paths_of(&report.partials),
            bytes_of(&report.partials),
            "Delete the partial files",
        ));
    }
    if !report.orphans.is_empty() {
        found.push(finding(
            Problem::Orphans,
            Severity::Info,
            format!(
                "{}: {} no snapshot uses ({})",
                repo.id,
                count(report.orphans.len(), "file", "files"),
                fmt::human_bytes(bytes_of(&report.orphans))
            ),
            "Blobs left behind by a download that was abandoned or a snapshot that was removed.",
            paths_of(&report.orphans),
            bytes_of(&report.orphans),
            "Delete the unused files",
        ));
    }
    if !report.old_snapshots.is_empty() {
        let current = repo.current().map(|snapshot| &snapshot.commit[..snapshot.commit.len().min(7)]).unwrap_or("");
        found.push(finding(
            Problem::OldSnapshots,
            Severity::Info,
            format!(
                "{}: {} superseded by {current} ({})",
                repo.id,
                count(report.old_snapshots.len(), "old snapshot", "old snapshots"),
                fmt::human_bytes(report.old_bytes)
            ),
            "Earlier versions of the model that nothing points at any more. Files the current version shares with them are kept.",
            report.old_snapshots.iter().map(|snapshot| snapshot.dir.clone()).collect(),
            report.old_bytes,
            "Delete the old snapshots",
        ));
    }
    found
}

/// The record of a download of `repo`, if llmpull has one.
fn record_of(cache: &Cache, repo: &str) -> Option<Record> {
    cache.get_stale::<Record>(&Record::key(repo)).filter(|record| record.repo == repo)
}

/// Check every MLX repository of the cache.
pub(crate) fn check(layout: &Layout, cache: &Cache) -> Result<Vec<Finding>> {
    let scan = scan::scan(layout)?;
    let mut found = Vec::new();
    for model in &scan.models {
        found.extend(findings(&model.repo, &examine(layout, &model.repo, Some(&model.installed), record_of(cache, &model.repo.id))));
    }
    for repo in &scan.others {
        if let Some(record) = record_of(cache, &repo.id) {
            found.extend(findings(repo, &examine(layout, repo, None, Some(record))));
        }
    }
    Ok(found)
}

/// Fix the problem a finding names. The finding's id is all that is taken
/// from it: what to delete is worked out afresh from the cache as it is now.
pub(crate) fn fix(layout: &Layout, cache: &Cache, finding_id: &str) -> Result<()> {
    let (problem, repo_id) =
        Problem::of_id(finding_id).ok_or_else(|| Error::other(format!("'{finding_id}' is not a finding of the Hugging Face cache")))?;
    let gone = || Error::NotFound(format!("{repo_id} is no longer in the cache"));
    let repo = scan::read_repo(layout, &Layout::folder_name(repo_id)).ok_or_else(gone)?;
    let installed = scan::describe(&repo);
    let record = record_of(cache, repo_id);
    if installed.is_none() && record.is_none() {
        return Err(Error::other(format!("{repo_id} is not an MLX model; nothing in it is llmpull's to remove")));
    }
    if scan::is_busy(layout, &repo) {
        return Err(Error::other(format!("{repo_id} is being downloaded; nothing was removed")));
    }

    let report = examine(layout, &repo, installed.as_ref(), record);
    match problem {
        Problem::Incomplete if report.incomplete.is_some() => {
            remove::remove_repo(layout, &repo)?;
            cache.remove(&Record::key(repo_id));
        }
        Problem::Interrupted => {
            if let Some((_, left)) = &report.interrupted {
                if repo.snapshots.iter().all(|snapshot| snapshot.files.is_empty()) {
                    // Nothing but the unfinished download: the folder goes with it.
                    remove::remove_repo(layout, &repo)?;
                } else {
                    remove::remove_blobs(layout, &repo, left)?;
                }
            }
            cache.remove(&Record::key(repo_id));
        }
        Problem::Partials => remove::remove_blobs(layout, &repo, &report.partials)?,
        Problem::Orphans => remove::remove_blobs(layout, &repo, &report.orphans)?,
        Problem::OldSnapshots => remove::remove_snapshots(layout, &repo, &report.old_snapshots)?,
        // Already whole again (downloaded since the check): nothing to do.
        Problem::Incomplete => {}
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::BlobLock;
    use crate::scan::tests::{COMMIT, FakeRepo, NEWER};
    use std::fs;
    use std::path::Path;

    const REPO: &str = "mlx-community/Tiny-4bit";

    struct World {
        dir: tempfile::TempDir,
        layout: Layout,
        cache: Cache,
    }

    impl World {
        fn new() -> World {
            let dir = tempfile::tempdir().unwrap();
            let layout = Layout::new(dir.path().join("hub"));
            let cache = Cache::new(dir.path().join("llmpull"));
            fs::create_dir_all(layout.root()).unwrap();
            World { dir, layout, cache }
        }

        fn check(&self) -> Vec<Finding> {
            check(&self.layout, &self.cache).unwrap()
        }

        fn fix(&self, finding: &Finding) {
            fix(&self.layout, &self.cache, &finding.id).unwrap();
        }

        /// A file in the repository's blobs folder that no snapshot links to.
        fn loose_blob(&self, repo: &str, name: &str, bytes: &[u8]) -> PathBuf {
            let path = self.layout.blob_path(repo, name);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(&path, bytes).unwrap();
            path
        }

        fn record(&self, repo: &str, commit: &str, total_bytes: u64) {
            self.cache.put(&Record::key(repo), &Record { repo: repo.into(), commit: commit.into(), total_bytes });
        }
    }

    #[test]
    fn a_healthy_cache_has_no_findings() {
        let world = World::new();
        FakeRepo::new(&world.layout, REPO).mlx_model(COMMIT);
        assert_eq!(world.check(), []);
    }

    #[test]
    fn ids_name_the_problem_and_the_repository() {
        assert_eq!(Problem::Partials.id(REPO), "hf:partials:mlx-community/Tiny-4bit");
        for problem in Problem::ALL {
            assert_eq!(Problem::of_id(&problem.id(REPO)), Some((problem, REPO)));
        }
        assert_eq!(Problem::of_id("ollama:partials:x/y"), None);
        assert_eq!(Problem::of_id("hf:unknown:x/y"), None);
    }

    #[test]
    fn an_incomplete_model_is_an_error_whose_fix_removes_it() {
        let world = World::new();
        let repo = FakeRepo::new(&world.layout, REPO);
        repo.file(COMMIT, "config.json", br#"{"model_type": "llama", "quantization": {"group_size": 64, "bits": 4}}"#);
        repo.file(COMMIT, "model-00001-of-00002.safetensors", &crate::safetensors::tests::file_bytes(Some("mlx"), 32));
        repo.main(COMMIT);

        let found = world.check();
        assert_eq!(found.len(), 1);
        let finding = &found[0];
        assert_eq!((finding.id.as_str(), finding.severity), ("hf:incomplete:mlx-community/Tiny-4bit", Severity::Error));
        assert_eq!(finding.title, "mlx-community/Tiny-4bit: missing 1 of 2 weight files (model-00002-of-00002.safetensors)");
        assert_eq!(finding.paths, [world.layout.repo_dir(REPO)]);
        assert!(finding.bytes > 0 && finding.fixable());

        world.fix(finding);
        assert!(!world.layout.repo_dir(REPO).exists());
        assert_eq!(world.check(), []);
    }

    #[test]
    fn partial_files_nobody_is_writing_are_offered_for_removal() {
        let world = World::new();
        FakeRepo::new(&world.layout, REPO).mlx_model(COMMIT);
        let own = world.loose_blob(REPO, "feed.incomplete", b"12345");
        let theirs = world.loose_blob(REPO, "beef.0a1b2c3d.incomplete", b"123");

        let found = world.check();
        assert_eq!(found.len(), 1);
        assert_eq!((found[0].id.as_str(), found[0].severity, found[0].bytes), ("hf:partials:mlx-community/Tiny-4bit", Severity::Warning, 8));
        assert_eq!(found[0].title, "mlx-community/Tiny-4bit: 2 partial files left by an interrupted download (8 B)");

        // While either is being written, the repository is left out of the check altogether.
        let held = BlobLock::try_acquire(&world.layout.lock_path(REPO, "beef")).unwrap();
        assert_eq!(world.check(), []);
        assert!(fix(&world.layout, &world.cache, &found[0].id).unwrap_err().to_string().contains("being downloaded"));
        drop(held);

        world.fix(&found[0]);
        assert!(!own.exists() && !theirs.exists());
        assert_eq!(world.check(), []);
        assert_eq!(scan::scan(&world.layout).unwrap().models[0].installed.health, Health::Ok);
    }

    #[test]
    fn blobs_no_snapshot_uses_are_offered_for_removal() {
        let world = World::new();
        let repo = FakeRepo::new(&world.layout, REPO);
        repo.mlx_model(COMMIT);
        let orphan = repo.blob(b"nothing links here");
        let shared_payload = crate::shared::tests::publish(&world.layout, REPO, "stored", &"3c".repeat(32), b"in the store");

        let found = world.check();
        assert_eq!(found.len(), 1);
        assert_eq!((found[0].id.as_str(), found[0].severity, found[0].bytes), ("hf:orphans:mlx-community/Tiny-4bit", Severity::Info, 18 + 12));
        assert_eq!(found[0].paths.len(), 2);

        world.fix(&found[0]);
        assert!(!world.layout.blob_path(REPO, &orphan).exists());
        assert!(!shared_payload.exists(), "what only the removed blob linked to goes from the shared store");
        assert_eq!(world.check(), []);
        assert_eq!(scan::scan(&world.layout).unwrap().models[0].installed.health, Health::Ok);
    }

    #[test]
    fn superseded_snapshots_are_offered_for_removal() {
        let world = World::new();
        let repo = FakeRepo::new(&world.layout, REPO);
        repo.mlx_model(COMMIT);
        repo.mlx_model(NEWER);
        let old_bytes: u64 = scan::read_repo(&world.layout, &Layout::folder_name(REPO))
            .unwrap()
            .snapshot(COMMIT)
            .unwrap()
            .files
            .iter()
            .filter_map(|entry| entry.size)
            .sum();

        let found = world.check();
        assert_eq!(found.len(), 1);
        assert_eq!(
            (found[0].id.as_str(), found[0].severity, found[0].bytes),
            ("hf:old-snapshots:mlx-community/Tiny-4bit", Severity::Info, old_bytes)
        );
        assert!(found[0].title.contains("1 old snapshot superseded by 2222222"), "{}", found[0].title);
        assert_eq!(found[0].paths, [world.layout.snapshot_dir(REPO, COMMIT)]);

        // A snapshot a tag still names is not superseded.
        fs::write(world.layout.repo_dir(REPO).join("refs/v1"), COMMIT).unwrap();
        assert_eq!(world.check(), []);
        fs::remove_file(world.layout.repo_dir(REPO).join("refs/v1")).unwrap();

        world.fix(&found[0]);
        assert!(!world.layout.snapshot_dir(REPO, COMMIT).exists());
        assert_eq!(world.check(), []);
        let models = scan::scan(&world.layout).unwrap().models;
        assert_eq!((models[0].installed.revision.as_str(), &models[0].installed.health), (NEWER, &Health::Ok));
    }

    #[test]
    fn an_interrupted_first_download_is_known_by_its_record() {
        let world = World::new();
        // What a cancelled llmpull download leaves: blobs, an empty snapshots folder, no ref.
        let repo = FakeRepo::new(&world.layout, REPO);
        repo.blob(b"a finished small file");
        world.loose_blob(REPO, "feed.incomplete", &[0u8; 40]);
        BlobLock::try_acquire(&world.layout.lock_path(REPO, "feed")).unwrap();

        // Without the record nothing says it is an MLX model's, so it is left alone.
        assert_eq!(world.check(), []);
        assert!(fix(&world.layout, &world.cache, "hf:interrupted:mlx-community/Tiny-4bit").unwrap_err().to_string().contains("not an MLX model"));

        world.record(REPO, COMMIT, 122);
        let found = world.check();
        assert_eq!(found.len(), 1);
        assert_eq!((found[0].id.as_str(), found[0].severity, found[0].bytes), ("hf:interrupted:mlx-community/Tiny-4bit", Severity::Warning, 61));
        assert_eq!(found[0].title, "mlx-community/Tiny-4bit: download stopped at 50% (61 B kept)");

        world.fix(&found[0]);
        assert!(!world.layout.repo_dir(REPO).exists() && !world.layout.locks_dir(REPO).exists());
        assert_eq!(world.cache.get_stale::<Record>(&Record::key(REPO)), None);
        assert_eq!(world.check(), []);
    }

    #[test]
    fn an_interrupted_update_leaves_the_installed_version_alone() {
        let world = World::new();
        let repo = FakeRepo::new(&world.layout, REPO);
        repo.mlx_model(COMMIT);
        let fetched = repo.blob(b"new weights, finished");
        world.loose_blob(REPO, "feed.incomplete", b"new tokenizer, half");
        world.record(REPO, NEWER, 1000);

        let found = world.check();
        assert_eq!(found.len(), 1, "one finding for the download, not one each for its partial and finished files");
        assert_eq!(found[0].id, "hf:interrupted:mlx-community/Tiny-4bit");
        assert_eq!(found[0].bytes, 21 + 19);

        world.fix(&found[0]);
        assert_eq!(world.check(), []);
        let models = scan::scan(&world.layout).unwrap().models;
        assert_eq!((models[0].installed.revision.as_str(), &models[0].installed.health), (COMMIT, &Health::Ok));
        assert!(!world.layout.blob_path(REPO, &fetched).exists());
    }

    #[test]
    fn a_record_of_a_download_that_finished_is_ignored() {
        let world = World::new();
        let repo = FakeRepo::new(&world.layout, REPO);
        repo.mlx_model(COMMIT);
        world.record(REPO, COMMIT, 1000);
        repo.blob(b"unused");
        let found = world.check();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].id, "hf:orphans:mlx-community/Tiny-4bit");
    }

    #[test]
    fn a_download_that_left_nothing_is_not_reported() {
        let world = World::new();
        // An update that was refused before a byte arrived: the model is as it was.
        FakeRepo::new(&world.layout, REPO).mlx_model(COMMIT);
        world.record(REPO, NEWER, 1000);
        assert_eq!(world.check(), []);

        // A first download that was: only the empty folders it made are there.
        let other = "mlx-community/Refused-4bit";
        FakeRepo::new(&world.layout, other);
        world.record(other, COMMIT, 1000);
        let found = world.check();
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].title, "mlx-community/Refused-4bit: download stopped before anything arrived");
        world.fix(&found[0]);
        assert!(!world.layout.repo_dir(other).exists());
        assert_eq!(world.check(), []);
    }

    #[test]
    fn other_peoples_repositories_are_never_examined_or_touched() {
        let world = World::new();
        let demucs = FakeRepo::new(&world.layout, "adefossez/HTDemucs-6s");
        demucs.file(COMMIT, "5c90dfd2.safetensors", b"weights");
        demucs.file(NEWER, "5c90dfd2.safetensors", b"newer weights");
        demucs.main(NEWER);
        demucs.blob(b"an orphan");
        world.loose_blob("adefossez/HTDemucs-6s", "feed.incomplete", b"partial");
        let before = listing(world.dir.path());

        assert_eq!(world.check(), []);
        for problem in Problem::ALL {
            let refused = fix(&world.layout, &world.cache, &problem.id("adefossez/HTDemucs-6s")).unwrap_err().to_string();
            assert!(refused.contains("not an MLX model"), "{refused}");
        }
        assert!(fix(&world.layout, &world.cache, "hf:orphans:../../etc").is_err());
        assert!(fix(&world.layout, &world.cache, "hf:orphans:no/such-repo").is_err());
        assert_eq!(listing(world.dir.path()), before);
    }

    /// Every path under `root`, to show that nothing changed.
    fn listing(root: &Path) -> Vec<PathBuf> {
        let mut paths = Vec::new();
        let mut pending = vec![root.to_path_buf()];
        while let Some(dir) = pending.pop() {
            for entry in fs::read_dir(&dir).unwrap().flatten() {
                if entry.file_type().unwrap().is_dir() {
                    pending.push(entry.path());
                }
                paths.push(entry.path());
            }
        }
        paths.sort();
        paths
    }
}
