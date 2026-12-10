//! Where the Hugging Face hub cache is, and the names of everything in it.
//!
//! The layout is `huggingface_hub`'s (checked against 2.6.0), so that models
//! llmpull downloads are found by `mlx_lm` and `hf cache ls`, and the other
//! way round:
//!
//! ```text
//! <cache>/
//!   CACHEDIR.TAG
//!   .locks/models--org--name/<blob>.lock        held (flock) while <blob> is written
//!   models--org--name/
//!     blobs/<blob>                              sha256 for large files, git blob id for small ones
//!     blobs/<blob>.incomplete                   a download in flight
//!     snapshots/<commit>/<path> -> ../../blobs/<blob>
//!     refs/main                                 the commit, with no newline
//!     trees/<commit>.json                       the file list, written by `hf download` (read here, never written)
//!   blobs/<2 hex>/<xet hash>                    huggingface_hub's shared store (see `shared`)
//! ```

use std::fs::{self, File, OpenOptions};
use std::io;
use std::path::{Component, Path, PathBuf};

/// Written by `huggingface_hub` into a cache folder it creates, so backup tools skip it.
const CACHEDIR_TAG: &str = "Signature: 8a477f597d28d172789f06886806bc55\n\
# This file is a cache directory tag created by huggingface_hub.\n\
# For information about cache directory tags, see:\n\
#\thttps://bford.info/cachedir/\n";

const MODEL_PREFIX: &str = "models--";
/// The suffix of a blob that is still being downloaded.
pub(crate) const INCOMPLETE: &str = ".incomplete";

/// The hub cache folder and the paths inside it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Layout {
    root: PathBuf,
}

impl Layout {
    pub(crate) fn new(root: impl Into<PathBuf>) -> Layout {
        Layout { root: root.into() }
    }

    /// The cache `huggingface_hub` would use in this environment.
    pub(crate) fn from_env() -> Layout {
        Layout::new(resolve_root(|name| std::env::var(name).ok(), &llmpull_core::store::home()))
    }

    pub(crate) fn root(&self) -> &Path {
        &self.root
    }

    /// `models--org--name` for 'org/name'.
    pub(crate) fn folder_name(repo: &str) -> String {
        format!("{MODEL_PREFIX}{}", repo.replace('/', "--"))
    }

    /// 'org/name' for `models--org--name`; `None` for anything that is not a model repository's folder.
    pub(crate) fn repo_of_folder(folder: &str) -> Option<String> {
        let rest = folder.strip_prefix(MODEL_PREFIX)?;
        (!rest.is_empty()).then(|| rest.replace("--", "/"))
    }

    pub(crate) fn repo_dir(&self, repo: &str) -> PathBuf {
        self.root.join(Layout::folder_name(repo))
    }

    /// Where the lock files of a repository's blobs are kept.
    pub(crate) fn locks_dir(&self, repo: &str) -> PathBuf {
        self.root.join(".locks").join(Layout::folder_name(repo))
    }

    pub(crate) fn lock_path(&self, repo: &str, blob: &str) -> PathBuf {
        self.locks_dir(repo).join(format!("{blob}.lock"))
    }

    pub(crate) fn blob_path(&self, repo: &str, blob: &str) -> PathBuf {
        self.repo_dir(repo).join("blobs").join(blob)
    }

    pub(crate) fn snapshot_dir(&self, repo: &str, commit: &str) -> PathBuf {
        self.repo_dir(repo).join("snapshots").join(commit)
    }

    /// Create the cache folder if it isn't there, tagged the way `huggingface_hub` tags it.
    pub(crate) fn ensure_root(&self) -> io::Result<()> {
        fs::create_dir_all(&self.root)?;
        let tag = self.root.join("CACHEDIR.TAG");
        if !tag.exists() {
            // Only a hint for backup tools: a cache without it works the same.
            let _ = fs::write(tag, CACHEDIR_TAG);
        }
        Ok(())
    }
}

/// `$HF_HUB_CACHE`, else the legacy `$HUGGINGFACE_HUB_CACHE`, else `$HF_HOME/hub`,
/// else `$XDG_CACHE_HOME/huggingface/hub`, else `~/.cache/huggingface/hub`:
/// the order of `huggingface_hub/constants.py`.
fn resolve_root(env: impl Fn(&str) -> Option<String>, home: &Path) -> PathBuf {
    let set = |name: &str| env(name).filter(|value| !value.trim().is_empty());
    if let Some(cache) = set("HF_HUB_CACHE").or_else(|| set("HUGGINGFACE_HUB_CACHE")) {
        return expand_home(&cache, home);
    }
    let hf_home = match set("HF_HOME") {
        Some(dir) => expand_home(&dir, home),
        None => match set("XDG_CACHE_HOME") {
            Some(dir) => PathBuf::from(dir).join("huggingface"),
            None => home.join(".cache").join("huggingface"),
        },
    };
    hf_home.join("hub")
}

/// A leading `~` means the home folder, as `os.path.expanduser` has it.
fn expand_home(path: &str, home: &Path) -> PathBuf {
    match path.strip_prefix('~') {
        Some("") => home.to_path_buf(),
        Some(rest) if rest.starts_with('/') => home.join(rest.trim_start_matches('/')),
        _ => PathBuf::from(path),
    }
}

/// A commit id as the Hub gives it: 40 hex digits.
pub(crate) fn is_commit(text: &str) -> bool {
    text.len() == 40 && is_lower_hex(text)
}

/// A SHA-256 as the Hub gives it: 64 hex digits.
pub(crate) fn is_sha256(text: &str) -> bool {
    text.len() == 64 && is_lower_hex(text)
}

fn is_lower_hex(text: &str) -> bool {
    text.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// Whether a file path from the Hub stays inside the snapshot folder it is linked into.
pub(crate) fn is_safe_repo_path(path: &str) -> bool {
    !path.is_empty() && !path.starts_with('/') && !path.contains('\\') && path.split('/').all(|part| !part.is_empty() && part != "." && part != "..")
}

/// What a snapshot entry for `path` links to: `../../blobs/<blob>`, with one
/// more `../` for every folder in the path. Relative, so the cache can be moved.
pub(crate) fn link_target(path: &str, blob: &str) -> PathBuf {
    let depth = 2 + path.matches('/').count();
    PathBuf::from(format!("{}blobs/{blob}", "../".repeat(depth)))
}

/// Where a symlink leads, worked out from its text alone (the target may not exist).
pub(crate) fn link_destination(link: &Path) -> io::Result<PathBuf> {
    let target = fs::read_link(link)?;
    let joined = match link.parent() {
        Some(parent) if target.is_relative() => parent.join(target),
        _ => target,
    };
    Ok(normalize(&joined))
}

/// Resolve `.` and `..` without touching the disk.
pub(crate) fn normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for part in path.components() {
        match part {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other),
        }
    }
    out
}

/// Replace `path` so that a reader sees the old file or the new one, never half.
pub(crate) fn write_atomic(path: &Path, contents: &[u8]) -> io::Result<()> {
    let temporary = sibling(path, &format!(".{}.tmp", std::process::id()));
    fs::write(&temporary, contents)?;
    fs::rename(&temporary, path).inspect_err(|_| {
        let _ = fs::remove_file(&temporary);
    })
}

/// Point `link` at `target`, replacing whatever is there in one step.
pub(crate) fn symlink_atomic(target: &Path, link: &Path) -> io::Result<()> {
    if fs::read_link(link).is_ok_and(|existing| existing == target) {
        return Ok(());
    }
    let temporary = sibling(link, &format!(".{}.tmp", std::process::id()));
    let _ = fs::remove_file(&temporary);
    std::os::unix::fs::symlink(target, &temporary)?;
    fs::rename(&temporary, link).inspect_err(|_| {
        let _ = fs::remove_file(&temporary);
    })
}

/// `path` with `suffix` added to its file name.
pub(crate) fn sibling(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(suffix);
    PathBuf::from(name)
}

/// The lock `huggingface_hub` takes (`filelock`, which is `flock` on a Mac)
/// while it writes a blob: `<etag>.lock` guards `<etag>` and its partial files
/// (`<etag>.incomplete` here and in huggingface_hub before 1.x,
/// `<etag>.<8 hex>.incomplete` in huggingface_hub now). Holding the same one
/// keeps the two from writing the same file at once, and lets the health check
/// tell a download that is running from one that was abandoned. Released when
/// dropped.
pub(crate) struct BlobLock {
    _file: File,
}

impl BlobLock {
    /// `None` when someone else holds it.
    pub(crate) fn try_acquire(path: &Path) -> io::Result<Option<BlobLock>> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let file = OpenOptions::new().create(true).truncate(false).write(true).open(path)?;
        match file.try_lock() {
            Ok(()) => Ok(Some(BlobLock { _file: file })),
            Err(fs::TryLockError::WouldBlock) => Ok(None),
            Err(fs::TryLockError::Error(error)) => Err(error),
        }
    }

    /// Whether a process is holding the lock right now. A lock file that
    /// doesn't exist is held by nobody.
    pub(crate) fn is_held(path: &Path) -> bool {
        match OpenOptions::new().write(true).open(path) {
            Ok(file) => matches!(file.try_lock(), Err(fs::TryLockError::WouldBlock)),
            Err(_) => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn root_for(vars: &[(&str, &str)]) -> PathBuf {
        resolve_root(|name| vars.iter().find(|(key, _)| *key == name).map(|(_, value)| value.to_string()), Path::new("/Users/someone"))
    }

    #[test]
    fn cache_location_follows_huggingface_hub() {
        assert_eq!(root_for(&[]), PathBuf::from("/Users/someone/.cache/huggingface/hub"));
        assert_eq!(root_for(&[("XDG_CACHE_HOME", "/x")]), PathBuf::from("/x/huggingface/hub"));
        assert_eq!(root_for(&[("HF_HOME", "/data/hf"), ("XDG_CACHE_HOME", "/x")]), PathBuf::from("/data/hf/hub"));
        assert_eq!(root_for(&[("HF_HOME", "~/hf")]), PathBuf::from("/Users/someone/hf/hub"));
        assert_eq!(root_for(&[("HUGGINGFACE_HUB_CACHE", "/legacy"), ("HF_HOME", "/data/hf")]), PathBuf::from("/legacy"));
        assert_eq!(root_for(&[("HF_HUB_CACHE", "/models"), ("HUGGINGFACE_HUB_CACHE", "/legacy")]), PathBuf::from("/models"));
        // An empty variable is as good as unset.
        assert_eq!(root_for(&[("HF_HUB_CACHE", " ")]), PathBuf::from("/Users/someone/.cache/huggingface/hub"));
    }

    #[test]
    fn names() {
        assert_eq!(Layout::folder_name("mlx-community/Qwen3.5-9B-8bit"), "models--mlx-community--Qwen3.5-9B-8bit");
        assert_eq!(Layout::repo_of_folder("models--mlx-community--Qwen3.5-9B-8bit").as_deref(), Some("mlx-community/Qwen3.5-9B-8bit"));
        assert_eq!(Layout::repo_of_folder("datasets--org--name"), None);
        assert_eq!(Layout::repo_of_folder(".locks"), None);
        assert_eq!(Layout::repo_of_folder("blobs"), None);
        let layout = Layout::new("/c");
        assert_eq!(layout.lock_path("a/b", "feed"), PathBuf::from("/c/.locks/models--a--b/feed.lock"));
        assert_eq!(layout.blob_path("a/b", "feed"), PathBuf::from("/c/models--a--b/blobs/feed"));
        assert_eq!(layout.snapshot_dir("a/b", "abc"), PathBuf::from("/c/models--a--b/snapshots/abc"));
    }

    #[test]
    fn links_are_relative_to_the_snapshot_file() {
        assert_eq!(link_target("config.json", "feed"), PathBuf::from("../../blobs/feed"));
        assert_eq!(link_target("onnx/sub/model.json", "feed"), PathBuf::from("../../../../blobs/feed"));
        assert_eq!(normalize(Path::new("/c/r/snapshots/abc/../../blobs/feed")), PathBuf::from("/c/r/blobs/feed"));
    }

    #[test]
    fn names_from_the_hub_are_checked() {
        assert!(is_commit("642e06afe3fab57fd6cc518637c471af0a569e1e"));
        assert!(!is_commit("main") && !is_commit("642E06AFE3FAB57FD6CC518637C471AF0A569E1E"));
        assert!(is_sha256(&"ab".repeat(32)) && !is_sha256(&"ab".repeat(20)));
        assert!(is_safe_repo_path("config.json") && is_safe_repo_path("1_Pooling/config.json"));
        for bad in ["", "/etc/passwd", "../x", "a/../../x", "a//b", "a/./b", "a\\b"] {
            assert!(!is_safe_repo_path(bad), "{bad}");
        }
    }

    #[test]
    fn locks_exclude_and_release() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(".locks/models--a--b/feed.lock");
        assert!(!BlobLock::is_held(&path));
        let held = BlobLock::try_acquire(&path).unwrap().expect("free");
        assert!(BlobLock::is_held(&path));
        assert!(BlobLock::try_acquire(&path).unwrap().is_none());
        drop(held);
        assert!(!BlobLock::is_held(&path));
    }

    #[test]
    fn atomic_writes_and_links() {
        let dir = tempfile::tempdir().unwrap();
        let reference = dir.path().join("main");
        write_atomic(&reference, b"abc").unwrap();
        write_atomic(&reference, b"def").unwrap();
        assert_eq!(fs::read(&reference).unwrap(), b"def");
        let link = dir.path().join("link");
        symlink_atomic(Path::new("main"), &link).unwrap();
        symlink_atomic(Path::new("other"), &link).unwrap();
        assert_eq!(fs::read_link(&link).unwrap(), PathBuf::from("other"));
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 2, "no temporary files left");
    }
}
