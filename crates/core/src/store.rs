//! Where llmpull keeps its own files: a cache of catalog data that can always
//! be fetched again, and a little state that can't.

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::Result;

const APP: &str = "llmpull";

pub fn home() -> PathBuf {
    std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("/"))
}

/// `$LLMPULL_CACHE_DIR`, or the system's place for caches: `~/Library/Caches/llmpull`
/// on a Mac, `$XDG_CACHE_HOME/llmpull` (`~/.cache/llmpull`) elsewhere.
pub fn cache_dir() -> PathBuf {
    match std::env::var_os("LLMPULL_CACHE_DIR") {
        Some(dir) if !dir.is_empty() => PathBuf::from(dir),
        _ => user_dir(cfg!(target_os = "macos"), &home(), "Library/Caches", std::env::var_os("XDG_CACHE_HOME"), ".cache").join(APP),
    }
}

/// `$LLMPULL_STATE_DIR`, or the system's place for state: `~/Library/Application Support/llmpull`
/// on a Mac, `$XDG_STATE_HOME/llmpull` (`~/.local/state/llmpull`) elsewhere.
pub fn state_dir() -> PathBuf {
    match std::env::var_os("LLMPULL_STATE_DIR") {
        Some(dir) if !dir.is_empty() => PathBuf::from(dir),
        _ => user_dir(cfg!(target_os = "macos"), &home(), "Library/Application Support", std::env::var_os("XDG_STATE_HOME"), ".local/state").join(APP),
    }
}

/// One of the user's folders for an app's files. A Mac has the one under
/// `~/Library` and pays no attention to XDG variables. Elsewhere it is the
/// variable, which counts only when it holds an absolute path, or else the
/// folder under home that the variable defaults to.
fn user_dir(mac: bool, home: &Path, in_library: &str, xdg: Option<OsString>, xdg_default: &str) -> PathBuf {
    if mac {
        return home.join(in_library);
    }
    match xdg.map(PathBuf::from) {
        Some(folder) if folder.is_absolute() => folder,
        _ => home.join(xdg_default),
    }
}

/// Write a file so that a reader sees the old contents or the new, never half.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut temporary = path.as_os_str().to_owned();
    temporary.push(format!(".{}.tmp", std::process::id()));
    let temporary = PathBuf::from(temporary);
    std::fs::write(&temporary, bytes)?;
    std::fs::rename(&temporary, path).inspect_err(|_| {
        let _ = std::fs::remove_file(&temporary);
    })?;
    Ok(())
}

pub fn load_json<T: DeserializeOwned>(path: &Path) -> Option<T> {
    serde_json::from_slice(&std::fs::read(path).ok()?).ok()
}

pub fn save_json<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    write_atomic(path, &serde_json::to_vec_pretty(value)?)
}

#[derive(Serialize, Deserialize)]
struct Entry<T> {
    /// Seconds since 1970.
    saved: u64,
    data: T,
}

/// A folder of JSON files, each remembered with when it was saved.
#[derive(Clone, Debug)]
pub struct Cache {
    dir: PathBuf,
}

impl Cache {
    pub fn new(dir: impl Into<PathBuf>) -> Cache {
        Cache { dir: dir.into() }
    }

    pub fn default_location() -> Cache {
        Cache::new(cache_dir())
    }

    fn path(&self, key: &str) -> PathBuf {
        let safe: String = key.chars().map(|c| if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') { c } else { '_' }).collect();
        self.dir.join(format!("{safe}.json"))
    }

    /// The value saved under `key`, and how long ago, however old.
    pub fn get_with_age<T: DeserializeOwned>(&self, key: &str) -> Option<(T, Duration)> {
        let entry: Entry<T> = load_json(&self.path(key))?;
        let now = SystemTime::now().duration_since(UNIX_EPOCH).ok()?.as_secs();
        Some((entry.data, Duration::from_secs(now.saturating_sub(entry.saved))))
    }

    /// The value saved under `key` if it is no older than `max_age`.
    pub fn get<T: DeserializeOwned>(&self, key: &str, max_age: Duration) -> Option<T> {
        self.get_with_age(key).filter(|(_, age)| *age <= max_age).map(|(data, _)| data)
    }

    /// The value saved under `key`, however old: for when the source can't be reached.
    pub fn get_stale<T: DeserializeOwned>(&self, key: &str) -> Option<T> {
        self.get_with_age(key).map(|(data, _)| data)
    }

    /// Failures to save are not errors: the cache is a convenience.
    pub fn put<T: Serialize>(&self, key: &str, data: &T) {
        let saved = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
        let _ = save_json(&self.path(key), &Entry { saved, data });
    }

    pub fn remove(&self, key: &str) {
        let _ = std::fs::remove_file(self.path(key));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remembers_and_expires() {
        let dir = std::env::temp_dir().join(format!("llmpull-cache-test-{}", std::process::id()));
        let cache = Cache::new(&dir);
        cache.put("a key/with:odd chars", &vec![1, 2, 3]);
        assert_eq!(cache.get::<Vec<i32>>("a key/with:odd chars", Duration::from_secs(60)), Some(vec![1, 2, 3]));
        assert_eq!(cache.get::<Vec<i32>>("missing", Duration::from_secs(60)), None);
        cache.remove("a key/with:odd chars");
        assert_eq!(cache.get_stale::<Vec<i32>>("a key/with:odd chars"), None);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn each_system_has_its_own_place_for_an_apps_files() {
        let home = Path::new("/home/x");
        let on = |mac: bool, xdg: Option<&str>| user_dir(mac, home, "Library/Caches", xdg.map(OsString::from), ".cache");
        assert_eq!(on(true, None), PathBuf::from("/home/x/Library/Caches"));
        assert_eq!(on(true, Some("/elsewhere")), PathBuf::from("/home/x/Library/Caches"));
        assert_eq!(on(false, None), PathBuf::from("/home/x/.cache"));
        assert_eq!(on(false, Some("/elsewhere")), PathBuf::from("/elsewhere"));
        // Not absolute, so not a setting: the specification says to ignore it.
        assert_eq!(on(false, Some("caches")), PathBuf::from("/home/x/.cache"));
        assert_eq!(on(false, Some("")), PathBuf::from("/home/x/.cache"));
    }
}
