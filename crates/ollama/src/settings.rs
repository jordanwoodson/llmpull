//! How this Mac's Ollama is set up: where it keeps models and what it was told to do.
//!
//! The macOS app keeps its settings in a SQLite database and hands them to
//! the server it starts, so they never show up in a shell's environment. A
//! server started by hand reads `OLLAMA_*` variables instead.

use std::path::{Path, PathBuf};
use std::time::Duration;

use llmpull_core::store::home;
use rusqlite::{Connection, OpenFlags};

/// Relative to the home folder.
const APP_DATABASE: &str = "Library/Application Support/Ollama/db.sqlite";

/// The settings of the app's window that matter here. Each is `None` when
/// the database, or the column, is not there.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AppSettings {
    /// A models folder chosen in the app; empty in the database means the default.
    pub models: Option<PathBuf>,
    /// Context length chosen in the app; 0 in the database means Ollama decides.
    pub context_length: Option<u64>,
    /// 'Expose Ollama to the network'.
    pub expose: Option<bool>,
}

impl AppSettings {
    pub fn read() -> AppSettings {
        AppSettings::read_from(&home().join(APP_DATABASE))
    }

    /// Opened read-only: the app owns this file and may be writing to it.
    pub fn read_from(database: &Path) -> AppSettings {
        let flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX;
        let Ok(connection) = Connection::open_with_flags(database, flags) else { return AppSettings::default() };
        let _ = connection.busy_timeout(Duration::from_secs(1));
        // Columns come and go between versions of the app, so each is asked for on its own.
        let models: Option<String> = connection.query_row("SELECT models FROM settings LIMIT 1", [], |row| row.get(0)).ok();
        let context: Option<i64> = connection.query_row("SELECT context_length FROM settings LIMIT 1", [], |row| row.get(0)).ok();
        let expose: Option<bool> = connection.query_row("SELECT expose FROM settings LIMIT 1", [], |row| row.get(0)).ok();
        AppSettings {
            models: models.map(|text| text.trim().to_string()).filter(|text| !text.is_empty()).map(|text| expand_home(&text)),
            context_length: context.and_then(|tokens| u64::try_from(tokens).ok()).filter(|tokens| *tokens > 0),
            expose,
        }
    }
}

fn expand_home(path: &str) -> PathBuf {
    match path.strip_prefix("~/") {
        Some(rest) => home().join(rest),
        None => PathBuf::from(path),
    }
}

/// `launchctl getenv`, which is where `launchctl setenv` values for apps live.
async fn launchd_variable(name: &str) -> Option<String> {
    let command = tokio::process::Command::new("/bin/launchctl").args(["getenv", name]).kill_on_drop(true).output();
    let output = tokio::time::timeout(Duration::from_secs(2), command).await.ok()?.ok()?;
    let value = String::from_utf8_lossy(&output.stdout).trim().to_string();
    (output.status.success() && !value.is_empty()).then_some(value)
}

/// The first of the places a models folder can be set that has one:
/// `$OLLAMA_MODELS`, the app's settings (when the folder exists, as the app
/// itself requires), launchd's environment, and then the default.
pub fn choose_models_dir(environment: Option<String>, app: &AppSettings, launchd: Option<String>) -> PathBuf {
    let environment = environment.map(|text| text.trim().to_string()).filter(|text| !text.is_empty());
    if let Some(folder) = environment {
        return expand_home(&folder);
    }
    if let Some(folder) = app.models.as_ref().filter(|folder| folder.is_dir()) {
        return folder.clone();
    }
    match launchd {
        Some(folder) => expand_home(&folder),
        None => home().join(".ollama/models"),
    }
}

/// Where the server on this Mac keeps its models, as best as can be told from outside it.
pub async fn models_dir(app: &AppSettings) -> PathBuf {
    let environment = std::env::var("OLLAMA_MODELS").ok();
    // Only ask launchd when nothing before it decides.
    let decided = environment.as_deref().is_some_and(|text| !text.trim().is_empty()) || app.models.as_ref().is_some_and(|folder| folder.is_dir());
    let launchd = if decided { None } else { launchd_variable("OLLAMA_MODELS").await };
    choose_models_dir(environment, app, launchd)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn database(dir: &Path, schema: &str, insert: &str) -> PathBuf {
        let path = dir.join("db.sqlite");
        let connection = Connection::open(&path).expect("a database");
        connection.execute_batch(&format!("{schema}; {insert};")).expect("a settings row");
        path
    }

    #[test]
    fn reads_the_apps_settings() {
        let dir = tempfile::tempdir().expect("a temporary folder");
        let path = database(
            dir.path(),
            "CREATE TABLE settings (id INTEGER PRIMARY KEY, expose BOOLEAN NOT NULL DEFAULT 0, models TEXT NOT NULL DEFAULT '', context_length INTEGER NOT NULL DEFAULT 0)",
            "INSERT INTO settings (id, expose, models, context_length) VALUES (1, 1, '/Volumes/Big/ollama', 32768)",
        );
        let settings = AppSettings::read_from(&path);
        assert_eq!(settings.models.as_deref(), Some(Path::new("/Volumes/Big/ollama")));
        assert_eq!((settings.context_length, settings.expose), (Some(32768), Some(true)));
    }

    #[test]
    fn defaults_and_missing_columns_read_as_unset() {
        let dir = tempfile::tempdir().expect("a temporary folder");
        // An older app: no context length column; models left at its default.
        let path = database(dir.path(), "CREATE TABLE settings (id INTEGER PRIMARY KEY, expose BOOLEAN NOT NULL DEFAULT 0, models TEXT NOT NULL DEFAULT '')", "INSERT INTO settings (id) VALUES (1)");
        assert_eq!(AppSettings::read_from(&path), AppSettings { models: None, context_length: None, expose: Some(false) });
        assert_eq!(AppSettings::read_from(&dir.path().join("absent.sqlite")), AppSettings::default());
    }

    #[test]
    fn the_models_folder_is_the_first_one_set() {
        let existing = tempfile::tempdir().expect("a temporary folder");
        let app = AppSettings { models: Some(existing.path().to_path_buf()), ..AppSettings::default() };
        let gone = AppSettings { models: Some(PathBuf::from("/no/such/folder")), ..AppSettings::default() };

        assert_eq!(choose_models_dir(Some("/env/models".into()), &app, Some("/launchd/models".into())), PathBuf::from("/env/models"));
        assert_eq!(choose_models_dir(Some("  ".into()), &app, Some("/launchd/models".into())), existing.path());
        // The app ignores a folder that is not there, and so do we.
        assert_eq!(choose_models_dir(None, &gone, Some("/launchd/models".into())), PathBuf::from("/launchd/models"));
        assert_eq!(choose_models_dir(None, &gone, None), home().join(".ollama/models"));
        assert_eq!(choose_models_dir(Some("~/models".into()), &gone, None), home().join("models"));
    }
}
