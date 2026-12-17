//! How this machine's Ollama is set up: where it keeps models and what it was told to do.
//!
//! The macOS app keeps its settings in a SQLite database and hands them to
//! the server it starts, so they never show up in a shell's environment. On
//! Linux the installer sets Ollama up as a systemd service, whose settings
//! are `Environment=` lines of the unit and just as absent from a shell. A
//! server started by hand reads `OLLAMA_*` variables instead.

use std::path::PathBuf;
#[cfg(target_os = "macos")]
use std::path::Path;
use std::time::Duration;

use llmpull_core::store::home;
#[cfg(target_os = "macos")]
use rusqlite::{Connection, OpenFlags};

/// Relative to the home folder.
#[cfg(target_os = "macos")]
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
    /// There is no app, and so no database of its settings, off a Mac.
    pub fn read() -> AppSettings {
        #[cfg(target_os = "macos")]
        {
            AppSettings::read_from(&home().join(APP_DATABASE))
        }
        #[cfg(not(target_os = "macos"))]
        {
            AppSettings::default()
        }
    }

    /// Opened read-only: the app owns this file and may be writing to it.
    #[cfg(target_os = "macos")]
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

/// What the server was told by whatever starts it: launchd on a Mac, systemd on Linux.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ServiceSettings {
    /// `OLLAMA_MODELS`, as written there.
    pub models: Option<String>,
    /// `OLLAMA_CONTEXT_LENGTH`.
    pub context_length: Option<u64>,
    /// The user the server runs as, when the service names one ('ollama' after the Linux installer).
    pub user: Option<String>,
    /// That user's home folder, which is where its default models folder is.
    pub home: Option<PathBuf>,
}

impl ServiceSettings {
    /// Asked of launchd only when `models_decided` is false: nothing else comes from there.
    pub async fn read(models_decided: bool) -> ServiceSettings {
        #[cfg(target_os = "macos")]
        {
            let models = if models_decided { None } else { launchd_variable("OLLAMA_MODELS").await };
            ServiceSettings { models, ..ServiceSettings::default() }
        }
        #[cfg(target_os = "linux")]
        {
            let _ = models_decided;
            systemd_service().await.unwrap_or_default()
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        {
            let _ = models_decided;
            ServiceSettings::default()
        }
    }

    /// From what `systemctl show --property=LoadState,User,Environment` prints
    /// and the text of `/etc/passwd`. `None` when there is no such unit.
    #[cfg(any(target_os = "linux", test))]
    pub fn from_systemd(shown: &str, passwd: &str) -> Option<ServiceSettings> {
        let property = |name: &str| shown.lines().find_map(|line| line.strip_prefix(name)?.strip_prefix('=')).map(str::trim).unwrap_or_default();
        if property("LoadState") != "loaded" {
            return None;
        }
        let assignments = split_assignments(property("Environment"));
        let variable = |name: &str| assignments.iter().rev().find_map(|(key, value)| (key == name).then(|| value.trim().to_string())).filter(|value| !value.is_empty());
        let user = Some(property("User").to_string()).filter(|user| !user.is_empty());
        let home = user.as_deref().and_then(|user| home_of(user, passwd));
        Some(ServiceSettings { models: variable("OLLAMA_MODELS"), context_length: variable("OLLAMA_CONTEXT_LENGTH").and_then(|text| text.parse().ok()).filter(|tokens| *tokens > 0), user, home })
    }
}

/// The `NAME=value` items of a unit's `Environment=`, as systemd prints them:
/// apart by spaces, an item in double quotes when it has a space of its own.
#[cfg(any(target_os = "linux", test))]
fn split_assignments(text: &str) -> Vec<(String, String)> {
    let mut items = Vec::new();
    let mut item = String::new();
    let (mut quoted, mut escaped) = (false, false);
    for c in text.chars() {
        match c {
            _ if escaped => {
                item.push(c);
                escaped = false;
            }
            '\\' => escaped = true,
            '"' => quoted = !quoted,
            c if c.is_whitespace() && !quoted => items.push(std::mem::take(&mut item)),
            c => item.push(c),
        }
    }
    items.push(item);
    items.iter().filter_map(|item| item.split_once('=')).map(|(key, value)| (key.to_string(), value.to_string())).collect()
}

/// A user's home folder, from the text of `/etc/passwd`.
#[cfg(any(target_os = "linux", test))]
fn home_of(user: &str, passwd: &str) -> Option<PathBuf> {
    passwd.lines().map(|line| line.split(':').collect::<Vec<_>>()).find(|fields| fields.first() == Some(&user)).and_then(|fields| fields.get(5).filter(|home| !home.is_empty()).map(PathBuf::from))
}

/// The Ollama service of this system, or failing that of this user.
#[cfg(target_os = "linux")]
async fn systemd_service() -> Option<ServiceSettings> {
    let passwd = tokio::fs::read_to_string("/etc/passwd").await.unwrap_or_default();
    for scope in [&[][..], &["--user"][..]] {
        let command = tokio::process::Command::new("systemctl").args(scope).args(["show", "ollama.service", "--property=LoadState,User,Environment"]).kill_on_drop(true).output();
        let Ok(Ok(output)) = tokio::time::timeout(Duration::from_secs(2), command).await else { continue };
        if let Some(service) = ServiceSettings::from_systemd(&String::from_utf8_lossy(&output.stdout), &passwd) {
            return Some(service);
        }
    }
    None
}

/// `launchctl getenv`, which is where `launchctl setenv` values for apps live.
#[cfg(target_os = "macos")]
async fn launchd_variable(name: &str) -> Option<String> {
    let command = tokio::process::Command::new("/bin/launchctl").args(["getenv", name]).kill_on_drop(true).output();
    let output = tokio::time::timeout(Duration::from_secs(2), command).await.ok()?.ok()?;
    let value = String::from_utf8_lossy(&output.stdout).trim().to_string();
    (output.status.success() && !value.is_empty()).then_some(value)
}

/// The first of the places a models folder can be set that has one:
/// `$OLLAMA_MODELS`, the app's settings (when the folder exists, as the app
/// itself requires), the service's environment, and then the default, which
/// is in the home folder of whoever the server runs as.
pub fn choose_models_dir(environment: Option<String>, app: &AppSettings, service: &ServiceSettings) -> PathBuf {
    let environment = environment.map(|text| text.trim().to_string()).filter(|text| !text.is_empty());
    if let Some(folder) = environment {
        return expand_home(&folder);
    }
    if let Some(folder) = app.models.as_ref().filter(|folder| folder.is_dir()) {
        return folder.clone();
    }
    match (&service.models, &service.home) {
        // A '~' in a service's setting is the service's own home, when it has one.
        (Some(folder), Some(theirs)) if folder.starts_with("~/") => theirs.join(&folder[2..]),
        (Some(folder), _) => expand_home(folder),
        (None, Some(theirs)) => theirs.join(".ollama/models"),
        (None, None) => home().join(".ollama/models"),
    }
}

/// Whether `$OLLAMA_MODELS` or the app already says where the models are.
pub fn models_decided(app: &AppSettings) -> bool {
    std::env::var("OLLAMA_MODELS").is_ok_and(|text| !text.trim().is_empty()) || app.models.as_ref().is_some_and(|folder| folder.is_dir())
}

/// Where the server on this machine keeps its models, as best as can be told from outside it.
pub fn models_dir(app: &AppSettings, service: &ServiceSettings) -> PathBuf {
    choose_models_dir(std::env::var("OLLAMA_MODELS").ok(), app, service)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "macos")]
    fn database(dir: &Path, schema: &str, insert: &str) -> PathBuf {
        let path = dir.join("db.sqlite");
        let connection = Connection::open(&path).expect("a database");
        connection.execute_batch(&format!("{schema}; {insert};")).expect("a settings row");
        path
    }

    #[cfg(target_os = "macos")]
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

    #[cfg(target_os = "macos")]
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

        let launchd = ServiceSettings { models: Some("/launchd/models".into()), ..ServiceSettings::default() };
        let nothing = ServiceSettings::default();

        assert_eq!(choose_models_dir(Some("/env/models".into()), &app, &launchd), PathBuf::from("/env/models"));
        assert_eq!(choose_models_dir(Some("  ".into()), &app, &launchd), existing.path());
        // The app ignores a folder that is not there, and so do we.
        assert_eq!(choose_models_dir(None, &gone, &launchd), PathBuf::from("/launchd/models"));
        assert_eq!(choose_models_dir(None, &gone, &nothing), home().join(".ollama/models"));
        assert_eq!(choose_models_dir(Some("~/models".into()), &gone, &nothing), home().join("models"));
    }

    const PASSWD: &str = "root:x:0:0:Super User:/root:/bin/bash\nollama:x:960:960::/usr/share/ollama:/bin/false\n";

    #[test]
    fn reads_the_systemd_service() {
        // As the Linux installer leaves it, with a drop-in that moves the models to a bigger disk.
        let shown = "LoadState=loaded\nUser=ollama\nEnvironment=PATH=/usr/local/bin:/usr/bin OLLAMA_MODELS=/mnt/data/models/ollama OLLAMA_HOST=127.0.0.1:11434 OLLAMA_CONTEXT_LENGTH=262144\n";
        let service = ServiceSettings::from_systemd(shown, PASSWD).expect("a service");
        assert_eq!(service.models.as_deref(), Some("/mnt/data/models/ollama"));
        assert_eq!((service.context_length, service.user.as_deref()), (Some(262_144), Some("ollama")));
        assert_eq!(choose_models_dir(None, &AppSettings::default(), &service), PathBuf::from("/mnt/data/models/ollama"));
        // The shell's own variable still comes first.
        assert_eq!(choose_models_dir(Some("/env/models".into()), &AppSettings::default(), &service), PathBuf::from("/env/models"));
    }

    #[test]
    fn a_service_left_at_its_defaults_keeps_models_in_its_users_home() {
        let service = ServiceSettings::from_systemd("Environment=PATH=/usr/bin\nUser=ollama\nLoadState=loaded\n", PASSWD).expect("a service");
        assert_eq!((service.models.clone(), service.context_length), (None, None));
        assert_eq!(choose_models_dir(None, &AppSettings::default(), &service), PathBuf::from("/usr/share/ollama/.ollama/models"));
        // A user's own service runs as that user.
        let mine = ServiceSettings::from_systemd("LoadState=loaded\nUser=\nEnvironment=\n", PASSWD).expect("a service");
        assert_eq!(choose_models_dir(None, &AppSettings::default(), &mine), home().join(".ollama/models"));
        assert_eq!(ServiceSettings::from_systemd("LoadState=not-found\nUser=\nEnvironment=\n", PASSWD), None);
    }

    #[test]
    fn reads_quoted_and_repeated_assignments() {
        let shown = "LoadState=loaded\nEnvironment=OLLAMA_MODELS=/first \"OLLAMA_MODELS=/mnt/big disk/models\" OLLAMA_CONTEXT_LENGTH=0\n";
        let service = ServiceSettings::from_systemd(shown, "").expect("a service");
        // The later of two wins, as it does for systemd; 0 is Ollama's 'decide for me'.
        assert_eq!((service.models.as_deref(), service.context_length), (Some("/mnt/big disk/models"), None));
    }
}
