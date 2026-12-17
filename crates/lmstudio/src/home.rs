//! LM Studio's own folder: where it keeps models, which port it listens on,
//! and the settings llmpull shows. Everything here is read from disk on each
//! use, because the app rewrites these files while it runs.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::Deserialize;
use serde_json::Value;

use llmpull_core::store;

/// The ports LM Studio's SDKs try, in their order, when nothing says which one is in use.
pub(crate) const FALLBACK_PORTS: [u16; 5] = [41343, 52993, 16141, 39414, 22931];

/// LM Studio's data folder (`~/.lmstudio` unless the user moved it).
#[derive(Clone, Debug)]
pub(crate) struct Home {
    /// `None` for the real one, which is looked up each time it is needed:
    /// creating a `Home` reads nothing, and a moved folder is followed.
    fixed: Option<PathBuf>,
}

/// The few settings llmpull needs. Deserialised field by field on purpose:
/// `settings.json` also holds the user's Hugging Face tokens, and naming only
/// these fields means those values are never kept, shown or passed on.
#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
struct SettingsFile {
    downloads_folder: Option<PathBuf>,
    default_context_length: Option<ContextSetting>,
    developer: DeveloperSettings,
    model_loading_guardrails: Option<Guardrails>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct ContextSetting {
    r#type: String,
    value: Option<u64>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
struct DeveloperSettings {
    #[serde(rename = "jitModelTTL")]
    jit_model_ttl: Option<JitTtl>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase", default)]
struct JitTtl {
    enabled: bool,
    ttl_seconds: u64,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct Guardrails {
    mode: String,
}

/// What `settings.json` says, in llmpull's terms.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Settings {
    pub models_dir: PathBuf,
    /// Tokens of context a model is loaded with when nobody says; `None` when LM Studio decides per model.
    pub default_context: Option<u64>,
    /// How the default is chosen when it isn't a fixed number ('auto', 'max'…).
    pub default_context_mode: String,
    /// Seconds of idleness before a model loaded on demand is unloaded; `None` when that is off.
    pub jit_ttl_seconds: Option<u64>,
    /// 'off', 'relaxed', 'balanced', 'strict', 'custom'; empty when not stated.
    pub guardrails: String,
}

/// One inference engine LM Studio has installed.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Engine {
    /// 'llama.cpp', 'mlx-llm', 'omlx'
    pub name: String,
    pub version: String,
    /// What tells this build of the engine from the others installed: 'nvidia-cuda',
    /// 'vulkan', 'cpu'. Empty where every engine is built for the same hardware, as on a Mac.
    pub kind: String,
    /// The model format it is the selected engine for ('gguf', 'safetensors'); empty when not selected.
    pub selected_for: String,
}

impl Engine {
    /// 'llama.cpp 2.86.1', or 'llama.cpp 2.86.1 (vulkan)' where there are several builds of it.
    pub fn label(&self) -> String {
        match self.kind.as_str() {
            "" => format!("{} {}", self.name, self.version),
            kind => format!("{} {} ({kind})", self.name, self.version),
        }
    }
}

impl Home {
    /// This user's LM Studio folder, wherever it is.
    pub fn standard() -> Home {
        Home { fixed: None }
    }

    #[cfg(test)]
    pub fn at(root: impl Into<PathBuf>) -> Home {
        Home { fixed: Some(root.into()) }
    }

    /// `~/.lmstudio-home-pointer` names the folder; without it, the default.
    pub fn root(&self) -> PathBuf {
        if let Some(fixed) = &self.fixed {
            return fixed.clone();
        }
        let user = store::home();
        let pointed = std::fs::read_to_string(user.join(".lmstudio-home-pointer")).ok().map(|text| PathBuf::from(text.trim())).filter(|path| path.is_absolute());
        pointed.unwrap_or_else(|| user.join(".lmstudio"))
    }

    pub fn exists(&self) -> bool {
        self.root().is_dir()
    }

    fn internal(&self, name: &str) -> PathBuf {
        self.root().join(".internal").join(name)
    }

    fn json(&self, path: &Path) -> Option<Value> {
        store::load_json(path)
    }

    pub fn settings(&self) -> Settings {
        let root = self.root();
        let file: SettingsFile = store::load_json(&root.join("settings.json")).unwrap_or_default();
        settings_from(file, &root)
    }

    pub fn models_dir(&self) -> PathBuf {
        self.settings().models_dir
    }

    /// Models that ship with LM Studio live here, outside the models folder.
    pub fn bundled_dir(&self) -> PathBuf {
        self.internal("bundled-models")
    }

    /// The port LM Studio's API (the one its SDKs and `lms` use) was last started on.
    pub fn api_port(&self) -> Option<u16> {
        port_in(&self.json(&self.internal("http-server.json"))?)
    }

    /// The port of the OpenAI-compatible server, as configured (it may be switched off).
    pub fn server_port(&self) -> Option<u16> {
        port_in(&self.json(&self.internal("http-server-config.json"))?)
    }

    /// The ports worth trying for the API: the recorded one first, then the SDKs' list.
    pub fn candidate_ports(&self) -> Vec<u16> {
        let mut ports: Vec<u16> = self.api_port().into_iter().collect();
        ports.extend(FALLBACK_PORTS.iter().filter(|port| Some(**port) != self.api_port()));
        ports
    }

    /// Installed engines, selected ones first, then newest first within a name.
    pub fn engines(&self) -> Vec<Engine> {
        let preferences = self.json(&self.internal("backend-preferences-v2.json")).unwrap_or(Value::Null);
        let folders: Vec<String> = std::fs::read_dir(self.root().join("extensions/backends"))
            .map(|entries| entries.flatten().filter(|e| e.path().is_dir()).map(|e| e.file_name().to_string_lossy().into_owned()).collect())
            .unwrap_or_default();
        engines_from(&preferences, &folders)
    }

    /// The Hugging Face commit each model's files were downloaded at, keyed by
    /// lower-cased path within the models folder. Read from LM Studio's own
    /// record of its downloads, which it prunes as it sees fit: a model
    /// missing from here simply has no known revision.
    pub fn download_commits(&self) -> HashMap<String, Downloaded> {
        self.json(&self.internal("download-jobs-info.json")).map(|jobs| commits_from_jobs(&jobs)).unwrap_or_default()
    }
}

/// What LM Studio recorded about a finished download of a model.
#[derive(Debug, Clone, PartialEq)]
pub struct Downloaded {
    /// The Hugging Face commit the files were fetched from.
    pub commit: String,
    pub completed: SystemTime,
}

impl Downloaded {
    /// Whether the record still describes files last changed at `changed`.
    /// Files changed after the download (copied over by hand, or fetched
    /// again by something else) are no longer known to be that commit.
    pub fn describes(&self, changed: SystemTime) -> bool {
        // LM Studio moves the last file into place around the moment it notes the time.
        const SLACK: Duration = Duration::from_secs(60);
        changed <= self.completed + SLACK
    }
}

fn port_in(value: &Value) -> Option<u16> {
    value.get("port")?.as_u64().and_then(|port| u16::try_from(port).ok()).filter(|port| *port > 0)
}

fn settings_from(file: SettingsFile, home: &Path) -> Settings {
    let context = file.default_context_length.unwrap_or_default();
    // A fixed number only counts when the setting says it is the one in force.
    let fixed = if context.r#type == "custom" || context.r#type.is_empty() { context.value.filter(|v| *v > 0) } else { None };
    Settings {
        models_dir: file.downloads_folder.filter(|path| path.is_absolute()).unwrap_or_else(|| home.join("models")),
        default_context: fixed,
        default_context_mode: context.r#type,
        jit_ttl_seconds: file.developer.jit_model_ttl.filter(|ttl| ttl.enabled && ttl.ttl_seconds > 0).map(|ttl| ttl.ttl_seconds),
        guardrails: file.model_loading_guardrails.map(|g| g.mode).unwrap_or_default(),
    }
}

/// 'llama.cpp-mac-arm64-apple-metal-advsimd-2.86.1' -> ('llama.cpp', 'arm64-apple-metal-advsimd', '2.86.1').
/// The part in the middle is what the engine was built for. On a Mac it is the
/// same for every engine; elsewhere one engine comes in several builds
/// ('x86_64-nvidia-cuda-avx2', 'x86_64-vulkan-avx2', 'x86_64-avx2').
fn split_engine_folder(folder: &str) -> Option<(String, String, String)> {
    let (rest, version) = folder.rsplit_once('-')?;
    if !version.chars().next()?.is_ascii_digit() {
        return None;
    }
    let (name, built_for) = rest.split_once("-mac-").or_else(|| rest.split_once("-linux-")).or_else(|| rest.split_once("-win-")).unwrap_or((rest, ""));
    Some((name.to_string(), built_for.to_string(), version.to_string()))
}

/// What sets each build apart: its words that the others do not all share.
/// The build with nothing of its own is the plain one, for the processor.
fn kinds_of(built_for: &[&str]) -> Vec<String> {
    let words = |text: &str| text.split('-').filter(|word| !word.is_empty()).map(String::from).collect::<Vec<_>>();
    let shared = |word: &String| built_for.iter().all(|other| words(other).contains(word));
    let own: Vec<String> = built_for.iter().map(|text| words(text).into_iter().filter(|word| !shared(word)).collect::<Vec<_>>().join("-")).collect();
    let differ = own.iter().any(|kind| !kind.is_empty());
    own.into_iter().map(|kind| if differ && kind.is_empty() { "cpu".to_string() } else { kind }).collect()
}

fn version_key(version: &str) -> Vec<u64> {
    version.split(['.', '-', '+']).map(|part| part.parse().unwrap_or(0)).collect()
}

/// Combine the engine folders with `backend-preferences-v2.json`, which maps a
/// model format to the engine chosen for it and each engine to its chosen version.
fn engines_from(preferences: &Value, folders: &[String]) -> Vec<Engine> {
    // (folder of the selected engine version, the format it is selected for)
    let selected: Vec<(String, &String)> = preferences
        .get("formatDefaults")
        .and_then(Value::as_object)
        .into_iter()
        .flatten()
        .filter_map(|(format, engine)| {
            let engine = engine.as_str()?;
            let version = preferences.get("versions")?.get(engine)?.as_str()?;
            Some((format!("{engine}-{version}"), format))
        })
        .collect();
    let parts: Vec<(&String, (String, String, String))> = folders.iter().filter_map(|folder| Some((folder, split_engine_folder(folder)?))).collect();
    let kinds = kinds_of(&parts.iter().map(|(_, (_, built_for, _))| built_for.as_str()).collect::<Vec<_>>());
    let mut engines: Vec<Engine> = parts
        .into_iter()
        .zip(kinds)
        .map(|((folder, (name, _, version)), kind)| {
            let selected_for = selected.iter().find(|(chosen, _)| chosen == folder).map(|(_, format)| (*format).clone()).unwrap_or_default();
            Engine { name, version, kind, selected_for }
        })
        .collect();
    engines.sort_by(|a, b| {
        let unselected = |engine: &Engine| engine.selected_for.is_empty();
        unselected(a).cmp(&unselected(b)).then_with(|| a.name.cmp(&b.name)).then_with(|| version_key(&b.version).cmp(&version_key(&a.version))).then_with(|| a.kind.cmp(&b.kind))
    });
    engines
}

/// Each finished download job lists the URLs it fetched, which say what was
/// fetched and from which commit:
/// `https://huggingface.co/<owner>/<repo>/resolve/<commit>/<file>`.
/// The answer is keyed both ways LM Studio stores a model: by the file
/// (`<owner>/<repo>/<file>`, a GGUF) and by the repository (an MLX folder).
/// The URLs are used, not the job's name for the model, because a download
/// from LM Studio's catalog is recorded under the catalog's name. Later jobs win.
fn commits_from_jobs(jobs: &Value) -> HashMap<String, Downloaded> {
    let mut commits = HashMap::new();
    for job in jobs.get("jobs").and_then(Value::as_array).into_iter().flatten() {
        let completed = job.pointer("/jobState/completedTimestamp").and_then(Value::as_u64).map(|ms| UNIX_EPOCH + Duration::from_millis(ms));
        let (Some("completed"), Some(completed)) = (job.pointer("/jobState/type").and_then(Value::as_str), completed) else {
            continue;
        };
        for task in job.get("tasks").and_then(Value::as_array).into_iter().flatten() {
            let Some((repo, commit, file)) = task.pointer("/request/url").and_then(Value::as_str).and_then(hugging_face_file) else {
                continue;
            };
            let record = Downloaded { commit: commit.to_string(), completed };
            commits.insert(format!("{repo}/{file}").to_lowercase(), record.clone());
            commits.insert(repo.to_lowercase(), record);
        }
    }
    commits
}

/// The repository, commit and file a Hugging Face download URL names; `None`
/// for any other URL, and for one that names a branch instead of a commit.
fn hugging_face_file(url: &str) -> Option<(&str, &str, &str)> {
    let path = url.strip_prefix("https://huggingface.co/")?;
    let path = path.split_once('?').map_or(path, |(path, _query)| path);
    let (repo, rest) = path.split_once("/resolve/")?;
    let (commit, file) = rest.split_once('/')?;
    let is_commit = commit.len() == 40 && commit.chars().all(|c| c.is_ascii_hexdigit());
    (is_commit && repo.split('/').count() == 2 && !file.is_empty()).then_some((repo, commit, file))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn settings_keep_only_what_is_needed() {
        let text = r#"{
            "downloadsFolder": "/Volumes/Big/models",
            "hfDownloadToken": "hf_not_a_real_token",
            "defaultContextLength": {"type": "custom", "value": 32000},
            "developer": {"jitModelTTL": {"enabled": true, "ttlSeconds": 3600}},
            "modelLoadingGuardrails": {"mode": "off"}
        }"#;
        let file: SettingsFile = serde_json::from_str(text).unwrap();
        let settings = settings_from(file, Path::new("/Users/x/.lmstudio"));
        assert_eq!(settings.models_dir, PathBuf::from("/Volumes/Big/models"));
        assert_eq!(settings.default_context, Some(32000));
        assert_eq!(settings.jit_ttl_seconds, Some(3600));
        assert_eq!(settings.guardrails, "off");
        // Nothing of the token survives parsing.
        assert!(!format!("{settings:?}").contains("hf_not"));
    }

    #[test]
    fn settings_fall_back_when_absent() {
        let settings = settings_from(SettingsFile::default(), Path::new("/Users/x/.lmstudio"));
        assert_eq!(settings.models_dir, PathBuf::from("/Users/x/.lmstudio/models"));
        assert_eq!(settings.default_context, None);
        assert_eq!(settings.jit_ttl_seconds, None);

        let file: SettingsFile = serde_json::from_str(r#"{"defaultContextLength": {"type": "max", "value": 4096}}"#).unwrap();
        let settings = settings_from(file, Path::new("/h"));
        assert_eq!((settings.default_context, settings.default_context_mode.as_str()), (None, "max"));
    }

    #[test]
    fn ports_from_files() {
        let dir = tempfile::tempdir().unwrap();
        let home = Home::at(dir.path());
        assert_eq!(home.api_port(), None);
        assert_eq!(home.candidate_ports(), FALLBACK_PORTS.to_vec());
        std::fs::create_dir_all(dir.path().join(".internal")).unwrap();
        std::fs::write(dir.path().join(".internal/http-server.json"), r#"{"host":"127.0.0.1","pid":2321,"port":52993}"#).unwrap();
        std::fs::write(dir.path().join(".internal/http-server-config.json"), r#"{"port":1235,"cors":false}"#).unwrap();
        assert_eq!((home.api_port(), home.server_port()), (Some(52993), Some(1235)));
        assert_eq!(home.candidate_ports(), vec![52993, 41343, 16141, 39414, 22931]);
    }

    #[test]
    fn engines_with_selection() {
        let preferences = json!({
            "formatDefaults": {"gguf": "llama.cpp-mac-arm64-apple-metal-advsimd", "safetensors": "mlx-llm-mac-arm64-apple-metal-advsimd"},
            "versions": {"llama.cpp-mac-arm64-apple-metal-advsimd": "2.86.1", "mlx-llm-mac-arm64-apple-metal-advsimd": "1.16.0"}
        });
        let folders: Vec<String> = [
            "omlx-mac-arm64-apple-metal-advsimd-0.8.0",
            "llama.cpp-mac-arm64-apple-metal-advsimd-2.86.0",
            "llama.cpp-mac-arm64-apple-metal-advsimd-2.86.1",
            "mlx-llm-mac-arm64-apple-metal-advsimd-1.16.0",
            "mlx-llm-mac-arm64-apple-metal-advsimd-1.9.2",
            "vendor",
        ]
        .map(String::from)
        .to_vec();
        let engines = engines_from(&preferences, &folders);
        let brief: Vec<(&str, &str, &str)> = engines.iter().map(|e| (e.name.as_str(), e.version.as_str(), e.selected_for.as_str())).collect();
        assert_eq!(
            brief,
            vec![
                ("llama.cpp", "2.86.1", "gguf"),
                ("mlx-llm", "1.16.0", "safetensors"),
                ("llama.cpp", "2.86.0", ""),
                ("mlx-llm", "1.9.2", ""),
                ("omlx", "0.8.0", ""),
            ]
        );
    }

    #[test]
    fn builds_of_one_engine_are_told_apart() {
        // Off a Mac, LM Studio installs one engine built several ways.
        let preferences = json!({
            "formatDefaults": {"gguf": "llama.cpp-linux-x86_64-nvidia-cuda-avx2"},
            "versions": {"llama.cpp-linux-x86_64-nvidia-cuda-avx2": "2.86.1"}
        });
        let folders: Vec<String> = ["llama.cpp-linux-x86_64-avx2-2.86.1", "llama.cpp-linux-x86_64-nvidia-cuda-avx2-2.86.1", "llama.cpp-linux-x86_64-vulkan-avx2-2.86.1", "vendor"].map(String::from).to_vec();
        let engines = engines_from(&preferences, &folders);
        let brief: Vec<(String, &str)> = engines.iter().map(|e| (e.label(), e.selected_for.as_str())).collect();
        assert_eq!(brief, vec![("llama.cpp 2.86.1 (nvidia-cuda)".to_string(), "gguf"), ("llama.cpp 2.86.1 (cpu)".to_string(), ""), ("llama.cpp 2.86.1 (vulkan)".to_string(), "")]);
    }

    #[test]
    fn commits_of_completed_downloads() {
        let commit = "a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3";
        let done = json!({"type": "completed", "completedTimestamp": 1796839798324u64});
        let jobs = json!({"jobs": [
            {"jobIdentifier": "modelDownload:huggingface:mlx-community/Tiny-4bit:mlx-community/Tiny-4bit", "jobState": done,
             "tasks": [{"request": {"url": format!("https://huggingface.co/mlx-community/Tiny-4bit/resolve/{commit}/config.json?download=true")}}]},
            {"fullIndexedModelIdentifier": "Org/Repo-GGUF/m-Q4_K_M.gguf", "jobState": done,
             "tasks": [{"request": {"url": format!("https://huggingface.co/Org/Repo-GGUF/resolve/{commit}/m-Q4_K_M.gguf")}}]},
            // A download from LM Studio's catalog: named after the catalog entry, and its first file is the entry itself.
            {"jobIdentifier": "resolvedArtifactDownload:liquid:lfm2-350m:1:W10", "fullIndexedModelIdentifier": "liquid/lfm2-350m", "jobState": done,
             "tasks": [{"request": {"url": "https://lmstudio.ai/api/v1/artifacts/liquid/lfm2-350m/revision/1?action=tarball"}},
                       {"request": {"url": format!("https://huggingface.co/LiquidAI/LFM2-350M-GGUF/resolve/{commit}/LFM2-350M-Q4_0.gguf?download=true")}}]},
            {"fullIndexedModelIdentifier": "Org/Other/x.gguf", "jobState": {"type": "canceled"},
             "tasks": [{"request": {"url": format!("https://huggingface.co/Org/Other/resolve/{commit}/x.gguf")}}]},
            {"fullIndexedModelIdentifier": "Org/Branch/x.gguf", "jobState": done,
             "tasks": [{"request": {"url": "https://huggingface.co/Org/Branch/resolve/main/x.gguf"}}]},
            // Without the time it finished, there is no telling whether the files are still those.
            {"fullIndexedModelIdentifier": "Org/Undated/x.gguf", "jobState": {"type": "completed"},
             "tasks": [{"request": {"url": format!("https://huggingface.co/Org/Undated/resolve/{commit}/x.gguf")}}]}
        ]});
        let commits = commits_from_jobs(&jobs);
        let completed = UNIX_EPOCH + Duration::from_millis(1796839798324);
        let record = Downloaded { commit: commit.to_string(), completed };
        for known in ["mlx-community/tiny-4bit", "org/repo-gguf/m-q4_k_m.gguf", "liquidai/lfm2-350m-gguf/lfm2-350m-q4_0.gguf"] {
            assert_eq!(commits.get(known), Some(&record), "{known}");
        }
        assert!(!commits.keys().any(|key| key.starts_with("org/other") || key.starts_with("org/branch") || key.starts_with("org/undated") || key.starts_with("liquid/")));
        assert!(record.describes(completed - Duration::from_secs(20)) && record.describes(completed + Duration::from_secs(5)));
        assert!(!record.describes(completed + Duration::from_secs(3600)));
    }
}
