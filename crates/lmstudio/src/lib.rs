//! llmpull's adapter for LM Studio.
//!
//! LM Studio is talked to over the WebSocket API its own SDKs use
//! ([`protocol`]): its REST API cannot cancel a download, list a repository's
//! files or say how they would fit. Its catalog is read from lmstudio.ai
//! ([`site`]). It has no way to delete a model and misjudges half-downloaded
//! ones, so the models folder is also read and tidied directly ([`files`]).

mod choose;
mod download;
mod files;
mod home;
mod protocol;
mod site;
mod updates;
mod wire;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use futures_util::future::join_all;
use serde_json::{Value, json};
use tokio::sync::{Semaphore, mpsc};
use tokio_util::sync::CancellationToken;

use llmpull_core::fmt::{human_bytes, human_context, human_duration};
use llmpull_core::hardware::disk_free;
use llmpull_core::{Build, Caps, Context, Error, Finding, Format, Health, Installed, Kind, LoadOptions, Loaded, ModelCard, Progress, Provider, Result, Runtime, Source, Status, UpdateState, hf};

use crate::choose::{Scope, Wanted};
use crate::home::{Downloaded, Home};
use crate::protocol::{ChannelEvent, Client};
use crate::site::{Entry, Family, Site};
use crate::wire::RepoOption;

const HOUR: Duration = Duration::from_secs(3600);
/// The catalog's front page changes a few times a week.
const CATALOG_TTL: Duration = Duration::from_secs(24 * 3600);
/// Which repositories make up a family, and which formats it comes in, change rarely.
const FAMILY_TTL: Duration = Duration::from_secs(24 * 3600);
const FORMATS_TTL: Duration = Duration::from_secs(7 * 24 * 3600);
/// A repository's files and how they fit: long enough to reopen a model
/// without waiting, short enough that a new upload shows up the same day.
const OPTIONS_TTL: Duration = HOUR;
/// Each question about a repository makes LM Studio ask Hugging Face; a
/// family is dozens of them.
const OPTIONS_AT_ONCE: usize = 6;
const UPDATE_CHECKS_AT_ONCE: usize = 4;

/// LM Studio on this Mac: the desktop app or its background service.
pub struct LmStudio {
    ctx: Context,
    home: Home,
    client: Client,
    site: Site,
    options_gate: Semaphore,
}

/// Run file work off the async threads: a models folder can be on a slow disk.
async fn blocking<T: Send + 'static>(work: impl FnOnce() -> T + Send + 'static) -> Result<T> {
    tokio::task::spawn_blocking(work).await.map_err(|error| Error::other(format!("a background task failed: {error}")))
}

fn options_key(repo: &str) -> String {
    format!("lmstudio-options-{}", repo.to_lowercase())
}

/// MLX first: on a Mac it is the format to prefer when a model has both.
fn formats_of(family: &Family) -> Vec<Format> {
    let sourced = |format: Format| family.entries.iter().any(|entry| entry.sources.iter().any(|(_, found)| *found == format));
    let from_sources: Vec<Format> = [Format::Mlx, Format::Gguf].into_iter().filter(|format| sourced(*format)).collect();
    if from_sources.is_empty() { family.formats.clone() } else { from_sources }
}

impl LmStudio {
    /// Nothing is read or contacted until the first call.
    pub fn new(ctx: Context) -> LmStudio {
        let home = Home::standard();
        LmStudio { client: Client::new(home.clone()), site: Site::new(ctx.clone()), ctx, home, options_gate: Semaphore::new(OPTIONS_AT_ONCE) }
    }

    /// Against a stand-in for LM Studio: its folder and port given, nothing looked for.
    #[cfg(test)]
    fn for_tests(ctx: Context, home_dir: &Path, port: u16) -> LmStudio {
        let home = Home::at(home_dir);
        LmStudio { client: Client::with_ports(home.clone(), vec![port]), site: Site::new(ctx.clone()), ctx, home, options_gate: Semaphore::new(OPTIONS_AT_ONCE) }
    }

    /// '0.4.31+1': the version and build, as LM Studio shows them.
    async fn version(&self) -> Result<String> {
        let answer = self.client.call_within("system", "version", None, Duration::from_secs(5)).await?;
        let version = answer.get("version").and_then(Value::as_str).unwrap_or("");
        Ok(match answer.get("build").and_then(Value::as_u64) {
            Some(build) if !version.is_empty() => format!("{version}+{build}"),
            _ => version.to_string(),
        })
    }

    /// What LM Studio offers to download from one Hugging Face repository,
    /// with its estimate of how each would run here.
    async fn repo_options(&self, repo: &str) -> Result<Vec<RepoOption>> {
        // LM Studio spells a repository's name in its answer as it was asked,
        // so an answer is only reused for the same spelling. (The spelling is
        // kept beside the answer because file names here ignore case.)
        if let Some((asked, options)) = self.ctx.cache.get::<(String, Vec<RepoOption>)>(&options_key(repo), OPTIONS_TTL)
            && asked == repo
        {
            return Ok(options);
        }
        let _turn = self.options_gate.acquire().await.map_err(|_| Error::other("the request queue was closed"))?;
        let answer = self.client.call("repository", "getModelDownloadOptions", Some(download::options_request(repo))).await.map_err(|error| download::explain_options_error(repo, error))?;
        let options = wire::options_from(&answer);
        self.ctx.cache.put(&options_key(repo), &(repo, &options));
        Ok(options)
    }

    async fn repo_builds(&self, repo: &str, entry: Option<&str>) -> Result<Vec<Build>> {
        Ok(self.repo_options(repo).await?.iter().map(|option| wire::build_from(option, &self.ctx.hw, entry)).collect())
    }

    /// Everything LM Studio offers for the given catalog entries. A
    /// repository LM Studio can't read is skipped, unless none can be read.
    async fn entry_builds(&self, entries: &[Entry]) -> Result<Vec<Build>> {
        let repositories: Vec<(&Entry, &str)> = entries.iter().flat_map(|entry| entry.sources.iter().map(move |(repo, _)| (entry, repo.as_str()))).collect();
        let answers = join_all(repositories.iter().map(|(entry, repo)| self.repo_builds(repo, Some(&entry.name)))).await;
        let mut builds = Vec::new();
        let mut first_failure = None;
        for answer in answers {
            match answer {
                Ok(found) => builds.extend(found),
                // LM Studio being away is not a property of one repository.
                Err(error @ Error::Unavailable(_)) => return Err(error),
                Err(error) => first_failure = first_failure.or(Some(error)),
            }
        }
        match first_failure {
            Some(error) if builds.is_empty() => Err(error),
            _ => {
                choose::settle_recommendations(&mut builds);
                Ok(builds)
            }
        }
    }

    /// A catalog family with its entries' repositories: from the cache while
    /// fresh, else lmstudio.ai, else a stale copy if the site can't be reached.
    async fn family(&self, id: &str) -> Result<Family> {
        let key = format!("lmstudio-family-{id}");
        if let Some(family) = self.ctx.cache.get::<Family>(&key, FAMILY_TTL) {
            return Ok(family);
        }
        match self.site.family(id).await {
            Ok(family) => {
                self.ctx.cache.put(&key, &family);
                self.ctx.cache.put(&format!("lmstudio-formats-{id}"), &formats_of(&family));
                Ok(family)
            }
            Err(error @ Error::NotFound(_)) => Err(error),
            Err(error) => self.ctx.cache.get_stale::<Family>(&key).ok_or(error),
        }
    }

    /// The repositories behind one catalog entry ('google/gemma-4-12b');
    /// `None` when lmstudio.ai has no such entry.
    async fn entry(&self, name: &str) -> Result<Option<Entry>> {
        let key = format!("lmstudio-entry-{name}");
        let sources = match self.ctx.cache.get::<Vec<(String, Format)>>(&key, FAMILY_TTL) {
            Some(sources) => sources,
            None => match self.site.sources(name).await {
                Ok(sources) => {
                    self.ctx.cache.put(&key, &sources);
                    sources
                }
                Err(Error::NotFound(_)) => return Ok(None),
                Err(error) => self.ctx.cache.get_stale(&key).ok_or(error)?,
            },
        };
        Ok((!sources.is_empty()).then(|| Entry { name: name.to_string(), sources, ..Entry::default() }))
    }

    /// The formats a catalog family comes in, for its card: known from an
    /// earlier look at the family, else read off its page (one request).
    /// Empty when the page doesn't say or can't be fetched: unknown, not an error.
    async fn family_formats(&self, id: &str) -> Vec<Format> {
        let key = format!("lmstudio-formats-{id}");
        if let Some(formats) = self.ctx.cache.get::<Vec<Format>>(&key, FORMATS_TTL) {
            return formats;
        }
        match self.site.family_page(id).await {
            Ok(family) => {
                self.ctx.cache.put(&key, &family.formats);
                family.formats
            }
            Err(_) => self.ctx.cache.get_stale(&key).unwrap_or_default(),
        }
    }

    /// A repository's name as the Hub spells it. LM Studio echoes a name as
    /// it was asked and stores the model under that, so a name typed in
    /// lower case would give a build, and later an installed model, that
    /// doesn't match the same repository found by browsing. Only all-lower-case
    /// names are looked up: one with capitals was copied from somewhere that knows.
    async fn hub_name(&self, repo: String) -> String {
        if repo != repo.to_lowercase() {
            return repo;
        }
        hf::repo(&self.ctx.http, &repo).await.map(|found| found.id).unwrap_or(repo)
    }

    /// Every loaded instance, with the path of its model and the namespace it lives in.
    async fn loaded(&self) -> Result<Vec<(String, &'static str, Loaded)>> {
        let mut instances = Vec::new();
        for namespace in ["llm", "embedding"] {
            let answer = self.client.call(namespace, "listLoaded", None).await?;
            for entry in answer.as_array().map(Vec::as_slice).unwrap_or(&[]) {
                if let Some((path, loaded)) = wire::loaded_from(entry) {
                    instances.push((path, namespace, loaded));
                }
            }
        }
        Ok(instances)
    }

    /// The entries of `system.listDownloadedModels` that are files on this
    /// Mac. One of LM Studio's catalog models is listed under the catalog's
    /// name and stands for the files of its variants, which are asked for.
    async fn listed(&self, models_dir: &Path) -> Result<Vec<Value>> {
        let listing = self.client.call("system", "listDownloadedModels", None).await?;
        let bundled_dir = self.home.bundled_dir();
        let on_disk = |entry: &Value| wire::installed_from(entry).is_some_and(|item| locate(models_dir, &bundled_dir, &item.id).is_some());
        let mut entries: Vec<Value> = Vec::new();
        for entry in listing.as_array().map(Vec::as_slice).unwrap_or(&[]) {
            // A model on another machine, reached over LM Link, is not installed here.
            if entry.get("deviceIdentifier").is_some_and(|device| !device.is_null()) {
                continue;
            }
            let model_key = entry.get("modelKey").and_then(Value::as_str).unwrap_or("");
            if on_disk(entry) {
                entries.push(entry.clone());
                continue;
            }
            if wire::variants_of(entry).is_empty() || model_key.is_empty() {
                // LM Studio takes a moment to notice that files are gone, and
                // lists a model just deleted for a second or so longer.
                continue;
            }
            let variants = match self.client.call("system", "listDownloadedModelVariants", Some(json!({"modelKey": model_key}))).await {
                Ok(Value::Array(variants)) => variants.into_iter().filter(|variant| on_disk(variant)).collect(),
                _ => Vec::new(),
            };
            if variants.is_empty() {
                // Better the catalog's name with nothing known about its files than a model left out.
                entries.push(entry.clone());
            } else {
                entries.extend(variants);
            }
        }
        Ok(entries)
    }

    fn check_runtime(&self, runtime: Runtime) -> Result<()> {
        if runtime == Runtime::LmStudio { Ok(()) } else { Err(Error::other(format!("{} models are not LM Studio's to manage", runtime.label()))) }
    }

    /// Where an installed model's files are, relative to the models folder,
    /// having made sure that is where they are.
    fn deletable(&self, item: &Installed, models_dir: &Path) -> Result<PathBuf> {
        self.check_runtime(item.runtime)?;
        let bundled = || Error::Unsupported(format!("{} ships with LM Studio and can't be deleted", item.name));
        if item.bundled {
            return Err(bundled());
        }
        match &item.path {
            Some(path) if path.starts_with(self.home.bundled_dir()) => Err(bundled()),
            Some(path) => files::relative_to(models_dir, path).ok_or_else(|| Error::other(format!("{} is not inside LM Studio's models folder ({}); llmpull won't delete it", path.display(), models_dir.display()))),
            None => Ok(PathBuf::from(&item.id)),
        }
    }

    async fn update_state(&self, item: &Installed) -> UpdateState {
        let Some(path) = item.path.clone().filter(|_| !item.bundled) else { return UpdateState::Unknown };
        // LM Studio stores a model under the name of the repository it came from.
        let Ok(repo) = hf::repo(&self.ctx.http, &wire::repo_of(&item.reference)).await else { return UpdateState::Unknown };
        if !item.revision.is_empty() && item.revision == repo.sha {
            return UpdateState::Current;
        }
        let whole_repository = item.format == Format::Mlx;
        let paths = if whole_repository { vec![path] } else { files::parts_present(&path) };
        let Ok(local) = blocking(move || updates::local_files(&paths)).await else { return UpdateState::Unknown };
        if local.is_empty() {
            return UpdateState::Unknown;
        }
        let comparison = updates::compare_sizes(&local, &repo, whole_repository);
        let mut differences = comparison.differences;
        if differences.is_empty() {
            // Same names and sizes: only the contents can still differ.
            for (file, published) in comparison.to_hash {
                match updates::file_sha256(&self.ctx.cache, &file).await {
                    Ok(sha256) if sha256.eq_ignore_ascii_case(&published) => {}
                    Ok(_) => differences.push(format!("{} has the same size but different contents", file.name)),
                    Err(_) => return UpdateState::Unknown,
                }
            }
        }
        updates::verdict(&differences, &repo)
    }
}

/// Where the model LM Studio lists as `relative` is: in the models folder,
/// or among the models that ship with LM Studio (the flag says which).
fn locate(models_dir: &Path, bundled_dir: &Path, relative: &str) -> Option<(PathBuf, bool)> {
    let exists = |path: &Path| path.symlink_metadata().is_ok();
    let relative = Path::new(relative);
    if relative.is_absolute() || relative.as_os_str().is_empty() {
        return None;
    }
    [(models_dir.join(relative), false), (bundled_dir.join(relative), true)].into_iter().find(|(path, _)| exists(path))
}

/// Add to a listed model what only the disk knows.
fn inspect(mut item: Installed, models_dir: &Path, bundled_dir: &Path, commits: &HashMap<String, Downloaded>) -> Installed {
    match locate(models_dir, bundled_dir, &item.id) {
        Some((path, bundled)) => {
            item.health = files::health(&path, item.format);
            let changed = files::newest_change(&path);
            if let (Some(record), Some(changed)) = (commits.get(&item.id.to_lowercase()), changed)
                && record.describes(changed)
            {
                item.revision = record.commit.clone();
            }
            item.modified = changed.map(DateTime::<Utc>::from);
            item.bundled = bundled;
            item.path = Some(path);
        }
        // Listed, but not where LM Studio's own files are: nothing to check.
        None => item.health = Health::Unknown,
    }
    item
}

#[async_trait]
impl Provider for LmStudio {
    fn runtime(&self) -> Runtime {
        Runtime::LmStudio
    }

    fn caps(&self) -> Caps {
        // A stopped download starts over: LM Studio throws away the file it was
        // fetching, and llmpull removes the finished ones so that no half model is
        // left for LM Studio to list. (A download that fails is resumed, by the
        // retries inside `download`.)
        Caps { resumes: false, loads: true, no_load_reason: String::new() }
    }

    async fn status(&self) -> Status {
        let installed = self.home.exists();
        let models_dir = installed.then(|| self.home.models_dir());
        match self.version().await {
            Ok(version) => Status { running: true, version, detail: self.client.address().unwrap_or_default(), models_dir },
            Err(_) if !installed => Status { running: false, version: String::new(), detail: format!("LM Studio isn't installed (no {})", self.home.root().display()), models_dir },
            Err(error) => Status { running: false, version: String::new(), detail: error.to_string(), models_dir },
        }
    }

    async fn info(&self) -> Vec<(String, String)> {
        let mut rows: Vec<(String, String)> = Vec::new();
        let mut row = |label: &str, value: String| rows.push((label.to_string(), value));
        if !self.home.exists() {
            row("LM Studio", format!("not installed (no {})", self.home.root().display()));
            return rows;
        }
        match self.version().await {
            Ok(version) => {
                let details = self.client.call_within("system", "info", None, Duration::from_secs(5)).await.unwrap_or(Value::Null);
                let kind = match details.get("isDaemon").and_then(Value::as_bool) {
                    Some(true) => "background service (llmster)",
                    Some(false) => "desktop app",
                    None => "running",
                };
                row("LM Studio", format!("{kind} {version}"));
                let pid = details.get("pid").and_then(Value::as_u64).map(|pid| format!(" (pid {pid})")).unwrap_or_default();
                row("API", format!("{}{pid}", self.client.address().unwrap_or_default()));
            }
            Err(error) => row("LM Studio", format!("not running: {error}")),
        }
        if let Some(port) = self.home.server_port() {
            row("Local server port", format!("{port} (OpenAI-compatible API, when switched on)"));
        }

        let settings = self.home.settings();
        let free = disk_free(&settings.models_dir);
        row("Models folder", format!("{} ({} free)", settings.models_dir.display(), human_bytes(free)));
        row(
            "Default context length",
            match (settings.default_context, settings.default_context_mode.as_str()) {
                (Some(tokens), _) => format!("{tokens} tokens ({})", human_context(tokens)),
                (None, "") => "LM Studio's own default".to_string(),
                (None, mode) => format!("{mode} (decided per model)"),
            },
        );
        row(
            "Idle unload",
            match settings.jit_ttl_seconds {
                Some(seconds) => format!("models loaded on demand are unloaded after {} idle", human_duration(Some(seconds as f64))),
                None => "off".to_string(),
            },
        );
        if !settings.guardrails.is_empty() {
            row("Load guardrails", settings.guardrails.clone());
        }

        let engines = self.home.engines();
        let format_label = |format: &str| match format {
            "gguf" => "GGUF".to_string(),
            "safetensors" => "MLX".to_string(),
            other => other.to_uppercase(),
        };
        for engine in engines.iter().filter(|engine| !engine.selected_for.is_empty()) {
            row(&format!("{} engine", format_label(&engine.selected_for)), format!("{} {}", engine.name, engine.version));
        }
        let others: Vec<String> = engines.iter().filter(|engine| engine.selected_for.is_empty()).map(|engine| format!("{} {}", engine.name, engine.version)).collect();
        if !others.is_empty() {
            row("Other engines installed", others.join(", "));
        }
        rows
    }

    async fn installed(&self) -> Result<Vec<Installed>> {
        let models_dir = self.home.models_dir();
        let entries = self.listed(&models_dir).await?;
        let mut loaded = self.loaded().await?;
        let (home, bundled_dir) = (self.home.clone(), self.home.bundled_dir());
        let mut items = blocking(move || {
            let commits = home.download_commits();
            let mut items: Vec<Installed> = Vec::new();
            for item in entries.iter().filter_map(wire::installed_from) {
                if !items.iter().any(|known| known.id.eq_ignore_ascii_case(&item.id)) {
                    items.push(inspect(item, &models_dir, &bundled_dir, &commits));
                }
            }
            items
        })
        .await?;
        for item in &mut items {
            let (own, others): (Vec<_>, Vec<_>) = loaded.into_iter().partition(|(path, _, _)| path.eq_ignore_ascii_case(&item.id));
            item.loaded = own.into_iter().map(|(_, _, instance)| instance).collect();
            loaded = others;
        }
        items.sort_by_key(|item| item.name.to_lowercase());
        Ok(items)
    }

    async fn catalog(&self, refresh: bool) -> Result<Vec<ModelCard>> {
        const KEY: &str = "lmstudio-catalog";
        if !refresh && let Some(cards) = self.ctx.cache.get::<Vec<ModelCard>>(KEY, CATALOG_TTL) {
            return Ok(cards);
        }
        let mut cards = match self.site.catalog().await {
            Ok(cards) => cards,
            Err(error) => return self.ctx.cache.get_stale(KEY).ok_or(error),
        };
        // The front page doesn't say which formats a family comes in; its own page does.
        let formats = join_all(cards.iter().map(|card| async { if card.cloud_only { Vec::new() } else { self.family_formats(&card.id).await } })).await;
        for (card, formats) in cards.iter_mut().zip(formats) {
            card.formats = formats;
        }
        self.ctx.cache.put(KEY, &cards);
        Ok(cards)
    }

    async fn builds(&self, card: &ModelCard) -> Result<Vec<Build>> {
        match card.source {
            Source::LmStudio if card.cloud_only => Ok(Vec::new()),
            Source::LmStudio => self.entry_builds(&self.family(&card.id).await?.entries).await,
            Source::HuggingFace => self.repo_builds(&card.id, None).await,
            // Ollama's library is Ollama's own storage format; LM Studio can't use it.
            Source::Ollama | Source::OllamaCommunity => Ok(Vec::new()),
        }
    }

    async fn resolve(&self, reference: &str, quant: Option<&str>) -> Result<Build> {
        let (wanted, typed_quant) = choose::parse_reference(reference)?;
        let quant = quant.map(str::trim).filter(|quant| !quant.is_empty()).map(String::from).or(typed_quant);
        let (what, builds) = match wanted {
            Wanted::File { reference } => {
                let repo = self.hub_name(wire::repo_of(&reference)).await;
                let builds = self.repo_builds(&repo, None).await?;
                return builds.into_iter().find(|build| build.reference.eq_ignore_ascii_case(&reference)).ok_or_else(|| Error::NotFound(format!("LM Studio doesn't offer {reference}")));
            }
            Wanted::Family { id, size } => {
                let family = self.family(&id).await?;
                let entries: Vec<Entry> = family.entries.into_iter().filter(|entry| size.is_empty() || llmpull_core::quant::params_from_name(entry.short_name()) == size).collect();
                if entries.is_empty() {
                    let what = if size.is_empty() { format!("the catalog family {id}") } else { format!("{id} in size {size}") };
                    return Err(Error::NotFound(format!("lmstudio.ai lists nothing to download for {what}")));
                }
                (id, self.entry_builds(&entries).await?)
            }
            Wanted::Pair { id, scope } => {
                // Catalog entries are all lower-case; a name with capitals can only be a repository.
                let may_be_entry = scope != Scope::Hub && (scope == Scope::Catalog || id == id.to_lowercase());
                let entry = if !may_be_entry {
                    None
                } else {
                    match self.entry(&id.to_lowercase()).await {
                        Ok(entry) => entry,
                        Err(error) if scope == Scope::Catalog => return Err(error),
                        // lmstudio.ai can't be asked: the name may still be a repository.
                        Err(_) => None,
                    }
                };
                match (entry, scope) {
                    (Some(entry), _) => (entry.name.clone(), self.entry_builds(&[entry]).await?),
                    (None, Scope::Catalog) => return Err(Error::NotFound(format!("{id} is not in LM Studio's catalog"))),
                    (None, _) => {
                        let id = self.hub_name(id).await;
                        let builds = self.repo_builds(&id, None).await?;
                        (id, builds)
                    }
                }
            }
        };
        choose::best(&builds, quant.as_deref()).cloned().ok_or_else(|| choose::why_nothing(&what, &builds, quant.as_deref()))
    }

    async fn download(&self, build: &Build, progress: mpsc::Sender<Progress>, cancel: CancellationToken) -> Result<()> {
        self.check_runtime(build.runtime)?;
        let models_dir = self.home.models_dir();
        download::run(&self.client, &models_dir, &build.reference, build.format, &progress, &cancel, &download::Retries::default()).await
    }

    async fn delete(&self, item: &Installed) -> Result<()> {
        let models_dir = self.home.models_dir();
        let relative = self.deletable(item, &models_dir)?;
        // Checked before anything is unloaded: a model that can't be deleted stays as it was.
        files::model_files(&models_dir, &relative)?;
        match self.unload(item).await {
            // Not running means nothing is loaded.
            Ok(()) | Err(Error::Unavailable(_)) => {}
            Err(error) => return Err(error),
        }
        blocking(move || files::delete_model(&models_dir, &relative)).await??;
        Ok(())
    }

    async fn load(&self, item: &Installed, options: &LoadOptions) -> Result<()> {
        self.check_runtime(item.runtime)?;
        // LM Studio keeps language models and embedding models in separate namespaces.
        let namespace = if item.kind == Kind::Embedding { "embedding" } else { "llm" };
        // A model from LM Studio's catalog is loaded by the catalog's key, to get the settings the catalog gives it.
        let listed = self.listed(&self.home.models_dir()).await?;
        let key = listed.iter().find(|entry| wire::files_path(entry).eq_ignore_ascii_case(&item.id)).and_then(wire::catalog_key).unwrap_or(&item.id);
        let mut request = json!({"modelKey": key, "loadConfigStack": {"layers": []}});
        if let Some(tokens) = options.context {
            // The same layer LM Studio's SDKs put a caller's settings in.
            let field = json!({"key": format!("{namespace}.load.contextLength"), "value": tokens});
            request["loadConfigStack"]["layers"] = json!([{"layerName": "apiOverride", "config": {"fields": [field]}}]);
        }
        if let Some(seconds) = options.ttl_seconds {
            request["ttlMs"] = json!(seconds.saturating_mul(1000));
        }
        let mut channel = self.client.channel(namespace, "loadModel", request).await?;
        let mut succeeded = false;
        loop {
            match channel.next().await {
                ChannelEvent::Packet(packet) => succeeded |= packet.get("type").and_then(Value::as_str) == Some("success"),
                ChannelEvent::Closed if succeeded => return Ok(()),
                ChannelEvent::Closed => return Err(Error::Remote(format!("LM Studio stopped loading {} without saying why", item.name))),
                ChannelEvent::Failed(text) => return Err(Error::Remote(text)),
                ChannelEvent::Lost => return Err(Error::Unavailable(format!("Lost the connection to LM Studio while it was loading {}.", item.name))),
            }
        }
    }

    async fn unload(&self, item: &Installed) -> Result<()> {
        self.check_runtime(item.runtime)?;
        for (path, namespace, instance) in self.loaded().await? {
            if path.eq_ignore_ascii_case(&item.id) {
                self.client.call(namespace, "unloadModel", Some(json!({"identifier": instance.instance}))).await?;
            }
        }
        Ok(())
    }

    async fn updates(&self, items: &[Installed]) -> Result<Vec<(String, UpdateState)>> {
        let gate = Semaphore::new(UPDATE_CHECKS_AT_ONCE);
        let checks = items.iter().filter(|item| item.runtime == Runtime::LmStudio).map(|item| async {
            let _turn = gate.acquire().await;
            (item.id.clone(), self.update_state(item).await)
        });
        Ok(join_all(checks).await)
    }

    async fn doctor(&self) -> Result<Vec<Finding>> {
        let models_dir = self.home.models_dir();
        blocking(move || files::scan(&models_dir, SystemTime::now())).await
    }

    async fn fix(&self, finding: &Finding) -> Result<()> {
        self.check_runtime(finding.runtime)?;
        let (models_dir, finding) = (self.home.models_dir(), finding.clone());
        blocking(move || files::fix(&models_dir, &finding, SystemTime::now())).await?
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::testing::*;
    use llmpull_core::hardware::Hardware;
    use llmpull_core::store::Cache;
    use llmpull_core::{Fit, Severity};

    const MLX: &str = "mlx-community/Tiny-4bit";
    const GGUF_REPO: &str = "org/Model-3B-GGUF";
    const ZED: &str = "Org/Zed-1B-GGUF/Zed-1B-Q4_0.gguf";

    /// A stand-in LM Studio with one MLX model installed and loaded, and one
    /// bundled embedding model, in a home folder of its own.
    struct World {
        dir: tempfile::TempDir,
        fake: FakeLmStudio,
        lmstudio: LmStudio,
    }

    fn listing() -> Value {
        json!([
            {"type": "llm", "modelKey": "tiny", "format": "safetensors", "displayName": "Tiny", "publisher": "mlx-community", "path": MLX,
             "indexedModelIdentifier": MLX, "sizeBytes": 1000, "paramsString": "1B", "architecture": "qwen2", "deviceIdentifier": null,
             "quantization": {"name": "4bit", "bits": 4}, "trainedForToolUse": true, "maxContextLength": 32768},
            {"type": "embedding", "modelKey": "text-embedding-nomic", "format": "gguf", "displayName": "Nomic Embed", "publisher": "nomic-ai",
             "path": "nomic-ai/nomic-GGUF/nomic.Q4_K_M.gguf", "indexedModelIdentifier": "nomic-ai/nomic-GGUF/nomic.Q4_K_M.gguf", "sizeBytes": 80,
             "deviceIdentifier": null, "quantization": {"name": "Q4_K_M", "bits": 4}, "maxContextLength": 2048},
            // Downloaded from LM Studio's catalog: listed under the catalog's name, its file found through its variants.
            {"type": "llm", "modelKey": "maker/zed", "format": "gguf", "displayName": "Zed", "path": "maker/zed", "indexedModelIdentifier": "maker/zed",
             "deviceIdentifier": null, "variants": ["maker/zed@q4_0"], "selectedVariant": "maker/zed@q4_0"},
            {"type": "llm", "modelKey": "gone", "format": "gguf", "displayName": "Just deleted", "path": "gone/Model-GGUF/gone.gguf",
             "indexedModelIdentifier": "gone/Model-GGUF/gone.gguf", "deviceIdentifier": null},
            {"type": "llm", "modelKey": "remote", "format": "gguf", "displayName": "On another Mac", "path": "far/away/model.gguf",
             "indexedModelIdentifier": "far/away/model.gguf", "deviceIdentifier": "device-123"}
        ])
    }

    fn answers() -> Answer {
        Box::new(|namespace, endpoint, parameter| match (namespace, endpoint) {
            ("system", "version") => Some(Ok(json!({"version": "9.9.9", "build": 2}))),
            ("system", "info") => Some(Ok(json!({"pid": 4242, "isDaemon": true, "version": "9.9.9+2"}))),
            ("system", "listDownloadedModels") => Some(Ok(listing())),
            ("system", "listDownloadedModelVariants") => Some(Ok(json!([
                {"type": "llm", "modelKey": "maker/zed@q4_0", "format": "gguf", "displayName": "Zed", "path": "maker/zed", "sizeBytes": 8,
                 "indexedModelIdentifier": format!("maker/zed@{ZED}"), "deviceIdentifier": null, "quantization": {"name": "Q4_0", "bits": 4}}
            ]))),
            ("llm", "listLoaded") => Some(Ok(json!([{"path": MLX, "indexedModelIdentifier": MLX, "identifier": "tiny", "contextLength": 4096, "ttlMs": null}]))),
            ("embedding", "listLoaded") => Some(Ok(json!([]))),
            ("llm", "unloadModel") => Some(Ok(Value::Null)),
            ("repository", "getModelDownloadOptions") => {
                let repo = parameter["modelSearchResultIdentifier"]["identifier"].as_str().unwrap_or("");
                let option = |identifier: String, quant: &str, size: u64, fit: &str, recommended: bool, kind: &str| {
                    json!({"quantization": quant, "sizeBytes": size, "fitEstimation": fit, "recommended": recommended, "downloadIdentifier": "t",
                           "indexedModelIdentifier": identifier, "compatibilityType": kind})
                };
                if repo.eq_ignore_ascii_case(GGUF_REPO) {
                    Some(Ok(json!({"results": [
                        option(format!("{GGUF_REPO}/Model-3B-Q4_K_M.gguf"), "Q4_K_M", 2_000_000_000, "fullGPUOffload", false, "gguf"),
                        option(format!("{GGUF_REPO}/Model-3B-Q8_0.gguf"), "Q8_0", 3_400_000_000, "fullGPUOffload", true, "gguf"),
                        option(format!("{GGUF_REPO}/Model-3B-F16.gguf"), "FP16", 90_000_000_000, "willNotFit", false, "gguf"),
                    ]})))
                } else if repo.eq_ignore_ascii_case(MLX) {
                    Some(Ok(json!({"results": [option(MLX.to_string(), "4bit", 1000, "fullGPUOffload", true, "safetensors")]})))
                } else {
                    Some(Err(format!("Invalid username or password.. URL: https://huggingface.co/api/models/{repo}/revision/main")))
                }
            }
            _ => None,
        })
    }

    async fn world() -> World {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path().join("lmstudio");
        let write = |relative: &str, contents: &[u8]| {
            let path = home.join(relative);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, contents).unwrap();
        };
        write("settings.json", br#"{"defaultContextLength": {"type": "custom", "value": 8192}, "hfDownloadToken": "hf_not_a_real_token"}"#);
        write(".internal/http-server-config.json", br#"{"port": 1235}"#);
        write(".internal/bundled-models/nomic-ai/nomic-GGUF/nomic.Q4_K_M.gguf", b"GGUFdata");
        write(".internal/backend-preferences-v2.json", br#"{"formatDefaults": {"safetensors": "mlx-llm-mac-arm64-apple-metal-advsimd"}, "versions": {"mlx-llm-mac-arm64-apple-metal-advsimd": "1.16.0"}}"#);
        write("extensions/backends/mlx-llm-mac-arm64-apple-metal-advsimd-1.16.0/manifest.json", b"{}");
        write("extensions/backends/omlx-mac-arm64-apple-metal-advsimd-0.8.0/manifest.json", b"{}");
        write("models/mlx-community/Tiny-4bit/config.json", b"{}");
        write("models/mlx-community/Tiny-4bit/model.safetensors", b"weights");
        write(&format!("models/{ZED}"), b"GGUFdata");
        let fake = FakeLmStudio::start(answers(), Box::new(|namespace, endpoint, request| {
            // Like LM Studio, by a model's path or key; the catalog's model only by its catalog key here, to see that it is used.
            let known = [MLX, "maker/zed@q4_0"].contains(&request["modelKey"].as_str().unwrap_or(""));
            (namespace == "llm" && endpoint == "loadModel" && known).then(|| ChannelScript { packets: vec![json!({"type": "progress", "progress": 0.5}), json!({"type": "success", "info": {}})], pause: Duration::from_millis(1), error: None })
        }))
        .await;
        let hw = Hardware { chip: "Test".into(), ram: 64 << 30, metal_budget: 52 << 30, ..Hardware::default() };
        let ctx = Context::with(Cache::new(dir.path().join("cache")), hw).unwrap();
        let lmstudio = LmStudio::for_tests(ctx, &home, fake.port);
        World { dir, fake, lmstudio }
    }

    impl World {
        fn models(&self) -> PathBuf {
            self.dir.path().join("lmstudio/models")
        }
    }

    #[tokio::test]
    async fn status_and_info() {
        let w = world().await;
        let status = w.lmstudio.status().await;
        assert_eq!((status.running, status.version.as_str()), (true, "9.9.9+2"));
        assert_eq!(status.detail, format!("127.0.0.1:{}", w.fake.port));
        assert_eq!(status.models_dir, Some(w.models()));
        assert_eq!(w.lmstudio.runtime(), Runtime::LmStudio);
        assert!(w.lmstudio.caps().loads && !w.lmstudio.caps().resumes);

        let info: HashMap<String, String> = w.lmstudio.info().await.into_iter().collect();
        assert_eq!(info["LM Studio"], "background service (llmster) 9.9.9+2");
        assert_eq!(info["API"], format!("127.0.0.1:{} (pid 4242)", w.fake.port));
        assert!(info["Models folder"].starts_with(&w.models().display().to_string()));
        assert_eq!(info["Default context length"], "8192 tokens (8K)");
        assert_eq!(info["MLX engine"], "mlx-llm 1.16.0");
        assert_eq!(info["Other engines installed"], "omlx 0.8.0");
        assert!(info["Local server port"].starts_with("1235"));
        assert!(!format!("{info:?}").contains("hf_not"), "the token must never be shown");
    }

    #[tokio::test]
    async fn not_running_is_a_status_and_an_error_a_user_can_act_on() {
        let dir = tempfile::tempdir().unwrap();
        let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let ctx = Context::with(Cache::new(dir.path().join("cache")), Hardware::default()).unwrap();
        std::fs::create_dir_all(dir.path().join("home")).unwrap();
        let lmstudio = LmStudio::for_tests(ctx.clone(), &dir.path().join("home"), port);
        let status = lmstudio.status().await;
        assert!(!status.running && status.detail.contains("isn't running") && status.models_dir.is_some());
        assert!(matches!(lmstudio.installed().await, Err(Error::Unavailable(text)) if text.contains("lms daemon up")));
        assert!(lmstudio.info().await[0].1.starts_with("not running"));
        // The models folder can still be checked.
        assert!(lmstudio.doctor().await.unwrap().is_empty());

        let absent = LmStudio::for_tests(ctx, &dir.path().join("nowhere"), port);
        let status = absent.status().await;
        assert!(!status.running && status.detail.contains("isn't installed") && status.models_dir.is_none());
    }

    #[tokio::test]
    async fn installed_models_with_health_and_what_is_loaded() {
        let w = world().await;
        let items = w.lmstudio.installed().await.unwrap();
        // Neither the model on another machine nor the one whose files are gone is installed here.
        assert_eq!(items.iter().map(|item| item.name.as_str()).collect::<Vec<_>>(), vec!["Nomic Embed", "Tiny", "Zed"]);
        let (bundled, tiny, zed) = (&items[0], &items[1], &items[2]);
        // The catalog's model is the file it stands for.
        assert_eq!((zed.id.as_str(), zed.path.clone(), &zed.health), (ZED, Some(w.models().join(ZED)), &Health::Ok));
        assert!(bundled.bundled && bundled.health == Health::Ok && !bundled.is_loaded());
        assert_eq!(bundled.path, Some(w.dir.path().join("lmstudio/.internal/bundled-models/nomic-ai/nomic-GGUF/nomic.Q4_K_M.gguf")));
        assert_eq!((tiny.id.as_str(), tiny.reference.as_str(), tiny.bundled), (MLX, MLX, false));
        assert_eq!(tiny.path, Some(w.models().join(MLX)));
        assert_eq!(tiny.health, Health::Ok);
        assert!(tiny.modified.is_some());
        assert_eq!(tiny.loaded, vec![Loaded { instance: "tiny".into(), size_bytes: 0, context: Some(4096), expires: None }]);

        // The bug of 2026-12-09: a shard goes missing, LM Studio still lists the model, llmpull says it is broken.
        std::fs::remove_file(w.models().join(MLX).join("model.safetensors")).unwrap();
        std::fs::write(w.models().join(MLX).join("model-00001-of-00002.safetensors"), b"weights").unwrap();
        let items = w.lmstudio.installed().await.unwrap();
        assert_eq!(items[1].health, Health::Broken("it is missing 1 of 2 weight files (model-00002-of-00002.safetensors)".into()));
        let findings = w.lmstudio.doctor().await.unwrap();
        assert_eq!(findings.len(), 1);
        assert_eq!((findings[0].id.as_str(), findings[0].severity), ("incomplete-mlx:mlx-community/Tiny-4bit", Severity::Error));
        w.lmstudio.fix(&findings[0]).await.unwrap();
        assert!(!w.models().join("mlx-community").exists() && w.lmstudio.doctor().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn builds_for_hugging_face_cards_and_none_for_ollama() {
        let w = world().await;
        let builds = w.lmstudio.builds(&ModelCard::new(Source::HuggingFace, GGUF_REPO)).await.unwrap();
        assert_eq!(builds.iter().map(|build| build.quant.label.as_str()).collect::<Vec<_>>(), vec!["Q4_K_M", "Q8_0", "F16"]);
        assert!(builds.iter().all(|build| build.runtime == Runtime::LmStudio && build.fit.by_runtime && build.params == "3b"));
        assert_eq!(builds[2].fit.verdict, Fit::TooBig);
        let mlx = w.lmstudio.builds(&ModelCard::new(Source::HuggingFace, MLX)).await.unwrap();
        assert_eq!((mlx.len(), mlx[0].format, mlx[0].reference.as_str()), (1, Format::Mlx, MLX));
        assert!(w.lmstudio.builds(&ModelCard::new(Source::Ollama, "gemma4")).await.unwrap().is_empty());
        let mut cloud = ModelCard::new(Source::LmStudio, "kimi-k3.1-pro");
        cloud.cloud_only = true;
        assert!(w.lmstudio.builds(&cloud).await.unwrap().is_empty());
        assert!(matches!(w.lmstudio.builds(&ModelCard::new(Source::HuggingFace, "nobody/nothing")).await, Err(Error::NotFound(_))));

        // Asked again within the hour, LM Studio is not: the answer is cached.
        let before = w.fake.requests().len();
        w.lmstudio.builds(&ModelCard::new(Source::HuggingFace, GGUF_REPO)).await.unwrap();
        assert_eq!(w.fake.requests().len(), before);
    }

    #[tokio::test]
    async fn resolving_what_was_typed() {
        let w = world().await;
        // Capitals: a repository, so lmstudio.ai is not asked (and this test stays offline).
        let best = w.lmstudio.resolve(GGUF_REPO, None).await.unwrap();
        assert_eq!(best.reference, format!("{GGUF_REPO}/Model-3B-Q8_0.gguf"));
        let asked = w.lmstudio.resolve(&format!("https://huggingface.co/{GGUF_REPO}@q4_k_m"), None).await.unwrap();
        assert_eq!(asked.quant.label, "Q4_K_M");
        // The argument wins over what is typed after '@'.
        assert_eq!(w.lmstudio.resolve(&format!("hf.co/{GGUF_REPO}@q4_k_m"), Some("Q8_0")).await.unwrap().quant.label, "Q8_0");
        let file = w.lmstudio.resolve(&format!("{GGUF_REPO}/model-3b-f16.gguf"), None).await.unwrap();
        assert_eq!(file.reference, format!("{GGUF_REPO}/Model-3B-F16.gguf"));

        let missing = w.lmstudio.resolve(GGUF_REPO, Some("Q2_K")).await.unwrap_err();
        assert_eq!(missing.to_string(), "org/Model-3B-GGUF has no Q2_K build (it has: F16, Q4_K_M, Q8_0)");
        assert!(matches!(w.lmstudio.resolve(&format!("{GGUF_REPO}/nope.gguf"), None).await, Err(Error::NotFound(_))));
        assert!(matches!(w.lmstudio.resolve("https://huggingface.co/Nobody/Nothing", None).await, Err(Error::NotFound(text)) if text.contains("private or gated")));
        assert!(matches!(w.lmstudio.resolve("not a name", None).await, Err(Error::NotFound(_))));
    }

    #[tokio::test]
    async fn deleting_unloads_first_and_refuses_what_is_not_its_to_delete() {
        let w = world().await;
        let items = w.lmstudio.installed().await.unwrap();
        let (bundled, tiny) = (&items[0], &items[1]);

        assert!(matches!(w.lmstudio.delete(bundled).await, Err(Error::Unsupported(text)) if text.contains("ships with LM Studio")));
        // The same model with the flag lost: where it is still gives it away.
        let mut unflagged = bundled.clone();
        unflagged.bundled = false;
        assert!(matches!(w.lmstudio.delete(&unflagged).await, Err(Error::Unsupported(_))));
        assert!(bundled.path.as_ref().unwrap().exists());

        let outside = w.dir.path().join("elsewhere/precious.gguf");
        std::fs::create_dir_all(outside.parent().unwrap()).unwrap();
        std::fs::write(&outside, b"GGUFdata").unwrap();
        let mut stray = tiny.clone();
        stray.path = Some(outside.clone());
        assert!(matches!(w.lmstudio.delete(&stray).await, Err(Error::Other(text)) if text.contains("not inside")));
        let mut escaping = tiny.clone();
        (escaping.path, escaping.id) = (None, "../elsewhere/precious.gguf".into());
        assert!(w.lmstudio.delete(&escaping).await.is_err());
        assert!(outside.exists());
        let mut foreign = tiny.clone();
        foreign.runtime = Runtime::Ollama;
        assert!(w.lmstudio.delete(&foreign).await.is_err());
        // None of those refusals unloaded anything.
        assert!(!w.fake.requests().contains(&"llm.unloadModel".to_string()));

        w.lmstudio.delete(tiny).await.unwrap();
        assert!(w.fake.requests().contains(&"llm.unloadModel".to_string()));
        // The model's folder is gone, and its publisher's with it; the models folder stays.
        assert!(!w.models().join("mlx-community").exists() && w.models().exists());
    }

    #[tokio::test]
    async fn loading_and_unloading() {
        let w = world().await;
        let items = w.lmstudio.installed().await.unwrap();
        let tiny = &items[1];
        w.lmstudio.load(tiny, &LoadOptions { context: Some(4096), ttl_seconds: Some(600) }).await.unwrap();
        w.lmstudio.unload(tiny).await.unwrap();
        // The stand-in only knows the catalog's model by its catalog key.
        w.lmstudio.load(&items[2], &LoadOptions::default()).await.unwrap();
        let requests = w.fake.requests();
        assert!(requests.contains(&"llm.loadModel".to_string()) && requests.contains(&"llm.unloadModel".to_string()));
        // The embedding model is not loaded: unloading it is nothing to do, not an error.
        w.lmstudio.unload(&items[0]).await.unwrap();
        // The stand-in has no embedding loader: LM Studio's refusal comes back as such.
        assert!(matches!(w.lmstudio.load(&items[0], &LoadOptions::default()).await, Err(Error::Remote(_))));
    }

    #[tokio::test]
    async fn a_download_goes_through_lm_studio() {
        let w = world().await;
        let build = w.lmstudio.resolve(MLX, None).await.unwrap();
        let (progress, _updates) = mpsc::channel(16);
        // The stand-in has no download channel; what matters is that the build is passed on as it is.
        let outcome = w.lmstudio.download(&build, progress.clone(), CancellationToken::new()).await;
        assert!(matches!(outcome, Err(Error::Remote(text)) if text.contains("Unknown channel endpoint")));
        let mut foreign = build.clone();
        foreign.runtime = Runtime::HfCache;
        assert!(w.lmstudio.download(&foreign, progress, CancellationToken::new()).await.is_err());
    }

    #[test]
    fn formats_come_from_sources_before_the_page() {
        let mut family = Family { entries: vec![Entry { name: "a/b".into(), ..Entry::default() }], formats: vec![Format::Gguf] };
        assert_eq!(formats_of(&family), vec![Format::Gguf]);
        family.entries[0].sources = vec![("x/B-GGUF".into(), Format::Gguf), ("x/B-MLX-4bit".into(), Format::Mlx)];
        assert_eq!(formats_of(&family), vec![Format::Mlx, Format::Gguf]);
    }
}
