//! Ollama, for llmpull: what it has, what it can pull, and how to manage it.
//!
//! Three sources are combined. The local server's API lists, loads, pulls and
//! deletes. The models folder is read directly for what the API does not
//! tell: whether every file of a model is there, and what is left over.
//! ollama.com (which has no catalog API) and its registry say what can be
//! pulled; Hugging Face says which GGUF files a repository has.
//!
//! # References
//!
//! `Build::reference`, `Installed::reference` and `Installed::id` are all the
//! same kind of string, and for one model the same string:
//!
//! * `gemma4:12b`, `user/model:tag`, `hf.co/owner/repo:Q4_K_M`: the name as
//!   `ollama pull` takes it and `ollama list` prints it.
//! * `gemma4:12b@llamacpp`: the same tag, for a runner other than the one
//!   Ollama would pick. Since 0.40 a tag can hold a model twice, as tensors
//!   for MLX and as GGUF for llama.cpp; on Apple Silicon Ollama prefers MLX.
//!   Such a tag is offered as one build per runner. The one Ollama picks by
//!   itself has the plain name, so it matches what a user pulled by hand;
//!   any other carries `@` and its runner (`mlx`, `llamacpp`, `ggml`).
//!
//! `Build::aliases` are bare tag names: build `gemma4:e4b` with alias
//! `latest` is also what an installed `gemma4:latest` is. Ollama compares
//! names without regard to case, and so should whoever matches these.
//!
//! Ollama deletes by name. If both builds of a tag were pulled they are
//! listed as two installed models, and deleting either removes both.

mod api;
mod builds;
mod manifest;
mod names;
mod registry;
mod settings;
mod site;
mod store;

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use futures_util::StreamExt;
use llmpull_core::hf::{self, HfRepo};
use llmpull_core::{
    Build, Caps, Context, Error, Finding, Format, Health, Installed, Kind, LoadOptions, Loaded, ModelCard, Progress, Provider, Quant, Result, Runtime, Source,
    Status, UpdateState, fmt, quant,
};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::api::{Api, Host, ListedModel, RunningModel};
use crate::manifest::{ChildSummary, Config, Image, digest_hex};
use crate::names::{ModelName, Reference, Runner};
use crate::registry::Registry;
use crate::settings::{AppSettings, ServiceSettings};
use crate::site::{SITE, TagRow};
use crate::store::{LocalBuild, Store};

/// The library page changes a few times a week.
const LIBRARY_MAX_AGE: Duration = Duration::from_secs(6 * 3600);
/// Tags and repositories are looked at just before pulling, so they are kept fresher.
const TAGS_MAX_AGE: Duration = Duration::from_secs(30 * 60);
const SEARCH_MAX_AGE: Duration = Duration::from_secs(15 * 60);
/// The site ranks library models first; uploads start pages later for common words.
const SEARCH_PAGES: u32 = 5;
/// Requests in flight at once to a registry or the site.
const CONCURRENCY: usize = 6;
/// How long where-things-are is trusted before the app's settings are read again.
const SETUP_MAX_AGE: Duration = Duration::from_secs(30);

const LIBRARY_KEY: &str = "ollama-library";
/// The formats each library model's tags were last seen to come in, by model.
const FORMATS_KEY: &str = "ollama-formats";

/// How this machine's Ollama is set up, as far as can be told from outside it.
struct Setup {
    app: AppSettings,
    /// What launchd or systemd starts the server with.
    service: ServiceSettings,
    /// The models folder, when the server is on this machine.
    store: Option<Store>,
}

/// An installed build as the models folder shows it.
struct OnDisk {
    build: LocalBuild,
    health: Health,
    config: Config,
    modified: Option<SystemTime>,
}

pub struct Ollama {
    ctx: Context,
    api: Api,
    registry: Registry,
    setup: Mutex<Option<(Instant, Arc<Setup>)>>,
}

/// Run file-system work off the async threads.
async fn blocking<T: Send + 'static>(work: impl FnOnce() -> T + Send + 'static) -> Result<T> {
    tokio::task::spawn_blocking(work).await.map_err(|error| Error::other(format!("a background task failed: {error}")))
}

impl Ollama {
    pub fn new(ctx: Context) -> Ollama {
        let api = Api::new(Host::from_env(), &ctx.http);
        let registry = Registry::new(ctx.http.clone(), ctx.cache.clone());
        Ollama { ctx, api, registry, setup: Mutex::new(None) }
    }

    async fn setup(&self) -> Arc<Setup> {
        let cached = self.setup.lock().ok().and_then(|guard| guard.as_ref().filter(|(at, _)| at.elapsed() < SETUP_MAX_AGE).map(|(_, setup)| setup.clone()));
        if let Some(setup) = cached {
            return setup;
        }
        let app = blocking(AppSettings::read).await.unwrap_or_default();
        // Another machine's service and models folder are not ones this machine can read.
        let local = self.api.host.local;
        let service = if local { ServiceSettings::read(settings::models_decided(&app)).await } else { ServiceSettings::default() };
        let store = local.then(|| Store::new(settings::models_dir(&app, &service)));
        let setup = Arc::new(Setup { app, service, store });
        if let Ok(mut guard) = self.setup.lock() {
            *guard = Some((Instant::now(), setup.clone()));
        }
        setup
    }

    /// The store, when there is a folder to look in.
    async fn store(&self) -> Option<Store> {
        self.setup().await.store.clone().filter(Store::exists)
    }

    async fn on_disk(&self) -> Vec<OnDisk> {
        let Some(store) = self.store().await else { return Vec::new() };
        let scan = move || {
            let entries = store.entries();
            store::builds_of(&entries)
                .into_iter()
                .map(|build| {
                    let entry = entries.iter().find(|entry| entry.name == build.reference.name);
                    OnDisk { health: store.health(&build.image), config: store.config(&build.image), modified: entry.and_then(|entry| store.modified(entry)), build }
                })
                .collect()
        };
        blocking(scan).await.unwrap_or_default()
    }

    async fn page(&self, url: &str, query: &[(&str, String)], partial: bool) -> Result<String> {
        let mut request = self.ctx.http.get(url).query(query);
        if partial {
            // The site serves result pages beyond the first only to its own page-loading script.
            request = request.header("HX-Request", "true");
        }
        let response = request.send().await?;
        match response.status().as_u16() {
            200 => Ok(response.text().await?),
            404 => Err(Error::NotFound("ollama.com has no such page".into())),
            code => Err(Error::Remote(format!("ollama.com answered {code}"))),
        }
    }

    /// The rows of a model's tags page, from the cache while it is fresh and,
    /// when the site cannot be reached, from the cache however old.
    async fn tag_rows(&self, model: &ModelName) -> Result<Vec<TagRow>> {
        let path = model.site_path();
        let key = format!("ollama-tags-{path}");
        if let Some(rows) = self.ctx.cache.get::<Vec<TagRow>>(&key, TAGS_MAX_AGE) {
            return Ok(rows);
        }
        let fetched = match self.page(&format!("{SITE}/{path}/tags"), &[], false).await {
            Ok(page) => Ok(site::parse_tags(&page, &path, Utc::now())),
            Err(Error::NotFound(_)) => return Err(Error::NotFound(format!("ollama.com has no model {}", model.short_model()))),
            Err(error) => Err(error),
        };
        match fetched {
            Ok(rows) if !rows.is_empty() => {
                self.ctx.cache.put(&key, &rows);
                Ok(rows)
            }
            Ok(_) => Err(Error::Remote(format!("ollama.com lists no tags for {}; the page layout may have changed", model.short_model()))),
            Err(error) => self.ctx.cache.get_stale(&key).ok_or(error),
        }
    }

    /// The builds behind a tag that holds several, keyed by the digest its
    /// page shows. That digest names the list, so what it leads to never
    /// changes and is remembered for good.
    async fn children_of(&self, name: ModelName, digest: String) -> (String, Vec<ChildSummary>) {
        let key = format!("ollama-children-{}-{digest}", name.site_path());
        if let Some(children) = self.ctx.cache.get_stale::<Vec<ChildSummary>>(&key) {
            return (digest, children);
        }
        // Without the registry the tag is still listed, as one build of unknown format.
        let children = self.registry.children(&name).await.unwrap_or_default();
        if !children.is_empty() {
            self.ctx.cache.put(&key, &children);
        }
        (digest, children)
    }

    /// Everything Ollama could pull of a model on ollama.com.
    async fn site_builds(&self, model: &ModelName) -> Result<Vec<Build>> {
        let rows = self.tag_rows(model).await?;
        let groups = builds::group_tags(&rows);

        // Only tags that hold several builds need the registry: the page gives
        // their sizes as a range, without saying which build is which.
        let mut lookups = Vec::new();
        for group in &groups {
            if group.row.is_dual() && !group.row.digest.is_empty() {
                lookups.push(self.children_of(model.with_tag(&group.row.name), group.row.digest.clone()));
            }
        }
        let children: HashMap<String, Vec<ChildSummary>> = futures_util::stream::iter(lookups).buffer_unordered(CONCURRENCY).collect().await;

        let found = builds::from_tags(model, &groups, &children, &self.ctx.hw);
        if model.namespace == names::DEFAULT_NAMESPACE {
            let mut formats: HashMap<String, Vec<Format>> = self.ctx.cache.get_stale(FORMATS_KEY).unwrap_or_default();
            formats.insert(model.model.to_lowercase(), builds::formats_of(&found));
            self.ctx.cache.put(FORMATS_KEY, &formats);
        }
        Ok(found)
    }

    async fn hf_repo(&self, id: &str) -> Result<HfRepo> {
        let key = format!("ollama-hf-{}", id.to_lowercase());
        if let Some(repo) = self.ctx.cache.get::<HfRepo>(&key, TAGS_MAX_AGE) {
            return Ok(repo);
        }
        let repo = hf::repo(&self.ctx.http, id).await?;
        self.ctx.cache.put(&key, &repo);
        Ok(repo)
    }

    async fn check_update(&self, reference: Reference, item: &Installed, local: Option<&Image>) -> (String, Result<UpdateState>) {
        (item.id.clone(), self.registry.update_state(&reference.name, reference.runner, &item.revision, local).await)
    }

    async fn resolve_site(&self, model: &ModelName, tag: Option<&str>, runner: Option<Runner>, choice: Option<&str>) -> Result<Build> {
        let found = self.site_builds(model).await?;
        builds::pick(&found, tag, runner, choice).cloned().ok_or_else(|| {
            let what = match (tag, choice) {
                (Some(tag), Some(choice)) => format!("no {choice} build of {}:{tag}", model.short_model()),
                (Some(tag), None) => format!("no tag '{tag}' of {}", model.short_model()),
                (None, Some(choice)) => format!("no {choice} build of {}", model.short_model()),
                (None, None) => format!("nothing to pull for {}", model.short_model()),
            };
            Error::NotFound(format!("ollama.com has {what}"))
        })
    }

    async fn resolve_hf(&self, repo: &str, choice: Option<&str>) -> Result<Build> {
        let repo = self.hf_repo(repo).await?;
        let found = builds::from_hf(&repo, &self.ctx.hw);
        if found.is_empty() {
            return Err(Error::Unsupported(format!("{} has no GGUF files: that is all Ollama can pull from Hugging Face", repo.id)));
        }
        builds::pick_hf(&found, choice).cloned().ok_or_else(|| match choice {
            Some(choice) => Error::NotFound(format!("{} has no {choice} file", repo.id)),
            None => Error::NotFound(format!("{} has no file Ollama can pull", repo.id)),
        })
    }
}

/// What a user meant by what they typed.
#[derive(Debug, PartialEq)]
enum Target {
    /// A model on ollama.com, with the tag if one was named.
    Site { model: ModelName, tag: Option<String>, runner: Option<Runner> },
    /// A Hugging Face repository, with the quantization if one was named.
    HuggingFace { repo: String, quant: Option<String> },
    /// 'owner/name' could be either: an upload on ollama.com or a repository.
    Either { model: ModelName, tag: Option<String>, runner: Option<Runner> },
}

fn strip_prefix_ignoring_case<'a>(text: &'a str, prefix: &str) -> Option<&'a str> {
    (text.len() >= prefix.len() && text.is_char_boundary(prefix.len()) && text[..prefix.len()].eq_ignore_ascii_case(prefix)).then(|| &text[prefix.len()..])
}

/// Read a name, a reference or a URL of either site.
fn parse_target(typed: &str) -> Option<Target> {
    let mut text = typed.trim();
    for scheme in ["https://", "http://"] {
        text = strip_prefix_ignoring_case(text, scheme).unwrap_or(text);
    }
    text = strip_prefix_ignoring_case(text, "www.").unwrap_or(text);

    // Hugging Face: 'hf.co/owner/repo:Q4_K_M', or a page of the repository.
    for prefix in ["huggingface.co/", "hf.co/"] {
        if let Some(rest) = strip_prefix_ignoring_case(text, prefix) {
            let mut parts = rest.split('/');
            let (owner, last) = (parts.next()?, parts.next()?);
            let (name, quant) = match last.split_once(':') {
                Some((name, quant)) => (name, Some(quant.to_string())),
                None => (last, None),
            };
            let repo = hf::repo_id(&format!("{owner}/{name}"))?;
            return Some(Target::HuggingFace { repo, quant: quant.filter(|quant| !quant.is_empty()) });
        }
    }

    // A page on ollama.com: '/library/gemma4', '/library/gemma4:12b', '/user/model/tags'.
    let on_site = [names::SITE_HOST, names::DEFAULT_HOST].iter().find_map(|host| strip_prefix_ignoring_case(text, &format!("{host}/")));
    let text = on_site.unwrap_or(text).trim_end_matches('/');
    let text = if on_site.is_some() { text.strip_suffix("/tags").unwrap_or(text) } else { text };

    let (name_text, runner) = match text.rsplit_once('@') {
        Some((name, runner)) => (name, Some(Runner::parse(runner)?)),
        None => (text, None),
    };
    let model = ModelName::parse(name_text)?;
    // A tag was named if there is a colon after the last slash.
    let tag = name_text.rfind(':').filter(|colon| !name_text[*colon..].contains('/')).map(|_| model.tag.clone());
    if model.is_hugging_face() {
        return Some(Target::HuggingFace { repo: format!("{}/{}", model.namespace, model.model), quant: tag });
    }
    let bare_pair = on_site.is_none() && model.is_ollama_registry() && name_text.matches('/').count() == 1;
    if !bare_pair {
        return Some(Target::Site { model, tag, runner });
    }
    // Repositories of GGUF files nearly always say so in their name; uploads on ollama.com don't.
    if runner.is_none() && model.model.to_ascii_lowercase().contains("gguf") {
        return Some(Target::HuggingFace { repo: format!("{}/{}", model.namespace, model.model), quant: tag });
    }
    Some(Target::Either { model, tag, runner })
}

/// '268.10M' and '11.9B', as Ollama prints parameter counts, in the form of a size chip.
fn params_chip(parameter_size: &str) -> String {
    let text = parameter_size.trim();
    let Some(unit) = text.chars().next_back().map(|c| c.to_ascii_lowercase()).filter(|c| matches!(c, 'k' | 'm' | 'b')) else { return String::new() };
    let Ok(value) = text[..text.len() - 1].trim().parse::<f64>() else { return String::new() };
    // Millions are whole numbers in practice ('270m'); billions keep one decimal ('1.5b').
    let number = if unit == 'b' { format!("{value:.1}").trim_end_matches('0').trim_end_matches('.').to_string() } else { format!("{value:.0}") };
    format!("{number}{unit}")
}

/// The size named in the tag ('12b'), else what the model itself reports.
fn params_of(name: &ModelName, parameter_size: &str) -> String {
    let named = quant::parse_tag(&name.tag).params;
    if named.is_empty() { params_chip(parameter_size) } else { named }
}

fn kind_of(capabilities: &[String]) -> Kind {
    let has = |wanted: &str| capabilities.iter().any(|capability| capability == wanted);
    if has("completion") || capabilities.is_empty() {
        Kind::Llm
    } else if has("embedding") {
        Kind::Embedding
    } else {
        Kind::Other
    }
}

/// What a model can do beyond the generating or embedding its kind already says.
fn notable(capabilities: &[String]) -> Vec<String> {
    capabilities.iter().filter(|capability| !matches!(capability.as_str(), "completion" | "insert")).cloned().collect()
}

fn installed_from_api(model: &ListedModel, running: &[RunningModel], disk: &[OnDisk]) -> Option<Installed> {
    let name = ModelName::parse(&model.name)?;
    // Of the builds on disk under this name, the one the server speaks of.
    let on_disk = disk.iter().find(|found| found.build.reference.name.key() == name.key() && found.build.digest.eq_ignore_ascii_case(&model.digest));
    let reference = on_disk.map(|found| found.build.reference.clone()).unwrap_or_else(|| Reference::new(name.clone(), None));

    let mut item = Installed::new(Runtime::Ollama, reference.to_string());
    item.name = model.name.clone();
    item.kind = kind_of(&model.capabilities);
    item.format = Format::parse(&model.details.format);
    item.quant = Quant::named(&model.details.quantization_level);
    item.params = params_of(&name, &model.details.parameter_size);
    item.arch = model.details.family.clone();
    item.size_bytes = model.size;
    item.context = Some(model.details.context_length).filter(|tokens| *tokens > 0);
    item.capabilities = notable(&model.capabilities);
    item.modified = fmt::parse_datetime(&model.modified_at);
    item.revision = model.digest.clone();
    // With no folder to look in (a server elsewhere), health stays unknown.
    item.health = on_disk.map(|found| found.health.clone()).unwrap_or_default();
    item.loaded = running
        .iter()
        .filter(|loaded| loaded.name.eq_ignore_ascii_case(&model.name) && (loaded.digest.is_empty() || loaded.digest.eq_ignore_ascii_case(&model.digest)))
        .map(|loaded| Loaded {
            instance: item.id.clone(),
            size_bytes: loaded.size,
            context: Some(loaded.context_length).filter(|tokens| *tokens > 0),
            expires: loaded.expires(),
        })
        .collect();
    Some(item)
}

/// For when the server cannot say: what the folder alone shows of a build.
fn installed_from_disk(found: &OnDisk) -> Installed {
    let name = &found.build.reference.name;
    let mut item = Installed::new(Runtime::Ollama, found.build.reference.to_string());
    item.name = name.short();
    item.kind = kind_of(&found.config.capabilities);
    item.format = found.build.image.format();
    item.quant = Quant::named(&found.config.file_type);
    item.params = params_of(name, &found.config.model_type);
    item.arch = found.config.model_family.clone();
    item.size_bytes = found.build.image.size();
    item.capabilities = notable(&found.config.capabilities);
    item.modified = found.modified.map(DateTime::<Utc>::from);
    item.revision = found.build.digest.clone();
    item.health = found.health.clone();
    item
}

/// Everything installed: what the server lists, checked against the folder,
/// plus any second build of a listed tag that only the folder shows.
fn merge_installed(listed: &[ListedModel], running: &[RunningModel], disk: &[OnDisk]) -> Vec<Installed> {
    let mut items: Vec<Installed> = listed.iter().filter_map(|model| installed_from_api(model, running, disk)).collect();
    let listed_names: Vec<String> = listed.iter().filter_map(|model| ModelName::parse(&model.name)).map(|name| name.key()).collect();
    for found in disk {
        let known = items.iter().any(|item| item.id.eq_ignore_ascii_case(&found.build.reference.to_string()));
        // A name the server does not list at all is the health check's business, not a model.
        if !known && listed_names.contains(&found.build.reference.name.key()) {
            items.push(installed_from_disk(found));
        }
    }
    items
}

#[async_trait]
impl Provider for Ollama {
    fn runtime(&self) -> Runtime {
        Runtime::Ollama
    }

    fn caps(&self) -> Caps {
        // A stopped pull continues: a GGUF from the byte it reached, an MLX
        // model from the last tensor it finished.
        Caps { resumes: true, loads: true, no_load_reason: String::new() }
    }

    async fn status(&self) -> Status {
        let models_dir = self.setup().await.store.as_ref().map(|store| store.root().to_path_buf());
        match self.api.version().await {
            Ok(version) => Status { running: true, version, detail: self.api.host.label.clone(), models_dir },
            Err(error) => Status { running: false, version: String::new(), detail: error.to_string(), models_dir },
        }
    }

    async fn info(&self) -> Vec<(String, String)> {
        let setup = self.setup().await;
        let mut facts: Vec<(String, String)> = Vec::new();
        let mut fact = |label: &str, value: String| facts.push((label.to_string(), value));

        let version = self.api.version().await;
        // Version, address, models folder and free space are in `status`, which is shown beside this.
        fact(
            "Runners",
            if self.ctx.hw.runs_mlx() { "MLX for tensor builds, llama.cpp for GGUF; MLX is picked first when a tag has both" } else { "llama.cpp, for GGUF builds; MLX builds need a Mac and are marked as not running here" }.into(),
        );
        if let Some(user) = &setup.service.user {
            fact("Runs as", format!("the user '{user}', which owns the models folder"));
        }

        // The app's setting when there is one, then the service's; else what a server started by hand would read.
        let context = setup.app.context_length.or(setup.service.context_length).or_else(|| std::env::var("OLLAMA_CONTEXT_LENGTH").ok().and_then(|text| text.trim().parse().ok()));
        fact(
            "Context length",
            match context {
                Some(tokens) => format!("{} tokens", fmt::human_context(tokens)),
                None => "chosen by Ollama for the memory available".into(),
            },
        );
        if let Some(exposed) = setup.app.expose {
            fact("On the network", if exposed { "yes, other machines can reach it" } else { "no, this machine only" }.into());
        }
        if version.is_ok()
            && let Ok(running) = self.api.ps().await
        {
            let bytes: u64 = running.iter().map(|model| model.size).sum();
            let loaded = match running.len() {
                0 => "nothing".to_string(),
                1 => format!("1 model, {}", fmt::human_memory(bytes)),
                count => format!("{count} models, {}", fmt::human_memory(bytes)),
            };
            fact("Loaded", loaded);
        }
        facts
    }

    /// When the server is not running but its folder is on this Mac, the
    /// folder is listed instead: less is known of each model, but it is there.
    async fn installed(&self) -> Result<Vec<Installed>> {
        let disk = self.on_disk().await;
        match self.api.tags().await {
            Ok(listed) => {
                // Not knowing what is loaded is no reason to list nothing.
                let running = self.api.ps().await.unwrap_or_default();
                Ok(merge_installed(&listed, &running, &disk))
            }
            Err(Error::Unavailable(_)) if self.store().await.is_some() => Ok(disk.iter().map(installed_from_disk).collect()),
            Err(error) => Err(error),
        }
    }

    async fn catalog(&self, refresh: bool) -> Result<Vec<ModelCard>> {
        let cached = if refresh { None } else { self.ctx.cache.get::<Vec<ModelCard>>(LIBRARY_KEY, LIBRARY_MAX_AGE) };
        let mut cards = match cached {
            Some(cards) => cards,
            None => {
                let fetched = self.page(&format!("{SITE}/library"), &[], false).await.and_then(|page| {
                    let cards: Vec<ModelCard> = site::parse_models(&page).into_iter().filter(|card| card.source == Source::Ollama).collect();
                    if cards.is_empty() { Err(Error::Remote("ollama.com/library listed no models; the page layout may have changed".into())) } else { Ok(cards) }
                });
                match fetched {
                    Ok(cards) => {
                        self.ctx.cache.put(LIBRARY_KEY, &cards);
                        cards
                    }
                    // Offline, an old list is better than none.
                    Err(error) => self.ctx.cache.get_stale(LIBRARY_KEY).ok_or(error)?,
                }
            }
        };
        // The library page does not say which formats a model comes in; its tags do, once looked at.
        let formats: HashMap<String, Vec<Format>> = self.ctx.cache.get_stale(FORMATS_KEY).unwrap_or_default();
        for card in &mut cards {
            if let Some(known) = formats.get(&card.id.to_lowercase()) {
                card.formats = known.clone();
            }
        }
        Ok(cards)
    }

    /// Community uploads only: library models are in the catalog already.
    async fn search(&self, query: &str) -> Result<Vec<ModelCard>> {
        let query = query.trim();
        if query.is_empty() {
            return Ok(Vec::new());
        }
        let key = format!("ollama-search-{}", query.to_lowercase());
        if let Some(cards) = self.ctx.cache.get::<Vec<ModelCard>>(&key, SEARCH_MAX_AGE) {
            return Ok(cards);
        }
        let url = format!("{SITE}/search");
        let pages = (1..=SEARCH_PAGES).map(|number| {
            let url = &url;
            async move { (number, self.page(url, &[("q", query.to_string()), ("page", number.to_string())], true).await) }
        });
        let mut pages: Vec<(u32, Result<String>)> = futures_util::stream::iter(pages).buffer_unordered(CONCURRENCY).collect().await;
        pages.sort_by_key(|(number, _)| *number);

        let mut cards: Vec<ModelCard> = Vec::new();
        for (number, page) in pages {
            match page {
                Ok(page) => {
                    for card in site::parse_models(&page) {
                        if card.source == Source::OllamaCommunity && !cards.iter().any(|known| known.key() == card.key()) {
                            cards.push(card);
                        }
                    }
                }
                // The first page has to work; later ones may simply not exist.
                Err(error) if number == 1 => return Err(error),
                Err(_) => {}
            }
        }
        self.ctx.cache.put(&key, &cards);
        Ok(cards)
    }

    async fn builds(&self, card: &ModelCard) -> Result<Vec<Build>> {
        match card.source {
            // LM Studio's catalog names its own downloads; Ollama has no way to pull them.
            Source::LmStudio => Ok(Vec::new()),
            Source::Ollama | Source::OllamaCommunity => {
                let model = ModelName::parse(&card.id).ok_or_else(|| Error::NotFound(format!("'{}' is not a model name", card.id)))?;
                self.site_builds(&model).await
            }
            Source::HuggingFace => {
                // Known not to be GGUF: no need to ask.
                if !card.formats.is_empty() && !card.formats.contains(&Format::Gguf) {
                    return Ok(Vec::new());
                }
                Ok(builds::from_hf(&self.hf_repo(&card.id).await?, &self.ctx.hw))
            }
        }
    }

    /// Accepts a model ('gemma4'), a tag ('gemma4:12b'), a reference with a
    /// runner ('gemma4:12b@llamacpp'), an upload ('user/model:tag'), a
    /// Hugging Face repository ('hf.co/owner/repo:Q4_K_M', 'owner/Repo-GGUF')
    /// and URLs of either site. `quant` may also be a format: 'mlx' or 'gguf'.
    async fn resolve(&self, reference: &str, quant: Option<&str>) -> Result<Build> {
        let target = parse_target(reference).ok_or_else(|| Error::NotFound(format!("'{}' is not a model name Ollama understands", reference.trim())))?;
        match target {
            Target::Site { model, tag, runner } => self.resolve_site(&model, tag.as_deref(), runner, quant).await,
            Target::HuggingFace { repo, quant: named } => self.resolve_hf(&repo, quant.or(named.as_deref())).await,
            Target::Either { model, tag, runner } => match self.resolve_site(&model, tag.as_deref(), runner, quant).await {
                Err(Error::NotFound(_)) if runner.is_none() => {
                    let repo = format!("{}/{}", model.namespace, model.model);
                    // Hugging Face answers 'not authorized' for a repository that does not exist.
                    self.resolve_hf(&repo, quant.or(tag.as_deref())).await.map_err(|error| match error {
                        Error::NotFound(_) | Error::Remote(_) => Error::NotFound(format!("ollama.com has no {repo}, and Hugging Face shows no public repository of that name")),
                        other => other,
                    })
                }
                other => other,
            },
        }
    }

    async fn download(&self, build: &Build, progress: mpsc::Sender<Progress>, cancel: CancellationToken) -> Result<()> {
        if !build.downloadable {
            return Err(Error::Unsupported(if build.note.is_empty() { "Ollama cannot pull this build".into() } else { build.note.clone() }));
        }
        let reference = Reference::parse(&build.reference).ok_or_else(|| Error::other(format!("'{}' is not something Ollama can pull", build.reference)))?;
        self.api.pull(&reference, progress, cancel).await
    }

    /// Ollama deletes by name: if the tag was pulled for two runners, both go.
    async fn delete(&self, item: &Installed) -> Result<()> {
        let reference = Reference::parse(&item.id).ok_or_else(|| Error::NotFound(format!("'{}' is not an Ollama model", item.id)))?;
        self.api.delete(&reference.name.short()).await
    }

    async fn load(&self, item: &Installed, options: &LoadOptions) -> Result<()> {
        let reference = Reference::parse(&item.id).ok_or_else(|| Error::NotFound(format!("'{}' is not an Ollama model", item.id)))?;
        // A time to live of zero would unload it at once, which is not what loading means.
        let keep_alive = options.ttl_seconds.filter(|seconds| *seconds > 0);
        self.api.keep_alive(&reference, item.kind == Kind::Embedding, keep_alive, options.context).await
    }

    async fn unload(&self, item: &Installed) -> Result<()> {
        let reference = Reference::parse(&item.id).ok_or_else(|| Error::NotFound(format!("'{}' is not an Ollama model", item.id)))?;
        self.api.keep_alive(&reference, false, Some(0), None).await
    }

    async fn updates(&self, items: &[Installed]) -> Result<Vec<(String, UpdateState)>> {
        // The manifests on disk, for registries that word theirs differently each time.
        let images: HashMap<String, Image> = self.on_disk().await.into_iter().map(|found| (found.build.digest.to_lowercase(), found.build.image)).collect();
        let mut checks = Vec::new();
        for item in items.iter().filter(|item| item.runtime == Runtime::Ollama && !item.revision.is_empty()) {
            let Some(reference) = Reference::parse(&item.id) else { continue };
            let local = digest_hex(&item.revision).and_then(|hex| images.get(&hex.to_lowercase()));
            checks.push(self.check_update(reference, item, local));
        }
        let results: Vec<(String, Result<UpdateState>)> = futures_util::stream::iter(checks).buffer_unordered(CONCURRENCY).collect().await;

        let mut states = Vec::new();
        let mut first_error = None;
        for (id, result) in results {
            match result {
                Ok(state) => states.push((id, state)),
                // Gone from the registry, private, or the registry answered oddly: nothing
                // to compare with, which is said rather than left out.
                Err(Error::NotFound(_) | Error::Remote(_)) => states.push((id, UpdateState::Unknown)),
                Err(error) => first_error = first_error.or(Some(error)),
            }
        }
        match first_error {
            // Nothing could be checked at all: the network, most likely.
            Some(error) if states.is_empty() => Err(error),
            _ => Ok(states),
        }
    }

    async fn doctor(&self) -> Result<Vec<Finding>> {
        let Some(store) = self.store().await else { return Ok(Vec::new()) };
        blocking(move || store.diagnose(SystemTime::now())).await
    }

    /// Fixes are deletions, for good, of files inside the models folder.
    async fn fix(&self, finding: &Finding) -> Result<()> {
        let fixed = self.fix_in_store(finding).await;
        let setup = self.setup().await;
        fixed.map_err(|error| refused_by_owner(error, setup.service.user.as_deref()))
    }
}

/// A deletion the system refused, in words that say why: on Linux the models
/// folder belongs to the user the service runs as, and nobody else may delete in it.
fn refused_by_owner(error: Error, owner: Option<&str>) -> Error {
    match (&error, owner) {
        (Error::Io(io), Some(owner)) if io.kind() == std::io::ErrorKind::PermissionDenied => Error::Unsupported(format!(
            "Ollama's models folder belongs to the user '{owner}', and llmpull, running as you, may not delete in it. Ollama clears out what it no longer uses when it starts: `sudo systemctl restart ollama`"
        )),
        _ => error,
    }
}

impl Ollama {
    async fn fix_in_store(&self, finding: &Finding) -> Result<()> {
        let Some(store) = self.store().await else {
            return Err(Error::Unsupported("the models folder of this Ollama is not on this machine".into()));
        };
        let Some(broken) = finding.id.strip_prefix("broken:") else {
            let finding = finding.clone();
            return blocking(move || store.fix(&finding, SystemTime::now())).await?;
        };
        let reference = Reference::parse(broken).ok_or_else(|| Error::NotFound("that is no longer there to fix; check again".into()))?;
        let watch = store.clone();
        if blocking(move || watch.download_in_progress(SystemTime::now())).await? {
            // It may be this very model being pulled again, which repairs it.
            return Err(Error::other("a download seems to be running; try again once it has finished"));
        }
        match self.api.delete(&reference.name.short()).await {
            // Not running, or it does not list the model: take the files out ourselves.
            Err(Error::Unavailable(_) | Error::NotFound(_)) => blocking(move || store.remove(&reference.name)).await?,
            other => other,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{parse_ps, parse_tags};

    #[test]
    fn a_refused_deletion_says_whose_folder_it_is() {
        let denied = || Error::Io(std::io::Error::from(std::io::ErrorKind::PermissionDenied));
        let told = refused_by_owner(denied(), Some("ollama")).to_string();
        assert!(told.contains("belongs to the user 'ollama'") && told.contains("systemctl restart ollama"), "{told}");
        // Without a service user there is nothing more to say, and other errors are left as they are.
        assert!(matches!(refused_by_owner(denied(), None), Error::Io(_)));
        assert!(matches!(refused_by_owner(Error::NotFound("gone".into()), Some("ollama")), Error::NotFound(_)));
    }
    use crate::manifest::Manifest;

    fn site(model: &str, tag: Option<&str>, runner: Option<Runner>) -> Option<Target> {
        Some(Target::Site { model: ModelName::parse(model)?, tag: tag.map(str::to_string), runner })
    }

    fn hugging_face(repo: &str, quant: Option<&str>) -> Option<Target> {
        Some(Target::HuggingFace { repo: repo.into(), quant: quant.map(str::to_string) })
    }

    #[test]
    fn what_was_typed() {
        assert_eq!(parse_target("gemma4"), site("gemma4", None, None));
        assert_eq!(parse_target(" gemma4:12b "), site("gemma4:12b", Some("12b"), None));
        assert_eq!(parse_target("gemma4:12b@llamacpp"), site("gemma4:12b", Some("12b"), Some(Runner::LlamaCpp)));
        assert_eq!(parse_target("gemma4@mlx"), site("gemma4", None, Some(Runner::Mlx)));
        assert_eq!(parse_target("https://ollama.com/library/gemma4"), site("gemma4", None, None));
        assert_eq!(parse_target("https://ollama.com/library/gemma4:12b"), site("gemma4:12b", Some("12b"), None));
        assert_eq!(parse_target("ollama.com/library/gemma4/tags"), site("gemma4", None, None));
        assert_eq!(parse_target("https://ollama.com/huihui_ai/deephermes3"), site("huihui_ai/deephermes3", None, None));
        assert_eq!(parse_target("registry.ollama.ai/library/gemma4:12b"), site("gemma4:12b", Some("12b"), None));

        assert_eq!(parse_target("hf.co/unsloth/gemma-3-270m-it-GGUF:Q4_K_M"), hugging_face("unsloth/gemma-3-270m-it-GGUF", Some("Q4_K_M")));
        assert_eq!(parse_target("https://huggingface.co/unsloth/gemma-3-270m-it-GGUF/tree/main"), hugging_face("unsloth/gemma-3-270m-it-GGUF", None));
        assert_eq!(parse_target("HF.co/Org/Repo"), hugging_face("Org/Repo", None));
        // No site named: a name that says GGUF is a repository.
        assert_eq!(parse_target("unsloth/gemma-3-270m-it-GGUF"), hugging_face("unsloth/gemma-3-270m-it-GGUF", None));
        assert_eq!(parse_target("bartowski/Llama-3.2-3B-Instruct-GGUF:Q8_0"), hugging_face("bartowski/Llama-3.2-3B-Instruct-GGUF", Some("Q8_0")));
        // Otherwise it could be either, and ollama.com is asked first.
        let model = ModelName::parse("huihui_ai/deephermes3:8b").expect("a name");
        assert_eq!(parse_target("huihui_ai/deephermes3:8b"), Some(Target::Either { model, tag: Some("8b".into()), runner: None }));

        assert_eq!(parse_target(""), None);
        assert_eq!(parse_target("not a name"), None);
        assert_eq!(parse_target("gemma4:12b@warp"), None);
        assert_eq!(parse_target("hf.co/justowner"), None);
    }

    #[test]
    fn parameter_sizes() {
        assert_eq!(params_chip("268.10M"), "268m");
        assert_eq!(params_chip("11.9B"), "11.9b");
        assert_eq!(params_chip("8.0B"), "8b");
        assert_eq!(params_chip("1.24B"), "1.2b");
        assert_eq!(params_chip(""), "");
        assert_eq!(params_chip("large"), "");
        let named = ModelName::parse("gemma3:270m").expect("a name");
        assert_eq!(params_of(&named, "268.10M"), "270m");
        let unnamed = ModelName::parse("gemma3:latest").expect("a name");
        assert_eq!(params_of(&unnamed, "4.3B"), "4.3b");
    }

    #[test]
    fn kinds() {
        let caps = |list: &[&str]| -> Vec<String> { list.iter().map(|s| s.to_string()).collect() };
        assert_eq!(kind_of(&caps(&["completion", "tools", "vision"])), Kind::Llm);
        assert_eq!(kind_of(&caps(&["embedding"])), Kind::Embedding);
        assert_eq!(kind_of(&caps(&["image"])), Kind::Other);
        // Servers older than the capabilities field list plain language models.
        assert_eq!(kind_of(&[]), Kind::Llm);
        assert_eq!(notable(&caps(&["completion", "tools", "insert", "vision"])), caps(&["tools", "vision"]));
    }

    /// An installed build as the folder would show it.
    fn on_disk(reference: &str, digest: &str, manifest: &[u8], health: Health) -> OnDisk {
        let Manifest::Image(image) = Manifest::parse(manifest).expect("a manifest") else { panic!("expected an image") };
        OnDisk {
            build: LocalBuild { reference: Reference::parse(reference).expect("a reference"), digest: digest.into(), image },
            health,
            config: Config::parse(include_bytes!("../tests/fixtures/config_mlx.json")),
            modified: Some(SystemTime::UNIX_EPOCH + Duration::from_secs(1_800_000_000)),
        }
    }

    const MLX_DIGEST: &str = "3963be2b16735897054a438b91f1bc64bf454df624967280be2a2d41874131aa";
    const MLX_MANIFEST: &[u8] = include_bytes!("../tests/fixtures/manifest_mlx_child.json");
    const GGUF_MANIFEST: &[u8] = include_bytes!("../tests/fixtures/manifest_gguf_child.json");

    #[test]
    fn an_installed_gguf_model() {
        let listed = parse_tags(include_bytes!("../tests/fixtures/tags_gguf.json")).expect("parses");
        let running = parse_ps(include_bytes!("../tests/fixtures/ps_gguf.json")).expect("parses");
        let items = merge_installed(&listed, &running, &[]);
        assert_eq!(items.len(), 1);
        let item = &items[0];
        assert_eq!((item.id.as_str(), item.reference.as_str(), item.name.as_str()), ("gemma3:270m", "gemma3:270m", "gemma3:270m"));
        assert_eq!((item.format, item.kind, item.quant.label.as_str()), (Format::Gguf, Kind::Llm, "Q8_0"));
        assert_eq!((item.params.as_str(), item.arch.as_str(), item.size_bytes), ("270m", "gemma3", 291_554_930));
        assert_eq!(item.context, Some(32_768));
        assert_eq!(item.revision, "e7d36fb2c3b3293cfe56d55889867a064b3a2b22e98335f2e6e8a387e081d6be");
        assert!(item.capabilities.is_empty() && item.modified.is_some() && !item.bundled);
        // No folder was looked in, so nothing is claimed about its files.
        assert_eq!(item.health, Health::Unknown);

        assert_eq!(item.loaded.len(), 1);
        assert_eq!((item.loaded[0].instance.as_str(), item.loaded[0].size_bytes, item.loaded[0].context), ("gemma3:270m", 326_096_649, Some(4096)));
        assert!(item.loaded[0].expires.is_some());
    }

    #[test]
    fn an_installed_mlx_embedding_model() {
        let listed = parse_tags(include_bytes!("../tests/fixtures/tags_mlx.json")).expect("parses");
        let running = parse_ps(include_bytes!("../tests/fixtures/ps_gguf.json")).expect("parses");
        let disk = [on_disk("embeddinggemma-2:270m", MLX_DIGEST, MLX_MANIFEST, Health::Ok)];
        let items = merge_installed(&listed, &running, &disk);
        assert_eq!(items.len(), 1);
        let item = &items[0];
        assert_eq!((item.id.as_str(), item.format, item.kind), ("embeddinggemma-2:270m", Format::Mlx, Kind::Embedding));
        assert_eq!((item.quant.label.as_str(), item.quant.bits, item.params.as_str()), ("NVFP4", 4.0, "270m"));
        assert_eq!(item.capabilities, vec!["embedding"]);
        assert_eq!(item.health, Health::Ok);
        assert!(!item.is_loaded(), "another model being loaded is not this one");
    }

    #[test]
    fn the_runner_shows_when_it_is_not_ollamas_pick() {
        // The server lists the tag with the llama.cpp build's digest; the folder
        // knows that build is the list's second choice, and that the first is there too.
        let mut listed = parse_tags(include_bytes!("../tests/fixtures/tags_mlx.json")).expect("parses");
        let gguf_digest = "c21dd30c1e38444d3b4faa091407b6fa97221447b4965d74931d43d7f09bbbfd";
        listed[0].digest = gguf_digest.into();
        listed[0].details.format = "gguf".into();
        let disk = [
            on_disk("embeddinggemma-2:270m@llamacpp", gguf_digest, GGUF_MANIFEST, Health::Broken("1 file of 7 missing".into())),
            on_disk("embeddinggemma-2:270m", MLX_DIGEST, MLX_MANIFEST, Health::Ok),
            on_disk("unlisted:1b", &"1".repeat(64), GGUF_MANIFEST, Health::Ok),
        ];
        let items = merge_installed(&listed, &[], &disk);
        let ids: Vec<&str> = items.iter().map(|item| item.id.as_str()).collect();
        assert_eq!(ids, vec!["embeddinggemma-2:270m@llamacpp", "embeddinggemma-2:270m"]);
        assert!(items.iter().all(|item| item.reference == item.id && item.name == "embeddinggemma-2:270m"));
        assert!(items[0].health.is_broken());

        // The second build is described from the folder alone.
        assert_eq!((items[1].format, items[1].kind, items[1].revision.as_str()), (Format::Mlx, Kind::Embedding, MLX_DIGEST));
        assert_eq!((items[1].quant.label.as_str(), items[1].size_bytes), ("NVFP4", 269_223_378 + 5_181 + 203));
        assert!(items[1].modified.is_some());
    }

    #[test]
    fn a_cloud_stub_is_listed_as_what_it_is() {
        let listed = parse_tags(include_bytes!("../tests/fixtures/tags_cloud.json")).expect("parses");
        let items = merge_installed(&listed, &[], &[]);
        assert_eq!((items[0].id.as_str(), items[0].format, items[0].size_bytes), ("gemma4:cloud", Format::Other, 312));
        assert_eq!(items[0].capabilities, vec!["thinking", "tools", "vision"]);
    }

    #[test]
    fn construction_touches_nothing() {
        let dir = tempfile::tempdir().expect("a temporary folder");
        let ctx = Context::with(llmpull_core::store::Cache::new(dir.path()), llmpull_core::hardware::Hardware::default()).expect("a context");
        let ollama = Ollama::new(ctx);
        assert_eq!(ollama.runtime(), Runtime::Ollama);
        assert!(ollama.caps().resumes && ollama.caps().loads);
        assert!(std::fs::read_dir(dir.path()).expect("the folder").next().is_none());
    }
}
