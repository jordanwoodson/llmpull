//! MLX models in the Hugging Face hub cache, where `mlx_lm`, `mlx_vlm` and
//! anything else built on `huggingface_hub` look for them.
//!
//! There is no server behind this runtime: the cache is a folder. llmpull
//! itself downloads from the Hub into it (`download`), reads what is there
//! (`scan`), checks it (`doctor`) and deletes from it (`remove`), keeping to
//! the layout `huggingface_hub` writes (`layout`, `shared`) so that each sees
//! what the other put there.
//!
//! The cache is shared with every other tool on the machine that uses the
//! Hub. Only repositories positively identified as MLX models are ever
//! listed, reported on or removed; `scan` documents the test.

mod doctor;
mod download;
mod layout;
mod plan;
mod remove;
mod safetensors;
mod scan;
mod shared;
#[cfg(test)]
mod testserver;

use std::path::PathBuf;
use std::time::Duration;

use async_trait::async_trait;
use futures_util::StreamExt;
use futures_util::stream;
use llmpull_core::hf::{self, HfRepo};
use llmpull_core::{
    Build, Caps, Context, Error, Finding, Format, Installed, ModelCard, Progress, Provider, Result, Runtime, Source, Status, UpdateState, fmt,
};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::download::{Fetcher, Record};
use crate::layout::Layout;

/// How long what the Hub said about a repository is reused while browsing.
/// A download always asks again.
const REPO_FRESH_FOR: Duration = Duration::from_secs(10 * 60);
/// Repositories asked about at once when checking for updates.
const PARALLEL_CHECKS: usize = 4;

/// The Hugging Face cache as a runtime.
pub struct HfCache {
    ctx: Context,
    layout: Layout,
}

impl HfCache {
    /// The cache `huggingface_hub` uses in this environment: `$HF_HUB_CACHE`,
    /// else `$HF_HOME/hub`, else `~/.cache/huggingface/hub`.
    pub fn new(ctx: Context) -> HfCache {
        HfCache { ctx, layout: Layout::from_env() }
    }

    /// A cache in a folder of the caller's choosing, whatever the environment says.
    pub fn at(ctx: Context, cache_dir: impl Into<PathBuf>) -> HfCache {
        HfCache { ctx, layout: Layout::new(cache_dir) }
    }

    /// Run file-system work off the async threads.
    async fn blocking<T: Send + 'static>(&self, work: impl FnOnce(&Layout, &Context) -> Result<T> + Send + 'static) -> Result<T> {
        let (layout, ctx) = (self.layout.clone(), self.ctx.clone());
        tokio::task::spawn_blocking(move || work(&layout, &ctx)).await.map_err(|error| Error::other(format!("reading the cache failed: {error}")))?
    }

    /// What the Hub says about a repository, reusing a recent answer.
    async fn repo(&self, id: &str) -> Result<HfRepo> {
        let key = format!("hfcache-repo-{id}");
        if let Some(repo) = self.ctx.cache.get::<HfRepo>(&key, REPO_FRESH_FOR) {
            return Ok(repo);
        }
        self.repo_now(id).await
    }

    async fn repo_now(&self, id: &str) -> Result<HfRepo> {
        let repo = hf::repo(&self.ctx.http, id).await?;
        self.ctx.cache.put(&format!("hfcache-repo-{id}"), &repo);
        Ok(repo)
    }
}

/// Why a repository that is not MLX is not for this runtime.
fn not_mlx(repo: &HfRepo) -> Error {
    let what = match repo.format() {
        Format::Gguf => "a GGUF repository",
        _ => "not an MLX repository",
    };
    Error::Unsupported(format!("{} is {what}: the Hugging Face cache takes MLX models only", repo.id))
}

/// The first of `names` found in a folder of `$PATH`.
fn on_path(names: &[&str]) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path).flat_map(|dir| names.iter().map(move |name| dir.join(name))).find(|candidate| candidate.is_file())
}

#[async_trait]
impl Provider for HfCache {
    fn runtime(&self) -> Runtime {
        Runtime::HfCache
    }

    fn caps(&self) -> Caps {
        Caps {
            resumes: true,
            loads: false,
            no_load_reason:
                "The Hugging Face cache is only storage: models in it are loaded by mlx-lm or your own code, not by a server llmpull could ask."
                    .into(),
        }
    }

    async fn status(&self) -> Status {
        let root = self.layout.root();
        // The folder itself is shown as the models folder; only its absence needs saying.
        let detail = if root.is_dir() { String::new() } else { "not created yet; the first download creates it".to_string() };
        // A folder is always 'running': there is nothing to start.
        Status { running: true, version: String::new(), detail, models_dir: Some(root.to_path_buf()) }
    }

    async fn info(&self) -> Vec<(String, String)> {
        let mut facts = Vec::new();
        if let Ok(scan) = self.blocking(|layout, _| Ok(scan::scan(layout)?)).await {
            let bytes: u64 = scan.models.iter().map(|model| model.installed.size_bytes).sum();
            let models = match scan.models.len() {
                0 => "none".to_string(),
                count => format!("{count} · {}", fmt::human_bytes(bytes)),
            };
            facts.push(("MLX models".into(), models));
            if !scan.others.is_empty() {
                facts.push(("Other repositories".into(), format!("{} (not MLX models; left alone)", scan.others.len())));
            }
        }
        // Whether there is one, never what it is.
        facts.push(("Hugging Face token".into(), if hf::token().is_some() { "yes" } else { "no" }.into()));
        let found = |tool: Option<PathBuf>| tool.map(|path| path.display().to_string()).unwrap_or_else(|| "not on PATH".into());
        facts.push(("mlx_lm".into(), found(on_path(&["mlx_lm", "mlx_lm.generate"]))));
        facts.push(("hf".into(), found(on_path(&["hf"]))));
        facts
    }

    async fn installed(&self) -> Result<Vec<Installed>> {
        self.blocking(|layout, _| Ok(scan::scan(layout)?.models.into_iter().map(|model| model.installed).collect())).await
    }

    async fn builds(&self, card: &ModelCard) -> Result<Vec<Build>> {
        // Only Hugging Face repositories can go into its cache, and only those not already known to be something else.
        if card.source != Source::HuggingFace || !(card.formats.is_empty() || card.formats.contains(&Format::Mlx)) {
            return Ok(Vec::new());
        }
        let repo = self.repo(&card.id).await?;
        if repo.format() != Format::Mlx {
            return Ok(Vec::new());
        }
        Ok(vec![plan::build_for(&repo, &self.ctx)])
    }

    async fn resolve(&self, reference: &str, quant: Option<&str>) -> Result<Build> {
        let Some(id) = hf::repo_id(reference) else {
            return Err(Error::NotFound(format!("'{reference}' is not a Hugging Face repository: give 'owner/name' or its huggingface.co address")));
        };
        let repo = self.repo_now(&id).await?;
        if repo.format() != Format::Mlx {
            return Err(not_mlx(&repo));
        }
        let build = plan::build_for(&repo, &self.ctx);
        // An MLX repository holds one quantization; a different one is a different repository.
        if let Some(asked) = quant.map(llmpull_core::quant::canonical).filter(|asked| !asked.is_empty()) {
            // '4bit' also asks for '4bit-DWQ': the name only says more.
            let label = build.quant.label.to_ascii_lowercase();
            let asked_lower = asked.to_ascii_lowercase();
            if label != asked_lower && !label.starts_with(&format!("{asked_lower}-")) {
                let has = if build.quant.is_known() { build.quant.label.as_str() } else { "one unnamed quantization" };
                return Err(Error::NotFound(format!(
                    "{} is {has}, not {asked}: each MLX quantization is a repository of its own, usually named for it",
                    repo.id
                )));
            }
        }
        Ok(build)
    }

    async fn download(&self, build: &Build, progress: mpsc::Sender<Progress>, cancel: CancellationToken) -> Result<()> {
        if build.runtime != Runtime::HfCache {
            return Err(Error::other(format!("{} is not a build for the Hugging Face cache", build.reference)));
        }
        let repo = tokio::select! {
            biased;
            _ = cancel.cancelled() => return Err(Error::Cancelled),
            repo = self.repo_now(&build.reference) => repo?,
        };
        if repo.format() != Format::Mlx {
            return Err(not_mlx(&repo));
        }

        // Kept until the download is whole, so that what a stopped one leaves can be recognised (see `doctor`).
        let record =
            Record { repo: repo.id.clone(), commit: repo.sha.clone(), total_bytes: plan::needed_files(&repo).iter().map(|file| file.size).sum() };
        self.ctx.cache.put(&Record::key(&repo.id), &record);

        let fetcher = Fetcher {
            http: self.ctx.http.clone(),
            endpoint: hf::HUB.to_string(),
            token: hf::token(),
            layout: self.layout.clone(),
            retry_pause: Duration::from_secs(1),
        };
        fetcher.fetch(&repo, &progress, &cancel).await?;
        self.ctx.cache.remove(&Record::key(&repo.id));
        Ok(())
    }

    async fn delete(&self, item: &Installed) -> Result<()> {
        if item.runtime != Runtime::HfCache {
            return Err(Error::other(format!("{} is not in the Hugging Face cache", item.id)));
        }
        let id = item.id.clone();
        self.blocking(move |layout, ctx| {
            // Looked up afresh among the MLX models there are now: nothing else can be deleted from here.
            let scan = scan::scan(layout)?;
            let Some(model) = scan.model(&id) else {
                return Err(Error::NotFound(format!("{id} is not an MLX model in {}", layout.root().display())));
            };
            remove::remove_repo(layout, &model.repo)?;
            ctx.cache.remove(&Record::key(&id));
            Ok(())
        })
        .await
    }

    async fn updates(&self, items: &[Installed]) -> Result<Vec<(String, UpdateState)>> {
        let mine: Vec<&Installed> = items.iter().filter(|item| item.runtime == Runtime::HfCache && !item.revision.is_empty()).collect();
        let questions: Vec<_> = mine.iter().map(|item| self.repo_now(&item.id)).collect();
        let answers: Vec<Result<HfRepo>> = stream::iter(questions).buffered(PARALLEL_CHECKS).collect().await;

        let mut states = Vec::new();
        let mut failure = None;
        for (item, answer) in mine.into_iter().zip(answers) {
            match answer {
                Ok(repo) if repo.sha == item.revision => states.push((item.id.clone(), UpdateState::Current)),
                Ok(repo) => {
                    let short = |commit: &str| commit.chars().take(7).collect::<String>();
                    let when = repo.last_modified.map(|at| format!(", changed {} ago", fmt::relative_time(Some(at)))).unwrap_or_default();
                    states.push((
                        item.id.clone(),
                        UpdateState::Available(format!("main is now {}{when}; installed is {}", short(&repo.sha), short(&item.revision))),
                    ));
                }
                // One repository that cannot be asked about (renamed, made private) says nothing of the others.
                Err(error) => failure = Some(error),
            }
        }
        match failure {
            // Nothing could be checked at all: that is worth saying (offline, most likely).
            Some(error) if states.is_empty() => Err(error),
            _ => Ok(states),
        }
    }

    async fn doctor(&self) -> Result<Vec<Finding>> {
        self.blocking(|layout, ctx| doctor::check(layout, &ctx.cache)).await
    }

    async fn fix(&self, finding: &Finding) -> Result<()> {
        if finding.runtime != Runtime::HfCache {
            return Err(Error::other("not a finding of the Hugging Face cache"));
        }
        let id = finding.id.clone();
        self.blocking(move |layout, ctx| doctor::fix(layout, &ctx.cache, &id)).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scan::tests::{COMMIT, FakeRepo};
    use llmpull_core::hardware::Hardware;
    use llmpull_core::store::Cache;
    use llmpull_core::{Health, Kind, LoadOptions};
    use std::path::Path;

    const REPO: &str = "mlx-community/Tiny-4bit";

    /// A provider over an empty cache in a temporary folder.
    fn provider(dir: &Path) -> HfCache {
        let hw = Hardware { chip: "Test".into(), ram: 64 << 30, metal_budget: 48 << 30, ..Hardware::default() };
        let ctx = Context::with(Cache::new(dir.join("llmpull")), hw).unwrap();
        HfCache::at(ctx, dir.join("hub"))
    }

    fn card(source: Source, id: &str, formats: &[Format]) -> ModelCard {
        let mut card = ModelCard::new(source, id);
        card.formats = formats.to_vec();
        card
    }

    #[tokio::test]
    async fn describes_itself() {
        let dir = tempfile::tempdir().unwrap();
        let provider = provider(dir.path());
        assert_eq!(provider.runtime(), Runtime::HfCache);
        let caps = provider.caps();
        assert!(caps.resumes && !caps.loads && caps.no_load_reason.contains("mlx-lm"));

        let status = provider.status().await;
        assert!(status.running && status.detail.contains("not created yet"));
        assert_eq!(status.models_dir.as_deref(), Some(dir.path().join("hub").as_path()));
        assert!(provider.installed().await.unwrap().is_empty());
        assert!(provider.doctor().await.unwrap().is_empty());

        FakeRepo::new(&provider.layout, REPO).mlx_model(COMMIT);
        FakeRepo::new(&provider.layout, "adefossez/HTDemucs-6s").file(COMMIT, "5c90dfd2.safetensors", b"weights");
        assert_eq!(provider.status().await.detail, "", "an existing folder needs no remark");
        let info = provider.info().await;
        let fact = |label: &str| info.iter().find(|(name, _)| name == label).map(|(_, value)| value.as_str());
        assert!(fact("MLX models").is_some_and(|value| value.starts_with("1 · ")));
        assert_eq!(fact("Other repositories"), Some("1 (not MLX models; left alone)"));
        assert!(matches!(fact("Hugging Face token"), Some("yes" | "no")));
        assert!(fact("mlx_lm").is_some() && fact("hf").is_some());
    }

    #[tokio::test]
    async fn loading_is_refused_with_the_reason() {
        let dir = tempfile::tempdir().unwrap();
        let provider = provider(dir.path());
        let item = Installed::new(Runtime::HfCache, REPO);
        for refusal in [provider.load(&item, &LoadOptions::default()).await, provider.unload(&item).await] {
            assert!(matches!(refusal, Err(Error::Unsupported(reason)) if reason.contains("only storage")));
        }
    }

    #[tokio::test]
    async fn offers_nothing_for_cards_that_are_not_mlx_repositories() {
        // None of these may reach the network: the test would fail offline if they did.
        let dir = tempfile::tempdir().unwrap();
        let provider = provider(dir.path());
        for card in [
            card(Source::HuggingFace, "bartowski/Qwen3.5-9B-GGUF", &[Format::Gguf]),
            card(Source::LmStudio, "qwen3.5", &[Format::Mlx, Format::Gguf]),
            card(Source::Ollama, "qwen3.5", &[]),
            card(Source::OllamaCommunity, "someone/qwen3.5", &[Format::Mlx]),
        ] {
            assert_eq!(provider.builds(&card).await.unwrap(), [], "{}", card.id);
        }
    }

    #[tokio::test]
    async fn builds_come_from_what_the_hub_said() {
        let dir = tempfile::tempdir().unwrap();
        let provider = provider(dir.path());
        // A recent answer from the Hub, as `repo` keeps it.
        let repo = HfRepo {
            id: REPO.into(),
            sha: COMMIT.into(),
            tags: vec!["mlx".into()],
            quant_bits: 4.0,
            files: vec![
                hf::HfFile { path: "config.json".into(), size: 100, sha256: String::new() },
                hf::HfFile { path: "model.safetensors".into(), size: 900, sha256: "ab".repeat(32) },
                hf::HfFile { path: "README.md".into(), size: 50, sha256: String::new() },
            ],
            ..HfRepo::default()
        };
        provider.ctx.cache.put(&format!("hfcache-repo-{REPO}"), &repo);
        let builds = provider.builds(&card(Source::HuggingFace, REPO, &[Format::Mlx])).await.unwrap();
        assert_eq!(builds.len(), 1);
        assert_eq!((builds[0].reference.as_str(), builds[0].size_bytes, builds[0].quant.label.as_str()), (REPO, 1000, "4bit"));
        assert_eq!(builds[0].key(), "hf:mlx-community/tiny-4bit");

        // A repository that turns out not to be MLX, for a card that didn't know.
        let gguf = HfRepo { id: "someone/Model-GGUF".into(), tags: vec!["gguf".into()], ..HfRepo::default() };
        provider.ctx.cache.put("hfcache-repo-someone/Model-GGUF", &gguf);
        assert_eq!(provider.builds(&card(Source::HuggingFace, "someone/Model-GGUF", &[])).await.unwrap(), []);
    }

    #[tokio::test]
    async fn resolve_refuses_what_is_not_a_repository() {
        let dir = tempfile::tempdir().unwrap();
        let provider = provider(dir.path());
        for reference in ["qwen3.5:9b", "justaname", ""] {
            let refusal = provider.resolve(reference, None).await.unwrap_err();
            assert!(matches!(&refusal, Error::NotFound(text) if text.contains("not a Hugging Face repository")), "{reference}: {refusal}");
        }
    }

    #[tokio::test]
    async fn deletes_only_mlx_models_of_this_cache() {
        let dir = tempfile::tempdir().unwrap();
        let provider = provider(dir.path());
        FakeRepo::new(&provider.layout, REPO).mlx_model(COMMIT);
        let demucs = FakeRepo::new(&provider.layout, "adefossez/HTDemucs-6s");
        demucs.file(COMMIT, "5c90dfd2.safetensors", b"weights");
        demucs.main(COMMIT);

        // A repository that is there but is not an MLX model, one that is not there, a path, another runtime's model.
        for id in ["adefossez/HTDemucs-6s", "mlx-community/Absent-4bit", "../..", "/etc"] {
            let refusal = provider.delete(&Installed::new(Runtime::HfCache, id)).await.unwrap_err();
            assert!(matches!(&refusal, Error::NotFound(text) if text.contains("is not an MLX model")), "{id}: {refusal}");
        }
        assert!(provider.delete(&Installed::new(Runtime::Ollama, REPO)).await.is_err());
        assert!(provider.layout.snapshot_dir("adefossez/HTDemucs-6s", COMMIT).join("5c90dfd2.safetensors").exists());
        assert_eq!(provider.installed().await.unwrap().len(), 1);

        let listed = provider.installed().await.unwrap();
        assert_eq!((listed[0].kind, &listed[0].health), (Kind::Llm, &Health::Ok));
        provider.delete(&listed[0]).await.unwrap();
        assert!(provider.installed().await.unwrap().is_empty());
        assert!(!provider.layout.repo_dir(REPO).exists());
        assert!(provider.layout.repo_dir("adefossez/HTDemucs-6s").join("refs/main").exists());
    }

    #[tokio::test]
    async fn doctor_and_fix_go_through_the_provider() {
        let dir = tempfile::tempdir().unwrap();
        let provider = provider(dir.path());
        let repo = FakeRepo::new(&provider.layout, REPO);
        repo.mlx_model(COMMIT);
        repo.blob(b"unused");

        let findings = provider.doctor().await.unwrap();
        assert_eq!(findings.len(), 1);
        assert_eq!(findings[0].runtime, Runtime::HfCache);
        provider.fix(&findings[0]).await.unwrap();
        assert!(provider.doctor().await.unwrap().is_empty());

        let mut foreign = findings[0].clone();
        foreign.runtime = Runtime::Ollama;
        assert!(provider.fix(&foreign).await.is_err());
    }

    #[tokio::test]
    async fn updates_skip_what_is_not_this_runtimes() {
        let dir = tempfile::tempdir().unwrap();
        let provider = provider(dir.path());
        // Nothing of this runtime's to ask about: no request, no entries.
        let other = Installed::new(Runtime::Ollama, "qwen3.5:9b");
        assert_eq!(provider.updates(&[other]).await.unwrap(), []);
    }
}
