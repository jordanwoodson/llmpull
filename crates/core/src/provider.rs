//! The interface every runtime adapter implements.

use std::time::Duration;

use async_trait::async_trait;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::hardware::Hardware;
use crate::store::Cache;
use crate::types::*;
use crate::{Error, Result, USER_AGENT};

/// What an adapter is given to work with. Cheap to clone.
#[derive(Clone)]
pub struct Context {
    /// For web sites and APIs. Follows redirects, sends a generic user agent, no credentials.
    pub http: reqwest::Client,
    pub cache: Cache,
    pub hw: Hardware,
}

impl Context {
    pub fn new() -> Result<Context> {
        Ok(Context { http: http_client()?, cache: Cache::default_location(), hw: Hardware::detect() })
    }

    /// For tests: a cache in the given folder and the hardware given.
    pub fn with(cache: Cache, hw: Hardware) -> Result<Context> {
        Ok(Context { http: http_client()?, cache, hw })
    }
}

pub fn http_client() -> Result<reqwest::Client> {
    reqwest::Client::builder()
        .user_agent(USER_AGENT)
        .connect_timeout(Duration::from_secs(10))
        .read_timeout(Duration::from_secs(60))
        .build()
        .map_err(Error::from)
}

/// A runtime on this Mac: what it has, what it can get, and how to manage it.
///
/// Methods a runtime has no notion of keep their default, which answers with
/// nothing or with `Error::Unsupported` and a reason fit to show the user.
#[async_trait]
pub trait Provider: Send + Sync {
    fn runtime(&self) -> Runtime;

    fn caps(&self) -> Caps;

    /// Never fails: a runtime that isn't running is a status, not an error.
    async fn status(&self) -> Status;

    /// Facts for the runtime's Health view, as label and value: engines, default context, models folder…
    async fn info(&self) -> Vec<(String, String)> {
        Vec::new()
    }

    /// Everything on disk, with what is loaded marked and each model's health checked
    /// as far as the runtime's storage allows.
    async fn installed(&self) -> Result<Vec<Installed>>;

    /// The runtime's own curated list, whole. Served from the cache unless
    /// `refresh` is set or the cache is older than the adapter thinks wise.
    async fn catalog(&self, _refresh: bool) -> Result<Vec<ModelCard>> {
        Ok(Vec::new())
    }

    /// A search beyond the curated list, on the runtime's own site (Ollama's community uploads).
    async fn search(&self, _query: &str) -> Result<Vec<ModelCard>> {
        Ok(Vec::new())
    }

    /// What this runtime could download for a card, whichever source the card
    /// is from. Empty when it offers nothing for it (an MLX repository and a
    /// runtime that only takes GGUF, say). Every build has its fit filled in.
    async fn builds(&self, card: &ModelCard) -> Result<Vec<Build>>;

    /// For the command line: turn what a user typed ('qwen3.5:9b',
    /// 'owner/repo', a Hugging Face URL) into one build. With no `quant`, the
    /// best choice for this Mac.
    async fn resolve(&self, reference: &str, quant: Option<&str>) -> Result<Build>;

    /// Download a build, reporting progress until it is installed. Returns
    /// `Error::Cancelled` promptly once `cancel` fires, having told the runtime to stop.
    async fn download(&self, build: &Build, progress: mpsc::Sender<Progress>, cancel: CancellationToken) -> Result<()>;

    /// Remove an installed model for good.
    async fn delete(&self, item: &Installed) -> Result<()>;

    async fn load(&self, _item: &Installed, _options: &LoadOptions) -> Result<()> {
        Err(Error::Unsupported(self.caps().no_load_reason))
    }

    /// Unload every loaded instance of the model.
    async fn unload(&self, _item: &Installed) -> Result<()> {
        Err(Error::Unsupported(self.caps().no_load_reason))
    }

    /// For each model given, whether a different build is now published under
    /// its name. One entry per model that could be checked, keyed by `Installed::id`.
    async fn updates(&self, _items: &[Installed]) -> Result<Vec<(String, UpdateState)>> {
        Ok(Vec::new())
    }

    /// Look for what is wrong or left over in the runtime's storage: models
    /// missing files, partial downloads nobody is continuing, data no model refers to.
    async fn doctor(&self) -> Result<Vec<Finding>> {
        Ok(Vec::new())
    }

    /// Do what `Finding::fix` says.
    async fn fix(&self, _finding: &Finding) -> Result<()> {
        Err(Error::Unsupported("nothing to fix from here".into()))
    }
}
