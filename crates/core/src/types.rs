//! The data model: a model card has builds, and a build may be installed in a runtime.

use std::path::PathBuf;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::{family, quant};

/// Something on this Mac that stores and runs models.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Runtime {
    LmStudio,
    Ollama,
    /// MLX models in the Hugging Face cache, where mlx-lm and tools built on it look.
    #[serde(rename = "hf")]
    HfCache,
}

impl Runtime {
    pub const ALL: [Runtime; 3] = [Runtime::LmStudio, Runtime::Ollama, Runtime::HfCache];

    /// What the command line calls it.
    pub fn id(self) -> &'static str {
        match self {
            Runtime::LmStudio => "lmstudio",
            Runtime::Ollama => "ollama",
            Runtime::HfCache => "hf",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Runtime::LmStudio => "LM Studio",
            Runtime::Ollama => "Ollama",
            Runtime::HfCache => "HF cache",
        }
    }

    pub fn parse(text: &str) -> Option<Runtime> {
        match text.trim().to_ascii_lowercase().as_str() {
            "lmstudio" | "lms" | "lm-studio" | "lm studio" => Some(Runtime::LmStudio),
            "ollama" | "oll" => Some(Runtime::Ollama),
            "hf" | "hfcache" | "hf-cache" | "mlx" | "huggingface" => Some(Runtime::HfCache),
            _ => None,
        }
    }
}

impl std::fmt::Display for Runtime {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.label())
    }
}

/// How the weights are packaged, which decides the engine that runs them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Format {
    /// Safetensors for Apple's MLX. In Ollama these are its own tensor builds (nvfp4, mxfp8…).
    Mlx,
    Gguf,
    #[default]
    Other,
}

impl Format {
    pub fn label(self) -> &'static str {
        match self {
            Format::Mlx => "MLX",
            Format::Gguf => "GGUF",
            Format::Other => "—",
        }
    }

    pub fn parse(text: &str) -> Format {
        match text.trim().to_ascii_lowercase().as_str() {
            "mlx" | "safetensors" => Format::Mlx,
            "gguf" => Format::Gguf,
            _ => Format::Other,
        }
    }
}

impl std::fmt::Display for Format {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.label())
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    #[default]
    Llm,
    Embedding,
    Other,
}

impl Kind {
    pub fn label(self) -> &'static str {
        match self {
            Kind::Llm => "LLM",
            Kind::Embedding => "embedding",
            Kind::Other => "other",
        }
    }
}

/// A quantization as named by whoever made the build, with its approximate bits per weight.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Quant {
    /// 'Q4_K_M', '8bit', '4bit-DWQ', 'NVFP4'. Empty when nothing names one.
    pub label: String,
    /// Approximate bits per weight; 0 when unknown.
    pub bits: f32,
}

impl Quant {
    /// From a label alone, with the bits worked out from the name.
    pub fn named(label: &str) -> Quant {
        let label = quant::canonical(label);
        let bits = quant::bits(&label);
        Quant { label, bits }
    }

    /// When the runtime or the model's config says exactly how many bits.
    pub fn with_bits(label: &str, bits: f32) -> Quant {
        Quant { label: quant::canonical(label), bits }
    }

    pub fn is_known(&self) -> bool {
        !self.label.is_empty()
    }
}

/// How a build would run on this Mac.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Fit {
    #[default]
    Unknown,
    /// Fits in the memory Metal may use.
    Full,
    /// Loads, but past the Metal budget or leaving little for anything else.
    Tight,
    /// The runtime says only part of it would be on the GPU.
    Partial,
    TooBig,
    /// Cannot run here whatever its size (wrong platform, missing engine).
    Unsupported,
}

impl Fit {
    /// Best first, for sorting.
    pub fn rank(self) -> u8 {
        match self {
            Fit::Full => 0,
            Fit::Tight => 1,
            Fit::Partial => 2,
            Fit::Unknown => 3,
            Fit::TooBig => 4,
            Fit::Unsupported => 5,
        }
    }

    pub fn runs(self) -> bool {
        matches!(self, Fit::Full | Fit::Tight | Fit::Partial | Fit::Unknown)
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FitInfo {
    pub verdict: Fit,
    /// Memory it is expected to need once loaded; 0 when unknown.
    pub need_bytes: u64,
    /// True when the runtime itself gave the verdict, false when llmpull estimated it.
    pub by_runtime: bool,
}

/// Where a model card was found.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Source {
    /// lmstudio.ai's curated catalog.
    LmStudio,
    /// ollama.com's library.
    Ollama,
    /// A user upload on ollama.com.
    OllamaCommunity,
    /// A Hugging Face repository.
    HuggingFace,
}

impl Source {
    pub fn label(self) -> &'static str {
        match self {
            Source::LmStudio => "LM Studio catalog",
            Source::Ollama => "Ollama library",
            Source::OllamaCommunity => "Ollama community",
            Source::HuggingFace => "Hugging Face",
        }
    }
}

/// One entry in a list of models to choose from: a catalog family, a library
/// model or a Hugging Face repository. It says nothing about files; `Build`s do.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelCard {
    pub source: Source,
    /// The source's own name for it: 'gemma-4' (lmstudio.ai), 'gemma4' or
    /// 'user/model' (ollama.com), 'org/Repo-GGUF' (Hugging Face).
    pub id: String,
    /// 'Gemma 4'. Empty when the id is all there is.
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub description: String,
    /// 'tools', 'vision', 'thinking', 'embedding', 'audio'.
    #[serde(default)]
    pub capabilities: Vec<String>,
    /// Parameter-size chips: '4b', '12b', 'e4b'.
    #[serde(default)]
    pub sizes: Vec<String>,
    /// The formats it is known to come in. Empty when not known yet.
    #[serde(default)]
    pub formats: Vec<Format>,
    #[serde(default)]
    pub downloads: u64,
    #[serde(default)]
    pub likes: u64,
    #[serde(default)]
    pub updated: Option<DateTime<Utc>>,
    /// Needs terms accepted on the site before it can be downloaded.
    #[serde(default)]
    pub gated: bool,
    /// Runs only on the vendor's cloud; nothing to download.
    #[serde(default)]
    pub cloud_only: bool,
    #[serde(default)]
    pub url: String,
}

impl ModelCard {
    pub fn new(source: Source, id: impl Into<String>) -> ModelCard {
        ModelCard {
            source,
            id: id.into(),
            title: String::new(),
            description: String::new(),
            capabilities: Vec::new(),
            sizes: Vec::new(),
            formats: Vec::new(),
            downloads: 0,
            likes: 0,
            updated: None,
            gated: false,
            cloud_only: false,
            url: String::new(),
        }
    }

    pub fn label(&self) -> &str {
        if self.title.is_empty() { &self.id } else { &self.title }
    }

    /// The same for the same model whichever source lists it: 'gemma4', 'qwen3.5'.
    pub fn family(&self) -> String {
        family::key(&self.id)
    }

    /// Unique across sources.
    pub fn key(&self) -> String {
        format!("{:?}:{}", self.source, self.id).to_lowercase()
    }
}

/// One thing a runtime can download: a file, a folder or a tag, at one quantization.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Build {
    pub runtime: Runtime,
    /// What the runtime's adapter downloads, and what `Installed::reference`
    /// equals afterwards: 'qwen3.5:9b-nvfp4' (Ollama),
    /// 'lmstudio-community/Qwen3.5-9B-MLX-8bit' or 'owner/repo/file.gguf'
    /// (LM Studio), 'mlx-community/Qwen3.5-9B-8bit' (HF cache).
    pub reference: String,
    /// Short name for a table row: 'qwen3.5-9b', '9b-nvfp4'.
    pub name: String,
    pub format: Format,
    #[serde(default)]
    pub quant: Quant,
    /// '9b'. Empty when not known.
    #[serde(default)]
    pub params: String,
    #[serde(default)]
    pub size_bytes: u64,
    #[serde(default)]
    pub fit: FitInfo,
    /// The model's maximum context, when the source says.
    #[serde(default)]
    pub context: Option<u64>,
    /// The runtime's or the publisher's own pick among its siblings.
    #[serde(default)]
    pub recommended: bool,
    /// Other names for exactly the same build ('latest', '9b').
    #[serde(default)]
    pub aliases: Vec<String>,
    #[serde(default)]
    pub updated: Option<DateTime<Utc>>,
    /// False when it is listed but cannot be downloaded; `note` says why.
    #[serde(default = "yes")]
    pub downloadable: bool,
    /// Anything the user should know: why it can't be downloaded, 'cloud', 'gated'.
    #[serde(default)]
    pub note: String,
    /// The runtime's own command for the same download, to copy.
    #[serde(default)]
    pub command: String,
}

fn yes() -> bool {
    true
}

impl Build {
    pub fn new(runtime: Runtime, reference: impl Into<String>, format: Format) -> Build {
        let reference = reference.into();
        Build {
            runtime,
            name: reference.clone(),
            reference,
            format,
            quant: Quant::default(),
            params: String::new(),
            size_bytes: 0,
            fit: FitInfo::default(),
            context: None,
            recommended: false,
            aliases: Vec::new(),
            updated: None,
            downloadable: true,
            note: String::new(),
            command: String::new(),
        }
    }

    /// Unique across runtimes; also the key of a download in the queue.
    pub fn key(&self) -> String {
        format!("{}:{}", self.runtime.id(), self.reference.to_lowercase())
    }
}

/// A model loaded in a runtime's memory right now.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Loaded {
    /// What `unload` needs: LM Studio's instance id, Ollama's model name.
    pub instance: String,
    /// Memory it occupies; 0 when the runtime doesn't say.
    #[serde(default)]
    pub size_bytes: u64,
    #[serde(default)]
    pub context: Option<u64>,
    /// When the runtime will unload it on its own.
    #[serde(default)]
    pub expires: Option<DateTime<Utc>>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase", tag = "state", content = "problem")]
pub enum Health {
    /// Checked and complete.
    Ok,
    /// Not checked (the runtime keeps it somewhere llmpull can't inspect).
    #[default]
    Unknown,
    /// Listed as installed but not usable. The text says what is wrong.
    Broken(String),
}

impl Health {
    pub fn is_broken(&self) -> bool {
        matches!(self, Health::Broken(_))
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase", tag = "state", content = "detail")]
pub enum UpdateState {
    #[default]
    Unknown,
    Current,
    /// A different build is published under the same name. The text says what changed.
    Available(String),
}

/// A model a runtime has on disk.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Installed {
    pub runtime: Runtime,
    /// Unique within the runtime, and what its delete/load take:
    /// LM Studio's model key, Ollama's 'name:tag', the repository in the HF cache.
    pub id: String,
    /// What to show.
    pub name: String,
    /// Equals `Build::reference` for the build this came from, so the two can be matched.
    pub reference: String,
    #[serde(default)]
    pub kind: Kind,
    #[serde(default)]
    pub format: Format,
    #[serde(default)]
    pub quant: Quant,
    #[serde(default)]
    pub params: String,
    #[serde(default)]
    pub arch: String,
    #[serde(default)]
    pub size_bytes: u64,
    /// Where its files are, when it is a plain file or folder.
    #[serde(default)]
    pub path: Option<PathBuf>,
    #[serde(default)]
    pub context: Option<u64>,
    #[serde(default)]
    pub capabilities: Vec<String>,
    #[serde(default)]
    pub modified: Option<DateTime<Utc>>,
    #[serde(default)]
    pub loaded: Vec<Loaded>,
    #[serde(default)]
    pub health: Health,
    /// Ships with the runtime; cannot be deleted.
    #[serde(default)]
    pub bundled: bool,
    /// What identifies this exact build for update checks: a digest or a commit.
    #[serde(default)]
    pub revision: String,
}

impl Installed {
    pub fn new(runtime: Runtime, id: impl Into<String>) -> Installed {
        let id = id.into();
        Installed {
            runtime,
            name: id.clone(),
            reference: id.clone(),
            id,
            kind: Kind::Llm,
            format: Format::Other,
            quant: Quant::default(),
            params: String::new(),
            arch: String::new(),
            size_bytes: 0,
            path: None,
            context: None,
            capabilities: Vec::new(),
            modified: None,
            loaded: Vec::new(),
            health: Health::Unknown,
            bundled: false,
            revision: String::new(),
        }
    }

    pub fn key(&self) -> String {
        format!("{}:{}", self.runtime.id(), self.id.to_lowercase())
    }

    pub fn is_loaded(&self) -> bool {
        !self.loaded.is_empty()
    }

    pub fn family(&self) -> String {
        family::key(&self.name)
    }
}

/// What a download reports while it runs. Speed and time left are worked out by the queue.
#[derive(Clone, Debug, PartialEq)]
pub enum Progress {
    /// Bytes so far and in total (0 while the total isn't known).
    Bytes { done: u64, total: u64 },
    /// What it is doing when that isn't downloading: 'verifying', 'retrying'.
    Status(String),
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LoadOptions {
    /// Tokens of context; the runtime's default when not given.
    #[serde(default)]
    pub context: Option<u64>,
    /// Seconds of idleness before the runtime unloads it; its default when not given.
    #[serde(default)]
    pub ttl_seconds: Option<u64>,
}

/// What a runtime can and cannot do, so the UI can say why instead of failing.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Caps {
    /// A stopped download keeps what it fetched and continues from there.
    pub resumes: bool,
    /// Models can be loaded and unloaded.
    pub loads: bool,
    /// Why not, when `loads` is false.
    #[serde(default)]
    pub no_load_reason: String,
}

/// Whether a runtime is there, and what it is.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Status {
    pub running: bool,
    #[serde(default)]
    pub version: String,
    /// Where it was found ('127.0.0.1:1235'), or why it wasn't.
    #[serde(default)]
    pub detail: String,
    #[serde(default)]
    pub models_dir: Option<PathBuf>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Severity {
    Info,
    Warning,
    Error,
}

/// Something the health check found.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Finding {
    pub runtime: Runtime,
    /// Stable for the same problem from one check to the next.
    pub id: String,
    pub severity: Severity,
    /// One line: 'Qwen3.5-9B-MLX-8bit is missing 1 of 2 weight files'.
    pub title: String,
    #[serde(default)]
    pub detail: String,
    #[serde(default)]
    pub paths: Vec<PathBuf>,
    /// Disk space fixing it would free.
    #[serde(default)]
    pub bytes: u64,
    /// What `Provider::fix` would do, in words ('Delete the folder'). Empty when it can't be fixed from here.
    #[serde(default)]
    pub fix: String,
}

impl Finding {
    pub fn fixable(&self) -> bool {
        !self.fix.is_empty()
    }
}
