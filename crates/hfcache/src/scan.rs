//! Reading the cache: what each repository folder holds, whether it is an MLX
//! model, and whether that model is all there.
//!
//! # Which repositories are MLX models
//!
//! The cache is shared with everything else on this Mac that uses
//! `huggingface_hub` (audio separation models, tokenizers, datasets…), and
//! none of that is llmpull's to list, report on or delete. A repository is
//! taken to be an MLX model only when the snapshot `refs/main` points at has a
//! `config.json` and at least one of:
//!
//! 1. the config has MLX's quantization block — a top-level `quantization`
//!    object with `bits` and `group_size`, which `mlx_lm.convert` writes
//!    (transformers' own `quantization_config` alone does not count: GPTQ and
//!    AWQ models have one too);
//! 2. a `.safetensors` weights file whose header says `"format": "mlx"`, which
//!    is how MLX saves them, quantized or not (PyTorch writes `"pt"`);
//! 3. the name says so: the repository is in `mlx-community`, or `mlx` is a
//!    word of its name ('Qwen3.5-9B-MLX-8bit', 'whisper-large-v3-mlx'). This is
//!    what still recognises a model whose weights have gone missing, so that it
//!    is reported as broken instead of silently dropped.
//!
//! Anything else is left alone, including a folder with no snapshot at all.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use chrono::{DateTime, Utc};
use llmpull_core::{Format, Health, Installed, Kind, Runtime, quant};
use serde_json::Value;

use crate::layout::{self, BlobLock, INCOMPLETE, Layout};
use crate::safetensors::{self, Header};
use crate::{plan, shared};

/// One repository folder of the cache.
#[derive(Debug)]
pub(crate) struct Repo {
    /// 'org/name'
    pub id: String,
    pub dir: PathBuf,
    /// Branch or tag name to commit, from `refs/`.
    pub refs: BTreeMap<String, String>,
    pub snapshots: Vec<Snapshot>,
    pub blobs: Vec<Blob>,
}

#[derive(Debug)]
pub(crate) struct Snapshot {
    pub commit: String,
    pub dir: PathBuf,
    pub files: Vec<Entry>,
    pub modified: Option<SystemTime>,
}

/// A file of a snapshot: normally a symlink into `blobs/`.
#[derive(Debug)]
pub(crate) struct Entry {
    /// Path within the repository, with `/` between folders.
    pub path: String,
    pub location: PathBuf,
    /// The name in this repository's `blobs/` it links to. `None` for a plain
    /// file (what `huggingface_hub` writes where symlinks don't work).
    pub blob: Option<String>,
    /// Size of the data it leads to; `None` when it leads nowhere.
    pub size: Option<u64>,
}

/// A file in `blobs/`.
#[derive(Debug)]
pub(crate) struct Blob {
    pub name: String,
    pub path: PathBuf,
    /// Bytes on disk, through the link when the data is in the shared store.
    pub size: u64,
    /// A download that did not finish (`….incomplete`).
    pub partial: bool,
    /// Where the data is when the blob is a link into the shared store.
    pub shared: Option<PathBuf>,
}

impl Repo {
    /// The snapshot a loader gets: the one `refs/main` names, else the newest.
    pub(crate) fn current(&self) -> Option<&Snapshot> {
        self.refs
            .get("main")
            .and_then(|commit| self.snapshots.iter().find(|snapshot| snapshot.commit == *commit))
            .or_else(|| self.snapshots.iter().max_by_key(|snapshot| snapshot.modified))
    }

    pub(crate) fn snapshot(&self, commit: &str) -> Option<&Snapshot> {
        self.snapshots.iter().find(|snapshot| snapshot.commit == commit)
    }

    /// Everything in `blobs/`, finished or not.
    pub(crate) fn disk_bytes(&self) -> u64 {
        self.blobs.iter().map(|blob| blob.size).sum()
    }

    pub(crate) fn partials(&self) -> impl Iterator<Item = &Blob> {
        self.blobs.iter().filter(|blob| blob.partial)
    }

    /// Names of the blobs the given snapshots link to.
    pub(crate) fn blobs_of<'a>(snapshots: impl IntoIterator<Item = &'a Snapshot>) -> BTreeSet<&'a str> {
        snapshots.into_iter().flat_map(|snapshot| snapshot.files.iter()).filter_map(|entry| entry.blob.as_deref()).collect()
    }
}

impl Snapshot {
    pub(crate) fn entry(&self, path: &str) -> Option<&Entry> {
        self.files.iter().find(|entry| entry.path == path)
    }
}

/// Whether something is downloading into the repository right now: one of
/// its blob locks is held. llmpull and `huggingface_hub` both hold a blob's
/// lock for as long as they write it, so a partial file whose lock is free is
/// one nobody is writing.
pub(crate) fn is_busy(layout: &Layout, repo: &Repo) -> bool {
    fs::read_dir(layout.locks_dir(&repo.id)).into_iter().flatten().flatten().any(|entry| BlobLock::is_held(&entry.path()))
}

/// Read one repository folder. `None` when `folder` is not a model
/// repository's folder (or is a symlink to one: nothing outside the cache is
/// ever read as part of it).
pub(crate) fn read_repo(layout: &Layout, folder: &str) -> Option<Repo> {
    let id = Layout::repo_of_folder(folder)?;
    let dir = layout.root().join(folder);
    if !fs::symlink_metadata(&dir).is_ok_and(|meta| meta.file_type().is_dir()) {
        return None;
    }

    let mut refs = BTreeMap::new();
    collect_refs(&dir.join("refs"), "", &mut refs);

    let mut snapshots = Vec::new();
    for snapshot_dir in subfolders(&dir.join("snapshots")) {
        let Some(commit) = snapshot_dir.file_name().and_then(|name| name.to_str()).map(str::to_string) else { continue };
        let mut files = Vec::new();
        collect_entries(&snapshot_dir, "", &dir.join("blobs"), &mut files);
        files.sort_by(|a, b| a.path.cmp(&b.path));
        let modified = fs::metadata(&snapshot_dir).and_then(|meta| meta.modified()).ok();
        snapshots.push(Snapshot { commit, dir: snapshot_dir, files, modified });
    }
    snapshots.sort_by(|a, b| a.commit.cmp(&b.commit));

    let mut blobs = Vec::new();
    for entry in fs::read_dir(dir.join("blobs")).into_iter().flatten().flatten() {
        let path = entry.path();
        let Some(name) = entry.file_name().to_str().map(str::to_string) else { continue };
        // Through the link for a blob kept in the shared store; a link that leads nowhere holds no bytes.
        let meta = fs::metadata(&path).ok().filter(|meta| meta.is_file());
        blobs.push(Blob {
            partial: name.ends_with(INCOMPLETE),
            size: meta.as_ref().map(|meta| meta.len()).unwrap_or(0),
            shared: shared::target(&path, layout),
            name,
            path,
        });
    }
    blobs.sort_by(|a, b| a.name.cmp(&b.name));

    Some(Repo { id, dir, refs, snapshots, blobs })
}

fn subfolders(dir: &Path) -> Vec<PathBuf> {
    fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|entry| entry.file_type().is_ok_and(|kind| kind.is_dir()))
        .map(|entry| entry.path())
        .collect()
}

/// `refs/main`, `refs/pr/1`…: each file holds a commit.
fn collect_refs(dir: &Path, prefix: &str, refs: &mut BTreeMap<String, String>) {
    for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
        let Some(name) = entry.file_name().to_str().map(|name| format!("{prefix}{name}")) else { continue };
        if entry.file_type().is_ok_and(|kind| kind.is_dir()) {
            collect_refs(&entry.path(), &format!("{name}/"), refs);
        } else if let Ok(commit) = fs::read_to_string(entry.path()) {
            refs.insert(name, commit.trim().to_string());
        }
    }
}

fn collect_entries(dir: &Path, prefix: &str, blobs_dir: &Path, out: &mut Vec<Entry>) {
    for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
        let Some(name) = entry.file_name().to_str().map(str::to_string) else { continue };
        if name == ".DS_Store" {
            continue;
        }
        let location = entry.path();
        let path = format!("{prefix}{name}");
        let Ok(kind) = entry.file_type() else { continue };
        if kind.is_dir() {
            collect_entries(&location, &format!("{path}/"), blobs_dir, out);
            continue;
        }
        let blob = kind
            .is_symlink()
            .then(|| layout::link_destination(&location).ok())
            .flatten()
            .filter(|destination| destination.parent() == Some(blobs_dir))
            .and_then(|destination| destination.file_name().and_then(|name| name.to_str()).map(str::to_string));
        let size = fs::metadata(&location).ok().filter(|meta| meta.is_file()).map(|meta| meta.len());
        out.push(Entry { path, location, blob, size });
    }
}

/// The file list `hf download` leaves in `trees/<commit>.json`: path to size.
/// llmpull never writes one (it would tell `huggingface_hub` that the files
/// llmpull skips are missing), but when one is there it says exactly what the
/// snapshot should hold.
fn read_tree(repo_dir: &Path, commit: &str) -> Option<BTreeMap<String, u64>> {
    let tree: Value = serde_json::from_slice(&fs::read(repo_dir.join("trees").join(format!("{commit}.json"))).ok()?).ok()?;
    if tree.get("format_version")?.as_u64()? != 1 {
        return None;
    }
    Some(tree.get("files")?.as_object()?.iter().filter_map(|(path, info)| Some((path.clone(), info.get("size")?.as_u64()?))).collect())
}

/// What a snapshot's `config.json` says, as far as it can be read.
struct Config {
    value: Option<Value>,
}

impl Config {
    fn read(snapshot: &Snapshot) -> Option<Config> {
        let entry = snapshot.entry("config.json")?;
        let value = fs::read(&entry.location).ok().and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok()).filter(Value::is_object);
        Some(Config { value })
    }

    fn get(&self, key: &str) -> Option<&Value> {
        self.value.as_ref()?.get(key)
    }

    fn text(&self, key: &str) -> &str {
        self.get(key).and_then(Value::as_str).unwrap_or("")
    }

    /// MLX's `quantization` block; `bits` is 0 when there is none.
    fn quantization_bits(&self) -> f32 {
        match self.get("quantization") {
            Some(block) if block.get("group_size").is_some() => block.get("bits").and_then(Value::as_f64).unwrap_or(0.0) as f32,
            _ => 0.0,
        }
    }

    fn context(&self) -> Option<u64> {
        let key = "max_position_embeddings";
        self.get(key).or_else(|| self.get("text_config")?.get(key)).and_then(Value::as_u64).filter(|tokens| *tokens > 0)
    }
}

/// The weight files of a snapshot with what their headers say. `.npz`
/// archives and files that lead nowhere have no header to read.
fn weight_headers(snapshot: &Snapshot) -> Vec<(&Entry, Option<io::Result<Header>>)> {
    snapshot
        .files
        .iter()
        .filter(|entry| plan::is_weights(&entry.path))
        .map(|entry| {
            let readable = entry.size.is_some() && entry.path.to_ascii_lowercase().ends_with(".safetensors");
            (entry, readable.then(|| safetensors::read_header(&entry.location)))
        })
        .collect()
}

fn name_says_mlx(repo: &str) -> bool {
    let (owner, name) = repo.split_once('/').unwrap_or(("", repo));
    owner.eq_ignore_ascii_case("mlx-community") || name.split(|c: char| !c.is_ascii_alphanumeric()).any(|word| word.eq_ignore_ascii_case("mlx"))
}

/// The test described at the top of this file.
fn is_mlx_model(repo: &Repo, config: &Config, weights: &[(&Entry, Option<io::Result<Header>>)]) -> bool {
    config.quantization_bits() > 0.0
        || weights.iter().any(|(_, header)| matches!(header, Some(Ok(header)) if header.format == "mlx"))
        || name_says_mlx(&repo.id)
}

/// Every member of the set a shard belongs to: `model-00002-of-00003.safetensors`
/// gives the names of all three. `None` for a file that is not a shard.
fn shard_set(path: &str) -> Option<Vec<String>> {
    let (stem, extension) = path.rsplit_once('.')?;
    let (rest, total) = stem.rsplit_once("-of-")?;
    let (prefix, index) = rest.rsplit_once('-')?;
    let count: u32 = total.parse().ok()?;
    index.parse::<u32>().ok()?;
    // Numbers are as wide as the name writes them (five digits, by convention).
    (count <= 9999).then(|| (1..=count).map(|number| format!("{prefix}-{number:0width$}-of-{total}.{extension}", width = index.len())).collect())
}

/// Every file the snapshot should have is present and whole.
fn check(repo: &Repo, snapshot: &Snapshot, config: &Config, weights: &[(&Entry, Option<io::Result<Header>>)]) -> Health {
    let mut problems: Vec<String> = Vec::new();
    let listed = |names: &[&str]| {
        let shown = names.iter().take(3).copied().collect::<Vec<_>>().join(", ");
        if names.len() > 3 { format!("{shown}, …") } else { shown }
    };
    let files = |count: usize| if count == 1 { "1 file".to_string() } else { format!("{count} files") };

    // Links whose blob is gone.
    let dangling: Vec<&str> = snapshot.files.iter().filter(|entry| entry.size.is_none()).map(|entry| entry.path.as_str()).collect();
    if !dangling.is_empty() {
        problems.push(format!("{} lost {} data ({})", files(dangling.len()), if dangling.len() == 1 { "its" } else { "their" }, listed(&dangling)));
    }
    if config.value.is_none() {
        problems.push("config.json cannot be read".into());
    }

    // Weight files that were never linked: the index names every shard, and so do the shards' own names.
    let present: BTreeSet<&str> = snapshot.files.iter().map(|entry| entry.path.as_str()).collect();
    let mut expected: BTreeSet<String> = BTreeSet::new();
    let index = snapshot.entry("model.safetensors.index.json").and_then(|entry| fs::read(&entry.location).ok());
    if let Some(index) = index.and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok()) {
        let shards = index.get("weight_map").and_then(Value::as_object).into_iter().flat_map(|map| map.values()).filter_map(Value::as_str);
        expected.extend(shards.map(str::to_string));
    }
    expected.extend(weights.iter().filter_map(|(entry, _)| shard_set(&entry.path)).flatten());
    let missing: Vec<&str> = expected.iter().map(String::as_str).filter(|path| !present.contains(path)).collect();
    if !missing.is_empty() {
        problems.push(format!("missing {} of {} weight files ({})", missing.len(), expected.len(), listed(&missing)));
    } else if weights.is_empty() {
        problems.push("no weight files".into());
    }

    // Weight files that are there but cut short or not what they claim to be.
    for (entry, header) in weights {
        match (header, entry.size) {
            (Some(Ok(header)), Some(size)) if header.expected_len != size => {
                problems.push(format!("{} is {} bytes where its header says {}", entry.path, size, header.expected_len));
            }
            (Some(Err(_)), _) => problems.push(format!("{} is not a readable safetensors file", entry.path)),
            _ => {}
        }
    }

    // What `hf download` recorded the commit as holding, when it did.
    if let Some(tree) = read_tree(&repo.dir, &snapshot.commit) {
        let needed = || tree.iter().filter(|(path, _)| plan::is_needed(path));
        let absent: Vec<&str> = needed().filter(|(path, _)| !present.contains(path.as_str())).map(|(path, _)| path.as_str()).collect();
        // The weight files among them are already counted above.
        let absent: Vec<&str> = absent.into_iter().filter(|path| !missing.contains(path)).collect();
        if !absent.is_empty() {
            problems.push(format!("{} of the snapshot never downloaded ({})", files(absent.len()), listed(&absent)));
        }
        let wrong: Vec<&str> = needed()
            .filter(|(path, size)| snapshot.entry(path).and_then(|entry| entry.size).is_some_and(|on_disk| on_disk != **size))
            .map(|(path, _)| path.as_str())
            .collect();
        if !wrong.is_empty() {
            problems.push(format!("{} of the wrong size ({})", files(wrong.len()), listed(&wrong)));
        }
    }

    if problems.is_empty() {
        return Health::Ok;
    }
    let interrupted = repo.partials().count();
    if interrupted > 0 {
        problems.push(format!(
            "{} left by an interrupted download",
            if interrupted == 1 { "1 partial file".to_string() } else { format!("{interrupted} partial files") }
        ));
    }
    Health::Broken(problems.join("; "))
}

/// Text models are what `mlx_lm` loads, and it needs a `model_type` to do so.
/// Embedding models are told by the files sentence-transformers adds, by a
/// bare encoder architecture, or by their name.
fn kind_of(repo: &Repo, snapshot: &Snapshot, config: &Config) -> Kind {
    let model_type = config.text("model_type").to_ascii_lowercase();
    let name = plan::short_name(&repo.id).to_ascii_lowercase();
    let sentence_transformers =
        ["modules.json", "config_sentence_transformers.json", "1_Pooling/config.json"].iter().any(|path| snapshot.entry(path).is_some());
    let encoder = matches!(model_type.as_str(), "bert" | "roberta" | "xlm-roberta" | "distilbert" | "mpnet" | "modernbert" | "nomic_bert");
    if sentence_transformers || encoder || name.contains("embed") {
        Kind::Embedding
    } else if model_type.is_empty() || matches!(model_type.as_str(), "whisper" | "wav2vec2" | "hubert" | "encodec" | "clip" | "siglip" | "vit") {
        Kind::Other
    } else {
        Kind::Llm
    }
}

/// Describe a repository as an installed model, if it is an MLX model.
pub(crate) fn describe(repo: &Repo) -> Option<Installed> {
    let snapshot = repo.current()?;
    let config = Config::read(snapshot)?;
    let weights = weight_headers(snapshot);
    if !is_mlx_model(repo, &config, &weights) {
        return None;
    }

    let mut item = Installed::new(Runtime::HfCache, repo.id.clone());
    item.kind = kind_of(repo, snapshot, &config);
    item.format = Format::Mlx;
    item.quant = plan::quant_of(&repo.id, config.quantization_bits());
    item.params = quant::params_from_name(&repo.id);
    item.arch = config.text("model_type").to_string();
    item.size_bytes = repo.disk_bytes();
    item.path = Some(snapshot.dir.clone());
    item.context = config.context();
    if config.get("vision_config").is_some() {
        item.capabilities.push("vision".into());
    }
    if config.get("audio_config").is_some() {
        item.capabilities.push("audio".into());
    }
    if item.kind == Kind::Embedding {
        item.capabilities.push("embedding".into());
    }
    item.modified = snapshot.modified.map(DateTime::<Utc>::from);
    item.health = check(repo, snapshot, &config, &weights);
    item.revision = snapshot.commit.clone();
    Some(item)
}

/// A repository of the cache that is an MLX model.
#[derive(Debug)]
pub(crate) struct Model {
    pub repo: Repo,
    pub installed: Installed,
}

/// Everything in the cache, sorted into what is llmpull's business and what is not.
#[derive(Debug, Default)]
pub(crate) struct Scan {
    pub models: Vec<Model>,
    /// Model repositories that could not be identified as MLX models. They are
    /// only ever looked at again to find a download llmpull itself started.
    pub others: Vec<Repo>,
}

impl Scan {
    pub(crate) fn model(&self, repo: &str) -> Option<&Model> {
        self.models.iter().find(|model| model.repo.id == repo)
    }
}

/// Read the whole cache. A cache folder that doesn't exist yet is an empty one.
pub(crate) fn scan(layout: &Layout) -> io::Result<Scan> {
    let entries = match fs::read_dir(layout.root()) {
        Ok(entries) => entries,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Scan::default()),
        Err(error) => return Err(error),
    };
    let mut folders: Vec<String> = entries.flatten().filter_map(|entry| entry.file_name().to_str().map(str::to_string)).collect();
    folders.sort();

    let mut scan = Scan::default();
    for repo in folders.iter().filter_map(|folder| read_repo(layout, folder)) {
        match describe(&repo) {
            Some(mut installed) => {
                // `hf download` links a snapshot's files one by one as they arrive: until it is done, what is missing is on its way.
                if let Health::Broken(problem) = &installed.health
                    && is_busy(layout, &repo)
                {
                    installed.health = Health::Broken(format!("{problem}; a download into it is running"));
                }
                scan.models.push(Model { repo, installed });
            }
            None => scan.others.push(repo),
        }
    }
    Ok(scan)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::safetensors::tests::file_bytes;

    pub(crate) const COMMIT: &str = "1111111111111111111111111111111111111111";
    pub(crate) const NEWER: &str = "2222222222222222222222222222222222222222";

    /// Builds repositories in a cache the way `huggingface_hub` lays them out.
    pub(crate) struct FakeRepo<'a> {
        pub layout: &'a Layout,
        pub id: &'a str,
        counter: std::cell::Cell<u32>,
    }

    impl<'a> FakeRepo<'a> {
        pub(crate) fn new(layout: &'a Layout, id: &'a str) -> FakeRepo<'a> {
            fs::create_dir_all(layout.repo_dir(id).join("blobs")).unwrap();
            fs::create_dir_all(layout.repo_dir(id).join("snapshots")).unwrap();
            FakeRepo { layout, id, counter: std::cell::Cell::new(0) }
        }

        /// A blob with these bytes; returns its name.
        pub(crate) fn blob(&self, bytes: &[u8]) -> String {
            self.counter.set(self.counter.get() + 1);
            let name = format!("{:040x}", self.counter.get());
            fs::write(self.layout.blob_path(self.id, &name), bytes).unwrap();
            name
        }

        pub(crate) fn link(&self, commit: &str, path: &str, blob: &str) {
            let location = self.layout.snapshot_dir(self.id, commit).join(path);
            fs::create_dir_all(location.parent().unwrap()).unwrap();
            std::os::unix::fs::symlink(layout::link_target(path, blob), location).unwrap();
        }

        /// A file of a snapshot with its own blob.
        pub(crate) fn file(&self, commit: &str, path: &str, bytes: &[u8]) -> String {
            let blob = self.blob(bytes);
            self.link(commit, path, &blob);
            blob
        }

        pub(crate) fn main(&self, commit: &str) {
            fs::create_dir_all(self.layout.repo_dir(self.id).join("refs")).unwrap();
            fs::write(self.layout.repo_dir(self.id).join("refs/main"), commit).unwrap();
        }

        /// A complete 4-bit MLX model at `commit`.
        pub(crate) fn mlx_model(&self, commit: &str) {
            self.file(
                commit,
                "config.json",
                br#"{"model_type": "llama", "max_position_embeddings": 2048, "quantization": {"group_size": 64, "bits": 4}}"#,
            );
            self.file(commit, "tokenizer.json", b"{}");
            self.file(commit, "model.safetensors", &file_bytes(Some("mlx"), 64));
            self.file(commit, "model.safetensors.index.json", br#"{"metadata": {}, "weight_map": {"w": "model.safetensors"}}"#);
            self.main(commit);
        }
    }

    fn installed(layout: &Layout) -> Vec<Installed> {
        scan(layout).unwrap().models.into_iter().map(|model| model.installed).collect()
    }

    fn broken(layout: &Layout) -> String {
        match &installed(layout)[0].health {
            Health::Broken(problem) => problem.clone(),
            other => panic!("expected a broken model, found {other:?}"),
        }
    }

    #[test]
    fn a_cache_that_is_not_there_is_empty() {
        let dir = tempfile::tempdir().unwrap();
        let scan = scan(&Layout::new(dir.path().join("nowhere"))).unwrap();
        assert!(scan.models.is_empty() && scan.others.is_empty());
    }

    #[test]
    fn describes_an_mlx_model() {
        let dir = tempfile::tempdir().unwrap();
        let layout = Layout::new(dir.path());
        FakeRepo::new(&layout, "mlx-community/SmolLM-135M-Instruct-4bit").mlx_model(COMMIT);

        let models = installed(&layout);
        assert_eq!(models.len(), 1);
        let model = &models[0];
        assert_eq!(
            (model.runtime, model.id.as_str(), model.reference.as_str()),
            (Runtime::HfCache, "mlx-community/SmolLM-135M-Instruct-4bit", "mlx-community/SmolLM-135M-Instruct-4bit")
        );
        assert_eq!(
            (model.kind, model.format, model.quant.label.as_str(), model.params.as_str(), model.arch.as_str()),
            (Kind::Llm, Format::Mlx, "4bit", "135m", "llama")
        );
        assert_eq!(model.revision, COMMIT);
        assert_eq!(model.context, Some(2048));
        assert_eq!(model.path.as_deref(), Some(layout.snapshot_dir(&model.id, COMMIT).as_path()));
        assert_eq!(model.health, Health::Ok);
        let expected: u64 =
            fs::read_dir(layout.repo_dir(&model.id).join("blobs")).unwrap().map(|entry| entry.unwrap().metadata().unwrap().len()).sum();
        assert_eq!(model.size_bytes, expected);
        assert!(model.modified.is_some());
    }

    #[test]
    fn only_mlx_models_are_listed() {
        let dir = tempfile::tempdir().unwrap();
        let layout = Layout::new(dir.path());

        // Audio separation weights, as found on this Mac: safetensors, but no config and nothing MLX about them.
        let demucs = FakeRepo::new(&layout, "adefossez/HTDemucs-6s");
        demucs.file(COMMIT, "5c90dfd2.safetensors", &file_bytes(None, 32));
        demucs.file(COMMIT, "htdemucs_6s.yaml", b"models: ['5c90dfd2']");
        demucs.main(COMMIT);

        // A PyTorch model with a config, GPTQ-quantized: transformers' block, not MLX's.
        let torch = FakeRepo::new(&layout, "someone/Llama-GPTQ");
        torch.file(
            COMMIT,
            "config.json",
            br#"{"model_type": "llama", "quantization_config": {"bits": 4, "group_size": 128, "quant_method": "gptq"}}"#,
        );
        torch.file(COMMIT, "model.safetensors", &file_bytes(Some("pt"), 32));
        torch.main(COMMIT);

        // Not model repositories at all.
        fs::create_dir_all(dir.path().join("datasets--mlx-community--something/snapshots")).unwrap();
        fs::create_dir_all(dir.path().join(".locks/models--mlx-community--x")).unwrap();
        fs::create_dir_all(dir.path().join("blobs/ab")).unwrap();

        // Recognised by the quantization block, with nothing in the name.
        FakeRepo::new(&layout, "someone/tiny-quantized").mlx_model(COMMIT);
        // Recognised by how the weights were saved: a full-precision conversion has no quantization block.
        let full = FakeRepo::new(&layout, "someone/tiny-fp16");
        full.file(COMMIT, "config.json", br#"{"model_type": "llama"}"#);
        full.file(COMMIT, "model.safetensors", &file_bytes(Some("mlx"), 32));
        full.main(COMMIT);
        // Recognised by name alone: old-style weights that say nothing about themselves.
        let named = FakeRepo::new(&layout, "mlx-community/whisper-tiny");
        named.file(COMMIT, "config.json", br#"{"n_mels": 80}"#);
        named.file(COMMIT, "weights.npz", b"PK");
        named.main(COMMIT);

        let scan = scan(&layout).unwrap();
        let listed: Vec<&str> = scan.models.iter().map(|model| model.repo.id.as_str()).collect();
        assert_eq!(listed, ["mlx-community/whisper-tiny", "someone/tiny-fp16", "someone/tiny-quantized"]);
        let others: Vec<&str> = scan.others.iter().map(|repo| repo.id.as_str()).collect();
        assert_eq!(others, ["adefossez/HTDemucs-6s", "someone/Llama-GPTQ"]);

        assert_eq!(scan.model("mlx-community/whisper-tiny").unwrap().installed.kind, Kind::Other);
        assert_eq!(scan.model("someone/tiny-fp16").unwrap().installed.quant.label, "F16");
        assert_eq!(scan.model("someone/tiny-fp16").unwrap().installed.health, Health::Ok);
    }

    #[test]
    fn names_that_say_mlx() {
        assert!(name_says_mlx("mlx-community/anything"));
        assert!(name_says_mlx("lmstudio-community/Qwen3.5-9B-MLX-8bit"));
        assert!(name_says_mlx("someone/whisper-large-v3-mlx"));
        assert!(!name_says_mlx("someone/mlxtend-model"));
        assert!(!name_says_mlx("adefossez/HTDemucs-ft"));
    }

    #[test]
    fn embedding_models_are_told_apart() {
        let dir = tempfile::tempdir().unwrap();
        let layout = Layout::new(dir.path());
        let by_name = FakeRepo::new(&layout, "mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ");
        by_name.mlx_model(COMMIT);
        let by_files = FakeRepo::new(&layout, "mlx-community/all-MiniLM-L6-v2-4bit");
        by_files.mlx_model(COMMIT);
        by_files.file(COMMIT, "1_Pooling/config.json", b"{}");

        let models = installed(&layout);
        assert_eq!(models.len(), 2);
        for model in &models {
            assert_eq!(model.kind, Kind::Embedding, "{}", model.id);
            assert_eq!(model.capabilities, ["embedding"]);
        }
        assert_eq!(models[0].quant.label, "4bit-DWQ");
    }

    #[test]
    fn the_snapshot_main_points_at_is_the_model() {
        let dir = tempfile::tempdir().unwrap();
        let layout = Layout::new(dir.path());
        let repo = FakeRepo::new(&layout, "mlx-community/Tiny-4bit");
        repo.mlx_model(NEWER);
        repo.mlx_model(COMMIT);
        assert_eq!(installed(&layout)[0].revision, COMMIT, "refs/main decides, not the commit's name");

        // With no ref (a snapshot fetched by commit), the newest snapshot stands in.
        fs::remove_file(layout.repo_dir(repo.id).join("refs/main")).unwrap();
        let listed = installed(&layout);
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].health, Health::Ok);
    }

    #[test]
    fn missing_shards_break_a_model() {
        let dir = tempfile::tempdir().unwrap();
        let layout = Layout::new(dir.path());
        let repo = FakeRepo::new(&layout, "mlx-community/Big-8bit");
        repo.file(COMMIT, "config.json", br#"{"model_type": "qwen3", "quantization": {"group_size": 64, "bits": 8}}"#);
        repo.file(COMMIT, "model-00001-of-00003.safetensors", &file_bytes(Some("mlx"), 32));
        repo.main(COMMIT);
        // Without an index, the shard's own name says how many there are.
        assert_eq!(broken(&layout), "missing 2 of 3 weight files (model-00002-of-00003.safetensors, model-00003-of-00003.safetensors)");

        // With one, the index does.
        repo.file(COMMIT, "model-00002-of-00003.safetensors", &file_bytes(Some("mlx"), 32));
        repo.file(
            COMMIT,
            "model.safetensors.index.json",
            br#"{"weight_map": {"a": "model-00001-of-00003.safetensors", "b": "model-00003-of-00003.safetensors"}}"#,
        );
        assert_eq!(broken(&layout), "missing 1 of 3 weight files (model-00003-of-00003.safetensors)");

        repo.file(COMMIT, "model-00003-of-00003.safetensors", &file_bytes(Some("mlx"), 32));
        assert_eq!(installed(&layout)[0].health, Health::Ok);
    }

    #[test]
    fn dangling_links_and_short_files_break_a_model() {
        let dir = tempfile::tempdir().unwrap();
        let layout = Layout::new(dir.path());
        let repo = FakeRepo::new(&layout, "mlx-community/Tiny-4bit");
        repo.mlx_model(COMMIT);
        let tokenizer = repo.file(COMMIT, "tokenizer.model", b"sp");
        fs::remove_file(layout.blob_path(repo.id, &tokenizer)).unwrap();
        assert_eq!(broken(&layout), "1 file lost its data (tokenizer.model)");
        fs::remove_file(layout.snapshot_dir(repo.id, COMMIT).join("tokenizer.model")).unwrap();
        assert_eq!(installed(&layout)[0].health, Health::Ok);

        // The weights cut short, as a copy that ran out of disk would leave them.
        let weights = layout.snapshot_dir(repo.id, COMMIT).join("model.safetensors");
        let whole = fs::read(&weights).unwrap();
        fs::write(&weights, &whole[..whole.len() - 10]).unwrap();
        let problem = broken(&layout);
        assert!(problem.starts_with("model.safetensors is ") && problem.contains("where its header says"), "{problem}");

        fs::write(&weights, b"garbage!garbage!").unwrap();
        fs::write(layout.blob_path(repo.id, "feed.incomplete"), b"part").unwrap();
        assert_eq!(broken(&layout), "model.safetensors is not a readable safetensors file; 1 partial file left by an interrupted download");
    }

    #[test]
    fn a_model_with_no_weights_or_config_is_broken_not_hidden() {
        let dir = tempfile::tempdir().unwrap();
        let layout = Layout::new(dir.path());
        let repo = FakeRepo::new(&layout, "mlx-community/Tiny-4bit");
        repo.file(COMMIT, "config.json", br#"{"model_type": "llama", "quantization": {"group_size": 64, "bits": 4}}"#);
        repo.main(COMMIT);
        assert_eq!(broken(&layout), "no weight files");

        let config = layout.snapshot_dir(repo.id, COMMIT).join("config.json");
        fs::write(&config, b"{ not json").unwrap();
        assert_eq!(broken(&layout), "config.json cannot be read; no weight files");
    }

    #[test]
    fn a_recorded_file_list_is_checked() {
        let dir = tempfile::tempdir().unwrap();
        let layout = Layout::new(dir.path());
        let repo = FakeRepo::new(&layout, "mlx-community/Tiny-4bit");
        repo.mlx_model(COMMIT);
        // What `hf download` would have recorded: every file of the commit with its size, the README included.
        let mut files = serde_json::Map::new();
        files.insert("README.md".into(), serde_json::json!({"size": 10, "blob_id": "x"}));
        for entry in &read_repo(&layout, &Layout::folder_name(repo.id)).unwrap().snapshot(COMMIT).unwrap().files {
            files.insert(entry.path.clone(), serde_json::json!({"size": entry.size, "blob_id": "x"}));
        }
        let tree = serde_json::json!({"format_version": 1, "files": files});
        fs::create_dir_all(layout.repo_dir(repo.id).join("trees")).unwrap();
        let tree_path = layout.repo_dir(repo.id).join("trees").join(format!("{COMMIT}.json"));
        fs::write(&tree_path, serde_json::to_vec(&tree).unwrap()).unwrap();
        // The README is in the list but is not something llmpull fetches: its absence is not a fault.
        assert_eq!(installed(&layout)[0].health, Health::Ok);

        let mut more = tree.clone();
        more["files"]["tokenizer_config.json"] = serde_json::json!({"size": 3, "blob_id": "x"});
        more["files"]["tokenizer.json"]["size"] = serde_json::json!(999);
        fs::write(&tree_path, serde_json::to_vec(&more).unwrap()).unwrap();
        assert_eq!(broken(&layout), "1 file of the snapshot never downloaded (tokenizer_config.json); 1 file of the wrong size (tokenizer.json)");
    }

    #[test]
    fn blobs_in_the_shared_store_count() {
        let dir = tempfile::tempdir().unwrap();
        let layout = Layout::new(dir.path());
        let repo = FakeRepo::new(&layout, "mlx-community/Tiny-4bit");
        repo.mlx_model(COMMIT);
        // Move the weights to the store, as `hf download` over Xet has them.
        let weights = layout.snapshot_dir(repo.id, COMMIT).join("model.safetensors");
        let bytes = fs::read(&weights).unwrap();
        let blob = layout::link_destination(&weights).unwrap();
        let name = blob.file_name().unwrap().to_str().unwrap().to_string();
        fs::remove_file(&blob).unwrap();
        let payload = shared::tests::publish(&layout, repo.id, &name, &"4a".repeat(32), &bytes);

        let scan = scan(&layout).unwrap();
        let model = &scan.models[0];
        assert_eq!(model.installed.health, Health::Ok);
        let stored = model.repo.blobs.iter().find(|blob| blob.name == name).unwrap();
        assert_eq!((stored.size, stored.shared.as_deref()), (bytes.len() as u64, Some(payload.as_path())));
        assert!(model.installed.size_bytes > bytes.len() as u64);
    }

    #[test]
    fn a_model_still_arriving_says_so() {
        let dir = tempfile::tempdir().unwrap();
        let layout = Layout::new(dir.path());
        let repo = FakeRepo::new(&layout, "mlx-community/Tiny-4bit");
        repo.file(COMMIT, "config.json", br#"{"model_type": "llama", "quantization": {"group_size": 64, "bits": 4}}"#);
        repo.main(COMMIT);
        let _writing = BlobLock::try_acquire(&layout.lock_path(repo.id, "feed")).unwrap();
        assert_eq!(broken(&layout), "no weight files; a download into it is running");
    }

    #[test]
    fn a_symlinked_repository_folder_is_not_read() {
        let dir = tempfile::tempdir().unwrap();
        let layout = Layout::new(dir.path().join("cache"));
        let elsewhere = Layout::new(dir.path().join("elsewhere"));
        FakeRepo::new(&elsewhere, "mlx-community/Tiny-4bit").mlx_model(COMMIT);
        fs::create_dir_all(layout.root()).unwrap();
        std::os::unix::fs::symlink(elsewhere.repo_dir("mlx-community/Tiny-4bit"), layout.repo_dir("mlx-community/Tiny-4bit")).unwrap();
        assert!(installed(&layout).is_empty());
    }
}
