//! The public Hugging Face Hub API: search, and what a repository holds.
//!
//! No token is sent by these calls. Adapters that download from the Hub
//! themselves may add one with [`token`].

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::types::{Format, ModelCard, Source};
use crate::{Error, Result, fmt, quant};

pub const HUB: &str = "https://huggingface.co";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Sort {
    #[default]
    Downloads,
    Likes,
    Newest,
    Trending,
}

impl Sort {
    fn api(self) -> &'static str {
        match self {
            Sort::Downloads => "downloads",
            Sort::Likes => "likes",
            Sort::Newest => "lastModified",
            Sort::Trending => "trendingScore",
        }
    }
}

/// One file in a repository.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct HfFile {
    /// Path within the repository: 'model-00001-of-00002.safetensors'.
    pub path: String,
    pub size: u64,
    /// SHA-256 of the contents, for files stored as large files. Small text files have none.
    #[serde(default)]
    pub sha256: String,
}

/// A repository and everything in it, from one request.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct HfRepo {
    /// 'mlx-community/Qwen3.5-9B-8bit', with the Hub's own casing.
    pub id: String,
    /// The commit `main` points at.
    pub sha: String,
    #[serde(default)]
    pub downloads: u64,
    #[serde(default)]
    pub likes: u64,
    #[serde(default)]
    pub last_modified: Option<DateTime<Utc>>,
    #[serde(default)]
    pub tags: Vec<String>,
    /// 'mlx', 'gguf', 'transformers'…
    #[serde(default)]
    pub library: String,
    #[serde(default)]
    pub pipeline: String,
    #[serde(default)]
    pub gated: bool,
    #[serde(default)]
    pub files: Vec<HfFile>,
    /// Bits per weight from an MLX model's config (`quantization.bits`); 0 when it has none.
    #[serde(default)]
    pub quant_bits: f32,
    /// The model's maximum context, when a GGUF header gave it.
    #[serde(default)]
    pub context: Option<u64>,
}

impl HfRepo {
    pub fn format(&self) -> Format {
        if self.library == "mlx" || self.tags.iter().any(|t| t == "mlx") {
            Format::Mlx
        } else if self.library == "gguf" || self.tags.iter().any(|t| t == "gguf") || self.files.iter().any(|f| f.path.ends_with(".gguf")) {
            Format::Gguf
        } else {
            Format::Other
        }
    }

    pub fn total_size(&self) -> u64 {
        self.files.iter().map(|f| f.size).sum()
    }

    pub fn url(&self) -> String {
        format!("{HUB}/{}", self.id)
    }
}

/// A token for the Hub, where the Hub's own tools keep one: `$HF_TOKEN`, then
/// `~/.cache/huggingface/token`. `None` when there isn't one.
pub fn token() -> Option<String> {
    if let Ok(value) = std::env::var("HF_TOKEN")
        && !value.trim().is_empty() {
            return Some(value.trim().to_string());
        }
    let home = std::env::var_os("HF_HOME").map(std::path::PathBuf::from).unwrap_or_else(|| crate::store::home().join(".cache/huggingface"));
    let text = std::fs::read_to_string(home.join("token")).ok()?;
    let text = text.trim();
    (!text.is_empty()).then(|| text.to_string())
}

/// 'https://huggingface.co/org/repo', 'hf.co/org/repo/tree/main' and
/// 'org/repo' all give 'org/repo'. `None` when it isn't a repository.
pub fn repo_id(reference: &str) -> Option<String> {
    let mut text = reference.trim();
    for prefix in ["https://", "http://"] {
        text = text.strip_prefix(prefix).unwrap_or(text);
    }
    for prefix in ["www.huggingface.co/", "huggingface.co/", "hf.co/"] {
        if text.len() >= prefix.len() && text[..prefix.len()].eq_ignore_ascii_case(prefix) {
            text = &text[prefix.len()..];
            break;
        }
    }
    let mut parts = text.trim_matches('/').split('/');
    let (owner, name) = (parts.next()?, parts.next()?);
    let valid = |part: &str| !part.is_empty() && part.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'));
    (valid(owner) && valid(name)).then(|| format!("{owner}/{name}"))
}

fn capability_for(tag: &str) -> Option<&'static str> {
    match tag {
        "image-text-to-text" | "visual-question-answering" | "any-to-any" => Some("vision"),
        "feature-extraction" | "sentence-similarity" => Some("embedding"),
        "audio-text-to-text" | "automatic-speech-recognition" => Some("audio"),
        _ => None,
    }
}

fn card_from_api(entry: &Value, format: Format) -> Option<ModelCard> {
    let id = entry.get("id").or_else(|| entry.get("modelId"))?.as_str()?;
    if !id.contains('/') {
        return None;
    }
    let tags: Vec<&str> = entry.get("tags").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_str).collect()).unwrap_or_default();
    let pipeline = entry.get("pipeline_tag").and_then(Value::as_str).unwrap_or("");

    let mut card = ModelCard::new(Source::HuggingFace, id);
    for candidate in std::iter::once(pipeline).chain(tags.iter().copied()) {
        if let Some(capability) = capability_for(candidate)
            && !card.capabilities.iter().any(|c| c == capability) {
                card.capabilities.push(capability.into());
            }
    }
    let mut facts: Vec<String> = Vec::new();
    if let Some(base) = tags.iter().find_map(|t| t.strip_prefix("base_model:").filter(|rest| !rest.contains(':'))) {
        facts.push(format!("Quantized from {base}"));
    }
    if let Some(licence) = tags.iter().find_map(|t| t.strip_prefix("license:")) {
        facts.push(format!("license {licence}"));
    }
    if tags.contains(&"imatrix") {
        facts.push("imatrix quants".into());
    }
    if !pipeline.is_empty() {
        facts.push(pipeline.into());
    }
    card.description = facts.join(" · ");
    let size = quant::params_from_name(id.split_once('/').map(|(_, name)| name).unwrap_or(id));
    if !size.is_empty() {
        card.sizes.push(size);
    }
    card.formats = vec![format];
    card.downloads = entry.get("downloads").and_then(Value::as_u64).unwrap_or(0);
    card.likes = entry.get("likes").and_then(Value::as_u64).unwrap_or(0);
    card.updated = entry.get("lastModified").and_then(Value::as_str).and_then(fmt::parse_datetime);
    card.gated = gated(entry.get("gated"));
    card.url = format!("{HUB}/{id}");
    Some(card)
}

/// The Hub says `false`, `"auto"` or `"manual"`.
fn gated(value: Option<&Value>) -> bool {
    match value {
        Some(Value::Bool(flag)) => *flag,
        Some(Value::String(text)) => !text.is_empty() && text != "false",
        _ => false,
    }
}

async fn get_json(http: &reqwest::Client, url: &str, query: &[(&str, String)]) -> Result<Value> {
    let response = http.get(url).query(query).send().await?;
    match response.status().as_u16() {
        200 => Ok(response.json().await?),
        401 | 403 => Err(Error::Remote("Hugging Face refused: the repository is private or gated".into())),
        404 => Err(Error::NotFound("no such repository on Hugging Face".into())),
        429 => Err(Error::Remote("Hugging Face is rate-limiting requests; try again in a few minutes".into())),
        code => Err(Error::Remote(format!("Hugging Face answered {code}"))),
    }
}

/// Repositories of one format matching `query` (the most downloaded of all when it is empty).
pub async fn search(http: &reqwest::Client, query: &str, format: Format, sort: Sort, limit: usize) -> Result<Vec<ModelCard>> {
    let library = match format {
        Format::Mlx => "mlx",
        _ => "gguf",
    };
    let mut params: Vec<(&str, String)> =
        vec![("filter", library.into()), ("sort", sort.api().into()), ("direction", "-1".into()), ("limit", limit.to_string())];
    if !query.trim().is_empty() {
        params.push(("search", query.trim().into()));
    }
    for field in ["downloads", "likes", "lastModified", "tags", "pipeline_tag", "gated"] {
        params.push(("expand[]", field.into()));
    }
    let payload = get_json(http, &format!("{HUB}/api/models"), &params).await?;
    let entries = payload.as_array().ok_or_else(|| Error::Remote("unexpected answer from the Hugging Face API".into()))?;
    Ok(entries.iter().filter_map(|entry| card_from_api(entry, format)).collect())
}

/// Everything about one repository, with the size of each file.
pub async fn repo(http: &reqwest::Client, id: &str) -> Result<HfRepo> {
    let payload = get_json(http, &format!("{HUB}/api/models/{id}"), &[("blobs", "true".into())]).await?;
    Ok(repo_from_api(&payload, id))
}

fn repo_from_api(payload: &Value, asked: &str) -> HfRepo {
    let text = |key: &str| payload.get(key).and_then(Value::as_str).unwrap_or("").to_string();
    let files = payload
        .get("siblings")
        .and_then(Value::as_array)
        .map(|siblings| {
            siblings
                .iter()
                .filter_map(|sibling| {
                    Some(HfFile {
                        path: sibling.get("rfilename")?.as_str()?.to_string(),
                        size: sibling.get("size").and_then(Value::as_u64).unwrap_or(0),
                        sha256: sibling.pointer("/lfs/sha256").and_then(Value::as_str).unwrap_or("").to_string(),
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    // An MLX config: {"quantization": {"bits": 8, "group_size": 64, ...per-layer overrides}}
    let quant_bits = payload
        .pointer("/config/quantization_config/bits")
        .or_else(|| payload.pointer("/config/quantization/bits"))
        .and_then(Value::as_f64)
        .unwrap_or(0.0) as f32;
    let id = text("id");
    HfRepo {
        id: if id.is_empty() { asked.to_string() } else { id },
        sha: text("sha"),
        downloads: payload.get("downloads").and_then(Value::as_u64).unwrap_or(0),
        likes: payload.get("likes").and_then(Value::as_u64).unwrap_or(0),
        last_modified: payload.get("lastModified").and_then(Value::as_str).and_then(fmt::parse_datetime),
        tags: payload.get("tags").and_then(Value::as_array).map(|a| a.iter().filter_map(|t| t.as_str().map(String::from)).collect()).unwrap_or_default(),
        library: text("library_name"),
        pipeline: text("pipeline_tag"),
        gated: gated(payload.get("gated")),
        files,
        quant_bits,
        context: payload.pointer("/gguf/context_length").and_then(Value::as_u64),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn repo_ids() {
        assert_eq!(repo_id("https://huggingface.co/org/Repo-GGUF").as_deref(), Some("org/Repo-GGUF"));
        assert_eq!(repo_id("hf.co/org/repo/tree/main").as_deref(), Some("org/repo"));
        assert_eq!(repo_id("org/repo").as_deref(), Some("org/repo"));
        assert_eq!(repo_id("qwen3.5:9b"), None);
        assert_eq!(repo_id("justaname"), None);
    }

    #[test]
    fn search_entries() {
        let entry = json!({
            "id": "mlx-community/Qwen3.5-9B-8bit", "downloads": 1200, "likes": 7, "gated": "auto",
            "lastModified": "2026-03-01T10:00:00.000Z", "pipeline_tag": "image-text-to-text",
            "tags": ["mlx", "safetensors", "base_model:Qwen/Qwen3.5-9B", "license:apache-2.0"]
        });
        let card = card_from_api(&entry, Format::Mlx).unwrap();
        assert_eq!(card.id, "mlx-community/Qwen3.5-9B-8bit");
        assert_eq!(card.sizes, vec!["9b"]);
        assert_eq!(card.capabilities, vec!["vision"]);
        assert!(card.gated && card.updated.is_some());
        assert_eq!(card.description, "Quantized from Qwen/Qwen3.5-9B · license apache-2.0 · image-text-to-text");
        assert_eq!(card.family(), "qwen3.59b8bit");
        assert!(card_from_api(&json!({"id": "noowner"}), Format::Gguf).is_none());
    }

    #[test]
    fn repo_details() {
        let payload = json!({
            "id": "mlx-community/Tiny-4bit", "sha": "abc123", "library_name": "mlx", "tags": ["mlx"], "gated": false,
            "config": {"quantization": {"bits": 4, "group_size": 64}},
            "siblings": [
                {"rfilename": "config.json", "size": 900},
                {"rfilename": "model.safetensors", "size": 5000, "lfs": {"sha256": "feed", "size": 5000}}
            ]
        });
        let repo = repo_from_api(&payload, "x/y");
        assert_eq!((repo.id.as_str(), repo.sha.as_str(), repo.format()), ("mlx-community/Tiny-4bit", "abc123", Format::Mlx));
        assert_eq!(repo.total_size(), 5900);
        assert_eq!(repo.files[1].sha256, "feed");
        assert_eq!(repo.quant_bits, 4.0);
    }
}
