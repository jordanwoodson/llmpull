//! Manifests: what a tag is made of.
//!
//! A tag resolves to either one image manifest (a config blob and layers) or,
//! since Ollama 0.40, a manifest list whose children are the same model built
//! for different runners. A GGUF image has one big `image.model` layer; an MLX
//! image has one `image.tensor` layer per tensor, hundreds of them.

use llmpull_core::{Error, Format, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::names::Runner;

pub const MEDIA_LIST: &str = "application/vnd.ollama.manifest.list.v2+json";
pub const MEDIA_IMAGE: &str = "application/vnd.docker.distribution.manifest.v2+json";
const MEDIA_TENSOR: &str = "application/vnd.ollama.image.tensor";
/// Layers a GGUF runner loads into memory: the model, a vision projector, an adapter, a draft model.
const MEDIA_GGUF_WEIGHTS: [&str; 4] = [
    "application/vnd.ollama.image.model",
    "application/vnd.ollama.image.projector",
    "application/vnd.ollama.image.adapter",
    "application/vnd.ollama.image.draft",
];

/// `sha256:<hex>` for some bytes: how the registry and Ollama name a manifest.
pub fn digest_of(bytes: &[u8]) -> String {
    let hash = Sha256::digest(bytes);
    let mut text = String::with_capacity(7 + hash.len() * 2);
    text.push_str("sha256:");
    for byte in hash {
        text.push_str(&format!("{byte:02x}"));
    }
    text
}

/// The 64 hex characters of a digest, whether written `sha256:<hex>`,
/// `sha256-<hex>` (blob file names) or bare (the local API). `None` for anything else.
pub fn digest_hex(digest: &str) -> Option<&str> {
    let hex = digest.strip_prefix("sha256:").or_else(|| digest.strip_prefix("sha256-")).unwrap_or(digest);
    (hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit())).then_some(hex)
}

/// The first twelve characters, which is how the site and `ollama list` show a digest.
pub fn short_digest(digest: &str) -> &str {
    let hex = digest.strip_prefix("sha256:").or_else(|| digest.strip_prefix("sha256-")).unwrap_or(digest);
    &hex[..hex.len().min(12)]
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Layer {
    #[serde(rename = "mediaType", default)]
    pub media_type: String,
    pub digest: String,
    #[serde(default)]
    pub size: u64,
}

/// One manifest of a list.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Child {
    pub digest: String,
    #[serde(default)]
    pub runner: String,
    #[serde(default)]
    pub format: String,
}

impl Child {
    pub fn runner(&self) -> Option<Runner> {
        Runner::parse(&self.runner)
    }
}

/// A config blob and the layers that go with it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Image {
    pub config: Option<Layer>,
    pub layers: Vec<Layer>,
    /// Stated only by manifests published as part of a list.
    pub runner: Option<Runner>,
    format: String,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Manifest {
    Image(Image),
    List(Vec<Child>),
}

#[derive(Deserialize)]
struct Raw {
    #[serde(rename = "mediaType", default)]
    media_type: String,
    #[serde(default)]
    config: Option<Layer>,
    #[serde(default)]
    layers: Option<Vec<Layer>>,
    #[serde(default)]
    manifests: Option<Vec<Child>>,
    #[serde(default)]
    runner: String,
    #[serde(default)]
    format: String,
}

impl Manifest {
    pub fn parse(bytes: &[u8]) -> Result<Manifest> {
        let raw: Raw = serde_json::from_slice(bytes).map_err(|error| Error::other(format!("not a manifest: {error}")))?;
        if raw.media_type == MEDIA_LIST || (raw.manifests.is_some() && raw.layers.is_none()) {
            return Ok(Manifest::List(raw.manifests.unwrap_or_default()));
        }
        if raw.config.is_none() && raw.layers.is_none() {
            return Err(Error::other("not a manifest: it has neither layers nor a config"));
        }
        Ok(Manifest::Image(Image {
            config: raw.config,
            layers: raw.layers.unwrap_or_default(),
            runner: Runner::parse(&raw.runner),
            format: raw.format,
        }))
    }
}

/// The children of a list in the order Ollama would try them on this Mac.
/// Children for runners this version does not know of come last, as given.
pub fn by_preference(children: &[Child]) -> Vec<&Child> {
    let mut ordered: Vec<&Child> = children.iter().collect();
    ordered.sort_by_key(|child| child.runner().map(Runner::rank).unwrap_or(usize::MAX));
    ordered
}

impl Image {
    /// Manifests outside a list say nothing of their format, so the layers decide.
    pub fn format(&self) -> Format {
        match Format::parse(&self.format) {
            Format::Other if self.layers.iter().any(|l| l.media_type == MEDIA_TENSOR) => Format::Mlx,
            Format::Other if self.layers.iter().any(|l| l.media_type == MEDIA_GGUF_WEIGHTS[0]) => Format::Gguf,
            format => format,
        }
    }

    /// Every blob the image needs on disk. The copy Ollama keeps in its older
    /// manifest tree also lists the manifests themselves as layers; those are
    /// blobs like any other.
    pub fn blobs(&self) -> impl Iterator<Item = &Layer> {
        self.config.iter().chain(self.layers.iter())
    }

    /// What a pull downloads and `ollama list` reports: the config and every layer.
    pub fn size(&self) -> u64 {
        self.blobs().filter(|l| l.media_type != MEDIA_LIST && l.media_type != MEDIA_IMAGE).map(|l| l.size).sum()
    }

    /// What is loaded into memory. For MLX that is the sum of the tensors,
    /// the figure Ollama itself holds against free memory before loading.
    pub fn weights(&self) -> u64 {
        match self.format() {
            Format::Mlx => self.layers.iter().filter(|l| l.media_type == MEDIA_TENSOR).map(|l| l.size).sum(),
            _ => self.layers.iter().filter(|l| MEDIA_GGUF_WEIGHTS.contains(&l.media_type.as_str())).map(|l| l.size).sum(),
        }
    }
}

/// The few fields of a config blob that describe the build.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
pub struct Config {
    /// 'Q4_K_M' for GGUF, 'nvfp4' for some MLX builds, often empty.
    #[serde(default)]
    pub file_type: String,
    /// The parameter count as Ollama prints it: '11.9B', '268.10M'.
    #[serde(default)]
    pub model_type: String,
    #[serde(default)]
    pub model_family: String,
    /// Stated by newer builds: 'completion', 'embedding', 'vision'…
    #[serde(default, deserialize_with = "null_as_empty")]
    pub capabilities: Vec<String>,
}

/// Ollama writes `null` where a list is empty.
fn null_as_empty<'de, D: serde::Deserializer<'de>>(deserializer: D) -> std::result::Result<Vec<String>, D::Error> {
    Ok(Option::<Vec<String>>::deserialize(deserializer)?.unwrap_or_default())
}

impl Config {
    pub fn parse(bytes: &[u8]) -> Config {
        serde_json::from_slice(bytes).unwrap_or_default()
    }
}

/// What llmpull keeps about a published child of a list. A digest never
/// changes meaning, so this is remembered for good.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChildSummary {
    pub digest: String,
    /// 'mlx', 'llamacpp', 'ggml'
    pub runner: String,
    pub format: Format,
    pub size: u64,
    pub weights: u64,
    /// From the config blob; empty when it does not say.
    #[serde(default)]
    pub quant: String,
}

impl ChildSummary {
    pub fn new(child: &Child, image: &Image, config: &Config) -> ChildSummary {
        let format = match Format::parse(&child.format) {
            Format::Other => image.format(),
            format => format,
        };
        ChildSummary {
            digest: child.digest.clone(),
            runner: child.runner.clone(),
            format,
            size: image.size(),
            weights: image.weights(),
            quant: config.file_type.clone(),
        }
    }

    pub fn runner(&self) -> Option<Runner> {
        Runner::parse(&self.runner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIST: &[u8] = include_bytes!("../tests/fixtures/manifest_list.json");
    const GGUF_CHILD: &[u8] = include_bytes!("../tests/fixtures/manifest_gguf_child.json");
    const MLX_CHILD: &[u8] = include_bytes!("../tests/fixtures/manifest_mlx_child.json");
    const MLX_CONFIG: &[u8] = include_bytes!("../tests/fixtures/config_mlx.json");

    #[test]
    fn digests() {
        // The list is stored on disk under the digest of exactly these bytes.
        assert_eq!(digest_of(LIST), "sha256:ff630aa6794861410c5cd3662c7eca98b2606cff0981806d9cbc3d3e137927cf");
        assert_eq!(digest_hex("sha256:ff630aa6794861410c5cd3662c7eca98b2606cff0981806d9cbc3d3e137927cf").map(str::len), Some(64));
        assert_eq!(digest_hex("sha256-ff630aa6794861410c5cd3662c7eca98b2606cff0981806d9cbc3d3e137927cf").map(str::len), Some(64));
        assert_eq!(digest_hex("sha256:model"), None);
        assert_eq!(short_digest("sha256:ff630aa6794861410c5cd3662c7eca98b2606cff0981806d9cbc3d3e137927cf"), "ff630aa67948");
        assert_eq!(short_digest("abc"), "abc");
    }

    #[test]
    fn a_list_orders_its_children_mlx_first() {
        let Manifest::List(children) = Manifest::parse(LIST).expect("the list parses") else { panic!("expected a list") };
        // Published with llama.cpp first; this Mac prefers MLX.
        assert_eq!(children[0].runner(), Some(Runner::LlamaCpp));
        let ordered = by_preference(&children);
        assert_eq!(ordered[0].runner(), Some(Runner::Mlx));
        assert_eq!(ordered[0].format, "safetensors");
        assert_eq!(short_digest(&ordered[0].digest), "3963be2b1673");
        assert_eq!(ordered[1].runner(), Some(Runner::LlamaCpp));
    }

    #[test]
    fn a_gguf_image() {
        let Manifest::Image(image) = Manifest::parse(GGUF_CHILD).expect("the image parses") else { panic!("expected an image") };
        assert_eq!((image.format(), image.runner), (Format::Gguf, Some(Runner::LlamaCpp)));
        // Model, projector and draft are weights; template, license and params are not.
        assert_eq!(image.weights(), 7_381_383_680 + 175_115_616 + 465_109_152);
        assert_eq!(image.size(), image.weights() + 13 + 10_174 + 64 + 242);
        assert_eq!(image.blobs().count(), 7);
    }

    #[test]
    fn an_mlx_image_without_a_stated_format() {
        let text = String::from_utf8_lossy(MLX_CHILD).replace("\"runner\": \"mlx\",", "").replace("\"format\": \"safetensors\"", "\"x\": 0");
        let Manifest::Image(image) = Manifest::parse(text.as_bytes()).expect("the image parses") else { panic!("expected an image") };
        assert_eq!(image.runner, None);
        // The tensor layers give it away.
        assert_eq!(image.format(), Format::Mlx);
        assert_eq!(image.weights(), 269_223_378);
        assert_eq!(image.size(), 269_223_378 + 5_181 + 203);
    }

    #[test]
    fn a_child_summary() {
        let Manifest::List(children) = Manifest::parse(LIST).expect("the list parses") else { panic!("expected a list") };
        let Manifest::Image(image) = Manifest::parse(MLX_CHILD).expect("the image parses") else { panic!("expected an image") };
        let summary = ChildSummary::new(by_preference(&children)[0], &image, &Config::parse(MLX_CONFIG));
        assert_eq!((summary.format, summary.runner(), summary.quant.as_str()), (Format::Mlx, Some(Runner::Mlx), "nvfp4"));
        assert_eq!(summary.weights, 269_223_378);
    }

    #[test]
    fn what_is_not_a_manifest() {
        assert!(Manifest::parse(b"{}").is_err());
        assert!(Manifest::parse(b"<html>").is_err());
        // A cloud model's stub: a config and no layers at all.
        let stub = br#"{"config":{"digest":"sha256:b69d","mediaType":"application/vnd.docker.container.image.v1+json","size":312},"layers":[],"schemaVersion":2}"#;
        let Manifest::Image(image) = Manifest::parse(stub).expect("the stub parses") else { panic!("expected an image") };
        assert_eq!((image.format(), image.size(), image.weights()), (Format::Other, 312, 0));
    }
}
