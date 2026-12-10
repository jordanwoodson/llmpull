//! The registries Ollama pulls from, asked directly.
//!
//! `GET /v2/<namespace>/<model>/manifests/<tag>` answers with the tag's
//! manifest. Ollama's registry returns a manifest list only to a client that
//! says it accepts one; anyone else gets the llama.cpp child, as old versions
//! of Ollama expect. The children of a list are not served as manifests but
//! as blobs, under their digests. No digest header comes back: a manifest's
//! digest is the SHA-256 of the bytes served.

use futures_util::future::try_join_all;
use llmpull_core::store::Cache;
use llmpull_core::{Error, Result, UpdateState};

use crate::manifest::{Child, ChildSummary, Config, Image, MEDIA_IMAGE, MEDIA_LIST, Manifest, by_preference, digest_hex, digest_of, short_digest};
use crate::names::{ModelName, Runner};

const OLLAMA_REGISTRY: &str = "https://registry.ollama.ai";
const HUGGING_FACE: &str = "https://huggingface.co";

/// What a tag resolves to right now.
pub struct Published {
    /// `sha256:<hex>` of the manifest or list.
    pub digest: String,
    pub manifest: Manifest,
}

#[derive(Clone)]
pub struct Registry {
    http: reqwest::Client,
    cache: Cache,
}

fn base_url(name: &ModelName) -> String {
    if name.is_ollama_registry() {
        OLLAMA_REGISTRY.to_string()
    } else if name.is_hugging_face() {
        HUGGING_FACE.to_string()
    } else {
        format!("https://{}", name.host)
    }
}

impl Registry {
    pub fn new(http: reqwest::Client, cache: Cache) -> Registry {
        Registry { http, cache }
    }

    async fn get(&self, url: &str, name: &ModelName) -> Result<Vec<u8>> {
        let response = self.http.get(url).header("Accept", format!("{MEDIA_LIST}, {MEDIA_IMAGE}")).send().await?;
        match response.status().as_u16() {
            200 => Ok(response.bytes().await?.to_vec()),
            404 => Err(Error::NotFound(format!("the registry has no {}", name.short()))),
            401 | 403 => Err(Error::Remote(format!("the registry won't show {} without signing in", name.short()))),
            code => Err(Error::Remote(format!("the registry answered {code} for {}", name.short()))),
        }
    }

    /// The manifest a tag points at today.
    pub async fn published(&self, name: &ModelName) -> Result<Published> {
        let url = format!("{}/v2/{}/{}/manifests/{}", base_url(name), name.namespace, name.model, name.tag);
        let bytes = self.get(&url, name).await?;
        Ok(Published { digest: digest_of(&bytes), manifest: Manifest::parse(&bytes)? })
    }

    async fn blob(&self, name: &ModelName, digest: &str) -> Result<Vec<u8>> {
        let url = format!("{}/v2/{}/{}/blobs/{digest}", base_url(name), name.namespace, name.model);
        self.get(&url, name).await
    }

    /// Size, format and quantization of one child of a list. Two small
    /// requests the first time; remembered for good after, since a digest
    /// always names the same bytes.
    async fn child(&self, name: &ModelName, child: &Child) -> Result<ChildSummary> {
        let key = format!("ollama-manifest-{}", digest_hex(&child.digest).unwrap_or(&child.digest));
        if let Some(summary) = self.cache.get_stale::<ChildSummary>(&key) {
            return Ok(summary);
        }
        let Manifest::Image(image) = Manifest::parse(&self.blob(name, &child.digest).await?)? else {
            return Err(Error::Remote(format!("{} lists a build that is itself a list", name.short())));
        };
        // The config says the quantization; going without it is better than failing.
        let config = match &image.config {
            Some(layer) => self.blob(name, &layer.digest).await.map(|bytes| Config::parse(&bytes)).unwrap_or_default(),
            None => Config::default(),
        };
        let summary = ChildSummary::new(child, &image, &config);
        self.cache.put(&key, &summary);
        Ok(summary)
    }

    /// The builds behind a tag that holds several, in the order Ollama
    /// prefers them on this Mac. Empty when the tag turns out to hold one.
    pub async fn children(&self, name: &ModelName) -> Result<Vec<ChildSummary>> {
        let Manifest::List(children) = self.published(name).await?.manifest else { return Ok(Vec::new()) };
        let known: Vec<&Child> = by_preference(&children).into_iter().filter(|child| child.runner().is_some()).collect();
        try_join_all(known.into_iter().map(|child| self.child(name, child))).await
    }

    /// Whether the registry now has something else under an installed model's name.
    pub async fn update_state(&self, name: &ModelName, runner: Option<Runner>, installed: &str, local: Option<&Image>) -> Result<UpdateState> {
        let published = self.published(name).await?;
        Ok(compare(&published, runner, installed, local))
    }
}

/// Compare what is installed with what a tag resolves to now.
///
/// `installed` is the digest the local server reports, which for a tag with
/// several builds is the digest of the one build that was pulled, never of the
/// list. `runner` says which build that is, when known. `local` is the
/// installed manifest, for registries whose manifests Ollama does not keep
/// byte for byte.
pub fn compare(published: &Published, runner: Option<Runner>, installed: &str, local: Option<&Image>) -> UpdateState {
    let installed_hex = digest_hex(installed).unwrap_or(installed);
    let same = |digest: &str| digest_hex(digest).unwrap_or(digest).eq_ignore_ascii_case(installed_hex);
    let changed = |digest: &str| UpdateState::Available(format!("the registry now has {} (installed: {})", short_digest(digest), short_digest(installed)));
    match &published.manifest {
        Manifest::List(children) => {
            if children.iter().any(|child| same(&child.digest)) {
                return UpdateState::Current;
            }
            // Not among them: say which build replaced it, the one for the same runner if there is one.
            let ordered = by_preference(children);
            let successor = ordered.iter().find(|child| runner.is_some() && child.runner() == runner).or(ordered.first());
            match successor {
                Some(child) => changed(&child.digest),
                None => UpdateState::Unknown,
            }
        }
        Manifest::Image(image) => {
            if same(&published.digest) {
                return UpdateState::Current;
            }
            // The same layers under a different digest is the same model: only
            // the manifest's wording differs (Hugging Face builds its manifests on request).
            let layers = |image: &Image| -> Vec<String> { image.layers.iter().map(|layer| layer.digest.to_ascii_lowercase()).collect() };
            if local.is_some_and(|local| !local.layers.is_empty() && layers(local) == layers(image)) {
                return UpdateState::Current;
            }
            changed(&published.digest)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIST: &[u8] = include_bytes!("../tests/fixtures/manifest_list.json");
    const GGUF_CHILD: &[u8] = include_bytes!("../tests/fixtures/manifest_gguf_child.json");
    const MLX: &str = "3963be2b16735897054a438b91f1bc64bf454df624967280be2a2d41874131aa";
    const GGUF: &str = "c21dd30c1e38444d3b4faa091407b6fa97221447b4965d74931d43d7f09bbbfd";

    fn published(bytes: &[u8]) -> Published {
        Published { digest: digest_of(bytes), manifest: Manifest::parse(bytes).expect("a manifest") }
    }

    #[test]
    fn registry_addresses() {
        let library = ModelName::parse("gemma4:12b").expect("a name");
        assert_eq!(base_url(&library), "https://registry.ollama.ai");
        assert_eq!(base_url(&ModelName::parse("hf.co/unsloth/Repo-GGUF:Q4_K_M").expect("a name")), "https://huggingface.co");
        assert_eq!(base_url(&ModelName::parse("registry.example.com/team/model").expect("a name")), "https://registry.example.com");
    }

    #[test]
    fn either_child_of_an_unchanged_list_is_current() {
        let list = published(LIST);
        // The local server reports the child's digest, without 'sha256:'.
        assert_eq!(compare(&list, Some(Runner::Mlx), MLX, None), UpdateState::Current);
        assert_eq!(compare(&list, Some(Runner::LlamaCpp), GGUF, None), UpdateState::Current);
        assert_eq!(compare(&list, None, &format!("sha256:{GGUF}"), None), UpdateState::Current);
    }

    #[test]
    fn a_list_without_the_installed_child_has_an_update() {
        let list = published(LIST);
        let old = "0".repeat(64);
        // The successor named is the build for the same runner.
        let UpdateState::Available(detail) = compare(&list, Some(Runner::LlamaCpp), &old, None) else { panic!("expected an update") };
        assert_eq!(detail, "the registry now has c21dd30c1e38 (installed: 000000000000)");
        let UpdateState::Available(detail) = compare(&list, None, &old, None) else { panic!("expected an update") };
        assert!(detail.contains("3963be2b1673"), "with no runner known, Ollama's own pick: {detail}");
    }

    #[test]
    fn a_single_manifest_is_compared_by_digest_then_by_layers() {
        let image = published(GGUF_CHILD);
        let digest = image.digest.clone();
        assert_eq!(compare(&image, None, &digest, None), UpdateState::Current);
        assert!(matches!(compare(&image, None, &"0".repeat(64), None), UpdateState::Available(_)));

        // Same layers, different wording of the manifest: still current.
        let Manifest::Image(same_layers) = Manifest::parse(GGUF_CHILD).expect("a manifest") else { panic!("expected an image") };
        assert_eq!(compare(&image, None, &"0".repeat(64), Some(&same_layers)), UpdateState::Current);
        let mut other = same_layers.clone();
        other.layers[1].digest = format!("sha256:{}", "f".repeat(64));
        assert!(matches!(compare(&image, None, &"0".repeat(64), Some(&other)), UpdateState::Available(_)));
    }
}
