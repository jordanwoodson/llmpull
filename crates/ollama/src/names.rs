//! Model names, and the references llmpull uses for them.
//!
//! Ollama names a model `host/namespace/model:tag` and lets the front parts
//! default: `gemma4:12b` is `registry.ollama.ai/library/gemma4:12b`. A tag can
//! hold the same model for several runners (MLX and llama.cpp), and Ollama
//! picks one unless told which. A reference is therefore a name plus,
//! optionally, the runner: `gemma4:12b` is whatever Ollama would pick on this
//! Mac, `gemma4:12b@llamacpp` is the llama.cpp (GGUF) copy of the same tag.
//! `@` cannot appear in an Ollama name, so the two never collide.

use llmpull_core::Format;

/// The registry Ollama assumes when a name has no host.
pub const DEFAULT_HOST: &str = "registry.ollama.ai";
/// What the newer manifest tree on disk calls the same registry.
pub const SITE_HOST: &str = "ollama.com";
pub const DEFAULT_NAMESPACE: &str = "library";
pub const DEFAULT_TAG: &str = "latest";
pub const HF_HOST: &str = "hf.co";

/// The engine that runs a build. A manifest list names one per child.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Runner {
    Mlx,
    LlamaCpp,
    /// Ollama's own engine for GGUF files.
    Ggml,
}

impl Runner {
    /// The order Ollama tries them in on Apple Silicon (since 0.40.0).
    pub const PREFERENCE: [Runner; 3] = [Runner::Mlx, Runner::LlamaCpp, Runner::Ggml];

    pub fn as_str(self) -> &'static str {
        match self {
            Runner::Mlx => "mlx",
            Runner::LlamaCpp => "llamacpp",
            Runner::Ggml => "ggml",
        }
    }

    pub fn parse(text: &str) -> Option<Runner> {
        match text.trim().to_ascii_lowercase().as_str() {
            "mlx" => Some(Runner::Mlx),
            "llamacpp" | "llama.cpp" => Some(Runner::LlamaCpp),
            "ggml" => Some(Runner::Ggml),
            _ => None,
        }
    }

    /// What the runner loads.
    pub fn format(self) -> Format {
        match self {
            Runner::Mlx => Format::Mlx,
            Runner::LlamaCpp | Runner::Ggml => Format::Gguf,
        }
    }

    /// Lower is tried first.
    pub fn rank(self) -> usize {
        Runner::PREFERENCE.iter().position(|r| *r == self).unwrap_or(Runner::PREFERENCE.len())
    }
}

/// A full model name. Parts keep the casing they were given in: Ollama
/// compares names without regard to case but stores them as typed.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ModelName {
    pub host: String,
    pub namespace: String,
    pub model: String,
    pub tag: String,
}

impl ModelName {
    /// Parse what Ollama itself accepts: `model`, `model:tag`, `user/model:tag`,
    /// `host/namespace/model:tag`. `None` when a part is missing or has
    /// characters a name cannot hold.
    pub fn parse(text: &str) -> Option<ModelName> {
        let text = text.trim();
        // A colon is the tag separator only after the last slash; before it, it is a port.
        let (path, tag) = match text.rfind(':') {
            Some(colon) if !text[colon..].contains('/') => (&text[..colon], &text[colon + 1..]),
            _ => (text, DEFAULT_TAG),
        };
        let parts: Vec<&str> = path.split('/').collect();
        let (host, namespace, model) = match parts.as_slice() {
            [model] => (DEFAULT_HOST.to_string(), DEFAULT_NAMESPACE.to_string(), *model),
            [namespace, model] => (DEFAULT_HOST.to_string(), namespace.to_string(), *model),
            [host, middle @ .., model] => (host.to_string(), middle.join("/"), *model),
            [] => return None,
        };
        let host = if host.eq_ignore_ascii_case("huggingface.co") { HF_HOST.to_string() } else { host };
        let valid = |part: &str| !part.is_empty() && part.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'));
        let valid_host = !host.is_empty() && host.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '.' | ':'));
        let valid_namespace = namespace.split('/').all(valid);
        (valid_host && valid_namespace && valid(model) && valid(tag)).then(|| ModelName {
            host,
            namespace,
            model: model.to_string(),
            tag: tag.to_string(),
        })
    }

    /// From a path under one of the manifest trees: `<host>/<namespace>/<model>/<tag>`.
    pub fn from_manifest_path(parts: &[String]) -> Option<ModelName> {
        match parts {
            [host, middle @ .., model, tag] if !middle.is_empty() => {
                Some(ModelName { host: host.clone(), namespace: middle.join("/"), model: model.clone(), tag: tag.clone() })
            }
            _ => None,
        }
    }

    /// Ollama's own registry, under either of its names.
    pub fn is_ollama_registry(&self) -> bool {
        self.host.eq_ignore_ascii_case(DEFAULT_HOST) || self.host.eq_ignore_ascii_case(SITE_HOST)
    }

    pub fn is_hugging_face(&self) -> bool {
        self.host.eq_ignore_ascii_case(HF_HOST)
    }

    /// The name without its tag, as short as Ollama prints it: `gemma4`,
    /// `user/model`, `hf.co/owner/repo`.
    pub fn short_model(&self) -> String {
        if !self.is_ollama_registry() {
            format!("{}/{}/{}", self.host, self.namespace, self.model)
        } else if self.namespace.eq_ignore_ascii_case(DEFAULT_NAMESPACE) {
            self.model.clone()
        } else {
            format!("{}/{}", self.namespace, self.model)
        }
    }

    /// The name as `ollama list` prints it: `gemma4:12b`, `user/model:latest`,
    /// `hf.co/owner/repo:Q4_K_M`.
    pub fn short(&self) -> String {
        format!("{}:{}", self.short_model(), self.tag)
    }

    /// The same for the same model however it was typed: lower case, with
    /// the registry's two names folded into one.
    pub fn key(&self) -> String {
        let host = if self.is_ollama_registry() { DEFAULT_HOST } else { self.host.as_str() };
        format!("{host}/{}/{}:{}", self.namespace, self.model, self.tag).to_lowercase()
    }

    /// Its page path on ollama.com: `library/gemma4` or `user/model`.
    pub fn site_path(&self) -> String {
        format!("{}/{}", self.namespace, self.model)
    }

    pub fn with_tag(&self, tag: &str) -> ModelName {
        ModelName { tag: tag.to_string(), ..self.clone() }
    }
}

/// What a `Build` downloads and an `Installed` is: a name, and the runner
/// when it is not the one Ollama would choose by itself.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Reference {
    pub name: ModelName,
    pub runner: Option<Runner>,
}

impl Reference {
    pub fn parse(text: &str) -> Option<Reference> {
        let text = text.trim();
        match text.rsplit_once('@') {
            Some((name, runner)) => Some(Reference { name: ModelName::parse(name)?, runner: Some(Runner::parse(runner)?) }),
            None => Some(Reference { name: ModelName::parse(text)?, runner: None }),
        }
    }

    pub fn new(name: ModelName, runner: Option<Runner>) -> Reference {
        Reference { name, runner }
    }

    /// The command that does the same download. `--runner` is a real flag of
    /// `ollama pull`, though its help does not list it.
    pub fn pull_command(&self) -> String {
        match self.runner {
            Some(runner) => format!("ollama pull --runner {} {}", runner.as_str(), self.name.short()),
            None => format!("ollama pull {}", self.name.short()),
        }
    }
}

impl std::fmt::Display for Reference {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.runner {
            Some(runner) => write!(f, "{}@{}", self.name.short(), runner.as_str()),
            None => f.write_str(&self.name.short()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn short(text: &str) -> Option<String> {
        ModelName::parse(text).map(|name| name.short())
    }

    #[test]
    fn names_default_their_missing_parts() {
        assert_eq!(short("gemma4").as_deref(), Some("gemma4:latest"));
        assert_eq!(short("gemma4:12b").as_deref(), Some("gemma4:12b"));
        assert_eq!(short("library/gemma4:12b").as_deref(), Some("gemma4:12b"));
        assert_eq!(short("registry.ollama.ai/library/gemma4:12b").as_deref(), Some("gemma4:12b"));
        assert_eq!(short("ollama.com/library/gemma4:12b").as_deref(), Some("gemma4:12b"));
        assert_eq!(short("huihui_ai/deephermes3:8b").as_deref(), Some("huihui_ai/deephermes3:8b"));
        assert_eq!(short("hf.co/unsloth/gemma-3-270m-it-GGUF:Q4_K_M").as_deref(), Some("hf.co/unsloth/gemma-3-270m-it-GGUF:Q4_K_M"));
        assert_eq!(short("huggingface.co/Org/Repo").as_deref(), Some("hf.co/Org/Repo:latest"));
        assert_eq!(short("localhost:5000/team/model:v1").as_deref(), Some("localhost:5000/team/model:v1"));
        assert_eq!(short(""), None);
        assert_eq!(short("bad name"), None);
        assert_eq!(short("model:"), None);
    }

    #[test]
    fn keys_ignore_case_and_which_registry_name() {
        let a = ModelName::parse("Gemma4:12B").map(|n| n.key());
        let b = ModelName::parse("ollama.com/library/gemma4:12b").map(|n| n.key());
        assert_eq!(a, b);
        assert_ne!(a, ModelName::parse("someone/gemma4:12b").map(|n| n.key()));
    }

    #[test]
    fn manifest_paths() {
        let parts: Vec<String> = ["ollama.com", "library", "gemma3", "270m"].iter().map(|s| s.to_string()).collect();
        assert_eq!(ModelName::from_manifest_path(&parts).map(|n| n.short()).as_deref(), Some("gemma3:270m"));
        let parts: Vec<String> = ["hf.co", "unsloth", "Repo-GGUF", "Q4_K_M"].iter().map(|s| s.to_string()).collect();
        assert_eq!(ModelName::from_manifest_path(&parts).map(|n| n.short()).as_deref(), Some("hf.co/unsloth/Repo-GGUF:Q4_K_M"));
        assert_eq!(ModelName::from_manifest_path(&parts[..2]), None);
    }

    #[test]
    fn references_carry_the_runner() {
        let plain = Reference::parse("gemma4:12b").expect("a plain name");
        assert_eq!((plain.runner, plain.to_string().as_str()), (None, "gemma4:12b"));
        assert_eq!(plain.pull_command(), "ollama pull gemma4:12b");

        let gguf = Reference::parse("gemma4:12b@llamacpp").expect("a name with a runner");
        assert_eq!(gguf.runner, Some(Runner::LlamaCpp));
        assert_eq!(gguf.name, plain.name);
        assert_eq!(gguf.to_string(), "gemma4:12b@llamacpp");
        assert_eq!(gguf.pull_command(), "ollama pull --runner llamacpp gemma4:12b");

        assert_eq!(Reference::parse("gemma4:12b@nonsense"), None);
    }

    #[test]
    fn runner_order_is_mlx_first() {
        assert!(Runner::Mlx.rank() < Runner::LlamaCpp.rank() && Runner::LlamaCpp.rank() < Runner::Ggml.rank());
        assert_eq!(Runner::Mlx.format(), Format::Mlx);
        assert_eq!(Runner::Ggml.format(), Format::Gguf);
    }
}
