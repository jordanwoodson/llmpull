//! What downloading a repository means: which of its files are fetched, and
//! how it is described before it is.

use llmpull_core::hf::{HfFile, HfRepo};
use llmpull_core::{Build, Context, Fit, Format, Quant, Runtime, fit, hf, quant};

/// Whether a download fetches this file.
///
/// Everything is, except what no MLX loader reads: the repository's own
/// bookkeeping and write-up (`.gitattributes`, `README.md` and other
/// Markdown), pictures and video for the model card, and copies of the weights
/// for other engines (GGUF, ONNX, PyTorch, TensorFlow, Flax). Skipping by
/// exception rather than fetching by rule keeps whatever an MLX model of a
/// kind not thought of here needs — `mlx_lm`'s own list (`*.json`,
/// `model*.safetensors`, `*.py`, `tokenizer.model`, `*.tiktoken`, `*.txt`,
/// `*.jsonl`, `*.jinja`) is a subset of it.
pub(crate) fn is_needed(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    let name = lower.rsplit('/').next().unwrap_or(&lower);
    let extension = name.rsplit_once('.').map(|(_, extension)| extension).unwrap_or("");

    let bookkeeping = matches!(name, ".gitattributes" | ".gitignore") || extension == "md";
    let media = matches!(extension, "png" | "jpg" | "jpeg" | "gif" | "webp" | "svg" | "bmp" | "ico" | "mp4" | "mov" | "webm" | "pdf");
    let other_engines = matches!(extension, "gguf" | "onnx" | "onnx_data" | "tflite")
        || lower.starts_with("onnx/")
        || (name.starts_with("pytorch_model") && extension == "bin")
        || matches!(name, "tf_model.h5" | "flax_model.msgpack" | "rust_model.ot");
    !(bookkeeping || media || other_engines)
}

/// Files that hold MLX weights: safetensors, or the `.npz` archives MLX used before it.
pub(crate) fn is_weights(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    lower.ends_with(".safetensors") || lower.ends_with(".npz")
}

/// The files of `repo` a download fetches.
pub(crate) fn needed_files(repo: &HfRepo) -> Vec<&HfFile> {
    repo.files.iter().filter(|file| is_needed(&file.path)).collect()
}

/// The quantization of an MLX repository. Its name says the most ('4bit-DWQ',
/// 'mixed-3-6bit': neither shows in the config), so the name's label is used
/// whenever it agrees with the bits in the config; the config wins when they
/// differ or the name says nothing.
pub(crate) fn quant_of(repo: &str, config_bits: f32) -> Quant {
    let named = quant::mlx_quant_from_name(repo);
    if config_bits <= 0.0 {
        return Quant::named(&named);
    }
    let from_config = format!("{}bit", config_bits);
    // 'mixed-3-6bit' and '4bit-DWQ' are consistent with a config that says 4 or 6: only a plain 'Nbit' can contradict it.
    let plain_number = named.strip_suffix("bit").and_then(|digits| digits.parse::<f32>().ok());
    if named.is_empty() || plain_number.is_some_and(|bits| bits != config_bits) { Quant::named(&from_config) } else { Quant::named(&named) }
}

/// The part of 'org/name' after the slash.
pub(crate) fn short_name(repo: &str) -> &str {
    repo.rsplit('/').next().unwrap_or(repo)
}

/// The one build an MLX repository offers: the repository itself.
pub(crate) fn build_for(repo: &HfRepo, ctx: &Context) -> Build {
    let files = needed_files(repo);
    let mut build = Build::new(Runtime::HfCache, repo.id.clone(), Format::Mlx);
    build.name = short_name(&repo.id).to_string();
    build.quant = quant_of(&repo.id, repo.quant_bits);
    build.params = quant::params_from_name(&repo.id);
    build.size_bytes = files.iter().map(|file| file.size).sum();
    build.fit = fit::for_format(Format::Mlx, fit::estimate(build.size_bytes, &ctx.hw), &ctx.hw);
    build.updated = repo.last_modified;
    build.command = format!("hf download {}", repo.id);
    if !files.iter().any(|file| is_weights(&file.path)) {
        build.downloadable = false;
        build.note = "no MLX weights in this repository".into();
    } else if repo.gated && hf::token().is_none() {
        build.downloadable = false;
        build.note = format!("gated: accept the terms at {}, then log in with `hf auth login`", repo.url());
    } else if repo.gated {
        build.note = "gated".into();
    } else if build.fit.verdict == Fit::Unsupported {
        // Still worth having for whoever fills a cache here to carry to a Mac.
        build.note = fit::NEEDS_A_MAC.into();
    }
    build
}

#[cfg(test)]
mod tests {
    use super::*;
    use llmpull_core::Fit;
    use llmpull_core::hardware::Hardware;
    use llmpull_core::store::Cache;

    pub(crate) fn file(path: &str, size: u64) -> HfFile {
        HfFile { path: path.into(), size, sha256: String::new() }
    }

    #[test]
    fn skips_only_what_no_mlx_loader_reads() {
        for kept in [
            "config.json",
            "model.safetensors",
            "model-00001-of-00002.safetensors",
            "model.safetensors.index.json",
            "tokenizer.json",
            "tokenizer.model",
            "merges.txt",
            "chat_template.jinja",
            "weights.npz",
            "LICENSE",
            "modeling_custom.py",
            "1_Pooling/config.json",
            "voices/af.pt",
            "prompts/sample.wav",
        ] {
            assert!(is_needed(kept), "{kept}");
        }
        for skipped in [
            ".gitattributes",
            "README.md",
            "USE_POLICY.md",
            "assets/banner.PNG",
            "demo.mp4",
            "model-Q4_K_M.gguf",
            "onnx/model.onnx",
            "onnx/config.json",
            "pytorch_model.bin",
            "pytorch_model-00001-of-00002.bin",
            "tf_model.h5",
            "flax_model.msgpack",
        ] {
            assert!(!is_needed(skipped), "{skipped}");
        }
    }

    #[test]
    fn quantization_from_name_and_config() {
        let label = |repo: &str, bits: f32| quant_of(repo, bits).label;
        assert_eq!(label("mlx-community/Qwen3.5-9B-8bit", 8.0), "8bit");
        assert_eq!(label("mlx-community/gemma-4-12b-it-4bit-DWQ", 4.0), "4bit-DWQ");
        assert_eq!(label("mlx-community/Qwen3-30B-A3B-mixed-3-6bit", 6.0), "mixed-3-6bit");
        // A name with no quantization, or the wrong one, gives way to the config.
        assert_eq!(label("someone/SmolLM-135M-mlx", 4.0), "4bit");
        assert_eq!(label("someone/Model-8bit", 4.0), "4bit");
        // No config: the name is all there is.
        assert_eq!(label("mlx-community/SmolLM-135M-fp16", 0.0), "F16");
        assert_eq!(label("mlx-community/SmolLM2-135M-Instruct", 0.0), "");
        assert_eq!(quant_of("x/y-4bit", 4.0).bits, 4.5);
    }

    #[test]
    fn a_build_is_the_repository() {
        let hw = Hardware { chip: "Test".into(), ram: 64 << 30, metal_budget: 48 << 30, ..Hardware::default() };
        let dir = tempfile::tempdir().unwrap();
        let ctx = Context::with(Cache::new(dir.path()), hw).unwrap();
        let mut repo = HfRepo {
            id: "mlx-community/SmolLM-135M-Instruct-4bit".into(),
            sha: "a".repeat(40),
            tags: vec!["mlx".into()],
            files: vec![file("README.md", 600), file("config.json", 800), file("model.safetensors", 75_000_000)],
            ..HfRepo::default()
        };
        let build = build_for(&repo, &ctx);
        assert_eq!(build.runtime, Runtime::HfCache);
        assert_eq!(build.reference, "mlx-community/SmolLM-135M-Instruct-4bit");
        assert_eq!(build.name, "SmolLM-135M-Instruct-4bit");
        assert_eq!((build.format, build.quant.label.as_str(), build.params.as_str()), (Format::Mlx, "4bit", "135m"));
        assert_eq!(build.size_bytes, 75_000_800, "the README is not downloaded");
        assert_eq!(build.fit.verdict, Fit::Full);
        assert_eq!(build.command, "hf download mlx-community/SmolLM-135M-Instruct-4bit");
        assert!(build.downloadable);

        repo.files.retain(|file| !is_weights(&file.path));
        let build = build_for(&repo, &ctx);
        assert!(!build.downloadable && build.note.contains("no MLX weights"));
    }
}
