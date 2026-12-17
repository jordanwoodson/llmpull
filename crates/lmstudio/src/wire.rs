//! From what LM Studio says to llmpull's data model. Nothing here does I/O.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use llmpull_core::hardware::Hardware;
use llmpull_core::{Build, Fit, FitInfo, Format, Installed, Kind, Loaded, Quant, Runtime, fit, quant};

/// One thing LM Studio offers to download from a repository. Kept in
/// llmpull's cache, so it is its own type and not LM Studio's JSON.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct RepoOption {
    /// LM Studio's name for it, and where it lands in the models folder:
    /// 'owner/repo/file.gguf' (the first part of a split file), or 'owner/repo' for MLX.
    pub identifier: String,
    pub format: Format,
    /// As LM Studio states it ('Q4_K_M', '4bit'); empty when it doesn't.
    #[serde(default)]
    pub quant: String,
    #[serde(default)]
    pub size_bytes: u64,
    /// LM Studio's own estimate of how it would run on this machine, in its words.
    #[serde(default)]
    pub fit: String,
    #[serde(default)]
    pub recommended: bool,
}

fn text<'a>(value: &'a Value, key: &str) -> &'a str {
    value.get(key).and_then(Value::as_str).unwrap_or("")
}

fn number(value: &Value, key: &str) -> u64 {
    // Sizes are whole numbers; some estimates arrive as floats.
    value.get(key).and_then(|n| n.as_u64().or_else(|| n.as_f64().map(|f| f.max(0.0) as u64))).unwrap_or(0)
}

/// LM Studio's 'compatibilityType' in llmpull's terms. Anything else
/// (the original PyTorch weights of a repository, say) can't be run here.
fn format_of(compatibility: &str) -> Option<Format> {
    match compatibility {
        "gguf" => Some(Format::Gguf),
        "safetensors" => Some(Format::Mlx),
        _ => None,
    }
}

/// The options in an answer to `repository.getModelDownloadOptions`.
pub(crate) fn options_from(result: &Value) -> Vec<RepoOption> {
    let entries = result.get("results").and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[]);
    entries
        .iter()
        .filter_map(|entry| {
            let identifier = text(entry, "indexedModelIdentifier");
            let format = format_of(text(entry, "compatibilityType"))?;
            (!identifier.is_empty()).then(|| RepoOption {
                identifier: identifier.to_string(),
                format,
                quant: text(entry, "quantization").to_string(),
                size_bytes: number(entry, "sizeBytes"),
                fit: text(entry, "fitEstimation").to_string(),
                recommended: entry.get("recommended").and_then(Value::as_bool).unwrap_or(false),
            })
        })
        .collect()
}

/// The token that starts a download of `reference`, from the same answer.
/// It is only good for the LM Studio session that issued it, so it is never cached.
pub(crate) fn download_identifier(result: &Value, reference: &str) -> Option<String> {
    let entries = result.get("results").and_then(Value::as_array)?;
    let wanted = entries.iter().find(|entry| text(entry, "indexedModelIdentifier").eq_ignore_ascii_case(reference))?;
    Some(text(wanted, "downloadIdentifier").to_string()).filter(|token| !token.is_empty())
}

/// 'owner/repo/file.gguf' -> 'owner/repo'
pub(crate) fn repo_of(reference: &str) -> String {
    reference.trim_matches('/').split('/').take(2).collect::<Vec<_>>().join("/")
}

/// The part of a reference after the repository: the file, for a GGUF. Empty for an MLX folder.
fn file_of(reference: &str) -> &str {
    reference.trim_matches('/').splitn(3, '/').nth(2).unwrap_or("")
}

/// A short name for a table row: the file without its folder or extension, or the repository's name.
pub(crate) fn label_of(reference: &str) -> String {
    let last = reference.trim_matches('/').rsplit('/').next().unwrap_or(reference);
    let stem = if last.to_ascii_lowercase().ends_with(".gguf") { &last[..last.len() - 5] } else { last };
    // A split file is named for its first part; the numbering isn't part of the model's name.
    match stem.rfind("-00001-of-") {
        Some(cut) if stem[cut + 10..].chars().all(|c| c.is_ascii_digit()) => stem[..cut].to_string(),
        _ => stem.to_string(),
    }
}

/// The quantization to show: what LM Studio states, unless the name says the
/// same and more ('4bit' stated, '4bit-DWQ' named: DWQ shows only in the name).
pub(crate) fn quant_of(stated: &str, reference: &str) -> Quant {
    let stated = quant::canonical(stated);
    let named = quant::quant_from_name(reference.trim_end_matches('/'));
    let named_says_more = named.len() > stated.len() && named.to_ascii_lowercase().starts_with(&stated.to_ascii_lowercase());
    Quant::named(if stated.is_empty() || named_says_more { &named } else { &stated })
}

/// LM Studio's estimate for a download option, in llmpull's terms. Memory is
/// unified on a Mac, so "fits without the GPU" means it loads but past what
/// Metal will take. LM Studio gives a verdict but no figure; the memory
/// needed is llmpull's own estimate from the size.
pub(crate) fn fit_from(estimation: &str, size_bytes: u64, hw: &Hardware) -> FitInfo {
    let verdict = match estimation {
        "fullGPUOffload" => Fit::Full,
        "partialGPUOffload" => Fit::Partial,
        "fitWithoutGPU" => Fit::Tight,
        "willNotFit" => Fit::TooBig,
        // No estimate, or a word this version of llmpull doesn't know: work it out here.
        _ => return fit::estimate(size_bytes, hw),
    };
    FitInfo { verdict, need_bytes: if size_bytes > 0 { fit::needed_memory(size_bytes) } else { 0 }, by_runtime: true }
}

/// What to type to get the same build with LM Studio's own CLI. A catalog
/// entry is named directly; anything else by its Hugging Face URL.
fn command_for(reference: &str, quant: &Quant, format: Format, entry: Option<&str>) -> String {
    let suffix = if quant.is_known() { format!("@{}", quant.label.to_ascii_lowercase()) } else { String::new() };
    match (entry, format) {
        (Some(entry), Format::Mlx) => format!("lms get {entry}{suffix} --mlx"),
        (Some(entry), _) => format!("lms get {entry}{suffix} --gguf"),
        (None, _) => format!("lms get https://huggingface.co/{}{suffix}", repo_of(reference)),
    }
}

/// A build for a download option. `entry` is the catalog entry it was found
/// under ('google/gemma-4-12b'), when it came from the catalog.
pub(crate) fn build_from(option: &RepoOption, hw: &Hardware, entry: Option<&str>) -> Build {
    let mut build = Build::new(Runtime::LmStudio, option.identifier.clone(), option.format);
    let entry_name = entry.map(|entry| entry.rsplit('/').next().unwrap_or(entry));
    build.name = entry_name.map(String::from).unwrap_or_else(|| label_of(&option.identifier));
    build.quant = quant_of(&option.quant, &option.identifier);
    build.params = [file_of(&option.identifier), repo_of(&option.identifier).as_str(), entry_name.unwrap_or("")]
        .into_iter()
        .map(quant::params_from_name)
        .find(|params| !params.is_empty())
        .unwrap_or_default();
    build.size_bytes = option.size_bytes;
    build.fit = fit::for_format(build.format, fit_from(&option.fit, option.size_bytes, hw), hw);
    build.recommended = option.recommended;
    build.command = command_for(&option.identifier, &build.quant, option.format, entry);
    if build.fit.verdict == Fit::Unsupported {
        build.note = fit::NEEDS_A_MAC.into();
    }
    build
}

/// Where a listed model's files are, relative to the models folder. A model
/// downloaded from LM Studio's catalog is listed under the catalog's name,
/// with its files after an '@':
/// 'liquid/lfm2-350m@LiquidAI/LFM2-350M-GGUF/LFM2-350M-Q4_0.gguf'.
pub(crate) fn files_path(entry: &Value) -> &str {
    let indexed = text(entry, "indexedModelIdentifier");
    match indexed.split_once('@') {
        Some((_catalog_name, files)) => files,
        None if indexed.is_empty() => text(entry, "path"),
        None => indexed,
    }
}

/// The key to load a listed model by when it came from LM Studio's catalog
/// ('liquid/lfm2-350m@q4_0'): loaded by that, it gets the settings the
/// catalog gives it; loaded by its file, it is the bare file.
pub(crate) fn catalog_key(entry: &Value) -> Option<&str> {
    text(entry, "indexedModelIdentifier").contains('@').then(|| text(entry, "modelKey")).filter(|key| !key.is_empty())
}

/// A model in an answer to `system.listDownloadedModels`, without the facts
/// that need the disk (where it is, its health, whether it is bundled).
pub(crate) fn installed_from(entry: &Value) -> Option<Installed> {
    let path = files_path(entry);
    if path.is_empty() {
        return None;
    }
    // The path, not the model key: a key can be shared by several downloaded
    // files of one model, and LM Studio takes a path wherever it takes a key.
    let mut item = Installed::new(Runtime::LmStudio, path);
    item.name = [text(entry, "displayName"), text(entry, "modelKey")].into_iter().find(|name| !name.is_empty()).map(String::from).unwrap_or_else(|| label_of(path));
    item.kind = match text(entry, "type") {
        "llm" => Kind::Llm,
        "embedding" => Kind::Embedding,
        _ => Kind::Other,
    };
    item.format = Format::parse(text(entry, "format"));
    let stated = entry.get("quantization").map(|q| q.as_str().unwrap_or_else(|| text(q, "name"))).unwrap_or("");
    item.quant = quant_of(stated, path);
    if item.quant.is_known() && item.quant.bits == 0.0 {
        // A name llmpull can't size up; LM Studio's own figure is better than nothing.
        item.quant.bits = entry.pointer("/quantization/bits").and_then(Value::as_f64).unwrap_or(0.0) as f32;
    }
    // The size in the name first: it is what the same model's build shows
    // ('0.5b', where LM Studio counts that GGUF's weights and says '630M').
    item.params = Some(quant::params_from_name(path)).filter(|params| !params.is_empty()).unwrap_or_else(|| text(entry, "paramsString").to_ascii_lowercase());
    item.arch = text(entry, "architecture").to_string();
    item.size_bytes = number(entry, "sizeBytes");
    item.context = Some(number(entry, "maxContextLength")).filter(|tokens| *tokens > 0);
    let flag = |key: &str| entry.get(key).and_then(Value::as_bool).unwrap_or(false);
    for (capable, capability) in [(flag("vision"), "vision"), (flag("trainedForToolUse"), "tools"), (item.kind == Kind::Embedding, "embedding")] {
        if capable {
            item.capabilities.push(capability.to_string());
        }
    }
    Some(item)
}

/// The keys of the variants a listed model stands for, when it is one of
/// LM Studio's catalog models rather than files of its own.
pub(crate) fn variants_of(entry: &Value) -> Vec<String> {
    entry.get("variants").and_then(Value::as_array).map(|keys| keys.iter().filter_map(|key| key.as_str().map(String::from)).collect()).unwrap_or_default()
}

/// A model in an answer to `llm.listLoaded`: the path of the model it is an
/// instance of, and the instance.
pub(crate) fn loaded_from(entry: &Value) -> Option<(String, Loaded)> {
    let path = files_path(entry);
    let instance = text(entry, "identifier");
    if path.is_empty() || instance.is_empty() {
        return None;
    }
    // An instance with a time-to-live is unloaded that long after it was last used.
    let expires = match (entry.get("ttlMs").and_then(Value::as_i64), entry.get("lastUsedTime").and_then(Value::as_i64)) {
        (Some(ttl), Some(last_used)) if ttl > 0 => DateTime::<Utc>::from_timestamp_millis(last_used + ttl),
        _ => None,
    };
    let loaded = Loaded { instance: instance.to_string(), size_bytes: 0, context: Some(number(entry, "contextLength")).filter(|tokens| *tokens > 0), expires };
    Some((path.to_string(), loaded))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn mac() -> Hardware {
        Hardware { chip: "Test".into(), ram: 64 << 30, metal_budget: 52 << 30, ..Hardware::default() }
    }

    /// What LM Studio 0.4.31 answered for Qwen/Qwen2.5-0.5B-Instruct-GGUF on 2026-12-09, trimmed to three files.
    fn gguf_options() -> Value {
        json!({"results": [
            {"quantization": "Q4_K_M", "name": "Qwen2.5 0.5B Instruct", "sizeBytes": 491400032u64, "fitEstimation": "fullGPUOffload", "recommended": false,
             "downloadIdentifier": "LE3QOED+tSGIuEREGLOUHNkH", "indexedModelIdentifier": "Qwen/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_k_m.gguf", "compatibilityType": "gguf"},
            {"quantization": "Q8_0", "name": "Qwen2.5 0.5B Instruct", "sizeBytes": 675710816u64, "fitEstimation": "fullGPUOffload", "recommended": true,
             "downloadIdentifier": "H5K6KXDc+o9q66f6n//oM8+t", "indexedModelIdentifier": "Qwen/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q8_0.gguf", "compatibilityType": "gguf"},
            {"quantization": "FP16", "name": "Qwen2.5 0.5B Instruct", "sizeBytes": 1266425696u64, "fitEstimation": "fullGPUOffload", "recommended": false,
             "downloadIdentifier": "48ka54ZF8G5IUQOFSYkSYPOq", "indexedModelIdentifier": "Qwen/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-fp16.gguf", "compatibilityType": "gguf"},
            {"name": "Original weights", "sizeBytes": 6000, "fitEstimation": "willNotFit", "recommended": false,
             "downloadIdentifier": "id-torch", "indexedModelIdentifier": "Qwen/Qwen2.5-0.5B-Instruct-GGUF", "compatibilityType": "torch_safetensors"}
        ]})
    }

    #[test]
    fn download_options_become_builds() {
        let options = options_from(&gguf_options());
        // The original PyTorch weights are not something LM Studio can run.
        assert_eq!(options.len(), 3);
        let build = build_from(&options[0], &mac(), None);
        assert_eq!(build.runtime, Runtime::LmStudio);
        assert_eq!(build.reference, "Qwen/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_k_m.gguf");
        assert_eq!(build.name, "qwen2.5-0.5b-instruct-q4_k_m");
        assert_eq!((build.format, build.quant.label.as_str(), build.params.as_str(), build.size_bytes), (Format::Gguf, "Q4_K_M", "0.5b", 491400032));
        assert_eq!((build.fit.verdict, build.fit.by_runtime), (Fit::Full, true));
        assert!(build.fit.need_bytes > build.size_bytes);
        assert!(!build.recommended && build.downloadable);
        assert_eq!(build.command, "lms get https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF@q4_k_m");
        assert_eq!(build.key(), "lmstudio:qwen/qwen2.5-0.5b-instruct-gguf/qwen2.5-0.5b-instruct-q4_k_m.gguf");
        assert!(build_from(&options[1], &mac(), None).recommended);
        // LM Studio says FP16 where everyone else says F16.
        assert_eq!(build_from(&options[2], &mac(), None).quant.label, "F16");
    }

    #[test]
    fn mlx_and_catalog_builds() {
        let answer = json!({"results": [{"quantization": "4bit", "name": "Gemma 4 12B", "sizeBytes": 7_400_000_000u64, "fitEstimation": "fullGPUOffload",
            "recommended": true, "downloadIdentifier": "t", "indexedModelIdentifier": "lmstudio-community/gemma-4-12B-it-MLX-4bit", "compatibilityType": "safetensors"}]});
        let option = &options_from(&answer)[0];
        let build = build_from(option, &mac(), Some("google/gemma-4-12b"));
        assert_eq!(build.reference, "lmstudio-community/gemma-4-12B-it-MLX-4bit");
        assert_eq!((build.name.as_str(), build.format, build.quant.label.as_str(), build.quant.bits, build.params.as_str()), ("gemma-4-12b", Format::Mlx, "4bit", 4.5, "12b"));
        assert_eq!(build.command, "lms get google/gemma-4-12b@4bit --mlx");
        // Outside the catalog the row is named for the repository.
        assert_eq!(build_from(option, &mac(), None).name, "gemma-4-12B-it-MLX-4bit");

        let gguf = RepoOption { identifier: "lmstudio-community/gemma-4-12B-it-GGUF/gemma-4-12B-it-Q8_0.gguf".into(), format: Format::Gguf, quant: "Q8_0".into(), size_bytes: 1, fit: String::new(), recommended: false };
        assert_eq!(build_from(&gguf, &mac(), Some("google/gemma-4-12b")).command, "lms get google/gemma-4-12b@q8_0 --gguf");
    }

    #[test]
    fn names_and_quantizations() {
        assert_eq!(repo_of("owner/repo/file.gguf"), "owner/repo");
        assert_eq!(repo_of("owner/repo"), "owner/repo");
        assert_eq!(label_of("lmstudio-community/gpt-oss-120b-GGUF/gpt-oss-120b-MXFP4-00001-of-00002.gguf"), "gpt-oss-120b-MXFP4");
        assert_eq!(label_of("mlx-community/Model-4bit"), "Model-4bit");
        // No quantization stated: read it off the name, or leave it blank.
        assert_eq!(quant_of("", "org/Repo-GGUF/Model-9B-Q4_K_M.gguf").label, "Q4_K_M");
        assert_eq!(quant_of("", "org/Repo-GGUF/Model-9B-imatrix.gguf"), Quant::default());
        assert_eq!(quant_of("4bit", "mlx-community/gemma-4-12b-it-4bit-DWQ").label, "4bit-DWQ");
        assert_eq!(quant_of("8bit", "mlx-community/Model-4bit-renamed").label, "8bit");
        assert_eq!(quant_of("Q2_K", "unsloth/Qwen3-235B-A22B-GGUF/Qwen3-235B-A22B-Q2_K-00001-of-00002.gguf").label, "Q2_K");
    }

    #[test]
    fn fit_verdicts() {
        let hw = mac();
        assert_eq!(fit_from("partialGPUOffload", 1 << 30, &hw).verdict, Fit::Partial);
        assert_eq!(fit_from("fitWithoutGPU", 1 << 30, &hw).verdict, Fit::Tight);
        let too_big = fit_from("willNotFit", 63_387_345_440, &hw);
        assert_eq!((too_big.verdict, too_big.by_runtime), (Fit::TooBig, true));
        // Without LM Studio's word, llmpull's own estimate, marked as such.
        let own = fit_from("", 8_000_000_000, &hw);
        assert_eq!((own.verdict, own.by_runtime), (Fit::Full, false));
        assert_eq!(fit_from("somethingNew", 0, &hw), FitInfo::default());
    }

    #[test]
    fn download_tokens_are_found_whatever_the_casing() {
        let answer = gguf_options();
        assert_eq!(download_identifier(&answer, "qwen/qwen2.5-0.5b-instruct-gguf/QWEN2.5-0.5b-instruct-q8_0.gguf").as_deref(), Some("H5K6KXDc+o9q66f6n//oM8+t"));
        assert_eq!(download_identifier(&answer, "Qwen/Qwen2.5-0.5B-Instruct-GGUF/other.gguf"), None);
    }

    /// `system.listDownloadedModels` from LM Studio 0.4.31, verbatim.
    fn listing() -> Value {
        json!([
            {"type": "llm", "modelKey": "qwen2.5-0.5b-instruct", "format": "safetensors", "publisher": "mlx-community", "displayName": "Qwen2.5 0.5B Instruct",
             "path": "mlx-community/Qwen2.5-0.5B-Instruct-4bit", "sizeBytes": 289598797, "indexedModelIdentifier": "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
             "deviceIdentifier": null, "paramsString": "0.5B", "architecture": "qwen2", "quantization": {"bits": 4, "name": "4bit"}, "vision": false,
             "trainedForToolUse": true, "maxContextLength": 32768},
            {"type": "embedding", "modelKey": "text-embedding-nomic-embed-text-v1.5", "format": "gguf", "publisher": "nomic-ai", "displayName": "Nomic Embed Text v1.5",
             "path": "nomic-ai/nomic-embed-text-v1.5-GGUF/nomic-embed-text-v1.5.Q4_K_M.gguf", "sizeBytes": 84106624,
             "indexedModelIdentifier": "nomic-ai/nomic-embed-text-v1.5-GGUF/nomic-embed-text-v1.5.Q4_K_M.gguf", "deviceIdentifier": null,
             "architecture": "nomic-bert", "quantization": {"bits": 4, "name": "Q4_K_M"}, "maxContextLength": 2048}
        ])
    }

    #[test]
    fn listed_models() {
        let entries = listing();
        let mlx = installed_from(&entries[0]).unwrap();
        assert_eq!(mlx.id, "mlx-community/Qwen2.5-0.5B-Instruct-4bit");
        assert_eq!(mlx.reference, mlx.id);
        assert_eq!(mlx.name, "Qwen2.5 0.5B Instruct");
        assert_eq!((mlx.kind, mlx.format, mlx.quant.label.as_str(), mlx.quant.bits), (Kind::Llm, Format::Mlx, "4bit", 4.5));
        assert_eq!((mlx.params.as_str(), mlx.arch.as_str(), mlx.size_bytes, mlx.context), ("0.5b", "qwen2", 289598797, Some(32768)));
        assert_eq!(mlx.capabilities, vec!["tools"]);
        assert_eq!(mlx.key(), "lmstudio:mlx-community/qwen2.5-0.5b-instruct-4bit");

        let embedding = installed_from(&entries[1]).unwrap();
        assert_eq!((embedding.kind, embedding.format, embedding.quant.label.as_str()), (Kind::Embedding, Format::Gguf, "Q4_K_M"));
        assert_eq!(embedding.capabilities, vec!["embedding"]);
        assert_eq!(embedding.params, "");
        assert!(installed_from(&json!({"modelKey": "no-path"})).is_none());
        assert!(variants_of(&entries[0]).is_empty());
        assert_eq!(variants_of(&json!({"variants": ["google/gemma-4-12b@q4_k_m"]})), vec!["google/gemma-4-12b@q4_k_m"]);
    }

    #[test]
    fn an_installed_model_matches_the_build_it_came_from() {
        let answer = json!({"results": [{"quantization": "4bit", "sizeBytes": 289598797, "fitEstimation": "fullGPUOffload", "recommended": true,
            "downloadIdentifier": "t", "indexedModelIdentifier": "mlx-community/Qwen2.5-0.5B-Instruct-4bit", "compatibilityType": "safetensors"}]});
        let build = build_from(&options_from(&answer)[0], &mac(), None);
        let installed = installed_from(&listing()[0]).unwrap();
        assert_eq!(installed.reference, build.reference);
    }

    #[test]
    fn loaded_instances() {
        // `llm.listLoaded` from LM Studio 0.4.31 after a load with a two-minute time-to-live.
        let entry = json!({"type": "llm", "modelKey": "qwen2.5-0.5b-instruct", "path": "mlx-community/Qwen2.5-0.5B-Instruct-4bit",
            "indexedModelIdentifier": "mlx-community/Qwen2.5-0.5B-Instruct-4bit", "identifier": "qwen2.5-0.5b-instruct",
            "instanceReference": "J0qkP6DSk+vl48rhTbgJ6cSF", "ttlMs": 120000, "lastUsedTime": 1796837927092i64, "contextLength": 3072});
        let (path, loaded) = loaded_from(&entry).unwrap();
        assert_eq!(path, "mlx-community/Qwen2.5-0.5B-Instruct-4bit");
        assert_eq!((loaded.instance.as_str(), loaded.context), ("qwen2.5-0.5b-instruct", Some(3072)));
        assert_eq!(loaded.expires, DateTime::<Utc>::from_timestamp_millis(1796837927092 + 120000));
        // Loaded with no time-to-live: it stays until unloaded.
        let mut forever = entry.clone();
        forever["ttlMs"] = Value::Null;
        assert_eq!(loaded_from(&forever).unwrap().1.expires, None);
        assert!(loaded_from(&json!({"path": "a/b"})).is_none());
    }

    #[test]
    fn a_model_from_the_catalog_is_its_files() {
        // `system.listDownloadedModelVariants` from LM Studio 0.4.31 after `lms get liquid/lfm2-350m@q4_0`.
        let variant = json!({"type": "llm", "modelKey": "liquid/lfm2-350m@q4_0", "format": "gguf", "publisher": "liquid", "displayName": "Lfm2 350m",
            "path": "liquid/lfm2-350m", "sizeBytes": 219382717, "indexedModelIdentifier": "liquid/lfm2-350m@LiquidAI/LFM2-350M-GGUF/LFM2-350M-Q4_0.gguf",
            "deviceIdentifier": null, "paramsString": "350M", "architecture": "lfm2", "quantization": {"bits": 4, "name": "Q4_0"}, "maxContextLength": 128000});
        let item = installed_from(&variant).unwrap();
        assert_eq!(item.id, "LiquidAI/LFM2-350M-GGUF/LFM2-350M-Q4_0.gguf");
        assert_eq!((item.reference.as_str(), item.params.as_str(), item.quant.label.as_str()), (item.id.as_str(), "350m", "Q4_0"));
        assert_eq!(catalog_key(&variant), Some("liquid/lfm2-350m@q4_0"));
        assert_eq!(catalog_key(&listing()[0]), None);
        // Loaded by its catalog key, the instance still belongs to the same files.
        let mut loaded = variant.clone();
        loaded["identifier"] = json!("liquid/lfm2-350m@q4_0");
        assert_eq!(loaded_from(&loaded).unwrap().0, item.id);
        // The catalog's own entry stands for its variants and has no files of its own.
        let parent = json!({"modelKey": "liquid/lfm2-350m", "path": "liquid/lfm2-350m", "indexedModelIdentifier": "liquid/lfm2-350m", "variants": ["liquid/lfm2-350m@q4_0"]});
        assert_eq!(files_path(&parent), "liquid/lfm2-350m");
        assert_eq!(variants_of(&parent), vec!["liquid/lfm2-350m@q4_0"]);
    }
}
