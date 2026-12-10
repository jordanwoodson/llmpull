//! Understanding names: parameter size and quantization.
//!
//! GGUF files are named like `Llama-3.2-3B-Instruct-Q4_K_M.gguf`, Ollama tags
//! like `3b-instruct-q4_K_M` or `9b-nvfp4`, and MLX repositories like
//! `Qwen3.5-9B-MLX-8bit` or `gemma-4-12b-it-4bit-DWQ`. All encode the same
//! facts, which the tables need split apart to sort and explain.

use std::sync::LazyLock;

use regex::Regex;

use crate::types::Format;

fn re(pattern: &str) -> Regex {
    Regex::new(pattern).expect("valid pattern")
}

// 3b, 1.5b, 270m, e4b (Gemma's "effective" sizes), 8x7b (mixture of experts)
static PARAM: LazyLock<Regex> = LazyLock::new(|| re(r"(?i)^e?(\d+(?:\.\d+)?)(?:x(\d+(?:\.\d+)?))?([bmk])$"));
// The same inside a longer name; the caller checks what is on either side.
static NAME_PARAM: LazyLock<Regex> = LazyLock::new(|| re(r"(?i)e?\d+(?:\.\d+)?(?:x\d+(?:\.\d+)?)?[bm]"));
// A quant at the end of a file name, optionally followed by a shard suffix.
static FILE_QUANT: LazyLock<Regex> = LazyLock::new(|| {
    re(r"(?i)(?:^|[-._])((?:I?Q\d+(?:_[A-Z0-9]+)*)|B?FP?(?:16|32|64))(?:-(\d{5})-of-(\d{5}))?(?:\.gguf)?$")
});
static QUANT_TOKEN: LazyLock<Regex> =
    LazyLock::new(|| re(r"(?i)^(?:i?q\d+(?:_[a-z0-9]+)*|b?fp?(?:16|32|64)|qat|mxfp\d+|nvfp\d+|int\d+)$"));
// MLX repositories: '4bit', '8-bit', '2.4bit', 'mixed-3-4bit', 'mixed_4_6'.
static MLX_MIXED: LazyLock<Regex> = LazyLock::new(|| re(r"(?i)(?:^|[-._])mixed[-_](\d)[-_](\d)(?:[-_]?bit)?(?:$|[-._])"));
static MLX_BITS: LazyLock<Regex> = LazyLock::new(|| re(r"(?i)(?:^|[-._])(\d{1,2}(?:\.\d)?)[-_]?bit(?:$|[-._])"));
static MLX_FLOAT: LazyLock<Regex> = LazyLock::new(|| re(r"(?i)(?:^|[-._])(b?fp?(?:16|32)|mxfp\d|nvfp\d)(?:$|[-._])"));
static MLX_DWQ: LazyLock<Regex> = LazyLock::new(|| re(r"(?i)(?:^|[-._])dwq(?:$|[-._])"));

/// Normalise casing: q4_k_m -> Q4_K_M, fp16 -> F16, bf16 -> BF16, 4BIT -> 4bit,
/// 4bit-dwq -> 4bit-DWQ. Anything unrecognised is kept as it is, upper-cased.
pub fn canonical(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.contains("bit") || lower.starts_with("mixed") {
        // MLX style: lower-case, with DWQ picked out.
        return lower.replace("dwq", "DWQ");
    }
    let upper = trimmed.to_ascii_uppercase();
    if let Some(rest) = upper.strip_prefix("BFP") {
        return format!("BF{rest}");
    }
    if let Some(rest) = upper.strip_prefix("FP") {
        return format!("F{rest}");
    }
    upper
}

/// Billions of parameters for a size chip; 0 when unknown.
/// '3b' -> 3.0, '270m' -> 0.27, '8x7b' -> 56.0, 'e4b' -> 4.0
pub fn param_count(params: &str) -> f64 {
    let Some(found) = PARAM.captures(params.trim()) else { return 0.0 };
    let mut value: f64 = found[1].parse().unwrap_or(0.0);
    if let Some(times) = found.get(2) {
        value *= times.as_str().parse::<f64>().unwrap_or(1.0);
    }
    match found[3].to_ascii_lowercase().as_str() {
        "m" => value / 1_000.0,
        "k" => value / 1_000_000.0,
        _ => value,
    }
}

fn is_separator(c: char) -> bool {
    matches!(c, '-' | '_' | '.' | '/' | ':')
}

/// Best-effort parameter size from a repository, file or tag name:
/// 'Qwen3.8-27B-GGUF' -> '27b'. The last one named wins. Empty when none is.
pub fn params_from_name(name: &str) -> String {
    let mut best = String::new();
    for found in NAME_PARAM.find_iter(name) {
        let before = name[..found.start()].chars().next_back();
        let after = name[found.end()..].chars().next();
        // '3.5' in 'qwen3.5-9b' is a version, not a size: it has no separator before it.
        if before.is_none_or(is_separator) && after.is_none_or(is_separator) {
            best = found.as_str().to_ascii_lowercase();
        }
    }
    best
}

/// (quant, shard index, shard total) for a GGUF file name; `None` when it is
/// not a model file. Unsharded files report (quant, 0, 0); the quant is empty
/// when the name has none. Vision projector files are companions, not models.
pub fn parse_gguf_filename(filename: &str) -> Option<(String, u32, u32)> {
    let base = filename.rsplit('/').next().unwrap_or(filename);
    let lower = base.to_ascii_lowercase();
    // Projectors and importance matrices are GGUF files, but not models.
    if !lower.ends_with(".gguf") || lower.starts_with("mmproj") || lower.starts_with("imatrix") {
        return None;
    }
    match FILE_QUANT.captures(base) {
        Some(found) => {
            let index = found.get(2).and_then(|m| m.as_str().parse().ok()).unwrap_or(0);
            let total = found.get(3).and_then(|m| m.as_str().parse().ok()).unwrap_or(0);
            Some((canonical(&found[1]), index, total))
        }
        None => Some((String::new(), 0, 0)),
    }
}

/// The quantization an MLX repository's name states: '8bit', '4bit-DWQ',
/// 'mixed-3-4bit', 'BF16', 'MXFP4'. Empty when the name has none. DWQ shows
/// only in the name; a model's config cannot tell it from plain 4-bit.
pub fn mlx_quant_from_name(name: &str) -> String {
    let base = name.rsplit('/').next().unwrap_or(name);
    let dwq = if MLX_DWQ.is_match(base) { "-DWQ" } else { "" };
    if let Some(found) = MLX_MIXED.captures(base) {
        return format!("mixed-{}-{}bit{dwq}", &found[1], &found[2]);
    }
    if let Some(found) = MLX_BITS.captures(base) {
        return format!("{}bit{dwq}", &found[1]);
    }
    if let Some(found) = MLX_FLOAT.captures(base) {
        return canonical(&found[1]);
    }
    String::new()
}

/// The quantization named in a file or repository name of either format.
pub fn quant_from_name(name: &str) -> String {
    let base = name.rsplit('/').next().unwrap_or(name);
    if let Some(found) = FILE_QUANT.captures(base) {
        return canonical(&found[1]);
    }
    mlx_quant_from_name(base)
}

/// The parts of an Ollama tag such as '9b-instruct-q4_K_M' or '12b-nvfp4'.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TagParts {
    /// '3b', 'e4b', '8x7b'
    pub params: String,
    /// 'instruct', 'it', 'text'…
    pub variant: String,
    /// Canonical: 'Q4_K_M', 'F16', 'QAT', 'NVFP4'…
    pub quant: String,
    /// What the name alone implies. A bare tag ('12b') is `Other`: its
    /// manifest decides, and on a Mac that can be either.
    pub format: Format,
    pub cloud: bool,
}

/// Split an Ollama tag name into its parts.
pub fn parse_tag(tag: &str) -> TagParts {
    let mut parts = TagParts::default();
    let mut variant: Vec<&str> = Vec::new();
    for token in tag.split('-') {
        let lower = token.to_ascii_lowercase();
        if lower == "cloud" {
            parts.cloud = true;
        } else if lower == "mlx" {
            parts.format = Format::Mlx;
        } else if parts.params.is_empty() && PARAM.is_match(token) {
            parts.params = lower;
        } else if parts.quant.is_empty() && QUANT_TOKEN.is_match(token) {
            parts.quant = canonical(token);
        } else if lower != "latest" {
            variant.push(token);
        }
    }
    parts.variant = variant.join("-");
    if parts.format == Format::Other && !parts.quant.is_empty() {
        let q = parts.quant.as_str();
        // Ollama's tensor builds are named for their float formats; everything else is GGUF.
        let tensor = q.starts_with("NVFP") || q.starts_with("MXFP") || q.starts_with("INT");
        parts.format = if tensor { Format::Mlx } else { Format::Gguf };
    }
    parts
}

/// Approximate bits per weight, for ordering and the quality meter. 0 when unknown.
pub fn bits(quant: &str) -> f32 {
    let q = quant.trim().to_ascii_uppercase();
    if q.is_empty() {
        return 0.0;
    }
    if q == "QAT" {
        return 4.5;
    }
    // MLX: '8BIT', '2.4BIT', '4BIT-DWQ', 'MIXED-3-4BIT'.
    if let Some(rest) = q.strip_prefix("MIXED-") {
        let digits: Vec<f32> = rest.split(['-', '_']).filter_map(|p| p.trim_end_matches("BIT").parse().ok()).collect();
        if !digits.is_empty() {
            return digits.iter().sum::<f32>() / digits.len() as f32 + 0.5;
        }
    }
    if let Some(position) = q.find("BIT")
        && let Ok(value) = q[..position].trim_end_matches(['-', '_']).parse::<f32>() {
            // MLX stores a scale and a bias per group of weights: about half a bit more.
            return value + 0.5;
        }
    for prefix in ["MXFP", "NVFP", "INT", "BF", "F"] {
        if let Some(rest) = q.strip_prefix(prefix)
            && let Ok(value) = rest.parse::<f32>() {
                return value;
            }
    }
    let Some(rest) = q.strip_prefix("IQ").or_else(|| q.strip_prefix('Q')) else { return 0.0 };
    let (digits, suffix) = match rest.split_once('_') {
        Some((digits, suffix)) => (digits, suffix),
        None => (rest, ""),
    };
    let Ok(base) = digits.parse::<f32>() else { return 0.0 };
    // Within one bit depth: 0 < K_S < K_M < K_L < K_XL, mirroring file size.
    let bump = match suffix {
        "0" => 0.5,
        "1" | "K" | "K_S" => 0.6,
        "K_XS" | "XS" => 0.3,
        "XXS" => 0.1,
        "S" => 0.45,
        "M" => 0.7,
        "K_M" => 0.85,
        // Still short of the next bit depth: Q3_K_L is a 3-bit quant, however large its file.
        "K_L" => 0.92,
        "K_XL" => 0.97,
        _ => 0.5,
    };
    base + bump
}

/// (meter level 0-5, short description) for a number of bits per weight.
pub fn quality_of_bits(bits: f32) -> (u8, &'static str) {
    if bits <= 0.0 {
        (0, "")
    } else if bits < 3.0 {
        (1, "heavy quality loss; only when nothing else fits")
    } else if bits < 4.0 {
        (2, "noticeable quality loss")
    } else if bits < 5.0 {
        (3, "balanced size and quality; the usual default")
    } else if bits < 6.0 {
        (4, "high quality, moderately larger")
    } else if bits < 8.0 {
        (4, "very high quality")
    } else if bits < 12.0 {
        (5, "near-lossless, about twice the size of 4-bit")
    } else {
        (5, "full precision; largest and slowest")
    }
}

/// (meter level 0-5, short description) for a quantization label.
pub fn quality(quant: &str) -> (u8, &'static str) {
    let q = quant.trim().to_ascii_uppercase();
    if q == "QAT" {
        return (4, "quantization-aware 4-bit: near full quality at 4-bit size");
    }
    if q.contains("DWQ") {
        let (level, _) = quality_of_bits(bits(&q));
        return (level.max(1), "distilled 4-bit (DWQ): closer to the original than plain 4-bit at the same size");
    }
    quality_of_bits(bits(&q))
}

/// '■■■□□' for a meter level; empty for level 0.
pub fn meter(level: u8) -> String {
    if level == 0 {
        return String::new();
    }
    let level = level.min(5) as usize;
    format!("{}{}", "■".repeat(level), "□".repeat(5 - level))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_forms() {
        assert_eq!(canonical("q4_k_m"), "Q4_K_M");
        assert_eq!(canonical("fp16"), "F16");
        assert_eq!(canonical("bf16"), "BF16");
        assert_eq!(canonical("8BIT"), "8bit");
        assert_eq!(canonical("4bit-dwq"), "4bit-DWQ");
        assert_eq!(canonical("nvfp4"), "NVFP4");
        assert_eq!(canonical(""), "");
    }

    #[test]
    fn a_larger_file_is_not_a_deeper_quant() {
        assert!(bits("Q3_K_XL") < 4.0 && bits("Q3_K_L") < bits("Q3_K_XL") && bits("Q3_K_M") < bits("Q3_K_L"));
        assert!(bits("Q3_K_XL") < bits("Q4_0"));
        assert_eq!(parse_gguf_filename("imatrix.gguf"), None);
        assert_eq!(parse_gguf_filename("mmproj-model-f16.gguf"), None);
    }

    #[test]
    fn parameter_sizes() {
        assert_eq!(param_count("3b"), 3.0);
        assert_eq!(param_count("270m"), 0.27);
        assert_eq!(param_count("8x7b"), 56.0);
        assert_eq!(param_count("e4b"), 4.0);
        assert_eq!(param_count("large"), 0.0);
        assert_eq!(params_from_name("Qwen3.8-27B-GGUF"), "27b");
        assert_eq!(params_from_name("lmstudio-community/Qwen3.5-9B-MLX-8bit"), "9b");
        assert_eq!(params_from_name("qwen3.5"), "");
        assert_eq!(params_from_name("gemma-4-e4b-it"), "e4b");
        assert_eq!(params_from_name("Llama-3.2-3B-Instruct-Q4_K_M.gguf"), "3b");
    }

    #[test]
    fn gguf_file_names() {
        assert_eq!(parse_gguf_filename("Llama-3.2-3B-Instruct-Q4_K_M.gguf"), Some(("Q4_K_M".into(), 0, 0)));
        assert_eq!(parse_gguf_filename("big-Q8_0-00002-of-00003.gguf"), Some(("Q8_0".into(), 2, 3)));
        assert_eq!(parse_gguf_filename("mmproj-model-f16.gguf"), None);
        assert_eq!(parse_gguf_filename("README.md"), None);
        assert_eq!(parse_gguf_filename("model.gguf"), Some((String::new(), 0, 0)));
        assert_eq!(quant_from_name("org/repo/Model-BF16.gguf"), "BF16");
    }

    #[test]
    fn mlx_names() {
        assert_eq!(mlx_quant_from_name("Qwen3.5-9B-MLX-8bit"), "8bit");
        assert_eq!(mlx_quant_from_name("gemma-4-12b-it-4bit-DWQ"), "4bit-DWQ");
        assert_eq!(mlx_quant_from_name("Qwen3-30B-A3B-mixed-3-4bit"), "mixed-3-4bit");
        assert_eq!(mlx_quant_from_name("Model-2.4bit-mixed"), "2.4bit");
        assert_eq!(mlx_quant_from_name("Model-bf16"), "BF16");
        assert_eq!(mlx_quant_from_name("Model-MXFP4"), "MXFP4");
        assert_eq!(mlx_quant_from_name("Qwen3.5-9B"), "");
        assert_eq!(quant_from_name("mlx-community/Qwen3.5-9B-6bit"), "6bit");
    }

    #[test]
    fn ollama_tags() {
        let tag = parse_tag("9b-instruct-q4_K_M");
        assert_eq!((tag.params.as_str(), tag.variant.as_str(), tag.quant.as_str(), tag.format), ("9b", "instruct", "Q4_K_M", Format::Gguf));
        let tag = parse_tag("12b-nvfp4");
        assert_eq!((tag.params.as_str(), tag.quant.as_str(), tag.format), ("12b", "NVFP4", Format::Mlx));
        let tag = parse_tag("9b-mlx");
        assert_eq!((tag.quant.as_str(), tag.format), ("", Format::Mlx));
        assert_eq!(parse_tag("12b").format, Format::Other);
        assert!(parse_tag("120b-cloud").cloud);
        assert_eq!(parse_tag("latest"), TagParts::default());
    }

    #[test]
    fn bits_and_quality() {
        assert!(bits("Q4_K_M") > bits("Q4_K_S") && bits("Q4_K_S") > bits("Q3_K_L"));
        assert_eq!(bits("8bit"), 8.5);
        assert_eq!(bits("4bit-DWQ"), 4.5);
        assert_eq!(bits("mixed-3-4bit"), 4.0);
        assert_eq!(bits("NVFP4"), 4.0);
        assert_eq!(bits("BF16"), 16.0);
        assert_eq!(bits(""), 0.0);
        assert_eq!(quality("Q4_K_M").0, 3);
        assert_eq!(quality("8bit").0, 5);
        assert_eq!(quality("Q2_K").0, 1);
        assert_eq!(meter(3), "■■■□□");
        assert_eq!(meter(0), "");
    }
}
