//! Recognising the same model under the names different sources give it.

/// A key that is the same for one model family wherever it is listed:
/// 'Gemma 4', 'gemma-4' and 'gemma4' all give 'gemma4'; 'Qwen3.5' gives
/// 'qwen3.5'. An owner in front ('google/gemma-4') is dropped.
pub fn key(name: &str) -> String {
    let last = name.trim().trim_end_matches('/').rsplit('/').next().unwrap_or(name);
    // An Ollama reference carries its tag after a colon.
    let last = last.split(':').next().unwrap_or(last);
    last.chars().filter(|c| c.is_ascii_alphanumeric() || *c == '.').map(|c| c.to_ascii_lowercase()).collect()
}

/// Loose match of a search against a model's names: every word of the query
/// appears somewhere in one of them, ignoring case and punctuation.
pub fn matches(query: &str, haystacks: &[&str]) -> bool {
    let plain = |text: &str| -> String {
        text.chars().filter(|c| c.is_ascii_alphanumeric() || *c == '.').map(|c| c.to_ascii_lowercase()).collect()
    };
    let joined: Vec<String> = haystacks.iter().map(|h| plain(h)).collect();
    query.split_whitespace().map(plain).filter(|w| !w.is_empty()).all(|word| joined.iter().any(|h| h.contains(&word)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys() {
        assert_eq!(key("Gemma 4"), "gemma4");
        assert_eq!(key("gemma-4"), "gemma4");
        assert_eq!(key("google/gemma-4"), "gemma4");
        assert_eq!(key("Qwen3.5"), "qwen3.5");
        assert_eq!(key("qwen3.5:9b-mlx"), "qwen3.5");
    }

    #[test]
    fn search() {
        assert!(matches("gemma 4", &["gemma4", "Gemma 4"]));
        assert!(matches("QWEN coder", &["qwen3-coder"]));
        assert!(!matches("llama", &["gemma4"]));
        assert!(matches("", &["anything"]));
    }
}
