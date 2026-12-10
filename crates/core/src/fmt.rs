//! Small formatting and parsing helpers shared by the adapters and the UI.

use chrono::{DateTime, Utc};

/// '88.6M' -> 88600000, '1,390' -> 1390. 0 when unparseable.
pub fn parse_count(text: &str) -> u64 {
    let text = text.trim();
    let (number, multiplier) = match text.chars().next_back().map(|c| c.to_ascii_uppercase()) {
        Some('K') => (&text[..text.len() - 1], 1e3),
        Some('M') => (&text[..text.len() - 1], 1e6),
        Some('B') => (&text[..text.len() - 1], 1e9),
        _ => (text, 1.0),
    };
    number.trim().replace(',', "").parse::<f64>().map(|n| (n * multiplier) as u64).unwrap_or(0)
}

/// The first size in the text: '2.0GB' -> 2000000000, 'about 6.6 GB' -> 6600000000.
/// Units are upper-case only, so a parameter size such as '3b' is not one. 0 when there is none.
pub fn parse_size(text: &str) -> u64 {
    const UNITS: [(&str, f64); 4] = [("KB", 1e3), ("MB", 1e6), ("GB", 1e9), ("TB", 1e12)];
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_digit() && (i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || matches!(bytes[i - 1], b'.' | b':' | b'-' | b'_'))) {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
                i += 1;
            }
            let number = &text[start..i];
            let rest = text[i..].trim_start();
            for (unit, multiplier) in UNITS {
                if let Some(after) = rest.strip_prefix(unit)
                    && !after.chars().next().is_some_and(|c| c.is_ascii_alphanumeric())
                        && let Ok(value) = number.parse::<f64>() {
                            return (value * multiplier) as u64;
                        }
            }
        } else {
            i += 1;
        }
    }
    0
}

/// Decimal units, the way LM Studio, Ollama and Hugging Face report sizes. '—' for nothing.
pub fn human_bytes(bytes: u64) -> String {
    if bytes == 0 {
        return "—".into();
    }
    let mut value = bytes as f64;
    for unit in ["B", "KB", "MB", "GB"] {
        if value < 1000.0 {
            return if unit == "B" || unit == "KB" { format!("{value:.0} {unit}") } else { format!("{value:.1} {unit}") };
        }
        value /= 1000.0;
    }
    format!("{value:.1} TB")
}

/// Memory the way it is sold: 68719476736 reads as '64 GB'.
pub fn human_memory(bytes: u64) -> String {
    if bytes == 0 {
        return "—".into();
    }
    let gib = bytes as f64 / (1u64 << 30) as f64;
    if gib < 1.0 {
        format!("{:.0} MB", bytes as f64 / (1u64 << 20) as f64)
    } else if (gib - gib.round()).abs() < 0.05 {
        format!("{gib:.0} GB")
    } else {
        format!("{gib:.1} GB")
    }
}

pub fn human_count(n: u64) -> String {
    match n {
        0 => "—".into(),
        1..=999 => n.to_string(),
        1_000..=999_999 => format!("{:.1}K", n as f64 / 1e3),
        1_000_000..=999_999_999 => format!("{:.1}M", n as f64 / 1e6),
        _ => format!("{:.1}B", n as f64 / 1e9),
    }
}

/// '262144' -> '256K', '8192' -> '8K', '2048' -> '2K'.
pub fn human_context(tokens: u64) -> String {
    match tokens {
        0 => "—".into(),
        1..=999 => tokens.to_string(),
        _ if tokens >= 1_000_000 && !tokens.is_multiple_of(1024) => format!("{:.1}M", tokens as f64 / 1e6),
        _ if tokens.is_multiple_of(1024) && tokens >= 1024 * 1024 => format!("{}M", tokens / (1024 * 1024)),
        _ if tokens.is_multiple_of(1024) => format!("{}K", tokens / 1024),
        _ => format!("{:.0}K", tokens as f64 / 1000.0),
    }
}

pub fn human_duration(seconds: Option<f64>) -> String {
    let Some(seconds) = seconds.filter(|s| s.is_finite() && *s >= 0.0) else { return "—".into() };
    let seconds = seconds as u64;
    if seconds < 60 {
        return format!("{seconds}s");
    }
    let (minutes, sec) = (seconds / 60, seconds % 60);
    if minutes < 60 {
        return format!("{minutes}m {sec:02}s");
    }
    let (hours, minutes) = (minutes / 60, minutes % 60);
    if hours < 24 {
        return format!("{hours}h {minutes:02}m");
    }
    format!("{}d {}h", hours / 24, hours % 24)
}

/// Compact age such as '3h', '5d', '2mo', '1y'.
pub fn relative_time(when: Option<DateTime<Utc>>) -> String {
    let Some(when) = when else { return "—".into() };
    let seconds = (Utc::now() - when).num_seconds().max(0);
    match seconds {
        0..=59 => "now".into(),
        60..=3599 => format!("{}m", seconds / 60),
        3600..=86_399 => format!("{}h", seconds / 3600),
        _ => {
            let days = seconds / 86_400;
            if days < 31 {
                format!("{days}d")
            } else if days < 365 {
                format!("{}mo", days / 30)
            } else {
                format!("{}y", days / 365)
            }
        }
    }
}

/// An ISO 8601 timestamp, as the sites and runtimes give them.
pub fn parse_datetime(text: &str) -> Option<DateTime<Utc>> {
    let text = text.trim();
    if text.is_empty() {
        return None;
    }
    DateTime::parse_from_rfc3339(text).ok().map(|d| d.with_timezone(&Utc)).or_else(|| {
        // A bare date and time with no zone is taken as UTC.
        chrono::NaiveDateTime::parse_from_str(text, "%Y-%m-%dT%H:%M:%S%.f").ok().map(|d| d.and_utc())
    })
}

/// Shorten to `width` characters, ending in '…' when something was cut.
pub fn ellipsize(text: &str, width: usize) -> String {
    if text.chars().count() <= width {
        return text.to_string();
    }
    if width == 0 {
        return String::new();
    }
    let mut out: String = text.chars().take(width - 1).collect();
    out.push('…');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_and_sizes() {
        assert_eq!(parse_count("88.6M"), 88_600_000);
        assert_eq!(parse_count("1,390"), 1390);
        assert_eq!(parse_count("n/a"), 0);
        assert_eq!(parse_size("2.0GB"), 2_000_000_000);
        assert_eq!(parse_size("about 6.6 GB on disk"), 6_600_000_000);
        assert_eq!(parse_size("3b"), 0);
        assert_eq!(parse_size("model-2.0GB"), 0);
        assert_eq!(human_bytes(7_600_000_000), "7.6 GB");
        assert_eq!(human_bytes(84_106_624), "84.1 MB");
        assert_eq!(human_bytes(0), "—");
        assert_eq!(human_memory(68_719_476_736), "64 GB");
        assert_eq!(human_count(2_900_000), "2.9M");
        assert_eq!(human_context(262_144), "256K");
        assert_eq!(human_context(2048), "2K");
    }

    #[test]
    fn times() {
        assert_eq!(human_duration(Some(109.0)), "1m 49s");
        assert_eq!(human_duration(None), "—");
        assert!(parse_datetime("2026-12-09T11:01:34.644246594-06:00").is_some());
        assert!(parse_datetime("2026-12-09T11:01:34").is_some());
        assert!(parse_datetime("").is_none());
        assert_eq!(ellipsize("abcdef", 4), "abc…");
    }
}
