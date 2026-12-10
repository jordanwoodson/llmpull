//! ollama.com as a source of models and tags.
//!
//! The site has no catalog API, so this reads the pages a browser would.
//! Parsing leans on what is least likely to change (link targets, visible
//! text, title attributes) rather than on CSS class names.

use std::sync::LazyLock;

use chrono::{DateTime, Duration, NaiveDate, NaiveDateTime, Utc};
use llmpull_core::{ModelCard, Source, fmt, quant};
use regex::Regex;
use serde::{Deserialize, Serialize};

pub const SITE: &str = "https://ollama.com";

fn re(pattern: &str) -> Regex {
    Regex::new(pattern).expect("valid pattern")
}

static ITEM: LazyLock<Regex> = LazyLock::new(|| re(r"(?s)<li\b[^>]*>(.*?)</li>"));
static MARKUP: LazyLock<Regex> = LazyLock::new(|| re(r"(?s)<svg\b.*?</svg>|<[^>]+>"));
static SPACES: LazyLock<Regex> = LazyLock::new(|| re(r"\s+"));
static CHIP: LazyLock<Regex> = LazyLock::new(|| re(r"<span\b[^>]*inline-flex[^>]*rounded[^>]*>\s*([^<]{1,24}?)\s*</span>"));
static PARAGRAPH: LazyLock<Regex> = LazyLock::new(|| re(r"(?s)<p\b[^>]*>(.*?)</p>"));
static SIZE_CHIP: LazyLock<Regex> = LazyLock::new(|| re(r"(?i)^e?\d+(?:\.\d+)?(?:x\d+(?:\.\d+)?)?[bmk]$"));
static MODEL_LINK: LazyLock<Regex> = LazyLock::new(|| re(r#"<a\b[^>]*href="/([\w.-]+)/([\w.-]+)""#));
static EXACT_PULLS: LazyLock<Regex> = LazyLock::new(|| re(r#"title="([\d,]+) downloads""#));
static ROUND_PULLS: LazyLock<Regex> = LazyLock::new(|| re(r"([\d.,]+[KMB]?)\s+Pulls"));
static STAMP: LazyLock<Regex> = LazyLock::new(|| re(r#"title="(?:Updated )?([A-Z][a-z]+ \d{1,2}, \d{4}[^"]*)""#));

static TAG_LINK: LazyLock<Regex> = LazyLock::new(|| re(r#"href="/([\w.-]+/[\w.-]+):([^"]+)""#));
static DIGEST_SPAN: LazyLock<Regex> = LazyLock::new(|| re(r"font-mono[^>]*>\s*([0-9a-f]{12})\s*<"));
static DIGEST_TEXT: LazyLock<Regex> = LazyLock::new(|| re(r"\b([0-9a-f]{12})\b"));
static MLX_BADGE: LazyLock<Regex> = LazyLock::new(|| re(r">\s*MLX\s*</span>"));
static SIZE_RANGE: LazyLock<Regex> = LazyLock::new(|| re(r"(\d+(?:\.\d+)?\s*[KMGT]B)\s*-\s*(\d+(?:\.\d+)?\s*[KMGT]B)"));
static CONTEXT: LazyLock<Regex> = LazyLock::new(|| re(r"(?i)(\d+(?:\.\d+)?)([KM]?)\s+context window"));
static AGE: LazyLock<Regex> =
    LazyLock::new(|| re(r"(?i)\b(?:(\d+|an?)\s+(second|minute|hour|day|week|month|year)s?\s+ago|(yesterday)|(just now))\b"));

/// First parts of a path on the site that are pages, not users.
const RESERVED: [&str; 7] = ["search", "library", "download", "blog", "signin", "pricing", "public"];

fn unescape(text: &str) -> String {
    static ENTITY: LazyLock<Regex> = LazyLock::new(|| re(r"&(#\d+|#x[0-9a-fA-F]+|[a-zA-Z]+);"));
    ENTITY
        .replace_all(text, |found: &regex::Captures| {
            let name = &found[1];
            let character = match name {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" => Some('\''),
                "nbsp" => Some(' '),
                _ => name
                    .strip_prefix("#x")
                    .and_then(|hex| u32::from_str_radix(hex, 16).ok())
                    .or_else(|| name.strip_prefix('#').and_then(|decimal| decimal.parse().ok()))
                    .and_then(char::from_u32),
            };
            character.map(String::from).unwrap_or_else(|| found[0].to_string())
        })
        .into_owned()
}

/// The visible text of a piece of HTML, with runs of whitespace made one space.
fn text_of(fragment: &str) -> String {
    let bare = MARKUP.replace_all(fragment, " ");
    SPACES.replace_all(&unescape(&bare), " ").trim().to_string()
}

/// An item's badges, split into (capabilities, parameter sizes).
fn chips(item: &str) -> (Vec<String>, Vec<String>) {
    let (mut capabilities, mut sizes) = (Vec::new(), Vec::new());
    for found in CHIP.captures_iter(item) {
        let chip = unescape(&found[1]).trim().to_lowercase();
        if chip.is_empty() || chip.contains(' ') {
            continue;
        }
        let list = if SIZE_CHIP.is_match(&chip) { &mut sizes } else { &mut capabilities };
        if !list.contains(&chip) {
            list.push(chip);
        }
    }
    (capabilities, sizes)
}

/// 'Sep 25, 2024 9:09 PM UTC' (library page) or 'September 28, 2026' (search page).
fn parse_stamp(text: &str) -> Option<DateTime<Utc>> {
    let text = text.trim();
    if let Ok(when) = NaiveDateTime::parse_from_str(text.trim_end_matches("UTC").trim(), "%b %d, %Y %I:%M %p") {
        return Some(when.and_utc());
    }
    let date = NaiveDate::parse_from_str(text, "%B %d, %Y").ok()?;
    Some(date.and_hms_opt(0, 0, 0)?.and_utc())
}

fn parse_item(item: &str) -> Option<ModelCard> {
    let link = MODEL_LINK.captures(item)?;
    let (owner, name) = (&link[1], &link[2]);
    let mut card = if owner == "library" {
        let mut card = ModelCard::new(Source::Ollama, name);
        card.url = format!("{SITE}/library/{name}");
        card
    } else if RESERVED.contains(&owner) {
        return None;
    } else {
        let mut card = ModelCard::new(Source::OllamaCommunity, format!("{owner}/{name}"));
        card.url = format!("{SITE}/{owner}/{name}");
        card
    };

    (card.capabilities, card.sizes) = chips(item);
    let text = text_of(item);
    card.downloads = match EXACT_PULLS.captures(item) {
        Some(exact) => fmt::parse_count(&exact[1]),
        None => ROUND_PULLS.captures(&text).map(|round| fmt::parse_count(&round[1])).unwrap_or(0),
    };
    card.updated = STAMP.captures(item).and_then(|stamp| parse_stamp(&unescape(&stamp[1])));
    // The line of counts on the library page is a paragraph too; the description is the other one.
    card.description = PARAGRAPH
        .captures_iter(item)
        .map(|body| text_of(&body[1]))
        .find(|text| !text.is_empty() && !text.contains("Pulls") && !text.contains("Updated"))
        .unwrap_or_default();
    // A model that exists only as a hosted service has the badge and no sizes.
    card.cloud_only = card.capabilities.iter().any(|c| c == "cloud") && card.sizes.is_empty();
    Some(card)
}

/// The models on the library page or on a page of search results.
pub fn parse_models(page: &str) -> Vec<ModelCard> {
    let mut cards: Vec<ModelCard> = Vec::new();
    for item in ITEM.captures_iter(page) {
        if let Some(card) = parse_item(&item[1])
            && !cards.iter().any(|known| known.key() == card.key())
        {
            cards.push(card);
        }
    }
    cards
}

/// One row of a model's tags page.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TagRow {
    /// '12b-it-q4_K_M'
    pub name: String,
    /// The first twelve characters of what the tag resolves to: an image
    /// manifest, or for a tag with several builds, their manifest list.
    pub digest: String,
    /// Download size. The two differ when the tag holds builds for several
    /// runners: the page then shows the range, not which build is which.
    pub size_min: u64,
    pub size_max: u64,
    /// Maximum context, in tokens.
    pub context: Option<u64>,
    /// The page gives an age ('2 months ago'), so this is that long before now.
    pub updated: Option<DateTime<Utc>>,
    /// The page marks the tag 'MLX': a tensor build and nothing else.
    pub mlx: bool,
    /// Runs on Ollama's servers; the page shows a usage tier instead of a size.
    pub cloud: bool,
}

impl TagRow {
    /// More than one build behind the tag.
    pub fn is_dual(&self) -> bool {
        self.size_min != self.size_max
    }

    fn detail(&self) -> (bool, bool, bool) {
        (!self.digest.is_empty(), self.size_max > 0, self.context.is_some())
    }
}

fn parse_age(text: &str, now: DateTime<Utc>) -> Option<DateTime<Utc>> {
    let found = AGE.captures(text)?;
    if found.get(3).is_some() {
        return Some(now - Duration::days(1));
    }
    if found.get(4).is_some() {
        return Some(now);
    }
    let count: i64 = found[1].parse().unwrap_or(1);
    let unit = match found[2].to_ascii_lowercase().as_str() {
        "second" => Duration::seconds(1),
        "minute" => Duration::minutes(1),
        "hour" => Duration::hours(1),
        "day" => Duration::days(1),
        "week" => Duration::weeks(1),
        "month" => Duration::days(30),
        _ => Duration::days(365),
    };
    Some(now - unit * i32::try_from(count).unwrap_or(i32::MAX))
}

/// '256K' and '1M' as the site writes context windows: powers of two.
fn context_tokens(number: &str, unit: &str) -> Option<u64> {
    let value: f64 = number.parse().ok()?;
    let scale = match unit.to_ascii_uppercase().as_str() {
        "K" => 1024.0,
        "M" => 1024.0 * 1024.0,
        _ => 1.0,
    };
    Some((value * scale) as u64)
}

/// Every tag on a model's /tags page, in the page's order. `path` is the
/// model's path on the site: 'library/gemma4' or 'user/model'.
pub fn parse_tags(page: &str, path: &str, now: DateTime<Utc>) -> Vec<TagRow> {
    let marks: Vec<(usize, String)> = TAG_LINK
        .captures_iter(page)
        .filter(|found| found[1].eq_ignore_ascii_case(path))
        .filter_map(|found| Some((found.get(0)?.start(), unescape(&found[2]))))
        .collect();

    let mut rows: Vec<TagRow> = Vec::new();
    for (index, (start, name)) in marks.iter().enumerate() {
        // The page links each tag several times in a row; the first link starts its row.
        if index > 0 && marks[index - 1].1 == *name {
            continue;
        }
        // The row runs until the first link to a different tag.
        let end = marks[index + 1..].iter().find(|(_, later)| later != name).map(|(position, _)| *position).unwrap_or(page.len());
        let chunk = &page[*start..end];
        let text = text_of(chunk.split_once('>').map(|(_, rest)| rest).unwrap_or(chunk));

        let digest = DIGEST_SPAN.captures(chunk).or_else(|| DIGEST_TEXT.captures(&text)).map(|found| found[1].to_string()).unwrap_or_default();
        // Sizes come after the digest; before it is the name, which may look like one.
        let facts = text.find(&digest).filter(|_| !digest.is_empty()).map(|at| &text[at..]).unwrap_or(&text);
        let (size_min, size_max) = match SIZE_RANGE.captures(facts) {
            Some(range) => (fmt::parse_size(&range[1]), fmt::parse_size(&range[2])),
            None => {
                let size = fmt::parse_size(facts);
                (size, size)
            }
        };
        rows.push(TagRow {
            digest,
            size_min: size_min.min(size_max),
            size_max: size_min.max(size_max),
            context: CONTEXT.captures(facts).and_then(|found| context_tokens(&found[1], &found[2])),
            updated: parse_age(facts, now),
            mlx: MLX_BADGE.is_match(chunk),
            cloud: quant::parse_tag(name).cloud || (size_max == 0 && facts.contains("Usage")),
            name: name.clone(),
        });
    }
    one_row_per_name(rows)
}

/// A page may link a tag twice, say in a header and in the list. The entry
/// that says more is the real row.
fn one_row_per_name(rows: Vec<TagRow>) -> Vec<TagRow> {
    let mut kept: Vec<TagRow> = Vec::new();
    for row in rows {
        match kept.iter_mut().find(|known| known.name == row.name) {
            Some(known) if row.detail() > known.detail() => *known = row,
            Some(_) => {}
            None => kept.push(row),
        }
    }
    kept
}

#[cfg(test)]
mod tests {
    use super::*;

    fn now() -> DateTime<Utc> {
        fmt::parse_datetime("2026-12-09T12:00:00Z").expect("a date")
    }

    #[test]
    fn the_library_page() {
        let cards = parse_models(include_str!("../tests/fixtures/library.html"));
        assert!(cards.len() > 50, "found {}", cards.len());
        assert!(cards.iter().all(|card| card.source == Source::Ollama && !card.id.contains('/')));

        let llama = cards.iter().find(|card| card.id == "llama3.2").expect("llama3.2 is in the library");
        assert_eq!(llama.url, "https://ollama.com/library/llama3.2");
        assert!(llama.sizes.contains(&"1b".to_string()) && llama.sizes.contains(&"3b".to_string()));
        assert!(llama.capabilities.contains(&"tools".to_string()));
        assert!(llama.downloads > 1_000_000);
        assert!(llama.description.contains("Meta"), "{}", llama.description);
        assert!(llama.updated.is_some_and(|when| when < now()));
        assert!(!llama.cloud_only);
        assert_eq!(llama.family(), "llama3.2");

        // Hosted-only models carry the cloud badge and no sizes.
        assert!(cards.iter().any(|card| card.cloud_only));
        assert!(cards.iter().filter(|card| card.cloud_only).all(|card| card.sizes.is_empty()));
    }

    #[test]
    fn search_results_mix_library_and_community() {
        let page = include_str!("../tests/fixtures/search_page4.html");
        let cards = parse_models(page);
        let community: Vec<&ModelCard> = cards.iter().filter(|card| card.source == Source::OllamaCommunity).collect();
        assert!(cards.iter().any(|card| card.source == Source::Ollama));
        assert!(community.len() >= 10);
        let upload = community.iter().find(|card| card.id == "llamafamily/llama3-chinese-8b-instruct").expect("a community upload");
        assert_eq!(upload.url, "https://ollama.com/llamafamily/llama3-chinese-8b-instruct");
        assert!(upload.downloads > 0);
        assert!(upload.updated.is_some());
        // Links to the site's own pages are not models.
        assert!(cards.iter().all(|card| !card.id.starts_with("public/")));
    }

    #[test]
    fn stamps_and_entities() {
        assert_eq!(parse_stamp("Sep 25, 2024 9:09 PM UTC"), fmt::parse_datetime("2024-09-25T21:09:00Z"));
        assert_eq!(parse_stamp("September 28, 2026"), fmt::parse_datetime("2026-09-28T00:00:00Z"));
        assert_eq!(parse_stamp("soon"), None);
        assert_eq!(unescape("Tom &amp; Jerry&#39;s &lt;b&gt;&nbsp;&#x41;&bogus;"), "Tom & Jerry's <b> A&bogus;");
        assert_eq!(text_of("<p>a <svg><path d=\"1\"/></svg> b\n  c</p>"), "a b c");
    }

    #[test]
    fn a_tags_page_with_every_kind_of_tag() {
        let rows = parse_tags(include_str!("../tests/fixtures/tags_gemma4.html"), "library/gemma4", now());
        assert_eq!(rows.len(), 51);
        let row = |name: &str| rows.iter().find(|row| row.name == name).unwrap_or_else(|| panic!("no row for {name}"));

        // A bare size tag holds an MLX and a GGUF build: the page shows a range.
        let dual = row("12b");
        assert!(dual.is_dual() && !dual.mlx && !dual.cloud);
        assert_eq!((dual.size_min, dual.size_max), (7_700_000_000, 8_000_000_000));
        assert_eq!((dual.digest.as_str(), dual.context), ("312246b09fab", Some(262_144)));
        assert_eq!(dual.updated, Some(now() - Duration::days(60)));

        let mlx = row("12b-nvfp4");
        assert!(mlx.mlx && !mlx.is_dual());
        assert_eq!((mlx.size_max, mlx.digest.as_str()), (7_700_000_000, "ded7a2735003"));
        assert_eq!(row("12b-mlx").digest, mlx.digest);

        let gguf = row("12b-it-q4_K_M");
        assert!(!gguf.mlx && !gguf.is_dual() && !gguf.cloud);
        assert_eq!((gguf.size_max, gguf.digest.as_str()), (8_000_000_000, "6114515d63c1"));

        let cloud = row("cloud");
        assert!(cloud.cloud && cloud.size_max == 0 && !cloud.is_dual());
        assert!(row("31b-cloud").cloud);

        assert_eq!(row("latest").digest, row("e4b").digest);
        assert_eq!(row("e2b").context, Some(131_072));
        assert_eq!(rows.iter().filter(|row| row.is_dual()).count(), 7);
        assert_eq!(rows.iter().filter(|row| row.mlx).count(), 20);
    }

    #[test]
    fn a_community_tags_page() {
        let rows = parse_tags(include_str!("../tests/fixtures/tags_community.html"), "huihui_ai/deephermes3-abliterated", now());
        let names: Vec<&str> = rows.iter().map(|row| row.name.as_str()).collect();
        assert_eq!(names, vec!["latest", "8b", "8b-preview", "8b-preview-q4_K_M", "8b-preview-q8_0", "8b-preview-f16"]);
        assert!(rows[..4].iter().all(|row| row.digest == "5e0dd34c75ce" && row.size_max == 4_900_000_000));
        assert_eq!(rows[5].size_max, 16_000_000_000);
        assert_eq!(rows[0].updated, Some(now() - Duration::days(365)));
        assert!(rows.iter().all(|row| !row.mlx && !row.cloud && !row.is_dual()));
    }

    #[test]
    fn a_cloud_only_model() {
        let rows = parse_tags(include_str!("../tests/fixtures/tags_cloud.html"), "library/glm-5.3", now());
        assert_eq!(rows.len(), 1);
        assert!(rows[0].cloud);
        assert_eq!((rows[0].size_max, rows[0].context), (0, Some(1_048_576)));
        // Another model's page has nothing for this path.
        assert!(parse_tags(include_str!("../tests/fixtures/tags_cloud.html"), "library/gemma4", now()).is_empty());
    }

    #[test]
    fn a_tag_linked_twice_is_one_row() {
        let page = concat!(
            r#"<a href="/library/m:latest">latest</a> header "#,
            r#"<a href="/library/m:1b">1b</a> abcdef123456 1.0GB "#,
            r#"<a href="/library/m:latest">latest</a> 123456abcdef 2.0GB "#,
        );
        let rows = parse_tags(page, "library/m", now());
        assert_eq!(rows.len(), 2);
        let latest = rows.iter().find(|row| row.name == "latest").expect("latest");
        assert_eq!((latest.digest.as_str(), latest.size_max), ("123456abcdef", 2_000_000_000));
    }

    #[test]
    fn ages() {
        assert_eq!(parse_age("3 weeks ago", now()), Some(now() - Duration::weeks(3)));
        assert_eq!(parse_age("an hour ago", now()), Some(now() - Duration::hours(1)));
        assert_eq!(parse_age("yesterday", now()), Some(now() - Duration::days(1)));
        assert_eq!(parse_age("just now", now()), Some(now()));
        assert_eq!(parse_age("whenever", now()), None);
    }
}
