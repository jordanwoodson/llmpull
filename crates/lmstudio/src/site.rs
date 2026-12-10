//! lmstudio.ai as a data source: the curated model catalog.
//!
//! The site has an unlisted JSON listing of every public artifact, but it has
//! neither families, sizes, capabilities nor the Hugging Face repositories
//! behind an entry, and it mixes hundreds of user uploads in with the curated
//! models. So this reads the same public pages a browser would. Parsing leans
//! on the things least likely to change (link targets, visible text, `title`
//! and `data-` attributes) rather than CSS class names.
//!
//! The catalog has three levels. The front page lists model *families*
//! ('gemma-4'). A family page lists its *entries* ('google/gemma-4-12b') and
//! says which formats the family comes in. An entry page names the Hugging
//! Face repositories that hold the actual files.

use std::sync::LazyLock;

use regex::Regex;
use serde::{Deserialize, Serialize};

use llmpull_core::fmt::{parse_count, parse_datetime, parse_size};
use llmpull_core::{Context, Error, Format, ModelCard, Result, Source};

pub(crate) const BASE: &str = "https://lmstudio.ai";

fn re(pattern: &str) -> Regex {
    Regex::new(pattern).expect("valid pattern")
}

static LIST_ITEM: LazyLock<Regex> = LazyLock::new(|| re(r"(?s)<li\b[^>]*>(.*?)</li>"));
static TAG: LazyLock<Regex> = LazyLock::new(|| re(r"<[^>]+>"));
// Icons, scripts and styles carry text that is not on the page.
static HIDDEN: LazyLock<Regex> = LazyLock::new(|| re(r"(?s)<svg\b.*?</svg>|<script\b.*?</script>|<style\b.*?</style>"));
static SPACES: LazyLock<Regex> = LazyLock::new(|| re(r"\s+"));
static FAMILY_HREF: LazyLock<Regex> = LazyLock::new(|| re(r#"href="/models/([\w.-]+)""#));
static ENTRY_LINK: LazyLock<Regex> = LazyLock::new(|| re(r#"(?s)<a\b[^>]*href="/models/([\w.-]+/[\w.-]+)"[^>]*>(.*?)</a>"#));
static HF_LINK: LazyLock<Regex> = LazyLock::new(|| re(r#"(?s)<a\b[^>]*href="https://huggingface\.co/([\w.-]+/[\w.-]+)/?"[^>]*>"#));
static HEADING: LazyLock<Regex> = LazyLock::new(|| re(r"(?s)<h[1-4]\b[^>]*>(.*?)</h[1-4]>"));
static PARAGRAPH: LazyLock<Regex> = LazyLock::new(|| re(r"(?s)<p\b[^>]*>(.*?)</p>"));
static SIZES: LazyLock<Regex> = LazyLock::new(|| re(r#"(?s)aria-label="Parameter sizes"[^>]*>(.*?)</div>"#));
static CHIP: LazyLock<Regex> = LazyLock::new(|| re(r"<span\b[^>]*>([^<]{1,16})</span>"));
static SIZE_CHIP: LazyLock<Regex> = LazyLock::new(|| re(r"(?i)^e?\d+(?:\.\d+)?(?:x\d+(?:\.\d+)?)?[bmk]$"));
static TITLED_SPAN: LazyLock<Regex> = LazyLock::new(|| re(r#"<span\b[^>]*\btitle="([^"]+)""#));
static EXACT_DOWNLOADS: LazyLock<Regex> = LazyLock::new(|| re(r#"data-model-page-downloads="(\d+)"|title="([\d,]+) downloads""#));
static ROUGH_DOWNLOADS: LazyLock<Regex> = LazyLock::new(|| re(r"(?i)([\d.,]+[KMB]?)\s+downloads"));
static STARS: LazyLock<Regex> = LazyLock::new(|| re(r"(?i)([\d.,]+[KMB]?)\s+stars?\b"));
static ENTRY_STARS: LazyLock<Regex> = LazyLock::new(|| re(r#"data-model-page-stars="(\d+)""#));
static TIME: LazyLock<Regex> = LazyLock::new(|| re(r#"(?i)<time\b[^>]*dateTime="([^"]+)""#));
static FLAG: LazyLock<Regex> = LazyLock::new(|| re(r#"data-model-page-(has-cloud|has-downloads)="(true|false)""#));
// A family page ends its summary with 'They are available in gguf and mlx.'
// (or '... in gguf formats.').
static FORMATS: LazyLock<Regex> = LazyLock::new(|| re(r"(?i)\bavailable in ((?:gguf|mlx)(?:(?:,| and|, and) (?:gguf|mlx))*)(?: formats?)?\s*\."));
static FORMAT_LABEL: LazyLock<Regex> = LazyLock::new(|| re(r"\b(GGUF|MLX)\b"));
static ENTITY: LazyLock<Regex> = LazyLock::new(|| re(r"&(#x[0-9a-fA-F]+|#\d+|[a-zA-Z]+);"));

/// One catalog entry of a family, and where its files live.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Entry {
    /// 'google/gemma-4-12b'
    pub name: String,
    /// Bytes of the default download, as the site states it.
    #[serde(default)]
    pub size: u64,
    #[serde(default)]
    pub stars: u64,
    /// The Hugging Face repositories holding its files, each in one format.
    #[serde(default)]
    pub sources: Vec<(String, Format)>,
}

impl Entry {
    /// 'gemma-4-12b': the entry without its owner.
    pub fn short_name(&self) -> &str {
        self.name.rsplit('/').next().unwrap_or(&self.name)
    }
}

/// A family page: its entries and the formats it says the family comes in.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Family {
    pub entries: Vec<Entry>,
    pub formats: Vec<Format>,
}

/// The few character references these pages use; anything else is left as written.
fn unescape(text: &str) -> String {
    if !text.contains('&') {
        return text.to_string();
    }
    ENTITY
        .replace_all(text, |found: &regex::Captures<'_>| {
            let name = &found[1];
            let decoded = if let Some(hex) = name.strip_prefix("#x").or_else(|| name.strip_prefix("#X")) {
                u32::from_str_radix(hex, 16).ok().and_then(char::from_u32)
            } else if let Some(decimal) = name.strip_prefix('#') {
                decimal.parse().ok().and_then(char::from_u32)
            } else {
                match name {
                    "amp" => Some('&'),
                    "lt" => Some('<'),
                    "gt" => Some('>'),
                    "quot" => Some('"'),
                    "apos" => Some('\''),
                    "nbsp" => Some(' '),
                    _ => None,
                }
            };
            decoded.map(String::from).unwrap_or_else(|| found[0].to_string())
        })
        .into_owned()
}

/// Visible text of an HTML fragment, whitespace collapsed.
fn text_of(fragment: &str) -> String {
    let visible = HIDDEN.replace_all(fragment, " ");
    let bare = TAG.replace_all(&visible, " ");
    SPACES.replace_all(&unescape(&bare), " ").trim().to_string()
}

fn flag(item: &str, name: &str) -> Option<bool> {
    FLAG.captures_iter(item).find(|found| &found[1] == name).map(|found| &found[2] == "true")
}

fn capability(title: &str) -> Option<&'static str> {
    match title.trim().to_ascii_lowercase().as_str() {
        "tool use" => Some("tools"),
        "reasoning" => Some("thinking"),
        "vision" => Some("vision"),
        "embedding" => Some("embedding"),
        "audio" => Some("audio"),
        _ => None,
    }
}

fn parse_family_item(item: &str) -> Option<ModelCard> {
    let id = FAMILY_HREF.captures(item)?[1].to_string();
    let mut card = ModelCard::new(Source::LmStudio, id);
    card.url = format!("{BASE}/models/{}", card.id);
    if let Some(heading) = HEADING.captures(item) {
        card.title = text_of(&heading[1]);
    }
    if let Some(chips) = SIZES.captures(item) {
        for chip in CHIP.captures_iter(&chips[1]) {
            let chip = unescape(&chip[1]).trim().to_ascii_lowercase();
            if SIZE_CHIP.is_match(&chip) && !card.sizes.contains(&chip) {
                card.sizes.push(chip);
            }
        }
    }
    for title in TITLED_SPAN.captures_iter(item) {
        if let Some(capability) = capability(&unescape(&title[1]))
            && !card.capabilities.iter().any(|c| c == capability)
        {
            card.capabilities.push(capability.to_string());
        }
    }
    if let Some(paragraph) = PARAGRAPH.captures(item) {
        card.description = text_of(&paragraph[1]);
    }

    let text = text_of(item);
    // The exact figure when the page carries it, not the rounded '9.4M'.
    card.downloads = match EXACT_DOWNLOADS.captures(item) {
        Some(exact) => parse_count(exact.get(1).or_else(|| exact.get(2)).map(|m| m.as_str()).unwrap_or("")),
        None => ROUGH_DOWNLOADS.captures(&text).map(|rough| parse_count(&rough[1])).unwrap_or(0),
    };
    card.likes = STARS.captures(&text).map(|stars| parse_count(&stars[1])).unwrap_or(0);
    card.updated = TIME.captures(item).and_then(|time| parse_datetime(&time[1]));

    // A family can be offered on LM Studio's cloud, for download, or both.
    let cloud = flag(item, "has-cloud").unwrap_or(false);
    let downloadable = flag(item, "has-downloads").unwrap_or(true);
    if cloud {
        card.capabilities.push("cloud".into());
    }
    card.cloud_only = cloud && !downloadable;
    Some(card)
}

/// The model families on lmstudio.ai/models.
pub(crate) fn parse_catalog(page: &str) -> Vec<ModelCard> {
    let mut cards: Vec<ModelCard> = Vec::new();
    for item in LIST_ITEM.captures_iter(page) {
        if let Some(card) = parse_family_item(&item[1])
            && !cards.iter().any(|known| known.id == card.id)
        {
            cards.push(card);
        }
    }
    cards
}

/// The entries of a family, from its page, without their sources. Empty for a cloud-only family.
pub(crate) fn parse_family(page: &str) -> Vec<Entry> {
    let page = HIDDEN.replace_all(page, " ");
    // An entry's row starts at the link whose text is the entry's own name.
    let marks: Vec<(usize, usize, &str)> = ENTRY_LINK
        .captures_iter(&page)
        .filter_map(|found| {
            let (whole, name, label) = (found.get(0)?, found.get(1)?.as_str(), found.get(2)?.as_str());
            (text_of(label) == name).then_some((whole.start(), whole.end(), name))
        })
        .collect();
    let mut entries: Vec<Entry> = Vec::new();
    for (index, (_, end, name)) in marks.iter().enumerate() {
        if entries.iter().any(|entry| entry.name == *name) {
            continue;
        }
        // A row runs until the next entry link.
        let stop = marks.get(index + 1).map(|next| next.0).unwrap_or_else(|| floor_char_boundary(&page, (end + 4000).min(page.len())));
        let row = &page[*end..stop.max(*end)];
        entries.push(Entry {
            name: name.to_string(),
            size: parse_size(&text_of(row)),
            stars: ENTRY_STARS.captures(row).and_then(|stars| stars[1].parse().ok()).unwrap_or(0),
            sources: Vec::new(),
        });
    }
    entries
}

fn floor_char_boundary(text: &str, mut index: usize) -> usize {
    while index > 0 && !text.is_char_boundary(index) {
        index -= 1;
    }
    index
}

/// The formats a family's page says it comes in. Empty when the page doesn't say.
pub(crate) fn parse_formats(page: &str) -> Vec<Format> {
    let text = text_of(page);
    let Some(found) = FORMATS.captures(&text) else { return Vec::new() };
    let named = found[1].to_ascii_lowercase();
    // MLX first: on a Mac it is the format to prefer when a family has both.
    [Format::Mlx, Format::Gguf].into_iter().filter(|format| named.contains(&format.label().to_ascii_lowercase())).collect()
}

/// (repository, format) pairs an entry page lists under 'Sources'.
pub(crate) fn parse_sources(page: &str) -> Vec<(String, Format)> {
    let page = HIDDEN.replace_all(page, " ");
    let mut sources: Vec<(String, Format)> = Vec::new();
    for link in HF_LINK.captures_iter(&page) {
        let (Some(whole), repo) = (link.get(0), &link[1]) else { continue };
        if sources.iter().any(|(known, _)| known.eq_ignore_ascii_case(repo)) {
            continue;
        }
        // The format is spelled out right after the link: 'GGUF' or 'MLX'.
        let after = &page[whole.end()..floor_char_boundary(&page, (whole.end() + 600).min(page.len()))];
        let lower = repo.to_ascii_lowercase();
        let format = match FORMAT_LABEL.captures(&text_of(after)) {
            Some(label) => Format::parse(&label[1]),
            None if lower.contains("mlx") => Format::Mlx,
            None if lower.contains("gguf") => Format::Gguf,
            None => continue,
        };
        sources.push((repo.to_string(), format));
    }
    sources
}

/// Fetches the public lmstudio.ai model pages.
#[derive(Clone)]
pub(crate) struct Site {
    /// Held whole for its HTTP client, which sends only a generic user agent.
    ctx: Context,
    /// Be a polite guest: a family's entry pages are fetched a few at a time.
    gate: std::sync::Arc<tokio::sync::Semaphore>,
}

impl Site {
    pub fn new(ctx: Context) -> Site {
        Site { ctx, gate: std::sync::Arc::new(tokio::sync::Semaphore::new(4)) }
    }

    async fn page(&self, path: &str, what: &str) -> Result<String> {
        let url = if path.is_empty() { format!("{BASE}/models") } else { format!("{BASE}/models/{path}") };
        let _turn = self.gate.acquire().await.map_err(|_| Error::other("the page queue was closed"))?;
        let response = self.ctx.http.get(url).send().await?;
        match response.status().as_u16() {
            200 => Ok(response.text().await?),
            404 => Err(Error::NotFound(format!("{what} was not found on lmstudio.ai"))),
            429 => Err(Error::Remote("lmstudio.ai is rate-limiting requests; try again in a few minutes".into())),
            code => Err(Error::Remote(format!("lmstudio.ai answered {code}"))),
        }
    }

    pub async fn catalog(&self) -> Result<Vec<ModelCard>> {
        let cards = parse_catalog(&self.page("", "The catalog").await?);
        if cards.is_empty() {
            return Err(Error::Remote("lmstudio.ai/models listed no models; the page layout may have changed".into()));
        }
        Ok(cards)
    }

    /// The Hugging Face repositories behind one entry ('google/gemma-4-12b').
    pub async fn sources(&self, entry: &str) -> Result<Vec<(String, Format)>> {
        Ok(parse_sources(&self.page(entry, entry).await?))
    }

    /// A family's page alone: its entries (without sources) and formats. One request.
    pub async fn family_page(&self, name: &str) -> Result<Family> {
        let page = self.page(name, &format!("The model family '{name}'")).await?;
        Ok(Family { entries: parse_family(&page), formats: parse_formats(&page) })
    }

    /// A family with each entry's repositories filled in: one request per entry on top of the page.
    pub async fn family(&self, name: &str) -> Result<Family> {
        let mut family = self.family_page(name).await?;
        let found = futures_util::future::join_all(family.entries.iter().map(|entry| self.sources(&entry.name))).await;
        let mut first_failure = None;
        for (entry, sources) in family.entries.iter_mut().zip(found) {
            match sources {
                Ok(sources) => entry.sources = sources,
                // One missing page shouldn't hide the rest of the family.
                Err(error) => first_failure = first_failure.or(Some(error)),
            }
        }
        match first_failure {
            Some(error) if family.entries.iter().all(|entry| entry.sources.is_empty()) => Err(error),
            _ => Ok(family),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(name: &str) -> String {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name);
        std::fs::read_to_string(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
    }

    #[test]
    fn text_and_entities() {
        assert_eq!(unescape("Qwen&#x27;s &amp; Google&#39;s &lt;b&gt; &unknown;"), "Qwen's & Google's <b> &unknown;");
        assert_eq!(text_of("<p>Small  and<!-- --> fast.<svg><title>icon</title></svg> <b>Yes</b></p>"), "Small and fast. Yes");
    }

    #[test]
    fn catalog_page() {
        let cards = parse_catalog(&fixture("catalog.html"));
        assert_eq!(cards.len(), 61);
        assert!(cards.iter().all(|card| card.source == Source::LmStudio && !card.title.is_empty() && !card.description.is_empty()));
        let ids: std::collections::HashSet<&str> = cards.iter().map(|card| card.id.as_str()).collect();
        assert_eq!(ids.len(), 61);

        let gemma = cards.iter().find(|card| card.id == "gemma-4").expect("gemma-4 is listed");
        assert_eq!(gemma.title, "Gemma 4");
        assert_eq!(gemma.sizes, vec!["5.1b", "7.9b", "12b", "26b", "31b"]);
        assert_eq!(gemma.capabilities, vec!["tools", "thinking", "vision"]);
        assert!(gemma.downloads > 9_000_000 && gemma.downloads % 1000 != 0, "the exact figure, not the rounded one: {}", gemma.downloads);
        assert!(gemma.likes >= 1000);
        assert_eq!(gemma.updated, parse_datetime("2026-06-03T17:12:56.207Z"));
        assert!(gemma.description.starts_with("Gemma 4 is Google's most capable family"));
        assert!(!gemma.cloud_only);
        assert_eq!(gemma.url, "https://lmstudio.ai/models/gemma-4");
        assert_eq!(gemma.family(), "gemma4");

        let first = &cards[0];
        assert_eq!((first.id.as_str(), first.title.as_str()), ("qwen4", "Qwen4"));
        assert!(first.description.starts_with("Qwen's hybrid"), "entities are decoded: {}", first.description);
    }

    #[test]
    fn catalog_cloud_models() {
        let cards = parse_catalog(&fixture("catalog.html"));
        let kimi = cards.iter().find(|card| card.id == "kimi-k3.1-pro").expect("listed");
        assert!(kimi.cloud_only && kimi.capabilities.iter().any(|c| c == "cloud") && kimi.sizes.is_empty());
        // Runs in the cloud, and can be downloaded too.
        let both = cards.iter().find(|card| card.id == "deepseek-v4-flash").expect("listed");
        assert!(!both.cloud_only && both.capabilities.iter().any(|c| c == "cloud"));
        assert!(cards.iter().filter(|card| card.cloud_only).count() >= 5);
    }

    #[test]
    fn family_page() {
        let page = fixture("family_gemma-4.html");
        let entries = parse_family(&page);
        let names: Vec<&str> = entries.iter().map(|entry| entry.name.as_str()).collect();
        assert_eq!(&names[..3], ["google/gemma-4-e2b", "google/gemma-4-e4b", "google/gemma-4-12b"]);
        assert_eq!(entries.len(), 10);
        assert_eq!((entries[2].size, entries[2].stars), (7_400_000_000, 90));
        assert_eq!(entries[2].short_name(), "gemma-4-12b");
        assert_eq!(parse_formats(&page), vec![Format::Mlx, Format::Gguf]);
        // Cloud only: nothing to download, and no formats named.
        let cloud = fixture("family_kimi-k3.1-pro.html");
        assert!(parse_family(&cloud).is_empty() && parse_formats(&cloud).is_empty());
    }

    #[test]
    fn family_formats() {
        assert_eq!(parse_formats("<p>Small and fast.<!-- --> They are available in gguf.</p>"), vec![Format::Gguf]);
        assert_eq!(parse_formats("<p>It is available in 4 sizes. They are available in mlx.</p>"), vec![Format::Mlx]);
        assert_eq!(parse_formats("<p>They are available in gguf and mlx formats.</p>"), vec![Format::Mlx, Format::Gguf]);
        assert!(parse_formats("<p>Nothing about formats.</p>").is_empty());
    }

    #[test]
    fn entry_sources() {
        let gemma = parse_sources(&fixture("entry_gemma-4-12b.html"));
        assert_eq!(
            gemma,
            vec![
                ("lmstudio-community/gemma-4-12B-it-GGUF".to_string(), Format::Gguf),
                ("lmstudio-community/gemma-4-12B-it-MLX-4bit".to_string(), Format::Mlx),
                ("lmstudio-community/gemma-4-12B-it-MLX-5bit".to_string(), Format::Mlx),
                ("lmstudio-community/gemma-4-12B-it-MLX-6bit".to_string(), Format::Mlx),
                ("lmstudio-community/gemma-4-12B-it-MLX-8bit".to_string(), Format::Mlx),
            ]
        );
        assert!(parse_sources("<p>no links here</p>").is_empty());
        // Without a label, the repository's name decides; without either, it is left out.
        let unlabeled = r#"<a href="https://huggingface.co/org/Model-MLX-4bit">x</a> <a href="https://huggingface.co/org/Model">y</a>"#;
        assert_eq!(parse_sources(unlabeled), vec![("org/Model-MLX-4bit".to_string(), Format::Mlx)]);
    }
}
