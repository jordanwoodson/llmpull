//! Models as a catalog shows them: one row per model, whichever sources list
//! it, and the choice of which of a runtime's builds to get on this Mac.

use std::collections::HashMap;

use chrono::{DateTime, Utc};
use llmpull_core::*;

/// One row of a catalog: a model, with the card of every source that lists it.
#[derive(Clone, Debug)]
pub struct Family {
    pub key: String,
    pub title: String,
    pub cards: Vec<ModelCard>,
    pub sizes: Vec<String>,
    pub capabilities: Vec<String>,
    pub formats: Vec<Format>,
    pub downloads: u64,
    pub updated: Option<DateTime<Utc>>,
    pub description: String,
    pub cloud_only: bool,
    pub gated: bool,
}

impl Family {
    pub fn of(card: ModelCard, key: String) -> Family {
        let mut family = Family {
            key,
            title: card.label().to_string(),
            cards: Vec::new(),
            sizes: Vec::new(),
            capabilities: Vec::new(),
            formats: Vec::new(),
            downloads: 0,
            updated: None,
            description: String::new(),
            cloud_only: true,
            gated: false,
        };
        family.absorb(card);
        family
    }

    pub fn absorb(&mut self, card: ModelCard) {
        for size in &card.sizes {
            if !self.sizes.contains(size) {
                self.sizes.push(size.clone());
            }
        }
        self.sizes.sort_by(|a, b| quant::param_count(a).total_cmp(&quant::param_count(b)));
        for capability in &card.capabilities {
            if !self.capabilities.contains(capability) {
                self.capabilities.push(capability.clone());
            }
        }
        for format in &card.formats {
            if !self.formats.contains(format) {
                self.formats.push(*format);
            }
        }
        self.formats.sort();
        self.downloads += card.downloads;
        self.updated = self.updated.max(card.updated);
        // LM Studio's catalog has the proper names and the fuller descriptions.
        if card.source == Source::LmStudio || self.description.is_empty() {
            if !card.description.is_empty() {
                self.description = card.description.clone();
            }
            if !card.title.is_empty() {
                self.title = card.title.clone();
            }
        }
        self.cloud_only &= card.cloud_only;
        self.gated |= card.gated;
        self.cards.push(card);
    }

    pub fn url(&self) -> Option<&str> {
        self.cards.iter().map(|c| c.url.as_str()).find(|u| !u.is_empty())
    }
}


/// One family per model, from cards of any number of sources, in the order first seen.
pub fn merge<'a>(cards: impl Iterator<Item = &'a ModelCard>) -> Vec<Family> {
    let mut families: Vec<Family> = Vec::new();
    let mut index: HashMap<String, usize> = HashMap::new();
    for card in cards {
        let key = card.family();
        match index.get(&key) {
            Some(position) => families[*position].absorb(card.clone()),
            None => {
                index.insert(key.clone(), families.len());
                families.push(Family::of(card.clone(), key));
            }
        }
    }
    families
}

/// Which runtimes can offer builds for a card from this source.
pub fn offers(source: Source, runtime: Runtime) -> bool {
    match source {
        Source::LmStudio => runtime == Runtime::LmStudio,
        Source::Ollama | Source::OllamaCommunity => runtime == Runtime::Ollama,
        Source::HuggingFace => true,
    }
}

/// The build to get on this Mac from one runtime's offer: the largest model
/// that fits in the Metal budget, as MLX when there is one, at the best
/// quantization up to 8-bit. `None` when nothing can be downloaded.
pub fn pick_best(builds: &[&Build]) -> Option<String> {
    let usable: Vec<&&Build> = builds.iter().filter(|b| b.downloadable && b.fit.verdict.runs()).collect();
    let best_fit = usable.iter().map(|b| b.fit.verdict.rank()).min()?;
    let fitting: Vec<&&Build> = usable.into_iter().filter(|b| b.fit.verdict.rank() == best_fit).collect();
    let largest = fitting.iter().map(|b| quant::param_count(&b.params)).fold(0.0, f64::max);
    let score = |build: &Build| {
        let bits = build.quant.bits;
        // Up to 8-bit, more is better; past that the extra size buys nothing you can hear.
        let quality = if bits <= 0.0 { 0.0 } else if bits <= 8.6 { bits } else { 4.0 - bits / 100.0 };
        (build.format == Format::Mlx, (quality * 100.0) as i64, build.recommended)
    };
    fitting.into_iter().filter(|b| quant::param_count(&b.params) >= largest).max_by_key(|b| score(b)).map(|b| b.key())
}

