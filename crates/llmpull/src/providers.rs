//! The runtimes llmpull manages on this Mac.

use std::sync::Arc;

use llmpull_core::{Context, Provider};
use llmpull_hfcache::HfCache;
use llmpull_lmstudio::LmStudio;
use llmpull_ollama::Ollama;

/// Every runtime's adapter, in the order they are shown.
pub fn all(ctx: &Context) -> Vec<Arc<dyn Provider>> {
    vec![Arc::new(LmStudio::new(ctx.clone())), Arc::new(Ollama::new(ctx.clone())), Arc::new(HfCache::new(ctx.clone()))]
}
