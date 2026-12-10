//! What llmpull remembers between sessions: unfinished downloads and a few choices.

use std::path::PathBuf;

use llmpull_core::store;
use serde::{Deserialize, Serialize};

use crate::queue::SavedJob;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct State {
    /// Downloads at once; 0 means not chosen yet.
    #[serde(default)]
    pub concurrency: usize,
    #[serde(default)]
    pub queue: Vec<SavedJob>,
    #[serde(default)]
    pub library_sort: String,
    #[serde(default)]
    pub discover_sort: String,
    /// The runtime whose tab was last open, by its id.
    #[serde(default)]
    pub tab: String,
}

fn path() -> PathBuf {
    store::state_dir().join("state.json")
}

pub fn load() -> State {
    store::load_json(&path()).unwrap_or_default()
}

/// Failing to save is not worth interrupting anything for.
pub fn save(state: &State) {
    let _ = store::save_json(&path(), state);
}
