//! Shared pieces of llmpull: the data model every runtime is described in,
//! the `Provider` interface each runtime adapter implements, and the
//! Mac-specific helpers (memory budget, fit, quantization names).

pub mod error;
pub mod family;
pub mod fit;
pub mod fmt;
pub mod hardware;
pub mod hf;
pub mod provider;
pub mod quant;
pub mod store;
pub mod types;

pub use error::{Error, Result};
pub use provider::{Context, Provider};
pub use types::*;

/// Sent with every request to a web site. Deliberately generic.
pub const USER_AGENT: &str = concat!("llmpull/", env!("CARGO_PKG_VERSION"));
