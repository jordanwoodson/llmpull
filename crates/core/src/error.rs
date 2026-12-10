use thiserror::Error;

/// What can go wrong, in the terms the UI needs to tell the cases apart.
#[derive(Debug, Error)]
pub enum Error {
    /// The runtime (or a site) cannot be reached: not running, wrong port, offline.
    #[error("{0}")]
    Unavailable(String),
    /// The runtime cannot do this at all. The text says why, for the UI to show.
    #[error("{0}")]
    Unsupported(String),
    /// The caller cancelled the operation.
    #[error("cancelled")]
    Cancelled,
    #[error("{0}")]
    NotFound(String),
    /// The runtime or a site answered, with an error.
    #[error("{0}")]
    Remote(String),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error("{0}")]
    Other(String),
}

pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    pub fn other(text: impl Into<String>) -> Self {
        Error::Other(text.into())
    }

    pub fn is_cancelled(&self) -> bool {
        matches!(self, Error::Cancelled)
    }
}

impl From<reqwest::Error> for Error {
    fn from(error: reqwest::Error) -> Self {
        // The URL is noise in a status line; the host is what matters.
        let host = error.url().and_then(|u| u.host_str().map(str::to_string)).unwrap_or_default();
        let plain = error.without_url();
        if plain.is_connect() || plain.is_timeout() {
            let what = if plain.is_timeout() { "timed out" } else { "can't be reached" };
            Error::Unavailable(if host.is_empty() { format!("the server {what}") } else { format!("{host} {what}") })
        } else if host.is_empty() {
            Error::Remote(plain.to_string())
        } else {
            Error::Remote(format!("{host}: {plain}"))
        }
    }
}

impl From<serde_json::Error> for Error {
    fn from(error: serde_json::Error) -> Self {
        Error::Other(format!("unexpected data: {error}"))
    }
}
