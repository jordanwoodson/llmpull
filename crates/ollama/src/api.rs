//! The local Ollama server's HTTP API.

use std::collections::HashMap;
use std::time::Duration;

use chrono::{DateTime, Utc};
use futures_util::StreamExt;
use llmpull_core::{Error, Progress, Result, fmt};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

use crate::names::Reference;

const DEFAULT_PORT: u16 = 11434;
/// Listing and deleting answer at once; anything slower means the server is stuck.
const QUICK: Duration = Duration::from_secs(15);
/// Loading reads the whole model from disk, which for a large one takes minutes.
const LOAD: Duration = Duration::from_secs(900);
/// Progress lines arrive by the thousand per second; the UI needs a few.
const PROGRESS_INTERVAL: Duration = Duration::from_millis(100);
/// How long a pull may go without a word from Ollama before it counts as stalled.
const STALL: Duration = Duration::from_secs(120);
/// After "verifying sha256 digest" Ollama hashes every new blob without
/// sending anything; a large model on a slow disk can take many minutes.
const VERIFYING: Duration = Duration::from_secs(2 * 3600);

/// Where the server is, as a base URL and as the user would write it.
#[derive(Clone, Debug, PartialEq)]
pub struct Host {
    pub url: String,
    /// '127.0.0.1:11434'
    pub label: String,
    /// The server is on this Mac, so its models folder is one we can read.
    pub local: bool,
}

impl Host {
    /// From `$OLLAMA_HOST`. Without it, the default port on loopback.
    pub fn from_env() -> Host {
        Host::parse(std::env::var("OLLAMA_HOST").ok().as_deref().unwrap_or(""))
    }

    /// Read the way Ollama's own client reads it: 'host', 'host:port' and
    /// ':port' default to port 11434, while a URL with a scheme defaults to
    /// that scheme's port ('http://box' is port 80). A port that is not a
    /// number falls back to the default, as it does in Ollama, and so does
    /// an address that cannot be made sense of at all.
    pub fn parse(raw: &str) -> Host {
        let raw = raw.trim().trim_end_matches('/');
        let (scheme, rest) = match raw.split_once("://") {
            Some((scheme, rest)) => (Some(scheme.to_ascii_lowercase()), rest),
            None => (None, raw),
        };
        let default_port = match scheme.as_deref() {
            Some("http") => 80,
            Some("https") => 443,
            _ => DEFAULT_PORT,
        };
        let scheme = scheme.unwrap_or_else(|| "http".to_string());
        let authority = rest.split('/').next().unwrap_or("");
        // '[::1]:11434', '[::1]', 'host:port', ':port' and bare 'host'.
        let (name, port) = if let Some(bracketed) = authority.strip_prefix('[') {
            match bracketed.split_once(']') {
                Some((name, after)) => (name, after.strip_prefix(':')),
                // An unclosed bracket: nothing here can be trusted.
                None => return Host::parse(""),
            }
        } else {
            match authority.rsplit_once(':') {
                Some((name, port)) => (name, Some(port)),
                None => (authority, None),
            }
        };
        let port: u16 = port.and_then(|port| port.parse().ok()).unwrap_or(default_port);
        // A wildcard is an address to listen on; to reach the same server, use loopback.
        let name = if matches!(name, "" | "0.0.0.0" | "::") { "127.0.0.1" } else { name };
        let local = matches!(name, "127.0.0.1" | "localhost" | "::1");
        let shown = if name.contains(':') { format!("[{name}]") } else { name.to_string() };
        Host { url: format!("{scheme}://{shown}:{port}"), label: format!("{shown}:{port}"), local }
    }

    /// What to tell someone who has to get the server going.
    fn unreachable(&self) -> Error {
        let hint = if !self.local {
            "check $OLLAMA_HOST"
        } else if cfg!(target_os = "macos") {
            "open the Ollama app or run `ollama serve`"
        } else {
            "start it with `sudo systemctl start ollama` or run `ollama serve`"
        };
        Error::Unavailable(format!("Ollama isn't answering at {}: {hint}", self.label))
    }
}

/// One model of `/api/tags`.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct ListedModel {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub size: u64,
    /// 64 hex characters, with no `sha256:` in front.
    #[serde(default)]
    pub digest: String,
    #[serde(default)]
    pub modified_at: String,
    #[serde(default)]
    pub details: Details,
    #[serde(default)]
    pub capabilities: Vec<String>,
}

#[derive(Clone, Debug, Default, Deserialize)]
pub struct Details {
    /// 'gguf' or 'safetensors'; empty for a cloud stub.
    #[serde(default)]
    pub format: String,
    #[serde(default)]
    pub family: String,
    /// '268.10M', '11.9B'; empty for MLX builds.
    #[serde(default)]
    pub parameter_size: String,
    #[serde(default)]
    pub quantization_level: String,
    #[serde(default)]
    pub context_length: u64,
}

/// One model of `/api/ps`: loaded in memory now.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct RunningModel {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub digest: String,
    #[serde(default)]
    pub size: u64,
    #[serde(default)]
    pub context_length: u64,
    #[serde(default)]
    pub expires_at: String,
}

impl RunningModel {
    pub fn expires(&self) -> Option<DateTime<Utc>> {
        fmt::parse_datetime(&self.expires_at)
    }
}

/// `{"models": [...]}`, where the list may be missing or null when there are none.
#[derive(Deserialize)]
struct Models<T> {
    models: Option<Vec<T>>,
}

pub fn parse_tags(payload: &[u8]) -> Result<Vec<ListedModel>> {
    Ok(serde_json::from_slice::<Models<ListedModel>>(payload)?.models.unwrap_or_default())
}

pub fn parse_ps(payload: &[u8]) -> Result<Vec<RunningModel>> {
    Ok(serde_json::from_slice::<Models<RunningModel>>(payload)?.models.unwrap_or_default())
}

#[derive(Clone)]
pub struct Api {
    http: reqwest::Client,
    pub host: Host,
}

impl Api {
    /// `fallback` is the shared client, used if a dedicated one cannot be
    /// built. The dedicated one differs in two ways that matter for a server
    /// on this Mac: no proxy is consulted, and a quiet connection is not
    /// cut off, because a pull says nothing while Ollama verifies a large file.
    pub fn new(host: Host, fallback: &reqwest::Client) -> Api {
        let http = reqwest::Client::builder()
            .user_agent(llmpull_core::USER_AGENT)
            .connect_timeout(Duration::from_secs(3))
            .no_proxy()
            .build()
            .unwrap_or_else(|_| fallback.clone());
        Api { http, host }
    }

    fn url(&self, path: &str) -> String {
        format!("{}{path}", self.host.url)
    }

    /// Send, and turn every way of failing into an error fit to show.
    async fn send(&self, request: reqwest::RequestBuilder) -> Result<reqwest::Response> {
        let response = request.send().await.map_err(|error| {
            if error.is_connect() || error.is_timeout() { self.host.unreachable() } else { Error::from(error) }
        })?;
        let status = response.status();
        if status.is_success() {
            return Ok(response);
        }
        let body = response.bytes().await.unwrap_or_default();
        let message = error_text(&body).unwrap_or_else(|| format!("Ollama answered HTTP {}", status.as_u16()));
        Err(if status.as_u16() == 404 { Error::NotFound(message) } else { Error::Remote(message) })
    }

    async fn get(&self, path: &str) -> Result<Vec<u8>> {
        let response = self.send(self.http.get(self.url(path)).timeout(QUICK)).await?;
        Ok(response.bytes().await?.to_vec())
    }

    pub async fn version(&self) -> Result<String> {
        let payload: Value = serde_json::from_slice(&self.get("/api/version").await?)?;
        Ok(payload.get("version").and_then(Value::as_str).unwrap_or("").to_string())
    }

    pub async fn tags(&self) -> Result<Vec<ListedModel>> {
        parse_tags(&self.get("/api/tags").await?)
    }

    pub async fn ps(&self) -> Result<Vec<RunningModel>> {
        parse_ps(&self.get("/api/ps").await?)
    }

    /// Ollama deletes by name: every copy of the tag goes, whichever runner it is for.
    pub async fn delete(&self, name: &str) -> Result<()> {
        self.send(self.http.delete(self.url("/api/delete")).timeout(QUICK).json(&json!({ "model": name }))).await?;
        Ok(())
    }

    /// Load a model, or with `keep_alive` 0 unload it. Nothing is generated:
    /// a request with no prompt only moves the model in or out of memory.
    /// Embedding models refuse `/api/generate` for loading and are loaded
    /// through `/api/embed` instead; unloading goes through generate for all.
    pub async fn keep_alive(&self, reference: &Reference, embedding: bool, keep_alive: Option<u64>, context: Option<u64>) -> Result<()> {
        let mut body = json!({ "model": reference.name.short() });
        if let Some(runner) = reference.runner {
            body["runner"] = json!(runner.as_str());
        }
        if let Some(seconds) = keep_alive {
            body["keep_alive"] = json!(seconds);
        }
        if let Some(tokens) = context {
            body["options"] = json!({ "num_ctx": tokens });
        }
        let unloading = keep_alive == Some(0);
        let path = if embedding && !unloading {
            body["input"] = json!([]);
            "/api/embed"
        } else {
            body["stream"] = json!(false);
            "/api/generate"
        };
        self.send(self.http.post(self.url(path)).timeout(LOAD).json(&body)).await?;
        Ok(())
    }

    /// Pull, reporting progress until Ollama says it succeeded. Dropping the
    /// connection is how a pull is stopped; Ollama keeps what it has for next time.
    ///
    /// A pull streams for as long as the download takes, so there is no
    /// overall timeout. Instead a silence longer than [`STALL`] counts as a
    /// stall and ends it with `Error::Unavailable`, which whoever queued the
    /// download can retry; the wait is far longer while Ollama verifies.
    pub async fn pull(&self, reference: &Reference, progress: mpsc::Sender<Progress>, cancel: CancellationToken) -> Result<()> {
        let mut body = json!({ "model": reference.name.short(), "stream": true });
        if let Some(runner) = reference.runner {
            body["runner"] = json!(runner.as_str());
        }
        let request = self.http.post(self.url("/api/pull")).json(&body);
        let response = tokio::select! {
            _ = cancel.cancelled() => return Err(Error::Cancelled),
            response = self.send(request) => response?,
        };

        let mut stream = response.bytes_stream();
        let mut lines = LineBuffer::default();
        let mut state = PullState::default();
        let mut last_sent: Option<Instant> = None;
        loop {
            let patience = state.patience();
            let chunk = tokio::select! {
                // Returning drops the stream, which closes the connection.
                _ = cancel.cancelled() => return Err(Error::Cancelled),
                _ = tokio::time::sleep(patience) => {
                    return Err(Error::Unavailable(format!("Ollama sent nothing for {}s; the download stalled", patience.as_secs())));
                }
                chunk = stream.next() => chunk,
            };
            let Some(chunk) = chunk else { break };
            let chunk = chunk.map_err(|_| Error::Unavailable(format!("lost the connection to Ollama at {} during the download", self.host.label)))?;
            for line in lines.push(&chunk) {
                let Some(update) = state.apply(&line)? else { continue };
                // A status is always passed on; byte counts only as often as is useful.
                let due = match &update {
                    Progress::Status(_) => true,
                    Progress::Bytes { .. } => last_sent.is_none_or(|at| at.elapsed() >= PROGRESS_INTERVAL),
                };
                if due {
                    if matches!(update, Progress::Bytes { .. }) {
                        last_sent = Some(Instant::now());
                    }
                    // Nobody listening is no reason to stop downloading.
                    let _ = progress.try_send(update);
                }
            }
            if state.succeeded {
                break;
            }
        }
        if !state.succeeded {
            return Err(Error::Remote("the download stopped before Ollama reported success".into()));
        }
        // Ollama has verified every byte by now, whatever its last count said
        // (after a resume it can stop a little short of the total).
        if let Some(Progress::Bytes { total, .. }) = state.bytes() {
            let _ = progress.send(Progress::Bytes { done: total, total }).await;
        }
        Ok(())
    }
}

/// `{"error": "..."}`, the shape of every failure the server reports.
fn error_text(body: &[u8]) -> Option<String> {
    let payload: Value = serde_json::from_slice(body).ok()?;
    payload.get("error").and_then(Value::as_str).map(str::to_string)
}

/// Splits a byte stream into lines, keeping what follows the last newline for the next chunk.
#[derive(Default)]
struct LineBuffer {
    pending: Vec<u8>,
}

impl LineBuffer {
    fn push(&mut self, chunk: &[u8]) -> Vec<String> {
        self.pending.extend_from_slice(chunk);
        let mut lines = Vec::new();
        while let Some(end) = self.pending.iter().position(|b| *b == b'\n') {
            let line: Vec<u8> = self.pending.drain(..=end).collect();
            let text = String::from_utf8_lossy(&line).trim().to_string();
            if !text.is_empty() {
                lines.push(text);
            }
        }
        lines
    }
}

#[derive(Deserialize)]
struct PullEvent {
    #[serde(default)]
    status: String,
    #[serde(default)]
    digest: String,
    #[serde(default)]
    total: u64,
    #[serde(default)]
    completed: u64,
    #[serde(default)]
    error: String,
}

/// Adds up a pull. A GGUF pull reports each layer under its digest, one after
/// another; an MLX pull reports all its tensors as one line under the made-up
/// digest `sha256:model`. Summing by digest handles both.
#[derive(Default)]
struct PullState {
    layers: HashMap<String, (u64, u64)>,
    verifying: bool,
    succeeded: bool,
}

impl PullState {
    /// How long the next line may take before the pull counts as stalled.
    fn patience(&self) -> Duration {
        if self.verifying { VERIFYING } else { STALL }
    }

    fn bytes(&self) -> Option<Progress> {
        if self.layers.is_empty() {
            return None;
        }
        let total = self.layers.values().map(|(total, _)| total).sum();
        let done = self.layers.values().map(|(total, completed)| completed.min(total)).sum();
        Some(Progress::Bytes { done, total })
    }

    /// What one line of the stream means for whoever is watching, if anything.
    fn apply(&mut self, line: &str) -> Result<Option<Progress>> {
        // A line that isn't JSON is noise, not a failure of the download.
        let Ok(event) = serde_json::from_str::<PullEvent>(line) else { return Ok(None) };
        if !event.error.is_empty() {
            return Err(pull_error(&event.error));
        }
        let status = event.status.as_str();
        self.verifying = status.starts_with("verifying");
        if !event.digest.is_empty() && event.total > 0 {
            self.layers.insert(event.digest, (event.total, event.completed));
            return Ok(self.bytes());
        }
        let label = if status == "success" {
            self.succeeded = true;
            return Ok(None);
        } else if status.starts_with("pulling manifest") {
            "fetching manifest"
        } else if status.starts_with("verifying") {
            "verifying"
        } else if status.starts_with("writing manifest") {
            "writing manifest"
        } else if status.starts_with("removing") {
            "cleaning up"
        } else {
            return Ok(None);
        };
        Ok(Some(Progress::Status(label.to_string())))
    }
}

/// Ollama's wording for the common failures, made plain.
fn pull_error(message: &str) -> Error {
    let lower = message.to_ascii_lowercase();
    if lower.contains("file does not exist") || lower.contains("manifest unknown") {
        Error::NotFound("the registry has no such model or tag".into())
    } else if lower.contains("not gguf") || lower.contains("not compatible with llama.cpp") {
        Error::Unsupported("Ollama can only pull GGUF repositories from Hugging Face".into())
    } else if lower.contains("no compatible manifest") {
        Error::Unsupported("this tag has no build for the runner asked for".into())
    } else {
        Error::Remote(message.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hosts() {
        let default = Host::parse("");
        assert_eq!((default.url.as_str(), default.label.as_str(), default.local), ("http://127.0.0.1:11434", "127.0.0.1:11434", true));
        assert_eq!(Host::parse("0.0.0.0:11434").url, "http://127.0.0.1:11434");
        assert_eq!(Host::parse(":8080").url, "http://127.0.0.1:8080");
        assert_eq!(Host::parse("gpu-box").url, "http://gpu-box:11434");
        assert!(!Host::parse("gpu-box").local);
        assert_eq!(Host::parse("https://ollama.example.com").url, "https://ollama.example.com:443");
        assert_eq!(Host::parse("http://10.0.0.5:8080/").url, "http://10.0.0.5:8080");
        assert_eq!(Host::parse("[::1]:11434").url, "http://[::1]:11434");
        assert_eq!(Host::parse("[::]").url, "http://127.0.0.1:11434");
        assert!(Host::parse("localhost").local && Host::parse("[::1]").local);
        // As in Ollama: a scheme without a port means that scheme's port, and
        // a port that is no number falls back to the default instead of failing.
        assert_eq!(Host::parse("http://ollama.lan").url, "http://ollama.lan:80");
        assert_eq!(Host::parse("gpu-box:abc").url, "http://gpu-box:11434");
        assert_eq!(Host::parse("http://[::1").url, "http://127.0.0.1:11434");
    }

    #[test]
    fn an_unreachable_server_says_what_to_do() {
        let message = Host::parse("").unreachable().to_string();
        assert!(message.contains("127.0.0.1:11434") && message.contains("ollama serve"), "{message}");
        assert!(Host::parse("gpu-box").unreachable().to_string().contains("$OLLAMA_HOST"));
    }

    #[test]
    fn listed_models() {
        let gguf = parse_tags(include_bytes!("../tests/fixtures/tags_gguf.json")).expect("parses");
        assert_eq!(gguf.len(), 1);
        assert_eq!((gguf[0].name.as_str(), gguf[0].size), ("gemma3:270m", 291_554_930));
        assert_eq!((gguf[0].details.format.as_str(), gguf[0].details.quantization_level.as_str()), ("gguf", "Q8_0"));
        assert_eq!(gguf[0].details.context_length, 32_768);
        assert_eq!(gguf[0].capabilities, vec!["completion"]);

        let mlx = parse_tags(include_bytes!("../tests/fixtures/tags_mlx.json")).expect("parses");
        assert_eq!((mlx[0].details.format.as_str(), mlx[0].details.quantization_level.as_str()), ("safetensors", "nvfp4"));
        assert!(mlx[0].details.parameter_size.is_empty() && mlx[0].details.family.is_empty());

        // A cloud model's stub has no format: nothing of it is on this Mac.
        let cloud = parse_tags(include_bytes!("../tests/fixtures/tags_cloud.json")).expect("parses");
        assert_eq!((cloud[0].name.as_str(), cloud[0].details.format.as_str(), cloud[0].size), ("gemma4:cloud", "", 312));

        assert!(parse_tags(br#"{"models":null}"#).expect("no models").is_empty());
        assert!(parse_tags(br#"{}"#).expect("no models").is_empty());
        assert!(parse_tags(b"<html>").is_err());
    }

    #[test]
    fn running_models() {
        let running = parse_ps(include_bytes!("../tests/fixtures/ps_mlx.json")).expect("parses");
        assert_eq!(running[0].name, "embeddinggemma-2:270m");
        assert_eq!(running[0].digest, "3963be2b16735897054a438b91f1bc64bf454df624967280be2a2d41874131aa");
        assert_eq!((running[0].size, running[0].context_length), (346_054_036, 8192));
        assert!(running[0].expires().is_some());
    }

    #[test]
    fn lines_survive_being_split_across_chunks() {
        let mut buffer = LineBuffer::default();
        assert!(buffer.push(b"{\"status\":\"pulling").is_empty());
        assert_eq!(buffer.push(b" manifest\"}\n\n{\"status\":\"suc"), vec!["{\"status\":\"pulling manifest\"}"]);
        assert_eq!(buffer.push(b"cess\"}\n"), vec!["{\"status\":\"success\"}"]);
    }

    fn replay(stream: &str) -> (PullState, Vec<Progress>) {
        let mut state = PullState::default();
        let updates = stream.lines().filter_map(|line| state.apply(line).expect("no error in the stream")).collect();
        (state, updates)
    }

    #[test]
    fn a_gguf_pull_adds_up_its_layers() {
        let (state, updates) = replay(include_str!("../tests/fixtures/pull_gguf.ndjson"));
        assert!(state.succeeded);
        assert_eq!(updates.first(), Some(&Progress::Status("fetching manifest".into())));
        // Resumed: the first count is where the stopped pull had got to.
        assert_eq!(updates.get(1), Some(&Progress::Bytes { done: 52_894_679, total: 291_545_472 }));
        // The small layers join the total as they appear.
        assert_eq!(state.bytes(), Some(Progress::Bytes { done: 53_372_118 + 490, total: 291_545_472 + 61 + 490 }));
        assert_eq!(updates.last(), Some(&Progress::Status("writing manifest".into())));
    }

    #[test]
    fn an_mlx_pull_is_one_running_total() {
        let (state, updates) = replay(include_str!("../tests/fixtures/pull_mlx.ndjson"));
        assert!(state.succeeded);
        assert_eq!(state.layers.len(), 1);
        assert_eq!(state.bytes(), Some(Progress::Bytes { done: 378_346_995, total: 378_346_995 }));
        assert!(updates.contains(&Progress::Bytes { done: 3_010_315, total: 378_346_995 }));
    }

    #[test]
    fn silence_is_a_stall_except_while_verifying() {
        let mut state = PullState::default();
        assert_eq!(state.patience(), STALL);
        state.apply(r#"{"status":"pulling abc","digest":"sha256:abc","total":10,"completed":1}"#).expect("progress");
        assert_eq!(state.patience(), STALL);
        state.apply(r#"{"status":"verifying sha256 digest"}"#).expect("a status");
        assert_eq!(state.patience(), VERIFYING);
        state.apply(r#"{"status":"writing manifest"}"#).expect("a status");
        assert_eq!(state.patience(), STALL);
    }

    #[test]
    fn errors_in_the_stream() {
        let mut state = PullState::default();
        assert!(matches!(state.apply(r#"{"error":"pull model manifest: file does not exist"}"#), Err(Error::NotFound(_))));
        let refused = r#"{"error":"pull model manifest: 400: {\"error\":\"Repository is not GGUF or is not compatible with llama.cpp\"}"}"#;
        assert!(matches!(state.apply(refused), Err(Error::Unsupported(_))));
        assert!(matches!(state.apply(r#"{"error":"max retries exceeded"}"#), Err(Error::Remote(_))));
        assert_eq!(state.apply("not json").expect("ignored"), None);
        assert_eq!(error_text(br#"{"error":"model 'nope:1b' not found"}"#).as_deref(), Some("model 'nope:1b' not found"));
    }
}
