//! Downloading one build through LM Studio, with what LM Studio leaves undone.
//!
//! How LM Studio 0.4.31 behaves, as observed on 2026-12-09:
//!
//! * A download belongs to LM Studio, not to the socket that asked for it.
//!   If the connection drops, the download carries on; asking for the same
//!   build again joins it where it has got to.
//! * A download that *fails* part-way ('aborted', 'Timed-out') keeps its
//!   partial file, and asking again resumes it. Hence the retries below.
//! * A download that is *cancelled* loses the file it was in the middle of
//!   but keeps every file it had finished. For an MLX model that is a folder
//!   with a config and some of the weights, which LM Studio then lists as an
//!   installed model. So after a cancel, what this download created is removed.

use std::path::Path;
use std::sync::LazyLock;
use std::time::Duration;

use regex::Regex;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use llmpull_core::{Error, Format, Health, Progress, Result};

use crate::files::{self, Before};
use crate::protocol::{ChannelEvent, Client};
use crate::wire;

/// Failures worth another try. LM Studio words the ones it can resume as
/// "Download failed: aborted - You can try to resume the download within LM
/// Studio." or "Download failed: Timed-out. Please try to resume. - …".
static TRANSIENT: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(concat!(
        r"(?i)timeout|timed[- ]out|aborted|terminated|try to resume|connection reset|socket hang up|econn|enotfound|",
        r"eai_again|unexpected eof|\beof\b|temporar|max retries|stalled|\b50[234]\b|i/o|broken pipe|no route|",
        r"network|tls handshake|fetch failed|rate.?limit|too many requests|\b429\b",
    ))
    .expect("valid pattern")
});
/// Hugging Face's rate limit lasts minutes, so retrying it after seconds is wasted.
static RATE_LIMITED: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)rate.?limit|too many requests|\b429\b").expect("valid pattern"));

/// How long to wait for LM Studio to confirm a cancel before cleaning up regardless.
const CANCEL_PATIENCE: Duration = Duration::from_secs(5);

/// How long to wait before each retry. Attempts that got further than any
/// before them start the sequence again, so a big file on a poor connection
/// still gets there; only attempts that get nowhere use the retries up.
#[derive(Clone, Debug)]
pub(crate) struct Retries {
    pub delays: Vec<Duration>,
    pub rate_limit_delays: Vec<Duration>,
}

impl Default for Retries {
    fn default() -> Retries {
        let seconds = |list: &[u64]| list.iter().map(|s| Duration::from_secs(*s)).collect();
        Retries { delays: seconds(&[3, 8, 20]), rate_limit_delays: seconds(&[60, 180, 300]) }
    }
}

/// The request both listing a repository's files and starting a download begin with.
pub(crate) fn options_request(repo: &str) -> Value {
    json!({"modelSearchResultIdentifier": {"type": "hf", "identifier": repo}})
}

/// LM Studio passes Hugging Face's refusals on verbatim, and the Hub answers
/// "Invalid username or password" for any repository it won't show:
/// nonexistent, private, or gated without access. Say that instead.
pub(crate) fn explain_options_error(repo: &str, error: Error) -> Error {
    match error {
        Error::Remote(text) if ["invalid username or password", "repository not found"].iter().any(|refusal| text.to_ascii_lowercase().contains(refusal)) => {
            Error::NotFound(format!("{repo} isn't on Hugging Face, or is private or gated and LM Studio has no access to it"))
        }
        other => other,
    }
}

fn is_transient(error: &Error, started: bool) -> bool {
    match error {
        // Losing LM Studio mid-download is worth waiting out; not finding it at all is not.
        Error::Unavailable(_) => started,
        Error::Remote(text) => TRANSIENT.is_match(text),
        _ => false,
    }
}

/// Progress is advice: a listener that has gone away or fallen behind must not stall the download.
fn tell(progress: &mpsc::Sender<Progress>, update: Progress) {
    let _ = progress.try_send(update);
}

/// What one attempt learned, for deciding about the next.
#[derive(Default)]
struct Attempt {
    /// A download channel was opened: LM Studio may be downloading whatever happens to the socket.
    started: bool,
    /// The most bytes LM Studio reported having.
    reached: u64,
}

async fn attempt(client: &Client, reference: &str, progress: &mpsc::Sender<Progress>, cancel: &CancellationToken, state: &mut Attempt) -> Result<()> {
    tell(progress, Progress::Status("asking LM Studio".into()));
    let repo = wire::repo_of(reference);
    let answer = tokio::select! {
        _ = cancel.cancelled() => return Err(Error::Cancelled),
        answer = client.call("repository", "getModelDownloadOptions", Some(options_request(&repo))) => answer.map_err(|error| explain_options_error(&repo, error))?,
    };
    let token = wire::download_identifier(&answer, reference).ok_or_else(|| Error::NotFound(format!("LM Studio doesn't offer {reference} (any more)")))?;
    let mut channel = client.channel("repository", "downloadModel", json!({"downloadIdentifier": token})).await?;
    state.started = true;

    let mut succeeded = false;
    loop {
        let event = tokio::select! {
            _ = cancel.cancelled() => {
                channel.cancel(json!({"type": "cancel"}), CANCEL_PATIENCE).await;
                return Err(Error::Cancelled);
            }
            event = channel.next() => event,
        };
        match event {
            ChannelEvent::Packet(packet) => match packet.get("type").and_then(Value::as_str).unwrap_or("") {
                "downloadProgress" => {
                    let figure = |key: &str| packet.pointer(&format!("/update/{key}")).and_then(Value::as_u64).unwrap_or(0);
                    let (done, total) = (figure("downloadedBytes"), figure("totalBytes"));
                    state.reached = state.reached.max(done);
                    tell(progress, Progress::Bytes { done: if total > 0 { done.min(total) } else { done }, total });
                }
                "startFinalizing" => tell(progress, Progress::Status("finalizing".into())),
                "success" => succeeded = true,
                _ => {}
            },
            ChannelEvent::Closed if succeeded => return Ok(()),
            ChannelEvent::Closed => return Err(Error::Unavailable("The download stopped before LM Studio reported success.".into())),
            ChannelEvent::Failed(text) => return Err(Error::Remote(text)),
            ChannelEvent::Lost => return Err(Error::Unavailable("Lost the connection to LM Studio during the download.".into())),
        }
    }
}

/// Tell LM Studio to stop a download this process is no longer attached to
/// (the socket dropped, and LM Studio carried on): join it, then cancel it.
/// Best effort; if LM Studio is gone there is nothing left to stop.
async fn stop_detached(client: &Client, reference: &str) {
    let stop = async {
        let answer = client.call("repository", "getModelDownloadOptions", Some(options_request(&wire::repo_of(reference)))).await.ok()?;
        let token = wire::download_identifier(&answer, reference)?;
        let mut channel = client.channel("repository", "downloadModel", json!({"downloadIdentifier": token})).await.ok()?;
        channel.cancel(json!({"type": "cancel"}), CANCEL_PATIENCE).await;
        Some(())
    };
    let _ = tokio::time::timeout(CANCEL_PATIENCE * 2, stop).await;
}

/// Download `reference` into `models_dir`, retrying what LM Studio can
/// resume, until it is installed and checked. On cancel, LM Studio is told
/// to stop and what this download created is removed.
pub(crate) async fn run(client: &Client, models_dir: &Path, reference: &str, format: Format, progress: &mpsc::Sender<Progress>, cancel: &CancellationToken, retries: &Retries) -> Result<()> {
    let before = Before::snapshot(models_dir, reference);
    let clean_up = || {
        // Whatever the cleanup runs into, the caller asked for a cancel and got one.
        let _ = files::remove_leftovers(models_dir, reference, &before);
    };

    let mut started = false; // any attempt opened a download channel
    let mut furthest = 0; // most bytes any attempt has had
    let mut failures = 0; // failed attempts since one last got further than that
    loop {
        let mut state = Attempt::default();
        let outcome = attempt(client, reference, progress, cancel, &mut state).await;
        started |= state.started;
        let error = match outcome {
            Ok(()) => break,
            Err(Error::Cancelled) => {
                clean_up();
                return Err(Error::Cancelled);
            }
            Err(error) if is_transient(&error, started) => error,
            Err(error) => return Err(error),
        };
        failures = if state.reached > furthest { 1 } else { failures + 1 };
        furthest = furthest.max(state.reached);
        let text = error.to_string();
        let delays = if RATE_LIMITED.is_match(&text) { &retries.rate_limit_delays } else { &retries.delays };
        let Some(delay) = delays.get(failures - 1) else {
            // Out of retries. What was fetched stays: LM Studio resumes it when asked again.
            return Err(error);
        };
        tell(progress, Progress::Status(format!("retrying in {}s ({text})", delay.as_secs())));
        tokio::select! {
            _ = cancel.cancelled() => {
                // With the socket gone, LM Studio may still be downloading on its own.
                if matches!(error, Error::Unavailable(_)) {
                    stop_detached(client, reference).await;
                }
                clean_up();
                return Err(Error::Cancelled);
            }
            _ = tokio::time::sleep(*delay) => {}
        }
        tell(progress, Progress::Status("reconnecting".into()));
    }

    // LM Studio said it is done; believe the files.
    let installed = reference.split('/').fold(models_dir.to_path_buf(), |path, part| path.join(part));
    match files::health(&installed, format) {
        Health::Broken(problem) => Err(Error::Remote(format!("LM Studio reported the download finished, but {problem}. Run the health check to remove what is there, then download it again."))),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::home::Home;
    use crate::protocol::testing::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const REFERENCE: &str = "org/Model-3B-GGUF/Model-3B-Q4_K_M.gguf";

    fn options() -> Answer {
        Box::new(|_, endpoint, parameter| {
            assert_eq!(endpoint, "getModelDownloadOptions");
            let repo = parameter["modelSearchResultIdentifier"]["identifier"].as_str().unwrap_or("");
            if !repo.eq_ignore_ascii_case("org/Model-3B-GGUF") {
                return Some(Err("Invalid username or password.. URL: https://huggingface.co/api/models/x".into()));
            }
            Some(Ok(json!({"results": [{"quantization": "Q4_K_M", "sizeBytes": 2000, "fitEstimation": "fullGPUOffload", "recommended": true,
                "downloadIdentifier": "id-q4", "indexedModelIdentifier": REFERENCE, "compatibilityType": "gguf"}]})))
        })
    }

    fn progress_packets(steps: u64) -> Vec<Value> {
        let mut packets: Vec<Value> = (1..=steps).map(|step| json!({"type": "downloadProgress", "update": {"downloadedBytes": 2000 * step / steps, "totalBytes": 2000, "speedBytesPerSecond": 5.0}})).collect();
        packets.push(json!({"type": "startFinalizing"}));
        packets.push(json!({"type": "success", "defaultIdentifier": "model-3b"}));
        packets
    }

    struct Setup {
        fake: FakeLmStudio,
        client: Client,
        models: tempfile::TempDir,
        updates: mpsc::Receiver<Progress>,
        progress: mpsc::Sender<Progress>,
    }

    async fn setup(channels: Channels) -> Setup {
        let fake = FakeLmStudio::start(options(), channels).await;
        let models = tempfile::tempdir().unwrap();
        let client = Client::with_ports(Home::at(models.path().join("no-home")), vec![fake.port]);
        let (progress, updates) = mpsc::channel(256);
        Setup { fake, client, models, updates, progress }
    }

    fn quick() -> Retries {
        Retries { delays: vec![Duration::from_millis(5); 3], rate_limit_delays: vec![Duration::from_millis(5); 2] }
    }

    fn install(models: &Path) {
        let file = models.join(REFERENCE);
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        std::fs::write(file, b"GGUFdata").unwrap();
    }

    fn drain(updates: &mut mpsc::Receiver<Progress>) -> Vec<Progress> {
        std::iter::from_fn(|| updates.try_recv().ok()).collect()
    }

    #[tokio::test]
    async fn streams_progress_to_success() {
        let mut s = setup(Box::new(|_, _, creation| {
            assert_eq!(creation["downloadIdentifier"], "id-q4");
            Some(ChannelScript { packets: progress_packets(4), pause: Duration::from_millis(1), error: None })
        }))
        .await;
        install(s.models.path());
        run(&s.client, s.models.path(), REFERENCE, Format::Gguf, &s.progress, &CancellationToken::new(), &quick()).await.unwrap();
        let updates = drain(&mut s.updates);
        assert_eq!(updates.first(), Some(&Progress::Status("asking LM Studio".into())));
        assert!(updates.contains(&Progress::Bytes { done: 500, total: 2000 }) && updates.contains(&Progress::Bytes { done: 2000, total: 2000 }));
        assert_eq!(updates.last(), Some(&Progress::Status("finalizing".into())));
        assert_eq!(s.fake.requests(), vec!["repository.getModelDownloadOptions", "repository.downloadModel"]);
    }

    #[tokio::test]
    async fn success_without_the_files_is_not_believed() {
        let s = setup(Box::new(|_, _, _| Some(ChannelScript { packets: progress_packets(1), pause: Duration::from_millis(1), error: None }))).await;
        let outcome = run(&s.client, s.models.path(), REFERENCE, Format::Gguf, &s.progress, &CancellationToken::new(), &quick()).await;
        assert!(matches!(outcome, Err(Error::Remote(text)) if text.contains("its file is missing")));
    }

    #[tokio::test]
    async fn cancelling_stops_lm_studio_and_removes_what_the_download_created() {
        let mut s = setup(Box::new(|_, _, _| Some(ChannelScript { packets: progress_packets(1000), pause: Duration::from_millis(10), error: None }))).await;
        // A neighbour that was there before must survive.
        let neighbour = s.models.path().join("org/Model-3B-GGUF/Model-3B-Q8_0.gguf");
        std::fs::create_dir_all(neighbour.parent().unwrap()).unwrap();
        std::fs::write(&neighbour, b"GGUFdata").unwrap();

        let cancel = CancellationToken::new();
        let (models, trigger) = (s.models.path().to_path_buf(), cancel.clone());
        let retries = quick();
        let download = run(&s.client, &models, REFERENCE, Format::Gguf, &s.progress, &cancel, &retries);
        let canceller = async {
            // Once bytes are flowing, LM Studio has a partial file on disk; then the user cancels.
            while !matches!(s.updates.recv().await, Some(Progress::Bytes { .. })) {}
            std::fs::write(models.join("org/Model-3B-GGUF/downloading_Model-3B-Q4_K_M.gguf.part"), b"partial").unwrap();
            trigger.cancel();
        };
        let (outcome, ()) = tokio::join!(download, canceller);
        assert!(matches!(outcome, Err(Error::Cancelled)));
        assert_eq!(s.fake.cancelled(), vec![json!({"downloadIdentifier": "id-q4"})]);
        assert!(neighbour.exists());
        assert!(!models.join("org/Model-3B-GGUF/downloading_Model-3B-Q4_K_M.gguf.part").exists());
    }

    #[tokio::test]
    async fn failures_lm_studio_can_resume_are_retried() {
        let attempts = Arc::new(AtomicUsize::new(0));
        let counter = attempts.clone();
        let mut s = setup(Box::new(move |_, _, _| {
            let attempt = counter.fetch_add(1, Ordering::SeqCst);
            let error = match attempt {
                0 => Some("Download failed: aborted - You can try to resume the download within LM Studio.".to_string()),
                1 => Some("Download failed: Timed-out. Please try to resume. - https://example.invalid".to_string()),
                _ => None,
            };
            let packets = if error.is_some() { Vec::new() } else { progress_packets(2) };
            Some(ChannelScript { packets, pause: Duration::from_millis(1), error })
        }))
        .await;
        install(s.models.path());
        run(&s.client, s.models.path(), REFERENCE, Format::Gguf, &s.progress, &CancellationToken::new(), &quick()).await.unwrap();
        assert_eq!(attempts.load(Ordering::SeqCst), 3);
        let statuses: Vec<String> = drain(&mut s.updates).into_iter().filter_map(|update| if let Progress::Status(text) = update { Some(text) } else { None }).collect();
        assert!(statuses.iter().any(|status| status.starts_with("retrying in 0s (Download failed: aborted")), "{statuses:?}");
        assert!(statuses.iter().any(|status| status == "reconnecting"));
    }

    #[tokio::test]
    async fn attempts_that_get_further_do_not_use_up_the_retries() {
        // Five failures in a row, each a little further along: more than the three retries allowed
        // for attempts that get nowhere.
        let attempts = Arc::new(AtomicUsize::new(0));
        let counter = attempts.clone();
        let s = setup(Box::new(move |_, _, _| {
            let attempt = counter.fetch_add(1, Ordering::SeqCst) as u64;
            if attempt >= 5 {
                return Some(ChannelScript { packets: progress_packets(1), pause: Duration::from_millis(1), error: None });
            }
            let packets = vec![json!({"type": "downloadProgress", "update": {"downloadedBytes": 100 * (attempt + 1), "totalBytes": 2000}})];
            Some(ChannelScript { packets, pause: Duration::from_millis(1), error: Some("Download failed: aborted".into()) })
        }))
        .await;
        install(s.models.path());
        run(&s.client, s.models.path(), REFERENCE, Format::Gguf, &s.progress, &CancellationToken::new(), &quick()).await.unwrap();
        assert_eq!(attempts.load(Ordering::SeqCst), 6);
    }

    #[tokio::test]
    async fn attempts_that_get_nowhere_give_up() {
        let attempts = Arc::new(AtomicUsize::new(0));
        let counter = attempts.clone();
        let s = setup(Box::new(move |_, _, _| {
            counter.fetch_add(1, Ordering::SeqCst);
            Some(ChannelScript { packets: Vec::new(), pause: Duration::from_millis(1), error: Some("Download failed: aborted".into()) })
        }))
        .await;
        let outcome = run(&s.client, s.models.path(), REFERENCE, Format::Gguf, &s.progress, &CancellationToken::new(), &quick()).await;
        assert!(matches!(outcome, Err(Error::Remote(text)) if text == "Download failed: aborted"));
        // The first try and three retries.
        assert_eq!(attempts.load(Ordering::SeqCst), 4);
    }

    #[tokio::test]
    async fn permanent_errors_are_not_retried() {
        let attempts = Arc::new(AtomicUsize::new(0));
        let counter = attempts.clone();
        let s = setup(Box::new(move |_, _, _| {
            counter.fetch_add(1, Ordering::SeqCst);
            Some(ChannelScript { packets: Vec::new(), pause: Duration::from_millis(1), error: Some("Not enough disk space".into()) })
        }))
        .await;
        let outcome = run(&s.client, s.models.path(), REFERENCE, Format::Gguf, &s.progress, &CancellationToken::new(), &quick()).await;
        assert!(matches!(outcome, Err(Error::Remote(text)) if text == "Not enough disk space"));
        assert_eq!(attempts.load(Ordering::SeqCst), 1);

        // A build LM Studio doesn't list, and a repository it can't see.
        let gone = run(&s.client, s.models.path(), "org/Model-3B-GGUF/other.gguf", Format::Gguf, &s.progress, &CancellationToken::new(), &quick()).await;
        assert!(matches!(gone, Err(Error::NotFound(text)) if text.contains("doesn't offer")));
        let hidden = run(&s.client, s.models.path(), "nobody/nothing/x.gguf", Format::Gguf, &s.progress, &CancellationToken::new(), &quick()).await;
        assert!(matches!(hidden, Err(Error::NotFound(text)) if text.starts_with("nobody/nothing isn't on Hugging Face")));
    }

    #[tokio::test]
    async fn a_stream_ending_without_success_is_not_done() {
        let s = setup(Box::new(|_, _, _| Some(ChannelScript { packets: vec![json!({"type": "startFinalizing"})], pause: Duration::from_millis(1), error: None }))).await;
        install(s.models.path());
        let none = Retries { delays: Vec::new(), rate_limit_delays: Vec::new() };
        let outcome = run(&s.client, s.models.path(), REFERENCE, Format::Gguf, &s.progress, &CancellationToken::new(), &none).await;
        assert!(matches!(outcome, Err(Error::Unavailable(text)) if text.contains("before LM Studio reported success")));
    }

    #[tokio::test]
    async fn lm_studio_not_running_fails_at_once() {
        let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let models = tempfile::tempdir().unwrap();
        let client = Client::with_ports(Home::at(models.path().join("no-home")), vec![port]);
        let (progress, _updates) = mpsc::channel(8);
        let slow = Retries::default();
        let outcome = tokio::time::timeout(Duration::from_secs(2), run(&client, models.path(), REFERENCE, Format::Gguf, &progress, &CancellationToken::new(), &slow)).await;
        assert!(matches!(outcome, Ok(Err(Error::Unavailable(text))) if text.contains("isn't running")));
    }

    #[test]
    fn which_failures_are_worth_retrying() {
        let remote = |text: &str| Error::Remote(text.into());
        assert!(is_transient(&remote("Download failed: aborted - You can try to resume the download within LM Studio."), true));
        assert!(is_transient(&remote("socket hang up"), false));
        assert!(is_transient(&remote("Request failed with status 503"), false));
        assert!(!is_transient(&remote("Not enough disk space"), true));
        assert!(!is_transient(&Error::NotFound("gone".into()), true));
        assert!(is_transient(&Error::Unavailable("lost".into()), true) && !is_transient(&Error::Unavailable("not running".into()), false));
        assert!(RATE_LIMITED.is_match("429 Too Many Requests") && !RATE_LIMITED.is_match("aborted"));
    }
}
