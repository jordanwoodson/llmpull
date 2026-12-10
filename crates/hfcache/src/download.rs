//! Fetching a repository from the Hub into the cache.
//!
//! Every file is requested as `<hub>/<repo>/resolve/<commit>/<path>` over
//! plain HTTPS, which the Hub still serves for files it stores in Xet. A file
//! lands in `blobs/<name>.incomplete`, is checked, and only then renamed to
//! `blobs/<name>`; the snapshot's links are made once every blob is in place,
//! `config.json` last, and `refs/main` after that. So whatever interrupts a
//! download, the repository never looks like a model that is all there — and
//! what was fetched stays, to be continued from.
//!
//! Blob names are `huggingface_hub`'s: the SHA-256 for a large file (the Hub's
//! API gives it) and the git blob id for a small one (the Hub sends it as the
//! ETag). Both double as checksums, and both are verified.

use std::io::{self, Read, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use futures_util::StreamExt;
use futures_util::stream;
use llmpull_core::hf::{HfFile, HfRepo};
use llmpull_core::{Error, Progress, Result, fmt, hardware};
use reqwest::header::{ACCEPT_ENCODING, CONTENT_RANGE, ETAG, RANGE};
use reqwest::{Response, StatusCode, Url};
use serde::{Deserialize, Serialize};
use sha1::Sha1;
use sha2::{Digest, Sha256};
use tokio::io::{AsyncSeekExt, AsyncWriteExt};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::layout::{self, BlobLock, INCOMPLETE, Layout};
use crate::plan;

/// Files fetched at once. Large files are limited by the connection, not by
/// this; it mostly keeps a model's dozen small files from queueing one by one.
const PARALLEL_FILES: usize = 4;
/// Times a file is tried again after the connection fails, continuing from
/// what arrived, before the download gives up.
const RETRIES: u32 = 5;

/// What llmpull remembers about a download from when it starts until it is
/// complete, kept in llmpull's own cache folder (never in the Hugging Face
/// cache). It is how the health check recognises what an interrupted download
/// left behind as an MLX model's, when there is no snapshot yet to tell by.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Record {
    pub repo: String,
    pub commit: String,
    pub total_bytes: u64,
}

impl Record {
    /// The key the record for `repo` is kept under in llmpull's cache.
    pub(crate) fn key(repo: &str) -> String {
        format!("hfcache-download-{}", Layout::folder_name(repo))
    }
}

/// A failed attempt at a file, and whether trying again could help.
enum Fault {
    /// The connection or the server failed; what has arrived is still good.
    Transient(Error),
    Fatal(Error),
}

impl From<Error> for Fault {
    fn from(error: Error) -> Fault {
        Fault::Fatal(error)
    }
}

impl From<io::Error> for Fault {
    fn from(error: io::Error) -> Fault {
        Fault::Fatal(error.into())
    }
}

fn transport(error: reqwest::Error) -> Fault {
    Fault::Transient(error.into())
}

type Attempt<T> = std::result::Result<T, Fault>;

/// Bytes of the whole download that are on disk, across all files.
struct Counter {
    done: AtomicU64,
    total: u64,
}

impl Counter {
    fn add(&self, bytes: u64) {
        self.done.fetch_add(bytes, Ordering::Relaxed);
    }

    /// For bytes that turned out to be no good and are fetched again.
    fn sub(&self, bytes: u64) {
        let _ = self.done.try_update(Ordering::Relaxed, Ordering::Relaxed, |done| Some(done.saturating_sub(bytes)));
    }

    fn progress(&self) -> Progress {
        Progress::Bytes { done: self.done.load(Ordering::Relaxed).min(self.total), total: self.total }
    }
}

/// One file of the download, with how many of its bytes the counter holds
/// at the moment: what was on disk when the download was planned, then what
/// has arrived since.
struct Wanted<'a> {
    file: &'a HfFile,
    counted: AtomicU64,
}

/// What a file's task works with.
struct Job<'a> {
    repo: &'a str,
    commit: &'a str,
    counter: &'a Counter,
    progress: &'a mpsc::Sender<Progress>,
    /// Fires when the caller cancels, and when another file of the download has failed.
    stop: &'a CancellationToken,
}

impl Job<'_> {
    /// Tell the caller what is happening when it isn't bytes arriving. A
    /// caller too busy to listen misses it rather than holding the download up.
    fn status(&self, text: &str) {
        let _ = self.progress.try_send(Progress::Status(text.to_string()));
    }

    /// Bytes of a file that arrived and were written.
    fn arrived(&self, wanted: &Wanted<'_>, bytes: u64) {
        wanted.counted.fetch_add(bytes, Ordering::Relaxed);
        self.counter.add(bytes);
    }

    /// Correct what the counter holds for a file: to what is found on disk
    /// once its lock is held, or to nothing when what arrived is thrown away.
    fn recount(&self, wanted: &Wanted<'_>, bytes: u64) {
        let before = wanted.counted.swap(bytes, Ordering::Relaxed);
        self.counter.add(bytes);
        self.counter.sub(before);
    }

    async fn unless_stopped<T>(&self, work: impl Future<Output = T>) -> Result<T> {
        tokio::select! {
            biased;
            _ = self.stop.cancelled() => Err(Error::Cancelled),
            value = work => Ok(value),
        }
    }
}

pub(crate) struct Fetcher {
    pub http: reqwest::Client,
    /// 'https://huggingface.co'
    pub endpoint: String,
    /// Sent to the Hub (and, redirects being stripped of it, only to the Hub) when there is one.
    pub token: Option<String>,
    pub layout: Layout,
    /// The wait before the first retry; it doubles each time.
    pub retry_pause: Duration,
}

impl Fetcher {
    /// Download what `plan::is_needed` of `repo`, at the commit `repo.sha`,
    /// and make it the repository's `main` snapshot.
    pub(crate) async fn fetch(&self, repo: &HfRepo, progress: &mpsc::Sender<Progress>, cancel: &CancellationToken) -> Result<()> {
        let files = plan::needed_files(repo);
        self.validate(repo, &files)?;

        let wanted: Vec<Wanted> = files.iter().map(|file| Wanted { file, counted: AtomicU64::new(self.on_disk(&repo.id, file)) }).collect();
        let already: u64 = wanted.iter().map(|wanted| wanted.counted.load(Ordering::Relaxed)).sum();
        let counter = Counter { done: AtomicU64::new(already), total: files.iter().map(|file| file.size).sum() };
        let remaining = counter.total.saturating_sub(already);
        let free = hardware::disk_free(self.layout.root());
        if free > 0 && remaining > free {
            return Err(Error::other(format!(
                "not enough disk space for {}: {} to download, {} free",
                repo.id,
                fmt::human_bytes(remaining),
                fmt::human_bytes(free)
            )));
        }

        self.layout.ensure_root()?;
        let repo_dir = self.layout.repo_dir(&repo.id);
        std::fs::create_dir_all(repo_dir.join("blobs"))?;
        // `hf cache ls` calls a repository folder without this one corrupted.
        std::fs::create_dir_all(repo_dir.join("snapshots"))?;

        let stop = cancel.child_token();
        let job = &Job { repo: &repo.id, commit: &repo.sha, counter: &counter, progress, stop: &stop };
        let _ = progress.try_send(counter.progress());

        let tasks: Vec<_> = wanted.iter().map(|wanted| self.fetch_file(job, wanted)).collect();
        let transfers = stream::iter(tasks).buffer_unordered(PARALLEL_FILES).collect::<Vec<_>>();
        tokio::pin!(transfers);
        let mut ticker = tokio::time::interval(Duration::from_millis(200));
        let mut reported = counter.progress();
        let outcomes = loop {
            tokio::select! {
                outcomes = &mut transfers => break outcomes,
                _ = ticker.tick() => {
                    let now = counter.progress();
                    if now != reported && progress.try_send(now.clone()).is_ok() {
                        reported = now;
                    }
                }
            }
        };

        let mut links = Vec::with_capacity(outcomes.len());
        let mut failure: Option<Error> = None;
        for outcome in outcomes {
            match outcome {
                Ok(link) => links.push(link),
                // The files stopped because another failed all say 'cancelled': the one that says why is the one to report.
                Err(error) if failure.as_ref().is_none_or(Error::is_cancelled) => failure = Some(error),
                Err(_) => {}
            }
        }
        if cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        if let Some(error) = failure {
            return Err(error);
        }

        self.publish(&repo.id, &repo.sha, links)?;
        let _ = progress.send(Progress::Bytes { done: counter.total, total: counter.total }).await;
        Ok(())
    }

    /// Nothing the Hub says is used to build a path before it has been checked.
    fn validate(&self, repo: &HfRepo, files: &[&HfFile]) -> Result<()> {
        if llmpull_core::hf::repo_id(&repo.id).as_deref() != Some(repo.id.as_str()) {
            return Err(Error::other(format!("'{}' is not a repository id", repo.id)));
        }
        if !layout::is_commit(&repo.sha) {
            return Err(Error::Remote(format!("Hugging Face gave no commit for {}", repo.id)));
        }
        if !files.iter().any(|file| plan::is_weights(&file.path)) {
            return Err(Error::other(format!("{} has no MLX weights to download", repo.id)));
        }
        for file in files {
            if !layout::is_safe_repo_path(&file.path) {
                return Err(Error::Remote(format!("{} lists a file with an unusable path: {}", repo.id, file.path)));
            }
            if !file.sha256.is_empty() && !layout::is_sha256(&file.sha256) {
                return Err(Error::Remote(format!("{} lists {} with a malformed checksum", repo.id, file.path)));
            }
        }
        Ok(())
    }

    /// Bytes of a large file already in the cache, whole or partial. A small
    /// file's blob name is not known until the Hub is asked, so it counts as none.
    fn on_disk(&self, repo: &str, file: &HfFile) -> u64 {
        if file.sha256.is_empty() {
            return 0;
        }
        let blob = self.layout.blob_path(repo, &file.sha256);
        if is_whole(&blob, file.size) {
            return file.size;
        }
        file_len(&layout::sibling(&blob, INCOMPLETE)).filter(|len| *len <= file.size).unwrap_or(0)
    }

    fn url(&self, job: &Job<'_>, path: &str) -> Result<Url> {
        let mut url = Url::parse(&self.endpoint).map_err(|_| Error::other(format!("'{}' is not a URL", self.endpoint)))?;
        url.path_segments_mut()
            .map_err(|_| Error::other(format!("'{}' is not a URL", self.endpoint)))?
            .pop_if_empty()
            .extend(job.repo.split('/'))
            .extend(["resolve", job.commit])
            .extend(path.split('/'));
        Ok(url)
    }

    /// Ask for a file, from `offset` on.
    async fn request(&self, job: &Job<'_>, path: &str, offset: u64) -> Attempt<Response> {
        // Uncompressed, so that offsets and sizes are the file's own.
        let mut request = self.http.get(self.url(job, path)?).header(ACCEPT_ENCODING, "identity");
        if offset > 0 {
            request = request.header(RANGE, format!("bytes={offset}-"));
        }
        if let Some(token) = &self.token {
            request = request.bearer_auth(token);
        }
        let response = job.unless_stopped(request.send()).await?.map_err(transport)?;
        match response.status().as_u16() {
            200 | 206 | 416 => Ok(response),
            401 | 403 => {
                let page = format!("{}/{}", llmpull_core::hf::HUB, job.repo);
                let advice = if self.token.is_some() {
                    format!("accept its terms at {page} with the account your token belongs to (`hf auth whoami` says which)")
                } else {
                    format!("accept its terms at {page}, then log in with `hf auth login`")
                };
                Err(Fault::Fatal(Error::Remote(format!("{} is gated or private: {advice}", job.repo))))
            }
            404 => Err(Fault::Fatal(Error::NotFound(format!("{path} is no longer in {}", job.repo)))),
            code @ (408 | 429 | 500..=599) => Err(Fault::Transient(Error::Remote(format!("Hugging Face answered {code}")))),
            code => Err(Fault::Fatal(Error::Remote(format!("Hugging Face answered {code} for {path}")))),
        }
    }

    /// Wait for the lock `huggingface_hub` also takes to write this blob.
    async fn lock(&self, job: &Job<'_>, blob: &str) -> Result<BlobLock> {
        let path = self.layout.lock_path(job.repo, blob);
        let mut told = false;
        loop {
            if let Some(lock) = BlobLock::try_acquire(&path)? {
                return Ok(lock);
            }
            if !told {
                job.status("waiting for another download of the same file");
                told = true;
            }
            job.unless_stopped(tokio::time::sleep(Duration::from_millis(500))).await?;
        }
    }

    /// Fetch one file, trying again when the connection fails; gives the
    /// file's path and the name of its blob.
    async fn fetch_file(&self, job: &Job<'_>, wanted: &Wanted<'_>) -> Result<(String, String)> {
        let mut pause = self.retry_pause;
        let mut tries = 0;
        loop {
            let attempt = if wanted.file.sha256.is_empty() { self.fetch_small(job, wanted).await } else { self.fetch_large(job, wanted).await };
            match attempt {
                Ok(blob) => return Ok((wanted.file.path.clone(), blob)),
                Err(Fault::Transient(_)) if tries < RETRIES && !job.stop.is_cancelled() => {
                    tries += 1;
                    job.status("retrying");
                    job.unless_stopped(tokio::time::sleep(pause)).await?;
                    pause *= 2;
                }
                Err(Fault::Transient(error)) | Err(Fault::Fatal(error)) => {
                    // One file that cannot be had makes the rest pointless.
                    job.stop.cancel();
                    return Err(error);
                }
            }
        }
    }

    /// A file the Hub stores as a large file: named by its SHA-256, continued
    /// from where an earlier attempt stopped.
    async fn fetch_large(&self, job: &Job<'_>, wanted: &Wanted<'_>) -> Attempt<String> {
        let file = wanted.file;
        let blob = &file.sha256;
        let _lock = self.lock(job, blob).await?;
        let destination = self.layout.blob_path(job.repo, blob);
        let partial = layout::sibling(&destination, INCOMPLETE);

        // Settle what the plan counted against what is there now that the lock is held.
        let mut have = if is_whole(&destination, file.size) { file.size } else { file_len(&partial).unwrap_or(0) };
        if have > file.size {
            // Not a prefix of this file, whatever it is.
            tokio::fs::remove_file(&partial).await?;
            have = 0;
        }
        job.recount(wanted, have);
        if is_whole(&destination, file.size) {
            return Ok(blob.clone());
        }

        // (An empty file still has to be asked for once, to exist.)
        if have < file.size || file.size == 0 {
            let response = self.request(job, &file.path, have).await?;
            let from = match response.status() {
                StatusCode::PARTIAL_CONTENT if range_start(&response) == Some(have) => have,
                // The whole file, whatever was asked for: start it over.
                StatusCode::OK => 0,
                // 416, or a range other than the one asked for: the partial file cannot be continued.
                _ => {
                    tokio::fs::remove_file(&partial).await?;
                    job.recount(wanted, 0);
                    return Err(Fault::Transient(Error::Remote(format!("Hugging Face would not continue {}", file.path))));
                }
            };
            job.recount(wanted, from);
            let arrived = self.receive(job, wanted, response, &partial, from).await?;
            if from + arrived < file.size {
                return Err(Fault::Transient(Error::Remote(format!("the connection closed before {} was complete", file.path))));
            }
        }

        job.status("verifying");
        if sha256_of(&partial, job.stop).await? != *blob {
            tokio::fs::remove_file(&partial).await?;
            job.recount(wanted, 0);
            return Err(Fault::Fatal(Error::other(format!(
                "{} did not match its checksum after downloading and was discarded; download {} again",
                file.path, job.repo
            ))));
        }
        tokio::fs::rename(&partial, &destination).await?;
        Ok(blob.clone())
    }

    /// A file kept in git itself: named by its git blob id, which the Hub
    /// sends as the ETag. These are small, and fetched whole each time.
    async fn fetch_small(&self, job: &Job<'_>, wanted: &Wanted<'_>) -> Attempt<String> {
        let file = wanted.file;
        let response = self.request(job, &file.path, 0).await?;
        if response.status() != StatusCode::OK {
            return Err(Fault::Fatal(Error::Remote(format!("Hugging Face answered {} for {}", response.status().as_u16(), file.path))));
        }
        // After the redirect a large file's ETag is not its blob name; only a git blob id is taken as one.
        let blob = response.headers().get(ETAG).and_then(|value| value.to_str().ok()).map(normalize_etag).filter(|etag| layout::is_commit(etag));
        let Some(blob) = blob else {
            return Err(Fault::Fatal(Error::Remote(format!("Hugging Face did not say which blob {} is", file.path))));
        };

        let _lock = self.lock(job, &blob).await?;
        let destination = self.layout.blob_path(job.repo, &blob);
        if is_whole(&destination, file.size) {
            job.recount(wanted, file.size);
            return Ok(blob);
        }
        let partial = layout::sibling(&destination, INCOMPLETE);
        let arrived = match self.receive(job, wanted, response, &partial, 0).await {
            Ok(arrived) => arrived,
            Err(fault) => {
                // Nothing of a small file is kept: the next attempt starts it over.
                job.recount(wanted, 0);
                return Err(fault);
            }
        };
        let intact = arrived == file.size && git_blob_id(&partial).await? == blob;
        if !intact {
            tokio::fs::remove_file(&partial).await?;
            job.recount(wanted, 0);
            return Err(Fault::Transient(Error::Remote(format!("{} arrived damaged", file.path))));
        }
        tokio::fs::rename(&partial, &destination).await?;
        Ok(blob)
    }

    /// Write the body of `response` into `partial` from `offset` on, counting
    /// what arrives. Stops, with everything received so far on disk, when the
    /// job is cancelled. Gives the bytes received.
    async fn receive(&self, job: &Job<'_>, wanted: &Wanted<'_>, response: Response, partial: &Path, offset: u64) -> Attempt<u64> {
        // Written at explicit positions rather than appended, so that a write
        // still settling from an attempt just cancelled cannot shift this one.
        let mut out = tokio::fs::OpenOptions::new().create(true).truncate(false).write(true).open(partial).await?;
        out.set_len(offset).await?;
        out.seek(SeekFrom::Start(offset)).await?;

        let mut body = response.bytes_stream();
        let mut arrived = 0u64;
        let outcome = loop {
            let chunk = tokio::select! {
                biased;
                _ = job.stop.cancelled() => break Err(Fault::Fatal(Error::Cancelled)),
                chunk = body.next() => chunk,
            };
            match chunk {
                None => break Ok(arrived),
                Some(Err(error)) => break Err(transport(error)),
                Some(Ok(bytes)) => {
                    if offset + arrived + bytes.len() as u64 > wanted.file.size {
                        break Err(Fault::Fatal(Error::Remote("Hugging Face sent more than the file's size".into())));
                    }
                    if let Err(error) = out.write_all(&bytes).await {
                        break Err(error.into());
                    }
                    arrived += bytes.len() as u64;
                    job.arrived(wanted, bytes.len() as u64);
                }
            }
        };
        // What was received is on disk before anyone is told how this ended.
        out.flush().await?;
        outcome
    }

    /// Make the downloaded blobs the repository's `main` snapshot.
    fn publish(&self, repo: &str, commit: &str, mut links: Vec<(String, String)>) -> io::Result<()> {
        let snapshot = self.layout.snapshot_dir(repo, commit);
        // The config last: a snapshot without one is not taken for a model by anything.
        links.sort_by_key(|(path, _)| path == "config.json");
        for (path, blob) in &links {
            let location = snapshot.join(path);
            if let Some(parent) = location.parent() {
                std::fs::create_dir_all(parent)?;
            }
            layout::symlink_atomic(&layout::link_target(path, blob), &location)?;
        }
        let refs = self.layout.repo_dir(repo).join("refs");
        std::fs::create_dir_all(&refs)?;
        // No newline: huggingface_hub reads the file's whole content as the commit.
        layout::write_atomic(&refs.join("main"), commit.as_bytes())
    }
}

fn file_len(path: &Path) -> Option<u64> {
    std::fs::metadata(path).ok().filter(|meta| meta.is_file()).map(|meta| meta.len())
}

/// A finished blob of the right size (through the link, when it is kept in the shared store).
fn is_whole(blob: &Path, size: u64) -> bool {
    file_len(blob) == Some(size)
}

/// `W/"abc"` and `"abc"` both give `abc`.
fn normalize_etag(raw: &str) -> String {
    raw.trim().trim_start_matches("W/").trim_matches('"').to_string()
}

/// The first byte of a `Content-Range: bytes 100-199/200` answer.
fn range_start(response: &Response) -> Option<u64> {
    let value = response.headers().get(CONTENT_RANGE)?.to_str().ok()?;
    value.trim().strip_prefix("bytes")?.trim().split('-').next()?.trim().parse().ok()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// Hash a file off the async threads, giving up between blocks once `stop` fires.
async fn digest_of<D: Digest + Send + 'static>(path: PathBuf, mut digest: D, stop: CancellationToken) -> Result<String> {
    let hashing = tokio::task::spawn_blocking(move || -> Result<String> {
        let mut file = std::fs::File::open(path)?;
        let mut block = vec![0u8; 1 << 20];
        loop {
            if stop.is_cancelled() {
                return Err(Error::Cancelled);
            }
            match file.read(&mut block)? {
                0 => return Ok(hex(&digest.finalize())),
                count => digest.update(&block[..count]),
            }
        }
    });
    hashing.await.map_err(|error| Error::other(format!("checksum task failed: {error}")))?
}

async fn sha256_of(path: &Path, stop: &CancellationToken) -> Result<String> {
    digest_of(path.to_path_buf(), Sha256::new(), stop.clone()).await
}

/// What git calls the file: the SHA-1 of 'blob <length>\0' and its bytes.
async fn git_blob_id(path: &Path) -> Result<String> {
    let mut digest = Sha1::new();
    digest.update(format!("blob {}\0", file_len(path).unwrap_or(0)).as_bytes());
    digest_of(path.to_path_buf(), digest, CancellationToken::new()).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scan;
    use crate::testserver::{Server, Trouble};
    use llmpull_core::Health;
    use llmpull_core::provider::http_client;

    const REPO: &str = "mlx-community/Tiny-4bit";
    const COMMIT: &str = "642e06afe3fab57fd6cc518637c471af0a569e1e";
    const CONFIG: &[u8] = br#"{"model_type": "llama", "quantization": {"group_size": 64, "bits": 4}}"#;

    fn weights() -> Vec<u8> {
        crate::safetensors::tests::file_bytes(Some("mlx"), 300_000)
    }

    fn sha256(bytes: &[u8]) -> String {
        hex(&Sha256::digest(bytes))
    }

    fn git_id(bytes: &[u8]) -> String {
        let mut digest = Sha1::new();
        digest.update(format!("blob {}\0", bytes.len()).as_bytes());
        digest.update(bytes);
        hex(&digest.finalize())
    }

    /// A cache, a Hub that serves one small model, and the description of
    /// that model the Hub's API would give.
    struct Fixture {
        _dir: tempfile::TempDir,
        server: Server,
        fetcher: Fetcher,
        repo: HfRepo,
    }

    impl Fixture {
        async fn new() -> Fixture {
            let dir = tempfile::tempdir().unwrap();
            let server = Server::start().await;
            let mut files = Vec::new();
            for (path, bytes, large) in [
                ("README.md", b"# a model".to_vec(), false),
                ("config.json", CONFIG.to_vec(), false),
                ("tokenizer.json", b"{\"version\": \"1.0\"}".to_vec(), false),
                ("extra/notes.txt", Vec::new(), false),
                ("model.safetensors", weights(), true),
            ] {
                let etag = if large { "an-etag-that-is-not-a-blob-name".to_string() } else { git_id(&bytes) };
                server.serve(&format!("/{REPO}/resolve/{COMMIT}/{path}"), &bytes, &etag);
                files.push(HfFile { path: path.into(), size: bytes.len() as u64, sha256: if large { sha256(&bytes) } else { String::new() } });
            }
            let repo = HfRepo { id: REPO.into(), sha: COMMIT.into(), tags: vec!["mlx".into()], files, ..HfRepo::default() };
            let fetcher = Fetcher {
                http: http_client().unwrap(),
                endpoint: server.url.clone(),
                token: None,
                layout: Layout::new(dir.path().join("hub")),
                retry_pause: Duration::from_millis(5),
            };
            Fixture { _dir: dir, server, fetcher, repo }
        }

        async fn fetch(&self) -> (Result<()>, Vec<Progress>) {
            self.fetch_until(&CancellationToken::new()).await
        }

        async fn fetch_until(&self, cancel: &CancellationToken) -> (Result<()>, Vec<Progress>) {
            let (sender, mut receiver) = mpsc::channel(1024);
            let outcome = self.fetcher.fetch(&self.repo, &sender, cancel).await;
            drop(sender);
            let mut seen = Vec::new();
            while let Some(progress) = receiver.recv().await {
                seen.push(progress);
            }
            (outcome, seen)
        }

        fn layout(&self) -> &Layout {
            &self.fetcher.layout
        }

        fn weights_blob(&self) -> PathBuf {
            self.layout().blob_path(REPO, &sha256(&weights()))
        }

        fn partial_weights(&self) -> PathBuf {
            layout::sibling(&self.weights_blob(), INCOMPLETE)
        }

        fn weights_url() -> String {
            format!("/{REPO}/resolve/{COMMIT}/model.safetensors")
        }

        fn listed(&self) -> Vec<llmpull_core::Installed> {
            scan::scan(self.layout()).unwrap().models.into_iter().map(|model| model.installed).collect()
        }

        fn blob_names(&self) -> Vec<String> {
            let mut names: Vec<String> = std::fs::read_dir(self.layout().repo_dir(REPO).join("blobs"))
                .unwrap()
                .map(|entry| entry.unwrap().file_name().into_string().unwrap())
                .collect();
            names.sort();
            names
        }
    }

    #[tokio::test]
    async fn downloads_into_the_layout_huggingface_hub_uses() {
        let fixture = Fixture::new().await;
        let (outcome, seen) = fixture.fetch().await;
        outcome.unwrap();
        let layout = fixture.layout();
        let repo_dir = layout.repo_dir(REPO);

        // Blobs: the large file under its SHA-256, small ones under their git blob id, nothing partial left.
        let mut expected = vec![git_id(CONFIG), git_id(b"{\"version\": \"1.0\"}"), git_id(b""), sha256(&weights())];
        expected.sort();
        assert_eq!(fixture.blob_names(), expected);
        assert_eq!(std::fs::read(fixture.weights_blob()).unwrap(), weights());

        // Snapshot: relative links, one `../` deeper for a file in a folder.
        let snapshot = layout.snapshot_dir(REPO, COMMIT);
        assert_eq!(std::fs::read_link(snapshot.join("config.json")).unwrap(), PathBuf::from(format!("../../blobs/{}", git_id(CONFIG))));
        assert_eq!(std::fs::read_link(snapshot.join("extra/notes.txt")).unwrap(), PathBuf::from(format!("../../../blobs/{}", git_id(b""))));
        assert_eq!(std::fs::read(snapshot.join("model.safetensors")).unwrap(), weights());
        assert!(!snapshot.join("README.md").exists(), "the README is not fetched");
        assert!(fixture.server.requests().iter().all(|request| !request.path.ends_with("README.md")));

        // The ref, the cache tag and the lock files, as huggingface_hub leaves them.
        assert_eq!(std::fs::read_to_string(repo_dir.join("refs/main")).unwrap(), COMMIT);
        assert!(std::fs::read_to_string(layout.root().join("CACHEDIR.TAG")).unwrap().starts_with("Signature: 8a477f597d28d172789f06886806bc55"));
        assert!(layout.lock_path(REPO, &sha256(&weights())).exists());
        let entries: Vec<String> = std::fs::read_dir(&repo_dir).unwrap().map(|entry| entry.unwrap().file_name().into_string().unwrap()).collect();
        assert_eq!(entries.len(), 3, "blobs, refs and snapshots only: {entries:?}");

        // And it reads back as a healthy MLX model.
        let listed = fixture.listed();
        assert_eq!(listed.len(), 1);
        assert_eq!((listed[0].id.as_str(), listed[0].revision.as_str(), &listed[0].health), (REPO, COMMIT, &Health::Ok));

        // Progress: bytes across all files, ending at the total; verification announced.
        let total: u64 = fixture.repo.files.iter().filter(|file| file.path != "README.md").map(|file| file.size).sum();
        assert_eq!(seen.last(), Some(&Progress::Bytes { done: total, total }));
        assert!(seen.contains(&Progress::Status("verifying".into())));
        assert!(seen.iter().all(|progress| !matches!(progress, Progress::Bytes { done, total: of } if done > of || *of != total)));
        // No credentials when there is no token, and nothing compressed.
        for request in fixture.server.requests() {
            assert_eq!(request.authorization, None);
            assert_eq!(request.accept_encoding.as_deref(), Some("identity"));
        }
    }

    #[tokio::test]
    async fn continues_a_partial_file() {
        let fixture = Fixture::new().await;
        std::fs::create_dir_all(fixture.partial_weights().parent().unwrap()).unwrap();
        std::fs::write(fixture.partial_weights(), &weights()[..100_000]).unwrap();

        let (outcome, seen) = fixture.fetch().await;
        outcome.unwrap();
        let asked: Vec<Option<String>> = fixture.server.requests_for(&Fixture::weights_url()).into_iter().map(|request| request.range).collect();
        assert_eq!(asked, [Some("bytes=100000-".to_string())]);
        assert_eq!(std::fs::read(fixture.weights_blob()).unwrap(), weights());
        assert!(!fixture.partial_weights().exists());
        // What was already there is counted from the first report on.
        assert!(matches!(seen.first(), Some(Progress::Bytes { done: 100_000, .. })), "{:?}", seen.first());
    }

    #[tokio::test]
    async fn a_dropped_connection_is_resumed() {
        let fixture = Fixture::new().await;
        fixture.server.trouble(&Fixture::weights_url(), Trouble::CutAfter(120_000));

        let (outcome, seen) = fixture.fetch().await;
        outcome.unwrap();
        let asked: Vec<Option<String>> = fixture.server.requests_for(&Fixture::weights_url()).into_iter().map(|request| request.range).collect();
        assert_eq!(asked.len(), 2);
        assert_eq!(asked[0], None);
        let resumed_from: u64 = asked[1].as_deref().and_then(|range| range.strip_prefix("bytes=")?.strip_suffix('-')?.parse().ok()).expect("a range");
        assert!(resumed_from > 0 && resumed_from <= 120_000, "{resumed_from}");
        assert!(seen.contains(&Progress::Status("retrying".into())));
        assert_eq!(fixture.listed()[0].health, Health::Ok);
    }

    #[tokio::test]
    async fn cancelling_stops_promptly_and_the_next_download_continues() {
        let fixture = Fixture::new().await;
        fixture.server.trouble(&Fixture::weights_url(), Trouble::StallAfter(150_000));

        let cancel = CancellationToken::new();
        let trigger = cancel.clone();
        let partial = fixture.partial_weights();
        tokio::spawn(async move {
            // Cancel once the stalled file has got as far as it will.
            while file_len(&partial).unwrap_or(0) < 150_000 {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            trigger.cancel();
        });
        let started = std::time::Instant::now();
        let (outcome, _) = fixture.fetch_until(&cancel).await;
        assert!(matches!(outcome, Err(Error::Cancelled)), "{outcome:?}");
        assert!(started.elapsed() < Duration::from_secs(5));

        // Resumable, and not mistaken for a model: no config in the snapshot, no ref.
        assert_eq!(file_len(&fixture.partial_weights()), Some(150_000));
        assert!(!fixture.layout().snapshot_dir(REPO, COMMIT).join("config.json").exists());
        assert!(!fixture.layout().repo_dir(REPO).join("refs").exists());
        assert!(fixture.listed().is_empty());
        // The lock is released, so the leftovers can be told from a running download.
        assert!(!BlobLock::is_held(&fixture.layout().lock_path(REPO, &sha256(&weights()))));

        let (outcome, _) = fixture.fetch().await;
        outcome.unwrap();
        let last = fixture.server.requests_for(&Fixture::weights_url()).pop().unwrap();
        assert_eq!(last.range.as_deref(), Some("bytes=150000-"));
        assert_eq!(fixture.listed()[0].health, Health::Ok);
    }

    #[tokio::test]
    async fn a_gated_repository_says_what_to_do_and_keeps_the_token_to_itself() {
        let mut fixture = Fixture::new().await;
        fixture.server.require_token("hf_secret");

        let (outcome, _) = fixture.fetch().await;
        let message = outcome.unwrap_err().to_string();
        assert!(
            message.contains("gated or private") && message.contains("hf auth login") && message.contains("huggingface.co/mlx-community/Tiny-4bit"),
            "{message}"
        );
        assert!(fixture.listed().is_empty());

        fixture.fetcher.token = Some("hf_wrong".into());
        let (outcome, _) = fixture.fetch().await;
        let message = outcome.unwrap_err().to_string();
        assert!(message.contains("accept its terms") && !message.contains("hf_wrong"), "{message}");

        fixture.fetcher.token = Some("hf_secret".into());
        let (outcome, _) = fixture.fetch().await;
        outcome.unwrap();
        assert_eq!(fixture.server.requests().last().unwrap().authorization.as_deref(), Some("Bearer hf_secret"));
    }

    #[tokio::test]
    async fn the_token_goes_to_the_hub_and_not_where_the_hub_redirects() {
        // Large files are served by a CDN on another host, which must never see the token.
        let mut fixture = Fixture::new().await;
        let cdn = Server::start().await;
        cdn.serve("/store/weights", &weights(), "not-a-blob-name");
        fixture.server.require_token("hf_secret");
        fixture.server.redirect(&Fixture::weights_url(), &format!("{}/store/weights", cdn.url));
        fixture.fetcher.token = Some("hf_secret".into());
        std::fs::create_dir_all(fixture.partial_weights().parent().unwrap()).unwrap();
        std::fs::write(fixture.partial_weights(), &weights()[..100_000]).unwrap();

        fixture.fetch().await.0.unwrap();
        let at_cdn = cdn.requests();
        assert_eq!(at_cdn.len(), 1);
        assert_eq!(at_cdn[0].authorization, None);
        assert_eq!(at_cdn[0].range.as_deref(), Some("bytes=100000-"), "the range survives the redirect");
        assert_eq!(std::fs::read(fixture.weights_blob()).unwrap(), weights());
    }

    #[tokio::test]
    async fn a_file_that_fails_its_checksum_is_discarded() {
        let fixture = Fixture::new().await;
        fixture.server.trouble(&Fixture::weights_url(), Trouble::Corrupt);

        let (outcome, _) = fixture.fetch().await;
        let message = outcome.unwrap_err().to_string();
        assert!(message.contains("model.safetensors did not match its checksum"), "{message}");
        assert!(!fixture.partial_weights().exists() && !fixture.weights_blob().exists());
        assert!(fixture.listed().is_empty(), "nothing is linked when a file is bad");
        assert!(!fixture.layout().repo_dir(REPO).join("refs").exists());

        // A damaged small file is caught by its git blob id.
        let fixture = Fixture::new().await;
        fixture.server.trouble(&format!("/{REPO}/resolve/{COMMIT}/tokenizer.json"), Trouble::Corrupt);
        let (outcome, _) = fixture.fetch().await;
        assert!(outcome.unwrap_err().to_string().contains("tokenizer.json arrived damaged"));
        assert!(fixture.listed().is_empty());
    }

    #[tokio::test]
    async fn a_partial_file_that_cannot_be_continued_is_started_over() {
        // Longer than the file: not a prefix of it.
        let fixture = Fixture::new().await;
        std::fs::create_dir_all(fixture.partial_weights().parent().unwrap()).unwrap();
        std::fs::write(fixture.partial_weights(), vec![1u8; weights().len() + 10]).unwrap();
        fixture.fetch().await.0.unwrap();
        assert_eq!(fixture.server.requests_for(&Fixture::weights_url())[0].range, None);

        // A server that ignores the range and sends everything.
        let fixture = Fixture::new().await;
        std::fs::create_dir_all(fixture.partial_weights().parent().unwrap()).unwrap();
        std::fs::write(fixture.partial_weights(), &weights()[..50_000]).unwrap();
        fixture.server.trouble(&Fixture::weights_url(), Trouble::IgnoreRange);
        let (outcome, seen) = fixture.fetch().await;
        outcome.unwrap();
        assert_eq!(std::fs::read(fixture.weights_blob()).unwrap(), weights());
        let total: u64 = fixture.repo.files.iter().filter(|file| file.path != "README.md").map(|file| file.size).sum();
        assert_eq!(seen.last(), Some(&Progress::Bytes { done: total, total }));

        // The same bytes as the file, but as many: nothing to ask for, only to verify.
        let fixture = Fixture::new().await;
        std::fs::create_dir_all(fixture.partial_weights().parent().unwrap()).unwrap();
        std::fs::write(fixture.partial_weights(), weights()).unwrap();
        fixture.fetch().await.0.unwrap();
        assert!(fixture.server.requests_for(&Fixture::weights_url()).is_empty());
    }

    #[tokio::test]
    async fn a_new_commit_reuses_blobs_and_moves_main() {
        let mut fixture = Fixture::new().await;
        fixture.fetch().await.0.unwrap();
        let before = fixture.server.requests_for(&Fixture::weights_url()).len();

        // The same weights under a new commit with a changed config.
        let newer = "b".repeat(40);
        let config = br#"{"model_type": "llama", "eos_token_id": 2, "quantization": {"group_size": 64, "bits": 4}}"#;
        for file in &fixture.repo.files {
            let bytes = match file.path.as_str() {
                "config.json" => config.to_vec(),
                "model.safetensors" => weights(),
                path => std::fs::read(fixture.layout().snapshot_dir(REPO, COMMIT).join(path)).unwrap_or_else(|_| b"# a model".to_vec()),
            };
            fixture.server.serve(&format!("/{REPO}/resolve/{newer}/{}", file.path), &bytes, &git_id(&bytes));
        }
        fixture.repo.sha = newer.clone();
        fixture.repo.files.iter_mut().find(|file| file.path == "config.json").unwrap().size = config.len() as u64;
        fixture.fetch().await.0.unwrap();

        assert_eq!(
            fixture.server.requests().iter().filter(|request| request.path.ends_with("model.safetensors")).count(),
            before,
            "weights not fetched twice"
        );
        assert_eq!(std::fs::read_to_string(fixture.layout().repo_dir(REPO).join("refs/main")).unwrap(), newer);
        let listed = fixture.listed();
        assert_eq!((listed[0].revision.as_str(), &listed[0].health), (newer.as_str(), &Health::Ok));
        assert!(fixture.layout().snapshot_dir(REPO, COMMIT).join("config.json").exists(), "the old snapshot is left for the health check to offer");
    }

    #[tokio::test]
    async fn refuses_what_it_should_not_write() {
        let mut fixture = Fixture::new().await;
        fixture.repo.files.push(HfFile { path: "../../escape.json".into(), size: 2, sha256: String::new() });
        let message = fixture.fetch().await.0.unwrap_err().to_string();
        assert!(message.contains("unusable path"), "{message}");
        assert!(!fixture.layout().root().exists(), "nothing is created before the plan is checked");

        let mut fixture = Fixture::new().await;
        fixture.repo.files.retain(|file| file.path != "model.safetensors");
        assert!(fixture.fetch().await.0.unwrap_err().to_string().contains("no MLX weights"));

        let mut fixture = Fixture::new().await;
        fixture.repo.sha = "main".into();
        assert!(fixture.fetch().await.0.is_err());

        // A file that has gone from the Hub since the list was made.
        let mut fixture = Fixture::new().await;
        fixture.repo.files.push(HfFile { path: "tokenizer.model".into(), size: 2, sha256: String::new() });
        let message = fixture.fetch().await.0.unwrap_err().to_string();
        assert_eq!(message, "tokenizer.model is no longer in mlx-community/Tiny-4bit");
        assert!(fixture.listed().is_empty());
    }

    #[test]
    fn etags_and_ranges() {
        assert_eq!(normalize_etag("\"95e3730d\""), "95e3730d");
        assert_eq!(normalize_etag("W/\"95e3730d\""), "95e3730d");
        assert_eq!(git_id(b"hello\n"), "ce013625030ba8dba906f756967f9e9ca394464a");
    }
}
