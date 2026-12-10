//! The download queue: one list of jobs for every runtime, a few running at a
//! time. The queue is plain data owned by whoever drives it (the TUI's loop or
//! the `get` command); the downloads themselves run as tasks that report back
//! through a sink, and `handle` applies what they report.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};

use llmpull_core::{Build, Error, Progress, Provider, Runtime};
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

/// How far back the speed of a download is averaged.
const SPEED_WINDOW: Duration = Duration::from_secs(6);
pub const MAX_CONCURRENCY: usize = 4;

#[derive(Clone, Debug, PartialEq)]
pub enum JobStatus {
    Waiting,
    Active,
    Stopped,
    Done,
    Failed(String),
}

impl JobStatus {
    pub fn is_finished(&self) -> bool {
        matches!(self, JobStatus::Done)
    }

    pub fn is_unfinished(&self) -> bool {
        !matches!(self, JobStatus::Done)
    }
}

pub struct Job {
    pub id: u64,
    pub build: Build,
    pub status: JobStatus,
    pub done: u64,
    pub total: u64,
    /// What the runtime says it is doing when that isn't downloading ('verifying').
    pub activity: String,
    /// Bytes per second over the last few seconds.
    pub speed: f64,
    samples: VecDeque<(Instant, u64)>,
    cancel: Option<CancellationToken>,
    /// Counts the times this job was started, so reports from an earlier run are ignored.
    run: u64,
    /// A task for this job is still running (it may be winding down after a stop).
    busy: bool,
}

/// What a build is called away from its model's own list of builds. An
/// Ollama build's name is only its tag ('12b'), so there it is the full reference.
pub fn title(build: &Build) -> &str {
    if build.runtime == Runtime::Ollama || build.name.is_empty() { &build.reference } else { &build.name }
}

impl Job {
    pub fn title(&self) -> &str {
        title(&self.build)
    }

    pub fn size(&self) -> u64 {
        if self.total > 0 { self.total } else { self.build.size_bytes }
    }

    pub fn fraction(&self) -> f64 {
        match self.status {
            JobStatus::Done => 1.0,
            _ if self.size() == 0 => 0.0,
            _ => (self.done as f64 / self.size() as f64).clamp(0.0, 1.0),
        }
    }

    pub fn remaining(&self) -> u64 {
        match self.status {
            JobStatus::Done | JobStatus::Failed(_) => 0,
            _ => self.size().saturating_sub(self.done),
        }
    }

    /// Seconds left at the current speed.
    pub fn eta(&self) -> Option<f64> {
        (self.status == JobStatus::Active && self.speed > 1.0).then(|| self.remaining() as f64 / self.speed)
    }

    fn measure(&mut self, now: Instant) {
        if self.status != JobStatus::Active {
            self.speed = 0.0;
            self.samples.clear();
            return;
        }
        self.samples.push_back((now, self.done));
        while self.samples.front().is_some_and(|(at, _)| now.duration_since(*at) > SPEED_WINDOW) {
            self.samples.pop_front();
        }
        if let (Some((first_at, first)), Some((last_at, last))) = (self.samples.front(), self.samples.back()) {
            let seconds = last_at.duration_since(*first_at).as_secs_f64();
            self.speed = if seconds >= 0.5 { last.saturating_sub(*first) as f64 / seconds } else { self.speed };
        }
    }
}

/// What a download task reports.
pub enum QueueEvent {
    Progress { id: u64, run: u64, progress: Progress },
    Ended { id: u64, run: u64, result: Result<(), Error> },
}

/// A job as it is kept between sessions.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SavedJob {
    pub build: Build,
    /// 'waiting', 'stopped' or 'failed'.
    pub status: String,
    #[serde(default)]
    pub error: String,
}

type Sink = Arc<dyn Fn(QueueEvent) + Send + Sync>;

pub struct Queue {
    pub jobs: Vec<Job>,
    pub concurrency: usize,
    providers: HashMap<Runtime, Arc<dyn Provider>>,
    sink: Sink,
    next_id: u64,
}

impl Queue {
    pub fn new(providers: &[Arc<dyn Provider>], concurrency: usize, sink: impl Fn(QueueEvent) + Send + Sync + 'static) -> Queue {
        Queue {
            jobs: Vec::new(),
            concurrency: concurrency.clamp(1, MAX_CONCURRENCY),
            providers: providers.iter().map(|p| (p.runtime(), p.clone())).collect(),
            sink: Arc::new(sink),
            next_id: 1,
        }
    }

    pub fn get(&self, id: u64) -> Option<&Job> {
        self.jobs.iter().find(|j| j.id == id)
    }

    fn position(&self, id: u64) -> Option<usize> {
        self.jobs.iter().position(|j| j.id == id)
    }

    /// The job downloading this build, if it is in the queue.
    pub fn find(&self, build_key: &str) -> Option<&Job> {
        self.jobs.iter().find(|j| j.build.key() == build_key)
    }

    pub fn count(&self, status: &JobStatus) -> usize {
        self.jobs.iter().filter(|j| std::mem::discriminant(&j.status) == std::mem::discriminant(status)).count()
    }

    pub fn active(&self) -> usize {
        self.count(&JobStatus::Active)
    }

    pub fn unfinished(&self) -> usize {
        self.jobs.iter().filter(|j| j.status.is_unfinished()).count()
    }

    pub fn speed(&self) -> f64 {
        self.jobs.iter().map(|j| j.speed).sum()
    }

    /// Bytes still to fetch for everything downloading or waiting.
    pub fn remaining(&self) -> u64 {
        self.jobs.iter().filter(|j| matches!(j.status, JobStatus::Active | JobStatus::Waiting)).map(Job::remaining).sum()
    }

    pub fn eta(&self) -> Option<f64> {
        let speed = self.speed();
        (speed > 1.0 && self.active() > 0).then(|| self.remaining() as f64 / speed)
    }

    /// Add a build to the end of the queue, waiting. Returns its job and whether it
    /// was added: a build already queued is not added twice, and a finished or
    /// failed one is queued again.
    pub fn add(&mut self, build: Build) -> (u64, bool) {
        let key = build.key();
        if let Some(index) = self.jobs.iter().position(|j| j.build.key() == key) {
            let job = &mut self.jobs[index];
            if matches!(job.status, JobStatus::Done | JobStatus::Failed(_)) {
                job.status = JobStatus::Waiting;
                job.done = 0;
                job.activity.clear();
                let id = job.id;
                self.pump();
                return (id, true);
            }
            return (job.id, false);
        }
        let id = self.push(build, JobStatus::Waiting);
        self.pump();
        (id, true)
    }

    fn push(&mut self, build: Build, status: JobStatus) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.jobs.push(Job {
            id,
            total: build.size_bytes,
            build,
            status,
            done: 0,
            activity: String::new(),
            speed: 0.0,
            samples: VecDeque::new(),
            cancel: None,
            run: 0,
            busy: false,
        });
        id
    }

    /// Whether the job's runtime keeps a stopped download's data.
    pub fn resumes(&self, job: &Job) -> bool {
        self.providers.get(&job.build.runtime).is_some_and(|p| p.caps().resumes)
    }

    fn halt(&mut self, index: usize, status: JobStatus) {
        let resumes = self.resumes(&self.jobs[index]);
        let job = &mut self.jobs[index];
        if let Some(cancel) = job.cancel.take() {
            cancel.cancel();
        }
        if !resumes {
            // The runtime throws away what it had; the next start is from the beginning.
            job.done = 0;
        }
        job.status = status;
        job.speed = 0.0;
        job.activity.clear();
    }

    pub fn stop(&mut self, id: u64) {
        if let Some(index) = self.position(id)
            && matches!(self.jobs[index].status, JobStatus::Active | JobStatus::Waiting) {
                self.halt(index, JobStatus::Stopped);
                self.pump();
            }
    }

    pub fn start(&mut self, id: u64) {
        if let Some(index) = self.position(id)
            && matches!(self.jobs[index].status, JobStatus::Stopped | JobStatus::Failed(_)) {
                self.jobs[index].status = JobStatus::Waiting;
                self.pump();
            }
    }

    /// Stop what is running or waiting; start what is stopped or failed.
    pub fn toggle(&mut self, id: u64) {
        match self.get(id).map(|j| j.status.clone()) {
            Some(JobStatus::Active | JobStatus::Waiting) => self.stop(id),
            Some(JobStatus::Stopped | JobStatus::Failed(_)) => self.start(id),
            _ => {}
        }
    }

    pub fn stop_all(&mut self) -> usize {
        let ids: Vec<usize> = (0..self.jobs.len()).filter(|i| matches!(self.jobs[*i].status, JobStatus::Active | JobStatus::Waiting)).collect();
        for index in &ids {
            self.halt(*index, JobStatus::Stopped);
        }
        ids.len()
    }

    pub fn start_all(&mut self) -> usize {
        let mut started = 0;
        for job in &mut self.jobs {
            if matches!(job.status, JobStatus::Stopped | JobStatus::Failed(_)) {
                job.status = JobStatus::Waiting;
                started += 1;
            }
        }
        self.pump();
        started
    }

    pub fn remove(&mut self, id: u64) {
        if let Some(index) = self.position(id) {
            if let Some(cancel) = self.jobs[index].cancel.take() {
                cancel.cancel();
            }
            self.jobs.remove(index);
            self.pump();
        }
    }

    /// Move a job earlier (negative) or later in the queue. Returns whether it moved.
    pub fn shift(&mut self, id: u64, delta: isize) -> bool {
        let Some(index) = self.position(id) else { return false };
        let target = index as isize + delta;
        if target < 0 || target >= self.jobs.len() as isize {
            return false;
        }
        self.jobs.swap(index, target as usize);
        true
    }

    pub fn clear_finished(&mut self) -> usize {
        let before = self.jobs.len();
        self.jobs.retain(|j| !j.status.is_finished());
        before - self.jobs.len()
    }

    pub fn set_concurrency(&mut self, value: usize) -> usize {
        self.concurrency = value.clamp(1, MAX_CONCURRENCY);
        self.pump();
        self.concurrency
    }

    /// Start waiting jobs, in order, while there is room.
    pub fn pump(&mut self) {
        loop {
            // A job still winding down after a stop keeps its place taken until it reports.
            let running = self.jobs.iter().filter(|j| j.status == JobStatus::Active || j.busy).count();
            if running >= self.concurrency {
                return;
            }
            let Some(index) = self.jobs.iter().position(|j| j.status == JobStatus::Waiting && !j.busy) else { return };
            self.launch(index);
        }
    }

    fn launch(&mut self, index: usize) {
        let provider = self.providers.get(&self.jobs[index].build.runtime).cloned();
        let job = &mut self.jobs[index];
        job.run += 1;
        job.status = JobStatus::Active;
        job.busy = true;
        job.samples.clear();
        job.activity.clear();
        let cancel = CancellationToken::new();
        job.cancel = Some(cancel.clone());

        let (id, run, build, sink) = (job.id, job.run, job.build.clone(), self.sink.clone());
        tokio::spawn(async move {
            let Some(provider) = provider else {
                sink(QueueEvent::Ended { id, run, result: Err(Error::other("no such runtime")) });
                return;
            };
            let (tx, mut rx) = mpsc::channel(64);
            let forward = {
                let sink = sink.clone();
                tokio::spawn(async move {
                    while let Some(progress) = rx.recv().await {
                        sink(QueueEvent::Progress { id, run, progress });
                    }
                })
            };
            let result = provider.download(&build, tx, cancel).await;
            // Everything it reported is delivered before the end is.
            let _ = forward.await;
            sink(QueueEvent::Ended { id, run, result });
        });
    }

    /// Apply what a download task reported. Returns the job's id when it just finished.
    pub fn handle(&mut self, event: QueueEvent) -> Option<u64> {
        match event {
            QueueEvent::Progress { id, run, progress } => {
                let job = self.jobs.iter_mut().find(|j| j.id == id && j.run == run && j.status == JobStatus::Active)?;
                match progress {
                    Progress::Bytes { done, total } => {
                        job.done = done;
                        if total > 0 {
                            job.total = total;
                        }
                        job.activity.clear();
                    }
                    Progress::Status(text) => job.activity = text,
                }
                None
            }
            QueueEvent::Ended { id, run, result } => {
                let mut finished = None;
                if let Some(job) = self.jobs.iter_mut().find(|j| j.id == id && j.run == run) {
                    job.busy = false;
                    job.cancel = None;
                    job.speed = 0.0;
                    // A job stopped by the user has its status already; only a run still active ends here.
                    if job.status == JobStatus::Active {
                        match result {
                            Ok(()) => {
                                job.status = JobStatus::Done;
                                job.done = job.size();
                                job.activity.clear();
                                finished = Some(id);
                            }
                            Err(Error::Cancelled) => job.status = JobStatus::Stopped,
                            Err(error) => job.status = JobStatus::Failed(error.to_string()),
                        }
                    }
                }
                self.pump();
                finished
            }
        }
    }

    /// Work out speeds. Call about once a second.
    pub fn measure(&mut self) {
        let now = Instant::now();
        for job in &mut self.jobs {
            job.measure(now);
        }
    }

    /// What to keep for next time: everything not finished.
    pub fn snapshot(&self) -> Vec<SavedJob> {
        self.jobs
            .iter()
            .filter_map(|job| {
                let (status, error) = match &job.status {
                    JobStatus::Done => return None,
                    JobStatus::Failed(error) => ("failed", error.clone()),
                    JobStatus::Stopped => ("stopped", String::new()),
                    JobStatus::Waiting | JobStatus::Active => ("waiting", String::new()),
                };
                Some(SavedJob { build: job.build.clone(), status: status.into(), error })
            })
            .collect()
    }

    /// Bring back saved jobs, stopped: nothing downloads until the user says so.
    pub fn restore(&mut self, saved: Vec<SavedJob>) -> usize {
        let mut restored = 0;
        for entry in saved {
            if self.find(&entry.build.key()).is_some() || !self.providers.contains_key(&entry.build.runtime) {
                continue;
            }
            let status = if entry.status == "failed" { JobStatus::Failed(entry.error) } else { JobStatus::Stopped };
            self.push(entry.build, status);
            restored += 1;
        }
        restored
    }

    /// Jobs whose task is still running, including ones winding down after a stop.
    pub fn busy(&self) -> usize {
        self.jobs.iter().filter(|j| j.busy).count()
    }

    /// Apply a report without starting anything new: for the moments after `shutdown`.
    pub fn handle_quietly(&mut self, event: QueueEvent) {
        if let QueueEvent::Ended { id, run, .. } = event
            && let Some(job) = self.jobs.iter_mut().find(|j| j.id == id && j.run == run) {
                job.busy = false;
            }
    }

    /// Stop everything, for quitting. The runtimes are told; nothing waits for them.
    pub fn shutdown(&mut self) {
        for job in &mut self.jobs {
            if let Some(cancel) = job.cancel.take() {
                cancel.cancel();
            }
            if matches!(job.status, JobStatus::Active | JobStatus::Waiting) {
                job.status = JobStatus::Stopped;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::demo;
    use llmpull_core::Format;
    use tokio::sync::mpsc::UnboundedReceiver;

    fn build(runtime: Runtime, name: &str) -> Build {
        let mut build = Build::new(runtime, name, Format::Mlx);
        build.size_bytes = 4_000_000;
        build
    }

    fn queue(concurrency: usize, download_time: Duration) -> (Queue, UnboundedReceiver<QueueEvent>) {
        let (tx, rx) = mpsc::unbounded_channel();
        let queue = Queue::new(&demo::providers(download_time), concurrency, move |event| {
            let _ = tx.send(event);
        });
        (queue, rx)
    }

    /// Apply reports until nothing is running or waiting.
    async fn drain(queue: &mut Queue, rx: &mut UnboundedReceiver<QueueEvent>) {
        while queue.busy() > 0 || queue.count(&JobStatus::Waiting) > 0 {
            let event = tokio::time::timeout(Duration::from_secs(5), rx.recv()).await.expect("a report").expect("open channel");
            queue.handle(event);
        }
    }

    #[tokio::test]
    async fn runs_in_order_up_to_the_limit() {
        let (mut queue, mut rx) = queue(1, Duration::from_millis(40));
        let (first, added) = queue.add(build(Runtime::Ollama, "a:1"));
        assert!(added);
        let (second, _) = queue.add(build(Runtime::LmStudio, "org/b"));
        assert_eq!(queue.add(build(Runtime::Ollama, "A:1")), (first, false), "the same build is not queued twice");
        assert_eq!(queue.get(first).map(|j| j.status.clone()), Some(JobStatus::Active));
        assert_eq!(queue.get(second).map(|j| j.status.clone()), Some(JobStatus::Waiting));
        drain(&mut queue, &mut rx).await;
        assert!(queue.jobs.iter().all(|j| j.status == JobStatus::Done && j.fraction() == 1.0));
        assert_eq!(queue.clear_finished(), 2);
    }

    #[tokio::test]
    async fn a_stopped_download_keeps_its_progress_only_where_the_runtime_resumes() {
        let (mut queue, mut rx) = queue(2, Duration::from_secs(2));
        let (resuming, _) = queue.add(build(Runtime::Ollama, "a:1"));
        let (restarting, _) = queue.add(build(Runtime::LmStudio, "org/b"));
        // Let both report some progress.
        while queue.jobs.iter().any(|j| j.done == 0) {
            let event = tokio::time::timeout(Duration::from_secs(5), rx.recv()).await.expect("a report").expect("open channel");
            queue.handle(event);
        }
        queue.stop(resuming);
        queue.stop(restarting);
        assert!(queue.get(resuming).is_some_and(|j| j.status == JobStatus::Stopped && j.done > 0));
        assert!(queue.get(restarting).is_some_and(|j| j.status == JobStatus::Stopped && j.done == 0));
        drain(&mut queue, &mut rx).await;
        assert_eq!(queue.busy(), 0);
        assert_eq!(queue.count(&JobStatus::Stopped), 2, "a stop is not reported as a failure");
    }

    #[tokio::test]
    async fn unfinished_jobs_come_back_stopped() {
        let (mut queue, mut rx) = queue(1, Duration::from_secs(5));
        queue.add(build(Runtime::Ollama, "a:1"));
        queue.add(build(Runtime::HfCache, "org/b"));
        let saved = queue.snapshot();
        assert_eq!(saved.iter().map(|j| j.status.as_str()).collect::<Vec<_>>(), ["waiting", "waiting"]);
        queue.shutdown();
        drain(&mut queue, &mut rx).await;

        let (mut again, _rx) = queue_pair();
        assert_eq!(again.restore(saved.clone()), 2);
        assert_eq!(again.restore(saved), 0, "nothing is restored twice");
        assert_eq!(again.count(&JobStatus::Stopped), 2);
        assert_eq!(again.active(), 0, "nothing downloads until asked");
        assert_eq!(again.start_all(), 2);
        assert_eq!(again.active(), 1);
        again.shutdown();
    }

    fn queue_pair() -> (Queue, UnboundedReceiver<QueueEvent>) {
        queue(1, Duration::from_secs(5))
    }

    #[tokio::test]
    async fn reordering_and_removing() {
        let (mut queue, mut rx) = queue(1, Duration::from_secs(5));
        let (first, _) = queue.add(build(Runtime::Ollama, "a:1"));
        let (second, _) = queue.add(build(Runtime::Ollama, "b:1"));
        let (third, _) = queue.add(build(Runtime::Ollama, "c:1"));
        assert!(queue.shift(third, -1));
        assert!(!queue.shift(first, -1));
        assert_eq!(queue.jobs.iter().map(|j| j.id).collect::<Vec<_>>(), [first, third, second]);
        // Removing the running one lets the next in line start at once.
        queue.remove(first);
        assert_eq!(queue.get(third).map(|j| j.status.clone()), Some(JobStatus::Active));
        assert_eq!(queue.jobs.len(), 2);
        // What the removed job's task still reports is for nobody.
        let event = tokio::time::timeout(Duration::from_secs(5), rx.recv()).await.expect("a report").expect("open channel");
        assert_eq!(queue.handle(event), None);
        queue.shutdown();
    }
}
