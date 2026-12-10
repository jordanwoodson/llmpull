//! The TUI's state and everything that changes it. Drawing is in `ui.rs`.
//!
//! Each runtime has a tab of its own, holding everything about that runtime:
//! what it has installed, the places it can get models from, and its health.
//! The download queue is the one thing they share, in a tab after them.
//!
//! One loop owns the state. Anything slow (asking a runtime, a web site, a
//! download) runs as a task that sends an `Event` back, so the screen never
//! waits on the network.

use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::sync::Arc;
use std::time::{Duration, Instant};

use llmpull_core::hardware::Memory;
use llmpull_core::*;
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::widgets::TableState;
use tokio::sync::mpsc::UnboundedSender;

use crate::families::{self, Family, pick_best};
use crate::queue::{JobStatus, MAX_CONCURRENCY, Queue, QueueEvent};
use crate::state;

/// How long a message stays in the footer.
const TOAST_TIME: Duration = Duration::from_secs(7);
/// Ticks per second.
pub const TICKS: u64 = 4;
/// Ticks without a key before a site is asked for the search being typed.
const TYPING_PAUSE: u64 = 2;

pub enum Event {
    Key(KeyEvent),
    Resize,
    Tick,
    Status(Runtime, Status),
    Info(Runtime, Vec<(String, String)>),
    Installed(Runtime, Result<Vec<Installed>>),
    Catalog(Runtime, Result<Vec<ModelCard>>),
    Remote { runtime: Runtime, scope: Scope, request: u64, result: Result<Vec<ModelCard>> },
    Builds { runtime: Runtime, request: u64, result: Result<Vec<Build>> },
    Queue(QueueEvent),
    Updates(Runtime, Result<Vec<(String, UpdateState)>>),
    Doctor(Runtime, Result<Vec<Finding>>),
    /// An action the user asked for has finished; the text says how it went.
    Done { outcome: Result<String>, refresh: bool, recheck: bool },
    /// An installed model's newer build was found and can be queued.
    Resolved(Result<Build>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tab {
    Runtime(Runtime),
    Downloads,
}

impl Tab {
    pub const ALL: [Tab; 4] = [Tab::Runtime(Runtime::LmStudio), Tab::Runtime(Runtime::Ollama), Tab::Runtime(Runtime::HfCache), Tab::Downloads];

    pub fn label(self) -> &'static str {
        match self {
            Tab::Runtime(runtime) => runtime.label(),
            Tab::Downloads => "Downloads",
        }
    }

}

/// A place a runtime can get models from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Scope {
    /// The runtime's own curated list: LM Studio's catalog, Ollama's library.
    Catalog,
    /// User uploads on ollama.com.
    Community,
    HuggingFace,
}

/// One part of a runtime's tab.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Section {
    Installed,
    Browse(Scope),
    Health,
}

impl Section {
    /// A runtime's sections, in the order they are shown.
    pub fn of(runtime: Runtime) -> &'static [Section] {
        use Section::*;
        match runtime {
            Runtime::LmStudio => &[Installed, Browse(Scope::Catalog), Browse(Scope::HuggingFace), Health],
            Runtime::Ollama => &[Installed, Browse(Scope::Catalog), Browse(Scope::Community), Browse(Scope::HuggingFace), Health],
            Runtime::HfCache => &[Installed, Browse(Scope::HuggingFace), Health],
        }
    }

    pub fn label(self, runtime: Runtime) -> &'static str {
        match self {
            Section::Installed => "Installed",
            Section::Browse(Scope::Catalog) if runtime == Runtime::Ollama => "Library",
            Section::Browse(Scope::Catalog) => "Catalog",
            Section::Browse(Scope::Community) => "Community",
            Section::Browse(Scope::HuggingFace) => "Hugging Face",
            Section::Health => "Health",
        }
    }
}

/// The formats a runtime can take from a Hugging Face repository.
pub fn hub_formats(runtime: Runtime) -> &'static [Format] {
    match runtime {
        Runtime::LmStudio => &[Format::Mlx, Format::Gguf],
        Runtime::Ollama => &[Format::Gguf],
        Runtime::HfCache => &[Format::Mlx],
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InstalledSort {
    Name,
    Size,
    Modified,
}

impl InstalledSort {
    pub const ALL: [InstalledSort; 3] = [InstalledSort::Name, InstalledSort::Size, InstalledSort::Modified];

    pub fn label(self) -> &'static str {
        match self {
            InstalledSort::Name => "name",
            InstalledSort::Size => "largest",
            InstalledSort::Modified => "newest",
        }
    }

    fn parse(text: &str) -> InstalledSort {
        InstalledSort::ALL.into_iter().find(|s| s.label().eq_ignore_ascii_case(text)).unwrap_or(InstalledSort::Name)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BrowseSort {
    Popular,
    Updated,
    Name,
}

impl BrowseSort {
    pub const ALL: [BrowseSort; 3] = [BrowseSort::Popular, BrowseSort::Updated, BrowseSort::Name];

    pub fn label(self) -> &'static str {
        match self {
            BrowseSort::Popular => "most downloaded",
            BrowseSort::Updated => "recently updated",
            BrowseSort::Name => "name",
        }
    }

    fn parse(text: &str) -> BrowseSort {
        BrowseSort::ALL.into_iter().find(|s| s.label().eq_ignore_ascii_case(text)).unwrap_or(BrowseSort::Popular)
    }
}

/// The one after `current` in `all`, going round.
fn next<T: Copy + PartialEq>(all: &[T], current: T) -> T {
    let index = all.iter().position(|item| *item == current).unwrap_or(0);
    all[(index + 1) % all.len()]
}

/// A line of text being typed. The cursor is always at the end.
#[derive(Clone, Debug, Default)]
pub struct Input {
    pub text: String,
}

impl Input {
    /// Returns whether the text changed.
    fn key(&mut self, key: KeyEvent) -> bool {
        match key.code {
            KeyCode::Char('u') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                let changed = !self.text.is_empty();
                self.text.clear();
                changed
            }
            KeyCode::Char('w') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                let trimmed = self.text.trim_end();
                let cut = trimmed.rfind(' ').map(|i| i + 1).unwrap_or(0);
                self.text.truncate(cut);
                true
            }
            KeyCode::Char(c) if !key.modifiers.intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) => {
                self.text.push(c);
                true
            }
            KeyCode::Backspace => self.text.pop().is_some(),
            _ => false,
        }
    }
}

/// The builds of the model opened in a catalog.
pub struct Pane {
    pub family: Family,
    request: u64,
    /// Answers still awaited.
    pub pending: usize,
    pub builds: Vec<Build>,
    pub errors: Vec<String>,
    /// Indexes into `builds` that pass the filter, in display order.
    pub rows: Vec<usize>,
    pub state: TableState,
    pub filter: Input,
    /// Key of the build llmpull would pick for this Mac.
    pub pick: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Focus {
    List,
    Builds,
}

/// Which line of text is being typed into, if any. Always one of the tab on screen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Editing {
    /// The filter of the installed models.
    Filter,
    /// The search of the catalogs.
    Query,
    /// The filter of the opened model's builds.
    Builds,
}

/// Everything one runtime's tab shows.
pub struct View {
    pub runtime: Runtime,
    pub section: Section,

    /// The installed models shown, filtered and sorted.
    pub installed: Vec<Installed>,
    pub installed_state: TableState,
    pub filter: Input,

    /// One search for all of the runtime's catalogs.
    pub query: Input,
    pub catalog: Vec<ModelCard>,
    pub catalog_pending: bool,
    pub catalog_error: Option<String>,
    pub remote: HashMap<Scope, Vec<ModelCard>>,
    /// The search each remote scope's results are for.
    remote_query: HashMap<Scope, String>,
    /// The tick at which the search of a site was last typed into, until the site is asked.
    typed: Option<u64>,
    remote_pending: HashMap<Scope, usize>,
    pub remote_errors: HashMap<Scope, String>,
    remote_request: HashMap<Scope, u64>,
    /// The models of the section on screen, filtered and sorted.
    pub models: Vec<Family>,
    pub models_state: TableState,
    pub focus: Focus,
    pub pane: Option<Pane>,
    builds_cache: HashMap<String, Vec<Build>>,
    builds_request: u64,

    pub health_state: TableState,
}

impl View {
    fn new(runtime: Runtime) -> View {
        View {
            runtime,
            section: Section::Installed,
            installed: Vec::new(),
            installed_state: TableState::default(),
            filter: Input::default(),
            query: Input::default(),
            catalog: Vec::new(),
            catalog_pending: false,
            catalog_error: None,
            remote: HashMap::new(),
            remote_query: HashMap::new(),
            typed: None,
            remote_pending: HashMap::new(),
            remote_errors: HashMap::new(),
            remote_request: HashMap::new(),
            models: Vec::new(),
            models_state: TableState::default(),
            focus: Focus::List,
            pane: None,
            builds_cache: HashMap::new(),
            builds_request: 0,
            health_state: TableState::default(),
        }
    }

    pub fn selected_installed(&self) -> Option<&Installed> {
        self.installed_state.selected().and_then(|i| self.installed.get(i))
    }

    pub fn selected_model(&self) -> Option<&Family> {
        self.models_state.selected().and_then(|i| self.models.get(i))
    }

    pub fn selected_build(&self) -> Option<&Build> {
        let pane = self.pane.as_ref()?;
        pane.rows.get(pane.state.selected()?).and_then(|i| pane.builds.get(*i))
    }

    /// Whether the list of the section on screen is still being fetched.
    pub fn loading(&self) -> bool {
        match self.section {
            Section::Browse(Scope::Catalog) => self.catalog_pending,
            Section::Browse(scope) => self.remote_pending.get(&scope).copied().unwrap_or(0) > 0,
            _ => false,
        }
    }

    /// Whether the site on screen has yet to be asked for what the search now says.
    pub fn stale(&self) -> bool {
        match self.section {
            Section::Browse(scope) if scope != Scope::Catalog => self.remote_query.get(&scope).map(String::as_str) != Some(self.query.text.trim()),
            _ => false,
        }
    }

    /// The builds seen for a model the last time it was opened, if it was.
    pub fn known_builds(&self, family: &Family) -> &[Build] {
        self.builds_cache.get(&family.key).map(Vec::as_slice).unwrap_or_default()
    }
}

pub enum Action {
    Delete(Installed),
    Fix(Finding),
    FixAll(Runtime),
    Quit,
}

pub enum Modal {
    Confirm { title: String, lines: Vec<String>, danger: bool, action: Action },
    /// Asking for a context length to load a model with.
    Context { item: Installed, input: Input },
    /// The keys, scrolled down by this many lines where the screen is too short for them.
    Help(u16),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    Info,
    Good,
    Warn,
    Bad,
}

pub struct Toast {
    pub text: String,
    pub level: Level,
    at: Instant,
}

pub struct App {
    pub ctx: Context,
    pub providers: Vec<Arc<dyn Provider>>,
    tx: UnboundedSender<Event>,
    pub tab: Tab,
    /// The runtime whose tab was last on screen: where the app opens next time.
    home: Runtime,
    pub quit: bool,
    pub ticks: u64,
    pub memory: Memory,
    /// One per runtime, in `Runtime::ALL` order.
    views: [View; 3],
    pub statuses: HashMap<Runtime, Status>,
    pub infos: HashMap<Runtime, Vec<(String, String)>>,
    pub installed: HashMap<Runtime, Vec<Installed>>,
    pub installed_errors: HashMap<Runtime, String>,
    /// `Build::key()` of everything installed, for marking builds.
    installed_keys: HashSet<String>,
    /// By `Installed::key()`.
    pub updates: HashMap<String, UpdateState>,
    updates_checked: HashSet<Runtime>,
    pub installed_sort: InstalledSort,
    pub browse_sort: BrowseSort,
    pub queue: Queue,
    pub downloads_state: TableState,
    /// Of every runtime, worst first.
    findings: Vec<Finding>,
    pub doctor_pending: usize,
    pub doctor_errors: Vec<(Runtime, String)>,
    pub doctor_ran: bool,
    pub modal: Option<Modal>,
    pub editing: Option<Editing>,
    pub toast: Option<Toast>,
    /// Actions in flight, for the spinner.
    pub pending: usize,
    /// Whether to keep unfinished downloads for next time (not in the demo).
    persist: bool,
}

fn move_selection(state: &mut TableState, len: usize, delta: isize) {
    if len == 0 {
        state.select(None);
        return;
    }
    let current = state.selected().unwrap_or(0) as isize;
    state.select(Some((current + delta).clamp(0, len as isize - 1) as usize));
}

fn clamp_selection(state: &mut TableState, len: usize) {
    match (len, state.selected()) {
        (0, _) => state.select(None),
        (_, None) => state.select(Some(0)),
        (_, Some(index)) if index >= len => {
            state.select(Some(len - 1));
            // The list got shorter under the selection: show it from the top again,
            // or the rows above the selection stay scrolled out of sight.
            *state.offset_mut() = 0;
        }
        _ => {}
    }
    if state.offset() >= len {
        *state.offset_mut() = 0;
    }
}

/// Up/down style keys as a change of selection, when the key is one.
fn navigation(key: KeyEvent) -> Option<isize> {
    Some(match key.code {
        KeyCode::Up | KeyCode::Char('k') => -1,
        KeyCode::Down | KeyCode::Char('j') => 1,
        KeyCode::PageUp => -10,
        KeyCode::PageDown => 10,
        KeyCode::Home | KeyCode::Char('g') => isize::MIN / 2,
        KeyCode::End | KeyCode::Char('G') => isize::MAX / 2,
        _ => return None,
    })
}

impl App {
    pub fn new(ctx: Context, providers: Vec<Arc<dyn Provider>>, tx: UnboundedSender<Event>, persist: bool) -> App {
        let saved = if persist { state::load() } else { state::State::default() };
        let sink = tx.clone();
        let mut queue = Queue::new(&providers, if saved.concurrency == 0 { 2 } else { saved.concurrency }, move |event| {
            let _ = sink.send(Event::Queue(event));
        });
        let restored = queue.restore(saved.queue.clone());
        let home = Runtime::parse(&saved.tab).unwrap_or(Runtime::ALL[0]);
        let mut app = App {
            ctx,
            providers,
            tx,
            tab: Tab::Runtime(home),
            home,
            quit: false,
            ticks: 0,
            memory: Memory::now(),
            views: Runtime::ALL.map(View::new),
            statuses: HashMap::new(),
            infos: HashMap::new(),
            installed: HashMap::new(),
            installed_errors: HashMap::new(),
            installed_keys: HashSet::new(),
            updates: HashMap::new(),
            updates_checked: HashSet::new(),
            installed_sort: InstalledSort::parse(&saved.library_sort),
            browse_sort: BrowseSort::parse(&saved.discover_sort),
            queue,
            downloads_state: TableState::default(),
            findings: Vec::new(),
            doctor_pending: 0,
            doctor_errors: Vec::new(),
            doctor_ran: false,
            modal: None,
            editing: None,
            toast: None,
            pending: 0,
            persist,
        };
        if restored > 0 {
            let plural = if restored == 1 { "download was" } else { "downloads were" };
            app.say(Level::Info, format!("{restored} unfinished {plural} kept from last time: 4 shows them, P starts them"));
        }
        app
    }

    /// Start on the catalogs, with a search already typed in each runtime's.
    pub fn open_search(&mut self, search: String) {
        for view in &mut self.views {
            view.query.text = search.clone();
            if let Some(section) = Section::of(view.runtime).iter().find(|s| matches!(s, Section::Browse(_))) {
                view.section = *section;
            }
        }
    }

    fn show(&mut self, tab: Tab) {
        self.tab = tab;
        if let Tab::Runtime(runtime) = tab {
            self.home = runtime;
        }
    }

    /// Ask everything that is needed to show the first screen.
    pub fn start(&mut self) {
        self.refresh_runtimes();
        self.refresh_info();
        for runtime in Runtime::ALL {
            self.load_catalog(runtime, false);
            self.enter_section(runtime);
        }
        self.run_doctor();
    }

    pub fn provider(&self, runtime: Runtime) -> Option<Arc<dyn Provider>> {
        self.providers.iter().find(|p| p.runtime() == runtime).cloned()
    }

    pub fn view(&self, runtime: Runtime) -> &View {
        &self.views[runtime as usize]
    }

    pub fn view_mut(&mut self, runtime: Runtime) -> &mut View {
        &mut self.views[runtime as usize]
    }

    fn say(&mut self, level: Level, text: impl Into<String>) {
        self.toast = Some(Toast { text: text.into(), level, at: Instant::now() });
    }

    fn spawn<F>(&self, task: F)
    where
        F: Future<Output = Event> + Send + 'static,
    {
        let tx = self.tx.clone();
        tokio::spawn(async move {
            let _ = tx.send(task.await);
        });
    }

    /// Run something the user asked for, and say how it went when it is done.
    fn act<F>(&mut self, doing: String, refresh: bool, task: F)
    where
        F: Future<Output = Result<String>> + Send + 'static,
    {
        self.pending += 1;
        self.say(Level::Info, doing);
        self.spawn(async move { Event::Done { outcome: task.await, refresh, recheck: false } });
    }

    fn save(&self) {
        if self.persist {
            state::save(&state::State {
                concurrency: self.queue.concurrency,
                queue: self.queue.snapshot(),
                library_sort: self.installed_sort.label().into(),
                discover_sort: self.browse_sort.label().into(),
                tab: self.home.id().into(),
            });
        }
    }

    // ── asking the runtimes ─────────────────────────────────────────────

    pub fn refresh_runtimes(&self) {
        for provider in &self.providers {
            let (first, second) = (provider.clone(), provider.clone());
            self.spawn(async move { Event::Status(first.runtime(), first.status().await) });
            self.spawn(async move { Event::Installed(second.runtime(), second.installed().await) });
        }
    }

    fn refresh_info(&self) {
        for provider in &self.providers {
            let provider = provider.clone();
            self.spawn(async move { Event::Info(provider.runtime(), provider.info().await) });
        }
    }

    fn load_catalog(&mut self, runtime: Runtime, refresh: bool) {
        let Some(provider) = self.provider(runtime) else { return };
        if !Section::of(runtime).contains(&Section::Browse(Scope::Catalog)) {
            return;
        }
        self.view_mut(runtime).catalog_pending = true;
        self.spawn(async move { Event::Catalog(runtime, provider.catalog(refresh).await) });
    }

    pub fn run_doctor(&mut self) {
        if self.doctor_pending > 0 {
            return;
        }
        self.findings.clear();
        self.doctor_errors.clear();
        self.doctor_pending = self.providers.len();
        for provider in &self.providers {
            let provider = provider.clone();
            self.spawn(async move { Event::Doctor(provider.runtime(), provider.doctor().await) });
        }
    }

    fn check_updates(&mut self, runtime: Runtime) -> bool {
        let Some(provider) = self.provider(runtime) else { return false };
        let items = self.installed.get(&runtime).cloned().unwrap_or_default();
        if items.is_empty() {
            return false;
        }
        self.updates_checked.insert(runtime);
        self.spawn(async move { Event::Updates(runtime, provider.updates(&items).await) });
        true
    }

    /// Ask the site of the section on screen for what the search finds.
    fn search_remote(&mut self, runtime: Runtime) {
        let Section::Browse(scope) = self.view(runtime).section else { return };
        let query = self.view(runtime).query.text.trim().to_string();
        let view = self.view_mut(runtime);
        let request = view.remote_request.get(&scope).copied().unwrap_or(0) + 1;
        view.remote_request.insert(scope, request);
        view.remote.insert(scope, Vec::new());
        view.remote_errors.remove(&scope);
        view.remote_query.insert(scope, query.clone());
        let mut asked = 0;
        match scope {
            Scope::Catalog => return,
            Scope::HuggingFace => {
                for format in hub_formats(runtime) {
                    asked += 1;
                    let (http, query, format) = (self.ctx.http.clone(), query.clone(), *format);
                    self.spawn(async move { Event::Remote { runtime, scope, request, result: hf::search(&http, &query, format, hf::Sort::Downloads, 60).await } });
                }
            }
            // The community is too large to list: it is only ever searched.
            Scope::Community if query.is_empty() => {}
            Scope::Community => {
                if let Some(provider) = self.provider(runtime) {
                    asked += 1;
                    self.spawn(async move { Event::Remote { runtime, scope, request, result: provider.search(&query).await } });
                }
            }
        }
        self.view_mut(runtime).remote_pending.insert(scope, asked);
        self.rebuild_models(runtime);
    }

    // ── what is shown ───────────────────────────────────────────────────

    pub fn all_installed(&self) -> impl Iterator<Item = &Installed> {
        self.installed.values().flatten()
    }

    pub fn installed_in(&self, runtime: Runtime) -> &[Installed] {
        self.installed.get(&runtime).map(Vec::as_slice).unwrap_or_default()
    }

    pub fn is_installed(&self, build: &Build) -> bool {
        if self.installed_keys.contains(&build.key()) {
            return true;
        }
        // Ollama: the same build under another of its tags ('latest' for '12b').
        build.runtime == Runtime::Ollama
            && build.reference.rsplit_once(':').is_some_and(|(model, _)| {
                build.aliases.iter().any(|alias| self.installed_keys.contains(&format!("{}:{model}:{alias}", Runtime::Ollama.id()).to_lowercase()))
            })
    }

    /// What the health check found in one runtime, worst first.
    pub fn findings_in(&self, runtime: Runtime) -> Vec<&Finding> {
        self.findings.iter().filter(|f| f.runtime == runtime).collect()
    }

    pub fn problems(&self, runtime: Runtime) -> usize {
        self.findings.iter().filter(|f| f.runtime == runtime && f.severity >= Severity::Warning).count()
    }

    pub fn updates_available(&self, runtime: Runtime) -> usize {
        self.installed_in(runtime).iter().filter(|item| matches!(self.updates.get(&item.key()), Some(UpdateState::Available(_)))).count()
    }

    fn rebuild_installed(&mut self, runtime: Runtime) {
        let sort = self.installed_sort;
        let items = self.installed.get(&runtime).map(Vec::as_slice).unwrap_or_default();
        let view = &mut self.views[runtime as usize];
        let selected = view.selected_installed().map(Installed::key);
        let mut rows: Vec<Installed> = items
            .iter()
            .filter(|item| family::matches(&view.filter.text, &[&item.name, &item.id, item.format.label(), &item.quant.label, &item.params, item.kind.label(), &item.capabilities.join(" ")]))
            .cloned()
            .collect();
        let by_name = |a: &Installed, b: &Installed| a.family().cmp(&b.family()).then(a.name.to_lowercase().cmp(&b.name.to_lowercase()));
        match sort {
            InstalledSort::Name => rows.sort_by(by_name),
            InstalledSort::Size => rows.sort_by(|a, b| b.size_bytes.cmp(&a.size_bytes).then(by_name(a, b))),
            InstalledSort::Modified => rows.sort_by(|a, b| b.modified.cmp(&a.modified).then(by_name(a, b))),
        }
        // The selection follows its model as the list changes.
        let position = selected.and_then(|key| rows.iter().position(|item| item.key() == key));
        view.installed = rows;
        if position.is_some() {
            view.installed_state.select(position);
        }
        clamp_selection(&mut view.installed_state, view.installed.len());
    }

    /// The models of the catalog on screen, from what has been fetched.
    fn rebuild_models(&mut self, runtime: Runtime) {
        let sort = self.browse_sort;
        let view = &mut self.views[runtime as usize];
        let Section::Browse(scope) = view.section else { return };
        let selected = view.selected_model().map(|f| f.key.clone());
        let mut rows: Vec<Family> = match scope {
            Scope::Catalog => families::merge(view.catalog.iter()),
            scope => view.remote.get(&scope).into_iter().flatten().map(|card| Family::of(card.clone(), card.key())).collect(),
        };
        let query = &view.query.text;
        rows.retain(|family| {
            // Models that only run on the vendor's cloud leave nothing to download.
            // The sites have been asked the search already; the catalog is searched here.
            !family.cloud_only && (scope != Scope::Catalog || family::matches(query, &[&family.title, &family.key, &family.cards[0].id, &family.capabilities.join(" "), &family.formats.iter().map(|f| f.label()).collect::<Vec<_>>().join(" ")]))
        });
        match sort {
            BrowseSort::Popular => rows.sort_by_key(|row| std::cmp::Reverse(row.downloads)),
            BrowseSort::Updated => rows.sort_by_key(|row| std::cmp::Reverse(row.updated)),
            BrowseSort::Name => rows.sort_by_key(|a| a.title.to_lowercase()),
        }
        let position = selected.and_then(|key| rows.iter().position(|family| family.key == key));
        view.models = rows;
        view.models_state.select(position.or(Some(0)));
        clamp_selection(&mut view.models_state, view.models.len());
    }

    /// Whether any build of a model in a catalog is installed in the runtime.
    pub fn has_installed(&self, runtime: Runtime, family: &Family) -> bool {
        self.installed_in(runtime).iter().any(|item| item.family() == family.key || family.cards.iter().any(|card| is_build_of(&item.reference, &card.id)))
            || self.view(runtime).known_builds(family).iter().any(|build| self.is_installed(build))
    }

    /// Whether any build of a model in a catalog is waiting or downloading.
    pub fn has_queued(&self, runtime: Runtime, family: &Family) -> bool {
        let known = self.view(runtime).known_builds(family);
        self.queue.jobs.iter().filter(|job| job.status.is_unfinished() && job.build.runtime == runtime).any(|job| {
            known.iter().any(|build| build.key() == job.build.key()) || family.cards.iter().any(|card| is_build_of(&job.build.reference, &card.id))
        })
    }

    fn open_pane(&mut self, runtime: Runtime, force: bool) {
        let Some(family) = self.view(runtime).selected_model().cloned() else { return };
        let request = self.view(runtime).builds_request + 1;
        let mut pane = Pane {
            family: family.clone(),
            request,
            pending: 0,
            builds: Vec::new(),
            errors: Vec::new(),
            rows: Vec::new(),
            state: TableState::default(),
            filter: Input::default(),
            pick: None,
        };
        match self.view(runtime).builds_cache.get(&family.key).filter(|_| !force) {
            Some(cached) => pane.builds = cached.clone(),
            None => {
                for card in &family.cards {
                    let Some(provider) = self.provider(runtime) else { continue };
                    pane.pending += 1;
                    let card = card.clone();
                    self.spawn(async move { Event::Builds { runtime, request, result: provider.builds(&card).await } });
                }
            }
        }
        let view = self.view_mut(runtime);
        view.builds_request = request;
        view.pane = Some(pane);
        view.focus = Focus::Builds;
        self.rebuild_pane(runtime);
    }

    fn rebuild_pane(&mut self, runtime: Runtime) {
        let Some(pane) = self.views[runtime as usize].pane.as_mut() else { return };
        let selected = pane.state.selected().and_then(|i| pane.rows.get(i)).map(|i| pane.builds[*i].key());
        pane.builds.sort_by(|a, b| {
            // Sizes that aren't known go last, not first.
            let size = |build: &Build| match quant::param_count(&build.params) {
                count if count > 0.0 => count,
                _ => f64::MAX,
            };
            size(a).total_cmp(&size(b)).then(a.format.cmp(&b.format)).then(a.quant.bits.total_cmp(&b.quant.bits)).then(a.name.cmp(&b.name))
        });
        pane.pick = pick_best(&pane.builds.iter().collect::<Vec<_>>());
        let filter = pane.filter.text.clone();
        pane.rows = (0..pane.builds.len())
            .filter(|i| {
                let build = &pane.builds[*i];
                family::matches(&filter, &[&build.name, &build.reference, &build.quant.label, &build.params, build.format.label()])
            })
            .collect();
        let position = selected.and_then(|key| pane.rows.iter().position(|i| pane.builds[*i].key() == key));
        if position.is_some() {
            pane.state.select(position);
        } else if pane.state.selected().is_none() {
            // Start on the pick, which is what most people came for.
            let pick = pane.rows.iter().position(|i| pane.pick.as_ref() == Some(&pane.builds[*i].key()));
            pane.state.select(pick.or(Some(0)));
        }
        clamp_selection(&mut pane.state, pane.rows.len());
    }

    // ── events ──────────────────────────────────────────────────────────

    pub fn handle(&mut self, event: Event) {
        match event {
            Event::Key(key) => self.on_key(key),
            Event::Resize => {}
            Event::Tick => self.on_tick(),
            Event::Status(runtime, status) => {
                self.statuses.insert(runtime, status);
            }
            Event::Info(runtime, info) => {
                self.infos.insert(runtime, info);
            }
            Event::Installed(runtime, result) => {
                match result {
                    Ok(items) => {
                        self.installed_errors.remove(&runtime);
                        self.installed.insert(runtime, items);
                        if !self.updates_checked.contains(&runtime) {
                            self.check_updates(runtime);
                        }
                    }
                    Err(error) => {
                        self.installed.remove(&runtime);
                        self.installed_errors.insert(runtime, error.to_string());
                    }
                }
                self.installed_keys = self.all_installed().map(|item| format!("{}:{}", item.runtime.id(), item.reference.to_lowercase())).collect();
                let installed: HashSet<String> = self.all_installed().map(Installed::key).collect();
                self.updates.retain(|key, _| installed.contains(key));
                self.rebuild_installed(runtime);
            }
            Event::Catalog(runtime, result) => {
                let view = self.view_mut(runtime);
                view.catalog_pending = false;
                match result {
                    Ok(cards) => {
                        view.catalog_error = None;
                        view.catalog = cards;
                    }
                    Err(error) => view.catalog_error = Some(error.to_string()),
                }
                if view.section == Section::Browse(Scope::Catalog) {
                    self.rebuild_models(runtime);
                }
            }
            Event::Remote { runtime, scope, request, result } => {
                let view = self.view_mut(runtime);
                // An answer to a search that has been replaced since.
                if view.remote_request.get(&scope) != Some(&request) {
                    return;
                }
                if let Some(pending) = view.remote_pending.get_mut(&scope) {
                    *pending = pending.saturating_sub(1);
                }
                match result {
                    Ok(cards) => view.remote.entry(scope).or_default().extend(cards),
                    Err(error) => {
                        view.remote_errors.insert(scope, error.to_string());
                    }
                }
                if view.section == Section::Browse(scope) {
                    self.rebuild_models(runtime);
                }
            }
            Event::Builds { runtime, request, result } => {
                let view = self.view_mut(runtime);
                let Some(pane) = view.pane.as_mut().filter(|p| p.request == request) else { return };
                pane.pending = pane.pending.saturating_sub(1);
                match result {
                    Ok(builds) => pane.builds.extend(builds),
                    Err(error) => pane.errors.push(error.to_string()),
                }
                if pane.pending == 0 && pane.errors.is_empty() {
                    view.builds_cache.insert(pane.family.key.clone(), pane.builds.clone());
                }
                self.rebuild_pane(runtime);
            }
            Event::Queue(event) => {
                if let Some(id) = self.queue.handle(event) {
                    if let Some(job) = self.queue.get(id) {
                        let text = format!("Downloaded {} to {}", job.build.name, job.build.runtime);
                        self.say(Level::Good, text);
                    }
                    self.refresh_runtimes();
                    self.run_doctor();
                    self.save();
                }
                clamp_selection(&mut self.downloads_state, self.queue.jobs.len());
            }
            Event::Updates(runtime, result) => {
                if let Ok(states) = result {
                    for (id, state) in states {
                        self.updates.insert(format!("{}:{}", runtime.id(), id.to_lowercase()), state);
                    }
                }
            }
            Event::Doctor(runtime, result) => {
                self.doctor_pending = self.doctor_pending.saturating_sub(1);
                self.doctor_ran = true;
                match result {
                    Ok(found) => self.findings.extend(found),
                    // A runtime that isn't running has nothing to check; that isn't a failed check.
                    Err(Error::Unavailable(_)) => {}
                    Err(error) => self.doctor_errors.push((runtime, error.to_string())),
                }
                self.findings.sort_by(|a, b| b.severity.cmp(&a.severity).then(a.title.cmp(&b.title)));
                for runtime in Runtime::ALL {
                    let count = self.findings_in(runtime).len();
                    clamp_selection(&mut self.view_mut(runtime).health_state, count);
                }
            }
            Event::Done { outcome, refresh, recheck } => {
                self.pending = self.pending.saturating_sub(1);
                match outcome {
                    Ok(text) => self.say(Level::Good, text),
                    Err(error) => self.say(Level::Bad, error.to_string()),
                }
                if refresh {
                    self.refresh_runtimes();
                }
                if recheck {
                    self.run_doctor();
                }
            }
            Event::Resolved(result) => {
                self.pending = self.pending.saturating_sub(1);
                match result {
                    Ok(build) => {
                        let text = format!("Queued {} again to fetch the newer build", build.name);
                        self.queue.add(build);
                        self.say(Level::Good, text);
                        self.save();
                    }
                    Err(error) => self.say(Level::Bad, format!("Couldn't find the newer build: {error}")),
                }
            }
        }
    }

    fn on_tick(&mut self) {
        self.ticks += 1;
        if self.toast.as_ref().is_some_and(|t| t.at.elapsed() > TOAST_TIME) {
            self.toast = None;
        }
        if self.ticks.is_multiple_of(TICKS) {
            self.queue.measure();
            self.memory = Memory::now();
        }
        // A search of a site goes out when the typing pauses, not at every letter.
        if let Tab::Runtime(runtime) = self.tab
            && self.view(runtime).typed.is_some_and(|at| self.ticks.saturating_sub(at) >= TYPING_PAUSE)
        {
            self.view_mut(runtime).typed = None;
            if self.view(runtime).stale() {
                self.search_remote(runtime);
            }
        }
        // The runtimes change behind our back (their own apps, other tools): look again now and then.
        if self.ticks.is_multiple_of(TICKS * 12) && self.modal.is_none() {
            self.refresh_runtimes();
        }
    }

    // ── keys ────────────────────────────────────────────────────────────

    fn on_key(&mut self, key: KeyEvent) {
        if key.code == KeyCode::Char('c') && key.modifiers.contains(KeyModifiers::CONTROL) {
            self.finish();
            return;
        }
        if let Some(modal) = self.modal.take() {
            self.modal_key(modal, key);
            return;
        }
        if self.editing.is_some() {
            self.edit_key(key);
            return;
        }
        match key.code {
            KeyCode::Char('q') => {
                if self.queue.active() > 0 {
                    let count = self.queue.active();
                    self.modal = Some(Modal::Confirm {
                        title: "Quit while downloading?".into(),
                        lines: vec![
                            format!("{count} download{} will stop.", if count == 1 { "" } else { "s" }),
                            "They are kept in the queue for next time. LM Studio downloads start over; the others resume.".into(),
                        ],
                        danger: false,
                        action: Action::Quit,
                    });
                } else {
                    self.finish();
                }
            }
            KeyCode::Char('?') => self.modal = Some(Modal::Help(0)),
            KeyCode::Char(digit @ '1'..='4') => self.show(Tab::ALL[digit as usize - '1' as usize]),
            KeyCode::Tab | KeyCode::BackTab => {
                let step = if key.code == KeyCode::Tab { 1 } else { Tab::ALL.len() - 1 };
                let index = Tab::ALL.iter().position(|t| *t == self.tab).unwrap_or(0);
                self.show(Tab::ALL[(index + step) % Tab::ALL.len()]);
            }
            _ => match self.tab {
                Tab::Runtime(runtime) => self.runtime_key(runtime, key),
                Tab::Downloads => self.downloads_key(key),
            },
        }
    }

    /// Stop downloads, remember what is unfinished, and leave.
    fn finish(&mut self) {
        self.save();
        self.queue.shutdown();
        self.quit = true;
    }

    fn edit_key(&mut self, key: KeyEvent) {
        let (Some(editing), Tab::Runtime(runtime)) = (self.editing, self.tab) else {
            self.editing = None;
            return;
        };
        let remote = editing == Editing::Query && !matches!(self.view(runtime).section, Section::Browse(Scope::Catalog));
        match key.code {
            // Enter keeps what was typed, and doesn't wait for the pause to ask a site.
            KeyCode::Enter => {
                self.editing = None;
                self.view_mut(runtime).typed = None;
                if self.view(runtime).stale() {
                    self.search_remote(runtime);
                }
                return;
            }
            KeyCode::Esc => {
                self.editing = None;
                self.clear_input(runtime, editing);
                return;
            }
            _ => {}
        }
        let view = self.view_mut(runtime);
        let changed = match editing {
            Editing::Filter => view.filter.key(key),
            Editing::Query => view.query.key(key),
            Editing::Builds => view.pane.as_mut().is_some_and(|pane| pane.filter.key(key)),
        };
        if changed {
            match editing {
                Editing::Filter => self.rebuild_installed(runtime),
                // The catalog is searched at every letter; a site once the typing pauses.
                Editing::Query if !remote => self.rebuild_models(runtime),
                Editing::Query => self.view_mut(runtime).typed = Some(self.ticks),
                Editing::Builds => self.rebuild_pane(runtime),
            }
        }
    }

    /// Empty a filter or search, and show everything again.
    fn clear_input(&mut self, runtime: Runtime, input: Editing) {
        let view = self.view_mut(runtime);
        match input {
            Editing::Filter => {
                view.filter.text.clear();
                self.rebuild_installed(runtime);
            }
            Editing::Query => {
                view.query.text.clear();
                view.typed = None;
                self.enter_section(runtime);
            }
            Editing::Builds => {
                if let Some(pane) = view.pane.as_mut() {
                    pane.filter.text.clear();
                }
                self.rebuild_pane(runtime);
            }
        }
    }

    fn runtime_key(&mut self, runtime: Runtime, key: KeyEvent) {
        let view = self.view(runtime);
        let in_builds = matches!(view.section, Section::Browse(_)) && view.focus == Focus::Builds;
        if !in_builds && matches!(key.code, KeyCode::Left | KeyCode::Right) {
            let sections = Section::of(runtime);
            let index = sections.iter().position(|s| *s == view.section).unwrap_or(0);
            // Going round, so the last section (Health) is one step left of the first.
            let step = if key.code == KeyCode::Right { 1 } else { sections.len() - 1 };
            self.view_mut(runtime).section = sections[(index + step) % sections.len()];
            self.enter_section(runtime);
            return;
        }
        match view.section {
            Section::Installed => self.installed_key(runtime, key),
            Section::Browse(_) => self.browse_key(runtime, key),
            Section::Health => self.health_key(runtime, key),
        }
    }

    /// Make a section ready to show: a catalog starts on its list, and a site is asked when the search has changed.
    fn enter_section(&mut self, runtime: Runtime) {
        let view = self.view_mut(runtime);
        let Section::Browse(scope) = view.section else { return };
        view.pane = None;
        view.focus = Focus::List;
        if scope != Scope::Catalog && view.stale() {
            self.search_remote(runtime);
        } else {
            self.rebuild_models(runtime);
        }
    }

    fn installed_key(&mut self, runtime: Runtime, key: KeyEvent) {
        if let Some(delta) = navigation(key) {
            let view = self.view_mut(runtime);
            move_selection(&mut view.installed_state, view.installed.len(), delta);
            return;
        }
        match key.code {
            KeyCode::Char('/') => self.editing = Some(Editing::Filter),
            KeyCode::Esc if !self.view(runtime).filter.text.is_empty() => self.clear_input(runtime, Editing::Filter),
            KeyCode::Char('s') => {
                self.installed_sort = next(&InstalledSort::ALL, self.installed_sort);
                for runtime in Runtime::ALL {
                    self.rebuild_installed(runtime);
                }
                self.say(Level::Info, format!("Sorted by: {}", self.installed_sort.label()));
                self.save();
            }
            KeyCode::Char('r') => {
                self.refresh_runtimes();
                self.say(Level::Info, "Refreshing");
            }
            KeyCode::Char('c') => {
                if self.check_updates(runtime) {
                    self.say(Level::Info, "Checking for newer builds");
                }
            }
            _ => self.installed_item_key(runtime, key),
        }
    }

    fn installed_item_key(&mut self, runtime: Runtime, key: KeyEvent) {
        let Some(item) = self.view(runtime).selected_installed().cloned() else { return };
        let Some(provider) = self.provider(runtime) else { return };
        let caps = provider.caps();
        match key.code {
            KeyCode::Char('l') | KeyCode::Char('L') => {
                if !caps.loads {
                    self.say(Level::Warn, caps.no_load_reason);
                } else if item.health.is_broken() {
                    self.say(Level::Warn, format!("{} is broken and can't be loaded; Health shows what is wrong", item.name));
                } else if key.code == KeyCode::Char('L') {
                    self.modal = Some(Modal::Context { item, input: Input::default() });
                } else if item.is_loaded() {
                    self.say(Level::Info, format!("{} is already loaded (u unloads it)", item.name));
                } else {
                    self.load(item, LoadOptions::default());
                }
            }
            KeyCode::Char('u') => {
                if !item.is_loaded() {
                    self.say(Level::Info, format!("{} isn't loaded", item.name));
                } else {
                    let name = item.name.clone();
                    self.act(format!("Unloading {name}…"), true, async move {
                        provider.unload(&item).await?;
                        Ok(format!("Unloaded {name}"))
                    });
                }
            }
            KeyCode::Char('d') | KeyCode::Delete => {
                if item.bundled {
                    self.say(Level::Warn, format!("{} ships with {} and can't be deleted", item.name, item.runtime));
                    return;
                }
                let mut lines = vec![format!("{}  ·  {}  ·  {}", item.name, item.runtime, fmt::human_bytes(item.size_bytes))];
                if let Some(path) = &item.path {
                    lines.push(path.display().to_string());
                }
                if item.is_loaded() {
                    lines.push("It is loaded and will be unloaded first.".into());
                }
                lines.push("The files are removed for good, not moved to the Trash.".into());
                self.modal = Some(Modal::Confirm { title: "Delete this model?".into(), lines, danger: true, action: Action::Delete(item) });
            }
            KeyCode::Char('U') => match self.updates.get(&item.key()) {
                Some(UpdateState::Available(_)) => {
                    self.pending += 1;
                    let quant = item.quant.label.clone();
                    self.spawn(async move { Event::Resolved(provider.resolve(&item.reference, (!quant.is_empty()).then_some(quant.as_str())).await) });
                }
                _ => self.say(Level::Info, format!("No newer build of {} is known (c checks)", item.name)),
            },
            KeyCode::Char('y') => self.copy(&item.id),
            KeyCode::Char('o') => match &item.path {
                Some(path) => {
                    let _ = std::process::Command::new("open").arg("-R").arg(path).spawn();
                }
                None => self.say(Level::Info, format!("{} keeps it in its own store, not as a file to show", item.runtime)),
            },
            _ => {}
        }
    }

    fn load(&mut self, item: Installed, options: LoadOptions) {
        let Some(provider) = self.provider(item.runtime) else { return };
        let name = item.name.clone();
        self.act(format!("Loading {name}…"), true, async move {
            provider.load(&item, &options).await?;
            Ok(format!("Loaded {name}"))
        });
    }

    fn browse_key(&mut self, runtime: Runtime, key: KeyEvent) {
        match key.code {
            KeyCode::Char('s') => {
                self.browse_sort = next(&BrowseSort::ALL, self.browse_sort);
                for runtime in Runtime::ALL {
                    self.rebuild_models(runtime);
                }
                self.say(Level::Info, format!("Sorted by: {}", self.browse_sort.label()));
                self.save();
            }
            KeyCode::Char('o') => {
                if let Some(url) = self.view(runtime).selected_model().and_then(Family::url) {
                    let _ = std::process::Command::new("open").arg(url).spawn();
                }
            }
            _ => match self.view(runtime).focus {
                Focus::List => self.models_key(runtime, key),
                Focus::Builds => self.builds_key(runtime, key),
            },
        }
    }

    fn models_key(&mut self, runtime: Runtime, key: KeyEvent) {
        if let Some(delta) = navigation(key) {
            let view = self.view_mut(runtime);
            let before = view.models_state.selected();
            move_selection(&mut view.models_state, view.models.len(), delta);
            if before != view.models_state.selected() {
                // The pane belongs to the model that was selected.
                view.pane = None;
            }
            return;
        }
        let Section::Browse(scope) = self.view(runtime).section else { return };
        match key.code {
            KeyCode::Char('/') => self.editing = Some(Editing::Query),
            KeyCode::Enter => {
                if self.view(runtime).pane.is_some() {
                    self.view_mut(runtime).focus = Focus::Builds;
                } else {
                    self.open_pane(runtime, false);
                }
            }
            KeyCode::Esc if !self.view(runtime).query.text.is_empty() => self.clear_input(runtime, Editing::Query),
            KeyCode::Char('r') => {
                self.view_mut(runtime).builds_cache.clear();
                if scope == Scope::Catalog {
                    self.load_catalog(runtime, true);
                } else {
                    self.search_remote(runtime);
                }
                self.say(Level::Info, "Fetching the list again");
            }
            _ => {}
        }
    }

    fn builds_key(&mut self, runtime: Runtime, key: KeyEvent) {
        if let Some(delta) = navigation(key) {
            if let Some(pane) = self.view_mut(runtime).pane.as_mut() {
                move_selection(&mut pane.state, pane.rows.len(), delta);
            }
            return;
        }
        match key.code {
            KeyCode::Esc | KeyCode::Left => {
                let filtered = self.view(runtime).pane.as_ref().is_some_and(|pane| !pane.filter.text.is_empty());
                if key.code == KeyCode::Esc && filtered {
                    self.clear_input(runtime, Editing::Builds);
                } else {
                    self.view_mut(runtime).focus = Focus::List;
                }
            }
            KeyCode::Char('/') => self.editing = Some(Editing::Builds),
            KeyCode::Char('r') => self.open_pane(runtime, true),
            KeyCode::Char('y') => {
                if let Some(command) = self.view(runtime).selected_build().map(|b| if b.command.is_empty() { b.reference.clone() } else { b.command.clone() }) {
                    self.copy(&command);
                }
            }
            KeyCode::Enter | KeyCode::Char(' ') => self.toggle_queued(runtime),
            _ => {}
        }
    }

    /// Queue the selected build, or take it out of the queue again.
    fn toggle_queued(&mut self, runtime: Runtime) {
        let Some(build) = self.view(runtime).selected_build().cloned() else { return };
        if !build.downloadable {
            let why = if build.note.is_empty() { "it can't be downloaded".to_string() } else { build.note.clone() };
            self.say(Level::Warn, format!("{}: {why}", build.name));
            return;
        }
        if let Some(job) = self.queue.find(&build.key()).filter(|j| j.status.is_unfinished()) {
            let id = job.id;
            self.queue.remove(id);
            self.say(Level::Info, format!("Removed {} from the queue", build.name));
        } else if self.is_installed(&build) {
            self.say(Level::Info, format!("{} is already installed", build.name));
            return;
        } else {
            let running = self.statuses.get(&build.runtime).is_none_or(|s| s.running);
            let text = if running { format!("Queued {}", build.name) } else { format!("Queued {}, but {} isn't running", build.name, build.runtime) };
            self.queue.add(build);
            self.say(if running { Level::Good } else { Level::Warn }, text);
        }
        self.save();
    }

    fn downloads_key(&mut self, key: KeyEvent) {
        clamp_selection(&mut self.downloads_state, self.queue.jobs.len());
        if let Some(delta) = navigation(key) {
            move_selection(&mut self.downloads_state, self.queue.jobs.len(), delta);
            return;
        }
        let selected = self.downloads_state.selected().and_then(|i| self.queue.jobs.get(i)).map(|j| j.id);
        match key.code {
            KeyCode::Char(' ') | KeyCode::Enter => {
                if let Some(id) = selected {
                    let stopping = self.queue.get(id).is_some_and(|j| matches!(j.status, JobStatus::Active | JobStatus::Waiting));
                    let restarts = self.queue.get(id).is_some_and(|j| !self.queue.resumes(j) && j.done > 0);
                    self.queue.toggle(id);
                    if stopping && restarts {
                        self.say(Level::Warn, "Stopped. LM Studio discards a stopped download, so starting it again begins from zero");
                    }
                }
            }
            KeyCode::Char('x') | KeyCode::Delete => {
                if let Some(id) = selected {
                    self.queue.remove(id);
                }
            }
            KeyCode::Char('[') | KeyCode::Char(']') => {
                if let Some(id) = selected {
                    let delta = if key.code == KeyCode::Char(']') { 1 } else { -1 };
                    if self.queue.shift(id, delta) {
                        move_selection(&mut self.downloads_state, self.queue.jobs.len(), delta);
                    }
                }
            }
            KeyCode::Char('P') => {
                if self.queue.active() + self.queue.count(&JobStatus::Waiting) > 0 {
                    let count = self.queue.stop_all();
                    self.say(Level::Info, format!("Stopped {count}"));
                } else {
                    let count = self.queue.start_all();
                    self.say(Level::Info, format!("Started {count}"));
                }
            }
            KeyCode::Char('+') | KeyCode::Char('=') | KeyCode::Char('-') => {
                let wanted = if key.code == KeyCode::Char('-') { self.queue.concurrency.saturating_sub(1) } else { self.queue.concurrency + 1 };
                let now = self.queue.set_concurrency(wanted);
                self.say(Level::Info, format!("{now} at a time (up to {MAX_CONCURRENCY})"));
            }
            KeyCode::Char('c') => {
                let cleared = self.queue.clear_finished();
                self.say(Level::Info, format!("Cleared {cleared} finished"));
            }
            _ => return,
        }
        clamp_selection(&mut self.downloads_state, self.queue.jobs.len());
        self.save();
    }

    fn health_key(&mut self, runtime: Runtime, key: KeyEvent) {
        if let Some(delta) = navigation(key) {
            let count = self.findings_in(runtime).len();
            move_selection(&mut self.view_mut(runtime).health_state, count, delta);
            return;
        }
        match key.code {
            KeyCode::Char('r') => {
                self.refresh_runtimes();
                self.refresh_info();
                self.run_doctor();
                self.say(Level::Info, "Checking the runtimes and their storage");
            }
            KeyCode::Enter | KeyCode::Char('x') => {
                let selected = self.view(runtime).health_state.selected();
                let Some(finding) = selected.and_then(|i| self.findings_in(runtime).get(i).copied()).cloned() else { return };
                if !finding.fixable() {
                    self.say(Level::Info, "Nothing llmpull can do about this one from here");
                    return;
                }
                let mut lines = vec![finding.title.clone(), format!("{}.", finding.fix)];
                lines.extend(finding.paths.iter().take(4).map(|p| p.display().to_string()));
                if finding.paths.len() > 4 {
                    lines.push(format!("…and {} more", finding.paths.len() - 4));
                }
                lines.push("Anything removed is gone for good, not moved to the Trash.".into());
                self.modal = Some(Modal::Confirm { title: "Fix this?".into(), lines, danger: true, action: Action::Fix(finding) });
            }
            KeyCode::Char('A') => {
                let fixable: Vec<&Finding> = self.findings_in(runtime).into_iter().filter(|f| f.fixable()).collect();
                if fixable.is_empty() {
                    self.say(Level::Info, "Nothing to fix");
                    return;
                }
                let bytes: u64 = fixable.iter().map(|f| f.bytes).sum();
                let mut lines: Vec<String> = fixable.iter().take(6).map(|f| f.title.clone()).collect();
                if fixable.len() > 6 {
                    lines.push(format!("…and {} more", fixable.len() - 6));
                }
                lines.push(format!("Frees {}. Anything removed is gone for good.", fmt::human_bytes(bytes)));
                self.modal = Some(Modal::Confirm { title: format!("Fix all {} in {runtime}?", fixable.len()), lines, danger: true, action: Action::FixAll(runtime) });
            }
            _ => {}
        }
    }

    fn copy(&mut self, text: &str) {
        use std::io::Write;
        let copied = std::process::Command::new("pbcopy").stdin(std::process::Stdio::piped()).spawn().and_then(|mut child| {
            if let Some(stdin) = child.stdin.as_mut() {
                stdin.write_all(text.as_bytes())?;
            }
            child.wait()
        });
        match copied {
            Ok(_) => self.say(Level::Good, format!("Copied: {text}")),
            Err(error) => self.say(Level::Bad, format!("Couldn't copy: {error}")),
        }
    }

    // ── modals ──────────────────────────────────────────────────────────

    fn modal_key(&mut self, modal: Modal, key: KeyEvent) {
        match modal {
            // The keys that move scroll it (drawing stops it at its end); any other key closes it.
            Modal::Help(scroll) => {
                if let Some(delta) = navigation(key) {
                    self.modal = Some(Modal::Help((scroll as isize).saturating_add(delta).clamp(0, u16::MAX as isize) as u16));
                }
            }
            Modal::Confirm { title, lines, danger, action } => match key.code {
                KeyCode::Char('y') | KeyCode::Char('Y') => self.confirmed(action),
                // Enter says yes only where a slip costs nothing.
                KeyCode::Enter if !danger => self.confirmed(action),
                KeyCode::Char('n') | KeyCode::Char('N') | KeyCode::Esc | KeyCode::Char('q') => {}
                _ => self.modal = Some(Modal::Confirm { title, lines, danger, action }),
            },
            Modal::Context { item, mut input } => match key.code {
                KeyCode::Esc => {}
                KeyCode::Enter => {
                    let text = input.text.trim().to_lowercase();
                    let tokens = match text.strip_suffix('k') {
                        Some(thousands) => thousands.trim().parse::<u64>().ok().and_then(|n| n.checked_mul(1024)),
                        None => text.parse::<u64>().ok(),
                    };
                    match tokens {
                        Some(tokens) if tokens > 0 => self.load(item, LoadOptions { context: Some(tokens), ttl_seconds: None }),
                        _ if text.is_empty() => self.load(item, LoadOptions::default()),
                        _ => {
                            self.say(Level::Warn, "A context length is a number of tokens, such as 8192 or 32k");
                            self.modal = Some(Modal::Context { item, input });
                        }
                    }
                }
                _ => {
                    input.key(key);
                    self.modal = Some(Modal::Context { item, input });
                }
            },
        }
    }

    fn confirmed(&mut self, action: Action) {
        match action {
            Action::Quit => self.finish(),
            Action::Delete(item) => {
                let Some(provider) = self.provider(item.runtime) else { return };
                let name = item.name.clone();
                self.pending += 1;
                self.say(Level::Info, format!("Deleting {name}…"));
                self.spawn(async move {
                    let outcome = provider.delete(&item).await.map(|()| format!("Deleted {name} ({})", fmt::human_bytes(item.size_bytes)));
                    Event::Done { outcome, refresh: true, recheck: true }
                });
            }
            Action::Fix(finding) => self.fix(vec![finding]),
            Action::FixAll(runtime) => self.fix(self.findings_in(runtime).into_iter().filter(|f| f.fixable()).cloned().collect()),
        }
    }

    fn fix(&mut self, findings: Vec<Finding>) {
        let providers: HashMap<Runtime, Arc<dyn Provider>> = self.providers.iter().map(|p| (p.runtime(), p.clone())).collect();
        self.pending += 1;
        self.say(Level::Info, "Fixing…");
        self.spawn(async move {
            let (mut fixed, mut freed, mut failed) = (0usize, 0u64, Vec::new());
            for finding in &findings {
                let Some(provider) = providers.get(&finding.runtime) else { continue };
                match provider.fix(finding).await {
                    Ok(()) => {
                        fixed += 1;
                        freed += finding.bytes;
                    }
                    Err(error) => failed.push(format!("{}: {error}", finding.title)),
                }
            }
            let outcome = if failed.is_empty() {
                Ok(format!("Fixed {fixed}, freed {}", fmt::human_bytes(freed)))
            } else {
                Err(Error::other(format!("Fixed {fixed}; {} failed: {}", failed.len(), failed.join("; "))))
            };
            Event::Done { outcome, refresh: true, recheck: true }
        });
    }
}

/// Whether a build's reference names a build of the model a catalog lists
/// under `id`: 'gemma4:12b' of 'gemma4', 'owner/repo/file.gguf' of 'owner/repo'.
fn is_build_of(reference: &str, id: &str) -> bool {
    let (reference, id) = (reference.to_lowercase(), id.to_lowercase());
    match reference.strip_prefix(&id) {
        Some(rest) => rest.is_empty() || rest.starts_with(':') || rest.starts_with('/'),
        None => false,
    }
}
