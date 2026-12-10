//! The app driven by key presses against the made-up runtimes, and drawn to
//! a screen held in memory.

use std::time::Duration;

use llmpull_core::store::Cache;
use llmpull_core::{Context, Runtime};
use ratatui::Terminal;
use ratatui::backend::TestBackend;
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use tokio::sync::mpsc::{self, UnboundedReceiver};

use super::app::{App, Event, Focus, Modal, Scope, Section, Tab};
use super::ui;
use crate::demo;
use crate::queue::JobStatus;

struct Harness {
    app: App,
    rx: UnboundedReceiver<Event>,
}

impl Harness {
    fn new() -> Harness {
        let cache = Cache::new(std::env::temp_dir().join(format!("llmpull-tui-test-{}", std::process::id())));
        let ctx = Context::with(cache, demo::hardware()).expect("context");
        let (tx, rx) = mpsc::unbounded_channel();
        let mut app = App::new(ctx, demo::providers(Duration::from_millis(200)), tx, false);
        app.start();
        Harness { app, rx }
    }

    /// Apply everything the background tasks report until they go quiet.
    async fn settle(&mut self) {
        while let Ok(Some(event)) = tokio::time::timeout(Duration::from_millis(60), self.rx.recv()).await {
            self.app.handle(event);
        }
    }

    async fn press(&mut self, code: KeyCode) {
        self.app.handle(Event::Key(KeyEvent::new(code, KeyModifiers::NONE)));
        self.settle().await;
    }

    async fn type_text(&mut self, text: &str) {
        for c in text.chars() {
            self.app.handle(Event::Key(KeyEvent::new(KeyCode::Char(c), KeyModifiers::NONE)));
        }
        self.settle().await;
    }

    fn screen(&mut self) -> String {
        self.screen_of(150, 42)
    }

    fn screen_of(&mut self, width: u16, height: u16) -> String {
        let mut terminal = Terminal::new(TestBackend::new(width, height)).expect("terminal");
        terminal.draw(|frame| ui::draw(frame, &mut self.app)).expect("draw");
        let buffer = terminal.backend().buffer().clone();
        let mut out = String::new();
        for y in 0..buffer.area.height {
            let line: String = (0..buffer.area.width).map(|x| buffer[(x, y)].symbol()).collect();
            out.push_str(line.trim_end());
            out.push('\n');
        }
        if std::env::var_os("LLMPULL_SHOW_SCREENS").is_some() {
            println!("{out}");
        }
        out
    }
}

#[tokio::test]
async fn each_runtime_has_a_tab_of_its_own() {
    let mut h = Harness::new();
    h.settle().await;
    assert_eq!(h.app.tab, Tab::Runtime(Runtime::LmStudio));
    let screen = h.screen();
    for expected in ["1 LM Studio", "2 Ollama ↑1", "3 HF cache !1", "4 Downloads", "╭ LM Studio ─", "2 models", "Qwen3.5 9B", "Nomic Embed Text v1.5", "bundled", "MLX", "GGUF", "51.8 GB for models"] {
        assert!(screen.contains(expected), "LM Studio's tab should show {expected:?}\n{screen}");
    }
    // Nothing of the other runtimes is in it.
    for other in ["qwen3.5:9b-nvfp4", "gemma-4-12b-it-4bit-DWQ"] {
        assert!(!screen.contains(other), "LM Studio's tab should not show {other:?}\n{screen}");
    }

    h.press(KeyCode::Char('2')).await;
    let screen = h.screen();
    assert!(screen.contains("qwen3.5:9b-nvfp4") && screen.contains("gemma4:12b-it-q4_K_M") && !screen.contains("Qwen3.5 9B"), "{screen}");
    assert!(screen.contains("╭ Ollama ─") && !screen.contains("╭ LM Studio"), "the list says whose it is\n{screen}");

    h.press(KeyCode::Tab).await;
    assert_eq!(h.app.tab, Tab::Runtime(Runtime::HfCache));
    let screen = h.screen();
    assert!(screen.contains("gemma-4-12b-it-4bit-DWQ") && screen.contains("Health !1") && screen.contains("broken"), "{screen}");
}

#[tokio::test]
async fn sections_go_round_and_each_tab_keeps_its_own() {
    let mut h = Harness::new();
    h.settle().await;
    assert_eq!(h.app.view(Runtime::LmStudio).section, Section::Installed);
    h.press(KeyCode::Left).await;
    assert_eq!(h.app.view(Runtime::LmStudio).section, Section::Health);
    h.press(KeyCode::Right).await;
    h.press(KeyCode::Right).await;
    assert_eq!(h.app.view(Runtime::LmStudio).section, Section::Browse(Scope::Catalog));

    h.press(KeyCode::Char('2')).await;
    assert_eq!(h.app.view(Runtime::Ollama).section, Section::Installed);
    let screen = h.screen();
    for expected in ["Installed", "Library", "Community", "Hugging Face", "Health"] {
        assert!(screen.contains(expected), "Ollama's sections should include {expected:?}\n{screen}");
    }
    h.press(KeyCode::Char('1')).await;
    assert_eq!(h.app.view(Runtime::LmStudio).section, Section::Browse(Scope::Catalog));
    assert!(h.screen().contains("Bonsai"));
}

#[tokio::test]
async fn filtering_and_sorting_what_is_installed() {
    let mut h = Harness::new();
    h.settle().await;
    h.press(KeyCode::Char('2')).await;
    h.press(KeyCode::Char('/')).await;
    h.type_text("gemma gguf").await;
    h.press(KeyCode::Enter).await;
    let view = h.app.view(Runtime::Ollama);
    assert_eq!(view.installed.len(), 1);
    assert_eq!(view.installed[0].id, "gemma4:12b-it-q4_K_M");
    // The other tabs are not filtered.
    assert_eq!(h.app.view(Runtime::LmStudio).installed.len(), 2);
    h.press(KeyCode::Esc).await;
    assert_eq!(h.app.view(Runtime::Ollama).installed.len(), 2);

    assert_eq!(h.app.view(Runtime::Ollama).installed[0].id, "gemma4:12b-it-q4_K_M");
    assert!(h.screen().contains("sort: name"));
    h.press(KeyCode::Char('s')).await;
    assert!(h.screen().contains("sort: largest"));
    assert_eq!(h.app.view(Runtime::Ollama).installed[0].id, "gemma4:12b-it-q4_K_M");
    h.press(KeyCode::Char('s')).await;
    h.press(KeyCode::Char('s')).await;
    assert!(h.screen().contains("sort: name"));
}

#[tokio::test]
async fn deleting_asks_first_and_refuses_bundled_models() {
    let mut h = Harness::new();
    h.settle().await;
    let bundled = h.app.view(Runtime::LmStudio).installed.iter().position(|i| i.bundled).expect("a bundled model");
    h.app.view_mut(Runtime::LmStudio).installed_state.select(Some(bundled));
    h.press(KeyCode::Char('d')).await;
    assert!(h.app.modal.is_none(), "a bundled model is not offered for deletion");

    h.press(KeyCode::Char('2')).await;
    let target = h.app.view(Runtime::Ollama).installed.iter().position(|i| i.id == "gemma4:12b-it-q4_K_M").expect("gemma");
    h.app.view_mut(Runtime::Ollama).installed_state.select(Some(target));
    h.press(KeyCode::Char('d')).await;
    assert!(matches!(h.app.modal, Some(Modal::Confirm { danger: true, .. })));
    assert!(h.screen().contains("Delete this model?"));
    // Enter must not confirm something that can't be undone.
    h.press(KeyCode::Enter).await;
    assert!(h.app.modal.is_some());
    h.press(KeyCode::Char('y')).await;
    assert!(h.app.all_installed().all(|i| i.id != "gemma4:12b-it-q4_K_M"));
    assert!(h.screen().contains("1 model ·"));
}

#[tokio::test]
async fn load_and_unload() {
    let mut h = Harness::new();
    h.settle().await;
    h.press(KeyCode::Char('2')).await;
    let target = h.app.view(Runtime::Ollama).installed.iter().position(|i| i.id == "qwen3.5:9b-nvfp4").expect("qwen in ollama");
    h.app.view_mut(Runtime::Ollama).installed_state.select(Some(target));
    h.press(KeyCode::Char('l')).await;
    assert!(h.app.view(Runtime::Ollama).selected_installed().expect("selected").is_loaded());
    h.press(KeyCode::Char('u')).await;
    assert!(!h.app.view(Runtime::Ollama).selected_installed().expect("selected").is_loaded());

    // The HF cache can't load anything; the app says why instead of failing.
    h.press(KeyCode::Char('3')).await;
    h.press(KeyCode::Char('l')).await;
    assert!(h.app.toast.as_ref().expect("a message").text.contains("storage"));
}

#[tokio::test]
async fn a_catalog_is_its_runtimes_alone_and_queues_a_build() {
    let mut h = Harness::new();
    h.settle().await;
    h.press(KeyCode::Char('2')).await;
    h.press(KeyCode::Right).await;
    assert_eq!(h.app.view(Runtime::Ollama).section, Section::Browse(Scope::Catalog));
    // Ollama's library, and nothing of LM Studio's catalog.
    let titles: Vec<&str> = h.app.view(Runtime::Ollama).models.iter().map(|f| f.title.as_str()).collect();
    assert_eq!(titles, ["gemma4", "qwen3.5", "mimo-v2.6"]);
    // What is installed from a model is marked in the list.
    assert!(h.screen().contains("✓ gemma4"));

    h.press(KeyCode::Char('/')).await;
    h.type_text("qwen").await;
    h.press(KeyCode::Enter).await;
    assert_eq!(h.app.view(Runtime::Ollama).models.len(), 1);
    h.press(KeyCode::Enter).await;
    assert_eq!(h.app.view(Runtime::Ollama).focus, Focus::Builds);
    let screen = h.screen();
    for expected in ["9b-nvfp4", "122b-q4_K_M", "On this Mac", "✶", "● fits", "✕ too big", "ollama pull qwen3.5:27b-nvfp4"] {
        assert!(screen.contains(expected), "builds should show {expected:?}\n{screen}");
    }
    assert!(!screen.contains("MLX-8bit"), "LM Studio's builds are not Ollama's to offer\n{screen}");
    let pane = h.app.view(Runtime::Ollama).pane.as_ref().expect("pane");
    assert!(pane.builds.iter().all(|b| b.runtime == Runtime::Ollama));
    // The pick is the largest that fits, as MLX, and the selection starts on it.
    assert_eq!(pane.pick.as_deref(), Some("ollama:qwen3.5:27b-nvfp4"));
    assert_eq!(h.app.view(Runtime::Ollama).selected_build().map(|b| b.key()), pane.pick);

    h.press(KeyCode::Enter).await;
    assert_eq!(h.app.queue.jobs.len(), 1);
    tokio::time::sleep(Duration::from_millis(400)).await;
    h.settle().await;
    assert_eq!(h.app.queue.jobs[0].status, JobStatus::Done);
    let build = h.app.queue.jobs[0].build.clone();
    assert!(h.app.is_installed(&build), "a finished download shows as installed");
    assert_eq!(h.app.installed_in(Runtime::Ollama).len(), 3);
}

#[tokio::test]
async fn a_search_can_be_typed_before_the_app_opens() {
    let cache = Cache::new(std::env::temp_dir().join(format!("llmpull-tui-test-{}", std::process::id())));
    let ctx = Context::with(cache, demo::hardware()).expect("context");
    let (tx, _rx) = mpsc::unbounded_channel();
    let mut app = App::new(ctx, demo::providers(Duration::from_millis(200)), tx, false);
    app.open_search("qwen".into());
    assert_eq!(app.view(Runtime::LmStudio).section, Section::Browse(Scope::Catalog));
    assert_eq!(app.view(Runtime::Ollama).section, Section::Browse(Scope::Catalog));
    assert_eq!(app.view(Runtime::HfCache).section, Section::Browse(Scope::HuggingFace));
    assert!(Runtime::ALL.iter().all(|runtime| app.view(*runtime).query.text == "qwen"));
}

#[tokio::test]
async fn downloads_stop_start_and_remove() {
    let mut h = Harness::new();
    h.settle().await;
    h.press(KeyCode::Right).await;
    h.press(KeyCode::Enter).await;
    h.app.handle(Event::Key(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)));
    assert_eq!(h.app.queue.jobs.len(), 1);
    // The model it is a build of is marked in the catalog while it downloads.
    assert!(h.screen().contains("↓ Gemma 4"));
    h.app.handle(Event::Key(KeyEvent::new(KeyCode::Char('4'), KeyModifiers::NONE)));
    assert_eq!(h.app.tab, Tab::Downloads);
    h.app.handle(Event::Key(KeyEvent::new(KeyCode::Char(' '), KeyModifiers::NONE)));
    assert_eq!(h.app.queue.jobs[0].status, JobStatus::Stopped);
    h.settle().await;
    assert!(h.screen().contains("stopped"));
    h.press(KeyCode::Char('x')).await;
    assert!(h.app.queue.jobs.is_empty());
    assert!(h.screen().contains("Nothing queued"));
}

#[tokio::test]
async fn health_shows_the_runtime_and_fixes_its_findings() {
    let mut h = Harness::new();
    h.settle().await;
    // LM Studio has nothing wrong; the HF cache has a broken model.
    h.press(KeyCode::Left).await;
    let screen = h.screen();
    for expected in ["Apple M1 Max", "64 GB unified", "Metal's own limit", "Health check", "start over", "Nothing wrong"] {
        assert!(screen.contains(expected), "LM Studio's health should show {expected:?}\n{screen}");
    }
    assert!(!screen.contains("missing 1 of 2 weight files"), "{screen}");

    h.press(KeyCode::Char('3')).await;
    h.press(KeyCode::Left).await;
    let screen = h.screen();
    for expected in ["missing 1 of 2 weight files", "resume where they left off", "Delete the folder"] {
        assert!(screen.contains(expected), "the HF cache's health should show {expected:?}\n{screen}");
    }
    h.press(KeyCode::Enter).await;
    assert!(matches!(h.app.modal, Some(Modal::Confirm { .. })));
    h.press(KeyCode::Char('y')).await;
    h.settle().await;
    assert!(h.app.findings_in(Runtime::HfCache).is_empty());
    assert!(h.screen().contains("Nothing wrong"));
}

#[tokio::test]
async fn help_draws_on_any_screen() {
    let mut h = Harness::new();
    h.settle().await;
    h.press(KeyCode::Char('?')).await;
    let screen = h.screen();
    for expected in ["any key closes", "the tab's sections", "load into memory", "fix everything that can be fixed"] {
        assert!(screen.contains(expected), "help should show {expected:?}\n{screen}");
    }
    // Where it doesn't fit, it scrolls, and stops at its end.
    let screen = h.screen_of(80, 24);
    assert!(screen.contains("the tab's sections") && screen.contains("for the rest") && !screen.contains("fix everything"), "{screen}");
    for _ in 0..60 {
        h.press(KeyCode::Down).await;
    }
    let screen = h.screen_of(80, 24);
    assert!(screen.contains("fix everything that can be fixed") && !screen.contains("the tab's sections"), "{screen}");
    assert!(matches!(h.app.modal, Some(Modal::Help(scroll)) if scroll < 30), "it stopped at the end");
    h.press(KeyCode::Esc).await;
    assert!(h.app.modal.is_none());
}

#[tokio::test]
async fn a_narrow_terminal_keeps_every_tab() {
    let mut h = Harness::new();
    h.settle().await;
    let screen = h.screen_of(80, 24);
    let header = screen.lines().next().unwrap_or_default();
    for expected in ["1 LM Studio", "2 Ollama", "3 HF cache", "4 Downloads"] {
        assert!(header.contains(expected), "the header should show {expected:?}\n{header}");
    }
    // On a phone their names are shortened rather than cut off.
    let screen = h.screen_of(44, 20);
    let header = screen.lines().next().unwrap_or_default();
    for expected in ["1 LMS", "2 Ollama ↑1", "3 HF !1", "4 Queue"] {
        assert!(header.contains(expected), "the narrow header should show {expected:?}\n{header}");
    }
}

/// The colour of the cell where `text` starts, on a screen 150 wide.
fn color_of(h: &mut Harness, text: &str) -> ratatui::style::Color {
    let mut terminal = Terminal::new(TestBackend::new(150, 42)).expect("terminal");
    terminal.draw(|frame| ui::draw(frame, &mut h.app)).expect("draw");
    let buffer = terminal.backend().buffer().clone();
    for y in 0..buffer.area.height {
        let line: Vec<&str> = (0..buffer.area.width).map(|x| buffer[(x, y)].symbol()).collect();
        if let Some(at) = line.concat().find(text) {
            // Byte offset to column: every symbol before it is one cell.
            let column = line.concat()[..at].chars().count() as u16;
            return buffer[(column, y)].fg;
        }
    }
    panic!("{text:?} is not on screen");
}

#[tokio::test]
async fn each_runtime_wears_its_own_colour() {
    let mut h = Harness::new();
    h.settle().await;
    let mut seen = Vec::new();
    for (key, corner) in [('1', "╭ LM Studio"), ('2', "╭ Ollama"), ('3', "╭ HF cache")] {
        h.press(KeyCode::Char(key)).await;
        let Tab::Runtime(runtime) = h.app.tab else { panic!("a runtime's tab") };
        let color = color_of(&mut h, corner);
        assert_eq!(color, super::theme::runtime_color(runtime), "{runtime}'s border is its colour");
        assert_eq!(color_of(&mut h, "Installed"), color, "and so is the section on screen");
        seen.push(color);
    }
    seen.dedup();
    assert_eq!(seen.len(), 3, "no two runtimes share a colour");
}

#[tokio::test]
async fn a_site_is_searched_as_the_typing_pauses() {
    let mut h = Harness::new();
    h.settle().await;
    h.press(KeyCode::Char('2')).await;
    h.press(KeyCode::Right).await;
    h.press(KeyCode::Right).await;
    assert_eq!(h.app.view(Runtime::Ollama).section, Section::Browse(Scope::Community));
    h.press(KeyCode::Char('/')).await;
    h.type_text("llama").await;
    // What is typed is in sight even on a phone, and nothing claims there are no matches yet.
    let screen = h.screen_of(44, 20);
    assert!(screen.contains("/ llama") && !screen.contains("Nothing matches"), "{screen}");
    assert!(h.app.view(Runtime::Ollama).models.is_empty(), "not asked at every letter");
    for _ in 0..3 {
        h.app.handle(Event::Tick);
    }
    h.settle().await;
    let titles: Vec<&str> = h.app.view(Runtime::Ollama).models.iter().map(|f| f.title.as_str()).collect();
    assert_eq!(titles, ["someone/llama-tuned"], "asked without enter being pressed");

    // Esc while typing takes the search away again, and the results with it.
    h.type_text("x").await;
    h.press(KeyCode::Esc).await;
    assert!(h.app.editing.is_none());
    assert!(h.app.view(Runtime::Ollama).query.text.is_empty() && h.app.view(Runtime::Ollama).models.is_empty());

    // Enter doesn't wait for the pause.
    h.press(KeyCode::Char('/')).await;
    h.type_text("qwen").await;
    h.press(KeyCode::Enter).await;
    assert_eq!(h.app.view(Runtime::Ollama).models.len(), 1);
    assert_eq!(h.app.view(Runtime::Ollama).query.text, "qwen", "enter keeps what was typed");
}

#[tokio::test]
async fn a_phone_shows_one_list_at_a_time() {
    let mut h = Harness::new();
    h.settle().await;
    // The names of the models, not columns with no room for them.
    let screen = h.screen_of(44, 20);
    assert!(screen.contains("Nomic Embed Text v1.5") && screen.contains("Qwen3.5 9B") && screen.contains("9.6 GB"), "{screen}");
    assert!(screen.lines().all(|line| line.chars().count() <= 44));

    h.press(KeyCode::Right).await;
    let screen = h.screen_of(44, 20);
    assert!(screen.contains("Gemma 4") && screen.contains("Bonsai") && !screen.contains("shows the builds"), "the catalog has the screen to itself\n{screen}");
    h.press(KeyCode::Char('/')).await;
    h.type_text("qwen").await;
    let screen = h.screen_of(44, 20);
    assert!(screen.contains("/ qwen") && !screen.contains("Gemma 4"), "{screen}");
    h.press(KeyCode::Enter).await;

    // Opening a model swaps the list for its builds; esc swaps back.
    h.press(KeyCode::Enter).await;
    let screen = h.screen_of(44, 20);
    assert!(screen.contains("╭ Qwen3.5") && screen.contains("Quant") && screen.contains("8bit") && !screen.contains("Pulls"), "{screen}");
    h.press(KeyCode::Enter).await;
    h.press(KeyCode::Esc).await;
    assert!(h.screen_of(44, 20).contains("Pulls"));

    h.press(KeyCode::Char('4')).await;
    let screen = h.screen_of(44, 20);
    assert!(screen.contains("LM Studio") && screen.lines().all(|line| line.chars().count() <= 44), "{screen}");
}

#[tokio::test]
async fn every_cell_wears_the_theme() {
    use ratatui::style::Color;
    let mut h = Harness::new();
    h.settle().await;
    h.press(KeyCode::Char('?')).await;
    let mut terminal = Terminal::new(TestBackend::new(120, 40)).expect("terminal");
    terminal.draw(|frame| ui::draw(frame, &mut h.app)).expect("draw");
    let mut buffer = terminal.backend().buffer().clone();
    super::theme::paint_as(&mut buffer, true);
    // Pop-ups and blank space included: nothing falls through to the terminal's own colours.
    assert!(buffer.content.iter().all(|cell| matches!(cell.fg, Color::Rgb(..)) && matches!(cell.bg, Color::Rgb(..))));
    assert!(buffer.content.iter().any(|cell| cell.bg == super::theme::BACKGROUND));
    // Without 24-bit colour, everything is one of the 256.
    super::theme::paint_as(&mut buffer, false);
    assert!(buffer.content.iter().all(|cell| matches!(cell.fg, Color::Indexed(_)) && matches!(cell.bg, Color::Indexed(_))));
}

/// The symbols outside plain ASCII that the app may draw: each one checked to
/// exist in JetBrains Mono, so a terminal set to it never borrows a glyph
/// (and its width) from another font. Add to it only after checking the font.
const IN_JETBRAINS_MONO: &str = "·—…←↑→↓⌃⏎─│╭╮╯╰━╌▏■□◆○◌●◔◕✓✕✶▖▘▝▗";

#[tokio::test]
async fn only_symbols_the_font_has() {
    let mut h = Harness::new();
    h.settle().await;
    let mut seen = String::new();
    use KeyCode::{Char, Enter, Esc, Left, Right};
    // Installed, the keys, a catalog, a model's builds, the queue with a download in it, health with a finding.
    for keys in [vec![], vec![Char('?')], vec![Esc, Right], vec![Enter], vec![Enter, Char('4')], vec![Char('3'), Left]] {
        for key in keys {
            h.press(key).await;
        }
        seen.push_str(&h.screen());
    }
    assert!(seen.contains("Health check") && seen.contains("Progress") && seen.contains("On this Mac") && seen.contains("Delete the folder"), "the walk reached every view");
    let strangers: std::collections::BTreeSet<char> = seen.chars().filter(|c| !c.is_ascii() && !IN_JETBRAINS_MONO.contains(*c)).collect();
    assert!(strangers.is_empty(), "not checked against JetBrains Mono: {strangers:?}");
}

#[tokio::test]
async fn a_filter_shows_the_shorter_list_from_its_top() {
    let mut h = Harness::new();
    h.settle().await;
    h.press(KeyCode::Right).await;
    h.press(KeyCode::Char('/')).await;
    h.type_text("qwen").await;
    h.press(KeyCode::Enter).await;
    h.press(KeyCode::Enter).await;
    // Far down the list of builds, on a screen too short to show them all.
    h.press(KeyCode::Char('G')).await;
    let mut terminal = Terminal::new(TestBackend::new(150, 20)).expect("terminal");
    terminal.draw(|frame| ui::draw(frame, &mut h.app)).expect("draw");
    assert!(h.app.view(Runtime::LmStudio).pane.as_ref().expect("pane").state.offset() > 0, "the list scrolled");

    h.press(KeyCode::Char('/')).await;
    h.type_text("9b mlx").await;
    h.press(KeyCode::Enter).await;
    terminal.draw(|frame| ui::draw(frame, &mut h.app)).expect("draw");
    let pane = h.app.view(Runtime::LmStudio).pane.as_ref().expect("pane");
    assert_eq!(pane.rows.len(), 2);
    assert_eq!(pane.state.offset(), 0, "both are on screen, not just the selected one");
}

#[test]
fn long_values_wrap_at_spaces_and_long_words_are_cut() {
    assert_eq!(ui::wrap("models there are loaded by mlx-lm", 12), ["models there", "are loaded", "by mlx-lm"]);
    assert_eq!(ui::wrap("in /a/very/long/path", 8), ["in", "/a/very/", "long/pat", "h"]);
    assert_eq!(ui::wrap("", 8), [""]);
}

#[tokio::test]
async fn every_section_fits_a_small_terminal() {
    let mut h = Harness::new();
    h.settle().await;
    use KeyCode::{Char, Enter, Left, Right};
    for (keys, expected) in [(vec![], "Qwen3.5 9B"), (vec![Right], "Gemma 4"), (vec![Enter], "On this Mac"), (vec![Char('3'), Left], "Delete the folder"), (vec![Char('4')], "Nothing queued")] {
        for key in keys {
            h.press(key).await;
        }
        let screen = h.screen_of(80, 24);
        assert!(screen.contains(expected), "at 80 by 24 it should show {expected:?}\n{screen}");
    }
}
