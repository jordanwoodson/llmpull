//! Drawing. Nothing here changes what the app knows; it only shows it.

use llmpull_core::hardware::Pressure;
use llmpull_core::*;
use ratatui::Frame;
use ratatui::layout::{Constraint, Layout, Margin, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Cell, Clear, Paragraph, Row, Table, Wrap};

use super::app::*;
use super::theme::{self, ACCENT, BAD, GOOD, MUTED, WARN};
use crate::queue::{Job, JobStatus};

/// Narrower than this is a phone, or a sliver of a desktop: one list at a
/// time, with only the columns that say what a row is.
const COMPACT: u16 = 80;

/// The colour a tab wears: its runtime's, so no two runtimes look alike.
fn tab_color(tab: Tab) -> Color {
    match tab {
        Tab::Runtime(runtime) => theme::runtime_color(runtime),
        Tab::Downloads => ACCENT,
    }
}

pub fn draw(frame: &mut Frame, app: &mut App) {
    theme::set_accent(tab_color(app.tab));
    let strip = app.tab != Tab::Downloads && app.queue.unfinished() > 0;
    let [header, body, downloads, footer] =
        Layout::vertical([Constraint::Length(1), Constraint::Min(3), Constraint::Length(strip as u16), Constraint::Length(1)]).areas(frame.area());
    draw_header(frame, header, app);
    match app.tab {
        Tab::Runtime(runtime) => draw_runtime(frame, body, app, runtime),
        Tab::Downloads => draw_downloads(frame, body, app),
    }
    if strip {
        frame.render_widget(Paragraph::new(queue_summary(app, downloads.width < COMPACT, true)), downloads);
    }
    draw_footer(frame, footer, app);
    match app.modal {
        Some(Modal::Help(scroll)) => app.modal = Some(Modal::Help(draw_help(frame, scroll))),
        Some(_) => draw_modal(frame, app),
        None => {}
    }
    theme::paint(frame.buffer_mut());
}

fn panel(title: impl Into<Line<'static>>, focused: bool) -> Block<'static> {
    Block::bordered().border_type(BorderType::Rounded).border_style(if focused { theme::accent() } else { theme::muted() }).title(title.into())
}

fn key(keys: &'static str, what: &'static str) -> [Span<'static>; 2] {
    [Span::styled(keys, theme::accent()), Span::styled(format!(" {what}   "), theme::muted())]
}

fn right(text: impl Into<String>) -> Cell<'static> {
    Cell::from(Line::from(text.into()).right_aligned())
}

/// '1 model', '3 models'.
fn plural(count: usize, noun: &str) -> String {
    format!("{count} {noun}{}", if count == 1 { "" } else { "s" })
}

fn dim(text: impl Into<String>) -> Span<'static> {
    Span::styled(text.into(), theme::muted())
}

fn warning(text: &str, limit: usize) -> Span<'static> {
    Span::styled(format!(" {} ", fmt::ellipsize(text, limit)), Style::new().fg(WARN))
}

/// `text` broken at spaces into lines of at most `width` characters. A word
/// longer than a line (a path, say) is cut across lines.
pub(super) fn wrap(text: &str, width: usize) -> Vec<String> {
    let width = width.max(1);
    let mut lines: Vec<String> = Vec::new();
    let mut line = String::new();
    for word in text.split_whitespace() {
        let mut word: Vec<char> = word.chars().collect();
        if !line.is_empty() && line.chars().count() + 1 + word.len() > width {
            lines.push(std::mem::take(&mut line));
        }
        while word.len() > width {
            let rest = word.split_off(width);
            lines.push(word.into_iter().collect());
            word = rest;
        }
        if !line.is_empty() {
            line.push(' ');
        }
        line.extend(word);
    }
    lines.push(line);
    lines
}

// ── header and footer ───────────────────────────────────────────────────

/// The tabs, each in its own colour and the one on screen as a block of it.
/// Only what needs attention is marked: a runtime that isn't running, newer
/// builds, problems, downloads in the queue.
fn tabs_line(app: &App, short: bool) -> Line<'static> {
    let mut spans = Vec::new();
    for (index, tab) in Tab::ALL.iter().enumerate() {
        let color = tab_color(*tab);
        let on = *tab == app.tab;
        let tint = |other: Color| if on { Style::new().fg(color).add_modifier(Modifier::BOLD | Modifier::REVERSED) } else { Style::new().fg(other) };
        spans.push(Span::styled(format!(" {} ", index + 1), tint(MUTED)));
        if let Tab::Runtime(runtime) = tab
            && app.statuses.get(runtime).is_some_and(|status| !status.running)
        {
            spans.push(Span::styled("○ ", tint(BAD)));
        }
        let name = match (tab, short) {
            (Tab::Runtime(Runtime::LmStudio), true) => "LMS",
            (Tab::Runtime(Runtime::HfCache), true) => "HF",
            (Tab::Downloads, true) => "Queue",
            _ => tab.label(),
        };
        spans.push(Span::styled(name, tint(color)));
        let marks = match tab {
            Tab::Runtime(runtime) => [("↑", app.updates_available(*runtime), WARN), ("!", app.problems(*runtime), BAD)],
            Tab::Downloads => [("", app.queue.unfinished(), color), ("", 0, color)],
        };
        for (mark, count, color) in marks {
            if count > 0 {
                spans.push(Span::styled(format!(" {mark}{count}"), tint(color)));
            }
        }
        spans.push(Span::styled(" ", tint(color)));
        if !short {
            spans.push(Span::raw("  "));
        }
    }
    Line::from(spans)
}

fn draw_header(frame: &mut Frame, area: Rect, app: &App) {
    let brand = Line::from(Span::styled(" ◆ llmpull  ", Style::new().fg(ACCENT).add_modifier(Modifier::BOLD)));
    // On a phone the names are shortened, so that every tab stays in sight.
    let tabs = Some(tabs_line(app, false)).filter(|tabs| tabs.width() <= area.width as usize).unwrap_or_else(|| tabs_line(app, true));

    let pressure = match app.memory.pressure {
        Pressure::Normal => MUTED,
        Pressure::Warning => WARN,
        Pressure::Critical => BAD,
    };
    let memory = Line::from(Span::styled(format!("{} for models · {}% free ", fmt::human_memory(app.ctx.hw.gpu_budget()), app.memory.free_percent), Style::new().fg(pressure)));

    // On a narrow terminal the tabs matter most: the memory goes first, then the name.
    let (brand_width, tabs_width, memory_width) = (brand.width() as u16, tabs.width() as u16, memory.width() as u16);
    let brand_width = if area.width >= brand_width + tabs_width { brand_width } else { 0 };
    let memory_width = if area.width >= brand_width + tabs_width + memory_width { memory_width } else { 0 };
    let [brand_area, tabs_area, memory_area] = Layout::horizontal([Constraint::Length(brand_width), Constraint::Min(0), Constraint::Length(memory_width)]).areas(area);
    frame.render_widget(Paragraph::new(brand), brand_area);
    frame.render_widget(Paragraph::new(tabs), tabs_area);
    frame.render_widget(Paragraph::new(memory), memory_area);
}

fn draw_footer(frame: &mut Frame, area: Rect, app: &App) {
    // The two keys that lead everywhere else stay in sight however narrow the screen.
    let mut always: Vec<Span> = Vec::new();
    if app.pending > 0 {
        always.push(Span::styled(format!("{} working   ", theme::spinner(app.ticks)), theme::accent()));
    }
    if app.editing.is_none() {
        always.extend([Span::styled("?", theme::accent()), dim(" keys   "), Span::styled("q", theme::accent()), dim(" quit ")]);
    }
    let always = Line::from(always);
    let [main, side] = Layout::horizontal([Constraint::Min(0), Constraint::Length(always.width() as u16)]).areas(area);
    frame.render_widget(Paragraph::new(always), side);

    if let Some(toast) = &app.toast {
        let color = match toast.level {
            Level::Info => theme::accent_color(),
            Level::Good => GOOD,
            Level::Warn => WARN,
            Level::Bad => BAD,
        };
        frame.render_widget(Paragraph::new(Span::styled(format!(" {}", toast.text), Style::new().fg(color))), main);
        return;
    }
    // As many hints as fit whole, the most useful first.
    let mut spans = vec![Span::raw(" ")];
    let mut room = main.width.saturating_sub(1) as usize;
    let mut add = |pairs: &[(&'static str, &'static str)]| {
        for (keys, what) in pairs {
            let pair = key(keys, what);
            let width = pair.iter().map(Span::width).sum::<usize>();
            // Its trailing space may run off the end, but a gap before what follows stays.
            if width > room + 2 {
                room = 0;
                return;
            }
            room = room.saturating_sub(width);
            spans.extend(pair);
        }
    };
    if app.editing.is_some() {
        add(&[("⏎", "done"), ("esc", "clear")]);
    } else {
        match app.tab {
            Tab::Runtime(runtime) => {
                let view = app.view(runtime);
                match view.section {
                    Section::Installed => add(&[("l", "load"), ("u", "unload"), ("d", "delete"), ("/", "filter"), ("s", "sort"), ("c", "check for updates"), ("U", "update")]),
                    Section::Browse(_) if view.focus == Focus::Builds => add(&[("⏎", "download / cancel"), ("esc", "back"), ("/", "filter"), ("y", "copy command")]),
                    Section::Browse(_) => add(&[("⏎", "builds"), ("/", "search"), ("s", "sort"), ("o", "web page")]),
                    Section::Health => add(&[("⏎", "fix"), ("A", "fix all"), ("r", "check again")]),
                }
                if !(matches!(view.section, Section::Browse(_)) && view.focus == Focus::Builds) {
                    add(&[("← →", "section")]);
                }
            }
            Tab::Downloads => add(&[("space", "stop / start"), ("x", "remove"), ("[ ]", "reorder"), ("P", "all"), ("+ -", "at once"), ("c", "clear done")]),
        }
        add(&[("1-4", "tab")]);
    }
    frame.render_widget(Paragraph::new(Line::from(spans)), main);
}

/// '2 downloading · 1 waiting · 11.2 GB left · 42.8 MB/s · ETA 4m 21s · 2 at a time'
fn queue_summary(app: &App, brief: bool, with_hint: bool) -> Line<'static> {
    let queue = &app.queue;
    let mut parts: Vec<String> = Vec::new();
    let mut count = |status: JobStatus, word: &str| {
        let n = queue.count(&status);
        if n > 0 {
            parts.push(format!("{n} {word}"));
        }
    };
    count(JobStatus::Active, "downloading");
    count(JobStatus::Waiting, "waiting");
    count(JobStatus::Stopped, "stopped");
    count(JobStatus::Failed(String::new()), "failed");
    count(JobStatus::Done, "done");
    if queue.active() > 0 {
        if !brief {
            parts.push(format!("{} left", fmt::human_bytes(queue.remaining())));
            parts.push(format!("{}/s", fmt::human_bytes(queue.speed() as u64)));
        }
        parts.push(format!("ETA {}", fmt::human_duration(queue.eta())));
    }
    if !brief || parts.is_empty() {
        parts.push(format!("{} at a time", queue.concurrency));
    }
    let mut spans = vec![Span::styled(if queue.active() > 0 { " ↓ " } else { " ◌ " }, Style::new().fg(ACCENT)), Span::raw(parts.join(" · ")), Span::raw(" ")];
    if with_hint && !brief {
        spans.push(dim("   4 shows the queue"));
    }
    Line::from(spans)
}

// ── a runtime's tab ─────────────────────────────────────────────────────

fn draw_runtime(frame: &mut Frame, area: Rect, app: &mut App, runtime: Runtime) {
    let [bar, body] = Layout::vertical([Constraint::Length(1), Constraint::Min(3)]).areas(area);
    draw_sections(frame, bar, app, runtime);
    match app.view(runtime).section {
        Section::Installed => draw_installed(frame, body, app, runtime),
        Section::Browse(scope) => draw_browse(frame, body, app, runtime, scope),
        Section::Health => draw_health(frame, body, app, runtime),
    }
}

/// The tab's sections, and how the one on screen is sorted where there is room to say.
fn draw_sections(frame: &mut Frame, area: Rect, app: &App, runtime: Runtime) {
    let view = app.view(runtime);
    let strip = |gap: usize, short: bool| {
        let mut spans = vec![Span::raw(" ")];
        for (index, section) in Section::of(runtime).iter().enumerate() {
            if index > 0 {
                spans.push(Span::raw(" ".repeat(gap)));
            }
            let style = if *section == view.section { theme::accent().add_modifier(Modifier::BOLD | Modifier::UNDERLINED) } else { theme::muted() };
            let label = if short && *section == Section::Browse(Scope::HuggingFace) { "HF" } else { section.label(runtime) };
            spans.push(Span::styled(label, style));
            if *section == Section::Health && app.problems(runtime) > 0 {
                spans.push(Span::styled(format!(" !{}", app.problems(runtime)), Style::new().fg(BAD)));
            }
        }
        Line::from(spans)
    };
    // Spread out where there is room; closer together, and 'HF' for short, on a phone.
    let sections = [(3, false), (2, false), (2, true), (1, true)].into_iter().map(|(gap, short)| strip(gap, short)).find(|line| line.width() <= area.width as usize).unwrap_or_else(|| strip(1, true));
    let sort = match view.section {
        Section::Installed => format!("sort: {} ", app.installed_sort.label()),
        Section::Browse(_) => format!("sort: {} ", app.browse_sort.label()),
        Section::Health => String::new(),
    };
    let sort = Line::from(dim(sort));
    let sort_width = if sections.width() + 2 + sort.width() <= area.width as usize { sort.width() as u16 } else { 0 };
    let [left, right_area] = Layout::horizontal([Constraint::Min(0), Constraint::Length(sort_width)]).areas(area);
    frame.render_widget(Paragraph::new(sections), left);
    frame.render_widget(Paragraph::new(sort), right_area);
}

/// The top border of a runtime's list: whose list it is, and what is typed
/// into its filter or search, where neither can fall off a narrow screen.
fn list_title(runtime: Runtime, input: &Input, editing: bool) -> Vec<Span<'static>> {
    let mut spans = vec![Span::styled(format!(" {runtime} "), theme::accent().add_modifier(Modifier::BOLD))];
    if editing || !input.text.is_empty() {
        spans.push(dim("/ "));
        spans.push(Span::styled(input.text.clone(), if editing { theme::accent() } else { Style::new() }));
        spans.push(Span::styled(if editing { "▏ " } else { " " }, theme::accent()));
    }
    spans
}

// ── installed ───────────────────────────────────────────────────────────

fn draw_installed(frame: &mut Frame, area: Rect, app: &mut App, runtime: Runtime) {
    // On a phone the list is names and sizes; the rest is in the details under it.
    let tight = area.width < COMPACT;
    let roomy = area.width >= 100;
    // The details of the selected model go under the list: in short where the screen is small, and not at all where it is tiny.
    let brief = tight || area.height < 22;
    let details = match app.view(runtime).installed.len() {
        0 => 0,
        _ if area.height < 11 => 0,
        _ if brief => 5,
        _ => 8,
    };
    let [table_area, detail_area] = Layout::vertical([Constraint::Min(4), Constraint::Length(details)]).areas(area);

    let view = app.view(runtime);
    let total: u64 = view.installed.iter().map(|i| i.size_bytes).sum();
    let mut title = list_title(runtime, &view.filter, app.editing == Some(Editing::Filter));
    if let Some(status) = app.statuses.get(&runtime).filter(|status| !status.running) {
        title.push(warning(if status.detail.is_empty() { "not running" } else { &status.detail }, 90));
    }
    let block = panel(Line::from(title), true).title_bottom(Line::from(format!(" {} · {} ", plural(view.installed.len(), "model"), fmt::human_bytes(total))).right_aligned());

    if view.installed.is_empty() {
        let text = if let Some(error) = app.installed_errors.get(&runtime) {
            format!("{runtime} couldn't list its models: {error}")
        } else if !app.installed.contains_key(&runtime) {
            format!("Asking {runtime} what it has…")
        } else if app.installed_in(runtime).is_empty() {
            let next = Section::of(runtime).get(1).map(|s| s.label(runtime)).unwrap_or_default();
            format!("Nothing installed here yet. → goes to {next}, where there are models to get.")
        } else {
            "Nothing matches the filter. esc clears it.".into()
        };
        frame.render_widget(Paragraph::new(Span::styled(text, theme::muted())).wrap(Wrap { trim: true }).block(block), table_area);
    } else {
        // Each column with the width it needs and whether this screen has room for it.
        let columns = [
            ("", Constraint::Length(3), true),
            ("Model", Constraint::Fill(1), true),
            ("Fmt", Constraint::Length(4), !tight),
            ("Params", Constraint::Length(6), roomy),
            ("Quantization", Constraint::Length(12), !tight),
            ("     Size", Constraint::Length(9), true),
            ("  Ctx", Constraint::Length(5), roomy),
            (" Age", Constraint::Length(4), roomy),
        ];
        let shown = |cells: Vec<Cell<'static>>| cells.into_iter().zip(columns).filter(|(_, column)| column.2).map(|(cell, _)| cell);
        let rows: Vec<Row> = view
            .installed
            .iter()
            .map(|item| {
                let update = matches!(app.updates.get(&item.key()), Some(UpdateState::Available(_)));
                let marks = Line::from(vec![
                    Span::styled(if item.is_loaded() { "●" } else { " " }, Style::new().fg(GOOD)),
                    Span::styled(if item.health.is_broken() { "!" } else { " " }, Style::new().fg(BAD).add_modifier(Modifier::BOLD)),
                    Span::styled(if update { "↑" } else { " " }, Style::new().fg(WARN)),
                ]);
                let mut name = vec![Span::raw(item.name.clone())];
                if item.kind == Kind::Embedding {
                    name.push(dim("  embedding"));
                }
                if item.bundled {
                    name.push(dim("  bundled"));
                }
                Row::new(shown(vec![
                    Cell::from(marks),
                    Cell::from(Line::from(name)),
                    Cell::from(theme::format_span(item.format)),
                    Cell::from(item.params.to_uppercase()),
                    Cell::from(item.quant.label.clone()),
                    right(fmt::human_bytes(item.size_bytes)),
                    right(item.context.map(fmt::human_context).unwrap_or_else(|| "—".into())),
                    right(fmt::relative_time(item.modified)),
                ]))
            })
            .collect();
        let widths = columns.iter().filter(|column| column.2).map(|column| column.1);
        let mut table = Table::new(rows, widths).block(block).row_highlight_style(theme::selected(true)).column_spacing(if tight { 1 } else { 2 });
        if !tight {
            table = table.header(Row::new(shown(columns.iter().map(|column| Cell::from(column.0)).collect())).style(theme::header()));
        }
        frame.render_stateful_widget(table, table_area, &mut app.view_mut(runtime).installed_state);
    }

    if details > 0 {
        draw_installed_detail(frame, detail_area, app, runtime, brief);
    }
}

/// Everything about the selected model, a fact to a line. In brief, three
/// lines: what it is, whether it is loaded, and what most needs saying about it.
fn draw_installed_detail(frame: &mut Frame, area: Rect, app: &App, runtime: Runtime, brief: bool) {
    let Some(item) = app.view(runtime).selected_installed() else { return };
    let label = |text: &'static str| Span::styled(if brief { String::new() } else { format!("{text:<10}") }, theme::muted());

    let mut what = vec![label("Model"), theme::format_span(item.format)];
    if item.quant.is_known() {
        what.push(Span::raw(format!(" · {}", item.quant.label)));
        let (_, words) = if item.quant.bits > 0.0 && quant::bits(&item.quant.label) == 0.0 { quant::quality_of_bits(item.quant.bits) } else { quant::quality(&item.quant.label) };
        if !words.is_empty() && !brief {
            what.push(dim(format!(" ({words})")));
        }
    }
    if brief {
        // What the list has no room to say.
        if !item.params.is_empty() {
            what.push(Span::raw(format!(" · {}", item.params.to_uppercase())));
        }
        if let Some(context) = item.context {
            what.push(Span::raw(format!(" · {} context", fmt::human_context(context))));
        }
    } else if !item.arch.is_empty() {
        what.push(dim(format!(" · {}", item.arch)));
    }
    if !item.capabilities.is_empty() {
        what.push(dim(format!(" · {}", item.capabilities.join(" "))));
    }

    let place = item.path.as_ref().map(|p| p.display().to_string()).unwrap_or_else(|| format!("in {}'s own store", item.runtime));
    let place = Line::from(vec![label("Where"), Span::raw(place)]);
    let name = if brief { Line::from(dim(item.id.clone())) } else { Line::from(vec![label("Name"), Span::raw(item.id.clone()), dim("   y copies it")]) };

    let memory = match item.loaded.as_slice() {
        [] => {
            let need = fit::estimate(item.size_bytes, &app.ctx.hw);
            let would = if brief { "needs" } else { "would need" };
            let estimate = if need.need_bytes > 0 { format!("not loaded · {would} about {}", fmt::human_bytes(need.need_bytes)) } else { "not loaded".into() };
            vec![dim(estimate), Span::raw("  "), theme::fit_span(&need)]
        }
        loaded => {
            let mut spans = vec![Span::styled("● loaded", Style::new().fg(GOOD))];
            for instance in loaded {
                let mut facts: Vec<String> = Vec::new();
                if instance.size_bytes > 0 {
                    facts.push(fmt::human_bytes(instance.size_bytes));
                }
                if let Some(context) = instance.context {
                    facts.push(format!("{} context", fmt::human_context(context)));
                }
                if let Some(expires) = instance.expires {
                    let seconds = (expires - chrono::Utc::now()).num_seconds().max(0) as f64;
                    facts.push(format!("unloads in {}", fmt::human_duration(Some(seconds))));
                }
                spans.push(Span::raw(format!("  {}", facts.join(" · "))));
            }
            spans
        }
    };
    let memory = Line::from([vec![label("Memory")], memory].concat());

    let broken = match &item.health {
        Health::Broken(problem) => Some(vec![Span::styled(format!("broken: {problem}"), Style::new().fg(BAD)), dim("   Health has the fix")]),
        _ => None,
    };
    let newer = match app.updates.get(&item.key()) {
        Some(UpdateState::Available(detail)) => Some(vec![Span::styled(format!("newer build available: {detail}"), Style::new().fg(WARN)), dim("   U fetches it")]),
        _ => None,
    };
    let lines = if brief {
        // The third line is what is wrong, when something is; otherwise the name to call it by.
        vec![Line::from(what), memory, broken.or(newer).map(Line::from).unwrap_or(name)]
    } else {
        let health = broken.unwrap_or_else(|| match item.health {
            Health::Ok => vec![Span::styled("complete", Style::new().fg(GOOD))],
            _ => vec![dim("not checked")],
        });
        let update = newer.unwrap_or_else(|| match app.updates.get(&item.key()) {
            Some(UpdateState::Current) => vec![dim("this is the build currently published")],
            _ => vec![dim("not known")],
        });
        vec![Line::from(what), place, name, memory, Line::from([vec![label("Files")], health].concat()), Line::from([vec![label("Upstream")], update].concat())]
    };

    let title = Line::from(vec![Span::raw(" "), Span::styled(item.name.clone(), theme::bold()), Span::raw(" ")]);
    frame.render_widget(Paragraph::new(lines).block(panel(title, false)), area);
}

// ── catalogs ────────────────────────────────────────────────────────────

fn draw_browse(frame: &mut Frame, area: Rect, app: &mut App, runtime: Runtime, scope: Scope) {
    // A phone has room for one thing: the list, or the builds of the model opened from it.
    if area.width < COMPACT {
        match app.view(runtime).focus {
            Focus::List => draw_models(frame, area, app, runtime, scope, true),
            Focus::Builds => draw_pane(frame, area, app, runtime, true),
        }
        return;
    }
    let wide = area.width >= 130;
    // Repositories have longer names than the models of a catalog.
    let list = if scope == Scope::Catalog { 40 } else { 45 };
    let [list_area, pane_area] = if wide {
        Layout::horizontal([Constraint::Percentage(list), Constraint::Percentage(100 - list)]).areas(area)
    } else {
        Layout::vertical([Constraint::Percentage(42), Constraint::Percentage(58)]).areas(area)
    };
    draw_models(frame, list_area, app, runtime, scope, false);
    draw_pane(frame, pane_area, app, runtime, false);
}

fn draw_models(frame: &mut Frame, area: Rect, app: &mut App, runtime: Runtime, scope: Scope, tight: bool) {
    let view = app.view(runtime);
    let focused = view.focus == Focus::List;
    // A search still being typed has yet to reach its site.
    let loading = view.loading() || view.stale();

    let bottom = if loading { format!(" {} loading… ", theme::spinner(app.ticks)) } else { format!(" {} ", plural(view.models.len(), "model")) };
    let error = match scope {
        Scope::Catalog => view.catalog_error.as_ref(),
        scope => view.remote_errors.get(&scope),
    };
    let mut title = list_title(runtime, &view.query, app.editing == Some(Editing::Query));
    title.extend(error.map(|error| warning(error, 60)));
    let block = panel(Line::from(title), focused).title_bottom(Line::from(bottom).right_aligned());

    if view.models.is_empty() {
        let text = match scope {
            _ if loading => "Fetching…",
            Scope::Community if view.query.text.trim().is_empty() => "Press / and type a search to look through ollama.com's community uploads.",
            Scope::Catalog if view.catalog.is_empty() => "The list couldn't be fetched. r tries again.",
            _ => "Nothing matches. esc clears the search.",
        };
        frame.render_widget(Paragraph::new(Span::styled(text, theme::muted())).wrap(Wrap { trim: true }).block(block), area);
        return;
    }

    // A catalog's models come in several formats and sizes. A repository is
    // one format, worth a column only where the runtime takes more than one.
    let curated = scope == Scope::Catalog;
    let formats = !tight && (curated || (scope == Scope::HuggingFace && hub_formats(runtime).len() > 1));
    let rows: Vec<Row> = view
        .models
        .iter()
        .map(|family| {
            let mark = if app.has_queued(runtime, family) {
                Span::styled("↓", theme::accent())
            } else if app.has_installed(runtime, family) {
                Span::styled("✓", Style::new().fg(GOOD))
            } else {
                Span::raw(" ")
            };
            let mut name = vec![Span::raw(family.title.clone())];
            if family.gated {
                name.push(Span::styled("  gated", Style::new().fg(WARN)));
            }
            let sizes = match family.sizes.len() {
                0..=4 => family.sizes.join(" "),
                n => format!("{} +{}", family.sizes[..4].join(" "), n - 4),
            };
            let mut cells = vec![Cell::from(mark), Cell::from(Line::from(name))];
            if formats {
                cells.push(Cell::from(Line::from(family.formats.iter().flat_map(|format| [theme::format_span(*format), Span::raw(" ")]).collect::<Vec<_>>())));
            }
            cells.push(right(fmt::human_count(family.downloads)));
            if !tight {
                cells.extend([right(fmt::relative_time(family.updated)), Cell::from(sizes)]);
            }
            Row::new(cells)
        })
        .collect();

    let mut widths = vec![Constraint::Length(1), Constraint::Fill(3)];
    let mut header = vec!["", if curated { "Model" } else { "Repository" }];
    if formats {
        widths.push(Constraint::Length(if curated { 8 } else { 4 }));
        header.push(if curated { "Formats" } else { "Fmt" });
    }
    widths.push(Constraint::Length(7));
    header.push("  Pulls");
    if !tight {
        widths.extend([Constraint::Length(4), if curated { Constraint::Fill(2) } else { Constraint::Length(5) }]);
        header.extend([" Upd", if curated { "Sizes" } else { "Size" }]);
    }
    let table = Table::new(rows, widths).header(Row::new(header).style(theme::header())).block(block).row_highlight_style(theme::selected(focused)).column_spacing(1);
    frame.render_stateful_widget(table, area, &mut app.view_mut(runtime).models_state);
}

/// The model selected in a catalog, and once it is opened, the builds the runtime can get of it.
fn draw_pane(frame: &mut Frame, area: Rect, app: &mut App, runtime: Runtime, tight: bool) {
    let view = app.view(runtime);
    let focused = view.focus == Focus::Builds;
    let Some(family) = view.selected_model() else {
        frame.render_widget(panel("", focused), area);
        return;
    };
    let title = Line::from(vec![Span::raw(" "), Span::styled(family.title.clone(), theme::bold()), Span::raw(" ")]);
    let block = panel(title, focused);
    let inner = block.inner(area);
    frame.render_widget(block, area);

    let mut facts: Vec<String> = Vec::new();
    if !family.capabilities.is_empty() {
        facts.push(family.capabilities.join(" "));
    }
    if !family.sizes.is_empty() {
        facts.push(family.sizes.join(" "));
    }
    if family.downloads > 0 {
        facts.push(format!("{} pulls", fmt::human_count(family.downloads)));
    }
    if family.updated.is_some() {
        let age = fmt::relative_time(family.updated);
        facts.push(if age == "now" { "updated just now".into() } else { format!("updated {age} ago") });
    }

    // On a short screen the builds are what the room is for, not the blurb.
    let short = inner.height < 16;
    let description = if family.description.is_empty() || short { String::new() } else { fmt::ellipsize(&family.description, inner.width.saturating_sub(1) as usize * 2) };
    let description_height = if description.is_empty() { 0 } else { (description.chars().count() as u16).div_ceil(inner.width.max(1)).clamp(1, 2) };
    let [description_area, facts_area, filter_area, table_area, explain_area] = Layout::vertical([
        Constraint::Length(description_height),
        Constraint::Length(!short as u16),
        Constraint::Length(1),
        Constraint::Min(2),
        Constraint::Length(3),
    ])
    .areas(inner);
    frame.render_widget(Paragraph::new(description).wrap(Wrap { trim: true }), description_area);
    frame.render_widget(Paragraph::new(dim(facts.join(" · "))), facts_area);

    let Some(pane) = view.pane.as_ref().filter(|p| p.family.key == family.key) else {
        frame.render_widget(Paragraph::new(Line::from(vec![Span::styled("⏎", theme::accent()), dim(format!(" shows the builds {runtime} can get"))])), table_area);
        return;
    };

    let editing = app.editing == Some(Editing::Builds);
    let mut filter_line = vec![Span::styled("Builds  ", theme::muted())];
    if editing || !pane.filter.text.is_empty() {
        filter_line.push(Span::styled(pane.filter.text.clone(), if editing { theme::accent() } else { Style::new() }));
        filter_line.push(Span::styled(if editing { "▏" } else { "" }, theme::accent()));
    } else {
        filter_line.push(dim(if tight { "/ filters" } else { "/ filters, e.g. mlx, q8 or 12b" }));
    }
    if pane.pending > 0 {
        filter_line.push(Span::styled(format!("   {} asking {runtime}…", theme::spinner(app.ticks)), theme::accent()));
    }
    for error in &pane.errors {
        filter_line.push(Span::styled(format!("   {}", fmt::ellipsize(error, 60)), Style::new().fg(WARN)));
    }
    frame.render_widget(Paragraph::new(Line::from(filter_line)), filter_area);

    if pane.rows.is_empty() {
        let text = if pane.pending > 0 {
            String::new()
        } else if pane.builds.is_empty() {
            format!("{runtime} has no build of this model to offer.")
        } else {
            "No build matches. esc clears the filter.".into()
        };
        frame.render_widget(Paragraph::new(Span::styled(text, theme::muted())), table_area);
    } else {
        // Each column with the width it needs, by whether the screen is a phone's.
        let columns = [
            ("", Constraint::Length(if tight { 1 } else { 4 }), true),
            ("Build", Constraint::Fill(1), true),
            ("Fmt", Constraint::Length(4), true),
            ("Params", Constraint::Length(6), !tight),
            (if tight { "Quant" } else { "Quantization" }, Constraint::Length(if tight { 8 } else { 14 }), true),
            (if tight { "    Size" } else { "     Size" }, Constraint::Length(if tight { 8 } else { 9 }), true),
            (if tight { "" } else if app.ctx.hw.is_mac() { "On this Mac" } else { "Runs here" }, Constraint::Length(if tight { 1 } else { 11 }), true),
        ];
        let shown = |cells: Vec<Cell<'static>>| cells.into_iter().zip(columns).filter(|(_, column)| column.2).map(|(cell, _)| cell);
        let rows: Vec<Row> = pane
            .rows
            .iter()
            .map(|index| {
                let build = &pane.builds[*index];
                let job = app.queue.find(&build.key()).filter(|j| j.status.is_unfinished());
                let (mark, color) = match job.map(|job| &job.status) {
                    Some(JobStatus::Failed(_)) => ("✕", BAD),
                    Some(_) => ("↓", theme::accent_color()),
                    None if app.is_installed(build) => ("✓", GOOD),
                    None if pane.pick.as_ref() == Some(&build.key()) => ("✶", theme::STAR),
                    None => (" ", MUTED),
                };
                let mark = match job.filter(|job| job.status == JobStatus::Active && !tight) {
                    Some(job) => format!("{:>3.0}%", job.fraction() * 100.0),
                    None if tight => mark.to_string(),
                    None => format!("  {mark} "),
                };
                let quantization = if tight {
                    Line::from(build.quant.label.clone())
                } else {
                    Line::from(vec![theme::meter_span(&build.quant.label, build.quant.bits), Span::raw(format!(" {}", build.quant.label))])
                };
                Row::new(shown(vec![
                    Cell::from(Span::styled(mark, Style::new().fg(color))),
                    Cell::from(build.name.clone()),
                    Cell::from(theme::format_span(build.format)),
                    Cell::from(build.params.to_uppercase()),
                    Cell::from(quantization),
                    right(fmt::human_bytes(build.size_bytes)),
                    Cell::from(if tight { theme::fit_mark(&build.fit) } else { theme::fit_span(&build.fit) }),
                ]))
                .style(if build.downloadable { Style::new() } else { theme::muted() })
            })
            .collect();
        let widths = columns.iter().filter(|column| column.2).map(|column| column.1);
        let header = Row::new(shown(columns.iter().map(|column| Cell::from(column.0)).collect())).style(theme::header());
        let table = Table::new(rows, widths).header(header).row_highlight_style(theme::selected(focused)).column_spacing(if tight { 1 } else { 2 });
        if let Some(pane) = app.view_mut(runtime).pane.as_mut() {
            frame.render_stateful_widget(table, table_area, &mut pane.state);
        }
    }

    let view = app.view(runtime);
    if let Some(build) = view.selected_build() {
        let pick = view.pane.as_ref().is_some_and(|p| p.pick.as_ref() == Some(&build.key()));
        let mut first = vec![Span::styled(if build.command.is_empty() { build.reference.clone() } else { build.command.clone() }, theme::accent())];
        // On a phone the command needs the line to itself; the ✶ in the list says the rest.
        if pick && !tight {
            first.push(Span::styled(format!("  ✶ llmpull's pick for {}", app.ctx.hw.this_machine()), Style::new().fg(theme::STAR)));
        }
        if build.recommended && !tight {
            first.push(dim(format!("  {}'s own pick", build.runtime)));
        }
        if !build.aliases.is_empty() && !tight {
            first.push(dim(format!("  also {}", build.aliases.join(", "))));
        }
        let mut words: Vec<String> = Vec::new();
        let (_, quality) = if build.quant.bits > 0.0 && quant::bits(&build.quant.label) == 0.0 { quant::quality_of_bits(build.quant.bits) } else { quant::quality(&build.quant.label) };
        if !quality.is_empty() {
            words.push(format!("{}: {quality}", build.quant.label));
        }
        if build.fit.need_bytes > 0 {
            let whose = if build.fit.by_runtime { format!("{} says", build.runtime) } else { "about".into() };
            words.push(format!("needs {whose} {}; {}", fmt::human_bytes(build.fit.need_bytes), theme::fit_words(&build.fit, &app.ctx.hw)));
        } else if !theme::fit_words(&build.fit, &app.ctx.hw).is_empty() {
            words.push(theme::fit_words(&build.fit, &app.ctx.hw).into());
        }
        if !build.note.is_empty() {
            words.push(build.note.clone());
        }
        frame.render_widget(Paragraph::new(vec![Line::from(first), Line::from(dim(words.join(" · ")))]).wrap(Wrap { trim: true }), explain_area);
    }
}

// ── health ──────────────────────────────────────────────────────────────

/// What the health check found in the runtime, and beside it (under it on a
/// narrow screen) the facts about the runtime and this Mac.
fn draw_health(frame: &mut Frame, area: Rect, app: &mut App, runtime: Runtime) {
    let wide = area.width >= 110;
    let facts_width = if wide { area.width * 45 / 100 } else { area.width };

    let status = app.statuses.get(&runtime);
    let (dot, color, state) = match status {
        Some(status) if status.running => ("●", GOOD, format!("running  {} {}", status.version, status.detail)),
        Some(status) => ("○", BAD, if status.detail.is_empty() { "not running".into() } else { status.detail.clone() }),
        None => ("·", MUTED, "asking…".into()),
    };
    let mut lines: Vec<Line> = Vec::new();
    for (index, part) in wrap(&state, (facts_width as usize).saturating_sub(4)).into_iter().enumerate() {
        lines.push(Line::from(vec![Span::styled(if index == 0 { dot } else { " " }, Style::new().fg(color)), Span::raw(format!(" {part}"))]));
    }
    let facts: Vec<&(String, String)> = app.infos.get(&runtime).into_iter().flatten().filter(|(name, _)| name != "Models folder").collect();
    let width = facts.iter().map(|(name, _)| name.chars().count()).max().unwrap_or(0).max("Stopped downloads".len()) + 2;
    // A value too long for its line continues under itself, not under its name.
    let room = (facts_width as usize).saturating_sub(2 + width).max(16);
    let mut row = |name: &str, value: String| {
        for (index, part) in wrap(&value, room).into_iter().enumerate() {
            lines.push(Line::from(vec![Span::styled(format!("{:<width$}", if index == 0 { name } else { "" }), theme::muted()), Span::raw(part)]));
        }
    };
    if let Some(dir) = status.and_then(|s| s.models_dir.as_ref()) {
        row("Models folder", dir.display().to_string());
        row("Free there", fmt::human_bytes(hardware::disk_free(dir)));
    }
    let models = app.installed_in(runtime);
    row("Installed", format!("{} · {}", plural(models.len(), "model"), fmt::human_bytes(models.iter().map(|m| m.size_bytes).sum())));
    for (name, value) in facts {
        row(name, value.clone());
    }
    if let Some(provider) = app.provider(runtime) {
        let caps = provider.caps();
        row("Stopped downloads", if caps.resumes { "resume where they left off".into() } else { "start over".into() });
        if !caps.loads {
            row("Load / unload", caps.no_load_reason);
        }
    }

    let hw = &app.ctx.hw;
    let budget_source = if hw.wired_limit > 0 {
        "the wired limit someone raised (iogpu.wired_limit_mb)"
    } else if hw.metal_budget > 0 {
        "Metal's own limit for one app"
    } else if hw.vram > 0 {
        "the graphics card's memory"
    } else if hw.is_mac() {
        "an estimate; Metal couldn't be asked"
    } else {
        "an estimate; no graphics card found"
    };
    let pressure = match app.memory.pressure {
        Pressure::Normal => "normal",
        Pressure::Warning => "high",
        Pressure::Critical => "critical",
    };
    let swap = if app.memory.swap_used > 0 { format!("{} of swap in use", fmt::human_bytes(app.memory.swap_used)) } else { "no swap in use".into() };
    row("", String::new());
    if hw.is_mac() {
        row("This Mac", format!("{} · {} unified memory", hw.chip, fmt::human_memory(hw.ram)));
    } else {
        row("This machine", format!("{} · {} of memory", hw.chip, fmt::human_memory(hw.ram)));
        if !hw.gpu.is_empty() {
            row("Graphics", format!("{} · {}", hw.gpu, fmt::human_memory(hw.vram)));
        }
    }
    row("For models", format!("{} · {budget_source}", fmt::human_memory(hw.gpu_budget())));
    row("Right now", format!("{}% free · pressure {pressure} · {swap}", app.memory.free_percent));

    let [findings_area, facts_area] = if wide {
        Layout::horizontal([Constraint::Min(0), Constraint::Length(facts_width)]).areas(area)
    } else {
        // The findings are what there is to act on: they keep their room.
        Layout::vertical([Constraint::Min(0), Constraint::Length((lines.len() as u16 + 2).min(area.height.saturating_sub(10)))]).areas(area)
    };
    frame.render_widget(Paragraph::new(lines).block(panel(format!(" {runtime} "), false)), facts_area);
    draw_findings(frame, findings_area, app, runtime);
}

fn draw_findings(frame: &mut Frame, area: Rect, app: &mut App, runtime: Runtime) {
    let findings: Vec<Finding> = app.findings_in(runtime).into_iter().cloned().collect();
    let freeable: u64 = findings.iter().filter(|f| f.fixable()).map(|f| f.bytes).sum();
    let bottom = if app.doctor_pending > 0 {
        format!(" {} checking… ", theme::spinner(app.ticks))
    } else if findings.is_empty() {
        String::new()
    } else {
        format!(" {} found · fixing all frees {} ", findings.len(), fmt::human_bytes(freeable))
    };
    let block = panel(" Health check ", true).title_bottom(Line::from(bottom).right_aligned());
    let inner = block.inner(area);
    frame.render_widget(block, area);

    let mut notes: Vec<Line> =
        app.doctor_errors.iter().filter(|(of, _)| *of == runtime).map(|(_, error)| Line::from(Span::styled(format!("It couldn't be checked: {error}"), Style::new().fg(WARN)))).collect();
    if findings.is_empty() {
        if app.doctor_pending > 0 || !app.doctor_ran {
            notes.push(Line::from(dim("Looking through its storage for broken installs, half-finished downloads and leftovers…")));
        } else if notes.is_empty() {
            notes.push(Line::from(Span::styled("Nothing wrong: no broken installs, no abandoned downloads, no leftovers.", Style::new().fg(GOOD))));
        }
        frame.render_widget(Paragraph::new(notes).wrap(Wrap { trim: true }), inner);
        return;
    }

    // Under the list, the selected finding in full: what happened, where, and what fixing it does.
    let mut detail: Vec<Line> = Vec::new();
    if let Some(finding) = app.view(runtime).health_state.selected().and_then(|i| findings.get(i)) {
        let room = inner.width as usize;
        detail.push(Line::from(dim("─".repeat(room))));
        detail.extend(wrap(&finding.detail, room).into_iter().filter(|line| !line.is_empty()).map(Line::from));
        for path in finding.paths.iter().take(4) {
            detail.extend(wrap(&path.display().to_string(), room).into_iter().map(|line| Line::from(dim(line))));
        }
        if finding.fixable() {
            for (index, part) in wrap(&finding.fix, room.saturating_sub(2)).into_iter().enumerate() {
                detail.push(Line::from(vec![Span::styled(if index == 0 { "⏎ " } else { "  " }, theme::accent()), Span::raw(part)]));
            }
        } else {
            detail.push(Line::from(dim("Nothing llmpull can do about it from here.")));
        }
    }
    let [notes_area, table_area, detail_area] = Layout::vertical([Constraint::Length(notes.len() as u16), Constraint::Min(3), Constraint::Length(detail.len() as u16)]).areas(inner);
    frame.render_widget(Paragraph::new(notes), notes_area);
    frame.render_widget(Paragraph::new(detail), detail_area);

    let rows: Vec<Row> = findings
        .iter()
        .map(|finding| {
            let (icon, color) = match finding.severity {
                Severity::Error => ("✕", BAD),
                Severity::Warning => ("!", WARN),
                Severity::Info => ("·", MUTED),
            };
            Row::new(vec![Cell::from(Span::styled(icon, Style::new().fg(color).add_modifier(Modifier::BOLD))), Cell::from(finding.title.clone()), right(fmt::human_bytes(finding.bytes))])
        })
        .collect();
    let widths = [Constraint::Length(1), Constraint::Fill(1), Constraint::Length(9)];
    let header = Row::new(["", "What is wrong", "    Frees"]).style(theme::header());
    let table = Table::new(rows, widths).header(header).row_highlight_style(theme::selected(true)).column_spacing(2);
    frame.render_stateful_widget(table, table_area, &mut app.view_mut(runtime).health_state);
}

// ── downloads ───────────────────────────────────────────────────────────

fn progress_bar(job: &Job, width: usize) -> Line<'static> {
    let filled = (job.fraction() * width as f64).round() as usize;
    let color = match job.status {
        JobStatus::Done => GOOD,
        JobStatus::Failed(_) => BAD,
        JobStatus::Active => ACCENT,
        _ => MUTED,
    };
    Line::from(vec![Span::styled("━".repeat(filled.min(width)), Style::new().fg(color)), Span::styled("━".repeat(width - filled.min(width)), Style::new().fg(theme::TRACK))])
}

fn draw_downloads(frame: &mut Frame, area: Rect, app: &mut App) {
    let tight = area.width < COMPACT;
    let block = panel("", true).title_bottom(queue_summary(app, tight, false).right_aligned());
    if app.queue.jobs.is_empty() {
        let text = "Nothing queued. In a runtime's tab, open a model in one of its catalogs and press ⏎ on a build to download it.";
        frame.render_widget(Paragraph::new(Span::styled(text, theme::muted())).wrap(Wrap { trim: true }).block(block), area);
        return;
    }
    let rows: Vec<Row> = app
        .queue
        .jobs
        .iter()
        .map(|job| {
            let (icon, color) = match job.status {
                JobStatus::Active => ("↓", ACCENT),
                JobStatus::Waiting => ("◌", MUTED),
                JobStatus::Stopped => ("■", WARN),
                JobStatus::Done => ("✓", GOOD),
                JobStatus::Failed(_) => ("✕", BAD),
            };
            let status = match &job.status {
                JobStatus::Active if !job.activity.is_empty() => Span::raw(job.activity.clone()),
                JobStatus::Active if job.speed > 0.0 => Span::raw(format!("{}/s · {} left", fmt::human_bytes(job.speed as u64), fmt::human_duration(job.eta()))),
                JobStatus::Active => dim("starting…"),
                JobStatus::Waiting => dim("waiting"),
                JobStatus::Stopped if tight => Span::styled(if app.queue.resumes(job) { "stopped · resumes" } else { "stopped · starts over" }, Style::new().fg(WARN)),
                JobStatus::Stopped if app.queue.resumes(job) => Span::styled("stopped · resumes where it left off", Style::new().fg(WARN)),
                JobStatus::Stopped => Span::styled("stopped · starts over", Style::new().fg(WARN)),
                JobStatus::Done => Span::styled("done", Style::new().fg(GOOD)),
                JobStatus::Failed(error) => Span::styled(format!("failed: {error}"), Style::new().fg(BAD)),
            };
            let size = if job.done > 0 && job.status != JobStatus::Done { format!("{} / {}", fmt::human_bytes(job.done), fmt::human_bytes(job.size())) } else { fmt::human_bytes(job.size()) };
            let percent = if job.done > 0 || job.status == JobStatus::Done { format!("{:>3.0}%", job.fraction() * 100.0) } else { String::new() };
            let icon = Cell::from(Span::styled(icon, Style::new().fg(color)));
            if tight {
                // Two lines a download: what and whose, then how far along.
                let progress = Line::from(vec![Span::raw(if percent.is_empty() { String::new() } else { format!("{} · ", percent.trim()) }), status]);
                return Row::new(vec![
                    icon,
                    Cell::from(vec![Line::from(job.title().to_string()), progress]),
                    Cell::from(vec![Line::from(theme::runtime_span(job.build.runtime)).right_aligned(), Line::from(dim(fmt::human_bytes(job.size()))).right_aligned()]),
                ])
                .height(2);
            }
            Row::new(vec![
                icon,
                Cell::from(job.title().to_string()),
                Cell::from(theme::runtime_span(job.build.runtime)),
                Cell::from(theme::format_span(job.build.format)),
                Cell::from(job.build.quant.label.clone()),
                Cell::from(progress_bar(job, 22)),
                right(percent),
                right(size),
                Cell::from(status),
            ])
        })
        .collect();
    if tight {
        let widths = [Constraint::Length(1), Constraint::Fill(1), Constraint::Length(9)];
        let table = Table::new(rows, widths).block(block).row_highlight_style(theme::selected(true)).column_spacing(1);
        frame.render_stateful_widget(table, area, &mut app.downloads_state);
        return;
    }
    let widths = [
        Constraint::Length(1),
        Constraint::Fill(2),
        Constraint::Length(9),
        Constraint::Length(4),
        Constraint::Length(12),
        Constraint::Length(22),
        Constraint::Length(4),
        Constraint::Length(19),
        Constraint::Fill(3),
    ];
    let header = Row::new(["", "Build", "For", "Fmt", "Quantization", "Progress", "", "               Size", "Status"]).style(theme::header());
    let table = Table::new(rows, widths).header(header).block(block).row_highlight_style(theme::selected(true)).column_spacing(2);
    frame.render_stateful_widget(table, area, &mut app.downloads_state);
}

// ── modals ──────────────────────────────────────────────────────────────

fn popup(area: Rect, width: u16, height: u16) -> Rect {
    let width = width.min(area.width.saturating_sub(2));
    let height = height.min(area.height.saturating_sub(2));
    Rect { x: area.x + (area.width - width) / 2, y: area.y + (area.height - height) / 2, width, height }
}

type HelpSection = (&'static str, &'static [(&'static str, &'static str)]);

/// Two columns of keys, each as wide as its longest line.
const HELP: [&[HelpSection]; 2] = [
    &[
        (
            "Everywhere",
            &[
                ("1 2 3 4", "LM Studio, Ollama, HF cache, Downloads"),
                ("tab", "the next tab"),
                ("← →", "the tab's sections"),
                ("↑ ↓  j k", "move, and scroll this list"),
                ("g  G", "top, bottom"),
                ("/", "filter or search"),
                ("esc", "clear it, or go back"),
                ("s", "change the sort"),
                ("r", "ask again"),
                ("q", "quit; unfinished downloads are kept"),
            ],
        ),
        ("Downloads", &[("space", "stop or start"), ("x", "remove"), ("[ ]", "move earlier or later"), ("P", "stop or start everything"), ("+ -", "how many download at once"), ("c", "clear the finished ones")]),
    ],
    &[
        (
            "Installed",
            &[
                ("l", "load into memory"),
                ("L", "load with a context length you give"),
                ("u", "unload"),
                ("d", "delete from disk (for good)"),
                ("c", "check for newer builds"),
                ("U", "download the newer build"),
                ("y", "copy the model's name"),
                ("o", if cfg!(target_os = "macos") { "show in Finder" } else { "show in the file manager" }),
            ],
        ),
        (
            "Catalogs",
            &[
                ("⏎", "show the builds of the model"),
                ("⏎", "on a build: download it, or cancel that"),
                ("✶", if cfg!(target_os = "macos") { "the build llmpull would pick for this Mac" } else { "the build llmpull would pick for this machine" }),
                ("y", "copy the runtime's own command for it"),
                ("o", "open the model's web page"),
            ],
        ),
        ("Health", &[("⏎", "fix the selected problem"), ("A", "fix everything that can be fixed")]),
    ],
];

fn help_column(sections: &[HelpSection]) -> Vec<Line<'static>> {
    let mut lines: Vec<Line> = Vec::new();
    for (section, keys) in sections {
        if !lines.is_empty() {
            lines.push(Line::default());
        }
        lines.push(Line::from(Span::styled(*section, theme::bold())));
        for (keys, what) in *keys {
            lines.push(Line::from(vec![Span::styled(format!("  {keys:<10}"), theme::accent()), Span::raw(*what)]));
        }
    }
    lines
}

fn draw_modal(frame: &mut Frame, app: &App) {
    let Some(modal) = &app.modal else { return };
    let screen = frame.area();
    match modal {
        Modal::Confirm { title, lines, danger, .. } => {
            let width = (lines.iter().map(|l| l.chars().count()).max().unwrap_or(20).clamp(44, 96) as u16 + 4).min(screen.width.saturating_sub(2)).max(5);
            let wrapped: u16 = lines.iter().map(|l| (l.chars().count() as u16).div_ceil(width - 4).max(1)).sum();
            let area = popup(screen, width, wrapped + 4);
            let color = if *danger { BAD } else { theme::accent_color() };
            let block = Block::bordered().border_type(BorderType::Rounded).border_style(Style::new().fg(color)).title(Span::styled(format!(" {title} "), Style::new().fg(color).add_modifier(Modifier::BOLD)));
            let mut text: Vec<Line> = lines.iter().map(|l| Line::from(l.clone())).collect();
            text.push(Line::default());
            let yes = if *danger { key("y", "yes") } else { key("y / ⏎", "yes") };
            text.push(Line::from([yes.to_vec(), key("n / esc", "no").to_vec()].concat()));
            frame.render_widget(Clear, area);
            frame.render_widget(Paragraph::new(text).wrap(Wrap { trim: true }).block(block), area);
        }
        Modal::Context { item, input } => {
            let area = popup(screen, 64, 6);
            let lines = vec![
                Line::from(dim(format!("Tokens of context to load {} with (its maximum is {}).", item.name, item.context.map(fmt::human_context).unwrap_or_else(|| "not known".into())))),
                Line::from(vec![Span::styled("Context  ", theme::muted()), Span::styled(input.text.clone(), theme::accent()), Span::styled("▏", theme::accent())]),
                Line::default(),
                Line::from([key("⏎", "load (empty: the runtime's default)").to_vec(), key("esc", "cancel").to_vec()].concat()),
            ];
            frame.render_widget(Clear, area);
            frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: true }).block(panel(" Load with a context length ", true)), area);
        }
        Modal::Help(_) => {}
    }
}

/// Draws the keys and returns how far down they are scrolled, which is no
/// further than their end: side by side where there is room, one column
/// under the other, scrolling, where there isn't.
fn draw_help(frame: &mut Frame, scroll: u16) -> u16 {
    let screen = frame.area();
    let [first, second] = HELP.map(help_column);
    let widths = [&first, &second].map(|lines| lines.iter().map(Line::width).max().unwrap_or(0) as u16 + 3);
    let side_by_side = screen.width >= widths[0] + widths[1] + 4;
    let (width, lines) = if side_by_side { (widths[0] + widths[1] + 2, first.len().max(second.len())) } else { (widths[0].max(widths[1]) + 2, first.len() + 1 + second.len()) };
    let area = popup(screen, width, lines as u16 + 2);
    let hidden = (lines as u16).saturating_sub(area.height.saturating_sub(2));
    let scroll = scroll.min(hidden);
    let closes = if hidden > 0 { " ↑ ↓ for the rest · any other key closes " } else { " any key closes " };
    let block = panel(" Keys ", true).title_bottom(Line::from(closes).right_aligned());
    let inner = block.inner(area).inner(Margin::new(1, 0));
    frame.render_widget(Clear, area);
    frame.render_widget(block, area);
    if side_by_side {
        let [left, right_area] = Layout::horizontal([Constraint::Length(widths[0]), Constraint::Min(0)]).areas(inner);
        frame.render_widget(Paragraph::new(first).scroll((scroll, 0)), left);
        frame.render_widget(Paragraph::new(second).scroll((scroll, 0)), right_area);
    } else {
        frame.render_widget(Paragraph::new([first, vec![Line::default()], second].concat()).scroll((scroll, 0)), inner);
    }
    scroll
}
