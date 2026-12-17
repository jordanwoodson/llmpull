//! The commands that print and exit: everything the full-screen app does, for scripts.

use std::io::{IsTerminal, Write};
use std::sync::Arc;
use std::time::Duration;

use futures_util::future::join_all;
use llmpull_core::hardware::Memory;
use llmpull_core::*;
use serde_json::json;
use tokio::sync::mpsc;
use unicode_width::UnicodeWidthStr;

use crate::families::{self, Family, offers, pick_best};
use crate::palette::{self, Rgb};
use crate::queue::{JobStatus, Queue, QueueEvent};

pub struct Env {
    pub ctx: Context,
    pub providers: Vec<Arc<dyn Provider>>,
}

impl Env {
    /// The adapters asked for: one runtime's, or all of them.
    fn chosen(&self, runtime: Option<Runtime>) -> Vec<Arc<dyn Provider>> {
        self.providers.iter().filter(|p| runtime.is_none_or(|r| p.runtime() == r)).cloned().collect()
    }

    fn provider(&self, runtime: Runtime) -> Result<Arc<dyn Provider>> {
        self.providers.iter().find(|p| p.runtime() == runtime).cloned().ok_or_else(|| Error::other(format!("{runtime} isn't available")))
    }

    /// Everything installed in the runtimes asked for. A runtime that can't be
    /// asked is reported on stderr and left out, so one that isn't running
    /// doesn't hide the others.
    async fn installed(&self, runtime: Option<Runtime>) -> Vec<Installed> {
        let providers = self.chosen(runtime);
        let answers = join_all(providers.iter().map(|p| p.installed())).await;
        let mut all = Vec::new();
        for (provider, answer) in providers.iter().zip(answers) {
            match answer {
                Ok(items) => all.extend(items),
                Err(error) => eprintln!("{}: {error}", provider.runtime()),
            }
        }
        all.sort_by(|a, b| a.family().cmp(&b.family()).then(a.name.to_lowercase().cmp(&b.name.to_lowercase())).then(a.runtime.cmp(&b.runtime)));
        all
    }

    /// The one installed model a name means.
    async fn find(&self, name: &str, runtime: Option<Runtime>) -> Result<Installed> {
        let (runtime, name) = split_runtime(name, runtime);
        let all = self.installed(runtime).await;
        let wanted = name.to_lowercase();
        let exact: Vec<&Installed> = all.iter().filter(|i| i.id.to_lowercase() == wanted || i.name.to_lowercase() == wanted || i.reference.to_lowercase() == wanted).collect();
        let found = if exact.is_empty() { all.iter().filter(|i| family::matches(name, &[&i.id, &i.name])).collect() } else { exact };
        match found.as_slice() {
            [] => Err(Error::NotFound(format!("no installed model matches '{name}' (`llmpull ls` lists them)"))),
            [one] => Ok((*one).clone()),
            many => {
                let names: Vec<String> = many.iter().map(|i| format!("  {}:{}", i.runtime.id(), i.id)).collect();
                Err(Error::other(format!("'{name}' matches more than one model; say which:\n{}", names.join("\n"))))
            }
        }
    }
}

/// 'ollama:qwen3.5:9b' -> (Ollama, 'qwen3.5:9b'). A `--runtime` given separately wins.
fn split_runtime(reference: &str, given: Option<Runtime>) -> (Option<Runtime>, &str) {
    if let Some((prefix, rest)) = reference.split_once(':')
        && let Some(runtime) = Runtime::parse(prefix) {
            return (given.or(Some(runtime)), rest);
        }
    (given, reference)
}

fn print_json<T: serde::Serialize>(value: &T) -> Result<()> {
    println!("{}", serde_json::to_string_pretty(value)?);
    Ok(())
}

/// Whether plain output is coloured: only on a terminal, and not when NO_COLOR is set.
fn colored() -> bool {
    static ANSWER: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ANSWER.get_or_init(|| std::io::stdout().is_terminal() && std::env::var_os("NO_COLOR").is_none())
}

/// Text in a palette colour. The palette's plain text colour is left as the
/// terminal's own: these commands print onto whatever background it has.
fn ink(text: &str, color: Rgb) -> String {
    palette::ink(text, color, colored() && color != palette::FOREGROUND)
}

fn runtime_ink(runtime: Runtime) -> String {
    ink(runtime.label(), palette::runtime(runtime))
}

/// The colour a table cell gets for what it says, as in the full-screen app.
fn tint(cell: &str) -> Option<Rgb> {
    if let Some(runtime) = Runtime::ALL.into_iter().find(|r| r.label() == cell) {
        return Some(palette::runtime(runtime));
    }
    Some(match cell {
        "MLX" => palette::PURPLE,
        "fits" | "loaded" => palette::GREEN,
        "tight" | "partial" => palette::ORANGE,
        "too big" | "can't run" => palette::RED,
        "✶" => palette::YELLOW,
        "current" | "can't tell" | "—" => palette::COMMENT,
        _ if cell.starts_with("broken") => palette::RED,
        _ if cell.starts_with("newer build") => palette::ORANGE,
        _ => return None,
    })
}

/// Columns padded to their widest cell; the ones listed in `right` are right-aligned.
fn print_table(headers: &[&str], rows: &[Vec<String>], right: &[usize]) {
    let mut widths: Vec<usize> = headers.iter().map(|h| h.width()).collect();
    for row in rows {
        for (index, cell) in row.iter().enumerate() {
            widths[index] = widths[index].max(cell.width());
        }
    }
    let line = |cells: Vec<&str>, heading: bool| {
        let mut out = String::new();
        for (index, cell) in cells.iter().enumerate() {
            // Nothing but empty cells to the right: the line ends here, with no trailing spaces.
            let last = cells[index + 1..].iter().all(|c| c.is_empty());
            let padding = " ".repeat(widths[index] - cell.width());
            let shown = match tint(cell) {
                _ if heading => ink(cell, palette::COMMENT),
                Some(color) => ink(cell, color),
                None => cell.to_string(),
            };
            if right.contains(&index) {
                out.push_str(&padding);
                out.push_str(&shown);
            } else {
                out.push_str(&shown);
                if !last {
                    out.push_str(&padding);
                }
            }
            if last {
                break;
            }
            out.push_str("  ");
        }
        println!("{out}");
    };
    line(headers.to_vec(), true);
    for row in rows {
        line(row.iter().map(String::as_str).collect(), false);
    }
}

fn fit_word(fit: &FitInfo) -> &'static str {
    match fit.verdict {
        Fit::Full => "fits",
        Fit::Tight => "tight",
        Fit::Partial => "partial",
        Fit::TooBig => "too big",
        Fit::Unsupported => "can't run",
        Fit::Unknown => "—",
    }
}

fn confirm(question: &str) -> bool {
    if !std::io::stdin().is_terminal() {
        eprintln!("{question} Not asking without a terminal; pass --yes to go ahead.");
        return false;
    }
    print!("{question} [y/N] ");
    let _ = std::io::stdout().flush();
    let mut answer = String::new();
    std::io::stdin().read_line(&mut answer).is_ok() && matches!(answer.trim().to_lowercase().as_str(), "y" | "yes")
}

pub async fn ls(env: &Env, runtime: Option<Runtime>, json: bool) -> Result<()> {
    let items = env.installed(runtime).await;
    if json {
        return print_json(&items);
    }
    if items.is_empty() {
        println!("No models installed.");
        return Ok(());
    }
    let rows: Vec<Vec<String>> = items
        .iter()
        .map(|item| {
            let state = match (&item.health, item.is_loaded()) {
                (Health::Broken(problem), _) => format!("broken: {problem}"),
                (_, true) => "loaded".into(),
                _ => String::new(),
            };
            let kind = if item.kind == Kind::Embedding { " (embedding)" } else { "" };
            vec![format!("{}{kind}", item.name), item.runtime.label().into(), item.format.label().into(), item.quant.label.clone(), fmt::human_bytes(item.size_bytes), fmt::relative_time(item.modified), state]
        })
        .collect();
    print_table(&["MODEL", "RUNTIME", "FORMAT", "QUANT", "SIZE", "AGE", ""], &rows, &[4, 5]);
    println!("\n{} model{}, {}", items.len(), if items.len() == 1 { "" } else { "s" }, fmt::human_bytes(items.iter().map(|i| i.size_bytes).sum()));
    Ok(())
}

pub async fn ps(env: &Env, json: bool) -> Result<()> {
    let loaded: Vec<Installed> = env.installed(None).await.into_iter().filter(Installed::is_loaded).collect();
    if json {
        return print_json(&loaded);
    }
    if loaded.is_empty() {
        println!("No models are loaded.");
        return Ok(());
    }
    let mut rows = Vec::new();
    for item in &loaded {
        for instance in &item.loaded {
            let unloads = instance.expires.map(|at| fmt::human_duration(Some((at - chrono::Utc::now()).num_seconds().max(0) as f64))).unwrap_or_else(|| "—".into());
            rows.push(vec![item.name.clone(), item.runtime.label().into(), item.format.label().into(), fmt::human_bytes(instance.size_bytes), instance.context.map(fmt::human_context).unwrap_or_else(|| "—".into()), unloads]);
        }
    }
    print_table(&["MODEL", "RUNTIME", "FORMAT", "MEMORY", "CONTEXT", "UNLOADS IN"], &rows, &[3, 4, 5]);
    Ok(())
}

/// The curated lists of every runtime, merged per model.
async fn curated(env: &Env) -> Vec<Family> {
    let answers = join_all(env.providers.iter().map(|p| p.catalog(false))).await;
    let mut cards = Vec::new();
    for (provider, answer) in env.providers.iter().zip(answers) {
        match answer {
            Ok(found) => cards.extend(found),
            Err(error) => eprintln!("{}: {error}", provider.runtime()),
        }
    }
    families::merge(cards.iter())
}

pub async fn search(env: &Env, query: &str, hf: bool, format: Option<Format>, json: bool) -> Result<()> {
    let mut found: Vec<Family> = if hf {
        let formats = format.map(|f| vec![f]).unwrap_or_else(|| vec![Format::Mlx, Format::Gguf]);
        let mut cards = Vec::new();
        for format in formats {
            cards.extend(hf::search(&env.ctx.http, query, format, hf::Sort::Downloads, 40).await?);
        }
        cards.into_iter().map(|card| Family::of(card.clone(), card.key())).collect()
    } else {
        curated(env).await.into_iter().filter(|f| !f.cloud_only && family::matches(query, &[&f.title, &f.key, &f.cards[0].id])).collect()
    };
    found.retain(|family| format.is_none_or(|f| family.formats.is_empty() || family.formats.contains(&f)));
    found.sort_by_key(|family| std::cmp::Reverse(family.downloads));
    if json {
        let cards: Vec<&ModelCard> = found.iter().flat_map(|f| &f.cards).collect();
        return print_json(&cards);
    }
    if found.is_empty() {
        println!("Nothing matches '{query}'.{}", if hf { "" } else { " --hf searches Hugging Face." });
        return Ok(());
    }
    let rows: Vec<Vec<String>> = found
        .iter()
        .map(|family| {
            let sources: Vec<&str> = family.cards.iter().map(|c| c.source.label()).collect();
            let formats: Vec<&str> = family.formats.iter().map(|f| f.label()).collect();
            vec![family.cards[0].id.clone(), sources.join(" + "), formats.join(" "), fmt::human_count(family.downloads), fmt::relative_time(family.updated), family.sizes.join(" ")]
        })
        .collect();
    print_table(&["MODEL", "LISTED IN", "FORMATS", "PULLS", "UPDATED", "SIZES"], &rows, &[3, 4]);
    println!("\n`llmpull show <model>` lists what each runtime offers for one.");
    Ok(())
}

/// The cards a name means: a model in the curated lists, or a Hugging Face repository.
async fn cards_for(env: &Env, model: &str) -> Result<Vec<ModelCard>> {
    let wanted = family::key(model);
    let families = curated(env).await;
    if let Some(family) = families.iter().find(|f| f.key == wanted || f.cards.iter().any(|c| c.id.eq_ignore_ascii_case(model))) {
        return Ok(family.cards.clone());
    }
    if let Some(repo) = hf::repo_id(model) {
        let details = hf::repo(&env.ctx.http, &repo).await?;
        let mut card = ModelCard::new(Source::HuggingFace, details.id.clone());
        card.formats = vec![details.format()];
        card.url = details.url();
        return Ok(vec![card]);
    }
    let near: Vec<String> = families.iter().filter(|f| family::matches(model, &[&f.title, &f.key])).take(6).map(|f| f.cards[0].id.clone()).collect();
    let hint = if near.is_empty() { String::new() } else { format!(" Did you mean: {}?", near.join(", ")) };
    Err(Error::NotFound(format!("'{model}' is not in LM Studio's catalog or Ollama's library, and isn't a Hugging Face repository.{hint}")))
}

async fn builds_for(env: &Env, cards: &[ModelCard], runtime: Option<Runtime>) -> Vec<Build> {
    let mut asks = Vec::new();
    for card in cards {
        for provider in env.chosen(runtime).into_iter().filter(|p| offers(card.source, p.runtime())) {
            let card = card.clone();
            asks.push(async move { (provider.runtime(), provider.builds(&card).await) });
        }
    }
    let mut builds = Vec::new();
    for (runtime, answer) in join_all(asks).await {
        match answer {
            Ok(found) => builds.extend(found),
            Err(error) => eprintln!("{runtime}: {error}"),
        }
    }
    builds.sort_by(|a, b| {
        let size = |build: &Build| match quant::param_count(&build.params) {
            count if count > 0.0 => count,
            _ => f64::MAX,
        };
        size(a).total_cmp(&size(b)).then(a.format.cmp(&b.format)).then(a.runtime.cmp(&b.runtime)).then(a.quant.bits.total_cmp(&b.quant.bits))
    });
    builds
}

pub async fn show(env: &Env, model: &str, runtime: Option<Runtime>, format: Option<Format>, json: bool) -> Result<()> {
    let cards = cards_for(env, model).await?;
    let mut builds = builds_for(env, &cards, runtime).await;
    builds.retain(|b| format.is_none_or(|f| b.format == f));
    if json {
        return print_json(&builds);
    }
    if builds.is_empty() {
        println!("No runtime here offers a build of {model}.");
        return Ok(());
    }
    let mut picks = Vec::new();
    for runtime in Runtime::ALL {
        let offered: Vec<&Build> = builds.iter().filter(|b| b.runtime == runtime).collect();
        picks.extend(pick_best(&offered));
    }
    let rows: Vec<Vec<String>> = builds
        .iter()
        .map(|build| {
            let star = if picks.contains(&build.key()) { "✶" } else { "" };
            let note = if build.downloadable { build.note.clone() } else { format!("can't download: {}", build.note) };
            vec![star.into(), build.runtime.label().into(), build.format.label().into(), build.params.to_uppercase(), build.quant.label.clone(), fmt::human_bytes(build.size_bytes), fit_word(&build.fit).into(), format!("{}:{}", build.runtime.id(), build.reference), note]
        })
        .collect();
    print_table(&["", "RUNTIME", "FORMAT", "PARAMS", "QUANT", "SIZE", "FIT", "GET WITH", ""], &rows, &[5]);
    println!("\n✶ is llmpull's pick per runtime for {} ({} for models). `llmpull get <GET WITH>` downloads one.", env.ctx.hw.this_machine(), fmt::human_memory(env.ctx.hw.gpu_budget()));
    Ok(())
}

/// What `get` was asked for, as a build.
async fn resolve(env: &Env, reference: &str, runtime: Option<Runtime>, quant: Option<&str>) -> Result<Build> {
    let (runtime, rest) = split_runtime(reference, runtime);
    let (name, quant) = match rest.rsplit_once('@') {
        Some((name, quant)) if !quant.is_empty() && !quant.contains('/') => (name, Some(quant)),
        _ => (rest, quant),
    };
    // With no runtime named: a Hugging Face repository goes to LM Studio, anything else is an Ollama name.
    let runtime = runtime.unwrap_or(if hf::repo_id(name).is_some() { Runtime::LmStudio } else { Runtime::Ollama });
    env.provider(runtime)?.resolve(name, quant).await
}

pub async fn get(env: &Env, references: &[String], runtime: Option<Runtime>, quant: Option<&str>, concurrency: usize) -> Result<()> {
    let (tx, mut rx) = mpsc::unbounded_channel();
    let mut queue = Queue::new(&env.providers, concurrency, move |event| {
        let _ = tx.send(event);
    });
    let mut failed = 0;
    for reference in references {
        match resolve(env, reference, runtime, quant).await {
            Ok(build) if !build.downloadable => {
                eprintln!("{reference}: can't be downloaded: {}", build.note);
                failed += 1;
            }
            Ok(build) => {
                println!("{} → {} · {} {} · {} · {}", crate::queue::title(&build), build.runtime, build.format, build.quant.label, fmt::human_bytes(build.size_bytes), fit_word(&build.fit));
                queue.add(build);
            }
            Err(error) => {
                eprintln!("{reference}: {error}");
                failed += 1;
            }
        }
    }

    let live = std::io::stdout().is_terminal();
    let mut drawn = 0;
    let mut ticker = tokio::time::interval(Duration::from_millis(250));
    let mut ticks = 0u64;
    let mut interrupted = false;
    while queue.jobs.iter().any(|j| matches!(j.status, JobStatus::Active | JobStatus::Waiting)) || queue.busy() > 0 {
        tokio::select! {
            Some(event) = rx.recv() => {
                let ended = matches!(event, QueueEvent::Ended { .. });
                if interrupted { queue.handle_quietly(event) } else { queue.handle(event); }
                if !ended { continue; }
            }
            _ = ticker.tick() => {
                ticks += 1;
                if ticks.is_multiple_of(4) { queue.measure(); }
            }
            _ = tokio::signal::ctrl_c(), if !interrupted => {
                interrupted = true;
                queue.shutdown();
            }
        }
        if live {
            drawn = redraw(&queue, drawn);
        } else if ticks.is_multiple_of(40) {
            for job in queue.jobs.iter().filter(|j| j.status == JobStatus::Active) {
                println!("{}: {:.0}% of {}", job.title(), job.fraction() * 100.0, fmt::human_bytes(job.size()));
            }
        }
    }
    if live {
        redraw(&queue, drawn);
    }
    for job in &queue.jobs {
        match &job.status {
            JobStatus::Failed(error) => {
                eprintln!("{}: {error}", job.title());
                failed += 1;
            }
            JobStatus::Done if !live => println!("{}: done", job.title()),
            _ => {}
        }
    }
    if interrupted {
        let resumable = queue.jobs.iter().any(|j| j.status == JobStatus::Stopped && queue.resumes(j));
        return Err(Error::other(if resumable { "stopped; running the same command again continues where it left off" } else { "stopped" }));
    }
    if failed > 0 { Err(Error::other(format!("{failed} failed"))) } else { Ok(()) }
}

/// Draw one line per job over the lines drawn last time. Returns how many were drawn.
fn redraw(queue: &Queue, previous: usize) -> usize {
    let mut out = String::new();
    if previous > 0 {
        out.push_str(&format!("\x1b[{previous}A"));
    }
    for job in &queue.jobs {
        const WIDTH: usize = 24;
        let filled = (job.fraction() * WIDTH as f64).round() as usize;
        let color = match job.status {
            JobStatus::Done => palette::GREEN,
            JobStatus::Failed(_) => palette::RED,
            JobStatus::Active => palette::PURPLE,
            _ => palette::COMMENT,
        };
        let bar = format!("{}{}", ink(&"━".repeat(filled), color), ink(&"╌".repeat(WIDTH - filled), palette::COMMENT));
        let status = match &job.status {
            JobStatus::Active if !job.activity.is_empty() => job.activity.clone(),
            JobStatus::Active => format!("{}/s · {} left", fmt::human_bytes(job.speed as u64), fmt::human_duration(job.eta())),
            JobStatus::Waiting => "waiting".into(),
            JobStatus::Stopped => "stopped".into(),
            JobStatus::Done => "done".into(),
            JobStatus::Failed(_) => "failed".into(),
        };
        out.push_str(&format!("\x1b[2K{:<28} {bar} {:>3.0}%  {} / {}  {status}\n", fmt::ellipsize(job.title(), 28), job.fraction() * 100.0, fmt::human_bytes(job.done), fmt::human_bytes(job.size())));
    }
    print!("{out}");
    let _ = std::io::stdout().flush();
    queue.jobs.len()
}

pub async fn rm(env: &Env, model: &str, runtime: Option<Runtime>, yes: bool) -> Result<()> {
    let item = env.find(model, runtime).await?;
    if item.bundled {
        return Err(Error::Unsupported(format!("{} ships with {} and can't be deleted", item.name, item.runtime)));
    }
    let for_good = if env.ctx.hw.is_mac() { "It is removed for good, not moved to the Trash." } else { "It is removed for good." };
    let question = format!("Delete {} from {} ({})? {for_good}", item.name, item.runtime, fmt::human_bytes(item.size_bytes));
    if !yes && !confirm(&question) {
        return Err(Error::Cancelled);
    }
    env.provider(item.runtime)?.delete(&item).await?;
    println!("Deleted {} ({})", item.name, fmt::human_bytes(item.size_bytes));
    Ok(())
}

pub async fn load(env: &Env, model: &str, runtime: Option<Runtime>, options: LoadOptions) -> Result<()> {
    let item = env.find(model, runtime).await?;
    env.provider(item.runtime)?.load(&item, &options).await?;
    println!("Loaded {} in {}", item.name, item.runtime);
    Ok(())
}

pub async fn unload(env: &Env, model: &str, runtime: Option<Runtime>) -> Result<()> {
    let item = env.find(model, runtime).await?;
    if !item.is_loaded() {
        println!("{} isn't loaded.", item.name);
        return Ok(());
    }
    env.provider(item.runtime)?.unload(&item).await?;
    println!("Unloaded {}", item.name);
    Ok(())
}

pub async fn updates(env: &Env, json: bool) -> Result<()> {
    let mut rows = Vec::new();
    let mut found = Vec::new();
    for provider in &env.providers {
        let items = match provider.installed().await {
            Ok(items) => items,
            Err(error) => {
                eprintln!("{}: {error}", provider.runtime());
                continue;
            }
        };
        let states = provider.updates(&items).await.unwrap_or_else(|error| {
            eprintln!("{}: {error}", provider.runtime());
            Vec::new()
        });
        for (id, state) in states {
            let name = items.iter().find(|i| i.id == id).map(|i| i.name.clone()).unwrap_or_else(|| id.clone());
            let text = match &state {
                UpdateState::Available(detail) => format!("newer build: {detail}"),
                UpdateState::Current => "current".into(),
                UpdateState::Unknown => "can't tell".into(),
            };
            rows.push(vec![name, provider.runtime().label().into(), text]);
            found.push(json!({"runtime": provider.runtime(), "id": id, "update": state}));
        }
    }
    if json {
        return print_json(&found);
    }
    if rows.is_empty() {
        println!("Nothing installed to check.");
    } else {
        print_table(&["MODEL", "RUNTIME", "UPSTREAM"], &rows, &[]);
    }
    Ok(())
}

pub async fn doctor(env: &Env, fix: bool, yes: bool, json: bool) -> Result<()> {
    let answers = join_all(env.providers.iter().map(|p| p.doctor())).await;
    let mut findings = Vec::new();
    for (provider, answer) in env.providers.iter().zip(answers) {
        match answer {
            Ok(found) => findings.extend(found),
            Err(Error::Unavailable(why)) => eprintln!("{}: not checked: {why}", provider.runtime()),
            Err(error) => eprintln!("{}: {error}", provider.runtime()),
        }
    }
    findings.sort_by(|a, b| b.severity.cmp(&a.severity).then(a.runtime.cmp(&b.runtime)));
    if json && !fix {
        return print_json(&findings);
    }
    if findings.is_empty() {
        println!("Nothing wrong: no broken installs, no abandoned downloads, no leftovers.");
        return Ok(());
    }
    for finding in &findings {
        let mark = match finding.severity {
            Severity::Error => ink("✕", palette::RED),
            Severity::Warning => ink("!", palette::ORANGE),
            Severity::Info => ink("·", palette::COMMENT),
        };
        println!("{mark} {}: {}", runtime_ink(finding.runtime), finding.title);
        if !finding.detail.is_empty() {
            println!("    {}", finding.detail);
        }
        for path in &finding.paths {
            println!("    {}", ink(&path.display().to_string(), palette::COMMENT));
        }
        if finding.fixable() {
            println!("    fix: {} (frees {})", finding.fix, fmt::human_bytes(finding.bytes));
        }
    }
    let fixable: Vec<&Finding> = findings.iter().filter(|f| f.fixable()).collect();
    if !fix {
        if !fixable.is_empty() {
            println!("\n`llmpull doctor --fix` fixes {} of these.", fixable.len());
        }
        return Ok(());
    }
    if fixable.is_empty() {
        println!("\nNone of these can be fixed from here.");
        return Ok(());
    }
    let freed: u64 = fixable.iter().map(|f| f.bytes).sum();
    let question = format!("\nFix {} of these, freeing {}? What is removed is gone for good.", fixable.len(), fmt::human_bytes(freed));
    if !yes && !confirm(&question) {
        return Err(Error::Cancelled);
    }
    let mut failures = 0;
    for finding in fixable {
        match env.provider(finding.runtime)?.fix(finding).await {
            Ok(()) => println!("fixed: {}", finding.title),
            Err(error) => {
                eprintln!("not fixed: {}: {error}", finding.title);
                failures += 1;
            }
        }
    }
    if failures > 0 { Err(Error::other(format!("{failures} could not be fixed"))) } else { Ok(()) }
}

pub async fn status(env: &Env, json: bool) -> Result<()> {
    let hw = &env.ctx.hw;
    let memory = Memory::now();
    let statuses = join_all(env.providers.iter().map(|p| p.status())).await;
    let infos = join_all(env.providers.iter().map(|p| p.info())).await;
    if json {
        let runtimes: Vec<_> = env
            .providers
            .iter()
            .zip(statuses.iter().zip(&infos))
            .map(|(provider, (status, info))| json!({"runtime": provider.runtime(), "status": status, "caps": provider.caps(), "info": info.iter().cloned().collect::<std::collections::BTreeMap<_, _>>()}))
            .collect();
        return print_json(&json!({"hardware": hw, "gpu_budget": hw.gpu_budget(), "memory": memory, "runtimes": runtimes}));
    }
    if hw.is_mac() {
        println!("{} · {} unified · {} for models · {}% free now", hw.chip, fmt::human_memory(hw.ram), fmt::human_memory(hw.gpu_budget()), memory.free_percent);
    } else {
        // Memory a graphics card has to itself is the budget; without a card it is a share of main memory.
        let card = if hw.gpu.is_empty() { String::new() } else { format!(" · {}", hw.gpu) };
        println!("{} · {} of memory{card} · {} for models · {}% free now", hw.chip, fmt::human_memory(hw.ram), fmt::human_memory(hw.gpu_budget()), memory.free_percent);
    }
    for (provider, (status, info)) in env.providers.iter().zip(statuses.iter().zip(&infos)) {
        let state = if status.running { format!("{} {} {}", ink("running", palette::GREEN), status.version, status.detail) } else { format!("{} {}", ink("not running", palette::RED), status.detail) };
        println!("\n{}: {}", runtime_ink(provider.runtime()), state.trim());
        // The folder is shown once, from the status; labels are as wide as the longest of them.
        let info: Vec<&(String, String)> = info.iter().filter(|(name, _)| status.models_dir.is_none() || name != "Models folder").collect();
        let width = info.iter().map(|(name, _)| name.width()).max().unwrap_or(0).max("Models folder".len()) + 2;
        let label = |name: &str| ink(&format!("{name:<width$}"), palette::COMMENT);
        if let Some(dir) = &status.models_dir {
            println!("  {}{} ({} free)", label("Models folder"), dir.display(), fmt::human_bytes(hardware::disk_free(dir)));
        }
        for (name, value) in info {
            println!("  {}{value}", label(name));
        }
    }
    Ok(())
}
