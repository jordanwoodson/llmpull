//! Try the Ollama adapter against the live server and sites, printing JSON.
//!
//! ```text
//! cargo run -p llmpull-ollama --example probe -- <command>
//!
//!   status | info | installed | doctor | updates
//!   catalog [query]              the library, optionally filtered by words
//!   search <query>               community uploads on ollama.com
//!   builds <source> <id>         source: ollama | community | hf | lmstudio
//!   resolve <reference> [quant]
//!   pull <reference> [quant] [--stop-after <seconds>]
//!   load <id> [context] [ttl-seconds] | unload <id> | delete <id>
//!   fix <finding-id>             apply the fix of one of `doctor`'s findings
//! ```
//!
//! `pull`, `delete` and `fix` change what is on disk.

use std::io::Write;
use std::time::Duration;

use llmpull_core::{Context, Error, Installed, LoadOptions, ModelCard, Progress, Provider, Result, Source, family};
use llmpull_ollama::Ollama;
use serde::Serialize;
use tokio_util::sync::CancellationToken;

fn print(value: &impl Serialize) -> Result<()> {
    // Not `println!`: that panics when the reader (`| head`) has gone away.
    let text = serde_json::to_string_pretty(value)?;
    writeln!(std::io::stdout(), "{text}").map_err(|error| Error::other(format!("writing the answer: {error}")))
}

fn usage() -> Error {
    Error::other("usage: probe status | info | installed | catalog [query] | search <query> | builds <source> <id> | resolve <ref> [quant] | doctor | updates | pull <ref> [quant] [--stop-after <s>] | load <id> [context] [ttl] | unload <id> | delete <id> | fix <finding-id>")
}

async fn installed_item(ollama: &Ollama, id: &str) -> Result<Installed> {
    let items = ollama.installed().await?;
    items.into_iter().find(|item| item.id.eq_ignore_ascii_case(id)).ok_or_else(|| Error::NotFound(format!("{id} is not installed")))
}

async fn pull(ollama: &Ollama, arguments: &[String]) -> Result<()> {
    let stop_at = arguments.iter().position(|argument| argument == "--stop-after");
    let stop_after = stop_at.and_then(|at| arguments.get(at + 1)).and_then(|seconds| seconds.parse::<f64>().ok());
    let plain: Vec<&String> = arguments.iter().enumerate().filter(|(index, _)| stop_at.is_none_or(|at| *index != at && *index != at + 1)).map(|(_, a)| a).collect();
    let reference = plain.first().ok_or_else(usage)?;
    let build = ollama.resolve(reference, plain.get(1).map(|quant| quant.as_str())).await?;
    eprintln!("pulling {} ({}, {} bytes)", build.reference, build.format, build.size_bytes);

    let (sender, mut receiver) = tokio::sync::mpsc::channel(64);
    let cancel = CancellationToken::new();
    if let Some(seconds) = stop_after {
        let cancel = cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_secs_f64(seconds)).await;
            cancel.cancel();
        });
    }
    let watcher = tokio::spawn(async move {
        let (mut first, mut last, mut count) = (None, None, 0u64);
        while let Some(update) = receiver.recv().await {
            count += 1;
            match update {
                Progress::Status(status) => eprintln!("  {status}"),
                Progress::Bytes { done, total } => {
                    first = first.or(Some((done, total)));
                    last = Some((done, total));
                }
            }
        }
        (first, last, count)
    });
    let outcome = ollama.download(&build, sender, cancel).await;
    let (first, last, updates) = watcher.await.map_err(|error| Error::other(error.to_string()))?;
    print(&serde_json::json!({
        "reference": build.reference,
        "outcome": match &outcome { Ok(()) => "installed".to_string(), Err(error) => error.to_string() },
        "cancelled": outcome.as_ref().is_err_and(Error::is_cancelled),
        "first_progress": first,
        "last_progress": last,
        "updates": updates,
    }))
}

async fn run(arguments: &[String]) -> Result<()> {
    let ollama = Ollama::new(Context::new()?);
    let text = |index: usize| arguments.get(index).map(String::as_str);
    match text(0).ok_or_else(usage)? {
        "status" => print(&ollama.status().await),
        "info" => print(&ollama.info().await),
        "installed" => print(&ollama.installed().await?),
        "catalog" => {
            let cards = ollama.catalog(false).await?;
            let query = arguments[1..].join(" ");
            let matching: Vec<&ModelCard> = cards.iter().filter(|card| family::matches(&query, &[&card.id, &card.description])).collect();
            eprintln!("{} of {} models", matching.len(), cards.len());
            print(&matching)
        }
        "search" => print(&ollama.search(&arguments[1..].join(" ")).await?),
        "builds" => {
            let source = match text(1).ok_or_else(usage)? {
                "ollama" | "library" => Source::Ollama,
                "community" => Source::OllamaCommunity,
                "hf" | "huggingface" => Source::HuggingFace,
                "lmstudio" => Source::LmStudio,
                _ => return Err(usage()),
            };
            print(&ollama.builds(&ModelCard::new(source, text(2).ok_or_else(usage)?)).await?)
        }
        "resolve" => print(&ollama.resolve(text(1).ok_or_else(usage)?, text(2)).await?),
        "doctor" => print(&ollama.doctor().await?),
        "updates" => {
            let items = ollama.installed().await?;
            print(&ollama.updates(&items).await?)
        }
        "pull" => pull(&ollama, &arguments[1..]).await,
        "load" => {
            let item = installed_item(&ollama, text(1).ok_or_else(usage)?).await?;
            let options = LoadOptions { context: text(2).and_then(|tokens| tokens.parse().ok()), ttl_seconds: text(3).and_then(|seconds| seconds.parse().ok()) };
            ollama.load(&item, &options).await?;
            print(&installed_item(&ollama, &item.id).await?.loaded)
        }
        "unload" => {
            let item = installed_item(&ollama, text(1).ok_or_else(usage)?).await?;
            ollama.unload(&item).await?;
            print(&"unloaded")
        }
        "delete" => {
            let item = installed_item(&ollama, text(1).ok_or_else(usage)?).await?;
            ollama.delete(&item).await?;
            print(&"deleted")
        }
        "fix" => {
            let wanted = text(1).ok_or_else(usage)?;
            let findings = ollama.doctor().await?;
            let finding = findings.iter().find(|finding| finding.id == wanted).ok_or_else(|| Error::NotFound(format!("doctor reports no '{wanted}'")))?;
            ollama.fix(finding).await?;
            print(&format!("done: {}", finding.fix))
        }
        _ => Err(usage()),
    }
}

#[tokio::main]
async fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    if let Err(error) = run(&arguments).await {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}
