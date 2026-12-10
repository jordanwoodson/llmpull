//! Check the LM Studio adapter against the app that is running, printing JSON:
//!
//! ```text
//! cargo run -p llmpull-lmstudio --example probe -- <command>
//!
//!   status
//!   info
//!   installed
//!   catalog [--refresh] [query]
//!   builds <lmstudio|hf|ollama> <id>      builds gemma-4 as a catalog family, or a Hugging Face repository
//!   resolve <reference> [quant]
//!   doctor
//!   updates [--by-files]                  --by-files compares every file even where the downloaded commit is known
//! ```
//!
//! The rest change things, for trying the adapter end to end. Each acts on
//! exactly what it is given, and `delete` and `fix` are permanent:
//!
//! ```text
//!   download <reference> [quant] [--cancel-after <seconds>]
//!   load <installed-id> [context] [ttl-seconds]
//!   unload <installed-id>
//!   delete <installed-id>
//!   fix <finding-id>
//! ```
//!
//! Set `LLMPULL_CACHE_DIR` to keep what this fetches out of llmpull's real cache.

use std::process::ExitCode;
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use llmpull_core::{Context, Error, Installed, LoadOptions, ModelCard, Progress, Provider, Result, Source, family};
use llmpull_lmstudio::LmStudio;

fn usage() -> Error {
    Error::other("usage: probe <status|info|installed|catalog [--refresh] [query]|builds <lmstudio|hf|ollama> <id>|resolve <ref> [quant]|doctor|updates [--by-files]|download <ref> [quant] [--cancel-after <s>]|load <id> [context] [ttl]|unload <id>|delete <id>|fix <finding-id>>")
}

fn to_json<T: serde::Serialize>(value: &T) -> Result<Value> {
    Ok(serde_json::to_value(value)?)
}

async fn installed_item(lmstudio: &LmStudio, id: &str) -> Result<Installed> {
    lmstudio.installed().await?.into_iter().find(|item| item.id.eq_ignore_ascii_case(id)).ok_or_else(|| Error::NotFound(format!("nothing installed has the id {id}")))
}

/// Download, printing progress to stderr about once a second, and cancelling after `cancel_after` if given.
async fn download(lmstudio: &LmStudio, reference: &str, quant: Option<&str>, cancel_after: Option<Duration>) -> Result<Value> {
    let build = lmstudio.resolve(reference, quant).await?;
    eprintln!("downloading {} ({} bytes)", build.reference, build.size_bytes);
    let (sender, mut updates) = mpsc::channel(64);
    let cancel = CancellationToken::new();
    let printer = tokio::spawn(async move {
        let mut last = Instant::now() - Duration::from_secs(2);
        while let Some(update) = updates.recv().await {
            match update {
                Progress::Status(text) => eprintln!("  {text}"),
                Progress::Bytes { done, total } if last.elapsed() >= Duration::from_secs(1) || done == total => {
                    eprintln!("  {done} / {total}");
                    last = Instant::now();
                }
                Progress::Bytes { .. } => {}
            }
        }
    });
    if let Some(delay) = cancel_after {
        let trigger = cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(delay).await;
            eprintln!("  cancelling");
            trigger.cancel();
        });
    }
    let started = Instant::now();
    let outcome = lmstudio.download(&build, sender, cancel).await;
    let _ = printer.await;
    outcome?;
    Ok(json!({"downloaded": build.reference, "seconds": started.elapsed().as_secs_f64()}))
}

async fn run(arguments: &[String]) -> Result<Value> {
    let lmstudio = LmStudio::new(Context::new()?);
    let words: Vec<&str> = arguments.iter().map(String::as_str).collect();
    match words.as_slice() {
        ["status"] => to_json(&lmstudio.status().await),
        ["info"] => Ok(Value::Array(lmstudio.info().await.into_iter().map(|(label, value)| json!({"label": label, "value": value})).collect())),
        ["installed"] => to_json(&lmstudio.installed().await?),
        ["catalog", rest @ ..] => {
            let refresh = rest.contains(&"--refresh");
            let query = rest.iter().filter(|word| **word != "--refresh").copied().collect::<Vec<_>>().join(" ");
            let cards: Vec<ModelCard> = lmstudio.catalog(refresh).await?.into_iter().filter(|card| family::matches(&query, &[&card.id, &card.title, &card.description])).collect();
            to_json(&cards)
        }
        ["builds", source, id] => {
            let source = match *source {
                "lmstudio" => Source::LmStudio,
                "hf" | "huggingface" => Source::HuggingFace,
                "ollama" => Source::Ollama,
                _ => return Err(usage()),
            };
            to_json(&lmstudio.builds(&ModelCard::new(source, *id)).await?)
        }
        ["resolve", reference] => to_json(&lmstudio.resolve(reference, None).await?),
        ["resolve", reference, quant] => to_json(&lmstudio.resolve(reference, Some(quant)).await?),
        ["doctor"] => to_json(&lmstudio.doctor().await?),
        ["updates", rest @ ..] => {
            let mut items = lmstudio.installed().await?;
            if rest.contains(&"--by-files") {
                // Without a known commit, the adapter has to compare sizes and contents.
                items.iter_mut().for_each(|item| item.revision.clear());
            }
            let states = lmstudio.updates(&items).await?;
            Ok(Value::Array(states.into_iter().map(|(id, state)| json!({"id": id, "update": state})).collect()))
        }
        ["download", reference, rest @ ..] => {
            let (quant, cancel_after) = match rest {
                [] => (None, None),
                [quant] => (Some(*quant), None),
                ["--cancel-after", seconds] => (None, Some(seconds)),
                [quant, "--cancel-after", seconds] => (Some(*quant), Some(seconds)),
                _ => return Err(usage()),
            };
            let cancel_after = cancel_after.map(|seconds| seconds.parse::<f64>().map(Duration::from_secs_f64).map_err(|_| usage())).transpose()?;
            download(&lmstudio, reference, quant, cancel_after).await
        }
        ["load", id, rest @ ..] => {
            let number = |index: usize| rest.get(index).map(|text| text.parse::<u64>().map_err(|_| usage())).transpose();
            let item = installed_item(&lmstudio, id).await?;
            lmstudio.load(&item, &LoadOptions { context: number(0)?, ttl_seconds: number(1)? }).await?;
            Ok(json!({"loaded": item.id}))
        }
        ["unload", id] => {
            let item = installed_item(&lmstudio, id).await?;
            lmstudio.unload(&item).await?;
            Ok(json!({"unloaded": item.id}))
        }
        ["delete", id] => {
            let item = installed_item(&lmstudio, id).await?;
            lmstudio.delete(&item).await?;
            Ok(json!({"deleted": item.id, "path": item.path}))
        }
        ["fix", id] => {
            let finding = lmstudio.doctor().await?.into_iter().find(|finding| finding.id == *id).ok_or_else(|| Error::NotFound(format!("the health check reports nothing with the id {id}")))?;
            lmstudio.fix(&finding).await?;
            Ok(json!({"fixed": finding.id, "did": finding.fix, "paths": finding.paths}))
        }
        _ => Err(usage()),
    }
}

#[tokio::main]
async fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match run(&arguments).await {
        Ok(value) => {
            println!("{}", serde_json::to_string_pretty(&value).unwrap_or_else(|_| value.to_string()));
            ExitCode::SUCCESS
        }
        Err(error) => {
            // The kind of error is part of the contract with the UI, so show it.
            let kind = format!("{error:?}");
            eprintln!("error ({}): {error}", kind.split(['(', ' ']).next().unwrap_or("Other"));
            ExitCode::FAILURE
        }
    }
}
