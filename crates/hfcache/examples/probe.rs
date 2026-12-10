//! Try the Hugging Face cache adapter by hand. Results are JSON on stdout;
//! progress and errors go to stderr.
//!
//! ```text
//! probe [--cache <folder>] status | info | installed | doctor | updates
//! probe [--cache <folder>] builds <repo> | resolve <ref> [quant]
//! probe [--cache <folder>] download <repo> [--cancel-after <seconds>]
//! probe [--cache <folder>] delete <repo> | fix <finding id>
//! ```
//!
//! Without `--cache` it works on the real cache (`$HF_HUB_CACHE`,
//! `$HF_HOME/hub` or `~/.cache/huggingface/hub`). `delete` and `fix` are permanent.

use std::process::ExitCode;
use std::time::{Duration, Instant};

use llmpull_core::{Context, Error, Format, ModelCard, Progress, Provider, Result, Source, fmt};
use llmpull_hfcache::HfCache;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

const USAGE: &str = "usage: probe [--cache <folder>] status | info | installed | builds <repo> | resolve <ref> [quant] | \
download <repo> [--cancel-after <seconds>] | delete <repo> | doctor | fix <finding id> | updates";

#[tokio::main]
async fn main() -> ExitCode {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    let cache = take_option(&mut args, "--cache");
    let cancel_after = take_option(&mut args, "--cancel-after").and_then(|seconds| seconds.parse::<f64>().ok());

    let provider = match Context::new() {
        Ok(ctx) => match cache {
            Some(folder) => HfCache::at(ctx, folder),
            None => HfCache::new(ctx),
        },
        Err(error) => {
            eprintln!("error: {error}");
            return ExitCode::FAILURE;
        }
    };
    let words: Vec<&str> = args.iter().map(String::as_str).collect();
    match run(&provider, &words, cancel_after).await {
        Ok(value) => {
            println!("{}", serde_json::to_string_pretty(&value).unwrap_or_else(|_| value.to_string()));
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}

/// Remove `--name value` from the arguments and give the value.
fn take_option(args: &mut Vec<String>, name: &str) -> Option<String> {
    let at = args.iter().position(|arg| arg == name)?;
    if at + 1 >= args.len() {
        return None;
    }
    args.remove(at);
    Some(args.remove(at))
}

async fn run(provider: &HfCache, words: &[&str], cancel_after: Option<f64>) -> Result<Value> {
    Ok(match words {
        ["status"] => json!({"status": provider.status().await, "caps": provider.caps()}),
        ["info"] => json!(provider.info().await),
        ["installed"] => json!(provider.installed().await?),
        ["builds", repo] => {
            let mut card = ModelCard::new(Source::HuggingFace, *repo);
            card.formats = vec![Format::Mlx];
            json!(provider.builds(&card).await?)
        }
        ["resolve", reference] => json!(provider.resolve(reference, None).await?),
        ["resolve", reference, quant] => json!(provider.resolve(reference, Some(quant)).await?),
        ["download", repo] => download(provider, repo, cancel_after).await?,
        ["delete", repo] => {
            let installed = provider.installed().await?;
            let item = installed
                .iter()
                .find(|item| item.id == *repo)
                .ok_or_else(|| Error::NotFound(format!("{repo} is not among the installed MLX models")))?;
            provider.delete(item).await?;
            json!({"deleted": repo, "freed_bytes": item.size_bytes})
        }
        ["doctor"] => json!(provider.doctor().await?),
        ["fix", id] => {
            let findings = provider.doctor().await?;
            let finding = findings
                .iter()
                .find(|finding| finding.id == *id)
                .ok_or_else(|| Error::NotFound(format!("the health check has no finding '{id}'")))?;
            provider.fix(finding).await?;
            json!({"fixed": id, "did": finding.fix})
        }
        ["updates"] => {
            let installed = provider.installed().await?;
            json!(provider.updates(&installed).await?.into_iter().map(|(id, state)| json!({"id": id, "update": state})).collect::<Vec<_>>())
        }
        _ => return Err(Error::other(USAGE)),
    })
}

async fn download(provider: &HfCache, repo: &str, cancel_after: Option<f64>) -> Result<Value> {
    let build = provider.resolve(repo, None).await?;
    eprintln!("{}: {} to fetch, same as `{}`", build.reference, fmt::human_bytes(build.size_bytes), build.command);

    let cancel = CancellationToken::new();
    if let Some(seconds) = cancel_after {
        let cancel = cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_secs_f64(seconds)).await;
            eprintln!("cancelling after {seconds}s");
            cancel.cancel();
        });
    }
    let (sender, mut receiver) = mpsc::channel(64);
    let printer = tokio::spawn(async move {
        let mut shown = Instant::now() - Duration::from_secs(1);
        let mut last = None;
        while let Some(progress) = receiver.recv().await {
            match &progress {
                Progress::Status(status) => eprintln!("  {status}"),
                Progress::Bytes { done, total } if shown.elapsed() >= Duration::from_millis(500) => {
                    eprintln!("  {} of {}", fmt::human_bytes(*done), fmt::human_bytes(*total));
                    shown = Instant::now();
                }
                Progress::Bytes { .. } => {}
            }
            last = Some(progress);
        }
        last
    });

    let started = Instant::now();
    let outcome = provider.download(&build, sender, cancel).await;
    let last = printer.await.ok().flatten();
    let seconds = started.elapsed().as_secs_f64();
    let last = match last {
        Some(Progress::Bytes { done, total }) => json!({"done": done, "total": total}),
        Some(Progress::Status(status)) => json!(status),
        None => Value::Null,
    };
    match outcome {
        Ok(()) => Ok(json!({"downloaded": build.reference, "seconds": seconds, "last_progress": last})),
        Err(Error::Cancelled) => Ok(json!({"cancelled": build.reference, "seconds": seconds, "last_progress": last})),
        Err(error) => Err(error),
    }
}
