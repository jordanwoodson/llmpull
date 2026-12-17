//! llmpull: find, download and manage local models across LM Studio, Ollama
//! and the Hugging Face cache on a Mac. With no command it opens full-screen.

mod cli;
mod demo;
mod families;
mod palette;
mod providers;
mod queue;
mod state;
mod tui;

use std::process::ExitCode;
use std::time::Duration;

use clap::{Args, Parser, Subcommand};
use llmpull_core::{Context, Error, Format, LoadOptions, Result, Runtime};

#[derive(Parser)]
#[command(name = "llmpull", version, about = "Find, download and manage local models across LM Studio, Ollama and the Hugging Face cache", after_help = "With no command, llmpull opens full-screen. Press ? there for the keys.")]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,

    /// Open on each runtime's catalog with this search
    #[arg(short, long, value_name = "TEXT")]
    search: Option<String>,

    /// Use made-up runtimes and models instead of the real ones
    #[arg(long, hide = true, global = true)]
    demo: bool,
}

#[derive(Args)]
struct Which {
    /// Only this runtime: lmstudio, ollama or hf
    #[arg(short, long, value_name = "RUNTIME", value_parser = parse_runtime)]
    runtime: Option<Runtime>,
}

#[derive(Args)]
struct Formats {
    /// Only MLX builds
    #[arg(long, conflicts_with = "gguf")]
    mlx: bool,
    /// Only GGUF builds
    #[arg(long)]
    gguf: bool,
}

impl Formats {
    fn chosen(&self) -> Option<Format> {
        match (self.mlx, self.gguf) {
            (true, _) => Some(Format::Mlx),
            (_, true) => Some(Format::Gguf),
            _ => None,
        }
    }
}

#[derive(Subcommand)]
enum Command {
    /// List installed models
    Ls {
        #[command(flatten)]
        which: Which,
        #[arg(long)]
        json: bool,
    },
    /// List models loaded in memory
    Ps {
        #[arg(long)]
        json: bool,
    },
    /// Search LM Studio's catalog and Ollama's library, or Hugging Face
    Search {
        query: String,
        /// Search Hugging Face repositories instead of the curated lists
        #[arg(long)]
        hf: bool,
        #[command(flatten)]
        formats: Formats,
        #[arg(long)]
        json: bool,
    },
    /// Show what each runtime offers for a model, and how each build fits this machine
    Show {
        /// A model from `search` (qwen3.5) or a Hugging Face repository (owner/repo)
        model: String,
        #[command(flatten)]
        which: Which,
        #[command(flatten)]
        formats: Formats,
        #[arg(long)]
        json: bool,
    },
    /// Download models, with progress
    #[command(after_help = "A reference is what `show` prints under GET WITH, such as\n  ollama:qwen3.5:9b-nvfp4\n  lmstudio:lmstudio-community/Qwen3.5-9B-MLX-8bit\n  hf:mlx-community/Qwen3.5-9B-8bit\nWithout a runtime in front, owner/repo goes to LM Studio and anything else to Ollama.\nAdd @quant to choose a quantization (owner/repo@q4_k_m); without it you get the best fit for this machine.")]
    Get {
        #[arg(required = true, value_name = "REFERENCE")]
        references: Vec<String>,
        #[command(flatten)]
        which: Which,
        /// The quantization to get, for every reference that doesn't name one
        #[arg(short, long)]
        quant: Option<String>,
        /// How many to download at once
        #[arg(short = 'j', long, default_value_t = 2)]
        jobs: usize,
    },
    /// Delete an installed model from disk, for good
    Rm {
        /// Its name as `ls` shows it; put the runtime in front if two runtimes have it (ollama:qwen3.5:9b)
        model: String,
        #[command(flatten)]
        which: Which,
        /// Don't ask first
        #[arg(short, long)]
        yes: bool,
    },
    /// Load an installed model into memory
    Load {
        model: String,
        #[command(flatten)]
        which: Which,
        /// Tokens of context (the runtime's default when not given)
        #[arg(short, long)]
        context: Option<u64>,
        /// Seconds of idleness before the runtime unloads it
        #[arg(long)]
        ttl: Option<u64>,
    },
    /// Unload a model from memory
    Unload {
        model: String,
        #[command(flatten)]
        which: Which,
    },
    /// Check whether newer builds of the installed models have been published
    Updates {
        #[arg(long)]
        json: bool,
    },
    /// Look for broken installs, abandoned downloads and leftovers
    Doctor {
        /// Fix what can be fixed (removes files for good)
        #[arg(long)]
        fix: bool,
        /// Don't ask before fixing
        #[arg(short, long)]
        yes: bool,
        #[arg(long)]
        json: bool,
    },
    /// Show this machine's memory budget and each runtime's state
    Status {
        #[arg(long)]
        json: bool,
    },
}

fn parse_runtime(text: &str) -> std::result::Result<Runtime, String> {
    Runtime::parse(text).ok_or_else(|| format!("'{text}' is not a runtime; use lmstudio, ollama or hf"))
}

async fn run(cli: Cli) -> Result<()> {
    let (ctx, providers) = if cli.demo {
        let cache = llmpull_core::store::Cache::new(llmpull_core::store::cache_dir().join("demo"));
        (Context::with(cache, demo::hardware())?, demo::providers(Duration::from_secs(20)))
    } else {
        let ctx = Context::new()?;
        let providers = providers::all(&ctx);
        (ctx, providers)
    };
    let Some(command) = cli.command else {
        return tui::run(ctx, providers, tui::Options { demo: cli.demo, search: cli.search }).await;
    };
    let env = cli::Env { ctx, providers };
    match command {
        Command::Ls { which, json } => cli::ls(&env, which.runtime, json).await,
        Command::Ps { json } => cli::ps(&env, json).await,
        Command::Search { query, hf, formats, json } => cli::search(&env, &query, hf, formats.chosen(), json).await,
        Command::Show { model, which, formats, json } => cli::show(&env, &model, which.runtime, formats.chosen(), json).await,
        Command::Get { references, which, quant, jobs } => cli::get(&env, &references, which.runtime, quant.as_deref(), jobs).await,
        Command::Rm { model, which, yes } => cli::rm(&env, &model, which.runtime, yes).await,
        Command::Load { model, which, context, ttl } => cli::load(&env, &model, which.runtime, LoadOptions { context, ttl_seconds: ttl }).await,
        Command::Unload { model, which } => cli::unload(&env, &model, which.runtime).await,
        Command::Updates { json } => cli::updates(&env, json).await,
        Command::Doctor { fix, yes, json } => cli::doctor(&env, fix, yes, json).await,
        Command::Status { json } => cli::status(&env, json).await,
    }
}

#[tokio::main]
async fn main() -> ExitCode {
    match run(Cli::parse()).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(Error::Cancelled) => ExitCode::from(130),
        Err(error) => {
            let color = std::io::IsTerminal::is_terminal(&std::io::stderr()) && std::env::var_os("NO_COLOR").is_none();
            eprintln!("{} {error}", palette::ink("llmpull:", palette::RED, color));
            ExitCode::FAILURE
        }
    }
}
