//! Stand-in runtimes with made-up models, for `llmpull --demo` and for the
//! tests: everything works, nothing touches a real runtime or the network.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use chrono::Utc;
use llmpull_core::*;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

pub struct Demo {
    runtime: Runtime,
    hw: hardware::Hardware,
    installed: Mutex<Vec<Installed>>,
    /// How long a simulated download takes.
    download_time: Duration,
}

const GB: u64 = fit::GB;

pub fn hardware() -> hardware::Hardware {
    hardware::Hardware {
        chip: "Apple M1 Max".into(),
        ram: 64 << 30,
        metal_budget: 55_662_788_608,
        wired_limit: 0,
        performance_cores: 8,
        efficiency_cores: 2,
        gpu: String::new(),
        vram: 0,
    }
}

pub fn providers(download_time: Duration) -> Vec<Arc<dyn Provider>> {
    Runtime::ALL.iter().map(|runtime| Arc::new(Demo::new(*runtime, download_time)) as Arc<dyn Provider>).collect()
}

impl Demo {
    pub fn new(runtime: Runtime, download_time: Duration) -> Demo {
        let mut installed = Vec::new();
        let mut add = |id: &str, name: &str, format: Format, quant: &str, params: &str, size: u64, kind: Kind| {
            let mut item = Installed::new(runtime, id);
            item.name = name.into();
            item.format = format;
            item.quant = Quant::named(quant);
            item.params = params.into();
            item.size_bytes = size;
            item.kind = kind;
            item.context = Some(262_144);
            item.health = Health::Ok;
            item.modified = Some(Utc::now() - chrono::Duration::days(3));
            item.capabilities = vec!["tools".into(), "vision".into()];
            installed.push(item);
        };
        match runtime {
            Runtime::LmStudio => {
                add("qwen3.5-9b-mlx", "Qwen3.5 9B", Format::Mlx, "8bit", "9b", 9_600_000_000, Kind::Llm);
                add("text-embedding-nomic-embed-text-v1.5", "Nomic Embed Text v1.5", Format::Gguf, "Q4_K_M", "", 84_106_624, Kind::Embedding);
                installed[0].reference = "lmstudio-community/Qwen3.5-9B-MLX-8bit".into();
                installed[0].loaded = vec![Loaded { instance: "qwen3.5-9b-mlx".into(), size_bytes: 10_200_000_000, context: Some(32_768), expires: None }];
                installed[1].bundled = true;
                installed[1].capabilities.clear();
            }
            Runtime::Ollama => {
                add("qwen3.5:9b-nvfp4", "qwen3.5:9b-nvfp4", Format::Mlx, "NVFP4", "9b", 7_200_000_000, Kind::Llm);
                add("gemma4:12b-it-q4_K_M", "gemma4:12b-it-q4_K_M", Format::Gguf, "Q4_K_M", "12b", 7_700_000_000, Kind::Llm);
            }
            Runtime::HfCache => {
                add("mlx-community/gemma-4-12b-it-4bit-DWQ", "gemma-4-12b-it-4bit-DWQ", Format::Mlx, "4bit-DWQ", "12b", 7_100_000_000, Kind::Llm);
                installed[0].health = Health::Broken("missing 1 of 2 weight files".into());
            }
        }
        Demo { runtime, hw: hardware(), installed: Mutex::new(installed), download_time }
    }

    fn build(&self, reference: &str, name: &str, format: Format, quant: &str, params: &str, size: u64) -> Build {
        let mut build = Build::new(self.runtime, reference, format);
        build.name = name.into();
        build.quant = Quant::named(quant);
        build.params = params.into();
        build.size_bytes = size;
        build.fit = fit::estimate(size, &self.hw);
        build.context = Some(262_144);
        build.command = match self.runtime {
            Runtime::LmStudio => format!("lms get {reference}"),
            Runtime::Ollama => format!("ollama pull {reference}"),
            Runtime::HfCache => format!("hf download {reference}"),
        };
        build
    }

    fn family_builds(&self, family: &str) -> Vec<Build> {
        let sizes: &[(&str, u64)] = match family {
            "qwen3.5" => &[("9b", 9), ("27b", 27), ("122b", 122)],
            "gemma4" => &[("e4b", 4), ("12b", 12), ("26b", 26)],
            _ => &[("8b", 8)],
        };
        let mut builds = Vec::new();
        for (params, billions) in sizes {
            let bytes = |bits: f64| (*billions as f64 * bits / 8.0 * GB as f64) as u64;
            match self.runtime {
                Runtime::LmStudio => {
                    let title = family.replace("qwen", "Qwen").replace("gemma", "gemma-");
                    for quant in ["4bit", "8bit"] {
                        let bits = if quant == "4bit" { 4.5 } else { 8.5 };
                        builds.push(self.build(&format!("lmstudio-community/{title}-{params}-MLX-{quant}"), &format!("{family}-{params}"), Format::Mlx, quant, params, bytes(bits)));
                    }
                    for quant in ["Q4_K_M", "Q8_0"] {
                        let bits = if quant == "Q4_K_M" { 4.85 } else { 8.5 };
                        builds.push(self.build(&format!("lmstudio-community/{title}-{params}-GGUF/{title}-{params}-{quant}.gguf"), &format!("{family}-{params}"), Format::Gguf, quant, params, bytes(bits)));
                    }
                }
                Runtime::Ollama => {
                    builds.push(self.build(&format!("{family}:{params}-nvfp4"), &format!("{params}-nvfp4"), Format::Mlx, "NVFP4", params, bytes(4.3)));
                    builds.push(self.build(&format!("{family}:{params}-q4_K_M"), &format!("{params}-q4_K_M"), Format::Gguf, "Q4_K_M", params, bytes(4.85)));
                }
                Runtime::HfCache => {}
            }
        }
        if let Some(first) = builds.first_mut() {
            first.recommended = true;
        }
        builds
    }
}

fn card(source: Source, id: &str, title: &str, downloads: u64, sizes: &[&str], formats: &[Format]) -> ModelCard {
    let mut card = ModelCard::new(source, id);
    card.title = title.into();
    card.description = format!("{title}: a made-up entry for the demo.");
    card.capabilities = vec!["tools".into(), "vision".into(), "thinking".into()];
    card.sizes = sizes.iter().map(|s| s.to_string()).collect();
    card.formats = formats.to_vec();
    card.downloads = downloads;
    card.likes = downloads / 5000;
    card.updated = Some(Utc::now() - chrono::Duration::days((downloads % 200) as i64));
    card
}

#[async_trait]
impl Provider for Demo {
    fn runtime(&self) -> Runtime {
        self.runtime
    }

    fn caps(&self) -> Caps {
        match self.runtime {
            Runtime::LmStudio => Caps { resumes: false, loads: true, no_load_reason: String::new() },
            Runtime::Ollama => Caps { resumes: true, loads: true, no_load_reason: String::new() },
            Runtime::HfCache => Caps { resumes: true, loads: false, no_load_reason: "The HF cache is storage: models there are loaded by mlx-lm or your own code.".into() },
        }
    }

    async fn status(&self) -> Status {
        Status { running: true, version: "demo".into(), detail: "made-up data".into(), models_dir: Some(format!("/demo/{}", self.runtime.id()).into()) }
    }

    async fn info(&self) -> Vec<(String, String)> {
        vec![("Engine".into(), "demo".into())]
    }

    async fn installed(&self) -> Result<Vec<Installed>> {
        Ok(self.installed.lock().map_err(|_| Error::other("poisoned"))?.clone())
    }

    async fn catalog(&self, _refresh: bool) -> Result<Vec<ModelCard>> {
        Ok(match self.runtime {
            Runtime::LmStudio => vec![
                card(Source::LmStudio, "qwen3.5", "Qwen3.5", 2_900_000, &["9b", "27b", "122b"], &[Format::Gguf, Format::Mlx]),
                card(Source::LmStudio, "gemma-4", "Gemma 4", 9_400_000, &["e4b", "12b", "26b"], &[Format::Gguf, Format::Mlx]),
                card(Source::LmStudio, "bonsai", "Bonsai", 818_600, &["8b"], &[Format::Gguf]),
            ],
            Runtime::Ollama => vec![
                card(Source::Ollama, "qwen3.5", "", 29_000_000, &["9b", "27b", "122b"], &[Format::Gguf, Format::Mlx]),
                card(Source::Ollama, "gemma4", "", 30_000_000, &["e4b", "12b", "26b"], &[Format::Gguf, Format::Mlx]),
                card(Source::Ollama, "mimo-v2.6", "", 219_800, &["8b"], &[Format::Gguf]),
            ],
            Runtime::HfCache => Vec::new(),
        })
    }

    async fn search(&self, query: &str) -> Result<Vec<ModelCard>> {
        Ok(match self.runtime {
            Runtime::Ollama if !query.is_empty() => vec![card(Source::OllamaCommunity, &format!("someone/{query}-tuned"), "", 1_200, &["8b"], &[Format::Gguf])],
            _ => Vec::new(),
        })
    }

    async fn builds(&self, card: &ModelCard) -> Result<Vec<Build>> {
        Ok(match (card.source, self.runtime) {
            (Source::LmStudio, Runtime::LmStudio) | (Source::Ollama, Runtime::Ollama) => self.family_builds(&card.family()),
            (Source::OllamaCommunity, Runtime::Ollama) => vec![self.build(&format!("{}:latest", card.id), "latest", Format::Gguf, "Q4_K_M", "8b", 5 * GB)],
            (Source::HuggingFace, Runtime::LmStudio | Runtime::HfCache) if card.formats.contains(&Format::Mlx) => {
                vec![self.build(&card.id, card.id.rsplit('/').next().unwrap_or(&card.id), Format::Mlx, &quant::mlx_quant_from_name(&card.id), &quant::params_from_name(&card.id), 5 * GB)]
            }
            _ => Vec::new(),
        })
    }

    async fn resolve(&self, reference: &str, quant: Option<&str>) -> Result<Build> {
        let quant = quant.unwrap_or(if self.runtime == Runtime::Ollama { "Q4_K_M" } else { "8bit" });
        let format = if quant.to_lowercase().contains("bit") { Format::Mlx } else { Format::Gguf };
        Ok(self.build(reference, reference, format, quant, &quant::params_from_name(reference), 2 * GB))
    }

    async fn download(&self, build: &Build, progress: mpsc::Sender<Progress>, cancel: CancellationToken) -> Result<()> {
        const STEPS: u32 = 40;
        let total = build.size_bytes.max(1);
        for step in 1..=STEPS {
            tokio::select! {
                _ = cancel.cancelled() => return Err(Error::Cancelled),
                _ = tokio::time::sleep(self.download_time / STEPS) => {}
            }
            let _ = progress.send(Progress::Bytes { done: total / STEPS as u64 * step as u64, total }).await;
        }
        let mut item = Installed::new(self.runtime, build.reference.clone());
        item.name = build.name.clone();
        item.format = build.format;
        item.quant = build.quant.clone();
        item.params = build.params.clone();
        item.size_bytes = build.size_bytes;
        item.health = Health::Ok;
        item.modified = Some(Utc::now());
        let mut installed = self.installed.lock().map_err(|_| Error::other("poisoned"))?;
        installed.retain(|existing| existing.id != item.id);
        installed.push(item);
        Ok(())
    }

    async fn delete(&self, item: &Installed) -> Result<()> {
        if item.bundled {
            return Err(Error::Unsupported("it ships with the runtime".into()));
        }
        self.installed.lock().map_err(|_| Error::other("poisoned"))?.retain(|existing| existing.id != item.id);
        Ok(())
    }

    async fn load(&self, item: &Installed, options: &LoadOptions) -> Result<()> {
        if !self.caps().loads {
            return Err(Error::Unsupported(self.caps().no_load_reason));
        }
        let mut installed = self.installed.lock().map_err(|_| Error::other("poisoned"))?;
        let found = installed.iter_mut().find(|existing| existing.id == item.id).ok_or_else(|| Error::NotFound("not installed".into()))?;
        found.loaded = vec![Loaded { instance: item.id.clone(), size_bytes: fit::needed_memory(item.size_bytes), context: options.context.or(Some(8192)), expires: None }];
        Ok(())
    }

    async fn unload(&self, item: &Installed) -> Result<()> {
        let mut installed = self.installed.lock().map_err(|_| Error::other("poisoned"))?;
        if let Some(found) = installed.iter_mut().find(|existing| existing.id == item.id) {
            found.loaded.clear();
        }
        Ok(())
    }

    async fn updates(&self, items: &[Installed]) -> Result<Vec<(String, UpdateState)>> {
        Ok(items
            .iter()
            .map(|item| {
                let state = if item.id.contains("gemma4") { UpdateState::Available("a newer build was published 2 days ago".into()) } else { UpdateState::Current };
                (item.id.clone(), state)
            })
            .collect())
    }

    async fn doctor(&self) -> Result<Vec<Finding>> {
        let installed = self.installed.lock().map_err(|_| Error::other("poisoned"))?;
        Ok(installed
            .iter()
            .filter_map(|item| match &item.health {
                Health::Broken(problem) => Some(Finding {
                    runtime: self.runtime,
                    id: format!("broken:{}", item.id),
                    severity: Severity::Error,
                    title: format!("{} is {problem}", item.name),
                    detail: "A download was stopped part-way and the folder was left behind.".into(),
                    paths: vec![format!("/demo/{}", item.id).into()],
                    bytes: item.size_bytes,
                    fix: "Delete the folder".into(),
                }),
                _ => None,
            })
            .collect())
    }

    async fn fix(&self, finding: &Finding) -> Result<()> {
        let id = finding.id.trim_start_matches("broken:").to_string();
        self.installed.lock().map_err(|_| Error::other("poisoned"))?.retain(|existing| existing.id != id);
        Ok(())
    }
}
