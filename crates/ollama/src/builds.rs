//! From what the sources say to the builds Ollama can pull.
//!
//! For a model on ollama.com that is its tags page: every tag is a build,
//! tags with the same digest are one build under several names, and a tag
//! that holds the model for several runners is one build per runner. For a
//! Hugging Face repository it is the GGUF files, each pulled as
//! `hf.co/<owner>/<repo>:<quant>`.

use std::collections::HashMap;

use llmpull_core::hardware::Hardware;
use llmpull_core::hf::HfRepo;
use llmpull_core::{Build, Fit, FitInfo, Format, Quant, Runtime, fit, quant};

use crate::manifest::{ChildSummary, short_digest};
use crate::names::{HF_HOST, ModelName, Reference, Runner};
use crate::site::TagRow;

/// The quantization Ollama pulls from a Hugging Face repository when none is named.
const HF_DEFAULT_QUANT: &str = "Q4_K_M";
const CLOUD_NOTE: &str = "cloud: runs on Ollama's servers, not on this machine; pulling stores only a pointer to it";

/// Tags that resolve to the same digest, under the name people would type.
#[derive(Clone, Debug, PartialEq)]
pub struct TagGroup {
    pub row: TagRow,
    /// The other tags, in the page's order.
    pub aliases: Vec<String>,
    /// One of the names is `latest`: this is what the publisher made the default.
    pub is_default: bool,
    pub params: String,
    pub quant: String,
    /// What the names alone say; `Other` when they say nothing.
    named_format: Format,
}

/// Collapse tags that share a digest into one group each. The shortest
/// specific name leads ('12b' rather than 'latest' or '12b-it-q4_K_M'), and
/// whatever the other names reveal about size or quantization is kept.
pub fn group_tags(rows: &[TagRow]) -> Vec<TagGroup> {
    let mut order: Vec<String> = Vec::new();
    let mut members: HashMap<String, Vec<&TagRow>> = HashMap::new();
    for row in rows {
        // A row whose digest could not be read stands alone.
        let key = if row.digest.is_empty() { format!("name:{}", row.name) } else { row.digest.clone() };
        if !members.contains_key(&key) {
            order.push(key.clone());
        }
        members.entry(key).or_default().push(row);
    }

    order
        .iter()
        .filter_map(|key| {
            let mut group = members.remove(key)?;
            let parts: HashMap<&str, quant::TagParts> = group.iter().map(|row| (row.name.as_str(), quant::parse_tag(&row.name))).collect();
            group.sort_by_key(|row| (row.name == "latest", !parts[row.name.as_str()].quant.is_empty(), row.name.len(), row.name.clone()));
            let first_known = |pick: fn(&quant::TagParts) -> &str| group.iter().map(|row| pick(&parts[row.name.as_str()])).find(|text| !text.is_empty()).unwrap_or("").to_string();
            let lead = group[0];
            Some(TagGroup {
                row: TagRow {
                    // Siblings are the same manifest, so what one row is missing another may have.
                    size_max: group.iter().map(|row| row.size_max).max().unwrap_or(0),
                    size_min: group.iter().map(|row| row.size_min).filter(|size| *size > 0).min().unwrap_or(0),
                    mlx: group.iter().any(|row| row.mlx),
                    cloud: group.iter().any(|row| row.cloud),
                    ..lead.clone()
                },
                aliases: rows.iter().filter(|row| row.name != lead.name && group.iter().any(|member| member.name == row.name)).map(|row| row.name.clone()).collect(),
                is_default: group.iter().any(|row| row.name == "latest"),
                params: first_known(|parts| &parts.params),
                quant: first_known(|parts| &parts.quant),
                named_format: group.iter().map(|row| parts[row.name.as_str()].format).find(|format| *format != Format::Other).unwrap_or(Format::Other),
            })
        })
        .collect()
}

/// How a build of this format and size would run. For MLX, `weights` is the
/// sum of the tensors, which is what Ollama holds against free memory; for
/// GGUF it is the files a runner maps.
fn fit_for(format: Format, weights: u64, hw: &Hardware) -> FitInfo {
    match format {
        Format::Mlx | Format::Gguf => fit::for_format(format, fit::estimate(weights, hw), hw),
        // Nothing of a cloud model is loaded here.
        Format::Other => FitInfo::default(),
    }
}

/// The builds of a model on ollama.com. `model` is any name of the model
/// (its tag is ignored); `children` holds, by the twelve-character digest
/// the page shows, the builds behind each tag that has several.
pub fn from_tags(model: &ModelName, groups: &[TagGroup], children: &HashMap<String, Vec<ChildSummary>>, hw: &Hardware) -> Vec<Build> {
    // A child of a list is often also published under a tag of its own, whose name says its quantization.
    let quant_by_digest: HashMap<&str, &str> = groups.iter().filter(|group| !group.quant.is_empty()).map(|group| (group.row.digest.as_str(), group.quant.as_str())).collect();

    let mut builds = Vec::new();
    for group in groups {
        let name = model.with_tag(&group.row.name);
        let base = |reference: Reference, format: Format| {
            let mut build = Build::new(Runtime::Ollama, reference.to_string(), format);
            build.name = group.row.name.clone();
            build.params = group.params.clone();
            build.context = group.row.context;
            build.updated = group.row.updated;
            build.aliases = group.aliases.clone();
            build.command = reference.pull_command();
            build
        };

        if group.row.cloud {
            let mut build = base(Reference::new(name, None), Format::Other);
            build.note = CLOUD_NOTE.into();
            builds.push(build);
            continue;
        }

        if group.row.is_dual() {
            match children.get(&group.row.digest).filter(|found| !found.is_empty()) {
                Some(found) => {
                    // Ollama's first choice is MLX, which is no choice at all off a Mac: there the next one is.
                    let fits: Vec<FitInfo> = found.iter().map(|child| fit_for(child.format, child.weights, hw)).collect();
                    let chosen = fits.iter().position(|fit| fit.verdict != Fit::Unsupported).unwrap_or(0);
                    for (index, child) in found.iter().enumerate() {
                        // The first is the one Ollama pulls by itself; the others have to be asked for.
                        let runner = child.runner().filter(|_| index > 0);
                        let mut build = base(Reference::new(name.clone(), runner), child.format);
                        let label = if !child.quant.is_empty() {
                            child.quant.as_str()
                        } else if let Some(known) = quant_by_digest.get(short_digest(&child.digest)) {
                            known
                        } else if group.named_format == child.format {
                            group.quant.as_str()
                        } else {
                            ""
                        };
                        build.quant = Quant::named(label);
                        build.size_bytes = child.size;
                        build.fit = fits[index].clone();
                        build.recommended = group.is_default && index == chosen;
                        if build.fit.verdict == Fit::Unsupported {
                            build.note = fit::NEEDS_A_MAC.into();
                        } else if let Some(runner) = runner.filter(|_| chosen > 0 && index == chosen) {
                            // The reference names the runner so that the pull cannot fetch the MLX build instead.
                            build.note = format!("the build of this tag that runs here: pulled with the {} runner", runner.as_str());
                        } else if let Some(runner) = runner {
                            build.note = format!("not Ollama's own choice for this tag: pulled with the {} runner", runner.as_str());
                        }
                        builds.push(build);
                    }
                }
                None => {
                    // The registry could not be asked which build is which size.
                    let mut build = base(Reference::new(name, None), Format::Other);
                    build.size_bytes = group.row.size_max;
                    build.fit = fit::estimate(group.row.size_max, hw);
                    build.recommended = group.is_default;
                    build.note = "comes as MLX and as GGUF; Ollama picks MLX on Apple Silicon. Sizes are for the larger of the two".into();
                    builds.push(build);
                }
            }
            continue;
        }

        // The page marks tensor builds; a name can say so too ('-mlx', '-nvfp4'). All else is GGUF.
        let format = if group.row.mlx || group.named_format == Format::Mlx { Format::Mlx } else { Format::Gguf };
        let mut build = base(Reference::new(name, None), format);
        build.quant = Quant::named(&group.quant);
        build.size_bytes = group.row.size_max;
        build.fit = fit_for(format, group.row.size_max, hw);
        build.recommended = group.is_default;
        if build.fit.verdict == Fit::Unsupported {
            build.note = fit::NEEDS_A_MAC.into();
        }
        builds.push(build);
    }
    builds
}

/// The formats a model's tags come in, for its card.
pub fn formats_of(builds: &[Build]) -> Vec<Format> {
    let mut formats: Vec<Format> = builds.iter().map(|build| build.format).filter(|format| *format != Format::Other).collect();
    formats.sort();
    formats.dedup();
    formats
}

/// The builds Ollama can pull from a Hugging Face repository: one per GGUF
/// file. Files split into shards are listed, since people look for them, but
/// cannot be pulled. Nothing for a repository that is not GGUF: Ollama
/// refuses MLX repositories.
pub fn from_hf(repo: &HfRepo, hw: &Hardware) -> Vec<Build> {
    if repo.format() != Format::Gguf {
        return Vec::new();
    }
    struct File<'a> {
        path: &'a str,
        size: u64,
        quant: String,
        shards: u32,
    }
    let mut files: Vec<File> = Vec::new();
    let mut projector = 0u64;
    for file in &repo.files {
        let base = file.path.rsplit('/').next().unwrap_or(&file.path).to_ascii_lowercase();
        if base.starts_with("mmproj") && base.ends_with(".gguf") {
            // Ollama pulls a vision projector at the top of the repository along with the model.
            if !file.path.contains('/') && projector == 0 {
                projector = file.size;
            }
            continue;
        }
        // An importance matrix is calibration data in GGUF clothing, not a model.
        if base.starts_with("imatrix") {
            continue;
        }
        if let Some((quant, _, shards)) = quant::parse_gguf_filename(&file.path) {
            files.push(File { path: &file.path, size: file.size, quant, shards });
        }
    }
    files.sort_by(|a, b| a.path.cmp(b.path));

    // Files at the top are the models; folders hold extras. Only when the top has none do folders count.
    let whole = |file: &&File| file.shards == 0;
    let top: Vec<&File> = files.iter().filter(whole).filter(|file| !file.path.contains('/')).collect();
    let chosen: Vec<&File> = if top.is_empty() && !files.iter().any(|file| !file.path.contains('/')) { files.iter().filter(whole).collect() } else { top };

    let repo_params = quant::params_from_name(repo.id.rsplit('/').next().unwrap_or(&repo.id));
    let reference = |tag: &str| format!("{HF_HOST}/{}:{tag}", repo.id);
    let gated = if repo.gated { "gated: accept its terms on huggingface.co, and give Ollama's key to your account there. " } else { "" };
    let base = |tag: &str, quant: &str, size: u64| {
        let mut build = Build::new(Runtime::Ollama, reference(tag), Format::Gguf);
        build.name = tag.to_string();
        build.quant = Quant::named(quant);
        build.size_bytes = size;
        build.fit = fit::estimate(size, hw);
        build.context = repo.context;
        build.updated = repo.last_modified;
        build.command = format!("ollama pull {}", reference(tag));
        build
    };

    let mut builds = Vec::new();
    for file in &chosen {
        let file_name = file.path.rsplit('/').next().unwrap_or(file.path);
        // Hugging Face finds the file for a quantization by name; when two files
        // share one (plain and 'UD-'), or the name has none, only the file name is exact.
        let unique = !file.quant.is_empty() && chosen.iter().filter(|other| other.quant == file.quant).count() == 1;
        let mut build = base(if unique { &file.quant } else { file_name }, &file.quant, file.size + projector);
        let file_params = quant::params_from_name(file_name);
        build.params = if file_params.is_empty() { repo_params.clone() } else { file_params };
        build.note = format!("{gated}{file_name}{}", if projector > 0 { " + vision projector" } else { "" });
        builds.push(build);
    }
    if let Some(default) = builds.iter_mut().find(|build| build.quant.label == HF_DEFAULT_QUANT) {
        default.recommended = true;
    }

    let mut shard_sizes: Vec<(&str, Vec<u64>)> = Vec::new();
    for file in files.iter().filter(|file| file.shards > 0) {
        match shard_sizes.iter_mut().find(|(quant, _)| *quant == file.quant) {
            Some((_, sizes)) => sizes.push(file.size),
            None => shard_sizes.push((&file.quant, vec![file.size])),
        }
    }
    for (quant, sizes) in shard_sizes {
        if builds.iter().any(|build| build.quant.label == quant) {
            continue;
        }
        let mut build = base(if quant.is_empty() { "split" } else { quant }, quant, sizes.iter().sum());
        build.params = repo_params.clone();
        build.downloadable = false;
        build.note = format!("split into {} files: Ollama cannot pull a GGUF that is split", sizes.len());
        build.command = String::new();
        builds.push(build);
    }
    builds
}

/// Which of a model's builds a request means. `wanted` is the tag the user
/// named (`None` for a bare model name) and `choice` what they asked for
/// beyond it: a quantization ('q8_0', 'nvfp4') or a format ('mlx', 'gguf').
///
/// With neither, the publisher's default. With a tag, that tag. With a
/// choice, the build that matches it among those of the same size as the
/// tag (or as the default).
pub fn pick<'a>(builds: &'a [Build], wanted: Option<&str>, runner: Option<Runner>, choice: Option<&str>) -> Option<&'a Build> {
    let tag_of = |build: &Build| Reference::parse(&build.reference).map(|reference| (reference.name.tag, reference.runner));
    let named = |build: &&Build, tag: &str| build.name.eq_ignore_ascii_case(tag) || build.aliases.iter().any(|alias| alias.eq_ignore_ascii_case(tag));
    // Among builds under one tag, the one for the runner asked for; else Ollama's own pick, which has
    // no runner; and where that one can't run (MLX off a Mac), the first of the others that can.
    let for_runner = |candidates: Vec<&'a Build>| -> Option<&'a Build> {
        match runner {
            Some(runner) => candidates.iter().copied().find(|build| build.format == runner.format() && tag_of(build).is_some_and(|(_, r)| r.is_none() || r == Some(runner))),
            None => {
                let own = candidates.iter().copied().find(|build| tag_of(build).is_some_and(|(_, r)| r.is_none())).or(candidates.first().copied());
                let runs = |build: &&'a Build| build.fit.verdict != Fit::Unsupported;
                own.filter(runs).or_else(|| candidates.iter().copied().find(runs)).or(own)
            }
        }
    };
    let anchor = match wanted {
        Some(tag) => for_runner(builds.iter().filter(|build| named(build, tag)).collect()),
        None => for_runner(builds.iter().filter(|build| build.recommended || named(build, "latest")).collect()).or(builds.iter().find(|build| build.downloadable)),
    }?;
    let Some(choice) = choice.map(str::trim).filter(|choice| !choice.is_empty()) else { return Some(anchor) };

    let format = match choice.to_ascii_lowercase().as_str() {
        "mlx" | "safetensors" => Some(Format::Mlx),
        "gguf" | "llamacpp" | "llama.cpp" | "ggml" => Some(Format::Gguf),
        _ => None,
    };
    let label = quant::canonical(choice);
    let matches = |build: &&Build| match format {
        Some(format) => build.format == format,
        None => build.quant.label == label,
    };
    if matches(&anchor) {
        return Some(anchor);
    }
    // Prefer another build under the same tag, then one of the same size.
    let same_tag = builds.iter().filter(|build| build.name == anchor.name).find(matches);
    let same_size = || builds.iter().filter(|build| build.downloadable && build.params == anchor.params).filter(matches).min_by_key(|build| build.name.len());
    same_tag.or_else(same_size)
}

/// For a Hugging Face repository with no quantization asked for: Ollama's
/// own default if this machine runs it, else the best that fits, else the smallest.
pub fn pick_hf<'a>(builds: &'a [Build], choice: Option<&str>) -> Option<&'a Build> {
    let available: Vec<&Build> = builds.iter().filter(|build| build.downloadable).collect();
    if let Some(choice) = choice.map(str::trim).filter(|choice| !choice.is_empty()) {
        let label = quant::canonical(choice);
        return available
            .iter()
            .copied()
            .find(|build| build.quant.label == label)
            .or_else(|| available.iter().copied().find(|build| build.name.eq_ignore_ascii_case(choice)))
            // Listed but not downloadable: better to say why than to say it is unknown.
            .or_else(|| builds.iter().find(|build| build.quant.label == label));
    }
    let comfortable = |build: &&&Build| matches!(build.fit.verdict, Fit::Full | Fit::Unknown);
    available
        .iter()
        .find(|build| build.recommended && build.fit.verdict.runs())
        .or_else(|| available.iter().filter(comfortable).max_by(|a, b| a.quant.bits.total_cmp(&b.quant.bits)))
        .or_else(|| available.iter().min_by_key(|build| build.size_bytes))
        .copied()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::site::parse_tags;
    use llmpull_core::fmt;
    use llmpull_core::hf::HfFile;

    fn mac() -> Hardware {
        Hardware { chip: "Test".into(), ram: 64 << 30, metal_budget: 52 << 30, ..Hardware::default() }
    }

    fn gemma4() -> Vec<TagGroup> {
        let now = fmt::parse_datetime("2026-12-09T12:00:00Z").expect("a date");
        group_tags(&parse_tags(include_str!("../tests/fixtures/tags_gemma4.html"), "library/gemma4", now))
    }

    fn child(digest: &str, runner: &str, format: Format, size: u64, weights: u64, quant: &str) -> ChildSummary {
        ChildSummary { digest: format!("sha256:{digest}{}", "0".repeat(64 - digest.len())), runner: runner.into(), format, size, weights, quant: quant.into() }
    }

    /// The two builds behind gemma4:12b, as the registry describes them.
    fn children_of_12b() -> HashMap<String, Vec<ChildSummary>> {
        HashMap::from([(
            "312246b09fab".to_string(),
            vec![
                child("c7597fc90b86", "mlx", Format::Mlx, 7_714_091_504, 7_649_656_316, ""),
                child("6114515d63c1", "llamacpp", Format::Gguf, 8_021_618_941, 8_021_608_448, ""),
            ],
        )])
    }

    fn gemma4_builds() -> Vec<Build> {
        from_tags(&ModelName::parse("gemma4").expect("a name"), &gemma4(), &children_of_12b(), &mac())
    }

    fn find<'a>(builds: &'a [Build], reference: &str) -> &'a Build {
        builds.iter().find(|build| build.reference == reference).unwrap_or_else(|| panic!("no build {reference}"))
    }

    #[test]
    fn tags_with_one_digest_are_one_group() {
        let groups = gemma4();
        let group = |name: &str| groups.iter().find(|group| group.row.name == name).unwrap_or_else(|| panic!("no group {name}"));

        // 'latest' and 'e4b' are the same list; the specific name leads.
        let default = group("e4b");
        assert_eq!(default.aliases, vec!["latest"]);
        assert!(default.is_default && default.row.is_dual());
        assert_eq!(default.params, "e4b");

        // '12b-mlx' and '12b-nvfp4': the alias says which quantization the plain name is.
        let mlx = group("12b-mlx");
        assert_eq!((mlx.aliases.clone(), mlx.quant.as_str(), mlx.named_format), (vec!["12b-nvfp4".to_string()], "NVFP4", Format::Mlx));
        assert_eq!(group("26b").aliases, vec!["26b-a4b"]);
        assert!(groups.iter().all(|group| group.row.name != "latest"));
        assert_eq!(groups.len(), 51 - 6, "six tags are second names for another");
    }

    #[test]
    fn a_dual_tag_is_one_build_per_runner() {
        let builds = gemma4_builds();
        let mlx = find(&builds, "gemma4:12b");
        let gguf = find(&builds, "gemma4:12b@llamacpp");

        assert_eq!((mlx.format, mlx.size_bytes, mlx.name.as_str()), (Format::Mlx, 7_714_091_504, "12b"));
        assert_eq!((gguf.format, gguf.size_bytes, gguf.name.as_str()), (Format::Gguf, 8_021_618_941, "12b"));
        assert_eq!(mlx.command, "ollama pull gemma4:12b");
        assert_eq!(gguf.command, "ollama pull --runner llamacpp gemma4:12b");
        assert!(mlx.note.is_empty() && gguf.note.contains("llamacpp"));
        assert_eq!((mlx.params.as_str(), mlx.context), ("12b", Some(262_144)));
        assert!(mlx.downloadable && gguf.downloadable && mlx.updated.is_some());

        // MLX is judged on its tensors alone.
        assert_eq!(mlx.fit, fit::estimate(7_649_656_316, &mac()));
        assert_eq!(mlx.fit.verdict, Fit::Full);
        // The GGUF child is also published as '12b-it-q4_K_M', which names its quantization.
        assert_eq!(gguf.quant.label, "Q4_K_M");
        assert_eq!(mlx.quant.label, "");
        assert_ne!(mlx.key(), gguf.key());
    }

    /// A Linux machine with a graphics card: nothing on it runs MLX.
    fn card() -> Hardware {
        Hardware { chip: "Test".into(), ram: 64 << 30, gpu: "Card".into(), vram: 12 << 30, ..Hardware::default() }
    }

    #[test]
    fn off_a_mac_the_gguf_build_of_a_dual_tag_is_the_one_to_get() {
        let mut children = children_of_12b();
        // 'e4b' is the publisher's default, and comes both ways as well.
        children.insert("009acb0d7fe1".to_string(), vec![child("aaaa", "mlx", Format::Mlx, 9_500_000_000, 9_400_000_000, ""), child("bbbb", "llamacpp", Format::Gguf, 6_600_000_000, 6_600_000_000, "")]);
        let groups = gemma4();
        assert!(groups.iter().any(|group| group.row.name == "e4b" && group.row.digest == "009acb0d7fe1"), "the fixture's digest for e4b");
        let builds = from_tags(&ModelName::parse("gemma4").expect("a name"), &groups, &children, &card());

        let mlx = find(&builds, "gemma4:12b");
        let gguf = find(&builds, "gemma4:12b@llamacpp");
        assert_eq!((mlx.fit.verdict, mlx.note.as_str()), (Fit::Unsupported, fit::NEEDS_A_MAC));
        assert_eq!(gguf.fit.verdict, Fit::Full);
        // Still pulled by naming the runner, so that it is the GGUF build that arrives.
        assert_eq!(gguf.command, "ollama pull --runner llamacpp gemma4:12b");
        assert!(gguf.note.contains("runs here"), "{}", gguf.note);

        // The recommendation moves from the MLX build to the one that runs.
        assert!(!find(&builds, "gemma4:e4b").recommended && find(&builds, "gemma4:e4b@llamacpp").recommended);
        // Tags that are MLX only say so as well.
        assert_eq!(find(&builds, "gemma4:12b-mlx").fit.verdict, Fit::Unsupported);
        assert_eq!(find(&builds, "gemma4:12b-it-q8_0").fit.verdict, Fit::Tight);

        let pick = |tag: Option<&str>, runner: Option<Runner>, choice: Option<&str>| pick(&builds, tag, runner, choice).map(|build| build.reference.as_str());
        assert_eq!(pick(None, None, None), Some("gemma4:e4b@llamacpp"));
        assert_eq!(pick(Some("latest"), None, None), Some("gemma4:e4b@llamacpp"));
        assert_eq!(pick(Some("12b"), None, None), Some("gemma4:12b@llamacpp"));
        // Asked for outright, the MLX build is still found: the verdict says the rest.
        assert_eq!(pick(Some("12b"), Some(Runner::Mlx), None), Some("gemma4:12b"));
        assert_eq!(pick(Some("12b-mlx"), None, None), Some("gemma4:12b-mlx"));
    }

    #[test]
    fn a_dual_tag_the_registry_could_not_explain_is_one_honest_build() {
        let builds = gemma4_builds();
        // No children were given for 'e4b' (alias 'latest').
        let build = find(&builds, "gemma4:e4b");
        assert_eq!((build.format, build.size_bytes), (Format::Other, 9_500_000_000));
        assert!(build.note.contains("MLX and as GGUF"));
        assert!(build.recommended && build.aliases == vec!["latest"]);
        assert!(builds.iter().all(|build| build.reference != "gemma4:e4b@llamacpp"));
    }

    #[test]
    fn single_tags_take_their_format_from_the_page_and_the_name() {
        let builds = gemma4_builds();
        let mlx = find(&builds, "gemma4:12b-mlx");
        assert_eq!((mlx.format, mlx.quant.label.as_str(), mlx.size_bytes), (Format::Mlx, "NVFP4", 7_700_000_000));
        assert_eq!(mlx.aliases, vec!["12b-nvfp4"]);
        assert_eq!(find(&builds, "gemma4:12b-mlx-bf16").quant.label, "BF16");

        let gguf = find(&builds, "gemma4:12b-it-q8_0");
        assert_eq!((gguf.format, gguf.quant.label.as_str(), gguf.params.as_str()), (Format::Gguf, "Q8_0", "12b"));
        assert_eq!(find(&builds, "gemma4:12b-it-qat").format, Format::Gguf);

        // 64 GB of BF16 does not fit in 64 GB of memory.
        assert_eq!(find(&builds, "gemma4:31b-mlx-bf16").fit.verdict, Fit::TooBig);
        assert_eq!(find(&builds, "gemma4:26b-a4b-it-bf16").fit.verdict, Fit::Tight);
    }

    #[test]
    fn cloud_tags_say_so() {
        let builds = gemma4_builds();
        for reference in ["gemma4:cloud", "gemma4:31b-cloud"] {
            let cloud = find(&builds, reference);
            assert!(cloud.note.starts_with("cloud"), "{}", cloud.note);
            assert_eq!((cloud.format, cloud.size_bytes, cloud.fit.verdict), (Format::Other, 0, Fit::Unknown));
        }
        assert_eq!(formats_of(&builds), vec![Format::Mlx, Format::Gguf]);
    }

    #[test]
    fn community_models_keep_their_owner() {
        let now = fmt::parse_datetime("2026-12-09T12:00:00Z").expect("a date");
        let rows = parse_tags(include_str!("../tests/fixtures/tags_community.html"), "huihui_ai/deephermes3-abliterated", now);
        let model = ModelName::parse("huihui_ai/deephermes3-abliterated").expect("a name");
        let builds = from_tags(&model, &group_tags(&rows), &HashMap::new(), &mac());
        let references: Vec<&str> = builds.iter().map(|build| build.reference.as_str()).collect();
        assert_eq!(
            references,
            vec!["huihui_ai/deephermes3-abliterated:8b", "huihui_ai/deephermes3-abliterated:8b-preview-q8_0", "huihui_ai/deephermes3-abliterated:8b-preview-f16"]
        );
        assert_eq!(builds[0].aliases, vec!["latest", "8b-preview", "8b-preview-q4_K_M"]);
        assert_eq!((builds[0].quant.label.as_str(), builds[0].recommended, builds[0].format), ("Q4_K_M", true, Format::Gguf));
    }

    #[test]
    fn picking_a_build_for_what_was_typed() {
        let builds = gemma4_builds();
        let pick = |tag: Option<&str>, runner: Option<Runner>, choice: Option<&str>| pick(&builds, tag, runner, choice).map(|build| build.reference.as_str());

        // A bare name means the publisher's default; a tag means that tag, as Ollama would pull it.
        assert_eq!(pick(None, None, None), Some("gemma4:e4b"));
        assert_eq!(pick(Some("latest"), None, None), Some("gemma4:e4b"));
        assert_eq!(pick(Some("12b"), None, None), Some("gemma4:12b"));
        assert_eq!(pick(Some("12B-IT-Q8_0"), None, None), Some("gemma4:12b-it-q8_0"));
        assert_eq!(pick(Some("12b-nvfp4"), None, None), Some("gemma4:12b-mlx"));
        assert_eq!(pick(Some("nope"), None, None), None);

        // A runner or a format picks among the builds under the tag.
        assert_eq!(pick(Some("12b"), Some(Runner::LlamaCpp), None), Some("gemma4:12b@llamacpp"));
        assert_eq!(pick(Some("12b"), None, Some("gguf")), Some("gemma4:12b@llamacpp"));
        assert_eq!(pick(Some("12b"), None, Some("mlx")), Some("gemma4:12b"));

        // A quantization picks among the builds of the same size.
        assert_eq!(pick(Some("12b"), None, Some("q8_0")), Some("gemma4:12b-it-q8_0"));
        assert_eq!(pick(Some("12b"), None, Some("Q4_K_M")), Some("gemma4:12b@llamacpp"));
        assert_eq!(pick(Some("12b"), None, Some("mxfp8")), Some("gemma4:12b-mxfp8"));
        assert_eq!(pick(Some("12b"), None, Some("q2_k")), None);
    }

    fn repo(fixture: &str, id: &str) -> HfRepo {
        // The fixtures are the Hub's file listings; a repository's details carry the same paths and sizes.
        let listing: Vec<serde_json::Value> = serde_json::from_str(fixture).expect("a listing");
        let files = listing
            .iter()
            .filter(|entry| entry["type"] == "file")
            .map(|entry| HfFile { path: entry["path"].as_str().unwrap_or("").to_string(), size: entry["size"].as_u64().unwrap_or(0), sha256: String::new() })
            .collect();
        HfRepo { id: id.into(), library: "gguf".into(), files, context: Some(131_072), ..HfRepo::default() }
    }

    #[test]
    fn a_hugging_face_repository_is_one_build_per_file() {
        let builds = from_hf(&repo(include_str!("../tests/fixtures/hf_tree.json"), "bartowski/Llama-3.2-3B-Instruct-GGUF"), &mac());
        assert!(builds.len() > 5);
        let default = builds.iter().find(|build| build.recommended).expect("Q4_K_M is the default");
        assert_eq!(default.reference, "hf.co/bartowski/Llama-3.2-3B-Instruct-GGUF:Q4_K_M");
        assert_eq!((default.name.as_str(), default.format, default.params.as_str()), ("Q4_K_M", Format::Gguf, "3b"));
        assert_eq!(default.command, "ollama pull hf.co/bartowski/Llama-3.2-3B-Instruct-GGUF:Q4_K_M");
        assert!(default.note.ends_with(".gguf") && default.downloadable);
        assert_eq!(default.context, Some(131_072));
        assert!(default.size_bytes > 1_000_000_000 && default.fit.verdict == Fit::Full);
        assert!(builds.iter().all(|build| build.runtime == Runtime::Ollama && !build.quant.label.is_empty()));

        assert_eq!(pick_hf(&builds, None).map(|build| build.name.as_str()), Some("Q4_K_M"));
        assert_eq!(pick_hf(&builds, Some("q8_0")).map(|build| build.name.as_str()), Some("Q8_0"));
        assert_eq!(pick_hf(&builds, Some("Q1_X")), None);
    }

    #[test]
    fn split_files_are_listed_but_cannot_be_pulled() {
        let builds = from_hf(&repo(include_str!("../tests/fixtures/hf_tree_sharded.json"), "unsloth/Qwen3.8-27B-GGUF"), &mac());
        let split: Vec<&Build> = builds.iter().filter(|build| !build.downloadable).collect();
        assert!(!split.is_empty());
        for build in &split {
            assert!(build.note.contains("split into") && build.command.is_empty(), "{}", build.note);
            assert!(build.size_bytes > 0 && build.params == "27b");
        }
        let bf16 = builds.iter().find(|build| build.name == "BF16").expect("the split BF16");
        assert_eq!((bf16.size_bytes, bf16.downloadable), (49_986_159_616 + 4_671_576_000, false));
        assert!(bf16.note.contains("2 files"));

        // The vision projector is pulled along with the model, so it counts.
        let q4 = builds.iter().find(|build| build.name == "Q4_K_M").expect("Q4_K_M");
        assert_eq!(q4.size_bytes, 16_564_259_744 + 931_146_432);
        assert!(q4.note.contains("vision projector") && q4.downloadable);
        // A draft head in a folder does not shadow the real Q4_0, and the imatrix is no model.
        assert!(builds.iter().find(|build| build.name == "Q4_0").expect("Q4_0").note.starts_with("Qwen3.8-27B-Q4_0.gguf"));
        assert!(builds.iter().all(|build| !build.note.contains("imatrix") && !build.note.contains("mtp-")));
        // Asked for by name, a split build is found, so the caller can say why it won't download.
        let label = split[0].quant.label.clone();
        assert_eq!(pick_hf(&builds, Some(&label)).map(|build| build.downloadable), Some(false));
        assert!(pick_hf(&builds, None).is_some_and(|build| build.downloadable));
    }

    #[test]
    fn two_files_of_one_quantization_go_by_file_name() {
        let file = |path: &str, size: u64| HfFile { path: path.into(), size, sha256: String::new() };
        let repo = HfRepo {
            id: "unsloth/gemma-3-270m-it-GGUF".into(),
            library: "gguf".into(),
            gated: true,
            files: vec![
                file("gemma-3-270m-it-Q4_K_M.gguf", 253_115_424),
                file("gemma-3-270m-it-Q8_0.gguf", 291_546_144),
                file("gemma-3-270m-it-UD-Q8_0.gguf", 300_000_000),
                file("mmproj-F16.gguf", 1_000_000),
                file("extras/draft-Q2_K.gguf", 5),
                file("README.md", 10),
            ],
            ..HfRepo::default()
        };
        let builds = from_hf(&repo, &mac());
        let names: Vec<&str> = builds.iter().map(|build| build.name.as_str()).collect();
        assert_eq!(names, vec!["Q4_K_M", "gemma-3-270m-it-Q8_0.gguf", "gemma-3-270m-it-UD-Q8_0.gguf"]);
        assert_eq!(builds[1].reference, "hf.co/unsloth/gemma-3-270m-it-GGUF:gemma-3-270m-it-Q8_0.gguf");
        // The projector comes along with every build.
        assert_eq!(builds[0].size_bytes, 253_115_424 + 1_000_000);
        assert!(builds[0].note.starts_with("gated") && builds[0].note.ends_with("+ vision projector"));
        assert_eq!(builds[0].params, "270m");
    }

    #[test]
    fn nothing_for_a_repository_ollama_cannot_pull() {
        let mlx = HfRepo { id: "mlx-community/Qwen3.5-9B-8bit".into(), library: "mlx".into(), tags: vec!["mlx".into()], ..HfRepo::default() };
        assert!(from_hf(&mlx, &mac()).is_empty());
        assert!(from_hf(&HfRepo { id: "org/plain".into(), ..HfRepo::default() }, &mac()).is_empty());
    }
}
