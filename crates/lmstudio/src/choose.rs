//! From what someone typed to what they meant, and from a table of builds
//! to the one this Mac should get.

use llmpull_core::{Build, Error, Fit, Format, Result, quant};

/// Where a two-part name may be looked up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Scope {
    /// Typed bare: LM Studio's catalog first, as `lms get` does, then Hugging Face.
    Anywhere,
    /// Given as a huggingface.co address.
    Hub,
    /// Given as an lmstudio.ai address.
    Catalog,
}

/// What a typed reference names.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Wanted {
    /// One file of a Hugging Face repository: 'owner/repo/file.gguf'.
    File { reference: String },
    /// 'owner/name': a catalog entry ('google/gemma-4-12b') or a repository.
    Pair { id: String, scope: Scope },
    /// A catalog family, optionally narrowed to one size: 'gemma-4', 'gemma-4:12b'.
    Family { id: String, size: String },
}

fn strip_prefix_ignoring_case<'a>(text: &'a str, prefix: &str) -> Option<&'a str> {
    text.get(..prefix.len()).filter(|head| head.eq_ignore_ascii_case(prefix)).map(|_| &text[prefix.len()..])
}

fn valid_part(part: &str) -> bool {
    !part.is_empty() && part != "." && part != ".." && part.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
}

/// Take apart what was typed: 'owner/repo', 'owner/repo@quant',
/// 'owner/repo/file.gguf', a huggingface.co or lmstudio.ai address of any of
/// those, a catalog entry such as 'google/gemma-4-12b@q8_0', or a catalog
/// family such as 'gemma-4:12b'. Returns the quantization asked for with '@', if any.
pub(crate) fn parse_reference(typed: &str) -> Result<(Wanted, Option<String>)> {
    let invalid = || Error::NotFound(format!("'{}' isn't a model name; expected owner/repo, a catalog name such as gemma-4, or a Hugging Face address", typed.trim()));
    let mut text = typed.trim();
    for scheme in ["https://", "http://"] {
        text = strip_prefix_ignoring_case(text, scheme).unwrap_or(text);
    }
    text = strip_prefix_ignoring_case(text, "www.").unwrap_or(text);
    let mut scope = Scope::Anywhere;
    for (host, found) in [("huggingface.co/", Scope::Hub), ("hf.co/", Scope::Hub), ("lmstudio.ai/models/", Scope::Catalog)] {
        if let Some(rest) = strip_prefix_ignoring_case(text, host) {
            (text, scope) = (rest, found);
            break;
        }
    }
    let text = text.split(['?', '#']).next().unwrap_or(text).trim_matches('/');
    let (text, asked_quant) = match text.rsplit_once('@') {
        Some((name, quant)) if !quant.contains('/') && !quant.is_empty() => (name, Some(quant.to_string())),
        _ => (text, None),
    };

    let mut parts: Vec<&str> = text.split('/').collect();
    // A browser address of a file: owner/repo/blob/main/file.gguf.
    if scope == Scope::Hub && parts.len() > 4 && matches!(parts[2], "blob" | "resolve" | "tree") {
        parts.drain(2..4);
    } else if scope == Scope::Hub && parts.len() == 4 && parts[2] == "tree" {
        parts.truncate(2);
    }
    let wanted = match parts.as_slice() {
        [name] if scope != Scope::Hub => {
            // 'gemma-4:12b', the way Ollama names a size.
            let (id, size) = name.split_once(':').unwrap_or((name, ""));
            if !valid_part(id) || !(size.is_empty() || valid_part(size)) {
                return Err(invalid());
            }
            Wanted::Family { id: id.to_ascii_lowercase(), size: size.to_ascii_lowercase() }
        }
        [owner, name] if valid_part(owner) && valid_part(name) => Wanted::Pair { id: format!("{owner}/{name}"), scope },
        [owner, name, file @ ..] if scope != Scope::Catalog && valid_part(owner) && valid_part(name) && file.iter().all(|part| valid_part(part)) => {
            Wanted::File { reference: format!("{owner}/{name}/{}", file.join("/")) }
        }
        _ => return Err(invalid()),
    };
    Ok((wanted, asked_quant))
}

/// Full precision is for converting and measuring, not for running: twice the
/// memory of 8-bit for no difference anyone can see.
fn sensible_precision(build: &Build) -> bool {
    build.quant.bits < 12.0
}

/// The build to get when nobody says which: the biggest model that fits
/// entirely in the memory the GPU may use; of that model, LM Studio's own pick,
/// in MLX when it comes in MLX and this is a Mac (anywhere else MLX builds
/// can't run and are passed over), at the highest precision short of full.
/// When nothing fits entirely, the smallest that runs at all.
/// With `quant`, the same among the builds of that quantization only.
pub(crate) fn best<'a>(builds: &'a [Build], asked_quant: Option<&str>) -> Option<&'a Build> {
    let asked = asked_quant.map(quant::canonical).filter(|label| !label.is_empty());
    let candidates: Vec<&Build> =
        builds.iter().filter(|build| build.downloadable && build.fit.verdict != Fit::Unsupported && asked.as_ref().is_none_or(|label| build.quant.label.eq_ignore_ascii_case(label))).collect();
    let params = |build: &Build| quant::param_count(&build.params);

    let fitting: Vec<&Build> = candidates.iter().copied().filter(|build| build.fit.verdict == Fit::Full).collect();
    if !fitting.is_empty() {
        let biggest = fitting.iter().map(|build| params(build)).fold(0.0, f64::max);
        return fitting
            .into_iter()
            .filter(|build| params(build) == biggest)
            .max_by_key(|build| (sensible_precision(build), build.recommended, build.format == Format::Mlx, build.size_bytes));
    }
    let running: Vec<&Build> = candidates.iter().copied().filter(|build| matches!(build.fit.verdict, Fit::Tight | Fit::Partial)).collect();
    if !running.is_empty() {
        return running.into_iter().min_by(|a, b| params(a).total_cmp(&params(b)).then(a.size_bytes.cmp(&b.size_bytes)));
    }
    // No estimates at all: trust LM Studio's recommendation, else its order.
    if candidates.iter().all(|build| build.fit.verdict == Fit::Unknown) {
        return candidates.iter().copied().find(|build| build.recommended).or(candidates.first().copied());
    }
    None
}

/// Why `best` found nothing, in words for the user.
pub(crate) fn why_nothing(what: &str, builds: &[Build], asked_quant: Option<&str>) -> Error {
    if builds.is_empty() {
        return Error::NotFound(format!("LM Studio offers nothing to download for {what}"));
    }
    let mut offered: Vec<&str> = builds.iter().map(|build| build.quant.label.as_str()).filter(|label| !label.is_empty()).collect();
    offered.sort_unstable();
    offered.dedup();
    match asked_quant {
        Some(asked) if !builds.iter().any(|build| build.quant.label.eq_ignore_ascii_case(&quant::canonical(asked))) => {
            Error::NotFound(format!("{what} has no {asked} build (it has: {})", if offered.is_empty() { "none named".to_string() } else { offered.join(", ") }))
        }
        _ if builds.iter().all(|build| build.fit.verdict == Fit::Unsupported) => Error::NotFound(format!("{what} comes as MLX only, which runs on Apple Silicon and not on this machine")),
        _ => Error::NotFound(format!("none of the builds of {what} fit in this machine's memory")),
    }
}

/// Settle which builds of a catalog family are flagged as the pick.
///
/// LM Studio flags one file per repository. A GGUF repository holds every
/// quantization, so there the flag means something. An MLX repository holds
/// one, so every MLX build arrives flagged. For each catalog entry (builds
/// sharing a `name`), keep the flag on one MLX build only: by LM Studio's own
/// rule for GGUF, the highest precision short of full that still fits.
pub(crate) fn settle_recommendations(builds: &mut [Build]) {
    let mut names: Vec<String> = builds.iter().map(|build| build.name.clone()).collect();
    names.sort_unstable();
    names.dedup();
    for name in names {
        let of_entry = |build: &Build| build.name == name && build.format == Format::Mlx;
        let pick = builds
            .iter()
            .filter(|build| of_entry(build) && build.fit.verdict == Fit::Full && sensible_precision(build))
            .max_by_key(|build| build.size_bytes)
            .map(|build| build.reference.clone());
        for build in builds.iter_mut().filter(|build| of_entry(build)) {
            build.recommended = pick.as_deref() == Some(build.reference.as_str());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use llmpull_core::{FitInfo, Quant, Runtime};

    fn build(reference: &str, name: &str, params: &str, quant: &str, gb: f64, verdict: Fit, recommended: bool) -> Build {
        let format = if reference.ends_with(".gguf") { Format::Gguf } else { Format::Mlx };
        let mut build = Build::new(Runtime::LmStudio, reference, format);
        build.name = name.into();
        build.params = params.into();
        build.quant = Quant::named(quant);
        build.size_bytes = (gb * 1e9) as u64;
        build.fit = FitInfo { verdict, need_bytes: 0, by_runtime: true };
        build.recommended = recommended;
        build
    }

    #[test]
    fn typed_references() {
        let parse = |text: &str| parse_reference(text).unwrap();
        assert_eq!(parse("org/Repo-GGUF"), (Wanted::Pair { id: "org/Repo-GGUF".into(), scope: Scope::Anywhere }, None));
        assert_eq!(parse("org/Repo-GGUF@q4_k_m"), (Wanted::Pair { id: "org/Repo-GGUF".into(), scope: Scope::Anywhere }, Some("q4_k_m".into())));
        assert_eq!(parse(" https://huggingface.co/org/Repo-GGUF/ "), (Wanted::Pair { id: "org/Repo-GGUF".into(), scope: Scope::Hub }, None));
        assert_eq!(parse("hf.co/org/repo/tree/main"), (Wanted::Pair { id: "org/repo".into(), scope: Scope::Hub }, None));
        assert_eq!(parse("org/Repo-GGUF/Model-Q4_K_M.gguf"), (Wanted::File { reference: "org/Repo-GGUF/Model-Q4_K_M.gguf".into() }, None));
        assert_eq!(
            parse("https://huggingface.co/org/Repo-GGUF/blob/main/Model-Q4_K_M.gguf?download=true"),
            (Wanted::File { reference: "org/Repo-GGUF/Model-Q4_K_M.gguf".into() }, None)
        );
        assert_eq!(parse("https://lmstudio.ai/models/google/gemma-4-12b"), (Wanted::Pair { id: "google/gemma-4-12b".into(), scope: Scope::Catalog }, None));
        assert_eq!(parse("https://lmstudio.ai/models/gemma-4"), (Wanted::Family { id: "gemma-4".into(), size: String::new() }, None));
        assert_eq!(parse("Gemma-4:12B@8bit"), (Wanted::Family { id: "gemma-4".into(), size: "12b".into() }, Some("8bit".into())));
        assert_eq!(parse("qwen3.5"), (Wanted::Family { id: "qwen3.5".into(), size: String::new() }, None));
        for nonsense in ["", "a b/c", "org/../etc", "https://huggingface.co/justone", "org/repo/..", "x:y:z"] {
            assert!(matches!(parse_reference(nonsense), Err(Error::NotFound(_))), "{nonsense:?} should be refused");
        }
    }

    #[test]
    fn follows_lm_studio_within_one_repository() {
        let builds = [
            build("o/r/m-Q4_K_M.gguf", "m-Q4_K_M", "3b", "Q4_K_M", 2.0, Fit::Full, false),
            build("o/r/m-Q8_0.gguf", "m-Q8_0", "3b", "Q8_0", 3.4, Fit::Full, true),
            build("o/r/m-F16.gguf", "m-F16", "3b", "F16", 6.4, Fit::Full, false),
        ];
        assert_eq!(best(&builds, None).unwrap().reference, "o/r/m-Q8_0.gguf");
        assert_eq!(best(&builds, Some("q4_k_m")).unwrap().reference, "o/r/m-Q4_K_M.gguf");
        assert_eq!(best(&builds, Some("fp16")).unwrap().reference, "o/r/m-F16.gguf");
        assert!(best(&builds, Some("Q2_K")).is_none());
        let reason = why_nothing("o/r", &builds, Some("Q2_K")).to_string();
        assert_eq!(reason, "o/r has no Q2_K build (it has: F16, Q4_K_M, Q8_0)");
    }

    #[test]
    fn takes_the_biggest_model_that_fits_and_prefers_mlx() {
        let mut builds = vec![
            build("c/g-4b-GGUF/g-4b-Q4_K_M.gguf", "g-4b", "4b", "Q4_K_M", 3.0, Fit::Full, true),
            build("c/g-12b-GGUF/g-12b-Q4_K_M.gguf", "g-12b", "12b", "Q4_K_M", 7.5, Fit::Full, true),
            build("c/g-12b-GGUF/g-12b-Q8_0.gguf", "g-12b", "12b", "Q8_0", 13.0, Fit::Full, false),
            build("c/g-12b-MLX-4bit", "g-12b", "12b", "4bit", 7.4, Fit::Full, true),
            build("c/g-12b-MLX-8bit", "g-12b", "12b", "8bit", 13.1, Fit::Full, true),
            build("c/g-12b-MLX-bf16", "g-12b", "12b", "bf16", 24.0, Fit::Full, true),
            build("c/g-70b-GGUF/g-70b-Q4_K_M.gguf", "g-70b", "70b", "Q4_K_M", 43.0, Fit::Tight, true),
            build("c/g-70b-MLX-4bit", "g-70b", "70b", "4bit", 41.0, Fit::Tight, true),
        ];
        settle_recommendations(&mut builds);
        let flagged: Vec<&str> = builds.iter().filter(|build| build.recommended).map(|build| build.reference.as_str()).collect();
        // One MLX pick per entry (none where nothing fits entirely); LM Studio's GGUF picks untouched.
        assert_eq!(flagged, vec!["c/g-4b-GGUF/g-4b-Q4_K_M.gguf", "c/g-12b-GGUF/g-12b-Q4_K_M.gguf", "c/g-12b-MLX-8bit", "c/g-70b-GGUF/g-70b-Q4_K_M.gguf"]);
        assert_eq!(best(&builds, None).unwrap().reference, "c/g-12b-MLX-8bit");
        assert_eq!(best(&builds, Some("4bit")).unwrap().reference, "c/g-12b-MLX-4bit");
        assert_eq!(best(&builds, Some("Q4_K_M")).unwrap().reference, "c/g-12b-GGUF/g-12b-Q4_K_M.gguf");
    }

    #[test]
    fn falls_back_to_the_smallest_that_runs() {
        let builds = [
            build("o/big-70b/x.gguf", "big", "70b", "Q4_K_M", 43.0, Fit::Partial, true),
            build("o/huge-120b/x.gguf", "huge", "120b", "Q4_K_M", 70.0, Fit::Tight, true),
            build("o/vast-400b/x.gguf", "vast", "400b", "Q4_K_M", 240.0, Fit::TooBig, true),
        ];
        assert_eq!(best(&builds, None).unwrap().reference, "o/big-70b/x.gguf");
        assert!(best(&builds[2..], None).is_none());
        assert_eq!(why_nothing("vast", &builds[2..], None).to_string(), "none of the builds of vast fit in this machine's memory");
        assert!(best(&[], None).is_none());
        assert_eq!(why_nothing("o/r", &[], None).to_string(), "LM Studio offers nothing to download for o/r");
    }

    #[test]
    fn builds_that_cannot_run_here_are_passed_over() {
        // Off a Mac: MLX builds are listed, and marked, but never the pick.
        let mut builds = [
            build("c/g-12b-GGUF/g-12b-Q4_K_M.gguf", "g-12b", "12b", "Q4_K_M", 7.5, Fit::Full, true),
            build("c/g-12b-MLX-4bit", "g-12b", "12b", "4bit", 7.4, Fit::Unsupported, true),
            build("c/g-12b-MLX-8bit", "g-12b", "12b", "8bit", 13.1, Fit::Unsupported, true),
        ];
        settle_recommendations(&mut builds);
        assert_eq!(builds.iter().filter(|build| build.recommended).map(|build| build.reference.as_str()).collect::<Vec<_>>(), vec!["c/g-12b-GGUF/g-12b-Q4_K_M.gguf"]);
        assert_eq!(best(&builds, None).unwrap().reference, "c/g-12b-GGUF/g-12b-Q4_K_M.gguf");
        assert!(best(&builds, Some("8bit")).is_none());
        assert!(best(&builds[1..], None).is_none());
        assert_eq!(why_nothing("g-12b", &builds[1..], None).to_string(), "g-12b comes as MLX only, which runs on Apple Silicon and not on this machine");
    }

    #[test]
    fn without_estimates_trusts_lm_studio() {
        let builds = [build("o/r/a.gguf", "a", "", "", 2.0, Fit::Unknown, false), build("o/r/b.gguf", "b", "", "", 3.0, Fit::Unknown, true)];
        assert_eq!(best(&builds, None).unwrap().reference, "o/r/b.gguf");
        assert_eq!(best(&builds[..1], None).unwrap().reference, "o/r/a.gguf");
    }
}
