//! LM Studio's models folder, as files.
//!
//! LM Studio has no API for deleting a model and lists a half-downloaded MLX
//! folder as if it were whole, so checking and removing models is done here,
//! on disk. The layout is `<models>/<publisher>/<repository>/`, holding either
//! GGUF files (one model each, or several numbered parts) or the files of one
//! MLX model. A file being downloaded sits beside its destination as
//! `downloading_<name>.part`.
//!
//! Nothing in this module touches anything outside the models folder.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::ffi::OsStr;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::sync::LazyLock;
use std::time::{Duration, SystemTime};

use regex::Regex;
use serde_json::Value;

use llmpull_core::fmt::human_bytes;
use llmpull_core::{Error, Finding, Format, Health, Result, Runtime, Severity};

/// A partial file nobody has written to for this long is taken to be
/// abandoned. LM Studio writes to an active download many times a second and
/// gives up on a stalled connection well before this.
pub(crate) const STALE_AFTER: Duration = Duration::from_secs(5 * 60);

const PART_PREFIX: &str = "downloading_";
const PART_SUFFIX: &str = ".part";

static GGUF_SHARD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)^(?P<stem>.+)-(?P<index>\d{5})-of-(?P<total>\d{5})\.gguf$").expect("valid pattern"));
static WEIGHT_SHARD: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(?i)^(?P<stem>.+)-(?P<index>\d{5})-of-(?P<total>\d{5})\.safetensors$").expect("valid pattern"));

fn name_of(path: &Path) -> String {
    path.file_name().map(|name| name.to_string_lossy().into_owned()).unwrap_or_default()
}

fn has_extension(path: &Path, extension: &str) -> bool {
    path.extension().and_then(OsStr::to_str).is_some_and(|found| found.eq_ignore_ascii_case(extension))
}

fn is_part(path: &Path) -> bool {
    let name = name_of(path);
    name.starts_with(PART_PREFIX) && name.ends_with(PART_SUFFIX)
}

/// 'downloading_model.safetensors.part' -> 'model.safetensors'
fn part_target(name: &str) -> Option<&str> {
    name.strip_prefix(PART_PREFIX)?.strip_suffix(PART_SUFFIX)
}

fn is_projector(path: &Path) -> bool {
    name_of(path).to_ascii_lowercase().starts_with("mmproj") && has_extension(path, "gguf")
}

/// Finder's bookkeeping doesn't make a folder any less empty.
fn is_clutter(path: &Path) -> bool {
    name_of(path) == ".DS_Store"
}

fn is_symlink(path: &Path) -> bool {
    path.symlink_metadata().is_ok_and(|meta| meta.file_type().is_symlink())
}

/// Entries of a folder, sorted; empty when it can't be read.
fn entries(folder: &Path) -> Vec<PathBuf> {
    let mut found: Vec<PathBuf> = std::fs::read_dir(folder).map(|listing| listing.flatten().map(|entry| entry.path()).collect()).unwrap_or_default();
    found.sort();
    found
}

fn modified(path: &Path) -> Option<SystemTime> {
    path.symlink_metadata().and_then(|meta| meta.modified()).ok()
}

fn is_stale(path: &Path, now: SystemTime) -> bool {
    modified(path).is_none_or(|when| now.duration_since(when).is_ok_and(|age| age >= STALE_AFTER))
}

/// Bytes on disk under a path, not following links.
pub(crate) fn size_of(path: &Path) -> u64 {
    let Ok(meta) = path.symlink_metadata() else { return 0 };
    if meta.is_dir() { entries(path).iter().map(|entry| size_of(entry)).sum() } else { meta.len() }
}

/// When anything under a path was last changed.
pub(crate) fn newest_change(path: &Path) -> Option<SystemTime> {
    let own = modified(path);
    if path.is_dir() && !is_symlink(path) { entries(path).iter().filter_map(|entry| newest_change(entry)).chain(own).max() } else { own }
}

fn plural(count: usize, one: &str, many: &str) -> String {
    format!("{count} {}", if count == 1 { one } else { many })
}

fn list(names: &[String]) -> String {
    const SHOWN: usize = 3;
    if names.len() <= SHOWN { names.join(", ") } else { format!("{} and {} more", names[..SHOWN].join(", "), names.len() - SHOWN) }
}

// ---- health ----------------------------------------------------------------

/// What is wrong with an MLX model's folder; `None` when it is complete.
pub(crate) fn mlx_problem(folder: &Path) -> Option<String> {
    let files = entries(folder);
    let names: BTreeSet<String> = files.iter().map(|path| name_of(path)).collect();

    let partial: Vec<String> = names.iter().filter_map(|name| part_target(name)).map(String::from).collect();
    if !partial.is_empty() {
        return Some(format!("its download didn't finish ({} still partial)", list(&partial)));
    }
    if !names.contains("config.json") {
        return Some("config.json is missing".into());
    }

    // The index maps every tensor to the file holding it, so it names the complete set.
    let mut expected: BTreeSet<String> = BTreeSet::new();
    if let Some(index) = llmpull_core::store::load_json::<Value>(&folder.join("model.safetensors.index.json"))
        && let Some(map) = index.get("weight_map").and_then(Value::as_object)
    {
        expected.extend(map.values().filter_map(Value::as_str).map(String::from));
    }
    // Numbered files say how many there should be, index or not.
    for name in &names {
        if let Some(shard) = WEIGHT_SHARD.captures(name) {
            let total: u32 = shard["total"].parse().unwrap_or(0);
            let width = shard["total"].len();
            expected.extend((1..=total).map(|index| format!("{}-{index:0width$}-of-{}.safetensors", &shard["stem"], &shard["total"])));
        }
    }
    let weights: Vec<&String> = names.iter().filter(|name| name.ends_with(".safetensors") || name.ends_with(".npz")).collect();
    if expected.is_empty() && weights.is_empty() {
        return Some("it has no weight files".into());
    }
    let missing: Vec<String> = expected.iter().filter(|name| !names.contains(*name)).cloned().collect();
    if !missing.is_empty() {
        return Some(format!("it is missing {} of {} ({})", missing.len(), plural(expected.len(), "weight file", "weight files"), list(&missing)));
    }
    let empty: Vec<String> = weights.iter().filter(|name| size_of(&folder.join(name)) == 0).map(|name| (*name).clone()).collect();
    if !empty.is_empty() {
        return Some(format!("{} {} empty", list(&empty), if empty.len() == 1 { "is" } else { "are" }));
    }
    None
}

/// The numbered parts a split GGUF should have, given any one of them; just the file itself otherwise.
fn gguf_parts(file: &Path) -> Vec<PathBuf> {
    let name = name_of(file);
    let Some(shard) = GGUF_SHARD.captures(&name) else { return vec![file.to_path_buf()] };
    let total: u32 = shard["total"].parse().unwrap_or(0);
    let width = shard["total"].len();
    (1..=total).map(|index| file.with_file_name(format!("{}-{index:0width$}-of-{}.gguf", &shard["stem"], &shard["total"]))).collect()
}

/// The files of a GGUF model that are on disk: the file itself, or the parts of a split one.
pub(crate) fn parts_present(file: &Path) -> Vec<PathBuf> {
    gguf_parts(file).into_iter().filter(|part| part.exists()).collect()
}

fn starts_with_gguf_magic(file: &Path) -> bool {
    let mut magic = [0u8; 4];
    std::fs::File::open(file).and_then(|mut handle| handle.read_exact(&mut magic)).is_ok() && &magic == b"GGUF"
}

/// What is wrong with a GGUF model, given its file (the first part of a split one); `None` when it is whole.
pub(crate) fn gguf_problem(file: &Path) -> Option<String> {
    let parts = gguf_parts(file);
    let missing: Vec<String> = parts.iter().filter(|part| !part.exists()).map(|part| name_of(part)).collect();
    if !missing.is_empty() {
        return Some(if parts.len() == 1 { "its file is missing".into() } else { format!("it is missing {} of {} parts ({})", missing.len(), parts.len(), list(&missing)) });
    }
    let unfinished: Vec<String> = parts.iter().map(|part| part.with_file_name(format!("{PART_PREFIX}{}{PART_SUFFIX}", name_of(part)))).filter(|part| part.exists()).map(|part| name_of(&part)).collect();
    if !unfinished.is_empty() {
        return Some(format!("its download didn't finish ({} still partial)", list(&unfinished)));
    }
    let invalid: Vec<String> = parts.iter().filter(|part| !starts_with_gguf_magic(part)).map(|part| name_of(part)).collect();
    if !invalid.is_empty() {
        return Some(format!("{} {} not a GGUF file", list(&invalid), if invalid.len() == 1 { "is" } else { "are" }));
    }
    None
}

/// The health of a model LM Studio lists at `path`.
pub(crate) fn health(path: &Path, format: Format) -> Health {
    let problem = match format {
        Format::Gguf => gguf_problem(path),
        Format::Mlx if path.is_dir() => mlx_problem(path),
        _ if !path.exists() => Some("its files are missing".into()),
        // Something in a format llmpull knows nothing about (speech models, say): not judged.
        _ => return Health::Unknown,
    };
    match problem {
        Some(problem) => Health::Broken(problem),
        None => Health::Ok,
    }
}

// ---- staying inside the models folder --------------------------------------

/// The absolute path of `relative` inside `root`, refusing anything that
/// would land outside it, by `..` or through a linked folder. The last
/// component itself may be a link: it is removed as a link, never followed.
pub(crate) fn confine(root: &Path, relative: &Path) -> Result<PathBuf> {
    let outside = || Error::Other(format!("'{}' is not inside LM Studio's models folder; llmpull won't touch it", relative.display()));
    let parts: Vec<&OsStr> = relative
        .components()
        .map(|part| match part {
            Component::Normal(name) => Ok(name),
            _ => Err(outside()),
        })
        .collect::<Result<_>>()?;
    let Some((last, folders)) = parts.split_last() else { return Err(outside()) };
    let base = root.canonicalize().map_err(|_| Error::NotFound(format!("LM Studio's models folder {} doesn't exist", root.display())))?;
    let folder = folders.iter().fold(base.clone(), |path, part| path.join(part));
    // Resolve the folder, not the file, so a folder that leads elsewhere is caught.
    let resolved = folder.canonicalize().map_err(|_| Error::NotFound(format!("{} isn't in {}", relative.display(), root.display())))?;
    if !resolved.starts_with(&base) {
        return Err(outside());
    }
    Ok(resolved.join(last))
}

/// `path` relative to the models folder, when it is inside it.
pub(crate) fn relative_to(root: &Path, path: &Path) -> Option<PathBuf> {
    if let Ok(relative) = path.strip_prefix(root) {
        return Some(relative.to_path_buf());
    }
    // The same place spelled differently (/var vs /private/var, a linked volume).
    let (root, parent) = (root.canonicalize().ok()?, path.parent()?.canonicalize().ok()?);
    Some(parent.strip_prefix(&root).ok()?.join(path.file_name()?))
}

// ---- deleting ---------------------------------------------------------------

/// The files or folder that make up the model at `relative` (as LM Studio
/// names it: 'publisher/repo/file.gguf' or 'publisher/repo').
///
/// A plain GGUF is one file. A split GGUF is all of its parts. A vision
/// projector goes too once no other model in the folder needs it. An MLX
/// model is its whole folder.
pub(crate) fn model_files(root: &Path, relative: &Path) -> Result<Vec<PathBuf>> {
    if relative.components().count() < 2 {
        return Err(Error::Other(format!("'{}' isn't a model inside the models folder", relative.display())));
    }
    let target = confine(root, relative)?;
    if target.symlink_metadata().is_err() {
        return Err(Error::NotFound(format!("{} isn't in {}", relative.display(), root.display())));
    }
    if target.is_dir() {
        // A folder, or a link to one: `remove` takes a link away without following it.
        return Ok(vec![target]);
    }

    let mut files: Vec<PathBuf> = gguf_parts(&target).into_iter().filter(|part| part.symlink_metadata().is_ok()).collect();
    if !files.contains(&target) {
        files.push(target.clone());
    }
    let folder = target.parent().unwrap_or(root);
    let siblings: Vec<PathBuf> = entries(folder).into_iter().filter(|path| !files.contains(path)).collect();
    let other_models = siblings.iter().any(|path| has_extension(path, "gguf") && !is_projector(path));
    if !other_models {
        files.extend(siblings.into_iter().filter(|path| is_projector(path)));
    }
    Ok(files)
}

fn remove(path: &Path) -> Result<()> {
    let outcome = if path.is_dir() && !is_symlink(path) { std::fs::remove_dir_all(path) } else { std::fs::remove_file(path) };
    match outcome {
        Err(error) if error.kind() != std::io::ErrorKind::NotFound => Err(Error::Other(format!("couldn't remove {}: {error}", path.display()))),
        _ => Ok(()),
    }
}

/// Remove `folder` and then its parents while they are empty, stopping at the models folder.
fn tidy_upwards(root: &Path, folder: &Path) {
    let Ok(base) = root.canonicalize() else { return };
    // The folder itself may already be gone: start at its nearest ancestor that exists.
    let mut probe = folder;
    let mut folder = loop {
        match (probe.canonicalize(), probe.parent()) {
            (Ok(existing), _) => break existing,
            (Err(_), Some(parent)) => probe = parent,
            (Err(_), None) => return,
        }
    };
    while folder != base && folder.starts_with(&base) {
        let contents = entries(&folder);
        if !contents.iter().all(|path| is_clutter(path)) {
            break;
        }
        for clutter in &contents {
            let _ = std::fs::remove_file(clutter);
        }
        if std::fs::remove_dir(&folder).is_err() {
            break;
        }
        let Some(parent) = folder.parent() else { break };
        folder = parent.to_path_buf();
    }
}

/// Delete the model at `relative` for good, and the repository and publisher
/// folders if that emptied them. Returns the bytes freed.
pub(crate) fn delete_model(root: &Path, relative: &Path) -> Result<u64> {
    let files = model_files(root, relative)?;
    let mut freed = 0;
    for path in &files {
        let size = size_of(path);
        remove(path)?;
        freed += size;
    }
    if let Some(folder) = files.first().and_then(|path| path.parent()) {
        tidy_upwards(root, folder);
    }
    Ok(freed)
}

// ---- cleaning up after a cancelled download ----------------------------------

/// What a repository's folder held before a download began, so that a
/// cancelled download can be undone without touching anything older.
#[derive(Debug)]
pub(crate) struct Before {
    folder: PathBuf,
    names: HashSet<String>,
}

impl Before {
    /// Note the contents of the folder a download of `reference` will write to.
    pub fn snapshot(root: &Path, reference: &str) -> Before {
        let folder = download_folder(root, reference);
        let names = entries(&folder).iter().map(|path| name_of(path)).collect();
        Before { folder, names }
    }
}

/// 'owner/repo/file.gguf' and 'owner/repo' are both downloaded into `<models>/owner/repo`.
fn download_folder(root: &Path, reference: &str) -> PathBuf {
    reference.split('/').filter(|part| !part.is_empty()).take(2).fold(root.to_path_buf(), |path, part| path.join(part))
}

/// Remove what a cancelled download of `reference` left behind.
///
/// LM Studio deletes the file it was in the middle of, but keeps every file
/// it had already finished. For an MLX model that leaves a folder with a
/// config and some of the weights, which LM Studio then lists as installed.
/// Only files that appeared since `before` are removed, and for a GGUF only
/// those belonging to this model, so other quantizations sharing the folder
/// (or downloading into it right now) are left alone.
pub(crate) fn remove_leftovers(root: &Path, reference: &str, before: &Before) -> Result<()> {
    let segments: Vec<&str> = reference.split('/').filter(|part| !part.is_empty()).collect();
    // `confine` vouches for the folder by resolving the parent of a name inside it.
    let inside = before.folder.strip_prefix(root).ok().and_then(|relative| confine(root, &relative.join("any")).ok());
    let Some(folder) = inside.as_deref().and_then(Path::parent).filter(|_| segments.len() >= 2) else {
        // Nothing was created (the folder isn't there), or it isn't ours to clean.
        tidy_upwards(root, &before.folder);
        return Ok(());
    };
    let created: Vec<PathBuf> = entries(folder).into_iter().filter(|path| !before.names.contains(&name_of(path))).collect();
    let file = segments.get(2..).filter(|rest| !rest.is_empty()).map(|rest| rest.join("/"));
    match file {
        // An MLX model owns its folder: everything new in it came from this download.
        None => {
            for path in &created {
                remove(path)?;
            }
        }
        Some(file) => {
            let own: HashSet<String> = gguf_parts(Path::new(&file)).iter().map(|part| name_of(part).to_lowercase()).collect();
            let belongs = |path: &Path| {
                let name = name_of(path).to_lowercase();
                own.contains(&name) || part_target(&name).is_some_and(|target| own.contains(target))
            };
            for path in created.iter().filter(|path| belongs(path)) {
                remove(path)?;
            }
            // A projector fetched alongside goes only when no model is left to use it.
            let remaining = entries(folder);
            let model_left = remaining.iter().any(|path| !is_projector(path) && (has_extension(path, "gguf") || part_target(&name_of(path)).is_some_and(|target| !target.to_lowercase().starts_with("mmproj"))));
            if !model_left {
                for path in created.iter().filter(|path| is_projector(path) || part_target(&name_of(path)).is_some_and(|target| target.to_lowercase().starts_with("mmproj"))) {
                    remove(path)?;
                }
            }
        }
    }
    tidy_upwards(root, folder);
    Ok(())
}

// ---- the health check --------------------------------------------------------

/// The kinds of problem the health check reports, as the prefix of a finding's id.
const INCOMPLETE_MLX: &str = "incomplete-mlx";
const INCOMPLETE_GGUF: &str = "incomplete-gguf";
const STALE_PART: &str = "stale-download";
const EMPTY_FOLDER: &str = "empty-folder";

/// A finding about `subject`, whose id stays the same from one check to the next.
/// Its `paths` are what the fix deletes; `bytes` is what that frees.
fn finding(root: &Path, kind: &str, subject: &Path, severity: Severity, paths: Vec<PathBuf>) -> Finding {
    let relative = subject.strip_prefix(root).unwrap_or(subject);
    Finding {
        runtime: Runtime::LmStudio,
        id: format!("{kind}:{}", relative.display()),
        severity,
        title: String::new(),
        detail: String::new(),
        bytes: paths.iter().map(|path| size_of(path)).sum(),
        paths,
        fix: String::new(),
    }
}

/// Look through the models folder for models missing files, partial
/// downloads nobody is continuing, and empty folders.
pub(crate) fn scan(root: &Path, now: SystemTime) -> Vec<Finding> {
    let mut findings = Vec::new();
    for publisher in entries(root).into_iter().filter(|path| path.is_dir() && !is_symlink(path)) {
        let repositories: Vec<PathBuf> = entries(&publisher).into_iter().filter(|path| !is_clutter(path)).collect();
        if repositories.is_empty() {
            findings.push(empty_folder(root, &publisher));
            continue;
        }
        for repository in repositories.into_iter().filter(|path| path.is_dir() && !is_symlink(path)) {
            scan_repository(root, &repository, now, &mut findings);
        }
    }
    findings
}

fn empty_folder(root: &Path, folder: &Path) -> Finding {
    let relative = folder.strip_prefix(root).unwrap_or(folder).display().to_string();
    Finding {
        title: format!("{relative} is an empty folder"),
        detail: "Left behind by a removed or cancelled download.".into(),
        fix: "Delete the folder".into(),
        ..finding(root, EMPTY_FOLDER, folder, Severity::Info, vec![folder.to_path_buf()])
    }
}

/// Whether a folder is (what is left of) an MLX model, as opposed to a model
/// in some format llmpull doesn't know, which it must not call broken.
fn looks_like_mlx(contents: &[PathBuf]) -> bool {
    let name_is = |path: &PathBuf, wanted: &str| name_of(path) == wanted;
    let safetensors = |name: &str| name.to_ascii_lowercase().ends_with(".safetensors");
    if contents.iter().any(|path| name_is(path, "model.safetensors.index.json") || safetensors(&name_of(path)) || part_target(&name_of(path)).is_some_and(safetensors)) {
        return true;
    }
    // A download cancelled in its first moments leaves only small text files:
    // a config and perhaps a tokenizer, with no weights of any kind.
    const TEXT: [&str; 7] = ["json", "txt", "md", "jinja", "model", "yaml", "yml"];
    contents.iter().any(|path| name_is(path, "config.json")) && contents.iter().all(|path| path.is_file() && TEXT.iter().any(|extension| has_extension(path, extension)))
}

fn scan_repository(root: &Path, repository: &Path, now: SystemTime, findings: &mut Vec<Finding>) {
    let relative = repository.strip_prefix(root).unwrap_or(repository).display().to_string();
    let contents: Vec<PathBuf> = entries(repository).into_iter().filter(|path| !is_clutter(path)).collect();
    if contents.is_empty() {
        findings.push(empty_folder(root, repository));
        return;
    }
    let parts: Vec<&PathBuf> = contents.iter().filter(|path| is_part(path)).collect();
    if parts.iter().any(|part| !is_stale(part, now)) {
        // Something is being downloaded into this folder right now; judge it when it is done.
        return;
    }
    let ggufs: Vec<&PathBuf> = contents.iter().filter(|path| has_extension(path, "gguf") && !is_projector(path)).collect();
    let gguf_parts_pending = parts.iter().any(|part| part_target(&name_of(part)).is_some_and(|target| target.to_lowercase().ends_with(".gguf")));
    if ggufs.is_empty() && !gguf_parts_pending {
        if !looks_like_mlx(&contents) {
            return;
        }
        // One model per folder: if it is incomplete, partial files and all, the folder goes as a whole.
        if let Some(problem) = mlx_problem(repository) {
            let detail = if parts.is_empty() {
                "LM Studio can list a folder like this as an installed model, but it cannot be loaded. Download it again to get a complete copy.".to_string()
            } else {
                "The download stopped part-way and nothing has been written for a while. LM Studio may still offer to resume it in its Downloads panel; deleting the folder gives that up.".to_string()
            };
            findings.push(Finding {
                title: format!("{relative} is incomplete: {problem}"),
                detail,
                fix: "Delete the folder".into(),
                ..finding(root, INCOMPLETE_MLX, repository, Severity::Error, vec![repository.to_path_buf()])
            });
        }
        return;
    }

    for part in parts {
        let name = name_of(part);
        let title = format!("{relative} has an abandoned partial download: {} ({})", part_target(&name).unwrap_or(&name), human_bytes(size_of(part)));
        let detail = "Nothing has been written to it for a while. LM Studio may still offer to resume it in its Downloads panel; deleting the file gives that up.".to_string();
        findings.push(Finding { title, detail, fix: "Delete the partial file".into(), ..finding(root, STALE_PART, part, Severity::Warning, vec![part.clone()]) });
    }
    // Split GGUFs, one finding per set, keyed by the set's first part.
    let mut sets: BTreeMap<PathBuf, Vec<PathBuf>> = BTreeMap::new();
    for gguf in ggufs {
        let expected = gguf_parts(gguf);
        if expected.len() > 1 {
            sets.entry(expected[0].clone()).or_default().push(gguf.clone());
        }
    }
    for (first, present) in sets {
        let expected = gguf_parts(&first);
        if present.len() >= expected.len() {
            continue;
        }
        let missing: Vec<String> = expected.iter().filter(|part| !present.contains(part)).map(|part| name_of(part)).collect();
        let title = format!("{} is missing {} of {} parts ({})", first.strip_prefix(root).unwrap_or(&first).display(), missing.len(), expected.len(), list(&missing));
        let detail = "A model split across several files needs all of them to load. Download it again to get a complete copy.".to_string();
        let fix = format!("Delete the {} present", plural(present.len(), "part", "parts"));
        findings.push(Finding { title, detail, fix, ..finding(root, INCOMPLETE_GGUF, &first, Severity::Error, present) });
    }
}

/// Do what a finding's `fix` says: delete its files, and any folder that
/// empties. The finding is looked up afresh by id, so this only ever deletes
/// what the health check would report right now, whatever paths the caller's
/// copy carries.
pub(crate) fn fix(root: &Path, wanted: &Finding, now: SystemTime) -> Result<()> {
    let current = scan(root, now).into_iter().find(|finding| finding.id == wanted.id).ok_or_else(|| Error::NotFound(format!("'{}' is no longer a problem; nothing was deleted", wanted.title)))?;
    for path in &current.paths {
        let relative = relative_to(root, path).ok_or_else(|| Error::Other(format!("{} is not inside LM Studio's models folder; llmpull won't touch it", path.display())))?;
        remove(&confine(root, &relative)?)?;
    }
    if let Some(folder) = current.paths.first().and_then(|path| path.parent()) {
        // An emptied repository folder goes too, then its publisher's.
        tidy_upwards(root, folder);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A models folder with the files named, each holding `GGUF…` or a few bytes as fits its name.
    fn models(files: &[&str]) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        for file in files {
            write(dir.path(), file);
        }
        dir
    }

    fn write(root: &Path, file: &str) {
        let path = root.join(file);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let contents: &[u8] = if file.ends_with(".gguf") { b"GGUF\x03\x00\x00\x00rest" } else { b"{}" };
        std::fs::write(path, contents).unwrap();
    }

    fn age(path: &Path, seconds: u64) {
        let when = SystemTime::now() - Duration::from_secs(seconds);
        std::fs::File::options().write(true).open(path).unwrap().set_modified(when).unwrap();
    }

    fn listing(root: &Path) -> Vec<String> {
        fn walk(root: &Path, folder: &Path, found: &mut Vec<String>) {
            for path in entries(folder) {
                if path.is_dir() {
                    found.push(format!("{}/", path.strip_prefix(root).unwrap().display()));
                    walk(root, &path, found);
                } else {
                    found.push(path.strip_prefix(root).unwrap().display().to_string());
                }
            }
        }
        let mut found = Vec::new();
        walk(root, root, &mut found);
        found
    }

    const INDEX_OF_TWO: &str = r#"{"metadata": {"total_size": 10}, "weight_map": {"a.weight": "model-00001-of-00002.safetensors", "b.weight": "model-00002-of-00002.safetensors"}}"#;

    fn mlx_folder(root: &Path, repo: &str, weights: &[&str]) -> PathBuf {
        let folder = root.join(repo);
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(folder.join("config.json"), r#"{"quantization": {"bits": 4}}"#).unwrap();
        std::fs::write(folder.join("tokenizer.json"), "{}").unwrap();
        for weight in weights {
            std::fs::write(folder.join(weight), b"weights").unwrap();
        }
        folder
    }

    #[test]
    fn a_complete_mlx_folder_is_healthy() {
        let dir = tempfile::tempdir().unwrap();
        let single = mlx_folder(dir.path(), "mlx-community/Tiny-4bit", &["model.safetensors"]);
        std::fs::write(single.join("model.safetensors.index.json"), r#"{"weight_map": {"a": "model.safetensors"}}"#).unwrap();
        assert_eq!(mlx_problem(&single), None);
        assert_eq!(health(&single, Format::Mlx), Health::Ok);

        let sharded = mlx_folder(dir.path(), "mlx-community/Big-8bit", &["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]);
        std::fs::write(sharded.join("model.safetensors.index.json"), INDEX_OF_TWO).unwrap();
        assert_eq!(mlx_problem(&sharded), None);
    }

    #[test]
    fn the_cancelled_mlx_download_lm_studio_lists_as_installed_is_broken() {
        // What a cancelled download left on 2026-12-09: the index, the config and the first of two shards.
        let dir = tempfile::tempdir().unwrap();
        let folder = mlx_folder(dir.path(), "lmstudio-community/Qwen3.5-9B-MLX-8bit", &["model-00001-of-00002.safetensors"]);
        std::fs::write(folder.join("model.safetensors.index.json"), INDEX_OF_TWO).unwrap();
        let problem = mlx_problem(&folder).expect("broken");
        assert_eq!(problem, "it is missing 1 of 2 weight files (model-00002-of-00002.safetensors)");
        assert!(health(&folder, Format::Mlx).is_broken());

        // The same without an index: the numbering alone gives it away.
        std::fs::remove_file(folder.join("model.safetensors.index.json")).unwrap();
        assert_eq!(mlx_problem(&folder).as_deref(), Some("it is missing 1 of 2 weight files (model-00002-of-00002.safetensors)"));
    }

    #[test]
    fn other_ways_an_mlx_folder_is_broken() {
        let dir = tempfile::tempdir().unwrap();
        let no_weights = mlx_folder(dir.path(), "a/no-weights", &[]);
        assert_eq!(mlx_problem(&no_weights).as_deref(), Some("it has no weight files"));

        let partial = mlx_folder(dir.path(), "a/partial", &["downloading_model.safetensors.part"]);
        assert_eq!(mlx_problem(&partial).as_deref(), Some("its download didn't finish (model.safetensors still partial)"));

        let no_config = mlx_folder(dir.path(), "a/no-config", &["model.safetensors"]);
        std::fs::remove_file(no_config.join("config.json")).unwrap();
        assert_eq!(mlx_problem(&no_config).as_deref(), Some("config.json is missing"));

        let empty = mlx_folder(dir.path(), "a/empty-weights", &[]);
        std::fs::write(empty.join("model.safetensors"), b"").unwrap();
        assert_eq!(mlx_problem(&empty).as_deref(), Some("model.safetensors is empty"));

        assert_eq!(health(&dir.path().join("a/gone"), Format::Mlx), Health::Broken("its files are missing".into()));
    }

    #[test]
    fn gguf_health() {
        let dir = models(&["o/r/m-Q4_K_M.gguf", "o/r/big-Q8_0-00001-of-00003.gguf", "o/r/big-Q8_0-00003-of-00003.gguf", "o/r/whole-00001-of-00002.gguf", "o/r/whole-00002-of-00002.gguf"]);
        let folder = dir.path().join("o/r");
        assert_eq!(gguf_problem(&folder.join("m-Q4_K_M.gguf")), None);
        assert_eq!(gguf_problem(&folder.join("whole-00001-of-00002.gguf")), None);
        assert_eq!(gguf_problem(&folder.join("big-Q8_0-00001-of-00003.gguf")).as_deref(), Some("it is missing 1 of 3 parts (big-Q8_0-00002-of-00003.gguf)"));
        assert_eq!(gguf_problem(&folder.join("absent.gguf")).as_deref(), Some("its file is missing"));

        std::fs::write(folder.join("fake.gguf"), b"<html>not a model</html>").unwrap();
        assert_eq!(gguf_problem(&folder.join("fake.gguf")).as_deref(), Some("fake.gguf is not a GGUF file"));
        assert_eq!(health(&folder.join("m-Q4_K_M.gguf"), Format::Gguf), Health::Ok);
    }

    #[test]
    fn delete_one_file_and_tidy_empty_folders() {
        let dir = models(&["org/Repo-GGUF/m-Q4_K_M.gguf", "org/Other-GGUF/x.gguf", "keep/Repo/y.gguf"]);
        let freed = delete_model(dir.path(), Path::new("org/Repo-GGUF/m-Q4_K_M.gguf")).unwrap();
        assert_eq!(freed, 12);
        assert_eq!(listing(dir.path()), vec!["keep/", "keep/Repo/", "keep/Repo/y.gguf", "org/", "org/Other-GGUF/", "org/Other-GGUF/x.gguf"]);
        // The last model of a publisher takes the publisher's folder with it, Finder's file and all.
        std::fs::write(dir.path().join("org/.DS_Store"), b"x").unwrap();
        delete_model(dir.path(), Path::new("org/Other-GGUF/x.gguf")).unwrap();
        assert_eq!(listing(dir.path()), vec!["keep/", "keep/Repo/", "keep/Repo/y.gguf"]);
    }

    #[test]
    fn delete_takes_the_projector_only_when_nothing_else_needs_it() {
        let dir = models(&["o/vision/m-Q4_K_M.gguf", "o/vision/m-Q8_0.gguf", "o/vision/mmproj-model-f16.gguf"]);
        delete_model(dir.path(), Path::new("o/vision/m-Q4_K_M.gguf")).unwrap();
        assert_eq!(listing(dir.path()), vec!["o/", "o/vision/", "o/vision/m-Q8_0.gguf", "o/vision/mmproj-model-f16.gguf"]);
        delete_model(dir.path(), Path::new("o/vision/m-Q8_0.gguf")).unwrap();
        assert!(listing(dir.path()).is_empty());
    }

    #[test]
    fn delete_split_and_folder_models() {
        let dir = models(&["o/r/big-00001-of-00002.gguf", "o/r/big-00002-of-00002.gguf", "o/r/small.gguf", "mlx-community/Tiny-4bit/config.json", "mlx-community/Tiny-4bit/model.safetensors"]);
        delete_model(dir.path(), Path::new("o/r/big-00001-of-00002.gguf")).unwrap();
        assert_eq!(listing(dir.path()), vec!["mlx-community/", "mlx-community/Tiny-4bit/", "mlx-community/Tiny-4bit/config.json", "mlx-community/Tiny-4bit/model.safetensors", "o/", "o/r/", "o/r/small.gguf"]);
        delete_model(dir.path(), Path::new("mlx-community/Tiny-4bit")).unwrap();
        assert_eq!(listing(dir.path()), vec!["o/", "o/r/", "o/r/small.gguf"]);
    }

    #[test]
    fn delete_refuses_anything_outside_the_models_folder() {
        let outer = tempfile::tempdir().unwrap();
        let root = outer.path().join("models");
        write(&root, "o/r/m.gguf");
        write(outer.path(), "elsewhere/secret/m.gguf");
        write(outer.path(), "precious.gguf");

        for escape in ["../precious.gguf", "o/../../precious.gguf", "/etc/hosts", "o", "", "o/r/../../../elsewhere/secret/m.gguf"] {
            assert!(delete_model(&root, Path::new(escape)).is_err(), "{escape} must be refused");
        }
        // A folder inside the models folder that leads out of it is off limits too.
        std::os::unix::fs::symlink(outer.path().join("elsewhere"), root.join("linked")).unwrap();
        let refused = delete_model(&root, Path::new("linked/secret/m.gguf")).unwrap_err();
        assert!(refused.to_string().contains("not inside"), "{refused}");
        assert!(outer.path().join("elsewhere/secret/m.gguf").exists() && outer.path().join("precious.gguf").exists());

        // A model that is itself a link is removed as a link; what it points at stays.
        std::os::unix::fs::symlink(outer.path().join("elsewhere/secret"), root.join("o/linked-model")).unwrap();
        delete_model(&root, Path::new("o/linked-model")).unwrap();
        assert!(!root.join("o/linked-model").exists() && outer.path().join("elsewhere/secret/m.gguf").exists());

        assert!(matches!(delete_model(&root, Path::new("o/r/absent.gguf")), Err(Error::NotFound(_))));
    }

    #[test]
    fn a_cancelled_mlx_download_is_undone_completely() {
        let dir = models(&["other/Model-4bit/config.json"]);
        let reference = "mlx-community/Big-8bit";
        let before = Before::snapshot(dir.path(), reference);
        // What LM Studio leaves after a cancel: everything it had finished.
        for file in ["config.json", "tokenizer.json", "model.safetensors.index.json", "model-00001-of-00002.safetensors"] {
            write(dir.path(), &format!("{reference}/{file}"));
        }
        remove_leftovers(dir.path(), reference, &before).unwrap();
        assert_eq!(listing(dir.path()), vec!["other/", "other/Model-4bit/", "other/Model-4bit/config.json"]);
    }

    #[test]
    fn cleaning_up_keeps_what_was_there_before() {
        // The folder already held an older, broken copy: only what this download added goes.
        let dir = models(&["mlx-community/Big-8bit/config.json", "mlx-community/Big-8bit/notes.txt"]);
        let before = Before::snapshot(dir.path(), "mlx-community/Big-8bit");
        write(dir.path(), "mlx-community/Big-8bit/model-00001-of-00002.safetensors");
        write(dir.path(), "mlx-community/Big-8bit/tokenizer.json");
        remove_leftovers(dir.path(), "mlx-community/Big-8bit", &before).unwrap();
        assert_eq!(listing(dir.path()), vec!["mlx-community/", "mlx-community/Big-8bit/", "mlx-community/Big-8bit/config.json", "mlx-community/Big-8bit/notes.txt"]);
    }

    #[test]
    fn a_cancelled_gguf_download_leaves_its_neighbours_alone() {
        let dir = models(&["o/Repo-GGUF/m-Q8_0.gguf"]);
        let reference = "o/Repo-GGUF/m-Q4_K_M-00001-of-00002.gguf";
        let before = Before::snapshot(dir.path(), reference);
        // This download finished its first part; another quantization began downloading meanwhile.
        write(dir.path(), "o/Repo-GGUF/m-Q4_K_M-00001-of-00002.gguf");
        write(dir.path(), "o/Repo-GGUF/downloading_m-Q4_K_M-00002-of-00002.gguf.part");
        write(dir.path(), "o/Repo-GGUF/downloading_m-Q5_K_M.gguf.part");
        write(dir.path(), "o/Repo-GGUF/mmproj-m-f16.gguf");
        remove_leftovers(dir.path(), reference, &before).unwrap();
        // The projector stays: the other models in the folder use it.
        assert_eq!(listing(dir.path()), vec!["o/", "o/Repo-GGUF/", "o/Repo-GGUF/downloading_m-Q5_K_M.gguf.part", "o/Repo-GGUF/m-Q8_0.gguf", "o/Repo-GGUF/mmproj-m-f16.gguf"]);

        // Alone in its folder, a cancelled vision model takes its projector and the folders with it.
        let dir = models(&[]);
        let before = Before::snapshot(dir.path(), "o/Vision-GGUF/v-Q4_K_M.gguf");
        write(dir.path(), "o/Vision-GGUF/mmproj-v-f16.gguf");
        remove_leftovers(dir.path(), "o/Vision-GGUF/v-Q4_K_M.gguf", &before).unwrap();
        assert!(listing(dir.path()).is_empty());

        // Nothing created, nothing removed; a reference that isn't a model path is ignored.
        let dir = models(&["o/r/m.gguf"]);
        let before = Before::snapshot(dir.path(), "o/r/m.gguf");
        remove_leftovers(dir.path(), "o/r/m.gguf", &before).unwrap();
        remove_leftovers(dir.path(), "../outside", &Before::snapshot(dir.path(), "../outside")).unwrap();
        assert_eq!(listing(dir.path()), vec!["o/", "o/r/", "o/r/m.gguf"]);
    }

    #[test]
    fn the_health_check_finds_what_is_wrong() {
        let dir = models(&[
            "good/Repo-GGUF/m-Q4_K_M.gguf",
            "good/Repo-GGUF/mmproj-m-f16.gguf",
            "split/Repo-GGUF/big-00001-of-00003.gguf",
            "split/Repo-GGUF/small.gguf",
            "stale/Repo-GGUF/downloading_m-Q8_0.gguf.part",
            "stale/Repo-GGUF/m-Q4_0.gguf",
            "busy/Repo-GGUF/downloading_m-Q8_0.gguf.part",
        ]);
        let root = dir.path();
        std::fs::create_dir_all(root.join("hollow")).unwrap();
        std::fs::create_dir_all(root.join("half/Empty-Repo")).unwrap();
        write(root, "half/Other/x.gguf");
        let broken = mlx_folder(root, "mlx-community/Big-8bit", &["model-00001-of-00002.safetensors"]);
        std::fs::write(broken.join("model.safetensors.index.json"), INDEX_OF_TWO).unwrap();
        mlx_folder(root, "mlx-community/Fine-4bit", &["model.safetensors"]);
        // An MLX download in progress, and one abandoned an hour ago.
        mlx_folder(root, "mlx-community/Downloading-4bit", &["downloading_model.safetensors.part"]);
        let abandoned = mlx_folder(root, "mlx-community/Abandoned-4bit", &["downloading_model.safetensors.part"]);
        age(&abandoned.join("downloading_model.safetensors.part"), 3600);
        age(&root.join("stale/Repo-GGUF/downloading_m-Q8_0.gguf.part"), 3600);

        let findings = scan(root, SystemTime::now());
        let mut ids: Vec<&str> = findings.iter().map(|finding| finding.id.as_str()).collect();
        ids.sort();
        assert_eq!(
            ids,
            vec![
                "empty-folder:half/Empty-Repo",
                "empty-folder:hollow",
                "incomplete-gguf:split/Repo-GGUF/big-00001-of-00003.gguf",
                "incomplete-mlx:mlx-community/Abandoned-4bit",
                "incomplete-mlx:mlx-community/Big-8bit",
                "stale-download:stale/Repo-GGUF/downloading_m-Q8_0.gguf.part",
            ]
        );
        let by_id = |id: &str| findings.iter().find(|finding| finding.id == id).unwrap();
        let mlx = by_id("incomplete-mlx:mlx-community/Big-8bit");
        assert_eq!(mlx.title, "mlx-community/Big-8bit is incomplete: it is missing 1 of 2 weight files (model-00002-of-00002.safetensors)");
        assert_eq!((mlx.severity, mlx.fix.as_str(), mlx.paths.clone()), (Severity::Error, "Delete the folder", vec![broken.clone()]));
        assert!(mlx.bytes > 0 && mlx.fixable());
        let split = by_id("incomplete-gguf:split/Repo-GGUF/big-00001-of-00003.gguf");
        assert_eq!(split.title, "split/Repo-GGUF/big-00001-of-00003.gguf is missing 2 of 3 parts (big-00002-of-00003.gguf, big-00003-of-00003.gguf)");
        assert_eq!(split.fix, "Delete the 1 part present");
        let stale = by_id("stale-download:stale/Repo-GGUF/downloading_m-Q8_0.gguf.part");
        assert_eq!(stale.severity, Severity::Warning);
        assert!(stale.title.contains("m-Q8_0.gguf"));
        assert_eq!(by_id("empty-folder:hollow").severity, Severity::Info);
    }

    #[test]
    fn fixing_deletes_only_what_is_still_wrong() {
        let dir = models(&["split/Repo-GGUF/big-00001-of-00002.gguf", "split/Repo-GGUF/small.gguf", "stale/Repo-GGUF/downloading_m.gguf.part"]);
        let root = dir.path();
        let broken = mlx_folder(root, "mlx-community/Big-8bit", &["model-00001-of-00002.safetensors"]);
        std::fs::create_dir_all(root.join("hollow/Inner")).unwrap();
        age(&root.join("stale/Repo-GGUF/downloading_m.gguf.part"), 3600);
        let now = SystemTime::now();
        let findings = scan(root, now);
        assert_eq!(findings.len(), 4);

        // The problem went away between the check and the fix (the download was resumed and finished).
        let mlx = findings.iter().find(|finding| finding.id.starts_with("incomplete-mlx")).unwrap();
        std::fs::write(broken.join("model-00002-of-00002.safetensors"), b"weights").unwrap();
        assert!(matches!(fix(root, mlx, now), Err(Error::NotFound(_))));
        assert!(broken.join("model-00001-of-00002.safetensors").exists());
        std::fs::remove_file(broken.join("model-00002-of-00002.safetensors")).unwrap();

        // A finding whose paths were tampered with still only deletes what the check itself reports.
        let mut forged = mlx.clone();
        forged.paths = vec![root.join("split/Repo-GGUF/small.gguf")];
        fix(root, &forged, now).unwrap();
        assert!(!broken.exists() && root.join("split/Repo-GGUF/small.gguf").exists());

        for finding in findings.iter().filter(|finding| !finding.id.starts_with("incomplete-mlx")) {
            fix(root, finding, now).unwrap();
        }
        assert_eq!(listing(root), vec!["split/", "split/Repo-GGUF/", "split/Repo-GGUF/small.gguf"]);
        assert!(scan(root, now).is_empty());
    }
}
