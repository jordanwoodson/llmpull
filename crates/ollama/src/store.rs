//! Ollama's models folder, read directly.
//!
//! ```text
//! <models>/blobs/sha256-<hex>                              every file, named by its digest
//! <models>/manifests-v2/ollama.com/<ns>/<model>/<tag>      a symlink to the tag's manifest blob
//! <models>/manifests/registry.ollama.ai/<ns>/<model>/<tag> the older tree: a manifest file
//! ```
//!
//! Ollama 0.40 writes both trees for every pull. When the tag is a manifest
//! list, the link points at the list, each child that was pulled has its own
//! manifest among the blobs, and the file in the older tree is a flattened
//! copy of the child Ollama runs.
//!
//! While a pull runs its files are in `blobs/` with nothing referring to them
//! yet: finished ones under their final names, a GGUF in progress as
//! `sha256-<hex>-partial` (with `-partial-<n>` notes beside it), a tensor in
//! progress as `sha256-<hex>.tmp`. The manifest is written last. Ollama
//! itself, when it starts, removes unreferenced blobs older than an hour; the
//! same hour is the grace period here, so a download in progress is never
//! taken for rubbish.
//!
//! Everything in this module blocks on the file system; callers in async
//! code run it on a blocking thread.

use std::collections::{HashMap, HashSet};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use llmpull_core::{Error, Finding, Health, Result, Runtime, Severity, fmt};

use crate::manifest::{Child, Config, Image, Manifest, by_preference, digest_hex, digest_of};
use crate::names::{ModelName, Reference};

/// How long unreferenced files are left alone, as Ollama's own cleanup does.
pub const GRACE: Duration = Duration::from_secs(3600);
/// Manifest trees are `<host>/<namespace>/<model>/<tag>`; nothing legitimate is deeper than this.
const MAX_TREE_DEPTH: usize = 8;

const ID_PARTIALS: &str = "partial-downloads";
const ID_UNUSED: &str = "unused-blobs";
const ID_RECENT: &str = "recent-downloads";

#[derive(Clone, Debug)]
pub struct Store {
    root: PathBuf,
}

/// What a name in a manifest tree turned out to be.
#[derive(Clone, Debug)]
pub enum State {
    /// A link to a manifest blob that is not there.
    Dangling,
    /// A manifest that cannot be read or understood; the text says why.
    Unreadable(String),
    Image { digest: String, image: Image },
    /// A manifest list, with the manifest of each child that is on disk.
    List { digest: String, children: Vec<(Child, Option<Image>)> },
}

/// One name, with the files in the manifest trees that stand for it.
#[derive(Clone, Debug)]
pub struct Entry {
    pub name: ModelName,
    /// The link in the newer tree and the file in the older one, whichever exist.
    pub links: Vec<PathBuf>,
    pub state: State,
}

/// One runnable copy of a model: an image manifest and the name it is under.
#[derive(Clone, Debug)]
pub struct LocalBuild {
    /// Carries the runner when this is not the child Ollama would pick for the tag.
    pub reference: Reference,
    /// 64 hex characters, as the local API reports digests.
    pub digest: String,
    pub image: Image,
}

/// What a blob file's name says it is.
#[derive(Debug, PartialEq)]
enum BlobKind<'a> {
    Complete(&'a str),
    /// A download in progress, or what a stopped one left.
    Partial(&'a str),
}

fn classify(file_name: &str) -> Option<BlobKind<'_>> {
    let rest = file_name.strip_prefix("sha256-")?;
    let hex = rest.get(..64).filter(|hex| hex.bytes().all(|b| b.is_ascii_hexdigit()))?;
    match &rest[64..] {
        "" => Some(BlobKind::Complete(hex)),
        "-partial" | ".tmp" => Some(BlobKind::Partial(hex)),
        suffix => suffix
            .strip_prefix("-partial-")
            .filter(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
            .map(|_| BlobKind::Partial(hex)),
    }
}

/// A file in `blobs/` that no manifest accounts for.
struct Loose {
    path: PathBuf,
    /// Space it really takes: a GGUF in progress is a sparse file as long as the finished one.
    bytes: u64,
    modified: SystemTime,
    partial: bool,
}

/// Every non-directory under a manifest tree, with its path split into parts.
fn walk(tree: &Path) -> Vec<(Vec<String>, PathBuf)> {
    fn visit(dir: &Path, parts: &mut Vec<String>, found: &mut Vec<(Vec<String>, PathBuf)>) {
        if parts.len() >= MAX_TREE_DEPTH {
            return;
        }
        let Ok(entries) = std::fs::read_dir(dir) else { return };
        for entry in entries.flatten() {
            let Ok(file_name) = entry.file_name().into_string() else { continue };
            // Finder leaves .DS_Store wherever it has been.
            if file_name.starts_with('.') {
                continue;
            }
            // Not followed: a link here is a manifest, never a folder to descend into.
            let Ok(kind) = entry.file_type() else { continue };
            parts.push(file_name);
            if kind.is_dir() {
                visit(&entry.path(), parts, found);
            } else {
                found.push((parts.clone(), entry.path()));
            }
            parts.pop();
        }
    }
    let mut found = Vec::new();
    visit(tree, &mut Vec::new(), &mut found);
    found.sort();
    found
}

impl Store {
    pub fn new(root: impl Into<PathBuf>) -> Store {
        Store { root: root.into() }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn exists(&self) -> bool {
        self.root.is_dir()
    }

    fn blobs(&self) -> PathBuf {
        self.root.join("blobs")
    }

    /// Where the blob with this digest is kept. `None` for anything that is
    /// not a SHA-256 digest, so a manifest cannot name a path outside `blobs/`.
    fn blob(&self, digest: &str) -> Option<PathBuf> {
        digest_hex(digest).map(|hex| self.blobs().join(format!("sha256-{}", hex.to_ascii_lowercase())))
    }

    /// Read one name's manifest from a link or file in either tree.
    fn read(&self, leaf: &Path) -> State {
        let is_link = std::fs::symlink_metadata(leaf).map(|m| m.file_type().is_symlink()).unwrap_or(false);
        let linked_digest = if is_link {
            std::fs::read_link(leaf).ok().and_then(|target| target.file_name().and_then(|n| n.to_str()).and_then(digest_hex).map(str::to_string))
        } else {
            None
        };
        let bytes = match std::fs::read(leaf) {
            Ok(bytes) => bytes,
            Err(error) if is_link && error.kind() == std::io::ErrorKind::NotFound => return State::Dangling,
            Err(error) => return State::Unreadable(error.to_string()),
        };
        // A link is named for its digest; a plain file's digest is that of its bytes.
        let digest = linked_digest.unwrap_or_else(|| digest_of(&bytes).trim_start_matches("sha256:").to_string());
        match Manifest::parse(&bytes) {
            Err(error) => State::Unreadable(error.to_string()),
            Ok(Manifest::Image(image)) => State::Image { digest, image },
            Ok(Manifest::List(children)) => {
                let children = children
                    .into_iter()
                    .map(|child| {
                        let image = self.blob(&child.digest).and_then(|path| std::fs::read(path).ok()).and_then(|bytes| match Manifest::parse(&bytes) {
                            Ok(Manifest::Image(image)) => Some(image),
                            _ => None,
                        });
                        (child, image)
                    })
                    .collect();
                State::List { digest, children }
            }
        }
    }

    /// Every name in the manifest trees. A name in both trees is one entry,
    /// and the newer tree says what it is: Ollama does not fall back on the
    /// older tree's copy, even when the newer one's link leads nowhere.
    pub fn entries(&self) -> Vec<Entry> {
        let mut entries: Vec<Entry> = Vec::new();
        let mut by_key: HashMap<String, usize> = HashMap::new();
        for tree in ["manifests-v2", "manifests"] {
            for (parts, path) in walk(&self.root.join(tree)) {
                let Some(name) = ModelName::from_manifest_path(&parts) else { continue };
                match by_key.get(&name.key()) {
                    Some(&index) => entries[index].links.push(path),
                    None => {
                        by_key.insert(name.key(), entries.len());
                        entries.push(Entry { name, state: self.read(&path), links: vec![path] });
                    }
                }
            }
        }
        entries
    }

    /// Whether every blob the image names is there, at the size the manifest gives.
    pub fn health(&self, image: &Image) -> Health {
        let (mut total, mut missing, mut wrong) = (0usize, 0usize, 0usize);
        for layer in image.blobs() {
            total += 1;
            match self.blob(&layer.digest).map(std::fs::metadata) {
                Some(Ok(found)) if found.len() == layer.size => {}
                Some(Ok(_)) => wrong += 1,
                _ => missing += 1,
            }
        }
        let files = |count: usize| if count == 1 { "1 file".to_string() } else { format!("{count} files") };
        match (missing, wrong) {
            (0, 0) => Health::Ok,
            (missing, 0) => Health::Broken(format!("{} of {total} missing", files(missing))),
            (0, wrong) => Health::Broken(format!("{} of {total} not the size the manifest gives", files(wrong))),
            (missing, wrong) => Health::Broken(format!("{} of {total} missing and {} the wrong size", files(missing), files(wrong))),
        }
    }

    /// The config blob of an image, for what the manifest alone does not say.
    pub fn config(&self, image: &Image) -> Config {
        let bytes = image.config.as_ref().and_then(|layer| self.blob(&layer.digest)).and_then(|path| std::fs::read(path).ok());
        bytes.map(|bytes| Config::parse(&bytes)).unwrap_or_default()
    }

    /// When a name's manifest was last written: when it was pulled.
    pub fn modified(&self, entry: &Entry) -> Option<SystemTime> {
        entry.links.iter().filter_map(|link| std::fs::symlink_metadata(link).ok()?.modified().ok()).max()
    }

    /// Hex digests of every blob some manifest accounts for.
    fn referenced(&self, entries: &[Entry]) -> HashSet<String> {
        let mut referenced = HashSet::new();
        let mut add = |digest: &str| {
            if let Some(hex) = digest_hex(digest) {
                referenced.insert(hex.to_ascii_lowercase());
            }
        };
        for entry in entries {
            // The older tree's file can name blobs the newer one does not, so both count.
            for link in &entry.links {
                match self.read(link) {
                    State::Image { digest, image } => {
                        add(&digest);
                        image.blobs().for_each(|layer| add(&layer.digest));
                    }
                    State::List { digest, children } => {
                        add(&digest);
                        for (child, image) in children {
                            add(&child.digest);
                            image.iter().flat_map(Image::blobs).for_each(|layer| add(&layer.digest));
                        }
                    }
                    State::Dangling | State::Unreadable(_) => {}
                }
            }
        }
        referenced
    }

    /// Files in `blobs/` that no manifest refers to.
    fn loose(&self, referenced: &HashSet<String>) -> Vec<Loose> {
        let Ok(listing) = std::fs::read_dir(self.blobs()) else { return Vec::new() };
        let mut loose = Vec::new();
        for entry in listing.flatten() {
            let Ok(file_name) = entry.file_name().into_string() else { continue };
            let partial = match classify(&file_name) {
                Some(BlobKind::Complete(hex)) if referenced.contains(&hex.to_ascii_lowercase()) => continue,
                Some(BlobKind::Complete(_)) => false,
                Some(BlobKind::Partial(_)) => true,
                // Not something Ollama puts here; not ours to judge.
                None => continue,
            };
            let Ok(found) = std::fs::symlink_metadata(entry.path()) else { continue };
            if !found.is_file() {
                continue;
            }
            let bytes = if partial { (found.blocks() * 512).min(found.len()) } else { found.len() };
            loose.push(Loose { path: entry.path(), bytes, modified: found.modified().unwrap_or(SystemTime::UNIX_EPOCH), partial });
        }
        loose.sort_by(|a, b| a.path.cmp(&b.path));
        loose
    }

    /// Everything wrong or left over, as of `now`.
    pub fn diagnose(&self, now: SystemTime) -> Vec<Finding> {
        let entries = self.entries();
        let referenced = self.referenced(&entries);
        let loose = self.loose(&referenced);
        // Something unreferenced was written within the hour, so a pull may
        // well be running. While one might be, nothing is offered for
        // deletion: its finished files look exactly like abandoned ones, and
        // a name it is about to complete looks exactly like a broken one.
        let busy = loose.iter().any(|file| now.duration_since(file.modified).unwrap_or(Duration::ZERO) < GRACE);
        let offer = |fix: String| if busy { String::new() } else { fix };
        let wait = if busy { " A download is running or stopped within the hour; this can be fixed once an hour has passed with nothing written." } else { "" };
        let finding = |id: String, severity: Severity, title: String| Finding {
            runtime: Runtime::Ollama,
            id,
            severity,
            title,
            detail: String::new(),
            paths: Vec::new(),
            bytes: 0,
            fix: String::new(),
        };
        let mut findings = Vec::new();

        for entry in &entries {
            let name = entry.name.short();
            let (id, title, why) = match &entry.state {
                State::Dangling => (
                    format!("dangling:{name}"),
                    format!("{name} points at a manifest that isn't there"),
                    "A pull that failed can leave the name behind with nothing under it. Ollama does not list it.".to_string(),
                ),
                State::Unreadable(problem) => (
                    format!("unreadable:{name}"),
                    format!("{name} has a manifest that can't be read"),
                    format!("{problem}. Ollama skips its own cleanup while a manifest is unreadable."),
                ),
                State::List { children, .. } if children.iter().all(|(_, image)| image.is_none()) => (
                    format!("dangling:{name}"),
                    format!("{name} names no build that is on disk"),
                    "The tag's list of builds is on disk, but none of the builds it lists is. Ollama does not list it.".to_string(),
                ),
                State::Image { .. } | State::List { .. } => continue,
            };
            findings.push(Finding {
                detail: format!("{why}{wait}"),
                paths: entry.links.clone(),
                // The older tree's copy of the name may still hold on to files.
                bytes: self.only_used_by(&entry.name, &self.referenced(std::slice::from_ref(entry)), &entries),
                fix: offer("Delete the leftover name and the files only it refers to".into()),
                ..finding(id, Severity::Warning, title)
            });
        }

        for build in builds_of(&entries) {
            if let Health::Broken(problem) = self.health(&build.image) {
                let own: HashSet<String> = build.image.blobs().filter_map(|l| digest_hex(&l.digest)).map(str::to_ascii_lowercase).collect();
                findings.push(Finding {
                    detail: format!("Ollama lists the model but cannot load it. Pulling it again fetches what is missing; deleting it frees what is left.{wait}"),
                    bytes: self.only_used_by(&build.reference.name, &own, &entries),
                    fix: offer(format!("Delete {} (pull it again for a working copy)", build.reference.name.short())),
                    ..finding(format!("broken:{}", build.reference), Severity::Error, format!("{}: {problem}", build.reference.name.short()))
                });
            }
        }

        if busy {
            let bytes: u64 = loose.iter().map(|file| file.bytes).sum();
            findings.push(Finding {
                detail: "Files of a download that is running or stopped within the last hour. Pulling the same model again continues from them. They are left alone until an hour has passed with nothing written.".into(),
                paths: loose.iter().map(|file| file.path.clone()).collect(),
                ..finding(ID_RECENT.into(), Severity::Info, format!("A download in progress or recently stopped holds {}", fmt::human_bytes(bytes)))
            });
            return findings;
        }

        let (partial, unused): (Vec<&Loose>, Vec<&Loose>) = loose.iter().partition(|file| file.partial);
        if !partial.is_empty() {
            let bytes: u64 = partial.iter().map(|file| file.bytes).sum();
            findings.push(Finding {
                detail: "What stopped downloads left behind. Pulling the same model again would continue from them; otherwise they only take space.".into(),
                paths: partial.iter().map(|file| file.path.clone()).collect(),
                bytes,
                fix: "Delete the unfinished files".into(),
                ..finding(ID_PARTIALS.into(), Severity::Info, format!("Unfinished downloads take {}", fmt::human_bytes(bytes)))
            });
        }
        if !unused.is_empty() {
            let bytes: u64 = unused.iter().map(|file| file.bytes).sum();
            findings.push(Finding {
                detail: "Files no model refers to, usually from a pull that was stopped. Ollama removes them itself the next time it starts.".into(),
                paths: unused.iter().map(|file| file.path.clone()).collect(),
                bytes,
                fix: "Delete the unused files".into(),
                ..finding(
                    ID_UNUSED.into(),
                    Severity::Info,
                    match unused.len() {
                        1 => format!("1 file ({}) belongs to no model", fmt::human_bytes(bytes)),
                        count => format!("{count} files ({}) belong to no model", fmt::human_bytes(bytes)),
                    },
                )
            });
        }
        findings
    }

    /// Bytes on disk in `blobs` that no entry other than `name` refers to.
    fn only_used_by(&self, name: &ModelName, blobs: &HashSet<String>, entries: &[Entry]) -> u64 {
        let others: Vec<Entry> = entries.iter().filter(|entry| entry.name.key() != name.key()).cloned().collect();
        let kept = self.referenced(&others);
        blobs.iter().filter(|hex| !kept.contains(*hex)).filter_map(|hex| std::fs::metadata(self.blobs().join(format!("sha256-{hex}"))).ok()).map(|m| m.len()).sum()
    }

    /// Refuse to delete anything that is not a plain file or link directly inside `folder`.
    fn delete_within(&self, folder: &Path, path: &Path) -> Result<()> {
        let inside = path.parent().and_then(|parent| parent.canonicalize().ok()).zip(folder.canonicalize().ok()).is_some_and(|(parent, folder)| parent.starts_with(folder));
        let found = std::fs::symlink_metadata(path)?;
        if !inside || found.is_dir() {
            return Err(Error::other(format!("{} is not a file in Ollama's models folder; left alone", path.display())));
        }
        std::fs::remove_file(path)?;
        Ok(())
    }

    /// Delete a blob, and the notes Ollama keeps about a GGUF beside it in `metadata/`.
    fn delete_blob(&self, path: &Path) -> Result<()> {
        self.delete_within(&self.blobs(), path)?;
        if let Some(BlobKind::Complete(hex)) = path.file_name().and_then(|name| name.to_str()).and_then(classify) {
            let notes = self.root.join("metadata");
            let note = notes.join(format!("sha256-{hex}.json"));
            if note.exists() {
                self.delete_within(&notes, &note)?;
            }
        }
        Ok(())
    }

    /// Delete a name's manifest link and file, and the folders that leaves
    /// empty, as Ollama does. `ollama list` stops showing it at once.
    fn unlink(&self, entry: &Entry) -> Result<()> {
        for link in &entry.links {
            let tree = if link.starts_with(self.root.join("manifests-v2")) { self.root.join("manifests-v2") } else { self.root.join("manifests") };
            self.delete_within(&tree, link)?;
            let mut folder = link.parent();
            while let Some(empty) = folder.filter(|folder| folder.starts_with(&tree) && *folder != tree) {
                // Refuses, harmlessly, as soon as a folder still has something in it.
                if std::fs::remove_dir(empty).is_err() {
                    break;
                }
                folder = empty.parent();
            }
        }
        Ok(())
    }

    /// Remove a model without the server's help: its manifests, then the
    /// blobs nothing else uses. For when Ollama is not running or does not
    /// list the model at all.
    pub fn remove(&self, name: &ModelName) -> Result<()> {
        let entries = self.entries();
        let Some(entry) = entries.iter().find(|entry| entry.name.key() == name.key()) else {
            return Err(Error::NotFound(format!("{} is not in Ollama's models folder", name.short())));
        };
        let own = self.referenced(std::slice::from_ref(entry));
        self.unlink(entry)?;
        let kept = self.referenced(&self.entries());
        for hex in own.difference(&kept) {
            let path = self.blobs().join(format!("sha256-{hex}"));
            if path.exists() {
                self.delete_blob(&path)?;
            }
        }
        Ok(())
    }

    /// Do what a finding from [`Store::diagnose`] offers. The folder is read
    /// again first: only what is still wrong, and was in the finding, is touched.
    /// A broken model is not handled here; the caller asks Ollama to delete it
    /// and falls back on [`Store::remove`].
    pub fn fix(&self, finding: &Finding, now: SystemTime) -> Result<()> {
        let gone = || Error::NotFound("that is no longer there to fix; check again".into());
        let current = self.diagnose(now);
        let fresh = current.iter().find(|candidate| candidate.id == finding.id).ok_or_else(gone)?;
        if !fresh.fixable() {
            return Err(Error::other("a download seems to be running; try again once it has been quiet for an hour"));
        }
        match finding.id.as_str() {
            ID_PARTIALS | ID_UNUSED => {
                let asked: HashSet<&PathBuf> = finding.paths.iter().collect();
                for path in fresh.paths.iter().filter(|path| asked.contains(path)) {
                    self.delete_blob(path)?;
                }
                Ok(())
            }
            id if id.starts_with("dangling:") || id.starts_with("unreadable:") => {
                let entries = self.entries();
                let entry = entries.iter().find(|entry| fresh.paths == entry.links).ok_or_else(gone)?;
                self.remove(&entry.name)
            }
            _ => Err(Error::Unsupported("nothing to fix from here".into())),
        }
    }

    /// True while unreferenced files are still being written, or were within the hour.
    pub fn download_in_progress(&self, now: SystemTime) -> bool {
        let referenced = self.referenced(&self.entries());
        self.loose(&referenced).iter().any(|file| now.duration_since(file.modified).unwrap_or(Duration::ZERO) < GRACE)
    }
}

/// The runnable copies among some entries: one for an image, one for each
/// child of a list whose manifest is on disk.
pub fn builds_of(entries: &[Entry]) -> Vec<LocalBuild> {
    let mut builds = Vec::new();
    for entry in entries {
        match &entry.state {
            State::Image { digest, image } => {
                builds.push(LocalBuild { reference: Reference::new(entry.name.clone(), None), digest: digest.clone(), image: image.clone() });
            }
            State::List { children, .. } => {
                let all: Vec<Child> = children.iter().map(|(child, _)| child.clone()).collect();
                let preferred = by_preference(&all).first().map(|child| child.digest.clone());
                for (child, image) in children {
                    let (Some(image), Some(runner)) = (image, child.runner()) else { continue };
                    // The child Ollama picks by itself goes by the plain name.
                    let runner = (preferred.as_deref() != Some(child.digest.as_str())).then_some(runner);
                    builds.push(LocalBuild {
                        reference: Reference::new(entry.name.clone(), runner),
                        digest: digest_hex(&child.digest).unwrap_or(&child.digest).to_string(),
                        image: image.clone(),
                    });
                }
            }
            State::Dangling | State::Unreadable(_) => {}
        }
    }
    builds
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::names::Runner;
    use llmpull_core::Format;

    /// A models folder built by hand, the way Ollama 0.40 lays one out.
    struct Fake {
        dir: tempfile::TempDir,
        store: Store,
    }

    impl Fake {
        fn new() -> Fake {
            let dir = tempfile::tempdir().expect("a temporary folder");
            for folder in ["blobs", "manifests", "manifests-v2"] {
                std::fs::create_dir_all(dir.path().join(folder)).expect("folders");
            }
            let store = Store::new(dir.path());
            Fake { dir, store }
        }

        /// Store bytes as a blob and return its digest.
        fn blob(&self, bytes: &[u8]) -> String {
            let digest = digest_of(bytes);
            let path = self.dir.path().join("blobs").join(digest.replace(':', "-"));
            std::fs::write(path, bytes).expect("a blob");
            digest
        }

        fn layer(&self, media: &str, bytes: &[u8]) -> String {
            format!(r#"{{"mediaType":"application/vnd.ollama.image.{media}","digest":"{}","size":{}}}"#, self.blob(bytes), bytes.len())
        }

        /// An image manifest among the blobs; returns (digest, manifest text).
        fn image(&self, layers: &[String], extra: &str) -> (String, String) {
            let config: &[u8] = br#"{"model_format":"gguf","file_type":"Q4_K_M","model_type":"268.10M","model_family":"gemma3"}"#;
            let text = format!(
                r#"{{"schemaVersion":2,"mediaType":"application/vnd.docker.distribution.manifest.v2+json","config":{{"mediaType":"application/vnd.docker.container.image.v1+json","digest":"{}","size":{}}},"layers":[{}]{extra}}}"#,
                self.blob(config),
                config.len(),
                layers.join(",")
            );
            (self.blob(text.as_bytes()), text)
        }

        /// Link a name to a manifest blob in the newer tree.
        fn link(&self, name: &str, digest: &str) -> PathBuf {
            let path = self.dir.path().join("manifests-v2/ollama.com/library").join(name.replace(':', "/"));
            std::fs::create_dir_all(path.parent().expect("a parent")).expect("folders");
            std::os::unix::fs::symlink(format!("../../../../blobs/{}", digest.replace(':', "-")), &path).expect("a link");
            path
        }

        /// Write a name's manifest as a file in the older tree.
        fn legacy(&self, name: &str, text: &str) -> PathBuf {
            let path = self.dir.path().join("manifests/registry.ollama.ai/library").join(name.replace(':', "/"));
            std::fs::create_dir_all(path.parent().expect("a parent")).expect("folders");
            std::fs::write(&path, text).expect("a manifest");
            path
        }

        /// A complete single-manifest model in both trees.
        fn model(&self, name: &str, weights: &[u8]) -> String {
            let layers = [self.layer("model", weights), self.layer("params", format!("params of {name}").as_bytes())];
            let (digest, text) = self.image(&layers, "");
            self.link(name, &digest);
            self.legacy(name, &text);
            digest
        }

        fn blob_path(&self, digest: &str) -> PathBuf {
            self.dir.path().join("blobs").join(digest.replace(':', "-"))
        }

        fn later(&self) -> SystemTime {
            SystemTime::now() + GRACE + Duration::from_secs(60)
        }
    }

    #[test]
    fn blob_names() {
        let hex = "a".repeat(64);
        assert_eq!(classify(&format!("sha256-{hex}")), Some(BlobKind::Complete(&hex)));
        assert_eq!(classify(&format!("sha256-{hex}-partial")), Some(BlobKind::Partial(&hex)));
        assert_eq!(classify(&format!("sha256-{hex}-partial-12")), Some(BlobKind::Partial(&hex)));
        assert_eq!(classify(&format!("sha256-{hex}.tmp")), Some(BlobKind::Partial(&hex)));
        assert_eq!(classify(&format!("sha256-{hex}-partial-")), None);
        assert_eq!(classify(&format!("sha256-{hex}.bak")), None);
        assert_eq!(classify("sha256-short"), None);
        assert_eq!(classify(".DS_Store"), None);
    }

    #[test]
    fn a_healthy_model_is_one_entry_from_two_trees() {
        let fake = Fake::new();
        let digest = fake.model("gemma3:270m", b"weights");
        std::fs::write(fake.dir.path().join("manifests-v2/.DS_Store"), b"finder").expect("a stray file");

        let entries = fake.store.entries();
        assert_eq!(entries.len(), 1);
        assert_eq!((entries[0].name.short().as_str(), entries[0].links.len()), ("gemma3:270m", 2));

        let builds = builds_of(&entries);
        assert_eq!(builds.len(), 1);
        assert_eq!(builds[0].reference.to_string(), "gemma3:270m");
        assert_eq!(format!("sha256:{}", builds[0].digest), digest);
        assert_eq!(builds[0].image.format(), Format::Gguf);
        assert_eq!(fake.store.health(&builds[0].image), Health::Ok);
        assert_eq!(fake.store.config(&builds[0].image).file_type, "Q4_K_M");
        assert!(fake.store.modified(&entries[0]).is_some());
        assert!(fake.store.diagnose(fake.later()).is_empty());
    }

    #[test]
    fn a_list_shows_the_children_that_were_pulled() {
        let fake = Fake::new();
        let (gguf, _) = fake.image(&[fake.layer("model", b"gguf weights")], r#","runner":"llamacpp","format":"gguf""#);
        let (mlx, _) = fake.image(&[fake.layer("tensor", b"tensor one"), fake.layer("tensor", b"tensor two")], r#","runner":"mlx","format":"safetensors""#);
        let list = |children: &[(&str, &str, &str)]| {
            let children: Vec<String> = children.iter().map(|(digest, runner, format)| format!(r#"{{"digest":"{digest}","runner":"{runner}","format":"{format}"}}"#)).collect();
            format!(r#"{{"schemaVersion":2,"mediaType":"application/vnd.ollama.manifest.list.v2+json","manifests":[{}]}}"#, children.join(","))
        };

        // Both children on disk: the MLX one is Ollama's pick and has the plain name.
        let both = fake.blob(list(&[(&gguf, "llamacpp", "gguf"), (&mlx, "mlx", "safetensors")]).as_bytes());
        fake.link("dual:1b", &both);
        // Only the llama.cpp child on disk: it is not the pick, so it carries its runner.
        let absent = format!("sha256:{}", "0".repeat(64));
        let one = fake.blob(list(&[(&gguf, "llamacpp", "gguf"), (&absent, "mlx", "safetensors")]).as_bytes());
        fake.link("dual:2b", &one);

        let builds = builds_of(&fake.store.entries());
        let named: Vec<(String, Format)> = builds.iter().map(|b| (b.reference.to_string(), b.image.format())).collect();
        assert_eq!(named, vec![("dual:1b@llamacpp".to_string(), Format::Gguf), ("dual:1b".to_string(), Format::Mlx), ("dual:2b@llamacpp".to_string(), Format::Gguf)]);
        assert_eq!(builds[2].reference.runner, Some(Runner::LlamaCpp));
        assert_eq!(format!("sha256:{}", builds[0].digest), gguf);
        assert!(fake.store.diagnose(fake.later()).is_empty());
    }

    #[test]
    fn a_dangling_link_is_found_and_fixed() {
        let fake = Fake::new();
        fake.model("gemma3:270m", b"weights");
        let link = fake.link("lfm3:latest", &format!("sha256:{}", "b".repeat(64)));

        let findings = fake.store.diagnose(fake.later());
        assert_eq!(findings.len(), 1);
        assert_eq!((findings[0].id.as_str(), findings[0].severity), ("dangling:lfm3:latest", Severity::Warning));
        assert_eq!(findings[0].paths, vec![link.clone()]);
        assert!(builds_of(&fake.store.entries()).iter().all(|b| b.reference.name.model != "lfm3"));

        fake.store.fix(&findings[0], fake.later()).expect("the link is deleted");
        assert!(std::fs::symlink_metadata(&link).is_err());
        assert!(fake.store.diagnose(fake.later()).is_empty());
        // Asking twice finds nothing left to do.
        assert!(matches!(fake.store.fix(&findings[0], fake.later()), Err(Error::NotFound(_))));
    }

    #[test]
    fn a_dangling_link_hides_the_older_trees_copy() {
        // Seen with Ollama 0.40.21: with the link's manifest gone, `ollama list`
        // shows nothing, though the older tree still has the name and its files.
        let fake = Fake::new();
        let digest = fake.model("gemma3:270m", b"weights");
        fake.model("other:1b", b"other weights");
        std::fs::remove_file(fake.blob_path(&digest)).expect("remove the manifest blob");

        let entries = fake.store.entries();
        assert!(matches!(entries[0].state, State::Dangling));
        assert_eq!(builds_of(&entries).len(), 1, "only the other model is installed");

        let findings = fake.store.diagnose(fake.later());
        assert_eq!(findings.len(), 1);
        assert_eq!((findings[0].id.as_str(), findings[0].paths.len()), ("dangling:gemma3:270m", 2));
        // The weights and params the older copy still holds would be freed; the shared config would not.
        assert_eq!(findings[0].bytes, (b"weights".len() + b"params of gemma3:270m".len()) as u64);

        // Ollama keeps notes on each GGUF beside the blobs; they go with it.
        let notes = fake.dir.path().join("metadata");
        std::fs::create_dir_all(&notes).expect("a folder");
        let note = notes.join(format!("{}.json", digest_of(b"weights").replace(':', "-")));
        let other_note = notes.join(format!("{}.json", digest_of(b"other weights").replace(':', "-")));
        std::fs::write(&note, b"{}").expect("a note");
        std::fs::write(&other_note, b"{}").expect("a note");

        fake.store.fix(&findings[0], fake.later()).expect("fixed");
        assert!(!fake.blob_path(&digest_of(b"weights")).exists());
        assert!(!note.exists() && other_note.exists());
        assert!(fake.store.diagnose(fake.later()).is_empty());
        assert_eq!(fake.store.entries().len(), 1);
        // The folders the name was in are gone; the other model's are not.
        assert!(!fake.dir.path().join("manifests-v2/ollama.com/library/gemma3").exists());
        assert!(!fake.dir.path().join("manifests/registry.ollama.ai/library/gemma3").exists());
        assert!(fake.dir.path().join("manifests-v2/ollama.com/library/other/1b").exists());
    }

    #[test]
    fn nothing_is_offered_for_deletion_while_a_download_may_be_running() {
        let fake = Fake::new();
        let link = fake.link("lfm3:latest", &format!("sha256:{}", "b".repeat(64)));
        fake.model("gemma3:270m", b"weights");
        std::fs::remove_file(fake.blob_path(&digest_of(b"weights"))).expect("remove");
        std::fs::write(fake.dir.path().join("blobs").join(format!("sha256-{}.tmp", "d".repeat(64))), b"arriving").expect("a tensor in progress");

        let findings = fake.store.diagnose(SystemTime::now());
        let ids: Vec<&str> = findings.iter().map(|f| f.id.as_str()).collect();
        assert_eq!(ids, vec!["dangling:lfm3:latest", "broken:gemma3:270m", ID_RECENT]);
        assert!(findings.iter().all(|f| !f.fixable()));
        assert!(findings[0].detail.contains("download is running"));
        assert!(matches!(fake.store.fix(&findings[0], SystemTime::now()), Err(Error::Other(_))));
        assert!(std::fs::symlink_metadata(&link).is_ok());

        // Once it has been quiet for an hour, the same findings can be fixed.
        let later = fake.store.diagnose(fake.later());
        assert!(later.iter().all(|f| f.fixable()));
        assert_eq!(later.last().map(|f| f.id.as_str()), Some(ID_PARTIALS));
    }

    #[test]
    fn a_list_with_no_child_on_disk_is_a_leftover() {
        let fake = Fake::new();
        let absent = format!("sha256:{}", "0".repeat(64));
        let list = format!(r#"{{"mediaType":"application/vnd.ollama.manifest.list.v2+json","manifests":[{{"digest":"{absent}","runner":"mlx","format":"safetensors"}}]}}"#);
        let link = fake.link("ghost:1b", &fake.blob(list.as_bytes()));
        let findings = fake.store.diagnose(fake.later());
        assert_eq!(findings[0].id, "dangling:ghost:1b");
        fake.store.fix(&findings[0], fake.later()).expect("the link is deleted");
        assert!(std::fs::symlink_metadata(&link).is_err());
    }

    #[test]
    fn missing_and_short_blobs_break_a_model() {
        let fake = Fake::new();
        fake.model("gemma3:270m", b"weights");
        let other = fake.model("other:1b", b"other weights");
        let weights = fake.blob_path(&digest_of(b"weights"));

        std::fs::write(&weights, b"short").expect("truncate");
        let builds = builds_of(&fake.store.entries());
        assert_eq!(fake.store.health(&builds[0].image), Health::Broken("1 file of 3 not the size the manifest gives".into()));

        std::fs::remove_file(&weights).expect("remove");
        assert_eq!(fake.store.health(&builds[0].image), Health::Broken("1 file of 3 missing".into()));

        let findings = fake.store.diagnose(fake.later());
        assert_eq!(findings.len(), 1);
        assert_eq!((findings[0].id.as_str(), findings[0].severity), ("broken:gemma3:270m", Severity::Error));
        assert!(findings[0].title.starts_with("gemma3:270m: 1 file of 3 missing"));
        // The config is shared with the other model and stays; its own params and manifest would go.
        assert!(findings[0].bytes > 0);

        fake.store.remove(&builds[0].reference.name).expect("removed");
        let left = fake.store.entries();
        assert_eq!(left.len(), 1);
        assert_eq!(fake.store.health(&builds_of(&left)[0].image), Health::Ok);
        assert!(fake.blob_path(&other).exists());
        assert!(fake.store.diagnose(fake.later()).is_empty(), "nothing of the removed model is left behind");
    }

    #[test]
    fn leftovers_wait_out_the_grace_period() {
        let fake = Fake::new();
        fake.model("gemma3:270m", b"weights");
        let hex = "c".repeat(64);
        let blobs = fake.dir.path().join("blobs");
        let orphan = fake.blob_path(&fake.blob(b"a tensor of a pull that never finished"));
        let partial = blobs.join(format!("sha256-{hex}-partial"));
        let note = blobs.join(format!("sha256-{hex}-partial-0"));
        let tmp = blobs.join(format!("sha256-{}.tmp", "d".repeat(64)));
        let stranger = blobs.join("notes.txt");
        for path in [&partial, &note, &tmp, &stranger] {
            std::fs::write(path, b"12345").expect("a file");
        }

        // Just written: this is what a pull in progress looks like.
        let now = fake.store.diagnose(SystemTime::now());
        assert_eq!(now.len(), 1);
        assert_eq!((now[0].id.as_str(), now[0].fixable()), (ID_RECENT, false));
        assert!(fake.store.download_in_progress(SystemTime::now()));
        assert!(matches!(fake.store.fix(&now[0], SystemTime::now()), Err(Error::Other(_))));

        // An hour on with nothing written, they are leftovers.
        let later = fake.store.diagnose(fake.later());
        let ids: Vec<&str> = later.iter().map(|f| f.id.as_str()).collect();
        assert_eq!(ids, vec![ID_PARTIALS, ID_UNUSED]);
        assert_eq!(later[0].paths, vec![partial.clone(), note.clone(), tmp.clone()]);
        assert_eq!(later[1].paths, vec![orphan.clone()]);
        assert_eq!(later[1].title, "1 file (38 B) belongs to no model");
        assert!(!fake.store.download_in_progress(fake.later()));

        // Fixing deletes only what the finding listed and is still loose.
        let mut asked = later[0].clone();
        asked.paths.retain(|path| path != &tmp);
        asked.paths.push(fake.dir.path().join("manifests-v2/ollama.com/library/gemma3/270m"));
        fake.store.fix(&asked, fake.later()).expect("partials deleted");
        assert!(!partial.exists() && !note.exists() && tmp.exists());
        fake.store.fix(&later[1], fake.later()).expect("orphans deleted");
        assert!(!orphan.exists());

        assert!(stranger.exists(), "files Ollama did not put there are left alone");
        assert_eq!(builds_of(&fake.store.entries()).len(), 1);
        assert_eq!(fake.store.health(&builds_of(&fake.store.entries())[0].image), Health::Ok);
    }

    #[test]
    fn an_unreadable_manifest() {
        let fake = Fake::new();
        let link = fake.link("junk:1b", &fake.blob(b"this is not json"));
        let findings = fake.store.diagnose(fake.later());
        assert_eq!(findings[0].id, "unreadable:junk:1b");
        fake.store.fix(&findings[0], fake.later()).expect("deleted");
        assert!(std::fs::symlink_metadata(&link).is_err());
    }

    #[test]
    fn nothing_outside_the_folder_is_deleted() {
        let fake = Fake::new();
        let outside = tempfile::tempdir().expect("a temporary folder");
        let victim = outside.path().join(format!("sha256-{}", "e".repeat(64)));
        std::fs::write(&victim, b"keep me").expect("a file");
        assert!(fake.store.delete_within(&fake.store.blobs(), &victim).is_err());
        assert!(victim.exists());
        // Nor a digest that is really a path.
        assert_eq!(fake.store.blob("sha256:../../etc/passwd"), None);
    }
}
