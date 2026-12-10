//! Has the Hugging Face repository a model came from changed since?
//!
//! LM Studio keeps a model's files under the repository's own name, so the
//! repository is known. What was downloaded is compared with what is there
//! now, file by file: sizes first, and for files of equal size the SHA-256
//! the Hub publishes for large files. A repository whose README changed, or
//! that gained a quantization, is not an update to a model already here.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use llmpull_core::fmt::human_bytes;
use llmpull_core::hf::HfRepo;
use llmpull_core::store::Cache;
use llmpull_core::{Error, Result, UpdateState};

/// One file of an installed model, under the name it has in its repository.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct LocalFile {
    pub name: String,
    pub size: u64,
    pub path: PathBuf,
}

/// The files to compare for a model at `path`: a folder's own files (an MLX
/// model), or the files given (a GGUF and its parts). Partial downloads and
/// Finder's bookkeeping are not the model's.
pub(crate) fn local_files(paths: &[PathBuf]) -> Vec<LocalFile> {
    let mut found = Vec::new();
    for path in paths {
        if path.is_dir() {
            let mut inside: Vec<PathBuf> = std::fs::read_dir(path).map(|listing| listing.flatten().map(|entry| entry.path()).filter(|p| p.is_file()).collect()).unwrap_or_default();
            inside.sort();
            found.extend(local_files(&inside));
        } else if let (Some(name), Ok(meta)) = (path.file_name().and_then(|name| name.to_str()), path.metadata())
            && name != ".DS_Store"
            && !name.ends_with(".part")
        {
            found.push(LocalFile { name: name.to_string(), size: meta.len(), path: path.clone() });
        }
    }
    found
}

fn is_weights(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".safetensors") || lower.ends_with(".gguf") || lower.ends_with(".npz")
}

/// What comparing sizes alone shows.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct SizeComparison {
    /// What differs, one phrase per file.
    pub differences: Vec<String>,
    /// Files of equal size whose contents can be checked: (local file, the Hub's SHA-256).
    pub to_hash: Vec<(LocalFile, String)>,
}

/// Compare an installed model's files with its repository by name and size.
/// `whole_repository` is true for an MLX model, which is every weight file
/// the repository has; a GGUF is only its own files, whatever else is there.
pub(crate) fn compare_sizes(local: &[LocalFile], repo: &HfRepo, whole_repository: bool) -> SizeComparison {
    let mut comparison = SizeComparison::default();
    for file in local {
        // Files are stored flat; a repository may keep them in a subfolder.
        let remote = repo.files.iter().find(|remote| remote.path == file.name).or_else(|| repo.files.iter().find(|remote| remote.path.rsplit('/').next() == Some(file.name.as_str())));
        match remote {
            None if is_weights(&file.name) => comparison.differences.push(format!("{} is no longer in the repository", file.name)),
            // Something LM Studio or the user added beside the model.
            None => {}
            Some(remote) if remote.size != file.size => {
                let (here, there) = (human_bytes(file.size), human_bytes(remote.size));
                comparison.differences.push(if here == there {
                    // Too close to tell apart once rounded.
                    let bytes = file.size.abs_diff(remote.size);
                    format!("{} differs in size by {bytes} byte{}", file.name, if bytes == 1 { "" } else { "s" })
                } else {
                    format!("{} differs ({here} here, {there} there)", file.name)
                });
            }
            Some(remote) if !remote.sha256.is_empty() => comparison.to_hash.push((file.clone(), remote.sha256.clone())),
            // A small text file of the same size, with nothing published to check it against.
            Some(_) => {}
        }
    }
    if whole_repository {
        for remote in repo.files.iter().filter(|remote| is_weights(&remote.path)) {
            let name = remote.path.rsplit('/').next().unwrap_or(&remote.path);
            if !local.iter().any(|file| file.name == name) {
                comparison.differences.push(format!("{name} is new in the repository"));
            }
        }
    }
    comparison
}

/// The verdict, given everything that differs.
pub(crate) fn verdict(differences: &[String], repo: &HfRepo) -> UpdateState {
    if differences.is_empty() {
        return UpdateState::Current;
    }
    const SHOWN: usize = 3;
    let mut detail = differences.iter().take(SHOWN).cloned().collect::<Vec<_>>().join("; ");
    if differences.len() > SHOWN {
        detail.push_str(&format!("; and {} more", differences.len() - SHOWN));
    }
    if let Some(when) = repo.last_modified {
        detail.push_str(&format!(" (repository changed {})", when.format("%Y-%m-%d")));
    }
    UpdateState::Available(detail)
}

/// A file's SHA-256, remembered with the size and time it was worked out for.
#[derive(Serialize, Deserialize)]
struct Remembered {
    size: u64,
    modified: u64,
    sha256: String,
}

fn modified_seconds(path: &Path) -> u64 {
    path.metadata().and_then(|meta| meta.modified()).ok().and_then(|when| when.duration_since(UNIX_EPOCH).ok()).map(|age| age.as_secs()).unwrap_or(0)
}

fn sha256_of(path: &Path) -> Result<String> {
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(hasher.finalize().iter().map(|byte| format!("{byte:02x}")).collect())
}

/// The SHA-256 of a file's contents. Reading tens of gigabytes takes a while,
/// so the answer is cached until the file's size or modification time changes.
pub(crate) async fn file_sha256(cache: &Cache, file: &LocalFile) -> Result<String> {
    let key = format!("lmstudio-sha256-{}", file.path.display());
    let modified = modified_seconds(&file.path);
    if let Some(known) = cache.get_stale::<Remembered>(&key).filter(|known| known.size == file.size && known.modified == modified) {
        return Ok(known.sha256);
    }
    let path = file.path.clone();
    let sha256 = tokio::task::spawn_blocking(move || sha256_of(&path)).await.map_err(|error| Error::other(format!("hashing was interrupted: {error}")))??;
    cache.put(&key, &Remembered { size: file.size, modified, sha256: sha256.clone() });
    Ok(sha256)
}

#[cfg(test)]
mod tests {
    use super::*;
    use llmpull_core::hf::HfFile;

    fn repo(files: &[(&str, u64, &str)]) -> HfRepo {
        HfRepo {
            id: "org/Repo".into(),
            sha: "abc".into(),
            last_modified: llmpull_core::fmt::parse_datetime("2026-11-30T08:00:00Z"),
            files: files.iter().map(|(path, size, sha256)| HfFile { path: path.to_string(), size: *size, sha256: sha256.to_string() }).collect(),
            ..HfRepo::default()
        }
    }

    fn local(files: &[(&str, u64)]) -> Vec<LocalFile> {
        files.iter().map(|(name, size)| LocalFile { name: name.to_string(), size: *size, path: PathBuf::from(format!("/models/org/Repo/{name}")) }).collect()
    }

    #[test]
    fn a_gguf_is_compared_on_its_own_file_only() {
        let upstream = repo(&[("README.md", 900, ""), ("m-Q4_K_M.gguf", 4_000_000_000, "aa"), ("m-Q8_0.gguf", 8_000_000_000, "bb")]);
        let same = compare_sizes(&local(&[("m-Q4_K_M.gguf", 4_000_000_000)]), &upstream, false);
        assert!(same.differences.is_empty());
        assert_eq!(same.to_hash.len(), 1);
        assert_eq!(same.to_hash[0].1, "aa");

        let resized = compare_sizes(&local(&[("m-Q4_K_M.gguf", 3_900_000_000)]), &upstream, false);
        assert_eq!(resized.differences, vec!["m-Q4_K_M.gguf differs (3.9 GB here, 4.0 GB there)"]);
        let nearly = compare_sizes(&local(&[("m-Q4_K_M.gguf", 4_000_000_512)]), &upstream, false);
        assert_eq!(nearly.differences, vec!["m-Q4_K_M.gguf differs in size by 512 bytes"]);
        let gone = compare_sizes(&local(&[("m-Q5_K_M.gguf", 5_000)]), &upstream, false);
        assert_eq!(gone.differences, vec!["m-Q5_K_M.gguf is no longer in the repository"]);
    }

    #[test]
    fn an_mlx_model_is_the_whole_repository() {
        let upstream = repo(&[
            ("README.md", 900, ""),
            ("config.json", 780, ""),
            ("model-00001-of-00002.safetensors", 5_000_000_000, "s1"),
            ("model-00002-of-00002.safetensors", 3_000_000_000, "s2"),
            ("tokenizer.json", 7_000_000, "t1"),
        ]);
        let complete = local(&[("config.json", 780), ("model-00001-of-00002.safetensors", 5_000_000_000), ("model-00002-of-00002.safetensors", 3_000_000_000), ("tokenizer.json", 7_000_000)]);
        let same = compare_sizes(&complete, &upstream, true);
        assert!(same.differences.is_empty());
        // The README was never downloaded and is not missed; the small config has no hash to check.
        assert_eq!(same.to_hash.iter().map(|(file, _)| file.name.as_str()).collect::<Vec<_>>(), vec!["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "tokenizer.json"]);

        let partial = compare_sizes(&complete[..2], &upstream, true);
        assert_eq!(partial.differences, vec!["model-00002-of-00002.safetensors is new in the repository"]);
        let mut edited = complete.clone();
        edited[0].size = 800;
        assert_eq!(compare_sizes(&edited, &upstream, true).differences, vec!["config.json differs (800 B here, 780 B there)"]);
    }

    #[test]
    fn verdicts() {
        let upstream = repo(&[]);
        assert_eq!(verdict(&[], &upstream), UpdateState::Current);
        let one = verdict(&["a differs".into()], &upstream);
        assert_eq!(one, UpdateState::Available("a differs (repository changed 2026-11-30)".into()));
        let many: Vec<String> = (1..=5).map(|n| format!("f{n} differs")).collect();
        assert_eq!(verdict(&many, &upstream), UpdateState::Available("f1 differs; f2 differs; f3 differs; and 2 more (repository changed 2026-11-30)".into()));
    }

    #[tokio::test]
    async fn hashes_files_and_remembers() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("weights.gguf");
        std::fs::write(&path, b"abc").unwrap();
        let cache = Cache::new(dir.path().join("cache"));
        let files = local_files(std::slice::from_ref(&path));
        assert_eq!(files.len(), 1);
        let expected = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        assert_eq!(file_sha256(&cache, &files[0]).await.unwrap(), expected);
        // Unchanged size and time: answered from the cache, even though the bytes differ now.
        let modified = path.metadata().unwrap().modified().unwrap();
        std::fs::write(&path, b"abd").unwrap();
        std::fs::File::options().write(true).open(&path).unwrap().set_modified(modified).unwrap();
        assert_eq!(file_sha256(&cache, &files[0]).await.unwrap(), expected);
        // A different size is a different file.
        std::fs::write(&path, b"abcd").unwrap();
        let files = local_files(std::slice::from_ref(&path));
        assert_ne!(file_sha256(&cache, &files[0]).await.unwrap(), expected);
    }

    #[test]
    fn local_files_of_a_folder() {
        let dir = tempfile::tempdir().unwrap();
        for name in ["config.json", "model.safetensors", ".DS_Store", "downloading_x.safetensors.part"] {
            std::fs::write(dir.path().join(name), b"12345").unwrap();
        }
        let names: Vec<String> = local_files(&[dir.path().to_path_buf()]).into_iter().map(|file| file.name).collect();
        assert_eq!(names, vec!["config.json", "model.safetensors"]);
    }
}
