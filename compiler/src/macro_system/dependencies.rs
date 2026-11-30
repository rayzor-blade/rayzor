//! Source and resource reads used to validate editor graphs and macro results.

use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Dependency {
    pub path: PathBuf,
    stamp: Option<(u64, u128)>,
    content_digest: Option<[u8; 16]>,
    /// A Haxe source the unit parsed, rather than a file a macro read.
    #[serde(default)]
    source: bool,
}

impl Dependency {
    fn capture(path: &Path) -> Self {
        let stamp = std::fs::metadata(path).ok().and_then(|metadata| {
            // A directory's size and whole-second timestamp can both stay put when an
            // entry is added, so what it lists is its stamp.
            if metadata.is_dir() {
                return Some((listing_digest(path)?, 0));
            }
            let modified = metadata
                .modified()
                .ok()?
                .duration_since(std::time::UNIX_EPOCH)
                .ok()?;
            // Whole seconds: an image export or archive unpack truncates the nanoseconds a
            // build wrote, and the same file must still match its stamp.
            Some((metadata.len(), u128::from(modified.as_secs())))
        });
        Self {
            path: path.into(),
            stamp,
            content_digest: None,
            source: false,
        }
    }

    pub fn is_source(&self) -> bool {
        self.source
    }

    pub fn is_current(&self) -> bool {
        let current = Self::capture(&self.path);
        if self.stamp == current.stamp {
            return true;
        }
        let Some(expected) = self.content_digest else {
            return false;
        };
        if self.stamp.map(|(length, _)| length) != current.stamp.map(|(length, _)| length) {
            return false;
        }
        use md5::{Digest, Md5};
        use std::io::Read;
        let Ok(mut file) = std::fs::File::open(&self.path) else {
            return false;
        };
        let mut digest = Md5::new();
        let mut buffer = [0; 8192];
        loop {
            let Ok(length) = file.read(&mut buffer) else {
                return false;
            };
            if length == 0 {
                break;
            }
            digest.update(&buffer[..length]);
        }
        <[u8; 16]>::from(digest.finalize()) == expected
    }
}

/// A digest of the names a directory lists, and which of them are directories.
fn listing_digest(path: &Path) -> Option<u64> {
    use md5::{Digest, Md5};
    let mut entries = std::fs::read_dir(path)
        .ok()?
        .map(|entry| {
            let entry = entry.ok()?;
            Some((entry.file_name(), entry.file_type().ok()?.is_dir()))
        })
        .collect::<Option<Vec<_>>>()?;
    entries.sort();
    let mut digest = Md5::new();
    for (name, is_dir) in entries {
        digest.update(name.as_encoded_bytes());
        digest.update([0, u8::from(is_dir)]);
    }
    let digest: [u8; 16] = digest.finalize().into();
    Some(u64::from_le_bytes(digest[..8].try_into().ok()?))
}

#[derive(Clone, Default)]
pub struct Dependencies(Arc<Mutex<BTreeMap<String, BTreeMap<PathBuf, Dependency>>>>);

const SOURCE_INPUTS: &str = "<source>";

impl Dependencies {
    pub fn register(&self, module: String, path: PathBuf) {
        let path = path.canonicalize().unwrap_or(path);
        let dependency = Dependency::capture(&path);
        self.0
            .lock()
            .unwrap()
            .entry(module)
            .or_default()
            .insert(path, dependency);
    }

    /// Keep the first read's stamp so a change during analysis rejects its result.
    pub fn register_read(&self, path: impl AsRef<Path>) {
        self.capture_read("", path.as_ref());
    }

    /// Preserve the first bytes read, so rewriting identical generated output stays reusable.
    pub fn register_content(&self, path: impl AsRef<Path>, bytes: &[u8]) {
        use md5::{Digest, Md5};
        let path = dependency_path(path.as_ref());
        let mut groups = self.0.lock().unwrap();
        let entry = groups
            .entry(String::new())
            .or_default()
            .entry(path.clone())
            .or_insert_with(|| Dependency::capture(&path));
        entry
            .content_digest
            .get_or_insert_with(|| Md5::digest(bytes).into());
    }

    pub fn register_source(&self, path: impl AsRef<Path>) {
        self.capture_read(SOURCE_INPUTS, path.as_ref());
    }

    fn capture_read(&self, group: &str, path: &Path) {
        let path = dependency_path(path);
        self.0
            .lock()
            .unwrap()
            .entry(group.into())
            .or_default()
            .entry(path.clone())
            .or_insert_with(|| Dependency {
                source: group == SOURCE_INPUTS,
                ..Dependency::capture(&path)
            });
    }

    /// A macro's own output must not invalidate the graph it just produced.
    pub fn refresh_written(&self, path: impl AsRef<Path>) {
        let path = dependency_path(path.as_ref());
        let parent = path.parent();
        for (group, files) in self.0.lock().unwrap().iter_mut() {
            if group == SOURCE_INPUTS {
                continue;
            }
            for dependency in files.values_mut() {
                if dependency.path == path || Some(dependency.path.as_path()) == parent {
                    *dependency = Dependency::capture(&dependency.path);
                }
            }
        }
    }

    pub fn snapshot(&self) -> Vec<Dependency> {
        self.0
            .lock()
            .unwrap()
            .values()
            .flat_map(|files| files.values().cloned())
            .collect()
    }

    pub fn is_current(&self) -> bool {
        self.0
            .lock()
            .unwrap()
            .values()
            .all(|files| files.values().all(Dependency::is_current))
    }

    /// Whether everything but the source `edited` is current. A macro that read
    /// that file still counts it.
    pub fn is_current_but(&self, edited: impl AsRef<Path>) -> bool {
        let edited = dependency_path(edited.as_ref());
        self.0.lock().unwrap().iter().all(|(group, files)| {
            files.values().all(|dependency| {
                group == SOURCE_INPUTS && dependency.path == edited || dependency.is_current()
            })
        })
    }

    /// Takes a source's present stamp, once the unit holds its present text.
    pub fn refresh_source(&self, path: impl AsRef<Path>) {
        let path = dependency_path(path.as_ref());
        let mut groups = self.0.lock().unwrap();
        let held = groups
            .get_mut(SOURCE_INPUTS)
            .and_then(|files| files.get_mut(&path));
        if let Some(held) = held {
            *held = Dependency {
                source: true,
                ..Dependency::capture(&path)
            };
        }
    }
}

fn dependency_path(path: &Path) -> PathBuf {
    path.canonicalize().unwrap_or_else(|_| {
        let absolute = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
        match (absolute.parent(), absolute.file_name()) {
            (Some(parent), Some(name)) => parent
                .canonicalize()
                .map(|parent| parent.join(name))
                .unwrap_or(absolute),
            _ => absolute,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stamp_survives_the_truncation_of_a_timestamp_to_whole_seconds() {
        let path =
            std::env::temp_dir().join(format!("rayzor-dependency-seconds-{}", std::process::id()));
        std::fs::write(&path, b"content").unwrap();
        let set = |time: std::time::SystemTime| {
            std::fs::File::options()
                .write(true)
                .open(&path)
                .unwrap()
                .set_modified(time)
                .unwrap()
        };
        let base = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_700_000_000);
        set(base + std::time::Duration::from_nanos(519_655_373));
        let dependencies = Dependencies::default();
        dependencies.register_read(&path);
        set(base);
        assert!(dependencies.is_current());
        // A second later is a change.
        set(base + std::time::Duration::from_secs(1));
        assert!(!dependencies.is_current());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn a_directory_is_stale_as_soon_as_its_listing_changes() {
        let root =
            std::env::temp_dir().join(format!("rayzor-dependency-listing-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("first"), b"1").unwrap();
        let listed = || {
            let dependencies = Dependencies::default();
            dependencies.register_read(&root);
            assert!(dependencies.is_current());
            dependencies
        };
        let before = listed();
        std::fs::write(root.join("second"), b"2").unwrap();
        assert!(!before.is_current());
        let before = listed();
        std::fs::rename(root.join("second"), root.join("third")).unwrap();
        assert!(!before.is_current());
        let before = listed();
        std::fs::write(root.join("third"), b"changed").unwrap();
        assert!(before.is_current());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn generated_file_rewrites_keep_identical_content_current() {
        let path =
            std::env::temp_dir().join(format!("rayzor-macro-dependency-{}", std::process::id()));
        std::fs::write(&path, b"first").unwrap();
        let dependencies = Dependencies::default();
        dependencies.register_read(&path);
        dependencies.register_content(&path, b"first");
        let next = std::fs::metadata(&path).unwrap().modified().unwrap()
            + std::time::Duration::from_secs(1);
        std::fs::write(&path, b"first").unwrap();
        std::fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(next)
            .unwrap();
        assert!(dependencies.is_current());
        let snapshot = dependencies.snapshot();
        assert!(snapshot.iter().all(Dependency::is_current));
        std::fs::write(&path, b"other").unwrap();
        std::fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(next + std::time::Duration::from_secs(1))
            .unwrap();
        dependencies.register_content(&path, b"other");
        assert!(!dependencies.is_current());
        assert!(!snapshot.iter().all(Dependency::is_current));
        std::fs::remove_file(path).unwrap();
    }
}
