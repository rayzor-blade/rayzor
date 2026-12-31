//! The standard library's sources, carried in the binary.
//!
//! The lowered library the binary also carries (`ir::snapshot` and the library
//! state) is checked against these sources and reached through paths into
//! them, so a binary that sits where no `haxe-std` directory can be found could
//! use neither. When discovery finds no directory, the sources are written once
//! to a directory named by their content, and that directory is used.

use std::path::{Component, Path, PathBuf};
use std::sync::OnceLock;

static ARCHIVE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/stdlib_sources.bin"));

const MAGIC: &[u8; 4] = b"RZSS";

/// Present in a directory only once every file in it is written.
const COMPLETE: &str = ".complete";

/// The `haxe-std` directory written from the carried sources, if there are
/// any and a place to write them.
pub(crate) fn extract() -> Option<PathBuf> {
    static EXTRACTED: OnceLock<Option<PathBuf>> = OnceLock::new();
    EXTRACTED
        .get_or_init(|| {
            let mut bases = Vec::new();
            if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE"))
            {
                bases.push(PathBuf::from(home).join(".rayzor").join("std"));
            }
            bases.push(std::env::temp_dir().join("rayzor-std"));
            bases.iter().find_map(|base| extract_into(ARCHIVE, base))
        })
        .clone()
}

/// Writes `archive` under `base/<content id>/haxe-std`, unless that is done
/// already, and returns the `haxe-std` directory. The files go to a staging
/// directory that is renamed into place, so a reader sees all of them or none,
/// and two processes that start together cannot corrupt each other.
fn extract_into(archive: &[u8], base: &Path) -> Option<PathBuf> {
    let files = entries(archive)?;
    if files.is_empty() {
        return None;
    }
    let dir = base.join(format!("{:016x}", content_id(archive)));
    let std = dir.join("haxe-std");
    if dir.join(COMPLETE).is_file() {
        return Some(std);
    }
    let staging = base.join(format!(
        "{}.{}.partial",
        dir.file_name()?.to_string_lossy(),
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&staging);
    let written = (|| -> std::io::Result<()> {
        for (path, data) in &files {
            let target = staging.join("haxe-std").join(path);
            if let Some(parent) = target.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(target, data)?;
        }
        std::fs::write(staging.join(COMPLETE), b"")
    })();
    if written.is_ok() {
        // Fails when another process renamed its own first; that one is whole.
        let _ = std::fs::rename(&staging, &dir);
    }
    let _ = std::fs::remove_dir_all(&staging);
    dir.join(COMPLETE).is_file().then_some(std)
}

/// `RZSS | u32 count | [u32 path_len | path | u32 data_len | data]*`, paths
/// relative to the library root and spelled with `/`. None for a malformed
/// archive or one whose paths could leave the directory they are written to.
fn entries(archive: &[u8]) -> Option<Vec<(&str, &[u8])>> {
    if archive.len() < 8 || &archive[..4] != MAGIC {
        return None;
    }
    let count = u32::from_le_bytes(archive[4..8].try_into().ok()?);
    let mut pos = 8;
    let mut files = Vec::new();
    for _ in 0..count {
        let path = std::str::from_utf8(take(archive, &mut pos)?).ok()?;
        let data = take(archive, &mut pos)?;
        let relative = Path::new(path);
        if path.is_empty()
            || !relative
                .components()
                .all(|part| matches!(part, Component::Normal(_)))
        {
            return None;
        }
        files.push((path, data));
    }
    Some(files)
}

fn take<'a>(bytes: &'a [u8], pos: &mut usize) -> Option<&'a [u8]> {
    let len = u32::from_le_bytes(bytes.get(*pos..*pos + 4)?.try_into().ok()?) as usize;
    *pos += 4;
    let slice = bytes.get(*pos..pos.checked_add(len)?)?;
    *pos += len;
    Some(slice)
}

/// FNV-1a over the archive: the same sources give the same directory in every
/// process and every build.
fn content_id(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325, |hash, &byte| {
        (hash ^ byte as u64).wrapping_mul(0x100000001b3)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn archive(files: &[(&str, &[u8])]) -> Vec<u8> {
        let mut out = MAGIC.to_vec();
        out.extend_from_slice(&(files.len() as u32).to_le_bytes());
        for (path, data) in files {
            out.extend_from_slice(&(path.len() as u32).to_le_bytes());
            out.extend_from_slice(path.as_bytes());
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(data);
        }
        out
    }

    fn scratch(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("rz-embedded-std-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn the_binary_carries_the_library_sources() {
        let files = entries(ARCHIVE).expect("the build stages a well-formed archive");
        for wanted in ["rayzor/concurrent/Arc.hx", "haxe/ds/StringMap.hx"] {
            assert!(files.iter().any(|(path, _)| *path == wanted), "{wanted}");
        }
    }

    #[test]
    fn sources_are_written_once_and_found_again() {
        let base = scratch("once");
        let carried = archive(&[("rayzor/A.hx", b"class A {}"), ("haxe/B.hx", b"class B {}")]);
        let first = extract_into(&carried, &base).expect("written");
        assert!(first.ends_with("haxe-std"));
        assert_eq!(
            std::fs::read(first.join("rayzor/A.hx")).unwrap(),
            b"class A {}"
        );
        assert_eq!(
            std::fs::read(first.join("haxe/B.hx")).unwrap(),
            b"class B {}"
        );
        // A second call reads nothing again: remove a file and it stays removed.
        std::fs::remove_file(first.join("haxe/B.hx")).unwrap();
        assert_eq!(extract_into(&carried, &base), Some(first.clone()));
        assert!(!first.join("haxe/B.hx").exists());
        // Only the finished directory is left behind.
        let left: Vec<_> = std::fs::read_dir(&base).unwrap().collect();
        assert_eq!(left.len(), 1);
        std::fs::remove_dir_all(&base).unwrap();
    }

    #[test]
    fn different_sources_get_different_directories() {
        let base = scratch("ids");
        let one = extract_into(&archive(&[("rayzor/A.hx", b"1")]), &base).unwrap();
        let two = extract_into(&archive(&[("rayzor/A.hx", b"2")]), &base).unwrap();
        assert_ne!(one, two);
        std::fs::remove_dir_all(&base).unwrap();
    }

    #[test]
    fn nothing_is_written_for_an_empty_or_unsafe_archive() {
        let base = scratch("bad");
        assert_eq!(extract_into(&archive(&[]), &base), None);
        assert_eq!(extract_into(b"RZSN\0\0\0\0", &base), None);
        assert_eq!(
            extract_into(&archive(&[("../escape.hx", b"x")]), &base),
            None
        );
        assert_eq!(extract_into(&archive(&[("/abs.hx", b"x")]), &base), None);
        assert!(!base.exists() || std::fs::read_dir(&base).unwrap().next().is_none());
        let _ = std::fs::remove_dir_all(&base);
    }
}
