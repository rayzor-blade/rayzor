use std::path::{Path, PathBuf};

const CACHE_ABI_VERSION: &str = "rayzor-cache-abi-v1";

struct Fnv64(u64);

impl Fnv64 {
    const OFFSET: u64 = 0xcbf29ce484222325;
    const PRIME: u64 = 0x100000001b3;

    fn new() -> Self {
        Self(Self::OFFSET)
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 ^= byte as u64;
            self.0 = self.0.wrapping_mul(Self::PRIME);
        }
    }

    fn write_str(&mut self, value: &str) {
        self.write(value.as_bytes());
        self.write(&[0]);
    }

    fn finish(self) -> u64 {
        self.0
    }
}

fn main() {
    // On Linux, export symbols for dynamically loaded shared libraries
    if cfg!(target_os = "linux") {
        println!("cargo:rustc-link-arg=-Wl,--export-dynamic");
    }

    if std::env::var_os("CARGO_FEATURE_LLVM_BACKEND").is_some() {
        build_llvm21_const_compat();
    }

    generate_stdlib_manifest();
    generate_stdlib_defines();
    stage_stdlib_snapshot();
    stage_stdlib_sources();

    // Emit a cache ABI build id. BLADE cache entries are tagged with this
    // value, so MIR cached by one compiler binary is only reused by another
    // binary built from the same compiler/parser/stdlib inputs. This keeps the
    // corruption guard from the old per-build timestamp without invalidating
    // every cache on a redundant relink of identical sources.
    println!("cargo:rustc-env=RAYZOR_BUILD_ID={}", cache_build_id());

    // Re-run this script (bumping the build id) whenever ANY compiler
    // source changes. The previous list covered only src/ir, src/tast,
    // and the parser — changes to src/codegen, src/compilation.rs,
    // src/stdlib, haxe-std, etc. kept the OLD build id, so BLADE caches
    // written by a meaningfully different compiler still validated and
    // poisoned imports ("can't resolve symbol append" Cranelift panics,
    // IMPORT[...] field errors). Over-invalidation is the right trade:
    // one warm-up compile (~6-8s) per compiler rebuild, versus silent
    // import corruption.
    println!("cargo:rerun-if-changed=src");
    println!("cargo:rerun-if-changed=haxe-std");
    println!("cargo:rerun-if-changed=../parser/src");
    println!("cargo:rerun-if-changed=../diagnostics/src");
    println!("cargo:rerun-if-changed=bsym/src");
}

/// Extract the standard library's declarations into `OUT_DIR/stdlib.bsym`.
///
/// The compiler embeds this manifest, so building it here is what keeps the two
/// in step: `rerun-if-changed=haxe-std` already re-runs this script whenever the
/// standard library changes, and the manifest is rebuilt from those same
/// sources. A committed artifact could disagree with them; one produced here
/// cannot.
/// The lowered standard library, staged so the crate embeds it as a constant.
///
/// The archive lives at one place — `<workspace>/target/stdlib_snapshot.bin` —
/// which is where `snapshot-gen` writes by default. Nothing names a path and
/// nothing reads one at startup: the bytes become part of every binary built
/// from this crate.
///
/// The generator produces the archive rather than this script because it must
/// lower Haxe, which means linking the compiler; a build script that reached
/// its own crate would put the runtime's cdylib in the host graph beside the
/// target graph's copy. So the two are ordered — generate, then build — and a
/// build that finds no archive embeds an empty one and lowers from source, as
/// it did before a snapshot existed.
fn stage_stdlib_snapshot() {
    let out_dir = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR is set by cargo"));
    let dest = out_dir.join("stdlib_snapshot.bin");
    let source = snapshot_path();

    println!("cargo:rerun-if-changed={}", source.display());

    // A stale or truncated archive still parses; it just indexes to nothing,
    // which is the same empty binary by another route.
    let bytes = match std::fs::read(&source) {
        Ok(bytes) if snapshot_module_count(&bytes) > 0 => bytes,
        _ => {
            println!(
                "cargo:warning=no standard library snapshot at {} — the library will be lowered from source; run `cargo run --release -p snapshot-gen` first",
                source.display()
            );
            empty_snapshot()
        }
    };

    // Every entry carries the id of the compiler that lowered it, and a
    // consumer rejects one that is not its own — so an archive produced by an
    // earlier build is silently inert. It goes stale on any change under
    // `src/`, and it cannot be regenerated from here: the generator links this
    // crate. Say so, rather than embed 700KB nothing reads.
    let recorded = std::fs::read_to_string(source.with_extension("build-id"));
    let build_id = cache_build_id();
    match recorded {
        Ok(recorded) if recorded.trim() == build_id => {}
        Ok(recorded) => println!(
            "cargo:warning=the standard library snapshot was built by compiler {} but this is {} — it will be ignored and the library lowered from source; re-run `cargo run --release -p snapshot-gen` and build again",
            recorded.trim(),
            build_id
        ),
        Err(_) => println!(
            "cargo:warning=the standard library snapshot records no compiler id — re-run `cargo run --release -p snapshot-gen` and build again"
        ),
    }

    if bytes.len() > 8 {
        println!(
            "cargo:warning=embedding standard library snapshot ({} KB)",
            bytes.len() / 1024
        );
    }
    std::fs::write(&dest, bytes).expect("failed to stage the snapshot");
}

/// The standard library's source files, staged so the crate embeds them: the
/// lowered library the binary carries is checked against these sources and is
/// read through paths into them, so a binary installed on its own needs them.
/// The format is read by `compilation::embedded_stdlib`:
/// `RZSS | u32 count | [u32 path_len | path | u32 data_len | data]*`.
fn stage_stdlib_sources() {
    let out_dir = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR is set by cargo"));
    let root =
        PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR is set"))
            .join("haxe-std");
    let mut files = Vec::new();
    collect_sources(&root, &root, &mut files);
    files.sort();
    let mut bytes = b"RZSS".to_vec();
    bytes.extend_from_slice(&(files.len() as u32).to_le_bytes());
    for (path, data) in &files {
        bytes.extend_from_slice(&(path.len() as u32).to_le_bytes());
        bytes.extend_from_slice(path.as_bytes());
        bytes.extend_from_slice(&(data.len() as u32).to_le_bytes());
        bytes.extend_from_slice(data);
    }
    std::fs::write(out_dir.join("stdlib_sources.bin"), bytes)
        .expect("failed to stage the standard library sources");
}

/// Every regular file under `dir`, as `(path relative to root, bytes)`. Hidden
/// entries and links are left out.
fn collect_sources(root: &Path, dir: &Path, out: &mut Vec<(String, Vec<u8>)>) {
    let Ok(read) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in read.flatten() {
        if entry.file_name().to_string_lossy().starts_with('.') {
            continue;
        }
        let path = entry.path();
        let Ok(kind) = entry.file_type() else {
            continue;
        };
        if kind.is_dir() {
            collect_sources(root, &path, out);
        } else if kind.is_file() {
            let relative = path
                .strip_prefix(root)
                .expect("a file under the root")
                .components()
                .map(|part| part.as_os_str().to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join("/");
            let data = std::fs::read(&path).expect("a standard library source is readable");
            out.push((relative, data));
        }
    }
}

/// Where the archive lives, resolved from the manifest directory because a
/// build script's working directory is its own crate, not the workspace.
fn snapshot_path() -> PathBuf {
    let manifest =
        PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR is set"));
    manifest
        .parent()
        .expect("the compiler crate sits inside the workspace")
        .join("target/stdlib_snapshot.bin")
}

/// `RZSN` followed by a zero entry count — see `compiler::ir::snapshot`.
fn empty_snapshot() -> Vec<u8> {
    let mut bytes = b"RZSN".to_vec();
    bytes.extend_from_slice(&0u32.to_le_bytes());
    bytes
}

/// Entry count of an archive, or zero if it is not one. This reads the header
/// `ir::snapshot::index` reads, spelled out again because a build script cannot
/// depend on the crate it builds.
fn snapshot_module_count(bytes: &[u8]) -> u32 {
    if bytes.len() < 8 || &bytes[..4] != b"RZSN" {
        return 0;
    }
    u32::from_le_bytes(bytes[4..8].try_into().expect("8 bytes checked above"))
}

/// Reserve for the parse below. A recursive-descent parser's stack depth
/// follows how deeply the source nests, and the standard library has
/// expressions deep enough to exceed the 1 MB a thread gets by default on
/// Windows — where it shows up as the build script exiting with
/// STATUS_STACK_OVERFLOW rather than as a parse error.
const MANIFEST_PARSE_STACK: usize = 32 * 1024 * 1024;

fn generate_stdlib_manifest() {
    let out_dir = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR is set by cargo"));
    let stdlib_root = PathBuf::from("haxe-std");

    // Parse on a thread with a stack sized for it, rather than on whichever
    // stack the host happened to give the build script.
    let root = stdlib_root.clone();
    let modules = std::thread::Builder::new()
        .stack_size(MANIFEST_PARSE_STACK)
        .spawn(move || bsym::build_manifest(&root))
        .expect("failed to spawn the manifest parse")
        .join()
        .expect("the stdlib manifest parse panicked");
    if modules.is_empty() {
        panic!(
            "no stdlib declarations found under {}; the embedded manifest would be empty",
            stdlib_root.display()
        );
    }

    if let Err(e) = bsym::save_symbol_manifest(out_dir.join("stdlib.bsym"), modules) {
        panic!("failed to write the stdlib symbol manifest: {e}");
    }
}

/// Collect the preprocessor flags the standard library actually tests, into
/// `OUT_DIR/stdlib_defines.rs`.
///
/// A define reaches a module only through `#if`/`#elseif`, so a flag the
/// library never names cannot change what it lowers to. Recording the ones it
/// does name lets the library's cache key ignore the rest — without that, a
/// flag from somewhere else entirely (a loaded plugin contributes one per
/// plugin) moves the key and the library is lowered again from source.
fn generate_stdlib_defines() {
    let out_dir = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR is set by cargo"));
    let mut names = std::collections::BTreeSet::new();
    collect_condition_idents(&PathBuf::from("haxe-std"), &mut names);
    if names.is_empty() {
        panic!("no #if conditions found under haxe-std; the define set would be empty");
    }

    let mut out = String::from(
        "/// Preprocessor flags named by a `#if`/`#elseif` anywhere in the standard\n\
         /// library. Generated from `haxe-std` by `build.rs`.\n\
         pub static STDLIB_OBSERVED_DEFINES: &[&str] = &[\n",
    );
    for name in &names {
        out.push_str(&format!("    {name:?},\n"));
    }
    out.push_str("];\n");
    std::fs::write(out_dir.join("stdlib_defines.rs"), out)
        .expect("failed to write the stdlib define set");
}

/// Walk `.hx` sources and record every identifier appearing in a conditional
/// directive, so `#if (cpp && !cppia)` contributes both names.
fn collect_condition_idents(dir: &Path, names: &mut std::collections::BTreeSet<String>) {
    let Ok(read) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in read.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_condition_idents(&path, names);
            continue;
        }
        if path.extension().is_some_and(|e| e == "hx")
            && let Ok(source) = std::fs::read_to_string(&path)
        {
            for line in source.lines() {
                let trimmed = line.trim_start();
                let condition = trimmed
                    .strip_prefix("#if")
                    .or_else(|| trimmed.strip_prefix("#elseif"));
                let Some(condition) = condition else { continue };
                // Only a directive: `#ifdef`-style run-ons are not one.
                if condition
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_alphanumeric() || c == '_')
                {
                    continue;
                }
                for ident in condition_idents(condition) {
                    names.insert(ident);
                }
            }
        }
    }
}

/// Identifiers in the condition that opens a conditional directive.
///
/// The condition is either one identifier or a parenthesised expression, and
/// guarded code may follow it on the same line (`#if cpp trace("x"); #end`), so
/// the scan stops at the end of the condition rather than the end of the line.
fn condition_idents(condition: &str) -> Vec<String> {
    let rest = condition.trim_start_matches([' ', '\t']);
    let expression = if rest.starts_with('(') {
        let mut depth = 0usize;
        let mut end = rest.len();
        for (index, ch) in rest.char_indices() {
            match ch {
                '(' => depth += 1,
                ')' => {
                    depth -= 1;
                    if depth == 0 {
                        end = index + 1;
                        break;
                    }
                }
                _ => {}
            }
        }
        &rest[..end]
    } else {
        let start = rest.trim_start_matches('!');
        let end = start
            .find(|c: char| !c.is_alphanumeric() && c != '_')
            .unwrap_or(start.len());
        &start[..end]
    };

    expression
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|s| !s.is_empty())
        .filter(|s| !s.chars().next().is_some_and(|c| c.is_ascii_digit()))
        .map(|s| s.to_string())
        .collect()
}

fn cache_build_id() -> String {
    let mut hash = Fnv64::new();
    hash.write_str(CACHE_ABI_VERSION);
    hash.write_str(env!("CARGO_PKG_VERSION"));

    // Target shape only. A cache entry holds MIR and type information, all of
    // it produced before a backend is chosen, so which backends a build links
    // does not change what a module lowers to — and including them would give
    // the same front end two identities, so artifacts produced by a
    // backend-free build of this crate could not be read by one that links a
    // backend.
    for key in [
        "CARGO_CFG_TARGET_ARCH",
        "CARGO_CFG_TARGET_OS",
        "CARGO_CFG_TARGET_ENV",
        "CARGO_CFG_TARGET_POINTER_WIDTH",
    ] {
        hash.write_str(key);
        hash.write_str(&std::env::var(key).unwrap_or_default());
    }

    for path in [
        PathBuf::from("Cargo.toml"),
        PathBuf::from("../Cargo.lock"),
        PathBuf::from("../parser/Cargo.toml"),
        PathBuf::from("../diagnostics/Cargo.toml"),
        PathBuf::from("bsym/Cargo.toml"),
    ] {
        hash_path(&path, &mut hash);
    }

    for dir in [
        PathBuf::from("src"),
        PathBuf::from("haxe-std"),
        PathBuf::from("../parser/src"),
        PathBuf::from("../diagnostics/src"),
        PathBuf::from("bsym/src"),
    ] {
        hash_tree(&dir, &mut hash);
    }

    format!("{:016x}", hash.finish())
}

fn hash_tree(root: &Path, hash: &mut Fnv64) {
    let mut files = Vec::new();
    collect_files(root, &mut files);
    files.sort();
    for file in files {
        hash_path(&file, hash);
    }
}

fn collect_files(path: &Path, files: &mut Vec<PathBuf>) {
    let Ok(meta) = std::fs::metadata(path) else {
        return;
    };
    if meta.is_file() {
        files.push(path.to_path_buf());
        return;
    }
    if !meta.is_dir() {
        return;
    }

    let Ok(entries) = std::fs::read_dir(path) else {
        return;
    };
    for entry in entries.flatten() {
        collect_files(&entry.path(), files);
    }
}

fn hash_path(path: &Path, hash: &mut Fnv64) {
    let display = path.to_string_lossy();
    hash.write_str(&display);
    match std::fs::read(path) {
        Ok(bytes) => {
            hash.write_str("file");
            hash.write(&bytes);
            hash.write(&[0]);
        }
        Err(_) => hash.write_str("missing"),
    }
}

fn build_llvm21_const_compat() {
    println!("cargo:rerun-if-changed=src/llvm21_const_compat.cpp");

    let include_dir = std::env::var("LLVM_SYS_211_PREFIX")
        .ok()
        .or_else(|| std::env::var("LLVM_SYS_PREFIX").ok())
        .map(|prefix| std::path::PathBuf::from(prefix).join("include"))
        .filter(|path| path.exists())
        .or_else(|| llvm_config_arg("--includedir"))
        .or_else(|| {
            let path = std::path::PathBuf::from("/opt/homebrew/opt/llvm/include");
            path.exists().then_some(path)
        });

    let Some(include_dir) = include_dir else {
        // Let llvm-sys emit the real configuration error later; this shim is
        // only needed once LLVM headers are discoverable.
        return;
    };

    cc::Build::new()
        .cpp(true)
        // `std` rather than a raw flag: LLVM 21's headers are C++17, and MSVC
        // spells the dialect `/std:c++17`. Passing the GCC spelling alone left
        // cl.exe defaulting to C++14 -- `flag_if_supported` drops what the
        // compiler rejects, so the headers failed on inline variables, nested
        // namespaces and `auto` template parameters instead of on a bad flag.
        .std("c++17")
        .include(include_dir)
        .file("src/llvm21_const_compat.cpp")
        .compile("rayzor_llvm21_const_compat");
}

fn llvm_config_arg(arg: &str) -> Option<std::path::PathBuf> {
    let output = std::process::Command::new("llvm-config")
        .arg(arg)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let path = String::from_utf8(output.stdout).ok()?;
    let path = std::path::PathBuf::from(path.trim());
    path.exists().then_some(path)
}
