//! Lower the standard library and write the archive the CLI embeds.
//!
//! Compiling a program means lowering whatever part of the standard library it
//! reaches, and that work is the same for every program. Doing it here, and
//! saving the compiler's state afterwards, means no program pays for it.
//!
//! This is a normal workspace binary rather than a build script: the compiler
//! depends on the runtime, and pulling that into a build script's host graph
//! collides with the same crate in the target graph.

use compiler::compilation::{CompilationConfig, CompilationUnit, plain_canonical};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::{Command, ExitCode};

/// A run selects one of these by the tier it compiles for, so the archive
/// carries all three.
const TIERS: [&str; 3] = ["jit", "llvm", "interp"];

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let first = args.next();
    if first.as_deref() == Some("--tier") {
        return capture(args.next(), args.next());
    }
    let out = first.map_or_else(
        || PathBuf::from("target/stdlib_snapshot.bin"),
        PathBuf::from,
    );

    let staging = std::env::temp_dir().join(format!("rayzor-snapshot-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&staging);
    if let Err(error) = std::fs::create_dir_all(&staging) {
        eprintln!("{}: {error}", staging.display());
        return ExitCode::FAILURE;
    }

    // Each tier is lowered in its own process: lowering advances process-wide
    // counters and tables that the saved state must start from clean.
    let mut entries = BTreeMap::new();
    for tier in TIERS {
        let file = staging.join(tier);
        let status = std::env::current_exe().and_then(|exe| {
            Command::new(exe)
                .arg("--tier")
                .arg(tier)
                .arg(&file)
                .status()
        });
        let captured = status
            .ok()
            .filter(|status| status.success())
            .and_then(|_| std::fs::read(&file).ok())
            .and_then(|bytes| postcard::from_bytes::<(String, Vec<u8>)>(&bytes).ok());
        let Some((key, state)) = captured else {
            eprintln!("the library state for the {tier} tier was not captured");
            return ExitCode::FAILURE;
        };
        entries.insert(key, state);
    }

    let archive = compiler::ir::snapshot::encode(&entries);
    if let Some(parent) = out.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Err(error) = std::fs::write(&out, &archive) {
        eprintln!("{}: {error}", out.display());
        return ExitCode::FAILURE;
    }
    // The compiler that produced the archive. A state is only valid for a
    // compiler with the same id, so the build records it beside the archive
    // and warns when the two have drifted apart.
    if let Err(error) = std::fs::write(out.with_extension("build-id"), compiler::BUILD_ID) {
        eprintln!("{}: {error}", out.display());
        return ExitCode::FAILURE;
    }
    let _ = std::fs::remove_dir_all(&staging);

    println!(
        "{} library states, {} KB -> {}",
        entries.len(),
        archive.len() / 1024,
        out.display()
    );
    ExitCode::SUCCESS
}

fn capture(tier: Option<String>, out: Option<String>) -> ExitCode {
    let (Some(tier), Some(out)) = (tier, out) else {
        eprintln!("usage: snapshot-gen --tier <tier> <file>");
        return ExitCode::FAILURE;
    };
    let mut config = CompilationConfig {
        extra_defines: vec![tier],
        enable_cache: false,
        ..Default::default()
    };
    config.pipeline_config = config.pipeline_config.skip_analysis();
    // Sources are named under the root the saved state is relocated from.
    config.stdlib_paths = config
        .stdlib_paths
        .iter()
        .filter_map(|path| plain_canonical(path))
        .collect();
    let mut unit = CompilationUnit::new(config);
    let state = unit
        .load_stdlib()
        .and_then(|()| unit.capture_library_state());
    match state.and_then(|state| postcard::to_allocvec(&state).map_err(|e| e.to_string())) {
        Ok(bytes) => match std::fs::write(&out, bytes) {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("{out}: {error}");
                ExitCode::FAILURE
            }
        },
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
