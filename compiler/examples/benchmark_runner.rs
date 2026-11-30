#![allow(
    unused_imports,
    unused_variables,
    dead_code,
    unreachable_patterns,
    unused_mut,
    unused_assignments,
    unused_parens
)]
#![allow(
    clippy::single_component_path_imports,
    clippy::for_kv_map,
    clippy::explicit_auto_deref
)]
#![allow(
    clippy::println_empty_string,
    clippy::len_zero,
    clippy::useless_vec,
    clippy::field_reassign_with_default
)]
#![allow(
    clippy::needless_borrow,
    clippy::redundant_closure,
    clippy::bool_assert_comparison
)]
#![allow(
    clippy::empty_line_after_doc_comments,
    clippy::useless_format,
    clippy::clone_on_copy
)]
#![allow(
    clippy::enum_variant_names,
    clippy::manual_is_variant_and,
    clippy::unnecessary_map_or
)]
//! Rayzor Benchmark Suite Runner
//!
//! Compares Rayzor execution modes against each other and external targets.
//!
//! Usage:
//!   cargo run --release --package compiler --example benchmark_runner
//!   cargo run --release --package compiler --example benchmark_runner -- mandelbrot
//!   cargo run --release --package compiler --example benchmark_runner -- --json
//!   cargo run --release --package compiler --example benchmark_runner -- fibonacci --disable-trace

use compiler::codegen::CraneliftBackend;
use compiler::codegen::InterpValue;
use compiler::codegen::tiered_backend::{TierPreset, TieredBackend, TieredConfig};
use compiler::compilation::{CompilationConfig, CompilationUnit};
use compiler::ir::optimization::{OptimizationLevel, PassManager, strip_stack_trace_updates};
use compiler::ir::tree_shake;
use compiler::ir::{IrFunctionId, IrModule, RayzorBundle, load_bundle};

use clap::Parser;
#[cfg(feature = "llvm-backend")]
use compiler::codegen::LLVMJitBackend;
#[cfg(feature = "llvm-backend")]
use compiler::codegen::init_llvm_once;
#[cfg(feature = "llvm-backend")]
use compiler::codegen::reset_llvm_global_state;
#[cfg(feature = "llvm-backend")]
use inkwell::context::Context;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

/// Rayzor Benchmark Suite Runner
///
/// Compares Rayzor execution modes against each other and external targets.
#[derive(Parser)]
#[command(name = "benchmark_runner")]
struct Cli {
    /// Benchmark to run (e.g. nbody, deltablue, fannkuchredux). Runs all if omitted.
    benchmark: Option<String>,

    /// Comma-separated list of targets (e.g. rayzor-cranelift,rayzor-gcc,haxe-cpp)
    #[arg(short, long, value_delimiter = ',')]
    targets: Option<Vec<String>>,

    /// Output results as JSON
    #[arg(long)]
    json: bool,

    /// Fail the run if any selected target, result write, or chart generation fails
    #[arg(long)]
    strict: bool,

    /// Disable trace output for Rayzor targets
    #[arg(long)]
    disable_trace: bool,

    /// List available benchmarks and targets, then exit
    #[arg(long)]
    list: bool,

    /// Internal: run exactly one target and print its result as JSON, then
    /// exit. The parent uses this to give every target a fresh address space —
    /// see the target loop in `main`.
    #[arg(long, hide = true)]
    single_target: Option<String>,

    /// Regenerate the chart from the results file on disk without running any
    /// benchmark. With one kernel per CI runner, each runner's chart covers
    /// only its own kernel; the collect step merges the results and then calls
    /// this to draw a chart of all of them.
    #[arg(long)]
    charts_only: bool,
}

const WARMUP_RUNS: usize = 15; // Increased to ensure LLVM promotion during warmup
const BENCH_RUNS: usize = 10;
/// Ceiling on the iterations spent waiting for a background tier promotion.
/// Generous: it only runs until the promotion is observed.
const TIER_PROMOTION_ITERATION_LIMIT: usize = 200;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct BenchmarkResult {
    name: String,
    target: String,
    compile_time_ms: f64,
    runtime_ms: f64,
    total_time_ms: f64,
    iterations: u32,
    /// Spread of the measured runs behind `runtime_ms`. A median on its own
    /// cannot distinguish a noisy machine from a real change, which is what
    /// makes a run-to-run comparison across CI unreadable.
    #[serde(default)]
    runtime_min_ms: f64,
    #[serde(default)]
    runtime_max_ms: f64,
    /// The first build on a machine with nothing cached: no compiler state
    /// or artifact cache for Rayzor, no compilation server or hxcpp object
    /// cache for Haxe. Zero in results from before it was measured.
    #[serde(default)]
    cold_compile_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct BenchmarkSuite {
    date: String,
    #[serde(default)]
    system_info: Option<SystemInfo>,
    benchmarks: Vec<BenchmarkResults>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SystemInfo {
    os: String,
    arch: String,
    cpu_cores: usize,
    ram_mb: u64,
    hostname: String,
    /// The CPU this ran on. Hosted CI pools mix processor models, so without
    /// it two runs of the same commit are not known to be comparable.
    #[serde(default)]
    cpu_model: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct BenchmarkResults {
    name: String,
    results: Vec<BenchmarkResult>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Target {
    RayzorInterpreter,
    RayzorCranelift,
    RayzorTiered,
    RayzorPrecompiled,       // .rzb pre-bundled MIR (skips parse/lower, still JITs)
    RayzorPrecompiledTiered, // .rzb pre-bundled MIR + tiered warmup + LLVM
    #[cfg(feature = "llvm-backend")]
    RayzorLLVM,
    HaxeInterp,    // haxe --interp
    HaxeHashLink,  // haxe -hl → hl
    HaxeHashLinkC, // haxe -hl → hlc (compile to C → gcc native)
    Ash,           // haxe -hl → ash (HashLink bytecode, hybrid JIT)
    AshAot,        // haxe -hl → ash --build (LLVM native executable)
    HaxeCpp,       // haxe -cpp → compiled binary
    HaxeJvm,       // haxe -java → JVM bytecode
    #[cfg(feature = "llvm-backend")]
    RayzorAOT, // AOT compile via LLVM → native executable
    RayzorGCC,     // AOT compile via C backend → gcc → native executable
}

impl Target {
    fn name(&self) -> &'static str {
        match self {
            Target::RayzorInterpreter => "rayzor-interpreter",
            Target::RayzorCranelift => "rayzor-cranelift",
            Target::RayzorTiered => "rayzor-tiered",
            Target::RayzorPrecompiled => "rayzor-precompiled",
            Target::RayzorPrecompiledTiered => "rayzor-precompiled-tiered",
            #[cfg(feature = "llvm-backend")]
            Target::RayzorLLVM => "rayzor-llvm",
            Target::HaxeInterp => "haxe-interp",
            Target::HaxeHashLink => "haxe-hashlink",
            Target::HaxeHashLinkC => "haxe-hashlink-c",
            Target::Ash => "ash",
            Target::AshAot => "ash-aot",
            Target::HaxeCpp => "haxe-cpp",
            Target::HaxeJvm => "haxe-jvm",
            #[cfg(feature = "llvm-backend")]
            Target::RayzorAOT => "rayzor-aot",
            Target::RayzorGCC => "rayzor-gcc",
        }
    }

    fn description(&self) -> &'static str {
        match self {
            Target::RayzorInterpreter => "MIR Interpreter (instant startup)",
            Target::RayzorCranelift => "Cranelift JIT (compile from source)",
            Target::RayzorTiered => "Tiered (source -> interpreter -> LLVM)",
            Target::RayzorPrecompiled => "Pre-bundled MIR + JIT (skip parsing)",
            Target::RayzorPrecompiledTiered => "Pre-bundled MIR + interpreter -> LLVM",
            #[cfg(feature = "llvm-backend")]
            Target::RayzorLLVM => "LLVM JIT (-O3, maximum optimization)",
            Target::HaxeInterp => "Haxe --interp (eval interpreter)",
            Target::HaxeHashLink => "Haxe HashLink JIT",
            Target::HaxeHashLinkC => "Haxe HashLink/C (native via gcc)",
            Target::Ash => "Ash (HashLink bytecode, hybrid JIT)",
            Target::AshAot => "Ash AOT (HashLink bytecode -> native via LLVM)",
            Target::HaxeCpp => "Haxe C++ (hxcpp)",
            Target::HaxeJvm => "Haxe JVM (java bytecode)",
            #[cfg(feature = "llvm-backend")]
            Target::RayzorAOT => "Rayzor AOT (LLVM native executable)",
            Target::RayzorGCC => "Rayzor GCC (C backend → gcc native)",
        }
    }

    fn is_haxe(&self) -> bool {
        matches!(
            self,
            Target::HaxeInterp
                | Target::HaxeHashLink
                | Target::HaxeHashLinkC
                | Target::Ash
                | Target::AshAot
                | Target::HaxeCpp
                | Target::HaxeJvm
        )
    }
}

struct Benchmark {
    name: String,
    source: String,
}

/// Let a measurement run pick a different top-tier threshold.
///
/// The preset is where this belongs, and it is the preset's field that gets
/// set: measuring what promotion costs and returns means running the same
/// build with a different config, not a different code path inside the tier
/// engine that no config can see.
fn apply_threshold_override(config: &mut TieredConfig) {
    if let Some(threshold) = std::env::var("RAYZOR_BLAZING_THRESHOLD")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
    {
        config.profile_config.blazing_threshold = threshold;
    }
}

fn get_runtime_symbols() -> Vec<(&'static str, *const u8)> {
    let plugin = rayzor_runtime::plugin_impl::get_plugin();
    let symbols = plugin.runtime_symbols();
    symbols.iter().map(|(n, p)| (*n, *p)).collect()
}

fn load_benchmark(name: &str) -> Option<Benchmark> {
    let base_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("benchmarks/src");
    let file_path = base_path.join(format!("{}.hx", name));

    if file_path.exists() {
        let source = fs::read_to_string(&file_path).ok()?;
        Some(Benchmark {
            name: name.to_string(),
            source,
        })
    } else {
        None
    }
}

/// Check if a usable precompiled .rzb bundle exists for this benchmark.
///
/// A bundle older than its source or than the compiler that has to load it is
/// refused rather than measured. These are checked-in artifacts that nothing
/// regenerates, and a stale one does not fail -- it silently reports the old
/// build's numbers. An 8-day-old mandelbrot bundle measured 4247ms against
/// 327ms for the same code rebuilt, which reads as a 13x regression that does
/// not exist.
fn has_precompiled_bundle(name: &str) -> bool {
    // CI regenerates every bundle from source in the same workflow, but the
    // artifact round-trip does not preserve mtimes, so the freshness check
    // below would compare arbitrary timestamps and skip the targets it is
    // meant to protect.
    if std::env::var_os("RAYZOR_BENCH_BUNDLES_ARE_FRESH").is_some() {
        return get_precompiled_path(name).exists();
    }
    let bundle = get_precompiled_path(name);
    let Ok(bundle_time) = bundle.metadata().and_then(|m| m.modified()) else {
        return false;
    };

    let source = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("benchmarks/src")
        .join(format!("{}.hx", name));
    let mut newer_than_bundle: Vec<String> = Vec::new();
    for dep in [source, std::env::current_exe().unwrap_or_default()] {
        if let Ok(t) = dep.metadata().and_then(|m| m.modified())
            && t > bundle_time
        {
            newer_than_bundle.push(dep.display().to_string());
        }
    }

    if !newer_than_bundle.is_empty() {
        eprintln!(
            "  ! {}.rzb is older than {} — skipping the precompiled targets.\n                 Regenerate: rayzor bundle compiler/benchmarks/src/{}.hx -o              compiler/benchmarks/precompiled/{}.rzb --no-cache",
            name,
            newer_than_bundle.join(" and "),
            name,
            name
        );
        return false;
    }
    true
}

/// Get the path to the precompiled .rzb bundle
fn get_precompiled_path(name: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("benchmarks/precompiled")
        .join(format!("{}.rzb", name))
}

/// Precompiled benchmark state - load once, run many iterations
struct PrecompiledState {
    backend: CraneliftBackend,
    main_module: std::sync::Arc<IrModule>,
    load_time: Duration,
}

/// Setup precompiled benchmark: load .rzb bundle and JIT compile once
fn setup_precompiled_benchmark(
    name: &str,
    symbols: &[(&str, *const u8)],
) -> Result<PrecompiledState, String> {
    let bundle_path = get_precompiled_path(name);

    let load_start = Instant::now();

    let bundle = load_bundle(&bundle_path).map_err(|e| format!("load bundle: {:?}", e))?;

    let mut backend =
        CraneliftBackend::with_symbols(symbols).map_err(|e| format!("backend: {}", e))?;

    // Load ALL modules from bundle (MIR already optimized at bundle creation time)
    for module in bundle.modules() {
        backend
            .compile_module(&std::sync::Arc::new(module.clone()))
            .map_err(|e| format!("load module: {}", e))?;
    }

    let load_time = load_start.elapsed();

    // Use the last module (same order as the old per-iteration approach)
    let main_module = bundle
        .modules()
        .last()
        .ok_or_else(|| "No modules in bundle".to_string())?;

    Ok(PrecompiledState {
        backend,
        main_module: std::sync::Arc::new(main_module.clone()),
        load_time,
    })
}

/// Run one iteration of a precompiled benchmark
fn run_precompiled_iteration(state: &mut PrecompiledState) -> Result<Duration, String> {
    let exec_start = Instant::now();
    state
        .backend
        .call_main(&state.main_module)
        .map_err(|e| format!("exec: {}", e))?;
    Ok(exec_start.elapsed())
}

/// Precompiled-tiered benchmark state - loads from .rzb then warms up through tiers
struct PrecompiledTieredState {
    backend: TieredBackend,
    main_id: IrFunctionId,
    load_time: Duration,
}

/// Setup precompiled-tiered benchmark: load .rzb bundle then warm up with tier promotion
fn setup_precompiled_tiered_benchmark(
    name: &str,
    symbols: &[(&str, *const u8)],
) -> Result<PrecompiledTieredState, String> {
    let bundle_path = get_precompiled_path(name);
    let load_start = Instant::now();

    let bundle = load_bundle(&bundle_path).map_err(|e| format!("load bundle: {:?}", e))?;

    // Get entry function ID
    let main_id = bundle
        .entry_function_id()
        .ok_or("No entry function ID in bundle")?;

    // As the source-tiered target: start interpreted, Cranelift then LLVM.
    let mut config = TierPreset::Benchmark.to_config();
    apply_threshold_override(&mut config);

    let mut backend =
        TieredBackend::with_symbols(config, symbols).map_err(|e| format!("backend: {}", e))?;
    backend.set_llvm_top_tier(true);

    // Load ALL modules from bundle
    for module in bundle.modules() {
        backend
            .compile_module(module.clone())
            .map_err(|e| format!("load module: {}", e))?;
    }

    let load_time = load_start.elapsed();

    Ok(PrecompiledTieredState {
        backend,
        main_id,
        load_time,
    })
}

fn run_precompiled_tiered_iteration(
    state: &mut PrecompiledTieredState,
) -> Result<Duration, String> {
    let exec_start = Instant::now();
    state
        .backend
        .reset_loaded_modules_for_run()
        .map_err(|e| format!("startup: {}", e))?;
    state
        .backend
        .execute_function(state.main_id, vec![])
        .map_err(|e| format!("exec: {}", e))?;
    Ok(exec_start.elapsed())
}

fn list_benchmarks() -> Vec<String> {
    let base_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("benchmarks/src");
    let mut benchmarks = Vec::new();

    if let Ok(entries) = fs::read_dir(&base_path) {
        for entry in entries.flatten() {
            if let Some(name) = entry.path().file_stem()
                && entry.path().extension().map_or(false, |e| e == "hx")
            {
                benchmarks.push(name.to_string_lossy().to_string());
            }
        }
    }

    benchmarks.sort();
    benchmarks
}

fn find_benchmark_entry(modules: &[IrModule]) -> Option<(String, String)> {
    for module in modules.iter().rev() {
        for func in module.functions.values() {
            if func.name == "main" || func.name.ends_with("_main") {
                return Some((module.name.clone(), func.name.clone()));
            }
        }
    }
    None
}

/// Prepare the same self-contained program unit as `rayzor run`: select the
/// final merged module, remove unreachable stdlib code, then resolve wrapper
/// stubs before optimization and codegen.
fn prepare_benchmark_modules(mut mir_modules: Vec<IrModule>) -> Result<Vec<IrModule>, String> {
    let mut modules = vec![mir_modules.pop().ok_or("No MIR modules")?];
    if let Some(entry) = find_benchmark_entry(&modules) {
        tree_shake::tree_shake_bundle(&mut modules, &entry.0, &entry.1);
    }
    for module in &mut modules {
        module.link_selfcontained_wrapper_stubs();
    }
    Ok(modules)
}

fn run_benchmark_cranelift(
    bench: &Benchmark,
    symbols: &[(&str, *const u8)],
) -> Result<(Duration, Duration), String> {
    // Compile
    // Setup, not compilation: constructing the unit and registering the
    // standard library's symbols is the same work for every program and
    // belongs to the phase that prepares the compiler, not to compiling this
    // source. The clock starts after it.
    let mut unit = new_unit(config_for_tier("jit"))?;

    let compile_start = Instant::now();
    unit.add_file(&bench.source, &format!("{}.hx", bench.name))
        .map_err(|e| format!("parse: {}", e))?;
    unit.lower_to_tast().map_err(|e| format!("tast: {:?}", e))?;
    unit.finalize_mir_references();

    let mut modules = prepare_benchmark_modules(unit.take_mir_modules())?;

    // Apply MIR optimizations (O2) for fair comparison with tiered backend
    let mut pass_manager = PassManager::for_level(OptimizationLevel::O2);
    for module in &mut modules {
        let _ = pass_manager.run(module);
        let _ = strip_stack_trace_updates(module);
    }

    let mut backend =
        CraneliftBackend::with_symbols(symbols).map_err(|e| format!("backend: {}", e))?;

    for module in &modules {
        backend
            .compile_module(module)
            .map_err(|e| format!("compile: {}", e))?;
    }

    let compile_time = compile_start.elapsed();

    // Execute
    let exec_start = Instant::now();
    for module in modules.iter().rev() {
        if backend.call_main(module).is_ok() {
            break;
        }
    }
    let exec_time = exec_start.elapsed();

    Ok((compile_time, exec_time))
}

fn run_benchmark_interpreter(
    bench: &Benchmark,
    symbols: &[(&str, *const u8)],
) -> Result<(Duration, Duration), String> {
    // Compile (to MIR only)
    // Setup, not compilation: constructing the unit and registering the
    // standard library's symbols is the same work for every program and
    // belongs to the phase that prepares the compiler, not to compiling this
    // source. The clock starts after it.
    let mut unit = new_unit(config_for_tier("interp"))?;

    let compile_start = Instant::now();
    unit.add_file(&bench.source, &format!("{}.hx", bench.name))
        .map_err(|e| format!("parse: {}", e))?;
    unit.lower_to_tast().map_err(|e| format!("tast: {:?}", e))?;
    unit.finalize_mir_references();

    let mir_modules = unit.get_mir_modules();

    // Use Embedded preset - interpreter only, never promotes to JIT
    // This measures pure MIR interpreter performance
    let config = TierPreset::Embedded.to_config();

    let mut backend =
        TieredBackend::with_symbols(config, symbols).map_err(|e| format!("backend: {}", e))?;

    // Load all modules so interpreter mode sees the same code graph as JIT modes.
    for module in &mir_modules {
        backend
            .compile_module((**module).clone())
            .map_err(|e| format!("load: {}", e))?;
    }

    // Find main module
    let main_module = mir_modules
        .iter()
        .rev()
        .find(|m| {
            m.functions
                .values()
                .any(|f| f.name.ends_with("_main") || f.name == "main")
        })
        .ok_or("No main module")?;

    let main_id = main_module
        .functions
        .iter()
        .find(|(_, f)| f.name.ends_with("_main") || f.name == "main")
        .map(|(id, _)| *id)
        .ok_or("No main function")?;

    let compile_time = compile_start.elapsed();

    // Execute
    let exec_start = Instant::now();
    backend
        .execute_function(main_id, vec![])
        .map_err(|e| format!("exec: {}", e))?;
    let exec_time = exec_start.elapsed();

    Ok((compile_time, exec_time))
}

/// Tiered benchmark state - persisted across iterations to allow JIT promotion
struct TieredBenchmarkState {
    backend: TieredBackend,
    main_id: IrFunctionId,
    compile_time: Duration,
}

/// fibonacci measures call cost: every engine makes the calls it is written
/// to make, with no reuse of a repeated pure call.
fn set_call_cost_flags(bench_name: &str) {
    let call_cost = bench_name == "fibonacci";
    for flag in ["RAYZOR_NO_PURE_REUSE", "ASH_NO_PURE_CSE"] {
        // SAFETY: called before any target process or thread is started.
        unsafe {
            if call_cost {
                std::env::set_var(flag, "1");
            } else {
                std::env::remove_var(flag);
            }
        }
    }
}

/// Per-benchmark repetition counts: (warmup, timed).
///
/// An allocation kernel's whole working set currently leaks per iteration --
/// objects held in other objects' fields are never freed (the composition
/// leak; scripts/check_composition_leak.sh exits 1 at HEAD) -- so running it
/// warmup+timed times IN ONE PROCESS multiplies the leak by the rep count.
/// binarytrees at the default 15+10 is ~2.4 GB x 25 = far past a 16 GB CI
/// runner: the job died at SIGTERM 31 seconds into its first lane and took
/// every other lane's numbers with it. Three reps bound the peak at ~7 GB and
/// still give a median. Restore the defaults when transitive drop lands.
fn reps_for(name: &str) -> (usize, usize) {
    match name {
        "binarytrees" => (0, 3),
        // ~350 MB of strings and map entries per run, not freed between runs.
        "knucleotide" => (1, 5),
        _ => (WARMUP_RUNS, BENCH_RUNS),
    }
}

/// Heavy benchmarks that should skip standalone interpreter target.
/// fibonacci and deltablue are too slow for interpreter; mandelbrot
/// and nbody are compute-heavy. Tiered mode still uses the interpreter
/// for initial warmup before JIT promotion.
fn is_heavy_benchmark(name: &str) -> bool {
    matches!(
        name,
        "mandelbrot"
            | "nbody"
            | "fibonacci"
            | "deltablue"
            | "binarytrees"
            | "fannkuchredux"
            | "spectralnorm"
            | "fasta"
            | "knucleotide"
            | "revcomp"
            | "pidigits"
            | "regexredux"
    )
}

fn setup_tiered_benchmark(
    bench: &Benchmark,
    symbols: &[(&str, *const u8)],
) -> Result<TieredBenchmarkState, String> {
    // Setup, not compilation: constructing the unit and registering the
    // standard library's symbols is the same work for every program and
    // belongs to the phase that prepares the compiler, not to compiling this
    // source. The clock starts after it.
    // Use fast() for lazy stdlib - avoids trace resolution issues
    let mut unit = new_unit(config_for_tier("jit"))?;

    let compile_start = Instant::now();
    unit.add_file(&bench.source, &format!("{}.hx", bench.name))
        .map_err(|e| format!("parse: {}", e))?;
    unit.lower_to_tast().map_err(|e| format!("tast: {:?}", e))?;
    unit.finalize_mir_references();

    let mut mir_modules: Vec<std::sync::Arc<IrModule>> =
        prepare_benchmark_modules(unit.take_mir_modules())?
            .into_iter()
            .map(std::sync::Arc::new)
            .collect();

    // As `rayzor run` starts interpreted: the startup pipeline before the
    // program runs, the rest of O2 when it first compiles natively.
    let mut pass_manager = PassManager::startup();
    for module in &mut mir_modules {
        let module_mut = std::sync::Arc::make_mut(module);
        let _ = pass_manager.run(module_mut);
        let _ = strip_stack_trace_updates(module_mut);
    }

    // The Benchmark preset starts interpreted, as `rayzor run` does, and
    // promotes on heat with thresholds that fit the warmup budget. Beadie's
    // broker compiles the LLVM tier in the background and the runner waits
    // for it before measuring; promoting by hand would measure a path the
    // runtime does not take on its own. Tier-transition chatter is off.
    let mut config = TierPreset::Benchmark.to_config();
    apply_threshold_override(&mut config);
    config.verbosity = 0;

    let mut backend =
        TieredBackend::with_symbols(config, symbols).map_err(|e| format!("backend: {}", e))?;
    // As `rayzor run --llvm`: Cranelift first, then LLVM for what stays hot.
    backend.set_llvm_top_tier(true);
    backend.defer_mir_optimization(OptimizationLevel::O2);

    // Load the final merged module, matching the normal run path.
    for module in &mir_modules {
        backend
            .compile_module((**module).clone())
            .map_err(|e| format!("load: {}", e))?;
    }

    // Find the main function ID
    let main_id = mir_modules
        .iter()
        .rev()
        .find_map(|m| {
            m.functions
                .iter()
                .find(|(_, f)| f.name.ends_with("_main") || f.name == "main")
                .map(|(id, _)| *id)
        })
        .ok_or("No main function")?;

    let compile_time = compile_start.elapsed();

    Ok(TieredBenchmarkState {
        backend,
        main_id,
        compile_time,
    })
}

/// The tier beadie's broker installs, and so the one a tiered measurement is
/// waiting on: the LLVM compile runs in the background, and an iteration
/// before it lands is still interpreted.
const TIER_PROMOTION_TARGET: compiler::codegen::tiered_backend::OptimizationTier =
    compiler::codegen::tiered_backend::OptimizationTier::Maximum;

/// Iterate until the function reaches `TIER_PROMOTION_TARGET`, or give up.
///
/// Returns whether promotion was observed, or the first failed iteration's
/// error. Polling the backend's own tier map replaces guessing a fixed
/// iteration count for work another thread is doing.
fn wait_for_tier_promotion(state: &mut TieredBenchmarkState, limit: usize) -> Result<bool, String> {
    for _ in 0..limit {
        if state.backend.get_function_tier(state.main_id) >= TIER_PROMOTION_TARGET {
            return Ok(true);
        }
        run_tiered_iteration(state)?;
    }
    Ok(state.backend.get_function_tier(state.main_id) >= TIER_PROMOTION_TARGET)
}

/// As `wait_for_tier_promotion`, for the bundle-loading state.
fn wait_for_precompiled_tier_promotion(
    state: &mut PrecompiledTieredState,
    limit: usize,
) -> Result<bool, String> {
    for _ in 0..limit {
        if state.backend.get_function_tier(state.main_id) >= TIER_PROMOTION_TARGET {
            return Ok(true);
        }
        run_precompiled_tiered_iteration(state)?;
    }
    Ok(state.backend.get_function_tier(state.main_id) >= TIER_PROMOTION_TARGET)
}

fn run_tiered_iteration(state: &mut TieredBenchmarkState) -> Result<Duration, String> {
    let exec_start = Instant::now();
    state
        .backend
        .reset_loaded_modules_for_run()
        .map_err(|e| format!("startup: {}", e))?;
    state
        .backend
        .execute_function(state.main_id, vec![])
        .map_err(|e| format!("exec: {}", e))?;
    Ok(exec_start.elapsed())
}

/// LLVM benchmark state - persisted across iterations (context must outlive backend)
#[cfg(feature = "llvm-backend")]
struct LLVMBenchmarkState<'ctx> {
    backend: LLVMJitBackend<'ctx>,
    mir_modules: Vec<std::sync::Arc<compiler::ir::IrModule>>,
    compile_time: Duration,
    /// Index of the module carrying `main`, resolved on the first iteration.
    main_module_idx: Option<usize>,
}

#[cfg(feature = "llvm-backend")]
fn setup_llvm_benchmark<'ctx>(
    bench: &Benchmark,
    symbols: &[(&str, *const u8)],
    context: &'ctx Context,
) -> Result<LLVMBenchmarkState<'ctx>, String> {
    // Setup, not compilation: constructing the unit and registering the
    // standard library's symbols is the same work for every program and
    // belongs to the phase that prepares the compiler, not to compiling this
    // source. The clock starts after it.
    // Use fast() for lazy stdlib like interpreter - avoids trace resolution issues
    let mut unit = new_unit(config_for_tier("llvm"))?;

    let compile_start = Instant::now();
    unit.add_file(&bench.source, &format!("{}.hx", bench.name))
        .map_err(|e| format!("parse: {}", e))?;
    unit.lower_to_tast().map_err(|e| format!("tast: {:?}", e))?;
    unit.finalize_mir_references();

    let mut mir_modules: Vec<std::sync::Arc<IrModule>> =
        prepare_benchmark_modules(unit.take_mir_modules())?
            .into_iter()
            .map(std::sync::Arc::new)
            .collect();

    // Apply MIR optimizations (O2) before LLVM compilation.
    // MIR inlining + constant folding + DCE feed better IR to LLVM,
    // enabling LLVM O3 to produce tighter code (same as Cranelift path).
    let mut pass_manager = PassManager::for_level(OptimizationLevel::O2);
    for module in &mut mir_modules {
        let module_mut = std::sync::Arc::make_mut(module);
        let _ = pass_manager.run(module_mut);
        let _ = strip_stack_trace_updates(module_mut);
    }

    // Acquire LLVM lock for thread safety during compilation
    let _llvm_guard = compiler::codegen::llvm_lock();

    // Create LLVM backend (context is passed in and must outlive this)
    let mut backend =
        LLVMJitBackend::with_symbols(context, symbols).map_err(|e| format!("backend: {}", e))?;

    // The merged module contains the complete program and is the same unit the
    // normal run path hands to codegen.
    backend.seed_indirect_targets(&mir_modules);
    for module in &mir_modules {
        backend
            .declare_module(module)
            .map_err(|e| format!("declare: {}", e))?;
    }
    for module in &mir_modules {
        backend
            .compile_module_bodies(module)
            .map_err(|e| format!("compile: {}", e))?;
    }

    // IMPORTANT: Call finalize() ONCE to run LLVM optimization passes and create execution engine.
    // finalize() runs the LLVM optimizer (default<O3>) and creates the JIT execution engine.
    // This is the expensive part that should be counted as compile time, not execution time.
    backend.finalize().map_err(|e| format!("finalize: {}", e))?;

    let compile_time = compile_start.elapsed();

    Ok(LLVMBenchmarkState {
        backend,
        mir_modules,
        compile_time,
        main_module_idx: None,
    })
}

#[cfg(feature = "llvm-backend")]
fn run_llvm_iteration(state: &mut LLVMBenchmarkState) -> Result<Duration, String> {
    // Which module carries `main` does not change between iterations, so find
    // it once. Searching every iteration put each failed `call_main` inside
    // the timed region, and `call_main` re-runs a module's `__vtable_init__`
    // and `__init__` before it can discover it has no main — so the reported
    // figure carried the initialisation of every stdlib module the search
    // touched, which is not what any other target measures.
    let idx = match state.main_module_idx {
        Some(idx) => idx,
        None => {
            let mut found = None;
            for idx in (0..state.mir_modules.len()).rev() {
                let module = state.mir_modules[idx].clone();
                if state.backend.call_main(&module).is_ok() {
                    found = Some(idx);
                    break;
                }
            }
            let idx = found.ok_or("no module with a main function")?;
            state.main_module_idx = Some(idx);
            idx
        }
    };

    let module = state.mir_modules[idx].clone();
    let exec_start = Instant::now();
    state.backend.call_main(&module)?;
    Ok(exec_start.elapsed())
}

// Legacy function kept for compatibility - redirects to stateful approach
#[cfg(feature = "llvm-backend")]
fn run_benchmark_llvm(
    bench: &Benchmark,
    symbols: &[(&str, *const u8)],
) -> Result<(Duration, Duration), String> {
    let context = Context::create();
    let mut state = setup_llvm_benchmark(bench, symbols, &context)?;
    let exec_time = run_llvm_iteration(&mut state)?;
    Ok((state.compile_time, exec_time))
}

/// Map benchmark name to the Haxe-native source file and main class
fn get_haxe_source(bench_name: &str) -> Option<(&'static str, &'static str)> {
    match bench_name {
        "binarytrees" => Some(("BMBinaryTreesCode.hx", "BMBinaryTreesCode")),
        "deltablue" => Some(("BMDeltaBlueCode.hx", "BMDeltaBlueCode")),
        "fibonacci" => Some(("BMFibonacciCode.hx", "BMFibonacciCode")),
        "nbody" => Some(("BMNBodyCode.hx", "BMNBodyCode")),
        "mandelbrot" => Some(("BMMandelbrotCode.hx", "BMMandelbrotCode")),
        "fannkuchredux" => Some(("BMFannkuchReduxCode.hx", "BMFannkuchReduxCode")),
        "spectralnorm" => Some(("BMSpectralNormCode.hx", "BMSpectralNormCode")),
        "fasta" => Some(("BMFastaCode.hx", "BMFastaCode")),
        "knucleotide" => Some(("BMKNucleotideCode.hx", "BMKNucleotideCode")),
        "revcomp" => Some(("BMReverseComplementCode.hx", "BMReverseComplementCode")),
        "pidigits" => Some(("BMPidigitsCode.hx", "BMPidigitsCode")),
        "regexredux" => Some(("BMRegexReduxCode.hx", "BMRegexReduxCode")),
        _ => None,
    }
}

/// Get the path to the haxe/ benchmark sources directory
fn get_haxe_bench_dir() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("benchmarks/haxe")
}

/// Check if `haxe` CLI is available on the system
fn haxe_available() -> bool {
    Command::new("haxe")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

/// Check if `hl` (HashLink) is available on the system
fn hashlink_available() -> bool {
    Command::new("hl")
        .arg("--version")
        .output()
        .map(|_| true) // hl --version may exit non-zero but still means it's installed
        .unwrap_or(false)
}

/// Check if HashLink/C compilation is available.
///
/// It needs gcc, the `hashlink` haxelib (the Haxe compiler refuses the target
/// without it) and HashLink's own headers, which the generated code includes.
/// It does not need the `hl` VM: the output is a native binary.
fn hashlink_c_available() -> bool {
    if !Command::new("gcc")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
    {
        return false;
    }
    if !Command::new("haxelib")
        .arg("path")
        .arg("hashlink")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
    {
        return false;
    }
    std::path::Path::new(&hashlink_include_dir())
        .join("hlc.h")
        .exists()
}

/// Where to find HashLink's headers. `HASHLINK_INCLUDE` points the benchmark at
/// a particular HashLink checkout instead of the system install, so a branch can
/// be measured against the one in /usr/local.
fn hashlink_include_dir() -> String {
    std::env::var("HASHLINK_INCLUDE").unwrap_or_else(|_| "/usr/local/include".to_string())
}

/// Where to find libhl. See `hashlink_include_dir`.
fn hashlink_lib_dir() -> String {
    std::env::var("HASHLINK_LIB").unwrap_or_else(|_| "/usr/local/lib".to_string())
}

/// The Ash VM: `ASH` names a particular binary, else `ash` on the PATH.
fn ash_binary() -> String {
    std::env::var("ASH").unwrap_or_else(|_| "ash".to_string())
}

fn ash_available() -> bool {
    Command::new(ash_binary())
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn java_available() -> bool {
    Command::new("java")
        .arg("-version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

/// What a Haxe target keeps warm across its iterations, as Rayzor keeps its
/// standard library lowered: a compilation server holding the typed standard
/// library, and hxcpp's object cache holding the compiled runtime and library.
/// The program itself is rebuilt on every iteration, as Rayzor's is.
struct HaxeSession {
    server: Option<std::process::Child>,
    port: u16,
    hxcpp_cache: std::path::PathBuf,
    iteration: usize,
}

impl HaxeSession {
    fn start(bench_name: &str) -> Self {
        // Emptied first: a cache an earlier run filled would hold this
        // program's own builds, which the source shifts below only keep out
        // within one run.
        let hxcpp_cache =
            std::env::temp_dir().join(format!("rayzor_haxe_bench_{}/hxcpp_cache", bench_name));
        let _ = fs::remove_dir_all(&hxcpp_cache);
        let _ = fs::create_dir_all(&hxcpp_cache);
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .and_then(|l| l.local_addr())
            .map(|a| a.port())
            .unwrap_or(6000);
        // The server runs the hxcpp build, so it is the process that needs
        // the cache in its environment.
        let server = Command::new("haxe")
            .arg("--wait")
            .arg(port.to_string())
            .env("HXCPP_COMPILE_CACHE", &hxcpp_cache)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .ok();
        let deadline = Instant::now() + Duration::from_secs(10);
        let listening = server.is_some()
            && loop {
                if std::net::TcpStream::connect(("127.0.0.1", port)).is_ok() {
                    break true;
                }
                if Instant::now() > deadline {
                    break false;
                }
                std::thread::sleep(Duration::from_millis(20));
            };
        let mut session = Self {
            server,
            port,
            hxcpp_cache,
            iteration: 0,
        };
        if !listening {
            eprintln!("  ! haxe compilation server did not start; compiling without it");
            session.stop();
        }
        session
    }

    /// Nothing warm: no server, and an hxcpp cache nothing has written to.
    fn cold(bench_name: &str) -> Self {
        let hxcpp_cache =
            std::env::temp_dir().join(format!("rayzor_haxe_bench_{}/hxcpp_cold", bench_name));
        let _ = fs::remove_dir_all(&hxcpp_cache);
        let _ = fs::create_dir_all(&hxcpp_cache);
        Self {
            server: None,
            port: 0,
            hxcpp_cache,
            iteration: 0,
        }
    }

    /// `haxe`, sent to the server when there is one.
    fn haxe(&self) -> Command {
        let mut cmd = Command::new("haxe");
        if self.server.is_some() {
            cmd.arg("--connect").arg(self.port.to_string());
        }
        cmd.env("HXCPP_COMPILE_CACHE", &self.hxcpp_cache);
        cmd
    }

    fn stop(&mut self) {
        if let Some(mut server) = self.server.take() {
            let _ = server.kill();
            let _ = server.wait();
        }
    }
}

impl Drop for HaxeSession {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Copies the benchmark sources to `dir`, the main file shifted down by
/// `shift` lines: its generated code differs from every earlier iteration's
/// in its line markers, so no cache serves the program itself.
fn stage_haxe_sources(
    from: &Path,
    dir: &Path,
    main_file: &str,
    shift: usize,
) -> Result<(), String> {
    let _ = fs::remove_dir_all(dir);
    fs::create_dir_all(dir).map_err(|e| format!("create {}: {}", dir.display(), e))?;
    for entry in fs::read_dir(from).map_err(|e| format!("read {}: {}", from.display(), e))? {
        let path = entry.map_err(|e| e.to_string())?.path();
        if path.extension().is_some_and(|e| e == "hx") {
            let name = path.file_name().unwrap();
            let text = fs::read_to_string(&path).map_err(|e| e.to_string())?;
            let text = if name == main_file {
                "\n".repeat(shift) + &text
            } else {
                text
            };
            fs::write(dir.join(name), text).map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

/// Run a Haxe target benchmark via CLI. Returns (compile_time, exec_time).
/// For --interp, compile_time is 0 (interpreted). For C++/HL, compile is the haxe compile step.
fn run_haxe_benchmark(
    bench_name: &str,
    target: Target,
    session: &mut HaxeSession,
) -> Result<(Duration, Duration), String> {
    let (source_file, main_class) = get_haxe_source(bench_name)
        .ok_or_else(|| format!("No Haxe source for benchmark '{}'", bench_name))?;

    let haxe_dir = get_haxe_bench_dir();
    let source_path = haxe_dir.join(source_file);
    if !source_path.exists() {
        return Err(format!("Haxe source not found: {}", source_path.display()));
    }

    // Create a temp directory for compilation output
    let tmp_dir = std::env::temp_dir().join(format!("rayzor_haxe_bench_{}", bench_name));
    let _ = fs::create_dir_all(&tmp_dir);
    session.iteration += 1;
    let haxe_dir = {
        let staged = tmp_dir.join("src");
        stage_haxe_sources(&haxe_dir, &staged, source_file, session.iteration)?;
        staged
    };

    match target {
        Target::HaxeInterp => {
            // haxe --interp: compile + execute in one step
            let start = Instant::now();
            let output = session
                .haxe()
                .arg("--main")
                .arg(main_class)
                .arg("-cp")
                .arg(&haxe_dir)
                .arg("--interp")
                .output()
                .map_err(|e| format!("Failed to run haxe: {}", e))?;
            let elapsed = start.elapsed();

            if !output.status.success() {
                let stderr = String::from_utf8_lossy(&output.stderr);
                return Err(format!("haxe --interp failed: {}", stderr));
            }

            // All time is execution for interp (no separate compile step)
            Ok((Duration::ZERO, elapsed))
        }

        Target::HaxeHashLink | Target::Ash => {
            // Step 1: Compile to .hl bytecode
            let hl_path = tmp_dir.join(format!("{}.hl", bench_name));
            let compile_start = Instant::now();
            let output = session
                .haxe()
                .arg("--main")
                .arg(main_class)
                .arg("-cp")
                .arg(&haxe_dir)
                .arg("-hl")
                .arg(&hl_path)
                .output()
                .map_err(|e| format!("Failed to compile to HL: {}", e))?;
            let compile_time = compile_start.elapsed();

            if !output.status.success() {
                let stderr = String::from_utf8_lossy(&output.stderr);
                return Err(format!("haxe -hl compile failed: {}", stderr));
            }

            // Step 2: Run the bytecode on its VM
            let vm = if target == Target::Ash {
                ash_binary()
            } else {
                "hl".to_string()
            };
            let exec_start = Instant::now();
            let output = Command::new(&vm)
                .arg(&hl_path)
                .output()
                .map_err(|e| format!("Failed to run {}: {}", vm, e))?;
            let exec_time = exec_start.elapsed();

            if !output.status.success() {
                let stderr = String::from_utf8_lossy(&output.stderr);
                return Err(format!("{} execution failed: {}", vm, stderr));
            }

            Ok((compile_time, exec_time))
        }

        Target::AshAot => {
            // The same bytecode the HashLink and Ash rows run, built ahead of
            // time by Ash; its build is counted with the Haxe compile.
            let hl_path = tmp_dir.join(format!("{}.hl", bench_name));
            let binary = tmp_dir.join("ash_aot_binary");
            let _ = fs::remove_file(&binary);
            let compile_start = Instant::now();
            let output = session
                .haxe()
                .arg("--main")
                .arg(main_class)
                .arg("-cp")
                .arg(&haxe_dir)
                .arg("-hl")
                .arg(&hl_path)
                .output()
                .map_err(|e| format!("Failed to compile to HL: {}", e))?;
            if !output.status.success() {
                let stderr = String::from_utf8_lossy(&output.stderr);
                return Err(format!("haxe -hl compile failed: {}", stderr));
            }
            let output = Command::new(ash_binary())
                .arg("--build")
                .arg(&binary)
                .arg(&hl_path)
                .output()
                .map_err(|e| format!("Failed to run ash --build: {}", e))?;
            if !output.status.success() {
                let stderr = String::from_utf8_lossy(&output.stderr);
                return Err(format!("ash --build failed: {}", stderr));
            }
            let compile_time = compile_start.elapsed();

            let exec_start = Instant::now();
            let output = Command::new(&binary)
                .output()
                .map_err(|e| format!("Failed to run the Ash AOT binary: {}", e))?;
            let exec_time = exec_start.elapsed();
            if !output.status.success() {
                let stderr = String::from_utf8_lossy(&output.stderr);
                return Err(format!("Ash AOT execution failed: {}", stderr));
            }

            Ok((compile_time, exec_time))
        }

        Target::HaxeHashLinkC => {
            // The C is emitted by the Haxe compiler when `-hl` names a `.c`
            // path; the `hl` VM has no mode that turns bytecode into C. It
            // writes a tree of ~40 files, of which main.c is a unity build that
            // includes the rest, so gcc is handed main.c alone.
            let c_out_dir = tmp_dir.join("hlc_out");
            std::fs::create_dir_all(&c_out_dir).ok();
            let main_c = c_out_dir.join("main.c");

            let compile_start = Instant::now();
            let output = session
                .haxe()
                .arg("--main")
                .arg(main_class)
                .arg("-cp")
                .arg(&haxe_dir)
                .arg("-hl")
                .arg(&main_c)
                .output()
                .map_err(|e| format!("Failed to generate HL/C: {}", e))?;

            if !output.status.success() {
                let stderr = String::from_utf8_lossy(&output.stderr);
                return Err(format!("haxe HL/C generation failed: {}", stderr));
            }

            if !main_c.exists() {
                // List what files were actually created for debugging
                let files: Vec<_> = std::fs::read_dir(&c_out_dir)
                    .map(|rd| {
                        rd.filter_map(|e| e.ok())
                            .map(|e| e.file_name().to_string_lossy().to_string())
                            .collect()
                    })
                    .unwrap_or_default();
                return Err(format!(
                    "HL/C generation did not create main.c. Files in {}: {:?}",
                    c_out_dir.display(),
                    files
                ));
            }

            // Step 3: Compile the generated C code with gcc
            let binary = tmp_dir.join("hlc_binary");
            let gcc_output = Command::new("gcc")
                .arg("-O2")
                .arg("-std=c11")
                .arg("-o")
                .arg(&binary)
                .arg(c_out_dir.join("main.c"))
                .arg("-I")
                .arg(&c_out_dir)
                .arg("-I")
                .arg(hashlink_include_dir())
                .arg("-L")
                .arg(hashlink_lib_dir())
                // libhl's install name is @rpath-relative, so without this the
                // binary resolves against whatever libhl the system has -- and
                // then the numbers describe a build nobody chose.
                .arg(format!("-Wl,-rpath,{}", hashlink_lib_dir()))
                .arg("-lhl")
                .arg("-lm")
                .arg("-lpthread")
                .output()
                .map_err(|e| format!("Failed to gcc compile: {}", e))?;

            if !gcc_output.status.success() {
                let stderr = String::from_utf8_lossy(&gcc_output.stderr);
                return Err(format!("gcc compilation failed: {}", stderr));
            }

            let compile_time = compile_start.elapsed();

            // Step 4: Run the native binary
            let exec_start = Instant::now();
            let output = Command::new(&binary)
                .env("LD_LIBRARY_PATH", hashlink_lib_dir())
                .env("DYLD_LIBRARY_PATH", hashlink_lib_dir())
                .output()
                .map_err(|e| format!("Failed to run hlc binary: {}", e))?;
            let exec_time = exec_start.elapsed();

            if !output.status.success() {
                let stderr = String::from_utf8_lossy(&output.stderr);
                return Err(format!("hlc binary execution failed: {}", stderr));
            }

            Ok((compile_time, exec_time))
        }

        Target::HaxeCpp => {
            // Step 1: Compile to C++
            // A fresh output directory: what hxcpp reuses comes from its cache.
            let cpp_dir = tmp_dir.join("cpp");
            let _ = fs::remove_dir_all(&cpp_dir);
            let compile_start = Instant::now();
            let output = session
                .haxe()
                .arg("--main")
                .arg(main_class)
                .arg("-cp")
                .arg(&haxe_dir)
                .arg("-cpp")
                .arg(&cpp_dir)
                .output()
                .map_err(|e| format!("Failed to compile to C++: {}", e))?;
            let compile_time = compile_start.elapsed();

            if !output.status.success() {
                let stderr = String::from_utf8_lossy(&output.stderr);
                return Err(format!("haxe -cpp compile failed: {}", stderr));
            }

            // Step 2: Run the compiled binary
            let binary = cpp_dir.join(main_class);
            let exec_start = Instant::now();
            let output = Command::new(&binary)
                .output()
                .map_err(|e| format!("Failed to run C++ binary: {}", e))?;
            let exec_time = exec_start.elapsed();

            if !output.status.success() {
                let stderr = String::from_utf8_lossy(&output.stderr);
                return Err(format!("C++ execution failed: {}", stderr));
            }

            Ok((compile_time, exec_time))
        }

        Target::HaxeJvm => {
            // Step 1: Compile to Java bytecode
            let java_dir = tmp_dir.join("java");
            let compile_start = Instant::now();
            let output = session
                .haxe()
                .arg("--main")
                .arg(main_class)
                .arg("-cp")
                .arg(&haxe_dir)
                .arg("--jvm")
                .arg(java_dir.join(format!("{}.jar", main_class)))
                .output()
                .map_err(|e| format!("Failed to compile to JVM: {}", e))?;
            let compile_time = compile_start.elapsed();

            if !output.status.success() {
                let stderr = String::from_utf8_lossy(&output.stderr);
                return Err(format!("haxe --jvm compile failed: {}", stderr));
            }

            // Step 2: Run with java
            let jar_path = java_dir.join(format!("{}.jar", main_class));
            let exec_start = Instant::now();
            let output = Command::new("java")
                .arg("-jar")
                .arg(&jar_path)
                .output()
                .map_err(|e| format!("Failed to run JVM: {}", e))?;
            let exec_time = exec_start.elapsed();

            if !output.status.success() {
                let stderr = String::from_utf8_lossy(&output.stderr);
                return Err(format!("JVM execution failed: {}", stderr));
            }

            Ok((compile_time, exec_time))
        }

        _ => Err(format!("{} is not a Haxe target", target.name())),
    }
}

/// Run one target in a child process and read its result back.
///
/// The child is this executable with `--single-target`; it prints its
/// `BenchmarkResult` as JSON on a marked line. Timings are taken inside the
/// child, so process startup is never attributed to the benchmark.
fn run_benchmark_isolated(
    bench: &Benchmark,
    target: Target,
    disable_trace: bool,
) -> Result<BenchmarkResult, String> {
    let exe = std::env::current_exe().map_err(|e| format!("current_exe: {e}"))?;
    let mut cmd = Command::new(exe);
    cmd.arg(&bench.name)
        .arg("--single-target")
        .arg(target.name());
    if disable_trace {
        cmd.arg("--disable-trace");
    }
    let out = cmd
        .output()
        .map_err(|e| format!("spawning {}: {e}", target.name()))?;

    if !out.status.success() {
        // GCC's last line can be just a caret pointing at the real error.
        // Preserve both streams so failed targets retain their diagnostics.
        let detail = format!(
            "stdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        #[cfg(unix)]
        use std::os::unix::process::ExitStatusExt;
        #[cfg(unix)]
        let signal = out.status.signal();
        #[cfg(not(unix))]
        let signal = None;
        return Err(match (out.status.code(), signal) {
            (Some(c), _) => format!("child exited {c}:\n{detail}"),
            // SIGKILL here is almost always the OS reclaiming memory: a target
            // runs the benchmark WARMUP_RUNS + BENCH_RUNS times in one process,
            // so anything it leaks is multiplied by that count.
            (None, Some(9)) => format!("child killed (SIGKILL, likely out of memory):\n{detail}"),
            (None, Some(sig)) => format!("child killed by signal {sig}:\n{detail}"),
            (None, None) => format!("child terminated abnormally:\n{detail}"),
        });
    }

    // Tier events are written by the isolated child to stderr. Preserve them
    // when explicitly requested so CI can prove which functions reached LLVM
    // without mixing normal benchmark diagnostics into every run.
    if std::env::var_os("RAYZOR_PROFILE_TIER_EVENTS").is_some() && !out.stderr.is_empty() {
        eprint!("{}", String::from_utf8_lossy(&out.stderr));
    }

    let stdout = String::from_utf8_lossy(&out.stdout);
    // Echo the child's own output, but collapse the repeats.
    //
    // A benchmark prints its checksum once per iteration, so a target that
    // runs six of them prints six identical lines and the table is mostly
    // noise. The checksum is not noise, though -- it is the only evidence the
    // run computed the right answer -- so an unchanging line is printed once
    // with a count rather than dropped, and a line that CHANGES between
    // iterations is printed every time, because that means the benchmark is
    // not reproducing and the reader needs to see it.
    let mut echoed: Vec<(String, usize)> = Vec::new();
    for line in stdout.lines().filter(|l| !l.starts_with("__RESULT_JSON__")) {
        match echoed.last_mut() {
            Some((prev, n)) if prev == line => *n += 1,
            _ => echoed.push((line.to_string(), 1)),
        }
    }
    for (line, count) in echoed {
        if count > 1 {
            println!("{line}   (x{count})");
        } else {
            println!("{line}");
        }
    }
    let json = stdout
        .lines()
        .find_map(|l| l.strip_prefix("__RESULT_JSON__"))
        .ok_or_else(|| format!("{} produced no result", target.name()))?;
    serde_json::from_str(json).map_err(|e| format!("decoding result: {e}"))
}

fn run_benchmark(bench: &Benchmark, target: Target) -> Result<BenchmarkResult, String> {
    let (warmup_runs, bench_runs) = reps_for(&bench.name);
    let symbols = get_runtime_symbols();
    let mut compile_times = Vec::new();
    let mut exec_times = Vec::new();
    // The target's first build, made cold; see `cold`.
    let cold_compile: Duration;

    // Set trace prefix so output lines are tagged with the target name
    rayzor_runtime::haxe_sys::set_trace_prefix(&format!("[{}] ", target.name()));

    match target {
        // Tiered: stateful approach for JIT promotion across iterations
        Target::RayzorTiered => {
            // The one compile this target makes is its cold one.
            let (mut state, cold_time) = cold(bench, target, || {
                let state = setup_tiered_benchmark(bench, &symbols)?;
                let compile = state.compile_time;
                Ok((state, compile))
            })?;
            cold_compile = cold_time;
            let compile_time = state.compile_time;

            // Warmup - runs accumulate, triggering tier promotion
            for _ in 0..warmup_runs {
                let _ = run_tiered_iteration(&mut state);
            }

            // Beadie owns Standard + Optimized promotion from its own broker
            // thread, and the install lands inline with `execute_function`.
            // A fixed number of extra iterations is a guess about when another
            // thread finishes: on a loaded machine the promotion can land
            // after the measurement starts, and because the reported figure is
            // the median of bench_runs, a handful of unpromoted iterations
            // moves it to a different tier entirely. That is the shape of the
            // run-to-run inconsistency in CI — bimodal, not noisy. So wait for
            // the tier the run is supposed to measure, and say so when it
            // never arrives rather than quietly measuring something else.
            let promoted = wait_for_tier_promotion(&mut state, TIER_PROMOTION_ITERATION_LIMIT)?;
            if !promoted {
                return Err(format!(
                    "{} never left {:?} after {} iterations; refusing to publish an \
                     unpromoted tiered measurement",
                    bench.name,
                    state.backend.get_function_tier(state.main_id),
                    TIER_PROMOTION_ITERATION_LIMIT
                ));
            }

            // No forced upgrade here. This target measures the Maximum tier
            // reached automatically through Beadie + OSR.

            // Benchmark runs
            for _ in 0..bench_runs {
                let exec = run_tiered_iteration(&mut state)?;
                compile_times.push(compile_time);
                exec_times.push(exec);
            }

            // Beadie counter summary suppressed in bench runs to keep
            // output clean. Re-enable by reading state.backend.beadie_stats()
            // if integration verification is needed.
        }

        // LLVM: stateful approach - finalize() should only be called once
        #[cfg(feature = "llvm-backend")]
        Target::RayzorLLVM => {
            let context = Context::create();
            let (mut state, cold_time) = cold(bench, target, || {
                let state = setup_llvm_benchmark(bench, &symbols, &context)?;
                let compile = state.compile_time;
                Ok((state, compile))
            })?;
            cold_compile = cold_time;
            let compile_time = state.compile_time;

            // Warmup runs
            for _ in 0..warmup_runs {
                let _ = run_llvm_iteration(&mut state);
            }

            // Benchmark runs
            for _ in 0..bench_runs {
                let exec = run_llvm_iteration(&mut state)?;
                compile_times.push(compile_time);
                exec_times.push(exec);
            }
        }

        // Precompiled .rzb bundles: load + JIT once, then run warm iterations
        Target::RayzorPrecompiled => {
            let mut state = setup_precompiled_benchmark(&bench.name, &symbols)?;
            let load_time = state.load_time;
            // Loading the bundle is all the build there is, and it is the first.
            cold_compile = load_time;

            // Warmup runs (same compiled code, warm caches)
            for _ in 0..warmup_runs {
                let _ = run_precompiled_iteration(&mut state);
            }

            // Benchmark runs
            for _ in 0..bench_runs {
                let exec = run_precompiled_iteration(&mut state)?;
                compile_times.push(load_time);
                exec_times.push(exec);
            }
        }

        // Precompiled + Tiered warmup: load .rzb, warm up, promote to LLVM
        Target::RayzorPrecompiledTiered => {
            let mut state = setup_precompiled_tiered_benchmark(&bench.name, &symbols)?;
            let load_time = state.load_time;
            cold_compile = load_time;

            // Warmup - runs accumulate, triggering tier promotion
            for _ in 0..warmup_runs {
                let _ = run_precompiled_tiered_iteration(&mut state);
            }

            // Wait for the promotion rather than assume a fixed number of
            // iterations covers it; see `wait_for_tier_promotion`.
            let promoted =
                wait_for_precompiled_tier_promotion(&mut state, TIER_PROMOTION_ITERATION_LIMIT)?;
            if !promoted {
                return Err(format!(
                    "{} never left {:?} after {} iterations; refusing to publish an \
                     unpromoted precompiled-tiered measurement",
                    bench.name,
                    state.backend.get_function_tier(state.main_id),
                    TIER_PROMOTION_ITERATION_LIMIT
                ));
            }

            // Benchmark runs after automatic Maximum-tier promotion.
            for _ in 0..bench_runs {
                let exec = run_precompiled_tiered_iteration(&mut state)?;
                compile_times.push(load_time); // Load time = "compile time"
                exec_times.push(exec);
            }
        }

        // Haxe CLI targets: run via external haxe command
        Target::HaxeInterp
        | Target::HaxeHashLink
        | Target::HaxeHashLinkC
        | Target::Ash
        | Target::AshAot
        | Target::HaxeCpp
        | Target::HaxeJvm => {
            // The same warmup the Rayzor targets get: it fills the server and
            // the hxcpp cache, as a Rayzor build starts with its library lowered.
            let mut fresh = HaxeSession::cold(&bench.name);
            cold_compile = run_haxe_benchmark(&bench.name, target, &mut fresh)?.0;
            drop(fresh);
            let mut session = HaxeSession::start(&bench.name);
            for _ in 0..warmup_runs {
                run_haxe_benchmark(&bench.name, target, &mut session)?;
            }
            let trace_iters = std::env::var("RAYZOR_BENCH_TRACE").is_ok();
            for i in 0..bench_runs {
                match run_haxe_benchmark(&bench.name, target, &mut session) {
                    Ok((compile, exec)) => {
                        if trace_iters {
                            eprintln!(
                                "  [iter {}] {} compile={:.0}ms exec={:.0}ms",
                                i,
                                target.name(),
                                compile.as_secs_f64() * 1000.0,
                                exec.as_secs_f64() * 1000.0
                            );
                        }
                        compile_times.push(compile);
                        exec_times.push(exec);
                    }
                    Err(e) => return Err(e),
                }
            }
        }

        // AOT: compile to native binary via LLVM, then run
        #[cfg(feature = "llvm-backend")]
        Target::RayzorAOT => {
            use compiler::codegen::aot_compiler::AotCompiler;
            use compiler::ir::optimization::OptimizationLevel as MirOpt;

            let tmp = std::env::temp_dir().join(format!("rayzor_aot_{}", bench.name));
            std::fs::create_dir_all(&tmp).ok();
            let binary_path = tmp.join("bench_aot");

            // Write source to a temp file for the AOT compiler
            let src_path = tmp.join(format!("{}.hx", bench.name));
            std::fs::write(&src_path, &bench.source).map_err(|e| format!("write source: {}", e))?;

            // Built and run on every iteration, warmups included, as the
            // Haxe targets are.
            let build_and_run = || -> Result<(Duration, Duration), String> {
                let _ = std::fs::remove_file(&binary_path);
                let compile_start = Instant::now();
                let compiler = AotCompiler {
                    opt_level: MirOpt::O2,
                    strip: true,
                    verbose: false,
                    cache_dir: COLD_CACHE.with(|c| c.borrow().clone()),
                    ..Default::default()
                };
                compiler
                    .compile(&[src_path.to_string_lossy().to_string()], &binary_path)
                    .map_err(|e| format!("AOT compile: {}", e))?;
                let compile_time = compile_start.elapsed();

                let exec_start = Instant::now();
                let output = Command::new(&binary_path)
                    .output()
                    .map_err(|e| format!("AOT exec: {}", e))?;
                let exec_time = exec_start.elapsed();
                if !output.status.success() {
                    let stderr = String::from_utf8_lossy(&output.stderr);
                    return Err(format!("AOT execution failed: {}", stderr));
                }
                // The program's checksum, as the in-process targets print theirs.
                print!("{}", String::from_utf8_lossy(&output.stdout));
                Ok((compile_time, exec_time))
            };

            // Its compile already counts loading the library.
            cold_compile = cold(bench, target, || {
                let (compile, _) = build_and_run()?;
                Ok(((), compile))
            })?
            .1;
            for _ in 0..warmup_runs {
                build_and_run()?;
            }
            for _ in 0..bench_runs {
                let (compile_time, exec_time) = build_and_run()?;
                compile_times.push(compile_time);
                exec_times.push(exec_time);
            }
        }

        // GCC: compile to C, then compile with system gcc/cc
        Target::RayzorGCC => {
            use compiler::codegen::aot_compiler::AotCompiler;
            use compiler::ir::optimization::OptimizationLevel as MirOpt;

            let tmp = std::env::temp_dir().join(format!("rayzor_gcc_{}", bench.name));
            std::fs::create_dir_all(&tmp).ok();
            let binary_path = tmp.join("bench_gcc");

            let src_path = tmp.join(format!("{}.hx", bench.name));
            std::fs::write(&src_path, &bench.source).map_err(|e| format!("write source: {}", e))?;

            // Compile once (C backend → gcc)
            // Use O2 for gcc — O3 adds ~200ms compile time with negligible runtime benefit
            let compile_start = Instant::now();
            let compiler = AotCompiler {
                opt_level: MirOpt::O2,
                strip: true,
                verbose: false,
                ..Default::default()
            };
            compiler
                .compile_c(&[src_path.to_string_lossy().to_string()], &binary_path)
                .map_err(|e| format!("GCC compile: {}", e))?;
            let compile_time = compile_start.elapsed();
            // Compiled once; that compile is the first.
            cold_compile = compile_time;

            // Warmup runs
            for _ in 0..warmup_runs {
                let _ = Command::new(&binary_path).output();
            }

            // Benchmark runs
            for _ in 0..bench_runs {
                let exec_start = Instant::now();
                let output = Command::new(&binary_path)
                    .output()
                    .map_err(|e| format!("GCC exec: {}", e))?;
                let exec_time = exec_start.elapsed();

                if !output.status.success() {
                    let stderr = String::from_utf8_lossy(&output.stderr);
                    return Err(format!("GCC execution failed: {}", stderr));
                }

                compile_times.push(compile_time);
                exec_times.push(exec_time);
            }
        }

        // Cranelift and Interpreter: each iteration is independent
        Target::RayzorCranelift | Target::RayzorInterpreter => {
            cold_compile = cold(bench, target, || {
                let (compile, _) = match target {
                    Target::RayzorCranelift => run_benchmark_cranelift(bench, &symbols),
                    _ => run_benchmark_interpreter(bench, &symbols),
                }?;
                Ok(((), compile))
            })?
            .1;
            for _ in 0..warmup_runs {
                let _ = match target {
                    Target::RayzorCranelift => run_benchmark_cranelift(bench, &symbols),
                    Target::RayzorInterpreter => run_benchmark_interpreter(bench, &symbols),
                    _ => unreachable!(),
                };
            }

            for _ in 0..bench_runs {
                let result = match target {
                    Target::RayzorCranelift => run_benchmark_cranelift(bench, &symbols),
                    Target::RayzorInterpreter => run_benchmark_interpreter(bench, &symbols),
                    _ => unreachable!(),
                };

                match result {
                    Ok((compile, exec)) => {
                        compile_times.push(compile);
                        exec_times.push(exec);
                    }
                    Err(e) => return Err(e),
                }
            }
        }
    }

    // Calculate medians
    compile_times.sort();
    exec_times.sort();

    let median_compile = compile_times[compile_times.len() / 2];
    let median_exec = exec_times[exec_times.len() / 2];
    let total = median_compile + median_exec;
    let min_exec = exec_times.first().copied().unwrap_or(median_exec);
    let max_exec = exec_times.last().copied().unwrap_or(median_exec);

    Ok(BenchmarkResult {
        name: bench.name.clone(),
        target: target.name().to_string(),
        compile_time_ms: median_compile.as_secs_f64() * 1000.0,
        runtime_ms: median_exec.as_secs_f64() * 1000.0,
        total_time_ms: total.as_secs_f64() * 1000.0,
        iterations: exec_times.len() as u32,
        runtime_min_ms: min_exec.as_secs_f64() * 1000.0,
        runtime_max_ms: max_exec.as_secs_f64() * 1000.0,
        cold_compile_ms: cold_compile.as_secs_f64() * 1000.0,
    })
}

fn get_system_info() -> SystemInfo {
    let ram_mb = {
        #[cfg(target_os = "linux")]
        {
            std::fs::read_to_string("/proc/meminfo")
                .ok()
                .and_then(|s| {
                    s.lines()
                        .find(|l| l.starts_with("MemTotal:"))
                        .and_then(|l| {
                            l.split_whitespace()
                                .nth(1)
                                .and_then(|v| v.parse::<u64>().ok())
                        })
                })
                .map(|kb| kb / 1024)
                .unwrap_or(0)
        }
        #[cfg(target_os = "macos")]
        {
            std::process::Command::new("sysctl")
                .args(["-n", "hw.memsize"])
                .output()
                .ok()
                .and_then(|o| String::from_utf8(o.stdout).ok())
                .and_then(|s| s.trim().parse::<u64>().ok())
                .map(|b| b / (1024 * 1024))
                .unwrap_or(0)
        }
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        {
            0u64
        }
    };

    let hostname = std::process::Command::new("hostname")
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|| "unknown".to_string());

    let cpu_model = {
        #[cfg(target_os = "linux")]
        {
            std::fs::read_to_string("/proc/cpuinfo")
                .ok()
                .and_then(|s| {
                    s.lines()
                        .find(|l| l.starts_with("model name"))
                        .and_then(|l| l.split(':').nth(1))
                        .map(|v| v.trim().to_string())
                })
                .unwrap_or_else(|| "unknown".to_string())
        }
        #[cfg(target_os = "macos")]
        {
            std::process::Command::new("sysctl")
                .args(["-n", "machdep.cpu.brand_string"])
                .output()
                .ok()
                .and_then(|o| String::from_utf8(o.stdout).ok())
                .map(|s| s.trim().to_string())
                .unwrap_or_else(|| "unknown".to_string())
        }
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        {
            "unknown".to_string()
        }
    };

    SystemInfo {
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        cpu_cores: std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1),
        ram_mb,
        hostname,
        cpu_model,
    }
}

fn print_system_info(info: &SystemInfo) {
    println!("System Information:");
    println!("  OS:        {}", info.os);
    println!("  Arch:      {}", info.arch);
    println!("  CPU cores: {}", info.cpu_cores);
    println!("  RAM:       {:.1} GB", info.ram_mb as f64 / 1024.0);
    println!("  Host:      {}", info.hostname);
    println!("  CPU:       {}", info.cpu_model);
    println!();
}

fn print_results(results: &[BenchmarkResult]) {
    if results.is_empty() {
        return;
    }

    let bench_name = &results[0].name;
    let max_width = 50;

    println!("\n{}", "=".repeat(70));
    println!("  {} - Results", bench_name);
    println!("{}", "=".repeat(70));

    // Find baseline (cranelift) for speedup calculation
    let baseline = results
        .iter()
        .find(|r| r.target == "rayzor-cranelift")
        .map(|r| r.total_time_ms)
        .unwrap_or(results[0].total_time_ms);

    println!(
        "\n{:24} {:>12} {:>12} {:>12} {:>8}",
        "Target", "Compile", "Execute", "Total", "vs JIT"
    );
    println!("{}", "-".repeat(70));

    for result in results {
        let speedup = baseline / result.total_time_ms;
        let bar_len = ((result.total_time_ms / baseline) * 20.0).min(max_width as f64) as usize;
        let bar = "#".repeat(bar_len.max(1));

        println!(
            "{:24} {:>10.2}ms {:>10.2}ms {:>10.2}ms {:>7.2}x",
            result.target, result.compile_time_ms, result.runtime_ms, result.total_time_ms, speedup
        );
        println!("                         {}", bar);
    }

    println!();
}

fn save_results(suite: &BenchmarkSuite) -> Result<BenchmarkSuite, String> {
    let results_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("benchmarks/results");
    fs::create_dir_all(&results_dir).map_err(|e| format!("mkdir: {}", e))?;

    let filename = format!("results_{}.json", suite.date);
    let path = results_dir.join(&filename);

    // If a results file for today already exists, merge new benchmarks into it
    let merged = if path.exists() {
        let existing =
            fs::read_to_string(&path).map_err(|e| format!("read existing results: {}", e))?;
        let mut existing_suite: BenchmarkSuite = serde_json::from_str(&existing)
            .map_err(|e| format!("parse existing results: {}", e))?;

        // Merge per TARGET, not per benchmark. Replacing a whole benchmark
        // means a run of one target deletes every other target measured today,
        // and a run whose targets all failed replaces good rows with none --
        // which is how deltablue came to be published as an empty chart.
        for new_bench in &suite.benchmarks {
            if let Some(pos) = existing_suite
                .benchmarks
                .iter()
                .position(|b| b.name == new_bench.name)
            {
                let existing_bench = &mut existing_suite.benchmarks[pos];
                for new_result in &new_bench.results {
                    if let Some(rpos) = existing_bench
                        .results
                        .iter()
                        .position(|r| r.target == new_result.target)
                    {
                        existing_bench.results[rpos] = new_result.clone();
                    } else {
                        existing_bench.results.push(new_result.clone());
                    }
                }
                existing_bench
                    .results
                    .sort_by(|a, b| a.target.cmp(&b.target));
            } else {
                // Append new benchmark
                existing_suite.benchmarks.push(new_bench.clone());
            }
        }

        // Always update system info to current
        if suite.system_info.is_some() {
            existing_suite.system_info = suite.system_info.clone();
        }

        existing_suite
    } else {
        suite.clone()
    };

    let json = serde_json::to_string_pretty(&merged).map_err(|e| format!("serialize: {}", e))?;

    fs::write(&path, json).map_err(|e| format!("write: {}", e))?;
    println!("Results saved to: {}", path.display());

    Ok(merged)
}

/// The published benchmarks page: `benchmarks/chart_template.html` with the
/// suite embedded as JSON, so the page needs no second request and no name for
/// the dated results file.
fn generate_chart_html(suite: &BenchmarkSuite) -> Result<(), String> {
    const TEMPLATE: &str = include_str!("../benchmarks/chart_template.html");
    const SLOT: &str = "/*BENCH_DATA*/";

    let charts_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("benchmarks/charts");
    fs::create_dir_all(&charts_dir).map_err(|e| format!("mkdir: {}", e))?;

    // `</` would end the <script> element that carries the JSON.
    let json = serde_json::to_string(suite)
        .map_err(|e| format!("serialize: {}", e))?
        .replace("</", "<\\/");
    if !TEMPLATE.contains(SLOT) {
        return Err(format!("chart template has no {} slot", SLOT));
    }
    let html = TEMPLATE.replacen(SLOT, &json, 1);

    let path = charts_dir.join("index.html");
    fs::write(&path, html).map_err(|e| format!("write: {}", e))?;
    println!("Charts saved to: {}", path.display());

    Ok(())
}

thread_local! {
    /// While set, compiles use this empty artifact cache: a cold build.
    static COLD_CACHE: std::cell::RefCell<Option<std::path::PathBuf>> =
        const { std::cell::RefCell::new(None) };
    /// How long the last `new_unit` took to construct the compiler and load
    /// its standard library, the setup a warm compile is timed without.
    static LAST_SETUP: std::cell::Cell<Duration> = const { std::cell::Cell::new(Duration::ZERO) };
}

/// The configuration a real run of a backend compiles under.
///
/// The CLI defines the tier it is compiling for, and that define reaches two
/// things: the preprocessor, so `#if` selects the same branches a released
/// binary takes, and the cache discriminator every artifact is filed under.
/// Leaving it out preprocesses differently from any real run and looks for
/// prepared work under a key nothing ever writes — including the standard
/// library snapshot, which is stored per tier.
fn config_for_tier(tier_define: &str) -> CompilationConfig {
    let mut config = CompilationConfig {
        extra_defines: vec![tier_define.to_string()],
        cache_dir: COLD_CACHE.with(|c| c.borrow().clone()),
        use_library_state: true,
        ..Default::default()
    };
    // The CLI leaves the analyses that do not change code to `rayzor check`.
    config.pipeline_config = config.pipeline_config.skip_analysis();
    config
}

/// A compiler with its standard library loaded, the time that took recorded
/// in `LAST_SETUP`.
fn new_unit(config: CompilationConfig) -> Result<CompilationUnit, String> {
    let start = Instant::now();
    let mut unit = CompilationUnit::new(config);
    unit.load_stdlib().map_err(|e| format!("stdlib: {}", e))?;
    LAST_SETUP.with(|s| s.set(start.elapsed()));
    Ok(unit)
}

/// Runs `build` as a cold build: an empty artifact cache, and the compiler's
/// setup counted in the compile time it reports.
fn cold<T>(
    bench: &Benchmark,
    target: Target,
    build: impl FnOnce() -> Result<(T, Duration), String>,
) -> Result<(T, Duration), String> {
    let dir = std::env::temp_dir().join(format!("rayzor_cold_{}_{}", bench.name, target.name()));
    let _ = fs::remove_dir_all(&dir);
    let _ = fs::create_dir_all(&dir);
    COLD_CACHE.with(|c| *c.borrow_mut() = Some(dir));
    LAST_SETUP.with(|s| s.set(Duration::ZERO));
    let result = build();
    COLD_CACHE.with(|c| *c.borrow_mut() = None);
    let (value, compile) = result?;
    Ok((value, compile + LAST_SETUP.with(|s| s.get())))
}

fn main() {
    // IMPORTANT: Initialize LLVM on main thread BEFORE spawning any background threads
    // This prevents crashes due to LLVM's thread-unsafe global initialization
    #[cfg(feature = "llvm-backend")]
    init_llvm_once();

    let cli = Cli::parse();

    // Build full target list (order matters: Cranelift first, LLVM last)
    let mut all_targets_list = vec![
        Target::RayzorCranelift,
        Target::RayzorPrecompiled,
        Target::RayzorInterpreter,
        Target::RayzorTiered,
        Target::RayzorPrecompiledTiered,
    ];
    #[cfg(feature = "llvm-backend")]
    all_targets_list.push(Target::RayzorLLVM);
    #[cfg(feature = "llvm-backend")]
    all_targets_list.push(Target::RayzorAOT);
    // rayzor-gcc is not measured: the C backend is experimental. Its arm is
    // kept so it can be re-listed here.

    if haxe_available() {
        // Independent: the bytecode target needs the VM, the C target needs
        // gcc and the headers, and a machine can carry either without the other.
        if hashlink_available() {
            all_targets_list.push(Target::HaxeHashLink);
        }
        if hashlink_c_available() {
            all_targets_list.push(Target::HaxeHashLinkC);
        }
        if ash_available() {
            all_targets_list.push(Target::Ash);
            all_targets_list.push(Target::AshAot);
        }
        all_targets_list.push(Target::HaxeCpp);
        if java_available() {
            all_targets_list.push(Target::HaxeJvm);
        }
    }

    // Charts-only: read the merged results file back and redraw, no benchmark.
    if cli.charts_only {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("benchmarks/results");
        let newest = fs::read_dir(&dir)
            .ok()
            .into_iter()
            .flatten()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "json"))
            .max_by_key(|p| p.file_name().map(|n| n.to_os_string()));
        let Some(path) = newest else {
            eprintln!("no results file in {}", dir.display());
            std::process::exit(2);
        };
        let text = match fs::read_to_string(&path) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("read {}: {e}", path.display());
                std::process::exit(2);
            }
        };
        let suite: BenchmarkSuite = match serde_json::from_str(&text) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("parse {}: {e}", path.display());
                std::process::exit(2);
            }
        };
        let names: Vec<&str> = suite.benchmarks.iter().map(|b| b.name.as_str()).collect();
        if let Err(e) = generate_chart_html(&suite) {
            eprintln!("Failed to generate charts: {e}");
            std::process::exit(1);
        }
        println!(
            "charts regenerated from {} ({})",
            path.display(),
            names.join(", ")
        );
        std::process::exit(0);
    }

    // Child mode: one target, one process. The result goes to stdout as JSON so
    // the parent can collect it without sharing this process's heap.
    if let Some(ref target_name) = cli.single_target {
        if cli.disable_trace {
            rayzor_runtime::haxe_sys::set_trace_enabled(false);
        }
        let Some(target) = all_targets_list.iter().find(|t| t.name() == target_name) else {
            eprintln!("unknown target: {target_name}");
            std::process::exit(2);
        };
        let Some(bench_name) = cli.benchmark.as_ref() else {
            eprintln!("--single-target requires a benchmark");
            std::process::exit(2);
        };
        set_call_cost_flags(bench_name);
        let Some(bench) = load_benchmark(bench_name) else {
            eprintln!("failed to load benchmark: {bench_name}");
            std::process::exit(2);
        };
        match run_benchmark(&bench, *target) {
            Ok(result) => {
                println!("__RESULT_JSON__{}", serde_json::to_string(&result).unwrap());
                std::process::exit(0);
            }
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1);
            }
        }
    }

    // --list: show available benchmarks and targets, then exit
    if cli.list {
        let available = list_benchmarks();
        println!("Available benchmarks:");
        for b in &available {
            println!("  {}", b);
        }
        println!("\nAvailable targets:");
        for t in &all_targets_list {
            println!("  {:<30} {}", t.name(), t.description());
        }
        return;
    }

    println!("{}", "=".repeat(70));
    println!("           Rayzor Benchmark Suite");
    println!("{}", "=".repeat(70));
    println!();

    if cli.disable_trace {
        rayzor_runtime::haxe_sys::set_trace_enabled(false);
        unsafe { std::env::set_var("RAYZOR_DISABLE_TRACE", "1") };
    }

    // Get available benchmarks
    let available = list_benchmarks();
    println!("Available benchmarks: {}", available.join(", "));

    if haxe_available() {
        println!("Haxe CLI detected — including Haxe targets");
    } else {
        println!("Haxe CLI not found — skipping Haxe targets (install haxe to enable)");
    }
    println!();

    // Select benchmarks to run
    let benchmarks_to_run: Vec<String> = if let Some(ref name) = cli.benchmark {
        if available.contains(name) {
            vec![name.clone()]
        } else {
            eprintln!(
                "Unknown benchmark: {}. Available: {}",
                name,
                available.join(", ")
            );
            std::process::exit(2);
        }
    } else {
        available
    };

    // Filter targets by --targets flag (comma-separated)
    let has_target_filter = cli.targets.is_some();
    let all_targets: Vec<Target> = if let Some(ref target_names) = cli.targets {
        let filtered: Vec<Target> = all_targets_list
            .iter()
            .filter(|t| target_names.iter().any(|name| t.name() == name.as_str()))
            .copied()
            .collect();
        let unknown: Vec<&String> = target_names
            .iter()
            .filter(|name| !all_targets_list.iter().any(|t| t.name() == name.as_str()))
            .collect();
        if !unknown.is_empty() {
            eprintln!(
                "Unknown target(s): {}. Available: {}",
                unknown
                    .iter()
                    .map(|s| s.as_str())
                    .collect::<Vec<_>>()
                    .join(", "),
                all_targets_list
                    .iter()
                    .map(|t| t.name())
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            std::process::exit(2);
        }
        filtered
    } else {
        all_targets_list
    };

    println!(
        "Running {} benchmarks x up to {} targets",
        benchmarks_to_run.len(),
        all_targets.len()
    );
    println!(
        "Warmup: {} runs, Benchmark: {} runs",
        WARMUP_RUNS, BENCH_RUNS
    );
    if cli.disable_trace {
        println!("Trace output disabled for Rayzor targets");
    }
    println!();

    let sys_info = get_system_info();
    print_system_info(&sys_info);

    let mut suite = BenchmarkSuite {
        date: chrono::Local::now().format("%Y-%m-%d").to_string(),
        system_info: Some(sys_info),
        benchmarks: Vec::new(),
    };
    let mut failures = 0;

    for bench_name in &benchmarks_to_run {
        println!("{}", "-".repeat(70));
        println!("Benchmark: {}", bench_name);
        println!("{}", "-".repeat(70));

        let bench = match load_benchmark(bench_name) {
            Some(b) => b,
            None => {
                eprintln!("  Failed to load benchmark: {}", bench_name);
                failures += 1;
                continue;
            }
        };

        set_call_cost_flags(bench_name);

        // Filter targets for this benchmark
        // Skip standalone interpreter for heavy benchmarks (millions of iterations too slow)
        // Tiered mode handles interpreter → Cranelift handoff automatically
        let is_heavy = is_heavy_benchmark(bench_name);
        let has_precompiled = has_precompiled_bundle(bench_name);

        let has_haxe_source = get_haxe_source(bench_name).is_some();

        let mut targets: Vec<Target> = if has_target_filter {
            // When --targets is specified, use exactly the requested targets
            all_targets.clone()
        } else {
            // Default: filter heavy benchmarks, filter Haxe/precompiled without sources/bundles
            let mut t: Vec<Target> = all_targets
                .iter()
                .filter(|t| !is_heavy || !matches!(t, Target::RayzorInterpreter))
                .filter(|t| !t.is_haxe() || has_haxe_source)
                .filter(|t| {
                    !matches!(
                        t,
                        Target::RayzorPrecompiled | Target::RayzorPrecompiledTiered
                    ) || has_precompiled
                })
                .copied()
                .collect();

            if has_precompiled {
                println!("  (Precompiled .rzb bundle found - testing AOT and AOT+tiered)\n");
            }

            if is_heavy {
                println!(
                    "  (Standalone interpreter skipped - tiered mode shows full progression)\n"
                );
            }
            t
        };

        // Run all targets sequentially to avoid CPU contention between benchmarks.
        // This ensures each target gets full CPU resources for accurate measurement.
        let mut results = Vec::new();

        for target in &targets {
            println!("  Running {} ...", target.name());

            // Each target gets its own process. Run in-process and every
            // target's heap is still resident when the next one starts, so
            // several backends' worth of whatever a benchmark leaks accumulate
            // in one address space. A child bounds the suite to a single
            // target, and isolates a crash in one backend from the rest.
            let result = run_benchmark_isolated(&bench, *target, cli.disable_trace);
            match result {
                Ok(bench_result) => {
                    println!("  [DONE] {} ({})", target.name(), target.description());
                    println!(
                        "         Compile: {:.2}ms, Execute: {:.2}ms, Total: {:.2}ms\n",
                        bench_result.compile_time_ms,
                        bench_result.runtime_ms,
                        bench_result.total_time_ms
                    );
                    results.push(bench_result);
                }
                Err(e) => {
                    eprintln!("  [FAIL] {}: {}\n", target.name(), e);
                    failures += 1;
                }
            }

            // Brief pause between targets to let the allocator reclaim memory and
            // reduce fragmentation-related crashes (intermittent malloc errors).
            std::thread::sleep(std::time::Duration::from_millis(100));
        }

        // Sort results by target name for consistent ordering
        results.sort_by(|a, b| a.target.cmp(&b.target));

        print_results(&results);

        suite.benchmarks.push(BenchmarkResults {
            name: bench_name.clone(),
            results: results.clone(),
        });
    }

    // Save results
    println!("\n{}", "=".repeat(70));
    println!("Saving results...");

    let merged_suite = match save_results(&suite) {
        Ok(merged) => merged,
        Err(e) => {
            eprintln!("Failed to save results: {}", e);
            failures += 1;
            suite.clone()
        }
    };

    if let Err(e) = generate_chart_html(&merged_suite) {
        eprintln!("Failed to generate charts: {}", e);
        failures += 1;
    }

    if cli.json {
        println!("\nJSON Output:");
        println!(
            "{}",
            serde_json::to_string_pretty(&merged_suite).unwrap_or_default()
        );
    }
    if cli.strict && failures > 0 {
        eprintln!("Benchmark run failed: {failures} error(s)");
        std::process::exit(1);
    }
}
