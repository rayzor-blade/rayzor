//! AOT (Ahead-of-Time) Compiler for Rayzor
//!
//! Compiles Haxe source files to native executables via LLVM.
//! Supports cross-compilation to any LLVM target triple.

#[cfg(feature = "llvm-backend")]
use inkwell::context::Context;
#[cfg(feature = "llvm-backend")]
use inkwell::targets::RelocMode;

use crate::compilation::{CompilationConfig, CompilationUnit};
use crate::compiler_plugin::CompilerPlugin;
use crate::ir::IrModule;
use crate::ir::optimization::{OptimizationLevel, PassManager, strip_stack_trace_updates};
use crate::ir::tree_shake;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Output format for AOT compilation
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OutputFormat {
    /// Linked native executable (default)
    Executable,
    /// Object file (.o) — user links manually
    ObjectFile,
    /// LLVM IR text (.ll)
    LlvmIr,
    /// LLVM bitcode (.bc)
    LlvmBitcode,
    /// Native assembly (.s)
    Assembly,
    /// C source code compiled with gcc/g++ (no LLVM dependency)
    CSource,
}

/// Result of AOT compilation
pub struct AotOutput {
    pub path: PathBuf,
    pub format: OutputFormat,
    pub target_triple: String,
    pub code_size: u64,
}

/// LLVM IR effort, independent of MIR and machine-code generation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LlvmOptimizationLevel {
    O0,
    O1,
    O2,
    O3,
    Size,
    MinSize,
}

impl LlvmOptimizationLevel {
    pub fn default_mir_level(self) -> OptimizationLevel {
        match self {
            Self::O0 => OptimizationLevel::O0,
            Self::O1 => OptimizationLevel::O1,
            Self::O3 => OptimizationLevel::O3,
            _ => OptimizationLevel::O2,
        }
    }

    #[cfg(feature = "llvm-backend")]
    pub(crate) fn pipeline(self) -> &'static str {
        match self {
            Self::O0 => "default<O0>",
            Self::O1 => "default<O1>",
            Self::O2 => "default<O2>",
            Self::O3 => "default<O3>",
            Self::Size => "default<Os>",
            Self::MinSize => "default<Oz>",
        }
    }
}

impl From<OptimizationLevel> for LlvmOptimizationLevel {
    fn from(level: OptimizationLevel) -> Self {
        match level {
            OptimizationLevel::O0 => Self::O0,
            OptimizationLevel::O1 => Self::O1,
            OptimizationLevel::O2 => Self::O2,
            OptimizationLevel::O3 => Self::O3,
        }
    }
}

impl std::str::FromStr for LlvmOptimizationLevel {
    type Err = String;
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "0" => Ok(Self::O0),
            "1" => Ok(Self::O1),
            "2" => Ok(Self::O2),
            "3" => Ok(Self::O3),
            "s" => Ok(Self::Size),
            "z" => Ok(Self::MinSize),
            _ => Err("optimization level must be 0, 1, 2, 3, s or z".into()),
        }
    }
}

impl std::fmt::Display for LlvmOptimizationLevel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::O0 => "0",
            Self::O1 => "1",
            Self::O2 => "2",
            Self::O3 => "3",
            Self::Size => "s",
            Self::MinSize => "z",
        })
    }
}

#[cfg(feature = "llvm-backend")]
fn llvm_level(level: OptimizationLevel) -> inkwell::OptimizationLevel {
    match level {
        OptimizationLevel::O0 => inkwell::OptimizationLevel::None,
        OptimizationLevel::O1 => inkwell::OptimizationLevel::Less,
        OptimizationLevel::O2 => inkwell::OptimizationLevel::Default,
        OptimizationLevel::O3 => inkwell::OptimizationLevel::Aggressive,
    }
}

/// AOT compiler configuration
pub struct AotCompiler {
    /// Target triple (None = host)
    pub target_triple: Option<String>,
    /// MIR optimization level
    pub opt_level: OptimizationLevel,
    /// LLVM IR effort; defaults to the MIR level.
    pub llvm_opt_level: Option<LlvmOptimizationLevel>,
    /// Machine-code effort; defaults to the LLVM level (O2 for size modes).
    pub codegen_opt_level: Option<OptimizationLevel>,
    /// Output format
    pub output_format: OutputFormat,
    /// Whether to tree-shake unused code
    pub strip: bool,
    /// Verbose output
    pub verbose: bool,
    /// Custom linker path
    pub linker: Option<String>,
    /// Path to librayzor_runtime.a
    pub runtime_dir: Option<PathBuf>,
    /// Sysroot for cross-compilation
    pub sysroot: Option<PathBuf>,
    /// Strip debug symbols from binary
    pub strip_symbols: bool,
    /// Enable BLADE incremental compilation.
    pub enable_cache: bool,
    /// Directory for BLADE artifacts.
    pub cache_dir: Option<PathBuf>,
    /// Extra source directories (class paths) for import resolution
    pub extra_source_dirs: Vec<PathBuf>,
    /// Native libraries that provide symbols for compiler plugins
    pub native_link_libs: Vec<PathBuf>,
}

impl Default for AotCompiler {
    fn default() -> Self {
        Self {
            target_triple: None,
            opt_level: OptimizationLevel::O2,
            llvm_opt_level: None,
            codegen_opt_level: None,
            output_format: OutputFormat::Executable,
            strip: true,
            verbose: false,
            linker: None,
            runtime_dir: None,
            sysroot: None,
            strip_symbols: false,
            enable_cache: true,
            cache_dir: None,
            extra_source_dirs: Vec::new(),
            native_link_libs: Vec::new(),
        }
    }
}

impl AotCompiler {
    fn prepare_modules(
        &self,
        source_files: &[String],
        plugins: Vec<Box<dyn CompilerPlugin + 'static>>,
    ) -> Result<Vec<IrModule>, String> {
        let mut config = CompilationConfig {
            enable_cache: self.enable_cache,
            cache_dir: self.cache_dir.clone(),
            use_library_state: true,
            ..CompilationConfig::default()
        };
        config.pipeline_config = config.pipeline_config.skip_analysis();
        config.emit_safety_warnings = false;
        let mut unit = CompilationUnit::new(config);

        for dir in &self.extra_source_dirs {
            unit.add_source_path(dir.clone());
        }

        for plugin in plugins {
            unit.register_compiler_plugin(plugin);
        }

        unit.load_stdlib()
            .map_err(|e| format!("Failed to load stdlib: {}", e))?;

        for source_file in source_files {
            let source = std::fs::read_to_string(source_file)
                .map_err(|e| format!("Failed to read {}: {}", source_file, e))?;
            unit.add_file(&source, source_file)
                .map_err(|e| format!("Failed to add {}: {}", source_file, e))?;
        }

        unit.lower_to_tast().map_err(|errors| {
            unit.print_compilation_errors(&errors);
            format!("Compilation failed with {} error(s)", errors.len())
        })?;

        unit.finalize_mir_references();

        let mir_modules = unit.take_mir_modules();
        if mir_modules.is_empty() {
            return Err("No MIR modules generated".to_string());
        }

        Ok(mir_modules)
    }

    /// Compile Haxe source files to native output.
    #[cfg(feature = "llvm-backend")]
    pub fn compile(
        &self,
        source_files: &[String],
        output_path: &Path,
    ) -> Result<AotOutput, String> {
        self.compile_with_plugins(source_files, output_path, Vec::new())
    }

    /// Compile Haxe source files to native output with compiler plugins.
    #[cfg(feature = "llvm-backend")]
    pub fn compile_with_plugins(
        &self,
        source_files: &[String],
        output_path: &Path,
        plugins: Vec<Box<dyn CompilerPlugin + 'static>>,
    ) -> Result<AotOutput, String> {
        use crate::codegen::llvm_aot_backend;
        use crate::codegen::llvm_jit_backend::LLVMJitBackend;
        use std::time::Instant;

        let t0 = Instant::now();
        // RAYZOR_AOT_PROFILE reports stage timings without changing compilation.
        let profiling = std::env::var_os("RAYZOR_AOT_PROFILE").is_some();
        let mut previous = t0;
        let mut stage = |name: &str| {
            let now = Instant::now();
            if profiling {
                eprintln!(
                    "aot-profile: phase={name} ms={:.3}",
                    now.duration_since(previous).as_secs_f64() * 1000.0
                );
            }
            previous = now;
        };

        // --- Phase 1: Parse and compile to MIR ---
        if self.verbose {
            println!("  Parsing and lowering to MIR...");
        }

        let mut modules = self.prepare_modules(source_files, plugins)?;
        stage("frontend");

        // --- Phase 2: Find entry point ---
        let (entry_module_name, entry_function_name) = find_entry_point(&modules)?;
        if self.verbose {
            println!(
                "  Entry point: {}::{}",
                entry_module_name, entry_function_name
            );
        }

        // --- Phase 3: Tree-shake (before optimization to avoid optimizing dead code) ---
        if self.strip {
            if self.verbose {
                println!("  Tree-shaking...");
            }
            let stats = tree_shake::tree_shake_bundle(
                &mut modules,
                &entry_module_name,
                &entry_function_name,
            );
            if self.verbose {
                println!(
                    "    Removed: {} functions, {} externs, {} globals, {} empty modules",
                    stats.functions_removed,
                    stats.extern_functions_removed,
                    stats.globals_removed,
                    stats.modules_removed
                );
                println!(
                    "    Kept: {} functions, {} externs",
                    stats.functions_kept, stats.extern_functions_kept
                );
            }
        }

        // --- Phase 4: MIR optimizations ---
        if self.verbose {
            println!("  Applying MIR optimizations ({:?})...", self.opt_level);
        }
        let mut pass_manager = PassManager::for_level(self.opt_level);
        for module in &mut modules {
            let _ = pass_manager.run(module);
            if self.opt_level != OptimizationLevel::O0 {
                let _ = strip_stack_trace_updates(module);
            }
        }

        stage("mir");

        // --- Phase 5: LLVM compilation ---
        if std::env::var_os("RAYZOR_DUMP_MIR").is_some() {
            for module in &modules {
                eprintln!("{}", crate::ir::dump::dump_module(module));
            }
        }
        if self.verbose {
            println!("  Compiling to LLVM IR...");
        }

        llvm_aot_backend::init_llvm_aot();

        let ir_opt = self.llvm_opt_level.unwrap_or_else(|| self.opt_level.into());
        let llvm_opt = llvm_level(ir_opt.default_mir_level());
        let codegen_opt = llvm_level(self.codegen_opt_level.unwrap_or(ir_opt.default_mir_level()));

        let target = llvm_aot_backend::AotTarget::new(self.target_triple.as_deref());
        let context = Context::create();
        let mut backend = LLVMJitBackend::with_aot_mode(&context, llvm_opt, &target)?;

        // Emit every body eagerly; JIT promotion budgets do not apply.
        backend.seed_indirect_targets(&modules);
        for module in &modules {
            backend.declare_module(module)?;
        }
        for module in &modules {
            backend.compile_module_bodies(module)?;
        }

        backend.namespace_aot_functions();

        // Find the LLVM function name for the entry point
        let entry_llvm_name = find_entry_llvm_name(&backend, &modules, &entry_function_name)?;
        let startup_llvm_names = find_startup_llvm_names(&backend, &modules);
        stage("llvm-ir");

        // --- Phase 6: AOT-specific emit via llvm_aot_backend ---
        let module = backend.get_module();

        if self.output_format == OutputFormat::Executable
            || self.output_format == OutputFormat::ObjectFile
        {
            let obj_path = if self.output_format == OutputFormat::Executable {
                output_path.with_extension("o")
            } else {
                output_path.to_path_buf()
            };

            if self.verbose {
                println!("  Optimizing and emitting object file...");
            }

            llvm_aot_backend::optimize_module_with_level(module, &target, ir_opt)?;
            stage("llvm-opt");
            // The main() wrapper is added after optimization, so the entry
            // is optimized in the same context as under the JIT.
            if self.output_format == OutputFormat::Executable {
                llvm_aot_backend::generate_main_wrapper(
                    module,
                    &entry_llvm_name,
                    &startup_llvm_names,
                )?;
            }
            llvm_aot_backend::compile_to_object_file(
                module,
                &obj_path,
                &target,
                RelocMode::PIC,
                codegen_opt,
            )?;
            stage("codegen");

            if self.output_format == OutputFormat::Executable {
                if self.verbose {
                    println!("  Linking...");
                }
                self.link_executable(&obj_path, output_path)?;
                let _ = std::fs::remove_file(&obj_path);
                stage("link");
            }
        } else {
            // For IR/bitcode/asm output, use inkwell directly
            llvm_aot_backend::optimize_module_with_level(module, &target, ir_opt)?;
            stage("llvm-opt");

            if self.output_format == OutputFormat::Executable {
                llvm_aot_backend::generate_main_wrapper(
                    module,
                    &entry_llvm_name,
                    &startup_llvm_names,
                )?;
            }

            match self.output_format {
                OutputFormat::LlvmIr => {
                    if self.verbose {
                        println!("  Emitting LLVM IR...");
                    }
                    llvm_aot_backend::emit_llvm_ir(module, output_path)?;
                }
                OutputFormat::LlvmBitcode => {
                    if self.verbose {
                        println!("  Emitting LLVM bitcode...");
                    }
                    llvm_aot_backend::emit_llvm_bitcode(module, output_path)?;
                }
                OutputFormat::Assembly => {
                    if self.verbose {
                        println!("  Emitting assembly...");
                    }
                    llvm_aot_backend::emit_assembly(module, output_path, &target, codegen_opt)?;
                }
                _ => unreachable!(),
            }
            stage("emit");
        }

        let elapsed = t0.elapsed();
        let code_size = std::fs::metadata(output_path).map(|m| m.len()).unwrap_or(0);

        if self.verbose {
            println!("  Done in {:?}", elapsed);
        }

        Ok(AotOutput {
            path: output_path.to_path_buf(),
            format: self.output_format,
            target_triple: target.triple().to_string(),
            code_size,
        })
    }

    /// Link an object file into a native executable
    fn link_executable(&self, obj_path: &Path, output_path: &Path) -> Result<(), String> {
        let linker = self.find_linker()?;
        let runtime_path = self.find_runtime()?;

        let mut cmd = Command::new(&linker);

        // Output path
        cmd.arg("-o").arg(output_path);

        // Object file
        cmd.arg(obj_path);

        // Runtime library (static)
        cmd.arg(&runtime_path);
        for native_lib in &self.native_link_libs {
            cmd.arg(native_lib);
        }

        // Optimization level for linker (matches LLVM codegen optimization)
        let opt_flag = match self.opt_level {
            OptimizationLevel::O0 => "-O0",
            OptimizationLevel::O1 => "-O1",
            OptimizationLevel::O2 => "-O2",
            OptimizationLevel::O3 => "-O3",
        };
        cmd.arg(opt_flag);

        // Cross-compilation target
        // Only a cross link names the target; gcc rejects `--target`.
        if let Some(triple) = self.cross_triple() {
            cmd.arg(format!("--target={}", triple));
        }

        // Platform-specific linker flags
        let triple_str = self.target_triple.as_deref().unwrap_or("");
        self.configure_toolchain_sysroot(&mut cmd, triple_str)?;
        if triple_str.contains("darwin") || triple_str.is_empty() && cfg!(target_os = "macos") {
            // macOS
            cmd.args(["-lSystem", "-lc", "-lm", "-lpthread"]);
            cmd.args(["-framework", "CoreFoundation", "-framework", "Security"]);
        } else if triple_str.contains("windows") {
            // Windows
            cmd.args(["kernel32.lib", "ws2_32.lib", "userenv.lib", "bcrypt.lib"]);
        } else {
            // Linux / other Unix
            if self.linker.is_none() && self.cross_triple().is_none() {
                cmd.args(lld_flags());
            }
            cmd.args(["-lc", "-lm", "-lpthread", "-ldl"]);
        }

        // Strip debug symbols
        if self.strip_symbols {
            cmd.arg("-s");
        }

        if self.verbose {
            println!("    {}", format_command(&cmd));
        }

        let output = cmd
            .output()
            .map_err(|e| format!("Failed to run linker: {}", e))?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(format!("Linking failed:\n{}", stderr));
        }

        Ok(())
    }

    /// Find a suitable linker
    fn find_linker(&self) -> Result<String, String> {
        if let Some(ref linker) = self.linker {
            return Ok(linker.clone());
        }

        // `$CC` first, then common drivers. Only the link runs through one:
        // it knows where the platform's startup files and libc live.
        let from_env = std::env::var("CC").ok().filter(|cc| !cc.is_empty());
        for candidate in from_env
            .iter()
            .map(String::as_str)
            .chain(["clang", "gcc", "cc"])
        {
            if Command::new(candidate)
                .arg("--version")
                .env_remove("SDKROOT")
                .output()
                .map(|o| o.status.success())
                .unwrap_or(false)
            {
                return Ok(candidate.to_string());
            }
        }

        Err("No linker found. Install clang or gcc, or pass --linker <path>.".to_string())
    }

    fn configure_toolchain_sysroot(
        &self,
        cmd: &mut Command,
        target_triple: &str,
    ) -> Result<(), String> {
        if target_triple.contains("darwin") || target_triple.is_empty() && cfg!(target_os = "macos")
        {
            if let Some(sdk) = self.resolve_macos_sdk_path()? {
                cmd.arg("-isysroot").arg(&sdk);
                // Prevent clang from inheriting a stale SDKROOT such as
                // /Library/Developer/CommandLineTools/SDKs/MacOSX26.sdk.
                cmd.env("SDKROOT", &sdk);
            } else {
                cmd.env_remove("SDKROOT");
            }
        } else if let Some(ref sysroot) = self.sysroot {
            if !sysroot.exists() {
                return Err(format!("AOT sysroot does not exist: {}", sysroot.display()));
            }
            cmd.arg(format!("--sysroot={}", sysroot.display()));
        }

        Ok(())
    }

    fn resolve_macos_sdk_path(&self) -> Result<Option<PathBuf>, String> {
        if let Some(ref sysroot) = self.sysroot {
            if sysroot.exists() {
                return Ok(Some(sysroot.clone()));
            }
            return Err(format!("AOT sysroot does not exist: {}", sysroot.display()));
        }

        if let Ok(sdkroot) = std::env::var("SDKROOT") {
            let path = PathBuf::from(sdkroot);
            if path.exists() {
                return Ok(Some(path));
            }
        }

        if cfg!(target_os = "macos") {
            let output = Command::new("xcrun")
                .args(["--sdk", "macosx", "--show-sdk-path"])
                .output();
            if let Ok(output) = output {
                if output.status.success() {
                    let path = String::from_utf8_lossy(&output.stdout).trim().to_string();
                    if !path.is_empty() {
                        let path = PathBuf::from(path);
                        if path.exists() {
                            return Ok(Some(path));
                        }
                    }
                }
            }
        }

        Ok(None)
    }

    /// The requested triple when it is not this host's.
    fn cross_triple(&self) -> Option<&str> {
        let triple = self.target_triple.as_deref()?;
        #[cfg(feature = "llvm-backend")]
        if crate::codegen::llvm_aot_backend::AotTarget::new(Some(triple)).is_native() {
            return None;
        }
        Some(triple)
    }

    /// Find the runtime static library
    fn find_runtime(&self) -> Result<PathBuf, String> {
        // 1. Explicit --runtime-dir
        if let Some(ref dir) = self.runtime_dir {
            let path = dir.join("librayzor_runtime.a");
            if path.exists() {
                return Ok(path);
            }
            return Err(format!(
                "librayzor_runtime.a not found in {}",
                dir.display()
            ));
        }

        // 2. RAYZOR_RUNTIME_DIR env var
        if let Ok(dir) = std::env::var("RAYZOR_RUNTIME_DIR") {
            let path = PathBuf::from(&dir).join("librayzor_runtime.a");
            if path.exists() {
                return Ok(path);
            }
        }

        // A cross build links the runtime built for its triple, which Cargo
        // writes under `target/<triple>/<profile>/`; the host's archive would
        // only fail at link time.
        if let Some(triple) = self.cross_triple() {
            let mut roots = vec![PathBuf::from("target")];
            if let Some(target_dir) = std::env::current_exe()
                .ok()
                .and_then(|exe| exe.parent()?.parent().map(Path::to_path_buf))
            {
                roots.insert(0, target_dir);
            }
            for root in &roots {
                for profile in &["release", "debug"] {
                    let dir = root.join(triple).join(profile);
                    for path in [
                        dir.join("deps/librayzor_runtime.a"),
                        dir.join("librayzor_runtime.a"),
                    ] {
                        if path.exists() {
                            return Ok(path);
                        }
                    }
                }
            }
            return Err(format!(
                "librayzor_runtime.a for {triple} not found. Build it with:\n  \
                 cargo build --release -p rayzor-runtime --target {triple}\n\
                 Or pass --runtime-dir <path>"
            ));
        }

        // 3. Check relative to executable location first so release binaries prefer
        // the matching release runtime archive in Cargo's deps output.
        if let Ok(exe_path) = std::env::current_exe() {
            if let Some(exe_dir) = exe_path.parent() {
                let mut candidates = vec![
                    exe_dir.join("librayzor_runtime.a"),
                    exe_dir.join("deps").join("librayzor_runtime.a"),
                ];
                if let Some(parent) = exe_dir.parent() {
                    candidates.push(parent.join("librayzor_runtime.a"));
                    candidates.push(parent.join("deps").join("librayzor_runtime.a"));
                }
                for path in candidates {
                    if path.exists() {
                        return Ok(path);
                    }
                }
            }
        }

        // 4. Check relative to cargo workspace (release first, then debug; deps
        // before root to match Cargo's normal staticlib layout).
        for profile in &["release", "debug"] {
            for path in [
                PathBuf::from(format!("target/{}/deps/librayzor_runtime.a", profile)),
                PathBuf::from(format!("target/{}/librayzor_runtime.a", profile)),
            ] {
                if path.exists() {
                    return Ok(path);
                }
            }
        }

        Err("librayzor_runtime.a not found. Build it with:\n  \
             cargo build --release -p rayzor-runtime\n\
             Or pass --runtime-dir <path>"
            .to_string())
    }

    #[cfg(not(feature = "llvm-backend"))]
    pub fn compile(
        &self,
        _source_files: &[String],
        _output_path: &Path,
    ) -> Result<AotOutput, String> {
        Err("AOT compilation requires the llvm-backend feature. \
             Rebuild with: cargo build --features llvm-backend"
            .to_string())
    }
    /// Compile Haxe source files to C, then compile with gcc/g++.
    /// Does NOT require the LLVM backend.
    pub fn compile_c(
        &self,
        source_files: &[String],
        output_path: &Path,
    ) -> Result<AotOutput, String> {
        self.compile_c_with_plugins(source_files, output_path, Vec::new())
    }

    /// Compile Haxe source files to C with compiler plugins, then compile with gcc/g++.
    pub fn compile_c_with_plugins(
        &self,
        source_files: &[String],
        output_path: &Path,
        plugins: Vec<Box<dyn CompilerPlugin + 'static>>,
    ) -> Result<AotOutput, String> {
        use crate::codegen::c_backend::CBackend;
        use std::process::Command;
        use std::time::Instant;

        let t0 = Instant::now();
        let mut modules = self.prepare_modules(source_files, plugins)?;

        let t_frontend = if self.verbose {
            t0.elapsed()
        } else {
            std::time::Duration::ZERO
        };

        // --- Phase 2: Find entry point ---
        let (_entry_module_name, entry_function_name) = find_entry_point(&modules)?;

        // --- Phase 3: Tree-shake (before optimization to avoid optimizing dead code) ---
        if self.strip {
            tree_shake::tree_shake_bundle(&mut modules, &_entry_module_name, &entry_function_name);
        }

        // --- Phase 4: MIR optimizations ---
        let mut pass_manager = PassManager::for_level(self.opt_level);
        for module in &mut modules {
            let _ = pass_manager.run(module);
            if self.opt_level != OptimizationLevel::O0 {
                let _ = strip_stack_trace_updates(module);
            }
        }

        let t_mir = if self.verbose {
            t0.elapsed()
        } else {
            std::time::Duration::ZERO
        };

        // --- Phase 5: Emit C source ---
        // Find startup functions
        let startup_funcs: Vec<String> = modules
            .iter()
            .flat_map(|m| {
                m.functions.values().filter_map(|f| {
                    if f.name == "__vtable_init__" || f.name == "__init__" {
                        Some(f.name.clone())
                    } else {
                        None
                    }
                })
            })
            .collect();

        let c_source = CBackend::emit_modules(&modules, &entry_function_name, &startup_funcs)?;
        let t_emit = if self.verbose {
            t0.elapsed()
        } else {
            std::time::Duration::ZERO
        };

        // If output format is CSource, just write the .c file
        if self.output_format == OutputFormat::CSource {
            let c_path = output_path.with_extension("c");
            std::fs::write(&c_path, &c_source)
                .map_err(|e| format!("Failed to write C source: {}", e))?;
            let code_size = c_source.len() as u64;
            return Ok(AotOutput {
                path: c_path,
                format: OutputFormat::CSource,
                target_triple: "native".to_string(),
                code_size,
            });
        }

        // --- Phase 6: Compile C with gcc ---
        if self.verbose {
            println!("  Compiling with gcc...");
        }

        let c_path = std::env::temp_dir().join("rayzor_aot_c.c");
        std::fs::write(&c_path, &c_source)
            .map_err(|e| format!("Failed to write temp C source: {}", e))?;

        let cc = std::env::var("CC").unwrap_or_else(|_| "cc".to_string());
        // Cap gcc at -O2 max — O3 adds significant compile time (~200ms) with
        // marginal runtime benefit. For very large files, cap at -O1 to prevent OOM.
        let opt_flag = if c_source.len() > 150_000 {
            "-O1"
        } else {
            match self.opt_level {
                OptimizationLevel::O0 => "-O0",
                OptimizationLevel::O1 => "-O1",
                _ => "-O2",
            }
        };

        // Find runtime library
        let runtime_lib = self.find_runtime()?;

        let mut cmd = Command::new(&cc);
        cmd.arg("-o").arg(output_path);
        cmd.arg(&c_path);
        cmd.arg(&runtime_lib);
        for native_lib in &self.native_link_libs {
            cmd.arg(native_lib);
        }
        cmd.arg(opt_flag);
        cmd.arg("-pipe"); // Use pipes instead of temp files for speed
        cmd.arg("-ffp-contract=off");
        cmd.arg("-Wno-int-conversion");
        cmd.arg("-Wno-incompatible-pointer-types");
        cmd.arg("-lm");

        // Only a cross link names the target; gcc rejects `--target`.
        if let Some(triple) = self.cross_triple() {
            cmd.arg(format!("--target={}", triple));
        }
        let triple_str = self.target_triple.as_deref().unwrap_or("");
        self.configure_toolchain_sysroot(&mut cmd, triple_str)?;

        // Platform-specific flags
        #[cfg(target_os = "linux")]
        {
            cmd.arg("-lpthread").arg("-ldl");
        }
        #[cfg(target_os = "macos")]
        {
            cmd.arg("-framework").arg("CoreFoundation");
            cmd.arg("-framework").arg("Security");
        }

        let compile_out = cmd
            .output()
            .map_err(|e| format!("Failed to run {}: {}", cc, e))?;

        // Clean up temp file
        let _ = std::fs::remove_file(&c_path);

        if !compile_out.status.success() {
            let stderr = String::from_utf8_lossy(&compile_out.stderr);
            return Err(format!("C compilation failed:\n{}", stderr));
        }

        let code_size = std::fs::metadata(output_path).map(|m| m.len()).unwrap_or(0);

        if self.verbose {
            let t_total = t0.elapsed();
            println!(
                "  Timing: frontend={:.0}ms mir={:.0}ms emit={:.0}ms gcc={:.0}ms total={:.0}ms ({}KB C)",
                t_frontend.as_secs_f64() * 1000.0,
                (t_mir - t_frontend).as_secs_f64() * 1000.0,
                (t_emit - t_mir).as_secs_f64() * 1000.0,
                (t_total - t_emit).as_secs_f64() * 1000.0,
                t_total.as_secs_f64() * 1000.0,
                c_source.len() / 1024,
            );
        }

        Ok(AotOutput {
            path: output_path.to_path_buf(),
            format: OutputFormat::Executable,
            target_triple: "native".to_string(),
            code_size,
        })
    }
}

/// Find the entry point (module name, function name) from MIR modules
fn find_entry_point(modules: &[crate::ir::IrModule]) -> Result<(String, String), String> {
    // Search for a function named "main" in user modules (at the end)
    for module in modules.iter().rev() {
        for (_func_id, func) in &module.functions {
            if func.name == "main" || func.name.ends_with("_main") {
                return Ok((module.name.clone(), func.name.clone()));
            }
        }
    }
    Err("No entry point found. Define a main() function.".to_string())
}

/// Find the LLVM function name for the entry point
#[cfg(feature = "llvm-backend")]
fn find_entry_llvm_name(
    backend: &crate::codegen::llvm_jit_backend::LLVMJitBackend,
    modules: &[crate::ir::IrModule],
    entry_function_name: &str,
) -> Result<String, String> {
    // Get function symbols and find the one matching our entry point
    let symbols = backend.get_function_symbols();
    for (_id, name) in &symbols {
        if name == entry_function_name || name.ends_with(&format!("_{}", entry_function_name)) {
            return Ok(name.clone());
        }
    }

    // Also check if the mangled name exists directly in the module
    // The LLVM module may have mangled the name
    for module in modules.iter().rev() {
        for (func_id, func) in &module.functions {
            if func.name == entry_function_name || func.name.ends_with("_main") {
                if let Some(name) = symbols.get(func_id) {
                    return Ok(name.clone());
                }
            }
        }
    }

    Err(format!(
        "Entry function '{}' not found in compiled LLVM module",
        entry_function_name
    ))
}

#[cfg(feature = "llvm-backend")]
fn find_startup_llvm_names(
    backend: &crate::codegen::llvm_jit_backend::LLVMJitBackend,
    modules: &[crate::ir::IrModule],
) -> Vec<String> {
    use std::collections::BTreeSet;

    // Scan the LLVM module directly for defined startup hooks instead of
    // mapping per-MIR-module func_ids through the symbol table. Multi-module
    // builds emit one `__vtable_init__` per module — the backend dedupes the
    // LLVM symbol names by suffixing (`__vtable_init___<func_id>`), and the
    // id→symbol indirection used to drop all but the first couple, leaving
    // the interface-vtable registry unpopulated at runtime (every
    // iface-to-iface cast then returned a null fat pointer and the first
    // interface dispatch SIGSEGV'd).
    //
    // Order matters loosely: all vtable registrations run before user
    // `__init__` hooks, since static initializers may construct objects
    // that need interface dispatch.
    let mut vtable_inits = Vec::new();
    let mut user_inits = Vec::new();
    let mut seen = BTreeSet::new();

    let mut f = backend.get_module().get_first_function();
    while let Some(func) = f {
        let name = func.get_name().to_string_lossy().to_string();
        // Declarations (no body) are cross-module forward refs — skip.
        if func.count_basic_blocks() > 0 && seen.insert(name.clone()) {
            if name == "__vtable_init__" || name.starts_with("__vtable_init___") {
                vtable_inits.push(name);
            } else if name == "__init__" || name.starts_with("__init___") {
                user_inits.push(name);
            }
        }
        f = func.get_next_function();
    }

    let rank: Vec<u32> = modules
        .iter()
        .flat_map(|m| crate::ir::init_order::ordered_inits(m, "__init__"))
        .map(|id| id.0)
        .collect();
    user_inits.sort_by_key(|name| {
        name.strip_prefix("__init___")
            .and_then(|id| id.parse::<u32>().ok())
            .and_then(|id| rank.iter().position(|r| *r == id))
            .unwrap_or(usize::MAX)
    });
    vtable_inits.extend(user_inits);
    vtable_inits
}

fn format_command(cmd: &Command) -> String {
    let prog = cmd.get_program().to_string_lossy().to_string();
    let args: Vec<_> = cmd
        .get_args()
        .map(|a| a.to_string_lossy().to_string())
        .collect();
    format!("{} {}", prog, args.join(" "))
}

/// Driver flags that link an ELF executable with lld, when one is installed:
/// the driver still supplies the startup files and libc, and lld reads the
/// runtime archive far faster than the system's default linker.
fn lld_flags() -> Vec<String> {
    let on_path = std::env::var_os("PATH")
        .is_some_and(|path| std::env::split_paths(&path).any(|dir| dir.join("ld.lld").is_file()));
    if on_path {
        return vec!["-fuse-ld=lld".to_string()];
    }
    // Beside the LLVM this compiler was built against.
    let dirs = option_env!("LLVM_SYS_211_PREFIX")
        .map(|prefix| PathBuf::from(prefix).join("bin"))
        .into_iter()
        .chain([PathBuf::from("/usr/lib/llvm-21/bin")]);
    for dir in dirs {
        if dir.join("ld.lld").is_file() {
            return vec!["-fuse-ld=lld".to_string(), format!("-B{}", dir.display())];
        }
    }
    Vec::new()
}
