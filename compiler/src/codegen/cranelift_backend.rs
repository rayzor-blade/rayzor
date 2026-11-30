/// Cranelift JIT Backend
///
/// This backend translates MIR to Cranelift IR and performs JIT compilation.
/// Used for:
/// - Cold path execution (first call of functions)
/// - Development mode (fast iteration)
/// - Testing
///
/// Performance targets:
/// - Compilation: 50-200ms per function
/// - Runtime: 15-25x interpreter speed
use cranelift::prelude::*;
use cranelift_codegen::ir::{ArgumentPurpose, BlockArg, Function, Signature, StackSlot};
use cranelift_codegen::settings;
use cranelift_frontend::Variable;
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{DataDescription, DataId, FuncId, Linkage, Module};
use cranelift_native;
use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{
    AtomicRmwOp, IrBasicBlock, IrBlockId, IrControlFlowGraph, IrFunction, IrFunctionId, IrId,
    IrInstruction, IrModule, IrTerminator, IrType, IrValue,
};
use tracing::{debug, info, trace, warn};

/// Cranelift JIT backend for compiling MIR to native code
/// The import a compile that leaves `func` alone reaches it through.
pub fn served_symbol(func: IrFunctionId) -> String {
    format!("__rayzor_served_{}", func.0)
}

pub struct CraneliftBackend {
    /// Cranelift JIT module
    module: JITModule,

    /// Cranelift codegen context
    ctx: codegen::Context,

    /// Map from MIR function IDs to Cranelift function IDs
    function_map: BTreeMap<IrFunctionId, FuncId>,
    /// Names a trap stub can point at, so it can report which function it
    /// stands in for. Interned: one program can install a great many stubs.
    stub_name_data: BTreeMap<String, DataId>,

    /// Display name per Cranelift FuncId, captured at declare_function time
    /// for the JIT-symbol-map dump (RAYZOR_DUMP_JIT_MAP=1). Prefers
    /// `IrFunction.qualified_name` and falls back to `IrFunction.name`.
    funcid_display_name: BTreeMap<FuncId, String>,
    /// Functions translated to CLIF whose machine code is generated together,
    /// in parallel, at the end of a whole-module compile. `None` defines each
    /// function as it is translated.
    deferred_defines: Option<Vec<(FuncId, IrFunctionId, Function)>>,
    code_sizes: BTreeMap<FuncId, usize>,
    crash_registered: BTreeMap<FuncId, usize>,

    /// (file_id, line, column) per Cranelift FuncId — sourced from
    /// `IrFunction.source_location` at declare time. Dumped alongside
    /// the qname so off-line resolvers can map a PC to a Haxe source
    /// position.
    funcid_source_loc: BTreeMap<FuncId, (u32, u32, u32)>,

    /// Process-unique backend instance id (assigned at construction). Tags
    /// each row in the JIT symbol map so the off-line resolver can tell
    /// which backend a PC belongs to.
    backend_id: u64,

    /// Snapshot of (FuncId → last_dumped_address) for this backend. We
    /// only emit a new row when the address changes (tier-up moves code).
    dumped_funcids: BTreeMap<FuncId, usize>,

    /// Map from MIR value IDs to Cranelift values (per function)
    pub(super) value_map: BTreeMap<IrId, Value>,

    /// Map from closure registers (function pointers) to their environment pointers
    /// This is populated during MakeClosure and used during CallIndirect
    closure_environments: BTreeMap<IrId, Value>,

    /// Map from runtime function names to Cranelift function IDs
    /// Used for rayzor_malloc, rayzor_realloc, rayzor_free
    runtime_functions: BTreeMap<String, FuncId>,

    /// Target pointer size (32-bit or 64-bit) from ISA
    pointer_type: types::Type,

    /// Emit a back-edge probe at each resumable loop header, so a loop already
    /// running here can transfer into optimised code instead of finishing at
    /// this tier.
    emit_osr_probes: bool,

    /// When set, only these functions are compiled. Every other function with
    /// a body is an import named by [`served_symbol`], which the symbol
    /// lookup binds to the code already serving it.
    compile_only: Option<std::collections::BTreeSet<IrFunctionId>>,

    /// Module counter for unique function naming across multiple MIR modules
    /// Each MIR module starts function IDs from 0, so we need to disambiguate
    module_counter: usize,

    /// Set of Cranelift FuncIds that have already been defined (had their bodies compiled)
    defined_functions: BTreeSet<FuncId>,

    /// Forward-reference stubs (1 block / 0 instructions / Unreachable terminator)
    /// that we skipped compiling in compile_module's second pass. After all
    /// modules are compiled, the safety net at finalize() time installs a
    /// `define_trap_stub` for any of these whose Cranelift FuncId still has no
    /// body. The "real" stdlib impl that arrives in a later module compiles
    /// normally into the shared FuncId; only orphan stubs (no real-impl
    /// follow-up) get the trap fallback so finalize_definitions doesn't panic.
    /// See bugs_sys_call_in_generation_method (verdict workflow ws30c54xm).
    pending_stub_safety_net: Vec<(IrFunctionId, IrFunction)>,

    /// Functions that are used as FunctionRef/MakeClosure targets (vtable/closure).
    /// These MUST keep the env parameter. All other functions can skip it
    /// for faster direct calls (eliminates ~2 billion env=0 pushes in fibonacci).
    indirect_target_functions: BTreeSet<IrFunctionId>,

    /// Tracks which declared functions have env parameter (for call site matching)
    functions_with_env: BTreeSet<IrFunctionId>,

    /// The environment parameter for the current function being compiled
    /// This is used by ClosureEnv to access the environment
    current_env_param: Option<Value>,

    /// Map from string content to its DataId in the module
    /// Used to reuse string constants across functions
    string_data: BTreeMap<String, DataId>,

    /// Counter for unique string data names
    string_counter: usize,

    /// Map from qualified function names to Cranelift function IDs
    /// Used to link forward references to actual implementations
    /// Key is qualified name (e.g., "StringTools.unsafeCodeAt")
    qualified_name_to_func: BTreeMap<String, FuncId>,

    /// Per-function map from IrId to its liveness stack slot (1 byte, i8).
    /// Used to lower MarkMoved/CheckLive: slot=1 means live, slot=0 means moved.
    /// Cleared at the start of each `compile_function` call.
    liveness_slots: BTreeMap<IrId, StackSlot>,

    /// Per-function map from IrId to a user-visible variable name for use in
    /// `rayzor_panic_use_after_move` diagnostics. Populated from
    /// `IrFunction::locals` and `IrFunction::signature.parameters` at the
    /// start of each `compile_function` call. The CheckLive lowering looks up
    /// the name here (falling back to `<anon>`) so the panic data section
    /// interns one `DataId` per distinct *variable name* instead of one per
    /// `format!("{:?}", IrId(n))` call site (which produced a fresh DataId
    /// per CheckLive use with useless content like `IrId(123)`).
    liveness_names: BTreeMap<IrId, String>,

    /// Lowest and highest runtime symbol address handed to the JIT, kept for the
    /// reach probe below. A call into one of these is emitted as a 32-bit
    /// PC-relative displacement, so the distance from the JIT's code to this
    /// range is what decides whether the relocation can be encoded at all.
    symbol_addr_range: Option<(usize, usize)>,
}

/// Report how far the JIT's code landed from the runtime symbols it calls.
///
/// On x86-64 a call to a runtime symbol is `X86CallPCRel4`: a signed 32-bit
/// displacement, so the target has to sit within +/-2GB of the call site.
/// cranelift-jit reserves and emits out-of-range veneers for `Reloc::Arm64Call`
/// only; the x86 arm unwraps the conversion and aborts the process instead.
/// Whether the mapping lands in range depends on where the JIT's allocation
/// falls relative to the process image, which ASLR alone can change between
/// runs — so this records the actual distance rather than inferring it.
///
/// Enabled with `RAYZOR_JIT_RELOC_DEBUG=1`; costs nothing otherwise.
fn jit_reloc_debug_enabled() -> bool {
    std::env::var_os("RAYZOR_JIT_RELOC_DEBUG").is_some()
}

/// `RAYZOR_PERF_MAP=1` writes `/tmp/perf-<pid>.map`, which `perf report`
/// reads to name JIT code. Safe to run with; off by default.
pub(crate) fn perf_map_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("RAYZOR_PERF_MAP").is_some_and(|v| v == "1"))
}

/// Append `start size name` lines to this process's perf map.
pub(crate) fn append_perf_map(lines: &str) {
    use std::io::Write;
    let path = format!("/tmp/perf-{}.map", std::process::id());
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
    {
        let _ = f.write_all(lines.as_bytes());
    }
}

impl CraneliftBackend {
    /// Whether a generic function's body still depends on its type parameters.
    fn references_type_params(function: &IrFunction) -> bool {
        crate::ir::monomorphize::references_type_params(function)
            && !crate::ir::monomorphize::template_runs_erased(function)
    }

    /// Create a new Cranelift backend with default optimization level (speed)
    pub fn new() -> Result<Self, String> {
        Self::with_symbols(&[])
    }

    /// Create a new Cranelift backend with custom runtime symbols from plugins
    pub fn with_symbols(symbols: &[(&str, *const u8)]) -> Result<Self, String> {
        Self::with_symbols_and_opt("speed", symbols)
    }

    /// Whether loop headers get OSR probes. Off when nothing will publish a
    /// helper for them, since a probe keeps a call in every loop.
    pub fn set_osr_probes(&mut self, on: bool) {
        self.emit_osr_probes = on && crate::ir::osr::osr_enabled();
    }

    pub fn osr_probes(&self) -> bool {
        self.emit_osr_probes
    }

    /// Create a new Cranelift backend with specified optimization level
    ///
    /// Optimization levels:
    /// - "none": No optimization (Tier 0 - Baseline)
    /// - "speed": Moderate optimization (Tier 1 - Standard)
    /// - "speed_and_size": Aggressive optimization (Tier 2 - Optimized)
    pub fn with_optimization_level(opt_level: &str) -> Result<Self, String> {
        Self::with_symbols_and_opt(opt_level, &[])
    }

    /// Create a fast compilation backend for development (no optimization)
    ///
    /// This uses "none" optimization level for fastest compilation.
    /// Suitable for development iteration where compile time matters more than runtime speed.
    pub fn with_fast_compilation(symbols: &[(&str, *const u8)]) -> Result<Self, String> {
        Self::with_symbols_and_opt("none", symbols)
    }

    /// Create backend with symbols and optimization level
    pub fn with_symbols_and_opt(
        opt_level: &str,
        symbols: &[(&str, *const u8)],
    ) -> Result<Self, String> {
        Self::with_symbols_lookup_and_opt(opt_level, symbols, None)
    }

    /// Create backend with symbols, an optional fallback symbol lookup
    /// callback, and optimization level.
    ///
    /// The `lookup_fn` is forwarded to
    /// [`cranelift_jit::JITBuilder::symbol_lookup_fn`]. When `finalize()`
    /// tries to resolve an `Import` symbol that isn't in the explicit
    /// `symbols` table, cranelift consults this callback. Used by the
    /// beadie integration ([`super::beadie_jit`]) to resolve cross-module
    /// rayzor function references against
    /// `TieredBackend::function_pointers` at finalize time, without
    /// needing to pre-register every loaded function up front.
    pub fn with_symbols_lookup_and_opt(
        opt_level: &str,
        symbols: &[(&str, *const u8)],
        lookup_fn: Option<Box<dyn Fn(&str) -> Option<*const u8> + Send>>,
    ) -> Result<Self, String> {
        // Configure Cranelift for the current platform
        let mut flag_builder = settings::builder();

        // Disable colocated libcalls for compatibility with ARM64 (Apple Silicon)
        // This prevents PLT usage which is only supported on x86_64
        flag_builder
            .set("use_colocated_libcalls", "false")
            .map_err(|e| format!("Failed to set use_colocated_libcalls: {}", e))?;

        // Disable PIC (Position Independent Code) for simpler code generation
        // Non-PIC code is faster due to fewer indirections
        flag_builder
            .set("is_pic", "false")
            .map_err(|e| format!("Failed to set is_pic: {}", e))?;

        // Set optimization level (configurable for tiered compilation)
        flag_builder
            .set("opt_level", opt_level)
            .map_err(|e| format!("Failed to set opt_level: {}", e))?;

        // Preserve frame pointers in JIT code. Cranelift defaults to
        // OFF (omits FP prologue in leaf / simple functions); we force
        // it ON so SIGPROF samplers can walk through JIT frames via
        // x29 — Cranelift doesn't emit `.eh_frame` records registered
        // with the system unwinder, so libunwind hits a wall inside
        // JIT code without this flag. Cost is one push + one pop per
        // function entry (~1-2% wall in heavily-inlined kernels);
        // acceptable for the profile attribution value.
        flag_builder
            .set("preserve_frame_pointers", "true")
            .map_err(|e| format!("Failed to set preserve_frame_pointers: {}", e))?;

        // Enable tier-specific optimizations
        // Note: SIMD vectorization is automatically enabled through cranelift_native::builder()
        // which detects CPU features (AVX2, NEON, etc.) at runtime
        match opt_level {
            "none" => {
                // Baseline tier: fastest compilation, minimal optimization
                // Use single-pass register allocation for faster compilation
                flag_builder
                    .set("regalloc_algorithm", "single_pass")
                    .map_err(|e| format!("Failed to set regalloc_algorithm: {}", e))?;

                // Verifier enabled in debug only for fast iteration
                #[cfg(debug_assertions)]
                flag_builder
                    .set("enable_verifier", "true")
                    .map_err(|e| format!("Failed to set enable_verifier: {}", e))?;
                #[cfg(not(debug_assertions))]
                flag_builder
                    .set("enable_verifier", "false")
                    .map_err(|e| format!("Failed to set enable_verifier: {}", e))?;
            }
            "speed" => {
                // Standard tier: moderate optimization
                // Disable verifier for faster compilation at higher tiers
                flag_builder
                    .set("enable_verifier", "false")
                    .map_err(|e| format!("Failed to set enable_verifier: {}", e))?;

                // Frame pointers stay on (per the global `true` above):
                // this overrides used to set them to `false` which broke
                // SIGPROF JIT-frame walking. The 1-2% kernel win wasn't
                // worth losing CPU profile attribution; with `false`
                // here only ~7% of samples land in JIT.
            }
            "speed_and_size" => {
                // Optimized tier: aggressive optimization
                // All optimizations enabled for maximum performance
                flag_builder
                    .set("enable_verifier", "false")
                    .map_err(|e| format!("Failed to set enable_verifier: {}", e))?;

                // See `speed` arm: frame pointers stay on. Per the
                // c78f34c-introduced rationale we accept ~1-2% kernel
                // overhead for working profile attribution.

                // Enable probestack for large stack allocations (prevents stack overflow)
                flag_builder
                    .set("enable_probestack", "true")
                    .map_err(|e| format!("Failed to set enable_probestack: {}", e))?;
            }
            _ => {
                // Unknown level, use safe defaults
                #[cfg(debug_assertions)]
                flag_builder
                    .set("enable_verifier", "true")
                    .map_err(|e| format!("Failed to set enable_verifier: {}", e))?;
                #[cfg(not(debug_assertions))]
                flag_builder
                    .set("enable_verifier", "false")
                    .map_err(|e| format!("Failed to set enable_verifier: {}", e))?;
            }
        }

        // Create ISA for the current platform with native feature detection
        // This automatically enables CPU-specific features (AVX2, NEON, etc.)
        let isa_builder = cranelift_native::builder()
            .map_err(|e| format!("Failed to create ISA builder: {}", e))?;
        let isa = isa_builder
            .finish(settings::Flags::new(flag_builder))
            .map_err(|e| format!("Failed to create ISA: {}", e))?;

        // Create JIT builder with ISA
        let mut builder = JITBuilder::with_isa(isa, cranelift_module::default_libcall_names());
        #[cfg(target_arch = "x86_64")]
        builder.memory_provider(Box::new(super::jit_memory::ReachableMemoryProvider::new()));

        // Register runtime symbols from plugins
        let mut symbol_addr_range: Option<(usize, usize)> = None;
        for (name, ptr) in symbols {
            builder.symbol(*name, *ptr);
            if *name == "rayzor_global_slot" {
                let _ = GLOBAL_SLOT_FN.set(*ptr as usize);
            }
            let a = *ptr as usize;
            symbol_addr_range = Some(match symbol_addr_range {
                Some((lo, hi)) => (lo.min(a), hi.max(a)),
                None => (a, a),
            });
        }
        if jit_reloc_debug_enabled() {
            match symbol_addr_range {
                Some((lo, hi)) => eprintln!(
                    "[JIT_RELOC] runtime symbols: {} entries, range 0x{:x}..0x{:x} (span {} MB)",
                    symbols.len(),
                    lo,
                    hi,
                    (hi - lo) / (1024 * 1024)
                ),
                None => eprintln!("[JIT_RELOC] runtime symbols: none registered"),
            }
        }

        // Optional dynamic-resolution callback for any symbol not in
        // the explicit table above. The beadie integration uses this
        // to resolve cross-module rayzor function refs that haven't
        // been compiled into this backend.
        if let Some(lookup) = lookup_fn {
            builder.symbol_lookup_fn(lookup);
        }

        // Create JIT module
        let mut module = JITModule::new(builder);
        let ctx = module.make_context();

        // Get target pointer type from ISA
        let pointer_type = module.target_config().pointer_type();

        use std::sync::atomic::{AtomicU64, Ordering};
        static BACKEND_ID_CTR: AtomicU64 = AtomicU64::new(0);
        let backend_id = BACKEND_ID_CTR.fetch_add(1, Ordering::Relaxed);

        Ok(Self {
            module,
            ctx,
            function_map: BTreeMap::new(),
            stub_name_data: BTreeMap::new(),
            funcid_display_name: BTreeMap::new(),
            deferred_defines: None,
            code_sizes: BTreeMap::new(),
            crash_registered: BTreeMap::new(),
            funcid_source_loc: BTreeMap::new(),
            backend_id,
            dumped_funcids: BTreeMap::new(),
            value_map: BTreeMap::new(),
            closure_environments: BTreeMap::new(),
            runtime_functions: BTreeMap::new(),
            pointer_type,
            emit_osr_probes: crate::ir::osr::osr_enabled(),
            compile_only: None,
            module_counter: 0,
            defined_functions: BTreeSet::new(),
            pending_stub_safety_net: Vec::new(),
            indirect_target_functions: BTreeSet::new(),
            functions_with_env: BTreeSet::new(),
            current_env_param: None,
            string_data: BTreeMap::new(),
            string_counter: 0,
            qualified_name_to_func: BTreeMap::new(),
            liveness_slots: BTreeMap::new(),
            liveness_names: BTreeMap::new(),
            symbol_addr_range,
        })
    }

    /// Record the distance between the finalized JIT code and the runtime symbols
    /// it calls, and say whether that distance still fits a 32-bit displacement.
    /// Called after a successful finalize, so a run that later aborts leaves the
    /// distances of everything that came before it in the log.
    fn log_jit_reach(&self, phase: &str) {
        if !jit_reloc_debug_enabled() {
            return;
        }
        let Some((lo, hi)) = self.symbol_addr_range else {
            return;
        };
        let Some(&fid) = self.defined_functions.iter().next() else {
            return;
        };
        let code = self.module.get_finalized_function(fid) as usize;
        // Worst case over the symbol range: the largest magnitude the encoder
        // would have to represent from this code address.
        let worst = (code as isize - lo as isize)
            .abs()
            .max((code as isize - hi as isize).abs());
        let fits = i32::try_from(worst).is_ok();
        eprintln!(
            "[JIT_RELOC] {phase}: code 0x{:x}  symbols 0x{:x}..0x{:x}  worst delta {} MB  fits_i32={}",
            code,
            lo,
            hi,
            worst / (1024 * 1024),
            fits
        );
    }

    /// Get the pointer size in bytes for the target architecture
    pub fn get_pointer_size(&self) -> u32 {
        match self.pointer_type {
            types::I32 => 4,
            types::I64 => 8,
            _ => 8, // Default to 64-bit
        }
    }

    /// Get the size of a type in bytes according to the target architecture
    pub fn get_type_size(&self, ty: &IrType) -> u64 {
        match ty {
            IrType::Void => 0,
            IrType::Bool | IrType::I8 | IrType::U8 => 1,
            IrType::I16 | IrType::U16 => 2,
            IrType::I32 | IrType::U32 | IrType::F32 => 4,
            IrType::I64 | IrType::U64 | IrType::F64 | IrType::NullInt => 8,
            IrType::Dynamic | IrType::Ptr(_) | IrType::Ref(_) | IrType::Function { .. } => {
                self.get_pointer_size() as u64
            }
            IrType::Array(elem_ty, count) => self.get_type_size(elem_ty) * (*count as u64),
            IrType::Slice(_) | IrType::String => {
                // Slice is {ptr, len} = pointer + i64
                self.get_pointer_size() as u64 + 8
            }
            IrType::Struct { fields, .. } => {
                // Sum of field sizes (simplified, doesn't account for padding)
                fields.iter().map(|f| self.get_type_size(&f.ty)).sum()
            }
            IrType::Union { variants, .. } => {
                // Tag (i32) + max variant size
                let max_variant_size = variants
                    .iter()
                    .map(|v| v.fields.iter().map(|f| f.size()).sum::<usize>())
                    .max()
                    .unwrap_or(0);
                4 + max_variant_size as u64
            }
            IrType::Opaque { size, .. } => *size as u64,
            IrType::Any => {
                // {i64 type_id, ptr value_ptr}
                8 + self.get_pointer_size() as u64
            }
            IrType::TypeVar(_) => 8, // Safety net: pointer-sized if TypeVar leaks through
            IrType::Generic { .. } => 0, // Should be monomorphized before codegen
            // SIMD vector types - size is element_size * count
            IrType::Vector { element, count } => self.get_type_size(element) * (*count as u64),
        }
    }

    /// Get the alignment of a type in bytes (simplified)
    pub fn get_type_alignment(&self, ty: &IrType) -> u32 {
        match ty {
            IrType::Void => 1,
            IrType::Bool | IrType::I8 | IrType::U8 => 1,
            IrType::I16 | IrType::U16 => 2,
            IrType::I32 | IrType::U32 | IrType::F32 => 4,
            IrType::I64 | IrType::U64 | IrType::F64 | IrType::NullInt => 8,
            IrType::Dynamic | IrType::Ptr(_) | IrType::Ref(_) | IrType::Function { .. } => {
                self.get_pointer_size()
            }
            IrType::Array(elem_ty, _) => self.get_type_alignment(elem_ty),
            IrType::Slice(_) | IrType::String => self.get_pointer_size(), // Aligned to pointer
            IrType::Struct { fields, .. } => {
                // Max alignment of fields
                fields
                    .iter()
                    .map(|f| self.get_type_alignment(&f.ty))
                    .max()
                    .unwrap_or(1)
            }
            IrType::Union { variants, .. } => {
                // Max alignment of variant fields
                let max_align = variants
                    .iter()
                    .flat_map(|v| v.fields.iter())
                    .map(|f| self.get_type_alignment(f))
                    .max()
                    .unwrap_or(1);
                max_align.max(4) // At least 4 for the tag
            }
            IrType::Opaque { align, .. } => *align as u32,
            IrType::Any => 8,            // Aligned to i64
            IrType::TypeVar(_) => 8,     // Safety net: pointer-aligned if TypeVar leaks through
            IrType::Generic { .. } => 1, // Should be monomorphized before codegen
            // SIMD vectors require alignment matching their full size
            // 128-bit vectors need 16-byte alignment, 256-bit need 32-byte
            IrType::Vector { element, count } => {
                let size = self.get_type_size(ty) as u32;
                // Use vector size as alignment (16 for 128-bit, 32 for 256-bit)
                // but at minimum match element alignment
                let elem_align = self.get_type_alignment(element);
                size.max(elem_align)
            }
        }
    }

    /// Find the source function ID for a function pointer register
    /// This scans the MIR instructions to find if this register comes from FunctionRef or MakeClosure
    fn find_function_ref_source(func_ptr: IrId, function: &IrFunction) -> Option<IrFunctionId> {
        // First, try to find the direct source
        for (_, block) in &function.cfg.blocks {
            for inst in &block.instructions {
                match inst {
                    IrInstruction::FunctionRef { dest, func_id } if *dest == func_ptr => {
                        return Some(*func_id);
                    }
                    IrInstruction::MakeClosure { dest, func_id, .. } if *dest == func_ptr => {
                        return Some(*func_id);
                    }
                    _ => {}
                }
            }
        }

        // If not found, check if func_ptr comes from a Load of a closure object
        // This handles the case where closure fn_ptr is extracted via Load
        for (_, block) in &function.cfg.blocks {
            for inst in &block.instructions {
                if let IrInstruction::Load { dest, ptr, .. } = inst {
                    if *dest == func_ptr {
                        // Check if ptr comes from a MakeClosure or PtrAdd of a MakeClosure
                        // First try direct MakeClosure
                        for (_, inner_block) in &function.cfg.blocks {
                            for inner_inst in &inner_block.instructions {
                                match inner_inst {
                                    IrInstruction::MakeClosure {
                                        dest: closure_dest,
                                        func_id,
                                        ..
                                    } if closure_dest == ptr => {
                                        debug!(
                                            "Traced func_ptr through Load from MakeClosure to lambda {:?}",
                                            func_id
                                        );
                                        return Some(*func_id);
                                    }
                                    // Also check PtrAdd (for field access at offset)
                                    IrInstruction::PtrAdd {
                                        dest: ptr_add_dest,
                                        ptr: base_ptr,
                                        ..
                                    } if ptr_add_dest == ptr => {
                                        // Check if base_ptr is from MakeClosure
                                        for (_, deepest_block) in &function.cfg.blocks {
                                            for deepest_inst in &deepest_block.instructions {
                                                if let IrInstruction::MakeClosure {
                                                    dest: closure_dest,
                                                    func_id,
                                                    ..
                                                } = deepest_inst
                                                {
                                                    if closure_dest == base_ptr {
                                                        debug!(
                                                            "Traced func_ptr through Load->PtrAdd->MakeClosure to lambda {:?}",
                                                            func_id
                                                        );
                                                        return Some(*func_id);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                }
            }
        }

        None
    }

    /// Compile an entire MIR module
    pub fn compile_module(&mut self, mir_module: &IrModule) -> Result<(), String> {
        // Skip modules that only have extern functions (no implementations)
        // These are typically stdlib Haxe wrapper files (Thread.hx, Channel.hx, etc.)
        // that only declare externs. The actual implementations come from build_stdlib()
        // which gets merged into the user module.
        let has_implementations = mir_module
            .functions
            .values()
            .any(|f| !f.cfg.blocks.is_empty());

        if !has_implementations {
            debug!(
                ": Skipping module '{}' - no implementations (only {} extern declarations)",
                mir_module.name,
                mir_module.functions.len()
            );
            return Ok(());
        }

        // Increment module counter for unique function naming across modules
        // This prevents collisions when multiple MIR modules (each starting IDs from 0) are compiled
        let current_module = self.module_counter;
        self.module_counter += 1;

        // IMPORTANT: Don't clear function_map between modules!
        //
        // Each MIR module starts function IDs from 0, which would normally cause collisions.
        // However, we handle this with:
        // 1. Renumbered stdlib function IDs (done in compilation.rs) - ensures no ID collisions
        // 2. Unique function naming for regular functions (module_counter prefix)
        // 3. Extern function reuse (runtime_functions tracking) - prevents duplicate declarations
        //
        // We MUST NOT clear function_map because:
        // - Extern functions are shared across modules and need persistent MIR ID -> Cranelift ID mappings
        // - Without persistent mappings, Module 1's code can't call externs after Module 2 clears the map
        //
        // Previously we cleared function_map, which broke cross-module extern function references.
        debug!(
            ": Compiling module '{}' #{} (function_map has {} entries)",
            mir_module.name,
            current_module,
            self.function_map.len()
        );

        // Scan for indirect call targets (FunctionRef/MakeClosure/CallIndirect args).
        // These must keep the env parameter for closure/vtable compatibility.
        crate::ir::abi::collect_indirect_targets(mir_module, &mut self.indirect_target_functions);

        // First pass: declare all functions (except malloc/realloc/free which we handle separately)
        for (func_id, function) in &mir_module.functions {
            // Skip libc memory management functions - we'll declare them separately and map MIR IDs to libc
            // Only the EXTERN declarations are the libc intrinsics; a class with a
            // `free()` method shares the name by coincidence and still needs
            // declaring, or compile_function fails with "Function not declared"
            // and installs a SIGILL trap stub over a method that has a real body.
            if function.cfg.blocks.is_empty()
                && (function.name == "malloc"
                    || function.name == "realloc"
                    || function.name == "free")
            {
                continue;
            }
            // 256-bit vectors have no Cranelift type — leave these to LLVM.
            if function.uses_wide_vectors() {
                continue;
            }
            self.declare_function(*func_id, function)?;
        }

        // Declare memory management functions ONCE (across ALL modules)
        // Use libc malloc/free for best performance (tracked allocator was for debugging)
        if !self.runtime_functions.contains_key("malloc") {
            debug!("Declaring runtime function: malloc");
            self.declare_libc_function("malloc", 1, true)?;
        }
        if !self.runtime_functions.contains_key("realloc") {
            debug!("Declaring runtime function: realloc");
            self.declare_libc_function("realloc", 2, true)?;
        }
        if !self.runtime_functions.contains_key("free") {
            debug!("Declaring runtime function: free");
            self.declare_libc_function("free", 1, false)?;
        }

        // Declare rayzor_global_load and rayzor_global_store runtime functions
        // These are used by LoadGlobal and StoreGlobal instructions for static class fields
        if !self.runtime_functions.contains_key("rayzor_global_load") {
            debug!("Declaring runtime function: rayzor_global_load");
            self.declare_runtime_function("rayzor_global_load", &[types::I64], Some(types::I64))?;
        }
        if !self.runtime_functions.contains_key("rayzor_global_store") {
            debug!("Declaring runtime function: rayzor_global_store");
            self.declare_runtime_function("rayzor_global_store", &[types::I64, types::I64], None)?;
        }

        // Map MIR function IDs for malloc/realloc/free to their tracked Cranelift IDs
        // This ensures that when MIR code calls these functions, they resolve to tracked versions
        // Check both functions and extern_functions since malloc may be in either location
        for (func_id, function) in &mir_module.functions {
            if !function.cfg.blocks.is_empty() {
                // A BODIED function only shares these names by coincidence: a user
                // class with a `free()`/`malloc()` method is not the libc symbol.
                // Binding it here sends compile_function on to define a body over an
                // Import declaration, which fails and installs a SIGILL trap stub, so
                // the method silently never runs. Only an EXTERN (empty CFG) MIR
                // function is the real intrinsic.
            } else if function.name == "malloc" {
                let libc_id = *self.runtime_functions.get("malloc").unwrap();
                debug!(
                    ": Mapping MIR malloc {:?} -> Cranelift {:?}",
                    func_id, libc_id
                );
                self.function_map.insert(*func_id, libc_id);
            } else if function.name == "realloc" {
                let libc_id = *self.runtime_functions.get("realloc").unwrap();
                debug!(
                    ": Mapping MIR realloc {:?} -> Cranelift {:?}",
                    func_id, libc_id
                );
                self.function_map.insert(*func_id, libc_id);
            } else if function.name == "free" {
                let libc_id = *self.runtime_functions.get("free").unwrap();
                debug!(
                    ": Mapping MIR free {:?} -> Cranelift {:?}",
                    func_id, libc_id
                );
                self.function_map.insert(*func_id, libc_id);
            }
        }

        // Also check extern_functions for malloc/realloc/free since heap allocation
        // now declares malloc as an extern function for proper linking
        // GUARD: Skip extern IDs that collide with real (non-extern) function entries
        for (func_id, extern_func) in &mir_module.extern_functions {
            // Don't overwrite function_map entries for real functions that share this ID
            if let Some(real_func) = mir_module.functions.get(func_id) {
                if !real_func.cfg.blocks.is_empty() {
                    continue;
                }
            }
            if extern_func.name == "malloc" {
                let libc_id = *self.runtime_functions.get("malloc").unwrap();
                debug!(
                    ": Mapping MIR extern malloc {:?} -> Cranelift {:?}",
                    func_id, libc_id
                );
                self.function_map.insert(*func_id, libc_id);
            } else if extern_func.name == "realloc" {
                let libc_id = *self.runtime_functions.get("realloc").unwrap();
                debug!(
                    ": Mapping MIR extern realloc {:?} -> Cranelift {:?}",
                    func_id, libc_id
                );
                self.function_map.insert(*func_id, libc_id);
            } else if extern_func.name == "free" {
                let libc_id = *self.runtime_functions.get("free").unwrap();
                debug!(
                    ": Mapping MIR extern free {:?} -> Cranelift {:?}",
                    func_id, libc_id
                );
                self.function_map.insert(*func_id, libc_id);
            }
        }

        // Second pass: compile function bodies (skip extern functions with empty CFGs)
        // Track failed function IDs so we can also skip functions that call them
        // (calling a trap stub with mismatched args would panic cranelift).
        let mut failed_funcs: std::collections::BTreeSet<IrFunctionId> =
            std::collections::BTreeSet::new();
        // Also skip unmonomorphized generic templates
        for (func_id, function) in &mir_module.functions {
            // A template still referring to its type parameters cannot be called
            // until it is instantiated, so callers must cascade past it. One whose
            // body no longer mentions them compiles like any other function, and
            // marking it failed would strand every caller.
            if !function.signature.type_params.is_empty() && Self::references_type_params(function)
            {
                failed_funcs.insert(*func_id);
            }
            // Never declared (no 128-bit-only representation) — treat as failed
            // so callers cascade to trap stubs rather than calling nothing.
            if function.uses_wide_vectors() {
                failed_funcs.insert(*func_id);
            }
        }
        self.deferred_defines = Some(Vec::new());
        for (func_id, function) in &mir_module.functions {
            // Skip extern functions (empty CFG means extern declaration)
            if function.cfg.blocks.is_empty() {
                debug!("Skipping extern function: {}", function.name);
                continue;
            }
            if function.uses_wide_vectors() {
                if std::env::var("RAYZOR_DUMP_FN_PTRS").is_ok() {
                    eprintln!(
                        "[trap-stub:wide-vector] {:?} {} (qn={:?})",
                        func_id, function.name, function.qualified_name
                    );
                }
                continue;
            }
            // Skip forward-reference stubs (1 block, 0 instructions, Unreachable).
            // fixup_stale_cross_module_refs has already rewritten CallDirect targets
            // to point at the real impl by name; compiling the stub body here would
            // emit `trap user(100)` under a FuncId that the later real-impl
            // compile_function call would early-return on (see line ~1708's
            // defined_functions.contains check), silently eliding the real body.
            // See bugs_sys_call_in_generation_method (verdict ws30c54xm).
            // Defer trap-stub install to the finalize() safety net so the real
            // impl (when it arrives in a later module) can take the FuncId.
            if Self::is_forward_ref_stub(function) {
                debug!("Skipping forward-ref stub: {}", function.name);
                if std::env::var("RAYZOR_DUMP_FN_PTRS").is_ok() {
                    eprintln!(
                        "[skip-stub:fwdref] {:?} {} (qn={:?})",
                        func_id, function.name, function.qualified_name
                    );
                }
                self.pending_stub_safety_net
                    .push((*func_id, function.clone()));
                continue;
            }
            // Skip unmonomorphized generic template functions
            if !function.signature.type_params.is_empty() && Self::references_type_params(function)
            {
                debug!("Skipping generic template function: {}", function.name);
                if std::env::var("RAYZOR_DUMP_FN_PTRS").is_ok() {
                    eprintln!(
                        "[trap-stub:generic] {:?} {} (qn={:?})",
                        func_id, function.name, function.qualified_name
                    );
                }
                if let Err(_) = self.define_trap_stub(*func_id, function) {}
                continue;
            }
            // Skip functions that call any failed function (avoids cranelift ABI panics)
            let calls_failed = function.cfg.blocks.values().any(|block| {
                block.instructions.iter().any(|inst| {
                    if let crate::ir::IrInstruction::CallDirect {
                        func_id: callee, ..
                    } = inst
                    {
                        failed_funcs.contains(callee)
                    } else {
                        false
                    }
                })
            });
            if calls_failed {
                debug!(
                    "Skipping function '{}' (calls a failed function)",
                    function.name
                );
                if std::env::var("RAYZOR_DUMP_FN_PTRS").is_ok() {
                    let failed_callees: Vec<_> = function
                        .cfg
                        .blocks
                        .values()
                        .flat_map(|b| b.instructions.iter())
                        .filter_map(|inst| {
                            if let crate::ir::IrInstruction::CallDirect {
                                func_id: callee, ..
                            } = inst
                            {
                                if failed_funcs.contains(callee) {
                                    Some(*callee)
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        })
                        .collect();
                    eprintln!(
                        "[trap-stub:cascade] {:?} {} calls failed: {:?}",
                        func_id, function.name, failed_callees
                    );
                }
                failed_funcs.insert(*func_id);
                if let Err(_) = self.define_trap_stub(*func_id, function) {}
                continue;
            }
            match self.compile_function(*func_id, mir_module, function) {
                Ok(()) => {}
                Err(e) => {
                    // Unconditional: the fallback below is a trap stub, so a
                    // function that fails to compile here does not fail the
                    // build -- it SIGTRAPs at exit 133 with nothing said. A
                    // silent miscompile is worse than a noisy one.
                    eprintln!(
                        "[COMPILE_FAIL] '{}' ({:?}) will trap if called: {}",
                        function.name, func_id, e
                    );
                    if std::env::var("RAYZOR_DUMP_FN_PTRS").is_ok() {
                        eprintln!(
                            "[COMPILE_FAIL] {:?} {} (qn={:?}): {}",
                            func_id, function.name, function.qualified_name, e
                        );
                    }
                    failed_funcs.insert(*func_id);
                    // Define a trap stub so finalize_definitions doesn't panic
                    if let Err(e2) = self.define_trap_stub(*func_id, function) {
                        warn!(
                            "[COMPILE_FAIL] Failed to define trap stub for '{}': {}",
                            function.name, e2
                        );
                    }
                }
            }
        }
        self.flush_deferred_defines(mir_module);

        // Install trap stubs for any forward-ref stub whose Cranelift FuncId
        // never received a body during this compile (i.e. no real impl
        // followed). Real-impl follow-ups have already defined the FuncId
        // and are skipped by the safety net's defined_functions check.
        self.install_pending_stub_safety_net();

        // Finalize the module
        self.module
            .finalize_definitions()
            .map_err(|e| format!("Failed to finalize definitions: {}", e))?;
        self.maybe_dump_jit_symbols();
        self.log_jit_reach("compile_module");

        Ok(())
    }

    /// Compile an entire MIR module WITHOUT calling finalize_definitions.
    ///
    /// This is used when compiling multiple modules to the same backend.
    /// Call `finalize()` after all modules are compiled.
    /// Learn which functions are reached other than by name, before declaring
    /// any of them. Every module compiled together has to be in this sweep:
    /// scanning them one at a time as they are declared answers the question
    /// differently depending on the order they arrive in, and a signature
    /// cannot be revised once code has been emitted against it.
    pub fn seed_indirect_targets<M: std::borrow::Borrow<IrModule>>(&mut self, modules: &[M]) {
        for module in modules {
            crate::ir::abi::collect_indirect_targets(
                module.borrow(),
                &mut self.indirect_target_functions,
            );
        }
    }

    /// Functions that keep their environment parameter whatever the modules
    /// now say: callers built before the modules last changed pass one.
    /// Compile only `functions`; calls to any other reach it through an
    /// import named by [`served_symbol`]. Set before compiling a module.
    pub fn compile_only(&mut self, functions: std::collections::BTreeSet<IrFunctionId>) {
        self.compile_only = Some(functions);
    }

    pub fn seed_indirect_target_ids(&mut self, ids: impl IntoIterator<Item = IrFunctionId>) {
        self.indirect_target_functions.extend(ids);
    }

    pub fn compile_module_without_finalize(&mut self, mir_module: &IrModule) -> Result<(), String> {
        // Skip modules that only have extern functions (no implementations)
        let has_implementations = mir_module
            .functions
            .values()
            .any(|f| !f.cfg.blocks.is_empty());

        if !has_implementations {
            debug!(
                ": Skipping module '{}' - no implementations (only {} extern declarations)",
                mir_module.name,
                mir_module.functions.len()
            );
            return Ok(());
        }

        // Increment module counter for unique function naming across modules
        let current_module = self.module_counter;
        self.module_counter += 1;

        debug!(
            ": Compiling module '{}' #{} (function_map has {} entries)",
            mir_module.name,
            current_module,
            self.function_map.len()
        );

        // Scan for indirect targets (same as compile_module)
        crate::ir::abi::collect_indirect_targets(mir_module, &mut self.indirect_target_functions);

        // First pass: declare all functions (except malloc/realloc/free which we handle separately)
        for (func_id, function) in &mir_module.functions {
            // Only the EXTERN declarations are the libc intrinsics; a class with a
            // `free()` method shares the name by coincidence and still needs
            // declaring, or compile_function fails with "Function not declared"
            // and installs a SIGILL trap stub over a method that has a real body.
            if function.cfg.blocks.is_empty()
                && (function.name == "malloc"
                    || function.name == "realloc"
                    || function.name == "free")
            {
                continue;
            }
            // 256-bit vectors have no Cranelift type — leave these to LLVM.
            if function.uses_wide_vectors() {
                continue;
            }
            self.declare_function(*func_id, function)?;
        }

        // Declare memory management functions ONCE (across ALL modules)
        // Use libc malloc/free for best performance
        if !self.runtime_functions.contains_key("malloc") {
            debug!("Declaring runtime function: malloc");
            self.declare_libc_function("malloc", 1, true)?;
        }
        if !self.runtime_functions.contains_key("realloc") {
            debug!("Declaring runtime function: realloc");
            self.declare_libc_function("realloc", 2, true)?;
        }
        if !self.runtime_functions.contains_key("free") {
            debug!("Declaring runtime function: free");
            self.declare_libc_function("free", 1, false)?;
        }

        // Declare rayzor_global_load and rayzor_global_store runtime functions
        if !self.runtime_functions.contains_key("rayzor_global_load") {
            debug!("Declaring runtime function: rayzor_global_load");
            self.declare_runtime_function("rayzor_global_load", &[types::I64], Some(types::I64))?;
        }
        if !self.runtime_functions.contains_key("rayzor_global_store") {
            debug!("Declaring runtime function: rayzor_global_store");
            self.declare_runtime_function("rayzor_global_store", &[types::I64, types::I64], None)?;
        }

        // Map MIR function IDs for malloc/realloc/free to their libc Cranelift IDs
        for (func_id, function) in &mir_module.functions {
            if !function.cfg.blocks.is_empty() {
                // A BODIED function only shares these names by coincidence: a user
                // class with a `free()`/`malloc()` method is not the libc symbol.
                // Binding it here sends compile_function on to define a body over an
                // Import declaration, which fails and installs a SIGILL trap stub, so
                // the method silently never runs. Only an EXTERN (empty CFG) MIR
                // function is the real intrinsic.
            } else if function.name == "malloc" {
                let libc_id = *self.runtime_functions.get("malloc").unwrap();
                self.function_map.insert(*func_id, libc_id);
            } else if function.name == "realloc" {
                let libc_id = *self.runtime_functions.get("realloc").unwrap();
                self.function_map.insert(*func_id, libc_id);
            } else if function.name == "free" {
                let libc_id = *self.runtime_functions.get("free").unwrap();
                self.function_map.insert(*func_id, libc_id);
            }
        }

        // Also check extern_functions for malloc/realloc/free
        for (func_id, extern_func) in &mir_module.extern_functions {
            if extern_func.name == "malloc" {
                let libc_id = *self.runtime_functions.get("malloc").unwrap();
                // GUARD: Don't overwrite function_map if this ID already has a real (non-extern) function
                if let Some(real_func) = mir_module.functions.get(func_id) {
                    if !real_func.cfg.blocks.is_empty() {
                        continue;
                    }
                }
                self.function_map.insert(*func_id, libc_id);
            } else if extern_func.name == "realloc" {
                let libc_id = *self.runtime_functions.get("realloc").unwrap();
                if let Some(real_func) = mir_module.functions.get(func_id) {
                    if !real_func.cfg.blocks.is_empty() {
                        continue;
                    }
                }
                self.function_map.insert(*func_id, libc_id);
            } else if extern_func.name == "free" {
                let libc_id = *self.runtime_functions.get("free").unwrap();
                if let Some(real_func) = mir_module.functions.get(func_id) {
                    if !real_func.cfg.blocks.is_empty() {
                        continue;
                    }
                }
                self.function_map.insert(*func_id, libc_id);
            }
        }

        // Second pass: compile function bodies (skip extern functions with empty CFGs)
        // Track failed functions to skip callers (prevents cranelift ABI panics)
        let mut failed_funcs: std::collections::BTreeSet<IrFunctionId> =
            std::collections::BTreeSet::new();
        for (func_id, function) in &mir_module.functions {
            // A template still referring to its type parameters cannot be called
            // until it is instantiated, so callers must cascade past it. One whose
            // body no longer mentions them compiles like any other function, and
            // marking it failed would strand every caller.
            if !function.signature.type_params.is_empty() && Self::references_type_params(function)
            {
                failed_funcs.insert(*func_id);
            }
            // Never declared (no 128-bit-only representation) — treat as failed
            // so callers cascade to trap stubs rather than calling nothing.
            if function.uses_wide_vectors() {
                failed_funcs.insert(*func_id);
            }
        }
        self.deferred_defines = Some(Vec::new());
        for (func_id, function) in &mir_module.functions {
            if function.cfg.blocks.is_empty() {
                debug!("Skipping extern function: {}", function.name);
                continue;
            }
            if self
                .compile_only
                .as_ref()
                .is_some_and(|only| !only.contains(func_id))
            {
                continue;
            }
            if function.uses_wide_vectors() {
                if std::env::var("RAYZOR_DUMP_FN_PTRS").is_ok() {
                    eprintln!(
                        "[trap-stub:wide-vector] {:?} {} (qn={:?})",
                        func_id, function.name, function.qualified_name
                    );
                }
                continue;
            }
            // Forward-reference stub skip (see compile_module for the rationale).
            if Self::is_forward_ref_stub(function) {
                debug!("Skipping forward-ref stub: {}", function.name);
                if std::env::var("RAYZOR_DUMP_FN_PTRS").is_ok() {
                    eprintln!(
                        "[skip-stub:fwdref] {:?} {} (qn={:?})",
                        func_id, function.name, function.qualified_name
                    );
                }
                self.pending_stub_safety_net
                    .push((*func_id, function.clone()));
                continue;
            }
            if !function.signature.type_params.is_empty() && Self::references_type_params(function)
            {
                debug!("Skipping generic template function: {}", function.name);
                if std::env::var("RAYZOR_DUMP_FN_PTRS").is_ok() {
                    eprintln!(
                        "[trap-stub:generic] {:?} {} (qn={:?})",
                        func_id, function.name, function.qualified_name
                    );
                }
                if let Err(_) = self.define_trap_stub(*func_id, function) {}
                continue;
            }
            // Skip functions that call any failed function
            let calls_failed = function.cfg.blocks.values().any(|block| {
                block.instructions.iter().any(|inst| {
                    if let crate::ir::IrInstruction::CallDirect {
                        func_id: callee, ..
                    } = inst
                    {
                        failed_funcs.contains(callee)
                    } else {
                        false
                    }
                })
            });
            if calls_failed {
                debug!(
                    "Skipping function '{}' (calls a failed function)",
                    function.name
                );
                if std::env::var("RAYZOR_DUMP_FN_PTRS").is_ok() {
                    let failed_callees: Vec<_> = function
                        .cfg
                        .blocks
                        .values()
                        .flat_map(|b| b.instructions.iter())
                        .filter_map(|inst| {
                            if let crate::ir::IrInstruction::CallDirect {
                                func_id: callee, ..
                            } = inst
                            {
                                if failed_funcs.contains(callee) {
                                    Some(*callee)
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        })
                        .collect();
                    eprintln!(
                        "[trap-stub:cascade] {:?} {} calls failed: {:?}",
                        func_id, function.name, failed_callees
                    );
                }
                failed_funcs.insert(*func_id);
                if let Err(_) = self.define_trap_stub(*func_id, function) {}
                continue;
            }
            match self.compile_function(*func_id, mir_module, function) {
                Ok(()) => {}
                Err(e) => {
                    warn!(
                        "[COMPILE_FAIL] Skipping function '{}' ({:?}): {}",
                        function.name, func_id, e
                    );
                    // Always surface compile-fail as a visible
                    // diagnostic — these are real codegen bugs that
                    // produce silent SIGILLs at runtime via the
                    // trap-stub mechanism. Suppressing them by
                    // default (only printing under
                    // RAYZOR_DUMP_FN_PTRS=1) wasted real engineering
                    // hours on multiple investigations. See
                    // `bugs_trap_stub_cascade` for the full mechanism.
                    let qn = function.qualified_name.as_deref().unwrap_or(&function.name);
                    eprintln!(
                        "\x1b[33mWarning:\x1b[0m [W0020] cannot compile `{}`; runtime calls will SIGILL.\n  \
                         reason: {}\n  \
                         set RAYZOR_DUMP_FN_PTRS=1 for the full trap-stub install log.",
                        qn, e
                    );
                    failed_funcs.insert(*func_id);
                    if let Err(e2) = self.define_trap_stub(*func_id, function) {
                        warn!(
                            "[COMPILE_FAIL] Failed to define trap stub for '{}': {}",
                            function.name, e2
                        );
                    }
                }
            }
        }
        self.flush_deferred_defines(mir_module);

        // NOTE: Do NOT call finalize_definitions() here - caller must call finalize() after all modules
        Ok(())
    }

    /// Generate machine code for the deferred functions on all cores, then
    /// install it in translation order. One that fails gets a trap stub, as
    /// it would have on the immediate path.
    fn flush_deferred_defines(&mut self, mir_module: &IrModule) {
        use rayon::prelude::*;
        let Some(queue) = self.deferred_defines.take() else {
            return;
        };
        let isa = self.module.isa();
        let compiled: Vec<_> = queue
            .into_par_iter()
            .map(|(func_id, mir_func_id, func)| {
                type Generated = (u64, Vec<u8>, Vec<cranelift_module::ModuleReloc>);
                let generated = std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                    || -> Result<Generated, String> {
                        let mut ctx = codegen::Context::for_function(func);
                        let alignment = ctx
                            .compile(isa, &mut codegen::control::ControlPlane::default())
                            .map_err(|e| e.inner.to_string())?
                            .buffer
                            .alignment as u64;
                        let code = ctx.compiled_code().expect("just compiled");
                        let relocs: Vec<_> = code
                            .buffer
                            .relocs()
                            .iter()
                            .map(|r| {
                                cranelift_module::ModuleReloc::from_mach_reloc(
                                    r, &ctx.func, func_id,
                                )
                            })
                            .collect();
                        Ok((alignment, code.code_buffer().to_vec(), relocs))
                    },
                ))
                .unwrap_or_else(|payload| {
                    let msg = payload
                        .downcast_ref::<&str>()
                        .copied()
                        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
                        .unwrap_or("<non-string panic>");
                    Err(format!("Cranelift panicked: {msg}"))
                });
                (func_id, mir_func_id, generated)
            })
            .collect();

        for (func_id, mir_func_id, generated) in compiled {
            let installed = generated.and_then(|(alignment, bytes, relocs)| {
                self.module
                    .define_function_bytes(func_id, alignment, &bytes, &relocs)
                    .map(|()| bytes.len())
                    .map_err(|e| e.to_string())
            });
            match installed {
                Ok(size) => {
                    self.code_sizes.insert(func_id, size);
                }
                Err(e) => {
                    self.defined_functions.remove(&func_id);
                    let Some(function) = mir_module.functions.get(&mir_func_id) else {
                        continue;
                    };
                    let qn = function.qualified_name.as_deref().unwrap_or(&function.name);
                    eprintln!(
                        "\x1b[33mWarning:\x1b[0m [W0020] cannot compile `{}`; runtime calls will SIGILL.\n  \
                         reason: {}\n  \
                         set RAYZOR_DUMP_FN_PTRS=1 for the full trap-stub install log.",
                        qn, e
                    );
                    if let Err(e2) = self.define_trap_stub(mir_func_id, function) {
                        warn!(
                            "[COMPILE_FAIL] Failed to define trap stub for '{}': {}",
                            function.name, e2
                        );
                    }
                }
            }
        }
    }

    /// True iff this IrFunction looks like a forward-reference stub: exactly
    /// one block, that block has no instructions, and its terminator is
    /// `IrTerminator::Unreachable`. Mirrors the recognizer in
    /// `compilation.rs:3617` (originally added for `d5f2b48`). Used by the
    /// compile_module loop to skip lowering the stub into a trap body that
    /// would later block the real impl from defining the same FuncId.
    fn is_forward_ref_stub(function: &IrFunction) -> bool {
        function.cfg.blocks.len() == 1
            && function.cfg.blocks.values().all(|b| {
                b.instructions.is_empty()
                    && matches!(b.terminator, crate::ir::IrTerminator::Unreachable)
            })
    }

    /// Safety net for forward-reference stubs that were skipped at
    /// compile time. After all modules have been processed, any stub
    /// whose Cranelift FuncId still has no body gets a `trap user(1)`
    /// installed so `finalize_definitions` doesn't panic. Stubs whose
    /// real impl arrived in a later module have already been defined
    /// by that impl's `compile_function` call and are skipped here.
    fn install_pending_stub_safety_net(&mut self) {
        let pending: Vec<(IrFunctionId, IrFunction)> =
            std::mem::take(&mut self.pending_stub_safety_net);
        for (mir_func_id, function) in pending {
            let Some(&func_id) = self.function_map.get(&mir_func_id) else {
                continue;
            };
            if self.defined_functions.contains(&func_id) {
                continue;
            }
            if std::env::var("RAYZOR_DUMP_FN_PTRS").is_ok() {
                eprintln!(
                    "[safety-net:fwdref-stub] {:?} {} (qn={:?})",
                    mir_func_id, function.name, function.qualified_name
                );
            }
            if let Err(e) = self.define_trap_stub(mir_func_id, &function) {
                warn!(
                    "[safety-net] Failed to install trap stub for skipped stub '{}': {}",
                    function.name, e
                );
            }
        }
    }

    /// Finalize all compiled modules.
    ///
    /// This must be called after all `compile_module_without_finalize` calls are complete.
    /// After finalization, function pointers can be retrieved via `get_function_ptr`.
    pub fn finalize(&mut self) -> Result<(), String> {
        self.install_pending_stub_safety_net();
        self.module
            .finalize_definitions()
            .map_err(|e| format!("Failed to finalize definitions: {}", e))?;
        self.maybe_dump_jit_symbols();
        self.log_jit_reach("finalize");
        Ok(())
    }

    /// When `RAYZOR_DUMP_JIT_MAP=1`, APPEND new finalised-function rows to
    /// `/tmp/rayzor_jit_symbols.csv`. Format:
    ///   `backend_id,start_hex,end_hex,size_bytes,func_id,qname`
    /// Each row identifies the backend instance (so off-line resolvers can
    /// binary-search the correct address-range subset) and the user-visible
    /// qualified name from the MIR (`IrFunction.qualified_name` preferred,
    /// `IrFunction.name` fallback). Tracks dumped FuncIds per backend so
    /// repeated calls (tier-up's per-function finalise path) only emit new
    /// rows.
    fn maybe_dump_jit_symbols(&mut self) {
        let mut perf_lines = String::new();
        for &fid in &self.defined_functions {
            let addr = self.module.get_finalized_function(fid) as usize;
            if self.crash_registered.get(&fid) != Some(&addr) {
                if let (Some(size), Some(name)) = (
                    self.code_sizes.get(&fid),
                    self.funcid_display_name.get(&fid),
                ) {
                    rayzor_runtime::crash_diagnostics::register_code(addr, *size, name);
                    self.crash_registered.insert(fid, addr);
                    if perf_map_enabled() {
                        perf_lines.push_str(&format!("{addr:x} {size:x} cl:{name}\n"));
                    }
                }
            }
        }
        if !perf_lines.is_empty() {
            append_perf_map(&perf_lines);
        }
        if std::env::var_os("RAYZOR_DUMP_JIT_MAP").as_deref() != Some(std::ffi::OsStr::new("1")) {
            return;
        }
        // Always print a one-liner so callers can audit which
        // CraneliftBackend instances are reaching the dump path. The
        // append-only CSV writer below silently elides backends with
        // no new functions, which makes coverage gaps invisible.
        if self.defined_functions.is_empty() {
            eprintln!(
                "[jit-map] backend {} reached dump with 0 defined functions (skip)",
                self.backend_id
            );
            return;
        }
        let mut funcid_to_mirid: BTreeMap<FuncId, crate::ir::IrFunctionId> = BTreeMap::new();
        for (mir_id, fid) in &self.function_map {
            funcid_to_mirid.insert(*fid, *mir_id);
        }
        let mut rows: Vec<(usize, FuncId, String)> = Vec::new();
        for &fid in &self.defined_functions {
            let addr = self.module.get_finalized_function(fid) as usize;
            if addr == 0 {
                continue;
            }
            // Skip if we've already emitted this FuncId at this exact
            // address. tier-up recompilation moves code to a fresh address
            // (same FuncId, new addr) — we DO want to emit those.
            if self.dumped_funcids.get(&fid) == Some(&addr) {
                continue;
            }
            let name =
                self.funcid_display_name.get(&fid).cloned().unwrap_or_else(
                    || match funcid_to_mirid.get(&fid) {
                        Some(mid) => format!("<unnamed IrFunctionId({})>", mid.0),
                        None => format!("<unnamed FuncId({:?})>", fid),
                    },
                );
            rows.push((addr, fid, name));
        }
        if rows.is_empty() {
            return;
        }
        rows.sort_by_key(|r| r.0);
        // Per-PID dump so PCs resolve cleanly against a single session.
        // Sibling /tmp/rayzor_jit_symbols.csv is kept for backward
        // compatibility with the original (append-only) resolver path.
        let path_pid = format!("/tmp/rayzor_jit_symbols.{}.csv", std::process::id());
        let path = "/tmp/rayzor_jit_symbols.csv";
        use std::io::Write;
        let need_header = !std::path::Path::new(path).exists();
        let need_header_pid = !std::path::Path::new(&path_pid).exists();
        let header = "backend_id,start_hex,end_hex,size_bytes,func_id,file_id,line,column,qname\n";
        let mut out = String::new();
        if need_header {
            out.push_str(header);
        }
        let mut out_pid = String::new();
        if need_header_pid {
            out_pid.push_str(header);
        }
        for i in 0..rows.len() {
            let (start, fid, qname) = &rows[i];
            // The compiled size where known; the last row of a batch has no
            // successor to bound it.
            let end = match self.code_sizes.get(fid) {
                Some(size) => start + *size,
                None if i + 1 < rows.len() => rows[i + 1].0,
                None => *start,
            };
            let size = end.saturating_sub(*start);
            let safe = qname.replace('"', "''");
            let (file_id, line, column) = self
                .funcid_source_loc
                .get(fid)
                .copied()
                .unwrap_or((0, 0, 0));
            let line_csv = format!(
                "{},0x{:x},0x{:x},{},{:?},{},{},{},\"{}\"\n",
                self.backend_id, start, end, size, fid, file_id, line, column, safe
            );
            out.push_str(&line_csv);
            out_pid.push_str(&line_csv);
        }
        let n = rows.len();
        for (start, fid, _) in &rows {
            self.dumped_funcids.insert(*fid, *start);
        }
        let res = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .and_then(|mut f| f.write_all(out.as_bytes()));
        let res_pid = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path_pid)
            .and_then(|mut f| f.write_all(out_pid.as_bytes()));
        match (res, res_pid) {
            (Ok(_), Ok(_)) => eprintln!(
                "[jit-map] backend {} appended {} new finalised functions to {} + {} (total this backend: {})",
                self.backend_id,
                n,
                path,
                path_pid,
                self.dumped_funcids.len()
            ),
            (e1, e2) => eprintln!(
                "[jit-map] backend {} failed to append: shared={:?} pid={:?}",
                self.backend_id,
                e1.err(),
                e2.err()
            ),
        }
    }

    /// Declare all functions from a module WITHOUT compiling their bodies.
    ///
    /// This is used by tiered compilation to prepare the backend for single-function
    /// recompilation. All functions must be declared first so that cross-function
    /// references can be resolved during compilation.
    ///
    /// Call this for ALL modules before calling `compile_single_function`.
    pub fn declare_module_functions(&mut self, mir_module: &IrModule) -> Result<(), String> {
        // Declare all functions (except malloc/realloc/free which we handle separately)
        for (func_id, function) in &mir_module.functions {
            // Only the EXTERN declarations are the libc intrinsics; a class with a
            // `free()` method shares the name by coincidence and still needs
            // declaring, or compile_function fails with "Function not declared"
            // and installs a SIGILL trap stub over a method that has a real body.
            if function.cfg.blocks.is_empty()
                && (function.name == "malloc"
                    || function.name == "realloc"
                    || function.name == "free")
            {
                continue;
            }
            // 256-bit vectors have no Cranelift type — leave these to LLVM.
            if function.uses_wide_vectors() {
                continue;
            }
            self.declare_function(*func_id, function)?;
        }

        // Declare C standard library memory functions ONCE (across ALL modules)
        if !self.runtime_functions.contains_key("malloc") {
            self.declare_libc_function("malloc", 1, true)?;
        }
        if !self.runtime_functions.contains_key("realloc") {
            self.declare_libc_function("realloc", 2, true)?;
        }
        if !self.runtime_functions.contains_key("free") {
            self.declare_libc_function("free", 1, false)?;
        }

        // Map MIR function IDs for malloc/realloc/free to their libc Cranelift IDs
        for (func_id, function) in &mir_module.functions {
            if !function.cfg.blocks.is_empty() {
                // A BODIED function only shares these names by coincidence: a user
                // class with a `free()`/`malloc()` method is not the libc symbol.
                // Binding it here sends compile_function on to define a body over an
                // Import declaration, which fails and installs a SIGILL trap stub, so
                // the method silently never runs. Only an EXTERN (empty CFG) MIR
                // function is the real intrinsic.
            } else if function.name == "malloc" {
                let libc_id = *self.runtime_functions.get("malloc").unwrap();
                self.function_map.insert(*func_id, libc_id);
            } else if function.name == "realloc" {
                let libc_id = *self.runtime_functions.get("realloc").unwrap();
                self.function_map.insert(*func_id, libc_id);
            } else if function.name == "free" {
                let libc_id = *self.runtime_functions.get("free").unwrap();
                self.function_map.insert(*func_id, libc_id);
            }
        }

        // Also check extern_functions for malloc/realloc/free
        // GUARD: Skip extern IDs that collide with real (non-extern) function entries
        for (func_id, extern_func) in &mir_module.extern_functions {
            if let Some(real_func) = mir_module.functions.get(func_id) {
                if !real_func.cfg.blocks.is_empty() {
                    continue;
                }
            }
            if extern_func.name == "malloc" {
                let libc_id = *self.runtime_functions.get("malloc").unwrap();
                self.function_map.insert(*func_id, libc_id);
            } else if extern_func.name == "realloc" {
                let libc_id = *self.runtime_functions.get("realloc").unwrap();
                self.function_map.insert(*func_id, libc_id);
            } else if extern_func.name == "free" {
                let libc_id = *self.runtime_functions.get("free").unwrap();
                self.function_map.insert(*func_id, libc_id);
            }
        }

        Ok(())
    }

    /// Compile a single function (for tiered compilation)
    ///
    /// This method declares, compiles, and finalizes a single function.
    /// Used by the tiered backend to recompile hot functions at higher optimization levels.
    pub fn compile_single_function(
        &mut self,
        mir_func_id: IrFunctionId,
        mir_module: &IrModule,
        function: &IrFunction,
    ) -> Result<(), String> {
        // Declare the function (if not already declared)
        if !self.function_map.contains_key(&mir_func_id) {
            self.declare_function(mir_func_id, function)?;
        }

        // Compile the function body
        self.compile_function(mir_func_id, mir_module, function)?;

        // Finalize this function
        self.module
            .finalize_definitions()
            .map_err(|e| format!("Failed to finalize function: {}", e))?;
        self.maybe_dump_jit_symbols();
        self.log_jit_reach("finalize_function");

        Ok(())
    }

    /// Declare a function signature (first pass)
    fn declare_function(
        &mut self,
        mir_func_id: IrFunctionId,
        function: &IrFunction,
    ) -> Result<(), String> {
        // Determine if this is an extern function (empty CFG)
        let is_extern = function.cfg.blocks.is_empty();

        // Build Cranelift signature
        let mut sig = self.module.make_signature();

        // Check if we need sret (struct return by pointer)
        // MUST use sret for ALL functions (including extern) that return structs
        // because the C ABI on ARM64 uses sret for structs > 16 bytes
        let use_sret_in_signature = function.signature.uses_sret;

        if use_sret_in_signature {
            // Add sret parameter as first parameter
            sig.params.push(AbiParam::special(
                types::I64, // pointer type
                ArgumentPurpose::StructReturn,
            ));
        }

        // Add environment parameter (hidden first/second parameter) for non-extern functions
        // that use Haxe calling convention. All such functions accept an environment pointer
        // (null for static functions).
        // DO NOT add env parameter for:
        // - Extern functions (they're C ABI)
        // - C calling convention functions (they're wrappers around externs)
        // - Lambda functions (they already have an explicit 'env' parameter)
        let already_has_env_param = !function.signature.parameters.is_empty()
            && function.signature.parameters[0].name == "env";
        let is_c_calling_conv =
            function.signature.calling_convention == crate::ir::CallingConvention::C;

        let needs_env =
            crate::ir::abi::needs_env_param(function, mir_func_id, &self.indirect_target_functions);
        if needs_env {
            sig.params.push(AbiParam::new(types::I64));
            self.functions_with_env.insert(mir_func_id);
        }

        // Add parameters
        for param in &function.signature.parameters {
            // For C calling convention extern functions on non-Windows platforms,
            // the ABI requires integer types smaller than 64 bits to be extended to i64.
            // On ARM64/AArch64 (Apple Silicon), i32 parameters are passed as i64.
            // This includes Bool (i8) since C ABI promotes all small integers.
            let will_extend = is_extern
                && function.signature.calling_convention == crate::ir::CallingConvention::C
                && !cfg!(target_os = "windows")
                && matches!(
                    param.ty,
                    crate::ir::IrType::I32
                        | crate::ir::IrType::U32
                        | crate::ir::IrType::Bool
                        | crate::ir::IrType::I8
                );

            if will_extend {
                debug!(
                    "!!! EXTENDING {} param '{}' from {:?} to i64 (is_extern={}, calling_conv={:?})",
                    function.name,
                    param.name,
                    param.ty,
                    is_extern,
                    function.signature.calling_convention
                );
            }

            let cranelift_type = if will_extend {
                types::I64
            } else {
                self.mir_type_to_cranelift(&param.ty)?
            };

            sig.params.push(AbiParam::new(cranelift_type));
        }

        // Debug: log Thread_spawn and Thread_join and channel extern signatures
        if function.name == "Thread_spawn"
            || function.name == "Thread_join"
            || function.name.starts_with("<lambda_")
            || function.name.starts_with("rayzor_channel")
            || function.name == "Channel_init"
        {
            debug!(
                ": Declaring '{}' (MIR {:?}) with {} params, is_extern={}, calling_conv={:?}",
                function.name,
                mir_func_id,
                function.signature.parameters.len(),
                is_extern,
                function.signature.calling_convention
            );
            for (i, param) in function.signature.parameters.iter().enumerate() {
                let cranelift_ty = self
                    .mir_type_to_cranelift(&param.ty)
                    .unwrap_or(types::INVALID);
                let actual_ty = if is_extern
                    && function.signature.calling_convention == crate::ir::CallingConvention::C
                    && !cfg!(target_os = "windows")
                {
                    match &param.ty {
                        crate::ir::IrType::I32
                        | crate::ir::IrType::U32
                        | crate::ir::IrType::Bool
                        | crate::ir::IrType::I8 => types::I64,
                        _ => cranelift_ty,
                    }
                } else {
                    cranelift_ty
                };
                debug!(
                    "  param[{}]: {} (MIR {:?} -> Cranelift {:?} -> actual {:?})",
                    i, param.name, param.ty, cranelift_ty, actual_ty
                );
            }
            debug!(
                "  return_type: {:?}, uses_sret: {}",
                function.signature.return_type, use_sret_in_signature
            );
        }

        // Debug: log lambda function signatures
        if function.name.starts_with("<lambda_") {
            debug!(
                " Lambda signature for {}: {} params",
                function.name,
                function.signature.parameters.len()
            );
            for (i, param) in function.signature.parameters.iter().enumerate() {
                trace!("  param{}: {} ({:?})", i, param.name, param.ty);
            }
        }

        // Add return type (unless using sret)
        if !use_sret_in_signature {
            let return_type = self.mir_type_to_cranelift(&function.signature.return_type)?;
            if return_type != types::INVALID {
                sig.returns.push(AbiParam::new(return_type));
            }
        }

        // A function this compile leaves alone is reached through the code
        // already serving it.
        if !is_extern
            && self
                .compile_only
                .as_ref()
                .is_some_and(|only| !only.contains(&mir_func_id))
        {
            let func_id = self
                .module
                .declare_function(&served_symbol(mir_func_id), Linkage::Import, &sig)
                .map_err(|e| format!("Failed to declare function: {}", e))?;
            self.function_map.insert(mir_func_id, func_id);
            return Ok(());
        }

        // CRITICAL: Check if this function was already declared (by name).
        // Both extern functions and stdlib wrapper functions can be shared
        // across modules, but bundled artifacts can also contain stale/bare
        // same-name functions with different arity. Reusing those poisons the
        // callee signature and Cranelift panics during call lowering, so reuse
        // only when the declared ABI is identical.
        // Bare-name reuse is ONLY sound for genuine runtime/extern symbols and
        // stdlib MIR wrappers (one implementation per name by contract). A
        // BODIED user/materialized method must never collapse onto a
        // same-named entry: an empty-bodied stub named bare `forward` lands
        // in `runtime_functions` via the extern path, and every class's
        // `forward` shares that name and (ptr…)->ptr signature — collapsing
        // rebinds e.g. TransformerBlock.forward's thunk target to whichever
        // class's `forward` claimed the id first (same disease as the
        // per-file `__vtable_init__` collapse, 62f69aa7). Cross-module
        // dedup for real methods happens by QUALIFIED name below.
        let early_stdlib_mapping = crate::stdlib::runtime_mapping::StdlibMapping::builtin();
        let name_reuse_allowed =
            is_extern || early_stdlib_mapping.is_mir_wrapper_function(&function.name);
        let mut runtime_name_conflict = false;
        if let Some(&existing_func_id) = self
            .runtime_functions
            .get(&function.name)
            .filter(|_| name_reuse_allowed)
        {
            let existing_decl = self
                .module
                .declarations()
                .get_function_decl(existing_func_id);
            if Self::signatures_match(&existing_decl.signature, &sig) {
                self.function_map.insert(mir_func_id, existing_func_id);
                self.funcid_display_name
                    .entry(existing_func_id)
                    .or_insert_with(|| {
                        function
                            .qualified_name
                            .clone()
                            .unwrap_or_else(|| function.name.clone())
                    });
                let s = function.source_location;
                self.funcid_source_loc
                    .entry(existing_func_id)
                    .or_insert((s.file_id, s.line, s.column));
                return Ok(());
            }

            runtime_name_conflict = true;
            warn!(
                "Cranelift: not reusing runtime symbol '{}' for {:?}; signature mismatch existing={} expected={}",
                function.name,
                mir_func_id,
                Self::format_signature(&existing_decl.signature),
                Self::format_signature(&sig)
            );
        }

        // CROSS-MODULE LINKING: Check if this function's qualified name matches a forward reference
        // Forward references are created when compiling cross-module calls (e.g., StringIteratorUnicode
        // calling StringTools.unsafeCodeAt before StringTools is fully compiled).
        // Forward refs use qualified name as their function name (e.g., "StringTools.unsafeCodeAt")
        if let Some(ref qualified_name) = function.qualified_name {
            // Check if there's a forward reference with this qualified name
            if let Some(&forward_ref_func_id) = self.runtime_functions.get(qualified_name) {
                // Only link if this function has a body (non-extern)
                // This allows the real implementation to use the forward ref's func_id
                if !is_extern {
                    let forward_decl = self
                        .module
                        .declarations()
                        .get_function_decl(forward_ref_func_id);
                    if Self::signatures_match(&forward_decl.signature, &sig) {
                        debug!(
                            ": Linking function '{}' to forward reference '{}' - MIR {:?} -> Cranelift {:?}",
                            function.name, qualified_name, mir_func_id, forward_ref_func_id
                        );
                        self.function_map.insert(mir_func_id, forward_ref_func_id);
                        self.funcid_display_name
                            .insert(forward_ref_func_id, qualified_name.clone());
                        let s = function.source_location;
                        self.funcid_source_loc
                            .insert(forward_ref_func_id, (s.file_id, s.line, s.column));
                        // Also track by qualified name for future lookups
                        self.qualified_name_to_func
                            .insert(qualified_name.clone(), forward_ref_func_id);
                        return Ok(());
                    }

                    warn!(
                        "Cranelift: not linking '{}' to forward reference '{}'; signature mismatch existing={} expected={}",
                        function.name,
                        qualified_name,
                        Self::format_signature(&forward_decl.signature),
                        Self::format_signature(&sig)
                    );
                }
            }
        }

        // Determine linkage and name based on whether this is an extern function.
        // Reuse the mapping built for the name-reuse guard above.
        let is_stdlib_mir_wrapper =
            !runtime_name_conflict && early_stdlib_mapping.is_mir_wrapper_function(&function.name);
        let (func_name, linkage) = if is_extern {
            // Extern functions use their actual name and Import linkage
            if runtime_name_conflict {
                (
                    format!("{}__extern_{}", function.name, mir_func_id.0),
                    Linkage::Import,
                )
            } else {
                (function.name.clone(), Linkage::Import)
            }
        } else {
            if is_stdlib_mir_wrapper {
                // Stdlib MIR wrappers use their actual names with Export linkage
                // so that forward references can resolve to them
                (function.name.clone(), Linkage::Export)
            } else {
                // Regular functions get unique names and Export linkage
                // Include module_counter to avoid collisions when compiling multiple MIR modules
                if let Some(ref qualified_name) = function.qualified_name {
                    // Use qualified name for better debugging/profiling
                    (
                        format!(
                            "m{}__{}__func_{}",
                            self.module_counter,
                            qualified_name.replace(".", "_"),
                            mir_func_id.0
                        ),
                        Linkage::Export,
                    )
                } else {
                    (
                        format!("m{}_func_{}", self.module_counter, mir_func_id.0),
                        Linkage::Export,
                    )
                }
            }
        };

        let func_id = self
            .module
            .declare_function(&func_name, linkage, &sig)
            .map_err(|e| format!("Failed to declare function: {}", e))?;

        debug!(
            " Cranelift: Declared '{}' - MIR={:?} -> Cranelift={:?}, {} params",
            func_name,
            mir_func_id,
            func_id,
            function.signature.parameters.len()
        );
        self.function_map.insert(mir_func_id, func_id);
        self.funcid_display_name.insert(
            func_id,
            function
                .qualified_name
                .clone()
                .unwrap_or_else(|| function.name.clone()),
        );
        let s = function.source_location;
        self.funcid_source_loc
            .insert(func_id, (s.file_id, s.line, s.column));

        // Track extern functions and stdlib wrapper functions in runtime_functions
        // so we don't declare them twice across MIR modules.
        // DO NOT track all functions — unqualified names like "new", "get", "toString"
        // collide across classes, causing signature mismatches.
        if is_extern {
            if !runtime_name_conflict {
                self.runtime_functions
                    .insert(function.name.clone(), func_id);
            }
        } else if is_stdlib_mir_wrapper {
            self.runtime_functions
                .insert(function.name.clone(), func_id);
        }

        Ok(())
    }

    fn signatures_match(existing: &Signature, expected: &Signature) -> bool {
        existing.call_conv == expected.call_conv
            && existing.params == expected.params
            && existing.returns == expected.returns
    }

    fn format_signature(sig: &Signature) -> String {
        let params = sig
            .params
            .iter()
            .map(|p| format!("{:?}/{:?}", p.value_type, p.purpose))
            .collect::<Vec<_>>()
            .join(",");
        let returns = sig
            .returns
            .iter()
            .map(|r| format!("{:?}/{:?}", r.value_type, r.purpose))
            .collect::<Vec<_>>()
            .join(",");
        format!("({}) -> ({})", params, returns)
    }

    /// Declare a libc function (malloc, realloc, free)
    /// These are provided by the system C library
    fn declare_libc_function(
        &mut self,
        name: &str,
        param_count: usize,
        has_return: bool,
    ) -> Result<FuncId, String> {
        // Check if already declared
        if let Some(&func_id) = self.runtime_functions.get(name) {
            return Ok(func_id);
        }

        // Create signature for standard libc memory functions
        let mut sig = self.module.make_signature();

        match name {
            "malloc" => {
                // fn malloc(size: size_t) -> *void
                // size_t is pointer-sized (i64 on 64-bit, i32 on 32-bit)
                sig.params.push(AbiParam::new(self.pointer_type)); // size
                sig.returns.push(AbiParam::new(self.pointer_type)); // *void
            }
            "realloc" => {
                // fn realloc(ptr: *void, size: size_t) -> *void
                sig.params.push(AbiParam::new(self.pointer_type)); // ptr
                sig.params.push(AbiParam::new(self.pointer_type)); // size
                sig.returns.push(AbiParam::new(self.pointer_type)); // *void
            }
            "free" => {
                // fn free(ptr: *void)
                sig.params.push(AbiParam::new(self.pointer_type)); // ptr
                // no return value
            }
            _ => return Err(format!("Unknown libc function: {}", name)),
        }

        // Declare the function with Import linkage (external symbol from libc)
        let func_id = self
            .module
            .declare_function(name, Linkage::Import, &sig)
            .map_err(|e| format!("Failed to declare libc function {}: {}", name, e))?;

        debug!(
            ": Declared libc {} as Cranelift func_id: {:?}",
            name, func_id
        );
        self.runtime_functions.insert(name.to_string(), func_id);
        Ok(func_id)
    }

    /// Declare a runtime function from our Rayzor runtime library
    ///
    /// Unlike libc functions, these have explicit parameter and return types specified.
    fn declare_runtime_function(
        &mut self,
        name: &str,
        param_types: &[types::Type],
        return_type: Option<types::Type>,
    ) -> Result<FuncId, String> {
        // Check if already declared
        if let Some(&func_id) = self.runtime_functions.get(name) {
            return Ok(func_id);
        }

        // Create signature
        let mut sig = self.module.make_signature();
        for &param_type in param_types {
            sig.params.push(AbiParam::new(param_type));
        }
        if let Some(ret_type) = return_type {
            sig.returns.push(AbiParam::new(ret_type));
        }

        // Declare the function with Import linkage (external symbol from runtime)
        let func_id = self
            .module
            .declare_function(name, Linkage::Import, &sig)
            .map_err(|e| format!("Failed to declare runtime function {}: {}", name, e))?;

        debug!(
            ": Declared runtime {} as Cranelift func_id: {:?}",
            name, func_id
        );
        self.runtime_functions.insert(name.to_string(), func_id);
        Ok(func_id)
    }

    /// Define a minimal trap stub for a function that failed compilation.
    /// This prevents cranelift's finalize_definitions from panicking on
    /// declared-but-uncompiled functions.
    /// Declare the runtime function a stub calls to name itself.
    fn declare_uncompiled_reporter(&mut self) -> Result<FuncId, String> {
        const NAME: &str = "rayzor_uncompiled_function";
        if let Some(&existing) = self.runtime_functions.get(NAME) {
            return Ok(existing);
        }
        let mut sig = self.module.make_signature();
        sig.params.push(AbiParam::new(self.pointer_type));
        sig.params.push(AbiParam::new(self.pointer_type));
        let func_id = self
            .module
            .declare_function(NAME, Linkage::Import, &sig)
            .map_err(|e| format!("declaring {NAME}: {e}"))?;
        self.runtime_functions.insert(NAME.to_string(), func_id);
        Ok(func_id)
    }

    /// The stub's own name, as bytes it can point at.
    fn intern_stub_name(&mut self, display: &str) -> Result<DataId, String> {
        if let Some(&existing) = self.stub_name_data.get(display) {
            return Ok(existing);
        }
        let symbol = format!("stubname_{}", self.stub_name_data.len());
        let data_id = self
            .module
            .declare_data(&symbol, Linkage::Local, false, false)
            .map_err(|e| format!("declaring stub name data: {e}"))?;
        let mut desc = DataDescription::new();
        desc.define(display.as_bytes().to_vec().into_boxed_slice());
        self.module
            .define_data(data_id, &desc)
            .map_err(|e| format!("defining stub name data: {e}"))?;
        self.stub_name_data.insert(display.to_string(), data_id);
        Ok(data_id)
    }

    fn define_trap_stub(
        &mut self,
        mir_func_id: IrFunctionId,
        function: &IrFunction,
    ) -> Result<(), String> {
        let func_id = *self
            .function_map
            .get(&mir_func_id)
            .ok_or("Function not declared")?;

        if self.defined_functions.contains(&func_id) {
            return Ok(());
        }

        self.ctx.func.clear();
        self.ctx.func.signature = self.module.make_signature();

        // Replicate the exact same signature as declare_function would have created
        let uses_sret = function.signature.uses_sret;
        if uses_sret {
            self.ctx.func.signature.params.push(AbiParam::special(
                self.pointer_type,
                ArgumentPurpose::StructReturn,
            ));
        }

        let already_has_env_param = !function.signature.parameters.is_empty()
            && function.signature.parameters[0].name == "env";
        let is_c_calling_conv =
            function.signature.calling_convention == crate::ir::CallingConvention::C;

        // Match declare_function: only add env for indirect target functions
        let needs_env = !already_has_env_param
            && !is_c_calling_conv
            && self.functions_with_env.contains(&mir_func_id);
        if needs_env {
            self.ctx
                .func
                .signature
                .params
                .push(AbiParam::new(types::I64));
        }

        for param in &function.signature.parameters {
            let cranelift_type = self.mir_type_to_cranelift(&param.ty)?;
            self.ctx
                .func
                .signature
                .params
                .push(AbiParam::new(cranelift_type));
        }

        if !uses_sret {
            let return_type = self.mir_type_to_cranelift(&function.signature.return_type)?;
            if return_type != types::INVALID {
                self.ctx
                    .func
                    .signature
                    .returns
                    .push(AbiParam::new(return_type));
            }
        }

        // The body says which function this was before it stops. A bare trap
        // kills the process with SIGTRAP and nothing else, which reads the same
        // whether the construct was unsupported, the defining module was never
        // compiled, or the compiler miscompiled it -- and a corpus of those is
        // undiagnosable. Reached only when something actually calls it, so
        // stubs for functions nobody calls stay silent.
        let reporter = self.declare_uncompiled_reporter()?;
        let display = function
            .qualified_name
            .clone()
            .unwrap_or_else(|| function.name.clone());
        let name_data = self.intern_stub_name(&display)?;

        let mut builder_ctx = FunctionBuilderContext::new();
        let mut builder = FunctionBuilder::new(&mut self.ctx.func, &mut builder_ctx);
        let block = builder.create_block();
        builder.append_block_params_for_function_params(block);
        builder.switch_to_block(block);
        builder.seal_block(block);

        let gv = self.module.declare_data_in_func(name_data, builder.func);
        let name_ptr = builder.ins().symbol_value(self.pointer_type, gv);
        let name_len = builder
            .ins()
            .iconst(self.pointer_type, display.len() as i64);
        let callee = self.module.declare_func_in_func(reporter, builder.func);
        builder.ins().call(callee, &[name_ptr, name_len]);
        // It does not return, but Cranelift needs the block terminated.
        builder
            .ins()
            .trap(cranelift_codegen::ir::TrapCode::user(1).unwrap());
        builder.finalize(self.module.isa().frontend_config());

        self.module
            .define_function(func_id, &mut self.ctx)
            .map_err(|e| format!("Failed to define trap stub: {}", e))?;
        self.defined_functions.insert(func_id);
        if let Some(code) = self.ctx.compiled_code() {
            self.code_sizes.insert(func_id, code.code_buffer().len());
        }
        self.module.clear_context(&mut self.ctx);

        Ok(())
    }

    /// Compile a function body (second pass)
    fn compile_function(
        &mut self,
        mir_func_id: IrFunctionId,
        mir_module: &IrModule,
        function: &IrFunction,
    ) -> Result<(), String> {
        // Get the Cranelift function ID
        let func_id = *self
            .function_map
            .get(&mir_func_id)
            .ok_or("Function not declared")?;

        // CRITICAL: Check if this function's body was already defined
        // This can happen when functions are shared across modules (e.g., stdlib wrappers)
        // and the same function appears in multiple MIR modules
        // We track by Cranelift FuncId (not MIR name) because different modules can have
        // functions with the same MIR name (e.g., 'new') but different Cranelift symbols
        if self.defined_functions.contains(&func_id) {
            return Ok(());
        }

        // Clear context for new function
        self.ctx.func.clear();
        self.ctx.func.signature = self.module.make_signature();

        // Check if we need sret (struct return convention)
        let uses_sret = function.signature.uses_sret;

        // If using sret, add hidden first parameter for return value pointer
        if uses_sret {
            self.ctx.func.signature.params.push(AbiParam::special(
                self.pointer_type,
                ArgumentPurpose::StructReturn,
            ));
        }

        // Add environment parameter for Haxe calling convention functions only
        // DO NOT add env parameter for:
        // - C calling convention functions (they're wrappers around externs)
        // - Lambda functions (they already have an explicit 'env' parameter)
        let already_has_env_param = !function.signature.parameters.is_empty()
            && function.signature.parameters[0].name == "env";
        let is_c_calling_conv =
            function.signature.calling_convention == crate::ir::CallingConvention::C;

        // Match declare_function: only add env for indirect target functions
        let needs_env = !already_has_env_param
            && !is_c_calling_conv
            && self.functions_with_env.contains(&mir_func_id);
        if needs_env {
            self.ctx
                .func
                .signature
                .params
                .push(AbiParam::new(types::I64));
        }

        // Add parameters to signature
        debug!(
            " Cranelift: Function '{}' has {} parameters",
            function.name,
            function.signature.parameters.len()
        );
        for (i, param) in function.signature.parameters.iter().enumerate() {
            debug!(" Cranelift:   param[{}]: {} ({})", i, param.name, param.ty);
            let cranelift_type = self.mir_type_to_cranelift(&param.ty)?;
            self.ctx
                .func
                .signature
                .params
                .push(AbiParam::new(cranelift_type));
        }

        // Add return type to signature (void for sret functions)
        if uses_sret {
            // sret functions return void - the value is written through the pointer
        } else {
            let return_type = self.mir_type_to_cranelift(&function.signature.return_type)?;
            if return_type != types::INVALID {
                self.ctx
                    .func
                    .signature
                    .returns
                    .push(AbiParam::new(return_type));
            }
        }

        // Build the function body using FunctionBuilder
        let mut builder_ctx = FunctionBuilderContext::new();
        let mut builder = FunctionBuilder::new(&mut self.ctx.func, &mut builder_ctx);

        // Clear value map for new function
        self.value_map.clear();

        // Clear per-function liveness slot tracking (MarkMoved/CheckLive)
        self.liveness_slots.clear();
        self.liveness_names.clear();

        // Create entry block
        let entry_block = builder.create_block();
        builder.append_block_params_for_function_params(entry_block);
        builder.switch_to_block(entry_block);

        // Map function parameters to their Cranelift values
        let param_values = builder.block_params(entry_block).to_vec();

        // Determine if this function already has an explicit 'env' parameter (e.g., lambdas)
        let already_has_env_param = !function.signature.parameters.is_empty()
            && function.signature.parameters[0].name == "env";
        let is_c_calling_conv =
            function.signature.calling_convention == crate::ir::CallingConvention::C;

        // If using sret, first parameter is the return pointer
        // Environment parameter is next (if added implicitly, not for lambdas with explicit env)
        let sret_offset = if uses_sret { 1 } else { 0 };

        if already_has_env_param {
            // Lambda with explicit env parameter: parameters map directly
            // No hidden environment parameter was added in declare_function
            // param_values[sret_offset] is the first user parameter (which is 'env')
            for (i, param) in function.signature.parameters.iter().enumerate() {
                self.value_map
                    .insert(param.reg, param_values[i + sret_offset]);
            }
            // For lambdas, the env parameter is the first user parameter
            // current_env_param should point to it
            self.current_env_param = Some(param_values[sret_offset]);
        } else if is_c_calling_conv || !self.functions_with_env.contains(&mir_func_id) {
            // C calling convention OR env-free direct function: no hidden env parameter
            for (i, param) in function.signature.parameters.iter().enumerate() {
                self.value_map
                    .insert(param.reg, param_values[i + sret_offset]);
            }
            self.current_env_param = None;
        } else {
            // Regular Haxe function with implicit hidden environment parameter
            let env_offset = sret_offset;
            let param_offset = env_offset + 1;
            self.current_env_param = Some(param_values[env_offset]);
            for (i, param) in function.signature.parameters.iter().enumerate() {
                self.value_map
                    .insert(param.reg, param_values[i + param_offset]);
            }
        }

        // Store sret pointer for use in Return terminator
        let sret_ptr = if uses_sret {
            Some(param_values[0])
        } else {
            None
        };

        // Note: Don't seal entry block yet, we need to add instructions first

        // Pre-walk the function MIR to collect every IrId used by MarkMoved /
        // CheckLive. Allocate a 1-byte ExplicitSlot per id up-front and seed
        // it to `1` (live) at the *start* of the entry block. This guarantees
        // that the slot dominates every CheckLive — not just CheckLives that
        // happen to share a block with the seeding MarkMoved. Seeding at the
        // first lexical encounter (the previous design) is unsound when the
        // first encounter sits inside a conditional branch: a sibling path
        // to CheckLive would observe an undefined slot.
        let liveness_ids = Self::collect_liveness_ids(function);
        for id in &liveness_ids {
            let slot = builder.create_sized_stack_slot(StackSlotData::new(
                StackSlotKind::ExplicitSlot,
                1, // 1 byte (i8): 1 = live, 0 = moved
                1, // 1-byte alignment
            ));
            let one = builder.ins().iconst(types::I8, 1);
            builder.ins().stack_store(types::I64, one, slot, 0);
            self.liveness_slots.insert(*id, slot);
        }

        // Build the IrId -> variable-name map used by the CheckLive lowering
        // to emit a user-visible name in `rayzor_panic_use_after_move` and to
        // keep the panic-name data section bounded (one DataId per distinct
        // variable name, not per CheckLive site). Names come from the
        // function's declared locals first and then its parameters; ids not
        // present in either fall back to "<anon>" at the use site.
        for id in &liveness_ids {
            if let Some(local) = function.locals.get(id) {
                if !local.name.is_empty() {
                    self.liveness_names.insert(*id, local.name.clone());
                    continue;
                }
            }
            if let Some(param) = function.signature.parameters.iter().find(|p| p.reg == *id) {
                if !param.name.is_empty() {
                    self.liveness_names.insert(*id, param.name.clone());
                }
            }
        }

        // First pass: Create all Cranelift blocks for MIR blocks
        let mut block_map = std::collections::BTreeMap::new();
        // debug!("Cranelift: Function {} has {} blocks in CFG", function.name, function.cfg.blocks.len());
        for (mir_block_id, mir_block) in &function.cfg.blocks {
            // debug!("Cranelift:   Block {:?} has {} phi nodes, {} instructions",
            //  mir_block_id, mir_block.phi_nodes.len(), mir_block.instructions.len());
            // Reuse the Cranelift entry block, which already carries the
            // function's parameters. The entry is whichever block the CFG names,
            // not necessarily block 0.
            if *mir_block_id == function.cfg.entry_block {
                block_map.insert(*mir_block_id, entry_block);
            } else {
                let cl_block = builder.create_block();
                block_map.insert(*mir_block_id, cl_block);
            }
        }

        // Second pass: Translate instructions for each block
        // Process blocks in reverse post-order (RPO) to ensure definitions are
        // visited before uses, which is critical after inlining creates blocks
        // with higher IDs in the middle of control flow.
        let blocks_to_process = {
            let mut rpo = Vec::new();
            let mut visited = std::collections::BTreeSet::new();
            let mut stack = vec![(function.cfg.entry_block, false)];
            while let Some((block_id, processed)) = stack.pop() {
                if processed {
                    if let Some(block) = function.cfg.blocks.get(&block_id) {
                        rpo.push((block_id, block));
                    }
                    continue;
                }
                if !visited.insert(block_id) {
                    continue;
                }
                stack.push((block_id, true));
                // Push successors in reverse order so they're processed in forward order
                let successors: Vec<IrBlockId> =
                    match function.cfg.blocks.get(&block_id).map(|b| &b.terminator) {
                        Some(IrTerminator::Branch { target }) => vec![*target],
                        Some(IrTerminator::CondBranch {
                            true_target,
                            false_target,
                            ..
                        }) => vec![*true_target, *false_target],
                        Some(IrTerminator::Switch { cases, default, .. }) => {
                            let mut targets: Vec<IrBlockId> =
                                cases.iter().map(|(_, t)| *t).collect();
                            targets.push(*default);
                            targets
                        }
                        _ => vec![],
                    };
                for succ in successors.into_iter().rev() {
                    if !visited.contains(&succ) {
                        stack.push((succ, false));
                    }
                }
            }
            rpo.reverse();
            // Add any unreachable blocks not visited by RPO
            for (block_id, block) in &function.cfg.blocks {
                if !visited.contains(block_id) {
                    rpo.push((*block_id, block));
                }
            }
            rpo
        };

        // Track which blocks have been translated
        let mut translated_blocks = std::collections::BTreeSet::new();

        // Resumable loop headers, worked out once. Both `find_loop_headers` and
        // `osr_layout` build a dominator tree, so asking per block would make
        // this quadratic in the size of the function.
        let osr_layouts: BTreeMap<IrBlockId, crate::ir::osr::OsrLayout> = if self.emit_osr_probes {
            crate::ir::osr::find_loop_headers(function)
                .into_iter()
                .filter_map(|h| crate::ir::osr::osr_layout(function, h).ok().map(|l| (h, l)))
                .collect()
        } else {
            BTreeMap::new()
        };
        // What a helper hands back, which is what the probe returns. A void
        // return maps to INVALID rather than an error, and putting that in a
        // signature makes Cranelift panic, so it has to be treated as "returns
        // nothing" alongside the types that do not map at all.
        let osr_return_clir = if function.signature.uses_sret {
            None
        } else {
            match Self::mir_type_to_cranelift_static(&function.signature.return_type) {
                Ok(t) if t != types::INVALID => Some(t),
                _ => None,
            }
        };

        for (mir_block_id, mir_block) in blocks_to_process {
            let cl_block = *block_map
                .get(&mir_block_id)
                .ok_or_else(|| format!("Block {:?} not found in block_map", mir_block_id))?;

            // Switch to this block (entry block is already active, but switch anyway for clarity)
            builder.switch_to_block(cl_block);

            // Translate phi nodes first
            // debug!("Cranelift: Block {:?} has {} phi nodes", mir_block_id, mir_block.phi_nodes.len());
            for phi_node in &mir_block.phi_nodes {
                // eprintln!("  Phi node: dest={:?}, ty={:?}", phi_node.dest, phi_node.ty);
                // eprintln!("  Incoming edges ({}):", phi_node.incoming.len());
                // for (from_block, value_id) in &phi_node.incoming {
                //     eprintln!("    from block {:?}: value {:?}", from_block, value_id);
                // }
                Self::translate_phi_node_static(
                    &mut self.value_map,
                    &mut builder,
                    phi_node,
                    &block_map,
                    &function.cfg,
                )?;
                // eprintln!("    After translation, value_map has {:?}", self.value_map.keys().collect::<Vec<_>>());
            }

            // The probe goes after the phis are bound: a loop-carried value is
            // read straight from its phi, which by this point has chosen the
            // value this iteration runs with.
            if let Some(layout) = osr_layouts.get(&mir_block_id) {
                Self::emit_osr_back_edge_probe(
                    &self.value_map,
                    &mut builder,
                    &function.name,
                    layout,
                    osr_return_clir,
                )?;
            }

            // Translate instructions
            for instruction in &mir_block.instructions {
                // Some MIR producers can leave unreachable instructions after a terminator.
                // Cranelift forbids appending instructions once a block is filled.
                if let Some(current_block) = builder.current_block() {
                    if let Some(last_inst) = builder.func.layout.last_inst(current_block) {
                        if builder.func.dfg.insts[last_inst].opcode().is_terminator() {
                            warn!(
                                "Skipping instruction after terminator in function '{}' block {:?}: {:?}",
                                function.name, mir_block_id, instruction
                            );
                            break;
                        }
                    }
                }
                let inst_result = Self::translate_instruction(
                    &mut self.value_map,
                    &mut builder,
                    instruction,
                    function,
                    &self.function_map,
                    &mut self.runtime_functions,
                    mir_module,
                    &mut self.module,
                    &mut self.closure_environments,
                    self.current_env_param,
                    &mut self.string_data,
                    &mut self.string_counter,
                    &self.functions_with_env,
                    &mut self.liveness_slots,
                    &self.liveness_names,
                    entry_block,
                );
                inst_result?;
            }

            // Translate terminator
            // debug!("Cranelift: MIR terminator for block {:?}: {:?}", mir_block_id, mir_block.terminator);
            let block_already_terminated = builder
                .current_block()
                .and_then(|block| builder.func.layout.last_inst(block))
                .map(|inst| builder.func.dfg.insts[inst].opcode().is_terminator())
                .unwrap_or(false);
            if !block_already_terminated {
                if let Err(e) = Self::translate_terminator_static(
                    &mut self.value_map,
                    &mut builder,
                    &mir_block.terminator,
                    &block_map,
                    function,
                    sret_ptr,
                ) {
                    debug!(
                        "\n!!! Error translating terminator in function '{}' block {:?}: {}",
                        function.name, mir_block_id, e
                    );
                    trace!("=== Cranelift IR so far ===");
                    debug!("{}", self.ctx.func.display());
                    trace!("=== End IR ===\n");
                    return Err(e);
                }
            } else {
                debug!(
                    "Skipping duplicate terminator translation in function '{}' block {:?}",
                    function.name, mir_block_id
                );
            }

            translated_blocks.insert(mir_block_id);
        }

        // Third pass: Seal all blocks after all have been translated
        // This is crucial for loops - a block can only be sealed after all predecessors
        // have been processed (including back edges)
        for mir_block_id in translated_blocks {
            let cl_block = *block_map.get(&mir_block_id).unwrap();
            builder.seal_block(cl_block);
        }

        // Finalize the function
        builder.finalize(self.module.isa().frontend_config());

        // Print Cranelift IR if debug mode
        if cfg!(debug_assertions) {
            debug!("\n=== Cranelift IR for {} ===", function.name);
            debug!("{}", self.ctx.func.display());
            trace!("=== End Cranelift IR ===\n");
        }
        // RAYZOR_DUMP_CLIF=<substr> — dump CLIF for any function whose
        // name contains <substr>. One-shot debug helper; remove or
        // gate behind a proper flag once `rayzor debug` exists.
        //
        // NOTE: this site is BEFORE `module.define_function()`, which
        // is where egraph elaboration / GVN / DCE / regalloc run. The
        // dump here shows the user-built CLIF; the post-elaboration
        // CLIF (what actually executes) lands AFTER define_function
        // and is also dumped — set RAYZOR_DUMP_CLIF_STAGE=pre|post|both
        // to control which. Default `both` is what most investigators
        // want; the 2026-06-07 sys-call-loop-body workflow burnt three
        // agent-rounds analysing the pre-elaboration CLIF thinking it
        // was post-elaboration. Two clearly-labelled dumps avoids the
        // same trap.
        let dump_pat = std::env::var("RAYZOR_DUMP_CLIF").ok();
        let dump_stage =
            std::env::var("RAYZOR_DUMP_CLIF_STAGE").unwrap_or_else(|_| "both".to_string());
        let dump_matches = dump_pat.as_ref().is_some_and(|pat| {
            function.name.contains(pat)
                || function
                    .qualified_name
                    .as_deref()
                    .map(|n| n.contains(pat))
                    .unwrap_or(false)
        });
        if dump_matches && (dump_stage == "pre" || dump_stage == "both") {
            eprintln!(
                "\n=== CLIF[pre-elaboration] for {} (mir={:?}, cl={:?}) ===\n{}\n=== /CLIF[pre] ===\n",
                function.name,
                mir_func_id,
                func_id,
                self.ctx.func.display()
            );
        }
        // `asm` prints the machine code Cranelift emits for the function.
        if dump_matches && dump_stage == "asm" {
            self.ctx.set_disasm(true);
        }
        // Refusing malformed CLIF costs more than it saves in release: several
        // functions the verifier rejects lower and run correctly today, and a
        // stub in their place aborts the program. Debug builds still reject,
        // and RAYZOR_VERIFY_CLIF=1 asks for the same in release.
        if cfg!(debug_assertions)
            || std::env::var_os("RAYZOR_VERIFY_CLIF").as_deref() == Some(std::ffi::OsStr::new("1"))
        {
            if let Err(errors) =
                cranelift_codegen::verify_function(&self.ctx.func, self.module.isa())
            {
                return Err(format!("Verifier errors in {}: {}", function.name, errors));
            }
        }

        if !dump_matches {
            if let Some(queue) = self.deferred_defines.as_mut() {
                let func = std::mem::replace(&mut self.ctx.func, Function::new());
                queue.push((func_id, mir_func_id, func));
                self.defined_functions.insert(func_id);
                self.module.clear_context(&mut self.ctx);
                return Ok(());
            }
        }

        // Define the function in the module. Cranelift can still panic while
        // lowering/register-allocating target code; catch that so users see
        // the Rayzor/MIR function that produced invalid CLIF instead of only
        // a backend-internal assertion.
        let define_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.module.define_function(func_id, &mut self.ctx)
        }));
        match define_result {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                return Err(format!(
                    "Failed to define function '{}': {}",
                    function.name, e
                ));
            }
            Err(payload) => {
                let panic_msg = payload
                    .downcast_ref::<&str>()
                    .copied()
                    .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
                    .unwrap_or("<non-string panic>");
                return Err(format!(
                    "Cranelift panicked while defining function '{}' (qualified={:?}, mir={:?}, cl={:?}): {}",
                    function.name, function.qualified_name, mir_func_id, func_id, panic_msg
                ));
            }
        }

        // Post-elaboration CLIF dump — what actually runs after egraph
        // elaboration / GVN / DCE / regalloc. Pair with the pre-
        // elaboration dump above; default `both` shows both, matched
        // by RAYZOR_DUMP_CLIF substring. See the rationale at the
        // pre-dump site for why two dumps matter.
        if dump_matches && dump_stage == "asm" {
            if let Some(asm) = self.ctx.compiled_code().and_then(|c| c.vcode.as_ref()) {
                eprintln!(
                    "\n=== ASM for {} (mir={:?}, cl={:?}) ===\n{}\n=== /ASM ===\n",
                    function.name, mir_func_id, func_id, asm
                );
            }
        }
        if dump_matches && (dump_stage == "post" || dump_stage == "both") {
            eprintln!(
                "\n=== CLIF[post-elaboration] for {} (mir={:?}, cl={:?}) ===\n{}\n=== /CLIF[post] ===\n",
                function.name,
                mir_func_id,
                func_id,
                self.ctx.func.display()
            );
        }

        // Track that this function has been defined to prevent duplicate definitions
        self.defined_functions.insert(func_id);
        debug!(
            ": Successfully defined function '{}' (MIR {:?}, Cranelift {:?})",
            function.name, mir_func_id, func_id
        );

        if let Some(code) = self.ctx.compiled_code() {
            self.code_sizes.insert(func_id, code.code_buffer().len());
        }
        // Clear the context for next function
        self.module.clear_context(&mut self.ctx);

        Ok(())
    }

    /// Collect phi node arguments when branching to a block
    /// This function also coerces value types if they don't match the expected phi parameter type
    fn collect_phi_args_with_coercion(
        value_map: &BTreeMap<IrId, Value>,
        function: &IrFunction,
        target_block: IrBlockId,
        from_block: IrBlockId,
        builder: &mut FunctionBuilder,
    ) -> Result<Vec<BlockArg>, String> {
        let target = function
            .cfg
            .blocks
            .get(&target_block)
            .ok_or_else(|| format!("Target block {:?} not found", target_block))?;

        let mut phi_args = Vec::new();

        // For each phi node in the target block, find the incoming value from our block
        for phi_node in &target.phi_nodes {
            // Find the incoming value for this phi from our current block
            let incoming_value = phi_node
                .incoming
                .iter()
                .find(|(block_id, _)| *block_id == from_block)
                .map(|(_, value_id)| value_id)
                .ok_or_else(|| {
                    format!(
                        "No incoming value for phi node {:?} from block {:?}",
                        phi_node.dest, from_block
                    )
                })?;

            // Look up the Cranelift value for this MIR value
            let cl_value = *value_map.get(incoming_value).ok_or_else(|| {
                format!(
                    "Value {:?} not found in value_map for phi incoming (phi dest={:?}, from_block={:?}, target_block={:?}, func={})",
                    incoming_value, phi_node.dest, from_block, target_block, function.name
                )
            })?;

            // Get the expected Cranelift type from the phi node's MIR type
            let expected_cl_type = match &phi_node.ty {
                crate::ir::IrType::I8 => types::I8,
                crate::ir::IrType::I16 => types::I16,
                crate::ir::IrType::I32 => types::I32,
                crate::ir::IrType::I64 | crate::ir::IrType::NullInt => types::I64,
                crate::ir::IrType::F32 => types::F32,
                crate::ir::IrType::F64 => types::F64,
                crate::ir::IrType::Bool => types::I8,
                crate::ir::IrType::Ptr(_) => types::I64,
                crate::ir::IrType::Ref(_) => types::I64,
                // SIMD vector phi: keep the vector type so the block param and
                // the incoming values share the FPR/vector reg class (see the
                // matching arm in translate_phi_node_static).
                crate::ir::IrType::Vector { .. } => {
                    Self::mir_type_to_cranelift_static(&phi_node.ty).unwrap_or(types::I64)
                }
                _ => types::I64,
            };

            // Check if the actual value type matches expected; coerce if not
            let actual_type = builder.func.dfg.value_type(cl_value);
            let final_value = if actual_type != expected_cl_type {
                debug!(
                    ": Phi arg type mismatch for {:?}: actual {:?}, expected {:?}, coercing",
                    phi_node.dest, actual_type, expected_cl_type
                );
                // Coerce the value
                match (actual_type, expected_cl_type) {
                    // i64 -> i32 truncation
                    (types::I64, types::I32) => builder.ins().ireduce(types::I32, cl_value),
                    (types::I64, types::I8) => builder.ins().ireduce(types::I8, cl_value),
                    (types::I32, types::I8) => builder.ins().ireduce(types::I8, cl_value),
                    // i32 -> i64 extension
                    (types::I32, types::I64) => builder.ins().sextend(types::I64, cl_value),
                    // i8 -> i32/i64
                    (types::I8, types::I32) => builder.ins().sextend(types::I32, cl_value),
                    (types::I8, types::I64) => builder.ins().sextend(types::I64, cl_value),
                    // integer <-> float coercions on phi edges. Without these,
                    // Cranelift can accept mismatched block-argument types in
                    // release builds and later panic in AArch64 regalloc when
                    // moving between GPR and FPR classes.
                    (types::I8, types::F32) => {
                        let wide = builder.ins().sextend(types::I32, cl_value);
                        builder.ins().fcvt_from_sint(types::F32, wide)
                    }
                    (types::I8, types::F64) => {
                        let wide = builder.ins().sextend(types::I32, cl_value);
                        builder.ins().fcvt_from_sint(types::F64, wide)
                    }
                    (types::I32, types::F32) => builder.ins().fcvt_from_sint(types::F32, cl_value),
                    (types::I32, types::F64) => builder.ins().fcvt_from_sint(types::F64, cl_value),
                    (types::I64, types::F32) => builder.ins().fcvt_from_sint(types::F32, cl_value),
                    (types::I64, types::F64) => builder.ins().fcvt_from_sint(types::F64, cl_value),
                    (types::F32, types::I8) => {
                        let int = builder.ins().fcvt_to_sint(types::I32, cl_value);
                        builder.ins().ireduce(types::I8, int)
                    }
                    (types::F64, types::I8) => {
                        let int = builder.ins().fcvt_to_sint(types::I32, cl_value);
                        builder.ins().ireduce(types::I8, int)
                    }
                    (types::F32, types::I32) => builder.ins().fcvt_to_sint(types::I32, cl_value),
                    (types::F32, types::I64) => builder.ins().fcvt_to_sint(types::I64, cl_value),
                    (types::F64, types::I32) => builder.ins().fcvt_to_sint(types::I32, cl_value),
                    (types::F64, types::I64) => builder.ins().fcvt_to_sint(types::I64, cl_value),
                    (types::F32, types::F64) => builder.ins().fpromote(types::F64, cl_value),
                    (types::F64, types::F32) => builder.ins().fdemote(types::F32, cl_value),
                    // Same type - no conversion needed
                    (from, to) if from == to => cl_value,
                    // Fallback: log warning and use as-is (may cause verifier error)
                    _ => {
                        debug!(
                            "WARNING: Cannot coerce phi arg from {:?} to {:?}",
                            actual_type, expected_cl_type
                        );
                        cl_value
                    }
                }
            } else {
                cl_value
            };

            // Wrap in BlockArg for the fork's phi node API
            phi_args.push(BlockArg::Value(final_value));
        }

        Ok(phi_args)
    }

    /// Translate a phi node to Cranelift IR
    fn translate_phi_node_static(
        value_map: &mut BTreeMap<IrId, Value>,
        builder: &mut FunctionBuilder,
        phi_node: &crate::ir::IrPhiNode,
        block_map: &BTreeMap<IrBlockId, Block>,
        _cfg: &crate::ir::IrControlFlowGraph,
    ) -> Result<(), String> {
        // Create block parameters for the phi node
        // In Cranelift, phi nodes are represented as block parameters

        // Get the Cranelift type for the phi node
        // For static methods, we need to use a simple type mapping
        let cl_type = match &phi_node.ty {
            crate::ir::IrType::I8 => cranelift_codegen::ir::types::I8,
            crate::ir::IrType::I16 => cranelift_codegen::ir::types::I16,
            crate::ir::IrType::I32 => cranelift_codegen::ir::types::I32,
            crate::ir::IrType::I64 | crate::ir::IrType::NullInt => {
                cranelift_codegen::ir::types::I64
            }
            crate::ir::IrType::F32 => cranelift_codegen::ir::types::F32,
            crate::ir::IrType::F64 => cranelift_codegen::ir::types::F64,
            crate::ir::IrType::Bool => cranelift_codegen::ir::types::I8,
            crate::ir::IrType::Ptr(_) => cranelift_codegen::ir::types::I64, // Assume 64-bit pointers
            crate::ir::IrType::Ref(_) => cranelift_codegen::ir::types::I64, // Assume 64-bit refs
            // SIMD vector phi (e.g. a SIMD4f loop accumulator <4 x f32>): must
            // be a vector Cranelift type, NOT the I64 default — otherwise the
            // block param is a GPR while the incoming values are FPR/vector
            // regs, and AArch64 regalloc panics in gen_move (GPR<->FPR move).
            crate::ir::IrType::Vector { .. } => Self::mir_type_to_cranelift_static(&phi_node.ty)
                .unwrap_or(cranelift_codegen::ir::types::I64),
            _ => cranelift_codegen::ir::types::I64, // Default
        };

        // Get the current block
        let current_block = builder
            .current_block()
            .ok_or_else(|| "No current block for phi node".to_string())?;

        // Append a block parameter
        let block_param = builder.append_block_param(current_block, cl_type);

        // Map the phi node's destination register to the block parameter
        value_map.insert(phi_node.dest, block_param);

        Ok(())
    }

    /// `String.charCodeAt`: a byte read in place when the string is ASCII
    /// (its counted characters equal its bytes) and the index is in range;
    /// anything else, a null string included, calls the runtime.
    /// `HaxeString` is `{ ptr (0), len (8), cap (16), chars (24) }`.
    fn lower_char_code_at(
        builder: &mut FunctionBuilder,
        runtime: cranelift_codegen::ir::FuncRef,
        args: &[Value],
    ) -> Option<Value> {
        let [s, index] = args[..] else {
            return None;
        };
        let at = match builder.func.dfg.value_type(index) {
            types::I64 => index,
            t if t.is_int() => builder.ins().sextend(types::I64, index),
            _ => return None,
        };
        let fast = builder.create_block();
        let slow = builder.create_block();
        let check = builder.create_block();
        let done = builder.create_block();
        builder.append_block_param(done, types::I64);

        let present =
            builder
                .ins()
                .icmp_imm_u(cranelift_codegen::ir::condcodes::IntCC::NotEqual, s, 0);
        builder.ins().brif(present, check, &[], slow, &[]);

        builder.switch_to_block(check);
        builder.seal_block(check);
        let len = builder
            .ins()
            .load(types::I64, MemFlagsData::trusted(), s, 8i32);
        let chars = builder
            .ins()
            .load(types::I64, MemFlagsData::trusted(), s, 24i32);
        let ascii = builder
            .ins()
            .icmp(cranelift_codegen::ir::condcodes::IntCC::Equal, chars, len);
        let in_range = builder.ins().icmp(
            cranelift_codegen::ir::condcodes::IntCC::UnsignedLessThan,
            at,
            len,
        );
        let ok = builder.ins().band(ascii, in_range);
        builder.ins().brif(ok, fast, &[], slow, &[]);

        builder.switch_to_block(fast);
        builder.seal_block(fast);
        let data = builder
            .ins()
            .load(types::I64, MemFlagsData::trusted(), s, 0i32);
        let addr = builder.ins().iadd(data, at);
        let byte = builder
            .ins()
            .uload8(types::I64, MemFlagsData::trusted(), addr, 0i32);
        builder.ins().jump(done, &[byte.into()]);

        builder.switch_to_block(slow);
        builder.seal_block(slow);
        let call = builder.ins().call(runtime, args);
        let code = builder.inst_results(call)[0];
        builder.ins().jump(done, &[code.into()]);

        builder.switch_to_block(done);
        builder.seal_block(done);
        Some(builder.block_params(done)[0])
    }

    /// `Array.push` stored in place when the array is plain (no flags), has
    /// 8-byte slots, already holds an element and has room, and the value is
    /// not a Dynamic box, which is when the runtime would store the bits
    /// unchanged. Anything else calls the runtime.
    /// `HaxeArray` is `{ ptr (0), len (8), cap (16), elem_size (24), flags (32) }`.
    fn lower_array_push(
        builder: &mut FunctionBuilder,
        runtime: cranelift_codegen::ir::FuncRef,
        args: &[Value],
    ) -> Option<Value> {
        use cranelift_codegen::ir::condcodes::IntCC;
        let [arr, bits, tag, _metadata] = args[..] else {
            return None;
        };
        if builder.func.dfg.value_type(bits) != types::I64 {
            return None;
        }
        let call_result = builder.func.dfg.signatures
            [builder.func.dfg.ext_funcs[runtime].signature]
            .returns
            .first()
            .map(|r| r.value_type)?;
        let fast = builder.create_block();
        let slow = builder.create_block();
        let check = builder.create_block();
        let done = builder.create_block();
        builder.append_block_param(done, call_result);

        let present = builder.ins().icmp_imm_u(IntCC::NotEqual, arr, 0);
        builder.ins().brif(present, check, &[], slow, &[]);

        builder.switch_to_block(check);
        builder.seal_block(check);
        let flags = MemFlagsData::trusted();
        let len = builder.ins().load(types::I64, flags, arr, 8i32);
        let cap = builder.ins().load(types::I64, flags, arr, 16i32);
        let elem_size = builder.ins().load(types::I64, flags, arr, 24i32);
        let array_flags = builder.ins().load(types::I64, flags, arr, 32i32);
        let plain = builder.ins().icmp_imm_u(IntCC::Equal, array_flags, 0);
        let slots = builder.ins().icmp_imm_u(IntCC::Equal, elem_size, 8);
        let started = builder.ins().icmp_imm_u(IntCC::NotEqual, len, 0);
        let room = builder.ins().icmp(IntCC::UnsignedLessThan, len, cap);
        let tag = match builder.func.dfg.value_type(tag) {
            types::I32 => tag,
            t if t.is_int() => builder.ins().ireduce(types::I32, tag),
            _ => return None,
        };
        let concrete = builder.ins().icmp_imm_u(IntCC::NotEqual, tag, 12);
        let a = builder.ins().band(plain, slots);
        let b = builder.ins().band(started, room);
        let c = builder.ins().band(a, b);
        let ok = builder.ins().band(c, concrete);
        builder.ins().brif(ok, fast, &[], slow, &[]);

        builder.switch_to_block(fast);
        builder.seal_block(fast);
        let data = builder.ins().load(types::I64, flags, arr, 0i32);
        let offset = builder.ins().ishl_imm_u(len, 3);
        let slot = builder.ins().iadd(data, offset);
        builder.ins().store(flags, bits, slot, 0i32);
        let new_len = builder.ins().iadd_imm_u(len, 1);
        builder.ins().store(flags, new_len, arr, 8i32);
        let result = if call_result == types::I64 {
            new_len
        } else {
            builder.ins().ireduce(call_result, new_len)
        };
        builder.ins().jump(done, &[result.into()]);

        builder.switch_to_block(slow);
        builder.seal_block(slow);
        let call = builder.ins().call(runtime, args);
        let pushed = builder.inst_results(call)[0];
        builder.ins().jump(done, &[pushed.into()]);

        builder.switch_to_block(done);
        builder.seal_block(done);
        Some(builder.block_params(done)[0])
    }

    /// Lower selected hot runtime calls as inline Cranelift instructions.
    ///
    /// This keeps parity for both true extern-table calls and tree-shaken
    /// empty-CFG runtime declarations that no longer appear in `extern_functions`.
    fn try_lower_runtime_intrinsic(
        builder: &mut FunctionBuilder,
        callee_name: &str,
        arg_values: &[Value],
    ) -> Option<Value> {
        match callee_name {
            // Math intrinsics.
            "haxe_math_sqrt" | "haxe_math_abs" | "haxe_math_floor" | "haxe_math_ceil"
            | "haxe_math_round"
                if arg_values.len() == 1 =>
            {
                let arg = arg_values[0];
                let arg_type = builder.func.dfg.value_type(arg);

                // Convert ints to f64 where needed; otherwise skip unsupported input types.
                if arg_type.is_float() || arg_type == types::I32 || arg_type == types::I64 {
                    let float_arg = if arg_type.is_float() {
                        arg
                    } else {
                        builder.ins().fcvt_from_sint(types::F64, arg)
                    };

                    let rounded = match callee_name {
                        "haxe_math_sqrt" => builder.ins().sqrt(float_arg),
                        "haxe_math_abs" => builder.ins().fabs(float_arg),
                        "haxe_math_floor" => builder.ins().floor(float_arg),
                        "haxe_math_ceil" => builder.ins().ceil(float_arg),
                        // Haxe rounds halves toward positive infinity.
                        "haxe_math_round" => {
                            let down = builder.ins().floor(float_arg);
                            let frac = builder.ins().fsub(float_arg, down);
                            let (half, one) =
                                if builder.func.dfg.value_type(float_arg) == types::F32 {
                                    (builder.ins().f32const(0.5), builder.ins().f32const(1.0))
                                } else {
                                    (builder.ins().f64const(0.5), builder.ins().f64const(1.0))
                                };
                            let up = builder.ins().fcmp(
                                cranelift_codegen::ir::condcodes::FloatCC::GreaterThanOrEqual,
                                frac,
                                half,
                            );
                            let next = builder.ins().fadd(down, one);
                            builder.ins().select(up, next, down)
                        }
                        _ => unreachable!(),
                    };
                    // floor/ceil/round return `Int` in Haxe (runtime signature
                    // `(f64) -> i32`, `x.floor() as i32`): convert the rounded
                    // f64 to i32 so the result register matches the declared
                    // type. Without this the caller reads a float register where
                    // it expects an int, scrambling downstream values. Saturating
                    // conversion mirrors Rust's `as i32`. sqrt/abs return Float.
                    let result = match callee_name {
                        "haxe_math_floor" | "haxe_math_ceil" | "haxe_math_round" => {
                            builder.ins().fcvt_to_sint_sat(types::I32, rounded)
                        }
                        _ => rounded,
                    };
                    debug!(
                        "Math intrinsic: {} -> native Cranelift instruction",
                        callee_name
                    );
                    Some(result)
                } else {
                    debug!(
                        "Math intrinsic: {} skipped, unsupported arg type {:?}",
                        callee_name, arg_type
                    );
                    None
                }
            }

            // Std.int(): float/int to i32.
            "haxe_std_int" if arg_values.len() == 1 => {
                let arg = arg_values[0];
                let arg_type = builder.func.dfg.value_type(arg);
                let result = if arg_type.is_float() {
                    builder.ins().fcvt_to_sint_sat(types::I32, arg)
                } else if arg_type == types::I64 {
                    builder.ins().ireduce(types::I32, arg)
                } else {
                    arg
                };
                debug!("Std intrinsic: haxe_std_int -> {:?} to i32", arg_type);
                Some(result)
            }

            // HaxeArray.length inline load.
            // Layout: { ptr (0), len (8), cap (16), elem_size (24) }.
            "haxe_array_length" if arg_values.len() == 1 => {
                let arr_ptr = arg_values[0];
                let len = builder
                    .ins()
                    .load(types::I64, MemFlagsData::trusted(), arr_ptr, 8i32);
                debug!("Array intrinsic: haxe_array_length -> inline load");
                Some(len)
            }

            // HaxeArray.get_ptr inline pointer arithmetic.
            "haxe_array_get_ptr" if arg_values.len() == 2 => {
                let arr_ptr = arg_values[0];
                let index = arg_values[1];
                let data_ptr =
                    builder
                        .ins()
                        .load(types::I64, MemFlagsData::trusted(), arr_ptr, 0i32);
                let elem_size =
                    builder
                        .ins()
                        .load(types::I64, MemFlagsData::trusted(), arr_ptr, 24i32);
                let byte_offset = builder.ins().imul(index, elem_size);
                let elem_ptr = builder.ins().iadd(data_ptr, byte_offset);
                debug!("Array intrinsic: haxe_array_get_ptr -> inline pointer arithmetic");
                Some(elem_ptr)
            }

            _ => None,
        }
    }

    /// Collect every IrId that appears as the `src` operand of a `MarkMoved`
    /// or `CheckLive` instruction anywhere in the function.
    ///
    /// Used by `compile_function` to pre-allocate liveness stack slots and
    /// seed them to `1` (live) in the entry block — *before* per-block
    /// translation. Seeding at entry guarantees the slot is defined on
    /// every control-flow path that reaches a `CheckLive`, even when the
    /// first lexical occurrence is inside a conditional branch.
    fn collect_liveness_ids(func: &IrFunction) -> BTreeSet<IrId> {
        let mut ids = BTreeSet::new();
        for (_block_id, block) in &func.cfg.blocks {
            for inst in &block.instructions {
                match inst {
                    IrInstruction::MarkMoved { src } | IrInstruction::CheckLive { src, .. } => {
                        ids.insert(*src);
                    }
                    _ => {}
                }
            }
        }
        ids
    }

    /// Look up the per-IrId liveness stack slot used by `MarkMoved`/`CheckLive`.
    ///
    /// Slots are pre-allocated and pre-seeded to `1` (live) in the entry block
    /// by `compile_function` *before* translation begins (see
    /// `collect_liveness_ids`). This is a pure lookup: if the slot is missing
    /// the pre-walk failed to find this IrId — which would be a compiler bug.
    /// Any new ownership IR instruction that names an `IrId` as live-state
    /// must be added to `collect_liveness_ids` or this will panic.
    fn get_liveness_slot(src: IrId, liveness_slots: &BTreeMap<IrId, StackSlot>) -> StackSlot {
        if let Some(&slot) = liveness_slots.get(&src) {
            return slot;
        }
        panic!(
            "liveness slot for IrId {:?} was not pre-allocated by collect_liveness_ids; \
             this indicates a MarkMoved/CheckLive site that the pre-walk missed",
            src
        );
    }

    /// Translate a single MIR instruction to Cranelift IR (static method)
    #[allow(clippy::too_many_arguments)]
    fn translate_instruction(
        value_map: &mut BTreeMap<IrId, Value>,
        builder: &mut FunctionBuilder,
        instruction: &IrInstruction,
        function: &IrFunction,
        function_map: &BTreeMap<IrFunctionId, FuncId>,
        runtime_functions: &mut BTreeMap<String, FuncId>,
        mir_module: &IrModule,
        module: &mut JITModule,
        closure_environments: &mut BTreeMap<IrId, Value>,
        current_env_param: Option<Value>,
        string_data: &mut BTreeMap<String, DataId>,
        string_counter: &mut usize,
        functions_with_env: &BTreeSet<IrFunctionId>,
        liveness_slots: &mut BTreeMap<IrId, StackSlot>,
        liveness_names: &BTreeMap<IrId, String>,
        entry_block: Block,
    ) -> Result<(), String> {
        use crate::ir::IrInstruction;

        // Debug: Log every instruction being lowered
        if matches!(instruction, IrInstruction::Cast { .. }) {
            debug!("Cranelift: Lowering Cast instruction: {:?}", instruction);
        }

        match instruction {
            IrInstruction::Const { dest, value } => {
                let cl_value = Self::translate_const_value(
                    builder,
                    value,
                    function_map,
                    runtime_functions,
                    module,
                    string_data,
                    string_counter,
                )?;
                value_map.insert(*dest, cl_value);
            }

            IrInstruction::Copy { dest, src } => {
                // Copy: For Copy types (Int, Bool, etc.) - just copy the value
                let src_value = *value_map
                    .get(src)
                    .ok_or_else(|| format!("Source value {:?} not found", src))?;
                value_map.insert(*dest, src_value);
                // Note: src remains valid after copy
            }

            IrInstruction::SsaBarrier { dest, src, ty: _ } => {
                // SsaBarrier is emitted as a passthrough at this level
                // because the actual opacity primitive for extern call
                // results is inserted in-place by the CallDirect handler
                // (which knows the call's actual Cranelift type and so
                // can pick a class-correct primitive). Future MIR passes
                // that emit SsaBarrier directly should rely on the
                // ssa_barrier_value helper instead.
                let src_value = *value_map
                    .get(src)
                    .ok_or_else(|| format!("SsaBarrier src {:?} not found", src))?;
                value_map.insert(*dest, src_value);
            }

            IrInstruction::Move { dest, src } => {
                // Move: Transfer ownership - move the value and invalidate source
                let src_value = *value_map
                    .get(src)
                    .ok_or_else(|| format!("Source value {:?} not found for move", src))?;
                value_map.insert(*dest, src_value);
                // Invalidate source - any future use is a compile error (caught by MIR validation)
                // In codegen, we just don't remove it from value_map to keep the value alive
                // The MIR validator ensures src isn't used after the move
            }

            IrInstruction::MarkMoved { src } => {
                // Ownership: mark the per-IrId liveness slot as 0 (moved).
                // The slot is pre-allocated and seeded to 1 (live) in the
                // entry block by `compile_function` before translation.
                let slot = Self::get_liveness_slot(*src, liveness_slots);
                let zero = builder.ins().iconst(types::I8, 0);
                builder.ins().stack_store(types::I64, zero, slot, 0);
            }

            IrInstruction::CheckLive { src, location } => {
                // Ownership: assert the per-IrId liveness slot is non-zero.
                // If zero, call rayzor_panic_use_after_move(name_ptr, name_len, line)
                // and trap. Otherwise continue at `live_block`.
                let slot = Self::get_liveness_slot(*src, liveness_slots);
                let live_byte = builder.ins().stack_load(types::I64, types::I8, slot, 0);

                let live_block = builder.create_block();
                let trap_block = builder.create_block();
                builder
                    .ins()
                    .brif(live_byte, live_block, &[], trap_block, &[]);

                // ---- trap_block: call rayzor_panic_use_after_move(ptr, len, line); trap
                builder.switch_to_block(trap_block);
                builder.seal_block(trap_block);

                // Intern the variable name as a string in the data section.
                // Use the user-visible variable name from the per-function
                // liveness_names map so the panic data is intelligible AND so
                // `string_data` interns one DataId per distinct *variable
                // name*. Previously this used `format!("{:?}", src)` which
                // produced strings like `"IrId(123)"` that were both useless
                // to users and effectively per-site unique (linear growth in
                // CheckLive count). Fall back to "<anon>" for IrIds without
                // a recorded name (e.g. compiler-synthesised temporaries).
                let var_name: String = liveness_names
                    .get(src)
                    .cloned()
                    .unwrap_or_else(|| "<anon>".to_string());
                let data_id = if let Some(&existing) = string_data.get(&var_name) {
                    existing
                } else {
                    let name = format!("str_{}", *string_counter);
                    *string_counter += 1;
                    let data_id = module
                        .declare_data(&name, Linkage::Local, false, false)
                        .map_err(|e| {
                            format!("Failed to declare use-after-move var name data: {}", e)
                        })?;
                    let mut data_desc = DataDescription::new();
                    data_desc.define(var_name.as_bytes().to_vec().into_boxed_slice());
                    module.define_data(data_id, &data_desc).map_err(|e| {
                        format!("Failed to define use-after-move var name data: {}", e)
                    })?;
                    string_data.insert(var_name.clone(), data_id);
                    data_id
                };
                let gv = module.declare_data_in_func(data_id, builder.func);
                let name_ptr = builder.ins().symbol_value(types::I64, gv);
                let name_len = builder.ins().iconst(types::I64, var_name.len() as i64);
                let line_val = builder.ins().iconst(types::I64, i64::from(location.line));

                // Get or declare rayzor_panic_use_after_move(i64, i64, i64) -> noreturn
                let panic_func_id =
                    if let Some(&fid) = runtime_functions.get("rayzor_panic_use_after_move") {
                        fid
                    } else {
                        let mut sig = module.make_signature();
                        sig.params.push(AbiParam::new(types::I64)); // var_name ptr
                        sig.params.push(AbiParam::new(types::I64)); // var_name len
                        sig.params.push(AbiParam::new(types::I64)); // line
                        // No return type — function is noreturn (`-> !` in Rust).
                        let fid = module
                            .declare_function("rayzor_panic_use_after_move", Linkage::Import, &sig)
                            .map_err(|e| {
                                format!("Failed to declare rayzor_panic_use_after_move: {}", e)
                            })?;
                        runtime_functions.insert("rayzor_panic_use_after_move".to_string(), fid);
                        fid
                    };
                let panic_ref = module.declare_func_in_func(panic_func_id, builder.func);
                builder
                    .ins()
                    .call(panic_ref, &[name_ptr, name_len, line_val]);
                // Function is noreturn but Cranelift doesn't know that; emit an
                // explicit trap as the block terminator for verifier sanity.
                builder
                    .ins()
                    .trap(cranelift_codegen::ir::TrapCode::user(2).unwrap());

                // ---- live_block: continue normal execution
                builder.switch_to_block(live_block);
                builder.seal_block(live_block);
            }

            IrInstruction::BorrowImmutable {
                dest,
                src,
                lifetime: _,
            } => {
                // Borrow immutable: Create a pointer to the value
                // In Cranelift, this is just the address of the value
                let src_value = *value_map
                    .get(src)
                    .ok_or_else(|| format!("Source value {:?} not found for borrow", src))?;

                // For heap-allocated objects, the value is already a pointer - just use it
                // For stack values, we'd need to take their address
                // TODO: Distinguish between stack and heap values
                value_map.insert(*dest, src_value);

                // Note: src remains valid - borrows don't invalidate
                // Multiple immutable borrows allowed (enforced by MIR validation)
            }

            IrInstruction::BorrowMutable {
                dest,
                src,
                lifetime: _,
            } => {
                // Borrow mutable: Create an exclusive pointer to the value
                let src_value = *value_map
                    .get(src)
                    .ok_or_else(|| format!("Source value {:?} not found for mut borrow", src))?;

                // Like immutable borrow, but exclusive
                value_map.insert(*dest, src_value);

                // Note: MIR validation ensures:
                // 1. Only ONE mutable borrow exists at a time
                // 2. No immutable borrows exist while mutable borrow is active
                // 3. src is not accessed while borrowed mutably
            }

            IrInstruction::Clone { dest, src } => {
                // Clone: Call the clone function for this type
                let src_value = *value_map
                    .get(src)
                    .ok_or_else(|| format!("Source value {:?} not found for clone", src))?;

                // Look up the clone function for this type
                // For now, we'll use memcpy for simple objects
                // TODO: Call actual clone() method if type has one

                // Get the size of the object to clone
                // For heap objects, we need to allocate new memory and deep copy
                let ptr_type = module.target_config().pointer_type();

                // Allocate new memory (same size as source)
                // This is simplified - real implementation needs type info
                let size_val = builder.ins().iconst(ptr_type, 64); // Placeholder size

                // Call rayzor_malloc - need to convert FuncId to FuncRef
                let malloc_func_id = *runtime_functions
                    .get("malloc") // Use libc malloc directly
                    .ok_or_else(|| "malloc not found".to_string())?;
                let malloc_func_ref = module.declare_func_in_func(malloc_func_id, builder.func);

                // Malloc is a libc function, it does NOT take an environment parameter.
                // The CallDirect logic below handles this distinction.
                let inst = builder.ins().call(malloc_func_ref, &[size_val]);
                let new_ptr = builder.inst_results(inst)[0];

                // Copy data from source to destination
                // TODO: Use actual memcpy or call clone() method
                builder.emit_small_memory_copy(
                    module.target_config(),
                    new_ptr,
                    src_value,
                    64, // size
                    8,  // alignment
                    8,  // alignment
                    true,
                    cranelift_codegen::ir::MemFlagsData::new(),
                );

                value_map.insert(*dest, new_ptr);
                // Both src and dest now own separate objects
            }

            IrInstruction::EndBorrow { borrow } => {
                // EndBorrow: Explicitly end a borrow's lifetime
                // In Cranelift, this is mostly a no-op since borrows are just pointers
                // The main purpose is to mark the end of the borrow scope for validation

                // We could optionally remove from value_map to catch use-after-end-borrow
                // but that's already enforced by MIR validation

                // In a more sophisticated implementation, we might:
                // 1. Insert debug assertions to check borrow validity
                // 2. Update borrow tracking metadata
                // 3. Enable optimizations (value can be moved after borrow ends)

                // For now, it's just a marker for the validator
            }

            IrInstruction::BinOp {
                dest,
                op,
                left,
                right,
            } => {
                // Get type from register_types, locals, or phi nodes. The phi_nodes
                // fallback mirrors the Cmp arm below — when both operands are
                // phi-defined (loop-carried induction variables), neither has a
                // register_types entry, but the phi itself carries the type.
                let phi_ty = function
                    .cfg
                    .blocks
                    .values()
                    .flat_map(|b| b.phi_nodes.iter())
                    .find(|phi| phi.dest == *left || phi.dest == *right)
                    .map(|phi| &phi.ty);
                let ty = function
                    .register_types
                    .get(dest)
                    .or_else(|| function.register_types.get(left))
                    .or_else(|| function.register_types.get(right))
                    .or_else(|| function.locals.get(dest).map(|local| &local.ty))
                    .or(phi_ty)
                    .ok_or_else(|| format!("Type not found for BinOp dest {:?}", dest))?;

                let value =
                    Self::lower_binary_op_static(value_map, builder, op, ty, *left, *right)?;
                value_map.insert(*dest, value);
            }

            IrInstruction::UnOp { dest, op, operand } => {
                // Get type from register_types, locals, or phi nodes (see BinOp above).
                let phi_ty = function
                    .cfg
                    .blocks
                    .values()
                    .flat_map(|b| b.phi_nodes.iter())
                    .find(|phi| phi.dest == *operand)
                    .map(|phi| &phi.ty);
                let ty = function
                    .register_types
                    .get(dest)
                    .or_else(|| function.register_types.get(operand))
                    .or_else(|| function.locals.get(dest).map(|local| &local.ty))
                    .or(phi_ty)
                    .ok_or_else(|| format!("Type not found for UnOp dest {:?}", dest))?;

                let value = Self::lower_unary_op_static(value_map, builder, op, ty, *operand)?;
                value_map.insert(*dest, value);
            }

            IrInstruction::Cmp {
                dest,
                op,
                left,
                right,
            } => {
                // Get type from register_types map, locals, or phi nodes
                let phi_ty = function
                    .cfg
                    .blocks
                    .values()
                    .flat_map(|b| b.phi_nodes.iter())
                    .find(|phi| phi.dest == *left)
                    .map(|phi| &phi.ty);
                let ty = function
                    .register_types
                    .get(left)
                    .or_else(|| function.locals.get(left).map(|local| &local.ty))
                    .or(phi_ty)
                    .ok_or_else(|| format!("Type not found for Cmp operand {:?} (right={:?}, dest={:?}, op={:?}) in function '{}'", left, right, dest, op, function.name))?;

                let value =
                    Self::lower_compare_op_static(value_map, builder, op, ty, *left, *right)?;
                value_map.insert(*dest, value);
            }

            IrInstruction::Load { dest, ptr, ty } => {
                let value = Self::lower_load_static(value_map, builder, ty, *ptr)?;
                value_map.insert(*dest, value);
            }

            IrInstruction::Store {
                ptr,
                value,
                store_ty,
                ..
            } => {
                // Determine if this is a struct field store that needs widening.
                // All Rayzor object fields are 8-byte slots. Narrow integer stores
                // (i32/i16/i8) must be widened to i64 to avoid leaving upper bytes
                // uninitialized. But f64 stores are already 8 bytes — they should
                // NOT be widened through i64, keeping values in XMM registers.
                let is_struct_field = if let Some(ptr_ty) = function.register_types.get(ptr) {
                    if let IrType::Ptr(inner) = ptr_ty {
                        !matches!(inner.as_ref(), IrType::U8 | IrType::I8)
                    } else {
                        false
                    }
                } else {
                    false
                };
                if is_struct_field {
                    let val = *value_map.get(value).ok_or("Store: value not found")?;
                    let ptr_val = *value_map.get(ptr).ok_or("Store: ptr not found")?;
                    let val_ty = builder.func.dfg.value_type(val);

                    // Check if the store type is known to be f64 — keep in XMM register
                    let is_float_field = matches!(store_ty, Some(IrType::F64) | Some(IrType::F32))
                        || val_ty.is_float();

                    let val = if val_ty.bits() < 64 && val_ty.is_int() && !is_float_field {
                        // Widen narrow integers to fill 8-byte slot
                        builder.ins().sextend(types::I64, val)
                    } else {
                        // f64/f32 are already correct width — store directly
                        val
                    };
                    let flags = MemFlagsData::new().with_aligned().with_notrap();
                    builder.ins().store(flags, val, ptr_val, 0);
                } else {
                    Self::lower_store_static(value_map, builder, *ptr, *value)?;
                }
            }

            IrInstruction::Alloc { dest, ty, count } => {
                // Get count value - look for it in value_map
                let count_val = match count {
                    Some(count_id) => {
                        // Try to get the count from value_map (should be a Cranelift iconst)
                        if let Some(&count_value) = value_map.get(count_id) {
                            // Extract immediate value from Cranelift instruction
                            // The value should be defined by an iconst instruction
                            match builder.func.dfg.value_def(count_value) {
                                cranelift_codegen::ir::ValueDef::Result(inst, _) => {
                                    if let cranelift_codegen::ir::InstructionData::UnaryImm {
                                        imm,
                                        ..
                                    } = builder.func.dfg.insts[inst]
                                    {
                                        Some(imm.bits() as u32)
                                    } else {
                                        warn!(
                                            "Alloc count instruction is not UnaryImm, defaulting to 1"
                                        );
                                        Some(1)
                                    }
                                }
                                _ => {
                                    warn!(
                                        "Alloc count value not from instruction result, defaulting to 1"
                                    );
                                    Some(1)
                                }
                            }
                        } else {
                            warn!(
                                "Alloc count IrId {:?} not found in value_map, defaulting to 1",
                                count_id
                            );
                            Some(1)
                        }
                    }
                    None => None,
                };
                let value = Self::lower_alloca_static(builder, ty, count_val)?;
                value_map.insert(*dest, value);
            }

            IrInstruction::CallDirect {
                dest,
                func_id,
                args,
                arg_ownership: _,
                type_args: _, // Handled by monomorphization pass before codegen
                is_tail_call: _,
            } => {
                // TODO: Use arg_ownership to generate proper move/borrow/clone code
                // Check if this is an extern function call
                if let Some(extern_func) = mir_module.extern_functions.get(func_id) {
                    // This is an external runtime function call
                    info!("Calling external function: {}", extern_func.name);
                    debug!(
                        "[extern_func] calling_convention={:?}, param_count={}",
                        extern_func.signature.calling_convention,
                        extern_func.signature.parameters.len()
                    );
                    if log::log_enabled!(log::Level::Debug) {
                        for (i, p) in extern_func.signature.parameters.iter().enumerate() {
                            debug!("[extern_func]   param[{}] '{}': {:?}", i, p.name, p.ty);
                        }
                    }

                    // Declare the external function if not already declared
                    let cl_func_id = if let Some(&id) = runtime_functions.get(&extern_func.name) {
                        debug!("[extern_func] Already declared as {:?}", id);
                        id
                    } else {
                        // Declare the external runtime function dynamically
                        let mut sig = module.make_signature();

                        // Add parameters using actual types from the extern function signature
                        // Apply C ABI integer promotion for non-Windows platforms
                        for param in &extern_func.signature.parameters {
                            let mut cranelift_type = Self::mir_type_to_cranelift_static(&param.ty)?;

                            // For C calling convention externs on non-Windows platforms, extend i32/u32 to i64
                            if !cfg!(target_os = "windows")
                                && extern_func.signature.calling_convention
                                    == crate::ir::CallingConvention::C
                            {
                                match param.ty {
                                    crate::ir::IrType::I32 | crate::ir::IrType::U32 => {
                                        debug!(
                                            "!!! [DYNAMIC DECL] Extending {} param '{}' from {:?} to i64",
                                            extern_func.name, param.name, param.ty
                                        );
                                        cranelift_type = types::I64;
                                    }
                                    _ => {}
                                }
                            }

                            sig.params.push(AbiParam::new(cranelift_type));
                        }

                        // Add return type using actual type from the extern function signature
                        if extern_func.signature.return_type != crate::ir::IrType::Void {
                            let return_type = Self::mir_type_to_cranelift_static(
                                &extern_func.signature.return_type,
                            )?;
                            if return_type != types::INVALID {
                                sig.returns.push(AbiParam::new(return_type));
                            }
                        }

                        let id = module
                            .declare_function(&extern_func.name, Linkage::Import, &sig)
                            .map_err(|e| {
                                format!(
                                    "Failed to declare runtime function {}: {}",
                                    extern_func.name, e
                                )
                            })?;

                        info!(
                            "INFO: Declared external runtime function {} as func_id: {:?}",
                            extern_func.name, id
                        );
                        runtime_functions.insert(extern_func.name.clone(), id);
                        id
                    };

                    let func_ref = module.declare_func_in_func(cl_func_id, builder.func);

                    // Lower arguments
                    // For C extern functions on non-Windows platforms, extend i32/u32 to i64
                    let mut arg_values = Vec::new();

                    // Get the expected Cranelift parameter types from the function signature
                    let expected_sig = module.declarations().get_function_decl(cl_func_id);
                    let expected_param_types: Vec<_> = expected_sig
                        .signature
                        .params
                        .iter()
                        .map(|p| p.value_type)
                        .collect();

                    for (i, &arg_reg) in args.iter().enumerate() {
                        let mut cl_value = *value_map.get(&arg_reg).ok_or_else(|| {
                            format!("Argument register {:?} not found in value_map", arg_reg)
                        })?;

                        // Check if this C extern function parameter needs extension
                        // On ARM64/Apple Silicon, C ABI requires i32 values to be extended to i64
                        if !cfg!(target_os = "windows")
                            && extern_func.signature.calling_convention
                                == crate::ir::CallingConvention::C
                        {
                            // Get the actual Cranelift type of the value
                            let cl_value_type = builder.func.dfg.value_type(cl_value);

                            // Get the expected Cranelift type from the signature (not the MIR type)
                            let expected_cl_type = expected_param_types.get(i).copied();

                            // Extend i32 to i64 if the Cranelift signature expects i64
                            if cl_value_type == types::I32 && expected_cl_type == Some(types::I64) {
                                debug!(
                                    "!!! [EXTERN BRANCH] Extending arg {} for {} from i32 to i64 (based on Cranelift signature)",
                                    i, extern_func.name
                                );
                                cl_value = builder.ins().sextend(types::I64, cl_value);
                            } else if cl_value_type == types::I8
                                && expected_cl_type == Some(types::I64)
                            {
                                debug!(
                                    "!!! [EXTERN BRANCH] Extending arg {} for {} from i8 to i64",
                                    i, extern_func.name
                                );
                                cl_value = builder.ins().sextend(types::I64, cl_value);
                            } else if let Some(param) = extern_func.signature.parameters.get(i) {
                                // Fallback to MIR type-based conversions for special cases
                                if (cl_value_type == types::I32 || cl_value_type == types::I64)
                                    && matches!(param.ty, crate::ir::IrType::F64)
                                {
                                    // Integer to float conversion (e.g., Math.abs(-5))
                                    cl_value = builder.ins().fcvt_from_sint(types::F64, cl_value);
                                } else if (cl_value_type == types::I32
                                    || cl_value_type == types::I64)
                                    && matches!(param.ty, crate::ir::IrType::F32)
                                {
                                    // Integer to float32 conversion
                                    cl_value = builder.ins().fcvt_from_sint(types::F32, cl_value);
                                }
                            }
                        }
                        arg_values.push(cl_value);
                    }

                    let intrinsic_result = if extern_func.name == CHAR_CODE_AT {
                        Self::lower_char_code_at(builder, func_ref, &arg_values)
                    } else if extern_func.name == ARRAY_PUSH {
                        Self::lower_array_push(builder, func_ref, &arg_values)
                    } else {
                        Self::try_lower_runtime_intrinsic(
                            builder,
                            extern_func.name.as_str(),
                            &arg_values,
                        )
                    };

                    if let Some(result) = intrinsic_result {
                        if let Some(dest_reg) = dest {
                            let opaque = Self::ssa_barrier_value(builder, result);
                            value_map.insert(*dest_reg, opaque);
                        }
                    } else {
                        // Make the call
                        let call_inst = builder.ins().call(func_ref, &arg_values);

                        // Get return value if any
                        if let Some(dest_reg) = dest {
                            let results = builder.inst_results(call_inst);
                            if !results.is_empty() {
                                // Wrap extern-call result in an SSA barrier
                                // that the Cranelift egraph cannot elaborate
                                // through. Closes the bug class documented in
                                // bugs_sys_getenv_in_ctor_residual + the
                                // companion Sys-call-in-generate hang.
                                let opaque = Self::ssa_barrier_value(builder, results[0]);
                                value_map.insert(*dest_reg, opaque);
                            }
                        }
                    }
                } else {
                    // Post path-A+E this lookup should never miss: the fixup
                    // pass rewrites stale ids and the strict assert flags any
                    // surviving unresolvable refs as E0420 before codegen.
                    debug_assert!(
                        mir_module.functions.contains_key(func_id),
                        "Called function {:?} not found in module — stale call target leaked past fixup_stale_cross_module_refs",
                        func_id
                    );
                    // Check if this is a call to malloc/realloc/free
                    let called_func = mir_module.functions.get(func_id).ok_or_else(|| {
                        format!("Called function {:?} not found in module", func_id)
                    })?;

                    let (cl_func_id, func_ref) = if called_func.name == "malloc"
                        || called_func.name == "realloc"
                        || called_func.name == "free"
                    {
                        // This is a memory management function - call the libc version
                        let libc_id =
                            *runtime_functions.get(&called_func.name).ok_or_else(|| {
                                format!("libc function {} not declared", called_func.name)
                            })?;
                        debug!(
                            "[In {}] Redirecting {} call (MIR func_id={:?}) to libc func_id: {:?}",
                            function.name, called_func.name, func_id, libc_id
                        );
                        let func_ref = module.declare_func_in_func(libc_id, builder.func);
                        debug!(
                            ": [In {}] Got func_ref for {} (libc_id={:?}): {:?}",
                            function.name, called_func.name, libc_id, func_ref
                        );
                        (libc_id, func_ref)
                    } else {
                        // Normal MIR function call
                        let cl_func_id = *function_map.get(func_id).ok_or_else(|| {
                            format!("Function {:?} not found in function_map", func_id)
                        })?;
                        let func_ref = module.declare_func_in_func(cl_func_id, builder.func);
                        (cl_func_id, func_ref)
                    };

                    // Check if function uses sret (and is not extern)
                    let is_extern_func = called_func.cfg.blocks.is_empty();
                    let uses_sret = called_func.signature.uses_sret && !is_extern_func;

                    // Allocate stack space for sret if needed
                    let sret_slot = if uses_sret {
                        let ret_ty = &called_func.signature.return_type;
                        Some(Self::lower_alloca_static(builder, ret_ty, None)?)
                    } else {
                        None
                    };

                    // Translate arguments (prepend sret pointer if needed)
                    let mut call_args = Vec::new();
                    if let Some(sret_ptr) = sret_slot {
                        call_args.push(sret_ptr);
                    }

                    // Add environment argument (null for direct calls to Haxe calling convention functions)
                    // DO NOT add env argument for:
                    // - Extern functions (they're C ABI)
                    // - C calling convention functions (they're wrappers around externs)
                    // - Lambda functions (they already have an explicit 'env' parameter)
                    // - malloc/realloc/free (libc functions)
                    let is_lambda = called_func.name.starts_with("<lambda");
                    let is_c_calling_conv =
                        called_func.signature.calling_convention == crate::ir::CallingConvention::C;

                    let should_add_env = !is_extern_func
                        && !is_lambda
                        && !is_c_calling_conv
                        && !(called_func.name == "malloc"
                            || called_func.name == "realloc"
                            || called_func.name == "free")
                        && functions_with_env.contains(func_id);
                    if should_add_env {
                        // For direct calls to regular functions, we pass a null environment pointer
                        call_args.push(builder.ins().iconst(types::I64, 0));
                    }

                    // For C extern functions on non-Windows platforms, extend i32/u32 arguments to i64
                    // A function is C extern if:
                    // 1. It has C calling convention AND
                    // 2. Either (a) it has no blocks (true extern) OR (b) it has External linkage (wrapper around extern)
                    let is_c_extern = called_func.signature.calling_convention
                        == crate::ir::CallingConvention::C
                        && (is_extern_func
                            || called_func.attributes.linkage == crate::ir::Linkage::External)
                        && !cfg!(target_os = "windows");

                    for (i, arg_id) in args.iter().enumerate() {
                        let mut arg_val = *value_map.get(arg_id).ok_or_else(|| {
                            format!("Argument {:?} not found in value_map (in function '{}', calling '{}')", arg_id, function.name, called_func.name)
                        })?;

                        // Get the actual Cranelift type of the argument
                        let actual_cl_ty = builder.func.dfg.value_type(arg_val);

                        // For C extern functions on non-Windows, apply integer promotion FIRST
                        // This must happen before the MIR type comparison because Cranelift signature
                        // was declared with i64 params (C ABI promotion) but MIR still has I32 types.
                        // The key check is: if the actual Cranelift value is i32/i8 and the parameter
                        // expects i64, we need to extend.
                        if is_c_extern {
                            if let Some(param) = called_func.signature.parameters.get(i) {
                                // C ABI: extend small integer values to i64
                                // This covers cases where MIR declares I32 params (need extension)
                                // OR where MIR declares I64 but value is still i32 (also needs extension)
                                if actual_cl_ty == types::I32 || actual_cl_ty == types::I8 {
                                    match &param.ty {
                                        crate::ir::IrType::I32
                                        | crate::ir::IrType::I64
                                        | crate::ir::IrType::NullInt => {
                                            // Sign-extend to i64 for C ABI
                                            arg_val = builder.ins().sextend(types::I64, arg_val);
                                        }
                                        crate::ir::IrType::U32 | crate::ir::IrType::U64 => {
                                            // Zero-extend to i64 for C ABI
                                            arg_val = builder.ins().uextend(types::I64, arg_val);
                                        }
                                        crate::ir::IrType::Bool => {
                                            // Bools are extended to i64 in C ABI
                                            arg_val = builder.ins().sextend(types::I64, arg_val);
                                        }
                                        crate::ir::IrType::F64 => {
                                            // Convert integer to f64 (e.g., Math.abs(-5))
                                            arg_val =
                                                builder.ins().fcvt_from_sint(types::F64, arg_val);
                                        }
                                        crate::ir::IrType::F32 => {
                                            // Convert integer to f32
                                            arg_val =
                                                builder.ins().fcvt_from_sint(types::F32, arg_val);
                                        }
                                        _ => {}
                                    }
                                } else if actual_cl_ty == types::I64 {
                                    // Also handle i64 -> f64 conversion
                                    match &param.ty {
                                        crate::ir::IrType::F64 => {
                                            arg_val =
                                                builder.ins().fcvt_from_sint(types::F64, arg_val);
                                        }
                                        crate::ir::IrType::F32 => {
                                            arg_val =
                                                builder.ins().fcvt_from_sint(types::F32, arg_val);
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        } else {
                            // For non-C-extern functions, compare against MIR types and convert if needed
                            let expected_cl_ty =
                                if let Some(param) = called_func.signature.parameters.get(i) {
                                    Self::mir_type_to_cranelift_static(&param.ty)?
                                } else {
                                    types::I64 // Default fallback
                                };

                            // Insert type conversion if needed
                            if actual_cl_ty != expected_cl_ty {
                                if actual_cl_ty == types::I32 && expected_cl_ty == types::I64 {
                                    // Sign-extend i32 to i64
                                    arg_val = builder.ins().sextend(types::I64, arg_val);
                                } else if actual_cl_ty == types::I64 && expected_cl_ty == types::I32
                                {
                                    // Reduce i64 to i32
                                    arg_val = builder.ins().ireduce(types::I32, arg_val);
                                } else if (actual_cl_ty == types::I32 || actual_cl_ty == types::I64)
                                    && expected_cl_ty == types::F64
                                {
                                    // Integer to float conversion (e.g., Math.abs(-5))
                                    arg_val = builder.ins().fcvt_from_sint(types::F64, arg_val);
                                } else if (actual_cl_ty == types::I32 || actual_cl_ty == types::I64)
                                    && expected_cl_ty == types::F32
                                {
                                    // Integer to float32 conversion
                                    arg_val = builder.ins().fcvt_from_sint(types::F32, arg_val);
                                } else if actual_cl_ty == types::F64 && expected_cl_ty == types::I64
                                {
                                    // Float to integer conversion
                                    arg_val = builder.ins().fcvt_to_sint(types::I64, arg_val);
                                } else if actual_cl_ty == types::F64 && expected_cl_ty == types::I32
                                {
                                    // Float to i32 conversion
                                    arg_val = builder.ins().fcvt_to_sint(types::I32, arg_val);
                                }
                                // Other type mismatches are handled elsewhere or cause verifier errors
                            }
                        }
                        call_args.push(arg_val);
                    }

                    if is_extern_func {
                        let intrinsic = if called_func.name == CHAR_CODE_AT {
                            let func_ref = module.declare_func_in_func(cl_func_id, builder.func);
                            Self::lower_char_code_at(builder, func_ref, &call_args)
                        } else if called_func.name == ARRAY_PUSH {
                            let func_ref = module.declare_func_in_func(cl_func_id, builder.func);
                            Self::lower_array_push(builder, func_ref, &call_args)
                        } else {
                            Self::try_lower_runtime_intrinsic(
                                builder,
                                called_func.name.as_str(),
                                &call_args,
                            )
                        };
                        if let Some(intrinsic) = intrinsic {
                            if let Some(dest_reg) = dest {
                                value_map.insert(*dest_reg, intrinsic);
                            }
                            return Ok(());
                        }
                    }

                    // Emit the call instruction
                    let expected_param_types: Vec<cranelift_codegen::ir::Type> = {
                        let decl = module.declarations().get_function_decl(cl_func_id);
                        decl.signature.params.iter().map(|p| p.value_type).collect()
                    };
                    let expected_params = expected_param_types.len();
                    // Under-arity call (fewer args than the callee expects): this is the
                    // shape of a Haxe trailing optional/default param (e.g. `skip:Int = 0`)
                    // whose call site was lowered through a path that didn't run
                    // fill_default_args (notably runtime-mapped extern statics like
                    // NativeStackTrace.toHaxe). Pad the missing trailing args with
                    // zero/null of the exact declared type instead of trapping — a
                    // runtime trap here is strictly worse than calling with defaulted
                    // trailing args. Over-arity still traps below (genuinely wrong MIR).
                    if call_args.len() < expected_params {
                        let mut paddable = true;
                        let mut pads = Vec::new();
                        // Hidden sret/env params lead the Cranelift signature.
                        let hidden = usize::from(uses_sret) + usize::from(should_add_env);
                        for (slot, ty) in expected_param_types
                            .iter()
                            .enumerate()
                            .skip(call_args.len())
                        {
                            let ty = *ty;
                            // A missing `Null<Int>` argument is null, not Int 0.
                            let null_int = slot
                                .checked_sub(hidden)
                                .and_then(|i| called_func.signature.parameters.get(i))
                                .is_some_and(|p| p.ty == IrType::NullInt);
                            let v = if null_int && ty == types::I64 {
                                builder.ins().iconst(types::I64, crate::ir::NULL_INT)
                            } else if ty == types::F64 {
                                builder.ins().f64const(0.0)
                            } else if ty == types::F32 {
                                builder.ins().f32const(0.0)
                            } else if ty.is_int() {
                                builder.ins().iconst(ty, 0)
                            } else {
                                // Vector/reference params can't be cheaply zeroed here;
                                // leave the arity mismatch to the trap path.
                                paddable = false;
                                break;
                            };
                            pads.push(v);
                        }
                        if paddable {
                            warn!(
                                "CALL UNDER-ARITY in '{}': calling '{}' (MIR {:?}, CL {:?}): expected {} params, providing {} args — padding {} trailing default(s) with zero",
                                function.name,
                                called_func.name,
                                func_id,
                                cl_func_id,
                                expected_params,
                                call_args.len(),
                                pads.len()
                            );
                            call_args.extend(pads);
                        }
                    }
                    let call_mismatch = {
                        if expected_params != call_args.len() {
                            warn!(
                                "CALL MISMATCH in '{}': calling '{}' (MIR {:?}, CL {:?}): expected {} params, providing {} args, is_extern={}, env_added={}, sret={}",
                                function.name,
                                called_func.name,
                                func_id,
                                cl_func_id,
                                expected_params,
                                call_args.len(),
                                is_extern_func,
                                should_add_env,
                                uses_sret
                            );
                            for (pi, p) in called_func.signature.parameters.iter().enumerate() {
                                debug!("  MIR param[{}] '{}': {:?}", pi, p.name, p.ty);
                            }
                            true
                        } else {
                            false
                        }
                    };
                    // If call has wrong number of args, emit trap instead of crashing Cranelift.
                    // This handles imported functions with broken MIR that are never actually called.
                    if call_mismatch {
                        // Provide a dummy value for the dest register BEFORE trap
                        // (trap is a terminator that fills the block)
                        if let Some(dest_reg) = dest {
                            let dummy = builder.ins().iconst(types::I64, 0);
                            value_map.insert(*dest_reg, dummy);
                        }
                        builder
                            .ins()
                            .trap(cranelift_codegen::ir::TrapCode::user(1).unwrap());
                    } else {
                        let call_inst = builder.ins().call(func_ref, &call_args);

                        // Handle return value
                        // Special case: If the function returns Void but MIR has a dest register,
                        // just ignore the dest. This can happen with lambdas where the MIR was
                        // generated before the function signature was fully resolved.
                        if called_func.signature.return_type == crate::ir::IrType::Void {
                            // A result named for a void callee (MIR allocated one
                            // before the signature was known) reads as zero.
                            if let Some(dest_reg) = dest {
                                let zero = Self::zero_for_register(builder, function, *dest_reg);
                                value_map.insert(*dest_reg, zero);
                            }
                        } else if let Some(dest_reg) = dest {
                            if uses_sret {
                                // For sret, the "return value" is the pointer to the sret slot
                                value_map.insert(*dest_reg, sret_slot.unwrap());
                            } else {
                                // Normal return value
                                let results = builder.inst_results(call_inst);
                                if !results.is_empty() {
                                    let result_val = results[0];

                                    // Coerce return value to match expected MIR type
                                    // IMPORTANT: Only coerce if both the function signature return type AND
                                    // the MIR dest register type are primitive integers (not pointers/refs).
                                    // Truncating pointer values would cause runtime crashes.
                                    let actual_ret_ty = builder.func.dfg.value_type(result_val);

                                    // Check if the function signature says this is a primitive integer return
                                    let sig_return_is_primitive_int = matches!(
                                        &called_func.signature.return_type,
                                        crate::ir::IrType::I8
                                            | crate::ir::IrType::I16
                                            | crate::ir::IrType::I32
                                            | crate::ir::IrType::I64
                                            | crate::ir::IrType::U8
                                            | crate::ir::IrType::U16
                                            | crate::ir::IrType::U32
                                            | crate::ir::IrType::U64
                                            | crate::ir::IrType::Bool
                                    );

                                    // Check if MIR dest register type is also a primitive integer
                                    let mir_dest_is_primitive_int = function
                                        .register_types
                                        .get(dest_reg)
                                        .map(|ty| {
                                            matches!(
                                                ty,
                                                crate::ir::IrType::I8
                                                    | crate::ir::IrType::I16
                                                    | crate::ir::IrType::I32
                                                    | crate::ir::IrType::I64
                                                    | crate::ir::IrType::U8
                                                    | crate::ir::IrType::U16
                                                    | crate::ir::IrType::U32
                                                    | crate::ir::IrType::U64
                                                    | crate::ir::IrType::Bool
                                            )
                                        })
                                        .unwrap_or(false);

                                    let mir_expected_ty = function
                                        .register_types
                                        .get(dest_reg)
                                        .map(|ty| match ty {
                                            crate::ir::IrType::I8 => types::I8,
                                            crate::ir::IrType::I16 => types::I16,
                                            crate::ir::IrType::I32 => types::I32,
                                            crate::ir::IrType::I64 => types::I64,
                                            crate::ir::IrType::U8 => types::I8,
                                            crate::ir::IrType::U16 => types::I16,
                                            crate::ir::IrType::U32 => types::I32,
                                            crate::ir::IrType::U64 => types::I64,
                                            crate::ir::IrType::Bool => types::I8,
                                            _ => types::I64,
                                        })
                                        .unwrap_or(types::I64);

                                    // Only coerce if BOTH signature and MIR say it's a primitive int
                                    let final_val = if sig_return_is_primitive_int
                                        && mir_dest_is_primitive_int
                                        && actual_ret_ty != mir_expected_ty
                                        && actual_ret_ty.is_int()
                                        && mir_expected_ty.is_int()
                                    {
                                        debug!(
                                            "Call return type coercion: actual={:?}, mir_expected={:?}, func={}",
                                            actual_ret_ty, mir_expected_ty, called_func.name
                                        );
                                        if actual_ret_ty.bits() > mir_expected_ty.bits() {
                                            // Truncate i64 -> i32
                                            builder.ins().ireduce(mir_expected_ty, result_val)
                                        } else {
                                            // Extend i32 -> i64
                                            builder.ins().sextend(mir_expected_ty, result_val)
                                        }
                                    } else {
                                        result_val
                                    };

                                    value_map.insert(*dest_reg, final_val);
                                } else {
                                    return Err(format!(
                                        "Function call expected to return value but got none (func_id={:?}, dest={:?})",
                                        func_id, dest_reg
                                    ));
                                }
                            }
                        }
                    } // end else (call_mismatch)
                }
            }

            IrInstruction::CallIndirect {
                dest,
                func_ptr,
                args,
                signature,
                arg_ownership: _,
                is_tail_call: _,
            } => {
                // Indirect function call (virtual call or closure call)
                // In our unified representation, func_ptr is ALWAYS a pointer to a Closure struct
                // { fn_ptr: i64, env_ptr: i64 }

                // Prepare arguments
                let mut call_args = Vec::new();
                for arg in args {
                    let arg_val = *value_map
                        .get(arg)
                        .ok_or_else(|| format!("Argument {:?} not found in value_map", arg))?;
                    call_args.push(arg_val);
                }

                // Get the closure object pointer
                let closure_ptr = *value_map.get(func_ptr).ok_or_else(|| {
                    format!("Function pointer {:?} not found in value_map", func_ptr)
                })?;

                // Load function pointer from offset 0
                let func_code_ptr =
                    builder
                        .ins()
                        .load(types::I64, MemFlagsData::new(), closure_ptr, 0);

                // Load environment pointer from offset 8
                let env_ptr = builder
                    .ins()
                    .load(types::I64, MemFlagsData::new(), closure_ptr, 8);

                // Add environment pointer as first argument
                call_args.insert(0, env_ptr);

                // Determine function signature
                // We need to add the environment parameter to the signature
                let mut sig = module.make_signature();

                // Helper to add params to signature
                let add_params_to_sig = |sig: &mut Signature,
                                         param_types: &[IrType],
                                         ret_type: &IrType|
                 -> Result<(), String> {
                    // Check return type size to determine sret
                    let uses_sret = matches!(ret_type, IrType::Struct { .. });

                    if uses_sret {
                        sig.params
                            .push(AbiParam::special(types::I64, ArgumentPurpose::StructReturn));
                    }

                    // Add environment parameter
                    sig.params.push(AbiParam::new(types::I64));

                    // Add user parameters. A `Void` parameter encodes Haxe's
                    // `Void->T` — a ZERO-argument function — and is not a real
                    // argument slot (e.g. `() -> ...` closures, the bodies of a
                    // Mocha-style describe/it harness). Skip it, mirroring the
                    // Void/INVALID return skip below: otherwise
                    // mir_type_to_cranelift_static(Void) == INVALID and
                    // AbiParam::new(INVALID) panics Cranelift ("INVALID
                    // encountered") while building the indirect-call signature.
                    for param_ty in param_types {
                        if matches!(param_ty, IrType::Void) {
                            continue;
                        }
                        let cl_ty = Self::mir_type_to_cranelift_static(param_ty)?;
                        if cl_ty == types::INVALID {
                            continue;
                        }
                        sig.params.push(AbiParam::new(cl_ty));
                    }
                    Ok(())
                };

                match signature {
                    IrType::Function {
                        params,
                        return_type,
                        varargs: _,
                    } => {
                        add_params_to_sig(&mut sig, params, return_type)?;

                        // Add return type
                        let cl_ret_ty = Self::mir_type_to_cranelift_static(return_type)?;
                        if cl_ret_ty != types::INVALID {
                            // Check for sret
                            if !matches!(return_type.as_ref(), IrType::Struct { .. }) {
                                sig.returns.push(AbiParam::new(cl_ret_ty));
                            }
                        }
                    }
                    _ => {
                        return Err(format!(
                            "Invalid signature type for CallIndirect: {:?}",
                            signature
                        ));
                    }
                }

                // Erased closure signatures can widen primitive arguments.
                // Normalize the values to the declared ABI just as direct calls do.
                for (value, param) in call_args.iter_mut().zip(&sig.params) {
                    let actual = builder.func.dfg.value_type(*value);
                    let expected = param.value_type;
                    if actual != expected {
                        *value = if actual.is_int() && expected.is_int() {
                            if actual.bits() < expected.bits() {
                                if actual == types::I8 {
                                    builder.ins().uextend(expected, *value)
                                } else {
                                    builder.ins().sextend(expected, *value)
                                }
                            } else {
                                builder.ins().ireduce(expected, *value)
                            }
                        } else if actual.is_int() && expected.is_float() {
                            builder.ins().fcvt_from_sint(expected, *value)
                        } else if actual == types::F32 && expected == types::F64 {
                            builder.ins().fpromote(expected, *value)
                        } else if actual == types::F64 && expected == types::F32 {
                            builder.ins().fdemote(expected, *value)
                        } else {
                            *value
                        };
                    }
                }
                let sig_ref = builder.import_signature(sig);

                // Emit the indirect call instruction
                let call_inst = builder
                    .ins()
                    .call_indirect(sig_ref, func_code_ptr, &call_args);
                let results = builder.inst_results(call_inst);

                // Map return value. A result read from a callee that returns
                // nothing (a void closure behind a Dynamic-typed call) is zero.
                if let Some(dest_id) = dest {
                    if !results.is_empty() {
                        value_map.insert(*dest_id, results[0]);
                    } else {
                        let zero = Self::zero_for_register(builder, function, *dest_id);
                        value_map.insert(*dest_id, zero);
                    }
                }
            }

            IrInstruction::MakeClosure {
                dest,
                func_id,
                captured_values,
            } => {
                // Create a closure object as a struct { fn_ptr: *u8, env_ptr: *u8 }
                //
                // Strategy:
                // 1. Allocate environment struct for captured values (if any)
                // 2. Allocate closure object struct (16 bytes: fn_ptr + env_ptr)
                // 3. Store function pointer and environment pointer into closure object
                // 4. Return pointer to closure object

                // Get the Cranelift FuncId for the lambda
                let cl_func_id = function_map.get(func_id).ok_or_else(|| {
                    format!("Lambda function {:?} not found in function_map", func_id)
                })?;

                // Import function and get its address
                let func_ref = module.declare_func_in_func(*cl_func_id, builder.func);
                let func_addr = builder.ins().func_addr(types::I64, func_ref);

                // Allocate environment for captured values (if any)
                let env_ptr = if !captured_values.is_empty() {
                    // Calculate environment size: 8 bytes per captured value
                    let env_size = (captured_values.len() * 8) as i64;

                    // Heap-allocate environment using malloc
                    // This is necessary because the closure may outlive the current stack frame
                    // (e.g., when passed to Thread.spawn())
                    let malloc_func_id = *runtime_functions
                        .get("malloc")
                        .ok_or_else(|| "malloc not found in runtime_functions".to_string())?;
                    let malloc_func_ref = module.declare_func_in_func(malloc_func_id, builder.func);

                    let size_arg = builder.ins().iconst(types::I64, env_size);
                    let inst = builder.ins().call(malloc_func_ref, &[size_arg]);
                    let env_addr = builder.inst_results(inst)[0];

                    // Store each captured value into the environment
                    for (i, captured_id) in captured_values.iter().enumerate() {
                        let captured_val = *value_map.get(captured_id).ok_or_else(|| {
                            format!("Captured value {:?} not found in value_map", captured_id)
                        })?;

                        // Calculate offset for this field (i * 8 bytes)
                        let offset = (i * 8) as i32;

                        // All environment slots are i64 (8 bytes) for uniformity
                        // If the value is smaller, extend it to i64
                        let val_type = builder.func.dfg.value_type(captured_val);
                        let value_to_store = match val_type {
                            types::I32 => {
                                // Sign-extend i32 to i64
                                builder.ins().sextend(types::I64, captured_val)
                            }
                            types::I8 => {
                                // Sign-extend i8 to i64
                                builder.ins().sextend(types::I64, captured_val)
                            }
                            types::I64 => {
                                // Already i64, use as-is
                                captured_val
                            }
                            _ => {
                                // For other types (pointers, floats, etc.), assume they're already pointer-sized
                                captured_val
                            }
                        };

                        // Store the i64 value at env_ptr + offset
                        builder
                            .ins()
                            .store(MemFlagsData::new(), value_to_store, env_addr, offset);
                    }

                    info!(
                        "Info: Allocated environment for {} captured variables",
                        captured_values.len()
                    );
                    env_addr
                } else {
                    // No captures - null environment pointer
                    builder.ins().iconst(types::I64, 0)
                };

                // Heap-allocate closure object struct: { fn_ptr: i64, env_ptr: i64 }
                // This is necessary because closures may outlive the current stack frame
                let malloc_func_id = *runtime_functions
                    .get("malloc")
                    .ok_or_else(|| "malloc not found in runtime_functions".to_string())?;
                let malloc_func_ref = module.declare_func_in_func(malloc_func_id, builder.func);

                let closure_size = builder.ins().iconst(types::I64, 16); // 2 pointers
                let inst = builder.ins().call(malloc_func_ref, &[closure_size]);
                let closure_obj_ptr = builder.inst_results(inst)[0];

                // Store function pointer at offset 0
                builder
                    .ins()
                    .store(MemFlagsData::new(), func_addr, closure_obj_ptr, 0);

                // Store environment pointer at offset 8
                builder
                    .ins()
                    .store(MemFlagsData::new(), env_ptr, closure_obj_ptr, 8);

                // Track the environment pointer for ClosureEnv instruction
                closure_environments.insert(*dest, env_ptr);

                // Return pointer to closure object struct
                value_map.insert(*dest, closure_obj_ptr);
            }

            IrInstruction::ClosureFunc { dest, closure } => {
                // Extract function pointer from closure
                // For now, closure is just the function pointer
                let closure_val = *value_map
                    .get(closure)
                    .ok_or_else(|| format!("Closure {:?} not found in value_map", closure))?;
                value_map.insert(*dest, closure_val);
            }

            IrInstruction::ClosureEnv { dest, closure: _ } => {
                // Extract environment pointer from the CURRENT function's environment parameter
                // The 'closure' argument to this instruction is usually the closure object itself,
                // but in our unified model, the environment is passed as a hidden parameter.
                // The MIR might still pass the closure object, but we just need the env param.

                if let Some(env_val) = current_env_param {
                    value_map.insert(*dest, env_val);
                } else {
                    // Should not happen if we set up current_env_param correctly
                    // But for safety, return null
                    let null_ptr = builder.ins().iconst(types::I64, 0);
                    value_map.insert(*dest, null_ptr);
                }
            }

            IrInstruction::Cast {
                dest,
                src,
                from_ty,
                to_ty,
            } => {
                // Type casting (e.g., int to float, float to int)
                let src_val = *value_map
                    .get(src)
                    .ok_or_else(|| {
                        let keys: Vec<_> = value_map.keys().collect();
                        format!("Cast source {:?} not found in value_map (function: {}, from_ty: {:?}, to_ty: {:?}, value_map keys: {:?})", src, function.name, from_ty, to_ty, keys)
                    })?;

                // Use the ACTUAL Cranelift value type, not the declared MIR from_ty
                // This handles cases where MIR type is wrong (e.g., Ptr(Void) for generic returns)
                let actual_src_ty = builder.func.dfg.value_type(src_val);
                let to_cl_ty = Self::mir_type_to_cranelift_static(to_ty)?;

                let result = match (actual_src_ty, to_cl_ty) {
                    // Same type - just copy (no conversion needed)
                    (from, to) if from == to => src_val,

                    // Int to Float conversions
                    (types::I32, types::F64) => builder.ins().fcvt_from_sint(types::F64, src_val),
                    (types::I64, types::F64) => builder.ins().fcvt_from_sint(types::F64, src_val),
                    (types::I32, types::F32) => builder.ins().fcvt_from_sint(types::F32, src_val),
                    (types::I64, types::F32) => builder.ins().fcvt_from_sint(types::F32, src_val),

                    // Float to Int conversions
                    (types::F64, types::I32) => builder.ins().fcvt_to_sint(types::I32, src_val),
                    (types::F64, types::I64) => builder.ins().fcvt_to_sint(types::I64, src_val),
                    (types::F32, types::I32) => builder.ins().fcvt_to_sint(types::I32, src_val),
                    (types::F32, types::I64) => builder.ins().fcvt_to_sint(types::I64, src_val),

                    // Float to Float conversions
                    (types::F32, types::F64) => builder.ins().fpromote(types::F64, src_val),
                    (types::F64, types::F32) => builder.ins().fdemote(types::F32, src_val),

                    // Narrow integer lanes (notably SIMD16i8.get) can feed
                    // normal numeric promotion before MIR has widened their
                    // physical Cranelift type. Sign-extend first so the cast
                    // matches Haxe Int semantics for i8 lanes.
                    (types::I8, types::F32) => {
                        let wide = builder.ins().sextend(types::I32, src_val);
                        builder.ins().fcvt_from_sint(types::F32, wide)
                    }
                    (types::I8, types::F64) => {
                        let wide = builder.ins().sextend(types::I32, src_val);
                        builder.ins().fcvt_from_sint(types::F64, wide)
                    }

                    // Integer widening preserves the source's signedness.
                    (types::I32, types::I64) if matches!(from_ty, IrType::U32) => {
                        builder.ins().uextend(types::I64, src_val)
                    }
                    (types::I32, types::I64) => builder.ins().sextend(types::I64, src_val),
                    (types::I64, types::I32) => builder.ins().ireduce(types::I32, src_val),

                    // Bool (I8) to integer conversions (zero-extend for raw value storage)
                    (types::I8, types::I32) => builder.ins().uextend(types::I32, src_val),
                    (types::I8, types::I64) => builder.ins().uextend(types::I64, src_val),
                    (types::I32, types::I8) => builder.ins().ireduce(types::I8, src_val),
                    (types::I64, types::I8) => builder.ins().ireduce(types::I8, src_val),

                    _ => {
                        return Err(format!(
                            "Unsupported cast from {:?} ({:?}) to {:?}",
                            actual_src_ty, from_ty, to_ty
                        ));
                    }
                };

                value_map.insert(*dest, result);
            }

            IrInstruction::BitCast { dest, src, ty } => {
                // BitCast - reinterpret bits without conversion
                // Used for Float <-> U64 raw value storage (preserves bit pattern)
                let src_val = *value_map
                    .get(src)
                    .ok_or_else(|| format!("BitCast source {:?} not found in value_map", src))?;

                let src_ty = builder.func.dfg.value_type(src_val);
                let dest_ty = Self::mir_type_to_cranelift_static(ty)?;

                let result = match (src_ty, dest_ty) {
                    // Float to Int (reinterpret bits)
                    (types::F64, types::I64) => {
                        builder
                            .ins()
                            .bitcast(types::I64, MemFlagsData::new(), src_val)
                    }
                    (types::F32, types::I32) => {
                        builder
                            .ins()
                            .bitcast(types::I32, MemFlagsData::new(), src_val)
                    }

                    // Int to Float (reinterpret bits)
                    (types::I64, types::F64) => {
                        builder
                            .ins()
                            .bitcast(types::F64, MemFlagsData::new(), src_val)
                    }
                    (types::I32, types::F32) => {
                        builder
                            .ins()
                            .bitcast(types::F32, MemFlagsData::new(), src_val)
                    }
                    // An 8-byte slot holds a Single as its Float bits.
                    (types::I64, types::F32) => {
                        let wide = builder
                            .ins()
                            .bitcast(types::F64, MemFlagsData::new(), src_val);
                        builder.ins().fdemote(types::F32, wide)
                    }
                    (types::F32, types::I64) => {
                        let wide = builder.ins().fpromote(types::F64, src_val);
                        builder.ins().bitcast(types::I64, MemFlagsData::new(), wide)
                    }

                    // Int width conversions (sign-extend or truncate)
                    (types::I32, types::I64) => builder.ins().sextend(types::I64, src_val),
                    (types::I64, types::I32) => builder.ins().ireduce(types::I32, src_val),

                    // Remaining integer widths. A generic call erases its
                    // argument to I64, so Bool arrives here as I8 -> I64 and
                    // used to install a trap stub. Zero-extend: `true` is
                    // 0xFF and sign-extending it would read back as -1.
                    (from, to) if from.is_int() && to.is_int() && to.bits() > from.bits() => {
                        builder.ins().uextend(to, src_val)
                    }
                    (from, to) if from.is_int() && to.is_int() && to.bits() < from.bits() => {
                        builder.ins().ireduce(to, src_val)
                    }

                    // Same type - just copy
                    (from, to) if from == to => src_val,

                    _ => {
                        return Err(format!(
                            "Unsupported bitcast from {:?} to {:?}",
                            src_ty, dest_ty
                        ));
                    }
                };

                value_map.insert(*dest, result);
            }

            IrInstruction::GetElementPtr {
                dest,
                ptr,
                indices,
                ty,
                ..
            } => {
                // Get Element Pointer - compute address of field within struct
                // This is similar to LLVM's GEP instruction

                // debug!("Cranelift: GetElementPtr [{}] ptr={:?}, indices={:?}, ty={:?}", function.name, ptr, indices, ty);

                let ptr_val = *value_map
                    .get(ptr)
                    .ok_or_else(|| format!("GEP ptr {:?} not found in value_map", ptr))?;

                // For now, we assume a single index (field index in struct)
                // More complex GEP operations (nested structs, arrays) need additional work
                if indices.len() != 1 {
                    return Err(format!(
                        "GEP with {} indices not yet supported (only single index supported)",
                        indices.len()
                    ));
                }

                let index_id = indices[0];
                let index_val = *value_map
                    .get(&index_id)
                    .ok_or_else(|| format!("GEP index {:?} not found in value_map", index_id))?;
                // Determine element size from the GEP type:
                // - Byte-pointer type (*i8): elem_size=1, index is already a byte offset
                // - Everything else, *u8 (a boxed `Null<T>` slot) included: elem_size=8,
                //   all Rayzor object field slots are uniformly 8 bytes
                //   (class_alloc_sizes = field_index * 8)
                let elem_size: usize = match ty {
                    IrType::Ptr(inner) => match inner.as_ref() {
                        IrType::I8 => 1,
                        _ => 8,
                    },
                    _ => 8,
                };
                let size_val = builder.ins().iconst(types::I64, elem_size as i64);

                // Convert index to i64 if needed (only if not already i64)
                let index_ty = builder.func.dfg.value_type(index_val);
                let index_i64 = if index_ty == types::I64 {
                    index_val
                } else if index_ty.bits() < 64 {
                    builder.ins().sextend(types::I64, index_val)
                } else {
                    // Shouldn't happen, but handle gracefully
                    return Err(format!("GEP index has unsupported type {:?}", index_ty));
                };

                // Compute offset: index * elem_size
                let offset = builder.ins().imul(index_i64, size_val);

                // Add offset to base pointer
                let result_ptr = builder.ins().iadd(ptr_val, offset);

                // debug!("Cranelift: GEP result - dest={:?}", dest);
                value_map.insert(*dest, result_ptr);
            }

            IrInstruction::ExtractValue {
                dest,
                aggregate,
                indices,
            } => {
                // For struct field extraction, we need to calculate the offset and load
                // Get the aggregate value (should be a pointer to struct on stack)
                let aggregate_val = *value_map
                    .get(aggregate)
                    .ok_or_else(|| format!("Aggregate value {:?} not found", aggregate))?;

                // For now, handle simple single-index case (most common for structs)
                if indices.len() != 1 {
                    return Err(format!(
                        "ExtractValue with multiple indices not yet supported: {:?}",
                        indices
                    ));
                }

                let field_index = indices[0] as usize;

                // Get the struct type from the aggregate - check both parameters and locals
                // If not found, try to find the Load instruction that produced this value
                let aggregate_ty = function
                    .signature
                    .parameters
                    .iter()
                    .find(|p| p.reg == *aggregate)
                    .map(|p| &p.ty)
                    .or_else(|| function.locals.get(aggregate).map(|local| &local.ty))
                    .or_else(|| {
                        // Search for the Load instruction that produced this aggregate
                        for block in function.cfg.blocks.values() {
                            for inst in &block.instructions {
                                if let IrInstruction::Load { dest, ty, .. } = inst {
                                    if dest == aggregate {
                                        return Some(ty);
                                    }
                                }
                            }
                        }
                        None
                    })
                    .ok_or_else(|| format!("Type not found for aggregate {:?}", aggregate))?;

                // Calculate field offset based on struct layout
                let (field_offset, field_ty) = match aggregate_ty {
                    IrType::Struct { fields, .. } => {
                        if field_index >= fields.len() {
                            return Err(format!(
                                "Field index {} out of bounds for struct with {} fields",
                                field_index,
                                fields.len()
                            ));
                        }

                        // Calculate offset: sum of sizes of all previous fields
                        let offset: usize = fields
                            .iter()
                            .take(field_index)
                            .map(|f| CraneliftBackend::type_size(&f.ty))
                            .sum();

                        let field = &fields[field_index];
                        (offset, &field.ty)
                    }
                    _ => {
                        return Err(format!(
                            "ExtractValue on non-struct type: {:?}",
                            aggregate_ty
                        ));
                    }
                };

                // Add offset to base pointer
                let offset_val = builder.ins().iconst(types::I64, field_offset as i64);
                let field_ptr = builder.ins().iadd(aggregate_val, offset_val);

                // Load the field value
                let field_cl_ty = CraneliftBackend::mir_type_to_cranelift_static(field_ty)?;
                let field_value =
                    builder
                        .ins()
                        .load(field_cl_ty, MemFlagsData::new(), field_ptr, 0);

                value_map.insert(*dest, field_value);
            }

            IrInstruction::FunctionRef { dest, func_id } => {
                // Get function reference as a pointer
                let cl_func_id = *function_map
                    .get(func_id)
                    .ok_or_else(|| format!("Function {:?} not found in function_map", func_id))?;

                // Import the function reference into the current function
                let func_ref = module.declare_func_in_func(cl_func_id, builder.func);

                // Convert function reference to an address (i64 pointer)
                let func_code_ptr = builder.ins().func_addr(types::I64, func_ref);

                // Create a Closure object { fn_ptr, env_ptr }
                // Even for static functions, we represent them as closures with null environment
                // This unifies the representation for CallIndirect

                // Allocate closure object (16 bytes)
                // We use malloc for consistency, though we could potentially optimize this
                let malloc_func_id = *runtime_functions
                    .get("malloc")
                    .ok_or_else(|| "malloc not found in runtime_functions".to_string())?;
                let malloc_func_ref = module.declare_func_in_func(malloc_func_id, builder.func);

                let closure_size = builder.ins().iconst(types::I64, 16); // 2 pointers
                let inst = builder.ins().call(malloc_func_ref, &[closure_size]);
                let closure_obj_ptr = builder.inst_results(inst)[0];

                // Store function pointer at offset 0
                builder
                    .ins()
                    .store(MemFlagsData::new(), func_code_ptr, closure_obj_ptr, 0);

                // Store null environment at offset 8
                let null_ptr = builder.ins().iconst(types::I64, 0);
                builder
                    .ins()
                    .store(MemFlagsData::new(), null_ptr, closure_obj_ptr, 8);

                value_map.insert(*dest, closure_obj_ptr);
            }

            IrInstruction::Undef { dest, ty } => {
                // Undefined value - use zero/null for simplicity
                let cl_ty = CraneliftBackend::mir_type_to_cranelift_static(ty)?;
                let undef_val = if *ty == IrType::NullInt {
                    builder.ins().iconst(types::I64, crate::ir::NULL_INT)
                } else if cl_ty == types::INVALID {
                    // Void type - no value needed, but instruction expects one
                    // Use a dummy i64(0)
                    builder.ins().iconst(types::I64, 0)
                } else if cl_ty.is_int() {
                    builder.ins().iconst(cl_ty, 0)
                } else if cl_ty.is_float() {
                    if cl_ty == types::F32 {
                        builder.ins().f32const(0.0)
                    } else {
                        builder.ins().f64const(0.0)
                    }
                } else {
                    // Pointer or other type - use null (0)
                    builder.ins().iconst(types::I64, 0)
                };

                value_map.insert(*dest, undef_val);
            }

            IrInstruction::CreateStruct { dest, ty, fields } => {
                // Allocate stack space for the struct
                let struct_size = match ty {
                    IrType::Struct {
                        fields: field_tys, ..
                    } => field_tys
                        .iter()
                        .map(|f| CraneliftBackend::type_size(&f.ty))
                        .sum::<usize>(),
                    _ => return Err(format!("CreateStruct with non-struct type: {:?}", ty)),
                };

                // Create stack slot for struct
                let struct_slot = builder.create_sized_stack_slot(StackSlotData::new(
                    StackSlotKind::ExplicitSlot,
                    struct_size as u32,
                    8, // 8-byte alignment
                ));

                let slot_addr = builder.ins().stack_addr(types::I64, struct_slot, 0);

                // Store each field at its offset
                if let IrType::Struct {
                    fields: field_tys, ..
                } = ty
                {
                    let mut offset = 0;
                    for (i, field_val_id) in fields.iter().enumerate() {
                        let field_val = *value_map
                            .get(field_val_id)
                            .ok_or_else(|| format!("Struct field {:?} not found", field_val_id))?;

                        builder.ins().store(
                            MemFlagsData::new(),
                            field_val,
                            slot_addr,
                            offset as i32,
                        );

                        // Move offset forward by field size
                        offset += CraneliftBackend::type_size(&field_tys[i].ty);
                    }
                }

                // Return the stack address as the struct value
                value_map.insert(*dest, slot_addr);
            }

            IrInstruction::CreateUnion {
                dest,
                discriminant,
                value,
                ty: _,
            } => {
                // For now, represent union as a struct { tag: i32, value_ptr: i64 }
                // This is a simplified representation - proper implementation would use
                // tagged union with max variant size

                // Create tag value
                let tag_val = builder.ins().iconst(types::I32, *discriminant as i64);

                // Get the value (for now, just use the value as-is or convert to pointer)
                let value_val = *value_map
                    .get(value)
                    .ok_or_else(|| format!("Union value {:?} not found", value))?;

                // For simplicity, store tag and value separately in a struct-like layout
                // Allocate space for the union on stack
                let union_slot = builder.create_sized_stack_slot(StackSlotData::new(
                    StackSlotKind::ExplicitSlot,
                    16, // tag (4 bytes) + value (8 bytes) + padding
                    8,  // 8-byte alignment
                ));

                let slot_addr = builder.ins().stack_addr(types::I64, union_slot, 0);

                // Store tag at offset 0
                builder
                    .ins()
                    .store(MemFlagsData::new(), tag_val, slot_addr, 0);

                // Store value at offset 8 (after padding)
                let value_offset = 8i32;
                builder
                    .ins()
                    .store(MemFlagsData::new(), value_val, slot_addr, value_offset);

                // Return the stack address as the union value
                value_map.insert(*dest, slot_addr);
            }

            IrInstruction::PtrAdd {
                dest,
                ptr,
                offset,
                ty,
            } => {
                // Pointer arithmetic: ptr + offset
                // Get pointer value
                let ptr_val = *value_map
                    .get(ptr)
                    .ok_or_else(|| format!("PtrAdd ptr {:?} not found", ptr))?;

                // Get offset value
                let offset_val = *value_map
                    .get(offset)
                    .ok_or_else(|| format!("PtrAdd offset {:?} not found", offset))?;

                // Get the size of the pointee type
                let pointee_ty = match ty {
                    IrType::Ptr(inner) => inner.as_ref(),
                    _ => return Err(format!("PtrAdd on non-pointer type: {:?}", ty)),
                };
                let elem_size = CraneliftBackend::type_size(pointee_ty);

                // Calculate byte offset: offset * elem_size
                // Assume offset is already i64 (or convert if needed in the future)
                let size_val = builder.ins().iconst(types::I64, elem_size as i64);
                let byte_offset = builder.ins().imul(offset_val, size_val);

                // Add to pointer
                let result_ptr = builder.ins().iadd(ptr_val, byte_offset);
                value_map.insert(*dest, result_ptr);
            }

            IrInstruction::ArrayHeader {
                dest,
                array,
                field,
                guarded,
            } => {
                let array_val = *value_map
                    .get(array)
                    .ok_or_else(|| format!("ArrayHeader array {:?} not found", array))?;
                if !*guarded {
                    let value = builder.ins().load(
                        types::I64,
                        MemFlagsData::trusted(),
                        array_val,
                        field.byte_offset() as i32,
                    );
                    value_map.insert(*dest, value);
                    return Ok(());
                }
                // A guarded read of a null array reads a zeroed header.
                let key = "\0rayzor_empty_array_header".to_string();
                let data_id = if let Some(&id) = string_data.get(&key) {
                    id
                } else {
                    let id = module
                        .declare_data("rayzor_empty_array_header", Linkage::Local, false, false)
                        .map_err(|e| format!("Failed to declare the empty array header: {}", e))?;
                    let mut desc = DataDescription::new();
                    desc.define_zeroinit(40);
                    desc.set_align(8);
                    module
                        .define_data(id, &desc)
                        .map_err(|e| format!("Failed to define the empty array header: {}", e))?;
                    string_data.insert(key, id);
                    id
                };
                let gv = module.declare_data_in_func(data_id, builder.func);
                let empty = builder.ins().symbol_value(types::I64, gv);
                let base = builder.ins().select(array_val, array_val, empty);
                let value = builder.ins().load(
                    types::I64,
                    MemFlagsData::trusted(),
                    base,
                    field.byte_offset() as i32,
                );
                value_map.insert(*dest, value);
            }

            IrInstruction::Free { ptr } => {
                // Free heap-allocated memory (Rust-style drop semantics)
                // Skip if ptr is not in value_map — this happens when the Free was emitted
                // in a branch but the ptr was defined in a different (sibling) branch.
                // At runtime, that branch's value never existed, so there's nothing to free.
                if let Some(&ptr_val) = value_map.get(ptr) {
                    // Get the libc free function
                    let free_func_id = *runtime_functions
                        .get("free")
                        .ok_or_else(|| "libc free not found in runtime_functions".to_string())?;
                    let free_func_ref = module.declare_func_in_func(free_func_id, builder.func);

                    // Call free(ptr) - returns void
                    builder.ins().call(free_func_ref, &[ptr_val]);

                    debug!("Free: Emitted call to free for {:?}", ptr);
                }
            }

            // === SIMD Vector Operations ===
            IrInstruction::VectorLoad { dest, ptr, vec_ty } => {
                let ptr_val = *value_map
                    .get(ptr)
                    .ok_or_else(|| format!("VectorLoad ptr {:?} not found", ptr))?;
                let cl_vec_ty = Self::mir_type_to_cranelift_static(vec_ty)?;
                // Load vector from memory (aligned load)
                let loaded = builder
                    .ins()
                    .load(cl_vec_ty, MemFlagsData::new(), ptr_val, 0);
                value_map.insert(*dest, loaded);
            }

            // === Atomic operations (sequentially consistent) ===
            IrInstruction::AtomicLoad { dest, ptr, ty } => {
                let p = *value_map
                    .get(ptr)
                    .ok_or_else(|| format!("AtomicLoad ptr {:?} not found", ptr))?;
                let cl_ty = Self::mir_type_to_cranelift_static(ty)?;
                let old = builder.ins().atomic_load(cl_ty, MemFlagsData::new(), p);
                value_map.insert(*dest, old);
            }
            IrInstruction::AtomicStore { ptr, value, .. } => {
                let p = *value_map
                    .get(ptr)
                    .ok_or_else(|| format!("AtomicStore ptr {:?} not found", ptr))?;
                let x = *value_map
                    .get(value)
                    .ok_or_else(|| format!("AtomicStore value {:?} not found", value))?;
                // (flags, VALUE, PTR)
                builder.ins().atomic_store(MemFlagsData::new(), x, p);
            }
            IrInstruction::AtomicRmw {
                dest,
                op,
                ptr,
                value,
                ty,
            } => {
                let p = *value_map
                    .get(ptr)
                    .ok_or_else(|| format!("AtomicRmw ptr {:?} not found", ptr))?;
                let x = *value_map
                    .get(value)
                    .ok_or_else(|| format!("AtomicRmw value {:?} not found", value))?;
                let cl_ty = Self::mir_type_to_cranelift_static(ty)?;
                use cranelift_codegen::ir::AtomicRmwOp as ClRmw;
                let cl_op = match op {
                    AtomicRmwOp::Add => ClRmw::Add,
                    AtomicRmwOp::Sub => ClRmw::Sub,
                    AtomicRmwOp::And => ClRmw::And,
                    AtomicRmwOp::Or => ClRmw::Or,
                    AtomicRmwOp::Xor => ClRmw::Xor,
                    AtomicRmwOp::Xchg => ClRmw::Xchg,
                };
                let old = builder
                    .ins()
                    .atomic_rmw(cl_ty, MemFlagsData::new(), cl_op, p, x);
                value_map.insert(*dest, old);
            }
            IrInstruction::AtomicCas {
                dest,
                ptr,
                expected,
                replacement,
                ..
            } => {
                let p = *value_map
                    .get(ptr)
                    .ok_or_else(|| format!("AtomicCas ptr {:?} not found", ptr))?;
                let e = *value_map
                    .get(expected)
                    .ok_or_else(|| format!("AtomicCas expected {:?} not found", expected))?;
                let x = *value_map
                    .get(replacement)
                    .ok_or_else(|| format!("AtomicCas replacement {:?} not found", replacement))?;
                // (flags, PTR, EXPECTED, NEW) -> old
                let old = builder.ins().atomic_cas(MemFlagsData::new(), p, e, x);
                value_map.insert(*dest, old);
            }

            IrInstruction::VectorStore {
                ptr,
                value,
                vec_ty: _,
            } => {
                let ptr_val = *value_map
                    .get(ptr)
                    .ok_or_else(|| format!("VectorStore ptr {:?} not found", ptr))?;
                let vec_val = *value_map
                    .get(value)
                    .ok_or_else(|| format!("VectorStore value {:?} not found", value))?;
                // Store vector to memory (aligned store)
                builder
                    .ins()
                    .store(MemFlagsData::new(), vec_val, ptr_val, 0);
            }

            IrInstruction::VectorBinOp {
                dest,
                op,
                left,
                right,
                vec_ty,
            } => {
                let lhs = *value_map
                    .get(left)
                    .ok_or_else(|| format!("VectorBinOp left {:?} not found", left))?;
                let rhs = *value_map
                    .get(right)
                    .ok_or_else(|| format!("VectorBinOp right {:?} not found", right))?;

                // Get element type to determine if we use integer or float SIMD ops
                let is_float = match vec_ty {
                    IrType::Vector { element, .. } => {
                        matches!(**element, IrType::F32 | IrType::F64)
                    }
                    _ => false,
                };

                let result = match op {
                    crate::ir::BinaryOp::Add | crate::ir::BinaryOp::FAdd => {
                        if is_float {
                            // Vector FMA fusion: fadd(fmul(a, b), c) → fma(a, b, c).
                            // Mirrors the scalar peephole in instruction_lowering.rs.
                            // Cranelift's fma intrinsic lowers to vfmaq on NEON +
                            // vfmaddXXXps on x86 AVX2/AVX-512 — single rounding,
                            // half the issue count of a separate fmul + fadd.
                            // Same-block restriction comes from try_extract_fmul.
                            if let Some((a, b)) = Self::try_extract_vector_fmul(builder, lhs) {
                                builder.ins().fma(a, b, rhs)
                            } else if let Some((a, b)) = Self::try_extract_vector_fmul(builder, rhs)
                            {
                                builder.ins().fma(a, b, lhs)
                            } else {
                                builder.ins().fadd(lhs, rhs)
                            }
                        } else {
                            builder.ins().iadd(lhs, rhs)
                        }
                    }
                    crate::ir::BinaryOp::Sub | crate::ir::BinaryOp::FSub => {
                        if is_float {
                            // Vector FMS fusion: fsub(fmul(a,b), c) → fma(a,b,-c)
                            // and c - fmul(a,b) → fma(-a,b,c).
                            if let Some((a, b)) = Self::try_extract_vector_fmul(builder, lhs) {
                                let neg_rhs = builder.ins().fneg(rhs);
                                builder.ins().fma(a, b, neg_rhs)
                            } else if let Some((a, b)) = Self::try_extract_vector_fmul(builder, rhs)
                            {
                                let neg_a = builder.ins().fneg(a);
                                builder.ins().fma(neg_a, b, lhs)
                            } else {
                                builder.ins().fsub(lhs, rhs)
                            }
                        } else {
                            builder.ins().isub(lhs, rhs)
                        }
                    }
                    crate::ir::BinaryOp::Mul | crate::ir::BinaryOp::FMul => {
                        if is_float {
                            builder.ins().fmul(lhs, rhs)
                        } else {
                            builder.ins().imul(lhs, rhs)
                        }
                    }
                    crate::ir::BinaryOp::Div | crate::ir::BinaryOp::FDiv => {
                        if is_float {
                            builder.ins().fdiv(lhs, rhs)
                        } else {
                            // Integer division - use signed division
                            builder.ins().sdiv(lhs, rhs)
                        }
                    }
                    crate::ir::BinaryOp::And => builder.ins().band(lhs, rhs),
                    crate::ir::BinaryOp::Or => builder.ins().bor(lhs, rhs),
                    crate::ir::BinaryOp::Xor => builder.ins().bxor(lhs, rhs),
                    // Vector shift-by-scalar: `rhs` is an i32 shift amount (not a
                    // vector), matching the wasm I8x16Shl/Shr semantics. cranelift
                    // ishl/ushr/sshr take (vector, scalar). `Shr` is the
                    // sign-aware right shift — arithmetic for signed element
                    // types, logical for unsigned; `Ushr` is always logical.
                    // (Nibble unpack uses AND for the low nibble + Ushr for the
                    // high nibble, so zero-fill is what the Q4 path needs.)
                    crate::ir::BinaryOp::Shl => builder.ins().ishl(lhs, rhs),
                    crate::ir::BinaryOp::Shr => {
                        let elem_signed = match vec_ty {
                            IrType::Vector { element, .. } => matches!(
                                **element,
                                IrType::I8 | IrType::I16 | IrType::I32 | IrType::I64
                            ),
                            _ => true,
                        };
                        if elem_signed {
                            builder.ins().sshr(lhs, rhs)
                        } else {
                            builder.ins().ushr(lhs, rhs)
                        }
                    }
                    crate::ir::BinaryOp::Ushr => builder.ins().ushr(lhs, rhs),
                    _ => return Err(format!("Unsupported vector binary op: {:?}", op)),
                };
                value_map.insert(*dest, result);
            }

            IrInstruction::VectorSplat {
                dest,
                scalar,
                vec_ty,
            } => {
                let scalar_val = *value_map
                    .get(scalar)
                    .ok_or_else(|| format!("VectorSplat scalar {:?} not found", scalar))?;
                let cl_vec_ty = Self::mir_type_to_cranelift_static(vec_ty)?;
                // Splat scalar to all lanes
                let result = builder.ins().splat(cl_vec_ty, scalar_val);
                value_map.insert(*dest, result);
            }

            IrInstruction::VectorExtract {
                dest,
                vector,
                index,
                ..
            } => {
                let vec_val = *value_map
                    .get(vector)
                    .ok_or_else(|| format!("VectorExtract vector {:?} not found", vector))?;
                // Extract lane from vector
                let result = builder.ins().extractlane(vec_val, *index);
                value_map.insert(*dest, result);
            }

            IrInstruction::VectorInsert {
                dest,
                vector,
                scalar,
                index,
                ..
            } => {
                let vec_val = *value_map
                    .get(vector)
                    .ok_or_else(|| format!("VectorInsert vector {:?} not found", vector))?;
                let scalar_val = *value_map
                    .get(scalar)
                    .ok_or_else(|| format!("VectorInsert scalar {:?} not found", scalar))?;
                // Insert scalar into lane
                let result = builder.ins().insertlane(vec_val, scalar_val, *index);
                value_map.insert(*dest, result);
            }

            IrInstruction::VectorReduce {
                dest, op, vector, ..
            } => {
                let vec_val = *value_map
                    .get(vector)
                    .ok_or_else(|| format!("VectorReduce vector {:?} not found", vector))?;

                // Get vector type info to determine lane count
                let vec_type = builder.func.dfg.value_type(vec_val);
                let lane_count = vec_type.lane_count() as u8;
                let is_float = vec_type.lane_type().is_float();

                // Integer horizontal add: emit a pairwise-add reduction
                // (`iadd_pairwise` log2(lanes) times, then a lane-0 extract)
                // instead of the serial extract+iadd chain below. It is
                // structured (the egraph leaves `iadd_pairwise` untouched) so it
                // lowers to `addp`s — or a single `addv` on AArch64 with the
                // upstream peephole (bytecodealliance/wasmtime#13717).
                if matches!(op, crate::ir::BinaryOp::Add) && !is_float && lane_count > 1 {
                    let mut v = vec_val;
                    let mut n = lane_count;
                    while n > 1 {
                        v = builder.ins().iadd_pairwise(v, v);
                        n /= 2;
                    }
                    let result = builder.ins().extractlane(v, 0);
                    value_map.insert(*dest, result);
                    return Ok(());
                }

                // Implement horizontal reduction by extracting lanes and combining
                // Start with lane 0
                let mut result = builder.ins().extractlane(vec_val, 0);

                // Combine with remaining lanes
                for lane in 1..lane_count {
                    let lane_val = builder.ins().extractlane(vec_val, lane);
                    result = match op {
                        crate::ir::BinaryOp::Add | crate::ir::BinaryOp::FAdd => {
                            if is_float {
                                builder.ins().fadd(result, lane_val)
                            } else {
                                builder.ins().iadd(result, lane_val)
                            }
                        }
                        crate::ir::BinaryOp::Mul | crate::ir::BinaryOp::FMul => {
                            if is_float {
                                builder.ins().fmul(result, lane_val)
                            } else {
                                builder.ins().imul(result, lane_val)
                            }
                        }
                        crate::ir::BinaryOp::And => builder.ins().band(result, lane_val),
                        crate::ir::BinaryOp::Or => builder.ins().bor(result, lane_val),
                        crate::ir::BinaryOp::Xor => builder.ins().bxor(result, lane_val),
                        _ => return Err(format!("Unsupported vector reduce op: {:?}", op)),
                    };
                }
                value_map.insert(*dest, result);
            }

            // Fused widening dot-accumulate: dest = acc + dot(a_i8x16, b_i8x16),
            // result[j] = acc[j] + Σ_{i=0..3} a[4j+i]·b[4j+i] (SDOT lane grouping).
            // Built as the exact CLIF tree that the AArch64 backend's FEAT_DotProd
            // ISLE rule folds to a single SDOT (vdotq_s32):
            //   iadd(iadd_pairwise(swiden_low(dot), swiden_high(dot)), acc)
            //   where dot = iadd_pairwise(imul(swiden_low a, swiden_low b),
            //                             imul(swiden_high a, swiden_high b)).
            // Without FEAT_DotProd it lowers to the equivalent smull/addp chain —
            // same value, just slower. This is the identical tree wasm's
            // relaxed_dot lowers through, so native and wasm agree bit-for-bit.
            IrInstruction::VectorDot {
                dest,
                acc,
                a,
                b,
                rhs_unsigned,
                ..
            } => {
                let acc_v = *value_map
                    .get(acc)
                    .ok_or_else(|| format!("VectorDot acc {:?} not found", acc))?;
                let a_v = *value_map
                    .get(a)
                    .ok_or_else(|| format!("VectorDot a {:?} not found", a))?;
                let b_v = *value_map
                    .get(b)
                    .ok_or_else(|| format!("VectorDot b {:?} not found", b))?;
                // Build the EXACT tree the AArch64 FEAT_DotProd ISLE rule
                // (lower.isle rule 8, from #13640) matches, so it folds to a
                // single `sdot`:
                //   iadd(iadd_pairwise(iadd_pairwise(swiden_low(lo),  swiden_high(lo)),
                //                      iadd_pairwise(swiden_low(hi),  swiden_high(hi))),
                //        acc)
                //   lo = imul(swiden_low(a),  swiden_low(b))
                //   hi = imul(swiden_high(a), swiden_high(b))
                // Each i16 product is widened to i32 SEPARATELY before the
                // pairwise reduction — the previous tree reduced lo+hi in i16
                // first, which is the same value but a shape the SDOT rule
                // doesn't recognize, so it fell back to smull/addp. Without
                // FEAT_DotProd this same tree lowers to the equivalent (correct)
                // widening chain.
                let a_lo = builder.ins().swiden_low(a_v);
                let a_hi = builder.ins().swiden_high(a_v);
                let b_lo = if *rhs_unsigned {
                    builder.ins().uwiden_low(b_v)
                } else {
                    builder.ins().swiden_low(b_v)
                };
                let b_hi = if *rhs_unsigned {
                    builder.ins().uwiden_high(b_v)
                } else {
                    builder.ins().swiden_high(b_v)
                };
                let lo = builder.ins().imul(a_lo, b_lo);
                let hi = builder.ins().imul(a_hi, b_hi);
                let lo_w_lo = builder.ins().swiden_low(lo);
                let lo_w_hi = builder.ins().swiden_high(lo);
                let hi_w_lo = builder.ins().swiden_low(hi);
                let hi_w_hi = builder.ins().swiden_high(hi);
                let inner_lo = builder.ins().iadd_pairwise(lo_w_lo, lo_w_hi);
                let inner_hi = builder.ins().iadd_pairwise(hi_w_lo, hi_w_hi);
                let pair = builder.ins().iadd_pairwise(inner_lo, inner_hi);
                let result = builder.ins().iadd(pair, acc_v);
                value_map.insert(*dest, result);
            }

            IrInstruction::VectorUnaryOp {
                dest,
                op,
                operand,
                vec_ty: _,
            } => {
                let operand_val = *value_map
                    .get(operand)
                    .ok_or_else(|| format!("VectorUnaryOp operand {:?} not found", operand))?;

                let result = match op {
                    crate::ir::VectorUnaryOpKind::Sqrt => builder.ins().sqrt(operand_val),
                    crate::ir::VectorUnaryOpKind::Abs => builder.ins().fabs(operand_val),
                    crate::ir::VectorUnaryOpKind::Neg => builder.ins().fneg(operand_val),
                    crate::ir::VectorUnaryOpKind::Ceil => builder.ins().ceil(operand_val),
                    crate::ir::VectorUnaryOpKind::Floor => builder.ins().floor(operand_val),
                    crate::ir::VectorUnaryOpKind::Trunc => builder.ins().trunc(operand_val),
                    crate::ir::VectorUnaryOpKind::Round => builder.ins().nearest(operand_val),
                };
                value_map.insert(*dest, result);
            }

            IrInstruction::VectorMinMax {
                dest,
                op,
                left,
                right,
                vec_ty: _,
            } => {
                let lhs = *value_map
                    .get(left)
                    .ok_or_else(|| format!("VectorMinMax left {:?} not found", left))?;
                let rhs = *value_map
                    .get(right)
                    .ok_or_else(|| format!("VectorMinMax right {:?} not found", right))?;

                let result = match op {
                    crate::ir::VectorMinMaxKind::Min => builder.ins().fmin(lhs, rhs),
                    crate::ir::VectorMinMaxKind::Max => builder.ins().fmax(lhs, rhs),
                };
                value_map.insert(*dest, result);
            }

            // Global variable access - uses runtime functions for storage
            IrInstruction::LoadGlobal {
                dest,
                global_id,
                ty,
            } => {
                let result = if let Some(slot) = global_slot_address(global_id.0) {
                    let addr = builder
                        .ins()
                        .iconst(cranelift_codegen::ir::types::I64, slot as i64);
                    builder.ins().load(
                        cranelift_codegen::ir::types::I64,
                        cranelift_codegen::ir::MemFlagsData::trusted(),
                        addr,
                        0,
                    )
                } else {
                    let global_id_val = builder
                        .ins()
                        .iconst(cranelift_codegen::ir::types::I64, global_id.0 as i64);
                    let Some(&load_func_id) = runtime_functions.get("rayzor_global_load") else {
                        let placeholder =
                            builder.ins().iconst(cranelift_codegen::ir::types::I64, 0);
                        value_map.insert(*dest, placeholder);
                        return Ok(());
                    };
                    let load_func_ref = module.declare_func_in_func(load_func_id, builder.func);
                    let call = builder.ins().call(load_func_ref, &[global_id_val]);
                    builder.inst_results(call)[0]
                };

                // Cast result to the expected type if needed
                let cl_ty = match ty {
                    IrType::I32 => cranelift_codegen::ir::types::I32,
                    IrType::I64 => cranelift_codegen::ir::types::I64,
                    IrType::F32 => cranelift_codegen::ir::types::F32,
                    IrType::F64 => cranelift_codegen::ir::types::F64,
                    IrType::Bool => cranelift_codegen::ir::types::I8,
                    _ => cranelift_codegen::ir::types::I64,
                };

                let final_val = if cl_ty == cranelift_codegen::ir::types::I64 {
                    result
                } else if cl_ty.is_float() {
                    builder
                        .ins()
                        .bitcast(cl_ty, cranelift_codegen::ir::MemFlagsData::new(), result)
                } else {
                    builder.ins().ireduce(cl_ty, result)
                };

                value_map.insert(*dest, final_val);
            }

            IrInstruction::StoreGlobal { global_id, value } => {
                let global_id_val = builder
                    .ins()
                    .iconst(cranelift_codegen::ir::types::I64, global_id.0 as i64);
                let val = *value_map
                    .get(value)
                    .ok_or_else(|| format!("StoreGlobal: value {:?} not found", value))?;

                // Extend value to i64 for storage
                let val_ty = builder.func.dfg.value_type(val);
                let val_i64 = if val_ty == cranelift_codegen::ir::types::I64 {
                    val
                } else if val_ty.is_float() {
                    builder.ins().bitcast(
                        cranelift_codegen::ir::types::I64,
                        cranelift_codegen::ir::MemFlagsData::new(),
                        val,
                    )
                } else {
                    builder
                        .ins()
                        .uextend(cranelift_codegen::ir::types::I64, val)
                };

                if let Some(slot) = global_slot_address(global_id.0) {
                    let addr = builder
                        .ins()
                        .iconst(cranelift_codegen::ir::types::I64, slot as i64);
                    builder.ins().store(
                        cranelift_codegen::ir::MemFlagsData::trusted(),
                        val_i64,
                        addr,
                        0,
                    );
                } else if let Some(&store_func_id) = runtime_functions.get("rayzor_global_store") {
                    let store_func_ref = module.declare_func_in_func(store_func_id, builder.func);
                    builder
                        .ins()
                        .call(store_func_ref, &[global_id_val, val_i64]);
                    tracing::debug!("[CRANELIFT] StoreGlobal {:?} - calling runtime", global_id);
                } else {
                    tracing::warn!(
                        "[CRANELIFT] rayzor_global_store not found in runtime_functions"
                    );
                }
            }

            // Ternary select: `condition ? true_val : false_val`. Emitted by
            // stdlib MIR wrappers (e.g. SIMD4f.get(lane)'s branchless lane
            // pick); normal Haxe ternaries lower to branches+phi instead, so
            // this arm previously didn't exist and any Select trapped (W0020).
            IrInstruction::Select {
                dest,
                condition,
                true_val,
                false_val,
            } => {
                let cond = *value_map
                    .get(condition)
                    .ok_or_else(|| format!("Select condition {:?} not found", condition))?;
                let tv = *value_map
                    .get(true_val)
                    .ok_or_else(|| format!("Select true_val {:?} not found", true_val))?;
                let fv = *value_map
                    .get(false_val)
                    .ok_or_else(|| format!("Select false_val {:?} not found", false_val))?;
                let result = builder.ins().select(cond, tv, fv);
                value_map.insert(*dest, result);
            }

            IrInstruction::VectorShuffle {
                dest,
                a,
                idx,
                byte_lanes,
                result_ty,
            } => {
                if *byte_lanes != 16 {
                    return Err(format!(
                        "VectorShuffle: cranelift models 128-bit vectors only (got {} bytes) — \
                         gate the caller behind `#if llvm`",
                        byte_lanes
                    ));
                }
                let a_v = *value_map
                    .get(a)
                    .ok_or_else(|| format!("VectorShuffle a {:?} not found", a))?;
                let i_v = *value_map
                    .get(idx)
                    .ok_or_else(|| format!("VectorShuffle idx {:?} not found", idx))?;
                // `swizzle` is i8x16-only and zeroes any index >= 16, which is
                // STRICTER than our contract (16..127 unspecified), so it is
                // always a correct implementation of it.
                let r = builder.ins().swizzle(a_v, i_v);
                let want = match result_ty {
                    IrType::Vector { element, count } => {
                        Self::mir_vector_to_cranelift(element, *count)?
                    }
                    other => {
                        return Err(format!("VectorShuffle: non-vector result type {:?}", other));
                    }
                };
                let r = if want != builder.func.dfg.value_type(r) {
                    builder
                        .ins()
                        .bitcast(want, cranelift_codegen::ir::MemFlagsData::new(), r)
                } else {
                    r
                };
                value_map.insert(*dest, r);
            }

            IrInstruction::VectorConvert {
                dest,
                kind,
                operand,
                src_ty: _,
                result_ty,
            } => {
                let v = *value_map
                    .get(operand)
                    .ok_or_else(|| format!("VectorConvert operand {:?} not found", operand))?;
                let want = match result_ty {
                    IrType::Vector { element, count } => {
                        Self::mir_vector_to_cranelift(element, *count)?
                    }
                    other => {
                        return Err(format!("VectorConvert: non-vector result type {:?}", other));
                    }
                };
                let r = match kind {
                    crate::ir::VectorConvertKind::FpToSi => builder.ins().fcvt_to_sint_sat(want, v),
                    crate::ir::VectorConvertKind::SiToFp => builder.ins().fcvt_from_sint(want, v),
                };
                value_map.insert(*dest, r);
            }

            IrInstruction::VectorNarrow {
                dest,
                lo,
                hi,
                src_ty: _,
                result_ty,
            } => {
                let l = *value_map
                    .get(lo)
                    .ok_or_else(|| format!("VectorNarrow lo {:?} not found", lo))?;
                let h = *value_map
                    .get(hi)
                    .ok_or_else(|| format!("VectorNarrow hi {:?} not found", hi))?;
                // snarrow puts the first operand's narrowed lanes in the low half.
                let r = builder.ins().snarrow(l, h);
                let want = match result_ty {
                    IrType::Vector { element, count } => {
                        Self::mir_vector_to_cranelift(element, *count)?
                    }
                    other => {
                        return Err(format!("VectorNarrow: non-vector result type {:?}", other));
                    }
                };
                let r = if want != builder.func.dfg.value_type(r) {
                    builder
                        .ins()
                        .bitcast(want, cranelift_codegen::ir::MemFlagsData::new(), r)
                } else {
                    r
                };
                value_map.insert(*dest, r);
            }

            // TODO: Implement remaining instructions
            _ => {
                return Err(format!("Unsupported instruction: {:?}", instruction));
            }
        }

        Ok(())
    }

    /// Translate a terminator instruction (static method)
    fn translate_terminator_static(
        value_map: &BTreeMap<IrId, Value>,
        builder: &mut FunctionBuilder,
        terminator: &IrTerminator,
        block_map: &BTreeMap<IrBlockId, Block>,
        function: &IrFunction,
        sret_ptr: Option<Value>,
    ) -> Result<(), String> {
        use crate::ir::IrTerminator;

        match terminator {
            IrTerminator::Return { value } => {
                // debug!("Cranelift: Translating Return terminator, value={:?}", value);
                // debug!("Cranelift: value_map has {} entries", value_map.len());

                // If using sret, write the return value through the pointer and return void
                if let Some(sret) = sret_ptr {
                    if let Some(val_id) = value {
                        let val = *value_map
                            .get(val_id)
                            .ok_or_else(|| format!("Return value {:?} not found", val_id))?;

                        // Get the struct type to determine size
                        let struct_ty = function
                            .register_types
                            .get(val_id)
                            .or_else(|| function.locals.get(val_id).map(|l| &l.ty))
                            .ok_or_else(|| {
                                format!("Cannot find type for return value {:?}", val_id)
                            })?;

                        let struct_size = match struct_ty {
                            IrType::Struct { fields, .. } => fields
                                .iter()
                                .map(|f| CraneliftBackend::type_size(&f.ty))
                                .sum::<usize>(),
                            _ => return Err(format!("sret with non-struct type: {:?}", struct_ty)),
                        };

                        // Copy struct from source (val is a pointer to stack) to sret destination
                        // We need to do a memcpy-style copy of each field
                        if let IrType::Struct { fields, .. } = struct_ty {
                            let mut offset = 0;
                            for field in fields {
                                let field_ty =
                                    CraneliftBackend::mir_type_to_cranelift_static(&field.ty)?;
                                // Load from source struct
                                let field_val = builder.ins().load(
                                    field_ty,
                                    MemFlagsData::new(),
                                    val,
                                    offset as i32,
                                );
                                // Store to sret destination
                                builder.ins().store(
                                    MemFlagsData::new(),
                                    field_val,
                                    sret,
                                    offset as i32,
                                );
                                // Move offset forward
                                offset += CraneliftBackend::type_size(&field.ty);
                            }
                        }
                    }
                    // Return void for sret functions
                    builder.ins().return_(&[]);
                } else {
                    // Normal return path
                    if let Some(val_id) = value {
                        // debug!("Cranelift: Looking up return value {:?} in value_map", val_id);
                        let val = *value_map.get(val_id).ok_or_else(|| {
                            warn!("Return value {:?} not found in value_map", val_id);
                            debug!(
                                "Available values: {:?}",
                                value_map.keys().collect::<Vec<_>>()
                            );
                            format!("Return value {:?} not found", val_id)
                        })?;
                        // Ensure return value type matches function signature return type
                        let val_ty = builder.func.dfg.value_type(val);
                        let expected_ret_ty =
                            Self::mir_type_to_cranelift_static(&function.signature.return_type)
                                .unwrap_or(types::I64);
                        let val = if val_ty == types::I64 && expected_ret_ty == types::I32 {
                            builder.ins().ireduce(types::I32, val)
                        } else if val_ty == types::I32 && expected_ret_ty == types::I64 {
                            builder.ins().sextend(types::I64, val)
                        } else {
                            val
                        };
                        builder.ins().return_(&[val]);
                    } else {
                        // Validate: void return should only happen for void functions
                        if function.signature.return_type != IrType::Void {
                            return Err(format!(
                                "Function '{}' has return type {:?} but encountered Return with no value. \
                                This usually indicates missing lowering of method calls in the function body.",
                                function.name, function.signature.return_type
                            ));
                        }
                        // debug!("Cranelift: Void return, no value");
                        builder.ins().return_(&[]);
                    }
                }
            }

            IrTerminator::Branch { target } => {
                let cl_block = *block_map
                    .get(target)
                    .ok_or_else(|| format!("Branch target {:?} not found", target))?;

                // Get current block to find phi node arguments
                let current_block_id = function
                    .cfg
                    .blocks
                    .iter()
                    .find(|(_, block)| std::ptr::eq(&block.terminator, terminator))
                    .map(|(id, _)| *id)
                    .ok_or_else(|| "Cannot find current block".to_string())?;

                // Collect phi node arguments for the target block (with type coercion if needed)
                let phi_args = Self::collect_phi_args_with_coercion(
                    value_map,
                    function,
                    *target,
                    current_block_id,
                    builder,
                )?;

                builder.ins().jump(cl_block, &phi_args);
            }

            IrTerminator::CondBranch {
                condition,
                true_target,
                false_target,
            } => {
                let cond_val = *value_map
                    .get(condition)
                    .ok_or_else(|| format!("Condition value {:?} not found", condition))?;

                let true_block = *block_map
                    .get(true_target)
                    .ok_or_else(|| format!("True target {:?} not found", true_target))?;
                let false_block = *block_map
                    .get(false_target)
                    .ok_or_else(|| format!("False target {:?} not found", false_target))?;

                // Get current block to find phi node arguments
                let current_block_id = function
                    .cfg
                    .blocks
                    .iter()
                    .find(|(_, block)| std::ptr::eq(&block.terminator, terminator))
                    .map(|(id, _)| *id)
                    .ok_or_else(|| "Cannot find current block".to_string())?;

                // Collect phi node arguments for both targets (with type coercion if needed)
                let true_phi_args = Self::collect_phi_args_with_coercion(
                    value_map,
                    function,
                    *true_target,
                    current_block_id,
                    builder,
                )?;
                let false_phi_args = Self::collect_phi_args_with_coercion(
                    value_map,
                    function,
                    *false_target,
                    current_block_id,
                    builder,
                )?;

                builder.ins().brif(
                    cond_val,
                    true_block,
                    &true_phi_args,
                    false_block,
                    &false_phi_args,
                );
            }

            IrTerminator::Unreachable => {
                // Use a user trap code for unreachable (100 = unreachable)
                builder
                    .ins()
                    .trap(cranelift_codegen::ir::TrapCode::unwrap_user(100));
            }

            // TODO: Implement Switch and NoReturn
            _ => {
                return Err(format!("Unsupported terminator: {:?}", terminator));
            }
        }

        Ok(())
    }

    /// Translate a constant value to Cranelift IR (static method)
    fn translate_const_value(
        builder: &mut FunctionBuilder,
        value: &IrValue,
        function_map: &BTreeMap<IrFunctionId, FuncId>,
        runtime_functions: &mut BTreeMap<String, FuncId>,
        module: &mut JITModule,
        string_data: &mut BTreeMap<String, DataId>,
        string_counter: &mut usize,
    ) -> Result<Value, String> {
        use crate::ir::IrValue;

        let cl_value = match value {
            IrValue::I8(v) => builder.ins().iconst(types::I8, i64::from(*v)),
            IrValue::I16(v) => builder.ins().iconst(types::I16, i64::from(*v)),
            IrValue::I32(v) => {
                // For I32, need to handle negative values by treating as u32 first
                let as_u32 = *v as u32;
                builder.ins().iconst(types::I32, i64::from(as_u32))
            }
            IrValue::I64(v) => builder.ins().iconst(types::I64, *v),
            IrValue::U8(v) => builder.ins().iconst(types::I8, i64::from(*v)),
            IrValue::U16(v) => builder.ins().iconst(types::I16, i64::from(*v)),
            IrValue::U32(v) => builder.ins().iconst(types::I32, i64::from(*v)),
            IrValue::U64(v) => builder.ins().iconst(types::I64, *v as i64),
            IrValue::F32(v) => builder.ins().f32const(*v),
            IrValue::F64(v) => builder.ins().f64const(*v),
            IrValue::Bool(v) => builder.ins().iconst(types::I8, if *v { 1 } else { 0 }),
            IrValue::Null => builder.ins().iconst(types::I64, 0),
            IrValue::String(s) => {
                // Allocate string data in data section and call runtime to create HaxeString
                let data_id = if let Some(&existing) = string_data.get(s) {
                    existing
                } else {
                    // Create new data section entry for this string
                    let name = format!("str_{}", *string_counter);
                    *string_counter += 1;

                    let data_id = module
                        .declare_data(&name, Linkage::Local, false, false)
                        .map_err(|e| format!("Failed to declare string data: {}", e))?;

                    let mut data_desc = DataDescription::new();
                    data_desc.define(s.as_bytes().to_vec().into_boxed_slice());

                    module
                        .define_data(data_id, &data_desc)
                        .map_err(|e| format!("Failed to define string data: {}", e))?;

                    string_data.insert(s.clone(), data_id);
                    data_id
                };

                // Get pointer to the string data
                let gv = module.declare_data_in_func(data_id, builder.func);
                let str_ptr = builder.ins().symbol_value(types::I64, gv);
                let str_len = builder.ins().iconst(types::I64, s.len() as i64);

                // Get or declare haxe_string_literal runtime function
                let string_literal_func =
                    if let Some(&func_id) = runtime_functions.get("haxe_string_literal") {
                        func_id
                    } else {
                        // Declare haxe_string_literal(ptr: *const u8, len: usize) -> *mut HaxeString
                        let mut sig = module.make_signature();
                        sig.params.push(AbiParam::new(types::I64)); // ptr
                        sig.params.push(AbiParam::new(types::I64)); // len
                        sig.returns.push(AbiParam::new(types::I64)); // returns *mut HaxeString

                        let func_id = module
                            .declare_function("haxe_string_literal", Linkage::Import, &sig)
                            .map_err(|e| format!("Failed to declare haxe_string_literal: {}", e))?;

                        runtime_functions.insert("haxe_string_literal".to_string(), func_id);
                        func_id
                    };

                // Call haxe_string_literal(ptr, len) -> *mut HaxeString
                let func_ref = module.declare_func_in_func(string_literal_func, builder.func);
                let call = builder.ins().call(func_ref, &[str_ptr, str_len]);
                builder.inst_results(call)[0]
            }
            IrValue::Function(mir_func_id) => {
                // Get the Cranelift FuncId for this MIR function
                let cl_func_id = *function_map.get(mir_func_id).ok_or_else(|| {
                    format!("Function {:?} not found in function_map", mir_func_id)
                })?;

                // Import the function reference into the current function
                let func_ref = module.declare_func_in_func(cl_func_id, builder.func);

                // Convert function reference to an address (i64 pointer)
                builder.ins().func_addr(types::I64, func_ref)
            }
            _ => {
                return Err(format!("Unsupported constant value: {:?}", value));
            }
        };

        Ok(cl_value)
    }

    /// Wrap a value in an SSA barrier that the Cranelift egraph cannot
    /// elaborate through. Used on extern-call results to keep effectful
    /// callees from being hoisted across `if`/`else` boundaries during
    /// elaboration (see bugs_sys_getenv_in_ctor_residual). Choice of
    /// opacity primitive is type-driven because the aarch64 backend
    /// asserts on register-class consistency in `gen_move`:
    ///   - Float: `fadd(v, +0.0)`. Egraph does NOT fold `x + 0.0 → x`
    ///     because of the `-0.0 + 0.0 = +0.0` rule under default FP.
    ///   - Int / ptr / bool: stack slot store + load. Egraph leaves
    ///     this path alone for I8/I16/I32/I64.
    ///   - Other (vector etc.): pass through unmodified.
    fn ssa_barrier_value(builder: &mut FunctionBuilder, value: Value) -> Value {
        let ty = builder.func.dfg.value_type(value);
        if ty.is_float() {
            let zero = if ty == types::F32 {
                builder.ins().f32const(0.0)
            } else {
                builder.ins().f64const(0.0)
            };
            builder.ins().fadd(value, zero)
        } else if ty.is_int() {
            let bytes = (ty.bits() / 8).max(1) as u32;
            let align = (bytes.ilog2() as u8).min(3);
            let slot = builder.create_sized_stack_slot(cranelift_codegen::ir::StackSlotData::new(
                cranelift_codegen::ir::StackSlotKind::ExplicitSlot,
                bytes,
                align,
            ));
            builder.ins().stack_store(types::I64, value, slot, 0);
            builder.ins().stack_load(types::I64, ty, slot, 0)
        } else {
            value
        }
    }

    /// Convert MIR type to Cranelift type (static version for use without self)
    /// Emit the back-edge probe at the top of a loop header.
    ///
    /// ```text
    ///   helper = load.i64 [<slot address, baked in as a constant>]
    ///   brif helper, dispatch, body        ; null in the steady state
    /// dispatch:
    ///   <store each live value into a frame at its offset>
    ///   ret = call_indirect helper(frame)
    ///   return ret
    /// body:
    ///   <the header's own instructions carry on here>
    /// ```
    ///
    /// An unarmed site costs one load and a branch that is not taken. The
    /// dispatch path RETURNS rather than rejoining the loop: a call that falls
    /// back into the body would make the register allocator treat every
    /// caller-saved register as clobbered across the whole loop, a cost paid
    /// by every iteration that never transfers.
    ///
    /// Emitted after the header's phis are bound, so a loop-carried value is
    /// read straight from its phi -- at this point the phi has already chosen
    /// the value this iteration is running with.
    #[allow(clippy::too_many_arguments)]
    fn emit_osr_back_edge_probe(
        value_map: &BTreeMap<IrId, Value>,
        builder: &mut FunctionBuilder,
        function_name: &str,
        layout: &crate::ir::osr::OsrLayout,
        return_clir: Option<Type>,
    ) -> Result<(), String> {
        use crate::ir::osr::OsrParam;
        use cranelift_codegen::ir::{StackSlotData, StackSlotKind};

        // Resolve every live value and coerce it to the width the variant's
        // prologue will load back. A frame written at one width and read at
        // another is a silent miscompile, so anything that cannot be matched
        // means this header is not resumable from here: leave it unprobed
        // rather than arm a site whose frame the helper would misread.
        let mut stores: Vec<(Value, u32, Type)> = Vec::with_capacity(layout.params.len());
        for (i, param) in layout.params.iter().enumerate() {
            let id = match param {
                OsrParam::HeaderPhi { phi_dest } => *phi_dest,
                OsrParam::Live(v) => *v,
            };
            let Some(&value) = value_map.get(&id) else {
                return Ok(());
            };
            let Ok(want) = Self::mir_type_to_cranelift_static(&layout.live_in_types[i]) else {
                return Ok(());
            };
            if builder.func.dfg.value_type(value) != want {
                return Ok(());
            }
            stores.push((value, layout.frame.offsets[i], want));
        }

        let slot_addr = crate::ir::osr::helper_slot_addr(function_name, layout.site_key());
        let slot_v = builder.ins().iconst(types::I64, slot_addr as i64);
        // Default flags on purpose. The slot is written by whichever thread
        // finished the optimised compile, so the load must not be marked
        // readonly and hoisted out of the loop -- a hoisted load would read
        // null once and the site would never arm.
        let helper = builder
            .ins()
            .load(types::I64, MemFlagsData::new(), slot_v, 0);

        let dispatch = builder.create_block();
        let body = builder.create_block();
        builder.ins().brif(helper, dispatch, &[], body, &[]);

        builder.switch_to_block(dispatch);
        builder.seal_block(dispatch);
        if stores.is_empty() {
            // Nothing to hand over means nothing to resume with.
            builder.ins().jump(body, &[]);
        } else {
            let frame = builder.create_sized_stack_slot(StackSlotData::new(
                StackSlotKind::ExplicitSlot,
                layout.frame.size.max(1),
                layout.frame.align.trailing_zeros().min(3) as u8,
            ));
            for (value, offset, _ty) in &stores {
                builder
                    .ins()
                    .stack_store(types::I64, *value, frame, *offset as i32);
            }
            let frame_addr = builder.ins().stack_addr(types::I64, frame, 0);

            // Record that this site transferred. Three instructions on a path
            // that runs once per transfer, and the only evidence available
            // afterwards that a loop changed tier rather than simply finishing
            // where it started.
            let count_addr = crate::ir::osr::transfer_count_addr(function_name, layout.site_key());
            let count_v = builder.ins().iconst(types::I64, count_addr as i64);
            let seen = builder
                .ins()
                .load(types::I64, MemFlagsData::new(), count_v, 0);
            let bumped = builder.ins().iadd_imm_s(seen, 1);
            builder.ins().store(MemFlagsData::new(), bumped, count_v, 0);

            let mut sig =
                cranelift_codegen::ir::Signature::new(cranelift_codegen::isa::CallConv::SystemV);
            sig.params.push(AbiParam::new(types::I64));
            if let Some(ret) = return_clir {
                sig.returns.push(AbiParam::new(ret));
            }
            let sig_ref = builder.import_signature(sig);
            let call = builder.ins().call_indirect(sig_ref, helper, &[frame_addr]);
            let results: Vec<Value> = builder.inst_results(call).to_vec();
            builder.ins().return_(&results);
        }

        builder.switch_to_block(body);
        builder.seal_block(body);
        Ok(())
    }

    pub(super) fn mir_type_to_cranelift_static(ty: &IrType) -> Result<Type, String> {
        match ty {
            IrType::Void => Ok(types::INVALID), // Void functions have no return value
            IrType::I8 => Ok(types::I8),
            IrType::I16 => Ok(types::I16),
            IrType::I32 => Ok(types::I32),
            IrType::I64 | IrType::NullInt => Ok(types::I64),
            IrType::U8 => Ok(types::I8),
            IrType::U16 => Ok(types::I16),
            IrType::U32 => Ok(types::I32),
            IrType::U64 => Ok(types::I64),
            IrType::F32 => Ok(types::F32),
            IrType::F64 => Ok(types::F64),
            IrType::Bool => Ok(types::I8),
            IrType::Dynamic | IrType::Ptr(_) => Ok(types::I64),
            IrType::Ref(_) => Ok(types::I64),
            IrType::Array(..) => Ok(types::I64),
            IrType::Slice(_) => Ok(types::I64),
            IrType::String => Ok(types::I64),
            IrType::Struct { .. } => Ok(types::I64),
            IrType::Union { .. } => Ok(types::I64),
            IrType::Any => Ok(types::I64),
            IrType::Function { .. } => Ok(types::I64),
            IrType::Opaque { .. } => Ok(types::I64),
            IrType::TypeVar(_) => Ok(types::I64), // Should be monomorphized
            IrType::Generic { .. } => Ok(types::I64), // Should be monomorphized
            // SIMD Vector types - 128-bit vectors for SSE/NEON compatibility
            IrType::Vector { element, count } => Self::mir_vector_to_cranelift(element, *count),
        }
    }

    /// Convert a MIR Vector type to the appropriate Cranelift SIMD type
    fn mir_vector_to_cranelift(element: &IrType, count: usize) -> Result<Type, String> {
        // Cranelift SIMD types are named as <element_type>x<count>
        // We support 128-bit vectors (SSE/NEON compatible)
        match (element, count) {
            // 128-bit float vectors
            (IrType::F32, 4) => Ok(types::F32X4), // 4x32 = 128 bits
            (IrType::F64, 2) => Ok(types::F64X2), // 2x64 = 128 bits

            // 128-bit integer vectors
            (IrType::I8 | IrType::U8, 16) => Ok(types::I8X16), // 16x8 = 128 bits
            (IrType::I16 | IrType::U16, 8) => Ok(types::I16X8), // 8x16 = 128 bits
            (IrType::I32 | IrType::U32, 4) => Ok(types::I32X4), // 4x32 = 128 bits
            (IrType::I64 | IrType::U64, 2) => Ok(types::I64X2), // 2x64 = 128 bits

            // 256-bit vectors (AVX) - future extension
            // (IrType::F32, 8) => Ok(types::F32X8),
            // (IrType::F64, 4) => Ok(types::F64X4),
            _ => Err(format!(
                "Unsupported vector type: {:?} x {}",
                element, count
            )),
        }
    }

    pub(super) fn mir_type_to_cranelift(&self, ty: &IrType) -> Result<Type, String> {
        Self::mir_type_to_cranelift_static(ty)
    }

    /// Get a pointer to the compiled function
    pub fn get_function_ptr(&mut self, mir_func_id: IrFunctionId) -> Result<*const u8, String> {
        let func_id = *self
            .function_map
            .get(&mir_func_id)
            .ok_or("Function not found")?;

        // Guard: if function wasn't actually compiled/defined, return error
        // instead of panicking inside cranelift's get_finalized_function
        if !self.defined_functions.contains(&func_id) {
            return Err(format!(
                "Function {:?} (cl={:?}) not in defined_functions",
                mir_func_id, func_id
            ));
        }
        let code_ptr = self.module.get_finalized_function(func_id);

        Ok(code_ptr)
    }

    /// Call the main function (assuming it's void main() -> void)
    ///
    /// This function also waits for all spawned threads to complete before returning,
    /// ensuring that JIT code memory remains valid while threads are executing.
    /// Initialize all modules by registering enum RTTI from MIR metadata.
    /// Should be called before `call_main`.
    pub fn initialize_modules(
        &mut self,
        modules: &[std::sync::Arc<crate::ir::IrModule>],
    ) -> Result<(), String> {
        Self::register_enum_rtti_from_modules(modules);
        Self::register_class_rtti_from_modules(modules);
        Ok(())
    }

    /// Zero of a MIR register's type: what a result named for a callee that
    /// returns nothing reads as.
    fn zero_for_register(
        builder: &mut FunctionBuilder,
        function: &crate::ir::IrFunction,
        reg: crate::ir::IrId,
    ) -> Value {
        let mir_ty = function.register_types.get(&reg);
        if mir_ty == Some(&IrType::NullInt) {
            return builder.ins().iconst(types::I64, crate::ir::NULL_INT);
        }
        let ty = mir_ty
            .filter(|t| !matches!(t, IrType::Void))
            .and_then(|t| Self::mir_type_to_cranelift_static(t).ok())
            .unwrap_or(types::I64);
        if ty == types::F64 {
            builder.ins().f64const(0.0)
        } else if ty == types::F32 {
            builder.ins().f32const(0.0)
        } else if ty.is_int() {
            builder.ins().iconst(ty, 0)
        } else {
            builder.ins().iconst(types::I64, 0)
        }
    }

    pub(super) fn register_runtime_metadata_from_module(module: &IrModule) {
        for (key, json) in &module.metadata.attributes {
            if let Some((id, kind)) = key
                .strip_prefix("runtime_meta:")
                .and_then(|k| k.split_once(':'))
            {
                if let Ok(id) = id.parse::<u32>() {
                    rayzor_runtime::type_system::register_runtime_metadata(id, kind, json);
                }
            }
        }
    }

    /// Register class RTTI by walking MIR module type definitions directly.
    pub fn register_class_rtti_from_modules<M: std::ops::Deref<Target = crate::ir::IrModule>>(
        modules: &[M],
    ) {
        for module in modules {
            Self::register_runtime_metadata_from_module(module);
        }

        use crate::ir::modules::IrTypeDefinition;
        use rayzor_runtime::type_system::register_class_with_methods_from_mir;

        // The registry is keyed by the deterministic runtime_type_id (below), but
        // super_type_id is stored on the typedef as a RAW TypeId. Build a global
        // raw-TypeId → deterministic-id map first (across all modules, for
        // cross-module inheritance) so the super pointer we register matches the
        // registry key — otherwise hierarchy walks (subclass caught by a parent
        // `catch`, instanceof/cast to a base) miss and fail.
        let mut typeid_to_rtti: std::collections::HashMap<u32, u32> =
            std::collections::HashMap::new();
        for module in modules {
            for (_id, typedef) in &module.types {
                if let IrTypeDefinition::Struct { .. } = &typedef.definition {
                    let rtti = typedef
                        .runtime_type_id
                        .map(|h| h as u32)
                        .unwrap_or(typedef.type_id.0);
                    typeid_to_rtti.insert(typedef.type_id.0, rtti);
                }
            }
        }

        for module in modules {
            for (_id, typedef) in &module.types {
                if let IrTypeDefinition::Struct { fields, .. } = &typedef.definition {
                    // Skip synthetic object header field from user-visible RTTI field list.
                    // Object slot 0 is always reserved for __type_id at runtime.
                    let instance_fields: Vec<String> = fields
                        .iter()
                        .filter(|f| f.name != "__type_id")
                        .map(|f| f.name.clone())
                        .collect();
                    let instance_field_types: Vec<rayzor_runtime::type_system::ParamType> = fields
                        .iter()
                        .filter(|f| f.name != "__type_id")
                        .map(Self::field_param_type)
                        .collect();
                    let static_fields = &typedef.static_fields;
                    // Map the super's raw TypeId to its deterministic registry id.
                    let super_type_id = typedef
                        .super_type_id
                        .map(|t| typeid_to_rtti.get(&t.0).copied().unwrap_or(t.0));

                    // Prefer the deterministic runtime_type_id (FNV-1a hash
                    // of the qualified class name) when present so cached
                    // MIR's hard-coded type-id constants line up with the
                    // RTTI registry across import orders. Fall back to
                    // typedef.type_id.0 for older cached typedefs.
                    let rtti_key = typedef
                        .runtime_type_id
                        .map(|h| h as u32)
                        .unwrap_or(typedef.type_id.0);
                    register_class_with_methods_from_mir(
                        rtti_key,
                        &typedef.name,
                        super_type_id,
                        &instance_fields,
                        &instance_field_types,
                        &static_fields,
                        &typedef.instance_methods,
                    );
                    Self::register_field_enums(rtti_key, fields);
                }
            }
        }
        Self::register_stdlib_runtime_class_rtti();
    }

    /// Register the classes the runtime implements (an array iterator, the
    /// maps) with the methods the stdlib mapping declares for them, under
    /// the id their boxes carry. A class compiled from source is already
    /// registered above and is left as it is.
    pub fn register_stdlib_runtime_class_rtti() {
        use rayzor_runtime::type_system::{get_type_info, register_class_with_methods_from_mir};
        let mapping = crate::stdlib::StdlibMapping::builtin();
        for (class, methods) in mapping.runtime_class_methods() {
            if matches!(class, "Array" | "String") {
                continue;
            }
            let id = crate::ir::mir::HirToMirContext::fnv1a_class_type_id(class);
            if get_type_info(rayzor_runtime::type_system::TypeId(id)).is_some() {
                continue;
            }
            let methods: Vec<String> = methods.into_iter().map(str::to_string).collect();
            register_class_with_methods_from_mir(id, class, None, &[], &[], &[], &methods);
        }

        // Math is an extern class whose methods lower to native intrinsics,
        // so it has no MIR struct to register through the usual RTTI walk.
        let math_id = crate::ir::mir::HirToMirContext::fnv1a_class_type_id("Math");
        if get_type_info(rayzor_runtime::type_system::TypeId(math_id)).is_none() {
            let static_fields: Vec<String> = [
                "PI",
                "NEGATIVE_INFINITY",
                "POSITIVE_INFINITY",
                "NaN",
                "abs",
                "min",
                "max",
                "sin",
                "cos",
                "tan",
                "asin",
                "acos",
                "atan",
                "atan2",
                "exp",
                "log",
                "pow",
                "sqrt",
                "round",
                "floor",
                "ceil",
                "random",
                "ffloor",
                "fceil",
                "fround",
                "isFinite",
                "isNaN",
            ]
            .into_iter()
            .map(str::to_string)
            .collect();
            register_class_with_methods_from_mir(
                math_id,
                "Math",
                None,
                &[],
                &[],
                &static_fields,
                &[],
            );
        }
    }

    /// Record which constructor arguments of an enum hold values of another
    /// enum, keyed by variant and argument position, so printing names them.
    pub fn register_variant_param_enums(rtti_key: u32, variants: &[crate::ir::IrEnumVariant]) {
        let params: Vec<(usize, usize, u32)> = variants
            .iter()
            .enumerate()
            .flat_map(|(v, variant)| {
                variant
                    .fields
                    .iter()
                    .enumerate()
                    .filter_map(move |(p, field)| match field.shape {
                        crate::ir::IrFieldShape::Enum(id) => Some((v, p, id)),
                        _ => None,
                    })
            })
            .collect();
        if !params.is_empty() {
            rayzor_runtime::type_system::register_enum_param_enums(rtti_key, &params);
        }
    }

    /// Register enum RTTI by walking MIR module type definitions directly.
    /// This avoids generating __init__ code that calls runtime functions via FFI.
    pub fn register_enum_rtti_from_modules<M: std::ops::Deref<Target = crate::ir::IrModule>>(
        modules: &[M],
    ) {
        use crate::ir::modules::IrTypeDefinition;
        use rayzor_runtime::type_system::{ParamType, register_enum_from_mir};

        for module in modules {
            for (_id, typedef) in &module.types {
                if let IrTypeDefinition::Enum { variants, .. } = &typedef.definition {
                    let variant_data: Vec<(String, usize, Vec<ParamType>)> = variants
                        .iter()
                        .map(|v| {
                            let param_types: Vec<ParamType> =
                                v.fields.iter().map(Self::field_param_type).collect();
                            (v.name.clone(), v.fields.len(), param_types)
                        })
                        .collect();

                    // Key by the stable name-hash id, as classes do. The
                    // context-local TypeId drifts between compilation sessions,
                    // so a cached module would register under one key while
                    // freshly-lowered call sites baked another.
                    let rtti_key = typedef
                        .runtime_type_id
                        .map(|h| h as u32)
                        .unwrap_or(typedef.type_id.0);
                    register_enum_from_mir(rtti_key, &typedef.name, &variant_data);
                    Self::register_variant_param_enums(rtti_key, variants);
                    debug!(
                        "Registered enum RTTI '{}' (type_id={}) with {} variants",
                        typedef.name,
                        rtti_key,
                        variants.len()
                    );
                }
            }
        }
    }

    /// Record which instance fields of a class hold enum values, so
    /// reflection boxes them under their enum.
    pub fn register_field_enums(rtti_key: u32, fields: &[crate::ir::IrField]) {
        let enum_ids: Vec<u32> = fields
            .iter()
            .filter(|f| f.name != "__type_id")
            .map(|f| match f.shape {
                crate::ir::IrFieldShape::Enum(id) => id,
                _ => 0,
            })
            .collect();
        if enum_ids.iter().any(|id| *id != 0) {
            rayzor_runtime::type_system::register_class_field_enums(rtti_key, &enum_ids);
        }
    }

    /// Map MIR IrType to runtime ParamType for RTTI registration.
    pub fn field_param_type(field: &crate::ir::IrField) -> rayzor_runtime::type_system::ParamType {
        use crate::ir::IrFieldShape;
        use rayzor_runtime::type_system::ParamType;
        match (&field.ty, field.shape) {
            (IrType::NullInt, _) | (_, IrFieldShape::NullInt) => ParamType::NullInt,
            (_, IrFieldShape::Erased) => ParamType::Word,
            (IrType::I32 | IrType::I64, _) => ParamType::Int,
            (IrType::F32 | IrType::F64, _) => ParamType::Float,
            (IrType::Bool, _) => ParamType::Bool,
            (IrType::String, _) => ParamType::String,
            (_, IrFieldShape::Class) => ParamType::Object,
            (_, IrFieldShape::Array) => ParamType::Array,
            (_, IrFieldShape::Anonymous) => ParamType::Anon,
            (_, IrFieldShape::Boxed) => ParamType::Boxed,
            _ => ParamType::Dynamic,
        }
    }

    pub fn call_main(&mut self, module: &crate::ir::IrModule) -> Result<(), String> {
        for init_name in ["__vtable_init__", "__init__"] {
            for init_id in crate::ir::init_order::ordered_inits(module, init_name) {
                if let Ok(init_ptr) = self.get_function_ptr(init_id) {
                    debug!("  🔧 Calling {}() for module initialization...", init_name);
                    unsafe {
                        let init_fn: extern "C" fn(i64) = std::mem::transmute(init_ptr);
                        init_fn(0); // null environment pointer
                    }
                }
            }
        }

        // Find the main function in the MIR module
        // Try various naming conventions: main, Main_main, Main.main, etc.
        let main_func = module.entry_function().ok_or_else(|| {
            // List available functions for debugging
            let func_names: Vec<_> = module
                .functions
                .values()
                .filter(|f| !f.cfg.blocks.is_empty()) // Skip externs
                .map(|f| &f.name)
                .take(10)
                .collect();
            format!(
                "No main function found in module. Available functions (first 10): {:?}",
                func_names
            )
        })?;

        // Get the function pointer
        let func_ptr = self.get_function_ptr(main_func.id)?;

        // TEMP: Dump post-finalization machine code for all non-extern user functions
        // for (_, f) in &module.functions {
        //     if !f.cfg.blocks.is_empty() && !f.name.contains("::") && !f.name.contains("__") {
        //         match self.get_function_ptr(f.id) {
        //             Ok(ptr) => {
        //                 unsafe {
        //                     let code = std::slice::from_raw_parts(ptr as *const u8, 64.min(f.cfg.blocks.len() * 48 + 16));
        //                     eprintln!("\n=== POST-FINALIZE code for '{}' (MIR id={:?}) at {:p} ===", f.name, f.id, ptr as *const u8);
        //                     for (i, chunk) in code.chunks(4).enumerate() {
        //                         if chunk.len() == 4 {
        //                             let inst = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        //                             eprintln!("  {:4}: {:08x}", i * 4, inst);
        //                         }
        //                         if i >= 15 { break; } // limit output
        //                     }
        //                     eprintln!("=== End post-finalize ===");
        //                 }
        //             }
        //             Err(e) => {
        //                 eprintln!("[POST-FINALIZE] Failed to get ptr for '{}': {}", f.name, e);
        //             }
        //         }
        //     }
        // }

        debug!("  🚀 Executing {}()...", main_func.name);

        // Call the main function (assuming it's void main() -> void)
        // This is unsafe because we're calling JIT-compiled code
        // NOTE: Cranelift adds a hidden environment parameter (i64) to non-extern Haxe
        // functions. We must pass a null pointer for this parameter.
        unsafe {
            let main_fn: extern "C" fn(i64) = std::mem::transmute(func_ptr);
            main_fn(0); // null environment pointer
        }

        // CRITICAL: Wait for all spawned threads to complete before returning
        // This prevents use-after-free when threads are still executing JIT code
        // and the JIT module is dropped
        debug!("  🔄 Waiting for spawned threads to complete...");
        rayzor_runtime::concurrency::rayzor_wait_all_threads();
        rayzor_runtime::concurrency::rayzor_jit_cleanup();

        debug!("  ✅ Execution completed successfully!");

        Ok(())
    }

    /// Vector counterpart to `try_extract_fmul` in instruction_lowering.rs.
    /// Checks if a Cranelift vector value was produced by a vector fmul
    /// instruction in the same block; returns the two operands if so so
    /// the caller can fuse to `fma(a, b, c)`.
    ///
    /// Same-block restriction: cross-block fusion would change FP
    /// semantics for values that originally went through memory
    /// (store/load), since SROA + CopyProp can expose fmul results
    /// across block boundaries that were previously hidden by memory ops.
    /// `RAYZOR_NO_FMA=1` disables fusion globally — truthy values only, so
    /// `=0` leaves it ON (escape hatch shared
    /// with the scalar path).
    fn try_extract_vector_fmul(
        builder: &cranelift_frontend::FunctionBuilder,
        value: cranelift_codegen::ir::Value,
    ) -> Option<(cranelift_codegen::ir::Value, cranelift_codegen::ir::Value)> {
        if crate::codegen::instruction_lowering::fma_disabled() {
            return None;
        }
        use cranelift_codegen::ir::{InstructionData, Opcode, ValueDef};
        let current_block = builder.current_block()?;
        match builder.func.dfg.value_def(value) {
            ValueDef::Result(inst, 0) => {
                let fmul_block = builder.func.layout.inst_block(inst)?;
                if fmul_block != current_block {
                    return None;
                }
                if let InstructionData::Binary { opcode, args } = builder.func.dfg.insts[inst] {
                    if opcode == Opcode::Fmul {
                        return Some((args[0], args[1]));
                    }
                }
                None
            }
            _ => None,
        }
    }
}

impl Default for CraneliftBackend {
    fn default() -> Self {
        Self::new().expect("Failed to create Cranelift backend")
    }
}

impl Drop for CraneliftBackend {
    /// Catch-all JIT symbol dump on backend destruction. Most backends in
    /// the tier-up + beadie_jit paths are `Box::leak`-ed and never drop
    /// during normal execution, but those that DO drop (e.g. one-shot
    /// `compile_module` paths whose backend is owned by the caller) should
    /// still surface their symbols. Cheap when `RAYZOR_DUMP_JIT_MAP` is
    /// unset (single env-var check, early return).
    fn drop(&mut self) {
        self.maybe_dump_jit_symbols();
    }
}

impl CraneliftBackend {
    /// Get the size in bytes of an IR type
    fn type_size(ty: &crate::ir::IrType) -> usize {
        use crate::ir::IrType;
        match ty {
            IrType::I8 | IrType::U8 | IrType::Bool => 1,
            IrType::I16 | IrType::U16 => 2,
            IrType::I32 | IrType::U32 | IrType::F32 => 4,
            IrType::I64 | IrType::U64 | IrType::F64 => 8,
            IrType::Ptr(_) | IrType::Ref(_) => 8, // Assume 64-bit pointers
            IrType::Void => 0,
            IrType::Any => 8, // Boxed value pointer
            // SIMD vector types: element_size * count
            IrType::Vector { element, count } => Self::type_size(element) * count,
            _ => 8, // Default to pointer size
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cranelift_backend_creation() {
        let backend = CraneliftBackend::new().unwrap();
        assert!(backend.function_map.is_empty());
    }
}

/// `rayzor_global_slot` of the runtime this process links, once a backend has
/// been given the runtime's symbols.
static GLOBAL_SLOT_FN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();

/// The address of a static's slot in the runtime store. Slots never move, so
/// JIT code reads and writes them in place instead of calling the runtime.
fn global_slot_address(global_id: u32) -> Option<usize> {
    let slot_fn = *GLOBAL_SLOT_FN.get()?;
    let slot_fn: extern "C" fn(i64) -> *mut u64 = unsafe { std::mem::transmute(slot_fn) };
    Some(slot_fn(i64::from(global_id)) as usize)
}

/// The runtime behind `String.charCodeAt`, lowered with an inline ASCII path.
const CHAR_CODE_AT: &str = "haxe_string_char_code_at_null_int";

/// The runtime behind `Array.push`, lowered with an inline in-place path.
const ARRAY_PUSH: &str = "haxe_array_push_typed";
