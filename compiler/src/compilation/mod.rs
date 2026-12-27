//! Multi-file Compilation Infrastructure
//!
//! This module provides the proper architecture for compiling multiple source files
//! together, including standard library loading, package management, and symbol resolution.

include!(concat!(env!("OUT_DIR"), "/stdlib_defines.rs"));

use crate::compiler_plugin::CompilerPluginRegistry;
use crate::dependency_graph::{CircularDependency, DependencyAnalysis, DependencyGraph};
use crate::ir::{
    IrFunctionId, IrInstruction, IrModule, IrValue, Monomorphizer,
    blade::{
        BladeAbstractInfo, BladeAccessor, BladeCachedMaps, BladeClassInfo, BladeEnumInfo,
        BladeFieldEntry, BladeFuncEntry, BladeMetadata, BladeMethodInfo, BladePropertyEntry,
        BladeSymbolManifest, BladeTypeAliasInfo, BladeTypeInfo, load_blade, load_symbol_manifest,
        load_symbol_manifest_from_bytes, save_blade_with_state,
    },
};
use crate::pipeline::{
    CompilationError, CompilationResult, ErrorCategory, HaxeCompilationPipeline, PipelineConfig,
};
use crate::stdlib::hdll_plugin::HdllPlugin;
use crate::tast::{
    AstLowering, InternedString, ScopeId, ScopeTree, SourceLocation, StringInterner, SymbolId,
    SymbolTable, TypeId, TypeKind, TypeTable, TypedFile,
    namespace::{ImportResolver, NamespaceResolver},
    stdlib_loader::{StdLibConfig, StdLibLoader},
    symbols::SymbolFlags,
};
use log::{debug, info, trace, warn};
use parser::{HaxeFile, parse_haxe_file, parse_haxe_file_with_debug};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

fn source_file_identity(filename: &str) -> PathBuf {
    let path = PathBuf::from(filename);
    canonical_path(&path).unwrap_or(path)
}

/// `path.canonicalize()`, remembered for the process. Only a path that
/// resolved is remembered, so a file created later is still found.
pub(crate) fn canonical_path(path: &Path) -> Option<PathBuf> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    static RESOLVED: OnceLock<Mutex<HashMap<PathBuf, PathBuf>>> = OnceLock::new();
    let resolved = RESOLVED.get_or_init(Default::default);
    if let Some(hit) = resolved.lock().ok()?.get(path) {
        return Some(hit.clone());
    }
    let canonical = path.canonicalize().ok()?;
    if let Ok(mut map) = resolved.lock() {
        map.insert(path.to_path_buf(), canonical.clone());
    }
    Some(canonical)
}

/// `path` canonicalized, in the form that sources named under it take: Windows'
/// canonical form carries a verbatim prefix, under which a forward slash is not
/// a separator.
pub fn plain_canonical(path: &Path) -> Option<PathBuf> {
    let canonical = canonical_path(path)?;
    if cfg!(windows)
        && let Some(rest) = canonical.to_str().and_then(|p| p.strip_prefix(r"\\?\"))
        && rest.as_bytes().get(1) == Some(&b':')
    {
        return Some(PathBuf::from(rest));
    }
    Some(canonical)
}

#[derive(Clone, Copy, Debug, Default)]
pub struct TypecheckStageTimings {
    pub hdll_ms: f64,
    pub dependency_ms: f64,
    pub import_scan_ms: f64,
    pub import_load_ms: f64,
    /// Reading and parsing every import purely to discover its dependencies,
    /// before any of them is compiled.
    pub import_discover_ms: f64,
    pub import_toposort_ms: f64,
    pub import_compile_ms: f64,
    /// Looking an import up in the BLADE cache, and writing it back after a miss.
    pub import_cache_load_ms: f64,
    pub import_cache_save_ms: f64,
    /// The import's own compile, separated from the bookkeeping around it.
    pub import_compile_call_ms: f64,
    pub import_hx_ms: f64,
    pub user_files_ms: f64,
    pub result_stdlib_ms: f64,
    pub file_parse_ms: f64,
    pub macro_ms: f64,
    pub ast_lower_ms: f64,
    pub send_sync_ms: f64,
    pub ownership_ms: f64,
    pub hir_ms: f64,
    pub extern_check_ms: f64,
    pub mir_prep_ms: f64,
    pub mir_lower_core_ms: f64,
    pub mir_ms: f64,
    pub stdlib_merge_ms: f64,
    pub monomorphize_ms: f64,
    pub files_seen: usize,
    pub macro_skipped_files: usize,
    pub imports_collected: usize,
    pub import_cache_hits: usize,
    pub import_cache_misses: usize,
    pub import_fresh_compiles: usize,
    pub import_typedef_fresh: usize,
    pub import_already_compiled: usize,
}

#[inline]
fn elapsed_ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

#[inline]
fn profile_timer(enabled: bool) -> Option<Instant> {
    enabled.then(Instant::now)
}

struct EditorFileProfile<'a> {
    filename: &'a str,
    started: Instant,
}

impl Drop for EditorFileProfile<'_> {
    fn drop(&mut self) {
        eprintln!(
            "  typecheck-editor-file: total={:.2}ms file={}",
            elapsed_ms(self.started),
            self.filename
        );
    }
}

#[inline]
fn add_profile_ms(slot: &mut f64, start: Option<Instant>) {
    if let Some(start) = start {
        *slot += elapsed_ms(start);
    }
}

#[inline]
fn finish_profile_ms(slot: &mut f64, start: Option<Instant>) -> f64 {
    if let Some(start) = start {
        let ms = elapsed_ms(start);
        *slot += ms;
        ms
    } else {
        0.0
    }
}

#[inline]
fn is_stdtypes_ambient_name(name: &str) -> bool {
    matches!(
        name,
        "Void"
            | "Float"
            | "Int"
            | "Single"
            | "Null"
            | "Bool"
            | "Dynamic"
            | "Iterator"
            | "Iterable"
            | "KeyValueIterator"
            | "KeyValueIterable"
            | "ArrayAccess"
    )
}

#[inline]
fn is_stdtypes_ambient_import(path: &str) -> bool {
    is_stdtypes_ambient_name(path)
        || path == "StdTypes"
        || path
            .strip_prefix("StdTypes.")
            .is_some_and(is_stdtypes_ambient_name)
}

/// Root-scope name a manifest-restored type is published under.
///
/// Only a package-less type is ambiently visible by its bare name. `haxe.zip.Entry`
/// is `Entry` only inside a module that imports it, so a packaged type takes its
/// qualified name in the root scope and leaves the bare name free. Publishing the
/// bare name instead makes a user's own `class Entry` collide with the stdlib
/// symbol: pre-registration sees the name taken, skips the user declaration, and
/// the file's type silently resolves to the stdlib one.
#[inline]
fn manifest_root_name(
    package: &[String],
    short_name: InternedString,
    qualified_name: InternedString,
) -> InternedString {
    if package.is_empty() {
        short_name
    } else {
        qualified_name
    }
}

#[inline]
fn haxe_file_source_has_macro_hook(file: &parser::HaxeFile) -> bool {
    let Some(source) = file.input.as_deref() else {
        return false;
    };
    source.contains("macro ")
        || source.contains("macro\t")
        || source.contains("@:build")
        || source.contains("@:autoBuild")
        || source.contains("@:genericBuild")
}

fn collect_ir_value_function_refs(value: &IrValue, out: &mut Vec<IrFunctionId>) {
    match value {
        IrValue::Function(func_id) => out.push(*func_id),
        IrValue::Closure {
            function,
            environment,
        } => {
            out.push(*function);
            collect_ir_value_function_refs(environment, out);
        }
        IrValue::Array(items) | IrValue::Struct(items) => {
            for item in items {
                collect_ir_value_function_refs(item, out);
            }
        }
        _ => {}
    }
}

fn collect_ir_instruction_function_refs(inst: &IrInstruction, out: &mut Vec<IrFunctionId>) {
    match inst {
        IrInstruction::CallDirect { func_id, .. }
        | IrInstruction::FunctionRef { func_id, .. }
        | IrInstruction::MakeClosure { func_id, .. } => out.push(*func_id),
        IrInstruction::Const { value, .. } => collect_ir_value_function_refs(value, out),
        _ => {}
    }
}

fn retain_referenced_stdlib_functions(
    stdlib_mir: &mut IrModule,
    root_names: &BTreeSet<&str>,
) -> usize {
    use std::collections::VecDeque;

    let before = stdlib_mir.functions.len();
    let mut needed: BTreeSet<IrFunctionId> = BTreeSet::new();
    let mut queue = VecDeque::new();

    for (func_id, func) in &stdlib_mir.functions {
        if root_names.contains(func.name.as_str()) {
            needed.insert(*func_id);
            queue.push_back(*func_id);
        }
    }

    while let Some(func_id) = queue.pop_front() {
        let Some(func) = stdlib_mir.functions.get(&func_id) else {
            continue;
        };
        let mut refs = Vec::new();
        for block in func.cfg.blocks.values() {
            for inst in &block.instructions {
                collect_ir_instruction_function_refs(inst, &mut refs);
            }
        }
        for ref_id in refs {
            if stdlib_mir.functions.contains_key(&ref_id) && needed.insert(ref_id) {
                queue.push_back(ref_id);
            }
        }
    }

    stdlib_mir
        .functions
        .retain(|func_id, _| needed.contains(func_id));
    before.saturating_sub(stdlib_mir.functions.len())
}

/// The macro expansions kept so far, by the call they came from.
#[derive(Default)]
struct ExpansionKeys {
    /// How many leading expansions are in `seen`.
    checked: usize,
    seen: BTreeSet<(String, u32, usize, usize, Option<String>)>,
}

/// Represents a complete compilation unit with multiple source files
pub struct CompilationUnit {
    /// Stdlib files (loaded first with haxe.* package)
    pub stdlib_files: Vec<HaxeFile>,

    /// Global import.hx files (loaded after stdlib, before user files)
    pub import_hx_files: Vec<HaxeFile>,

    /// User source files
    pub user_files: Vec<HaxeFile>,

    /// True when stdlib symbols were populated from a BLADE manifest.
    /// In that mode top-level extern-only stdlib imports are already known and
    /// should not be resolved back to source during cold import discovery.
    stdlib_manifest_loaded: bool,
    macro_stdlib_snapshot:
        std::cell::OnceCell<Option<std::sync::Arc<crate::macro_system::ClassRegistry>>>,
    /// The library was loaded from source, so macro declarations come from it.
    macro_stdlib_from_source: bool,
    /// `load_stdlib` was asked for and waits for the program's files, which
    /// decide whether the carried library state applies.
    library_state_pending: bool,
    /// The library came from the carried state, already lowered.
    library_state_loaded: bool,

    /// Short name → symbol for manifest types published under their qualified
    /// name. A manifest records a field or parameter type as it was written in
    /// source, so `haxe.io.Bytes` may appear as bare `Bytes`; resolving those
    /// signatures needs a short-name route, and keeping it here instead of in
    /// the root scope leaves the bare name free for a user declaration.
    manifest_types_by_short_name: BTreeMap<InternedString, SymbolId>,

    /// Type parameters of the manifest type whose members are being registered.
    /// A signature naming `T` means that type's parameter, not a global type,
    /// and member registration goes through `parse_type_string`, which has no
    /// other way to see the enclosing declaration.
    manifest_type_params: BTreeMap<String, TypeId>,

    /// Macro expansion origins (for IDE hints showing expanded results)
    pub macro_diagnostics: Vec<crate::macro_system::MacroDiagnostic>,
    /// Latest macro diagnostics from each source's lowering attempt.
    file_macro_diagnostics: BTreeMap<PathBuf, Vec<crate::macro_system::MacroDiagnostic>>,
    pub macro_expansions: Vec<crate::macro_system::expander::ExpansionOrigin>,
    /// The expansions already kept once, so a retry's repeats are found without
    /// reading the rest again.
    expansion_keys: ExpansionKeys,
    /// Where each resolved name in a compiled file sits, and what it names.
    pub symbol_references: Vec<crate::tast::references::SymbolReference>,
    /// Errors held back until the end of `lower_to_tast`, for files whose
    /// lowering went on past them (`continue_after_macro_errors`).
    deferred_errors: Vec<CompilationError>,
    /// Function symbols by qualified name, while a BLADE manifest loads.
    blade_functions: Option<std::collections::HashMap<crate::tast::InternedString, SymbolId>>,
    /// Macro-time statics for the whole compile. Modules expand in compile
    /// order (dependencies first), so shared values are deterministic.
    pub(crate) macro_statics: crate::macro_system::class_registry::MacroStatics,
    pub macro_dependencies: crate::macro_system::dependencies::Dependencies,
    pub(crate) macro_resources: crate::macro_system::assets::Resources,
    /// `onAfterTyping`/`onGenerate` callbacks registered by expanded macros.
    pub(crate) macro_hooks: Vec<(String, crate::macro_system::MacroValue)>,
    pub(crate) global_metadata: Vec<crate::macro_system::compiler_api::GlobalMetadata>,
    pub(crate) initialization_macro_files: Vec<parser::HaxeFile>,
    pub(crate) macro_modules: initialization_macros::MacroModules,
    /// Files re-parsed as macro code sees them, by file name.
    macro_views: RefCell<BTreeMap<String, sources::MacroView>>,
    /// The macro statics each file's first expansion changed, as they were
    /// before it and as it left them. A file expanded again (the entry file
    /// also reached as an import) puts the first back, then the second, so
    /// its macros take effect once and what other files left stays.
    pub(crate) macro_state_by_file: std::collections::BTreeMap<
        String,
        (
            std::collections::BTreeMap<String, crate::macro_system::MacroValue>,
            std::collections::BTreeMap<String, crate::macro_system::MacroValue>,
        ),
    >,
    /// The hooks each file's first expansion registered.
    macro_hooks_by_file:
        std::collections::BTreeMap<String, Vec<(String, crate::macro_system::MacroValue)>>,

    /// Shared string interner
    pub string_interner: StringInterner,

    /// Symbol table (shared across all files)
    pub symbol_table: SymbolTable,

    /// Type table (shared across all files)
    pub type_table: Rc<RefCell<TypeTable>>,

    /// Scope tree (shared across all files)
    pub scope_tree: ScopeTree,

    /// Namespace resolver
    pub namespace_resolver: NamespaceResolver,

    /// Import resolver
    pub import_resolver: ImportResolver,

    /// Configuration
    pub config: CompilationConfig,
    editor_preview: bool,

    /// Cache of types that failed to load on-demand (to avoid repeated attempts)
    pub failed_type_loads: BTreeSet<String>,

    /// Declared static-method signatures of every parsed class/abstract,
    /// shared into each per-file AstLowering so a call site can type a
    /// not-yet-lowered class's static from its declaration (no decay).
    static_sig_index: Rc<RefCell<crate::tast::sig_index::StaticSigIndex>>,

    /// Imports whose declarations import discovery already fed to
    /// `static_sig_index`.
    discovery_indexed: BTreeSet<PathBuf>,

    /// Cached modules decoded ahead of use, by source path.
    prefetched_blades: RefCell<BTreeMap<String, artifact_cache::DecodedBlade>>,
    /// Artifacts this unit wrote, so a compile that is repeated can drop them.
    saved_blades: RefCell<Vec<PathBuf>>,

    /// Cache of files that have been successfully compiled (to avoid redundant recompilation)
    /// Maps filename to the TypedFile result
    compiled_files: BTreeMap<PathBuf, TypedFile>,
    /// Entry and settled import attempts in a source-validated editor graph.
    editor_entry: Option<PathBuf>,
    settled_editor_imports: BTreeSet<PathBuf>,
    /// Imports lowered from their declarations alone, which bodies are missing from.
    declaration_imports: BTreeSet<PathBuf>,
    /// Imports that were lowered from their declarations alone and are read whole now.
    completed_imports: BTreeSet<PathBuf>,
    /// The imports read without bodies when the last scan for macro calls found none to read whole.
    scanned_declarations: BTreeSet<PathBuf>,
    /// Imports whose deferred build macros were left unrun, with the classes
    /// those would build.
    lazy_builds: BTreeMap<PathBuf, BTreeSet<String>>,
    /// Imports whose builds were asked for, and which compile with them.
    demanded_builds: BTreeSet<PathBuf>,
    /// The modules the last lowering of a unit file found missing, all of them.
    missing_modules: Vec<String>,

    /// Internal compilation pipeline (delegates to HaxeCompilationPipeline)
    pipeline: HaxeCompilationPipeline,

    /// MIR modules generated during compilation (collected from pipeline results)
    mir_modules: Vec<std::sync::Arc<crate::ir::IrModule>>,

    /// MIR modules from on-demand imported stdlib files (e.g., BalancedTree.hx).
    /// These are merged into the user module during stdlib renumbering rather than
    /// being stored as separate modules, because their function IDs would collide.
    import_mir_modules: Vec<crate::ir::IrModule>,

    /// Id base of the next import module; each takes as many
    /// `IMPORT_STRIDE` blocks as its ids need.
    next_import_base: u32,

    /// Function IDs from import modules that correspond to source-level declarations
    /// (class methods, constructors, top-level functions — NOT generated MIR wrappers).
    /// These must be protected from stdlib merge name collisions.
    import_own_func_ids: std::collections::BTreeSet<crate::ir::IrFunctionId>,

    /// Stdlib typed files loaded on-demand (typedefs, etc. that need to be in HIR)
    loaded_stdlib_typed_files: Vec<TypedFile>,

    /// Raw ASTs of files loaded via import resolution (stdlib and user-package imports).
    /// Used for cross-file macro discovery — when a file is expanded, macros defined
    /// in its imports (e.g., `import tink.Json`) must be registered first. The compiled
    /// `TypedFile` form isn't usable here; macro expansion runs before TAST lowering.
    loaded_import_haxe_files: Vec<HaxeFile>,

    /// The class paths a macro host's source names, by file. Read again when
    /// imports load.
    macro_named: RefCell<BTreeMap<String, Arc<Vec<String>>>>,

    /// Monotonic file_id counter handed out to each compiled file in
    /// arrival order so per-statement spans can identify their source.
    /// Previously `compile_file_with_shared_state_ex_with_parsed`
    /// hardcoded `FileId::new(0)` for EVERY file, causing every
    /// TypedExpression / TypedStatement span in imported nue/* modules
    /// to carry file_id=0 — the root of bugs_diagnostic_span_file_id_always_zero.
    /// Bumped each time a file enters the lowering pass; mirrored into the
    /// span_converter via initialize_span_converter_with_filename.
    next_file_id: u32,

    /// Maps absolute (or as-provided) source file path → assigned
    /// file_id so the same file imported via multiple paths still
    /// resolves to the same compilation-level identity. Keyed by the
    /// filename string that was passed to compile_file_with_shared_state_ex.
    file_id_by_filename: BTreeMap<String, u32>,

    /// Per-file source bytes captured at the moment the file entered
    /// the lowering pipeline. The renderer in `build_full_source_map`
    /// uses THIS exact bytes blob for ariadne so byte_offsets stored
    /// on diagnostic spans (computed against the same bytes) resolve
    /// to the right line/column. Falling back to a fresh disk read
    /// can drift by a line or two on files whose on-disk version
    /// changed between lowering and rendering, or whose in-memory
    /// version diverged via macro expansion / line-ending
    /// normalisation.
    file_source_by_filename: BTreeMap<String, String>,

    /// Diagnostics collected during compilation (warnings, non-exhaustive switches, etc.)
    /// These are printed during compilation AND stored here for cache replay.
    pub collected_diagnostics: Vec<diagnostics::Diagnostic>,

    /// Accumulated class_fields from all compiled files.
    /// Allows cross-file static field access (e.g., BufferUsage.VERTEX from imported GraphicsTypes.hx).
    global_class_fields: BTreeMap<
        crate::tast::SymbolId,
        Vec<(crate::tast::InternedString, crate::tast::SymbolId, bool)>,
    >,
    /// Files whose last compile attempt failed; their retry reuses its symbols.
    failed_attempts: BTreeSet<String>,
    /// Classes declared by those files.
    incomplete_classes: BTreeSet<crate::tast::SymbolId>,

    /// Mapping from HIR function symbols to MIR function IDs for stdlib functions
    /// This allows user code to call pure Haxe stdlib functions (like StringTools)
    stdlib_function_map: BTreeMap<crate::tast::SymbolId, crate::ir::IrFunctionId>,

    /// Name-based mapping from qualified function names to MIR function IDs
    /// This is used for cross-file lookups where SymbolIds differ between compilation units
    /// e.g., "StringTools.startsWith" -> IrFunctionId(N)
    stdlib_function_name_map: BTreeMap<String, crate::ir::IrFunctionId>,

    /// Accumulated field index map from imported files (SymbolId -> (TypeId, field_index))
    /// Passed to user file's MIR lowering so it can resolve field access on imported classes
    import_field_index_map: BTreeMap<crate::tast::SymbolId, (crate::tast::TypeId, u32)>,

    /// Last-attempt import-compile errors per module name. try_compile_import runs
    /// once per retry pass, so its errors must NOT be printed inline (that
    /// over-reports transient ordering failures a later pass resolves). They are
    /// stashed here and only the genuine FINAL survivors are surfaced after the
    /// retry loop converges.
    last_import_errors: BTreeMap<String, Vec<String>>,
    /// The macro errors among them for modules outside the standard library;
    /// a module that still fails with one fails the build.
    last_import_macro_errors: BTreeMap<String, Vec<CompilationError>>,

    /// Accumulated field class names from imported files (SymbolId -> qualified class name)
    /// Used by BLADE cache to serialize field entries with correct class names
    import_field_class_names: BTreeMap<crate::tast::SymbolId, String>,
    import_param_defaults: crate::ir::mir::ParamDefaults,
    /// Every compiled abstract's `@:from`/`@:to` rules, for later modules.
    import_abstract_cast_rules: crate::ir::mir::AbstractCastRules,

    /// Accumulated property access map from imported files
    import_property_access_map: BTreeMap<crate::tast::SymbolId, crate::tast::PropertyAccessInfo>,

    /// Accumulated constructor name map from imported files (class name -> constructor IrFunctionId)
    /// Passed to user file's MIR lowering so it can resolve `new ClassName()` for imported classes
    import_constructor_name_map: BTreeMap<String, crate::ir::IrFunctionId>,

    /// Per-parameter qualified type names for imported functions, keyed by
    /// renumbered IrFunctionId. Recovers HIR-level info that MIR alone
    /// erases (Class and Interface both become `Ptr(Void)`), so the user
    /// file's `maybe_materialize_for_call` Path 3 can decide whether to
    /// wrap a class arg in an interface fat pointer when calling an
    /// imported constructor. None entries mean the slot isn't a
    /// class/interface (primitive, anonymous, etc.).
    import_function_param_iface_names: BTreeMap<crate::ir::IrFunctionId, Vec<Option<String>>>,

    /// Accumulated constructor arity for imported functions, keyed by the
    /// renumbered MIR function id. Kept incrementally so each import/user MIR
    /// lowering does not rescan every previously lowered import module.
    import_constructor_param_counts: BTreeMap<crate::ir::IrFunctionId, usize>,

    /// Accumulated lowered parameter types for imported functions, keyed by the
    /// renumbered MIR function id. Used for optional/default argument fill and
    /// kept incrementally to avoid O(imports^2) MIR-prep work.
    import_function_param_types: BTreeMap<crate::ir::IrFunctionId, Vec<crate::ir::IrType>>,

    /// Accumulated imported globals keyed by qualified name.
    import_external_globals: BTreeMap<String, (crate::ir::IrGlobalId, crate::ir::IrType)>,

    /// The import loop's last pass over modules waiting on each other's statics: a static of a
    /// module not lowered yet is read through a forward global (see `fixup_forward_globals`).
    pub(crate) forward_statics: bool,

    /// Accumulated class allocation sizes from imported files (SymbolId -> byte size).
    /// Keyed by the class declaration's SymbolId — stable across module contexts,
    /// unlike TypeIds. Passed to user file's MIR lowering so it knows how much
    /// memory to allocate for imported classes.
    import_class_alloc_sizes: BTreeMap<crate::tast::SymbolId, u64>,

    /// Name-keyed class allocation sizes (class_name → bytes).
    /// Stable across compilation contexts where TypeIds differ.
    import_class_alloc_sizes_by_name: BTreeMap<String, u64>,

    /// Accumulated class TypeId → SymbolId mapping from imported files.
    /// Used for field disambiguation when multiple classes share the same field name.
    import_class_type_to_symbol: BTreeMap<crate::tast::TypeId, crate::tast::SymbolId>,

    /// Accumulated class method symbols from imported files
    /// Passed to user file's MIR lowering for iterator protocol resolution
    import_class_method_symbols:
        BTreeMap<(crate::tast::SymbolId, crate::tast::InternedString), crate::tast::SymbolId>,

    /// Accumulated interface metadata from imported files. Cross-file
    /// interface dispatch (`var t:Iface = new Class(); t.method()` in a
    /// file that imports `Iface`) requires this — otherwise the
    /// per-file `HirToMirContext` starts empty and method lookup
    /// silently falls through, dropping the call expression.
    import_interface_method_names:
        BTreeMap<crate::tast::SymbolId, Vec<crate::tast::InternedString>>,
    import_interface_method_return_types:
        BTreeMap<(crate::tast::SymbolId, crate::tast::InternedString), crate::tast::TypeId>,
    import_interface_extends: BTreeMap<crate::tast::SymbolId, Vec<crate::tast::SymbolId>>,
    import_interface_vtables:
        BTreeMap<(crate::tast::SymbolId, crate::tast::SymbolId), Vec<crate::tast::SymbolId>>,

    /// Compiler plugin registry (builtin + HDLL plugins)
    compiler_plugin_registry: CompilerPluginRegistry,

    /// Function pointers collected from loaded HDLL plugins for JIT linking
    hdll_symbols: Vec<(String, *const u8)>,

    /// Set of already-loaded HDLL library names to avoid duplicate loading
    loaded_hdlls: BTreeSet<String>,

    /// Global inline var constants (name-keyed: "ClassName.fieldName" → value).
    /// Populated from both fresh compilation and BLADE cache restore.
    /// Passed to HIR lowering for cross-file static inline var resolution.
    global_inline_vars: BTreeMap<String, crate::ir::blade::BladeInlineValue>,

    /// Type info extracted from the last compiled file (for BLADE cache save)
    last_compiled_type_info: Option<BladeTypeInfo>,

    /// MIR cross-reference maps from the last compiled file (for BLADE cache save)
    last_compiled_cached_maps: Option<BladeCachedMaps>,

    /// Source-level function IDs from the last compiled file (methods + constructors).
    /// Used by try_compile_import to track which functions in import modules are
    /// genuine declarations vs generated MIR wrappers.
    last_compiled_own_func_ids: Option<std::collections::BTreeSet<crate::ir::IrFunctionId>>,

    /// Cached stdlib MIR module (built once, cloned for each user file merge)
    cached_stdlib_mir: Option<crate::ir::IrModule>,

    /// Map from extern function symbol name → JS module name.
    /// Populated by register_extern_methods_from_typed_file for @:jsImport classes.
    /// Used by WASM backend to import from correct JS module instead of "rayzor".
    pub extern_js_module_map: BTreeMap<String, String>,

    /// Map from qualified Haxe method name (e.g. "rayzor.gpu.Surface.getFormat")
    /// to native symbol name (e.g. "rayzor_gpu_gfx_surface_get_format").
    /// Used by WASM backend to resolve stub wrapper functions to their imports.
    pub qualified_method_map: BTreeMap<String, String>,

    /// Last `lower_to_tast` timing breakdown. This is deliberately coarse enough
    /// to stay cheap, but detailed enough to keep "typecheck" from hiding HIR,
    /// MIR, merge, and macro-expansion work.
    typecheck_timings: TypecheckStageTimings,
}

/// Configuration for compilation
#[derive(Clone)]
pub struct CompilationConfig {
    /// Paths to search for standard library files
    pub stdlib_paths: Vec<PathBuf>,

    /// Default stdlib imports to load
    pub default_stdlib_imports: Vec<String>,

    /// Whether to load stdlib
    pub load_stdlib: bool,

    /// Root package for stdlib (e.g., "haxe")
    pub stdlib_root_package: Option<String>,

    /// Global import.hx files to process (loaded before user files, after stdlib)
    pub global_import_hx_files: Vec<PathBuf>,

    /// Enable incremental compilation with BLADE cache
    pub enable_cache: bool,

    /// Directory for BLADE cache files
    pub cache_dir: Option<PathBuf>,

    /// Lazy stdlib loading - skip upfront symbol registration for faster cold start
    /// When enabled, stdlib symbols are loaded on-demand when first referenced
    /// This trades first-access latency for faster initial startup
    pub lazy_stdlib: bool,

    /// Pipeline configuration for analysis and optimization
    pub pipeline_config: PipelineConfig,

    /// Directories to search for .hdll files (referenced by @:hlNative metadata)
    pub hdll_search_paths: Vec<PathBuf>,

    /// Whether to emit safety warnings (use-after-move, etc.)
    pub emit_safety_warnings: bool,

    /// Record where each resolved name sits in non-stdlib files
    /// (`CompilationUnit::symbol_references`), for editor tooling.
    pub record_references: bool,

    /// Defines seen only by files outside the standard library: a project's
    /// own `-D` flags and its haxe target's, which the stdlib's `#if`
    /// branches must not follow.
    pub user_defines: Vec<String>,

    /// Lower a file whose macros failed instead of stopping at their errors,
    /// which are then returned with the rest. For editors: a failed build
    /// macro leaves its class as written.
    pub continue_after_macro_errors: bool,

    /// Unsaved editor sources, keyed by canonical source path.
    pub source_overrides: std::sync::Arc<BTreeMap<PathBuf, String>>,

    /// Stop each file after type checking: no HIR or MIR. For tools that
    /// read the typed program only.
    pub typecheck_only: bool,

    /// Analyse imports by their declarations: a method with a declared return
    /// type loses its body, and the modules only such bodies name stay
    /// unloaded. For editors; the program is not built.
    pub import_declarations: bool,

    /// Leave the deferred build macros of imports unrun until something needs
    /// the class they build: the open file names it, or a macro looks it up.
    /// The classes the loaded macros name are loaded, and built, before the
    /// open file is typed. For editors; the program is not built.
    pub lazy_import_builds: bool,

    /// Extra preprocessor defines (e.g., "wasm" for WASM target builds).
    /// Added to the default set ("rayzor", "sys").
    pub extra_defines: Vec<String>,

    /// Collect detailed typecheck timing breakdowns. Off by default because the
    /// probes sit on cold-start paths and should only exist during profiling.
    pub profile_typecheck: bool,
    /// Load the carried library state in place of lowering the library, when it
    /// describes this compile. The library is then loaded at the first compile
    /// step rather than by `load_stdlib`.
    pub use_library_state: bool,

    /// Embedded resources (`--resource file@name`) as (name, bytes), listed
    /// by `haxe.Resource`.
    pub resources: std::sync::Arc<Vec<(String, Vec<u8>)>>,
}

mod artifact_cache;
mod config;
mod crossmodule;
mod driver;
mod editor_preview;
mod errors;
mod externs;
mod imports;
mod initialization_macros;
mod library_state;
mod macro_bodies;
mod macro_names;
mod manifest;
mod ownership;
mod runtime_metadata;
mod sources;
mod stdlib_merge;

/// The name of a type parameter a manifest type refers to, if that is all it
/// is — a bare name with no package and no arguments.
fn blade_type_param_name(ty: Option<&bsym::BladeType>) -> Option<&str> {
    match ty? {
        bsym::BladeType::Path {
            package,
            name,
            sub: None,
            params,
        } if package.is_empty() && params.is_empty() => Some(name),
        _ => None,
    }
}

/// What declaring a class from a manifest publishes: enough for any sibling's
/// signature to resolve it, and enough to register its members afterwards
/// without deriving any of it again.
pub(crate) struct DeclaredClass {
    symbol_id: SymbolId,
    class_scope: ScopeId,
    type_params: BTreeMap<String, TypeId>,
}

impl CompilationUnit {
    /// Create a new compilation unit with the given configuration
    pub fn new(config: CompilationConfig) -> Self {
        let string_interner = StringInterner::new();
        let namespace_resolver = NamespaceResolver::new();
        let import_resolver = ImportResolver::new();

        // Create pipeline with config
        let pipeline = HaxeCompilationPipeline::with_config(config.pipeline_config.clone());

        Self {
            stdlib_files: Vec::new(),
            import_hx_files: Vec::new(),
            user_files: Vec::new(),
            stdlib_manifest_loaded: false,
            macro_stdlib_snapshot: Default::default(),
            macro_stdlib_from_source: false,
            library_state_pending: false,
            library_state_loaded: false,
            manifest_types_by_short_name: BTreeMap::new(),
            manifest_type_params: BTreeMap::new(),
            macro_diagnostics: Vec::new(),
            file_macro_diagnostics: BTreeMap::new(),
            macro_expansions: Vec::new(),
            expansion_keys: ExpansionKeys::default(),
            symbol_references: Vec::new(),
            deferred_errors: Vec::new(),
            blade_functions: None,
            macro_statics: Default::default(),
            macro_dependencies: Default::default(),
            macro_resources: crate::macro_system::assets::ResourceStore::configured(
                config.resources.clone(),
            ),
            macro_hooks: Vec::new(),
            global_metadata: Vec::new(),
            initialization_macro_files: Vec::new(),
            macro_modules: Default::default(),
            macro_views: Default::default(),
            macro_state_by_file: std::collections::BTreeMap::new(),
            macro_hooks_by_file: std::collections::BTreeMap::new(),
            string_interner,
            symbol_table: SymbolTable::new(),
            type_table: Rc::new(RefCell::new(TypeTable::new())),
            scope_tree: ScopeTree::new(ScopeId::from_raw(0)),
            namespace_resolver,
            import_resolver,
            config,
            editor_preview: false,
            failed_type_loads: BTreeSet::new(),
            static_sig_index: Rc::new(RefCell::new(
                crate::tast::sig_index::StaticSigIndex::default(),
            )),
            discovery_indexed: BTreeSet::new(),
            prefetched_blades: RefCell::new(BTreeMap::new()),
            saved_blades: RefCell::new(Vec::new()),
            compiled_files: BTreeMap::new(),
            editor_entry: None,
            settled_editor_imports: BTreeSet::new(),
            declaration_imports: BTreeSet::new(),
            completed_imports: BTreeSet::new(),
            scanned_declarations: BTreeSet::new(),
            lazy_builds: BTreeMap::new(),
            demanded_builds: BTreeSet::new(),
            missing_modules: Vec::new(),
            pipeline,
            mir_modules: Vec::new(),
            import_mir_modules: Vec::new(),
            next_import_base: crate::ir::init_order::IMPORT_BASE,
            import_own_func_ids: std::collections::BTreeSet::new(),
            loaded_stdlib_typed_files: Vec::new(),
            loaded_import_haxe_files: Vec::new(),
            macro_named: RefCell::new(BTreeMap::new()),
            next_file_id: 0,
            file_id_by_filename: BTreeMap::new(),
            file_source_by_filename: BTreeMap::new(),
            collected_diagnostics: Vec::new(),
            global_class_fields: BTreeMap::new(),
            failed_attempts: BTreeSet::new(),
            incomplete_classes: BTreeSet::new(),
            stdlib_function_map: BTreeMap::new(),
            stdlib_function_name_map: BTreeMap::new(),
            import_field_index_map: BTreeMap::new(),
            last_import_errors: BTreeMap::new(),
            last_import_macro_errors: BTreeMap::new(),
            import_field_class_names: BTreeMap::new(),
            import_param_defaults: BTreeMap::new(),
            import_abstract_cast_rules: Default::default(),
            import_property_access_map: BTreeMap::new(),
            import_constructor_name_map: BTreeMap::new(),
            import_function_param_iface_names: BTreeMap::new(),
            import_constructor_param_counts: BTreeMap::new(),
            import_function_param_types: BTreeMap::new(),
            import_external_globals: BTreeMap::new(),
            forward_statics: false,
            import_class_alloc_sizes: BTreeMap::new(),
            import_class_alloc_sizes_by_name: BTreeMap::new(),
            import_class_type_to_symbol: BTreeMap::new(),
            import_class_method_symbols: BTreeMap::new(),
            import_interface_method_names: BTreeMap::new(),
            import_interface_method_return_types: BTreeMap::new(),
            import_interface_extends: BTreeMap::new(),
            import_interface_vtables: BTreeMap::new(),
            compiler_plugin_registry: CompilerPluginRegistry::new(),
            hdll_symbols: Vec::new(),
            loaded_hdlls: BTreeSet::new(),
            global_inline_vars: BTreeMap::new(),
            last_compiled_type_info: None,
            last_compiled_cached_maps: None,
            last_compiled_own_func_ids: None,
            cached_stdlib_mir: None,
            extern_js_module_map: BTreeMap::new(),
            qualified_method_map: BTreeMap::new(),
            typecheck_timings: TypecheckStageTimings::default(),
        }
    }

    /// Build the preprocessor config with extra_defines from compilation config.
    /// All file parsing should use this to ensure #if wasm etc. work consistently.
    fn preprocessor_config(&self) -> parser::preprocessor::PreprocessorConfig {
        let mut config = parser::preprocessor::PreprocessorConfig::default();
        // rayzor is a native/JIT target — masquerade as Haxe's `eval` (macro
        // interpreter) target for stdlib conditional compilation. `eval` is the
        // closest existing Haxe target to rayzor's model, and selecting it makes
        // the stdlib pick its native extern branches (`#if (flash||cpp||eval)`,
        // `#if (neko||eval)`) while skipping the JS/Flash dynamic-init branches
        // (`#if !eval`). Without it, e.g. Math.hx compiles its
        // `Math.NaN = Number["NaN"]` JS bootstrap, which references the JS global
        // `Number` and fails ("Cannot find name 'Number'") — Math then never
        // registers, starving FPHelper/Int32/StringTools and any imported module
        // that reads Math.POSITIVE_INFINITY or calls StringTools.*.
        if std::env::var_os("RAYZOR_NO_EVAL_DEFINE").is_none() {
            config.defines.insert("eval".to_string());
        }
        // Every Haxe target also defines its own name (`#if js`, `#if cpp`, …).
        // rayzor is not `eval` — the masquerade above only picks stdlib branches
        // — so stdlib and user code need a way to say "this is rayzor
        // specifically", e.g. `Single`, which the shared `#if` guards otherwise
        // exclude because rayzor is in none of their target lists.
        config.defines.insert("rayzor".to_string());
        config.add_defines(&self.config.extra_defines);
        config
    }

    /// The preprocessor config for `filename`: [`Self::preprocessor_config`],
    /// plus `user_defines` unless the file belongs to the standard library.
    pub(crate) fn preprocessor_config_for(
        &self,
        filename: &str,
    ) -> parser::preprocessor::PreprocessorConfig {
        let mut config = self.preprocessor_config();
        let stdlib = self.is_stdlib_source(filename)
            || filename.contains("haxe-std/")
            || filename.contains("haxe-std\\");
        if !stdlib {
            config.add_defines(&self.config.user_defines);
        }
        config
    }

    /// Get the MIR modules that were generated during compilation.
    /// Returns a vector of MIR modules corresponding to the compiled files.
    pub fn get_mir_modules(&self) -> Vec<std::sync::Arc<crate::ir::IrModule>> {
        self.mir_modules.clone()
    }

    /// Moves the MIR modules out, cloning only a module something else
    /// still shares.
    pub fn take_mir_modules(&mut self) -> Vec<crate::ir::IrModule> {
        std::mem::take(&mut self.mir_modules)
            .into_iter()
            .map(|module| std::sync::Arc::try_unwrap(module).unwrap_or_else(|m| (*m).clone()))
            .collect()
    }

    /// Finalize cross-module MIR references after all imports and user files
    /// have been lowered. Artifact builders such as AOT clone MIR directly
    /// after `lower_to_tast()`, so they need the same coherency pass that the
    /// interactive compile path runs before codegen.
    pub fn finalize_mir_references(&mut self) {
        self.fixup_stale_cross_module_refs();
        self.fixup_stale_constructor_ids();
        self.fixup_stale_method_ids();
    }

    /// Get the stdlib typed files that were loaded during compilation
    /// Returns a reference to the vector of TypedFiles from stdlib loading
    pub fn get_stdlib_typed_files(&self) -> &[TypedFile] {
        &self.loaded_stdlib_typed_files
    }
}

/// Cache statistics
#[derive(Debug, Default)]
pub struct CacheStats {
    pub cached_modules: usize,
    pub total_size_bytes: u64,
}

impl CacheStats {
    pub fn total_size_mb(&self) -> f64 {
        self.total_size_bytes as f64 / (1024.0 * 1024.0)
    }
}

/// Collect qualified type references from a parsed AST.
/// Walks all type declarations and their type references, collecting any
/// TypePath with a non-empty package as an implicit import.
/// For example, `new haxe.ds.BalancedTree<Int, String>()` yields "haxe.ds.BalancedTree".
fn collect_qualified_type_refs_from_ast(ast: &parser::HaxeFile, out: &mut Vec<String>) {
    use parser::haxe_ast::{BlockElement, ClassFieldKind, Expr, ExprKind, Type, TypeDeclaration};
    use std::collections::BTreeSet;

    let mut seen = BTreeSet::new();

    fn collect_from_type(ty: &Type, seen: &mut BTreeSet<String>, out: &mut Vec<String>) {
        match ty {
            Type::Path { path, params, .. } => {
                if !path.package.is_empty() {
                    let qualified = format!("{}.{}", path.package.join("."), path.name);
                    if seen.insert(qualified.clone()) {
                        out.push(qualified);
                    }
                }
                for p in params {
                    collect_from_type(p, seen, out);
                }
            }
            Type::Function { params, ret, .. } => {
                for p in params {
                    collect_from_type(p, seen, out);
                }
                collect_from_type(ret, seen, out);
            }
            Type::Optional { inner, .. }
            | Type::Parenthesis { inner, .. }
            | Type::Named { inner, .. } => {
                collect_from_type(inner, seen, out);
            }
            Type::Intersection { left, right, .. } => {
                collect_from_type(left, seen, out);
                collect_from_type(right, seen, out);
            }
            Type::Anonymous { fields, .. } => {
                for f in fields {
                    collect_from_type(&f.type_hint, seen, out);
                }
            }
            Type::Wildcard { .. } => {}
            Type::Const { .. } => {}
        }
    }

    fn collect_from_expr(expr: &Expr, seen: &mut BTreeSet<String>, out: &mut Vec<String>) {
        match &expr.kind {
            ExprKind::New {
                type_path,
                params,
                args,
            } => {
                if !type_path.package.is_empty() {
                    let qualified = format!("{}.{}", type_path.package.join("."), type_path.name);
                    if seen.insert(qualified.clone()) {
                        out.push(qualified);
                    }
                }
                for p in params {
                    collect_from_type(p, seen, out);
                }
                for a in args {
                    collect_from_expr(a, seen, out);
                }
            }
            ExprKind::Block(elements) => {
                for elem in elements {
                    if let BlockElement::Expr(e) = elem {
                        collect_from_expr(e, seen, out);
                    }
                }
            }
            ExprKind::Var {
                type_hint, expr, ..
            }
            | ExprKind::Final {
                type_hint, expr, ..
            } => {
                if let Some(ty) = type_hint {
                    collect_from_type(ty, seen, out);
                }
                if let Some(init) = expr {
                    collect_from_expr(init, seen, out);
                }
            }
            ExprKind::Call { expr: callee, args } => {
                collect_from_expr(callee, seen, out);
                for a in args {
                    collect_from_expr(a, seen, out);
                }
            }
            ExprKind::Field {
                expr: obj, field, ..
            } => {
                // Try to extract qualified type reference from field chains like
                // `rayzor.concurrent.Thread.spawn()` → import "rayzor.concurrent.Thread"
                // Walk the chain collecting segments; if the base is a lowercase ident
                // (package root), reconstruct the qualified path up to the last
                // capitalized segment (class name).
                let mut segments = vec![field.as_str()];
                let mut cur = obj.as_ref();
                loop {
                    match &cur.kind {
                        ExprKind::Field {
                            expr: inner,
                            field: seg,
                            ..
                        } => {
                            segments.push(seg.as_str());
                            cur = inner.as_ref();
                        }
                        ExprKind::Ident(name) => {
                            segments.push(name.as_str());
                            break;
                        }
                        _ => break,
                    }
                }
                segments.reverse();
                // Need at least 3 segments: package.Class.method
                // Find the last capitalized segment (class name)
                if segments.len() >= 3 {
                    if let Some(class_idx) = segments
                        .iter()
                        .rposition(|s| s.chars().next().map_or(false, |c| c.is_uppercase()))
                    {
                        // Everything before and including class_idx is the qualified type
                        if class_idx >= 1 {
                            let qualified = segments[..=class_idx].join(".");
                            if seen.insert(qualified.clone()) {
                                out.push(qualified);
                            }
                        }
                    }
                }
                collect_from_expr(obj, seen, out);
            }
            ExprKind::If {
                cond,
                then_branch,
                else_branch,
            } => {
                collect_from_expr(cond, seen, out);
                collect_from_expr(then_branch, seen, out);
                if let Some(e) = else_branch {
                    collect_from_expr(e, seen, out);
                }
            }
            ExprKind::Return(Some(e)) => collect_from_expr(e, seen, out),
            ExprKind::Binary { left, op, right } => {
                // `a...b` used as a value lowers to `new IntIterator(a, b)`.
                if matches!(op, parser::haxe_ast::BinaryOp::Range)
                    && seen.insert("IntIterator".to_string())
                {
                    out.push("IntIterator".to_string());
                }
                collect_from_expr(left, seen, out);
                collect_from_expr(right, seen, out);
            }
            ExprKind::Unary { expr: e, .. } => {
                collect_from_expr(e, seen, out);
            }
            ExprKind::Assign { left, right, .. } => {
                collect_from_expr(left, seen, out);
                collect_from_expr(right, seen, out);
            }
            ExprKind::While { cond, body, .. } | ExprKind::DoWhile { body, cond } => {
                collect_from_expr(cond, seen, out);
                collect_from_expr(body, seen, out);
            }
            ExprKind::For { iter, body, .. } => {
                collect_from_expr(iter, seen, out);
                collect_from_expr(body, seen, out);
            }
            ExprKind::Switch {
                expr: subject,
                cases,
                default,
            } => {
                collect_from_expr(subject, seen, out);
                for case in cases {
                    if let Some(guard) = &case.guard {
                        collect_from_expr(guard, seen, out);
                    }
                    collect_from_expr(&case.body, seen, out);
                }
                if let Some(d) = default {
                    collect_from_expr(d, seen, out);
                }
            }
            ExprKind::Try {
                expr: body,
                catches,
                ..
            } => {
                collect_from_expr(body, seen, out);
                for c in catches {
                    collect_from_expr(&c.body, seen, out);
                }
            }
            ExprKind::Cast { expr: e, type_hint } => {
                collect_from_expr(e, seen, out);
                if let Some(ty) = type_hint {
                    collect_from_type(ty, seen, out);
                }
            }
            ExprKind::Array(items) => {
                for item in items {
                    collect_from_expr(item, seen, out);
                }
            }
            ExprKind::Paren(e)
            | ExprKind::Throw(e)
            | ExprKind::Untyped(e)
            | ExprKind::Meta { expr: e, .. } => {
                collect_from_expr(e, seen, out);
            }
            ExprKind::Ternary {
                cond,
                then_expr,
                else_expr,
            } => {
                collect_from_expr(cond, seen, out);
                collect_from_expr(then_expr, seen, out);
                collect_from_expr(else_expr, seen, out);
            }
            ExprKind::Index { expr: e, index } => {
                collect_from_expr(e, seen, out);
                collect_from_expr(index, seen, out);
            }
            ExprKind::TypeCheck { expr: e, type_hint } => {
                collect_from_expr(e, seen, out);
                collect_from_type(type_hint, seen, out);
            }
            _ => {}
        }
    }

    // Walk class field helpers
    fn collect_from_class_field(
        field: &parser::haxe_ast::ClassField,
        seen: &mut BTreeSet<String>,
        out: &mut Vec<String>,
    ) {
        match &field.kind {
            ClassFieldKind::Var {
                type_hint, expr, ..
            }
            | ClassFieldKind::Final {
                type_hint, expr, ..
            } => {
                if let Some(ty) = type_hint {
                    collect_from_type(ty, seen, out);
                }
                if let Some(e) = expr {
                    collect_from_expr(e, seen, out);
                }
            }
            ClassFieldKind::Property {
                type_hint, expr, ..
            } => {
                if let Some(ty) = type_hint {
                    collect_from_type(ty, seen, out);
                }
                if let Some(e) = expr {
                    collect_from_expr(e, seen, out);
                }
            }
            ClassFieldKind::Function(func) => {
                if let Some(ret) = &func.return_type {
                    collect_from_type(ret, seen, out);
                }
                for param in &func.params {
                    if let Some(ty) = &param.type_hint {
                        collect_from_type(ty, seen, out);
                    }
                    if let Some(def) = &param.default_value {
                        collect_from_expr(def, seen, out);
                    }
                }
                if let Some(body) = &func.body {
                    collect_from_expr(body, seen, out);
                }
            }
        }
    }

    // Walk all type declarations
    for decl in &ast.declarations {
        match decl {
            TypeDeclaration::Class(class) => {
                if let Some(extends) = &class.extends {
                    collect_from_type(extends, &mut seen, out);
                }
                for iface in &class.implements {
                    collect_from_type(iface, &mut seen, out);
                }
                for field in &class.fields {
                    collect_from_class_field(field, &mut seen, out);
                }
            }
            TypeDeclaration::Enum(en) => {
                for variant in &en.constructors {
                    for param in &variant.params {
                        if let Some(ty) = &param.type_hint {
                            collect_from_type(ty, &mut seen, out);
                        }
                    }
                }
            }
            TypeDeclaration::Typedef(td) => {
                collect_from_type(&td.type_def, &mut seen, out);
            }
            TypeDeclaration::Abstract(ab) => {
                if let Some(ty) = &ab.underlying {
                    collect_from_type(ty, &mut seen, out);
                }
                for field in &ab.fields {
                    collect_from_class_field(field, &mut seen, out);
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn class_registration_does_not_reuse_an_enum_constructor() {
        use crate::tast::SymbolKind;

        for enum_first in [true, false] {
            let mut unit = CompilationUnit::new(CompilationConfig::default());
            let declarations = [
                ("Clip.hx", "package drawing; enum Clip { Path(d:String); }"),
                (
                    "Path.hx",
                    "package haxe.io; class Path { public static function extension(path:String):String return path; }",
                ),
            ];
            let order = if enum_first { [0, 1] } else { [1, 0] };
            for index in order {
                let (file, source) = declarations[index];
                unit.pre_register_file_types(file, source).unwrap();
            }
            // Retrying registration must preserve both declarations' identities.
            unit.pre_register_file_types(declarations[1].0, declarations[1].1)
                .unwrap();
            let named: Vec<_> = unit
                .symbol_table
                .all_symbols()
                .filter(|s| unit.string_interner.get(s.name) == Some("Path"))
                .collect();
            let class = named
                .iter()
                .find(|s| s.kind == SymbolKind::Class)
                .expect("Path class");
            let constructor = named
                .iter()
                .find(|s| s.kind == SymbolKind::EnumVariant)
                .expect("Path constructor");
            assert_ne!(class.id, constructor.id);
            assert_eq!(
                unit.string_interner.get(class.qualified_name.unwrap()),
                Some("haxe.io.Path")
            );
            assert_ne!(
                constructor
                    .qualified_name
                    .and_then(|n| unit.string_interner.get(n)),
                Some("haxe.io.Path")
            );
            assert_eq!(
                named.iter().filter(|s| s.kind == SymbolKind::Class).count(),
                1
            );
        }
    }

    #[test]
    fn manifest_method_parameters_shadow_class_parameters() {
        let mut unit = CompilationUnit::new(CompilationConfig::default());
        let ast = unit
            .parse_file(
                "Holder.hx",
                "class Holder<T> { public static function identity<T>(value:T):T return value; public function get():T return null; }",
            )
            .unwrap();
        let info = bsym::extract_type_info_from_ast(&ast);
        let classes = unit.register_symbols_from_type_info(&info);
        let (_, _, scope) = classes["Holder"];
        let signature = |name: &str| {
            let method = unit.symbol_table.find_symbols(|symbol| {
                symbol.scope_id == scope && unit.string_interner.get(symbol.name) == Some(name)
            })[0];
            unit.type_table
                .borrow()
                .get(method.type_id)
                .unwrap()
                .kind
                .clone()
        };
        let TypeKind::Function {
            params,
            return_type,
            ..
        } = signature("identity")
        else {
            panic!("identity signature");
        };
        assert_eq!(params, vec![return_type]);
        assert!(matches!(
            unit.type_table.borrow().get(return_type).unwrap().kind,
            TypeKind::TypeParameter { .. }
        ));
        let TypeKind::Function {
            return_type: class_param,
            ..
        } = signature("get")
        else {
            panic!("get signature");
        };
        assert_ne!(return_type, class_param);
        assert!(matches!(
            unit.type_table.borrow().get(class_param).unwrap().kind,
            TypeKind::TypeParameter { .. }
        ));
        assert!(unit.manifest_type_params.is_empty());
    }

    #[test]
    fn inferred_class_array_keeps_raw_slots() {
        let source = r#"
    class Body {
        public var x:Float;
        public function new(x:Float) this.x = x;
        public static function make(x:Float):Body return new Body(x);
    }
    class Main {
        var bodies:Array<Body>;
        public function new() bodies = [Body.make(1.0), Body.make(2.0)];
        static function main() {
            var simulation = new Main();
            trace(simulation.bodies[0].x);
        }
    }
    "#;
        let mut unit = CompilationUnit::new(CompilationConfig::default());
        unit.load_stdlib().expect("stdlib");
        unit.add_file(source, "Main.hx").expect("source");
        unit.lower_to_tast().expect("lowering");
        let modules = unit.get_mir_modules();
        let module = modules
            .iter()
            .find(|module| {
                module
                    .functions
                    .values()
                    .any(|function| function.qualified_name.as_deref() == Some("Main.new"))
            })
            .expect("Main constructor is lowered");
        let constructor = module
            .functions
            .values()
            .find(|function| function.qualified_name.as_deref() == Some("Main.new"))
            .unwrap();
        for instruction in constructor
            .cfg
            .blocks
            .values()
            .flat_map(|block| &block.instructions)
        {
            if let crate::ir::IrInstruction::CallDirect { func_id, .. } = instruction {
                let name = module
                    .functions
                    .get(func_id)
                    .map(|callee| callee.name.as_str())
                    .or_else(|| {
                        module
                            .extern_functions
                            .get(func_id)
                            .map(|callee| callee.name.as_str())
                    })
                    .expect("constructor callee is declared");
                assert_ne!(
                    name, "haxe_array_init_element_tag",
                    "concrete class pointers must not be marked as boxed slots"
                );
            }
        }
    }

    #[test]
    fn a_macro_error_in_an_indirect_import_fails_the_build() {
        // Lowering the library recurses further than a test thread's stack holds.
        let test = std::thread::Builder::new().stack_size(64 << 20).spawn(|| {
            let root = std::env::temp_dir().join(format!("rayzor-import-macro-{}", std::process::id()));
            std::fs::create_dir_all(&root).unwrap();
            for (name, source) in [
                (
                    "M.hx",
                    "import haxe.macro.Expr; class M { public static macro function bad():Expr { throw \"boom\"; return macro 1; } }",
                ),
                (
                    "A.hx",
                    "class A { public static function go():Int return M.bad(); }",
                ),
                (
                    "B.hx",
                    "class B { public static function call():Int return A.go() + 1; }",
                ),
            ] {
                std::fs::write(root.join(name), source).unwrap();
            }
            let mut unit = CompilationUnit::new(CompilationConfig::default());
            unit.load_stdlib().expect("stdlib");
            unit.add_source_path(root.clone());
            let main = root.join("Main.hx");
            unit.add_file(
                "class Main { static function main() B.call(); }",
                main.to_str().unwrap(),
            )
            .expect("source");
            let result = unit.lower_to_tast();
            std::fs::remove_dir_all(&root).unwrap();
            let errors = result.expect_err("the macro error stops the build");
            assert!(
                errors
                    .iter()
                    .any(|error| error.message.contains("boom") && error.message.contains("`A`")),
                "{errors:?}"
            );
        });
        test.expect("test thread").join().expect("test body");
    }

    #[test]
    fn a_macro_failing_during_typing_names_the_line_it_failed_on() {
        let test = std::thread::Builder::new().stack_size(64 << 20).spawn(|| {
            let root = std::env::temp_dir().join(format!("rayzor-macro-line-{}", std::process::id()));
            std::fs::create_dir_all(&root).unwrap();
            std::fs::write(
                root.join("M.hx"),
                "import haxe.macro.Context;\nimport haxe.macro.Expr;\nclass M {\n  public static macro function f(e:Expr):Expr {\n    var t = Context.typeof(e);\n    var a:Array<Int> = null;\n    return macro $v{a.length};\n  }\n}\n",
            )
            .unwrap();
            let mut unit = CompilationUnit::new(CompilationConfig::default());
            unit.load_stdlib().expect("stdlib");
            unit.add_source_path(root.clone());
            let main = root.join("Main.hx");
            unit.add_file(
                "class Main { static function main() { var x = 1; M.f(x); } }",
                main.to_str().unwrap(),
            )
            .expect("source");
            let result = unit.lower_to_tast();
            std::fs::remove_dir_all(&root).unwrap();
            let errors = result.expect_err("the macro error stops the build");
            assert!(
                errors.iter().any(|error| error.message.contains("failed during typing")
                    && error.message.contains("M.hx:7")),
                "{errors:?}"
            );
        });
        test.expect("test thread").join().expect("test body");
    }

    #[test]
    fn a_macro_sees_the_members_of_an_anonymous_structure_field() {
        let test = std::thread::Builder::new().stack_size(64 << 20).spawn(|| {
            let root = std::env::temp_dir().join(format!("rayzor-anon-field-{}", std::process::id()));
            std::fs::create_dir_all(&root).unwrap();
            std::fs::write(
                root.join("M.hx"),
                "import haxe.macro.Context;
import haxe.macro.Expr;
import haxe.macro.Type;
using haxe.macro.TypeTools;
using haxe.EnumTools;
class M {
  public static macro function f():Expr {
    var out = [];
    var shape = Context.follow(Context.getType(\"Shape\"));
    out.push(shape.getName() + shape.getIndex());
    switch (Context.follow(Context.getType(\"Shape\")).map(function(t) return t)) {
      case TAnonymous(a): out.push(\"mapped\" + a.get().fields.length);
      default: out.push(\"other\");
    }
    switch (Context.follow(Context.getType(\"Shape\"))) {
      case TAnonymous(a):
        for (f in a.get().fields) {
          var kind = switch (f.kind) { case FVar(_, _): \"var\"; case FMethod(_): \"method\"; };
          out.push(f.name + \":\" + f.isPublic + \":\" + kind + \":\" + f.params.length + \":\" + f.meta.has(\":optional\"));
        }
      default:
    }
    Context.error(out.join(\",\"), Context.currentPos());
    return macro 0;
  }
}
",
            )
            .unwrap();
            let mut unit = CompilationUnit::new(CompilationConfig::default());
            unit.load_stdlib().expect("stdlib");
            unit.add_source_path(root.clone());
            let main = root.join("Main.hx");
            unit.add_file(
                "typedef Shape = { id:Int, ?label:String }\nclass Main { static function main() { M.f(); } }",
                main.to_str().unwrap(),
            )
            .expect("source");
            let result = unit.lower_to_tast();
            std::fs::remove_dir_all(&root).unwrap();
            let errors = result.expect_err("the macro reports what it saw");
            assert!(
                errors
                    .iter()
                    .any(|error| error.message.contains("TAnonymous5,mapped2,id:true:var:0:false,label:true:var:0:true")),
                "{errors:?}"
            );
        });
        test.expect("test thread").join().expect("test body");
    }

    #[test]
    fn a_macro_sees_the_casts_of_an_abstract() {
        let test = std::thread::Builder::new().stack_size(64 << 20).spawn(|| {
            let root = std::env::temp_dir().join(format!("rayzor-abstract-casts-{}", std::process::id()));
            std::fs::create_dir_all(&root).unwrap();
            std::fs::write(
                root.join("M.hx"),
                "import haxe.macro.Context;
import haxe.macro.Expr;
import haxe.macro.Type;
class M {
  public static macro function f():Expr {
    var out = \"\";
    switch (Context.follow(Context.getType(\"Meters\"))) {
      case TAbstract(a, _):
        var abs = a.get();
        out = abs.from.length + \":\" + abs.to.length + \":\" + (abs.from[0].field == null);
      default:
    }
    switch (Context.follow(Context.getType(\"Int\"))) {
      case TAbstract(a, _): out += \":\" + a.get().from.length;
      default:
    }
    Context.error(out, Context.currentPos());
    return macro 0;
  }
}
",
            )
            .unwrap();
            let mut unit = CompilationUnit::new(CompilationConfig::default());
            unit.load_stdlib().expect("stdlib");
            unit.add_source_path(root.clone());
            let main = root.join("Main.hx");
            unit.add_file(
                "abstract Meters(Int) from Int to Int {}\nclass Main { static function main() { M.f(); } }",
                main.to_str().unwrap(),
            )
            .expect("source");
            let result = unit.lower_to_tast();
            std::fs::remove_dir_all(&root).unwrap();
            let errors = result.expect_err("the macro reports what it saw");
            assert!(
                errors.iter().any(|error| error.message.contains("1:1:true:0")),
                "{errors:?}"
            );
        });
        test.expect("test thread").join().expect("test body");
    }

    #[test]
    fn a_class_reference_names_the_declaration_and_keeps_its_arguments() {
        let test = std::thread::Builder::new().stack_size(64 << 20).spawn(|| {
            let root =
                std::env::temp_dir().join(format!("rayzor-class-ref-{}", std::process::id()));
            std::fs::create_dir_all(root.join("pack")).unwrap();
            std::fs::write(
                root.join("pack/Box.hx"),
                "package pack; class Box<T> { public function new() {} }",
            )
            .unwrap();
            std::fs::write(
                root.join("M.hx"),
                "import haxe.macro.Context;
import haxe.macro.Expr;
import haxe.macro.Type;
using haxe.macro.TypeTools;
class M {
  public static macro function f():Expr {
    var out = \"\";
    switch (Context.typeof(macro (null : pack.Box<Int>))) {
      case TInst(c, params):
        out = c.toString() + \":\" + params.length + \":\" + TypeTools.toString(TInst(c, params));
      default:
    }
    Context.error(out, Context.currentPos());
    return macro 0;
  }
}
",
            )
            .unwrap();
            let mut unit = CompilationUnit::new(CompilationConfig::default());
            unit.load_stdlib().expect("stdlib");
            unit.add_source_path(root.clone());
            let main = root.join("Main.hx");
            unit.add_file(
                "class Main { static function main() { M.f(); } }",
                main.to_str().unwrap(),
            )
            .expect("source");
            let result = unit.lower_to_tast();
            std::fs::remove_dir_all(&root).unwrap();
            let errors = result.expect_err("the macro reports what it saw");
            assert!(
                errors
                    .iter()
                    .any(|error| error.message.contains("pack.Box:1:pack.Box<Int>")),
                "{errors:?}"
            );
        });
        test.expect("test thread").join().expect("test body");
    }

    #[test]
    fn a_defined_class_inherits_the_members_of_the_class_it_extends() {
        let test = std::thread::Builder::new().stack_size(64 << 20).spawn(|| {
            let root = std::env::temp_dir().join(format!("rayzor-defined-extends-{}", std::process::id()));
            std::fs::create_dir_all(root.join("gen")).unwrap();
            std::fs::write(
                root.join("gen/Base.hx"),
                "package gen; class Base { public function new() {} public function base():Int return 1; }",
            )
            .unwrap();
            std::fs::write(
                root.join("M.hx"),
                "import haxe.macro.Context;
import haxe.macro.Expr;
class M {
  public static macro function f():Expr {
    Context.defineModule(\"gen.W\", [macro class W extends gen.Base {
      public function new() super();
      public function get():Int return base() + 1;
    }]);
    return macro new gen.W().get();
  }
}
",
            )
            .unwrap();
            let mut unit = CompilationUnit::new(CompilationConfig::default());
            unit.load_stdlib().expect("stdlib");
            unit.add_source_path(root.clone());
            let main = root.join("Main.hx");
            unit.add_file(
                "class Main { static function main() { var x:Int = M.f(); } }",
                main.to_str().unwrap(),
            )
            .expect("source");
            let result = unit.lower_to_tast();
            std::fs::remove_dir_all(&root).unwrap();
            if let Err(errors) = result {
                panic!("{errors:?}");
            }
        });
        test.expect("test thread").join().expect("test body");
    }

    #[test]
    fn a_bodiless_instance_macro_expands_in_the_editor_too() {
        let test = std::thread::Builder::new().stack_size(64 << 20).spawn(|| {
            let root = std::env::temp_dir().join(format!("rayzor-bodiless-editor-{}", std::process::id()));
            std::fs::create_dir_all(root.join("q")).unwrap();
            std::fs::write(
                root.join("q/P.hx"),
                "package q;
class P {
  public var pos:Int = 0;
  public function new() {}
  public macro function bump(ethis, n:Int, twice:Bool = false);
  public function run():Int {
    bump(2);
    this.bump(3, true);
    return pos;
  }
}",
            )
            .unwrap();
            std::fs::write(
                root.join("q/P.macro.hx"),
                "package q;
import haxe.macro.Expr;
class P {
  static function bump(ethis:Expr, n:Int, twice:Bool = false):Expr {
    return macro $ethis.pos += $v{twice ? n * 2 : n};
  }
}",
            )
            .unwrap();
            let mut unit = CompilationUnit::new_editor_preview(CompilationConfig {
                import_declarations: true,
                lazy_import_builds: true,
                ..Default::default()
            });
            unit.load_stdlib().expect("stdlib");
            unit.add_source_path(root.clone());
            let main = root.join("Main.hx");
            let main = main.to_str().unwrap();
            unit.set_editor_entry(main);
            unit.add_file(
                "class Main { static function main() { var p = new q.P(); var a:Int = p.run(); p.bump(10); var b:Int = p.pos; } }",
                main,
            )
            .expect("source");
            unit.lower_to_tast().expect("the program lowers");
            let diagnostics = unit.check_typed_file(main);
            let messages = diagnostics
                .diagnostics
                .iter()
                .map(|d| d.message.clone())
                .collect::<Vec<_>>();
            std::fs::remove_dir_all(&root).unwrap();
            assert!(!diagnostics.has_errors(), "{messages:?}");
        });
        test.expect("test thread").join().expect("test body");
    }

    #[test]
    fn a_macro_sees_that_a_module_private_type_is_private() {
        let test = std::thread::Builder::new().stack_size(64 << 20).spawn(|| {
            let root =
                std::env::temp_dir().join(format!("rayzor-private-type-{}", std::process::id()));
            std::fs::create_dir_all(root.join("p")).unwrap();
            std::fs::write(
                root.join("p/Mod.hx"),
                "package p;
private class Hidden { public function new() {} }
class Mod { public static function make():Hidden return new Hidden(); }",
            )
            .unwrap();
            std::fs::write(
                root.join("M.hx"),
                "import haxe.macro.Context;
import haxe.macro.Expr;
import haxe.macro.Type;
class M {
  public static macro function f():Expr {
    var out = \"\";
    switch (Context.typeof(macro p.Mod.make())) {
      case TInst(c, _): out = \"inst:\" + c.get().isPrivate;
      default: out = \"other\";
    }
    switch (Context.getType(\"p.Mod\")) {
      case TInst(c, _): out += \",class:\" + c.get().isPrivate;
      default:
    }
    Context.error(out, Context.currentPos());
    return macro 0;
  }
}
",
            )
            .unwrap();
            let mut unit = CompilationUnit::new(CompilationConfig::default());
            unit.load_stdlib().expect("stdlib");
            unit.add_source_path(root.clone());
            let main = root.join("Main.hx");
            unit.add_file(
                "class Main { static function main() { M.f(); } }",
                main.to_str().unwrap(),
            )
            .expect("source");
            let result = unit.lower_to_tast();
            std::fs::remove_dir_all(&root).unwrap();
            let errors = result.expect_err("the macro reports what it saw");
            assert!(
                errors
                    .iter()
                    .any(|error| error.message.contains("inst:true,class:false")),
                "{errors:?}"
            );
        });
        test.expect("test thread").join().expect("test body");
    }

    /// The messages of the type errors found in `main` after lowering `source`.
    fn type_errors_of(root: &std::path::Path, source: &str) -> Vec<String> {
        let mut unit = CompilationUnit::new_editor_preview(CompilationConfig {
            import_declarations: true,
            lazy_import_builds: true,
            ..Default::default()
        });
        unit.load_stdlib().expect("stdlib");
        unit.add_source_path(root.to_path_buf());
        let main = root.join("Main.hx");
        let main = main.to_str().unwrap();
        unit.set_editor_entry(main);
        unit.add_file(source, main).expect("source");
        unit.lower_to_tast().expect("the program lowers");
        unit.check_typed_file(main)
            .diagnostics
            .iter()
            .map(|d| d.message.clone())
            .collect()
    }

    #[test]
    fn a_wildcard_import_leaves_the_builtin_types_to_the_builtins() {
        let test = std::thread::Builder::new().stack_size(64 << 20).spawn(|| {
            let root = std::env::temp_dir()
                .join(format!("rayzor-wildcard-builtin-{}", std::process::id()));
            std::fs::create_dir_all(&root).unwrap();
            let errors = type_errors_of(
                &root,
                "import haxe.io.*;
class Holder { public var items = new Array<Int>(); public function new() {} }
class Main {
  static function main() {
    var made = new Array<Int>();
    var same:Array<Int> = made;
    new Holder().items = [];
  }
}",
            );
            std::fs::remove_dir_all(&root).unwrap();
            assert!(errors.is_empty(), "{errors:?}");
        });
        test.expect("test thread").join().expect("test body");
    }

    #[test]
    fn a_comprehension_takes_the_element_type_the_context_expects() {
        let test = std::thread::Builder::new().stack_size(64 << 20).spawn(|| {
            let root = std::env::temp_dir().join(format!(
                "rayzor-comprehension-element-{}",
                std::process::id()
            ));
            std::fs::create_dir_all(&root).unwrap();
            let accepted = type_errors_of(
                &root,
                "class Base { public function new() {} }
class Kid extends Base { public function new() { super(); } }
class Main {
  static function main() {
    var boxes:Array<Base> = [for (i in 0...3) new Kid()];
    var floats:Array<Float> = [for (i in 0...3) i];
  }
}",
            );
            let rejected = type_errors_of(
                &root,
                "class Main {
  static function main() {
    var names:Array<String> = [for (i in 0...3) i];
  }
}",
            );
            std::fs::remove_dir_all(&root).unwrap();
            assert!(accepted.is_empty(), "{accepted:?}");
            assert_eq!(rejected.len(), 1, "{rejected:?}");
        });
        test.expect("test thread").join().expect("test body");
    }

    #[test]
    fn a_switch_whose_value_is_discarded_may_end_its_arms_in_unrelated_types() {
        let test = std::thread::Builder::new().stack_size(64 << 20).spawn(|| {
            let root = std::env::temp_dir()
                .join(format!("rayzor-discarded-switch-{}", std::process::id()));
            std::fs::create_dir_all(&root).unwrap();
            let errors = type_errors_of(
                &root,
                "typedef Opts = { ?before:(Int, String) -> Void }
class Main {
  static var log:Array<Int> = [];
  static function record(o:Opts) { if (o.before != null) o.before(1, \"x\"); }
  static function main() {
    record({before: (frame, s) -> switch frame {
      case 1: log.push(1);
      case 2: trace(\"two\");
      case _:
    }});
    record({before: (frame, s) -> {
      var n = frame;
      switch n {
        case 1: log.push(1);
        case _: trace(\"other\");
      }
    }});
  }
}",
            );
            std::fs::remove_dir_all(&root).unwrap();
            assert!(errors.is_empty(), "{errors:?}");
        });
        test.expect("test thread").join().expect("test body");
    }

    #[test]
    fn a_nullable_receiver_types_its_arguments_by_the_method_it_calls() {
        let test = std::thread::Builder::new().stack_size(64 << 20).spawn(|| {
            let root = std::env::temp_dir()
                .join(format!("rayzor-nullable-receiver-{}", std::process::id()));
            std::fs::create_dir_all(&root).unwrap();
            let errors = type_errors_of(
                &root,
                "typedef Marker = {
  var line:Int;
  var className:String;
  @:optional var title:String;
}
class Ed { public function new() {} public function markers(name:String, list:Array<Marker>):Void {} }
class Ref<T> { var value:Null<T>; public function new() {} public function get():Null<T> return value; }
class Main {
  static function main() {
    var ed = new Ref<Ed>().get();
    ed.markers(\"debug\", [{line: 2, className: \"a\", title: \"T\"}, {line: 4, className: \"b\"}]);
  }
}",
            );
            std::fs::remove_dir_all(&root).unwrap();
            assert!(errors.is_empty(), "{errors:?}");
        });
        test.expect("test thread").join().expect("test body");
    }

    #[test]
    fn a_literal_takes_the_type_an_abstract_conversion_expects() {
        let test = std::thread::Builder::new().stack_size(64 << 20).spawn(|| {
            let root = std::env::temp_dir()
                .join(format!("rayzor-abstract-literal-{}", std::process::id()));
            std::fs::create_dir_all(&root).unwrap();
            let source = |series: &str| {
                "enum Held<T> { Const(v:T); }
abstract Into<T>(Held<T>) from Held<T> to Held<T> {
  @:from public static inline function fromConst<T>(val:T):Into<T> return Const(val);
}
typedef Series = {name:String, values:Array<Float>, ?color:String};
typedef Props = {series:Into<Array<Series>>};
class Main {
  static function wants(s:Into<Array<Series>>):Int return 0;
  static function props(p:Props):Int return 0;
  static function main() {
    wants(SERIES);
    props({series: SERIES});
  }
}"
                .replace("SERIES", series)
            };
            let accepted = type_errors_of(&root, &source("[{name: \"a\", values: [1, 2]}]"));
            let rejected = type_errors_of(
                &root,
                &source("[{name: \"a\", values: \"x\", color: \"c\"}]"),
            );
            std::fs::remove_dir_all(&root).unwrap();
            assert!(accepted.is_empty(), "{accepted:?}");
            assert!(!rejected.is_empty(), "a wrong element type was accepted");
        });
        test.expect("test thread").join().expect("test body");
    }

    #[test]
    fn a_type_named_through_its_module_is_the_type_a_parameter_names() {
        let test = std::thread::Builder::new().stack_size(64 << 20).spawn(|| {
            let root =
                std::env::temp_dir().join(format!("rayzor-module-subtype-{}", std::process::id()));
            std::fs::create_dir_all(root.join("p")).unwrap();
            std::fs::write(
                root.join("p/Brush.hx"),
                "package p;
import p.Bitmap;
enum abstract Fit(Int) from Int to Int { var Cover = 0; var Tile = 1; }
class Brush {
  public static function bitmap(b:Bitmap, fit:Fit = Cover):Int return b.slot(fit);
}",
            )
            .unwrap();
            std::fs::write(
                root.join("p/Bitmap.hx"),
                "package p;
class Bitmap {
  public function new() {}
  public function slot(fit:Brush.Fit):Int return 0;
}",
            )
            .unwrap();
            let errors = type_errors_of(
                &root,
                "import p.Brush;
import p.Bitmap;
class Main {
  static function main() {
    new Bitmap().slot(p.Brush.Fit.Tile);
  }
}",
            );
            std::fs::remove_dir_all(&root).unwrap();
            assert!(errors.is_empty(), "{errors:?}");
        });
        test.expect("test thread").join().expect("test body");
    }

    /// The editor's configuration, with `source` as the open file; the errors
    /// the file's macros report, and the compile's own.
    fn macro_errors_of(root: &std::path::Path, source: &str) -> Vec<String> {
        let mut unit = CompilationUnit::new(CompilationConfig {
            typecheck_only: true,
            import_declarations: true,
            lazy_import_builds: true,
            continue_after_macro_errors: true,
            ..Default::default()
        });
        unit.load_stdlib().expect("stdlib");
        unit.add_source_path(root.to_path_buf());
        let main = root.join("Main.hx");
        let main = main.to_str().unwrap();
        unit.add_file(source, main).expect("source");
        let mut errors: Vec<String> = unit
            .lower_to_tast()
            .err()
            .unwrap_or_default()
            .into_iter()
            .map(|error| error.message)
            .collect();
        errors.extend(
            unit.macro_diagnostics
                .iter()
                .filter(|diagnostic| {
                    matches!(
                        diagnostic.severity,
                        crate::macro_system::MacroSeverity::Error
                    )
                })
                .map(|diagnostic| diagnostic.message.clone()),
        );
        errors
    }

    #[test]
    fn a_macro_a_function_body_calls_runs_when_a_macro_of_the_open_file_needs_it() {
        let test = std::thread::Builder::new().stack_size(64 << 20).spawn(|| {
            let root =
                std::env::temp_dir().join(format!("rayzor-body-macros-{}", std::process::id()));
            std::fs::create_dir_all(root.join("css")).unwrap();
            std::fs::create_dir_all(root.join("lib")).unwrap();
            for (name, source) in [
                (
                    "css/Declared.hx",
                    r#"package css;
                    class Declared {
                        static var known:Map<String, Bool> = new Map();
                        public static function include(names:Array<String>):Void {
                            for (name in names) known.set(name, true);
                        }
                        public static function has(name:String):Bool return known.exists(name);
                    }"#,
                ),
                (
                    "css/Sheet.hx",
                    r#"package css;
                    import haxe.macro.Expr;
                    class Sheet {
                        public static macro function file(path:String):Expr {
                            Declared.include(["ui-switch", "ui-card"]);
                            return macro null;
                        }
                    }"#,
                ),
                (
                    "css/Check.hx",
                    r#"package css;
                    import haxe.macro.Context;
                    import haxe.macro.Expr;
                    class Check {
                        public static macro function cls(name:String):Expr {
                            if (!Declared.has(name))
                                Context.error("unknown class " + name, Context.currentPos());
                            return macro null;
                        }
                    }"#,
                ),
                (
                    "lib/Library.hx",
                    "package lib; class Library { public static function use():Void { css.Sheet.file(\"x.css\"); } }",
                ),
                (
                    "lib/Widget.hx",
                    "package lib; class Widget { public static function make():Void { Library.use(); } }",
                ),
            ] {
                std::fs::write(root.join(name), source).unwrap();
            }
            // `use` declares its return type, so the editor reads Library without
            // the body that registers the classes.
            let known = macro_errors_of(
                &root,
                "import lib.Library; class Main { static function main() { css.Check.cls(\"ui-switch\"); } }",
            );
            // Library is named only by a body the editor leaves out.
            let through = macro_errors_of(
                &root,
                "import lib.Widget; class Main { static function main() { css.Check.cls(\"ui-card\"); } }",
            );
            // A class nothing registers is still an error once the body has run.
            let unknown = macro_errors_of(
                &root,
                "import lib.Library; class Main { static function main() { css.Check.cls(\"ui-nope\"); } }",
            );
            std::fs::remove_dir_all(&root).unwrap();
            assert!(known.is_empty(), "{known:?}");
            assert!(through.is_empty(), "{through:?}");
            assert!(
                unknown.iter().any(|error| error.contains("unknown class ui-nope")),
                "{unknown:?}"
            );
        });
        test.expect("test thread").join().expect("test body");
    }

    #[test]
    fn a_generic_build_takes_its_own_allowance_once_the_ambient_deadline_has_passed() {
        let test = std::thread::Builder::new().stack_size(64 << 20).spawn(|| {
            use crate::macro_system::budget;
            use std::time::{Duration, Instant};
            let root = std::env::temp_dir().join(format!(
                "rayzor-generic-build-budget-{}",
                std::process::id()
            ));
            std::fs::create_dir_all(&root).unwrap();
            let _allowance = budget::limit(Some(Duration::from_secs(60)));
            budget::adopt(Some(Instant::now() - Duration::from_secs(1)));
            let errors = type_errors_of(
                &root,
                "import haxe.macro.Context;
import haxe.macro.Expr;
class Target { public var n:Int; public function new(n:Int) this.n = n; }
@:genericBuild(Builder.make()) class Built<T> {}
class Builder {
  public static macro function make():ComplexType {
    var total = 0;
    for (i in 0...5000) total += i;
    return macro : Target;
  }
}
class Main {
  static function main() {
    var built = new Built<Int>(5);
    var n:Int = built.n;
  }
}",
            );
            std::fs::remove_dir_all(&root).unwrap();
            assert!(errors.is_empty(), "{errors:?}");
        });
        test.expect("test thread").join().expect("test body");
    }

    #[test]
    fn a_call_binds_a_type_parameter_only_its_result_names_from_the_context() {
        let test = std::thread::Builder::new().stack_size(64 << 20).spawn(|| {
            let root = std::env::temp_dir()
                .join(format!("rayzor-return-only-param-{}", std::process::id()));
            std::fs::create_dir_all(&root).unwrap();
            let errors = type_errors_of(
                &root,
                "class Main {
  static function die(s:String):Dynamic throw s;
  static function sgen<T>(f:String):T return die(f);
  function igen<T>(f:String):T return die(f);
  static function a():Int { var n:Int = sgen(\"x\"); return n; }
  function b():String { return this.igen(\"x\"); }
  static function c():Int { function m<T>(f:String):T return die(f); return m(\"n\"); }
  static function d():{ var id:Int; } {
    return ({ id: if (true) 1 else sgen(\"id\") } : { var id:Int; });
  }
  static function e():Array<Int> { var xs:Array<Int>; xs = sgen(\"xs\"); return xs; }
  static function main() {}
}",
            );
            std::fs::remove_dir_all(&root).unwrap();
            assert!(errors.is_empty(), "{errors:?}");
        });
        test.expect("test thread").join().expect("test body");
    }

    #[test]
    fn a_macro_built_function_keeps_its_type_parameters() {
        let test = std::thread::Builder::new().stack_size(64 << 20).spawn(|| {
            let root = std::env::temp_dir()
                .join(format!("rayzor-macro-type-params-{}", std::process::id()));
            std::fs::create_dir_all(&root).unwrap();
            std::fs::write(
                root.join("Gen.hx"),
                "import haxe.macro.Context;
import haxe.macro.Expr;
class Gen {
  public static function build():Array<Field> {
    var added = macro class {
      public function ident<T>(value:T):T return value;
      public function pick(flag:Bool):Int {
        function missing<T>(name:String):T return null;
        return if (flag) 1 else missing(\"n\");
      }
    };
    return Context.getBuildFields().concat(added.fields);
  }
}",
            )
            .unwrap();
            let errors = type_errors_of(
                &root,
                "@:build(Gen.build())
class Subject { public function new() {} }
class Main {
  static function main() {
    var a:Int = new Subject().ident(3);
    var b:String = new Subject().ident(\"x\");
  }
}",
            );
            std::fs::remove_dir_all(&root).unwrap();
            assert!(errors.is_empty(), "{errors:?}");
        });
        test.expect("test thread").join().expect("test body");
    }

    #[test]
    fn a_macro_sees_a_private_abstract_and_class_under_their_module_path() {
        let test = std::thread::Builder::new().stack_size(64 << 20).spawn(|| {
            let root = std::env::temp_dir()
                .join(format!("rayzor-private-path-{}", std::process::id()));
            std::fs::create_dir_all(root.join("p")).unwrap();
            std::fs::write(
                root.join("p/Mod.hx"),
                "package p;
private abstract Cell(Int) { public inline function new(v:Int) this = v; }
private class Hidden { public function new() {} }
class Mod {
  public static function cell():Cell return new Cell(1);
  public static function make():Hidden return new Hidden();
}",
            )
            .unwrap();
            std::fs::write(
                root.join("M.hx"),
                "import haxe.macro.Context;
import haxe.macro.Expr;
import haxe.macro.Type;
class M {
  public static macro function f():Expr {
    var out = \"\";
    switch (Context.typeof(macro p.Mod.cell())) {
      case TAbstract(a, _):
        var t = a.get();
        out = \"abstract:\" + t.name + \"|\" + t.pack.join(\".\") + \"|\" + t.module + \"|\" + t.isPrivate;
      default: out = \"other\";
    }
    switch (Context.typeof(macro p.Mod.make())) {
      case TInst(c, _):
        var t = c.get();
        out += \",class:\" + t.name + \"|\" + t.pack.join(\".\") + \"|\" + t.module + \"|\" + t.isPrivate;
      default:
    }
    Context.error(out, Context.currentPos());
    return macro 0;
  }
}
",
            )
            .unwrap();
            let mut unit = CompilationUnit::new(CompilationConfig::default());
            unit.load_stdlib().expect("stdlib");
            unit.add_source_path(root.clone());
            let main = root.join("Main.hx");
            unit.add_file(
                "class Main { static function main() { M.f(); } }",
                main.to_str().unwrap(),
            )
            .expect("source");
            let result = unit.lower_to_tast();
            std::fs::remove_dir_all(&root).unwrap();
            let errors = result.expect_err("the macro reports what it saw");
            assert!(
                errors.iter().any(|error| error
                    .message
                    .contains("abstract:Cell|p._Mod|p.Mod|true,class:Hidden|p._Mod|p.Mod|true")),
                "{errors:?}"
            );
        });
        test.expect("test thread").join().expect("test body");
    }

    /// Compiles `Main` against a build macro whose output alone names
    /// `lib.Made`, with the given source for it. Returns the macro's run count.
    fn build_macro_naming_a_module(made: &'static str, tag: &str) -> usize {
        let root =
            std::env::temp_dir().join(format!("rayzor-build-output-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(root.join("lib")).unwrap();
        let log = root.join("runs.txt");
        let _ = std::fs::remove_file(&log);
        let builder = format!(
            r#"
            import haxe.macro.Context;
            import haxe.macro.Expr;
            class Builder {{
                public static macro function build():Array<Field> {{
                    var log = {:?};
                    var runs = sys.FileSystem.exists(log) ? sys.io.File.getContent(log) : "";
                    sys.io.File.saveContent(log, runs + "x");
                    var fields = Context.getBuildFields();
                    fields.push({{
                        name: "made",
                        access: [APublic, AStatic],
                        kind: FFun({{args: [], ret: macro :lib.Made, expr: macro return new lib.Made()}}),
                        pos: Context.currentPos()
                    }});
                    return fields;
                }}
            }}
            "#,
            log.to_str().unwrap()
        );
        for (name, source) in [
            ("Builder.hx", builder.as_str()),
            ("lib/Made.hx", made),
            ("Built.hx", "@:build(Builder.build()) class Built {}"),
            (
                "Middle.hx",
                "class Middle { public static function go():Int return Built.made().one(); }",
            ),
        ] {
            std::fs::write(root.join(name), source).unwrap();
        }
        let mut unit = CompilationUnit::new(CompilationConfig::default());
        unit.load_stdlib().expect("stdlib");
        unit.add_source_path(root.clone());
        let main = root.join("Main.hx");
        unit.add_file(
            "class Main { static function main() Middle.go(); }",
            main.to_str().unwrap(),
        )
        .expect("source");
        unit.lower_to_tast().expect("the program compiles");
        assert!(
            unit.failed_attempts.is_empty(),
            "{:?}",
            unit.failed_attempts
        );
        let runs = std::fs::read_to_string(&log).unwrap().len();
        std::fs::remove_dir_all(&root).unwrap();
        runs
    }

    #[test]
    fn registries_take_in_macro_modules_loaded_later() {
        let mut unit = CompilationUnit::new(CompilationConfig::default());
        let parse = |name, source| parser::parse_haxe_file(name, source, true).unwrap();
        unit.initialization_macro_files.push(parse(
            "First.hx",
            "class First { public static function one():Int return 1; }",
        ));
        let (first, _) = unit.macro_module_registries();
        unit.initialization_macro_files.push(parse(
            "Second.hx",
            "class Second { public static macro function two() return macro 2; }",
        ));
        let (second, macros) = unit.macro_module_registries();
        assert!(first.find_class("First").is_some());
        assert!(first.find_class("Second").is_none());
        assert!(second.find_class("First").is_some());
        assert!(second.find_class("Second").is_some());
        assert!(macros.get_macro("Second.two").is_some());
    }

    #[test]
    fn a_macro_view_follows_its_source() {
        let unit = CompilationUnit::new(CompilationConfig::default());
        let source = |value| format!("class V {{\n#if macro\nstatic var v = {value};\n#end\n}}");
        let file = parser::parse_haxe_file("V.hx", &source(1), true).unwrap();
        let view = |value| {
            unit.macro_context_view(&file, Some(&source(value)))
                .unwrap()
        };
        let first = view(1);
        assert!(Arc::ptr_eq(&first, &view(1)));
        assert!(!Arc::ptr_eq(&first, &view(2)));
    }

    #[test]
    fn a_build_macro_naming_an_unloaded_module_runs_once() {
        // Lowering the library recurses further than a test thread's stack holds.
        let test = std::thread::Builder::new().stack_size(64 << 20).spawn(|| {
            let made = "package lib; class Made { public function new() {} public function one():Int return 1; }";
            assert_eq!(build_macro_naming_a_module(made, "alone"), 1);
        });
        test.expect("test thread").join().expect("test body");
    }

    #[test]
    fn a_module_named_by_a_build_macro_may_refer_to_the_built_type() {
        let test = std::thread::Builder::new().stack_size(64 << 20).spawn(|| {
            let made = "package lib; class Made { public var owner:Built; public function new() {} public function one():Int return 1; }";
            assert!(build_macro_naming_a_module(made, "cycle") >= 1);
        });
        test.expect("test thread").join().expect("test body");
    }

    #[test]
    fn an_import_builds_its_class_when_the_open_file_names_it() {
        // Lowering the library recurses further than a test thread's stack holds.
        let test = std::thread::Builder::new().stack_size(64 << 20).spawn(|| {
            let root =
                std::env::temp_dir().join(format!("rayzor-lazy-builds-{}", std::process::id()));
            std::fs::create_dir_all(root.join("p")).unwrap();
            let log = root.join("runs.txt");
            let build = format!(
                r#"
                package p;
                import haxe.macro.Context;
                import haxe.macro.Expr;
                class Build {{
                    public static macro function fields():Array<Field> {{
                        var log = {:?};
                        var runs = sys.FileSystem.exists(log) ? sys.io.File.getContent(log) : "";
                        sys.io.File.saveContent(log, runs + "x");
                        Context.getType("p.Other");
                        var fields = Context.getBuildFields();
                        fields.push({{name: "generated", access: [APublic, AStatic],
                            kind: FVar(macro :Int, macro 7), pos: Context.currentPos()}});
                        return fields;
                    }}
                }}
                "#,
                log.to_str().unwrap()
            );
            for (name, source) in [
                ("p/Build.hx", build.as_str()),
                (
                    "p/Auto.hx",
                    "package p; @:autoBuild(p.Build.fields()) interface Auto {}",
                ),
                (
                    "p/Other.hx",
                    "package p; class Other { public function new() {} }",
                ),
                (
                    "p/Thing.hx",
                    "package p; class Thing implements Auto { public function new() {} }",
                ),
                (
                    "p/Holder.hx",
                    "package p; class Holder { public var thing:Thing; public function new() {} }",
                ),
            ] {
                std::fs::write(root.join(name), source).unwrap();
            }
            let runs_after = |main: &str| {
                let _ = std::fs::remove_file(&log);
                let mut unit = CompilationUnit::new(CompilationConfig {
                    typecheck_only: true,
                    lazy_import_builds: true,
                    ..Default::default()
                });
                unit.load_stdlib().expect("stdlib");
                unit.add_source_path(root.clone());
                let file = root.join("Main.hx");
                unit.add_file(main, file.to_str().unwrap()).expect("source");
                unit.lower_to_tast().expect("the program compiles");
                let unbuilt: Vec<String> = unit.lazy_builds.values().flatten().cloned().collect();
                (
                    std::fs::read_to_string(&log).map_or(0, |runs| runs.len()),
                    unbuilt,
                )
            };
            // The macro starts once to find that it needs the typer, which
            // defers the build; the deferred run is the second.
            let (waiting_runs, unbuilt) = runs_after(
                "import p.Holder; class Main { static function main() { var h:Holder = null; } }",
            );
            assert_eq!(unbuilt, ["p.Thing"]);
            let (built_runs, unbuilt) =
                runs_after("class Main { static function main() { var t = new p.Thing(); } }");
            assert!(unbuilt.is_empty(), "{unbuilt:?}");
            assert!(
                built_runs > waiting_runs,
                "{built_runs} against {waiting_runs}"
            );
            std::fs::remove_dir_all(&root).unwrap();
        });
        test.expect("test thread").join().expect("test body");
    }

    #[test]
    fn a_class_a_macro_emits_is_loaded_before_the_file_is_typed() {
        // Lowering the library recurses further than a test thread's stack holds.
        let test = std::thread::Builder::new().stack_size(64 << 20).spawn(|| {
            let root =
                std::env::temp_dir().join(format!("rayzor-named-classes-{}", std::process::id()));
            std::fs::create_dir_all(root.join("p")).unwrap();
            let log = root.join("runs.txt");
            let macros = format!(
                r#"
                package p;
                import haxe.macro.Context;
                import haxe.macro.Expr;
                class M {{
                    public static macro function make():Expr {{
                        var log = {:?};
                        var runs = sys.FileSystem.exists(log) ? sys.io.File.getContent(log) : "";
                        sys.io.File.saveContent(log, runs + "x");
                        Context.getType("p.Other");
                        return macro new p.Made();
                    }}
                }}
                "#,
                log.to_str().unwrap()
            );
            std::fs::write(root.join("p/M.hx"), macros).unwrap();
            std::fs::write(
                root.join("p/Made.hx"),
                "package p; class Made { public function new() {} }",
            )
            .unwrap();
            std::fs::write(root.join("p/Other.hx"), "package p; class Other {}").unwrap();
            let runs_with = |lazy_import_builds: bool| {
                let _ = std::fs::remove_file(&log);
                let mut unit = CompilationUnit::new(CompilationConfig {
                    typecheck_only: true,
                    lazy_import_builds,
                    ..Default::default()
                });
                unit.load_stdlib().expect("stdlib");
                unit.add_source_path(root.clone());
                let file = root.join("Main.hx");
                unit.add_file(
                    "import p.M; class Main { static function main() { var made = M.make(); } }",
                    file.to_str().unwrap(),
                )
                .expect("source");
                unit.lower_to_tast().expect("the program compiles");
                std::fs::read_to_string(&log).map_or(0, |runs| runs.len())
            };
            // Without the classes, the expansion asks for one and fails, then
            // emits the other, and runs again as each is loaded.
            let lazy = runs_with(true);
            let eager = runs_with(false);
            assert!(lazy > 0, "the macro ran");
            assert!(lazy < eager, "{lazy} runs against {eager}");
            std::fs::remove_dir_all(&root).unwrap();
        });
        test.expect("test thread").join().expect("test body");
    }

    #[test]
    fn the_modules_the_macros_of_a_file_need_are_loaded_together() {
        // Lowering the library recurses further than a test thread's stack holds.
        let test = std::thread::Builder::new().stack_size(64 << 20).spawn(|| {
            let root =
                std::env::temp_dir().join(format!("rayzor-needed-modules-{}", std::process::id()));
            std::fs::create_dir_all(root.join("p")).unwrap();
            let log = root.join("runs.txt");
            // Each macro builds the path of a class no string in the source names.
            let macros = format!(
                r#"
                package p;
                import haxe.macro.Context;
                import haxe.macro.Expr;
                class M {{
                    public static macro function first():Expr {{
                        var log = {:?};
                        var runs = sys.FileSystem.exists(log) ? sys.io.File.getContent(log) : "";
                        sys.io.File.saveContent(log, runs + "a");
                        Context.getType("p.Other");
                        var path:TypePath = {{pack: ["p"], name: "First"}};
                        return macro new $path();
                    }}
                    public static macro function second():Expr {{
                        var log = {:?};
                        var runs = sys.FileSystem.exists(log) ? sys.io.File.getContent(log) : "";
                        sys.io.File.saveContent(log, runs + "b");
                        Context.getType("p.Other");
                        var path:TypePath = {{pack: ["p"], name: "Second"}};
                        return macro new $path();
                    }}
                }}
                "#,
                log.to_str().unwrap(),
                log.to_str().unwrap()
            );
            std::fs::write(root.join("p/M.hx"), macros).unwrap();
            for name in ["First", "Second"] {
                std::fs::write(
                    root.join(format!("p/{name}.hx")),
                    format!("package p; class {name} {{ public function new() {{}} }}"),
                )
                .unwrap();
            }
            std::fs::write(root.join("p/Other.hx"), "package p; class Other {}").unwrap();
            let mut unit = CompilationUnit::new(CompilationConfig {
                typecheck_only: true,
                lazy_import_builds: true,
                ..Default::default()
            });
            unit.load_stdlib().expect("stdlib");
            unit.add_source_path(root.clone());
            unit.add_file(
                "import p.M; class Main { static function main() { var a = M.first(); var b = M.second(); } }",
                root.join("Main.hx").to_str().unwrap(),
            )
            .expect("source");
            unit.lower_to_tast().expect("the program compiles");
            let runs = std::fs::read_to_string(&log).unwrap();
            // The second macro runs once per pass over the file: one pass finds
            // both classes missing, the next types the file.
            let passes = runs.matches('b').count();
            assert_eq!(passes, 2, "the file was lowered {passes} times: {runs}");
            std::fs::remove_dir_all(&root).unwrap();
        });
        test.expect("test thread").join().expect("test body");
    }

    #[test]
    fn a_class_a_macro_expansion_names_is_loaded_for_the_file() {
        let test = std::thread::Builder::new().stack_size(64 << 20).spawn(|| {
            let root =
                std::env::temp_dir().join(format!("rayzor-expansion-name-{}", std::process::id()));
            std::fs::create_dir_all(root.join("p")).unwrap();
            // The expansion names `Helper`; nothing in the file's own source does.
            std::fs::write(
                root.join("p/M.hx"),
                r#"
                package p;
                import haxe.macro.Context;
                import haxe.macro.Expr;
                class M {
                    public static macro function call():Expr {
                        return Context.parse("Helper.run()", Context.currentPos());
                    }
                }
                "#,
            )
            .unwrap();
            std::fs::write(
                root.join("Helper.hx"),
                "class Helper { public static function run():Int return 1; }",
            )
            .unwrap();
            let mut unit = CompilationUnit::new(CompilationConfig {
                typecheck_only: true,
                lazy_import_builds: true,
                ..Default::default()
            });
            unit.load_stdlib().expect("stdlib");
            unit.add_source_path(root.clone());
            unit.add_file(
                "import p.M; class Main { static function main() { var a = M.call(); } }",
                root.join("Main.hx").to_str().unwrap(),
            )
            .expect("source");
            let lowered = unit.lower_to_tast();
            std::fs::remove_dir_all(&root).unwrap();
            lowered.expect("the program compiles");
        });
        test.expect("test thread").join().expect("test body");
    }

    #[test]
    fn a_build_macro_class_in_a_macro_variant_file_is_loaded() {
        let test = std::thread::Builder::new().stack_size(64 << 20).spawn(|| {
            let root = std::env::temp_dir()
                .join(format!("rayzor-macro-variant-{}", std::process::id()));
            std::fs::create_dir_all(root.join("q")).unwrap();
            std::fs::write(
                root.join("q/Marker.hx"),
                "package q; @:autoBuild(q.Impl.build()) interface Marker {}",
            )
            .unwrap();
            std::fs::write(
                root.join("q/Impl.macro.hx"),
                r#"package q;
                import haxe.macro.Context;
                import haxe.macro.Expr;
                class Impl {
                    public static function build():Array<Field> {
                        var fields = Context.getBuildFields();
                        fields.push({
                            name: "added",
                            access: [APublic, AStatic],
                            kind: FVar(macro:Int, macro 5),
                            pos: Context.currentPos()
                        });
                        return fields;
                    }
                }"#,
            )
            .unwrap();
            let mut unit = CompilationUnit::new(CompilationConfig {
                typecheck_only: true,
                ..Default::default()
            });
            unit.load_stdlib().expect("stdlib");
            unit.add_source_path(root.clone());
            let main = root.join("Main.hx");
            unit.add_file(
                "class Main implements q.Marker { static function main() { var x:Int = Main.added; } }",
                main.to_str().unwrap(),
            )
            .expect("source");
            unit.lower_to_tast()
                .expect("the field the macro class adds exists");
            std::fs::remove_dir_all(&root).unwrap();
        });
        test.expect("test thread").join().expect("test body");
    }

    #[test]
    fn a_generic_class_of_a_module_lowered_later_keeps_its_declaration() {
        let test = std::thread::Builder::new().stack_size(64 << 20).spawn(|| {
            let root = std::env::temp_dir()
                .join(format!("rayzor-forward-generic-{}", std::process::id()));
            std::fs::create_dir_all(root.join("p")).unwrap();
            std::fs::write(
                root.join("p/Lx.hx"),
                "package p; class Lx { public function new() {} static public function build<Token>(f:Lx->Token):Ruleset<Token> return null; }",
            )
            .unwrap();
            std::fs::write(
                root.join("p/Ruleset.hx"),
                "package p; class Ruleset<Token> { public var fs:Array<Lx->Token>; public function new() {} }",
            )
            .unwrap();
            let mut unit = CompilationUnit::new_editor_preview(CompilationConfig {
                import_declarations: true,
                lazy_import_builds: true,
                ..Default::default()
            });
            unit.load_stdlib().expect("stdlib");
            unit.add_source_path(root.clone());
            let main = root.join("Main.hx");
            let main = main.to_str().unwrap();
            unit.set_editor_entry(main);
            unit.add_file(
                "class Main { static function main() { var a:p.Ruleset<String> = p.Lx.build(function(l:p.Lx) return \"x\"); } }",
                main,
            )
            .expect("source");
            unit.lower_to_tast().expect("the program lowers");
            let diagnostics = unit.check_typed_file(main);
            assert!(
                !diagnostics.has_errors(),
                "{:?}",
                diagnostics
                    .diagnostics
                    .iter()
                    .map(|d| d.message.clone())
                    .collect::<Vec<_>>()
            );
            std::fs::remove_dir_all(&root).unwrap();
        });
        test.expect("test thread").join().expect("test body");
    }

    #[test]
    fn a_constructor_with_untyped_parameters_still_infers_the_class_arguments() {
        let test = std::thread::Builder::new().stack_size(64 << 20).spawn(|| {
            let root = std::env::temp_dir()
                .join(format!("rayzor-untyped-ctor-{}", std::process::id()));
            std::fs::create_dir_all(root.join("p")).unwrap();
            std::fs::write(
                root.join("p/Lx.hx"),
                "package p; class Lx { public function new() {} static public function build<Token>(f:Lx->Token) { return new Ruleset([f]); } }",
            )
            .unwrap();
            std::fs::write(
                root.join("p/Ruleset.hx"),
                "package p; class Ruleset<Token> { public var fs:Array<Lx->Token>; public function new(fs) { this.fs = fs; } }",
            )
            .unwrap();
            let mut unit = CompilationUnit::new(CompilationConfig {
                typecheck_only: true,
                import_declarations: true,
                ..Default::default()
            });
            unit.load_stdlib().expect("stdlib");
            unit.add_source_path(root.clone());
            let main = root.join("Main.hx");
            let main = main.to_str().unwrap();
            unit.add_file(
                "class Main { static function main() { var a:p.Ruleset<String> = p.Lx.build(function(l:p.Lx) return \"x\"); } }",
                main,
            )
            .expect("source");
            unit.lower_to_tast().expect("the program lowers");
            let diagnostics = unit.check_typed_file(main);
            assert!(
                !diagnostics.has_errors(),
                "{:?}",
                diagnostics
                    .diagnostics
                    .iter()
                    .map(|d| d.message.clone())
                    .collect::<Vec<_>>()
            );
            std::fs::remove_dir_all(&root).unwrap();
        });
        test.expect("test thread").join().expect("test body");
    }

    #[test]
    fn a_declaration_import_is_typed_again_when_it_becomes_the_entry() {
        // Lowering the library recurses further than a test thread's stack holds.
        let test = std::thread::Builder::new().stack_size(64 << 20).spawn(|| {
            let root = std::env::temp_dir()
                .join(format!("rayzor-declaration-imports-{}", std::process::id()));
            std::fs::create_dir_all(root.join("lib")).unwrap();
            let helper_source = "package lib; class Helper { public static function size():Int { return Hidden.count; } }";
            std::fs::write(root.join("lib/Helper.hx"), helper_source).unwrap();
            std::fs::write(
                root.join("lib/Hidden.hx"),
                "package lib; class Hidden { public static var count:Int = 3; }",
            )
            .unwrap();
            let mut unit = CompilationUnit::new(CompilationConfig {
                typecheck_only: true,
                import_declarations: true,
                ..Default::default()
            });
            unit.load_stdlib().expect("stdlib");
            unit.add_source_path(root.clone());
            let main = root.join("Main.hx");
            unit.add_file(
                "import lib.Helper; class Main { static function main() Helper.size(); }",
                main.to_str().unwrap(),
            )
            .expect("source");
            unit.lower_to_tast().expect("the program compiles");
            let helper = root.join("lib/Helper.hx");
            let helper = helper.to_str().unwrap();
            let hidden = root.join("lib/Hidden.hx");
            assert!(unit.has_typed_file(helper));
            assert!(!unit.has_full_typed_file(helper));
            assert!(
                !unit.has_typed_file(hidden.to_str().unwrap()),
                "a module only a dropped body names stays unloaded"
            );
            unit.relower_editor_entry(helper, helper_source)
                .expect("the entry types");
            assert!(unit.has_full_typed_file(helper));
            std::fs::remove_dir_all(&root).unwrap();
        });
        test.expect("test thread").join().expect("test body");
    }

    #[test]
    fn only_bodies_of_declared_functions_leave_declarations_alone() {
        let mut unit = CompilationUnit::new(CompilationConfig::default());
        let typed = "class A {\n var n:Int = 1;\n public function new() { n = 2; }\n function f(x:Int):Int { return x; }\n function g(x:Int) { return x * 3; }\n}\n";
        unit.file_source_by_filename
            .insert("A.hx".into(), typed.into());
        let kept = |from: &str, to: &str| {
            assert!(typed.contains(from), "{from}");
            unit.differs_only_in_bodies("A.hx", &typed.replace(from, to))
        };
        assert!(kept("return x; }", "var y = x + 1;\n return y; }"));
        assert!(kept("n = 2;", "n = 5;"));
        assert!(!kept("return x * 3;", "return x * 4;"));
        assert!(!kept("f(x:Int):Int", "f(x:Int):Float"));
        assert!(!kept("var n:Int = 1;", "var n:Int = 9;"));
        assert!(!kept("class A {", "class A {\n var m:Int;"));
        assert!(!kept("return x; }", "return x; "));
        assert!(!unit.differs_only_in_bodies("B.hx", typed));
    }

    #[test]
    fn explicit_imports_do_not_load_ambient_namesakes() {
        let mut unit = CompilationUnit::new(CompilationConfig::default());
        let ast = unit
            .parse_file(
                "Main.hx",
                r#"
            package test;
            import Patterns.UnicodeString;
            import helpers.Source as Alias;
            import Math;
            class Main {
                var values:Array<UnicodeString>;
                var source:Alias;
                function value():Float return Math.PI;
            }
        "#,
            )
            .unwrap();
        let deps = CompilationUnit::extract_all_dependencies(&ast);
        assert!(deps.contains(&"Patterns.UnicodeString".to_owned()));
        assert!(deps.contains(&"helpers.Source".to_owned()));
        assert!(deps.contains(&"Math".to_owned()));
        assert!(!deps.contains(&"UnicodeString".to_owned()));
        assert!(!deps.contains(&"test.UnicodeString".to_owned()));
        assert!(!deps.contains(&"Alias".to_owned()));
        assert!(!deps.contains(&"test.Alias".to_owned()));
    }

    #[test]
    fn cached_class_keeps_predeclared_identity() {
        let mut unit = CompilationUnit::new(CompilationConfig::default());
        let source = "package unit; class Collection { public function iterator():Int return 1; }";
        unit.pre_register_file_types("Collection.hx", source)
            .expect("class header");
        let symbol_id = unit.lookup_type_symbol("unit.Collection").unwrap();
        let type_id = unit.symbol_table.get_symbol(symbol_id).unwrap().type_id;
        let ast = unit.parse_file("Collection.hx", source).unwrap();
        let symbols = bsym::extract_type_info_from_ast(&ast);
        let initial = unit.register_symbols_from_type_info(&symbols);
        let iterator = unit.string_interner.intern("iterator");
        let method_id = unit
            .scope_tree
            .get_scope(initial["unit.Collection"].2)
            .unwrap()
            .get_symbol(iterator)
            .unwrap();
        let restored = unit.register_symbols_from_type_info(&symbols);
        let (restored_symbol, restored_type, scope) = restored["unit.Collection"];
        assert_eq!(restored_symbol, symbol_id);
        assert_eq!(restored_type, type_id);
        assert_eq!(
            unit.scope_tree
                .get_scope(scope)
                .unwrap()
                .get_symbol(iterator),
            Some(method_id)
        );
    }

    #[test]
    fn test_compilation_unit_with_stdlib() {
        let mut unit = CompilationUnit::new(CompilationConfig::default());

        // Load stdlib
        unit.load_stdlib().expect("Failed to load stdlib");

        // Verify stdlib symbols were loaded. With a BLADE symbol manifest,
        // top-level stdlib types do not require parsing source files into
        // stdlib_files.
        assert!(unit.symbol_table.len() > 0, "No stdlib symbols loaded");
        assert_eq!(unit.user_files.len(), 0, "Should have no user files");
    }

    #[test]
    fn test_compilation_unit_add_user_file() {
        let mut unit = CompilationUnit::new(CompilationConfig::default());

        let source = r#"
            package test;
            class MyClass {
                public function new() {}
            }
        "#;

        unit.add_file(source, "MyClass.hx")
            .expect("Failed to add file");

        assert_eq!(unit.user_files.len(), 1);
        assert_eq!(unit.stdlib_files.len(), 0);
    }

    #[test]
    fn test_compilation_unit_full_pipeline() {
        let mut unit = CompilationUnit::new(CompilationConfig::default());

        // Load stdlib first
        unit.load_stdlib().expect("Failed to load stdlib");

        // Add user file
        let source = r#"
            package test;
            class MyClass {
                public function new() {}

                public function useArray():Void {
                    var arr = [1, 2, 3];
                    arr.push(4);
                }
            }
        "#;

        unit.add_file(source, "MyClass.hx")
            .expect("Failed to add file");

        // Lower to TAST - this should succeed now with proper stdlib propagation
        let typed_files = unit.lower_to_tast().expect("Failed to lower to TAST");

        assert!(typed_files.len() > 0, "Should have typed files");
    }

    #[test]
    fn repeated_macro_expansions_are_kept_once() {
        let origin = |name: &str, start: usize, text: Option<&str>| {
            crate::macro_system::expander::ExpansionOrigin {
                macro_name: name.into(),
                call_site: crate::tast::SourceLocation::new(1, 1, 1, start as u32),
                call_span: parser::Span::new(start, start + 3),
                definition_file: None,
                definition_site: None,
                expanded_span: parser::Span::new(start, start + 3),
                expanded_text: text.map(Into::into),
            }
        };
        let kept = |unit: &CompilationUnit| {
            unit.macro_expansions
                .iter()
                .map(|origin| (origin.macro_name.clone(), origin.call_span.start))
                .collect::<Vec<_>>()
        };
        let mut unit = CompilationUnit::new(CompilationConfig::default());
        unit.macro_expansions
            .extend([origin("a", 0, Some("1")), origin("b", 4, None)]);
        unit.dedupe_macro_expansions();
        // A retry expands the same calls again, and a new one.
        unit.macro_expansions.extend([
            origin("a", 0, Some("1")),
            origin("c", 8, None),
            origin("b", 4, None),
            origin("a", 0, Some("2")),
        ]);
        unit.dedupe_macro_expansions();
        assert_eq!(
            kept(&unit),
            [
                ("a".into(), 0),
                ("b".into(), 4),
                ("c".into(), 8),
                ("a".into(), 0)
            ]
        );
        // An entry that changed after it was kept is read again.
        unit.macro_expansions[1].expanded_text = Some("2".into());
        unit.macro_expansions[1].macro_name = "a".into();
        unit.macro_expansions[1].call_span = parser::Span::new(0, 3);
        unit.expansion_keys = ExpansionKeys::default();
        unit.dedupe_macro_expansions();
        assert_eq!(
            kept(&unit),
            [("a".into(), 0), ("a".into(), 0), ("c".into(), 8)]
        );
    }
}
