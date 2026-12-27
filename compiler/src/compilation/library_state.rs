//! The standard library as the compiler holds it after lowering it: captured
//! when Rayzor is built, and loaded by a compile in place of that lowering.

use super::*;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

/// Stands for the standard library's root directory in a saved state.
const ROOT: &str = "<rayzor-std>";

/// Stands for the root as canonical identities spell it, where that differs
/// from the form its sources are named under.
const IDENTITY_ROOT: &str = "<rayzor-std-identity>";

/// The modules a saved state holds, together with everything they import.
const LIBRARY_MODULES: &[&str] = &[
    "Sys",
    "Std",
    "Math",
    "StringBuf",
    "StringTools",
    "Map",
    "EReg",
    "haxe.ds.StringMap",
    "haxe.ds.IntMap",
    "haxe.ds.ObjectMap",
];

/// A program reaching fewer library modules than this builds faster from
/// source than by loading the whole saved state.
const WORTH_LOADING: usize = 10;

/// The entry of a saved state in the carried archive.
const ENTRY: &str = "library.state";

/// What decides whether a saved state describes a compile.
#[derive(serde::Serialize, serde::Deserialize)]
struct Header {
    build_id: String,
    /// Each source file lowered, relative to the root, with its content hash.
    sources: Vec<(String, u64)>,
    /// Names of the types the library declares in the root package.
    root_types: BTreeSet<String>,
    /// Names of every class the library declares, qualified.
    classes: BTreeSet<String>,
    /// Each library module by name, with the indices of the modules a build
    /// from source lowers for it, itself included.
    modules: Vec<(String, Vec<u32>)>,
}

/// The counters and process tables that lowering the library advanced.
#[derive(serde::Serialize, serde::Deserialize)]
struct Globals {
    instantiation: u32,
    unification_var: u32,
    monomorph: usize,
    pattern_binding: usize,
    coroutine_names: BTreeSet<String>,
    coroutine_files: BTreeSet<String>,
    lowering: crate::ir::mir::LoweringTables,
}

impl Globals {
    fn current() -> Self {
        let (coroutine_names, coroutine_files) = crate::tast::ast_lowering::coroutines::recorded();
        Globals {
            instantiation: crate::tast::generic_instantiation::NEXT_INSTANTIATION
                .load(Ordering::Relaxed),
            unification_var: crate::tast::constraint_solver::NEXT_UNIFICATION_VAR
                .load(Ordering::Relaxed),
            monomorph: crate::tast::ast_lowering::NEXT_MONOMORPH.load(Ordering::Relaxed),
            pattern_binding: crate::tast::ast_lowering::NEXT_PATTERN_BINDING
                .load(Ordering::Relaxed),
            coroutine_names,
            coroutine_files,
            lowering: crate::ir::mir::lowering_tables(),
        }
    }

    fn restore(self) {
        // Never lowered: another unit in this process may be further on.
        crate::tast::generic_instantiation::NEXT_INSTANTIATION
            .fetch_max(self.instantiation, Ordering::Relaxed);
        crate::tast::constraint_solver::NEXT_UNIFICATION_VAR
            .fetch_max(self.unification_var, Ordering::Relaxed);
        crate::tast::ast_lowering::NEXT_MONOMORPH.fetch_max(self.monomorph, Ordering::Relaxed);
        crate::tast::ast_lowering::NEXT_PATTERN_BINDING
            .fetch_max(self.pattern_binding, Ordering::Relaxed);
        crate::tast::ast_lowering::coroutines::restore_recorded(
            self.coroutine_names,
            self.coroutine_files,
        );
        crate::ir::mir::restore_lowering_tables(self.lowering);
    }
}

/// Declares the saved fields once, as the borrowed form written and the owned
/// form read.
macro_rules! saved_fields {
    ($($field:ident: $ty:ty,)*) => {
        #[derive(serde::Serialize)]
        struct Saved<'a> {
            $($field: &'a $ty,)*
        }

        #[derive(serde::Deserialize)]
        struct Loaded {
            $($field: $ty,)*
        }

        impl Loaded {
            fn saved(&self) -> Saved<'_> {
                Saved { $($field: &self.$field,)* }
            }
        }
    };
}

saved_fields! {
    stdlib_files: Vec<HaxeFile>,
    macro_stdlib_from_source: bool,
    string_interner: StringInterner,
    symbol_table: SymbolTable,
    type_table: TypeTable,
    scope_tree: ScopeTree,
    namespace_resolver: NamespaceResolver,
    import_resolver: ImportResolver,
    failed_type_loads: BTreeSet<String>,
    static_sig_index: crate::tast::sig_index::StaticSigIndex,
    discovery_indexed: BTreeSet<PathBuf>,
    mir_modules: Vec<std::sync::Arc<crate::ir::IrModule>>,
    next_import_base: u32,
    import_own_func_ids: BTreeSet<crate::ir::IrFunctionId>,
    loaded_import_haxe_files: Vec<HaxeFile>,
    next_file_id: u32,
    file_id_by_filename: BTreeMap<String, u32>,
    file_source_by_filename: BTreeMap<String, String>,
    global_class_fields: BTreeMap<
        crate::tast::SymbolId,
        Vec<(crate::tast::InternedString, crate::tast::SymbolId, bool)>,
    >,
    incomplete_classes: BTreeSet<crate::tast::SymbolId>,
    stdlib_function_map: BTreeMap<crate::tast::SymbolId, crate::ir::IrFunctionId>,
    stdlib_function_name_map: BTreeMap<String, crate::ir::IrFunctionId>,
    import_field_index_map: BTreeMap<crate::tast::SymbolId, (crate::tast::TypeId, u32)>,
    import_field_class_names: BTreeMap<crate::tast::SymbolId, String>,
    import_param_defaults: crate::ir::mir::ParamDefaults,
    import_abstract_cast_rules: crate::ir::mir::AbstractCastRules,
    import_property_access_map:
        BTreeMap<crate::tast::SymbolId, crate::tast::PropertyAccessInfo>,
    import_constructor_name_map: BTreeMap<String, crate::ir::IrFunctionId>,
    import_function_param_iface_names:
        BTreeMap<crate::ir::IrFunctionId, Vec<Option<String>>>,
    import_constructor_param_counts: BTreeMap<crate::ir::IrFunctionId, usize>,
    import_function_param_types: BTreeMap<crate::ir::IrFunctionId, Vec<crate::ir::IrType>>,
    import_external_globals: BTreeMap<String, (crate::ir::IrGlobalId, crate::ir::IrType)>,
    import_class_alloc_sizes: BTreeMap<crate::tast::SymbolId, u64>,
    import_class_alloc_sizes_by_name: BTreeMap<String, u64>,
    import_class_type_to_symbol: BTreeMap<crate::tast::TypeId, crate::tast::SymbolId>,
    import_class_method_symbols: BTreeMap<
        (crate::tast::SymbolId, crate::tast::InternedString),
        crate::tast::SymbolId,
    >,
    import_interface_method_names:
        BTreeMap<crate::tast::SymbolId, Vec<crate::tast::InternedString>>,
    import_interface_method_return_types: BTreeMap<
        (crate::tast::SymbolId, crate::tast::InternedString),
        crate::tast::TypeId,
    >,
    import_interface_extends: BTreeMap<crate::tast::SymbolId, Vec<crate::tast::SymbolId>>,
    import_interface_vtables: BTreeMap<
        (crate::tast::SymbolId, crate::tast::SymbolId),
        Vec<crate::tast::SymbolId>,
    >,
    global_inline_vars: BTreeMap<String, crate::ir::blade::BladeInlineValue>,
    extern_js_module_map: BTreeMap<String, String>,
    qualified_method_map: BTreeMap<String, String>,
}

/// The lowered code, decoded apart from the rest.
#[derive(serde::Deserialize)]
struct Code {
    modules: Vec<crate::ir::IrModule>,
    /// The runtime wrapper module every compile merges, built once.
    runtime: crate::ir::IrModule,
}

#[derive(serde::Serialize)]
struct SavedCode<'a> {
    modules: &'a Vec<crate::ir::IrModule>,
    runtime: &'a crate::ir::IrModule,
}

impl Code {
    fn saved(&self) -> SavedCode<'_> {
        SavedCode {
            modules: &self.modules,
            runtime: &self.runtime,
        }
    }
}

/// The typed library files, decoded apart from the rest.
#[derive(serde::Deserialize)]
struct Typed {
    compiled_files: BTreeMap<PathBuf, TypedFile>,
    loaded_stdlib_typed_files: Vec<TypedFile>,
}

#[derive(serde::Serialize)]
struct SavedTyped<'a> {
    compiled_files: &'a BTreeMap<PathBuf, TypedFile>,
    loaded_stdlib_typed_files: &'a Vec<TypedFile>,
}

// SAFETY: the only `Rc` a decoded file holds is the empty interner decoding
// makes for it, which nothing else refers to.
unsafe impl Send for Typed {}

impl Typed {
    fn saved(&self) -> SavedTyped<'_> {
        SavedTyped {
            compiled_files: &self.compiled_files,
            loaded_stdlib_typed_files: &self.loaded_stdlib_typed_files,
        }
    }
}

/// The sections a state is saved as, in order.
struct Sections {
    code: Vec<u8>,
    typed: Vec<u8>,
    rest: Vec<u8>,
}

fn content_hash(source: &str) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    source.hash(&mut hasher);
    hasher.finish()
}

fn archive_key(config: &CompilationConfig) -> String {
    crate::ir::snapshot::key_for(&config.stdlib_cache_discriminator(), ENTRY)
}

impl CompilationUnit {
    /// Lowers the library modules and returns the state to carry, with the key
    /// it is filed under. The unit must have loaded the library from source and
    /// compiled nothing else.
    pub fn capture_library_state(mut self) -> Result<(String, Vec<u8>), String> {
        let key = archive_key(&self.config);
        let (root, identity_root) = self
            .library_roots()
            .ok_or("no standard library directory")?;
        let modules: Vec<String> = LIBRARY_MODULES.iter().map(|m| m.to_string()).collect();
        self.load_imports_efficiently(&modules)?;
        // An import a root-package library file makes lands in the global
        // scope; a program's own files must not see it.
        self.import_resolver
            .forget_scope(crate::tast::ScopeId::first());
        self.namespace_resolver.set_current_package(None);
        if let Some(filename) = self.failed_attempts.iter().next() {
            return Err(format!("library module did not lower: {filename}"));
        }

        let mut sources = Vec::new();
        for (filename, source) in &self.file_source_by_filename {
            let path = Path::new(filename);
            let relative = path
                .strip_prefix(&root)
                .or_else(|_| path.strip_prefix(&identity_root))
                .map_err(|_| format!("{filename} is outside the library"))?;
            sources.push((
                relative.to_string_lossy().into_owned(),
                content_hash(source),
            ));
        }
        // Every root-package type the library declares or only refers to: a
        // program declaring one of these lowers from source.
        let root_types = self.root_type_names();
        let mut classes = BTreeSet::new();
        for file in self.compiled_files.values() {
            let package = file.metadata.package_name.clone().unwrap_or_default();
            let symbols = file
                .classes
                .iter()
                .map(|c| c.symbol_id)
                .chain(file.interfaces.iter().map(|c| c.symbol_id))
                .chain(file.enums.iter().map(|c| c.symbol_id))
                .chain(file.type_aliases.iter().map(|c| c.symbol_id))
                .chain(file.abstracts.iter().map(|c| c.symbol_id));
            for symbol in symbols {
                let Some(name) = self
                    .symbol_table
                    .get_symbol(symbol)
                    .and_then(|s| self.string_interner.get(s.name))
                else {
                    continue;
                };
                if package.is_empty() {
                    classes.insert(name.to_string());
                } else {
                    classes.insert(format!("{package}.{name}"));
                }
            }
        }
        let modules = self.module_closures(&root);
        let header = Header {
            build_id: crate::BUILD_ID.to_string(),
            sources,
            root_types,
            classes,
            modules,
        };

        let sections = self.saved_state()?;
        // Read them back, replace the root, and write the portable form.
        let decode_error = |e: postcard::Error| format!("library state: {e}");
        let mut code: Code = postcard::from_bytes(&sections.code).map_err(decode_error)?;
        let mut typed: Typed = postcard::from_bytes(&sections.typed).map_err(decode_error)?;
        let mut loaded: Loaded = postcard::from_bytes(&sections.rest).map_err(decode_error)?;
        let from = root.to_string_lossy().into_owned();
        let identity = identity_root.to_string_lossy().into_owned();
        if identity != from {
            code.relocate(&identity, IDENTITY_ROOT);
            typed.relocate(&identity, IDENTITY_ROOT);
            loaded.relocate(&identity, IDENTITY_ROOT);
        }
        code.relocate(&from, ROOT);
        typed.relocate(&from, ROOT);
        loaded.relocate(&from, ROOT);
        let code = postcard::to_allocvec(&code.saved()).map_err(decode_error)?;
        let typed = postcard::to_allocvec(&typed.saved()).map_err(decode_error)?;
        let state = postcard::to_allocvec(&(code, typed, Globals::current(), loaded.saved()))
            .map_err(decode_error)?;
        if let Some(at) = state.windows(from.len()).position(|w| w == from.as_bytes()) {
            let text = String::from_utf8_lossy(
                &state[at.saturating_sub(60)..(at + from.len() + 60).min(state.len())],
            )
            .into_owned();
            return Err(format!("library state still names its directory: {text:?}"));
        }

        let mut bytes =
            postcard::to_allocvec(&header).map_err(|e| format!("library header: {e}"))?;
        bytes.extend(state);
        Ok((key, bytes))
    }

    /// The state's saved fields, serialized. Every field of the unit is named
    /// here, so a new one must be saved or shown not to matter.
    ///
    /// Returns the sections a load decodes on separate threads.
    fn saved_state(&self) -> Result<Sections, String> {
        let CompilationUnit {
            // Saved.
            stdlib_files,
            macro_stdlib_from_source,
            string_interner,
            symbol_table,
            type_table,
            scope_tree,
            namespace_resolver,
            import_resolver,
            failed_type_loads,
            static_sig_index,
            discovery_indexed,
            compiled_files,
            mir_modules,
            import_mir_modules,
            next_import_base,
            import_own_func_ids,
            loaded_stdlib_typed_files,
            loaded_import_haxe_files,
            next_file_id,
            file_id_by_filename,
            file_source_by_filename,
            global_class_fields,
            incomplete_classes,
            stdlib_function_map,
            stdlib_function_name_map,
            import_field_index_map,
            import_field_class_names,
            import_param_defaults,
            import_abstract_cast_rules,
            import_property_access_map,
            import_constructor_name_map,
            import_function_param_iface_names,
            import_constructor_param_counts,
            import_function_param_types,
            import_external_globals,
            import_class_alloc_sizes,
            import_class_alloc_sizes_by_name,
            import_class_type_to_symbol,
            import_class_method_symbols,
            import_interface_method_names,
            import_interface_method_return_types,
            import_interface_extends,
            import_interface_vtables,
            global_inline_vars,
            extern_js_module_map,
            qualified_method_map,
            // Must be empty: a load starts with none.
            import_hx_files,
            user_files,
            stdlib_manifest_loaded,
            manifest_types_by_short_name,
            manifest_type_params,
            deferred_errors,
            blade_functions,
            macro_hooks,
            global_metadata,
            initialization_macro_files,
            collected_diagnostics,
            forward_statics,
            // The running compile's own, or rebuilt on demand.
            macro_stdlib_snapshot: _,
            macro_diagnostics: _,
            file_macro_diagnostics: _,
            macro_expansions: _,
            expansion_keys: _,
            symbol_references: _,
            macro_statics: _,
            macro_dependencies: _,
            macro_resources: _,
            macro_state_by_file: _,
            macro_hooks_by_file: _,
            completed_imports: _,
            scanned_declarations: _,
            macro_modules: _,
            macro_views: _,
            config: _,
            editor_preview: _,
            prefetched_blades: _,
            saved_blades: _,
            editor_entry: _,
            settled_editor_imports: _,
            declaration_imports: _,
            macro_named: _,
            lazy_builds: _,
            demanded_builds: _,
            missing_modules: _,
            pipeline: _,
            failed_attempts: _,
            last_import_errors: _,
            last_import_macro_errors: _,
            compiler_plugin_registry,
            hdll_symbols: _,
            loaded_hdlls: _,
            last_compiled_type_info: _,
            last_compiled_cached_maps: _,
            last_compiled_own_func_ids: _,
            cached_stdlib_mir: _,
            typecheck_timings: _,
            library_state_pending: _,
            library_state_loaded: _,
        } = self;

        let held: &[(&str, bool)] = &[
            ("import_hx_files", !import_hx_files.is_empty()),
            ("user_files", !user_files.is_empty()),
            ("stdlib_manifest_loaded", *stdlib_manifest_loaded),
            (
                "manifest_types_by_short_name",
                !manifest_types_by_short_name.is_empty(),
            ),
            ("manifest_type_params", !manifest_type_params.is_empty()),
            ("deferred_errors", !deferred_errors.is_empty()),
            ("blade_functions", blade_functions.is_some()),
            ("macro_hooks", !macro_hooks.is_empty()),
            ("global_metadata", !global_metadata.is_empty()),
            (
                "initialization_macro_files",
                !initialization_macro_files.is_empty(),
            ),
            (
                "collected_diagnostics",
                collected_diagnostics
                    .iter()
                    .any(|d| d.severity == diagnostics::DiagnosticSeverity::Error),
            ),
            ("forward_statics", *forward_statics),
            (
                "deferred function bodies",
                import_mir_modules.iter().any(|m| m.deferred.is_some()),
            ),
        ];
        if let Some((name, _)) = held.iter().find(|(_, holds)| *holds) {
            return Err(format!("library state cannot hold `{name}`"));
        }

        let type_table = type_table.borrow();
        let static_sig_index = static_sig_index.borrow();
        let type_table: &TypeTable = &type_table;
        let static_sig_index: &crate::tast::sig_index::StaticSigIndex = &static_sig_index;
        let encode_error = |e: postcard::Error| format!("library state: {e}");
        let runtime = crate::stdlib::build_stdlib_with_plugins(compiler_plugin_registry);
        let code = postcard::to_allocvec(&SavedCode {
            modules: import_mir_modules,
            runtime: &runtime,
        })
        .map_err(encode_error)?;
        let typed = postcard::to_allocvec(&SavedTyped {
            compiled_files,
            loaded_stdlib_typed_files,
        })
        .map_err(encode_error)?;
        let rest = postcard::to_allocvec(&Saved {
            stdlib_files,
            macro_stdlib_from_source,
            string_interner,
            symbol_table,
            type_table,
            scope_tree,
            namespace_resolver,
            import_resolver,
            failed_type_loads,
            static_sig_index,
            discovery_indexed,
            mir_modules,
            next_import_base,
            import_own_func_ids,
            loaded_import_haxe_files,
            next_file_id,
            file_id_by_filename,
            file_source_by_filename,
            global_class_fields,
            incomplete_classes,
            stdlib_function_map,
            stdlib_function_name_map,
            import_field_index_map,
            import_field_class_names,
            import_param_defaults,
            import_abstract_cast_rules,
            import_property_access_map,
            import_constructor_name_map,
            import_function_param_iface_names,
            import_constructor_param_counts,
            import_function_param_types,
            import_external_globals,
            import_class_alloc_sizes,
            import_class_alloc_sizes_by_name,
            import_class_type_to_symbol,
            import_class_method_symbols,
            import_interface_method_names,
            import_interface_method_return_types,
            import_interface_extends,
            import_interface_vtables,
            global_inline_vars,
            extern_js_module_map,
            qualified_method_map,
        })
        .map_err(encode_error)?;
        Ok(Sections { code, typed, rest })
    }

    /// The directory the library's modules are read from, resolved.
    /// The root the library's sources are named under, and the same directory
    /// as identities spell it.
    fn library_roots(&self) -> Option<(PathBuf, PathBuf)> {
        let configured = self.config.stdlib_paths.first()?;
        Some((plain_canonical(configured)?, canonical_path(configured)?))
    }

    /// Loads the carried library state when it describes this compile. False
    /// leaves the unit untouched, to lower the library from source.
    pub(crate) fn load_library_state(&mut self) -> bool {
        // RAYZOR_IGNORE_EMBEDDED_SNAPSHOT lowers the library from source; safe
        // to run with, only slower.
        if !self.config.use_library_state
            || std::env::var_os("RAYZOR_IGNORE_EMBEDDED_SNAPSHOT").is_some()
        {
            return false;
        }
        let why = match self.try_load_library_state() {
            Ok(()) => return true,
            Err(why) => why,
        };
        // RAYZOR_DEBUG_LIBRARY_STATE reports why a state was not used.
        if std::env::var_os("RAYZOR_DEBUG_LIBRARY_STATE").is_some() {
            eprintln!("[library-state] not used: {why}");
        }
        false
    }

    fn try_load_library_state(&mut self) -> Result<(), String> {
        let key = archive_key(&self.config);
        let bytes = *crate::ir::snapshot::installed()
            .get(key.as_str())
            .ok_or_else(|| format!("none carried for {key}"))?;
        self.load_state(bytes)
    }

    /// Replaces the unit's library with the one saved in `bytes`, or leaves the
    /// unit untouched and says why not.
    fn load_state(&mut self, bytes: &[u8]) -> Result<(), String> {
        if self.config.lazy_stdlib {
            return Err("a lazy library holds less".into());
        }
        if !self.compiled_files.is_empty() || !self.import_mir_modules.is_empty() {
            return Err("modules were compiled already".into());
        }
        if !self.initialization_macro_files.is_empty() || !self.global_metadata.is_empty() {
            return Err("initialization macros can change how the library lowers".into());
        }
        // The key covers the compiler's own defines, not the program's.
        let observed = self.config.user_defines.iter().find(|define| {
            let name = define.split('=').next().unwrap_or(define);
            STDLIB_OBSERVED_DEFINES.contains(&name)
        });
        if let Some(define) = observed {
            return Err(format!("the library reads the define `{define}`"));
        }
        let started = std::time::Instant::now();
        let timing = std::env::var_os("RAYZOR_DEBUG_LIBRARY_STATE").is_some();
        let step = |name: &str| {
            if timing {
                let ms = started.elapsed().as_secs_f64() * 1000.0;
                eprintln!("[library-state] {ms:7.2} ms {name}");
            }
        };
        let (header, state): (Header, &[u8]) =
            postcard::take_from_bytes(bytes).map_err(|e| e.to_string())?;
        if header.build_id != crate::BUILD_ID {
            return Err("built by another compiler".into());
        }
        let (root, identity_root) = self
            .library_roots()
            .ok_or("no standard library directory")?;

        // A plugin that maps a library class changes how the library lowers.
        if let Some(class) = self.plugin_mapped_class(&header.classes) {
            return Err(format!("a plugin maps `{class}`"));
        }
        let reached = self.scan_program(&header, &identity_root)?;
        if timing {
            eprintln!("[library-state] the program reaches {reached} library modules");
        }
        // RAYZOR_FORCE_LIBRARY_STATE loads the state for a program that would
        // lower faster; safe to run with.
        if reached < WORTH_LOADING && std::env::var_os("RAYZOR_FORCE_LIBRARY_STATE").is_none() {
            return Err("lowering what the program reaches is quicker".into());
        }
        let own_roots: Vec<PathBuf> = self
            .namespace_resolver
            .get_source_paths()
            .iter()
            .filter(|path| {
                canonical_path(path).is_none_or(|path| !path.starts_with(&identity_root))
            })
            .cloned()
            .collect();
        for (relative, hash) in &header.sources {
            if own_roots.iter().any(|dir| dir.join(relative).is_file()) {
                return Err(format!("a class path provides its own {relative}"));
            }
            let source = std::fs::read_to_string(root.join(relative))
                .map_err(|e| format!("{relative}: {e}"))?;
            if content_hash(&source) != *hash {
                return Err(format!("{relative} differs from the one lowered"));
            }
        }

        step("sources checked");
        // Decoded whole before anything is replaced, the large parts on
        // threads of their own.
        let (code, state): (&[u8], &[u8]) =
            postcard::take_from_bytes(state).map_err(|e| e.to_string())?;
        let (typed, rest): (&[u8], &[u8]) =
            postcard::take_from_bytes(state).map_err(|e| e.to_string())?;
        let (code, typed, rest) = std::thread::scope(|scope| {
            let code = scope.spawn(|| postcard::from_bytes::<Code>(code));
            let typed = scope.spawn(|| postcard::from_bytes::<Typed>(typed));
            let rest = postcard::from_bytes::<(Globals, Loaded)>(rest);
            (code.join(), typed.join(), rest)
        });
        let broken = |_| "a part of the library state did not decode".to_string();
        let mut code = code.map_err(broken)?.map_err(|e| e.to_string())?;
        let mut typed = typed.map_err(broken)?.map_err(|e| e.to_string())?;
        let (globals, mut loaded) = rest.map_err(|e| e.to_string())?;
        step("decoded");
        let to = root.to_string_lossy().into_owned();
        code.relocate(ROOT, &to);
        typed.relocate(ROOT, &to);
        loaded.relocate(ROOT, &to);
        let identity = identity_root.to_string_lossy().into_owned();
        if identity != to {
            code.relocate(IDENTITY_ROOT, &identity);
            typed.relocate(IDENTITY_ROOT, &identity);
            loaded.relocate(IDENTITY_ROOT, &identity);
        }
        step("relocated");
        self.config.stdlib_paths[0] = root;
        self.adopt(loaded, typed);
        self.import_mir_modules = code.modules;
        // Another plugin adds declarations to the wrapper module.
        if self.compiler_plugin_registry.len() == 1 {
            self.cached_stdlib_mir = Some(code.runtime);
        }
        globals.restore();
        self.library_state_loaded = true;
        step("adopted");
        // The class paths' own declarations, indexed as parsing them did.
        let mut index = self.static_sig_index.borrow_mut();
        for file in self.import_hx_files.iter().chain(&self.user_files) {
            index.index_file(file);
        }
        Ok(())
    }

    fn root_type_names(&self) -> BTreeSet<String> {
        use crate::tast::symbols::SymbolKind;
        let in_scope = self
            .symbol_table
            .symbols_in_scope(crate::tast::ScopeId::first());
        let in_package = self
            .namespace_resolver
            .get_package(crate::tast::namespace::PackageId::root())
            .into_iter()
            .flat_map(|package| package.symbols.values())
            .filter_map(|&id| self.symbol_table.get_symbol(id));
        in_scope
            .into_iter()
            .chain(in_package)
            .filter(|symbol| {
                matches!(
                    symbol.kind,
                    SymbolKind::Class
                        | SymbolKind::Interface
                        | SymbolKind::Enum
                        | SymbolKind::Abstract
                        | SymbolKind::TypeAlias
                )
            })
            .filter_map(|symbol| {
                let name = self.string_interner.get(symbol.name)?;
                // A packaged type bound to its short name is not a root type.
                let qualified = symbol
                    .qualified_name
                    .and_then(|q| self.string_interner.get(q));
                qualified
                    .is_none_or(|qualified| qualified == name)
                    .then(|| name.to_string())
            })
            .collect()
    }

    /// The names `file` refers to that may be modules.
    pub(super) fn referenced_names(file: &HaxeFile) -> Vec<String> {
        let mut names: Vec<String> = file
            .imports
            .iter()
            .flat_map(Self::import_dependencies)
            .collect();
        names.extend(
            file.using
                .iter()
                .filter(|using| !using.path.is_empty())
                .map(|using| using.path.join(".")),
        );
        names.extend(
            Self::extract_all_dependencies(file)
                .into_iter()
                .filter(|d| !d.starts_with("new:") && !d.starts_with("ext:")),
        );
        names.extend(Self::enclosing_package_candidates(file, &[]));
        names
    }

    pub(super) fn parse_for_names(&self, filename: &str, source: &str) -> Option<HaxeFile> {
        parser::haxe_parser::parse_haxe_file_with_config(
            filename,
            source,
            false,
            false,
            &self.preprocessor_config_for(filename),
        )
        .ok()
    }

    /// Every library file lowered, as a module name and the indices of the
    /// modules it reaches.
    fn module_closures(&self, root: &Path) -> Vec<(String, Vec<u32>)> {
        let files: Vec<(&String, &String)> = self.file_source_by_filename.iter().collect();
        let index: BTreeMap<PathBuf, u32> = files
            .iter()
            .enumerate()
            .map(|(i, (name, _))| (source_file_identity(name), i as u32))
            .collect();
        let direct: Vec<BTreeSet<u32>> = files
            .iter()
            .map(|(filename, source)| {
                let Some(file) = self.parse_for_names(filename, source) else {
                    return BTreeSet::new();
                };
                Self::referenced_names(&file)
                    .iter()
                    .filter_map(|name| {
                        self.namespace_resolver
                            .resolve_qualified_path_to_file_force(name)
                    })
                    .filter_map(|path| index.get(&source_file_identity(&path.to_string_lossy())))
                    .copied()
                    .collect()
            })
            .collect();
        files
            .iter()
            .enumerate()
            .map(|(i, (filename, _))| {
                let relative = Path::new(filename.as_str())
                    .strip_prefix(root)
                    .unwrap_or(Path::new(filename.as_str()));
                let name = relative
                    .with_extension("")
                    .to_string_lossy()
                    .replace(['/', '\\'], ".");
                let mut reached = BTreeSet::from([i as u32]);
                let mut pending = vec![i as u32];
                while let Some(from) = pending.pop() {
                    for &to in &direct[from as usize] {
                        if reached.insert(to) {
                            pending.push(to);
                        }
                    }
                }
                (name, reached.into_iter().collect())
            })
            .collect()
    }

    /// Reads the program's files and the modules they reach outside the
    /// library. Returns how many library modules they reach, or why the saved
    /// library does not suit them.
    fn scan_program(&self, header: &Header, library: &Path) -> Result<usize, String> {
        let modules: BTreeMap<&str, &Vec<u32>> = header
            .modules
            .iter()
            .map(|(name, reached)| (name.as_str(), reached))
            .collect();
        let mut library_modules = BTreeSet::new();
        let mut pending = self.user_files.clone();
        let mut seen = BTreeSet::new();
        while let Some(file) = pending.pop() {
            // A root-package declaration that takes a library name wins over it.
            if file.package.is_none()
                && let Some(name) = declared_type_names(&file)
                    .into_iter()
                    .find(|name| header.root_types.contains(name))
            {
                return Err(format!("a source file declares `{name}`"));
            }
            for name in Self::referenced_names(&file) {
                let path = self
                    .namespace_resolver
                    .resolve_qualified_path_to_file_force(&name);
                let own = path.map(|path| {
                    let name = path.to_string_lossy().into_owned();
                    (source_file_identity(&name), path, name)
                });
                match own {
                    Some((identity, path, filename)) if !identity.starts_with(library) => {
                        if seen.insert(identity)
                            && let Ok(source) = self.read_source(&path)
                            && let Some(parsed) = self.parse_for_names(&filename, &source)
                        {
                            pending.push(parsed);
                        }
                    }
                    _ => {
                        if let Some(reached) = modules.get(name.as_str()) {
                            library_modules.extend(reached.iter().copied());
                        }
                    }
                }
            }
        }
        Ok(library_modules.len())
    }

    fn plugin_mapped_class(&self, library: &BTreeSet<String>) -> Option<String> {
        self.compiler_plugin_registry
            .mapped_classes_beyond_builtin()
            .into_iter()
            .find(|class| library.contains(class))
    }

    fn adopt(&mut self, loaded: Loaded, typed: Typed) {
        let Loaded {
            stdlib_files,
            macro_stdlib_from_source,
            string_interner,
            symbol_table,
            type_table,
            scope_tree,
            mut namespace_resolver,
            import_resolver,
            failed_type_loads,
            mut static_sig_index,
            discovery_indexed,
            mir_modules,
            next_import_base,
            import_own_func_ids,
            loaded_import_haxe_files,
            next_file_id,
            file_id_by_filename,
            file_source_by_filename,
            global_class_fields,
            incomplete_classes,
            stdlib_function_map,
            stdlib_function_name_map,
            import_field_index_map,
            import_field_class_names,
            import_param_defaults,
            import_abstract_cast_rules,
            import_property_access_map,
            import_constructor_name_map,
            import_function_param_iface_names,
            import_constructor_param_counts,
            import_function_param_types,
            import_external_globals,
            import_class_alloc_sizes,
            import_class_alloc_sizes_by_name,
            import_class_type_to_symbol,
            import_class_method_symbols,
            import_interface_method_names,
            import_interface_method_return_types,
            import_interface_extends,
            import_interface_vtables,
            global_inline_vars,
            extern_js_module_map,
            qualified_method_map,
        } = loaded;
        let Typed {
            compiled_files,
            loaded_stdlib_typed_files,
        } = typed;

        // The class paths and preprocessor settings are this compile's.
        namespace_resolver.set_source_paths(self.namespace_resolver.get_source_paths().to_vec());
        namespace_resolver.set_stdlib_paths(self.config.stdlib_paths.clone());
        {
            let current = self.static_sig_index.borrow();
            static_sig_index.preprocessor = current.preprocessor.clone();
        }
        static_sig_index.stdlib_preprocessor = self.preprocessor_config();
        static_sig_index.stdlib_paths = self.config.stdlib_paths.clone();

        for file in &loaded_stdlib_typed_files {
            self.macro_dependencies
                .register_source(&file.metadata.file_path);
        }

        self.stdlib_files = stdlib_files;
        self.macro_stdlib_from_source = macro_stdlib_from_source;
        self.string_interner = string_interner;
        self.symbol_table = symbol_table;
        *self.type_table.borrow_mut() = type_table;
        self.scope_tree = scope_tree;
        self.namespace_resolver = namespace_resolver;
        self.import_resolver = import_resolver;
        self.failed_type_loads = failed_type_loads;
        *self.static_sig_index.borrow_mut() = static_sig_index;
        self.discovery_indexed = discovery_indexed;
        self.compiled_files = compiled_files;
        self.mir_modules = mir_modules;
        self.next_import_base = next_import_base;
        self.import_own_func_ids = import_own_func_ids;
        self.loaded_stdlib_typed_files = loaded_stdlib_typed_files;
        self.loaded_import_haxe_files
            .extend(loaded_import_haxe_files);
        self.next_file_id = next_file_id;
        self.file_id_by_filename = file_id_by_filename;
        self.file_source_by_filename = file_source_by_filename;
        self.global_class_fields = global_class_fields;
        self.incomplete_classes = incomplete_classes;
        self.stdlib_function_map = stdlib_function_map;
        self.stdlib_function_name_map = stdlib_function_name_map;
        self.import_field_index_map = import_field_index_map;
        self.import_field_class_names = import_field_class_names;
        self.import_param_defaults = import_param_defaults;
        self.import_abstract_cast_rules = import_abstract_cast_rules;
        self.import_property_access_map = import_property_access_map;
        self.import_constructor_name_map = import_constructor_name_map;
        self.import_function_param_iface_names = import_function_param_iface_names;
        self.import_constructor_param_counts = import_constructor_param_counts;
        self.import_function_param_types = import_function_param_types;
        self.import_external_globals = import_external_globals;
        self.import_class_alloc_sizes = import_class_alloc_sizes;
        self.import_class_alloc_sizes_by_name = import_class_alloc_sizes_by_name;
        self.import_class_type_to_symbol = import_class_type_to_symbol;
        self.import_class_method_symbols = import_class_method_symbols;
        self.import_interface_method_names = import_interface_method_names;
        self.import_interface_method_return_types = import_interface_method_return_types;
        self.import_interface_extends = import_interface_extends;
        self.import_interface_vtables = import_interface_vtables;
        self.global_inline_vars = global_inline_vars;
        self.extern_js_module_map.extend(extern_js_module_map);
        self.qualified_method_map.extend(qualified_method_map);
    }
}

/// The names a file declares as types.
fn declared_type_names(file: &HaxeFile) -> Vec<String> {
    use parser::TypeDeclaration as D;
    file.declarations
        .iter()
        .map(|declaration| match declaration {
            D::Class(d) => d.name.clone(),
            D::Interface(d) => d.name.clone(),
            D::Enum(d) => d.name.clone(),
            D::Typedef(d) => d.name.clone(),
            D::Abstract(d) => d.name.clone(),
            D::Conditional(_) => String::new(),
        })
        .collect()
}

impl Loaded {
    /// Replaces the library directory `from` with `to` wherever the state
    /// names a file.
    fn relocate(&mut self, from: &str, to: &str) {
        let text = |s: &mut String| {
            if let Some(rest) = s.strip_prefix(from) {
                *s = format!("{to}{rest}");
            }
        };
        let path = |p: &mut PathBuf| {
            let moved = p
                .to_str()
                .and_then(|s| s.strip_prefix(from))
                .map(|rest| PathBuf::from(format!("{to}{rest}")));
            if let Some(moved) = moved {
                *p = moved;
            }
        };
        let paths = |set: &mut BTreeSet<PathBuf>| {
            *set = std::mem::take(set)
                .into_iter()
                .map(|mut p| {
                    path(&mut p);
                    p
                })
                .collect();
        };
        for file in self
            .stdlib_files
            .iter_mut()
            .chain(self.loaded_import_haxe_files.iter_mut())
        {
            text(&mut file.filename);
        }
        self.string_interner = self.string_interner.relocated(from, to);
        self.type_table.relocate_strings(from, to);
        self.namespace_resolver.relocate(&path);
        self.static_sig_index.relocate(&text, &path);
        paths(&mut self.discovery_indexed);
        self.file_id_by_filename = std::mem::take(&mut self.file_id_by_filename)
            .into_iter()
            .map(|(mut name, id)| {
                text(&mut name);
                (name, id)
            })
            .collect();
        self.file_source_by_filename = std::mem::take(&mut self.file_source_by_filename)
            .into_iter()
            .map(|(mut name, source)| {
                text(&mut name);
                (name, source)
            })
            .collect();
    }
}

impl Code {
    /// As `Loaded::relocate`, for the file names lowered modules carry.
    fn relocate(&mut self, from: &str, to: &str) {
        for module in &mut self.modules {
            if let Some(rest) = module.source_file.strip_prefix(from) {
                module.source_file = format!("{to}{rest}");
            }
        }
    }
}

impl Typed {
    /// As `Loaded::relocate`, for the typed files and their names.
    fn relocate(&mut self, from: &str, to: &str) {
        let moved = |name: &str| name.strip_prefix(from).map(|rest| format!("{to}{rest}"));
        let typed = |file: &mut TypedFile| {
            if let Some(name) = moved(&file.metadata.file_path) {
                file.metadata.file_path = name;
            }
        };
        self.compiled_files = std::mem::take(&mut self.compiled_files)
            .into_iter()
            .map(|(mut key, mut file)| {
                if let Some(name) = key.to_str().and_then(moved) {
                    key = PathBuf::from(name);
                }
                typed(&mut file);
                (key, file)
            })
            .collect();
        self.loaded_stdlib_typed_files.iter_mut().for_each(typed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A state captured from this checkout's library loads into another unit,
    /// however the platform spells its paths.
    #[test]
    fn a_captured_library_loads_where_it_was_captured() {
        // Lowering the library recurses further than a test thread's stack holds.
        let test = std::thread::Builder::new().stack_size(64 << 20).spawn(|| {
            let mut config = CompilationConfig::default();
            config.stdlib_paths = config
                .stdlib_paths
                .iter()
                .filter_map(|path| plain_canonical(path))
                .collect();
            let mut unit = CompilationUnit::new(config.clone());
            unit.load_stdlib().expect("stdlib");
            let (_, state) = unit.capture_library_state().expect("capture");

            let mut unit = CompilationUnit::new(config);
            // Enough library modules that loading the state is worth it.
            let main = r#"
                import haxe.ds.StringMap;
                import haxe.ds.IntMap;
                import haxe.ds.ObjectMap;
                class Main {
                    static function main() {
                        var text = new StringBuf();
                        text.add(Std.string(Math.floor(1.5)));
                        var names = new StringMap<Int>();
                        var ids = new IntMap<String>();
                        var seen = new ObjectMap<Main, Bool>();
                        var all:Map<String, Int> = new Map();
                        if (~/1/.match(text.toString()))
                            Sys.println(StringTools.trim(text.toString()));
                    }
                }
            "#;
            unit.add_file(main, "Main.hx").expect("source");
            unit.load_state(&state).expect("the state loads");
            unit.lower_to_tast().expect("the program compiles over it");
            assert!(
                unit.failed_attempts.is_empty(),
                "{:?}",
                unit.failed_attempts
            );
        });
        test.expect("test thread").join().expect("test body");
    }
}
