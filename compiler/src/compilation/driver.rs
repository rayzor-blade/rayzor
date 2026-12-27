//! The compile pipeline itself, from an AST to a lowered module.

use super::*;

/// `source` as preprocessed, with the body left out of each function nothing
/// else is typed from: not a macro, and with a declared return type or a
/// constructor. `None` when it does not parse.
fn declarations_outline(
    filename: &str,
    source: &str,
    config: &parser::preprocessor::PreprocessorConfig,
) -> Option<String> {
    use parser::{ClassFieldKind, Modifier, TypeDeclaration};
    let file =
        parser::haxe_parser::parse_haxe_file_with_config(filename, source, true, true, config)
            .ok()?;
    let text = parser::preprocessor::preprocess(source, config);
    let mut bodies: Vec<(usize, usize)> = file
        .declarations
        .iter()
        .filter_map(|declaration| match declaration {
            TypeDeclaration::Class(class) => Some(&class.fields),
            TypeDeclaration::Abstract(declared) => Some(&declared.fields),
            _ => None,
        })
        .flatten()
        .filter_map(|field| {
            let ClassFieldKind::Function(function) = &field.kind else {
                return None;
            };
            if field.modifiers.contains(&Modifier::Macro)
                || function.return_type.is_none() && function.name != "new"
            {
                return None;
            }
            let body = function.body.as_ref()?;
            Some((body.span.start, body.span.end))
        })
        .collect();
    bodies.sort_unstable();
    let mut outline = String::new();
    let mut from = 0;
    for (start, end) in bodies {
        outline.push_str(text.get(from..start)?);
        outline.push_str("{}");
        from = end;
    }
    outline.push_str(text.get(from..)?);
    Some(outline)
}

impl CompilationUnit {
    /// Whether this graph already holds the lowered body and its source identities.
    pub fn has_typed_file(&self, filename: &str) -> bool {
        self.compiled_files
            .contains_key(&source_file_identity(filename))
    }

    /// Whether this graph holds the file lowered with its bodies, which a file
    /// reached as a declaration-only import is not.
    pub fn has_full_typed_file(&self, filename: &str) -> bool {
        let identity = source_file_identity(filename);
        self.has_typed_file(filename)
            && !self.declaration_imports.contains(&identity)
            && !self.lazy_builds.contains_key(&identity)
    }

    /// Select the page of a persistent editor graph. Callers must start a
    /// new unit when any source or compiler setting in that graph changes.
    pub fn set_editor_entry(&mut self, filename: &str) {
        assert!(
            self.config.typecheck_only,
            "editor reuse requires typecheck-only mode"
        );
        let identity = source_file_identity(filename);
        self.settled_editor_imports.extend(
            self.failed_attempts
                .iter()
                .map(|name| source_file_identity(name)),
        );
        self.settled_editor_imports
            .extend(self.user_files.iter().filter_map(|file| {
                let path = source_file_identity(&file.filename);
                (path != identity
                    && self.file_id_by_filename.contains_key(&file.filename)
                    && !self.compiled_files.contains_key(&path))
                .then_some(path)
            }));
        self.settled_editor_imports.remove(&identity);
        self.editor_entry = Some(identity);
    }

    /// The text `filename` was typed from.
    pub fn source_text(&self, filename: &str) -> Option<&str> {
        self.file_source_by_filename
            .get(filename)
            .map(String::as_str)
    }

    /// Whether `source` differs from the text `filename` was typed from only
    /// inside the bodies of functions that declare what they return, which
    /// leaves every declaration this graph holds as it was.
    pub fn differs_only_in_bodies(&self, filename: &str, source: &str) -> bool {
        let Some(typed) = self.source_text(filename) else {
            return false;
        };
        let config = self.preprocessor_config_for(filename);
        let outline = |text: &str| declarations_outline(filename, text, &config);
        outline(typed)
            .zip(outline(source))
            .is_some_and(|(before, after)| before == after)
    }

    /// Lowers an entry file this editor graph has already typed once more, from `source`, keeping
    /// the graph's typed imports: a request that needs another pass over the file, such as a
    /// display compile at a new cursor or after an edit, pays for that file alone. The new pass
    /// types over the symbols the last one declared, as a retried file does.
    pub fn relower_editor_entry(
        &mut self,
        filename: &str,
        source: &str,
    ) -> Result<Vec<TypedFile>, Vec<CompilationError>> {
        let identity = source_file_identity(filename);
        let parsed = self.parse_file(filename, source).map_err(|error| {
            vec![CompilationError {
                message: format!("Parse error: {error}"),
                location: SourceLocation::unknown(),
                category: ErrorCategory::ParseError,
                suggestion: None,
                related_errors: Vec::new(),
            }]
        })?;
        self.compiled_files.remove(&identity);
        self.declaration_imports.remove(&identity);
        self.lazy_builds.remove(&identity);
        match self
            .user_files
            .iter_mut()
            .find(|file| source_file_identity(&file.filename) == identity)
        {
            Some(slot) => *slot = parsed,
            None => self.user_files.push(parsed),
        }
        self.file_source_by_filename
            .insert(filename.to_string(), source.to_string());
        self.macro_dependencies.refresh_source(filename);
        let retried = self.failed_attempts.insert(filename.to_string());
        self.set_editor_entry(filename);
        let result = self.lower_to_tast();
        if retried {
            self.failed_attempts.remove(filename);
        }
        result
    }

    /// Whether the module at `file`, or one it needs that nothing has loaded,
    /// refers to the module identified by `target`.
    fn module_needs(&self, file: &Path, target: &Path) -> bool {
        let mut queue = vec![file.to_path_buf()];
        let mut seen = BTreeSet::new();
        while let Some(file) = queue.pop() {
            let name = file.to_string_lossy().into_owned();
            if !seen.insert(source_file_identity(&name)) {
                continue;
            }
            let Some(parsed) = self
                .read_source(&file)
                .ok()
                .and_then(|source| self.parse_for_names(&name, &source))
            else {
                continue;
            };
            for referenced in Self::referenced_names(&parsed) {
                let Some(next) = self
                    .namespace_resolver
                    .resolve_qualified_path_to_file_force(&referenced)
                else {
                    continue;
                };
                if source_file_identity(&next.to_string_lossy()) == target {
                    return true;
                }
                if !self.namespace_resolver.is_file_loaded(&next) {
                    queue.push(next);
                }
            }
        }
        false
    }

    /// Compile a single file using shared state (string interner, symbol table, namespace resolver, etc.)
    /// This ensures symbols from different files can see each other
    ///
    /// If `skip_pre_registration` is true, assumes types have already been pre-registered
    /// and skips the first pass in lower_file.

    pub(crate) fn compile_file_with_shared_state_ex(
        &mut self,
        filename: &str,
        source: &str,
        skip_pre_registration: bool,
        skip_stdlib_merge: bool,
    ) -> Result<TypedFile, Vec<CompilationError>> {
        use parser::parse_haxe_file_with_diagnostics;

        // Skip if already successfully compiled - return cached TypedFile
        if let Some(cached) = self.compiled_files.get(&source_file_identity(filename)) {
            return Ok(cached.clone());
        }

        // Parse the file
        let t_parse = profile_timer(self.config.profile_typecheck);
        let haxe_file = self.parse_file(filename, source).map_err(|e| {
            vec![CompilationError {
                message: format!("Parse error: {}", e),
                location: SourceLocation::unknown(),
                category: ErrorCategory::ParseError,
                suggestion: None,
                related_errors: Vec::new(),
            }]
        })?;
        add_profile_ms(&mut self.typecheck_timings.file_parse_ms, t_parse);
        // Wrap in ParseResult-like struct for compatibility
        struct ParseResultShim {
            file: parser::HaxeFile,
        }
        let parse_result = ParseResultShim { file: haxe_file };

        self.compile_ast_with_shared_state(
            filename,
            source,
            &parse_result.file,
            skip_pre_registration,
            skip_stdlib_merge,
            false,
        )
    }

    /// `user_file`: the file is one of the unit's own, not an import.
    pub(crate) fn compile_ast_with_shared_state(
        &mut self,
        filename: &str,
        source: &str,
        ast_file: &parser::HaxeFile,
        skip_pre_registration: bool,
        skip_stdlib_merge: bool,
        user_file: bool,
    ) -> Result<TypedFile, Vec<CompilationError>> {
        use crate::tast::ast_lowering::AstLowering;
        crate::macro_system::context_api::register_file_contents(filename, source);
        if self.config.profile_typecheck {
            self.typecheck_timings.files_seen += 1;
        }
        let profile_file_detail = self.config.profile_typecheck
            && std::env::var_os("RAYZOR_PROFILE_TYPECHECK_FILES").is_some();
        let file_total = profile_timer(profile_file_detail);
        let _editor_file_profile =
            (profile_file_detail && self.config.typecheck_only).then(|| EditorFileProfile {
                filename,
                started: Instant::now(),
            });
        let mut file_ast_ms = 0.0;
        let mut file_hir_ms = 0.0;
        let mut file_mir_prep_ms = 0.0;
        let mut file_mir_ms = 0.0;
        let mut file_merge_ms = 0.0;
        let identity = source_file_identity(filename);
        if self.file_macro_diagnostics.remove(&identity).is_some() {
            self.macro_diagnostics = self
                .file_macro_diagnostics
                .values()
                .flatten()
                .cloned()
                .collect();
        }
        let retryable_import = skip_stdlib_merge
            && !self
                .user_files
                .iter()
                .any(|file| source_file_identity(&file.filename) == identity);

        let mut annotated;
        let ast_file = if self.global_metadata.is_empty() {
            ast_file
        } else {
            annotated = ast_file.clone();
            for metadata in &self.global_metadata {
                metadata.apply(&mut annotated);
            }
            &annotated
        };

        // Type headers and sibling declarations supply signatures to the entry.
        let entry_name = Path::new(filename)
            .file_stem()
            .and_then(|name| name.to_str());
        let entry_index = ast_file.declarations.iter().position(|decl| {
            matches!(decl, parser::TypeDeclaration::Class(class)
            if Some(class.name.as_str()) == entry_name
                && class.fields.iter().any(|field| {
                    matches!(&field.kind, parser::ClassFieldKind::Function(function)
                        if function.name == "main")
                }))
        });
        let ordered_ast;
        let ast_file = if let Some(index) = entry_index.filter(|_| ast_file.declarations.len() > 1)
        {
            ordered_ast = {
                let mut file = ast_file.clone();
                let entry = file.declarations.remove(index);
                file.declarations.sort_by_key(|declaration| {
                    !matches!(
                        declaration,
                        parser::TypeDeclaration::Interface(_)
                            | parser::TypeDeclaration::Typedef(_)
                            | parser::TypeDeclaration::Enum(_)
                    )
                });
                file.declarations.push(entry);
                file
            };
            &ordered_ast
        } else {
            ast_file
        };

        // Allocate (or look up) a compilation-level file_id for this file.
        // Previously hardcoded to FileId(0), which caused every TypedExpression
        // span in every file (Main.hx, BPETokenizer.hx, GenerationLoop.hx,
        // …) to carry the same file_id=0 — see
        // bugs_diagnostic_span_file_id_always_zero. The counter is monotonic
        // in arrival order; the filename map dedupes when the same file is
        // re-entered (e.g. via `compiled_files` cache lookup downstream).
        let file_id_u32 = *self
            .file_id_by_filename
            .entry(filename.to_string())
            .or_insert_with(|| {
                let id = self.next_file_id;
                self.next_file_id += 1;
                id
            });
        // Capture the EXACT source bytes the span_converter sees so the
        // renderer's source_map can use the same bytes for ariadne's
        // byte_offset → line/column resolution.
        self.file_source_by_filename
            .entry(filename.to_string())
            .or_insert_with(|| source.to_string());
        let file_id = diagnostics::FileId::new(file_id_u32 as usize);

        // Extract type info from AST for BLADE cache (before macros may modify it)
        if self.config.enable_cache {
            let type_info = bsym::extract_type_info_from_ast(ast_file);
            self.last_compiled_type_info = Some(type_info);
        }

        // Stage 1.5: Macro expansion (if enabled)
        let t_macro = profile_timer(self.config.profile_typecheck);
        let macro_expansion_needed = (self.config.pipeline_config.enable_macro_expansion
            || self.editor_preview && !retryable_import)
            && self.macro_expansion_may_apply(ast_file);
        // Typer-dependent macro calls parked by expansion; lowering re-expands
        // them at their sites. The expander must outlive `lowering` below.
        let mut deferred_macro_calls: Vec<crate::macro_system::expander::DeferredMacroCall> =
            Vec::new();
        let mut defined_types: Vec<crate::macro_system::context_api::DefinedType> = Vec::new();
        let mut deferred_macro_expander: Option<
            std::cell::RefCell<crate::macro_system::MacroExpander>,
        > = None;
        let ast_file_owned;
        let ast_file = if macro_expansion_needed {
            if self.editor_preview {
                let modules: Vec<_> = self
                    .loaded_import_haxe_files
                    .iter()
                    .filter_map(|file| {
                        let module = Path::new(&file.filename).file_stem()?.to_str()?;
                        Some(
                            file.package
                                .as_ref()
                                .map(|package| {
                                    package
                                        .path
                                        .iter()
                                        .map(String::as_str)
                                        .chain(std::iter::once(module))
                                        .collect::<Vec<_>>()
                                        .join(".")
                                })
                                .unwrap_or_else(|| module.to_string()),
                        )
                    })
                    .collect();
                for module in modules {
                    let _ = self.load_initialization_macro_modules(&module);
                }
            }
            // Macros read user and import files as macro code sees them,
            // `#if macro` members included; the file being compiled keeps
            // its own parse.
            let generic_build_modules: Vec<HaxeFile> = ast_file
                .imports
                .iter()
                .filter_map(|import| {
                    let file = self
                        .namespace_resolver
                        .resolve_qualified_path_to_file_force(&import.path.join("."))?;
                    let source = self.read_source(&file).ok()?;
                    if !source.contains("@:genericBuild") {
                        return None;
                    }
                    self.parse_file(&file.to_string_lossy(), &source).ok()
                })
                .collect();
            // Build helpers have dependencies that exist only under `#if macro`.
            // Load that graph before making the interpreter's class registry.
            let mut build_roots: BTreeSet<_> = std::iter::once(ast_file)
                .chain(generic_build_modules.iter())
                .flat_map(build_macro_module_paths)
                .collect();
            // `@:autoBuild` inherited from a type of another module.
            let mut inherited = Vec::new();
            for (_, builds) in crate::macro_system::build_macros::inherited_auto_builds(
                ast_file,
                &self.macro_class_registry(),
            ) {
                for (_, meta) in &builds {
                    build_call_module_paths(meta, &mut inherited);
                }
            }
            build_roots.extend(inherited);
            // A module declaring `macro function`s runs with its own imports and
            // `using`s, which reach the interpreter only through its graph.
            build_roots.extend(
                self.loaded_import_haxe_files
                    .iter()
                    .filter(|file| declares_macro_functions(file))
                    .filter_map(module_path_of),
            );
            // A `macro function` without a body is implemented in the macro-context
            // file of its module.
            let bodiless_modules: Vec<String> = self
                .user_files
                .iter()
                .chain(self.loaded_import_haxe_files.iter())
                .chain(std::iter::once(ast_file))
                .filter(|file| declares_bodiless_macros(file))
                .filter_map(module_path_of)
                .collect();
            build_roots.extend(bodiless_modules.iter().cloned());
            let scope = crate::macro_system::profile::enter("driver: macro module graph");
            for root in &build_roots {
                if let Err(error) = self.load_initialization_macro_modules(root) {
                    debug!("Cannot load macro dependencies for {root}: {error}");
                }
            }
            drop(scope);
            let scope = crate::macro_system::profile::enter("driver: macro views");
            let current_view = self.macro_context_view(ast_file, None);
            // A module named only in `@:build(pkg.Mod.f())` is never imported,
            // so its macros would be unknown when the build runs.
            let build_modules: Vec<Arc<HaxeFile>> = std::iter::once(ast_file)
                .chain(generic_build_modules.iter())
                .flat_map(build_macro_module_paths)
                .filter_map(|path| {
                    let file = self.namespace_resolver.resolve_macro_module_file(&path)?;
                    let name = file.to_string_lossy().to_string();
                    let source = self.read_source(&file).ok()?;
                    let parsed = self.parse_file(&name, &source).ok()?;
                    Some(match self.macro_context_view(&parsed, None) {
                        Some(view) => view,
                        None => Arc::new(parsed),
                    })
                })
                .collect();
            // What macro code sees of a module that has a variant file is that file.
            let variant_modules: Vec<Arc<HaxeFile>> = bodiless_modules
                .iter()
                .filter_map(|path| {
                    let file = self.namespace_resolver.resolve_macro_module_file(path)?;
                    let name = file.to_string_lossy().to_string();
                    let source = self.read_source(&file).ok()?;
                    let parsed = self.parse_file(&name, &source).ok()?;
                    Some(match self.macro_context_view(&parsed, None) {
                        Some(view) => view,
                        None => Arc::new(parsed),
                    })
                })
                .collect();
            let (mut class_registry, mut macro_registry) = self.macro_module_registries();
            let views = |files: &'_ [HaxeFile]| -> Vec<Option<Arc<HaxeFile>>> {
                files
                    .iter()
                    .map(|file| self.macro_context_view(file, None))
                    .collect()
            };
            let generic_views = views(&generic_build_modules);
            let user_views = views(&self.user_files);
            let import_hx_views = views(&self.import_hx_files);
            let loaded_views = views(&self.loaded_import_haxe_files);
            drop(scope);
            let scope = crate::macro_system::profile::enter("driver: register macro classes");
            class_registry.register_files(&self.user_files);
            class_registry.register_files(&self.loaded_import_haxe_files);
            class_registry.register_files(&generic_build_modules);
            class_registry
                .register_macro_views(seen_by_macros(&generic_build_modules, &generic_views));
            class_registry.register_files(build_modules.iter().map(|file| &**file));
            class_registry.register_files(&self.stdlib_files);
            class_registry
                .register_macro_views(seen_by_macros(&self.import_hx_files, &import_hx_views));
            class_registry.register_macro_views(seen_by_macros(
                &self.loaded_import_haxe_files,
                &loaded_views,
            ));
            class_registry.register_file(ast_file);
            class_registry.register_macro_views(current_view.as_deref());
            class_registry.register_files(variant_modules.iter().map(|file| &**file));
            // Macros of user files, macro modules and imports are callable
            // too (`import tink.Json` + `tink.Json.parse(...)`). The last
            // declaration of a name wins, and a macro module's wins over a
            // build module's.
            for module in &build_modules {
                let _ = macro_registry.scan_and_register_missing(module);
            }
            for file in seen_by_macros(&generic_build_modules, &generic_views)
                .chain(seen_by_macros(&self.user_files, &user_views))
                .chain(seen_by_macros(
                    &self.loaded_import_haxe_files,
                    &loaded_views,
                ))
                .chain(current_view.as_deref())
            {
                let _ = macro_registry.scan_and_register(file, &file.filename);
            }
            for file in self
                .user_files
                .iter()
                .chain(self.loaded_import_haxe_files.iter())
                .chain(std::iter::once(ast_file))
            {
                let _ = macro_registry.register_bodiless_macros(file, &class_registry);
            }
            drop(scope);
            // One file reached by two spellings (entry and import) is one key.
            let file_key = std::fs::canonicalize(filename)
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_else(|_| filename.to_string());
            let replay = self.macro_state_by_file.get(&file_key).cloned();
            let lock = |s: &crate::macro_system::class_registry::MacroStatics| {
                s.lock().map(|m| m.clone()).unwrap_or_default()
            };
            let before = lock(&self.macro_statics);
            // A retried file starts from the state its first expansion started
            // from, in the entries that expansion changed alone: what other
            // modules left in the meantime stays.
            if let Some((undo, redo)) = &replay
                && let Ok(mut statics) = self.macro_statics.lock()
            {
                for key in redo.keys() {
                    match undo.get(key) {
                        Some(value) => statics.insert(key.clone(), value.clone()),
                        None => statics.remove(key),
                    };
                }
            }
            let scope = crate::macro_system::profile::enter("driver: expand_macros_keep");
            let (mut expansion, kept_expander) = crate::macro_system::expander::expand_macros_keep(
                ast_file.clone(),
                class_registry,
                macro_registry,
            );
            drop(scope);
            match replay {
                Some((_, redo)) => {
                    if let Ok(mut statics) = self.macro_statics.lock() {
                        statics.extend(redo);
                    }
                    expansion.hooks.clear();
                }
                None => {
                    let after = lock(&self.macro_statics);
                    let redo: BTreeMap<_, _> = after
                        .iter()
                        .filter(|(key, value)| before.get(*key) != Some(*value))
                        .map(|(key, value)| (key.clone(), value.clone()))
                        .collect();
                    let undo: BTreeMap<_, _> = redo
                        .keys()
                        .filter_map(|key| Some((key.clone(), before.get(key)?.clone())))
                        .collect();
                    self.macro_hooks_by_file
                        .insert(file_key.clone(), expansion.hooks.clone());
                    self.macro_state_by_file.insert(file_key, (undo, redo));
                }
            }
            deferred_macro_calls = expansion.deferred.clone();
            defined_types = expansion.defined_types.clone();
            if kept_expander.registry().macro_count() != 0
                || kept_expander.has_generic_builds()
                || kept_expander.has_deferred_builds()
            {
                deferred_macro_expander = Some(std::cell::RefCell::new(kept_expander));
            }
            // Surface macro expansion diagnostics to the user, not just to
            // debug logs. A silent fallthrough is much worse than a loud
            // error — a failed macro call otherwise routes to a regular
            // method (often the stdlib namesake) with no indication the
            // macro didn't run.
            for diagnostic in &mut expansion.diagnostics {
                let (path, text) =
                    crate::macro_system::context_api::named_file(diagnostic.location.file_id)
                        .map(|(path, contents)| {
                            let text = contents
                                .map(|s| s.to_string())
                                .or_else(|| self.read_source(&path).ok())
                                .unwrap_or_default();
                            (path, text)
                        })
                        .unwrap_or_else(|| (filename.to_string(), source.to_string()));
                let id = *self
                    .file_id_by_filename
                    .entry(path.clone())
                    .or_insert_with(|| {
                        let id = self.next_file_id;
                        self.next_file_id += 1;
                        id
                    });
                self.file_source_by_filename
                    .entry(path)
                    .or_insert_with(|| text.clone());
                let at = (diagnostic.location.byte_offset as usize).min(text.len());
                let before = &text.as_bytes()[..at];
                diagnostic.location = SourceLocation::new(
                    id,
                    1 + before.iter().filter(|&&b| b == b'\n').count() as u32,
                    (at - before
                        .iter()
                        .rposition(|&b| b == b'\n')
                        .map_or(0, |p| p + 1)
                        + 1) as u32,
                    at as u32,
                );
            }
            for diagnostic in &mut expansion.diagnostics {
                if let Some(call) = &mut diagnostic.call_site {
                    let at = (call.byte_offset as usize).min(source.len());
                    let before = &source.as_bytes()[..at];
                    *call = SourceLocation::new(
                        file_id_u32,
                        1 + before.iter().filter(|&&b| b == b'\n').count() as u32,
                        (at - before
                            .iter()
                            .rposition(|&b| b == b'\n')
                            .map_or(0, |p| p + 1)
                            + 1) as u32,
                        at as u32,
                    );
                }
            }
            if !expansion.diagnostics.is_empty() {
                self.file_macro_diagnostics
                    .entry(identity.clone())
                    .or_default()
                    .extend(expansion.diagnostics.iter().cloned());
                self.macro_diagnostics
                    .extend(expansion.diagnostics.iter().cloned());
            }
            let mut macro_diagnostics: Vec<diagnostics::Diagnostic> = Vec::new();
            // The expander re-walks a dirty declaration once per iteration and
            // records the same failure each time, so the batch repeats itself.
            let mut seen_macro_diags: std::collections::BTreeSet<(String, u32, u32)> =
                std::collections::BTreeSet::new();
            for diag in &expansion.diagnostics {
                // Info is a per-macro registration trace and would spam.
                if matches!(diag.severity, crate::macro_system::MacroSeverity::Info) {
                    continue;
                }
                let severity = match diag.severity {
                    crate::macro_system::MacroSeverity::Error => {
                        diagnostics::DiagnosticSeverity::Error
                    }
                    crate::macro_system::MacroSeverity::Warning => {
                        diagnostics::DiagnosticSeverity::Warning
                    }
                    crate::macro_system::MacroSeverity::Info => {
                        diagnostics::DiagnosticSeverity::Info
                    }
                };
                let loc = &diag.location;
                let pos = diagnostics::SourcePosition::new(
                    loc.line.max(1) as usize,
                    loc.column.max(1) as usize,
                    loc.byte_offset as usize,
                );
                let end_pos = diagnostics::SourcePosition::new(
                    loc.line.max(1) as usize,
                    (loc.column.max(1) + 1) as usize,
                    (loc.byte_offset + 1) as usize,
                );
                if !seen_macro_diags.insert((diag.message.clone(), loc.line, loc.column)) {
                    continue;
                }
                let span = diagnostics::SourceSpan::new(
                    pos,
                    end_pos,
                    diagnostics::FileId::new(loc.file_id as usize),
                );
                macro_diagnostics.push(diagnostics::Diagnostic {
                    severity,
                    code: Some("MACRO".to_string()),
                    message: format!("macro expansion in {}: {}", filename, diag.message),
                    span,
                    labels: Vec::new(),
                    suggestions: Vec::new(),
                    notes: Vec::new(),
                    help: Vec::new(),
                });
                if matches!(diag.severity, crate::macro_system::MacroSeverity::Error) {
                    debug!("Macro expansion error in {}: {}", filename, diag.message);
                }
            }
            // PRINT them. Collecting alone only stores for cache replay, so the
            // reason a macro did not run was never shown: the macro's own
            // definition is stripped after expansion, and the user saw nothing
            // but `Cannot find name '<macro>'` at the call site.
            if !macro_diagnostics.is_empty() {
                self.print_mir_diagnostics(&macro_diagnostics);
            }
            let macro_errors: Vec<CompilationError> = expansion
                .diagnostics
                .iter()
                .filter(|diag| matches!(diag.severity, crate::macro_system::MacroSeverity::Error))
                .map(|diag| CompilationError {
                    message: format!("[E0700] {}", diag.message),
                    location: diag.location,
                    category: ErrorCategory::MacroExpansionError,
                    suggestion: None,
                    related_errors: Vec::new(),
                })
                .collect();
            if !macro_errors.is_empty() {
                // Definitions are stripped by expansion. Lowering the failed
                // call afterwards would replace its cause with a name error.
                // An editor lowers anyway, so the rest of the file still
                // answers; the errors are reported with the compile's.
                if !self.config.continue_after_macro_errors {
                    return Err(macro_errors);
                }
                self.deferred_errors.extend(macro_errors);
            }
            if expansion.expansions_count > 0 {
                debug!(
                    "Macro expansion: {} macros expanded in {}",
                    expansion.expansions_count, filename
                );
            }
            // Expansion positions are byte offsets until tied to this source file.
            for origin in &mut expansion.expansion_origins {
                let offset = origin.call_span.start.min(source.len());
                let before = &source.as_bytes()[..offset];
                origin.call_site = SourceLocation::new(
                    file_id_u32,
                    1 + before.iter().filter(|&&b| b == b'\n').count() as u32,
                    (offset
                        - before
                            .iter()
                            .rposition(|&b| b == b'\n')
                            .map_or(0, |p| p + 1)
                        + 1) as u32,
                    offset as u32,
                );
            }
            self.macro_expansions.extend(expansion.expansion_origins);
            self.dedupe_macro_expansions();
            self.macro_hooks.extend(expansion.hooks);
            // A type named only in a macro's output (`new $tPath(...)`) was
            // never seen by the import scan; its module loads before lowering,
            // as a failed attempt would run the file's macros again.
            // An entry naming its own module is first typed by the import loop.
            let is_user_file = self
                .user_files
                .iter()
                .any(|file| source_file_identity(&file.filename) == source_file_identity(filename));
            // An import that fails is compiled again after what it was missing,
            // so ahead of that it takes only modules nothing has loaded yet and
            // that do not need it to be lowered first.
            let is_import = skip_stdlib_merge && !is_user_file;
            if expansion.expansions_count > 0 {
                let mut named_before = Vec::new();
                collect_qualified_type_refs_from_ast(ast_file, &mut named_before);
                let mut introduced = Vec::new();
                collect_qualified_type_refs_from_ast(&expansion.file, &mut introduced);
                // User files compile in their own order, never nested here.
                let user_paths: std::collections::BTreeSet<_> = self
                    .user_files
                    .iter()
                    .map(|file| source_file_identity(&file.filename))
                    .chain(std::iter::once(source_file_identity(filename)))
                    .collect();
                introduced.retain(|path| {
                    !named_before.contains(path)
                        && self
                            .namespace_resolver
                            .resolve_qualified_path_to_file_force(path)
                            .is_some_and(|file| {
                                !user_paths.contains(&source_file_identity(&file.to_string_lossy()))
                                    && (!is_import
                                        || !self.namespace_resolver.is_file_loaded(&file)
                                            && !self.module_needs(&file, &identity))
                            })
                });
                if !introduced.is_empty() {
                    // The nested compiles overwrite this file's cache record.
                    let type_info = self.last_compiled_type_info.take();
                    let scope =
                        crate::macro_system::profile::enter("driver: load introduced modules");
                    let _ = self.load_imports_efficiently(&introduced);
                    drop(scope);
                    self.last_compiled_type_info = type_info;
                }
            }
            ast_file_owned = expansion.file;
            &ast_file_owned
        } else {
            if self.config.profile_typecheck && self.config.pipeline_config.enable_macro_expansion {
                self.typecheck_timings.macro_skipped_files += 1;
            }
            ast_file
        };
        add_profile_ms(&mut self.typecheck_timings.macro_ms, t_macro);

        // Lower to TAST using the SHARED state
        // NOTE: AstLowering needs an Rc<RefCell<StringInterner>> for TypedFile
        // We create a dummy one here - the actual interning happens via the &mut reference
        // TODO: Refactor CompilationUnit to store string_interner as Rc<RefCell<>> from the start
        let dummy_interner_rc = Rc::new(RefCell::new(StringInterner::new()));

        let mut lowering = AstLowering::new(
            &mut self.string_interner,
            dummy_interner_rc,
            &mut self.symbol_table,
            &self.type_table,
            &mut self.scope_tree,
            &mut self.namespace_resolver,
            &mut self.import_resolver,
        );

        // Skip pre-registration if requested (types already registered by CompilationUnit)
        lowering.set_skip_pre_registration(skip_pre_registration);
        lowering.retrying_failed_attempt = self.failed_attempts.contains(filename);
        lowering.incomplete_classes = self.incomplete_classes.clone();
        // Only the import loop passes skip_stdlib_merge, and it retries.
        lowering.retryable_import = retryable_import;
        lowering.user_file = user_file;
        lowering.lazy_builds = self.config.lazy_import_builds
            && !user_file
            && !self
                .user_files
                .iter()
                .any(|file| source_file_identity(&file.filename) == identity)
            && !self.demanded_builds.contains(&identity);
        lowering.unbuilt_classes = self.lazy_builds.values().flatten().cloned().collect();

        // CompilationUnit manages stdlib loading itself via load_stdlib() and the
        // later stdlib MIR merge. Re-loading the stdlib inside AstLowering causes
        // the uncached path to pull in a different symbol/method set than the
        // cached path, which changes bundle contents and breaks DeltaBlue parity.
        lowering.set_skip_stdlib_loading(true);
        lowering.recover_macro_errors = self.config.typecheck_only;
        lowering.collect_missing_modules = self.config.typecheck_only && user_file;

        // Declared-static-signature index: lets call sites type statics whose
        // declaring file lowers later (no untyped-placeholder decay).
        lowering.set_static_sig_index(Rc::clone(&self.static_sig_index));
        lowering.seed_const_generics(
            self.user_files
                .iter()
                .chain(self.loaded_import_haxe_files.iter()),
        );

        lowering.set_defined_types(defined_types);

        // Re-expansion of typer-dependent macro calls at their sites.
        if let Some(ref expander_cell) = deferred_macro_expander {
            lowering.set_deferred_macros(expander_cell, std::mem::take(&mut deferred_macro_calls));
        }

        // Seed class_fields from previously compiled files.
        // Only seed classes that have actual fields — empty entries interfere with
        // static method resolution by making the class "exist" in class_fields but
        // with no matching field, causing the static method to fall through to a
        // generic path instead of the stdlib dispatch.
        if !self.global_class_fields.is_empty() {
            let non_empty: BTreeMap<_, _> = self
                .global_class_fields
                .iter()
                .filter(|(_, fields)| !fields.is_empty())
                .map(|(k, v)| (*k, v.clone()))
                .collect();
            if !non_empty.is_empty() {
                lowering.seed_class_fields(&non_empty);
            }
        }

        lowering.initialize_span_converter_with_filename(
            file_id.as_usize() as u32,
            source.to_string(),
            filename.to_string(),
        );

        let t_ast_lower = profile_timer(self.config.profile_typecheck);
        let mut lowered = lowering.lower_file(ast_file);
        // A member synthesized on a type whose module has not compiled yet
        // stands in for one its build has still to add: retry after it.
        if retryable_import
            && lowered.is_ok()
            && let Some(type_name) = lowering.incomplete_member_owner.take()
        {
            lowered = Err(crate::tast::ast_lowering::LoweringError::UnresolvedType {
                type_name,
                location: crate::tast::SourceLocation::unknown(),
            });
        }
        self.missing_modules = if lowered.is_err() && lowering.collect_missing_modules {
            lowering.missing_module_names()
        } else {
            Vec::new()
        };
        let partial = lowering.partial_typed_file.take();
        let skipped_builds = std::mem::take(&mut lowering.skipped_builds);
        if !lowering.editor_macro_diagnostics.is_empty() {
            self.file_macro_diagnostics
                .entry(identity.clone())
                .or_default()
                .extend(lowering.editor_macro_diagnostics.iter().cloned());
            self.macro_diagnostics
                .append(&mut lowering.editor_macro_diagnostics);
        }
        file_ast_ms = finish_profile_ms(&mut self.typecheck_timings.ast_lower_ms, t_ast_lower);

        // Export class_fields for subsequent compilations. A failed attempt
        // exports too: its members are declared, and a file compiled before
        // its retry must read `Class.staticField` as the static it is.
        // A successful retry replaces what its failed attempt exported.
        let replaces = lowered.is_ok() && self.failed_attempts.contains(filename);
        // Every type of a file that failed is incomplete until it compiles,
        // whether or not its fields were reached. Seeded entries of other
        // modules' types keep the state their own file gave them.
        let declared = declared_type_names(ast_file);
        for (class_sym, fields) in lowering.export_class_fields() {
            let own = lowering
                .symbol_qualified_name(*class_sym)
                .is_some_and(|name| declared.contains(name));
            if own && lowered.is_ok() {
                self.incomplete_classes.remove(class_sym);
            } else if own {
                self.incomplete_classes.insert(*class_sym);
            }
            if replaces {
                self.global_class_fields.insert(*class_sym, fields.clone());
            } else {
                self.global_class_fields
                    .entry(*class_sym)
                    .or_insert_with(|| fields.clone());
            }
        }
        if let Some(engine) = &deferred_macro_expander {
            for mut origin in engine.borrow_mut().take_expansion_origins() {
                let offset = origin.call_span.start.min(source.len());
                let before = &source.as_bytes()[..offset];
                origin.call_site = SourceLocation::new(
                    file_id_u32,
                    1 + before.iter().filter(|&&b| b == b'\n').count() as u32,
                    (offset
                        - before
                            .iter()
                            .rposition(|&b| b == b'\n')
                            .map_or(0, |p| p + 1)
                        + 1) as u32,
                    offset as u32,
                );
                for wrapper in &mut self.macro_expansions {
                    if wrapper.call_site.file_id == file_id_u32
                        && wrapper.expanded_span == origin.call_span
                        && wrapper.expanded_text.is_none()
                    {
                        wrapper.expanded_span = origin.expanded_span;
                        wrapper.expanded_text = origin.expanded_text.clone();
                        // An entry changed after it was kept: its key is read again.
                        self.expansion_keys = ExpansionKeys::default();
                    }
                }
                self.macro_expansions.push(origin);
            }
        }
        // Normal (non-safety) warnings: untyped empty array literals whose
        // element type stayed uncertain (never bound by a push/assign), so they
        // remain Array<Dynamic>. Always emitted — unlike ownership/safety
        // warnings these are not gated by `emit_safety_warnings`. (Last use of
        // `lowering` so its &mut borrow ends before the diagnostics push.)
        let array_warnings = lowering.take_empty_array_warnings();
        if skipped_builds.is_empty() {
            self.lazy_builds.remove(&identity);
        } else {
            self.lazy_builds.insert(identity.clone(), skipped_builds);
        }
        self.dedupe_macro_expansions();
        if let Some(partial) = &partial {
            self.record_source_symbols(partial, filename, source);
        }
        let typed_file = lowered.map_err(|e| vec![e.to_compilation_error()])?;
        for (loc, msg) in array_warnings {
            let pos = diagnostics::SourcePosition::new(
                loc.line.max(1) as usize,
                loc.column.max(1) as usize,
                loc.byte_offset as usize,
            );
            let end_pos = diagnostics::SourcePosition::new(
                loc.line.max(1) as usize,
                (loc.column.max(1) + 1) as usize,
                (loc.byte_offset + 1) as usize,
            );
            let span = diagnostics::SourceSpan::new(pos, end_pos, file_id);
            self.collected_diagnostics.push(diagnostics::Diagnostic {
                severity: diagnostics::DiagnosticSeverity::Warning,
                code: Some("W0110".to_string()),
                message: msg,
                span,
                labels: Vec::new(),
                suggestions: Vec::new(),
                notes: Vec::new(),
                help: Vec::new(),
            });
        }

        self.record_source_symbols(&typed_file, filename, source);
        let is_stdlib = filename.contains("haxe-std/") || filename.contains("haxe-std\\");
        let t_send_sync = profile_timer(self.config.profile_typecheck);
        if !is_stdlib {
            use crate::tast::send_sync_validator::SendSyncValidator;
            let validator = SendSyncValidator::new(
                &self.type_table,
                &self.symbol_table,
                &self.string_interner,
                &typed_file.classes,
            );
            let mut send_sync_errors: Vec<CompilationError> = Vec::new();
            let collect_error =
                |error: crate::tast::send_sync_validator::SendSyncError| CompilationError {
                    message: error.message.clone(),
                    location: error.source_location,
                    category: ErrorCategory::ConcurrencyError,
                    suggestion: Some(
                        "Add @:derive([Send]) or @:derive([Send, Sync]) to the type".to_string(),
                    ),
                    related_errors: Vec::new(),
                };
            for class in &typed_file.classes {
                if let Err(error) = validator.validate_class(class) {
                    send_sync_errors.push(collect_error(error));
                }
                // Soundness: a class explicitly deriving Send/Sync must have
                // fields that fulfill the trait (extern types skip — opaque).
                for error in validator.validate_derive_soundness(class) {
                    send_sync_errors.push(collect_error(error));
                }
            }
            for function in &typed_file.functions {
                if let Err(error) = validator.validate_function(function) {
                    send_sync_errors.push(collect_error(error));
                }
            }
            if !send_sync_errors.is_empty() {
                add_profile_ms(&mut self.typecheck_timings.send_sync_ms, t_send_sync);
                return Err(send_sync_errors);
            }
        } // end if !is_stdlib
        add_profile_ms(&mut self.typecheck_timings.send_sync_ms, t_send_sync);

        // Ownership analysis: use-after-move detection (user files only).
        //
        // `@:safety` is an OPT-IN (docs/architecture/MEMORY_MANAGEMENT.md): with no
        // annotation a class is runtime-managed and gets no analysis. That default
        // is what lets libraries written for the Haxe ecosystem — which alias
        // freely and assume a GC — keep compiling untouched.
        let opted_into_safety = typed_file.classes.iter().any(|c| c.has_safety_annotation());
        let t_ownership = profile_timer(self.config.profile_typecheck);
        if !is_stdlib {
            let mut ownership_diagnostics = self.check_ownership_violations(&typed_file);
            // Advisory diagnostics belong to code that asked for them; a `@:move`
            // violation is a compile error everywhere, on every path that produces
            // an artifact.
            //
            // The polarity here was inverted, and each half was reachable by
            // accident. `@:safety` SUPPRESSED a file rather than enrolling it, so
            // the annotation `@:move`'s own documentation calls a prerequisite was
            // the way to disable the checking it enables. And `emit_safety_warnings`
            // is cleared by the bundle and AOT drivers, so the artifacts we ship
            // were the only ones never checked — a program `rayzor run` rejected
            // would bundle cleanly and then run the use-after-move.
            if !opted_into_safety || !self.config.emit_safety_warnings {
                ownership_diagnostics
                    .retain(|d| matches!(d.severity, diagnostics::DiagnosticSeverity::Error));
            }
            if !ownership_diagnostics.is_empty() {
                // Print everything (so the user sees warnings AND the error
                // labels/help text), then if any diagnostic was strict
                // (`@:move`) we fail compilation with a hard error.
                self.print_mir_diagnostics(&ownership_diagnostics);
                let strict_errors: Vec<CompilationError> = ownership_diagnostics
                    .iter()
                    .filter(|d| matches!(d.severity, diagnostics::DiagnosticSeverity::Error))
                    .map(|d| CompilationError {
                        message: d.message.clone(),
                        location: SourceLocation {
                            file_id: d.span.file_id.as_usize() as u32,
                            byte_offset: d.span.start.byte_offset as u32,
                            line: d.span.start.line as u32,
                            column: d.span.start.column as u32,
                        },
                        category: ErrorCategory::OwnershipError,
                        suggestion: d.help.first().cloned(),
                        related_errors: Vec::new(),
                    })
                    .collect();
                if !strict_errors.is_empty() {
                    add_profile_ms(&mut self.typecheck_timings.ownership_ms, t_ownership);
                    return Err(strict_errors);
                }
            }
        }
        add_profile_ms(&mut self.typecheck_timings.ownership_ms, t_ownership);

        if self.config.typecheck_only {
            self.compiled_files
                .insert(source_file_identity(filename), typed_file.clone());
            return Ok(typed_file);
        }

        // `> A` extensions typed before A's fields were known.
        self.type_table
            .borrow_mut()
            .merge_structural_intersections();

        // Lower to HIR — pass loaded stdlib typed files so cross-file
        // static inline var references can be resolved
        use crate::ir::tast_to_hir::lower_tast_to_hir_with_imports;
        let import_refs: Vec<&crate::tast::node::TypedFile> =
            self.loaded_stdlib_typed_files.iter().collect();
        // (import_refs passed for inline var seeding)
        let t_hir = profile_timer(self.config.profile_typecheck);
        let hir_module = match lower_tast_to_hir_with_imports(
            &typed_file,
            &self.symbol_table,
            &self.type_table,
            &mut self.string_interner,
            None, // No semantic graphs for now
            &import_refs,
            &self.global_inline_vars,
        ) {
            Ok(module) => module,
            Err(errors) => {
                add_profile_ms(&mut self.typecheck_timings.hir_ms, t_hir);
                return Err(errors
                    .into_iter()
                    .map(|e| CompilationError {
                        message: e.message,
                        location: e.location,
                        category: ErrorCategory::TypeError,
                        suggestion: None,
                        related_errors: Vec::new(),
                    })
                    .collect::<Vec<_>>());
            }
        };
        file_hir_ms = finish_profile_ms(&mut self.typecheck_timings.hir_ms, t_hir);

        // Set source file path on HIR module for stack trace source info
        let mut hir_module = hir_module;
        hir_module.metadata.source_file = filename.to_string();

        // Check if this file contains ONLY extern class declarations BEFORE MIR lowering.
        // Extern class files only need TAST+HIR for type system registration (symbol scopes,
        // method signatures). Their runtime code is provided by build_stdlib() from Rust
        // implementations. Generating MIR stubs here would create function entries with wrong
        // signatures (0-param stubs for methods that need a receiver), breaking codegen.
        let t_extern_check = profile_timer(self.config.profile_typecheck);
        {
            use crate::tast::symbols::SymbolFlags;
            let has_non_extern_class = typed_file.classes.iter().any(|c| {
                !self
                    .symbol_table
                    .get_symbol(c.symbol_id)
                    .map(|s| s.flags.contains(SymbolFlags::EXTERN))
                    .unwrap_or(false)
            });
            let has_non_extern_abstract = typed_file.abstracts.iter().any(|a| {
                !self
                    .symbol_table
                    .get_symbol(a.symbol_id)
                    .map(|s| s.flags.contains(SymbolFlags::EXTERN))
                    .unwrap_or(false)
            });
            let has_extern_decls =
                !typed_file.classes.is_empty() || !typed_file.abstracts.is_empty();
            // An extern class may still declare a concrete (non-`@:native`) method
            // with a body — e.g. a small helper over other extern methods. Those
            // bodies need MIR: the per-method guards in hir_to_mir already skip the
            // bodyless extern methods, so only the concrete ones get lowered.
            let has_concrete_method = typed_file
                .classes
                .iter()
                .flat_map(|c| c.methods.iter())
                .chain(typed_file.abstracts.iter().flat_map(|a| a.methods.iter()))
                .any(|m| !m.body.is_empty());
            let is_extern_only = has_extern_decls
                && !has_non_extern_class
                && !has_non_extern_abstract
                && !has_concrete_method
                && typed_file.functions.is_empty()
                && typed_file.enums.is_empty();
            if is_extern_only {
                debug!(
                    "[EXTERN_ONLY] Skipping MIR for extern-only file: {}",
                    filename
                );
                self.compiled_files
                    .insert(source_file_identity(filename), typed_file.clone());
                add_profile_ms(&mut self.typecheck_timings.extern_check_ms, t_extern_check);
                return Ok(typed_file);
            }
        }
        add_profile_ms(&mut self.typecheck_timings.extern_check_ms, t_extern_check);

        // Lower to MIR
        // Use lower_hir_to_mir_with_function_map to:
        // 1. Pass external function references from previously compiled stdlib files
        // 2. Collect function mappings for stdlib files so user code can call them
        use crate::ir::hir_to_mir::lower_hir_to_mir_with_function_map;

        // Check if this is a stdlib file BEFORE lowering so we can decide whether
        // to collect function mappings
        let is_stdlib_file = filename.contains("haxe-std")
            || filename.contains("/haxe-std/")
            || filename.contains("\\haxe-std\\");

        debug!(
            "[MIR_LOWER] filename='{}', is_stdlib_file={}, classes={}",
            filename,
            is_stdlib_file,
            typed_file.classes.len()
        );

        // For user files, pass the stdlib function map so they can call stdlib functions
        // For stdlib files, pass an empty map (they can call each other once we accumulate the map)
        let external_functions = if is_stdlib_file {
            // Stdlib files can call previously compiled stdlib functions
            self.stdlib_function_map.clone()
        } else {
            // User files can call all compiled stdlib functions
            self.stdlib_function_map.clone()
        };

        // Name-based external function map for cross-file lookups where SymbolIds differ
        let external_functions_by_name = self.stdlib_function_name_map.clone();

        let stdlib_mapping = self.compiler_plugin_registry.build_combined_mapping();

        let t_mir_prep = profile_timer(self.config.profile_typecheck);
        let constructor_param_counts = self.import_constructor_param_counts.clone();
        let external_function_param_types = self.import_function_param_types.clone();

        // Seed cross-file property accessors from loaded stdlib typed files.
        // Extern-only files like sys/thread/Tls.hx skip MIR generation (handled
        // by `is_extern_only` above) so their property fields never reach
        // MirContext::register_class_metadata. Without this seed, user code
        // like `tls.value` falls through to a "field not found" error.
        // Equivalent to the BLADE-cache restoration path at line ~3020 but
        // also covers fresh (uncached) stdlib loads.
        let stdlib_files: Vec<_> = self
            .loaded_stdlib_typed_files
            .iter()
            .map(|f| f as *const _)
            .collect();
        for tf_ptr in stdlib_files {
            let tf = unsafe { &*tf_ptr };
            self.seed_property_accessors_from_typed_file(tf);
        }

        // Save external constructor keys to filter them out of the result
        let external_constructor_keys: std::collections::BTreeSet<String> =
            self.import_constructor_name_map.keys().cloned().collect();

        // Globals from modules already lowered, keyed by qualified name. Their
        // ids are final: imports are renumbered into disjoint ranges before this
        // module is lowered.
        let external_globals = self.import_external_globals.clone();
        file_mir_prep_ms = finish_profile_ms(&mut self.typecheck_timings.mir_prep_ms, t_mir_prep);

        let t_mir = profile_timer(self.config.profile_typecheck);
        let mir_result = match lower_hir_to_mir_with_function_map(
            &hir_module,
            &self.string_interner,
            &self.type_table,
            &self.symbol_table,
            external_functions,
            external_functions_by_name,
            external_globals,
            &stdlib_mapping,
            self.import_field_index_map.clone(),
            self.import_property_access_map.clone(),
            self.import_constructor_name_map.clone(),
            self.import_class_alloc_sizes.clone(),
            self.import_class_method_symbols.clone(),
            self.import_class_type_to_symbol.clone(),
            constructor_param_counts,
            external_function_param_types,
            self.import_class_alloc_sizes_by_name.clone(),
            self.import_interface_method_names.clone(),
            self.import_interface_method_return_types.clone(),
            self.import_interface_extends.clone(),
            self.import_interface_vtables.clone(),
            self.import_function_param_iface_names.clone(),
            self.import_field_class_names.clone(),
            self.import_abstract_cast_rules.clone(),
            Some(Rc::clone(&self.static_sig_index)),
            &self.import_param_defaults,
            // Only the import loop passes skip_stdlib_merge, and it retries.
            retryable_import,
            self.forward_statics,
        ) {
            Ok(result) => result,
            Err(errors) => {
                add_profile_ms(&mut self.typecheck_timings.mir_ms, t_mir);
                add_profile_ms(&mut self.typecheck_timings.mir_lower_core_ms, t_mir);
                return Err(errors
                    .into_iter()
                    .map(|e| CompilationError {
                        message: e.message,
                        location: e.location,
                        category: ErrorCategory::TypeError,
                        suggestion: None,
                        related_errors: Vec::new(),
                    })
                    .collect::<Vec<_>>());
            }
        };
        file_mir_ms = finish_profile_ms(&mut self.typecheck_timings.mir_ms, t_mir);
        self.typecheck_timings.mir_lower_core_ms += file_mir_ms;

        // Print any diagnostics from MIR lowering (e.g., exhaustiveness warnings)
        if !mir_result.diagnostics.is_empty() {
            self.print_mir_diagnostics(&mir_result.diagnostics);
        }

        // An ownership violation found at MIR is fatal. Printing it and
        // carrying on would emit a binary the analysis just said is unsound,
        // and — because a successful compile populates the cache — the next
        // run would skip lowering and never report it again.
        let fatal: Vec<&diagnostics::Diagnostic> = mir_result
            .diagnostics
            .iter()
            .filter(|d| {
                d.severity == diagnostics::DiagnosticSeverity::Error
                    && matches!(
                        d.code.as_deref(),
                        Some("E0382") | Some("E0383") | Some("E0384") | Some("E0300")
                    )
            })
            .collect();
        if !fatal.is_empty() {
            // One summary, not one per diagnostic: each has already been
            // rendered above with its source spans, and repeating the message
            // as a bare error line only doubles it.
            let first = fatal[0];
            return Err(vec![CompilationError {
                message: format!("ownership check failed: {} error(s)", fatal.len()),
                location: SourceLocation {
                    file_id: first.span.file_id.as_usize() as u32,
                    byte_offset: first.span.start.byte_offset as u32,
                    line: first.span.start.line as u32,
                    column: first.span.start.column as u32,
                },
                category: ErrorCategory::TypeError,
                suggestion: first.help.first().cloned(),
                related_errors: Vec::new(),
            }]);
        }

        // Capture user-defined function IDs before module is consumed
        let mir_result_func_ids: std::collections::BTreeSet<crate::ir::IrFunctionId> =
            mir_result.function_map.values().copied().collect();
        let mir_result_ctor_ids: std::collections::BTreeSet<crate::ir::IrFunctionId> =
            mir_result.constructor_name_map.values().copied().collect();

        let mut mir_module = mir_result.module;

        // (MIR dump moved to after stdlib merge)

        // Build BladeCachedMaps for BLADE cache (name-keyed, before ID-keyed accumulation consumes the data)
        if self.config.enable_cache {
            let cached_maps = self.build_cached_maps_from_mir_result(
                &mir_result.function_map,
                &mir_result.field_index_map,
                &mir_result.constructor_name_map,
                &mir_result.class_alloc_sizes,
                &mir_result.field_class_names,
                &mir_result.property_access_map,
                &mir_result.function_param_hir_types,
                &mir_result.interface_vtables,
                &mir_result.interface_method_names,
                &mir_result.interface_method_return_types,
                &mir_result.interface_extends,
            );
            self.last_compiled_cached_maps = Some(cached_maps);
        }

        // Collect SymbolId-based function mappings from ALL files (stdlib + imports)
        // This enables cross-file method calls: user file can call import file methods
        // via the shared symbol table (SymbolIds are consistent across files)
        debug!(
            "DEBUG: Collecting {} function mappings from file: {}",
            mir_result.function_map.len(),
            filename
        );
        // (max_own_func_id computed earlier before module was moved)
        for (symbol_id, func_id) in mir_result.function_map {
            self.stdlib_function_map.insert(symbol_id, func_id);
        }

        // Collect constructor name map — only include constructors NEW to this file,
        // not external ones that were passed in via import_constructor_name_map.
        for (class_name, func_id) in mir_result.constructor_name_map {
            if !external_constructor_keys.contains(&class_name) {
                self.import_constructor_name_map.insert(class_name, func_id);
            }
        }

        // Collect class allocation sizes from ALL files
        for (type_id, size) in mir_result.class_alloc_sizes {
            self.import_class_alloc_sizes.insert(type_id, size);
        }

        // Collect name-keyed class allocation sizes (stable across compilation contexts)
        for (name, size) in mir_result.class_alloc_sizes_by_name {
            self.import_class_alloc_sizes_by_name.insert(name, size);
        }

        // Collect class method symbols from ALL files
        for (key, sym) in mir_result.class_method_symbols {
            self.import_class_method_symbols.insert(key, sym);
        }

        // Collect name-based mappings for cross-file lookups.
        // Use qualified names to avoid collisions (e.g., "current" matching
        // both ArrayIterator.current field and Thread.current method).
        // For stdlib files: all functions with non-empty bodies.
        // For user packages: only functions with qualified names (to avoid
        // polluting the namespace with bare names like "new").
        if is_stdlib_file {
            for (func_id, func) in &mir_module.functions {
                if !func.cfg.blocks.is_empty() {
                    let map_name = func.qualified_name.as_deref().unwrap_or(&func.name);
                    self.stdlib_function_name_map
                        .insert(map_name.to_string(), *func_id);
                }
            }
        } else {
            // User packages: only add functions with qualified names
            for (func_id, func) in &mir_module.functions {
                if !func.cfg.blocks.is_empty() {
                    if let Some(qn) = func.qualified_name.as_deref() {
                        self.stdlib_function_name_map
                            .insert(qn.to_string(), *func_id);
                    }
                }
            }
        }

        // Accumulate field index and property access maps from all compiled files
        // (both stdlib and imports) so user files can resolve field access on imported classes
        for (sym, val) in mir_result.field_index_map {
            self.import_field_index_map.insert(sym, val);
        }
        for (sym, name) in mir_result.field_class_names {
            self.import_field_class_names.insert(sym, name);
        }
        self.import_param_defaults.extend(mir_result.param_defaults);
        self.import_abstract_cast_rules
            .from
            .extend(mir_result.abstract_cast_rules.from);
        self.import_abstract_cast_rules
            .to
            .extend(mir_result.abstract_cast_rules.to);
        for (sym, val) in mir_result.property_access_map {
            self.import_property_access_map.insert(sym, val);
        }
        for (ty, sym) in mir_result.class_type_to_symbol {
            self.import_class_type_to_symbol.insert(ty, sym);
        }

        // Accumulate interface metadata so subsequent files can resolve
        // cross-file interface dispatch (variable typed as the interface,
        // method calls on it, fat-pointer wrapping at construction).
        for (sym, methods) in mir_result.interface_method_names {
            self.import_interface_method_names.insert(sym, methods);
        }
        for (key, ty) in mir_result.interface_method_return_types {
            self.import_interface_method_return_types.insert(key, ty);
        }
        for (sym, parents) in mir_result.interface_extends {
            self.import_interface_extends.insert(sym, parents);
        }
        for (key, vtable) in mir_result.interface_vtables {
            self.import_interface_vtables.insert(key, vtable);
        }

        // Harvest per-function HIR param types so the user file's
        // `maybe_materialize_for_call` Path 3 can recover class→interface
        // wrap decisions for imported constructors. MIR alone erases both
        // Class and Interface to `Ptr(Void)`; without these names the
        // wrap is silently skipped and raw class pointers land in
        // interface-typed fields (SIGBUS on first vtable dispatch).
        {
            for (func_id, type_ids) in &mir_result.function_param_hir_types {
                let names: Vec<Option<String>> = type_ids
                    .iter()
                    .map(|ty| self.call_param_type_name(*ty))
                    .collect();
                if names.iter().any(|n| n.is_some()) {
                    self.import_function_param_iface_names
                        .insert(*func_id, names);
                }
            }
        }

        // NOTE: extern-only files are handled above (before MIR generation).

        // Capture this file's user-defined function IDs (from function_map + constructor_map).
        // Exclude MIR wrapper stubs — these have trivial bodies (ret false/null) and must be
        // replaced by the stdlib merge with real implementations that delegate to runtime.
        // Without this filter, non-extern stdlib classes like EReg have their methods (match,
        // matched, etc.) incorrectly protected from replacement.
        let own_func_ids: std::collections::BTreeSet<crate::ir::IrFunctionId> = mir_result_func_ids
            .union(&mir_result_ctor_ids)
            .copied()
            .filter(|func_id| {
                mir_module
                    .functions
                    .get(func_id)
                    .map(|f| !matches!(f.kind, crate::ir::FunctionKind::MirWrapper))
                    .unwrap_or(true)
            })
            .collect();

        // Store for try_compile_import to pick up and track after renumbering
        self.last_compiled_own_func_ids = Some(own_func_ids.clone());

        // The stdlib merge (imports + stdlib MIR wrappers) should only happen for the
        // final user file, not for import files. Import files produce clean MIR with only
        // their own functions. When the main file is compiled, all imports are merged in
        // first, then a single stdlib merge resolves forward refs without corrupting
        // user package functions.
        let t_stdlib_merge = profile_timer(self.config.profile_typecheck);
        if !is_stdlib_file && !skip_stdlib_merge {
            self.merge_stdlib_into_user_module(&mut mir_module, &own_func_ids);
        } // end if !is_stdlib_file (stdlib merge + renumbering)
        file_merge_ms =
            finish_profile_ms(&mut self.typecheck_timings.stdlib_merge_ms, t_stdlib_merge);

        super::runtime_metadata::attach(&mut mir_module, ast_file).map_err(|message| {
            vec![CompilationError {
                message,
                location: SourceLocation::unknown(),
                category: ErrorCategory::TypeError,
                suggestion: None,
                related_errors: Vec::new(),
            }]
        })?;

        // Dump MIR after stdlib merge so wrapper bodies are visible
        if std::env::var("RAYZOR_DUMP_MIR").is_ok() {
            eprintln!("=== MIR DUMP (post-merge) for {} ===", filename);
            eprintln!("{}", crate::ir::dump::dump_module(&mir_module));
            eprintln!("=== END MIR DUMP ===");
        }

        // Run monomorphization pass to specialize generic functions
        let t_monomorphize = profile_timer(self.config.profile_typecheck);
        let mut monomorphizer = Monomorphizer::new();
        monomorphizer.monomorphize_module(&mut mir_module);
        add_profile_ms(&mut self.typecheck_timings.monomorphize_ms, t_monomorphize);
        if crate::debug_flags::erased_census() {
            crate::ir::erased_census::report(&mir_module, filename);
        }
        // RAYZOR_DUMP_MIR_MONO=1 dumps the module after specialization.
        if std::env::var("RAYZOR_DUMP_MIR_MONO").is_ok() {
            eprintln!("=== MIR DUMP (post-mono) for {} ===", filename);
            eprintln!("{}", crate::ir::dump::dump_module(&mir_module));
            eprintln!("=== END MIR DUMP ===");
        }
        // let mono_stats = monomorphizer.stats();
        // if mono_stats.generic_functions_found > 0 || mono_stats.instantiations_created > 0 {
        //     debug!("DEBUG: Monomorphization stats: {} generic functions, {} instantiations, {} call sites rewritten",
        //               mono_stats.generic_functions_found,
        //               mono_stats.instantiations_created,
        //               mono_stats.call_sites_rewritten);
        // }

        // // Debug: dump alloc sizes
        // for (name, size) in &self.import_class_alloc_sizes_by_name {
        //     if name.contains("Point") || name.contains("Particle") || name.contains("Simulation") {
        //         eprintln!("[ALLOC_SIZE] {} → {} bytes", name, size);
        //     }
        // }
        // // Debug: dump constructor name map
        // for (name, fid) in &self.import_constructor_name_map {
        //     eprintln!("[CTOR_MAP] {} → fn{}", name, fid.0);
        // }
        // // Debug: dump constructor signatures in final merged module
        // for (fid, func) in &mir_module.functions {
        //     if func.name == "new" && !func.cfg.blocks.is_empty() {
        //         let params: Vec<String> = func.signature.parameters.iter()
        //             .map(|p| format!("{}:{:?}", p.name, p.ty)).collect();
        //         let qn = func.qualified_name.as_deref().unwrap_or("?");
        //         let blocks = func.cfg.blocks.len();
        //         let insts: usize = func.cfg.blocks.values().map(|b| b.instructions.len()).sum();
        //         // eprintln!("[FINAL_MIR] fn{}={} qn={} blocks={} insts={} new({})", fid.0, func.name, qn, blocks, insts, params.join(", "));
        //         // Dump instructions for Point2D-sized constructors
        //         // if params.len() == 3 && params[1].contains("F64") {
        //         //     for block in func.cfg.blocks.values() {
        //         //         for inst in &block.instructions {
        //         //             eprintln!("[FINAL_MIR]   {:?}", inst);
        //         //         }
        //         //     }
        //         // }
        //     }
        // }

        // Store the MIR module
        self.mir_modules.push(std::sync::Arc::new(mir_module));
        self.cache_inferred_primitive_returns(&typed_file);

        // Mark as successfully compiled to prevent redundant recompilation
        self.compiled_files
            .insert(source_file_identity(filename), typed_file.clone());

        if profile_file_detail {
            let total_ms = file_total.map(elapsed_ms).unwrap_or(0.0);
            eprintln!(
                "  typecheck-file: total={:.2}ms ast={:.2}ms hir={:.2}ms mir_prep={:.2}ms mir={:.2}ms merge={:.2}ms file={}",
                total_ms,
                file_ast_ms,
                file_hir_ms,
                file_mir_prep_ms,
                file_mir_ms,
                file_merge_ms,
                filename
            );
        }

        Ok(typed_file)
    }

    /// Compile a single file using shared state (backward-compatible wrapper).
    /// This is used for the main/final user file — stdlib merge runs.
    pub(crate) fn compile_file_with_shared_state(
        &mut self,
        filename: &str,
        source: &str,
    ) -> Result<TypedFile, Vec<CompilationError>> {
        self.compile_file_with_shared_state_ex(filename, source, false, false)
    }

    /// Compile using an already-parsed AST (avoids redundant re-parsing).
    pub(crate) fn compile_pre_parsed_file(
        &mut self,
        ast_file: &parser::HaxeFile,
    ) -> Result<TypedFile, Vec<CompilationError>> {
        // Skip if already compiled
        let identity = source_file_identity(&ast_file.filename);
        if let Some(cached) = self.compiled_files.get(&identity).cloned() {
            if let Some(index) = self
                .import_mir_modules
                .iter()
                .position(|module| source_file_identity(&module.source_file) == identity)
            {
                // Keep the first typing and its inferred member types. Its MIR
                // has already been renumbered for references from other imports.
                let mut module = self.import_mir_modules.remove(index);
                module.source_file = ast_file.filename.clone();
                let own_func_ids = module
                    .functions
                    .keys()
                    .filter(|id| self.import_own_func_ids.contains(id))
                    .copied()
                    .collect();
                let t_merge = profile_timer(self.config.profile_typecheck);
                self.merge_stdlib_into_user_module(&mut module, &own_func_ids);
                add_profile_ms(&mut self.typecheck_timings.stdlib_merge_ms, t_merge);
                let t_mono = profile_timer(self.config.profile_typecheck);
                Monomorphizer::new().monomorphize_module(&mut module);
                add_profile_ms(&mut self.typecheck_timings.monomorphize_ms, t_mono);
                if crate::debug_flags::erased_census() {
                    crate::ir::erased_census::report(&module, &ast_file.filename);
                }
                if std::env::var_os("RAYZOR_DUMP_MIR").is_some() {
                    eprintln!("=== MIR DUMP (post-merge) for {} ===", ast_file.filename);
                    eprintln!("{}", crate::ir::dump::dump_module(&module));
                    eprintln!("=== END MIR DUMP ===");
                }
                self.mir_modules.push(std::sync::Arc::new(module));
                self.loaded_stdlib_typed_files
                    .retain(|file| source_file_identity(&file.metadata.file_path) != identity);
            }
            return Ok(cached);
        }

        let source = ast_file.input.as_deref().unwrap_or_default();
        self.compile_ast_with_shared_state(&ast_file.filename, source, ast_file, false, false, true)
    }

    pub(crate) fn macro_expansion_may_apply(&self, ast_file: &parser::HaxeFile) -> bool {
        !self.global_metadata.is_empty()
            || haxe_file_source_has_macro_hook(ast_file)
            || self.user_files.iter().any(haxe_file_source_has_macro_hook)
            || self
                .import_hx_files
                .iter()
                .any(haxe_file_source_has_macro_hook)
            || self
                .loaded_import_haxe_files
                .iter()
                .any(imported_file_has_macro_hook)
            || self.ancestor_declares_auto_build(ast_file)
    }

    /// Whether a class of `ast_file` sits below a type of another module that
    /// declares `@:autoBuild`, which then builds the class. Parents are read
    /// from the class path by module path, a bounded walk up the hierarchy.
    fn ancestor_declares_auto_build(&self, ast_file: &parser::HaxeFile) -> bool {
        fn parents(file: &parser::HaxeFile) -> Vec<String> {
            let package: Vec<String> = file
                .package
                .as_ref()
                .map(|p| p.path.clone())
                .unwrap_or_default();
            let imports: BTreeMap<&str, String> = file
                .imports
                .iter()
                .filter(|import| matches!(import.mode, parser::ImportMode::Normal))
                .filter_map(|import| Some((import.path.last()?.as_str(), import.path.join("."))))
                .collect();
            let types: Vec<&parser::Type> = file
                .declarations
                .iter()
                .flat_map(|decl| match decl {
                    parser::TypeDeclaration::Class(c) => c
                        .extends
                        .iter()
                        .chain(c.implements.iter())
                        .collect::<Vec<_>>(),
                    parser::TypeDeclaration::Interface(i) => i.extends.iter().collect(),
                    _ => Vec::new(),
                })
                .collect();
            types
                .into_iter()
                .filter_map(|t| match t {
                    parser::Type::Path { path, .. } if !path.package.is_empty() => Some(
                        path.package
                            .iter()
                            .chain(std::iter::once(&path.name))
                            .cloned()
                            .collect::<Vec<_>>()
                            .join("."),
                    ),
                    parser::Type::Path { path, .. } => {
                        Some(imports.get(path.name.as_str()).cloned().unwrap_or_else(|| {
                            package
                                .iter()
                                .chain(std::iter::once(&path.name))
                                .cloned()
                                .collect::<Vec<_>>()
                                .join(".")
                        }))
                    }
                    _ => None,
                })
                .collect()
        }
        let mut pending = parents(ast_file);
        let mut seen = BTreeSet::new();
        while let Some(module) = pending.pop() {
            if seen.len() > 32 || !seen.insert(module.clone()) {
                continue;
            }
            let Some(path) = self
                .namespace_resolver
                .resolve_qualified_path_to_file_force(&module)
            else {
                continue;
            };
            let Ok(source) = std::fs::read_to_string(&path) else {
                continue;
            };
            if source.contains("@:autoBuild") {
                return true;
            }
            if let Ok(file) = parser::parse_haxe_file(&path.to_string_lossy(), &source, false) {
                pending.extend(parents(&file));
            }
        }
        false
    }

    /// Retrying a file expands the same calls again; each expansion is kept once.
    pub(super) fn dedupe_macro_expansions(&mut self) {
        let keys = &mut self.expansion_keys;
        if keys.checked > self.macro_expansions.len() {
            *keys = ExpansionKeys::default();
        }
        // What was kept before stays; only what came after is checked.
        let mut index = 0;
        let checked = keys.checked;
        self.macro_expansions.retain(|origin| {
            let keep = index < checked
                || keys.seen.insert((
                    origin.macro_name.clone(),
                    origin.call_site.file_id,
                    origin.call_span.start,
                    origin.call_span.end,
                    origin.expanded_text.clone(),
                ));
            index += 1;
            keep
        });
        keys.checked = self.macro_expansions.len();
    }

    fn record_source_symbols(&mut self, typed_file: &TypedFile, filename: &str, source: &str) {
        crate::tast::definition_locations::record_definition_locations(
            typed_file,
            source,
            &mut self.symbol_table,
            &self.string_interner,
        );

        // Send/Sync validation — check thread safety constraints (user files only)
        let is_stdlib = filename.contains("haxe-std/") || filename.contains("haxe-std\\");
        if self.config.record_references && !is_stdlib {
            let references = crate::tast::references::collect_references(
                typed_file,
                source,
                &self.symbol_table,
                &self.string_interner,
                &self.type_table.borrow(),
            );
            // A retry of the file records its references again: they replace the earlier attempt's.
            let files: std::collections::BTreeSet<u32> =
                references.iter().map(|r| r.at.file_id).collect();
            self.symbol_references
                .retain(|r| !files.contains(&r.at.file_id));
            self.symbol_references.extend(references);
        }
    }

    /// The classes whose builds wait that `file`'s typed tree refers to.
    fn unbuilt_classes_used_by(&self, file: &TypedFile, filename: &str) -> Vec<String> {
        if self.lazy_builds.is_empty() {
            return Vec::new();
        }
        let Some(source) = self.file_source_by_filename.get(filename) else {
            return Vec::new();
        };
        let unbuilt: BTreeSet<&String> = self.lazy_builds.values().flatten().collect();
        let references = crate::tast::references::collect_references(
            file,
            source,
            &self.symbol_table,
            &self.string_interner,
            &self.type_table.borrow(),
        );
        references
            .iter()
            .filter_map(|reference| {
                let symbol = self.symbol_table.get_symbol(reference.symbol)?;
                self.string_interner.get(symbol.qualified_name?)
            })
            .filter_map(|name| {
                unbuilt
                    .iter()
                    .find(|class| name == class.as_str() || name.starts_with(&format!("{class}.")))
                    .map(|class| (*class).clone())
            })
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    }

    /// Types the open file. When a macro of its own fails and an import was
    /// read without a body that calls a macro, those imports are read whole
    /// and the file is typed again: the body may register what the macro asks
    /// for, as it does when Haxe types the import first.
    pub(crate) fn compile_user_ast_collecting_errors(
        &mut self,
        ast_file: &parser::HaxeFile,
        all_typed_files: &mut Vec<TypedFile>,
        all_errors: &mut Vec<CompilationError>,
    ) {
        let (typed, errors) = (all_typed_files.len(), all_errors.len());
        self.compile_user_ast_attempt(ast_file, all_typed_files, all_errors);
        while self.macro_failed_in(&ast_file.filename) && self.complete_imports_that_call_macros() {
            all_typed_files.truncate(typed);
            all_errors.truncate(errors);
            let identity = source_file_identity(&ast_file.filename);
            let file_id = self.file_id_by_filename.get(&ast_file.filename).copied();
            self.deferred_errors.retain(|error| {
                !(matches!(error.category, ErrorCategory::MacroExpansionError)
                    && Some(error.location.file_id) == file_id)
            });
            self.forget_expansion_of(&ast_file.filename);
            self.compiled_files.remove(&identity);
            let retried = self.failed_attempts.insert(ast_file.filename.clone());
            self.compile_user_ast_attempt(ast_file, all_typed_files, all_errors);
            if retried {
                self.failed_attempts.remove(&ast_file.filename);
            }
        }
    }

    fn compile_user_ast_attempt(
        &mut self,
        ast_file: &parser::HaxeFile,
        all_typed_files: &mut Vec<TypedFile>,
        all_errors: &mut Vec<CompilationError>,
    ) {
        let mut requested = BTreeSet::new();
        // A class the file names is built before the file is typed.
        if !self.lazy_builds.is_empty() {
            let named: Vec<String> = Self::extract_all_dependencies(ast_file)
                .into_iter()
                .map(|name| {
                    name.strip_prefix("new:")
                        .or_else(|| name.strip_prefix("ext:"))
                        .map(str::to_string)
                        .unwrap_or(name)
                })
                .collect();
            self.demand_builds(&named, true);
        }
        let mut named_by_macros = BTreeSet::new();
        // Each round loads what the last one found missing; a file that still
        // asks after this many has no end to it.
        const MAX_ROUNDS: usize = 64;
        let mut rounds = 0usize;
        let mut last_named: Vec<String> = Vec::new();
        loop {
            rounds += 1;
            if rounds > MAX_ROUNDS {
                all_errors.push(CompilationError {
                    message: format!(
                        "loading the types of {} did not settle after {MAX_ROUNDS} rounds; still asking for: {}",
                        ast_file.filename,
                        last_named.join(", ")
                    ),
                    location: SourceLocation::unknown(),
                    category: ErrorCategory::TypeError,
                    suggestion: None,
                    related_errors: Vec::new(),
                });
                return;
            }
            self.load_named_by_macros(&mut named_by_macros);
            let result = self.compile_pre_parsed_file(ast_file);
            let missing = std::mem::take(&mut self.missing_modules);
            let errors = match result {
                Ok(file) => {
                    // Code a macro wrote can name a class whose build waits.
                    let used = self.unbuilt_classes_used_by(&file, &ast_file.filename);
                    if self.demand_builds(&used, false) {
                        let filename = ast_file.filename.clone();
                        self.compiled_files.remove(&source_file_identity(&filename));
                        let retried = self.failed_attempts.insert(filename.clone());
                        let again = self.compile_pre_parsed_file(ast_file);
                        if retried {
                            self.failed_attempts.remove(&filename);
                        }
                        match again {
                            Ok(file) => {
                                all_typed_files.push(file);
                                return;
                            }
                            Err(errors) => {
                                all_errors.extend(errors);
                                return;
                            }
                        }
                    }
                    all_typed_files.push(file);
                    return;
                }
                Err(errors) => errors,
            };
            let mut modules = Vec::new();
            let mut named = Vec::new();
            for error in &errors {
                let name = if error.message.contains("Unresolved type")
                    || error.message.contains("UnresolvedType")
                    || error.message.contains("Cannot find type")
                {
                    self.extract_type_name_from_error(&error.message)
                } else {
                    self.module_named_by_unresolved_name(&error.message)
                };
                let Some(name) = name else {
                    continue;
                };
                named.push(name.clone());
                if self.failed_type_loads.contains(&name) || !requested.insert(name.clone()) {
                    continue;
                }
                modules.push(name);
            }
            // The rest of the modules the file's macros need, found in the same pass.
            for name in missing {
                if named.contains(&name)
                    || self
                        .namespace_resolver
                        .resolve_qualified_path_to_file_force(&name)
                        .is_none()
                {
                    continue;
                }
                named.push(name.clone());
                if self.failed_type_loads.contains(&name) || !requested.insert(name.clone()) {
                    continue;
                }
                modules.push(name);
            }
            // A class loaded since, with its build left unrun, is asked for again.
            last_named.clone_from(&named);
            let demanded = self.demand_builds(&named, false);
            if modules.is_empty() {
                if demanded {
                    continue;
                }
                all_errors.extend(errors);
                return;
            }
            if let Err(error) = self.load_imports_efficiently(&modules) {
                debug!("On-demand module loading failed: {error}");
                self.failed_type_loads.extend(modules);
                all_errors.extend(errors);
                return;
            }
        }
    }

    pub fn typecheck_timings(&self) -> TypecheckStageTimings {
        self.typecheck_timings
    }

    /// Validate a lowered file using the shared compilation's resolved types.
    pub fn check_typed_file(&mut self, filename: &str) -> diagnostics::Diagnostics {
        let mut diagnostics = diagnostics::Diagnostics::new();
        let Some(mut file) = self
            .compiled_files
            .get(&source_file_identity(filename))
            .cloned()
        else {
            return diagnostics;
        };
        let mut hierarchy = crate::tast::class_builder::ClassHierarchyBuilder::new();
        for file in self.compiled_files.values() {
            for class in &file.classes {
                hierarchy.register_class(
                    class.symbol_id,
                    class.super_class,
                    class.interfaces.clone(),
                );
            }
        }
        hierarchy.compute_transitive_closure(&self.type_table);
        hierarchy.finalize(&mut self.symbol_table);
        let sources = self.build_full_source_map();
        let mut checker = crate::tast::type_checking_pipeline::TypeCheckingPhase::new(
            &self.type_table,
            &self.symbol_table,
            &self.scope_tree,
            &self.string_interner,
            &sources,
            &mut diagnostics,
        );
        checker.set_namespace_resolver(&self.namespace_resolver);
        checker.set_signature_index(Some(Rc::clone(&self.static_sig_index)));
        checker.set_flow_analysis(false);
        let _ = checker.check_file(&mut file);
        diagnostics
    }

    /// Lower all files (stdlib + user) to TAST with full pipeline analysis
    ///
    /// This method delegates to HaxeCompilationPipeline for each file to leverage
    /// the complete analysis infrastructure including:
    /// - Type checking with diagnostics
    /// - Flow-sensitive analysis
    /// - Ownership and lifetime analysis
    /// - Memory safety validation
    ///
    /// Order of compilation:
    /// 1. Stdlib files (with haxe.* package)
    /// 2. Import.hx files (for global imports)
    /// 3. User files (in dependency order - dependencies first)
    ///
    /// On-demand loading: If a type is unresolved, attempts to load and compile
    /// the file that should contain it based on qualified path resolution.
    ///
    /// IMPORTANT: On error, this automatically prints formatted diagnostics to stderr

    pub fn lower_to_tast(&mut self) -> Result<Vec<TypedFile>, Vec<CompilationError>> {
        crate::cooperative::poll();
        self.typecheck_timings = TypecheckStageTimings::default();
        if let Err(message) = self.settle_library() {
            return Err(vec![CompilationError {
                message,
                location: SourceLocation::unknown(),
                category: ErrorCategory::TypeError,
                suggestion: None,
                related_errors: Vec::new(),
            }]);
        }

        // Step 0: Discover @:hlNative metadata in user files and load HDLL plugins
        let t_hdll = profile_timer(self.config.profile_typecheck);
        if self.config.pipeline_config.enable_semantic_analysis {
            self.discover_and_load_hdlls();
        }
        add_profile_ms(&mut self.typecheck_timings.hdll_ms, t_hdll);

        // Step 1: Analyze dependencies for user files
        // Fast path: single-file compilations don't need dependency analysis
        let t_dependency = profile_timer(self.config.profile_typecheck);
        let analysis = if let Some(entry) = &self.editor_entry {
            DependencyAnalysis {
                compilation_order: self
                    .user_files
                    .iter()
                    .enumerate()
                    .filter_map(|(index, file)| {
                        (source_file_identity(&file.filename) == *entry).then_some(index)
                    })
                    .collect(),
                circular_dependencies: Vec::new(),
            }
        } else if self.user_files.len() <= 1 {
            DependencyAnalysis {
                compilation_order: (0..self.user_files.len()).collect(),
                circular_dependencies: Vec::new(),
            }
        } else {
            match self.analyze_dependencies() {
                Ok(a) => a,
                Err(errors) => {
                    self.print_compilation_errors(&errors);
                    return Err(errors);
                }
            }
        };
        add_profile_ms(&mut self.typecheck_timings.dependency_ms, t_dependency);

        let mut all_typed_files = Vec::new();
        let mut all_errors = Vec::new();

        // Step 2: Pre-load stdlib files for explicit imports AND using statements in user files
        // This ensures typedefs like sys.FileStat are available before compilation
        // Also handles root-level imports like "import StringTools;" and "using StringTools;"
        // Extract imports from already-parsed user file ASTs (no re-parsing needed).
        let t_import_scan = profile_timer(self.config.profile_typecheck);
        let (imports_to_load, usings_to_load): (Vec<String>, Vec<String>) = self
            .user_files
            .iter()
            .filter(|file| {
                self.editor_entry
                    .as_ref()
                    .is_none_or(|entry| source_file_identity(&file.filename) == *entry)
            })
            .fold(
                (Vec::new(), Vec::new()),
                |(mut imports, mut usings), ast| {
                    // A type of the file's own module is not a dependency: loading it
                    // would compile the file a second time as an import.
                    let own_module = std::path::Path::new(&ast.filename)
                        .file_stem()
                        .and_then(|stem| stem.to_str())
                        .map(|stem| {
                            ast.package
                                .iter()
                                .flat_map(|package| package.path.iter().map(String::as_str))
                                .chain(std::iter::once(stem))
                                .collect::<Vec<_>>()
                                .join(".")
                        });
                    let in_own_module = |dependency: &str| {
                        own_module.as_deref().is_some_and(|module| {
                            dependency == module
                                || dependency
                                    .strip_prefix(module)
                                    .is_some_and(|rest| rest.starts_with('.'))
                        })
                    };
                    for import in &ast.imports {
                        imports.extend(
                            Self::import_dependencies(import)
                                .into_iter()
                                .filter(|dependency| !in_own_module(dependency)),
                        );
                    }
                    for using in &ast.using {
                        if !using.path.is_empty() && !in_own_module(&using.path.join(".")) {
                            usings.push(using.path.join("."));
                        }
                    }
                    let mut discovered = Vec::new();
                    collect_qualified_type_refs_from_ast(ast, &mut discovered);
                    imports.extend(
                        discovered
                            .into_iter()
                            .filter(|dependency| !in_own_module(dependency)),
                    );
                    let user_deps: Vec<String> = Self::extract_all_dependencies(ast)
                        .into_iter()
                        .filter(|d| !d.starts_with("new:") && !d.starts_with("ext:"))
                        .filter(|dependency| !in_own_module(dependency))
                        .collect();
                    imports.extend(Self::enclosing_package_candidates(ast, &user_deps));
                    imports.extend(user_deps);
                    (imports, usings)
                },
            );
        add_profile_ms(&mut self.typecheck_timings.import_scan_ms, t_import_scan);

        // Pre-load imports using efficient topological loading (avoids retry loops)
        let mut all_imports = imports_to_load;
        all_imports.extend(usings_to_load);
        all_imports.extend(self.import_hx_type_names());
        let t_import_load = profile_timer(self.config.profile_typecheck);
        let _ = self.load_imports_efficiently(&all_imports);
        add_profile_ms(&mut self.typecheck_timings.import_load_ms, t_import_load);

        // Step 3: Compile import.hx files using SHARED state
        let import_sources: Vec<(String, String)> = self
            .import_hx_files
            .iter()
            .filter_map(|f| f.input.as_ref().map(|s| (f.filename.clone(), s.clone())))
            .collect();

        let t_import_hx = profile_timer(self.config.profile_typecheck);
        for (filename, source) in import_sources {
            match self.compile_file_with_shared_state(&filename, &source) {
                Ok(typed_file) => {
                    all_typed_files.push(typed_file);
                }
                Err(errors) => {
                    all_errors.extend(errors);
                }
            }
        }
        add_profile_ms(&mut self.typecheck_timings.import_hx_ms, t_import_hx);

        // Step 4: Compile user files in dependency order using SHARED state.
        // Use pre-parsed ASTs from self.user_files to avoid re-parsing.
        let user_file_indices: Vec<usize> = analysis.compilation_order.clone();
        let user_context_has_macro_hooks =
            self.user_files.iter().any(haxe_file_source_has_macro_hook)
                || self
                    .import_hx_files
                    .iter()
                    .any(haxe_file_source_has_macro_hook)
                || self
                    .loaded_import_haxe_files
                    .iter()
                    .any(imported_file_has_macro_hook);

        let t_user_files = profile_timer(self.config.profile_typecheck);
        if user_context_has_macro_hooks {
            for idx in user_file_indices {
                let ast_file = self.user_files[idx].clone();
                self.compile_user_ast_collecting_errors(
                    &ast_file,
                    &mut all_typed_files,
                    &mut all_errors,
                );
            }
        } else {
            let user_files = std::mem::take(&mut self.user_files);
            for idx in user_file_indices {
                self.compile_user_ast_collecting_errors(
                    &user_files[idx],
                    &mut all_typed_files,
                    &mut all_errors,
                );
            }
            self.user_files = user_files;
        }
        add_profile_ms(&mut self.typecheck_timings.user_files_ms, t_user_files);

        // Step 5: Report all errors if any were found
        let deferred = std::mem::take(&mut self.deferred_errors);
        all_errors.splice(0..0, deferred);
        if !all_errors.is_empty() {
            self.print_compilation_errors(&all_errors);
            return Err(all_errors);
        }

        // Step 6: Include loaded stdlib files (typedefs, etc.) in the result
        // These were loaded on-demand during import resolution and contain type aliases
        // that need to be processed by HIR
        let t_result_stdlib = profile_timer(self.config.profile_typecheck);
        for stdlib_file in std::mem::take(&mut self.loaded_stdlib_typed_files) {
            all_typed_files.push(stdlib_file);
        }
        add_profile_ms(
            &mut self.typecheck_timings.result_stdlib_ms,
            t_result_stdlib,
        );

        self.maybe_dump_file_table();

        self.run_macro_hooks()?;
        self.register_resources()?;
        self.append_entry_point_run();

        Ok(all_typed_files)
    }

    /// Prepends one `Resources.add(name, base64)` per resource to
    /// `haxe.Resource.__init__`, which then reads the table. Runs after every
    /// macro, so it sees the resources they added.
    fn register_resources(&mut self) -> Result<(), Vec<CompilationError>> {
        use crate::ir::{IrInstruction, IrType, IrValue};
        let Some(module) = self.mir_modules.last_mut() else {
            return Ok(());
        };
        let find = |name: &str| {
            module
                .functions
                .values()
                .find(|f| !f.cfg.blocks.is_empty() && f.qualified_name.as_deref() == Some(name))
                .map(|f| f.id)
        };
        let Some(init) = find("haxe.Resource.__init__") else {
            return Ok(());
        };
        let add_name = format!("{}.add", crate::macro_system::assets::RESOURCE_TABLE_CLASS);
        let Some(add) = find(&add_name) else {
            return Err(vec![CompilationError {
                message: format!("haxe.Resource is used but `{add_name}` was not compiled"),
                location: SourceLocation::unknown(),
                category: ErrorCategory::TypeError,
                suggestion: None,
                related_errors: Vec::new(),
            }]);
        };
        let resources: BTreeMap<String, String> = self
            .macro_resources
            .lock()
            .unwrap()
            .entries()
            .map(|(name, bytes)| (name.clone(), crate::macro_system::assets::base64(bytes)))
            .collect();
        if resources.is_empty() {
            return Ok(());
        }
        let module = std::sync::Arc::make_mut(module);
        let Some(init) = module.functions.get_mut(&init) else {
            return Ok(());
        };
        let mut calls = Vec::with_capacity(resources.len() * 3);
        for (name, data) in resources {
            let mut constant = |value: String| {
                let dest = init.alloc_reg();
                init.register_types.insert(dest, IrType::String);
                calls.push(IrInstruction::Const {
                    dest,
                    value: IrValue::String(value),
                });
                dest
            };
            let args = vec![constant(name), constant(data)];
            calls.push(IrInstruction::CallDirect {
                dest: None,
                func_id: add,
                args,
                arg_ownership: Vec::new(),
                type_args: Vec::new(),
                is_tail_call: false,
            });
        }
        let entry = init.cfg.entry_block;
        if let Some(block) = init.cfg.blocks.get_mut(&entry) {
            block.instructions.splice(0..0, calls);
        }
        Ok(())
    }

    /// Haxe ends the program's `main` with `haxe.EntryPoint.run()` when
    /// EntryPoint is part of the program: the main event loop runs out before
    /// the process ends. The call goes before every return of the entry `main`.
    fn append_entry_point_run(&mut self) {
        use crate::ir::{FunctionKind, IrInstruction, IrTerminator};
        let Some(module) = self.mir_modules.last_mut() else {
            return;
        };
        let find = |m: &crate::ir::IrModule, test: &dyn Fn(&crate::ir::IrFunction) -> bool| {
            m.functions
                .values()
                .find(|f| !f.cfg.blocks.is_empty() && test(f))
                .map(|f| f.id)
        };
        let Some(run) = find(module, &|f| {
            f.qualified_name.as_deref() == Some("haxe.EntryPoint.run")
        }) else {
            return;
        };
        let Some(main) = module
            .entry_function()
            .filter(|f| f.kind == FunctionKind::UserDefined)
            .map(|f| f.id)
        else {
            return;
        };
        let module = std::sync::Arc::make_mut(module);
        let Some(main) = module.functions.get_mut(&main) else {
            return;
        };
        for block in main.cfg.blocks.values_mut() {
            if matches!(block.terminator, IrTerminator::Return { .. }) {
                block.instructions.push(IrInstruction::CallDirect {
                    dest: None,
                    func_id: run,
                    args: Vec::new(),
                    arg_ownership: Vec::new(),
                    type_args: Vec::new(),
                    is_tail_call: false,
                });
            }
        }
    }

    /// Runs the macros' `onAfterTyping`/`onGenerate` callbacks once every
    /// module is typed, reporting what they say as macro diagnostics.
    fn run_macro_hooks(&mut self) -> Result<(), Vec<CompilationError>> {
        if self.macro_hooks.is_empty() {
            return Ok(());
        }
        let hooks = std::mem::take(&mut self.macro_hooks);
        let mut files = self.user_files.clone();
        files.extend(self.loaded_import_haxe_files.iter().cloned());
        let mut class_registry = self.macro_class_registry();
        class_registry.register_files(&files);
        let views: Vec<Arc<HaxeFile>> = files
            .iter()
            .filter_map(|file| self.macro_context_view(file, None))
            .collect();
        class_registry.register_macro_views(views.iter().map(|view| &**view));
        class_registry.register_files(&self.initialization_macro_files);
        let to_error = |message: String, location| CompilationError {
            message: format!("[E0700] {}", message),
            location,
            category: ErrorCategory::MacroExpansionError,
            suggestion: None,
            related_errors: Vec::new(),
        };
        let diagnostics =
            crate::macro_system::expander::run_generation_hooks(&hooks, &files, class_registry)
                .map_err(|e| vec![to_error(format!("macro hook failed: {}", e), e.location())])?;
        let mut errors = Vec::new();
        for diag in diagnostics {
            match diag.severity {
                crate::macro_system::MacroSeverity::Error => {
                    errors.push(to_error(diag.message, diag.location));
                }
                crate::macro_system::MacroSeverity::Warning => {
                    eprintln!("Warning: [MACRO] {}", diag.message);
                }
                _ => {}
            }
        }
        if errors.is_empty() {
            Ok(())
        } else {
            self.print_compilation_errors(&errors);
            Err(errors)
        }
    }
}

/// The modules `@:build` / `@:autoBuild` calls in `file` name: for
/// `pkg.Mod.f()`, `pkg.Mod` and, for a sub-type, `pkg.Mod.Sub`'s module.
/// Whether a type of `file` declares a `macro function`.
/// Whether an imported file can run macro code in this compile: it declares a
/// macro function, or has metadata that builds a type.
fn imported_file_has_macro_hook(file: &HaxeFile) -> bool {
    let builds = |source: &str| {
        ["@:build", "@:autoBuild", "@:genericBuild"]
            .iter()
            .any(|metadata| source.contains(metadata))
    };
    declares_macro_functions(file) || file.input.as_deref().is_some_and(builds)
}

fn declares_macro_functions(file: &HaxeFile) -> bool {
    let module_level = file
        .module_fields
        .iter()
        .any(|field| field.modifiers.contains(&parser::Modifier::Macro));
    module_level
        || file.declarations.iter().any(|decl| {
            let fields = match decl {
                parser::TypeDeclaration::Class(c) => &c.fields,
                parser::TypeDeclaration::Abstract(a) => &a.fields,
                _ => return false,
            };
            fields
                .iter()
                .any(|field| field.modifiers.contains(&parser::Modifier::Macro))
        })
}

/// Whether a class of `file` declares a `macro function` with no body.
fn declares_bodiless_macros(file: &HaxeFile) -> bool {
    file.declarations.iter().any(|decl| {
        matches!(decl, parser::TypeDeclaration::Class(class)
        if class.fields.iter().any(|field| {
            field.modifiers.contains(&parser::Modifier::Macro)
                && matches!(&field.kind, parser::ClassFieldKind::Function(function)
                    if function.body.is_none())
        }))
    })
}

/// Each file as macro code sees it: its view where it has one.
fn seen_by_macros<'a>(
    files: &'a [HaxeFile],
    views: &'a [Option<Arc<HaxeFile>>],
) -> impl Iterator<Item = &'a HaxeFile> {
    files
        .iter()
        .zip(views)
        .map(|(file, view)| view.as_deref().unwrap_or(file))
}

/// `pack.Module` for a parsed file: its package and file stem.
fn module_path_of(file: &HaxeFile) -> Option<String> {
    let stem = std::path::Path::new(&file.filename).file_stem()?.to_str()?;
    let mut parts: Vec<String> = file
        .package
        .as_ref()
        .map(|p| p.path.clone())
        .unwrap_or_default();
    parts.push(stem.to_string());
    Some(parts.join("."))
}

fn build_macro_module_paths(file: &HaxeFile) -> Vec<String> {
    let metas = file.declarations.iter().flat_map(|decl| match decl {
        parser::TypeDeclaration::Class(c) => c.meta.iter().collect::<Vec<_>>(),
        parser::TypeDeclaration::Interface(i) => i.meta.iter().collect(),
        parser::TypeDeclaration::Abstract(a) => a.meta.iter().collect(),
        parser::TypeDeclaration::Enum(e) => e.meta.iter().collect(),
        parser::TypeDeclaration::Typedef(t) => t.meta.iter().collect(),
        _ => Vec::new(),
    });
    let mut paths = Vec::new();
    for meta in metas {
        build_call_module_paths(meta, &mut paths);
    }
    paths.sort();
    paths.dedup();
    paths
}

/// The modules a `@:build`, `@:autoBuild` or `@:genericBuild` call may name:
/// every prefix of its callee's dotted path.
fn build_call_module_paths(meta: &parser::Metadata, paths: &mut Vec<String>) {
    fn dotted(e: &parser::Expr) -> Option<Vec<String>> {
        match &e.kind {
            parser::ExprKind::Ident(name) => Some(vec![name.clone()]),
            parser::ExprKind::Field { expr, field, .. } => {
                let mut path = dotted(expr)?;
                path.push(field.clone());
                Some(path)
            }
            _ => None,
        }
    }
    if !matches!(
        meta.name.trim_start_matches(':'),
        "build" | "autoBuild" | "genericBuild"
    ) {
        return;
    }
    let Some(parser::ExprKind::Call { expr, .. }) = meta.params.first().map(|p| &p.kind) else {
        return;
    };
    let Some(mut path) = dotted(expr) else {
        return;
    };
    path.pop();
    while !path.is_empty() {
        paths.push(path.join("."));
        path.pop();
    }
}

/// The qualified names a module's declarations take, both `pkg.Type` and
/// `pkg.Module.Type`, across every conditional branch.
fn declared_type_names(file: &parser::HaxeFile) -> std::collections::BTreeSet<String> {
    fn walk(
        decls: &[parser::TypeDeclaration],
        prefixes: &[String],
        names: &mut std::collections::BTreeSet<String>,
    ) {
        for decl in decls {
            let name = match decl {
                parser::TypeDeclaration::Class(d) => &d.name,
                parser::TypeDeclaration::Interface(d) => &d.name,
                parser::TypeDeclaration::Enum(d) => &d.name,
                parser::TypeDeclaration::Typedef(d) => &d.name,
                parser::TypeDeclaration::Abstract(d) => &d.name,
                parser::TypeDeclaration::Conditional(c) => {
                    walk(&c.if_branch.content, prefixes, names);
                    for branch in &c.elseif_branches {
                        walk(&branch.content, prefixes, names);
                    }
                    if let Some(other) = &c.else_branch {
                        walk(other, prefixes, names);
                    }
                    continue;
                }
            };
            for prefix in prefixes {
                names.insert(format!("{prefix}{name}"));
            }
        }
    }
    let package = file
        .package
        .as_ref()
        .map(|p| p.path.join("."))
        .filter(|p| !p.is_empty())
        .map(|p| format!("{p}."))
        .unwrap_or_default();
    let module = std::path::Path::new(&file.filename)
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("");
    let prefixes = [package.clone(), format!("{package}{module}.")];
    let mut names = std::collections::BTreeSet::new();
    walk(&file.declarations, &prefixes, &mut names);
    names
}
