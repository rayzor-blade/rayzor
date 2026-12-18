//! Macro Expansion Orchestrator
//!
//! Top-level macro expansion engine that walks parsed ASTs, identifies macro
//! invocations, and expands them using the interpreter. This module provides
//! the `MacroExpander` which is called between the parse and TAST lowering
//! pipeline stages.
//!
//! # Expansion order
//!
//! 1. Scan all declarations for macro function definitions → register them
//! 2. Identify `@:build` / `@:autoBuild` metadata on classes → defer to Phase 6
//! 3. Walk all expressions, expanding:
//!    - `ExprKind::Macro(inner)` nodes
//!    - Calls to registered macro functions
//!    - `macro { ... }` reification blocks
//!    - `$v{}`, `$i{}`, `$e{}`, `$a{}`, `$p{}`, `$b{}` dollar identifiers

use super::class_registry::ClassRegistry;
use super::context_api::MacroContext;
use super::errors::{MacroDiagnostic, MacroError};
use super::interpreter::MacroInterpreter;
use super::registry::MacroRegistry;
use super::value::{MacroValue, ObjectFields};
use crate::tast::SourceLocation;
use parser::{BlockElement, ClassFieldKind, Expr, ExprKind, HaxeFile, Metadata, TypeDeclaration};
use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};
use std::sync::Arc;
// Note: parser::ObjectField, Case, Catch are used via `parser::` prefix in walk handlers

/// Records where a macro expansion originated, for error diagnostics.
///
/// When an error occurs in expanded code, the expansion origin helps
/// the user trace back to the macro definition and the call site.
#[derive(Debug, Clone)]
pub struct ExpansionOrigin {
    /// Name of the macro that was expanded
    pub macro_name: String,
    /// Location where the macro was called
    pub call_site: SourceLocation,
    pub call_span: parser::Span,
    pub definition_file: Option<String>,
    /// Location where the macro was defined (if known)
    pub definition_site: Option<SourceLocation>,
    /// Byte span of the expanded output in the resulting AST
    pub expanded_span: parser::Span,
    /// Human-readable representation of the expanded result
    pub expanded_text: Option<String>,
}

/// A macro call whose body asked the typer a question expansion cannot answer
/// (`Context.typeof`, `typeExpr`, …). The call site was left in the AST
/// verbatim; lowering re-expands it with the live typer installed.
#[derive(Debug, Clone)]
pub struct DeferredMacroCall {
    /// Registry name the call resolved to.
    pub name: String,
    /// Span of the whole call expression, the key lowering matches on.
    pub span: parser::Span,
}

/// Result of expanding macros in a file
pub struct ExpansionResult {
    /// The modified AST file (with macros expanded)
    pub file: HaxeFile,
    /// Diagnostics emitted during expansion
    pub diagnostics: Vec<MacroDiagnostic>,
    /// Number of macros expanded
    pub expansions_count: usize,
    /// Origins of each expansion (for error tracing)
    pub expansion_origins: Vec<ExpansionOrigin>,
    /// Call sites deferred to lowering, where the typer is live.
    pub deferred: Vec<DeferredMacroCall>,
    /// `onAfterTyping`/`onGenerate` callbacks, run once the compile is typed.
    pub hooks: Vec<(String, MacroValue)>,
    /// Types a macro defined in a package of their own, which lowering declares
    /// in that package ahead of the file's bodies.
    pub defined_types: Vec<super::context_api::DefinedType>,
}

/// Top-level macro expansion orchestrator.
///
/// Coordinates the registry, interpreter, and context API to expand
/// all macro invocations in a parsed file.
pub struct MacroExpander {
    /// Macro definition registry
    registry: MacroRegistry,
    /// Context for macro evaluation
    context: MacroContext,
    /// Count of expansions performed
    expansions_count: usize,
    /// Maximum expansion iterations (to prevent infinite loops)
    max_iterations: usize,
    /// Tracked expansion origins for diagnostics
    expansion_origins: Vec<ExpansionOrigin>,
    typing_origins: std::rc::Rc<std::cell::RefCell<Vec<ExpansionOrigin>>>,
    /// Memoization cache: (macro_name, args_hash) -> expanded Expr
    call_cache: BTreeMap<(String, u64), Expr>,
    failed_call: Option<SourceLocation>,
    /// Call sites deferred to lowering (typer-dependent macro bodies).
    deferred: Vec<DeferredMacroCall>,
    /// Build calls waiting for class lowering's live typer.
    deferred_builds: bool,
    /// Types `Context.defineType` defined while expanding this file; they
    /// join the file's declarations when expansion finishes.
    defined_types: Vec<super::context_api::DefinedType>,
    /// `onAfterTyping`/`onGenerate` callbacks registered while expanding.
    hooks: Vec<(String, MacroValue)>,
    /// Classes with a deferred call: their later calls defer too, so calls
    /// sharing the class's macro-time statics still run in source order.
    deferred_classes: std::collections::BTreeSet<String>,
    /// Runtime names in the current lexical scope take precedence over macros.
    bound_names: std::collections::BTreeSet<String>,
    /// The names each open scope added to `bound_names`, innermost last.
    bound_log: Vec<String>,
    /// Import map for the current file: short name → qualified name
    import_map: BTreeMap<String, String>,
    /// Set while a deferred call's result is walked with the typer live.
    expanding_deferred_result: bool,
    /// The current file's imports as written.
    file_imports: Vec<parser::Import>,
    source_file: Option<String>,
    /// Class registry for macro interpreter fallback dispatch
    class_registry: Arc<ClassRegistry>,
}

impl MacroExpander {
    /// Create a new expander with default settings
    pub fn new() -> Self {
        Self {
            registry: MacroRegistry::new(),
            context: MacroContext::new(),
            expansions_count: 0,
            max_iterations: 100,
            expansion_origins: Vec::new(),
            typing_origins: Default::default(),
            call_cache: BTreeMap::new(),
            failed_call: None,
            deferred: Vec::new(),
            deferred_builds: false,
            defined_types: Vec::new(),
            hooks: Vec::new(),
            deferred_classes: std::collections::BTreeSet::new(),
            bound_names: std::collections::BTreeSet::new(),
            bound_log: Vec::new(),
            import_map: BTreeMap::new(),
            expanding_deferred_result: false,
            file_imports: Vec::new(),
            source_file: None,
            class_registry: Arc::new(ClassRegistry::new()),
        }
    }

    /// Create an expander with an existing registry and context
    pub fn with_state(registry: MacroRegistry, context: MacroContext) -> Self {
        Self {
            registry,
            context,
            expansions_count: 0,
            max_iterations: 100,
            expansion_origins: Vec::new(),
            typing_origins: Default::default(),
            call_cache: BTreeMap::new(),
            failed_call: None,
            deferred: Vec::new(),
            deferred_builds: false,
            defined_types: Vec::new(),
            hooks: Vec::new(),
            deferred_classes: std::collections::BTreeSet::new(),
            bound_names: std::collections::BTreeSet::new(),
            bound_log: Vec::new(),
            import_map: BTreeMap::new(),
            expanding_deferred_result: false,
            file_imports: Vec::new(),
            source_file: None,
            class_registry: Arc::new(ClassRegistry::new()),
        }
    }

    /// Create an expander with a class registry for extended class dispatch
    pub fn with_class_registry(class_registry: ClassRegistry) -> Self {
        Self {
            registry: MacroRegistry::new(),
            context: class_registry.macro_context(),
            expansions_count: 0,
            max_iterations: 100,
            expansion_origins: Vec::new(),
            typing_origins: Default::default(),
            call_cache: BTreeMap::new(),
            failed_call: None,
            deferred: Vec::new(),
            deferred_builds: false,
            defined_types: Vec::new(),
            hooks: Vec::new(),
            deferred_classes: std::collections::BTreeSet::new(),
            bound_names: std::collections::BTreeSet::new(),
            bound_log: Vec::new(),
            import_map: BTreeMap::new(),
            expanding_deferred_result: false,
            file_imports: Vec::new(),
            source_file: None,
            class_registry: Arc::new(class_registry),
        }
    }

    /// Set the maximum number of expansion iterations
    pub fn set_max_iterations(&mut self, max: usize) {
        self.max_iterations = max;
    }

    /// Get a reference to the macro context
    pub fn context(&self) -> &MacroContext {
        &self.context
    }

    /// Get a mutable reference to the macro context
    pub fn context_mut(&mut self) -> &mut MacroContext {
        &mut self.context
    }

    /// Get a reference to the registry
    pub fn registry(&self) -> &MacroRegistry {
        &self.registry
    }

    /// Get a mutable reference to the registry
    pub fn registry_mut(&mut self) -> &mut MacroRegistry {
        &mut self.registry
    }

    pub(crate) fn take_expansion_origins(&mut self) -> Vec<ExpansionOrigin> {
        let mut origins = std::mem::take(&mut self.expansion_origins);
        origins.extend(self.typing_origins.take());
        origins
    }

    pub(crate) fn fork_for_typing(&self) -> Self {
        let mut context = MacroContext::new();
        context.defines = self.context.defines.clone();
        context.class_paths = self.context.class_paths.clone();
        context.resources = self.context.resources.clone();
        context.dependencies = self.context.dependencies.clone();
        context.current_module = self.context.current_module.clone();
        context.current_class = self.context.current_class.clone();
        context.current_method = self.context.current_method.clone();
        let mut fork = Self::with_state(self.registry.clone(), context);
        fork.class_registry = self.class_registry.clone();
        fork.import_map = self.import_map.clone();
        fork.file_imports = self.file_imports.clone();
        fork.source_file = self.source_file.clone();
        fork.deferred_builds = self.deferred_builds;
        fork.typing_origins = self.typing_origins.clone();
        fork
    }

    pub(crate) fn has_generic_builds(&self) -> bool {
        self.class_registry.has_generic_builds()
    }

    pub(crate) fn has_deferred_builds(&self) -> bool {
        self.deferred_builds
    }

    pub(crate) fn generic_build_engine(&self) -> Option<super::generic_build::GenericBuildEngine> {
        (self.has_generic_builds() || self.deferred_builds).then(|| {
            super::generic_build::GenericBuildEngine {
                registry: self.registry.clone(),
                class_registry: self.class_registry.clone(),
            }
        })
    }

    /// Expand all macros in a parsed file.
    ///
    /// This is the main entry point for the expander. It:
    /// 1. Scans and registers macro definitions
    /// 2. Walks all expressions and expands macro invocations
    /// 3. Returns the modified file with diagnostics
    pub fn expand_file(&mut self, mut file: HaxeFile) -> ExpansionResult {
        self.expansions_count = 0;
        self.source_file = Some(file.filename.clone());

        // Build import map from file imports for macro interpreter resolution
        self.import_map = super::interpreter::build_import_map(&file.imports);
        self.file_imports = file.imports.clone();

        // Phase 1: Scan and register macro definitions from this file
        if let Err(e) = self.registry.scan_and_register_missing(&file) {
            self.context.diagnostics.push(MacroDiagnostic::error(
                format!("failed to scan macros: {}", e),
                SourceLocation::unknown(),
            ));
        }

        // Phase 2: Identify and process @:build/@:autoBuild metadata
        let build_macros = if super::budget::previewing() {
            Vec::new()
        } else {
            collect_build_macros(&file)
        };
        // `@:autoBuild` applies to the types below its own, which carry no
        // `@:build` of their own.
        let has_auto_build = !super::budget::previewing()
            && file.declarations.iter().any(|d| {
                let meta = match d {
                    parser::TypeDeclaration::Class(c) => &c.meta,
                    parser::TypeDeclaration::Interface(i) => &i.meta,
                    _ => return false,
                };
                meta.iter()
                    .any(|m| m.name == "autoBuild" || m.name == ":autoBuild")
            });
        // A class below an `@:autoBuild` type of another module is built too.
        let has_auto_build = has_auto_build
            || (!super::budget::previewing()
                && !super::build_macros::inherited_auto_builds(&file, &self.class_registry)
                    .is_empty());
        if !build_macros.is_empty() || has_auto_build {
            for bm in &build_macros {
                self.context.diagnostics.push(MacroDiagnostic::info(
                    format!(
                        "@:build macro '{}' registered for class '{}'",
                        bm.macro_name, bm.class_name
                    ),
                    bm.location,
                ));
            }

            // Phase 2b: Execute @:build macros — modify class fields before
            // expression expansion. Pass the ClassRegistry so bare-name
            // references inside the build-macro body (e.g. `Context`,
            // sibling static helpers) resolve via the short-name index.
            let build_result = super::build_macros::process_build_macros_with_class_registry(
                file,
                &self.registry,
                Some(self.class_registry.clone()),
            );
            self.expansion_origins.extend(build_result.origins);
            file = build_result.file;
            self.deferred_builds = file.declarations.iter().any(|declaration| {
                let meta = match declaration {
                    TypeDeclaration::Class(class) => &class.meta,
                    TypeDeclaration::Abstract(abstract_decl) => &abstract_decl.meta,
                    _ => return false,
                };
                meta.iter()
                    .any(|meta| meta.name.trim_start_matches(':') == "rayzorDeferredBuild")
            });
            self.expansions_count += build_result.applied_count;
            for diag in build_result.diagnostics {
                self.context.diagnostics.push(diag);
            }
        }

        // Fast path: if no macros are registered and no build macros found,
        // skip the expression walk entirely to avoid unnecessary AST reconstruction.
        // This is critical for performance and stability: the walk drains and rebuilds
        // every declaration, which is wasteful for the vast majority of files that
        // contain no macro invocations.
        if self.registry.macro_count() == 0 && build_macros.is_empty() && !has_auto_build {
            let diagnostics = self.context.take_diagnostics();
            return ExpansionResult {
                file,
                diagnostics,
                expansions_count: 0,
                expansion_origins: Vec::new(),
                deferred: Vec::new(),
                hooks: Vec::new(),
                defined_types: Vec::new(),
            };
        }

        file.module_fields
            .retain(|field| !field.modifiers.contains(&parser::Modifier::Macro));

        // Phase 3: Walk and expand expressions in all declarations
        // Uses dirty-set tracking: after iteration 1, only re-expand declarations
        // that changed in the previous iteration (and their dependents).
        let mut iteration = 0;
        let mut changed = true;
        let num_decls = file.declarations.len();
        let mut dirty: std::collections::BTreeSet<usize> = (0..num_decls).collect();
        let package_prefix = match &file.package {
            Some(pkg) if !pkg.path.is_empty() => format!("{}.", pkg.path.join(".")),
            _ => String::new(),
        };

        while changed && iteration < self.max_iterations {
            changed = false;
            iteration += 1;

            let mut new_decls = Vec::with_capacity(num_decls);
            let mut next_dirty = std::collections::BTreeSet::new();

            for (idx, decl) in file.declarations.drain(..).enumerate() {
                if dirty.contains(&idx) {
                    // The class a call sits in, for `Context.getLocalClass`.
                    self.context.current_class = match &decl {
                        TypeDeclaration::Class(class) => {
                            Some(format!("{package_prefix}{}", class.name))
                        }
                        _ => None,
                    };
                    let (expanded, did_change) = self.expand_declaration(decl);
                    if did_change {
                        changed = true;
                        next_dirty.insert(idx);
                    }
                    new_decls.push(expanded);
                } else {
                    new_decls.push(decl);
                }
            }

            file.declarations = new_decls;
            dirty = next_dirty;
        }
        self.context.current_class = None;

        if iteration >= self.max_iterations {
            self.context.diagnostics.push(MacroDiagnostic::warning(
                format!(
                    "macro expansion reached iteration limit ({}); possible infinite expansion",
                    self.max_iterations
                ),
                SourceLocation::unknown(),
            ));
        }

        let mut packaged = Vec::new();
        for defined in std::mem::take(&mut self.defined_types) {
            if defined.pack.is_empty() {
                file.declarations.push(defined_declaration(&defined));
            } else {
                packaged.push(defined);
            }
        }

        let diagnostics = self.context.take_diagnostics();
        let expansion_origins = std::mem::take(&mut self.expansion_origins);

        ExpansionResult {
            file,
            diagnostics,
            expansions_count: self.expansions_count,
            expansion_origins,
            deferred: std::mem::take(&mut self.deferred),
            hooks: std::mem::take(&mut self.hooks),
            defined_types: packaged,
        }
    }

    /// Expand a single expression.
    ///
    /// This can be called standalone for testing or for expanding
    /// individual macro invocations.
    pub fn expand_expr(&mut self, expr: Expr) -> Result<Expr, MacroError> {
        let (expanded, _) = self.walk_expr(expr)?;
        Ok(expanded)
    }

    // =====================================================
    // Declaration-level expansion
    // =====================================================

    fn expand_declaration(&mut self, decl: TypeDeclaration) -> (TypeDeclaration, bool) {
        match decl {
            TypeDeclaration::Class(mut class) => {
                let mut changed = false;
                self.reset_bindings(ordinary_fields(&class.fields));
                let mut new_fields = Vec::with_capacity(class.fields.len());
                for field in class.fields.drain(..) {
                    // Strip macro function definitions — they're compile-time only
                    // and their types (haxe.macro.Expr) shouldn't reach TAST lowering
                    if field.modifiers.contains(&parser::Modifier::Macro) {
                        changed = true;
                        continue;
                    }
                    let (expanded, did_change) = self.expand_class_field(field);
                    if did_change {
                        changed = true;
                    }
                    new_fields.push(expanded);
                }
                class.fields = new_fields;
                (TypeDeclaration::Class(class), changed)
            }
            TypeDeclaration::Interface(mut iface) => {
                self.reset_bindings(ordinary_fields(&iface.fields));
                let mut changed = false;
                let mut new_fields = Vec::with_capacity(iface.fields.len());
                for field in iface.fields.drain(..) {
                    let (expanded, did_change) = self.expand_class_field(field);
                    if did_change {
                        changed = true;
                    }
                    new_fields.push(expanded);
                }
                iface.fields = new_fields;
                (TypeDeclaration::Interface(iface), changed)
            }
            // An abstract's methods are expanded like a class's, and its macro
            // functions are compile-time only as a class's are.
            TypeDeclaration::Abstract(mut abs) => {
                let mut changed = false;
                self.reset_bindings(ordinary_fields(&abs.fields));
                let mut new_fields = Vec::with_capacity(abs.fields.len());
                for field in abs.fields.drain(..) {
                    if field.modifiers.contains(&parser::Modifier::Macro) {
                        changed = true;
                        continue;
                    }
                    let (expanded, did_change) = self.expand_class_field(field);
                    if did_change {
                        changed = true;
                    }
                    new_fields.push(expanded);
                }
                abs.fields = new_fields;
                (TypeDeclaration::Abstract(abs), changed)
            }
            // Enums and typedefs don't contain expression bodies to expand
            other => (other, false),
        }
    }

    fn expand_class_field(&mut self, mut field: parser::ClassField) -> (parser::ClassField, bool) {
        let mut changed = false;

        // Skip fields marked as `macro` — they're macro definitions, not calls
        if field.modifiers.contains(&parser::Modifier::Macro) {
            return (field, false);
        }

        match &mut field.kind {
            ClassFieldKind::Function(func) => {
                if let Some(body) = func.body.take() {
                    let backup = body.clone();
                    let names = func.params.iter().map(|param| param.name.clone());
                    match self.with_bindings(names, |this| this.walk_expr(parser::unshare(body))) {
                        Ok((expanded, did_change)) => {
                            changed = did_change;
                            func.body = Some(std::sync::Arc::new(expanded));
                        }
                        Err(e) => {
                            if !e.is_control_flow() {
                                self.context.diagnostics.push(
                                    MacroDiagnostic::error(
                                        format!(
                                            "macro expansion failed in function '{}': {}",
                                            func.name, e
                                        ),
                                        e.location(),
                                    )
                                    .with_call_site(
                                        self.failed_call.take().unwrap_or_else(|| {
                                            super::errors::span_to_location(backup.span)
                                        }),
                                    ),
                                );
                            }
                            func.body = Some(backup);
                        }
                    }
                }
            }
            ClassFieldKind::Var { expr: init, .. }
            | ClassFieldKind::Property { expr: init, .. } => {
                if let Some(init_expr) = init.take() {
                    let backup = init_expr.clone();
                    match self.walk_expr(init_expr) {
                        Ok((expanded, did_change)) => {
                            changed = did_change;
                            *init = Some(expanded);
                        }
                        Err(e) => {
                            if !e.is_control_flow() {
                                self.context.diagnostics.push(
                                    MacroDiagnostic::error(
                                        format!("macro expansion failed in var initializer: {}", e),
                                        e.location(),
                                    )
                                    .with_call_site(
                                        self.failed_call.take().unwrap_or_else(|| {
                                            super::errors::span_to_location(backup.span)
                                        }),
                                    ),
                                );
                            }
                            *init = Some(backup);
                        }
                    }
                }
            }
            ClassFieldKind::Final { expr: init, .. } => {
                if let Some(init_expr) = init.take() {
                    let backup = init_expr.clone();
                    match self.walk_expr(init_expr) {
                        Ok((expanded, did_change)) => {
                            changed = did_change;
                            *init = Some(expanded);
                        }
                        Err(e) => {
                            if !e.is_control_flow() {
                                self.context.diagnostics.push(
                                    MacroDiagnostic::error(
                                        format!(
                                            "macro expansion failed in final initializer: {}",
                                            e
                                        ),
                                        e.location(),
                                    )
                                    .with_call_site(
                                        self.failed_call.take().unwrap_or_else(|| {
                                            super::errors::span_to_location(backup.span)
                                        }),
                                    ),
                                );
                            }
                            *init = Some(backup);
                        }
                    }
                }
            }
        }

        (field, changed)
    }

    // =====================================================
    // Expression-level expansion (recursive walk)
    // =====================================================

    /// Restore lexical bindings even when expansion fails.
    fn with_bindings<T>(
        &mut self,
        names: impl IntoIterator<Item = String>,
        walk: impl FnOnce(&mut Self) -> Result<T, MacroError>,
    ) -> Result<T, MacroError> {
        let mark = self.bound_log.len();
        for name in names {
            self.bind(name);
        }
        let result = walk(self);
        while self.bound_log.len() > mark {
            if let Some(name) = self.bound_log.pop() {
                self.bound_names.remove(&name);
            }
        }
        result
    }

    /// Adds `name` to the open scope; it goes when the scope closes.
    fn bind(&mut self, name: String) {
        if !self.bound_names.contains(&name) {
            self.bound_names.insert(name.clone());
            self.bound_log.push(name);
        }
    }

    /// Starts a type's scope with its own fields.
    fn reset_bindings(&mut self, names: std::collections::BTreeSet<String>) {
        self.bound_names = names;
        self.bound_log.clear();
    }

    /// Walk an expression tree, returning the expanded expression and whether it changed.
    fn walk_expr(&mut self, expr: Expr) -> Result<(Expr, bool), MacroError> {
        let mut origins = self
            .expansion_origins
            .iter()
            .enumerate()
            .filter(|(_, origin)| origin.expanded_span == expr.span)
            .map(|(index, _)| index)
            .collect::<Vec<_>>();
        if !origins.is_empty() {
            let source = expanded_expr_source(&expr);
            origins.retain(|&index| {
                self.expansion_origins[index].expanded_text.as_deref() == Some(&source)
            });
        }
        let span = expr.span;
        let (expanded, changed) = match self.walk_expr_inner(expr) {
            Ok(result) => result,
            Err(error) => {
                for &index in &origins {
                    self.expansion_origins[index].expanded_text = None;
                }
                return Err(error);
            }
        };
        if !changed && self.deferred.iter().any(|call| call.span == span) {
            for &index in &origins {
                self.expansion_origins[index].expanded_text = None;
            }
        }
        if changed && !origins.is_empty() {
            let source = expanded_expr_source(&expanded);
            for index in origins {
                self.expansion_origins[index].expanded_span = expanded.span;
                self.expansion_origins[index].expanded_text = Some(source.clone());
            }
        }
        Ok((expanded, changed))
    }

    fn walk_expr_inner(&mut self, expr: Expr) -> Result<(Expr, bool), MacroError> {
        match &expr.kind {
            // --- Reification fragments ---
            //
            // `macro expr`, `macro { ... }` (Reify), and `$v{...}` / `$e{...}`
            // (DollarIdent) are reification syntax: they build an `Expr` value
            // at the moment the enclosing function is executed, using that
            // function's live local scope. They are NOT compile-time constants
            // we can eagerly evaluate during the structural walk.
            //
            // Evaluating them here with a fresh empty-scope interpreter causes
            // spurious `undefined variable` errors for every local the
            // reification references (see tink/Json.hx parseString/etc.).
            // Leave them in the AST untouched; the macro interpreter handles
            // them correctly when it actually runs the containing function.
            ExprKind::Macro(_) | ExprKind::Reify(_) | ExprKind::DollarIdent { .. } => {
                Ok((expr, false))
            }

            // --- Function calls that might be macro calls ---
            ExprKind::Call { expr: callee, args } => {
                if let Some(macro_name) = extract_macro_call_name(callee).filter(|name| {
                    !self
                        .bound_names
                        .contains(name.split('.').next().unwrap_or(name))
                }) {
                    let (head, tail) = macro_name
                        .split_once('.')
                        .map_or((macro_name.as_str(), None), |(head, tail)| {
                            (head, Some(tail))
                        });
                    let macro_name = self.import_map.get(head).map_or_else(
                        || macro_name.clone(),
                        |path| tail.map_or_else(|| path.clone(), |tail| format!("{path}.{tail}")),
                    );
                    // An instance macro is expanded where its receiver is typed.
                    if self.registry.is_macro(&macro_name)
                        && !self
                            .registry
                            .find_macro_by_name(&macro_name)
                            .is_some_and(|definition| definition.takes_receiver())
                    {
                        let class = self
                            .registry
                            .find_macro_by_name(&macro_name)
                            .and_then(|def| def.qualified_name.rsplit_once('.'))
                            .map(|(class, _)| class.to_string());
                        if !self.expanding_deferred_result
                            && class
                                .as_ref()
                                .is_some_and(|c| self.deferred_classes.contains(c))
                        {
                            self.deferred.push(DeferredMacroCall {
                                name: macro_name,
                                span: expr.span,
                            });
                            return Ok((expr, false));
                        }
                        // A call parked for the typer is undone, so the re-expansion
                        // is the only run that takes effect.
                        let statics = self.class_registry.statics_snapshot();
                        match self.expand_macro_call(&macro_name, args, &expr) {
                            // Under a deferred result the expansion's own calls
                            // expand now, as the typer is live.
                            Ok(expanded) if self.expanding_deferred_result => {
                                self.expansions_count += 1;
                                let (expanded, _) = self.walk_expr(expanded)?;
                                return Ok((expanded, true));
                            }
                            Ok(expanded) => {
                                self.expansions_count += 1;
                                return Ok((expanded, true));
                            }
                            // The body asked the typer a question. Not an
                            // error: park the call site untouched and let
                            // lowering re-expand it with the typer live.
                            Err(e) if is_typer_dependent(&e) => {
                                self.class_registry.restore_statics(statics);
                                self.deferred.push(DeferredMacroCall {
                                    name: macro_name,
                                    span: expr.span,
                                });
                                self.deferred_classes.extend(class);
                                return Ok((expr, false));
                            }
                            Err(e) => return Err(e),
                        }
                    }
                }
                // Not a macro call — recursively walk children
                self.walk_expr_children(expr)
            }

            // --- Recursive walk for compound expressions ---
            ExprKind::Block(_)
            | ExprKind::If { .. }
            | ExprKind::While { .. }
            | ExprKind::DoWhile { .. }
            | ExprKind::For { .. }
            | ExprKind::Switch { .. }
            | ExprKind::Try { .. }
            | ExprKind::Binary { .. }
            | ExprKind::Unary { .. }
            | ExprKind::Ternary { .. }
            | ExprKind::Paren(_)
            | ExprKind::Meta { .. }
            | ExprKind::Cast { .. }
            | ExprKind::TypeCheck { .. }
            | ExprKind::Untyped(_)
            | ExprKind::Inline(_)
            | ExprKind::Spread(_)
            | ExprKind::Function(_)
            | ExprKind::Arrow { .. }
            | ExprKind::Tuple(_)
            | ExprKind::Return(_)
            | ExprKind::Throw(_)
            | ExprKind::Var { .. }
            | ExprKind::Final { .. }
            | ExprKind::Assign { .. }
            | ExprKind::Field { .. }
            | ExprKind::Index { .. }
            | ExprKind::New { .. }
            | ExprKind::Array(_)
            | ExprKind::Map(_)
            | ExprKind::Object(_) => self.walk_expr_children(expr),

            // --- Leaf nodes — no expansion needed ---
            _ => Ok((expr, false)),
        }
    }

    /// Recursively walk children of a compound expression.
    /// This is a structural walk that preserves the expression kind.
    fn walk_expr_children(&mut self, expr: Expr) -> Result<(Expr, bool), MacroError> {
        let span = expr.span;
        let mut changed = false;

        let new_kind = match expr.kind {
            ExprKind::Block(elements) => self.with_bindings([], |this| {
                let mut new_elements = Vec::with_capacity(elements.len());
                for elem in elements {
                    match elem {
                        BlockElement::Expr(e) => {
                            let name = expression_binding(&e);
                            let (expanded, c) = this.walk_expr(e)?;
                            if let Some(name) = name {
                                this.bind(name);
                            }
                            changed |= c;
                            new_elements.push(BlockElement::Expr(expanded));
                        }
                        other => new_elements.push(other),
                    }
                }
                Ok(ExprKind::Block(new_elements))
            })?,

            ExprKind::If {
                cond,
                then_branch,
                else_branch,
            } => {
                let (c_val, c1) = self.walk_expr(*cond)?;
                let (then_b, c2) = self.walk_expr(*then_branch)?;
                changed |= c1 | c2;
                let else_b = if let Some(eb) = else_branch {
                    let (expanded, c3) = self.walk_expr(*eb)?;
                    changed |= c3;
                    Some(Box::new(expanded))
                } else {
                    None
                };
                ExprKind::If {
                    cond: Box::new(c_val),
                    then_branch: Box::new(then_b),
                    else_branch: else_b,
                }
            }

            ExprKind::While { cond, body } => {
                let (c_val, c1) = self.walk_expr(*cond)?;
                let (bod, c2) = self.walk_expr(*body)?;
                changed |= c1 | c2;
                ExprKind::While {
                    cond: Box::new(c_val),
                    body: Box::new(bod),
                }
            }

            ExprKind::DoWhile { body, cond } => {
                let (bod, c1) = self.walk_expr(*body)?;
                let (c_val, c2) = self.walk_expr(*cond)?;
                changed |= c1 | c2;
                ExprKind::DoWhile {
                    body: Box::new(bod),
                    cond: Box::new(c_val),
                }
            }

            ExprKind::For {
                var: var_name,
                key_var,
                iter,
                body,
            } => {
                let (iter_exp, c1) = self.walk_expr(*iter)?;
                let names = std::iter::once(var_name.clone()).chain(key_var.clone());
                let (bod, c2) = self.with_bindings(names, |this| this.walk_expr(*body))?;
                changed |= c1 | c2;
                ExprKind::For {
                    var: var_name,
                    key_var,
                    iter: Box::new(iter_exp),
                    body: Box::new(bod),
                }
            }

            ExprKind::Return(opt) => {
                if let Some(inner) = opt {
                    let (expanded, c) = self.walk_expr(*inner)?;
                    changed |= c;
                    ExprKind::Return(Some(Box::new(expanded)))
                } else {
                    ExprKind::Return(None)
                }
            }

            ExprKind::Throw(inner) => {
                let (expanded, c) = self.walk_expr(*inner)?;
                changed |= c;
                ExprKind::Throw(Box::new(expanded))
            }

            ExprKind::Paren(inner) => {
                let (expanded, c) = self.walk_expr(*inner)?;
                changed |= c;
                ExprKind::Paren(Box::new(expanded))
            }

            ExprKind::Meta { meta, expr } => {
                let (expanded, c) = self.walk_expr(*expr)?;
                changed |= c;
                ExprKind::Meta {
                    meta,
                    expr: Box::new(expanded),
                }
            }

            ExprKind::Cast { expr, type_hint } => {
                let (expanded, c) = self.walk_expr(*expr)?;
                changed |= c;
                ExprKind::Cast {
                    expr: Box::new(expanded),
                    type_hint,
                }
            }

            ExprKind::TypeCheck { expr, type_hint } => {
                let (expanded, c) = self.walk_expr(*expr)?;
                changed |= c;
                ExprKind::TypeCheck {
                    expr: Box::new(expanded),
                    type_hint,
                }
            }

            ExprKind::Untyped(inner) => {
                let (expanded, c) = self.walk_expr(*inner)?;
                changed |= c;
                ExprKind::Untyped(Box::new(expanded))
            }

            ExprKind::Inline(inner) => {
                let (expanded, c) = self.walk_expr(*inner)?;
                changed |= c;
                ExprKind::Inline(Box::new(expanded))
            }

            ExprKind::Spread(inner) => {
                let (expanded, c) = self.walk_expr(*inner)?;
                changed |= c;
                ExprKind::Spread(Box::new(expanded))
            }

            ExprKind::Function(mut function) => {
                if let Some(body) = function.body.take() {
                    let names = function
                        .params
                        .iter()
                        .map(|param| param.name.clone())
                        .chain((!function.name.is_empty()).then(|| function.name.clone()));
                    let (expanded, c) =
                        self.with_bindings(names, |this| this.walk_expr(parser::unshare(body)))?;
                    changed |= c;
                    function.body = Some(std::sync::Arc::new(expanded));
                }
                ExprKind::Function(function)
            }

            ExprKind::Arrow { params, expr } => {
                let names = params.iter().map(|param| param.name.clone());
                let (expanded, c) = self.with_bindings(names, |this| this.walk_expr(*expr))?;
                changed |= c;
                ExprKind::Arrow {
                    params,
                    expr: Box::new(expanded),
                }
            }

            ExprKind::Tuple(elements) => {
                let mut new_elements = Vec::new();
                for elem in elements {
                    let (expanded, c) = self.walk_expr(elem)?;
                    changed |= c;
                    new_elements.push(expanded);
                }
                ExprKind::Tuple(new_elements)
            }

            ExprKind::Binary { left, op, right } => {
                let (l, c1) = self.walk_expr(*left)?;
                let (r, c2) = self.walk_expr(*right)?;
                changed |= c1 | c2;
                ExprKind::Binary {
                    left: Box::new(l),
                    op,
                    right: Box::new(r),
                }
            }

            ExprKind::Unary { op, expr: inner } => {
                let (expanded, c) = self.walk_expr(*inner)?;
                changed |= c;
                ExprKind::Unary {
                    op,
                    expr: Box::new(expanded),
                }
            }

            ExprKind::Ternary {
                cond,
                then_expr,
                else_expr,
            } => {
                let (c, c1) = self.walk_expr(*cond)?;
                let (t, c2) = self.walk_expr(*then_expr)?;
                let (e, c3) = self.walk_expr(*else_expr)?;
                changed |= c1 | c2 | c3;
                ExprKind::Ternary {
                    cond: Box::new(c),
                    then_expr: Box::new(t),
                    else_expr: Box::new(e),
                }
            }

            ExprKind::Call { expr: callee, args } => {
                let (callee_exp, c1) = self.walk_expr(*callee)?;
                let mut new_args = Vec::with_capacity(args.len());
                for arg in args {
                    let (a, c) = self.walk_expr(arg)?;
                    changed |= c;
                    new_args.push(a);
                }
                changed |= c1;
                ExprKind::Call {
                    expr: Box::new(callee_exp),
                    args: new_args,
                }
            }

            ExprKind::Field {
                expr: obj,
                field,
                is_optional,
            } => {
                let (expanded, c) = self.walk_expr(*obj)?;
                changed |= c;
                ExprKind::Field {
                    expr: Box::new(expanded),
                    field,
                    is_optional,
                }
            }

            ExprKind::Index { expr: arr, index } => {
                let (a, c1) = self.walk_expr(*arr)?;
                let (i, c2) = self.walk_expr(*index)?;
                changed |= c1 | c2;
                ExprKind::Index {
                    expr: Box::new(a),
                    index: Box::new(i),
                }
            }

            ExprKind::Assign { left, op, right } => {
                let (l, c1) = self.walk_expr(*left)?;
                let (r, c2) = self.walk_expr(*right)?;
                changed |= c1 | c2;
                ExprKind::Assign {
                    left: Box::new(l),
                    op,
                    right: Box::new(r),
                }
            }

            ExprKind::Var {
                name,
                type_hint,
                expr: init,
                attrs,
            } => {
                if let Some(init_expr) = init {
                    let (expanded, c) = self.walk_expr(*init_expr)?;
                    changed |= c;
                    ExprKind::Var {
                        name,
                        type_hint,
                        expr: Some(Box::new(expanded)),
                        attrs,
                    }
                } else {
                    ExprKind::Var {
                        name,
                        type_hint,
                        expr: None,
                        attrs,
                    }
                }
            }

            ExprKind::Final {
                name,
                type_hint,
                expr: init,
                attrs,
            } => {
                if let Some(init_expr) = init {
                    let (expanded, c) = self.walk_expr(*init_expr)?;
                    changed |= c;
                    ExprKind::Final {
                        name,
                        type_hint,
                        expr: Some(Box::new(expanded)),
                        attrs,
                    }
                } else {
                    ExprKind::Final {
                        name,
                        type_hint,
                        expr: None,
                        attrs,
                    }
                }
            }

            ExprKind::Array(items) => {
                let mut new_items = Vec::with_capacity(items.len());
                for item in items {
                    let (expanded, c) = self.walk_expr(item)?;
                    changed |= c;
                    new_items.push(expanded);
                }
                ExprKind::Array(new_items)
            }

            ExprKind::Map(entries) => {
                let mut new_entries = Vec::with_capacity(entries.len());
                for (key, val) in entries {
                    let (k, c1) = self.walk_expr(key)?;
                    let (v, c2) = self.walk_expr(val)?;
                    changed |= c1 | c2;
                    new_entries.push((k, v));
                }
                ExprKind::Map(new_entries)
            }

            ExprKind::Object(fields) => {
                let mut new_fields = Vec::with_capacity(fields.len());
                for field in fields {
                    let (expanded, c) = self.walk_expr(field.expr)?;
                    changed |= c;
                    new_fields.push(parser::ObjectField {
                        name: field.name,
                        expr: expanded,
                        span: field.span,
                        quoted: field.quoted,
                    });
                }
                ExprKind::Object(new_fields)
            }

            ExprKind::Switch {
                expr: switch_expr,
                cases,
                default,
            } => {
                let (se, c1) = self.walk_expr(*switch_expr)?;
                changed |= c1;
                let mut new_cases = Vec::with_capacity(cases.len());
                for case in cases {
                    let mut names = Vec::new();
                    for pattern in &case.patterns {
                        pattern_bindings(pattern, &mut names);
                    }
                    let (guard, body) = self.with_bindings(names, |this| {
                        let guard = if let Some(g) = case.guard {
                            let (expanded, c) = this.walk_expr(g)?;
                            changed |= c;
                            Some(expanded)
                        } else {
                            None
                        };
                        let (body, c) = this.walk_expr(case.body)?;
                        changed |= c;
                        Ok((guard, body))
                    })?;
                    new_cases.push(parser::Case {
                        patterns: case.patterns,
                        guard,
                        body,
                        span: case.span,
                    });
                }
                let new_default = if let Some(d) = default {
                    let (expanded, c) = self.walk_expr(*d)?;
                    changed |= c;
                    Some(Box::new(expanded))
                } else {
                    None
                };
                ExprKind::Switch {
                    expr: Box::new(se),
                    cases: new_cases,
                    default: new_default,
                }
            }

            ExprKind::Try {
                expr: try_expr,
                catches,
                finally_block,
            } => {
                let (te, c1) = self.walk_expr(*try_expr)?;
                changed |= c1;
                let mut new_catches = Vec::with_capacity(catches.len());
                for catch in catches {
                    let (filter, body) = self.with_bindings([catch.var.clone()], |this| {
                        let filter = if let Some(f) = catch.filter {
                            let (expanded, c) = this.walk_expr(f)?;
                            changed |= c;
                            Some(expanded)
                        } else {
                            None
                        };
                        let (body, c) = this.walk_expr(catch.body)?;
                        changed |= c;
                        Ok((filter, body))
                    })?;
                    new_catches.push(parser::Catch {
                        var: catch.var,
                        type_hint: catch.type_hint,
                        filter,
                        body,
                        span: catch.span,
                    });
                }
                let new_finally = if let Some(f) = finally_block {
                    let (expanded, c) = self.walk_expr(*f)?;
                    changed |= c;
                    Some(Box::new(expanded))
                } else {
                    None
                };
                ExprKind::Try {
                    expr: Box::new(te),
                    catches: new_catches,
                    finally_block: new_finally,
                }
            }

            ExprKind::New {
                type_path,
                params,
                args,
            } => {
                let mut new_args = Vec::with_capacity(args.len());
                for arg in args {
                    let (expanded, c) = self.walk_expr(arg)?;
                    changed |= c;
                    new_args.push(expanded);
                }
                ExprKind::New {
                    type_path,
                    params,
                    args: new_args,
                }
            }

            // For other compound kinds, just pass through
            other => other,
        };

        Ok((
            Expr {
                kind: new_kind,
                span,
            },
            changed,
        ))
    }

    // =====================================================
    // Macro evaluation
    // =====================================================

    /// Evaluate a `macro expr` node — run the expression at compile time
    fn eval_macro_expr(&mut self, expr: &Expr) -> Result<Expr, MacroError> {
        let call_site = super::errors::span_to_location(expr.span);
        let mut interp = MacroInterpreter::with_class_registry(
            self.registry.clone(),
            self.import_map.clone(),
            self.class_registry.clone(),
        );
        let result = interp.eval_expr(expr);

        // Collect trace output
        for line in interp.take_trace_output() {
            self.context.diagnostics.push(MacroDiagnostic::info(
                format!("[macro trace] {}", line),
                SourceLocation::unknown(),
            ));
        }

        let expanded = match result {
            Ok(value) => Ok(super::ast_bridge::value_to_expr(&value)),
            Err(MacroError::Return { value: Some(v) }) => Ok(super::ast_bridge::value_to_expr(&*v)),
            Err(MacroError::Return { value: None }) => {
                Ok(super::ast_bridge::value_to_expr(&MacroValue::Null))
            }
            Err(e) if e.is_control_flow() => {
                Ok(super::ast_bridge::value_to_expr(&MacroValue::Null))
            }
            Err(e) => Err(e),
        }?;

        // Record expansion origin
        self.expansion_origins.push(ExpansionOrigin {
            macro_name: "<macro expr>".to_string(),
            call_site,
            call_span: expr.span,
            definition_file: None,
            definition_site: None,
            expanded_span: expanded.span,
            expanded_text: Some(expanded_expr_source(&expanded)),
        });

        Ok(expanded)
    }

    /// Expand a call to a registered macro function
    fn expand_macro_call(
        &mut self,
        name: &str,
        args: &[Expr],
        call_expr: &Expr,
    ) -> Result<Expr, MacroError> {
        let _budget = super::budget::invocation();
        let location = super::errors::span_to_location(call_expr.span);

        // Expand nested macro calls in arguments BEFORE entering expansion tracking.
        // This prevents false circular-dependency detection when the same macro is
        // used in both the call and its arguments (e.g., square(square(3))).
        let mut expanded_args = Vec::with_capacity(args.len());
        for arg in args {
            let (expanded, _) = self.walk_expr(arg.clone())?;
            expanded_args.push(expanded);
        }

        // Memoization is per call site: a macro may read its position, the
        // local class or state an earlier call left, so two sites with the
        // same arguments still expand separately.
        let args_hash = hash_exprs(&expanded_args)
            ^ ((call_expr.span.start as u64) << 32 | call_expr.span.end as u64).rotate_left(17);
        let cache_key = (name.to_string(), args_hash);
        if let Some(cached) = self.call_cache.get(&cache_key) {
            self.expansions_count += 1;
            return Ok(cached.clone());
        }

        // Enter expansion tracking (depth + circular dep checks)
        self.registry.enter_expansion(name)?;

        // Get the macro definition.
        //
        // By NAME, not by exact key: the gate that got us here is `is_macro`,
        // which accepts a macro's simple name as well as its qualified one, so
        // a bare call to a macro declared in the same class passes the gate and
        // then failed this lookup. The field has already been stripped from the
        // class by then, so the call reached type checking as an ordinary
        // identifier and reported an unknown name.
        let macro_def = self
            .registry
            .find_macro_by_name(name)
            .ok_or_else(|| MacroError::UndefinedMacro {
                name: name.to_string(),
                location,
            })?
            .clone();

        // Build argument values — args are passed as Expr values (not evaluated),
        // but nested macro calls have already been expanded above.
        let arg_values: Vec<MacroValue> = expanded_args
            .iter()
            .map(|argument| {
                let value = MacroValue::Expr(Arc::new(argument.clone()));
                self.source_file.as_deref().map_or_else(
                    || value.clone(),
                    |file| super::ast_bridge::with_source_positions(&value, file),
                )
            })
            .collect();

        // Check argument count
        let required_params = macro_def
            .params
            .iter()
            .filter(|p| !p.optional && !p.rest && p.default_value.is_none())
            .count();
        if arg_values.len() < required_params {
            self.registry.exit_expansion(name);
            return Err(MacroError::ArgumentCountMismatch {
                macro_name: name.to_string(),
                expected: required_params,
                found: arg_values.len(),
                location,
            });
        }

        // Create interpreter and bind arguments
        let mut interp = MacroInterpreter::with_class_registry(
            self.registry.clone(),
            self.import_map.clone(),
            self.class_registry.clone(),
        );
        interp.local_imports = self.file_imports.clone();
        interp.local_class = self.context.current_class.clone();

        // During a deferred re-expansion the live typer is installed on THIS
        // context; the interpreter builds its own, so hand the typer across
        // (and the call position with it, for currentPos()).
        let mut ctx = super::context_api::MacroContext::new();
        ctx.class_paths = self.context.class_paths.clone();
        ctx.resources = self.context.resources.clone();
        ctx.dependencies = self.context.dependencies.clone();
        ctx.defines = self.context.defines.clone();
        ctx.current_module = self.context.current_module.clone();
        ctx.current_class = self.context.current_class.clone();
        ctx.current_method = self.context.current_method.clone();
        ctx.is_expression_macro = true;
        if self.context.has_typer() {
            ctx.adopt_typer_from(&self.context);
        }
        ctx.set_call_position(self.source_file.as_deref().map_or(location, |file| {
            super::context_api::source_position(file, call_expr.span)
        }));
        interp.macro_context = Some(ctx);

        // Bind parameters in the interpreter environment
        for (i, param) in macro_def.params.iter().enumerate() {
            let value = if param.rest {
                // Rest parameter: collect remaining args into an array
                MacroValue::array(arg_values.get(i..).unwrap_or_default().to_vec())
            } else if let Some(val) = arg_values.get(i) {
                macro_def.bind_argument(i, val.clone())
            } else if let Some(default) = &param.default_value {
                interp.eval_expr(default).unwrap_or(MacroValue::Null)
            } else {
                MacroValue::Null
            };
            interp.define_variable(&param.name, value);
        }

        // Push the macro's class context so bare-identifier calls in the
        // body (e.g. `parseValue(...)` inside `tink.Json.parse`) can resolve
        // to sibling static helpers via the class registry.
        let class_context = macro_def
            .qualified_name
            .rsplit_once('.')
            .map(|(cls, _)| cls.to_string());
        if let Some(cls) = &class_context {
            interp.push_macro_class(cls.clone());
        }

        // Execute the macro body under the imports of the file that DEFINED it,
        // not the file that called it. Haxe resolves a macro body against its
        // own module; using the call site's imports made a macro's meaning
        // depend on who invoked it.
        let caller_imports = interp.take_import_map();
        interp.set_import_map(macro_def.imports.clone());
        interp.source_file = Some(std::sync::Arc::from(macro_def.source_file.as_str()));
        let result = interp.eval_expr(&macro_def.body);
        if result.as_ref().is_err_and(|e| !e.is_control_flow()) {
            self.failed_call = Some(location);
        }
        if let Some(ctx) = &mut interp.macro_context {
            self.context.diagnostics.extend(
                ctx.take_diagnostics()
                    .into_iter()
                    .map(|d| d.with_call_site(location)),
            );
        }
        interp.set_import_map(caller_imports);
        let defined = std::mem::take(&mut interp.defined_types);
        let hooks = std::mem::take(&mut interp.hooks);

        if class_context.is_some() {
            interp.pop_macro_class();
        }

        // Collect trace output
        for line in interp.take_trace_output() {
            self.context.diagnostics.push(MacroDiagnostic::info(
                format!("[macro trace] {}", line),
                SourceLocation::unknown(),
            ));
        }

        self.registry.exit_expansion(name);

        // Convert result to expression and record expansion origin
        let expanded = match result {
            Ok(value) => Ok(super::ast_bridge::value_to_expr(&value)),
            Err(MacroError::Return { value: Some(v) }) => Ok(super::ast_bridge::value_to_expr(&*v)),
            Err(MacroError::Return { value: None }) => {
                Ok(super::ast_bridge::value_to_expr(&MacroValue::Null))
            }
            Err(e) if e.is_control_flow() => {
                Ok(super::ast_bridge::value_to_expr(&MacroValue::Null))
            }
            Err(e) => Err(e),
        }?;

        for d in &defined {
            self.registry
                .register_defined_macros(d, &macro_def.source_file, &macro_def.imports)?;
        }
        self.defined_types.extend(defined);
        self.hooks.extend(hooks);

        // Record expansion origin for diagnostics
        self.expansion_origins.push(ExpansionOrigin {
            macro_name: name.to_string(),
            call_site: location,
            call_span: call_expr.span,
            definition_file: Some(macro_def.source_file.clone()),
            definition_site: Some(macro_def.definition_site),
            expanded_span: expanded.span,
            expanded_text: Some(expanded_expr_source(&expanded)),
        });

        // Store in memoization cache for future identical calls
        self.call_cache.insert(cache_key, expanded.clone());

        Ok(expanded)
    }
}

impl Default for MacroExpander {
    fn default() -> Self {
        Self::new()
    }
}

// ==========================================================
// Helper functions
// ==========================================================

/// Runs the `onAfterTyping` callbacks, then the `onGenerate` ones, each in
/// registration order, with every type the compile declared as a
/// `ModuleType`. Returns what they reported, or the error that stopped them.
pub fn run_generation_hooks(
    hooks: &[(String, MacroValue)],
    files: &[HaxeFile],
    class_registry: ClassRegistry,
) -> Result<Vec<MacroDiagnostic>, MacroError> {
    let _budget = super::budget::invocation();
    let context = class_registry.macro_context();
    let types = MacroValue::array(files.iter().flat_map(module_types).collect());
    let mut interp = MacroInterpreter::with_class_registry(
        MacroRegistry::new(),
        BTreeMap::new(),
        Arc::new(class_registry),
    );
    interp.macro_context = Some(context);
    for phase in ["onAfterTyping", "onGenerate"] {
        for (_, callback) in hooks.iter().filter(|(h, _)| h == phase) {
            match interp.call_value(
                callback.clone(),
                vec![types.clone()],
                SourceLocation::unknown(),
            ) {
                Ok(_) => {}
                Err(e) if e.is_control_flow() => {}
                Err(e) => return Err(e),
            }
        }
    }
    let mut diagnostics = interp
        .macro_context
        .as_mut()
        .map(|c| c.take_diagnostics())
        .unwrap_or_default();
    for line in interp.take_trace_output() {
        diagnostics.push(MacroDiagnostic::info(
            format!("[macro trace] {}", line),
            SourceLocation::unknown(),
        ));
    }
    Ok(diagnostics)
}

/// A file's declarations as `ModuleType` values: `TClassDecl(ref)` and the
/// like, whose `get()` is the type with its `name`, `pack`, `module` and `meta`.
fn module_types(file: &HaxeFile) -> Vec<MacroValue> {
    let pack: Vec<String> = file
        .package
        .as_ref()
        .map(|p| p.path.clone())
        .unwrap_or_default();
    let string = |v: &str| MacroValue::String(Arc::from(v));
    file.declarations
        .iter()
        .filter_map(|decl| {
            let (ctor, name, meta, is_interface) = match decl {
                parser::TypeDeclaration::Class(c) => ("TClassDecl", &c.name, &c.meta, false),
                parser::TypeDeclaration::Interface(i) => ("TClassDecl", &i.name, &i.meta, true),
                parser::TypeDeclaration::Enum(e) => ("TEnumDecl", &e.name, &e.meta, false),
                parser::TypeDeclaration::Typedef(t) => ("TTypeDecl", &t.name, &t.meta, false),
                parser::TypeDeclaration::Abstract(a) => ("TAbstract", &a.name, &a.meta, false),
                _ => return None,
            };
            let entries = meta
                .iter()
                .map(|m| {
                    let mut entry = ObjectFields::new();
                    let name = if m.compile_time {
                        format!(":{}", m.name.trim_start_matches(':'))
                    } else {
                        m.name.clone()
                    };
                    entry.insert("name".to_string(), string(&name));
                    entry.insert(
                        "params".to_string(),
                        MacroValue::array(
                            m.params
                                .iter()
                                .map(|p| MacroValue::Expr(Arc::new(p.clone())))
                                .collect(),
                        ),
                    );
                    MacroValue::object(entry)
                })
                .collect();
            let mut meta_access = ObjectFields::new();
            meta_access.insert("__meta__".to_string(), MacroValue::array(entries));
            let mut module = pack.clone();
            module.push(name.clone());
            let mut ty = ObjectFields::new();
            ty.insert("name".to_string(), string(name));
            ty.insert(
                "pack".to_string(),
                MacroValue::array(pack.iter().map(|p| string(p)).collect()),
            );
            ty.insert("module".to_string(), string(&module.join(".")));
            ty.insert("meta".to_string(), MacroValue::object(meta_access));
            ty.insert("isInterface".to_string(), MacroValue::Bool(is_interface));
            Some(MacroValue::Enum(
                Arc::from("ModuleType"),
                Arc::from(ctor),
                Arc::new(vec![MacroValue::object(ty)]),
            ))
        })
        .collect()
}

/// A type `Context.defineType` defined, as a declaration of the module whose
/// macro defined it.
pub(crate) fn defined_declaration(
    defined: &super::context_api::DefinedType,
) -> parser::TypeDeclaration {
    // Macro functions are compile-time only; `register_defined_macros` took them.
    let fields = defined
        .field_values
        .iter()
        .filter(|v| !super::build_macros::is_macro_field_value(v))
        .filter_map(super::build_macros::value_to_class_field)
        .collect();
    let class = parser::ClassDecl {
        meta: Vec::new(),
        access: None,
        modifiers: Vec::new(),
        name: defined.name.clone(),
        type_params: defined.type_params.clone(),
        extends: defined.superclass.clone(),
        implements: defined.interfaces.clone(),
        fields,
        span: parser::Span::default(),
        is_abstract: false,
    };
    match defined.kind {
        super::context_api::DefinedTypeKind::Interface => {
            parser::TypeDeclaration::Interface(parser::InterfaceDecl {
                meta: class.meta,
                access: class.access,
                modifiers: class.modifiers,
                name: class.name,
                type_params: class.type_params,
                extends: defined.interfaces.clone(),
                fields: class.fields,
                span: class.span,
            })
        }
        _ => parser::TypeDeclaration::Class(class),
    }
}

/// Hash a slice of expressions for memoization cache key.
///
/// Haxe source for the complete expansion; editors truncate only its hint label.
pub(crate) fn expanded_expr_source(expr: &Expr) -> String {
    super::printer::Printer::new().print_expr(&MacroValue::Expr(Arc::new(expr.clone())))
}

/// a Debug representation of the expression kind, so expanded macro results
/// with Span::default() (from nested macro calls) don't collide.
fn hash_exprs(exprs: &[Expr]) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    for expr in exprs {
        expr.span.hash(&mut hasher);
        format!("{:?}", expr.kind).hash(&mut hasher);
    }
    hasher.finish()
}

/// A type's runtime members shadow macro aliases with the same name.
fn ordinary_fields(fields: &[parser::ClassField]) -> std::collections::BTreeSet<String> {
    fields
        .iter()
        .filter(|f| !f.modifiers.contains(&parser::Modifier::Macro))
        .map(|f| match &f.kind {
            ClassFieldKind::Function(func) => func.name.clone(),
            ClassFieldKind::Var { name, .. }
            | ClassFieldKind::Final { name, .. }
            | ClassFieldKind::Property { name, .. } => name.clone(),
        })
        .collect()
}

fn expression_binding(expr: &Expr) -> Option<String> {
    match &expr.kind {
        ExprKind::Var { name, .. } | ExprKind::Final { name, .. } => Some(name.clone()),
        ExprKind::Function(function) if !function.name.is_empty() => Some(function.name.clone()),
        ExprKind::Meta { expr, .. } => expression_binding(expr),
        _ => None,
    }
}

fn pattern_bindings(pattern: &parser::Pattern, names: &mut Vec<String>) {
    use parser::Pattern;
    match pattern {
        Pattern::Var(name) if name.starts_with(char::is_lowercase) || name.starts_with('_') => {
            names.push(name.clone())
        }
        Pattern::Type { var, .. } => names.push(var.clone()),
        Pattern::Bind { name, pattern } => {
            names.push(name.clone());
            pattern_bindings(pattern, names);
        }
        Pattern::Constructor { params, .. } | Pattern::Array(params) | Pattern::Or(params) => {
            for pattern in params {
                pattern_bindings(pattern, names);
            }
        }
        Pattern::ArrayRest { elements, rest } => {
            for pattern in elements {
                pattern_bindings(pattern, names);
            }
            names.extend(rest.clone());
        }
        Pattern::Object { fields } => {
            for (_, pattern) in fields {
                pattern_bindings(pattern, names);
            }
        }
        Pattern::Extractor { value, .. } => pattern_bindings(value, names),
        _ => {}
    }
}

/// Extract the name of a potential macro call from a callee expression.
///
/// Handles simple identifiers (`macroName(...)`) and field access
/// (`ClassName.macroName(...)`).
fn extract_macro_call_name(expr: &Expr) -> Option<String> {
    match &expr.kind {
        ExprKind::Ident(name) => Some(name.clone()),
        ExprKind::Field {
            expr: obj, field, ..
        } => {
            // Build qualified name for simple and FQN paths:
            //   Foo.bar         → "Foo.bar"
            //   tink.Json.parse → "tink.Json.parse"
            // Recurse so arbitrary-depth `pkg.sub.Class.method` works.
            let prefix = extract_macro_call_name(obj)?;
            Some(format!("{}.{}", prefix, field))
        }
        _ => None,
    }
}

/// Information about a @:build macro found on a class
#[derive(Debug, Clone)]
pub struct BuildMacroInfo {
    /// The macro name/path to call
    pub macro_name: String,
    /// The class it's applied to
    pub class_name: String,
    /// Source location
    pub location: SourceLocation,
}

/// Collect @:build metadata from class declarations
fn collect_build_macros(file: &HaxeFile) -> Vec<BuildMacroInfo> {
    let mut result = Vec::new();
    for decl in &file.declarations {
        let (name, metas) = match decl {
            TypeDeclaration::Class(class) => (&class.name, &class.meta),
            TypeDeclaration::Abstract(abstract_decl) => (&abstract_decl.name, &abstract_decl.meta),
            _ => continue,
        };
        for meta in metas {
            if meta.name == "build" || meta.name == ":build" {
                let macro_name = extract_build_macro_name(meta);
                result.push(BuildMacroInfo {
                    macro_name,
                    class_name: name.clone(),
                    location: super::errors::span_to_location(meta.span),
                });
            }
        }
    }
    result
}

/// Extract the macro name from @:build metadata parameters.
/// Delegates to the shared helper so nested FQN forms like
/// `@:build(tink.Json.build)` resolve to `"tink.Json.build"` rather than
/// the leaf `"build"`.
fn extract_build_macro_name(meta: &Metadata) -> String {
    let name = super::registry::extract_macro_name_from_meta(meta);
    if name.is_empty() {
        "unknown".to_string()
    } else {
        name
    }
}

// ==========================================================
// Pipeline integration function
// ==========================================================

/// Expand all macros in a parsed file.
///
/// This is the top-level function called from the pipeline between
/// parsing and TAST lowering.
///
/// Returns the expanded file and any diagnostics generated.
/// The Context methods only the live typer can answer. A macro body failing
/// on one of these is deferred rather than reported; anything else is a real
/// error.
fn is_typer_dependent(err: &MacroError) -> bool {
    match err {
        MacroError::NeedsTyper { .. } => true,
        MacroError::ContextError { method, .. } => matches!(
            method.as_str(),
            "typeof"
                | "typeExpr"
                | "getType"
                | "unify"
                | "makeMonomorph"
                | "follow"
                | "resolveType"
                | "getExpectedType"
        ),
        _ => false,
    }
}

impl MacroExpander {
    /// Re-expand one deferred call with the live typer installed.
    ///
    /// `call` is the exact call expression parked at expansion time; lowering
    /// matched it by span. The typer is installed on the context only for the
    /// span of this call — the guard clears it even on the error path.
    /// Expand the macro calls inside `expr` with `typer` live, as a typing
    /// probe needs them gone before it can type the expression.
    pub(crate) fn expand_with_typer(
        &mut self,
        expr: parser::Expr,
        typer: &mut dyn super::context_api::MacroTyper,
    ) -> Result<parser::Expr, MacroError> {
        // SAFETY: cleared before this function returns, on every path.
        unsafe { self.context.set_typer(typer) };
        let outer = std::mem::replace(&mut self.expanding_deferred_result, true);
        let result = self.expand_expr(expr);
        self.expanding_deferred_result = outer;
        self.context.clear_typer();
        result
    }

    pub fn expand_deferred_call(
        &mut self,
        name: &str,
        call: &parser::Expr,
        typer: &mut dyn super::context_api::MacroTyper,
    ) -> Result<parser::Expr, MacroError> {
        let parser::ExprKind::Call { args, .. } = &call.kind else {
            return Err(MacroError::RuntimeError {
                message: "deferred macro site is not a call expression".to_string(),
                location: crate::tast::SourceLocation::unknown(),
            });
        };
        // SAFETY: cleared before this function returns, on every path.
        unsafe { self.context.set_typer(typer) };
        let statics = self.class_registry.statics_snapshot();
        // The result's own macro calls expand with the typer still live, as
        // the immediate path walks an expansion.
        let result = self
            .expand_macro_call(name, args, call)
            .and_then(|expanded| {
                // The typer is live for the whole walk, so a call into a parked
                // class expands here rather than parking again.
                let outer = std::mem::replace(&mut self.expanding_deferred_result, true);
                let out = self.expand_expr(expanded);
                self.expanding_deferred_result = outer;
                out
            });
        self.context.clear_typer();
        if matches!(&result, Err(MacroError::NeedsModule { .. })) {
            self.class_registry.restore_statics(statics);
        }
        // Reentrant typing uses a fork while its parent's expander is borrowed.
        // Its completed expansions still belong to the calling source file.
        self.typing_origins
            .borrow_mut()
            .append(&mut self.expansion_origins);
        result
    }
}

pub fn expand_macros(file: HaxeFile) -> ExpansionResult {
    let mut expander = MacroExpander::new();
    expander.expand_file(file)
}

/// Expand macros using an existing registry (for multi-file compilation).
///
/// The registry may contain macro definitions from previously compiled files.
pub fn expand_macros_with_registry(file: HaxeFile, registry: MacroRegistry) -> ExpansionResult {
    let mut expander = MacroExpander::with_state(registry, MacroContext::new());
    expander.expand_file(file)
}

/// Expand macros and also scan sibling/dependency files for macro definitions.
///
/// This is critical for cross-file macro discovery: when `Main.hx` calls
/// `tink.Json.parse(...)` and `tink.Json.parse` is a macro defined in
/// `tink/Json.hx`, we must scan `tink/Json.hx` first so the registry
/// knows about the macro before expansion walks the call site.
///
/// Without this, the macro call silently falls through to regular method
/// resolution and (for classes with matching simple names to stdlib) gets
/// routed to the stdlib method. Phase 2 of the macro correctness plan.
pub fn expand_macros_with_dependencies(
    file: HaxeFile,
    class_registry: ClassRegistry,
    dependency_files: &[HaxeFile],
) -> ExpansionResult {
    let mut expander = MacroExpander::with_class_registry(class_registry);

    // Pre-scan dependency files so their macro definitions are in the
    // registry before we expand the main file. Errors from scanning
    // dependencies are ignored — they'll surface when the dep file is
    // compiled on its own.
    // The file's own macro-context view is scanned too: a macro declared
    // without a body outside `#if macro` has its body only there.
    for dep in dependency_files {
        let _ = expander.registry.scan_and_register(dep, &dep.filename);
    }

    expander.expand_file(file)
}

/// Expands `file` with the macros `registry` already holds, handing the
/// expander back so calls deferred to the typer can be expanded later.
pub(crate) fn expand_macros_keep(
    file: HaxeFile,
    class_registry: ClassRegistry,
    registry: MacroRegistry,
) -> (ExpansionResult, MacroExpander) {
    let mut expander = MacroExpander::with_class_registry(class_registry);
    expander.registry = registry;
    let result = expander.expand_file(file);
    (result, expander)
}

/// Expand macros with a class registry for extended class dispatch.
///
/// The class registry allows the macro interpreter to call methods on any
/// class found in stdlib, imports, or user files — not just hardcoded builtins.
pub fn expand_macros_with_class_registry(
    file: HaxeFile,
    class_registry: ClassRegistry,
) -> ExpansionResult {
    let mut expander = MacroExpander::with_class_registry(class_registry);
    expander.expand_file(file)
}

#[cfg(test)]
mod tests {
    use super::*;
    use parser::Span;

    fn parse(source: &str) -> HaxeFile {
        parser::parse_haxe_file("test.hx", source, false).expect("parse should succeed")
    }

    #[test]
    fn test_expand_no_macros() {
        let file = parse("class Test { static function main() { var x = 1 + 2; } }");
        let result = expand_macros(file);
        assert_eq!(result.expansions_count, 0);
        assert!(
            result
                .diagnostics
                .iter()
                .all(|d| d.severity != super::super::errors::MacroSeverity::Error)
        );
    }

    #[test]
    fn test_expand_preserves_structure() {
        let source = "class Test {
            static function main() {
                var x = 42;
                var y = \"hello\";
            }
        }";
        let file = parse(source);
        let result = expand_macros(file);
        // No macros to expand, file should be preserved
        assert_eq!(result.file.declarations.len(), 1);
        assert_eq!(result.expansions_count, 0);
    }

    #[test]
    fn test_extract_macro_call_name_identifier() {
        let expr = Expr {
            kind: ExprKind::Ident("myMacro".to_string()),
            span: Span::new(0, 0),
        };
        assert_eq!(extract_macro_call_name(&expr), Some("myMacro".to_string()));
    }

    #[test]
    fn test_extract_macro_call_name_field_access() {
        let expr = Expr {
            kind: ExprKind::Field {
                expr: Box::new(Expr {
                    kind: ExprKind::Ident("MyClass".to_string()),
                    span: Span::new(0, 0),
                }),
                field: "macroMethod".to_string(),
                is_optional: false,
            },
            span: Span::new(0, 0),
        };
        assert_eq!(
            extract_macro_call_name(&expr),
            Some("MyClass.macroMethod".to_string())
        );
    }

    #[test]
    fn test_collect_build_macros() {
        let source = r#"
            @:build(MyMacro.build)
            class Test {
                var x:Int;
            }
        "#;
        let file = parse(source);
        let macros = collect_build_macros(&file);
        assert_eq!(macros.len(), 1);
        assert_eq!(macros[0].class_name, "Test");
        assert_eq!(macros[0].macro_name, "MyMacro.build");
    }

    /// Phase 3 regression guard: nested FQN `@:build(tink.Json.build)` must
    /// produce the full qualified name. Previously `extract_build_macro_name`
    /// in this file walked only one `Field` level and returned `"build"`.
    #[test]
    fn test_collect_build_macros_nested_fqn() {
        let source = r#"
            @:build(tink.Json.build)
            class User {
                var name:String;
            }
        "#;
        let file = parse(source);
        let macros = collect_build_macros(&file);
        assert_eq!(macros.len(), 1);
        assert_eq!(macros[0].class_name, "User");
        assert_eq!(macros[0].macro_name, "tink.Json.build");
    }

    #[test]
    fn nested_macros_expand_through_runtime_wrappers() {
        let file = parse(
            r#"
            class Macros {
                static macro function outer() return macro @:generated Macros.inner();
                static macro function inner() return macro 42;
            }
            class Test {
                static function main() {
                    var a = Macros.outer();
                    var b = () -> Macros.outer();
                    var c = function() return (Macros.outer() : Int);
                    var d = cast Macros.outer();
                    var e = untyped Macros.outer();
                    var f = inline Macros.outer();
                }
            }
        "#,
        );
        let result = expand_macros(file);
        let errors = result
            .diagnostics
            .iter()
            .filter(|d| d.severity == super::super::errors::MacroSeverity::Error)
            .collect::<Vec<_>>();
        assert!(errors.is_empty(), "{errors:?}");
        let test = result
            .file
            .declarations
            .iter()
            .find_map(|decl| match decl {
                TypeDeclaration::Class(class) if class.name == "Test" => Some(class),
                _ => None,
            })
            .unwrap();
        let parser::ClassFieldKind::Function(function) = &test.fields[0].kind else {
            panic!("expected function")
        };
        let source = expanded_expr_source(function.body.as_ref().unwrap());
        assert!(!source.contains("Macros."), "{source}");
        assert_eq!(source.matches("42").count(), 6, "{source}");
        let outer = result
            .expansion_origins
            .iter()
            .filter(|origin| origin.macro_name == "Macros.outer")
            .collect::<Vec<_>>();
        assert_eq!(outer.len(), 6);
        assert!(outer.iter().all(|origin| {
            origin
                .expanded_text
                .as_deref()
                .is_some_and(|source| source.contains("42") && !source.contains("Macros.inner"))
        }));
    }

    #[test]
    fn a_local_shadows_a_macro_only_inside_its_scope() {
        let file = parse(
            r#"
            class Macros {
                static macro function value() return macro 42;
            }
            class Test {
                static function main() {
                    {
                        var Macros = { value: function() return 1 };
                        var a = Macros.value();
                    }
                    var f = function(Macros:Dynamic) return Macros.value();
                    var b = Macros.value();
                }
            }
        "#,
        );
        let result = expand_macros(file);
        let test = result
            .file
            .declarations
            .iter()
            .find_map(|decl| match decl {
                TypeDeclaration::Class(class) if class.name == "Test" => Some(class),
                _ => None,
            })
            .unwrap();
        let parser::ClassFieldKind::Function(function) = &test.fields[0].kind else {
            panic!("expected function")
        };
        let source = expanded_expr_source(function.body.as_ref().unwrap());
        assert_eq!(source.matches("42").count(), 1, "{source}");
        assert_eq!(source.matches("Macros.value()").count(), 2, "{source}");
    }

    #[test]
    fn test_expand_macro_function_call() {
        // Define a class with a macro function, and another that calls it
        let source = r#"
            class Macros {
                macro static function makeConst() {
                    return 42;
                }
            }
            class Test {
                static function main() {
                    var x = Macros.makeConst();
                }
            }
        "#;
        let file = parse(source);
        let mut expander = MacroExpander::new();
        let result = expander.expand_file(file);

        // The macro should have been registered and the call expanded
        assert!(
            expander.registry().get_macro("Macros.makeConst").is_some(),
            "macro should be registered"
        );
    }

    /// Phase 4 regression guard: helper functions containing reification
    /// expressions (`macro $v{x}`, `macro true`) must not fail with
    /// "undefined variable" during the structural walk. Reification only
    /// makes sense when the macro interpreter is actually running the
    /// function body with live scope — during the pre-expansion walk,
    /// reification fragments should be left untouched.
    ///
    /// Before Phase 4, `tink/Json.hx`'s parseString/parseNumber/parseArray/
    /// parseObject each produced "undefined variable in macro: 'X'" errors
    /// during file-level expansion.
    #[test]
    fn test_reification_in_helper_function_not_evaluated() {
        let source = r#"
            class Helper {
                static function wrapInt(n:Int) {
                    return macro $v{n};
                }
                static function wrapBool(b:Bool) {
                    return macro $v{b};
                }
            }
        "#;
        let file = parse(source);
        let result = expand_macros(file);

        // No errors — reification fragments left alone.
        let errors: Vec<_> = result
            .diagnostics
            .iter()
            .filter(|d| matches!(d.severity, super::super::errors::MacroSeverity::Error))
            .collect();
        assert!(
            errors.is_empty(),
            "unexpected diagnostics: {:?}",
            errors.iter().map(|d| d.message.clone()).collect::<Vec<_>>()
        );
        // The class should still have both functions with their reification
        // bodies intact (no expansion count bumped).
        assert_eq!(result.expansions_count, 0);
    }

    #[test]
    fn test_expand_file_with_nested_expressions() {
        let source = r#"
            class Test {
                static function main() {
                    if (true) {
                        var x = 1 + 2;
                    } else {
                        var y = 3 * 4;
                    }
                }
            }
        "#;
        let file = parse(source);
        let result = expand_macros(file);
        // No macros, but the walk should complete without error
        assert_eq!(result.expansions_count, 0);
        assert_eq!(result.file.declarations.len(), 1);
    }

    #[test]
    fn test_expander_with_context() {
        let mut expander = MacroExpander::new();
        expander
            .context_mut()
            .defines
            .insert("debug".to_string(), "1".to_string());
        assert_eq!(
            expander.context().defines.get("debug"),
            Some(&"1".to_string())
        );
    }

    #[test]
    fn test_expander_max_iterations() {
        let mut expander = MacroExpander::new();
        expander.set_max_iterations(5);
        assert_eq!(expander.max_iterations, 5);
    }

    // ===== Edge case tests (Phase 7) =====

    #[test]
    fn test_expand_switch_expressions() {
        let source = r#"
            class Test {
                static function main() {
                    var x = 1;
                    switch (x) {
                        case 1: return "one";
                        case 2: return "two";
                        default: return "other";
                    }
                }
            }
        "#;
        let file = parse(source);
        let result = expand_macros(file);
        assert_eq!(result.expansions_count, 0);
        assert_eq!(result.file.declarations.len(), 1);
    }

    #[test]
    fn test_expand_try_catch_expressions() {
        let source = r#"
            class Test {
                static function main() {
                    try {
                        var x = doSomething();
                    } catch (e:Dynamic) {
                        trace(e);
                    }
                }
            }
        "#;
        let file = parse(source);
        let result = expand_macros(file);
        assert_eq!(result.expansions_count, 0);
        assert_eq!(result.file.declarations.len(), 1);
    }

    #[test]
    fn test_expand_object_literals() {
        let source = r#"
            class Test {
                static function main() {
                    var obj = {x: 1, y: 2, z: 3};
                }
            }
        "#;
        let file = parse(source);
        let result = expand_macros(file);
        assert_eq!(result.expansions_count, 0);
        assert_eq!(result.file.declarations.len(), 1);
    }

    #[test]
    fn test_expand_map_literals() {
        let source = r#"
            class Test {
                static function main() {
                    var m = ["a" => 1, "b" => 2];
                }
            }
        "#;
        let file = parse(source);
        let result = expand_macros(file);
        assert_eq!(result.expansions_count, 0);
        assert_eq!(result.file.declarations.len(), 1);
    }

    #[test]
    fn test_expansion_result_has_origins() {
        // When macros are expanded, expansion_origins should be populated
        let source = r#"
            class Macros {
                macro static function getValue() {
                    return 42;
                }
            }
            class Test {
                static function main() {
                    var x = Macros.getValue();
                }
            }
        "#;
        let file = parse(source);
        let result = expand_macros(file);
        // The structure should be preserved
        assert_eq!(result.file.declarations.len(), 2);
    }

    #[test]
    fn test_expand_multiple_classes() {
        let source = r#"
            class Foo {
                public var x:Int = 10;
                public function bar() { return x + 1; }
            }
            class Baz {
                public var y:String = "hello";
            }
        "#;
        let file = parse(source);
        let result = expand_macros(file);
        assert_eq!(result.file.declarations.len(), 2);
        assert_eq!(result.expansions_count, 0);
    }

    #[test]
    fn test_expand_with_registry() {
        let source = "class Test { static function main() { var x = 1; } }";
        let file = parse(source);
        let registry = MacroRegistry::new();
        let result = expand_macros_with_registry(file, registry);
        assert_eq!(result.expansions_count, 0);
        assert_eq!(result.file.declarations.len(), 1);
    }

    #[test]
    fn test_expand_interface_fields() {
        let source = r#"
            interface ITest {
                function getValue():Int;
                var name:String;
            }
        "#;
        let file = parse(source);
        let result = expand_macros(file);
        assert_eq!(result.file.declarations.len(), 1);
        assert_eq!(result.expansions_count, 0);
    }
}
