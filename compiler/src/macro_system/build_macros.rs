//! Build Macros Support
//!
//! Implements `@:build` and `@:autoBuild` metadata-driven macro expansion.
//!
//! - `@:build(MacroClass.buildMethod)` — Calls a build macro on a class,
//!   passing its fields via `Context.getBuildFields()`. The macro returns
//!   modified fields which replace the class's original fields.
//!
//! - `@:autoBuild` — Applied to interfaces; when a class implements the
//!   interface, the build macro is automatically applied.
//!
//! # Processing Order
//!
//! Build macros are processed before regular macro expansion so that
//! any macro calls in the generated fields are expanded in the normal
//! expression expansion pass.

use super::context_api::{BuildClassContext, BuildField, BuildFieldKind, FieldAccess, FieldMeta};
use super::errors::{MacroDiagnostic, MacroError};
use super::interpreter::MacroInterpreter;
use super::registry::MacroRegistry;
use super::value::{MacroValue, ObjectFields};
use crate::tast::SourceLocation;
use parser::{
    ClassDecl, ClassField, ClassFieldKind, Expr, ExprKind, HaxeFile, InterfaceDecl, Metadata,
    Modifier, TypeDeclaration,
};
use std::sync::Arc;

/// Result of processing build macros in a file
pub struct BuildMacroResult {
    /// The modified AST file
    pub file: HaxeFile,
    /// Diagnostics emitted during build macro processing
    pub diagnostics: Vec<MacroDiagnostic>,
    /// Number of build macros applied
    pub applied_count: usize,
    pub origins: Vec<super::expander::ExpansionOrigin>,
}

/// Process all @:build and @:autoBuild macros in a parsed file.
///
/// This should be called before regular macro expansion so that
/// generated fields are available for expression-level expansion.
pub fn process_build_macros(file: HaxeFile, registry: &MacroRegistry) -> BuildMacroResult {
    process_build_macros_with_class_registry(file, registry, None)
}

/// Like [`process_build_macros`] but threads a `ClassRegistry` to the
/// interpreter so build-macro bodies can resolve sibling helpers and
/// imported classes by short name (e.g. `Context` → `haxe.macro.Context`).
pub fn process_build_macros_with_class_registry(
    mut file: HaxeFile,
    registry: &MacroRegistry,
    class_registry: Option<Arc<super::class_registry::ClassRegistry>>,
) -> BuildMacroResult {
    let mut diagnostics = Vec::new();
    let mut applied_count = 0;
    let mut origins = Vec::new();

    let file_pack: Vec<String> = file
        .package
        .as_ref()
        .map(|p| p.path.clone())
        .unwrap_or_default();
    // Collect @:autoBuild interfaces first
    let mut auto_build_interfaces = collect_auto_build_interfaces(&file);
    // Ancestors declared in other modules carry their `@:autoBuild` too.
    let mut inherited_targets: std::collections::BTreeMap<String, Vec<usize>> =
        std::collections::BTreeMap::new();
    if let Some(class_registry) = &class_registry {
        for (class_name, builds) in inherited_auto_builds(&file, class_registry) {
            for (owner, build_meta) in builds {
                let index = match auto_build_interfaces
                    .iter()
                    .position(|a| a.interface_name == owner)
                {
                    Some(index) => index,
                    None => {
                        auto_build_interfaces.push(AutoBuildInfo {
                            interface_name: owner,
                            build_meta,
                        });
                        auto_build_interfaces.len() - 1
                    }
                };
                inherited_targets
                    .entry(class_name.clone())
                    .or_default()
                    .push(index);
            }
        }
    }
    // Which @:autoBuild types each class sits below, decided before the
    // declarations are taken apart.
    let auto_build_targets: std::collections::BTreeMap<String, Vec<usize>> = file
        .declarations
        .iter()
        .filter_map(|d| match d {
            TypeDeclaration::Class(c) => Some(c),
            _ => None,
        })
        .map(|c| {
            let hits = auto_build_interfaces
                .iter()
                .enumerate()
                .filter(|(_, a)| class_implements_in(&file.declarations, c, &a.interface_name))
                .map(|(i, _)| i)
                .collect();
            (c.name.clone(), hits)
        })
        .map(|(name, mut hits): (String, Vec<usize>)| {
            for index in inherited_targets.get(&name).into_iter().flatten() {
                if !hits.contains(index) {
                    hits.push(*index);
                }
            }
            (name, hits)
        })
        .collect();

    // Process each declaration
    let mut new_decls = Vec::with_capacity(file.declarations.len());
    for decl in file.declarations.drain(..) {
        match decl {
            TypeDeclaration::Class(mut class) => {
                // Check for direct @:build metadata
                let build_metas: Vec<_> = class
                    .meta
                    .iter()
                    .filter(|m| m.name == "build" || m.name == ":build")
                    .cloned()
                    .collect();

                let mut deferred = false;
                for meta in &build_metas {
                    if deferred {
                        defer_build_macro(&mut class, meta);
                        continue;
                    }
                    let original = class.clone();
                    match apply_build_macro(
                        &mut class,
                        meta,
                        registry,
                        class_registry.clone(),
                        &file_pack,
                        &file.filename,
                        None,
                    ) {
                        Ok(emitted) => {
                            diagnostics.extend(emitted);
                            origins.extend(build_origins(
                                &original,
                                &class,
                                meta,
                                registry,
                                class_registry.as_deref(),
                            ));
                            applied_count += 1;
                            diagnostics.push(MacroDiagnostic::info(
                                format!("@:build macro applied to class '{}'", class.name),
                                super::errors::span_to_location(meta.span),
                            ));
                        }
                        Err(MacroError::NeedsTyper { .. }) => {
                            defer_build_macro(&mut class, meta);
                            deferred = true;
                        }
                        Err(e) => {
                            diagnostics.push(
                                MacroDiagnostic::error(
                                    format!("@:build macro failed on '{}': {}", class.name, e),
                                    e.location(),
                                )
                                .with_call_site(super::errors::span_to_location(meta.span)),
                            );
                        }
                    }
                }

                // Check for @:autoBuild from implemented interfaces
                let targets = auto_build_targets
                    .get(&class.name)
                    .cloned()
                    .unwrap_or_default();
                for (index, auto_build) in auto_build_interfaces.iter().enumerate() {
                    if targets.contains(&index) {
                        if deferred {
                            defer_build_macro(&mut class, &auto_build.build_meta);
                            continue;
                        }
                        let original = class.clone();
                        match apply_build_macro(
                            &mut class,
                            &auto_build.build_meta,
                            registry,
                            class_registry.clone(),
                            &file_pack,
                            &file.filename,
                            None,
                        ) {
                            Ok(emitted) => {
                                diagnostics.extend(emitted);
                                let mut inherited_meta = auto_build.build_meta.clone();
                                inherited_meta.span = class.span;
                                origins.extend(build_origins(
                                    &original,
                                    &class,
                                    &inherited_meta,
                                    registry,
                                    class_registry.as_deref(),
                                ));
                                applied_count += 1;
                                diagnostics.push(MacroDiagnostic::info(
                                    format!(
                                        "@:autoBuild from '{}' applied to class '{}'",
                                        auto_build.interface_name, class.name
                                    ),
                                    super::errors::span_to_location(auto_build.build_meta.span),
                                ));
                            }
                            Err(MacroError::NeedsTyper { .. }) => {
                                defer_build_macro(&mut class, &auto_build.build_meta);
                                deferred = true;
                            }
                            Err(e) => {
                                diagnostics.push(MacroDiagnostic::error(
                                    format!(
                                        "@:autoBuild from '{}' failed on '{}': {}",
                                        auto_build.interface_name, class.name, e
                                    ),
                                    e.location(),
                                ));
                            }
                        }
                    }
                }

                new_decls.push(TypeDeclaration::Class(class));
            }
            // An abstract's `@:build` sees and returns its fields through the
            // same class-shaped view.
            TypeDeclaration::Abstract(mut abstract_decl)
                if abstract_decl
                    .meta
                    .iter()
                    .any(|m| m.name == "build" || m.name == ":build") =>
            {
                let build_metas: Vec<_> = abstract_decl
                    .meta
                    .iter()
                    .filter(|m| m.name == "build" || m.name == ":build")
                    .cloned()
                    .collect();
                let mut view = ClassDecl {
                    meta: abstract_decl.meta.clone(),
                    access: abstract_decl.access.clone(),
                    modifiers: abstract_decl.modifiers.clone(),
                    name: abstract_decl.name.clone(),
                    type_params: abstract_decl.type_params.clone(),
                    extends: None,
                    implements: Vec::new(),
                    fields: std::mem::take(&mut abstract_decl.fields),
                    span: abstract_decl.span,
                    is_abstract: false,
                };
                let mut deferred = false;
                for meta in &build_metas {
                    if deferred {
                        defer_build_macro(&mut view, meta);
                        continue;
                    }
                    match apply_build_macro(
                        &mut view,
                        meta,
                        registry,
                        class_registry.clone(),
                        &file_pack,
                        &file.filename,
                        None,
                    ) {
                        Ok(emitted) => {
                            diagnostics.extend(emitted);
                            applied_count += 1;
                        }
                        Err(MacroError::NeedsTyper { .. }) => {
                            defer_build_macro(&mut view, meta);
                            deferred = true;
                        }
                        Err(e) => {
                            diagnostics.push(
                                MacroDiagnostic::error(
                                    format!("@:build macro failed on '{}': {}", view.name, e),
                                    e.location(),
                                )
                                .with_call_site(super::errors::span_to_location(meta.span)),
                            );
                        }
                    }
                }
                abstract_decl.fields = view.fields;
                abstract_decl.meta = view.meta;
                new_decls.push(TypeDeclaration::Abstract(abstract_decl));
            }
            other => new_decls.push(other),
        }
    }
    file.declarations = new_decls;

    BuildMacroResult {
        file,
        diagnostics,
        applied_count,
        origins,
    }
}

fn build_origins(
    original: &ClassDecl,
    class: &ClassDecl,
    meta: &Metadata,
    registry: &MacroRegistry,
    classes: Option<&super::class_registry::ClassRegistry>,
) -> Vec<super::expander::ExpansionOrigin> {
    let name = extract_build_macro_name(meta);
    let def = registry
        .get_macro(&name)
        .or_else(|| registry.find_macro_by_name(&name));
    let ordinary = name.rsplit_once('.').and_then(|(owner, method)| {
        let class = classes?.find_class(owner)?;
        Some((
            &class.source_file,
            class.static_methods.get(method)?.location,
        ))
    });
    let anchor = if meta.span == class.span {
        // Implicit build macros belong to the declaration, not its entire body.
        parser::Span::new(class.span.start, class.span.start + "class".len())
    } else {
        meta.span
    };
    let template = super::expander::ExpansionOrigin {
        macro_name: name,
        call_site: super::errors::span_to_location(anchor),
        call_span: anchor,
        definition_site: def
            .map(|d| d.definition_site)
            .or_else(|| ordinary.map(|(_, location)| location)),
        definition_file: def
            .map(|d| d.source_file.clone())
            .or_else(|| ordinary.map(|(file, _)| file.clone())),
        expanded_span: class.span,
        expanded_text: None,
    };
    let mut origins = Vec::new();
    let mut added = Vec::new();
    let mut earlier: rustc_hash::FxHashMap<&str, &ClassField> = rustc_hash::FxHashMap::default();
    for old in &original.fields {
        earlier.entry(field_name(old)).or_insert(old);
    }
    for field in &class.fields {
        let Some(&before) = earlier.get(field_name(field)) else {
            added.push(field_source(field));
            continue;
        };
        if before == field || field_source(before) == field_source(field) {
            continue;
        }
        if before.access == field.access
            && before.modifiers == field.modifiers
            && before.meta == field.meta
            && let (Some(old), Some(new)) = (field_expr(before), field_expr(field))
        {
            expression_origins(&old, &new, &template, &mut origins);
        } else {
            let mut origin = template.clone();
            origin.call_span = before.span;
            origin.expanded_span = field.span;
            origin.expanded_text = Some(field_source(field));
            origins.push(origin);
        }
    }
    let kept: rustc_hash::FxHashSet<&str> = class.fields.iter().map(field_name).collect();
    for field in &original.fields {
        if !kept.contains(field_name(field)) {
            let mut origin = template.clone();
            origin.call_span = field.span;
            origin.expanded_text = Some(format!("// Removed field {}", field_name(field)));
            origins.push(origin);
        }
    }
    if !added.is_empty() {
        let mut origin = template;
        origin.expanded_text = Some(added.join(";\n"));
        origins.push(origin);
    }
    origins
}

fn field_expr(field: &ClassField) -> Option<Expr> {
    let kind = match &field.kind {
        ClassFieldKind::Function(f) => {
            let mut function = f.clone();
            // Build-field conversion gives expression bodies an explicit block.
            if let Some(body) = &mut function.body
                && !matches!(body.kind, ExprKind::Block(_))
            {
                let span = body.span;
                let body = std::sync::Arc::make_mut(body);
                *body = Expr {
                    kind: ExprKind::Block(vec![parser::BlockElement::Expr(body.clone())]),
                    span,
                };
            }
            ExprKind::Function(function)
        }
        ClassFieldKind::Var {
            name,
            type_hint,
            expr,
        } => ExprKind::Var {
            name: name.clone(),
            type_hint: type_hint.clone(),
            expr: expr.clone().map(Box::new),
            attrs: Default::default(),
        },
        ClassFieldKind::Final {
            name,
            type_hint,
            expr,
        } => ExprKind::Final {
            name: name.clone(),
            type_hint: type_hint.clone(),
            expr: expr.clone().map(Box::new),
            attrs: Default::default(),
        },
        ClassFieldKind::Property { .. } => return None,
    };
    Some(Expr {
        kind,
        span: field.span,
    })
}

fn field_source(field: &ClassField) -> String {
    let body = if let Some(expr) = field_expr(field) {
        super::expander::expanded_expr_source(&expr)
    } else {
        match &field.kind {
            ClassFieldKind::Property {
                name,
                type_hint,
                getter,
                setter,
                expr,
            } => {
                let ty = type_hint
                    .as_ref()
                    .map(|t| {
                        super::printer::Printer::new()
                            .print_complex_type(&super::expr_adt::complex_type_of(t))
                    })
                    .unwrap_or_default();
                let value = expr
                    .as_ref()
                    .map(|e| format!(" = {}", super::expander::expanded_expr_source(e)))
                    .unwrap_or_default();
                format!(
                    "var {name}({}, {}):{ty}{value}",
                    property_access_name(getter),
                    property_access_name(setter)
                )
            }
            _ => unreachable!(),
        }
    };
    let mut prefixes = Vec::new();
    if let Some(access) = &field.access {
        prefixes.push(format!("{access:?}").to_lowercase());
    }
    prefixes.extend(
        field
            .modifiers
            .iter()
            .map(|m| format!("{m:?}").to_lowercase()),
    );
    prefixes.push(body);
    prefixes.join(" ")
}

/// Compare ExprDef structure while pairing child expressions in their AST roles.
fn matching_shell(
    before: &MacroValue,
    after: &MacroValue,
    children: &mut Vec<(Arc<Expr>, Arc<Expr>)>,
) -> bool {
    match (before, after) {
        (MacroValue::Expr(a), MacroValue::Expr(b)) => {
            children.push((a.clone(), b.clone()));
            true
        }
        (MacroValue::Array(a), MacroValue::Array(b)) => {
            a.read().len() == b.read().len()
                && a.read()
                    .iter()
                    .zip(b.read().iter())
                    .all(|(a, b)| matching_shell(a, b, children))
        }
        (MacroValue::Enum(a, av, aa), MacroValue::Enum(b, bv, ba)) => {
            a == b
                && av == bv
                && aa.len() == ba.len()
                && aa
                    .iter()
                    .zip(ba.iter())
                    .all(|(a, b)| matching_shell(a, b, children))
        }
        (MacroValue::Object(a), MacroValue::Object(b)) => {
            a.read().len() == b.read().len()
                && a.read().iter().all(|(k, a)| {
                    b.read()
                        .get(k)
                        .is_some_and(|b| matching_shell(a, b, children))
                })
        }
        (MacroValue::Position(_), MacroValue::Position(_)) => true,
        _ => before == after,
    }
}

fn expression_origins(
    before: &Expr,
    after: &Expr,
    template: &super::expander::ExpansionOrigin,
    origins: &mut Vec<super::expander::ExpansionOrigin>,
) {
    if before == after {
        return;
    }
    if let (Some(a), Some(b)) = (
        super::expr_adt::def_of(&before.kind, before.span),
        super::expr_adt::def_of(&after.kind, after.span),
    ) {
        let mut children = Vec::new();
        if matching_shell(&a, &b, &mut children) {
            for (a, b) in children {
                expression_origins(&a, &b, template, origins);
            }
            return;
        }
    }
    let text = super::expander::expanded_expr_source(after);
    if text == super::expander::expanded_expr_source(before) {
        return;
    }
    let mut origin = template.clone();
    origin.call_span = before.span;
    origin.expanded_span = after.span;
    origin.expanded_text = Some(text);
    origins.push(origin);
}

fn defer_build_macro(class: &mut ClassDecl, meta: &Metadata) {
    let mut pending = meta.clone();
    pending.name = ":rayzorDeferredBuild".to_owned();
    class.meta.push(pending);
}

/// Apply a single @:build macro to a class.
///
/// Steps:
/// 1. Extract the macro function name from the metadata
/// 2. Convert class fields to BuildField representations
/// 3. Set up a MacroContext with build class context
/// 4. Call the build macro function
/// 5. Apply returned fields back to the class
pub(crate) fn apply_build_macro(
    class: &mut ClassDecl,
    meta: &Metadata,
    registry: &MacroRegistry,
    class_registry: Option<Arc<super::class_registry::ClassRegistry>>,
    pack: &[String],
    source_file: &str,
    typer: Option<(&mut dyn super::context_api::MacroTyper, crate::tast::TypeId)>,
) -> Result<Vec<MacroDiagnostic>, MacroError> {
    let _budget = super::budget::invocation();
    let module = std::path::Path::new(source_file)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    let location = super::errors::span_to_location(meta.span);

    // Step 1: Extract macro function name
    let macro_name = extract_build_macro_name(meta);
    if macro_name.is_empty() {
        return Err(MacroError::InvalidDefinition {
            message: "@:build metadata requires a macro function name".to_string(),
            location,
        });
    }

    // Step 2: Convert class fields to BuildField representations
    let build_fields = class_fields_to_build_fields(&class.fields);

    // Step 3: Set up context with build class info
    let mut context = class_registry
        .as_ref()
        .map(|classes| classes.macro_context())
        .unwrap_or_default();
    context.set_call_position(location);
    let mut class_pack = pack.to_vec();
    if matches!(class.access, Some(parser::Access::Private)) {
        class_pack.push(format!("_{}", module));
    }
    let qualified_name = class_pack
        .iter()
        .cloned()
        .chain(std::iter::once(class.name.clone()))
        .collect::<Vec<_>>()
        .join(".");
    context.set_build_class(BuildClassContext {
        class_name: class.name.clone(),
        qualified_name: qualified_name.clone(),
        symbol_id: None,
        fields: build_fields,
        pack: class_pack,
        source_file: Some(source_file.to_owned()),
    });
    context.current_class = Some(class.name.clone());
    context.current_module = Some(
        pack.iter()
            .cloned()
            .chain(std::iter::once(module.to_owned()))
            .collect::<Vec<_>>()
            .join("."),
    );
    if let Some((typer, local_type)) = typer {
        context.local_type = Some(local_type);
        // The interpreter and its context are dropped before this call returns.
        unsafe {
            context.set_typer(typer);
        }
    }

    // Step 4: Call the build macro function.
    // Try exact FQN first; fall back to simple-name lookup so partial names
    // still resolve (e.g. `@:build(Json.build)` after `import tink.Json` — the
    // registry key is the FQN `tink.Json.build`).
    let macro_def = registry
        .get_macro(&macro_name)
        .or_else(|| registry.find_macro_by_name(&macro_name));

    let metadata_registry = class_registry.clone();
    let mut emitted = Vec::new();
    let result = if let Some(def) = macro_def {
        // Macro is in the registry — execute it. Thread the ClassRegistry
        // when available so bare-name references inside the build-macro
        // body (e.g. `Context`, `FFun`, sibling static helpers) resolve
        // via the short-name index. Without this, every `Context.*` call
        // in a build macro fails with `undefined variable: 'Context'`
        // because @:build is dispatched before the caller's import_map
        // could ever matter.
        // The body resolves names through its own module's imports.
        let mut interp = if let Some(cr) = class_registry {
            MacroInterpreter::with_class_registry(registry.clone(), (*def.imports).clone(), cr)
        } else {
            MacroInterpreter::with_imports(registry.clone(), (*def.imports).clone())
        };
        // Seed the macro_class_stack with the macro's defining class so
        // the interpreter's bare-identifier fallback (see interpreter.rs
        // eval_call's Ident arm) finds sibling static helpers when the
        // build macro delegates to them.
        if let Some((defining_class, _)) = def.qualified_name.rsplit_once('.') {
            interp.push_macro_class(defining_class.to_string());
        }
        // Pass the build context so Context.getBuildFields() returns class fields
        interp.macro_context = Some(context);
        interp.source_file = Some(std::sync::Arc::from(def.source_file.as_str()));
        let eval_result = interp.eval_expr(&def.body);
        emitted.extend(interp.macro_context.as_mut().unwrap().take_diagnostics());
        match eval_result {
            Ok(val) => val,
            Err(MacroError::Return { value: Some(v) }) => *v,
            Err(MacroError::Return { value: None }) => MacroValue::Null,
            Err(e) if e.is_control_flow() => MacroValue::Null,
            Err(e) => return Err(e),
        }
    } else if let (Some(cr), Some(call)) = (class_registry, meta.params.first()) {
        // An ordinary static function may build a class too: evaluate the
        // `@:build(...)` call itself against the class registry.
        let mut interp =
            MacroInterpreter::with_class_registry(registry.clone(), Default::default(), cr);
        interp.macro_context = Some(context);
        let result = interp.eval_expr(call);
        emitted.extend(interp.macro_context.as_mut().unwrap().take_diagnostics());
        match result {
            Ok(val) => val,
            Err(MacroError::Return { value: Some(v) }) => *v,
            Err(e) => return Err(e),
        }
    } else {
        return Err(MacroError::UndefinedMacro {
            name: macro_name,
            location,
        });
    };

    // Step 5: Apply returned fields
    // The macro should return an Array of Field objects
    if let MacroValue::Array(field_values) = result {
        let new_fields = values_to_class_fields(&field_values.read(), class);
        class.fields = new_fields;
    }
    // If the macro returns null or non-array, fields remain unchanged

    if let Some(metadata) = metadata_registry
        .and_then(|registry| registry.modified_class_metadata(&qualified_name, class.span))
    {
        class.meta = metadata;
    }

    Ok(emitted
        .into_iter()
        .map(|d| d.with_call_site(location))
        .collect())
}

// ==========================================================
// @:autoBuild support
// ==========================================================

/// Information about an @:autoBuild interface
struct AutoBuildInfo {
    interface_name: String,
    build_meta: Metadata,
}

/// For each class of `file`, the `@:build` calls that `@:autoBuild` carries on
/// its ancestors declared in other modules, with the type declaring each.
pub(crate) fn inherited_auto_builds(
    file: &HaxeFile,
    class_registry: &super::class_registry::ClassRegistry,
) -> Vec<(String, Vec<(String, Metadata)>)> {
    let file_pack: Vec<String> = file
        .package
        .as_ref()
        .map(|p| p.path.clone())
        .unwrap_or_default();
    let imports = super::interpreter::build_file_import_map(file);
    let local: std::collections::BTreeSet<&str> = file
        .declarations
        .iter()
        .filter_map(|d| match d {
            TypeDeclaration::Class(c) => Some(c.name.as_str()),
            TypeDeclaration::Interface(i) => Some(i.name.as_str()),
            _ => None,
        })
        .collect();
    // A parent named in the file: qualified, imported, else of this package.
    let qualify = |t: &parser::Type| -> Option<String> {
        let parser::Type::Path { path, .. } = t else {
            return None;
        };
        if !path.package.is_empty() {
            let mut parts = path.package.clone();
            parts.push(path.name.clone());
            return Some(parts.join("."));
        }
        if local.contains(path.name.as_str()) {
            return None;
        }
        // `import pack.Mod` brings in every type the module declares; tried
        // when the name is neither imported itself nor of this package.
        let own = file_pack
            .iter()
            .cloned()
            .chain(std::iter::once(path.name.clone()))
            .collect::<Vec<_>>()
            .join(".");
        if !imports.contains_key(&path.name)
            && class_registry.module_of(&own).is_none()
            && let Some(found) = imports
                .iter()
                .filter(|(key, _)| {
                    key.as_str() != super::interpreter::WILDCARD_OWNERS_KEY
                        && key.as_str() != super::interpreter::USING_OWNERS_KEY
                })
                .find_map(|(_, module)| class_registry.module_type(module, &path.name))
        {
            return Some(found);
        }
        Some(imports.get(&path.name).cloned().unwrap_or_else(|| {
            file_pack
                .iter()
                .cloned()
                .chain(std::iter::once(path.name.clone()))
                .collect::<Vec<_>>()
                .join(".")
        }))
    };
    file.declarations
        .iter()
        .filter_map(|decl| match decl {
            TypeDeclaration::Class(class) => Some(class),
            _ => None,
        })
        .filter_map(|class| {
            let parents: Vec<String> = class
                .extends
                .iter()
                .chain(class.implements.iter())
                .filter_map(&qualify)
                .collect();
            let builds = class_registry.inherited_auto_builds(&parents);
            (!builds.is_empty()).then(|| (class.name.clone(), builds))
        })
        .collect()
}

/// Collect all interfaces with @:autoBuild metadata
fn collect_auto_build_interfaces(file: &HaxeFile) -> Vec<AutoBuildInfo> {
    // `@:autoBuild(call)` on a class or interface carries the build call
    // itself; it is applied as `@:build(call)` to every type below it.
    let mut result = Vec::new();
    for decl in &file.declarations {
        let (name, meta) = match decl {
            TypeDeclaration::Interface(iface) => (&iface.name, &iface.meta),
            TypeDeclaration::Class(class) => (&class.name, &class.meta),
            _ => continue,
        };
        for m in meta {
            if m.name != "autoBuild" && m.name != ":autoBuild" {
                continue;
            }
            // A bare `@:autoBuild` propagates the type's own `@:build`.
            let build_meta = if m.params.is_empty() {
                match meta
                    .iter()
                    .find(|b| b.name == "build" || b.name == ":build")
                {
                    Some(b) => b.clone(),
                    None => continue,
                }
            } else {
                Metadata {
                    name: "build".to_string(),
                    params: m.params.clone(),
                    span: m.span,
                    compile_time: true,
                }
            };
            result.push(AutoBuildInfo {
                interface_name: name.clone(),
                build_meta,
            });
        }
    }
    result
}

/// The declared name of a type reference.
fn type_name(t: &parser::Type) -> Option<&str> {
    match t {
        parser::Type::Path { path, .. } => Some(&path.name),
        _ => None,
    }
}

/// Whether `class` extends or implements `ancestor`, directly or through
/// other types this file declares.
fn class_implements_in(file_decls: &[TypeDeclaration], class: &ClassDecl, ancestor: &str) -> bool {
    let mut pending: Vec<String> = class
        .extends
        .iter()
        .chain(class.implements.iter())
        .filter_map(|t| type_name(t).map(str::to_string))
        .collect();
    let mut seen = std::collections::BTreeSet::new();
    while let Some(name) = pending.pop() {
        if name == ancestor {
            return true;
        }
        if !seen.insert(name.clone()) {
            continue;
        }
        for decl in file_decls {
            match decl {
                TypeDeclaration::Class(c) if c.name == name => pending.extend(
                    c.extends
                        .iter()
                        .chain(c.implements.iter())
                        .filter_map(|t| type_name(t).map(str::to_string)),
                ),
                TypeDeclaration::Interface(i) if i.name == name => pending.extend(
                    i.extends
                        .iter()
                        .filter_map(|t| type_name(t).map(str::to_string)),
                ),
                _ => {}
            }
        }
    }
    false
}

// ==========================================================
// Conversion helpers
// ==========================================================

fn property_access_name(access: &parser::PropertyAccess) -> String {
    match access {
        parser::PropertyAccess::Default => "default".into(),
        parser::PropertyAccess::Null => "null".into(),
        parser::PropertyAccess::Never => "never".into(),
        parser::PropertyAccess::Dynamic => "dynamic".into(),
        parser::PropertyAccess::Custom(name) => name.clone(),
    }
}

/// Convert parser ClassField list to BuildField representations
pub(crate) fn class_fields_to_build_fields(fields: &[ClassField]) -> Vec<BuildField> {
    fields.iter().map(class_field_to_build_field).collect()
}

/// Convert a single ClassField to a BuildField
fn class_field_to_build_field(field: &ClassField) -> BuildField {
    let (name, kind) = match &field.kind {
        ClassFieldKind::Var {
            name,
            type_hint,
            expr,
        } => {
            let kind = BuildFieldKind::Var {
                type_hint: type_hint.clone(),
                expr: expr.as_ref().map(|e| Box::new(e.clone())),
            };
            (name.clone(), kind)
        }
        ClassFieldKind::Final {
            name,
            type_hint,
            expr,
        } => {
            let kind = BuildFieldKind::Var {
                type_hint: type_hint.clone(),
                expr: expr.as_ref().map(|e| Box::new(e.clone())),
            };
            (name.clone(), kind)
        }
        ClassFieldKind::Property {
            name,
            type_hint,
            getter,
            setter,
            expr,
        } => {
            let kind = BuildFieldKind::Property {
                get: property_access_name(getter),
                set: property_access_name(setter),
                type_hint: type_hint.clone(),
                expr: expr.clone().map(Box::new),
            };
            (name.clone(), kind)
        }
        ClassFieldKind::Function(func) => {
            let kind = BuildFieldKind::Function {
                params: func.params.clone(),
                return_type: func.return_type.clone(),
                body: func.body.as_ref().map(|body| Box::new((**body).clone())),
            };
            (func.name.clone(), kind)
        }
    };

    // Convert access modifiers
    let mut access = Vec::new();
    if matches!(field.kind, ClassFieldKind::Final { .. }) {
        access.push(FieldAccess::Final);
    }
    if let Some(parser::Access::Public) = &field.access {
        access.push(FieldAccess::Public);
    }
    if let Some(parser::Access::Private) = &field.access {
        access.push(FieldAccess::Private);
    }
    for modifier in &field.modifiers {
        match modifier {
            Modifier::Static => access.push(FieldAccess::Static),
            Modifier::Override => access.push(FieldAccess::Override),
            Modifier::Inline => access.push(FieldAccess::Inline),
            Modifier::Dynamic => access.push(FieldAccess::Dynamic),
            Modifier::Final => access.push(FieldAccess::Final),
            Modifier::Extern => access.push(FieldAccess::Extern),
            _ => {}
        }
    }

    // Convert metadata
    let meta: Vec<FieldMeta> = field
        .meta
        .iter()
        .map(|m| FieldMeta {
            name: m.name.clone(),
            params: m
                .params
                .iter()
                .map(|p| MacroValue::Expr(Arc::new(p.clone())))
                .collect(),
            pos: super::errors::span_to_location(m.span),
        })
        .collect();

    BuildField {
        name,
        kind,
        access,
        pos: super::errors::span_to_location(field.span),
        doc: None, // Doc comments not tracked in parser ClassField
        meta,
    }
}

/// Convert MacroValue field objects back to parser ClassField list.
///
/// `BuildField`'s on-the-wire representation drops parameter type info
/// and return type info (params come over as bare name strings, types
/// come over as debug-formatted strings). For fields the build macro
/// passed through unchanged, that loss would silently break the original
/// declaration — e.g. a constructor `new(host, port, maxConn)` would lose
/// its parameters and the body would fail with `Cannot find name 'maxConn'`.
///
/// Recover declaration details absent from the wire format while retaining
/// expressions rewritten by the macro.
fn values_to_class_fields(values: &[MacroValue], class: &ClassDecl) -> Vec<ClassField> {
    let originals: std::collections::BTreeMap<String, &ClassField> = class
        .fields
        .iter()
        .map(|f| (field_name(f).to_string(), f))
        .collect();

    values
        .iter()
        .filter_map(value_to_class_field)
        .map(|mut rebuilt| {
            if let Some(original) = originals.get(field_name(&rebuilt)) {
                let same_kind = matches!(
                    (&rebuilt.kind, &original.kind),
                    (ClassFieldKind::Function(_), ClassFieldKind::Function(_))
                        | (ClassFieldKind::Var { .. }, ClassFieldKind::Var { .. })
                        | (ClassFieldKind::Final { .. }, ClassFieldKind::Final { .. })
                        | (
                            ClassFieldKind::Property { .. },
                            ClassFieldKind::Property { .. }
                        )
                );
                if same_kind {
                    match (&mut rebuilt.kind, &original.kind) {
                        (ClassFieldKind::Function(new), ClassFieldKind::Function(old)) => {
                            for param in &mut new.params {
                                if let Some(original) =
                                    old.params.iter().find(|p| p.name == param.name)
                                {
                                    param.span = original.span;
                                    param.meta = original.meta.clone();
                                    param.rest = original.rest;
                                }
                            }
                            new.type_params = old.type_params.clone();
                            new.span = old.span;
                        }
                        (
                            ClassFieldKind::Var { type_hint, .. },
                            ClassFieldKind::Var { type_hint: old, .. },
                        )
                        | (
                            ClassFieldKind::Final { type_hint, .. },
                            ClassFieldKind::Final { type_hint: old, .. },
                        )
                        | (
                            ClassFieldKind::Property { type_hint, .. },
                            ClassFieldKind::Property { type_hint: old, .. },
                        ) => {
                            if type_hint.is_none() {
                                *type_hint = old.clone();
                            }
                        }
                        _ => {}
                    }
                    rebuilt.span = original.span;
                    // Merge original metadata that the macro may have
                    // dropped, but keep any access/modifiers explicitly
                    // set by the rebuilt form.
                    if rebuilt.meta.is_empty() {
                        rebuilt.meta = original.meta.clone();
                    }
                }
            }
            rebuilt
        })
        .collect()
}

fn field_name(field: &ClassField) -> &str {
    match &field.kind {
        ClassFieldKind::Var { name, .. }
        | ClassFieldKind::Final { name, .. }
        | ClassFieldKind::Property { name, .. } => name,
        ClassFieldKind::Function(func) => &func.name,
    }
}

/// A field value whose `access` carries `AMacro`.
pub(crate) fn is_macro_field_value(value: &MacroValue) -> bool {
    let MacroValue::Object(obj) = value else {
        return false;
    };
    obj.read()
        .get("access")
        .and_then(|v| v.as_array())
        .is_some_and(|access| {
            access
                .iter()
                .any(|a| matches!(a, MacroValue::String(s) if &**s == "Macro"))
        })
}

/// Convert a single MacroValue (Object) back to a ClassField
pub(crate) fn value_to_class_field(value: &MacroValue) -> Option<ClassField> {
    let obj = match value {
        MacroValue::Object(o) => o.read(),
        _ => return None,
    };

    let name = obj.get("name")?.as_string()?.to_string();

    // Determine field kind from the object
    let kind_obj = obj.get("kind");
    let kind_str = kind_obj
        .and_then(|k| {
            if let MacroValue::Object(ko) = k {
                ko.read()
                    .get("kind")
                    .and_then(|v| v.as_string())
                    .map(String::from)
            } else {
                k.as_string().map(String::from)
            }
        })
        .unwrap_or_else(|| "FVar".to_string());

    let mut field_kind = match kind_str.as_str() {
        "FFun" | "function" => {
            // `{args, ret}` of the FFun payload, as `macro class` and
            // hand-built fields carry them.
            let kind_field = |name: &str| match kind_obj {
                Some(MacroValue::Object(ko)) => ko.read().get(name).cloned(),
                _ => None,
            };
            let span = parser::Span::new(0, 0);
            let params: Vec<parser::FunctionParam> = match kind_field("args") {
                Some(MacroValue::Array(args)) => args
                    .read()
                    .iter()
                    .filter_map(|a| {
                        let MacroValue::Object(a) = a else {
                            return None;
                        };
                        Some(parser::FunctionParam {
                            meta: Vec::new(),
                            name: a.read().get("name")?.as_string()?.to_string(),
                            type_hint: a
                                .read()
                                .get("type")
                                .and_then(|t| super::expr_adt::type_of_value(t, span)),
                            optional: matches!(a.read().get("opt"), Some(MacroValue::Bool(true))),
                            rest: false,
                            default_value: a
                                .read()
                                .get("value")
                                .and_then(|v| super::expr_adt::try_expr_of(v, span))
                                .map(Box::new),
                            span,
                        })
                    })
                    .collect(),
                _ => Vec::new(),
            };
            let declared_ret =
                kind_field("ret").and_then(|t| super::expr_adt::type_of_value(&t, span));
            let body = kind_field("expr").and_then(|v| {
                // A body is opaque syntax, or an `{expr, pos}` object when
                // its fields carry source positions.
                let raw = match &v {
                    MacroValue::Expr(e) => (**e).clone(),
                    MacroValue::Object(_) => super::expr_adt::try_expr_of(&v, span)?,
                    _ => return None,
                };
                // Function bodies in Haxe AST are conventionally
                // `Block`s. A reified single-expression body like
                // `macro return $v{n}` lands here as a bare
                // `Return(...)`, and the downstream HIR/MIR pipeline
                // needs the surrounding Block to allocate a function
                // scope and emit a proper terminator. Without the
                // wrap, the generated method's MIR ends up as
                // `unreachable`, which then SIGILLs at runtime.
                let wrapped = match &raw.kind {
                    parser::ExprKind::Block(_) => raw,
                    _ => parser::Expr {
                        kind: parser::ExprKind::Block(vec![parser::BlockElement::Expr(
                            raw.clone(),
                        )]),
                        span: raw.span,
                    },
                };
                Some(Box::new(wrapped))
            });

            // Best-effort return-type inference. The macro source declares
            // the return type via `ret: macro :Int`, but reification turns
            // that into an opaque placeholder we can't recover statically.
            // Without ANY return type the downstream type checker tends to
            // fall back to `Dynamic`, which then breaks generic uses like
            // `trace(t.fieldCount())` (the value gets routed through a
            // `DynamicValue*`-expecting formatter even though it's actually
            // an `Int`). Sniff the body for a terminal `Return` of a
            // primitive literal and synthesise a matching `Type::Path` so
            // the call sites see the right concrete type.
            let return_type = body.as_deref().and_then(|b| {
                fn primitive_type_path(name: &str) -> parser::Type {
                    parser::Type::Path {
                        path: parser::TypePath {
                            package: Vec::new(),
                            name: name.to_string(),
                            sub: None,
                        },
                        params: Vec::new(),
                        span: parser::Span::new(0, 0),
                    }
                }
                fn sniff(expr: &parser::Expr) -> Option<parser::Type> {
                    match &expr.kind {
                        parser::ExprKind::Block(elems) => {
                            elems.iter().rev().find_map(|e| match e {
                                parser::BlockElement::Expr(ex) => sniff(ex),
                                _ => None,
                            })
                        }
                        parser::ExprKind::Return(Some(inner)) => sniff(inner),
                        parser::ExprKind::Int(_) => Some(primitive_type_path("Int")),
                        parser::ExprKind::Float(_) => Some(primitive_type_path("Float")),
                        parser::ExprKind::Bool(_) => Some(primitive_type_path("Bool")),
                        parser::ExprKind::String(_) => Some(primitive_type_path("String")),
                        parser::ExprKind::Array(_) => {
                            // Don't try to be clever about element types
                            // here — leaving as None lets TAST infer.
                            None
                        }
                        _ => None,
                    }
                }
                sniff(b)
            });
            let return_type = declared_ret.or(return_type);

            ClassFieldKind::Function(parser::Function {
                name: name.clone(),
                type_params: super::expr_adt::type_params_of(kind_field("params").as_ref(), span),
                params,
                return_type,
                body: body.map(|body| std::sync::Arc::new(*body)),
                span: parser::Span::new(0, 0),
            })
        }
        "FProp" => {
            let Some(MacroValue::Object(fields)) = kind_obj else {
                return None;
            };
            let access = |key| match fields
                .read()
                .get(key)
                .and_then(MacroValue::as_string)
                .unwrap_or("default")
            {
                "default" => parser::PropertyAccess::Default,
                "null" => parser::PropertyAccess::Null,
                "never" => parser::PropertyAccess::Never,
                "dynamic" => parser::PropertyAccess::Dynamic,
                name => parser::PropertyAccess::Custom(name.into()),
            };
            ClassFieldKind::Property {
                name: name.clone(),
                type_hint: fields
                    .read()
                    .get("type")
                    .and_then(|t| super::expr_adt::type_of_value(t, parser::Span::default())),
                getter: access("get"),
                setter: access("set"),
                expr: fields
                    .read()
                    .get("expr")
                    .filter(|expr| !matches!(expr, MacroValue::Null))
                    .and_then(|e| super::expr_adt::try_expr_of(e, parser::Span::default())),
            }
        }
        _ => {
            // Default to Var
            let expr = kind_obj
                .and_then(|k| match k {
                    MacroValue::Object(ko) => ko.read().get("expr").cloned(),
                    _ => None,
                })
                .filter(|expr| !matches!(expr, MacroValue::Null))
                .and_then(|e| super::expr_adt::try_expr_of(&e, parser::Span::default()))
                .map(Box::new);

            ClassFieldKind::Var {
                name: name.clone(),
                type_hint: kind_obj.and_then(|kind| match kind {
                    MacroValue::Object(fields) => fields
                        .read()
                        .get("type")
                        .and_then(|ty| super::expr_adt::type_of_value(ty, parser::Span::default())),
                    _ => None,
                }),
                expr: expr.map(|e| *e),
            }
        }
    };

    // Parse access modifiers
    let access_arr = obj.get("access").and_then(|v| v.as_array());
    let mut modifiers = Vec::new();
    let mut access_val = None;

    if let Some(arr) = access_arr {
        for a in arr.iter() {
            let name = match a {
                MacroValue::String(name) => Some(name.as_ref()),
                MacroValue::Enum(_, name, args) if args.is_empty() => {
                    Some(name.strip_prefix('A').unwrap_or(name))
                }
                _ => None,
            };
            if let Some(name) = name {
                match name {
                    "Public" => access_val = Some(parser::Access::Public),
                    "Private" => access_val = Some(parser::Access::Private),
                    "Static" => modifiers.push(Modifier::Static),
                    "Override" => modifiers.push(Modifier::Override),
                    "Inline" => modifiers.push(Modifier::Inline),
                    "Final" => modifiers.push(Modifier::Final),
                    "Dynamic" => modifiers.push(Modifier::Dynamic),
                    "Extern" => modifiers.push(Modifier::Extern),
                    _ => {}
                }
            }
        }
    }

    if modifiers.contains(&Modifier::Final)
        && let ClassFieldKind::Var {
            name,
            type_hint,
            expr,
        } = field_kind
    {
        field_kind = ClassFieldKind::Final {
            name,
            type_hint,
            expr,
        };
    }
    Some(ClassField {
        meta: Vec::new(),
        access: access_val,
        modifiers,
        kind: field_kind,
        span: parser::Span::new(0, 0),
    })
}

/// Extract the macro function name from @:build metadata parameters.
/// Delegates to the shared helper so nested FQN forms like
/// `@:build(tink.Json.build)` resolve to `"tink.Json.build"` rather than
/// the leaf `"build"`.
fn extract_build_macro_name(meta: &Metadata) -> String {
    super::registry::extract_macro_name_from_meta(meta)
}

#[cfg(test)]
mod tests {
    use super::*;
    use parser::Span;

    fn parse(source: &str) -> HaxeFile {
        parser::parse_haxe_file("test.hx", source, false).expect("parse should succeed")
    }

    #[test]
    fn test_class_fields_to_build_fields() {
        let source = r#"
            class Test {
                public var x:Int = 10;
                public static function hello() {
                    return "hello";
                }
            }
        "#;
        let file = parse(source);
        if let TypeDeclaration::Class(class) = &file.declarations[0] {
            let build_fields = class_fields_to_build_fields(&class.fields);
            assert_eq!(build_fields.len(), 2);
            assert_eq!(build_fields[0].name, "x");
            assert!(matches!(build_fields[0].kind, BuildFieldKind::Var { .. }));
            assert_eq!(build_fields[1].name, "hello");
            assert!(matches!(
                build_fields[1].kind,
                BuildFieldKind::Function { .. }
            ));
        } else {
            panic!("expected class declaration");
        }
    }

    #[test]
    fn test_build_field_access_modifiers() {
        let source = r#"
            class Test {
                public static inline function compute() { return 42; }
            }
        "#;
        let file = parse(source);
        if let TypeDeclaration::Class(class) = &file.declarations[0] {
            let build_fields = class_fields_to_build_fields(&class.fields);
            assert_eq!(build_fields.len(), 1);
            assert!(build_fields[0].access.contains(&FieldAccess::Public));
            assert!(build_fields[0].access.contains(&FieldAccess::Static));
            assert!(build_fields[0].access.contains(&FieldAccess::Inline));
        }
    }

    #[test]
    fn test_extract_build_macro_name_simple() {
        let meta = Metadata {
            name: "build".to_string(),
            params: vec![Expr {
                kind: ExprKind::Ident("myBuildMacro".to_string()),
                span: Span::new(0, 0),
            }],
            span: Span::new(0, 0),
            compile_time: true,
        };
        assert_eq!(extract_build_macro_name(&meta), "myBuildMacro");
    }

    #[test]
    fn test_extract_build_macro_name_qualified() {
        let meta = Metadata {
            name: "build".to_string(),
            params: vec![Expr {
                kind: ExprKind::Field {
                    expr: Box::new(Expr {
                        kind: ExprKind::Ident("MacroUtils".to_string()),
                        span: Span::new(0, 0),
                    }),
                    field: "build".to_string(),
                    is_optional: false,
                },
                span: Span::new(0, 0),
            }],
            span: Span::new(0, 0),
            compile_time: true,
        };
        assert_eq!(extract_build_macro_name(&meta), "MacroUtils.build");
    }

    /// Nested FQN — `@:build(tink.Json.build)` — must not collapse to `"build"`.
    /// This was the Phase 3 bug: the chained `Field(Field(...))` shape caused
    /// `@:build` lookup to fail with "undefined macro: 'build'" even when the
    /// macro was correctly registered under `tink.Json.build`.
    #[test]
    fn test_extract_build_macro_name_nested_fqn() {
        let meta = Metadata {
            name: "build".to_string(),
            params: vec![Expr {
                kind: ExprKind::Field {
                    expr: Box::new(Expr {
                        kind: ExprKind::Field {
                            expr: Box::new(Expr {
                                kind: ExprKind::Ident("tink".to_string()),
                                span: Span::new(0, 0),
                            }),
                            field: "Json".to_string(),
                            is_optional: false,
                        },
                        span: Span::new(0, 0),
                    }),
                    field: "build".to_string(),
                    is_optional: false,
                },
                span: Span::new(0, 0),
            }],
            span: Span::new(0, 0),
            compile_time: true,
        };
        assert_eq!(extract_build_macro_name(&meta), "tink.Json.build");
    }

    /// Parameterised form `@:build(M.make(arg))` — callee is a nested Field;
    /// extractor should unwrap Call and still produce the qualified path.
    #[test]
    fn test_extract_build_macro_name_nested_call() {
        let meta = Metadata {
            name: "build".to_string(),
            params: vec![Expr {
                kind: ExprKind::Call {
                    expr: Box::new(Expr {
                        kind: ExprKind::Field {
                            expr: Box::new(Expr {
                                kind: ExprKind::Field {
                                    expr: Box::new(Expr {
                                        kind: ExprKind::Ident("pkg".to_string()),
                                        span: Span::new(0, 0),
                                    }),
                                    field: "M".to_string(),
                                    is_optional: false,
                                },
                                span: Span::new(0, 0),
                            }),
                            field: "make".to_string(),
                            is_optional: false,
                        },
                        span: Span::new(0, 0),
                    }),
                    args: vec![],
                },
                span: Span::new(0, 0),
            }],
            span: Span::new(0, 0),
            compile_time: true,
        };
        assert_eq!(extract_build_macro_name(&meta), "pkg.M.make");
    }

    #[test]
    fn test_process_build_macros_no_macros() {
        let source = "class Test { var x:Int = 42; }";
        let file = parse(source);
        let registry = MacroRegistry::new();
        let result = process_build_macros(file, &registry);
        assert_eq!(result.applied_count, 0);
        assert_eq!(result.file.declarations.len(), 1);
    }

    #[test]
    fn build_macros_mutate_real_class_metadata() {
        let file = parse(
            r#"
class Builder {
 public static macro function build() {
  if (haxe.macro.Context.getLocalClass().toString() != "_test.Target") throw "private class path lost";
  var meta = haxe.macro.Context.getLocalClass().get().meta;
  if (!meta.has(":discard")) throw "original metadata missing";
  meta.add(":dce", [], haxe.macro.Context.currentPos());
  meta.remove(":discard");
  if (meta.has(":discard") || !haxe.macro.Context.getLocalClass().get().meta.has(":dce")) throw "metadata mutation lost";
  return haxe.macro.Context.getBuildFields();
 }
}
@:discard @:build(Builder.build()) private class Target {}
"#,
        );
        let mut registry = MacroRegistry::new();
        registry.scan_and_register(&file, "test.hx").unwrap();
        let mut classes = super::super::class_registry::ClassRegistry::new();
        classes.register_file(&file);
        let result =
            process_build_macros_with_class_registry(file, &registry, Some(Arc::new(classes)));
        assert!(result.diagnostics.iter().all(|diagnostic| diagnostic.severity != super::super::errors::MacroSeverity::Error), "{:?}", result.diagnostics);
        let target = result
            .file
            .declarations
            .iter()
            .find_map(|declaration| match declaration {
                TypeDeclaration::Class(class) if class.name == "Target" => Some(class),
                _ => None,
            })
            .unwrap();
        assert!(
            target
                .meta
                .iter()
                .any(|meta| meta.name == "dce" && meta.compile_time)
        );
        assert!(!target.meta.iter().any(|meta| meta.name == "discard"));
    }

    #[test]
    fn build_macros_read_the_declared_type_parameters_of_their_class() {
        let file = parse(
            r#"
class Builder {
 public static macro function build() {
  var params = haxe.macro.Context.getLocalClass().get().params;
  if (params == null) throw "params is null";
  var expected = Std.parseInt(haxe.macro.Context.getLocalClass().get().meta.extract(":expect")[0].params[0].toString());
  if (params.length != expected) throw "found " + params.length + " parameters, expected " + expected;
  for (p in params) if (p.name == null || p.t == null) throw "a parameter lost its name or type";
  return haxe.macro.Context.getBuildFields();
 }
}
@:expect(0) @:build(Builder.build()) class Plain {}
@:expect(2) @:build(Builder.build()) class Pair<A, B> {}
"#,
        );
        let mut registry = MacroRegistry::new();
        registry.scan_and_register(&file, "test.hx").unwrap();
        let mut classes = super::super::class_registry::ClassRegistry::new();
        classes.register_file(&file);
        let result =
            process_build_macros_with_class_registry(file, &registry, Some(Arc::new(classes)));
        assert_eq!(result.applied_count, 2, "{:?}", result.diagnostics);
        assert!(result.diagnostics.iter().all(|diagnostic| diagnostic.severity != super::super::errors::MacroSeverity::Error), "{:?}", result.diagnostics);
    }

    #[test]
    fn ordinary_build_macro_preserves_body_error_location() {
        let source = "class Builder { public static function build() { return missingHelper(); } }\n@:build(Builder.build()) class Target {}";
        let file = parse(source);
        let mut classes = super::super::class_registry::ClassRegistry::new();
        classes.register_file(&file);
        let result = process_build_macros_with_class_registry(
            file,
            &MacroRegistry::new(),
            Some(Arc::new(classes)),
        );
        assert_eq!(result.diagnostics.len(), 1);
        let diagnostic = &result.diagnostics[0];
        assert!(
            diagnostic.message.contains("missingHelper"),
            "{diagnostic:?}"
        );
        assert_eq!(
            diagnostic.location.byte_offset as usize,
            source.find("missingHelper").unwrap()
        );
        assert!(diagnostic.call_site.is_some());
    }

    /// Phase 6 regression guard: when a build macro returns the original
    /// `Context.getBuildFields()` array unchanged (or with new fields
    /// appended), the round-trip through `BuildField` MUST preserve each
    /// original field's full kind — params, return type, type hints,
    /// body — not collapse a `function new(host, port, maxConn, debug)`
    /// into a parameterless function whose body references undefined
    /// names.
    #[test]
    fn test_build_macro_preserves_original_function_params() {
        let source = r#"
            class Builder {
                macro public static function build():Array<Field> {
                    return Context.getBuildFields();
                }
            }
            @:build(Builder.build)
            class Target {
                public var x:Int;
                public function new(a:Int, b:String, c:Bool) {
                    this.x = a;
                }
            }
        "#;
        let file = parse(source);
        let mut registry = MacroRegistry::new();
        registry.scan_and_register(&file, "test.hx").unwrap();

        let mut class_registry = super::super::class_registry::ClassRegistry::new();
        class_registry.register_file(&file);

        let result = process_build_macros_with_class_registry(
            file,
            &registry,
            Some(Arc::new(class_registry)),
        );

        let target = result
            .file
            .declarations
            .iter()
            .find_map(|d| match d {
                TypeDeclaration::Class(c) if c.name == "Target" => Some(c),
                _ => None,
            })
            .expect("Target class");

        let new_fn = target
            .fields
            .iter()
            .find(|f| match &f.kind {
                ClassFieldKind::Function(func) => func.name == "new",
                _ => false,
            })
            .expect("new function");

        match &new_fn.kind {
            ClassFieldKind::Function(func) => {
                assert_eq!(
                    func.params.len(),
                    3,
                    "constructor lost its params on round-trip; \
                     got {:?}",
                    func.params
                );
                assert_eq!(func.params[0].name, "a");
                assert_eq!(func.params[1].name, "b");
                assert_eq!(func.params[2].name, "c");
                assert!(
                    func.body.is_some(),
                    "constructor lost its body on round-trip"
                );
            }
            _ => unreachable!(),
        }
    }

    /// Phase 5.5 regression guard: build macros that reference bare class
    /// names (e.g. `Context` imported in the defining file) must resolve
    /// via the ClassRegistry when passed, not fail with
    /// `undefined variable: 'Context'`.
    #[test]
    fn test_build_macro_resolves_context_via_class_registry() {
        let source = r#"
            class Builder {
                macro public static function build():Array<Int> {
                    Context.currentPos();
                    return [];
                }
            }
            @:build(Builder.build)
            class Target {
                var x:Int;
            }
        "#;
        let file = parse(source);

        // Register the macro and Context class in the class registry
        let mut registry = MacroRegistry::new();
        registry.scan_and_register(&file, "test.hx").unwrap();

        // Simulate haxe.macro.Context being available
        let mut class_registry = super::super::class_registry::ClassRegistry::new();
        class_registry.register_file(&file);
        let ctx_source = r#"
            package haxe.macro;
            class Context {
                public static function currentPos():Int { return 0; }
            }
        "#;
        let ctx_file = parse(ctx_source);
        class_registry.register_file(&ctx_file);

        let result = process_build_macros_with_class_registry(
            file,
            &registry,
            Some(Arc::new(class_registry)),
        );

        // The build macro should NOT error out with undefined Context.
        let errs: Vec<_> = result
            .diagnostics
            .iter()
            .filter(|d| matches!(d.severity, super::super::errors::MacroSeverity::Error))
            .map(|d| d.message.clone())
            .collect();
        assert!(errs.is_empty(), "unexpected build macro errors: {:?}", errs);
        assert_eq!(result.applied_count, 1);
    }

    #[test]
    fn test_collect_auto_build_interfaces() {
        let source = r#"
            @:autoBuild
            @:build(MyMacro.autoBuild)
            interface Trackable {
                function getId():String;
            }
        "#;
        let file = parse(source);
        let infos = collect_auto_build_interfaces(&file);
        assert_eq!(infos.len(), 1);
        assert_eq!(infos[0].interface_name, "Trackable");
    }

    #[test]
    fn test_value_to_class_field_simple() {
        let mut obj = ObjectFields::new();
        obj.insert("name".to_string(), MacroValue::from_str("myVar"));
        let field = value_to_class_field(&MacroValue::object(obj));
        assert!(field.is_some());
        let field = field.unwrap();
        match &field.kind {
            ClassFieldKind::Var { name, .. } => assert_eq!(name, "myVar"),
            _ => panic!("expected Var field"),
        }
    }

    #[test]
    fn property_round_trip_preserves_absent_and_explicit_null_initializers() {
        let file = parse(
            "class Fields { public var absent(get,never):String; public var explicit(get,never):String = null; }",
        );
        let TypeDeclaration::Class(class) = &file.declarations[0] else {
            panic!("expected class");
        };
        let mut context = super::super::context_api::MacroContext::new();
        context.set_build_class(BuildClassContext {
            class_name: class.name.clone(),
            qualified_name: class.name.clone(),
            symbol_id: None,
            fields: class_fields_to_build_fields(&class.fields),
            pack: Vec::new(),
            source_file: None,
        });
        let MacroValue::Array(values) =
            context.get_build_fields(SourceLocation::unknown()).unwrap()
        else {
            panic!("expected build fields");
        };
        let fields = values_to_class_fields(&values.read(), class);
        let ClassFieldKind::Property { expr: absent, .. } = &fields[0].kind else {
            panic!("expected property");
        };
        let ClassFieldKind::Property { expr: explicit, .. } = &fields[1].kind else {
            panic!("expected property");
        };
        assert!(absent.is_none());
        assert!(matches!(
            explicit.as_ref().map(|expr| &expr.kind),
            Some(parser::ExprKind::Null)
        ));
    }

    #[test]
    fn test_value_to_class_field_with_access() {
        let mut obj = ObjectFields::new();
        obj.insert("name".to_string(), MacroValue::from_str("test"));
        obj.insert(
            "access".to_string(),
            MacroValue::array(vec![
                MacroValue::from_str("Public"),
                MacroValue::from_str("Static"),
            ]),
        );
        let field = value_to_class_field(&MacroValue::object(obj));
        assert!(field.is_some());
        let field = field.unwrap();
        assert_eq!(field.access, Some(parser::Access::Public));
        assert!(field.modifiers.contains(&Modifier::Static));
    }

    #[test]
    fn access_enum_values_preserve_generated_field_modifiers() {
        let access = |name| {
            MacroValue::Enum(
                Arc::from("haxe.macro.Access"),
                Arc::from(name),
                Arc::new(Vec::new()),
            )
        };
        let value = MacroValue::object(ObjectFields::from([
            ("name".into(), MacroValue::from_str("generated")),
            (
                "access".into(),
                MacroValue::array(vec![access("APublic"), access("AStatic")]),
            ),
        ]));
        let field = value_to_class_field(&value).unwrap();
        assert_eq!(field.access, Some(parser::Access::Public));
        assert!(field.modifiers.contains(&Modifier::Static));
    }
}
