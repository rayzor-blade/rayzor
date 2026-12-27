//! Type annotations and type paths.

use super::*;
use crate::tast::node::HasSourceLocation;
use crate::tast::{core::*, node::MemoryEffects, node::*, type_resolution, *};
use parser::{
    AbstractDecl, BinaryOp, BlockElement, ClassDecl, ClassField, ClassFieldKind, EnumConstructor,
    EnumDecl, Expr, ExprKind, Function, FunctionParam, HaxeFile, Import, InterfaceDecl, Metadata,
    Modifier, ModuleField, Package, Type, TypeDeclaration, TypeParam, TypedefDecl, UnaryOp, Using,
};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fmt;
use std::rc::Rc;
use tracing::warn;

fn constant_argument_spelling(value: &Expr) -> Option<String> {
    Some(match &value.kind {
        ExprKind::Int(value) => value.to_string(),
        ExprKind::Float(value) => value.to_string(),
        ExprKind::String(value) => format!("{value:?}"),
        ExprKind::Bool(value) => value.to_string(),
        ExprKind::Null => "null".to_string(),
        ExprKind::Paren(inner) => return constant_argument_spelling(inner),
        ExprKind::Unary {
            op: UnaryOp::Neg,
            expr,
        } => {
            format!("-{}", constant_argument_spelling(expr)?)
        }
        ExprKind::Array(values) => format!(
            "[{}]",
            values
                .iter()
                .map(constant_argument_spelling)
                .collect::<Option<Vec<_>>>()?
                .join(", ")
        ),
        _ => return None,
    })
}

impl<'a> AstLowering<'a> {
    /// Imported paths `name` may refer to, from the current scope outwards to
    /// the root, where a file without a package keeps its imports.
    pub(crate) fn import_candidates(
        &mut self,
        name: InternedString,
    ) -> Vec<crate::tast::namespace::QualifiedPath> {
        let current = self.context.current_scope;
        let mut scopes = vec![current];
        scopes.extend(self.context.scope_tree.get_ancestors(current));
        if !scopes.contains(&ScopeId::first()) {
            scopes.push(ScopeId::first());
        }
        let mut candidates = self.context.import_resolver.resolve_type(
            name,
            &scopes,
            self.context.namespace_resolver,
        );
        // This file's own import of the name comes before one another file made.
        if let Some(path) = self.file_imports.get(&name) {
            let own = |candidate: &crate::tast::namespace::QualifiedPath| {
                path.last() == Some(&candidate.name)
                    && (candidate.package[..] == path[..path.len() - 1]
                        || (path.len() >= 2 && candidate.package[..] == path[..path.len() - 2]))
            };
            if let Some(index) = candidates.iter().position(own) {
                let preferred = candidates.remove(index);
                candidates.insert(0, preferred);
            }
        }
        candidates
    }

    /// A function-type argument's name and `?`, read through the parentheses
    /// of a lone argument: `(?a:String) -> Void` is `?a`, `?Int -> Void` `?`.
    fn function_arg_label(&mut self, mut arg: &Type) -> FunctionArgLabel {
        let mut optional = false;
        loop {
            match arg {
                Type::Parenthesis { inner, .. } => arg = &**inner,
                Type::Optional { inner, .. } if !optional => {
                    optional = true;
                    arg = &**inner;
                }
                Type::Named { name, .. } => {
                    return FunctionArgLabel {
                        name: Some(self.context.intern_string(name)),
                        optional,
                    };
                }
                _ => {
                    return FunctionArgLabel {
                        name: None,
                        optional,
                    };
                }
            }
        }
    }

    /// The placeholder symbol of the class or interface `path` names when its
    /// module is not lowered yet.
    fn forward_generic_symbol(
        &mut self,
        path: &parser::TypePath,
        qualified: &str,
    ) -> Option<crate::tast::SymbolId> {
        const KINDS: &[&str] = &["class", "interface"];
        if path.package.is_empty() {
            return self.same_package_placeholder_of(&path.name, KINDS);
        }
        // `pack.Module.Type` is a sub-type, which registers under `pack` alone.
        let package_only = path
            .package
            .last()
            .is_some_and(|segment| !segment.starts_with(char::is_uppercase));
        if !package_only || !path.name.starts_with(char::is_uppercase) {
            return None;
        }
        self.declared_type_placeholder(&path.name, qualified, KINDS)
    }

    /// Lower a type annotation
    pub(crate) fn lower_type(&mut self, type_annotation: &Type) -> LoweringResult<TypeId> {
        match type_annotation {
            // `pack.Module` with sub-type `Sub` is the path `pack.Module.Sub`,
            // the form the parser gives it.
            Type::Path { path, params, span } if path.sub.is_some() => {
                let mut package = path.package.clone();
                package.push(path.name.clone());
                let normal = Type::Path {
                    path: parser::TypePath {
                        package,
                        name: path.sub.clone().unwrap_or_default(),
                        sub: None,
                    },
                    params: params.clone(),
                    span: *span,
                };
                self.lower_type(&normal)
            }
            // `StdTypes.Int` is the builtin `Int`: StdTypes is the module
            // that declares it, not a package.
            Type::Path { path, params, span }
                if path.package.len() == 1 && path.package[0] == "StdTypes" =>
            {
                let bare = Type::Path {
                    path: parser::TypePath {
                        package: Vec::new(),
                        name: path.name.clone(),
                        sub: None,
                    },
                    params: params.clone(),
                    span: *span,
                };
                self.lower_type(&bare)
            }
            Type::Path { path, params, span } => {
                if params.is_empty()
                    && let Some(bound) = self.generic_placeholder_type(path)
                {
                    return Ok(bound);
                }
                let name = if path.package.is_empty() {
                    path.name.clone()
                } else {
                    format!("{}.{}", path.package.join("."), path.name)
                };

                // Haxe Type Resolution Order:

                // 1. Check if it's a type parameter (in generic contexts)
                let interned_name = self.context.intern_string(&name);
                if let Some(type_param) = self.context.resolve_type_parameter(interned_name) {
                    return Ok(type_param);
                }

                // 2. Try to resolve as a built-in type (covers basic types first)
                // IMPORTANT: Skip "Array" when type params are present (e.g., Array<Body>).
                // resolve_builtin_type("Array") returns Array<Dynamic>, discarding params.
                // Instead, resolve the element type and create Array<ElementType>.
                if name == "Array" && !params.is_empty() {
                    let element_type = self.lower_type(&params[0])?;
                    return Ok(self
                        .context
                        .type_table
                        .borrow_mut()
                        .create_array_type(element_type));
                }
                if name == "Null" && params.len() == 1 {
                    let inner_type = self.lower_type(&params[0])?;
                    return Ok(self
                        .context
                        .type_table
                        .borrow_mut()
                        .create_optional_type(inner_type));
                }
                if let Some(builtin_type) = self.resolve_builtin_type(&name) {
                    return Ok(builtin_type);
                }

                if self.preserve_macro_multitype
                    && let Some(ty) = self.macro_source_type(&name, params)?
                {
                    return Ok(ty);
                }
                let interned_name = self.context.intern_string(&name);

                // 3. Module-level types (current module/file scope)
                // 4. Imported types (already registered during import processing)
                // 5. Top-level and standard library types (already in root scope)

                // IMPORTANT: First try to resolve through the import system.
                // This ensures we get the symbol with the correct qualified_name (e.g., "rayzor.Bytes")
                // rather than a duplicate symbol that may have been created without package context.
                let import_candidates = self.import_candidates(interned_name);

                let import_resolved_symbol = import_candidates
                    .first()
                    .and_then(|qualified_path| {
                        self.context
                            .namespace_resolver
                            .lookup_symbol(qualified_path)
                    })
                    .and_then(|sym_id| self.context.symbol_table.get_symbol(sym_id))
                    .map(|s| (s.id, s.kind.clone()));

                let own_private = path
                    .package
                    .is_empty()
                    .then(|| self.own_private_type(interned_name))
                    .flatten()
                    .and_then(|id| self.context.symbol_table.get_symbol(id))
                    .map(|symbol| (symbol.id, symbol.kind));
                let own_symbol = if own_private.is_some() {
                    own_private
                } else if path.package.is_empty() && self.current_module_types.contains(&path.name)
                {
                    // A root-package module's type holds the root slot, unless
                    // another package's type of the name took it: then the root
                    // package's own entry names it.
                    let root_module = self.context.current_package.is_none();
                    if root_module && !self.root_slot_is_foreign_type(interned_name) {
                        self.context
                            .symbol_table
                            .lookup_symbol(ScopeId::first(), interned_name)
                            .filter(|symbol| symbol.kind.is_type())
                            .map(|symbol| (symbol.id, symbol.kind.clone()))
                    } else {
                        let package = self
                            .context
                            .current_package
                            .unwrap_or(crate::tast::namespace::PackageId::root());
                        self.context
                            .namespace_resolver
                            .find_symbols_by_name(interned_name, package)
                            .into_iter()
                            .find(|(owner, _)| *owner == package)
                            .and_then(|(_, id)| self.context.symbol_table.get_symbol(id))
                            .map(|symbol| (symbol.id, symbol.kind))
                    }
                } else {
                    None
                };
                // A type of this file's package precedes the root scope, which
                // holds names other files imported.
                let package_symbol = path
                    .package
                    .is_empty()
                    .then_some(self.context.current_package)
                    .flatten()
                    .and_then(|package| {
                        self.context
                            .namespace_resolver
                            .find_symbols_by_name(interned_name, package)
                            .into_iter()
                            .find(|(owner, _)| *owner == package)
                    })
                    .and_then(|(_, id)| self.context.symbol_table.get_symbol(id))
                    .filter(|symbol| symbol.kind.is_type())
                    .map(|symbol| (symbol.id, symbol.kind.clone()));
                let own_found = own_symbol.is_some();
                // A declaration in this module precedes imports and root names.
                let symbol_info = own_symbol
                    .or(import_resolved_symbol)
                    .or(package_symbol)
                    // Only a type: the root scope also holds enum-abstract values.
                    .or_else(|| {
                        self.context
                            .symbol_table
                            .lookup_symbol(self.context.current_scope, interned_name)
                            .filter(|s| s.kind.is_type())
                            .or_else(|| {
                                self.context.symbol_table.lookup_symbol(
                                    ScopeId::first(), // Root scope contains imports and top-level types
                                    interned_name,
                                )
                            })
                            .filter(|s| s.kind.is_type())
                            .map(|s| (s.id, s.kind.clone()))
                    })
                    // For qualified names (e.g. "rayzor.Bytes"), also try looking up via
                    // the namespace resolver using package path + short name
                    .or_else(|| {
                        if name.contains('.') {
                            let parts: Vec<&str> = name.rsplitn(2, '.').collect();
                            if parts.len() == 2 {
                                let class_name = parts[0]; // "Bytes"
                                let package_str = parts[1]; // "rayzor"
                                let package_parts: Vec<InternedString> = package_str
                                    .split('.')
                                    .map(|p| self.context.intern_string(p))
                                    .collect();
                                let class_interned = self.context.intern_string(class_name);
                                let qp = crate::tast::namespace::QualifiedPath::new(
                                    package_parts,
                                    class_interned,
                                );
                                if let Some(sym_id) =
                                    self.context.namespace_resolver.lookup_symbol(&qp)
                                {
                                    if let Some(sym) = self.context.symbol_table.get_symbol(sym_id)
                                    {
                                        return Some((sym.id, sym.kind.clone()));
                                    }
                                }
                                // `pkg.Module.Name`: a sub-type registers under `pkg`
                                // alone, so retry with the module segment dropped.
                                let segments: Vec<&str> = name.split('.').collect();
                                if segments.len() >= 3 {
                                    let module = segments[segments.len() - 2];
                                    if module.chars().next().map_or(false, |c| c.is_uppercase()) {
                                        let pkg: Vec<InternedString> = segments
                                            [..segments.len() - 2]
                                            .iter()
                                            .map(|p| self.context.intern_string(p))
                                            .collect();
                                        let qp = crate::tast::namespace::QualifiedPath::new(
                                            pkg,
                                            class_interned,
                                        );
                                        if let Some(sym_id) =
                                            self.context.namespace_resolver.lookup_symbol(&qp)
                                        {
                                            if let Some(sym) =
                                                self.context.symbol_table.get_symbol(sym_id)
                                            {
                                                return Some((sym.id, sym.kind.clone()));
                                            }
                                        }
                                    }
                                }
                                // Also try short name lookup in root scope
                                if let Some(sym) = self
                                    .context
                                    .symbol_table
                                    .lookup_symbol(ScopeId::first(), class_interned)
                                    .filter(|sym| sym.kind.is_type() && self.may_target(sym.id))
                                {
                                    // Verify the symbol's qualified name matches
                                    if let Some(qn) = sym.qualified_name {
                                        if let Some(qn_str) = self.context.string_interner.get(qn) {
                                            if qn_str == name {
                                                return Some((sym.id, sym.kind.clone()));
                                            }
                                        }
                                    }
                                    // If no qualified name set, accept it as a match
                                    // (extern classes may not have qualified names set)
                                    return Some((sym.id, sym.kind.clone()));
                                }
                            }
                            None
                        } else {
                            None
                        }
                    });

                // A name another file imported gives way to this package's own type.
                let symbol_info = match symbol_info {
                    Some((id, _))
                        if !own_found
                            && path.package.is_empty()
                            && self.foreign_type_shadowed(interned_name, id) =>
                    {
                        package_symbol.or_else(|| {
                            let sym = self.same_package_type_placeholder(&name)?;
                            let kind = self.context.symbol_table.get_symbol(sym)?.kind;
                            Some((sym, kind))
                        })
                    }
                    other => other,
                };
                // A generic type of a module not lowered yet cannot wait as a
                // placeholder: its arguments would be lost. It takes the
                // symbol an import would mint, which its declaration reuses.
                let symbol_info = match symbol_info {
                    None if !params.is_empty() => {
                        self.forward_generic_symbol(path, &name).and_then(|sym| {
                            let kind = self.context.symbol_table.get_symbol(sym)?.kind;
                            Some((sym, kind))
                        })
                    }
                    other => other,
                };
                if std::env::var_os("RAYZOR_SYM_DEBUG").is_some() && name.contains('.') {
                    eprintln!("[sym] type-path {name} -> {symbol_info:?}");
                }
                if let Some((symbol_id, symbol_kind)) = symbol_info {
                    if let Some(instance) = self.generic_class_annotation(symbol_id, params)? {
                        return Ok(instance);
                    }
                    if let Some(built) = self.generic_build_type(symbol_id, params, None, *span)? {
                        let Some(built) = built else {
                            use crate::macro_system::context_api::MacroTyper;
                            let id = super::macro_defer::DeferredMacroTyper {
                                lowering: self,
                                receiver: None,
                                expected: None,
                                inferred: None,
                            }
                            .fresh_monomorph();
                            self.generic_build_monomorphs.insert(id);
                            return Ok(id);
                        };
                        if !self.generic_build_resolving.insert(symbol_id) {
                            return Err(LoweringError::SemanticError {
                                message: format!("recursive generic build result for '{name}'"),
                                location: self.context.create_location_from_span(*span),
                            });
                        }
                        let result = self.lower_type(&built);
                        self.generic_build_resolving.remove(&symbol_id);
                        return result;
                    }
                    // Process type arguments if present (now the symbol borrow is dropped)
                    let mut type_arg_ids = if !params.is_empty() {
                        let mut result = Vec::new();
                        for arg in params {
                            result.push(self.lower_type(arg)?);
                        }
                        result
                    } else {
                        Vec::new()
                    };
                    // Trailing arguments left out take the declared defaults:
                    // `Foo` names `Foo<String>` for `class Foo<T = String>`.
                    if matches!(symbol_kind, crate::tast::SymbolKind::Class)
                        && let Some(defaults) = self
                            .context
                            .symbol_table
                            .get_class_type_param_defaults(symbol_id)
                    {
                        for default in defaults.iter().skip(type_arg_ids.len()) {
                            match default {
                                Some(ty) => type_arg_ids.push(*ty),
                                None => break,
                            }
                        }
                    }

                    // Create appropriate type based on symbol kind
                    match symbol_kind {
                        crate::tast::SymbolKind::Class => {
                            // `@:multiType` resolution when `Map` resolved to a
                            // stale `Class` placeholder. The root `Map.hx`
                            // typedef (`typedef Map<K,V> = haxe.ds.Map<K,V>`)
                            // is pre-registered as a `SymbolKind::Class`
                            // placeholder, and that kind is never upgraded to
                            // `TypeAlias` once its body is lowered. When a user
                            // module is compiled BEFORE `haxe/ds/Map.hx` (the
                            // case for cross-module imports), the only `Map`
                            // symbol visible is this Class placeholder, so the
                            // TypeAlias / Abstract multiType arms below are
                            // never reached and a `Map<K,V>` field annotation
                            // keeps the abstract type. Every `get`/`set` then
                            // dispatches to the default `BalancedTree`
                            // implementer (which fails to monomorphize
                            // cross-module → trap stub → SIGILL). Resolve the
                            // multiType here too so the field/param/return type
                            // becomes the concrete container regardless of the
                            // symbol's (possibly stale) kind or compile order.
                            if !self.preserve_macro_multitype
                                && path.name == "Map"
                                && (path.package.is_empty()
                                    || path.package == vec!["haxe".to_string(), "ds".to_string()])
                                && type_arg_ids.len() == 2
                            {
                                if let Some(resolved) =
                                    self.resolve_multitype_map_to_concrete(&type_arg_ids)
                                {
                                    return Ok(resolved);
                                }
                                if let Some(imap) =
                                    self.multitype_map_underlying_imap(&type_arg_ids)
                                {
                                    return Ok(imap);
                                }
                            }
                            let declared_target = {
                                let tt = self.context.type_table.borrow();
                                tt.types_for_symbol(symbol_id).and_then(|ts| {
                                    ts.iter().find_map(|t| match &tt.get(*t)?.kind {
                                        crate::tast::core::TypeKind::TypeAlias {
                                            target_type,
                                            ..
                                        } => Some(*target_type),
                                        _ => None,
                                    })
                                })
                            };
                            // A typedef of a `@:generic` template names the
                            // specialisation its arguments select.
                            if let Some(target) = declared_target
                                && let Some(instance) =
                                    self.generic_alias_target(symbol_id, target, &type_arg_ids)?
                            {
                                return Ok(instance);
                            }
                            // A typedef of an array (`NativeRest<T> = Array<T>`),
                            // of an extern class (`VectorData<T> = rayzor.Vec<T>`)
                            // or of an abstract (`V<T> = haxe.ds.Vector<T>`) is
                            // its target with this use's arguments, so its
                            // methods and constructor are the target's; other
                            // typedefs keep the class kind their values are
                            // laid out with.
                            let alias_target = {
                                let tt = self.context.type_table.borrow();
                                declared_target.filter(|target| {
                                    match tt.get(*target).map(|t| &t.kind) {
                                        Some(crate::tast::core::TypeKind::Array { .. })
                                        | Some(crate::tast::core::TypeKind::Abstract { .. }) => {
                                            true
                                        }
                                        Some(crate::tast::core::TypeKind::Class {
                                            symbol_id: target_sym,
                                            ..
                                        }) => self
                                            .context
                                            .symbol_table
                                            .get_symbol(*target_sym)
                                            .is_some_and(|s| {
                                                s.flags.contains(
                                                    crate::tast::symbols::SymbolFlags::EXTERN,
                                                )
                                            }),
                                        _ => false,
                                    }
                                })
                            };
                            if let Some(target_type) = alias_target {
                                // The declaration's target names its own
                                // parameters; this use binds them.
                                let bindings = self.alias_bindings(symbol_id, &type_arg_ids);
                                let target_type =
                                    self.substitute_alias_args(target_type, &bindings);
                                return Ok(self.context.type_table.borrow_mut().create_type(
                                    crate::tast::core::TypeKind::TypeAlias {
                                        symbol_id,
                                        target_type,
                                        type_args: type_arg_ids,
                                    },
                                ));
                            }
                            // Check if this class already has a type from pre-registration
                            if let Some(symbol) = self.context.symbol_table.get_symbol(symbol_id) {
                                if symbol.type_id.is_valid() && type_arg_ids.is_empty() {
                                    // Use the existing type from pre-registration
                                    return Ok(symbol.type_id);
                                }
                            }
                            Ok(self
                                .context
                                .type_table
                                .borrow_mut()
                                .create_class_type(symbol_id, type_arg_ids))
                        }
                        crate::tast::SymbolKind::Interface => {
                            // Check if this interface already has a type from pre-registration
                            if let Some(symbol) = self.context.symbol_table.get_symbol(symbol_id) {
                                if symbol.type_id.is_valid() && type_arg_ids.is_empty() {
                                    // Use the existing type from pre-registration
                                    return Ok(symbol.type_id);
                                }
                            }
                            Ok(self
                                .context
                                .type_table
                                .borrow_mut()
                                .create_interface_type(symbol_id, type_arg_ids))
                        }
                        crate::tast::SymbolKind::Enum => Ok(self
                            .context
                            .type_table
                            .borrow_mut()
                            .create_enum_type(symbol_id, type_arg_ids)),
                        crate::tast::SymbolKind::TypeAlias => {
                            // `@:multiType` resolution through a typedef. The
                            // standard library exposes `Map` two ways:
                            //   - `haxe.ds.Map<K, V>` — the `@:multiType`
                            //     abstract, resolved in the Abstract arm below.
                            //   - `Map<K, V> = haxe.ds.Map<K, V>` — a typedef
                            //     in the root `Map.hx`.
                            // Same-module the bare `Map` binds to the abstract;
                            // cross-module it binds to the typedef and lands
                            // HERE. Without resolving the multiType through the
                            // alias, the field/return/param keeps an abstract
                            // `Map` type, every member call (`get`/`set`)
                            // dispatches to the default `BalancedTree`
                            // implementer (which fails to monomorphize
                            // cross-module → trap stub → SIGILL), and the
                            // construction never routes through `StringMap`.
                            if !self.preserve_macro_multitype
                                && path.name == "Map"
                                && (path.package.is_empty()
                                    || path.package == vec!["haxe".to_string(), "ds".to_string()])
                                && type_arg_ids.len() == 2
                            {
                                if let Some(resolved) =
                                    self.resolve_multitype_map_to_concrete(&type_arg_ids)
                                {
                                    return Ok(resolved);
                                }
                                if let Some(imap) =
                                    self.multitype_map_underlying_imap(&type_arg_ids)
                                {
                                    return Ok(imap);
                                }
                            }
                            // For type aliases, we need to get the target type
                            let target_type = type_resolution::resolve_type_alias(
                                self.context.type_table,
                                self.context.symbol_table,
                                symbol_id,
                            );
                            if let Some(instance) =
                                self.generic_alias_target(symbol_id, target_type, &type_arg_ids)?
                            {
                                return Ok(instance);
                            }
                            Ok(self.context.type_table.borrow_mut().create_type(
                                crate::tast::core::TypeKind::TypeAlias {
                                    symbol_id,
                                    target_type,
                                    type_args: type_arg_ids,
                                },
                            ))
                        }
                        crate::tast::SymbolKind::Abstract => {
                            // `@:multiType` resolution at type-annotation level.
                            // `Map<K, V>` is the only multiType abstract today;
                            // declaring `var foo:Map<String, V>` (as a local, a
                            // field, a parameter, or a return) must immediately
                            // resolve to the concrete container per K so that
                            // every downstream operation (construction,
                            // dispatch, field load/store) sees the same type.
                            // Resolving only at the New site, as the previous
                            // fix did, fixed construction but left dispatch
                            // through Map-typed fields silently broken — the
                            // MIR lowerer ended up elided the call entirely.
                            if !self.preserve_macro_multitype
                                && path.name == "Map"
                                && (path.package.is_empty()
                                    || path.package == vec!["haxe".to_string(), "ds".to_string()])
                                && type_arg_ids.len() == 2
                            {
                                if let Some(resolved) =
                                    self.resolve_multitype_map_to_concrete(&type_arg_ids)
                                {
                                    return Ok(resolved);
                                }
                                if let Some(imap) =
                                    self.multitype_map_underlying_imap(&type_arg_ids)
                                {
                                    return Ok(imap);
                                }
                            }
                            // Reuse the type the declaration interned, which
                            // carries the underlying. Building a fresh one here
                            // discards it at every annotation site, and a
                            // missing underlying lowers to a 32-bit slot -- so
                            // a static of an abstract over any reference type
                            // gets half a pointer and faults on first use, and
                            // one over Float loses everything after the point.
                            // Mirrors the Class and Interface arms above.
                            if let Some(symbol) = self.context.symbol_table.get_symbol(symbol_id) {
                                if symbol.type_id.is_valid() && type_arg_ids.is_empty() {
                                    // An abstract over Dynamic is the exception.
                                    // Dynamic is pointer-shaped, but a scalar
                                    // assigned into one is not boxed on the way
                                    // in, so honouring the underlying here hands
                                    // the backend a raw integer to dereference.
                                    // Leave those on the old representation until
                                    // that assignment boxes.
                                    let over_dynamic = {
                                        let tt = self.context.type_table.borrow();
                                        tt.get(symbol.type_id)
                                            .and_then(|ti| match &ti.kind {
                                                crate::tast::core::TypeKind::Abstract {
                                                    underlying: Some(u),
                                                    ..
                                                } => tt.get(*u).map(|u| {
                                                    matches!(
                                                        u.kind,
                                                        crate::tast::core::TypeKind::Dynamic
                                                    )
                                                }),
                                                _ => None,
                                            })
                                            .unwrap_or(false)
                                    };
                                    if !over_dynamic {
                                        return Ok(symbol.type_id);
                                    }
                                }
                            }
                            Ok(self.context.type_table.borrow_mut().create_type(
                                crate::tast::core::TypeKind::Abstract {
                                    symbol_id,
                                    underlying: None,
                                    type_args: type_arg_ids,
                                },
                            ))
                        }
                        _ => {
                            // For other symbol kinds, return dynamic type
                            Ok(self.context.type_table.borrow().dynamic_type())
                        }
                    }
                } else {
                    // Symbol not found, this might be a forward reference
                    // Create a placeholder type and defer resolution
                    let deferred_name = self.module_subtype_path(path).unwrap_or(name);
                    let placeholder_type = self.context.type_table.borrow_mut().create_type(
                        crate::tast::core::TypeKind::Placeholder {
                            name: self.context.intern_string(&deferred_name),
                        },
                    );

                    // Record this for later resolution
                    self.resolution_state
                        .deferred_resolutions
                        .push(DeferredTypeResolution {
                            type_name: deferred_name,
                            // An annotation can name a parameter its declaration has
                            // not yet pushed, so its unresolved names stay unreported.
                            location: self.context.create_location(),
                            type_params: params.iter().map(|_| "T".to_string()).collect(), // TODO: extract actual param names
                            target_type_id: placeholder_type,
                        });

                    Ok(placeholder_type)
                }
            }
            Type::Function { params, ret, .. } => {
                // In Haxe's arrow notation Void denotes an empty argument list.
                let params = if matches!(params.as_slice(), [Type::Path { path, params, .. }]
                    if path.name == "Void" && (path.package.is_empty() || path.package == ["StdTypes"])
                        && params.is_empty())
                {
                    &[][..]
                } else {
                    params.as_slice()
                };
                let param_types = params
                    .iter()
                    .map(|param| self.lower_type(param))
                    .collect::<Result<Vec<_>, _>>()?;
                let labels = params
                    .iter()
                    .map(|param| self.function_arg_label(param))
                    .collect();

                let return_type_id = self.lower_type(ret)?;

                // Create function type with default effects. `is_send = true`
                // is the right default here — this branch builds a function
                // type from a declaration (no capture analysis available),
                // and bare function declarations are Send-by-default.
                let effects = crate::tast::core::FunctionEffects {
                    can_throw: false,
                    is_async: false,
                    is_pure: false,
                    memory_effects: crate::tast::core::MemoryEffects::None,
                    is_send: true,
                };

                Ok(self
                    .context
                    .type_table
                    .borrow_mut()
                    .create_labelled_function_type(param_types, return_type_id, effects, labels))
            }
            Type::Anonymous { fields, .. } => {
                // Create proper anonymous type with fields
                let mut anonymous_fields = Vec::new();
                for field in fields {
                    let mut field_type_id = self.lower_type(&field.type_hint)?;
                    // `?n:Int` is `Null<Int>`: a scalar's zero is a value, not absence.
                    // So is an abstract over one, and `Single`.
                    let scalar = |kind: Option<&TypeKind>| {
                        matches!(kind, Some(TypeKind::Int | TypeKind::Float | TypeKind::Bool))
                    };
                    let optional_scalar = {
                        let table = self.context.type_table.borrow();
                        let resolved = Self::resolve_alias_chain(&table, field_type_id);
                        match table.get(resolved).map(|t| &t.kind) {
                            kind if scalar(kind) => true,
                            Some(TypeKind::Abstract {
                                symbol_id,
                                underlying,
                                ..
                            }) => {
                                underlying.is_some_and(|u| scalar(table.get(u).map(|t| &t.kind)))
                                    || self
                                        .context
                                        .symbol_table
                                        .get_symbol(*symbol_id)
                                        .is_some_and(|s| {
                                            crate::tast::core::is_haxe_std_type(
                                                s,
                                                self.context.string_interner,
                                                &["Single"],
                                            )
                                        })
                            }
                            _ => false,
                        }
                    };
                    if field.optional && optional_scalar {
                        field_type_id = self
                            .context
                            .type_table
                            .borrow_mut()
                            .create_optional_type(field_type_id);
                    }
                    let field_name = self.context.intern_string(&field.name);
                    anonymous_fields.push(crate::tast::core::AnonymousField {
                        name: field_name,
                        type_id: field_type_id,
                        is_public: true, // Anonymous fields are typically public
                        optional: field.optional,

                        access: field.access.clone().into(),
                    });
                }

                Ok(self.context.type_table.borrow_mut().create_type(
                    crate::tast::core::TypeKind::Anonymous {
                        fields: anonymous_fields,
                    },
                ))
            }
            Type::Optional { inner, .. } => {
                let inner_type_id = self.lower_type(inner)?;
                Ok(self
                    .context
                    .type_table
                    .borrow_mut()
                    .create_optional_type(inner_type_id))
            }
            // Parentheses and argument names do not change the type.
            Type::Parenthesis { inner, .. } | Type::Named { inner, .. } => self.lower_type(inner),
            Type::Intersection { left, right, .. } => {
                let left_type_id = self.lower_type(left)?;
                let right_type_id = self.lower_type(right)?;

                // If both sides resolve to Anonymous types, merge their fields
                // into a single Anonymous type (right side wins on name conflicts)
                let merged = {
                    let type_table = self.context.type_table.borrow();
                    let left_resolved = Self::resolve_alias_chain(&type_table, left_type_id);
                    let right_resolved = Self::resolve_alias_chain(&type_table, right_type_id);
                    let left_anon = type_table.get(left_resolved).and_then(|t| {
                        if let TypeKind::Anonymous { fields } = &t.kind {
                            Some(fields.clone())
                        } else {
                            None
                        }
                    });
                    let right_anon = type_table.get(right_resolved).and_then(|t| {
                        if let TypeKind::Anonymous { fields } = &t.kind {
                            Some(fields.clone())
                        } else {
                            None
                        }
                    });
                    match (left_anon, right_anon) {
                        (Some(left_fields), Some(right_fields)) => {
                            // Merge: start with left fields, override/add right fields
                            let mut merged_fields = left_fields;
                            for rf in right_fields {
                                if let Some(existing) =
                                    merged_fields.iter_mut().find(|f| f.name == rf.name)
                                {
                                    *existing = rf;
                                } else {
                                    merged_fields.push(rf);
                                }
                            }
                            Some(merged_fields)
                        }
                        _ => None,
                    }
                };

                if let Some(merged_fields) = merged {
                    Ok(self
                        .context
                        .type_table
                        .borrow_mut()
                        .create_type(TypeKind::Anonymous {
                            fields: merged_fields,
                        }))
                } else {
                    Ok(self
                        .context
                        .type_table
                        .borrow_mut()
                        .create_type(TypeKind::Intersection {
                            types: vec![left_type_id, right_type_id],
                        }))
                }
            }
            Type::Wildcard { .. } => {
                // Wildcard types are used in type parameters, return Unknown type
                Ok(self.context.type_table.borrow().unknown_type())
            }
            // A `@:const` argument: the constant, kept by its spelling.
            Type::Const { value, .. } => {
                let Some(spelling) = constant_argument_spelling(value) else {
                    return Ok(self.context.type_table.borrow().unknown_type());
                };
                let value = self.context.intern_string(&spelling);
                Ok(self
                    .context
                    .type_table
                    .borrow_mut()
                    .create_type(crate::tast::core::TypeKind::ConstArgument { value }))
            }
        }
    }

    /// Where a deferred type reference is reported: its span in a user file.
    /// Elsewhere the location stays unknown, which marks the reference as one
    /// a lazily loaded stdlib file may leave for a later load to resolve.
    fn deferred_type_location(&self, span: Option<parser::Span>) -> SourceLocation {
        match span {
            Some(span) if self.user_file => self.context.create_location_from_span(span),
            _ => self.context.create_location(),
        }
    }

    pub(crate) fn resolve_type_path(
        &mut self,
        type_path: &parser::TypePath,
        span: Option<parser::Span>,
    ) -> LoweringResult<TypeId> {
        if let Some(sub) = &type_path.sub {
            let mut package = type_path.package.clone();
            package.push(type_path.name.clone());
            return self.resolve_type_path(
                &parser::TypePath {
                    package,
                    name: sub.clone(),
                    sub: None,
                },
                span,
            );
        }
        if let Some(bound) = self.generic_placeholder_type(type_path) {
            return Ok(bound);
        }
        let name_interned = self.context.string_interner.intern(&type_path.name);
        // A type the current module declares comes before any import.
        if type_path.package.is_empty()
            && type_path.sub.is_none()
            && self.current_module_types.contains(&type_path.name)
        {
            let own = match self.context.current_package {
                _ if let Some(own) = self.own_private_type(name_interned) => Some(own),
                Some(package) => self
                    .context
                    .namespace_resolver
                    .find_symbols_by_name(name_interned, package)
                    .first()
                    .map(|(_, symbol)| *symbol),
                None => self
                    .context
                    .namespace_resolver
                    .lookup_symbol(&super::namespace::QualifiedPath::simple(name_interned)),
            };
            if let Some(symbol) = own.and_then(|s| self.context.symbol_table.get_symbol(s)) {
                let (sym_id, type_id) = (symbol.id, symbol.type_id);
                return Ok(self.ensure_symbol_has_class_type(sym_id, type_id));
            }
        }
        // Then the import resolver — user imports take priority
        // over top-level stdlib builtins (Array, Map, etc.)
        // A qualified path names its own package; imports answer bare names.
        let candidates = if type_path.package.is_empty() {
            self.import_candidates(name_interned)
        } else {
            Vec::new()
        };

        if !candidates.is_empty() {
            // Use the first candidate (in a full implementation, we'd handle ambiguity)
            let qualified_path = &candidates[0];
            if let Some(symbol_id) = self
                .context
                .namespace_resolver
                .lookup_symbol(qualified_path)
            {
                if let Some(symbol) = self.context.symbol_table.get_symbol(symbol_id) {
                    let sym_id = symbol.id;
                    let type_id = symbol.type_id;
                    return Ok(self.ensure_symbol_has_class_type(sym_id, type_id));
                }
            }
        }

        // Only check top-level stdlib builtins when no import candidates exist.
        // This ensures user-defined classes with the same name as builtins (e.g., Map)
        // take priority when explicitly imported.
        if candidates.is_empty() && type_path.package.is_empty() && type_path.sub.is_none() {
            if let Some(builtin_type) = self.resolve_builtin_type(&type_path.name) {
                return Ok(builtin_type);
            }
        }

        // If not found through imports, try direct resolution
        let qualified_path = if type_path.package.is_empty() {
            // Try to find in current package first
            if let Some(current_package) = self.context.current_package {
                let package_segments = self
                    .context
                    .namespace_resolver
                    .find_symbols_by_name(name_interned, current_package);
                if let Some((_, symbol_id)) = package_segments.first() {
                    if let Some(symbol) = self.context.symbol_table.get_symbol(*symbol_id) {
                        let sym_id = symbol.id;
                        let type_id = symbol.type_id;
                        return Ok(self.ensure_symbol_has_class_type(sym_id, type_id));
                    }
                }
            }

            // Otherwise, treat as a simple name
            super::namespace::QualifiedPath::simple(name_interned)
        } else {
            // Create a qualified path from the package
            let package_path: Vec<_> = type_path
                .package
                .iter()
                .map(|s| self.context.string_interner.intern(s))
                .collect();
            super::namespace::QualifiedPath::new(package_path, name_interned)
        };

        // Try to resolve from namespace
        if let Some(symbol_id) = self
            .context
            .namespace_resolver
            .lookup_symbol(&qualified_path)
        {
            if let Some(symbol) = self.context.symbol_table.get_symbol(symbol_id) {
                let sym_id = symbol.id;
                let type_id = symbol.type_id;
                return Ok(self.ensure_symbol_has_class_type(sym_id, type_id));
            }
        }

        // Construct the full path for fallback
        let full_path = if type_path.package.is_empty() {
            type_path.name.clone()
        } else {
            format!("{}.{}", type_path.package.join("."), type_path.name)
        };

        // Try to resolve from symbol table (legacy path)
        let interned_name = self.context.intern_string(&full_path);

        if let Some(symbol) = self.context.symbol_table.lookup_symbol(
            ScopeId::first(), // Look in root scope for type definitions
            interned_name,
        ) {
            let sym_id = symbol.id;
            let type_id = symbol.type_id;
            return Ok(self.ensure_symbol_has_class_type(sym_id, type_id));
        }

        // For qualified names (e.g., "haxe.ds.IntMap"), also try the simple name
        // in root scope. Extern classes loaded via load_imports_efficiently may be
        // registered under their simple name, not the fully qualified path. A
        // symbol whose qualified name is another type's is not this one: in
        // `b.Label`, the root `Label` may be `a.Label`.
        if !type_path.package.is_empty() {
            let package_qualified = type_path
                .package
                .first()
                .is_some_and(|head| head.starts_with(char::is_lowercase));
            if let Some(symbol) = self
                .context
                .symbol_table
                .lookup_symbol(ScopeId::first(), name_interned)
                .filter(|symbol| self.may_target(symbol.id))
                // An enum constructor or a function of the same name is not the type.
                .filter(|symbol| symbol.kind.is_type())
                .filter(|symbol| {
                    // Only a path through a package (`b.Label`) names its owner;
                    // one through an imported module (`Hv.HCol`) does not.
                    !package_qualified
                        || symbol
                            .qualified_name
                            .and_then(|q| self.context.string_interner.get(q))
                            .is_none_or(|q| same_type_path(q, &full_path))
                })
            {
                let sym_id = symbol.id;
                let type_id = symbol.type_id;
                return Ok(self.ensure_symbol_has_class_type(sym_id, type_id));
            }
        }

        // A type parameter (`new C()` under `@:generic`) resolves at
        // specialisation, so it is never reported here.
        let span = span.filter(|_| {
            !(type_path.package.is_empty()
                && self.context.resolve_type_parameter(name_interned).is_some())
        });

        // Type not found - create a placeholder and defer resolution
        let placeholder_type = self
            .context
            .type_table
            .borrow_mut()
            .create_type(crate::tast::core::TypeKind::Unknown);

        // Add to deferred resolutions for later processing
        let deferred_name = self
            .module_subtype_path(type_path)
            .unwrap_or_else(|| full_path.clone());
        self.resolution_state
            .deferred_resolutions
            .push(DeferredTypeResolution {
                type_name: deferred_name,
                target_type_id: placeholder_type,
                location: self.deferred_type_location(span),
                type_params: Vec::new(), // For constructor calls, we don't need type params here
            });

        Ok(placeholder_type)
    }

    /// The path of the type `Module.Type` names, which the module declares in
    /// its own package: the one an import of the module gives, else this file's.
    fn module_subtype_path(&mut self, type_path: &parser::TypePath) -> Option<String> {
        let [module] = type_path.package.as_slice() else {
            return None;
        };
        if !module.starts_with(|c: char| c.is_ascii_uppercase()) {
            return None;
        }
        let module = self.context.string_interner.intern(module);
        let package = match self.import_candidates(module).first() {
            Some(candidate) => candidate.package.clone(),
            None => {
                let current = self.context.current_package?;
                self.context
                    .namespace_resolver
                    .get_package(current)?
                    .full_path
                    .clone()
            }
        };
        let mut path: Vec<&str> = package
            .iter()
            .filter_map(|segment| self.context.string_interner.get(*segment))
            .collect();
        path.push(&type_path.name);
        Some(path.join("."))
    }

    /// The symbol a forward-referenced type name names, once it is declared.
    fn deferred_type_symbol(&mut self, type_name: &str) -> Option<crate::tast::SymbolId> {
        let parts: Vec<&str> = type_name.split('.').collect();
        if parts.len() > 1 {
            // Qualified name like "haxe.iterators.ArrayIterator"
            let (package_parts, name) = parts.split_at(parts.len() - 1);
            let package: Vec<InternedString> = package_parts
                .iter()
                .map(|s| self.context.intern_string(s))
                .collect();
            let name = self.context.intern_string(name[0]);
            let qualified_path = crate::tast::namespace::QualifiedPath::new(package, name);
            // First try namespace resolver for qualified path lookup
            if let Some(symbol_id) = self
                .context
                .namespace_resolver
                .lookup_symbol(&qualified_path)
            {
                return self
                    .context
                    .symbol_table
                    .get_symbol(symbol_id)
                    .map(|symbol| symbol.id);
            }
        }
        // A simple name is first a type of the current package.
        let interned_name = self.context.intern_string(type_name);
        if parts.len() == 1
            && let Some(package) = self.context.current_package
            && let Some((_, symbol)) = self
                .context
                .namespace_resolver
                .find_symbols_by_name(interned_name, package)
                .first()
        {
            return Some(*symbol);
        }
        // Namespace lookup failed (or a simple name): the root scope.
        self.context
            .symbol_table
            .lookup_symbol(ScopeId::first(), interned_name)
            .map(|symbol| symbol.id)
    }

    /// The type a forward reference to `symbol` stands for, when `symbol` is a type.
    fn deferred_symbol_type(&mut self, symbol_id: crate::tast::SymbolId) -> Option<TypeId> {
        let symbol = self.context.symbol_table.get_symbol(symbol_id)?;
        let (kind, declared) = (symbol.kind.clone(), symbol.type_id);
        let mut types = self.context.type_table.borrow_mut();
        Some(match kind {
            crate::tast::SymbolKind::Class => types.create_class_type(symbol_id, Vec::new()),
            crate::tast::SymbolKind::Interface => {
                types.create_interface_type(symbol_id, Vec::new())
            }
            crate::tast::SymbolKind::Enum => types.create_enum_type(symbol_id, Vec::new()),
            crate::tast::SymbolKind::Abstract => {
                types.create_type(crate::tast::core::TypeKind::Abstract {
                    symbol_id,
                    underlying: None,
                    type_args: Vec::new(),
                })
            }
            // A typedef's own type carries its target.
            crate::tast::SymbolKind::TypeAlias if declared.is_valid() => declared,
            crate::tast::SymbolKind::TypeAlias => {
                let target_type = types.dynamic_type();
                types.create_type(crate::tast::core::TypeKind::TypeAlias {
                    symbol_id,
                    target_type,
                    type_args: Vec::new(),
                })
            }
            _ => return None,
        })
    }

    /// Resolve deferred type references (second pass)
    pub(crate) fn resolve_deferred_types(&mut self) -> LoweringResult<()> {
        // A forward reference an earlier file left open may be declared by now.
        let pending = self
            .context
            .type_table
            .borrow_mut()
            .take_pending_placeholders();
        let mut still_pending = Vec::new();
        for (name, placeholder) in pending {
            match self
                .deferred_type_symbol(&name)
                .and_then(|symbol| self.deferred_symbol_type(symbol))
            {
                Some(target) => self
                    .context
                    .type_table
                    .borrow_mut()
                    .resolve_placeholder(placeholder, target),
                None => still_pending.push((name, placeholder)),
            }
        }
        self.context
            .type_table
            .borrow_mut()
            .restore_pending_placeholders(still_pending);

        let deferred = std::mem::take(&mut self.resolution_state.deferred_resolutions);

        for deferred_type in deferred {
            // Try to resolve the type now that all declarations have been processed
            let symbol = self.deferred_type_symbol(&deferred_type.type_name);
            if let Some(symbol) = symbol {
                // A name that is not a type stays as it was.
                let Some(resolved_type) = self.deferred_symbol_type(symbol) else {
                    continue;
                };
                // Record the mapping from placeholder to resolved type
                self.resolution_state
                    .placeholder_to_real
                    .insert(deferred_type.target_type_id, resolved_type);
                // A reference to a generic type names an instantiation the
                // placeholder does not carry, so only plain names are redirected.
                if deferred_type.type_params.is_empty() {
                    self.context
                        .type_table
                        .borrow_mut()
                        .resolve_placeholder(deferred_type.target_type_id, resolved_type);
                }
            } else {
                // Still unresolved - only report errors for user-authored types.
                // Internal/synthetic stdlib references (file_id = u32::MAX) are
                // from lazy-loaded stdlib files whose transitive dependencies
                // may not be loaded yet. These are not user errors. A qualified
                // name in a user file, such as one a macro wrote, names a module
                // the driver can load before it retries.
                let is_internal = deferred_type.location.file_id == u32::MAX
                    && deferred_type.location.byte_offset == 0;
                let loadable = self.user_file && deferred_type.type_name.contains('.');
                // A qualified name another module declares later is resolved then.
                // A simple name is one of this package's types, as an interface's
                // signatures name a typedef of their module before it is lowered.
                if deferred_type.type_params.is_empty() {
                    let qualified = if deferred_type.type_name.contains('.') {
                        Some(deferred_type.type_name.clone())
                    } else {
                        self.context
                            .current_package
                            .and_then(|package| {
                                self.context.namespace_resolver.get_package(package)
                            })
                            .filter(|package| !package.full_path.is_empty())
                            .map(|package| {
                                package
                                    .full_path
                                    .iter()
                                    .filter_map(|part| self.context.string_interner.get(*part))
                                    .chain(std::iter::once(deferred_type.type_name.as_str()))
                                    .collect::<Vec<_>>()
                                    .join(".")
                            })
                    };
                    if let Some(qualified) = qualified {
                        self.context
                            .type_table
                            .borrow_mut()
                            .defer_placeholder(qualified, deferred_type.target_type_id);
                    }
                }
                if !is_internal || loadable {
                    self.context.errors.push(LoweringError::UnresolvedType {
                        type_name: deferred_type.type_name,
                        location: deferred_type.location,
                    });
                }
                // Continue processing other deferred types
            }
        }

        Ok(())
    }
}

mod generics;
mod predicates;

/// Whether two dotted paths name one type, with or without the module segment
/// of a sub-type (`pack.Module.Type` is `pack.Type`).
fn same_type_path(a: &str, b: &str) -> bool {
    fn without_module(path: &str) -> String {
        let parts: Vec<&str> = path.split('.').collect();
        match parts.as_slice() {
            [pack @ .., module, name] if module.starts_with(char::is_uppercase) => pack
                .iter()
                .chain(std::iter::once(name))
                .copied()
                .collect::<Vec<_>>()
                .join("."),
            _ => path.to_string(),
        }
    }
    a == b || without_module(a) == without_module(b)
}
