//! Symbol and type resolution.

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

impl<'a> AstLowering<'a> {
    /// A static member reached through a value of an abstract, not the abstract.
    pub(crate) fn static_through_abstract_instance(
        &self,
        receiver: &TypedExpression,
        member: SymbolId,
    ) -> bool {
        !matches!(receiver.kind, TypedExpressionKind::This { .. })
            && self.class_value_owner(receiver).is_none()
            && self.abstract_symbol_of(receiver.expr_type).is_some()
            && self
                .context
                .symbol_table
                .get_symbol(member)
                .is_some_and(|s| s.is_static())
    }

    pub(crate) fn class_value_owner(&self, expression: &TypedExpression) -> Option<SymbolId> {
        match &expression.kind {
            TypedExpressionKind::Variable { symbol_id } => {
                let symbol = self.context.symbol_table.get_symbol(*symbol_id)?;
                if matches!(
                    symbol.kind,
                    SymbolKind::Class | SymbolKind::Abstract | SymbolKind::TypeAlias
                ) {
                    Some(
                        self.resolve_type_to_class_symbol(expression.expr_type)
                            .unwrap_or(*symbol_id),
                    )
                } else {
                    self.class_value_bindings.get(symbol_id).copied()
                }
            }
            TypedExpressionKind::Cast { expression, .. }
            | TypedExpressionKind::Meta { expression, .. } => self.class_value_owner(expression),
            _ => None,
        }
    }

    /// Resolve a TypeId through TypeAlias chains to find the underlying type.
    pub(crate) fn resolve_alias_chain(type_table: &TypeTable, type_id: TypeId) -> TypeId {
        let mut current = type_id;
        for _ in 0..10 {
            match type_table.get(current).map(|t| &t.kind) {
                Some(TypeKind::TypeAlias { target_type, .. }) => current = *target_type,
                _ => break,
            }
        }
        current
    }

    /// The parameter types of field `name` of structure `ty`, when it is a
    /// function type.
    pub(crate) fn expected_field_params(&self, ty: TypeId, name: &str) -> Option<Vec<TypeId>> {
        let ty = self.placeholder_typedef(ty).unwrap_or(ty);
        let tt = self.context.type_table.borrow();
        let unwrap = |t: TypeId| {
            let mut t = Self::resolve_alias_chain(&tt, t);
            if let Some(TypeKind::Optional { inner_type }) = tt.get(t).map(|i| &i.kind) {
                t = Self::resolve_alias_chain(&tt, *inner_type);
            }
            t
        };
        let Some(TypeKind::Anonymous { fields }) = tt.get(unwrap(ty)).map(|t| &t.kind) else {
            return None;
        };
        let field = fields
            .iter()
            .find(|f| self.context.string_interner.get(f.name) == Some(name))?;
        match tt.get(unwrap(field.type_id)).map(|t| &t.kind) {
            Some(TypeKind::Function { params, .. }) => Some(params.clone()),
            _ => None,
        }
    }

    /// The typedef a forward-referenced placeholder names, when every typedef
    /// of that name is the same declaration (a retried file registers again).
    fn placeholder_typedef(&self, ty: TypeId) -> Option<TypeId> {
        let name = match self.context.type_table.borrow().get(ty).map(|t| &t.kind) {
            Some(TypeKind::Placeholder { name }) => *name,
            _ => return None,
        };
        let tt = self.context.type_table.borrow();
        let matches = self.context.symbol_table.find_symbols_named(name, |s| {
            s.name == name
                && matches!(
                    tt.get(s.type_id).map(|t| &t.kind),
                    Some(TypeKind::TypeAlias { .. })
                )
        });
        let latest = matches.iter().max_by_key(|s| s.id)?;
        matches
            .iter()
            .all(|s| s.qualified_name == latest.qualified_name)
            .then_some(latest.type_id)
    }

    /// Find the parent enum symbol for an enum constructor
    pub(crate) fn find_parent_enum_for_constructor(
        &self,
        constructor_symbol: SymbolId,
    ) -> Option<SymbolId> {
        self.context
            .symbol_table
            .find_parent_enum_for_constructor(constructor_symbol)
    }

    /// Resolve a symbol by walking up the scope hierarchy
    pub(crate) fn resolve_symbol_in_scope_hierarchy(
        &self,
        name: InternedString,
    ) -> Option<SymbolId> {
        let mut current_scope = self.context.current_scope;

        // A local always wins; anything else found up the scope chain is only a
        // fallback, because the class's own and inherited members come first.
        // Without that order a bare `eq(...)` inside a `unit.Test` subclass
        // bound to `haxe.Int64.eq` -- a namesake visible further up -- and the
        // call carried that method's types from then on.
        let mut outer_match: Option<SymbolId> = None;
        let mut outer_in_root = false;

        loop {
            // Check if symbol exists in current scope
            if let Some(symbol) = self.context.symbol_table.lookup_symbol(current_scope, name) {
                if matches!(
                    symbol.kind,
                    crate::tast::symbols::SymbolKind::Variable
                        | crate::tast::symbols::SymbolKind::Parameter
                ) {
                    return Some(symbol.id);
                }
                if outer_match.is_none() {
                    outer_match = Some(symbol.id);
                    outer_in_root = current_scope == ScopeId::first();
                }
            }

            // Get parent scope
            if let Some(scope) = self.context.scope_tree.get_scope(current_scope) {
                if let Some(parent_id) = scope.parent_id {
                    current_scope = parent_id;
                } else {
                    // No parent scope
                    break;
                }
            } else {
                // Invalid scope
                break;
            }
        }
        // Enum-abstract values sit in the root scope for every module; only
        // the files that can name them bare see them there.
        if outer_in_root
            && let Some(found) = outer_match
            && self.enum_abstract_value_hidden(found)
        {
            outer_match = None;
            outer_in_root = false;
        }

        // Check if the symbol is a field of the current class (implicit this access)
        if let Some(class_symbol) = self.context.class_context_stack.last() {
            if let Some(field_list) = self.class_fields.get(class_symbol) {
                for (field_name, field_symbol, _is_static) in field_list {
                    if *field_name == name
                        && self
                            .context
                            .symbol_table
                            .get_symbol(*field_symbol)
                            .is_some_and(|s| s.kind != crate::tast::SymbolKind::Function)
                    {
                        return Some(*field_symbol);
                    }
                }
            }
        }

        // Check if the symbol is a method of the current class
        if let Some(class_symbol) = self.context.class_context_stack.last() {
            if let Some(methods) = self.class_methods.get(class_symbol) {
                for (method_name, method_symbol, _) in methods {
                    if *method_name == name {
                        return Some(*method_symbol);
                    }
                }
            }
        }

        // Inherited members. `class_fields`/`class_methods` above hold only what
        // this context lowered, so a parent from another module is absent from
        // both -- which is why a bare `eq(...)` inside `class T extends
        // unit.Test` failed to resolve while the same code with a same-module
        // parent worked. Each ancestor's members live in its own scope in the
        // shared symbol table, so walk the chain and look there.
        if let Some(class_symbol) = self.context.class_context_stack.last().copied() {
            if std::env::var("RAYZOR_INHERIT_DEBUG").is_ok() {
                eprintln!(
                    "[lookup] name={:?} class={:?} parent={:?} parent_scope_has={:?}",
                    self.context.string_interner.get(name),
                    class_symbol,
                    self.class_parents.get(&class_symbol),
                    self.class_parents.get(&class_symbol).and_then(|p| {
                        self.context.symbol_table.get_symbol(*p).map(|s| {
                            self.context
                                .symbol_table
                                .lookup_symbol(s.scope_id, name)
                                .is_some()
                        })
                    })
                );
            }
            let mut current = class_symbol;
            let mut seen: std::collections::BTreeSet<SymbolId> = std::collections::BTreeSet::new();
            seen.insert(current);
            while let Some(&parent) = self.class_parents.get(&current) {
                if !seen.insert(parent) {
                    break; // cyclic `extends`; the type checker reports it
                }
                if let Some(members) = self.class_methods.get(&parent) {
                    if let Some((_, sym, _)) = members.iter().find(|(n, _, _)| *n == name) {
                        return Some(*sym);
                    }
                }
                if let Some(members) = self.class_fields.get(&parent) {
                    if let Some((_, sym, _)) = members.iter().find(|(n, _, _)| *n == name) {
                        return Some(*sym);
                    }
                }
                // The declaration-level source of truth: the parent's own scope,
                // populated when ITS module registered its methods.
                if let Some(parent_scope) = self
                    .context
                    .symbol_table
                    .get_symbol(parent)
                    .map(|s| s.scope_id)
                {
                    if let Some(sym) = self.context.symbol_table.lookup_symbol(parent_scope, name) {
                        return Some(sym.id);
                    }
                }
                current = parent;
            }
        }

        // This module's private types, then its enum abstract values, come
        // before a namesake that only the root scope holds.
        if (outer_match.is_none() || outer_in_root)
            && let Some(own) = self.own_private_type(name)
        {
            return Some(own);
        }
        if outer_match.is_none() || outer_in_root {
            if let Some(&value) = self.module_enum_abstract_values.get(&name) {
                return Some(value);
            }
            if outer_match.is_none_or(|symbol| {
                self.context
                    .symbol_table
                    .get_symbol(symbol)
                    .is_some_and(|symbol| {
                        symbol.kind == crate::tast::SymbolKind::EnumVariant
                            || (matches!(
                                symbol.kind,
                                crate::tast::SymbolKind::Class
                                    | crate::tast::SymbolKind::Interface
                                    | crate::tast::SymbolKind::Enum
                                    | crate::tast::SymbolKind::Abstract
                                    | crate::tast::SymbolKind::TypeAlias
                            ) && symbol.package_id.is_some_and(|package| {
                                package != crate::tast::namespace::PackageId::root()
                                    && Some(package) != self.context.current_package
                            }))
                    })
            }) && let Some(&variant) = self.module_enum_variants.get(&name)
            {
                return Some(variant);
            }
        }

        // A namesake from an enclosing scope, now that the class hierarchy has
        // had its turn.
        if let Some(found) = outer_match {
            return self.prefer_package_type(name, found);
        }

        // Fallback: explicitly check the global root scope (ScopeId::first())
        // This is needed for symbols like enum variants that are registered globally
        // but may not be reachable through the current scope's parent chain
        // (e.g., imported enums from other packages)
        let root_scope = ScopeId::first();
        if current_scope != root_scope {
            if let Some(symbol) = self.context.symbol_table.lookup_symbol(root_scope, name)
                && !self.enum_abstract_value_hidden(symbol.id)
            {
                return self.prefer_package_type(name, symbol.id);
            }
        }

        None
    }

    /// The enum abstract `value` is a value of: a field typed as its abstract
    /// and declared in that abstract's scope.
    pub(crate) fn enum_abstract_value_owner(&self, value: SymbolId) -> Option<SymbolId> {
        use crate::tast::symbols::SymbolKind;
        let symbols = &self.context.symbol_table;
        let sym = symbols.get_symbol(value)?;
        if sym.kind != SymbolKind::Field {
            return None;
        }
        let owner = match self
            .context
            .type_table
            .borrow()
            .get(sym.type_id)
            .map(|t| &t.kind)
        {
            Some(TypeKind::Abstract { symbol_id, .. }) => *symbol_id,
            _ => return None,
        };
        let owner_sym = symbols.get_symbol(owner)?;
        (owner_sym.kind == SymbolKind::Abstract
            && self
                .context
                .scope_tree
                .get_scope(sym.scope_id)
                .and_then(|s| s.name)
                == Some(owner_sym.name))
        .then_some(owner)
    }

    /// True for a value of an enum abstract that the current file can not name
    /// bare: Haxe brings those in only from their own module, from inside the
    /// abstract, or through `import pkg.Abstract` / `import pkg.Abstract.*`.
    fn enum_abstract_value_hidden(&self, value: SymbolId) -> bool {
        let symbols = &self.context.symbol_table;
        let Some(sym) = symbols.get_symbol(value) else {
            return false;
        };
        let Some(owner) = self.enum_abstract_value_owner(value) else {
            return false;
        };
        let Some(owner_sym) = symbols.get_symbol(owner) else {
            return false;
        };
        if self.module_enum_abstract_values.get(&sym.name) == Some(&value)
            || self.context.class_context_stack.contains(&owner)
        {
            return false;
        }
        let interner = &self.context.string_interner;
        let Some(owner_name) = interner.get(owner_sym.name) else {
            return false;
        };
        let owner_fqn = owner_sym
            .qualified_name
            .and_then(|q| interner.get(q))
            .filter(|q| q.contains('.'))
            .map(str::to_string)
            .or_else(|| {
                let package = self
                    .context
                    .namespace_resolver
                    .get_package(owner_sym.package_id?)?;
                let mut parts: Vec<&str> = package
                    .full_path
                    .iter()
                    .filter_map(|p| interner.get(*p))
                    .collect();
                parts.push(owner_name);
                Some(parts.join("."))
            })
            .unwrap_or_else(|| owner_name.to_string());
        // `import pkg.Abstract`, `import pkg.Module` declaring it, or
        // `import pkg.Abstract.*`; a package wildcard does not bring values in.
        let imported = self.file_import_paths.iter().any(|(path, wildcard)| {
            *path == owner_fqn || (!*wildcard && format!("{path}.{owner_name}") == owner_fqn)
        });
        // Only a type the file does see by that name displaces the value: a
        // bare argument whose expected type is the abstract still reaches it.
        !imported && self.type_visible_as(sym.name)
    }

    /// A type the current file names `name`: imported, or of its own package.
    fn type_visible_as(&self, name: InternedString) -> bool {
        if self.file_imports.contains_key(&name) {
            return true;
        }
        let interner = &self.context.string_interner;
        let Some(name) = interner.get(name) else {
            return false;
        };
        let package = self
            .context
            .current_package
            .and_then(|p| self.context.namespace_resolver.get_package(p))
            .map(|p| {
                p.full_path
                    .iter()
                    .filter_map(|s| interner.get(*s))
                    .collect::<Vec<_>>()
                    .join(".")
            })
            .unwrap_or_default();
        let qualified = if package.is_empty() {
            name.to_string()
        } else {
            format!("{package}.{name}")
        };
        self.context
            .namespace_resolver
            .declared_kind(&qualified)
            .is_some()
    }

    /// `found`, a packaged type of another package that this packaged file
    /// does not import, stands where its own package declares a type named
    /// `name`: the root scope holds the names every other file imported.
    pub(crate) fn foreign_type_shadowed(&self, name: InternedString, found: SymbolId) -> bool {
        use crate::tast::symbols::SymbolKind;
        let interner = &self.context.string_interner;
        let Some(symbol) = self.context.symbol_table.get_symbol(found) else {
            return false;
        };
        if !matches!(
            symbol.kind,
            SymbolKind::Class
                | SymbolKind::Abstract
                | SymbolKind::Enum
                | SymbolKind::Interface
                | SymbolKind::TypeAlias
        ) || self.file_imports.contains_key(&name)
        {
            return false;
        }
        let Some((found_package, _)) = symbol
            .qualified_name
            .and_then(|q| interner.get(q))
            .and_then(|q| q.rsplit_once('.'))
        else {
            return false;
        };
        let own_package = self
            .context
            .current_package
            .and_then(|p| self.context.namespace_resolver.get_package(p))
            .map(|p| p.qualified_path(interner))
            .unwrap_or_default();
        if own_package.is_empty() || found_package == own_package {
            return false;
        }
        let imported = self.file_import_paths.iter().any(|(path, wildcard)| {
            let path = path.trim_end_matches(".*");
            if *wildcard {
                path == found_package
            } else {
                path.rsplit_once('.')
                    .is_some_and(|(p, _)| p == found_package)
            }
        });
        let Some(name) = interner.get(name) else {
            return false;
        };
        // A typedef there may alias `found` itself; it is not stood in for.
        !imported
            && self
                .context
                .namespace_resolver
                .declared_kind(&format!("{own_package}.{name}"))
                .is_some_and(|kind| kind != "typedef")
    }

    /// Module declarations, explicit imports and package siblings precede
    /// ambient types; None where the own package's type is not declared yet.
    fn prefer_package_type(&self, name: InternedString, found: SymbolId) -> Option<SymbolId> {
        use crate::tast::symbols::SymbolKind;
        let is_type = |k: SymbolKind| {
            matches!(
                k,
                SymbolKind::Class
                    | SymbolKind::Abstract
                    | SymbolKind::Enum
                    | SymbolKind::Interface
                    | SymbolKind::TypeAlias
            )
        };
        let pkg = self.context.current_package.unwrap_or(PackageId::root());
        let foreign_type = self
            .context
            .symbol_table
            .get_symbol(found)
            .is_some_and(|s| is_type(s.kind) && s.package_id.unwrap_or(PackageId::root()) != pkg);
        let declared_here = self
            .context
            .string_interner
            .get(name)
            .is_some_and(|n| self.current_module_types.contains(n));
        if !foreign_type {
            return Some(found);
        }
        if self.foreign_type_shadowed(name, found) {
            return self
                .context
                .namespace_resolver
                .find_symbols_by_name(name, pkg)
                .into_iter()
                .find(|(p, id)| {
                    *p == pkg
                        && self
                            .context
                            .symbol_table
                            .get_symbol(*id)
                            .is_some_and(|s| is_type(s.kind))
                })
                .map(|(_, id)| id);
        }
        let lookup_type = |path: &QualifiedPath| {
            self.context
                .namespace_resolver
                .lookup_symbol(path)
                .filter(|id| {
                    self.context
                        .symbol_table
                        .get_symbol(*id)
                        .is_some_and(|s| is_type(s.kind))
                })
        };
        if !declared_here {
            let mut scope = Some(self.context.current_scope);
            while let Some(current) = scope {
                for import in self
                    .context
                    .import_resolver
                    .get_imports(current)
                    .iter()
                    .rev()
                {
                    if !import.is_wildcard
                        && import.alias.unwrap_or(import.package_path.name) == name
                    {
                        return Some(lookup_type(&import.package_path).unwrap_or(found));
                    }
                    // `import pkg.Module` brings in every type the module declares.
                    if !import.is_wildcard && import.alias.is_none() {
                        let mut package = import.package_path.package.clone();
                        package.push(import.package_path.name);
                        if let Some(own) = lookup_type(&QualifiedPath { package, name }) {
                            return Some(own);
                        }
                    }
                }
                scope = self
                    .context
                    .scope_tree
                    .get_scope(current)
                    .and_then(|s| s.parent_id);
            }
        }
        self.context
            .namespace_resolver
            .find_symbols_by_name(name, pkg)
            .into_iter()
            .filter(|(p, _)| *p == pkg)
            .map(|(_, id)| id)
            .find(|id| {
                self.context
                    .symbol_table
                    .get_symbol(*id)
                    .is_some_and(|s| is_type(s.kind))
            })
            .or_else(|| lookup_type(&QualifiedPath::simple(name)))
            .or(Some(found))
    }

    /// Resolve built-in types
    pub(crate) fn resolve_builtin_type(&self, name: &str) -> Option<TypeId> {
        let type_table = self.context.type_table.borrow();
        match name {
            "Int" => Some(type_table.int_type()),
            "Float" => Some(type_table.float_type()),
            "String" => Some(type_table.string_type()),
            "Bool" => Some(type_table.bool_type()),
            "Dynamic" => Some(type_table.dynamic_type()),
            "Void" => Some(type_table.void_type()),
            "Array" => {
                // Array<T> needs type parameter, return dynamic array for now
                let dynamic_type = type_table.dynamic_type();
                drop(type_table); // Release borrow before mutable borrow
                Some(
                    self.context
                        .type_table
                        .borrow_mut()
                        .create_array_type(dynamic_type),
                )
            }
            _ => None,
        }
    }

    /// Declared signature for `class_symbol::method_name` from the parsed-AST
    /// sig index: the class's qualified name first (following typedef
    /// aliases), then its bare name — accepted only when a UNIQUE indexed
    /// class declares the method, never a pick among candidates.
    pub(crate) fn resolve_declared_method_sig(
        &mut self,
        class_symbol: SymbolId,
        method_name: InternedString,
        is_static: bool,
    ) -> Option<crate::tast::sig_index::StaticMethodSig> {
        let index = self.static_sig_index.as_ref()?.clone();
        let (qname, bare): (Option<String>, Option<String>) = {
            let sym = self.context.symbol_table.get_symbol(class_symbol)?;
            (
                sym.qualified_name
                    .and_then(|q| self.context.string_interner.get(q))
                    .map(str::to_string),
                self.context
                    .string_interner
                    .get(sym.name)
                    .map(str::to_string),
            )
        };
        let method = self.context.string_interner.get(method_name)?.to_string();
        let resolver: &super::namespace::NamespaceResolver = self.context.namespace_resolver;
        let resolve_file = |q: &str| resolver.resolve_qualified_path_to_file_force(q);
        let mut index = index.borrow_mut();
        if let Some(q) = &qname {
            if let Some(sig) = index.resolve(q, &method, is_static, &resolve_file) {
                return Some(sig);
            }
        }
        if let Some(b) = &bare {
            if qname.as_ref() != Some(b) {
                if let Some(sig) = index.resolve(b, &method, is_static, &resolve_file) {
                    return Some(sig);
                }
            }
        }
        None
    }

    /// The return type an override written without one takes from the
    /// nearest ancestor declaring one, when that type has no subtype the
    /// override could have narrowed it to.
    pub(crate) fn inherited_method_return(
        &self,
        class_symbol: SymbolId,
        method_name: InternedString,
    ) -> Option<Type> {
        let index = self.static_sig_index.as_ref()?.clone();
        let names: Vec<String> = {
            let sym = self.context.symbol_table.get_symbol(class_symbol)?;
            [sym.qualified_name, Some(sym.name)]
                .into_iter()
                .flatten()
                .filter_map(|n| self.context.string_interner.get(n))
                .map(str::to_string)
                .collect()
        };
        let method = self.context.string_interner.get(method_name)?.to_string();
        let resolver: &super::namespace::NamespaceResolver = self.context.namespace_resolver;
        let resolve_file = |q: &str| resolver.resolve_qualified_path_to_file_force(q);
        let sig = names.iter().find_map(|name| {
            index
                .borrow_mut()
                .inherited_return(name, &method, &resolve_file)
        })?;
        let ret = sig.return_type?;
        let Type::Path { path, params, .. } = &ret else {
            return None;
        };
        let builtin = (path.package.is_empty() || path.package == ["StdTypes"])
            && params.is_empty()
            && matches!(path.name.as_str(), "String" | "Bool" | "Int" | "Void");
        builtin.then_some(ret)
    }

    /// If `field_name` names a data field of *function* type on the class of
    /// `receiver_type`, return `(field_symbol, function_type)`. This lets a call
    /// `obj.fieldFn(args)` be lowered as an indirect call through the field value
    /// (like `var f = obj.fieldFn; f(args)`) instead of a method dispatch — there
    /// is no method body to dispatch to, so the method path traps at runtime.
    ///
    /// A field typed by an unbound type parameter (`callback:F`) called with
    /// `arg_types` is a function too; its return is unknown, so Dynamic.
    pub(crate) fn resolve_function_typed_field(
        &self,
        receiver_type: TypeId,
        field_name: InternedString,
        arg_types: &[TypeId],
    ) -> Option<(SymbolId, TypeId)> {
        // `v.f(x)` with `T:IV`: the field is declared on a constraint.
        let constraints = match self
            .context
            .type_table
            .borrow()
            .get(receiver_type)
            .map(|t| &t.kind)
        {
            Some(crate::tast::core::TypeKind::TypeParameter { constraints, .. }) => {
                Some(constraints.clone())
            }
            _ => None,
        };
        if let Some(constraints) = constraints {
            return constraints.iter().find_map(|&constraint| {
                self.resolve_function_typed_field(constraint, field_name, arg_types)
            });
        }
        let class_sym = self.resolve_type_to_class_symbol(receiver_type)?;
        let field_sym = self.lookup_data_field(class_sym, field_name)?;
        let sym = self.context.symbol_table.get_symbol(field_sym)?;
        // A method would be SymbolKind::Function — that's the method path, not this.
        if sym.kind == crate::tast::symbols::SymbolKind::Function {
            return None;
        }
        let mut fn_type = self.substitute_receiver_type(sym.type_id, receiver_type);
        // A `Null<F>` field is called as its function.
        {
            let table = self.context.type_table.borrow();
            let resolved = Self::resolve_alias_chain(&table, fn_type);
            if let Some(crate::tast::core::TypeKind::Optional { inner_type }) =
                table.get(resolved).map(|t| &t.kind)
            {
                let inner = Self::resolve_alias_chain(&table, *inner_type);
                if matches!(
                    table.get(inner).map(|t| &t.kind),
                    Some(crate::tast::core::TypeKind::Function { .. })
                ) {
                    fn_type = inner;
                }
            }
        }
        let is_fn = self
            .context
            .type_table
            .borrow()
            .get(fn_type)
            .map(|t| matches!(t.kind, crate::tast::core::TypeKind::Function { .. }))
            .unwrap_or(false);
        if is_fn {
            return Some((field_sym, fn_type));
        }
        let is_type_param = matches!(
            self.context
                .type_table
                .borrow()
                .get(fn_type)
                .map(|t| &t.kind),
            Some(crate::tast::core::TypeKind::TypeParameter { .. })
        );
        if !is_type_param {
            return None;
        }
        let mut type_table = self.context.type_table.borrow_mut();
        let dynamic = type_table.dynamic_type();
        Some((
            field_sym,
            type_table.create_function_type(arg_types.to_vec(), dynamic),
        ))
    }

    /// Resolve a class-like symbol by simple name.
    ///
    /// First tries lexical scope resolution, then falls back to a global symbol
    /// table scan for Class/Abstract/TypeAlias symbols with that name.
    pub(crate) fn resolve_class_like_symbol_by_name(
        &self,
        name: InternedString,
    ) -> Option<SymbolId> {
        if let Some(symbol_id) = self.resolve_symbol_in_scope_hierarchy(name) {
            if let Some(sym) = self.context.symbol_table.get_symbol(symbol_id) {
                if matches!(
                    sym.kind,
                    crate::tast::symbols::SymbolKind::Class
                        | crate::tast::symbols::SymbolKind::Abstract
                        | crate::tast::symbols::SymbolKind::TypeAlias
                        | crate::tast::symbols::SymbolKind::Enum
                ) {
                    return Some(symbol_id);
                }
            }
        }

        let mut matches = self.context.symbol_table.find_symbols_named(name, |sym| {
            sym.name == name
                && matches!(
                    sym.kind,
                    crate::tast::symbols::SymbolKind::Class
                        | crate::tast::symbols::SymbolKind::Abstract
                        | crate::tast::symbols::SymbolKind::TypeAlias
                        | crate::tast::symbols::SymbolKind::Enum
                )
        });

        if matches.is_empty() {
            return None;
        }
        if matches.len() == 1 {
            return Some(matches[0].id);
        }

        if let Some(name_str) = self.context.string_interner.get(name) {
            if let Some(sym) = matches.iter().find(|sym| {
                sym.qualified_name
                    .and_then(|qn| self.context.string_interner.get(qn))
                    .map(|qn| qn == name_str)
                    .unwrap_or(false)
            }) {
                return Some(sym.id);
            }
        }

        Some(matches.remove(0).id)
    }

    /// Try to resolve an enum constructor using the switch discriminant type
    /// This is needed for Haxe pattern matching where `case Some(v):` needs to
    /// be resolved as `Option.Some` based on the switch expression's type
    /// The constructor `name` of the enum `ty`, as a nested pattern names one.
    pub(crate) fn resolve_enum_constructor_of(
        &mut self,
        ty: TypeId,
        name: InternedString,
    ) -> Option<SymbolId> {
        // An optional constructor argument (`?q:Quote`) names Quote's values.
        let ty = match self.context.type_table.borrow().get(ty).map(|t| &t.kind) {
            Some(crate::tast::core::TypeKind::Optional { inner_type }) => *inner_type,
            _ => ty,
        };
        let saved = self.context.switch_discriminant_type.replace(ty);
        let found = self.resolve_enum_constructor_from_discriminant(name);
        self.context.switch_discriminant_type = saved;
        found
    }

    pub(crate) fn resolve_enum_constructor_from_discriminant(
        &self,
        constructor_name: InternedString,
    ) -> Option<SymbolId> {
        // Get the current switch discriminant type
        let discriminant_type = self.context.switch_discriminant_type?;

        // Get the type to find the enum symbol
        let type_table = self.context.type_table.borrow();

        // Recursively unwrap GenericInstance to find the base enum
        // Handles nested generics like Option<Option<Int>>
        let mut current_type_id = discriminant_type;
        let mut abstract_symbol = None;
        let enum_symbol = loop {
            let ty = type_table.get(current_type_id)?;
            match &ty.kind {
                crate::tast::core::TypeKind::Enum { symbol_id, .. } => break *symbol_id,
                crate::tast::core::TypeKind::GenericInstance { base_type, .. } => {
                    // Continue unwrapping to find the base enum
                    current_type_id = *base_type;
                }
                // A nullable or aliased subject cases on its values the same way.
                crate::tast::core::TypeKind::Optional { inner_type } => {
                    current_type_id = *inner_type;
                }
                crate::tast::core::TypeKind::TypeAlias { target_type, .. } => {
                    current_type_id = *target_type;
                }
                // An `enum abstract` is an Abstract whose values are STATIC
                // FIELDS, not enum variants, so the walk above cannot find
                // them. Without this, a bare `case A:` never resolves to the
                // constant and becomes a capture binding, which matches
                // anything -- every switch over an enum abstract took its
                // first arm.
                crate::tast::core::TypeKind::Abstract {
                    symbol_id,
                    underlying,
                    ..
                } => {
                    // Only when the underlying type is a primitive: then the
                    // value IS its constant and the case is a comparison.
                    // Over an enum underlying (`enum abstract T(Ordering)`)
                    // the constant is an enum value the existing enum
                    // machinery already resolves, and short-circuiting to the
                    // abstract's field symbol makes the field unreachable.
                    // `Null<Int>` counts as its primitive.
                    let underlying =
                        underlying.or_else(|| type_table.resolve_abstract_underlying(*symbol_id));
                    let stored = underlying.map(|u| match type_table.get(u).map(|t| &t.kind) {
                        Some(crate::tast::core::TypeKind::Optional { inner_type }) => *inner_type,
                        _ => u,
                    });
                    let prim = stored.and_then(|u| type_table.get(u)).is_some_and(|u| {
                        matches!(
                            u.kind,
                            crate::tast::core::TypeKind::Int
                                | crate::tast::core::TypeKind::Float
                                | crate::tast::core::TypeKind::String
                                | crate::tast::core::TypeKind::Bool
                        )
                    });
                    if !prim {
                        // A plain abstract over an enum matches the enum's constructors.
                        match underlying {
                            Some(u) => {
                                current_type_id = u;
                                continue;
                            }
                            None => return None,
                        }
                    }
                    abstract_symbol = Some(*symbol_id);
                    break *symbol_id;
                }
                _ => return None,
            }
        };
        drop(type_table);

        if let Some(abs) = abstract_symbol {
            // Fields this module lowered, else the abstract's own scope.
            return self
                .class_fields
                .get(&abs)
                .and_then(|fields| {
                    fields
                        .iter()
                        .find(|(name, _, is_static)| *is_static && *name == constructor_name)
                        .map(|(_, symbol, _)| *symbol)
                })
                .or_else(|| {
                    let scope = self.context.symbol_table.get_symbol(abs)?.scope_id;
                    self.context
                        .symbol_table
                        .lookup_symbol(scope, constructor_name)
                        .filter(|s| s.is_static())
                        .map(|s| s.id)
                });
        }

        // Look up the enum's variants
        let variants = self.context.symbol_table.get_enum_variants(enum_symbol)?;

        // Find the variant with the matching name
        for &variant_id in variants {
            if let Some(variant_symbol) = self.context.symbol_table.get_symbol(variant_id) {
                if variant_symbol.name == constructor_name {
                    return Some(variant_id);
                }
            }
        }

        None
    }

    /// Whether the module being lowered declares or imports enum `enum_symbol`:
    /// by its path, or by a wildcard over its package.
    pub(crate) fn enum_visible_here(&self, enum_symbol: SymbolId) -> bool {
        let Some(symbol) = self.context.symbol_table.get_symbol(enum_symbol) else {
            return false;
        };
        let file = symbol.definition_location.file_id;
        if file != u32::MAX && file == self.context.create_location().file_id {
            return true;
        }
        let Some(qualified) = symbol
            .qualified_name
            .or(Some(symbol.name))
            .and_then(|q| self.context.string_interner.get(q))
        else {
            return false;
        };
        let package = qualified
            .rsplit_once('.')
            .map_or("", |(package, _)| package);
        let mut scope = Some(self.context.current_scope);
        while let Some(id) = scope {
            for entry in self.context.import_resolver.get_imports(id) {
                let mut segments: Vec<&str> = entry
                    .package_path
                    .package
                    .iter()
                    .filter_map(|s| self.context.string_interner.get(*s))
                    .collect();
                let name = self.context.string_interner.get(entry.package_path.name);
                if entry.is_wildcard {
                    if name.is_some_and(|n| n != "*") {
                        segments.extend(name);
                    }
                    if segments.join(".") == package {
                        return true;
                    }
                } else {
                    segments.extend(name);
                    if segments.join(".") == qualified {
                        return true;
                    }
                }
            }
            scope = self
                .context
                .scope_tree
                .get_scope(id)
                .and_then(|s| s.parent_id);
        }
        false
    }

    /// The same-named constructor of the one enum this module declares or
    /// imports, when the scope walk picked `variant` of an enum it does not.
    pub(crate) fn visible_enum_variant(&self, variant: SymbolId) -> Option<SymbolId> {
        let symbols = &self.context.symbol_table;
        let symbol = symbols.get_symbol(variant)?;
        if symbol.kind != crate::tast::symbols::SymbolKind::EnumVariant {
            return None;
        }
        let parent = symbols.find_parent_enum_for_constructor(variant)?;
        if self.enum_visible_here(parent) {
            return None;
        }
        let name = symbol.name;
        let visible: Vec<SymbolId> = symbols
            .find_symbols_named(name, |s| {
                s.kind == crate::tast::symbols::SymbolKind::EnumVariant && s.name == name
            })
            .into_iter()
            .map(|s| s.id)
            .filter(|&v| {
                symbols
                    .find_parent_enum_for_constructor(v)
                    .is_some_and(|p| p != parent && self.enum_visible_here(p))
            })
            .collect();
        match visible.as_slice() {
            [only] => Some(*only),
            _ => None,
        }
    }

    /// The type the surrounding context expects of the expression being
    /// lowered: the argument slot, else the enclosing return type.
    pub(crate) fn expected_value_type(&self) -> Option<TypeId> {
        self.expected_arg_type_stack
            .last()
            .copied()
            .flatten()
            .or(self.context.expected_return_type)
    }

    /// The same-named constructor of the enum `expected` names, when the
    /// scope walk picked `variant` of a different enum, a type of that name,
    /// or an enum abstract's value of that name. Haxe resolves a bare constructor against the expected type
    /// before the scope.
    pub(crate) fn expected_enum_variant(
        &self,
        variant: SymbolId,
        expected: TypeId,
    ) -> Option<SymbolId> {
        use crate::tast::symbols::SymbolKind;
        let symbols = &self.context.symbol_table;
        let sym = symbols.get_symbol(variant)?;
        if !matches!(
            sym.kind,
            SymbolKind::EnumVariant
                | SymbolKind::Class
                | SymbolKind::Interface
                | SymbolKind::Abstract
                | SymbolKind::TypeAlias
        ) && self.enum_abstract_value_owner(variant).is_none()
        {
            return None;
        }
        let name = sym.name;
        let expected_enum = {
            let type_table = self.context.type_table.borrow();
            let mut ty = expected;
            let mut found = None;
            for _ in 0..8 {
                match &type_table.get(ty)?.kind {
                    crate::tast::core::TypeKind::Enum { symbol_id, .. } => {
                        found = Some(*symbol_id);
                        break;
                    }
                    crate::tast::core::TypeKind::Optional { inner_type } => ty = *inner_type,
                    crate::tast::core::TypeKind::GenericInstance { base_type, .. } => {
                        ty = *base_type
                    }
                    crate::tast::core::TypeKind::TypeAlias { target_type, .. } => ty = *target_type,
                    _ => return None,
                }
            }
            found?
        };
        if symbols.find_parent_enum_for_constructor(variant) == Some(expected_enum) {
            return None;
        }
        symbols
            .get_enum_variants(expected_enum)?
            .iter()
            .copied()
            .find(|v| symbols.get_symbol(*v).is_some_and(|s| s.name == name))
    }

    /// Lower a function parameter
    /// Inspect a call's callee expression and, when each formal parameter
    /// is itself a function type with concrete parameter types, return a
    /// `Vec<Option<Vec<TypeId>>>` matching `args` positions. Used so that a
    /// lambda argument passed to `parallelFor(items, fn:(idx:Int, node:Int)->Void)`
    /// can pick up `[Int, Int]` for its untyped `function(i, n)` params.
    /// Each inner `Option` is `Some(param_types)` only if THAT formal slot
    /// is a function type — non-function slots return `None` so we don't
    /// accidentally inject lambda types into unrelated args.
    pub(crate) fn resolve_callee_param_types(
        &mut self,
        callee: &Expr,
    ) -> Option<Vec<Option<Vec<TypeId>>>> {
        // Resolve callee's formal-parameter type list. Two cases handled:
        //   (1) Direct call to a free function / static method via Ident
        //   (2) Instance/static method call via Field { obj, field, .. }
        let formal_param_types = self.resolve_callee_formal_param_types(callee)?;

        let type_table = self.context.type_table.borrow();
        Some(
            formal_param_types
                .iter()
                .map(|pty| {
                    let t = type_table.get(*pty)?;
                    if let crate::tast::core::TypeKind::Function { params, .. } = &t.kind {
                        Some(params.clone())
                    } else {
                        None
                    }
                })
                .collect(),
        )
    }

    /// Best-effort lookup of a callee's formal parameter `TypeId`s. Returns
    /// `None` if the callee can't be statically resolved (e.g. lambda call,
    /// runtime extern with no signature, dynamic dispatch through a value
    /// whose type isn't a `Function`). Callers should treat `None` as "no
    /// expected types available — lower args with the existing defaults."
    pub(crate) fn resolve_callee_formal_param_types(
        &mut self,
        callee: &Expr,
    ) -> Option<Vec<TypeId>> {
        match &callee.kind {
            // `super(...)`: the parent's constructor.
            ExprKind::Super => {
                let class_sym = *self.context.class_context_stack.last()?;
                let parent = self.parent_class_symbol(class_sym)?;
                let parent_ty = self.context.symbol_table.get_symbol(parent)?.type_id;
                self.constructor_param_types(parent_ty)
            }
            ExprKind::Ident(name) => {
                let name_interned = self.context.string_interner.intern(name);
                // Scope lookup first, out through enclosing scopes: free functions
                // and locals/params holding a closure value, including one a
                // lambda captures (a local shadows a same-name method).
                let mut scope = Some(self.context.current_scope);
                // The first same-named constructor up the chain may belong to an
                // unrelated enum, so the expected type picks first and this is
                // the fallback.
                let mut constructor_params = None;
                while let Some(current) = scope {
                    if let Some(sym) = self
                        .context
                        .symbol_table
                        .lookup_symbol(current, name_interned)
                    {
                        if let Some(params) = self.function_param_types_from_symbol(sym.id) {
                            if sym.kind != crate::tast::symbols::SymbolKind::EnumVariant {
                                return Some(params);
                            }
                            constructor_params = Some(params);
                        }
                        break;
                    }
                    if current == ScopeId::first() {
                        break;
                    }
                    scope = self
                        .context
                        .scope_tree
                        .get_scope(current)
                        .and_then(|s| s.parent_id);
                }
                // A bare constructor of an enclosing scope types its arguments
                // by the constructor the expected type selects, as its own
                // lowering resolves it.
                if let Some(variant) = self
                    .resolve_symbol_in_scope_hierarchy(name_interned)
                    .zip(self.expected_value_type())
                    .and_then(|(sym, expected)| self.expected_enum_variant(sym, expected))
                {
                    return self.function_param_types_from_symbol(variant);
                }
                if constructor_params.is_some() {
                    return constructor_params;
                }
                // Fall back: an unqualified call inside a class method is a
                // call to a method of the current class (`run(...)` ==
                // `ThisClass.run(...)`). The bare scope lookup misses
                // same-class static/instance methods, so consult the
                // `class_methods` table the real call path uses (9827+).
                // Without this, a lambda passed to a same-class method gets
                // no expected-param-types hint and its untyped params default
                // to Dynamic → `*void` MIR formals → the caller passes raw
                // i32 that the body unboxes (deref of a small int → SIGSEGV).
                // An inherited method is declared on a parent class.
                let mut class_sym = *self.context.class_context_stack.last()?;
                for _ in 0..16 {
                    if let Some(method_sym) =
                        self.resolve_class_method_symbol(class_sym, name_interned)
                    {
                        return self.function_param_types_from_symbol(method_sym);
                    }
                    class_sym = self.parent_class_symbol(class_sym)?;
                }
                None
            }
            ExprKind::Field {
                expr: obj, field, ..
            } => {
                // Static call: `ClassName.method(...)` — receiver is an Ident
                // whose symbol is a Class. Look up the method in that class.
                if let ExprKind::Ident(cls_name) = &obj.kind {
                    let cls_name_interned = self.context.string_interner.intern(cls_name);
                    // A class this module never declared (`Lambda`) is not in
                    // scope by name; the class resolver still finds it.
                    let class_sym = self
                        .context
                        .symbol_table
                        .lookup_symbol(self.context.current_scope, cls_name_interned)
                        .filter(|s| s.kind == crate::tast::symbols::SymbolKind::Class)
                        .map(|s| s.id)
                        .or_else(|| self.resolve_class_like_symbol_by_name(cls_name_interned));
                    if let Some(class_sym) = class_sym {
                        let method_name = self.context.string_interner.intern(field);
                        if let Some(method_sym) =
                            self.resolve_class_method_symbol(class_sym, method_name)
                        {
                            return self.function_param_types_from_symbol(method_sym);
                        }
                        // A static of a module not lowered yet: its declaration
                        // says what it takes, read in its own module's terms.
                        if let Some(sig) =
                            self.resolve_declared_method_sig(class_sym, method_name, true)
                            && !sig.is_macro
                            && sig.type_params.is_empty()
                        {
                            let dynamic = self.context.type_table.borrow().dynamic_type();
                            let params: Vec<TypeId> = sig
                                .params
                                .iter()
                                .map(|hint| {
                                    hint.as_ref()
                                        .and_then(|hint| sig.runtime_hint(hint))
                                        .and_then(|t| self.lower_type(t).ok())
                                        .unwrap_or(dynamic)
                                })
                                .collect();
                            if params.iter().any(|t| *t != dynamic) {
                                return Some(params);
                            }
                        }
                    }
                }
                // Instance call: lower the receiver to find its class, then
                // look up the method in that class's scope.
                // A call receiver lowers once, with its own callback hints, so
                // its type is the one the call itself sees.
                let address = &**obj as *const Expr as usize;
                let receiver_typed = if let Some((_, lowered)) = self
                    .hinted_receiver
                    .as_ref()
                    .filter(|(hinted, _)| *hinted == address)
                {
                    lowered.clone()
                } else if matches!(obj.kind, ExprKind::Call { .. }) {
                    let suppressed = std::mem::replace(&mut self.suppress_callee_hint, false);
                    let lowered = self.lower_expression(obj);
                    self.suppress_callee_hint = suppressed;
                    let lowered = lowered.ok()?;
                    self.hinted_receiver = Some((address, lowered.clone()));
                    lowered
                } else {
                    self.lower_expression(obj).ok()?
                };
                // A `Null<T>` receiver answers for T's methods.
                let receiver_type_id = {
                    let table = self.context.type_table.borrow();
                    let ty = Self::resolve_alias_chain(&table, receiver_typed.expr_type);
                    match table.get(ty).map(|t| &t.kind) {
                        Some(crate::tast::core::TypeKind::Optional { inner_type }) => *inner_type,
                        _ => receiver_typed.expr_type,
                    }
                };
                let method_name = self.context.string_interner.intern(field);
                if let Some(storage) = self.forwarded_method_receiver(receiver_type_id, method_name)
                {
                    let class = self.resolve_type_to_class_symbol(storage)?;
                    let method = self.resolve_class_method_symbol(class, method_name)?;
                    return self.function_param_types_from_symbol(method).map(|params| {
                        params
                            .into_iter()
                            .map(|param| self.substitute_receiver_type(param, storage))
                            .collect()
                    });
                }

                // An Array receiver has no class scope. Its callback-taking
                // methods answer with a formal whose parameter is the element
                // type, so an untyped lambda is typed to match what the native
                // trampoline actually passes; nothing else about Array answers,
                // so no other Array call gains argument coercion. A type
                // parameter stays untyped, as today.
                let array_elem = {
                    let tt = self.context.type_table.borrow();
                    match tt.get(receiver_type_id).map(|t| &t.kind) {
                        Some(crate::tast::core::TypeKind::Array { element_type })
                            if !matches!(
                                tt.get(*element_type).map(|t| &t.kind),
                                Some(crate::tast::core::TypeKind::TypeParameter { .. })
                            ) =>
                        {
                            Some(*element_type)
                        }
                        _ => None,
                    }
                };
                if let Some(elem) =
                    array_elem.filter(|_| matches!(field.as_str(), "map" | "filter" | "sort"))
                {
                    let name: &str = field;
                    let (params, ret) = {
                        let tt = self.context.type_table.borrow();
                        match name {
                            // `map<S>` takes S from what the callback returns.
                            "map" => (vec![elem], tt.unknown_type()),
                            "filter" => (vec![elem], tt.bool_type()),
                            "sort" => (vec![elem, elem], tt.int_type()),
                            _ => return None,
                        }
                    };
                    let callback = self
                        .context
                        .type_table
                        .borrow_mut()
                        .create_function_type(params, ret);
                    return Some(vec![callback]);
                }
                // A function stored into an array of functions takes the element
                // type, so an untyped literal is typed as the slot it fills; a
                // `new Map()` stored into an array of maps takes its key type;
                // an object literal stored into an array of structures takes
                // the declared field types.
                let function_elem = array_elem.filter(|elem| {
                    let is_function = {
                        let tt = self.context.type_table.borrow();
                        matches!(
                            tt.get(Self::resolve_alias_chain(&tt, *elem))
                                .map(|t| &t.kind),
                            Some(crate::tast::core::TypeKind::Function { .. })
                        )
                    };
                    is_function
                        || self.map_class_name(*elem).is_some()
                        || self.structure_fields(*elem).is_some()
                });
                if let Some(elem) = function_elem {
                    let int = self.context.type_table.borrow().int_type();
                    match field.as_str() {
                        "push" | "unshift" => return Some(vec![elem]),
                        "insert" => return Some(vec![int, elem]),
                        _ => {}
                    }
                }

                let class_symbol = {
                    let type_table = self.context.type_table.borrow();
                    let t =
                        type_table.get(Self::resolve_alias_chain(&type_table, receiver_type_id))?;
                    match &t.kind {
                        crate::tast::core::TypeKind::Class { symbol_id, .. }
                        | crate::tast::core::TypeKind::Abstract { symbol_id, .. } => {
                            Some(*symbol_id)
                        }
                        _ => None,
                    }
                };
                let method_name = self.context.string_interner.intern(field);
                if let Some(method_sym) = class_symbol
                    .and_then(|class| self.resolve_class_method_symbol(class, method_name))
                {
                    // The receiver's type arguments stand for the owner's parameters.
                    return self
                        .function_param_types_from_symbol(method_sym)
                        .map(|params| {
                            params
                                .into_iter()
                                .map(|param| self.substitute_receiver_type(param, receiver_type_id))
                                .collect()
                        });
                }

                // Extension calls omit the receiver from their written arguments.
                let (_, method) =
                    self.find_static_extension_method(method_name, receiver_type_id)?;
                let params = self.function_param_types_from_symbol(method)?;
                let mut bindings = Vec::new();
                self.unify_type_args(*params.first()?, receiver_type_id, 0, &mut bindings);
                Some(
                    params[1..]
                        .iter()
                        .map(|p| self.substitute_alias_args(*p, &bindings))
                        .collect(),
                )
            }
            // A call through a function value (`handlers.get(k)(a, b)`): its
            // function type's parameters.
            ExprKind::Call { .. } | ExprKind::Index { .. } | ExprKind::Paren(_) => {
                let callee_type = self.lower_expression(callee).ok()?.expr_type;
                let table = self.context.type_table.borrow();
                let mut ty = Self::resolve_alias_chain(&table, callee_type);
                if let Some(crate::tast::core::TypeKind::Optional { inner_type }) =
                    table.get(ty).map(|t| &t.kind)
                {
                    ty = Self::resolve_alias_chain(&table, *inner_type);
                }
                match table.get(ty).map(|t| &t.kind) {
                    Some(crate::tast::core::TypeKind::Function { params, .. }) => {
                        Some(params.clone())
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// Find a `TypeAlias` symbol in the shared type table whose qualified
    /// name matches `qname` and whose target resolves (directly, or through
    /// further aliases) to `Anonymous`. Mirrors
    /// `hir_to_mir::find_typedef_anonymous_target_by_name` one layer up, at
    /// TAST type inference: a cross-module structural typedef reference
    /// (e.g. a field typed `metadata:ModelMetadata` where `ModelMetadata`
    /// is itself `typedef ModelMetadata = {...}`) can resolve to a bare
    /// synthetic `Class` symbol instead of the real `TypeAlias`/`Anonymous`
    /// chain (see `resolve_type_reference`'s TypeAlias arms). Without this
    /// recovery, `infer_expression_type`'s `FieldAccess` shape-read loop
    /// can't recognise the receiver as Anonymous and falls through to the
    /// Dynamic fallback in `infer_builtin_method_type`.
    pub(crate) fn find_typedef_anonymous_target_by_qname(
        &self,
        qname: crate::tast::InternedString,
    ) -> Option<TypeId> {
        let type_table = self.context.type_table.borrow();
        for (_tid, ti) in type_table.alias_types() {
            if let crate::tast::core::TypeKind::TypeAlias {
                symbol_id,
                target_type,
                ..
            } = &ti.kind
            {
                let matches = self
                    .context
                    .symbol_table
                    .get_symbol(*symbol_id)
                    .is_some_and(|s| s.qualified_name == Some(qname));
                if matches {
                    let mut resolved = *target_type;
                    let mut hops = 0;
                    while hops < 8 {
                        match type_table.get(resolved).map(|t| &t.kind) {
                            Some(crate::tast::core::TypeKind::TypeAlias {
                                target_type, ..
                            }) => {
                                resolved = *target_type;
                                hops += 1;
                            }
                            _ => break,
                        }
                    }
                    if matches!(
                        type_table.get(resolved).map(|t| &t.kind),
                        Some(crate::tast::core::TypeKind::Anonymous { .. })
                    ) {
                        return Some(resolved);
                    }
                }
            }
        }
        None
    }

    /// Resolve a type by name (helper for overload parsing)
    pub(crate) fn resolve_type_by_name(
        &mut self,
        type_name: &str,
    ) -> Result<TypeId, LoweringError> {
        match type_name {
            "Void" => Ok(self.context.type_table.borrow().void_type()),
            "Int" => Ok(self.context.type_table.borrow().int_type()),
            "Float" => Ok(self.context.type_table.borrow().float_type()),
            "Bool" => Ok(self.context.type_table.borrow().bool_type()),
            "String" => Ok(self.context.type_table.borrow().string_type()),
            "Dynamic" => Ok(self.context.type_table.borrow().dynamic_type()),
            _ => {
                // Try to resolve as a class/interface/enum name using scope hierarchy
                let interned_name = self.context.intern_string(type_name);
                if let Some(symbol_id) = self.resolve_symbol_in_scope_hierarchy(interned_name) {
                    if let Some(symbol) = self.context.symbol_table.get_symbol(symbol_id) {
                        Ok(symbol.type_id)
                    } else {
                        Err(LoweringError::UnresolvedType {
                            type_name: type_name.to_string(),
                            location: SourceLocation::unknown(),
                        })
                    }
                } else {
                    Err(LoweringError::UnresolvedType {
                        type_name: type_name.to_string(),
                        location: SourceLocation::unknown(),
                    })
                }
            }
        }
    }

    /// Infer return type from function body by looking at return statements
    /// The type a return inside this expression yields, if any.
    ///
    /// A return can sit anywhere a value is computed (`Std.string(return x)`),
    /// so every operand is searched; a function literal's returns are its own.
    fn find_return_type_in_expression(&self, expr: &TypedExpression) -> Option<TypeId> {
        let in_all = |exprs: &[TypedExpression]| {
            exprs
                .iter()
                .find_map(|e| self.find_return_type_in_expression(e))
        };
        match &expr.kind {
            TypedExpressionKind::FunctionCall {
                function,
                arguments,
                ..
            } => self
                .find_return_type_in_expression(function)
                .or_else(|| in_all(arguments)),
            TypedExpressionKind::MethodCall {
                receiver,
                arguments,
                ..
            } => self
                .find_return_type_in_expression(receiver)
                .or_else(|| in_all(arguments)),
            TypedExpressionKind::StaticMethodCall { arguments, .. }
            | TypedExpressionKind::New { arguments, .. } => in_all(arguments),
            TypedExpressionKind::ArrayLiteral { elements } => in_all(elements),
            TypedExpressionKind::BinaryOp { left, right, .. } => self
                .find_return_type_in_expression(left)
                .or_else(|| self.find_return_type_in_expression(right)),
            TypedExpressionKind::ArrayAccess { array, index } => self
                .find_return_type_in_expression(array)
                .or_else(|| self.find_return_type_in_expression(index)),
            TypedExpressionKind::UnaryOp { operand: inner, .. }
            | TypedExpressionKind::FieldAccess { object: inner, .. }
            | TypedExpressionKind::Cast {
                expression: inner, ..
            }
            | TypedExpressionKind::VarDeclarationExpr {
                initializer: inner, ..
            }
            | TypedExpressionKind::FinalDeclarationExpr {
                initializer: inner, ..
            } => self.find_return_type_in_expression(inner),
            TypedExpressionKind::StringInterpolation { parts } => {
                parts.iter().find_map(|p| match p {
                    StringInterpolationPart::Expression(e) => {
                        self.find_return_type_in_expression(e)
                    }
                    StringInterpolationPart::String(_) => None,
                })
            }
            TypedExpressionKind::Return { value } => Some(
                value
                    .as_ref()
                    .map(|v| v.expr_type)
                    .unwrap_or_else(|| self.context.type_table.borrow().void_type()),
            ),
            TypedExpressionKind::Block { statements, .. } => statements
                .iter()
                .find_map(|s| self.find_return_type_in_statement(s)),
            TypedExpressionKind::Conditional {
                then_expr,
                else_expr,
                ..
            } => self.find_return_type_in_expression(then_expr).or_else(|| {
                else_expr
                    .as_ref()
                    .and_then(|e| self.find_return_type_in_expression(e))
            }),
            TypedExpressionKind::Switch {
                cases,
                default_case,
                ..
            } => cases
                .iter()
                .find_map(|c| self.find_return_type_in_statement(&c.body))
                .or_else(|| {
                    default_case
                        .as_ref()
                        .and_then(|d| self.find_return_type_in_expression(d))
                }),
            // A try in statement position is an expression here; its body
            // and catch bodies may return.
            TypedExpressionKind::Try {
                try_expr,
                catch_clauses,
                finally_block,
            } => self
                .find_return_type_in_expression(try_expr)
                .or_else(|| {
                    catch_clauses
                        .iter()
                        .find_map(|c| self.find_return_type_in_statement(&c.body))
                })
                .or_else(|| {
                    finally_block
                        .as_ref()
                        .and_then(|f| self.find_return_type_in_expression(f))
                }),
            _ => None,
        }
    }

    /// Find return type from a statement (recursively search nested blocks)
    pub(crate) fn find_return_type_in_statement(&self, stmt: &TypedStatement) -> Option<TypeId> {
        match stmt {
            // A brace-less body -- `function get_high() return this.high;` --
            // lowers to a single expression statement wrapping a return, and
            // the whole body is wrapped this way regardless. Without this arm
            // the search finds no return at all and the function is typed
            // void, which is how Int64's accessors came to declare `-> void`
            // and then return an i32 from the body.
            TypedStatement::Expression { expression, .. } => {
                self.find_return_type_in_expression(expression)
            }
            TypedStatement::VarDeclaration {
                initializer: Some(init),
                ..
            } => self.find_return_type_in_expression(init),
            TypedStatement::Assignment { target, value, .. } => self
                .find_return_type_in_expression(value)
                .or_else(|| self.find_return_type_in_expression(target)),
            TypedStatement::Return { value, .. } => {
                if let Some(expr) = value {
                    Some(expr.expr_type)
                } else {
                    Some(self.context.type_table.borrow().void_type())
                }
            }
            TypedStatement::Block { statements, .. } => {
                for s in statements {
                    if let Some(ret_type) = self.find_return_type_in_statement(s) {
                        return Some(ret_type);
                    }
                }
                None
            }
            TypedStatement::If {
                then_branch,
                else_branch,
                ..
            } => {
                // Check then branch
                if let Some(ret_type) = self.find_return_type_in_statement(then_branch.as_ref()) {
                    return Some(ret_type);
                }
                // Check else branch
                if let Some(else_stmt) = else_branch {
                    if let Some(ret_type) = self.find_return_type_in_statement(else_stmt.as_ref()) {
                        return Some(ret_type);
                    }
                }
                None
            }
            TypedStatement::While { body, .. }
            | TypedStatement::For { body, .. }
            | TypedStatement::ForIn { body, .. } => {
                self.find_return_type_in_statement(body.as_ref())
            }
            TypedStatement::Switch {
                cases,
                default_case,
                ..
            } => {
                for case in cases {
                    if let Some(ret_type) = self.find_return_type_in_statement(&case.body) {
                        return Some(ret_type);
                    }
                }
                if let Some(default) = default_case {
                    if let Some(ret_type) = self.find_return_type_in_statement(default.as_ref()) {
                        return Some(ret_type);
                    }
                }
                None
            }
            TypedStatement::Try {
                body,
                catch_clauses,
                finally_block,
                ..
            } => {
                if let Some(ret_type) = self.find_return_type_in_statement(body.as_ref()) {
                    return Some(ret_type);
                }
                for catch in catch_clauses {
                    if let Some(ret_type) = self.find_return_type_in_statement(&catch.body) {
                        return Some(ret_type);
                    }
                }
                if let Some(finally_stmt) = finally_block {
                    if let Some(ret_type) =
                        self.find_return_type_in_statement(finally_stmt.as_ref())
                    {
                        return Some(ret_type);
                    }
                }
                None
            }
            _ => None,
        }
    }
}
