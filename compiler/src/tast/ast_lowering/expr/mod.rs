//! Expression lowering: the dispatcher and the simple forms.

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
    /// A wildcard import naming a TYPE brings that type's statics into scope.
    ///
    /// Haxe spells two different things the same way. When the last segment of
    /// `import a.b.*` is a package, the wildcard imports the types in it; when
    /// it is a type, it imports that type's static fields. Only the package
    /// reading was implemented, so `import utest.Assert.*` was resolved as the
    /// package `utest` and a bare `isTrue(...)` became a search for the type
    /// `utest.isTrue`, which does not exist -- the call then failed as an
    /// unknown name. This adds the field reading; the package one is unchanged
    /// and still handled by the namespace resolver.
    ///
    /// Both the enclosing scope and the module scope are searched, because an
    /// import written at the top of a file belongs to the latter.
    fn resolve_wildcard_static_import(&self, name: InternedString) -> Option<SymbolId> {
        self.resolve_wildcard_static_owner(name).map(|(_, sym)| sym)
    }

    /// A type of the current package whose module has not lowered yet -- Haxe
    /// resolves those without an import. It gets the placeholder an import
    /// would mint, so `Type.method(..)` links by qualified name later instead
    /// of decaying to `this.Type`.
    pub(crate) fn same_package_type_placeholder(&mut self, name: &str) -> Option<SymbolId> {
        self.same_package_placeholder_of(name, &[])
    }

    /// `same_package_type_placeholder` for a type declared with one of `kinds`
    /// (any, when empty).
    pub(crate) fn same_package_placeholder_of(
        &mut self,
        name: &str,
        kinds: &[&str],
    ) -> Option<SymbolId> {
        if !name.chars().next().is_some_and(char::is_uppercase) {
            return None;
        }
        let package = self
            .context
            .current_package
            .and_then(|p| self.context.namespace_resolver.get_package(p))
            .map(|p| {
                p.full_path
                    .iter()
                    .filter_map(|s| self.context.string_interner.get(*s))
                    .collect::<Vec<_>>()
                    .join(".")
            })?;
        let qualified = if package.is_empty() {
            name.to_string()
        } else {
            format!("{package}.{name}")
        };
        self.declared_type_placeholder(name, &qualified, kinds)
    }

    /// The placeholder an import would mint for the type `qualified`, declared
    /// by a module not lowered yet with one of `kinds` (any, when empty).
    pub(crate) fn declared_type_placeholder(
        &mut self,
        name: &str,
        qualified: &str,
        kinds: &[&str],
    ) -> Option<SymbolId> {
        let kind = self.context.namespace_resolver.declared_kind(qualified)?;
        if !kinds.is_empty() && !kinds.contains(&kind) {
            return None;
        }
        let interned = self.context.intern_string(name);
        let sym = self.create_import_placeholder(interned, qualified);
        self.context
            .scope_tree
            .get_scope_mut(ScopeId::first())?
            .add_symbol(sym, interned);
        Some(sym)
    }

    /// The (owner type, static member) a `import pkg.Type.*` brings `name` in as.
    pub(crate) fn resolve_wildcard_static_owner(
        &self,
        name: InternedString,
    ) -> Option<(SymbolId, SymbolId)> {
        let probe = crate::debug_flags::wildcard_log();
        // The whole chain, not just the innermost and outermost: an import
        // written at the top of a file is registered on that file's scope,
        // which is neither the body's scope nor the root.
        let mut scope = self.context.current_scope;
        loop {
            for import in self.context.import_resolver.get_imports(scope) {
                if !import.is_wildcard || import.exclusions.contains(&name) {
                    continue;
                }
                // A root-package owner has an empty package path, which the
                // namespace resolver does not key on -- `import Helper.*` for a
                // class in no package resolves to nothing there. Fall back to
                // the scope chain, which is where such a type is registered.
                // ... and an abstract whose module shares its root symbol
                // with a typedef (`haxe.Int64`) is not keyed there either:
                // the qualified name, then the bare name, find it.
                let owner = self
                    .context
                    .namespace_resolver
                    .lookup_symbol(&import.package_path)
                    .or_else(|| {
                        let mut parts: Vec<&str> = import
                            .package_path
                            .package
                            .iter()
                            .filter_map(|p| self.context.string_interner.get(*p))
                            .collect();
                        parts.push(self.context.string_interner.get(import.package_path.name)?);
                        let qn = self.context.string_interner.intern(&parts.join("."));
                        self.context.symbol_table.resolve_qualified_name(qn)
                    })
                    .or_else(|| self.resolve_symbol_in_scope_hierarchy(import.package_path.name));
                // A plain `import pkg.Type` beside the wildcard registers a
                // placeholder under the same name; the members live on the
                // declaration's own symbol.
                let owner = owner.and_then(|o| {
                    if self.class_fields.contains_key(&o) {
                        return Some(o);
                    }
                    let wanted = import.package_path.name;
                    self.class_fields.keys().copied().find(|k| {
                        self.context
                            .symbol_table
                            .get_symbol(*k)
                            .is_some_and(|s| s.name == wanted)
                    })
                });
                if probe {
                    let owner_name = self
                        .context
                        .string_interner
                        .get(import.package_path.name)
                        .unwrap_or("<?>")
                        .to_string();
                    eprintln!(
                        "[wildcard] scope={:?} owner_name={} pkg_len={} resolved={:?} fields={:?}",
                        scope,
                        owner_name,
                        import.package_path.package.len(),
                        owner,
                        owner.and_then(|o| self.class_fields.get(&o).map(|f| f.len())),
                    );
                }
                let Some(owner) = owner else { continue };
                if let Some(fields) = self.class_fields.get(&owner) {
                    if let Some((_, field_symbol, _)) = fields
                        .iter()
                        .find(|(field_name, _, is_static)| *field_name == name && *is_static)
                    {
                        return Some((owner, *field_symbol));
                    }
                }
            }
            match self
                .context
                .scope_tree
                .get_scope(scope)
                .and_then(|sc| sc.parent_id)
            {
                Some(parent) => scope = parent,
                None => break,
            }
        }
        if probe {
            eprintln!("[wildcard] no static import matched {:?}", name);
        }
        None
    }

    /// Peek a simple AST expression's type WITHOUT lowering it — for binding an
    /// inferred empty-array element type from the first push/index-assign before
    /// that statement is lowered. Handles literals, in-scope identifiers, and
    /// arithmetic; `None` means "leave Array<Dynamic>" (no regression).
    fn peek_ast_expr_type(&mut self, e: &Expr) -> Option<TypeId> {
        match &e.kind {
            ExprKind::Float(_) => Some(self.context.type_table.borrow().float_type()),
            ExprKind::Int(_) => Some(self.context.type_table.borrow().int_type()),
            ExprKind::Bool(_) => Some(self.context.type_table.borrow().bool_type()),
            ExprKind::String(_) | ExprKind::StringInterpolation(_) => {
                Some(self.context.type_table.borrow().string_type())
            }
            ExprKind::Ident(name) => {
                let interned = self.context.intern_string(name);
                let sym = self.resolve_symbol_in_scope_hierarchy(interned)?;
                self.context.symbol_table.get_symbol(sym).map(|s| s.type_id)
            }
            ExprKind::Binary { left, op, right } => {
                use parser::BinaryOp;
                if matches!(
                    op,
                    BinaryOp::Eq
                        | BinaryOp::NotEq
                        | BinaryOp::Lt
                        | BinaryOp::Le
                        | BinaryOp::Gt
                        | BinaryOp::Ge
                        | BinaryOp::And
                        | BinaryOp::Or
                ) {
                    return Some(self.context.type_table.borrow().bool_type());
                }
                let lt = self.peek_ast_expr_type(left);
                let rt = self.peek_ast_expr_type(right);
                let (ftype, stype) = {
                    let table = self.context.type_table.borrow();
                    (table.float_type(), table.string_type())
                };
                // `"" + x` is a String whatever `x` is.
                if matches!(op, BinaryOp::Add) && (lt == Some(stype) || rt == Some(stype)) {
                    Some(stype)
                } else if lt == Some(ftype) || rt == Some(ftype) {
                    Some(ftype)
                } else {
                    lt.or(rt)
                }
            }
            _ => None,
        }
    }

    /// Lower an expression as a statement
    pub(crate) fn lower_expression_as_statement(
        &mut self,
        expr: &Expr,
    ) -> LoweringResult<TypedStatement> {
        let typed_expr = self.lower_expression(expr)?;
        Ok(TypedStatement::Expression {
            expression: typed_expr,
            source_location: self.context.create_location(),
        })
    }

    /// Lower an expression
    /// An empty `{}` in a value position is an empty anonymous object, as the
    /// typer reads it upstream; only a statement keeps it as a block.
    pub(crate) fn lower_value_expression(
        &mut self,
        expr: &parser::Expr,
    ) -> LoweringResult<TypedExpression> {
        if let parser::ExprKind::Block(elements) = &expr.kind {
            if elements.is_empty() {
                let object = parser::Expr {
                    kind: parser::ExprKind::Object(Vec::new()),
                    span: expr.span.clone(),
                };
                return self.lower_expression(&object);
            }
        }
        self.lower_expression(expr)
    }

    /// Lowers `expr` as a value of type `expected`: a call at its tail binds
    /// the type parameters only its result mentions from `expected`.
    pub(crate) fn lower_value_expression_of(
        &mut self,
        expr: &parser::Expr,
        expected: Option<TypeId>,
    ) -> LoweringResult<TypedExpression> {
        self.with_tail_call_hints(expr, expected, |this| this.lower_value_expression(expr))
    }

    /// Runs `lower` with `expected` recorded for the calls that give the
    /// value of `expr`.
    pub(crate) fn with_tail_call_hints<T>(
        &mut self,
        expr: &parser::Expr,
        expected: Option<TypeId>,
        lower: impl FnOnce(&mut Self) -> T,
    ) -> T {
        let mark = self.call_result_hints.len();
        if let Some(expected) = expected {
            self.note_tail_calls(expr, expected);
        }
        let lowered = lower(self);
        self.call_result_hints.truncate(mark);
        lowered
    }

    /// Records `expected` for each call that gives the value of `expr`.
    fn note_tail_calls(&mut self, expr: &parser::Expr, expected: TypeId) {
        match &expr.kind {
            ExprKind::Call { .. } => self.call_result_hints.push((expr.span, expected)),
            ExprKind::Paren(inner) | ExprKind::Meta { expr: inner, .. } => {
                self.note_tail_calls(inner, expected)
            }
            ExprKind::If {
                then_branch,
                else_branch,
                ..
            } => {
                self.note_tail_calls(then_branch, expected);
                if let Some(branch) = else_branch {
                    self.note_tail_calls(branch, expected);
                }
            }
            ExprKind::Ternary {
                then_expr,
                else_expr,
                ..
            } => {
                self.note_tail_calls(then_expr, expected);
                self.note_tail_calls(else_expr, expected);
            }
            ExprKind::Block(elements) => {
                if let Some(parser::BlockElement::Expr(last)) = elements.last() {
                    self.note_tail_calls(last, expected);
                }
            }
            _ => {}
        }
    }

    /// With a Float among Int and Float literal values, the Int ones widen.
    fn widen_mixed_numeric(&self, values: Vec<&mut TypedExpression>) {
        self.widen_ints(values, false);
    }

    /// Int values widen to Float when a Float is among them or, with
    /// `expected_float`, when the context expects Float elements; among Int
    /// and Single values only, they widen to Single.
    fn widen_ints(&self, mut values: Vec<&mut TypedExpression>, expected_float: bool) {
        // Each value's type seen through typedefs, so `typedef Px = Float` counts as Float.
        let resolved: Vec<TypeId> = {
            let tt = self.context.type_table.borrow();
            values
                .iter()
                .map(|e| tt.resolve_alias_type(e.expr_type))
                .collect()
        };
        let (int_t, float_t, single_t) = {
            let tt = self.context.type_table.borrow();
            let single = resolved.iter().copied().find(|&ty| {
                matches!(
                    tt.get(ty).map(|t| &t.kind),
                    Some(TypeKind::Abstract { symbol_id, .. })
                        if self.context.symbol_table.get_symbol(*symbol_id).is_some_and(|s| {
                            is_haxe_std_type(s, self.context.string_interner, &["Single"])
                        })
                )
            });
            (tt.int_type(), tt.float_type(), single)
        };
        let float_t = if expected_float || resolved.contains(&float_t) {
            float_t
        } else if let Some(single_t) = single_t {
            single_t
        } else {
            return;
        };
        if !resolved.iter().all(|&t| t == float_t || t == int_t) {
            return;
        }
        for (e, _) in values
            .iter_mut()
            .zip(&resolved)
            .filter(|(_, t)| **t == int_t)
        {
            let widened = match e.kind {
                TypedExpressionKind::Literal {
                    value: LiteralValue::Int(n),
                } => TypedExpressionKind::Literal {
                    value: LiteralValue::Float(n as f64),
                },
                _ => TypedExpressionKind::Cast {
                    expression: Box::new((**e).clone()),
                    target_type: float_t,
                    cast_kind: CastKind::Implicit,
                },
            };
            e.kind = widened;
            e.expr_type = float_t;
        }
    }

    /// The elements of a `@:mergeBlock { .. }` block element.
    fn merge_block_body(elem: &parser::BlockElement) -> Option<&Vec<parser::BlockElement>> {
        let parser::BlockElement::Expr(e) = elem else {
            return None;
        };
        match &e.kind {
            ExprKind::Meta { meta, expr } if meta.name.trim_start_matches(':') == "mergeBlock" => {
                match &expr.kind {
                    ExprKind::Block(inner) => Some(inner),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// `a?.b.c` skips the rest of the chain with `b`: it is
    /// `{ var t = a; t == null ? null : t.b.c }`. A `?.` that ends its chain is
    /// the expression's own safe access, and is left to its lowering.
    fn desugar_safe_navigation(expression: &Expr) -> Option<Expr> {
        fn receiver(expr: &Expr) -> Option<&Expr> {
            match &expr.kind {
                ExprKind::Field { expr, .. }
                | ExprKind::Index { expr, .. }
                | ExprKind::Call { expr, .. } => Some(&**expr),
                _ => None,
            }
        }
        if receiver(expression).is_none() {
            return None;
        }
        let mut spine = vec![expression];
        while let Some(next) = receiver(spine[spine.len() - 1]) {
            spine.push(next);
        }
        let optional = |expr: &Expr| {
            matches!(
                expr.kind,
                ExprKind::Field {
                    is_optional: true,
                    ..
                }
            )
        };
        let links = spine.iter().filter(|expr| optional(expr)).count();
        let innermost = spine.iter().rposition(|expr| optional(expr))?;
        // The optional link is the expression's own: a field, or the method a
        // call ends the chain with.
        if innermost == 0 || (innermost == 1 && matches!(expression.kind, ExprKind::Call { .. })) {
            return None;
        }
        let name = format!("__safe_nav_{}_{links}", expression.span.start);
        let temp = Expr {
            kind: ExprKind::Ident(name.clone()),
            span: expression.span,
        };
        fn rebuild(expr: &Expr, levels: usize, temp: &Expr) -> Expr {
            let kind = match &expr.kind {
                ExprKind::Field { field, .. } if levels == 0 => ExprKind::Field {
                    expr: Box::new(temp.clone()),
                    field: field.clone(),
                    is_optional: false,
                },
                ExprKind::Field {
                    expr: inner,
                    field,
                    is_optional,
                } => ExprKind::Field {
                    expr: Box::new(rebuild(inner, levels - 1, temp)),
                    field: field.clone(),
                    is_optional: *is_optional,
                },
                ExprKind::Index { expr: inner, index } => ExprKind::Index {
                    expr: Box::new(rebuild(inner, levels - 1, temp)),
                    index: index.clone(),
                },
                ExprKind::Call { expr: inner, args } => ExprKind::Call {
                    expr: Box::new(rebuild(inner, levels - 1, temp)),
                    args: args.clone(),
                },
                other => other.clone(),
            };
            Expr {
                kind,
                span: expr.span,
            }
        }
        let chain = rebuild(expression, innermost, &temp);
        let at = |kind| Expr {
            kind,
            span: expression.span,
        };
        let declaration = at(ExprKind::Var {
            name,
            type_hint: None,
            expr: Some(Box::new(receiver(spine[innermost])?.clone())),
            attrs: Default::default(),
        });
        let choice = at(ExprKind::Ternary {
            cond: Box::new(at(ExprKind::Binary {
                left: Box::new(temp),
                op: BinaryOp::Eq,
                right: Box::new(at(ExprKind::Null)),
            })),
            then_expr: Box::new(at(ExprKind::Null)),
            else_expr: Box::new(chain),
        });
        Some(at(ExprKind::Block(vec![
            BlockElement::Expr(declaration),
            BlockElement::Expr(choice),
        ])))
    }

    pub(crate) fn lower_expression(
        &mut self,
        expression: &Expr,
    ) -> LoweringResult<TypedExpression> {
        crate::cooperative::checkpoint();
        crate::macro_system::budget::abandon_if_late();
        if let Some(desugared) = Self::desugar_safe_navigation(expression) {
            return self.lower_expression(&desugared);
        }
        if let ExprKind::Meta { meta, expr } = &expression.kind
            && meta.name.trim_start_matches(':') == super::coroutines::BODY_META
        {
            self.pending_coroutine_body = true;
            return self.lower_expression(expr);
        }
        let closure = matches!(
            expression.kind,
            ExprKind::Function(_) | ExprKind::Arrow { .. }
        );
        self.closure_depth += usize::from(closure);
        if closure {
            let body = std::mem::take(&mut self.pending_coroutine_body);
            self.coroutine_scopes.push(body);
        }
        let private_access = self.macro_private_access;
        if self.macro_probe_depth > 0
            && let ExprKind::Meta { meta, .. } = &expression.kind
        {
            match meta.name.trim_start_matches(':') {
                "privateAccess" => self.macro_private_access = true,
                "noPrivateAccess" => self.macro_private_access = false,
                _ => {}
            }
        }
        let call_result_hint = self.call_result_hint.take();
        let result = self
            .lower_expression_unnested(expression)
            .and_then(|mut typed| {
                if self.macro_probe_depth > 0
                    && let TypedExpressionKind::Variable { symbol_id } = typed.kind
                    && let Some(view) = self.macro_source_types.get(&symbol_id)
                {
                    typed.expr_type = *view;
                }
                let refined =
                    self.substitute_alias_args(typed.expr_type, &self.context.case_type_bindings);
                if refined != typed.expr_type
                    && matches!(
                        self.context
                            .type_table
                            .borrow()
                            .get(typed.expr_type)
                            .map(|ty| &ty.kind),
                        Some(TypeKind::TypeParameter { .. })
                    )
                {
                    // Retain the erased source type for the case's value cast.
                    typed.kind = TypedExpressionKind::Cast {
                        expression: Box::new(typed.clone()),
                        target_type: refined,
                        cast_kind: CastKind::Unsafe,
                    };
                }
                typed.expr_type = refined;
                // A node built without a position takes its own syntax's.
                if !typed.source_location.is_valid() {
                    typed.source_location = self.context.create_location_from_span(expression.span);
                }
                if self.macro_probe_depth > 0 {
                    self.validate_macro_probe_expression(&typed, expression)?;
                }
                Ok(typed)
            });
        let result = if self.macro_probe_depth > 0 {
            result.map_err(|error| self.macro_probe_argument_error(expression, error))
        } else {
            result
        };
        self.macro_private_access = private_access;
        self.call_result_hint = call_result_hint;
        self.closure_depth -= usize::from(closure);
        if closure {
            self.coroutine_scopes.pop();
        }
        result
    }

    fn lower_expression_unnested(&mut self, expression: &Expr) -> LoweringResult<TypedExpression> {
        if let Some(qualified) = self.qualify_module_static(expression) {
            return self.lower_expression_unnested(&qualified);
        }
        if let ExprKind::For {
            var,
            key_var: None,
            iter,
            body,
        } = &expression.kind
            && let Some(lowered) = self.async_for(expression.span, var, iter, body)?
        {
            return Ok(lowered);
        }
        let kind = match &expression.kind {
            ExprKind::Int(value) => TypedExpressionKind::Literal {
                value: LiteralValue::Int(*value),
            },
            ExprKind::Float(value) => TypedExpressionKind::Literal {
                value: LiteralValue::Float(*value),
            },
            ExprKind::String(value) => TypedExpressionKind::Literal {
                value: LiteralValue::String(value.clone()),
            },
            ExprKind::Bool(value) => TypedExpressionKind::Literal {
                value: LiteralValue::Bool(*value),
            },
            ExprKind::Null => TypedExpressionKind::Null,
            ExprKind::Regex { pattern, flags } => TypedExpressionKind::Literal {
                value: LiteralValue::RegexWithFlags {
                    pattern: pattern.clone(),
                    flags: flags.clone(),
                },
            },
            ExprKind::Ident(name) => {
                let id_name = self.context.intern_string(name);
                let prefer = self.expected_value_type().map(|expected| {
                    self.expected_implicit_constant_type(expected, id_name)
                        .unwrap_or(expected)
                });
                let preferred_abstract_field = prefer.and_then(|expected_ty| {
                    // Through `Null<T>` and aliases: an optional field of the type.
                    let expected_abstract = {
                        let type_table = self.context.type_table.borrow();
                        let mut ty = expected_ty;
                        let mut found = None;
                        for _ in 0..8 {
                            match type_table.get(ty).map(|t| &t.kind) {
                                Some(crate::tast::core::TypeKind::Optional { inner_type }) => {
                                    ty = *inner_type
                                }
                                Some(crate::tast::core::TypeKind::TypeAlias {
                                    target_type,
                                    ..
                                }) => ty = *target_type,
                                Some(crate::tast::core::TypeKind::Abstract {
                                    symbol_id, ..
                                }) => {
                                    found = Some(*symbol_id);
                                    break;
                                }
                                _ => break,
                            }
                        }
                        found
                    }?;
                    self.class_fields
                        .get(&expected_abstract)
                        .and_then(|fields| {
                            fields
                                .iter()
                                .find(|(field_name, _, is_static)| {
                                    *field_name == id_name && *is_static
                                })
                                .map(|(_, field_symbol, _)| *field_symbol)
                        })
                        .or_else(|| {
                            let scope = self
                                .context
                                .symbol_table
                                .get_symbol(expected_abstract)?
                                .scope_id;
                            self.context
                                .symbol_table
                                .lookup_symbol(scope, id_name)
                                .filter(|s| s.is_static())
                                .map(|s| s.id)
                        })
                });
                // A local, a parameter or a member of this class shadows the
                // expected type's constant; anything further out does not.
                let in_scope = self.resolve_symbol_in_scope_hierarchy(id_name);
                let member = |symbol: SymbolId| {
                    self.context
                        .class_context_stack
                        .last()
                        .is_some_and(|class| {
                            self.class_fields
                                .get(class)
                                .is_some_and(|f| f.iter().any(|(_, s, _)| *s == symbol))
                                || self
                                    .class_methods
                                    .get(class)
                                    .is_some_and(|m| m.iter().any(|(_, s, _)| *s == symbol))
                        })
                };
                let local = in_scope.filter(|s| {
                    member(*s)
                        || self.context.symbol_table.get_symbol(*s).is_some_and(|s| {
                            matches!(
                                s.kind,
                                crate::tast::symbols::SymbolKind::Variable
                                    | crate::tast::symbols::SymbolKind::Parameter
                            )
                        })
                });
                let mut symbol_id = match local
                    .or(preferred_abstract_field)
                    .or(in_scope)
                    // Last, so a local, a parameter or a field still shadows it.
                    .or_else(|| self.resolve_wildcard_static_import(id_name))
                {
                    Some(s) => {
                        if self
                            .null_decl_depth
                            .get(&s)
                            .is_some_and(|d| *d < self.closure_depth)
                        {
                            self.null_read_in_closure.insert(s);
                        }
                        s
                    }
                    None => {
                        if let Some(sym) = self.same_package_type_placeholder(name) {
                            return Ok(TypedExpression {
                                expr_type: self
                                    .context
                                    .symbol_table
                                    .get_symbol(sym)
                                    .map(|s| s.type_id)
                                    .unwrap_or_else(|| {
                                        self.context.type_table.borrow().dynamic_type()
                                    }),
                                kind: TypedExpressionKind::Variable { symbol_id: sym },
                                usage: VariableUsage::Copy,
                                lifetime_id: crate::tast::LifetimeId::first(),
                                source_location: self
                                    .context
                                    .create_location_from_span(expression.span),
                                metadata: ExpressionMetadata::default(),
                            });
                        }
                        // Abstract-method implicit `this`: in an abstract, `this` IS the
                        // underlying value, so a bare member name that isn't a local/param
                        // is `this.<name>` — which dispatches to the underlying type's field
                        // or the abstract's property getter. Synthesizing the field access
                        // (rather than resolving the bare name to a storage-less property
                        // symbol) reads the right slot AND is declaration-order-independent.
                        // Without this, e.g. haxe.Int64.copy() reading bare `high`/`low`
                        // (properties declared ~400 lines below) failed "Cannot find name".
                        let in_abstract = self
                            .context
                            .class_context_stack
                            .last()
                            .and_then(|s| self.context.symbol_table.get_symbol(*s))
                            .map(|s| s.kind == crate::tast::symbols::SymbolKind::Abstract)
                            .unwrap_or(false);
                        if in_abstract {
                            let this_expr = Expr {
                                kind: ExprKind::This,
                                span: expression.span,
                            };
                            let field_expr = Expr {
                                kind: ExprKind::Field {
                                    expr: Box::new(this_expr),
                                    field: name.clone(),
                                    is_optional: false,
                                },
                                span: expression.span,
                            };
                            return self.lower_expression(&field_expr);
                        }
                        if std::env::var_os("RAYZOR_RESOLVE_TRACE").is_some() {
                            eprintln!(
                                "[RESOLVE_TRACE] unresolved '{}' in scope {:?}; table-wide same-name symbols:",
                                name, self.context.current_scope
                            );
                            for sym in self.context.symbol_table.find_symbols(|s| {
                                self.context
                                    .string_interner
                                    .get(s.name)
                                    .is_some_and(|n| n == name.as_str())
                            }) {
                                eprintln!(
                                    "[RESOLVE_TRACE]   id={:?} kind={:?} scope={:?} type={:?}",
                                    sym.id, sym.kind, sym.scope_id, sym.type_id
                                );
                            }
                        }
                        return Err(LoweringError::UnresolvedSymbol {
                            name: name.clone(),
                            location: self.context.create_location_from_span(expression.span),
                        });
                    }
                };
                if let Some(built) =
                    self.generic_build_type(symbol_id, &[], None, expression.span)?
                {
                    if let Some(Type::Path { path, .. }) = built {
                        let mut parts = path.package;
                        parts.push(path.name);
                        if let Some(sub) = path.sub {
                            parts.push(sub);
                        }
                        let mut target = Expr {
                            kind: ExprKind::Ident(parts.remove(0)),
                            span: expression.span,
                        };
                        for field in parts {
                            target = Expr {
                                kind: ExprKind::Field {
                                    expr: Box::new(target),
                                    field,
                                    is_optional: false,
                                },
                                span: expression.span,
                            };
                        }
                        self.generic_build_resolving.insert(symbol_id);
                        let result = self.lower_expression(&target);
                        self.generic_build_resolving.remove(&symbol_id);
                        return result;
                    }
                    return Err(LoweringError::SemanticError {
                        message: "generic build result cannot be used as a class value".to_string(),
                        location: self.context.create_location_from_span(expression.span),
                    });
                }
                // A dynamic method read as a value takes its current binding;
                // called, it is the method, which forwards.
                if (!self.lowering_callee || self.slot_return_known(name))
                    && self.is_own_dynamic_method(symbol_id, name)
                {
                    if let Some(owner) = self.implicit_owner(symbol_id, expression.span) {
                        let read = self.dynamic_method_read(owner.as_ref(), name, expression.span);
                        return self.lower_expression(&read);
                    }
                }

                if std::env::var_os("RAYZOR_RESOLVE_TRACE").is_some() {
                    let sym = self.context.symbol_table.get_symbol(symbol_id);
                    eprintln!(
                        "[RESOLVE_TRACE] '{}' -> {:?} kind={:?} scope={:?} type={:?} ({})",
                        name,
                        symbol_id,
                        sym.map(|s| s.kind),
                        sym.map(|s| s.scope_id),
                        sym.map(|s| s.type_id),
                        sym.map(|s| crate::tast::type_checker::format_type_for_error(
                            s.type_id,
                            &self.context.type_table,
                            &self.context.string_interner
                        ))
                        .unwrap_or_default()
                    );
                }
                // Enum-abstract constants share the module namespace with
                // ordinary types. If an unrelated class already owns the bare
                // name (for example `unit.Bar` versus `Foo.Bar`), the root
                // scope cannot represent Haxe's expected-type disambiguation.
                // Redirect to the expected abstract's field before applying
                // ordinary enum-variant disambiguation below. A local or a
                // parameter shadows it, and only a constant qualifies: the
                // abstract's static methods are not bare names in Haxe.
                let shadows_expected =
                    self.context
                        .symbol_table
                        .get_symbol(symbol_id)
                        .is_some_and(|s| {
                            matches!(
                                s.kind,
                                crate::tast::symbols::SymbolKind::Variable
                                    | crate::tast::symbols::SymbolKind::Parameter
                            )
                        });
                if let Some(expected_abstract) =
                    prefer
                        .filter(|_| !shadows_expected)
                        .and_then(|expected_ty| {
                            let type_table = self.context.type_table.borrow();
                            type_table.get(expected_ty).and_then(|ty| match &ty.kind {
                                crate::tast::core::TypeKind::Abstract { symbol_id, .. } => {
                                    Some(*symbol_id)
                                }
                                _ => None,
                            })
                        })
                {
                    if let Some(field_symbol) = self
                        .class_fields
                        .get(&expected_abstract)
                        .and_then(|fields| {
                            fields
                                .iter()
                                .find(|(field_name, _, is_static)| {
                                    *field_name == id_name && *is_static
                                })
                                .map(|(_, field_symbol, _)| *field_symbol)
                        })
                        .filter(|f| {
                            self.context.symbol_table.get_symbol(*f).is_some_and(|s| {
                                s.kind != crate::tast::symbols::SymbolKind::Function
                            })
                        })
                    {
                        symbol_id = field_symbol;
                    }
                }

                // Enum-variant disambiguation. If the scope-walk found an enum
                // variant but the expected arg type is a *different* enum,
                // re-resolve to that enum's variant of the same name when one
                // exists. This catches the cross-file shadowing where, e.g.,
                // `Tensor.zeros([…], F32)` in a file that has both `DType.F32`
                // and `MetaValue.F32` in scope would otherwise pick the first
                // one the scope walk found (which is often the wrong one).
                // See bugs_dtype_enum_cross_file_pointer.
                //
                // Falls back to `expected_return_type` (the enclosing
                // function's declared return type) when there's no
                // in-progress call argument — covers `return F32;` inside a
                // function declared `:DType`, which otherwise hits the same
                // collision (confirmed: `nue`'s `inferDType():DType` with
                // `return F32;` resolved to `MetaValue.F32`, a boxed variant
                // from an unrelated 13-variant enum, instead of `DType.F32`).
                // A constructor of an enum this module does not see gives way to
                // the same-named one of an enum it imports.
                if let Some(variant) = self.visible_enum_variant(symbol_id) {
                    symbol_id = variant;
                }
                // A `var m = new Map()` passed where a concrete map is expected
                // takes that map's type.
                if self.inferred_maps.contains_key(&symbol_id)
                    && let Some(expected) = prefer
                    && matches!(
                        self.map_class_name(expected).as_deref(),
                        Some("StringMap" | "IntMap" | "ObjectMap" | "EnumValueMap")
                    )
                {
                    self.context
                        .symbol_table
                        .update_symbol_type(symbol_id, expected);
                }
                if let Some(expected_ty) = prefer {
                    if let Some(variant) = self.expected_enum_variant(symbol_id, expected_ty) {
                        symbol_id = variant;
                    }
                } else {
                    // No expected type disambiguates this bare identifier. If it
                    // resolved to an enum VARIANT and a same-named variant exists
                    // on a DIFFERENT enum, the scope walk's pick is a guess
                    // (whichever module registered first) — hard-fail instead
                    // of silently building the wrong enum's value.
                    let is_variant = self
                        .context
                        .symbol_table
                        .get_symbol(symbol_id)
                        .map(|s| s.kind == crate::tast::symbols::SymbolKind::EnumVariant)
                        .unwrap_or(false);
                    if is_variant {
                        let variant_name = self
                            .context
                            .symbol_table
                            .get_symbol(symbol_id)
                            .map(|s| s.name);
                        let mut parent_enum_names: Vec<String> = Vec::new();
                        if let Some(vname) = variant_name {
                            // A constructor bound only under its qualified name
                            // is not reachable as a bare `Some` here, so it is
                            // not a candidate the scope walk could have picked.
                            let same_named =
                                self.context.symbol_table.find_symbols_named(vname, |s| {
                                    s.kind == crate::tast::symbols::SymbolKind::EnumVariant
                                        && s.name == vname
                                        && !s.flags.contains(
                                            crate::tast::symbols::SymbolFlags::QUALIFIED_ONLY,
                                        )
                                });
                            for v in same_named {
                                let parent = self
                                    .context
                                    .symbol_table
                                    .find_parent_enum_for_constructor(v.id);
                                let Some(parent) = parent else { continue };
                                let Some(psym) = self.context.symbol_table.get_symbol(parent)
                                else {
                                    continue;
                                };
                                // Identity = qualified name when present, else bare
                                // name: the same source enum re-registered across
                                // contexts must not count twice.
                                let pname = psym
                                    .qualified_name
                                    .or(Some(psym.name))
                                    .and_then(|n| self.context.string_interner.get(n))
                                    .unwrap_or("?")
                                    .to_string();
                                if !parent_enum_names.contains(&pname) {
                                    parent_enum_names.push(pname);
                                }
                            }
                        }
                        // The constructor the scope walk found stands, as in
                        // Haxe, where a later import shadows an earlier one;
                        // only one that belongs to no enum is ambiguous.
                        let has_enum = self
                            .context
                            .symbol_table
                            .find_parent_enum_for_constructor(symbol_id)
                            .and_then(|p| self.context.symbol_table.get_symbol(p))
                            .is_some();
                        if parent_enum_names.len() > 1 && !has_enum {
                            let candidates = parent_enum_names
                                .iter()
                                .map(|p| format!("{}.{}", p, name))
                                .collect::<Vec<_>>()
                                .join(", ");
                            return Err(LoweringError::AmbiguousSymbol {
                                message: format!(
                                    "E0804: ambiguous enum variant `{}`: matches {} and no expected type disambiguates. Qualify it with the enum name",
                                    name, candidates
                                ),
                                location: self.context.create_location_from_span(expression.span),
                            });
                        }
                    }
                }

                // Check if this symbol is an instance VAR field of the current class
                // (not a method). If so, we need to create a FieldAccess with implicit
                // `this` receiver: `i = value` → `this.i = value`.
                let is_instance_field =
                    if let Some(class_symbol) = self.context.class_context_stack.last() {
                        let is_in_fields = self
                            .class_fields
                            .get(class_symbol)
                            .map(|fields| {
                                fields.iter().any(|(_, field_sym, is_static)| {
                                    *field_sym == symbol_id && !is_static
                                })
                            })
                            .unwrap_or(false);
                        // Exclude methods — they are handled by the call resolution path
                        let is_method = self
                            .class_methods
                            .get(class_symbol)
                            .map(|methods| {
                                methods
                                    .iter()
                                    .any(|(_, method_sym, _)| *method_sym == symbol_id)
                            })
                            .unwrap_or(false);
                        is_in_fields && !is_method
                    } else {
                        false
                    };

                // An instance method named bare as a VALUE (`fn = inst`) is
                // `this.inst`: the closure must carry its receiver. A call's
                // callee keeps its own binding.
                let is_instance_method = !self.lowering_callee
                    && self
                        .context
                        .class_context_stack
                        .last()
                        .and_then(|class_symbol| self.class_methods.get(class_symbol))
                        .is_some_and(|methods| {
                            methods
                                .iter()
                                .any(|(_, sym, is_static)| *sym == symbol_id && !is_static)
                        });
                if is_instance_method && !self.in_static_method {
                    let field_expr = Expr {
                        kind: ExprKind::Field {
                            expr: Box::new(Expr {
                                kind: ExprKind::This,
                                span: expression.span,
                            }),
                            field: name.clone(),
                            is_optional: false,
                        },
                        span: expression.span,
                    };
                    return self.lower_expression(&field_expr);
                }

                if is_instance_field && !self.in_static_method {
                    // Create implicit `this` receiver for instance field access
                    // in non-static methods/constructors.
                    let this_name = self.context.intern_string("this");
                    let this_symbol = self
                        .resolve_symbol_in_scope_hierarchy(this_name)
                        .unwrap_or_else(|| self.context.symbol_table.create_variable(this_name));
                    let this_type = self
                        .context
                        .class_context_stack
                        .last()
                        .and_then(|cs| self.context.symbol_table.get_symbol(*cs))
                        .map(|s| s.type_id)
                        .unwrap_or_else(|| self.context.type_table.borrow().dynamic_type());
                    let receiver = TypedExpression {
                        expr_type: this_type,
                        kind: TypedExpressionKind::Variable {
                            symbol_id: this_symbol,
                        },
                        usage: VariableUsage::Copy,
                        lifetime_id: crate::tast::LifetimeId::first(),
                        source_location: self.context.create_location(),
                        metadata: ExpressionMetadata::default(),
                    };
                    TypedExpressionKind::FieldAccess {
                        object: Box::new(receiver),
                        field_symbol: symbol_id,
                        is_optional: false,
                    }
                } else {
                    TypedExpressionKind::Variable { symbol_id }
                }
            }
            ExprKind::Binary { left, op, right } => {
                // Special handling for `is` operator: `expr is Type`
                if matches!(op, BinaryOp::Is) {
                    let left_expr = self.lower_expression(left)?;
                    // The right side is a type name parsed as an expression (Ident)
                    // Extract the type name and resolve it
                    // Build a TypePath from the right-hand expression
                    let type_path = match &right.kind {
                        ExprKind::Ident(name) => parser::TypePath {
                            package: vec![],
                            name: name.clone(),
                            sub: None,
                        },
                        ExprKind::Field { expr, field, .. } => {
                            // Handle qualified names like `pack.Type`
                            let mut parts = Vec::new();
                            fn collect_parts(e: &Expr, parts: &mut Vec<String>) {
                                match &e.kind {
                                    ExprKind::Ident(n) => parts.push(n.clone()),
                                    ExprKind::Field { expr, field, .. } => {
                                        collect_parts(expr, parts);
                                        parts.push(field.clone());
                                    }
                                    _ => {}
                                }
                            }
                            collect_parts(expr, &mut parts);
                            parser::TypePath {
                                package: parts,
                                name: field.clone(),
                                sub: None,
                            }
                        }
                        _ => {
                            return Err(LoweringError::UnresolvedType {
                                type_name: format!("{:?}", right.kind),
                                location: self.context.create_location_from_span(expression.span),
                            });
                        }
                    };
                    // Resolve via full type resolution (handles user classes, imports, namespaces)
                    let check_type = self.resolve_type_path(&type_path, Some(expression.span))?;
                    TypedExpressionKind::Is {
                        expression: Box::new(left_expr),
                        check_type,
                    }
                } else if matches!(op, BinaryOp::Range) {
                    // `a...b` outside a `for` head is `new IntIterator(a, b)`.
                    let iterator = Expr {
                        kind: ExprKind::New {
                            type_path: parser::TypePath {
                                package: vec![],
                                name: "IntIterator".to_string(),
                                sub: None,
                            },
                            params: Vec::new(),
                            args: vec![(**left).clone(), (**right).clone()],
                        },
                        span: expression.span,
                    };
                    return self.lower_expression(&iterator);
                } else {
                    if matches!(
                        op,
                        BinaryOp::Eq
                            | BinaryOp::NotEq
                            | BinaryOp::Lt
                            | BinaryOp::Le
                            | BinaryOp::Gt
                            | BinaryOp::Ge
                    ) {
                        self.try_bind_inferred_array_by_comparison(left, right);
                    }
                    // Haxe types the operands of an arithmetic or bitwise operator
                    // against an expected abstract only when it declares exactly one
                    // `@:op` for that operator.
                    let blocks_expected = self.lower_binary_operator(op).is_ok_and(|typed| {
                        matches!(
                            typed,
                            BinaryOperator::Add
                                | BinaryOperator::Sub
                                | BinaryOperator::Mul
                                | BinaryOperator::Div
                                | BinaryOperator::Mod
                                | BinaryOperator::BitAnd
                                | BinaryOperator::BitOr
                                | BinaryOperator::BitXor
                                | BinaryOperator::Shl
                                | BinaryOperator::Shr
                                | BinaryOperator::Ushr
                        ) && self.operand_expectation_blocked(typed)
                    });
                    let outer_return_type = if blocks_expected {
                        self.expected_arg_type_stack.push(None);
                        self.context.expected_return_type.take()
                    } else {
                        None
                    };
                    let left_result = self.lower_expression(left);
                    if blocks_expected && left_result.is_err() {
                        self.expected_arg_type_stack.pop();
                        self.context.expected_return_type = outer_return_type;
                    }
                    let left_expr = left_result?;
                    // For ==/!= and ?? the LHS's static type is the expected
                    // type of the RHS — disambiguates a bare enum-variant
                    // comparand (`v == Red` with `v:ColorA`) and types a
                    // lambda fallback's parameters.
                    let is_eq = matches!(op, BinaryOp::Eq | BinaryOp::NotEq | BinaryOp::NullCoal);
                    // A lambda fallback of `??` takes the LHS's parameter types.
                    let lambda_hint = if matches!(op, BinaryOp::NullCoal) {
                        let tt = self.context.type_table.borrow();
                        let mut ty = left_expr.expr_type;
                        if let Some(TypeKind::Optional { inner_type }) = tt.get(ty).map(|t| &t.kind)
                        {
                            ty = *inner_type;
                        }
                        match tt.get(ty).map(|t| &t.kind) {
                            Some(TypeKind::Function { params, .. }) => Some(params.clone()),
                            _ => None,
                        }
                    } else {
                        None
                    };
                    if is_eq {
                        self.expected_arg_type_stack.push(Some(left_expr.expr_type));
                        self.expected_lambda_params_stack.push(lambda_hint);
                    }
                    let right_result = self.lower_expression(right);
                    if is_eq {
                        self.expected_lambda_params_stack.pop();
                        self.expected_arg_type_stack.pop();
                    }
                    if blocks_expected {
                        self.expected_arg_type_stack.pop();
                        self.context.expected_return_type = outer_return_type;
                    }
                    let right_expr = right_result?;
                    let typed_op = self.lower_binary_operator(op)?;
                    if self.macro_probe_depth > 0
                        && let Some(message) =
                            self.probe_abstract_binary_error(typed_op, &left_expr, &right_expr)
                    {
                        return Err(LoweringError::SemanticError {
                            message,
                            location: self.context.create_location_from_span(expression.span),
                        });
                    }
                    let (left_expr, right_expr) = if matches!(op, BinaryOp::Eq | BinaryOp::NotEq) {
                        self.coerce_eq_operands_via_abstract_from(left_expr, right_expr)
                    } else {
                        self.promote_operands_to_expected_abstract(typed_op, left_expr, right_expr)
                    };

                    // `Int % 0` is NaN in Haxe; a constant one would trap as a remainder.
                    if typed_op == BinaryOperator::Mod
                        && matches!(
                            left_expr.kind,
                            TypedExpressionKind::Literal {
                                value: LiteralValue::Int(_)
                            }
                        )
                        && matches!(
                            right_expr.kind,
                            TypedExpressionKind::Literal {
                                value: LiteralValue::Int(0)
                            }
                        )
                    {
                        TypedExpressionKind::Literal {
                            value: LiteralValue::Float(f64::NAN),
                        }
                    } else {
                        TypedExpressionKind::BinaryOp {
                            left: Box::new(left_expr),
                            operator: typed_op,
                            right: Box::new(right_expr),
                        }
                    }
                }
            }
            ExprKind::Unary {
                op: parser::UnaryOp::PostNot,
                expr,
            } => return self.lower_postfix_not(expression, expr),
            ExprKind::Unary { op, expr } => {
                let operand_expr = self.lower_expression(expr)?;
                let typed_op = self.lower_unary_operator(op)?;
                if self.macro_probe_depth > 0
                    && let Some(message) = self.probe_abstract_unary_error(op, &operand_expr)
                {
                    return Err(LoweringError::SemanticError {
                        message,
                        location: self.context.create_location_from_span(expression.span),
                    });
                }

                TypedExpressionKind::UnaryOp {
                    operator: typed_op,
                    operand: Box::new(operand_expr),
                }
            }
            ExprKind::Call { expr, args }
                if args.is_empty()
                    && matches!(&expr.kind, ExprKind::Ident(name) if name == "__resources__") =>
            {
                let table = self.resource_table_expr(expression.span);
                return self.lower_expression(&table);
            }
            ExprKind::Call { expr, args }
                if args.len() > 1
                    && matches!(&expr.kind, ExprKind::Ident(name) if name == "trace")
                    && self.is_builtin_trace() =>
            {
                // `trace(a, b, …)` prints its values joined by `,`.
                let mk = |kind| Expr {
                    kind,
                    span: expression.span,
                };
                let mut joined = mk(ExprKind::String(String::new()));
                for (i, arg) in args.iter().enumerate() {
                    if i > 0 {
                        joined = mk(ExprKind::Binary {
                            left: Box::new(joined),
                            op: BinaryOp::Add,
                            right: Box::new(mk(ExprKind::String(",".to_string()))),
                        });
                    }
                    joined = mk(ExprKind::Binary {
                        left: Box::new(joined),
                        op: BinaryOp::Add,
                        right: Box::new(arg.clone()),
                    });
                }
                let call = mk(ExprKind::Call {
                    expr: expr.clone(),
                    args: vec![joined],
                });
                return self.lower_expression(&call);
            }
            ExprKind::Call { expr, args } => {
                if let Some(call) = self.coroutine_call(expression, expr, args)? {
                    return Ok(call);
                }
                if let ExprKind::Field {
                    expr: receiver,
                    field,
                    ..
                } = &expr.kind
                {
                    if field == "set" && args.len() == 2 {
                        self.try_bind_inferred_map(receiver, &args[0], &args[1]);
                    }
                }
                // Monomorph rewrite: `arr.push(e)` on an untyped empty array binds
                // its element type from `e` (before the call lowers, so the
                // receiver resolves to the concrete Array<T>).
                if args.len() == 1 {
                    if let ExprKind::Field {
                        expr: recv, field, ..
                    } = &expr.kind
                    {
                        if field == "push" {
                            self.try_bind_inferred_array(recv, &args[0]);
                        }
                    }
                }
                let mut call = self.lower_call_expression(expression, expr, args)?;
                self.upcast_call_args_to_abstract_interfaces(&mut call);
                // Type's field-name APIs return raw Array<String> values. The
                // Type token can resolve through the method-call path, where
                // its placeholder signature loses the array element type.
                let method_symbol = match &call.kind {
                    TypedExpressionKind::MethodCall { method_symbol, .. }
                    | TypedExpressionKind::StaticMethodCall { method_symbol, .. } => {
                        Some(*method_symbol)
                    }
                    _ => None,
                };
                let method_name = method_symbol
                    .and_then(|symbol| self.context.symbol_table.get_symbol(symbol))
                    .and_then(|symbol| symbol.qualified_name)
                    .and_then(|name| self.context.string_interner.get(name));
                let source_type_method = matches!(&expr.kind, ExprKind::Field { expr: receiver, field, .. }
                    if matches!(&receiver.kind, ExprKind::Ident(name) if name == "Type")
                        && matches!(field.as_str(), "getInstanceFields" | "getClassFields" | "getEnumConstructs"));
                let type_token_method = if source_type_method {
                    if let TypedExpressionKind::MethodCall { receiver, .. } = &call.kind {
                        matches!(
                            self.context
                                .type_table
                                .borrow()
                                .get(receiver.expr_type)
                                .map(|ty| &ty.kind),
                            Some(TypeKind::Enum { .. })
                        )
                    } else {
                        false
                    }
                } else {
                    false
                };
                if type_token_method
                    || matches!(
                        method_name,
                        Some(
                            "Type.getInstanceFields"
                                | "Type.getClassFields"
                                | "Type.getEnumConstructs"
                        )
                    )
                {
                    let mut types = self.context.type_table.borrow_mut();
                    let string_type = types.string_type();
                    call.expr_type = types.create_array_type(string_type);
                }
                return Ok(call);
            }
            ExprKind::Field {
                expr,
                field,
                is_optional,
            } => {
                // Char-literal magic: `'X'.code` inlines the character code at
                // compile time (documented in String.hx: `"x".code` "inline the
                // character code at compile time"). The receiver is a single-char
                // string literal; fold it to the Int constant here so it never
                // depends on resolving a `code` member on String (there is none).
                // Without this, StringTools/EReg etc. fail to compile under import
                // isolation (`'+'.code` falls through to String field resolution),
                // and `case 'X'.code:` switch patterns require a constant.
                if field == "code" {
                    if let ExprKind::String(s) = &expr.kind {
                        let mut chars = s.chars();
                        if let (Some(c), None) = (chars.next(), chars.next()) {
                            let int_expr = Expr {
                                kind: ExprKind::Int(c as i64),
                                span: expression.span,
                            };
                            return self.lower_expression(&int_expr);
                        }
                    }
                }
                return self.lower_field_expression(expression, expr, field, *is_optional);
            }
            ExprKind::Index { expr, index } => {
                let array_expr = self.lower_expression(expr)?;
                let index_expr = self.lower_expression(index)?;
                // An `@:arrayAccess` key converts through its formal's `@:from`.
                let key_formal = self.array_access_key_formal(array_expr.expr_type);
                let index_expr = self.coerce_arg_via_abstract_from(index_expr, key_formal);

                TypedExpressionKind::ArrayAccess {
                    array: Box::new(array_expr),
                    index: Box::new(index_expr),
                }
            }
            ExprKind::Assign { left, op, right } => {
                // Monomorph rewrite: `arr[i] = e` on an untyped empty array binds
                // its element type from `e` before the target lowers.
                if let ExprKind::Index { expr: recv, index } = &left.kind {
                    self.try_bind_inferred_array(recv, right);
                    self.try_bind_inferred_map(recv, index, right);
                }
                let slot = self.dynamic_method_slot(left);
                let left: &Expr = slot.as_ref().unwrap_or(left);
                let mut target = left;
                while let ExprKind::Paren(inner) = &target.kind {
                    target = inner;
                }
                let previous_target = self.macro_probe_write_target;
                self.macro_probe_write_target =
                    (*op == parser::AssignOp::Assign).then_some(target.span);
                let target_expr = self.lower_expression(left);
                self.macro_probe_write_target = previous_target;
                let target_expr = target_expr?;
                let empty_map = matches!(op, parser::AssignOp::Assign)
                    .then(|| self.empty_map_literal(right, Some(target_expr.expr_type)))
                    .flatten();
                let right: &Expr = empty_map.as_ref().unwrap_or(right);
                let widened = self.widen_function_literal(right, target_expr.expr_type);
                let right: &Expr = widened.as_ref().unwrap_or(right);
                // Same `@:multiType` propagation as Var declarations: when
                // the RHS is a bare `new C()`, the LHS's static type seeds
                // the type args so e.g. `values = new Map()` against a
                // `Map<String, V>` field still routes through StringMap.
                // Without this the field assignment elides at MIR lowering
                // and the constructor body becomes a no-op.
                let value_expr = {
                    let prev_hint = self.context.expected_new_type_hint;
                    self.context.expected_new_type_hint = Some(target_expr.expr_type);
                    // The LHS's static type is also the expected type of the
                    // RHS — disambiguates a bare enum-variant RHS
                    // (`v = Red` with `v:ColorA`).
                    self.expected_arg_type_stack
                        .push(Some(target_expr.expr_type));
                    let lambda_hint = {
                        let tt = self.context.type_table.borrow();
                        match tt.get(target_expr.expr_type).map(|t| &t.kind) {
                            Some(TypeKind::Function { params, .. }) => Some(params.clone()),
                            _ => None,
                        }
                    };
                    self.expected_lambda_params_stack.push(lambda_hint);
                    let result = self.with_tail_call_hints(
                        right,
                        matches!(op, parser::AssignOp::Assign).then_some(target_expr.expr_type),
                        |this| this.lower_expression(right),
                    );
                    self.expected_lambda_params_stack.pop();
                    self.expected_arg_type_stack.pop();
                    self.context.expected_new_type_hint = prev_hint;
                    result?
                };
                // A literal assigned takes the target's type, as a declaration's does.
                let value_expr = if matches!(op, parser::AssignOp::Assign)
                    && matches!(
                        value_expr.kind,
                        TypedExpressionKind::ObjectLiteral { .. }
                            | TypedExpressionKind::ArrayLiteral { .. }
                    ) {
                    self.retype_literal_to(value_expr, target_expr.expr_type)
                } else {
                    value_expr
                };
                // Into a `Null<A>` slot a value converts through A's `@:from`,
                // as a declaration's initializer does.
                let nullable_abstract_target = matches!(op, parser::AssignOp::Assign) && {
                    let inner = match self
                        .context
                        .type_table
                        .borrow()
                        .get(target_expr.expr_type)
                        .map(|t| &t.kind)
                    {
                        Some(crate::tast::core::TypeKind::Optional { inner_type }) => {
                            Some(*inner_type)
                        }
                        _ => None,
                    };
                    inner.is_some_and(|inner| self.abstract_symbol_of(inner).is_some())
                };
                let value_expr = if nullable_abstract_target {
                    self.coerce_arg_via_abstract_from(value_expr, Some(target_expr.expr_type))
                } else {
                    value_expr
                };

                // Monomorph rewrite: `var x = null` takes the type of its
                // first plain assignment that has one (`x = null` first keeps
                // waiting).
                if matches!(op, parser::AssignOp::Assign) {
                    if let TypedExpressionKind::Variable { symbol_id } = &target_expr.kind {
                        let from_closure = self
                            .null_decl_depth
                            .get(symbol_id)
                            .is_some_and(|d| *d < self.closure_depth);
                        if self.null_inferred.contains(symbol_id)
                            && (from_closure || self.null_read_in_closure.contains(symbol_id))
                        {
                            // A closure reads or writes it as Dynamic; storing
                            // the assigned type raw would break that access.
                            self.null_inferred.remove(symbol_id);
                            self.macro_source_types.remove(symbol_id);
                        } else if self.null_inferred.contains(symbol_id) {
                            if let Some(t) = self.null_local_binding(value_expr.expr_type) {
                                self.context.symbol_table.update_symbol_type(*symbol_id, t);
                                self.null_inferred.remove(symbol_id);
                                self.macro_source_types.remove(symbol_id);
                            }
                        }
                    }
                }

                // Keep read-modify-write intact until HIR can bind the target once.
                let operator = match op {
                    parser::AssignOp::Assign => BinaryOperator::Assign,
                    parser::AssignOp::AddAssign => BinaryOperator::AddAssign,
                    parser::AssignOp::SubAssign => BinaryOperator::SubAssign,
                    parser::AssignOp::MulAssign => BinaryOperator::MulAssign,
                    parser::AssignOp::DivAssign => BinaryOperator::DivAssign,
                    parser::AssignOp::ModAssign => BinaryOperator::ModAssign,
                    parser::AssignOp::AndAssign => BinaryOperator::AndAssign,
                    parser::AssignOp::OrAssign => BinaryOperator::OrAssign,
                    parser::AssignOp::XorAssign => BinaryOperator::XorAssign,
                    parser::AssignOp::ShlAssign => BinaryOperator::ShlAssign,
                    parser::AssignOp::ShrAssign => BinaryOperator::ShrAssign,
                    parser::AssignOp::UshrAssign => BinaryOperator::UshrAssign,
                };
                TypedExpressionKind::BinaryOp {
                    left: Box::new(target_expr),
                    operator,
                    right: Box::new(value_expr),
                }
            }
            ExprKind::New {
                type_path,
                params,
                args,
            } => {
                if let Some(construct) =
                    self.overloaded_construction(type_path, params, args, expression.span)?
                {
                    return self.lower_expression(&construct);
                }
                // Resolve the base class type from type_path.
                // `mut` because the `expected_new_type_hint` block below may
                // re-target construction to the concrete container when the
                // hint and base disagree (e.g. hint `StringMap<V>` from
                // `var m:Map<String,V>` annotation, base `Map` from
                // `new Map()` call site).
                let mut base_class_type_id =
                    self.resolve_type_path(type_path, Some(expression.span))?;
                let unresolved = matches!(
                    self.context
                        .type_table
                        .borrow()
                        .get(base_class_type_id)
                        .map(|ty| &ty.kind),
                    Some(TypeKind::Unknown | TypeKind::Placeholder { .. })
                );
                if unresolved && self.deferred_expansion_depth > 0 {
                    let name = type_path
                        .package
                        .iter()
                        .chain(std::iter::once(&type_path.name))
                        .chain(type_path.sub.iter())
                        .cloned()
                        .collect::<Vec<_>>()
                        .join(".");
                    let module =
                        crate::macro_system::context_api::MacroTyper::module_for_unresolved_type(
                            &mut super::macro_defer::DeferredMacroTyper {
                                lowering: self,
                                receiver: None,
                                expected: None,
                                inferred: None,
                            },
                            &name,
                        );
                    if let Some(type_name) = module {
                        return Err(LoweringError::UnresolvedType {
                            type_name,
                            location: self.context.create_location_from_span(expression.span),
                        });
                    }
                }
                if let Some(concrete) = self.native_class_behind_extern(base_class_type_id) {
                    base_class_type_id = concrete;
                }
                if let Some(symbol) = self.resolve_type_to_class_symbol(base_class_type_id) {
                    if let Some(built) =
                        self.generic_build_type(symbol, params, Some(args), expression.span)?
                    {
                        if let Some(Type::Path { path, params, .. }) = built {
                            self.generic_build_resolving.insert(symbol);
                            let result = self.lower_expression(&Expr {
                                kind: ExprKind::New {
                                    type_path: path,
                                    params,
                                    args: args.clone(),
                                },
                                span: expression.span,
                            });
                            self.generic_build_resolving.remove(&symbol);
                            return result;
                        }
                        return Err(LoweringError::SemanticError {
                            message: "generic build result is not constructible".to_string(),
                            location: self.context.create_location_from_span(expression.span),
                        });
                    }
                }
                // `new Alias()` over an Array typedef is an empty array of the target type.
                let array_target = {
                    let table = self.context.type_table.borrow();
                    let target = Self::resolve_alias_chain(&table, base_class_type_id);
                    (target != base_class_type_id
                        && matches!(
                            table.get(target).map(|t| &t.kind),
                            Some(TypeKind::Array { .. })
                        ))
                    .then_some(target)
                };
                if let Some(target) = array_target
                    && args.is_empty()
                {
                    let mut empty = self.lower_expression(&Expr {
                        kind: ExprKind::Array(Vec::new()),
                        span: expression.span,
                    })?;
                    empty.expr_type = target;
                    return Ok(empty);
                }
                // `new Alias(...)` over a plain class alias constructs that class.
                let mut aliased_class_name: Option<String> = None;
                {
                    let type_table = self.context.type_table.borrow();
                    if let Some(crate::tast::core::TypeKind::TypeAlias { type_args, .. }) =
                        type_table.get(base_class_type_id).map(|t| &t.kind)
                    {
                        let target = Self::resolve_alias_chain(&type_table, base_class_type_id);
                        if let Some(crate::tast::core::TypeKind::Class {
                            symbol_id,
                            type_args: class_args,
                        }) = type_table.get(target).map(|t| &t.kind)
                            && type_args.is_empty()
                            && class_args.is_empty()
                        {
                            aliased_class_name = self
                                .context
                                .symbol_table
                                .get_symbol(*symbol_id)
                                .and_then(|s| s.qualified_name.or(Some(s.name)))
                                .and_then(|n| self.context.string_interner.get(n))
                                .map(str::to_string);
                            base_class_type_id = target;
                        }
                    }
                }

                let mut type_args = params
                    .iter()
                    .map(|param| self.lower_type(param))
                    .collect::<Result<Vec<_>, _>>()?;
                let constructor_receiver = if !type_args.is_empty() {
                    let class = self.resolve_type_to_class_symbol(base_class_type_id);
                    class
                        .map(|symbol| {
                            self.context
                                .type_table
                                .borrow_mut()
                                .create_class_type(symbol, type_args.clone())
                        })
                        .unwrap_or(base_class_type_id)
                } else {
                    self.new_type_hint()
                        .filter(|hint| {
                            self.resolve_type_to_class_symbol(*hint)
                                == self.resolve_type_to_class_symbol(base_class_type_id)
                        })
                        .unwrap_or(base_class_type_id)
                };
                let constructor_target = self
                    .forwarded_constructor_type(constructor_receiver)
                    .unwrap_or(constructor_receiver);
                let ctor_params = self.constructor_param_types(constructor_target);
                let constructor_has_unbound_params = {
                    let table = self.context.type_table.borrow();
                    match table.get(constructor_receiver).map(|t| &t.kind) {
                        Some(
                            TypeKind::Class {
                                symbol_id,
                                type_args,
                            }
                            | TypeKind::Abstract {
                                symbol_id,
                                type_args,
                                ..
                            },
                        ) => {
                            type_args.is_empty()
                                && self
                                    .context
                                    .symbol_table
                                    .get_class_type_params(*symbol_id)
                                    .is_some_and(|params| !params.is_empty())
                        }
                        _ => false,
                    }
                };
                // A constructor's callback slots provide the same contextual
                // parameter types as ordinary calls. Unbound class parameters
                // are inferred from the argument instead.
                let ctor_optional = self.constructor_optional_flags(constructor_target);
                let formal_of = ctor_params
                    .as_deref()
                    .filter(|_| !constructor_has_unbound_params)
                    .and_then(|formals| {
                        self.skipped_optional_formals_for(&ctor_optional, args, formals)
                    });
                // A function literal whose parameters are written over the class's
                // unbound type parameters takes them from the other arguments,
                // which lower first, as a call's do.
                let is_literal = |e: &Expr| {
                    let mut e = e;
                    while let ExprKind::Paren(inner) = &e.kind {
                        e = inner;
                    }
                    matches!(e.kind, ExprKind::Function(_) | ExprKind::Arrow { .. })
                };
                let deferred: Vec<bool> = args
                    .iter()
                    .enumerate()
                    .map(|(index, arg)| {
                        constructor_has_unbound_params
                            && is_literal(arg)
                            && ctor_params
                                .as_ref()
                                .and_then(|ps| ps.get(index))
                                .is_some_and(|formal| {
                                    let table = self.context.type_table.borrow();
                                    match table
                                        .get(Self::resolve_alias_chain(&table, *formal))
                                        .map(|t| &t.kind)
                                    {
                                        Some(TypeKind::Function { params, .. }) => params
                                            .iter()
                                            .any(|p| self.type_mentions_type_param(&table, *p)),
                                        _ => false,
                                    }
                                })
                    })
                    .collect();
                let mut bindings: BTreeMap<SymbolId, TypeId> = BTreeMap::new();
                let mut lowered_args: Vec<Option<TypedExpression>> = vec![None; args.len()];
                for pass in [false, true] {
                    for (index, arg) in args.iter().enumerate() {
                        if deferred[index] != pass {
                            continue;
                        }
                        if pass {
                            // The literal's parameters, with what the earlier
                            // arguments bound substituted.
                            let hint = ctor_params.as_ref().and_then(|ps| ps.get(index)).and_then(
                                |formal| {
                                    let formal =
                                        self.substitute_bound_type_params(*formal, &bindings);
                                    let table = self.context.type_table.borrow();
                                    match table
                                        .get(Self::resolve_alias_chain(&table, formal))
                                        .map(|t| &t.kind)
                                    {
                                        Some(TypeKind::Function { params, .. }) => {
                                            Some(params.clone())
                                        }
                                        _ => None,
                                    }
                                },
                            );
                            self.expected_arg_type_stack.push(None);
                            self.expected_lambda_params_stack.push(hint);
                            let lowered = self.lower_expression(arg);
                            self.expected_lambda_params_stack.pop();
                            self.expected_arg_type_stack.pop();
                            lowered_args[index] = Some(lowered?);
                            continue;
                        }
                        let formal = formal_of.as_ref().map_or(index, |map| map[index]);
                        let expected = ctor_params
                            .as_ref()
                            .and_then(|ps| ps.get(formal))
                            .copied()
                            .filter(|_| !constructor_has_unbound_params)
                            .filter(|ty| {
                                !matches!(
                                    self.context.type_table.borrow().get(*ty).map(|t| &t.kind),
                                    Some(
                                        TypeKind::Dynamic
                                            | TypeKind::Unknown
                                            | TypeKind::Placeholder { .. }
                                    )
                                )
                            });
                        let lambda_hint = expected.and_then(|ty| {
                            let table = self.context.type_table.borrow();
                            match table
                                .get(Self::resolve_alias_chain(&table, ty))
                                .map(|t| &t.kind)
                            {
                                Some(TypeKind::Function { params, .. }) => Some(params.clone()),
                                _ => None,
                            }
                        });
                        // An unannotated `[]` local passed here takes the formal's
                        // element type, as a call argument does.
                        if let Some(formal) = expected {
                            self.try_bind_inferred_array_to_formal(arg, formal);
                        }
                        self.expected_arg_type_stack.push(expected);
                        self.expected_lambda_params_stack.push(lambda_hint);
                        let lowered = self.lower_expression(arg);
                        self.expected_lambda_params_stack.pop();
                        self.expected_arg_type_stack.pop();
                        let lowered = lowered?;
                        if constructor_has_unbound_params {
                            if let Some(formal) = ctor_params.as_ref().and_then(|ps| ps.get(index))
                            {
                                self.bind_type_params(*formal, lowered.expr_type, &mut bindings);
                            }
                        }
                        lowered_args[index] = Some(lowered);
                    }
                }
                let mut arg_exprs: Vec<TypedExpression> =
                    lowered_args.into_iter().flatten().collect();
                // Skipped optional formals travel as null.
                if let Some(map) = &formal_of {
                    let location = self.context.create_location_from_span(expression.span);
                    let mut placed = Vec::with_capacity(map.last().map_or(0, |l| l + 1));
                    for (arg, &f) in arg_exprs.into_iter().zip(map) {
                        while placed.len() < f {
                            placed.push(TypedExpression {
                                kind: TypedExpressionKind::Null,
                                expr_type: self.context.type_table.borrow().dynamic_type(),
                                usage: VariableUsage::Copy,
                                lifetime_id: crate::tast::LifetimeId::first(),
                                source_location: location.clone(),
                                metadata: ExpressionMetadata::default(),
                            });
                        }
                        placed.push(arg);
                    }
                    arg_exprs = placed;
                }
                let arg_exprs =
                    self.append_pos_infos(arg_exprs, ctor_params.as_deref(), expression);
                let arg_exprs = self.pack_rest_args(arg_exprs, ctor_params.as_deref(), expression);
                // An argument for an abstract-typed parameter goes through its `@:from`.
                // Only a parameter the class's type arguments bind is coerced to
                // its instance; a declared one converts where the call lowers.
                let declared_params = self.constructor_declared_param_types(constructor_target);
                let arg_exprs: Vec<TypedExpression> = match &ctor_params {
                    Some(params) => arg_exprs
                        .into_iter()
                        .enumerate()
                        .map(|(i, a)| {
                            let a = self.coerce_arg_via_abstract_to(a, params.get(i).copied());
                            let a = self.coerce_arg_via_abstract_from(a, params.get(i).copied());
                            // Literals inside a structure argument take the formal's
                            // field types; a top-level Int for a Float is the call's.
                            let a = match params.get(i).copied() {
                                Some(formal) => {
                                    // A formal over the class's type parameters is
                                    // bound by this argument, not imposed on it.
                                    let keep = {
                                        let tt = self.context.type_table.borrow();
                                        (a.expr_type == tt.int_type() && formal == tt.float_type())
                                            || self.type_mentions_type_param(&tt, formal)
                                    };
                                    if keep {
                                        a
                                    } else {
                                        self.retype_literal_to(a, formal)
                                    }
                                }
                                None => a,
                            };
                            let bound = declared_params
                                .as_ref()
                                .and_then(|declared| declared.get(i))
                                .is_some_and(|declared| {
                                    matches!(
                                        self.context
                                            .type_table
                                            .borrow()
                                            .get(*declared)
                                            .map(|t| &t.kind),
                                        Some(TypeKind::TypeParameter { .. })
                                    )
                                });
                            let a = if bound {
                                self.coerce_to_instantiated_formal(a, params.get(i).copied())
                            } else {
                                a
                            };
                            self.string_as_any(a, params.get(i).copied())
                        })
                        .collect(),
                    None => arg_exprs,
                };
                // If the call site omitted explicit `<...>` params (e.g.
                // `var m:Map<String,Int> = new Map();`), borrow them from
                // the surrounding `expected_new_type_hint` when the hint
                // is a generic instance of the same class. This is what
                // makes `@:multiType` resolution fire on bare `new Map()`
                // — without it the New site has zero type args and
                // `maybe_resolve_multitype_map` bails, leaving Map
                // unresolved and the whole containing function body
                // silently elided at MIR lowering.
                // Fill in `<...>` type args from `expected_new_type_hint`
                // when the call site omitted them. The hint comes from the
                // surrounding Var-declaration or Assign LHS type. We extract
                // (symbol, type_args) and copy them in when either:
                //   (a) hint and base classes match — straightforward
                //       `var m:Foo<Int> = new Foo()` propagation, or
                //   (b) base is the `Map` abstract and the hint is a
                //       Map-concrete (StringMap/IntMap/etc.) — the LHS
                //       annotation already underwent multiType resolution
                //       in `lower_type`, so the hint carries `[V]` (the
                //       concrete arity) but we want the abstract's
                //       `[K, V]` here so `maybe_resolve_multitype_map`
                //       below re-runs cleanly and supplies the right class
                //       name (`haxe.ds.StringMap`). Just-using-the-hint
                //       loses that name and the construction would fall
                //       through to a generic allocator.
                if type_args.is_empty() {
                    if let Some(hint_ty) = self.new_type_hint() {
                        let tt = self.context.type_table.borrow();
                        fn extract_sym_and_args(
                            tt: &crate::tast::core::TypeTable,
                            ty: TypeId,
                        ) -> Option<(SymbolId, Vec<TypeId>)> {
                            let info = tt.get(ty)?;
                            match &info.kind {
                                crate::tast::core::TypeKind::Class {
                                    symbol_id,
                                    type_args,
                                }
                                | crate::tast::core::TypeKind::Abstract {
                                    symbol_id,
                                    type_args,
                                    ..
                                }
                                | crate::tast::core::TypeKind::Interface {
                                    symbol_id,
                                    type_args,
                                    ..
                                } => Some((*symbol_id, type_args.clone())),
                                crate::tast::core::TypeKind::GenericInstance {
                                    base_type,
                                    type_args,
                                    ..
                                } => {
                                    let base_sym = tt.get(*base_type).and_then(|b| match &b.kind {
                                        crate::tast::core::TypeKind::Class {
                                            symbol_id, ..
                                        }
                                        | crate::tast::core::TypeKind::Abstract {
                                            symbol_id, ..
                                        }
                                        | crate::tast::core::TypeKind::Interface {
                                            symbol_id,
                                            ..
                                        } => Some(*symbol_id),
                                        _ => None,
                                    });
                                    base_sym.map(|s| (s, type_args.clone()))
                                }
                                _ => None,
                            }
                        }
                        let hint_parts = extract_sym_and_args(&tt, hint_ty);
                        let base_sym =
                            extract_sym_and_args(&tt, base_class_type_id).map(|(s, _)| s);
                        let base_is_abstract_map = matches!(
                            tt.get(base_class_type_id).map(|t| &t.kind),
                            Some(crate::tast::core::TypeKind::Abstract { .. })
                        ) && type_path.name == "Map";
                        // Is the hint itself a Map-family type? Cross-module,
                        // the field annotation `Map<K, V>` may NOT have been
                        // resolved to a concrete (StringMap / …) — the hint
                        // arrives as the *abstract* `Map` (or its TypeAlias)
                        // still carrying `[K, V]`, and `base_class_type_id`
                        // for `new Map()` may resolve to a TypeAlias rather
                        // than the Abstract, so `base_is_abstract_map` is
                        // false. Recognising the Map family on the hint side
                        // lets us recover `[K, V]` regardless of how the base
                        // resolved. Without this the New site has zero args,
                        // multiType resolution bails, and the construction
                        // falls through to `BalancedTree` (which fails to
                        // monomorphize cross-module → trap stub → SIGILL).
                        let hint_map_kind = hint_parts.as_ref().and_then(|(s, _)| {
                            self.context
                                .symbol_table
                                .get_symbol(*s)
                                .and_then(|sym| self.context.string_interner.get(sym.name))
                                .map(|n| n.to_string())
                        });
                        let constructing_map = type_path.name == "Map";
                        drop(tt);
                        if let Some((hint_sym, hint_args)) = hint_parts {
                            let hint_name = hint_map_kind.as_deref().unwrap_or("");
                            if Some(hint_sym) == base_sym && !hint_args.is_empty() {
                                type_args = hint_args;
                            } else if base_is_abstract_map && hint_args.len() == 1 {
                                // `Map<K, V>` was resolved to a concrete
                                // with arity 1 (StringMap<V> / IntMap<V>) —
                                // we lost K. There's no general way to
                                // recover it from the concrete, but we can
                                // re-derive from the concrete's class name.
                                if let Some(k_ty) =
                                    self.recover_map_key_type_from_concrete(hint_sym)
                                {
                                    type_args = vec![k_ty, hint_args[0]];
                                }
                            } else if base_is_abstract_map && hint_args.len() == 2 {
                                // `Map<K, V>` resolved to `ObjectMap<K, V>`
                                // / `EnumValueMap<K, V>` — both keep arity 2.
                                type_args = hint_args;
                            } else if constructing_map
                                && matches!(hint_name, "Map" | "EnumValueMap" | "ObjectMap")
                                && hint_args.len() == 2
                            {
                                // Cross-module fallback: hint is the abstract
                                // `Map<K, V>` (or an arity-2 concrete) still
                                // carrying both args. Use them directly so
                                // multiType resolution below picks the right
                                // concrete container from K's kind.
                                type_args = hint_args;
                            } else if constructing_map
                                && matches!(hint_name, "StringMap" | "IntMap")
                                && hint_args.len() == 1
                            {
                                // Cross-module: hint is an arity-1 concrete
                                // (StringMap<V> / IntMap<V>); recover K from
                                // the concrete's class identity.
                                if let Some(k_ty) =
                                    self.recover_map_key_type_from_concrete(hint_sym)
                                {
                                    type_args = vec![k_ty, hint_args[0]];
                                }
                            } else if constructing_map
                                && hint_args.len() == 2
                                && self.abstract_takes_map(hint_sym)
                            {
                                // The hint is an abstract that converts from
                                // `Map<K, V>`: its arguments are the map's.
                                type_args = hint_args;
                            }
                        }
                    }
                }

                // Fill in any argument the call site left out from the class's
                // declared default: `class Foo<T = String>` means `new Foo()`
                // binds T to String. Without it the parameter stays unresolved
                // and its values render as `<unknown type N>` -- wrong, and
                // silent.
                if let Some(base_sym) = {
                    let tt = self.context.type_table.borrow();
                    tt.get(base_class_type_id).and_then(|t| match &t.kind {
                        crate::tast::core::TypeKind::Class { symbol_id, .. } => Some(*symbol_id),
                        _ => None,
                    })
                } {
                    if let Some(defaults) = self
                        .context
                        .symbol_table
                        .get_class_type_param_defaults(base_sym)
                        .cloned()
                    {
                        // Only trailing positions can default, which is also the
                        // only place Haxe allows one.
                        for d in defaults.iter().skip(type_args.len()) {
                            match d {
                                Some(ty) => type_args.push(*ty),
                                None => break,
                            }
                        }
                    }
                }

                // If type arguments are provided, create an instantiated type
                // e.g., new Array<Thread<Int>>() should have type Array<Thread<Int>>, not just Array
                let actual_class_type = if !type_args.is_empty() {
                    // `new List<String>()`: top-level `List` is an alias of
                    // haxe.ds.List. Type it exactly as the annotation
                    // `var l:List<String>` would, through lower_type, so the
                    // result is the same TypeId every downstream lookup already
                    // knows. Minting a fresh class type here instead left the
                    // local typed as the bare alias with NO arguments, so a
                    // later `Null<T>` unboxing on it had nothing to resolve.
                    let aliased = {
                        let type_table = self.context.type_table.borrow();
                        matches!(
                            type_table.get(base_class_type_id).map(|ti| &ti.kind),
                            Some(crate::tast::core::TypeKind::TypeAlias { .. })
                        )
                    };
                    let via_annotation = if aliased && !params.is_empty() {
                        let as_annotation = parser::Type::Path {
                            path: type_path.clone(),
                            params: params.clone(),
                            span: expression.span,
                        };
                        self.lower_type(&as_annotation).ok().filter(|t| {
                            let tt = self.context.type_table.borrow();
                            tt.get(*t).is_some_and(|ti| ti.is_generic())
                        })
                    } else {
                        None
                    };
                    // An abstract keeps its arguments too: `new Vector<Float>(n)`
                    // is a `Vector<Float>`, which is what tells a later
                    // `v[i]` its element type.
                    let abstract_instance = {
                        let type_table = self.context.type_table.borrow();
                        match type_table.get(base_class_type_id).map(|t| &t.kind) {
                            Some(crate::tast::core::TypeKind::Abstract {
                                symbol_id,
                                underlying,
                                type_args: existing,
                            }) if existing.is_empty() || existing.len() == type_args.len() => {
                                Some((*symbol_id, *underlying))
                            }
                            _ => None,
                        }
                    };
                    let symbol_id_opt = {
                        let type_table = self.context.type_table.borrow();
                        if let Some(base_type_info) = type_table.get(base_class_type_id) {
                            match &base_type_info.kind {
                                crate::tast::core::TypeKind::Class { symbol_id, .. } => {
                                    Some((*symbol_id, false)) // (symbol_id, is_array)
                                }
                                crate::tast::core::TypeKind::Array { .. } => {
                                    Some((SymbolId::invalid(), true)) // Mark as array type
                                }
                                _ => None,
                            }
                        } else {
                            None
                        }
                    };
                    if let Some(t) = via_annotation {
                        t
                    } else if let Some((symbol_id, underlying)) = abstract_instance {
                        self.context.type_table.borrow_mut().create_abstract_type(
                            symbol_id,
                            underlying,
                            type_args.clone(),
                        )
                    } else if let Some((symbol_id, is_array)) = symbol_id_opt {
                        if is_array && type_args.len() == 1 {
                            self.context
                                .type_table
                                .borrow_mut()
                                .create_array_type(type_args[0])
                        } else if !is_array {
                            self.context
                                .type_table
                                .borrow_mut()
                                .create_class_type(symbol_id, type_args.clone())
                        } else {
                            base_class_type_id
                        }
                    } else {
                        base_class_type_id
                    }
                } else {
                    // No explicit type args — try to infer from constructor argument types
                    self.infer_type_args_from_constructor(base_class_type_id, &arg_exprs)
                        .unwrap_or(base_class_type_id)
                };

                // `@:multiType` abstract resolution. `Map<K, V>` in haxe-std is
                // declared as `@:multiType` and selects a concrete underlying
                // (StringMap / IntMap / EnumValueMap / ObjectMap) per K. We
                // don't parse `@:multiType` metadata yet, but the rule for
                // `haxe.ds.Map` is fixed and load-bearing — `new Map<String,
                // V>()` must construct a `StringMap<V>` (extern, routed
                // through `haxe_stringmap_*` runtime), not fall through to
                // `BalancedTree`. Anything else returns garbage at runtime
                // with no diagnostic (the typechecker silently picks the
                // first `IMap` implementer when no rule is honored). See
                // memory/feedback_no_silent_dispatch_fallthrough.md.
                let (final_class_type, final_type_args, final_class_name) =
                    self.maybe_resolve_multitype_map(actual_class_type, type_args, type_path);

                if let Some(built) = self.multitype_construction(
                    final_class_type,
                    &arg_exprs,
                    self.context.span_to_location(&expression.span),
                ) {
                    return Ok(built);
                }

                if let Some(underlying) = self.forwarded_constructor_type(final_class_type) {
                    let (type_arguments, builtin_name) = {
                        let table = self.context.type_table.borrow();
                        match table.get(underlying).map(|ty| &ty.kind) {
                            Some(
                                TypeKind::Class { type_args, .. }
                                | TypeKind::Abstract { type_args, .. }
                                | TypeKind::GenericInstance { type_args, .. },
                            ) => (type_args.clone(), None),
                            Some(TypeKind::Array { element_type }) => {
                                (vec![*element_type], Some("Array"))
                            }
                            Some(TypeKind::String) => (Vec::new(), Some("String")),
                            _ => (Vec::new(), None),
                        }
                    };
                    let class_name = self
                        .get_class_name_for_type(underlying)
                        .or_else(|| builtin_name.map(str::to_string))
                        .map(|name| self.context.intern_string(&name));
                    let kind = TypedExpressionKind::New {
                        class_type: underlying,
                        arguments: arg_exprs,
                        type_arguments,
                        class_name,
                    };
                    let usage = self.determine_variable_usage(&kind);
                    let lifetime_id = self.assign_lifetime(&kind, &final_class_type);
                    let metadata = self.analyze_expression_metadata(&kind);
                    return Ok(TypedExpression {
                        expr_type: final_class_type,
                        kind,
                        usage,
                        lifetime_id,
                        source_location: self.context.span_to_location(&expression.span),
                        metadata,
                    });
                }

                let generic = self.generic_construction(
                    final_class_type,
                    type_path,
                    params,
                    &arg_exprs,
                    expression.span,
                )?;
                let (final_class_type, final_type_args) = match generic {
                    Some(instance) => (instance, Vec::new()),
                    None => (final_class_type, final_type_args),
                };
                let generic_class_name =
                    self.generic_constructed_name(type_path, final_class_type, generic.is_some());
                let class_name_str = match generic_class_name
                    .or(final_class_name)
                    .or(aliased_class_name)
                {
                    Some(name) => name,
                    None if type_path.package.is_empty() => type_path.name.clone(),
                    None => format!("{}.{}", type_path.package.join("."), type_path.name),
                };
                let interned_class_name = self.context.string_interner.intern(&class_name_str);

                TypedExpressionKind::New {
                    class_type: final_class_type,
                    arguments: arg_exprs,
                    type_arguments: final_type_args,
                    class_name: Some(interned_class_name),
                }
            }
            // Cast doesn't exist in ExprKind, remove this variant
            ExprKind::Ternary {
                cond,
                then_expr,
                else_expr,
            } => {
                let cond_expr = self.lower_expression(cond)?;
                let mut then_expression = self.lower_expression(then_expr)?;
                let mut else_expression = self.lower_expression(else_expr)?;
                // `c ? 0 : 4.5` is a Float, as Haxe unifies the branches.
                self.widen_mixed_numeric(vec![&mut then_expression, &mut else_expression]);
                let else_expression = Some(Box::new(else_expression));

                TypedExpressionKind::Conditional {
                    condition: Box::new(cond_expr),
                    then_expr: Box::new(then_expression),
                    else_expr: else_expression,
                }
            }
            // `{}` where a value is expected is Haxe's empty object
            // declaration; the parser can only see an empty block. A Dynamic or
            // structural expectation says which it is: an empty block there was
            // a null, and every field written into it went nowhere.
            ExprKind::Block(block_elements)
                if block_elements.is_empty() && self.expects_object_value() =>
            {
                return self.lower_expression(&Expr {
                    kind: ExprKind::Object(Vec::new()),
                    span: expression.span,
                });
            }
            // `@:mergeBlock { .. }` inside a block contributes its elements to
            // the enclosing block, so its declarations stay in scope after it.
            ExprKind::Block(block_elements)
                if block_elements
                    .iter()
                    .any(|e| Self::merge_block_body(e).is_some()) =>
            {
                let mut merged = Vec::with_capacity(block_elements.len());
                for elem in block_elements {
                    match Self::merge_block_body(elem) {
                        Some(inner) => merged.extend(inner.iter().cloned()),
                        None => merged.push(elem.clone()),
                    }
                }
                return self.lower_expression(&Expr {
                    kind: ExprKind::Block(merged),
                    span: expression.span,
                });
            }
            ExprKind::Block(block_elements) => {
                // Handle block expressions with error recovery
                let mut statements = Vec::new();
                let block_scope = self.context.enter_scope(ScopeKind::Block);
                let map_uses = self.scan_map_ctor_uses(block_elements);
                self.map_first_uses.push(map_uses);

                for elem in block_elements {
                    match elem {
                        parser::BlockElement::Expr(expr) => {
                            // `@:meta var x = ..` declares `x` like a plain `var`.
                            let expr = match &expr.kind {
                                parser::ExprKind::Meta { expr: inner, .. }
                                    if matches!(
                                        inner.kind,
                                        parser::ExprKind::Var { .. }
                                            | parser::ExprKind::Final { .. }
                                    ) =>
                                {
                                    inner.as_ref()
                                }
                                _ => expr,
                            };
                            // Check if this is a variable declaration expression
                            match &expr.kind {
                                parser::ExprKind::Var { .. } | parser::ExprKind::Final { .. } => {
                                    // Variable declaration - lower as expression and convert to statement
                                    match self.lower_expression(expr) {
                                        Ok(typed_expr) => {
                                            // Extract the declaration info to create a proper statement
                                            if let TypedExpressionKind::VarDeclarationExpr {
                                                symbol_id,
                                                var_type,
                                                initializer,
                                            } = typed_expr.kind
                                            {
                                                statements.push(TypedStatement::VarDeclaration {
                                                    symbol_id,
                                                    var_type,
                                                    initializer: Some(*initializer),
                                                    mutability: crate::tast::symbols::Mutability::Mutable,
                                                    source_location: self
                                                        .context
                                                        .span_to_location(&expr.span),
                                                });
                                            } else if let TypedExpressionKind::FinalDeclarationExpr {
                                                symbol_id,
                                                var_type,
                                                initializer,
                                            } = typed_expr.kind
                                            {
                                                statements.push(TypedStatement::VarDeclaration {
                                                    symbol_id,
                                                    var_type,
                                                    initializer: Some(*initializer),
                                                    mutability: crate::tast::symbols::Mutability::Immutable,
                                                    source_location: self
                                                        .context
                                                        .span_to_location(&expr.span),
                                                });
                                            }
                                        }
                                        Err(e) => {
                                            // Collect error and continue processing other statements
                                            self.collected_errors.push(e);
                                        }
                                    }
                                }
                                parser::ExprKind::Return(_) => {
                                    // Return expression - convert to Return statement
                                    match self.lower_expression(expr) {
                                        Ok(typed_expr) => {
                                            if let TypedExpressionKind::Return { value } =
                                                typed_expr.kind
                                            {
                                                statements.push(TypedStatement::Return {
                                                    value: value.map(|v| *v),
                                                    source_location: self
                                                        .context
                                                        .span_to_location(&expr.span),
                                                });
                                            } else {
                                                // Fallback: wrap as expression statement
                                                statements.push(TypedStatement::Expression {
                                                    expression: typed_expr,
                                                    source_location: self
                                                        .context
                                                        .span_to_location(&expr.span),
                                                });
                                            }
                                        }
                                        Err(e) => {
                                            // Collect error and continue processing other statements
                                            self.collected_errors.push(e);
                                        }
                                    }
                                }
                                parser::ExprKind::Function(func) if !func.name.is_empty() => {
                                    match self.lower_named_local_function(expr, func) {
                                        Ok(declared) => statements.extend(declared),
                                        Err(e) => self.collected_errors.push(e),
                                    }
                                }
                                _ => {
                                    // Regular expression - lower and wrap in statement
                                    match self.lower_expression(expr) {
                                        Ok(typed_expr) => {
                                            statements.push(TypedStatement::Expression {
                                                expression: typed_expr,
                                                source_location: self
                                                    .context
                                                    .span_to_location(&expr.span),
                                            });
                                        }
                                        Err(e) => {
                                            // Collect error and continue processing other statements
                                            self.collected_errors.push(e);
                                        }
                                    }
                                }
                            }
                        }
                        parser::BlockElement::Import(_)
                        | parser::BlockElement::Using(_)
                        | parser::BlockElement::Conditional(_) => {
                            // Skip imports, using statements, and conditional compilation for now
                            // These should be handled at the module level
                        }
                    }
                }

                self.finish_inferred_maps(&mut statements);
                self.map_first_uses.pop();
                // Leave the block scope
                let parent_scope = self
                    .context
                    .scope_tree
                    .get_scope(block_scope)
                    .and_then(|scope| scope.parent_id)
                    .unwrap_or(ScopeId::first());
                self.context.current_scope = parent_scope;

                TypedExpressionKind::Block {
                    statements,
                    scope_id: block_scope,
                }
            }
            ExprKind::If {
                cond,
                then_branch,
                else_branch,
            } => {
                let cond_expr = self.lower_expression(cond)?;
                let mut then_expr = self.lower_expression(then_branch)?;
                let else_expr = if let Some(else_branch) = else_branch {
                    let mut otherwise = self.lower_expression(else_branch)?;
                    self.widen_mixed_numeric(vec![&mut then_expr, &mut otherwise]);
                    Some(Box::new(otherwise))
                } else {
                    None
                };

                TypedExpressionKind::Conditional {
                    condition: Box::new(cond_expr),
                    then_expr: Box::new(then_expr),
                    else_expr,
                }
            }
            ExprKind::While { cond, body } => {
                // Convert while expressions to statement form for proper CFG handling
                let cond_expr = self.lower_expression(cond)?;
                let body_stmt = self.convert_expression_to_statement(body)?;

                // Create a while statement and wrap it in a block expression
                let while_stmt = TypedStatement::While {
                    condition: cond_expr,
                    body: Box::new(body_stmt),
                    do_while: false,
                    source_location: SourceLocation::unknown(),
                };

                // Return block expression containing the while statement
                TypedExpressionKind::Block {
                    statements: vec![while_stmt],
                    scope_id: ScopeId::from_raw(self.context.next_scope_id()),
                }
            }
            ExprKind::DoWhile { body, cond } => {
                let body_stmt = self.convert_expression_to_statement(body)?;
                let cond_expr = self.lower_expression(cond)?;
                let while_stmt = TypedStatement::While {
                    condition: cond_expr,
                    body: Box::new(body_stmt),
                    do_while: true,
                    source_location: SourceLocation::unknown(),
                };
                TypedExpressionKind::Block {
                    statements: vec![while_stmt],
                    scope_id: ScopeId::from_raw(self.context.next_scope_id()),
                }
            }
            ExprKind::For {
                var,
                key_var,
                iter,
                body,
            } => {
                return self.lower_for_expression(expression, var, key_var.as_deref(), iter, body);
            }
            ExprKind::Array(elements) => {
                let previous_hint = self.context.expected_new_type_hint;
                let expected = self
                    .expected_arg_type_stack
                    .last()
                    .copied()
                    .flatten()
                    .or(previous_hint);
                let element_hint = expected.and_then(|ty| {
                    self.array_element_of(ty).or_else(|| {
                        let target = self.from_literal_target(ty)?;
                        self.array_element_of(target)
                    })
                });
                // A function literal element takes the element type's signature.
                let lambda_hint = element_hint.and_then(|ty| {
                    let table = self.context.type_table.borrow();
                    match table
                        .get(Self::resolve_alias_chain(&table, ty))
                        .map(|t| &t.kind)
                    {
                        Some(TypeKind::Function { params, .. }) => Some(params.clone()),
                        _ => None,
                    }
                });
                self.context.expected_new_type_hint = element_hint;
                self.expected_arg_type_stack.push(element_hint);
                self.expected_lambda_params_stack.push(lambda_hint);
                let lowered = elements
                    .iter()
                    .map(|elem| {
                        self.lower_value_expression(elem).map(|value| {
                            let value = self.coerce_arg_via_abstract_to(value, element_hint);
                            self.coerce_arg_via_abstract_from(value, element_hint)
                        })
                    })
                    .collect::<Result<Vec<_>, _>>();
                self.expected_lambda_params_stack.pop();
                self.expected_arg_type_stack.pop();
                self.context.expected_new_type_hint = previous_hint;
                let mut element_exprs = lowered?;
                // `[1, 2.5]` is Array<Float>, as is `[1, 2]` where one is expected.
                let float_expected = element_hint.is_some_and(|ty| {
                    let tt = self.context.type_table.borrow();
                    Self::resolve_alias_chain(&tt, ty) == tt.float_type()
                });
                self.widen_ints(element_exprs.iter_mut().collect(), float_expected);

                TypedExpressionKind::ArrayLiteral {
                    elements: element_exprs,
                }
            }
            ExprKind::Return(expr) => {
                let return_expr = if let Some(expr) = expr {
                    // A returned bare `new Map()` takes its type args from the
                    // declared return type, as a Var annotation supplies them.
                    let prev_hint = self.context.expected_new_type_hint;
                    self.context.expected_new_type_hint = self.context.expected_return_type;
                    let lowered =
                        self.lower_value_expression_of(expr, self.context.expected_return_type);
                    self.context.expected_new_type_hint = prev_hint;
                    let lowered = self
                        .coerce_arg_via_abstract_to(lowered?, self.context.expected_return_type);
                    let lowered = self
                        .coerce_arg_via_abstract_from(lowered, self.context.expected_return_type);
                    let mut lowered = match self.context.expected_return_type {
                        Some(ret) => self.retype_literal_to(lowered, ret),
                        None => lowered,
                    };
                    // GADT branches refine T independently; their join retains T.
                    if matches!(lowered.kind, TypedExpressionKind::Switch { .. })
                        && let Some(ret) = self.context.expected_return_type
                        && self.context.type_table.borrow().is_type_parameter(ret)
                    {
                        lowered.expr_type = ret;
                    }
                    Some(Box::new(lowered))
                } else {
                    None
                };

                TypedExpressionKind::Return { value: return_expr }
            }
            ExprKind::Break => TypedExpressionKind::Break,
            ExprKind::Continue => TypedExpressionKind::Continue,
            // Is doesn't exist in ExprKind, remove this variant
            ExprKind::Throw(expr) => {
                let expression = self.lower_expression(expr)?;
                TypedExpressionKind::Throw {
                    expression: Box::new(expression),
                }
            }
            ExprKind::Switch {
                expr,
                cases,
                default,
            } => {
                // Patterns lowered as guards read parts of the subject
                // expression, so its parts are bound to locals first and
                // evaluated once, in order. An array literal keeps its shape
                // (each element its own local, keeping its type); any other
                // subject that is not a plain name is bound whole.
                let plain = |e: &Expr| {
                    matches!(
                        e.kind,
                        ExprKind::Ident(_)
                            | ExprKind::This
                            | ExprKind::Int(_)
                            | ExprKind::Float(_)
                            | ExprKind::String(_)
                            | ExprKind::Bool(_)
                            | ExprKind::Null
                    )
                };
                let needs_binding = match &expr.kind {
                    ExprKind::Array(elements) => !elements.iter().all(|e| plain(e)),
                    _ => !plain(expr),
                };
                if needs_binding && cases.iter().any(|case| self.case_reads_subject_parts(case)) {
                    let span = expr.span;
                    let mut elements = Vec::new();
                    let mut bind = |value: &Expr, this: &mut Self| -> Expr {
                        if plain(value) {
                            return value.clone();
                        }
                        let name = format!("__switch_subject{}", this.context.next_scope_id());
                        elements.push(parser::BlockElement::Expr(Expr {
                            kind: ExprKind::Var {
                                name: name.clone(),
                                type_hint: None,
                                expr: Some(Box::new(value.clone())),
                                attrs: Default::default(),
                            },
                            span: value.span,
                        }));
                        Expr {
                            kind: ExprKind::Ident(name),
                            span: value.span,
                        }
                    };
                    let subject = match &expr.kind {
                        ExprKind::Array(items) => Expr {
                            kind: ExprKind::Array(items.iter().map(|e| bind(e, self)).collect()),
                            span,
                        },
                        _ => bind(expr, self),
                    };
                    elements.push(parser::BlockElement::Expr(Expr {
                        kind: ExprKind::Switch {
                            expr: Box::new(subject),
                            cases: cases.clone(),
                            default: default.clone(),
                        },
                        span: expression.span,
                    }));
                    let block = Expr {
                        kind: ExprKind::Block(elements),
                        span: expression.span,
                    };
                    return self.lower_expression(&block);
                }
                if let Some(cached) =
                    self.cache_switch_extractors(expr, cases, default, expression.span)
                {
                    return self.lower_expression(&cached);
                }
                // Lower the discriminant expression
                let discriminant = Box::new(self.lower_expression(expr)?);

                // Store the discriminant type for use in pattern matching
                // This allows resolving enum constructor names like "Some" to "Option.Some"
                let prev_switch_type = self.context.switch_discriminant_type;
                self.context.switch_discriminant_type = Some(
                    self.enum_abstract_value_type(&discriminant)
                        .unwrap_or(discriminant.expr_type),
                );
                if let Err(error) = self.type_switch_subject_from_cases(&discriminant, cases) {
                    self.context.switch_discriminant_type = prev_switch_type;
                    return Err(error);
                }
                // A macro probe types the switch as a value: its patterns must
                // bind consistently and cover the subject.
                if self.macro_probe_depth > 0
                    && let Err(error) =
                        self.macro_probe_check_patterns(&discriminant, cases, default.is_some())
                {
                    self.context.switch_discriminant_type = prev_switch_type;
                    return Err(error);
                }

                // Check if this is a switch expression or switch statement
                // In a switch expression, all cases must have expression values
                // In a switch statement, cases contain statements (like return)
                let is_expression = cases.iter().all(|case| {
                    // Check if the case body is a simple expression (not a block with statements)
                    !matches!(
                        &case.body.kind,
                        ExprKind::Block(_)
                            | ExprKind::Return(_)
                            | ExprKind::Break
                            | ExprKind::Continue
                            | ExprKind::Throw(_)
                    )
                });

                let result = if is_expression {
                    // Lower as switch expression
                    let mut typed_cases = Vec::with_capacity(cases.len());
                    for case in cases {
                        let typed_case = self.lower_refined_switch_case(case, expr, true)?;
                        typed_cases.push(typed_case);
                    }

                    // Lower the default case if present
                    let mut default_case = if let Some(default_expr) = default {
                        Some(Box::new(self.lower_expression(default_expr)?))
                    } else {
                        None
                    };
                    // An Int arm beside a Float one is a Float, as for `?:`.
                    let mut values: Vec<&mut TypedExpression> = typed_cases
                        .iter_mut()
                        .filter_map(|case| match &mut case.body {
                            TypedStatement::Expression { expression, .. } => Some(expression),
                            _ => None,
                        })
                        .collect();
                    values.extend(default_case.as_deref_mut());
                    self.widen_mixed_numeric(values);

                    TypedExpressionKind::Switch {
                        discriminant,
                        cases: typed_cases,
                        default_case,
                    }
                } else {
                    // Switch statement - lower as a block with switch statement
                    // For now, we'll lower it as a switch expression but mark it as void type
                    let mut typed_cases = Vec::with_capacity(cases.len());
                    for case in cases {
                        let typed_case = self.lower_refined_switch_case(case, expr, false)?;
                        typed_cases.push(typed_case);
                    }

                    // Lower the default case if present
                    let default_case = if let Some(default_expr) = default {
                        Some(Box::new(self.lower_expression(default_expr)?))
                    } else {
                        None
                    };

                    // Create a switch that returns void
                    TypedExpressionKind::Switch {
                        discriminant,
                        cases: typed_cases,
                        default_case,
                    }
                };

                // Restore previous switch type
                self.context.switch_discriminant_type = prev_switch_type;

                result
            }
            ExprKind::Try {
                expr,
                catches,
                finally_block,
            } => {
                // Lower the try expression
                let try_expr = Box::new(self.lower_expression(expr)?);

                // Lower catch clauses
                let mut catch_clauses = Vec::new();
                for catch in catches {
                    let typed_catch = self.lower_catch_clause(catch)?;
                    catch_clauses.push(typed_catch);
                }

                // Lower finally block if present
                let typed_finally = if let Some(finally_expr) = finally_block {
                    Some(Box::new(self.lower_expression(finally_expr)?))
                } else {
                    None
                };

                TypedExpressionKind::Try {
                    try_expr,
                    catch_clauses,
                    finally_block: typed_finally,
                }
            }
            ExprKind::This => {
                // Find current class context
                let this_type = if let Some(current_class) = self.context.class_context_stack.last()
                {
                    type_resolution::resolve_this_type(
                        &self.context.type_table,
                        self.context.symbol_table,
                        Some(*current_class),
                    )
                } else {
                    self.context.type_table.borrow().dynamic_type()
                };
                TypedExpressionKind::This { this_type }
            }
            ExprKind::Super => {
                // Find current class context and get super type
                let super_type =
                    if let Some(current_class) = self.context.class_context_stack.last() {
                        self.context
                            .symbol_table
                            .get_class_super_type(*current_class)
                            .or_else(|| {
                                self.parent_class_symbol(*current_class)
                                    .and_then(|parent| self.context.symbol_table.get_symbol(parent))
                                    .map(|parent| parent.type_id)
                            })
                            .unwrap_or_else(|| {
                                type_resolution::resolve_super_type(
                                    &self.context.type_table,
                                    self.context.symbol_table,
                                    Some(*current_class),
                                )
                            })
                    } else {
                        self.context.type_table.borrow().dynamic_type()
                    };
                TypedExpressionKind::Super { super_type }
            }
            ExprKind::Map(entries) => {
                // Map literal: ["key1" => value1, "key2" => value2]
                let expected = self
                    .expected_arg_type_stack
                    .last()
                    .copied()
                    .flatten()
                    .or(self.context.expected_new_type_hint);
                let expected_types = expected.and_then(|ty| self.map_literal_entry_types(ty));
                let mut typed_entries = Vec::with_capacity(entries.len());
                for (key_expr, value_expr) in entries {
                    let key = self.lower_value_expression(key_expr)?;
                    let value = self.lower_value_expression(value_expr)?;
                    let key_target = expected_types.map(|(key, _)| key);
                    let value_target = expected_types.map(|(_, value)| value);
                    let key = self.coerce_arg_via_abstract_to(key, key_target);
                    let key = self.coerce_arg_via_abstract_from(key, key_target);
                    let value = self.coerce_arg_via_abstract_to(value, value_target);
                    let value = self.coerce_arg_via_abstract_from(value, value_target);
                    typed_entries.push(TypedMapEntry {
                        key,
                        value,
                        source_location: self.context.create_location(),
                    });
                }
                // `["a" => 1, "b" => 2.5]` is Map<String, Float>.
                self.widen_mixed_numeric(typed_entries.iter_mut().map(|e| &mut e.value).collect());
                TypedExpressionKind::MapLiteral {
                    entries: typed_entries,
                }
            }
            ExprKind::Object(fields) => {
                // Object literal
                let expected = self.expected_arg_type_stack.last().copied().flatten();
                let target_fields = expected
                    .and_then(|ty| {
                        self.structure_fields(ty).or_else(|| {
                            let target = self.from_literal_target(ty)?;
                            self.structure_fields(target)
                        })
                    })
                    .unwrap_or_default();
                let mut typed_fields = Vec::with_capacity(fields.len());
                for field in fields {
                    let field_name = self.context.intern_string(&field.name);
                    let target = target_fields
                        .iter()
                        .find(|target| target.name == field_name)
                        .map(|target| target.type_id);
                    // A function literal takes its untyped parameters from the
                    // expected structure's field, as a call argument does; a
                    // macro may have wrapped it in parentheses or metadata, and
                    // it may be an arm of a conditional.
                    fn function_literal(expr: &Expr) -> bool {
                        match &expr.kind {
                            ExprKind::Paren(inner) | ExprKind::Meta { expr: inner, .. } => {
                                function_literal(inner)
                            }
                            ExprKind::Ternary {
                                then_expr,
                                else_expr,
                                ..
                            } => function_literal(then_expr) || function_literal(else_expr),
                            ExprKind::Function(_) | ExprKind::Arrow { .. } => true,
                            _ => false,
                        }
                    }
                    let lambda_hint = function_literal(&field.expr)
                        .then(|| expected.and_then(|t| self.expected_field_params(t, &field.name)))
                        .flatten();
                    let previous_hint = self.context.expected_new_type_hint;
                    self.context.expected_new_type_hint = target;
                    self.expected_arg_type_stack.push(target);
                    let value = if lambda_hint.is_some() {
                        self.expected_lambda_params_stack.push(lambda_hint);
                        let value = self.lower_expression(&field.expr);
                        self.expected_lambda_params_stack.pop();
                        value
                    } else {
                        self.lower_value_expression_of(&field.expr, target)
                    };
                    self.expected_arg_type_stack.pop();
                    self.context.expected_new_type_hint = previous_hint;
                    let value = self.coerce_arg_via_abstract_to(value?, target);
                    let value = self.coerce_arg_via_abstract_from(value, target);
                    // A `Null<T>` into a `T` field is stored as the `T` it holds.
                    let value = match target {
                        Some(target) if self.is_nullable_of(value.expr_type, target) => {
                            TypedExpression {
                                expr_type: target,
                                kind: TypedExpressionKind::Cast {
                                    expression: Box::new(value.clone()),
                                    target_type: target,
                                    cast_kind: CastKind::Implicit,
                                },
                                ..value
                            }
                        }
                        _ => value,
                    };
                    typed_fields.push(TypedObjectField {
                        name: field_name,
                        value,
                        source_location: self.context.create_location(),
                    });
                }
                TypedExpressionKind::ObjectLiteral {
                    fields: typed_fields,
                }
            }
            ExprKind::StringInterpolation(parts) => {
                let mut typed_parts = Vec::new();
                for part in parts {
                    match part {
                        parser::StringPart::Literal(text) => {
                            typed_parts.push(StringInterpolationPart::String(text.clone()));
                        }
                        parser::StringPart::Interpolation(expr) => {
                            let typed_expr = self.lower_expression(expr)?;
                            typed_parts.push(StringInterpolationPart::Expression(typed_expr));
                        }
                    }
                }
                TypedExpressionKind::StringInterpolation { parts: typed_parts }
            }
            ExprKind::Paren(expr) => {
                // A parenthesised expression is a value: `({})` is an empty object.
                if matches!(&expr.kind, ExprKind::Block(elements) if elements.is_empty()) {
                    let empty_object = Expr {
                        kind: ExprKind::Object(Vec::new()),
                        span: expr.span,
                    };
                    return self.lower_expression(&empty_object);
                }
                return self.lower_expression(expr);
            }
            ExprKind::Tuple(elements) => {
                // Standalone tuple without a known target type — desugar to array literal.
                // e.g., (1, 2, 3) becomes [1, 2, 3]
                let array_expr = parser::Expr {
                    kind: parser::ExprKind::Array(elements.clone()),
                    span: expression.span,
                };
                return self.lower_expression(&array_expr);
            }
            // `f(...array)`: the array stands for the rest parameter, typed
            // `haxe.Rest<T>` so the call packs nothing around it.
            ExprKind::Spread(inner) => {
                let typed = self.lower_expression(inner)?;
                let elem = {
                    let tt = self.context.type_table.borrow();
                    match tt.get(typed.expr_type).map(|t| &t.kind) {
                        Some(crate::tast::core::TypeKind::Array { element_type }) => {
                            Some(*element_type)
                        }
                        _ => None,
                    }
                };
                let Some(rest_ty) = elem.and_then(|e| self.rest_type_of(e)) else {
                    return Ok(typed);
                };
                return Ok(TypedExpression {
                    expr_type: rest_ty,
                    kind: TypedExpressionKind::Cast {
                        expression: Box::new(typed),
                        target_type: rest_ty,
                        cast_kind: CastKind::Implicit,
                    },
                    usage: VariableUsage::Copy,
                    lifetime_id: crate::tast::LifetimeId::first(),
                    source_location: self.context.create_location_from_span(expression.span),
                    metadata: ExpressionMetadata::default(),
                });
            }
            ExprKind::Cast { expr, type_hint } => {
                // A cast's operand is a value: `cast {}` is an empty object.
                let empty_object;
                let expr = match &expr.kind {
                    ExprKind::Block(elements) if elements.is_empty() => {
                        empty_object = Expr {
                            kind: ExprKind::Object(Vec::new()),
                            span: expr.span,
                        };
                        &empty_object
                    }
                    _ => expr.as_ref(),
                };
                let typed_expr = self.lower_expression(expr)?;
                let (target_type, cast_kind) = if let Some(hint) = type_hint {
                    // cast(expr, Type) — safe/explicit cast
                    (self.lower_type(hint)?, CastKind::Explicit)
                } else {
                    // `cast expr` takes its type from the context — `var a:A =
                    // cast e` is a cast to A. Typing it Dynamic instead loses
                    // that, and every later use of the binding then takes the
                    // Dynamic path: a field read would unbox a value that was
                    // never boxed and dereference the result.
                    // Scalar, class, interface and type-parameter targets are
                    // adopted as is; an abstract as its underlying type, since `cast`
                    // reinterprets and never runs the abstract's @:from.
                    let from_context = self
                        .expected_arg_type_stack
                        .last()
                        .copied()
                        .flatten()
                        .or(self.context.expected_return_type)
                        .and_then(|ty| {
                            let kind = self
                                .context
                                .type_table
                                .borrow()
                                .get(ty)
                                .map(|t| t.kind.clone());
                            match kind {
                                Some(
                                    TypeKind::Int
                                    | TypeKind::Float
                                    | TypeKind::Bool
                                    | TypeKind::String,
                                )
                                | Some(TypeKind::Class { .. })
                                | Some(TypeKind::Interface { .. })
                                | Some(TypeKind::Function { .. })
                                | Some(TypeKind::TypeParameter { .. }) => Some(ty),
                                Some(TypeKind::Abstract {
                                    underlying: Some(underlying),
                                    ..
                                }) => Some(underlying),
                                Some(TypeKind::Abstract {
                                    symbol_id,
                                    underlying: None,
                                    ..
                                }) => {
                                    let underlying = {
                                        let tt = self.context.type_table.borrow();
                                        let declaration =
                                            self.context.symbol_table.get_symbol(symbol_id)?;
                                        let TypeKind::Abstract {
                                            underlying: Some(underlying),
                                            ..
                                        } = &tt.get(declaration.type_id)?.kind
                                        else {
                                            return None;
                                        };
                                        matches!(
                                            tt.get(*underlying).map(|t| &t.kind),
                                            Some(TypeKind::Function { .. })
                                        )
                                        .then_some(*underlying)?
                                    };
                                    Some(self.substitute_receiver_type(underlying, ty))
                                }
                                _ => None,
                            }
                        });
                    match from_context {
                        Some(ty) => (ty, CastKind::Unsafe),
                        None => (
                            self.context.type_table.borrow().dynamic_type(),
                            CastKind::Unsafe,
                        ),
                    }
                };
                TypedExpressionKind::Cast {
                    expression: Box::new(typed_expr),
                    target_type,
                    cast_kind,
                }
            }
            ExprKind::TypeCheck { expr, type_hint } => {
                // (expr : Type) is a type check hint — returns the value (not a boolean).
                // It asserts at compile time that expr is compatible with Type.
                // At runtime, it acts as an implicit cast (identity for same type, coercion otherwise).
                let target_type = self.lower_type(type_hint)?;
                self.expected_arg_type_stack.push(Some(target_type));
                let lowered = self.lower_value_expression_of(expr, Some(target_type));
                self.expected_arg_type_stack.pop();
                let typed_expr = self.retype_literal_to(lowered?, target_type);

                TypedExpressionKind::Cast {
                    expression: Box::new(typed_expr),
                    target_type,
                    cast_kind: CastKind::Checked,
                }
            }
            ExprKind::Function(func) => {
                if let Some(rewritten) = Self::literal_with_entry_defaults(func)
                    .or_else(|| Self::literal_with_inferred_rest(func))
                {
                    return self.lower_expression(&Expr {
                        kind: ExprKind::Function(rewritten),
                        span: expression.span,
                    });
                }
                // Function expression/lambda - create a new scope for the function body
                let function_scope = self.context.enter_scope(ScopeKind::Function);
                let generic = !func.type_params.is_empty();
                if generic {
                    let map = self.function_type_parameter_map(&func.type_params)?;
                    self.context.push_type_parameters(map);
                }

                // If the surrounding call set up an expected lambda signature
                // (e.g. `parallelFor(3, function(i, n) {...})` where the
                // formal param is `fn:(idx:Int, node:Int)->Void`), use the
                // expected param types to fill in any *untyped* lambda
                // parameters. Without this, untyped params default to
                // `Dynamic` and MIR ends up with `*void` formal types — the
                // caller passes i32 args reinterpreted as pointers and the
                // body dereferences address 0/1/2 producing "null" garbage.
                let expected_params = self
                    .expected_lambda_params_stack
                    .last()
                    .and_then(|p| p.clone());
                // With no expected signature, an unannotated parameter takes
                // what its operator uses in the body imply, as Haxe would.
                let unbound_hint = |slf: &Self, i: usize| {
                    expected_params
                        .as_ref()
                        .and_then(|ps| ps.get(i))
                        .is_none_or(|ty| slf.is_unbound_callee_parameter(*ty))
                };
                let inferred_params = match (&expected_params, &func.body) {
                    (hint, Some(body))
                        if hint.is_none()
                            || (0..func.params.len()).any(|i| unbound_hint(self, i)) =>
                    {
                        let names: Vec<&str> = func
                            .params
                            .iter()
                            .enumerate()
                            .filter(|(i, p)| p.type_hint.is_none() && unbound_hint(self, *i))
                            .map(|(_, p)| p.name.as_str())
                            .collect();
                        let mut out = BTreeMap::new();
                        self.apply_param_operator_uses(
                            body,
                            &names,
                            func.params
                                .iter()
                                .map(|p| (p.name.as_str(), p.type_hint.as_ref())),
                            func.return_type.as_ref(),
                            &std::collections::BTreeSet::new(),
                            &mut out,
                        );
                        out
                    }
                    _ => BTreeMap::new(),
                };

                // Lower parameters - they will be automatically registered in the function scope
                let mut parameters = Vec::new();
                for (i, param) in func.params.iter().enumerate() {
                    let key = self.context.intern_string(&param.name);
                    let expected_ty = expected_params
                        .as_ref()
                        .and_then(|ps| ps.get(i).copied())
                        .filter(|ty| {
                            !self.is_unbound_callee_parameter(*ty)
                                || !inferred_params.contains_key(&key)
                        })
                        .or_else(|| inferred_params.get(&key).copied());
                    let param_result = if param.type_hint.is_none() && expected_ty.is_some() {
                        self.lower_function_param_with_type(param, expected_ty.unwrap())?
                    } else {
                        self.lower_function_param(param)?
                    };
                    parameters.push(param_result);
                }

                let body_return_hint = match &func.return_type {
                    Some(annotation) => Some(self.lower_type(annotation)?),
                    None => self.lambda_body_return_hint(),
                };
                // A lambda body uses its own result context, not the enclosing function type.
                let previous_return = self.context.expected_return_type;
                self.context.expected_return_type = body_return_hint;
                self.expected_arg_type_stack.push(body_return_hint);
                let body = if let Some(body_expr) = &func.body {
                    self.lower_function_body(body_expr)
                } else {
                    Ok(Vec::new())
                };
                self.expected_arg_type_stack.pop();
                self.context.expected_return_type = previous_return;
                let body = body?;

                // Determine return type: explicit annotation > infer from body > void
                let return_type = if let Some(ret_type) = &func.return_type {
                    self.lower_type(ret_type)?
                } else if func
                    .body
                    .as_deref()
                    .is_some_and(crate::tast::ast_lowering::has_bare_return)
                {
                    self.context.type_table.borrow().void_type()
                } else {
                    let inferred = self.infer_return_type_from_body(&body);
                    self.expected_lambda_return(inferred)
                };

                // Exit the function scope
                if generic {
                    self.context.pop_type_parameters();
                }
                self.context.exit_scope();

                TypedExpressionKind::FunctionLiteral {
                    parameters,
                    body,
                    return_type,
                }
            }
            ExprKind::Arrow { params, expr } => {
                // Arrow function: x -> x * 2 or (x:Int) -> x * 2
                let function_scope = self.context.enter_scope(ScopeKind::Function);

                // Same expected-types-from-surrounding-call mechanism as
                // ExprKind::Function above — see that branch for rationale.
                let expected_params = self
                    .expected_lambda_params_stack
                    .last()
                    .and_then(|p| p.clone());
                let unbound_hint = |slf: &Self, i: usize| {
                    expected_params
                        .as_ref()
                        .and_then(|ps| ps.get(i))
                        .is_none_or(|ty| slf.is_unbound_callee_parameter(*ty))
                };
                let inferred_params = if (0..params.len()).any(|i| unbound_hint(self, i)) {
                    let names: Vec<&str> = params
                        .iter()
                        .enumerate()
                        .filter(|(i, p)| p.type_hint.is_none() && unbound_hint(self, *i))
                        .map(|(_, p)| p.name.as_str())
                        .collect();
                    let mut out = BTreeMap::new();
                    self.apply_param_operator_uses(
                        expr,
                        &names,
                        params
                            .iter()
                            .map(|p| (p.name.as_str(), p.type_hint.as_ref())),
                        None,
                        &std::collections::BTreeSet::new(),
                        &mut out,
                    );
                    out
                } else {
                    BTreeMap::new()
                };

                let mut typed_params = Vec::new();
                for (i, param) in params.iter().enumerate() {
                    let param_interned = self.context.string_interner.intern(&param.name);

                    // Use type annotation if present, then expected-from-context,
                    // then the body's operator uses, otherwise fall back to dynamic.
                    let param_type = if let Some(ref type_hint) = param.type_hint {
                        self.lower_type(type_hint)?
                    } else if let Some(expected) = expected_params
                        .as_ref()
                        .and_then(|ps| ps.get(i).copied())
                        .filter(|ty| {
                            !self.is_unbound_callee_parameter(*ty)
                                || !inferred_params.contains_key(&param_interned)
                        })
                    {
                        expected
                    } else if let Some(inferred) = inferred_params.get(&param_interned) {
                        *inferred
                    } else {
                        self.context.type_table.borrow().dynamic_type()
                    };

                    // Create symbol WITH the correct type so body expressions
                    // (like x * 2) resolve the variable to the right type
                    let param_symbol = self.context.symbol_table.create_variable_with_type(
                        param_interned,
                        self.context.current_scope,
                        param_type,
                    );

                    typed_params.push(TypedParameter {
                        symbol_id: param_symbol,
                        name: param_interned,
                        param_type,
                        is_optional: false,
                        default_value: None,
                        mutability: crate::tast::symbols::Mutability::Immutable,
                        ownership: Default::default(),
                        source_location: self.context.span_to_location(&expression.span),
                    });
                }

                // Lower arrow body in the new scope
                // For block bodies like () -> { ...; return x; }, use lower_function_body
                // to get flat statements so return type inference works correctly.
                // For simple expressions like () -> x * 2, lower as expression directly.
                // A block body without `return` yields its last expression.
                let mut tail_is_value = false;
                let body_return_hint = self.lambda_body_return_hint();
                let previous_return = self.context.expected_return_type;
                self.context.expected_return_type = body_return_hint;
                self.expected_arg_type_stack.push(body_return_hint);
                // `() -> new Map()` builds the map the expected return type names.
                let previous_new_hint = self.context.expected_new_type_hint;
                if !matches!(&expr.kind, ExprKind::Block(_)) {
                    self.context.expected_new_type_hint = body_return_hint;
                }
                let lowered: Result<_, LoweringError> = (|| {
                    if matches!(&expr.kind, ExprKind::Block(_)) {
                        let body = self.lower_function_body(expr)?;
                        let mut return_type = self.infer_return_type_from_body(&body);
                        let void = self.context.type_table.borrow().void_type();
                        // An arrow's block is its value: the tail is returned even
                        // beside early `return`s, which type the result first.
                        if !crate::tast::ast_lowering::has_bare_return(expr) {
                            if let Some(TypedStatement::Expression { expression, .. }) = body.last()
                            {
                                if expression.expr_type != void && expression.expr_type.is_valid() {
                                    if return_type == void {
                                        return_type = expression.expr_type;
                                    }
                                    tail_is_value = true;
                                }
                            }
                        }
                        Ok((body, return_type))
                    } else {
                        let body_expr = self.lower_expression(expr)?;
                        let return_type = body_expr.expr_type;
                        let body = vec![TypedStatement::Expression {
                            expression: body_expr.clone(),
                            source_location: body_expr.source_location,
                        }];
                        Ok((body, return_type))
                    }
                })();
                self.context.expected_new_type_hint = previous_new_hint;
                self.expected_arg_type_stack.pop();
                self.context.expected_return_type = previous_return;
                let (mut body, return_type) = lowered?;
                // A callback expected to return Void discards its body's value.
                let expects_void = body_return_hint.is_some_and(|hint| {
                    let table = self.context.type_table.borrow();
                    Self::resolve_alias_chain(&table, hint) == table.void_type()
                });
                let return_type =
                    if crate::tast::ast_lowering::has_bare_return(expr) || expects_void {
                        self.context.type_table.borrow().void_type()
                    } else {
                        self.expected_lambda_return(return_type)
                    };
                if tail_is_value && return_type != self.context.type_table.borrow().void_type() {
                    if let Some(TypedStatement::Expression {
                        expression,
                        source_location,
                    }) = body.pop()
                    {
                        body.push(TypedStatement::Return {
                            value: Some(expression),
                            source_location,
                        });
                    }
                }

                // Exit the function scope
                self.context.exit_scope();

                TypedExpressionKind::FunctionLiteral {
                    parameters: typed_params,
                    body,
                    return_type,
                }
            }
            ExprKind::Var {
                name,
                type_hint,
                expr,
                ..
            } => {
                // Variable declaration as expression: `var x = 5` returns 5
                let var_name = self.context.intern_string(name);

                // Resolve target type FIRST for type-directed desugaring (e.g., tuples)
                let declared_type = if let Some(th) = type_hint {
                    Some(self.lower_type(th)?)
                } else {
                    None
                };
                let widened: Option<Box<Expr>> = match (expr, declared_type) {
                    (Some(init), Some(target)) => {
                        self.widen_function_literal(init, target).map(Box::new)
                    }
                    _ => None,
                };
                let expr: &Option<Box<Expr>> = if widened.is_some() { &widened } else { expr };

                // Check for tuple → SIMD4f.make() desugaring
                if let (Some(init_expr), Some(target_ty)) = (expr.as_ref(), declared_type) {
                    if let ExprKind::Tuple(elements) = &init_expr.kind {
                        if let Some(desugared) =
                            self.try_desugar_tuple_to_make(elements, target_ty, expression)?
                        {
                            // Successfully desugared tuple to a static method call.
                            // Wrap in VarDeclarationExpr.
                            let var_symbol = self.context.symbol_table.create_variable_with_type(
                                var_name,
                                self.context.current_scope,
                                target_ty,
                            );
                            if let Some(scope) = self
                                .context
                                .scope_tree
                                .get_scope_mut(self.context.current_scope)
                            {
                                scope.add_symbol(var_symbol, var_name);
                            }
                            return Ok(TypedExpression {
                                kind: TypedExpressionKind::VarDeclarationExpr {
                                    symbol_id: var_symbol,
                                    var_type: target_ty,
                                    initializer: Box::new(desugared),
                                },
                                expr_type: target_ty,
                                usage: VariableUsage::Copy,
                                lifetime_id: LifetimeId::from_raw(1),
                                source_location: self.context.span_to_location(&expression.span),
                                metadata: ExpressionMetadata::default(),
                            });
                        }
                    }
                }

                // An empty `[]` declared as a Map is Haxe's empty-map literal, not an
                // empty array. Built as an array it produced a HaxeArray whose static
                // type said Map, so the two disagreed: `m[k] = v` dispatched on the
                // static type to the map setter while the object underneath was an
                // array, and the value went nowhere.
                //
                // `Map<K,V>` resolves to the CONCRETE map class for its key --
                // StringMap, IntMap, ObjectMap, EnumValueMap -- so the check is on
                // those names, not on "Map", and the constructed class is whichever
                // one the type already picked.
                //
                // Only the EMPTY literal is redirected: a non-empty `[a, b]` is an
                // array whatever the hint says, and `[k => v]` is a Map node already.
                if let (Some(init_expr), Some(target_ty)) = (expr.as_ref(), declared_type) {
                    if matches!(&init_expr.kind, ExprKind::Array(e) if e.is_empty()) {
                        let map_class = self.map_class_name(target_ty);
                        if let Some(class_name) = map_class {
                            let ctor = parser::Expr {
                                kind: ExprKind::New {
                                    type_path: parser::TypePath {
                                        package: Vec::new(),
                                        name: class_name,
                                        sub: None,
                                    },
                                    params: Vec::new(),
                                    args: Vec::new(),
                                },
                                span: init_expr.span,
                            };
                            let rebuilt = parser::Expr {
                                kind: ExprKind::Var {
                                    name: name.clone(),
                                    type_hint: type_hint.clone(),
                                    expr: Some(Box::new(ctor)),
                                    attrs: Default::default(),
                                },
                                span: expression.span,
                            };
                            return self.lower_expression(&rebuilt);
                        }
                    }
                }

                // Resolve literal @:from conversions while their source type arguments exist.
                // The cast retains the declared storage type for MIR lowering.
                if let (Some(init_expr), Some(target_ty)) = (expr.as_ref(), declared_type) {
                    let needs_cast = self.is_abstract_type(target_ty)
                        && matches!(&init_expr.kind, ExprKind::Array(_) | ExprKind::Object(_));
                    if needs_cast {
                        // Lower the initializer, then wrap in an implicit cast to the abstract type
                        let array_expr = self.lower_expression(init_expr)?;
                        let array_expr =
                            self.coerce_arg_via_abstract_from(array_expr, Some(target_ty));
                        let cast_expr = TypedExpression {
                            kind: TypedExpressionKind::Cast {
                                expression: Box::new(array_expr),
                                target_type: target_ty,
                                cast_kind: crate::tast::node::CastKind::Implicit,
                            },
                            expr_type: target_ty,
                            usage: VariableUsage::Copy,
                            lifetime_id: LifetimeId::from_raw(1),
                            source_location: self.context.span_to_location(&expression.span),
                            metadata: ExpressionMetadata::default(),
                        };
                        let var_symbol = self.context.symbol_table.create_variable_with_type(
                            var_name,
                            self.context.current_scope,
                            target_ty,
                        );
                        if let Some(scope) = self
                            .context
                            .scope_tree
                            .get_scope_mut(self.context.current_scope)
                        {
                            scope.add_symbol(var_symbol, var_name);
                        }
                        return Ok(TypedExpression {
                            kind: TypedExpressionKind::VarDeclarationExpr {
                                symbol_id: var_symbol,
                                var_type: target_ty,
                                initializer: Box::new(cast_expr),
                            },
                            expr_type: target_ty,
                            usage: VariableUsage::Copy,
                            lifetime_id: LifetimeId::from_raw(1),
                            source_location: self.context.span_to_location(&expression.span),
                            metadata: ExpressionMetadata::default(),
                        });
                    }
                }

                // Lower initializer expression first if it exists.
                //
                // Pass the declared type as an `expected_new_type_hint` so a
                // bare `new C()` initializer can pick up type arguments from
                // the variable's annotation. This matters for `@:multiType`
                // abstracts like `Map`: `var m:Map<String,Int> = new Map()`
                // must resolve to `StringMap<Int>`, but without the hint the
                // New site sees zero type args and falls through to the
                // (broken) abstract path. Restored on the way out — nested
                // declarations shouldn't leak their hint.
                let initializer = if let Some(init_expr) = expr {
                    let prev_hint = self.context.expected_new_type_hint;
                    let map_hint = if declared_type.is_none() {
                        self.map_ctor_hint(name, init_expr)
                    } else {
                        None
                    };
                    self.context.expected_new_type_hint = declared_type.or(map_hint);
                    // The annotation is also the expected type of the whole
                    // initializer — lets a bare enum-variant identifier
                    // (`var v:ColorA = Red`) disambiguate against same-named
                    // variants on other enums.
                    // A declared function type also types an untyped lambda
                    // initializer's parameters, as a call's formal does for its
                    // lambda argument.
                    let lambda_hint: Option<Vec<TypeId>> = declared_type.and_then(|dt| {
                        let tt = self.context.type_table.borrow();
                        match tt.get(dt).map(|t| &t.kind) {
                            Some(crate::tast::core::TypeKind::Function { params, .. }) => {
                                Some(params.clone())
                            }
                            _ => None,
                        }
                    });
                    self.expected_lambda_params_stack.push(lambda_hint);
                    self.expected_arg_type_stack.push(declared_type);
                    let prev_expected =
                        self.enter_var_init(init_expr, declared_type, type_hint.as_ref());
                    let result = self.lower_value_expression_of(init_expr, declared_type);
                    self.var_init_expected = prev_expected;
                    self.expected_arg_type_stack.pop();
                    self.expected_lambda_params_stack.pop();
                    self.context.expected_new_type_hint = prev_hint;
                    let result = result?;
                    let result = match self.lower_macro_from(init_expr, &result, declared_type)? {
                        Some(converted) => converted,
                        None => result,
                    };
                    let result = self.coerce_arg_via_abstract_to(result, declared_type);
                    // An initializer converts to its declared type as an argument
                    // does to its formal.
                    let result = self.coerce_arg_via_abstract_from(result, declared_type);
                    match declared_type {
                        Some(dt) => self.retype_literal_to(result, dt),
                        None => result,
                    }
                } else {
                    // Default to null if no initializer
                    TypedExpression {
                        kind: TypedExpressionKind::Null,
                        expr_type: self.context.type_table.borrow().dynamic_type(),
                        usage: VariableUsage::Copy,
                        lifetime_id: LifetimeId::from_raw(1),
                        source_location: self.context.span_to_location(&expression.span),
                        metadata: ExpressionMetadata::default(),
                    }
                };

                // Determine variable type (use already-resolved declared_type if available)
                let var_type = if let Some(dt) = declared_type {
                    if self.generic_build_monomorphs.contains(&dt) {
                        initializer.expr_type
                    } else {
                        dt
                    }
                } else {
                    initializer.expr_type
                };

                // Create the variable symbol with the correct type
                let var_symbol = self.context.symbol_table.create_variable_with_type(
                    var_name,
                    self.context.current_scope,
                    var_type,
                );
                self.record_declared_macro_view(var_symbol, type_hint.as_ref());
                // A macro sees an enum abstract value's variable as the abstract.
                if declared_type.is_none()
                    && let Some(abstract_type) = self.enum_abstract_value_type(&initializer)
                {
                    self.macro_source_types.insert(var_symbol, abstract_type);
                }

                // Add the variable to the current scope so it can be resolved later
                if let Some(scope) = self
                    .context
                    .scope_tree
                    .get_scope_mut(self.context.current_scope)
                {
                    scope.add_symbol(var_symbol, var_name);
                }

                // Monomorph rewrite: an UNTYPED empty array literal (`var x = []`)
                // gets element type Dynamic here; track it so the first
                // `x.push(e)` / `x[i] = e` can bind it to e's concrete type (see
                // bind_inferred_array_element). Skip if the user annotated a type.
                if declared_type.is_none()
                    && expr
                        .as_ref()
                        .map(|e| matches!(&e.kind, ExprKind::Array(els) if els.is_empty()))
                        .unwrap_or(false)
                {
                    let loc = self.context.span_to_location(&expression.span);
                    self.empty_array_inferred.insert(var_symbol, loc);
                }
                // Likewise `var x = null` and `var x;`: the first assignment
                // types it.
                if declared_type.is_none()
                    && expr
                        .as_ref()
                        .is_none_or(|e| matches!(&e.kind, ExprKind::Null))
                {
                    self.null_inferred.insert(var_symbol);
                    self.null_decl_depth.insert(var_symbol, self.closure_depth);
                }
                if let Some(init_expr) = expr {
                    if declared_type.is_none() {
                        self.record_inferred_map(var_symbol, init_expr, var_type);
                    }
                    self.record_macro_local_views(
                        var_symbol,
                        init_expr,
                        &initializer,
                        declared_type,
                    );
                }

                if let Some(owner) = self.class_value_owner(&initializer) {
                    self.class_value_bindings.insert(var_symbol, owner);
                }
                TypedExpressionKind::VarDeclarationExpr {
                    symbol_id: var_symbol,
                    var_type,
                    initializer: Box::new(initializer),
                }
            }
            ExprKind::Final {
                name,
                type_hint,
                expr,
                ..
            } => {
                // Final declaration as expression: `final x = 5` returns 5
                let var_name = self.context.intern_string(name);

                // Resolve target type FIRST for type-directed desugaring
                let declared_type = if let Some(th) = type_hint {
                    Some(self.lower_type(th)?)
                } else {
                    None
                };
                let widened: Option<Box<Expr>> = match (expr, declared_type) {
                    (Some(init), Some(target)) => {
                        self.widen_function_literal(init, target).map(Box::new)
                    }
                    _ => None,
                };
                let expr: &Option<Box<Expr>> = if widened.is_some() { &widened } else { expr };

                // Check for tuple → SIMD4f.make() desugaring
                if let (Some(init_expr), Some(target_ty)) = (expr.as_ref(), declared_type) {
                    if let ExprKind::Tuple(elements) = &init_expr.kind {
                        if let Some(desugared) =
                            self.try_desugar_tuple_to_make(elements, target_ty, expression)?
                        {
                            let var_symbol = self.context.symbol_table.create_variable_with_type(
                                var_name,
                                self.context.current_scope,
                                target_ty,
                            );
                            if let Some(scope) = self
                                .context
                                .scope_tree
                                .get_scope_mut(self.context.current_scope)
                            {
                                scope.add_symbol(var_symbol, var_name);
                            }
                            return Ok(TypedExpression {
                                kind: TypedExpressionKind::FinalDeclarationExpr {
                                    symbol_id: var_symbol,
                                    var_type: target_ty,
                                    initializer: Box::new(desugared),
                                },
                                expr_type: target_ty,
                                usage: VariableUsage::Copy,
                                lifetime_id: LifetimeId::from_raw(1),
                                source_location: self.context.span_to_location(&expression.span),
                                metadata: ExpressionMetadata::default(),
                            });
                        }
                    }
                }

                // `final m:Map<K,V> = []` is an empty map, as for `var`.
                if let (Some(init_expr), Some(target_ty)) = (expr.as_ref(), declared_type) {
                    if matches!(&init_expr.kind, ExprKind::Array(e) if e.is_empty()) {
                        if let Some(class_name) = self.map_class_name(target_ty) {
                            let ctor = parser::Expr {
                                kind: ExprKind::New {
                                    type_path: parser::TypePath {
                                        package: Vec::new(),
                                        name: class_name,
                                        sub: None,
                                    },
                                    params: Vec::new(),
                                    args: Vec::new(),
                                },
                                span: init_expr.span,
                            };
                            let rebuilt = parser::Expr {
                                kind: ExprKind::Final {
                                    name: name.clone(),
                                    type_hint: type_hint.clone(),
                                    expr: Some(Box::new(ctor)),
                                    attrs: Default::default(),
                                },
                                span: expression.span,
                            };
                            return self.lower_expression(&rebuilt);
                        }
                    }
                }

                // Final variables must have an initializer
                let initializer = if let Some(init_expr) = expr {
                    // Annotation = expected type of the initializer (bare
                    // enum-variant disambiguation, mirroring `var`).
                    // A declared function type also types an untyped lambda
                    // initializer's parameters, as a call's formal does for its
                    // lambda argument.
                    let lambda_hint: Option<Vec<TypeId>> = declared_type.and_then(|dt| {
                        let tt = self.context.type_table.borrow();
                        match tt.get(dt).map(|t| &t.kind) {
                            Some(crate::tast::core::TypeKind::Function { params, .. }) => {
                                Some(params.clone())
                            }
                            _ => None,
                        }
                    });
                    // The annotation also types a `[]`/`new Map()` initializer, as for `var`.
                    let prev_hint = self.context.expected_new_type_hint;
                    let map_hint = if declared_type.is_none() {
                        self.map_ctor_hint(name, init_expr)
                    } else {
                        None
                    };
                    self.context.expected_new_type_hint = declared_type.or(map_hint);
                    self.expected_lambda_params_stack.push(lambda_hint);
                    self.expected_arg_type_stack.push(declared_type);
                    let prev_expected =
                        self.enter_var_init(init_expr, declared_type, type_hint.as_ref());
                    let result = self.lower_value_expression_of(init_expr, declared_type);
                    self.var_init_expected = prev_expected;
                    self.expected_arg_type_stack.pop();
                    self.expected_lambda_params_stack.pop();
                    self.context.expected_new_type_hint = prev_hint;
                    let result = result?;
                    let result = match self.lower_macro_from(init_expr, &result, declared_type)? {
                        Some(converted) => converted,
                        None => result,
                    };
                    match declared_type {
                        Some(dt) => self.retype_literal_to(result, dt),
                        None => result,
                    }
                } else {
                    return Err(LoweringError::IncompleteImplementation {
                        feature: "Final declaration without initializer".to_string(),
                        location: self.context.span_to_location(&expression.span),
                    });
                };

                // Determine variable type
                let var_type = if let Some(dt) = declared_type {
                    if self.generic_build_monomorphs.contains(&dt) {
                        initializer.expr_type
                    } else {
                        dt
                    }
                } else {
                    // Infer type from initializer
                    initializer.expr_type
                };

                // Create the variable symbol with the correct type
                let var_symbol = self.context.symbol_table.create_variable_with_type(
                    var_name,
                    self.context.current_scope,
                    var_type,
                );
                self.record_declared_macro_view(var_symbol, type_hint.as_ref());

                // Add the variable to the current scope so it can be resolved later
                if let Some(scope) = self
                    .context
                    .scope_tree
                    .get_scope_mut(self.context.current_scope)
                {
                    scope.add_symbol(var_symbol, var_name);
                }

                // An untyped `final x = []` takes its element type from the
                // first push, as `var` does.
                if declared_type.is_none()
                    && expr
                        .as_ref()
                        .is_some_and(|e| matches!(&e.kind, ExprKind::Array(els) if els.is_empty()))
                {
                    let loc = self.context.span_to_location(&expression.span);
                    self.empty_array_inferred.insert(var_symbol, loc);
                }
                if let Some(init_expr) = expr {
                    if declared_type.is_none() {
                        self.record_inferred_map(var_symbol, init_expr, var_type);
                    }
                    self.record_macro_local_views(
                        var_symbol,
                        init_expr,
                        &initializer,
                        declared_type,
                    );
                }

                if let Some(owner) = self.class_value_owner(&initializer) {
                    self.class_value_bindings.insert(var_symbol, owner);
                }
                TypedExpressionKind::FinalDeclarationExpr {
                    symbol_id: var_symbol,
                    var_type,
                    initializer: Box::new(initializer),
                }
            }
            // `EDisplay` types as the expression it wraps; a structure takes
            // the type it is expected to have, which is what it completes from.
            ExprKind::Meta { meta, expr }
                if crate::macro_system::display::Kind::from_meta_name(&meta.name).is_some() =>
            {
                use crate::macro_system::display;
                let kind = display::Kind::from_meta_name(&meta.name).unwrap();
                let expected = self.expected_arg_type_stack.last().copied().flatten();
                let mut typed = self.lower_expression(expr)?;
                if kind == display::Kind::Structure
                    && let Some(expected) = expected
                {
                    typed.expr_type = expected;
                }
                display::record(display::Request {
                    kind,
                    type_id: typed.expr_type,
                });
                return Ok(typed);
            }
            // A static local the type body did not hoist is an ordinary local.
            ExprKind::Meta { meta, expr } if meta.name == "staticLocal" => {
                return self.lower_expression(expr);
            }
            // `abstract`: `this` typed as the enclosing abstract, so its
            // operators and methods apply rather than the underlying type's.
            ExprKind::Meta { meta, expr } if meta.name == "abstractThis" => {
                let this = self.lower_expression(expr)?;
                let abstract_type = self
                    .context
                    .class_context_stack
                    .last()
                    .and_then(|owner| self.context.symbol_table.get_symbol(*owner))
                    .map(|owner| owner.type_id)
                    .filter(|ty| {
                        matches!(
                            self.context.type_table.borrow().get(*ty).map(|t| &t.kind),
                            Some(TypeKind::Abstract { .. })
                        )
                    });
                let Some(abstract_type) = abstract_type else {
                    return Ok(this);
                };
                TypedExpressionKind::Cast {
                    expression: Box::new(this),
                    target_type: abstract_type,
                    cast_kind: CastKind::Unsafe,
                }
            }
            ExprKind::Meta { meta, expr } => {
                // Metadata annotation: @:meta expr
                if std::env::var("RAYZOR_META_LOG").is_ok_and(|v| v != "0") {
                    eprintln!(
                        "[meta] @:{} on {:?} at {:?}",
                        meta.name,
                        std::mem::discriminant(&expr.kind),
                        self.context.span_to_location(&meta.span)
                    );
                }
                let inner_expr = self.lower_expression(expr)?;

                // Metadata arguments are opaque (`@:nullSafety(Off)` names no symbol).
                let typed_meta = TypedMetadata {
                    name: self.context.intern_string(&meta.name),
                    params: meta
                        .params
                        .iter()
                        .filter_map(|param_expr| self.lower_expression(param_expr).ok())
                        .collect(),
                    source_location: self.context.span_to_location(&meta.span),
                };

                TypedExpressionKind::Meta {
                    metadata: vec![typed_meta],
                    expression: Box::new(inner_expr),
                }
            }
            ExprKind::DollarIdent { name, arg } => {
                // Dollar identifier: $type, $v{...}, $i{...}, etc.
                let arg_expr = if let Some(arg_expr) = arg {
                    Some(Box::new(self.lower_expression(arg_expr)?))
                } else {
                    None
                };

                TypedExpressionKind::DollarIdent {
                    name: self.context.intern_string(name),
                    arg: arg_expr,
                }
            }
            ExprKind::Untyped(expr) => {
                // Untyped expression: untyped expr
                // Just lower the inner expression, the "untyped" is more of a compiler hint
                let inner = self.lower_expression(expr)?;
                // A macro probe types it as haxe does: unconstrained.
                if self.macro_probe_depth > 0 {
                    let dynamic = self.context.type_table.borrow().dynamic_type();
                    return Ok(TypedExpression {
                        expr_type: dynamic,
                        ..inner
                    });
                }
                inner.kind
            }
            ExprKind::MacroType(ty) => {
                // Outside a macro body, `macro : T` is a ComplexType built at run time.
                match Self::runtime_type_reification(ty, expression.span) {
                    Some(built) => return self.lower_expression(&built),
                    None => TypedExpressionKind::Literal {
                        value: LiteralValue::String("unhandled_expression".to_string()),
                    },
                }
            }
            ExprKind::Macro(expr) => {
                // Outside a macro body, `macro e` is a value built at run time.
                if let Some(built) = Self::runtime_reification(expr) {
                    return self.lower_expression(&built);
                }
                let inner_expr = self.lower_expression(expr)?;
                let macro_name = self.context.intern_string("macro");
                let macro_symbol = self.context.symbol_table.create_variable(macro_name);
                TypedExpressionKind::MacroExpression {
                    macro_symbol,
                    arguments: vec![inner_expr],
                }
            }
            ExprKind::Inline(expr) => {
                // Inline expression: inline expr
                // The 'inline' modifier is a hint to the compiler to inline the call
                // For now, just lower the inner expression (inlining would happen in a later pass)
                self.lower_expression(expr)?.kind
            }
            ExprKind::Reify(expr) => {
                // Macro reification: $expr
                // This is similar to DollarIdent but for expressions
                let inner_expr = self.lower_expression(expr)?;
                TypedExpressionKind::DollarIdent {
                    name: self.context.intern_string("reify"),
                    arg: Some(Box::new(inner_expr)),
                }
            }
            ExprKind::ArrayComprehension { for_parts, expr } => {
                // Array comprehension: [for (i in 0...10) i * 2]
                let expr_location = self.context.span_to_location(&expression.span);
                let comprehension =
                    self.lower_array_comprehension(for_parts, expr, &expr_location)?;
                comprehension.kind
            }
            ExprKind::MapComprehension {
                for_parts,
                key,
                value,
            } => {
                // Map comprehension: [for (i in 0...10) i => i * 2]
                let expr_location = self.context.span_to_location(&expression.span);
                let comprehension =
                    self.lower_map_comprehension(for_parts, key, value, &expr_location)?;
                comprehension.kind
            }
            ExprKind::CompilerSpecific { target, code, args }
                if target == "__unprotect__" && args.is_empty() =>
            {
                return self.lower_expression(code);
            }
            ExprKind::CompilerSpecific { target, code, args } => {
                // Compiler-specific code: __c__("code {0}", arg0)
                let code_expr = self.lower_expression(code)?;
                let lowered_args = args
                    .iter()
                    .filter_map(|a| self.lower_expression(a).ok())
                    .collect();
                TypedExpressionKind::CompilerSpecific {
                    target: self.context.intern_string(target),
                    code: Box::new(code_expr),
                    args: lowered_args,
                }
            }
            // For now, handle remaining expression types with placeholders
            _ => {
                // Return a placeholder expression for unhandled cases
                TypedExpressionKind::Literal {
                    value: LiteralValue::String("unhandled_expression".to_string()),
                }
            }
        };

        // Determine expression type based on kind
        let expr_type = self.infer_expression_type(&kind)?;

        // Determine ownership usage based on expression kind
        let usage = self.determine_variable_usage(&kind);

        // Assign lifetime based on expression scope and type
        let lifetime_id = self.assign_lifetime(&kind, &expr_type);

        // Analyze expression metadata
        let metadata = self.analyze_expression_metadata(&kind);

        let typed_expr = TypedExpression {
            expr_type,
            kind,
            usage,
            lifetime_id,
            source_location: self.context.span_to_location(&expression.span),
            metadata,
        };

        // // Debug switch expressions
        // match &typed_expr.kind {
        //     TypedExpressionKind::Switch { .. } => {
        //         eprintln!(
        //             "DEBUG: Created switch expression with type: {:?}",
        //             typed_expr.expr_type
        //         );
        //     }
        //     _ => {}
        // }

        Ok(typed_expr)
    }

    /// Lower a function call expression (ExprKind::Call).
    /// Extracted from lower_expression to reduce stack frame size.
    #[inline(never)]
    /// Resolve a callee's formal parameter types for the Dynamic-boxing decision
    /// ONLY. Kept separate from `resolve_callee_formal_param_types` (which feeds
    /// lambda-param inference via `expected_arg_types`) so the import-aware
    /// resolution used for boxing cannot influence closure-param inference — the
    /// two concerns must not share a resolver.
    ///
    /// Handles `Class.method(...)` static calls (import-aware, so cross-module
    /// callees resolve) and free / same-class `name(...)` calls. Returns None
    /// for instance method calls (same-module boxing is still covered by
    /// `maybe_materialize_for_call`).

    /// Lower a literal
    fn lower_literal(&mut self, literal: &parser::StringPart) -> LoweringResult<LiteralValue> {
        match literal {
            parser::StringPart::Literal(text) => Ok(LiteralValue::String(text.clone())),
            parser::StringPart::Interpolation(expr) => {
                // String interpolation expressions should not be converted to literals
                // They should be handled as part of StringInterpolation expression
                Err(LoweringError::InternalError {
                    message: "String interpolation part cannot be converted to literal value"
                        .to_string(),
                    location: self.context.create_location_from_span(expr.span),
                })
            }
        }
    }

    /// Convert an expression to a statement for proper CFG handling
    fn convert_expression_to_statement(&mut self, expr: &Expr) -> LoweringResult<TypedStatement> {
        let typed_expr = self.lower_expression(expr)?;

        // Wrap expression in an expression statement
        Ok(TypedStatement::Expression {
            expression: typed_expr,
            source_location: SourceLocation::unknown(),
        })
    }

    /// Assign lifetime based on expression scope and type (simplified for TAST)
    fn assign_lifetime(&self, kind: &TypedExpressionKind, expr_type: &TypeId) -> LifetimeId {
        match kind {
            TypedExpressionKind::Literal { .. } => {
                // Literals have static lifetime
                LifetimeId::static_lifetime()
            }
            TypedExpressionKind::Variable { symbol_id } => {
                // Variables have lifetime tied to their declaring scope
                if let Some(symbol) = self.context.symbol_table.get_symbol(*symbol_id) {
                    symbol.lifetime_id
                } else {
                    LifetimeId::first() // Default lifetime for TAST
                }
            }
            _ => {
                // Default to current scope lifetime - detailed analysis in semantic graph
                LifetimeId::from_raw(1) // TODO: Use proper lifetime ID generation
            }
        }
    }

    /// Analyze expression metadata for optimization and error reporting
    fn analyze_expression_metadata(&self, kind: &TypedExpressionKind) -> ExpressionMetadata {
        let mut metadata = ExpressionMetadata::default();

        match kind {
            TypedExpressionKind::Literal { .. } => {
                metadata.is_constant = true;
                metadata.has_side_effects = false;
                metadata.can_throw = false;
                metadata.complexity_score = 1;
            }
            TypedExpressionKind::Variable { .. } => {
                metadata.is_constant = false;
                metadata.has_side_effects = false;
                metadata.can_throw = false;
                metadata.complexity_score = 1;
            }
            TypedExpressionKind::FunctionCall { .. } => {
                metadata.is_constant = false;
                metadata.has_side_effects = true; // Assume function calls have side effects
                metadata.can_throw = true; // Assume function calls can throw
                metadata.complexity_score = 10;
            }
            TypedExpressionKind::BinaryOp { operator, .. } => {
                metadata.is_constant = false;
                metadata.complexity_score = 2;

                match operator {
                    BinaryOperator::Assign
                    | BinaryOperator::AddAssign
                    | BinaryOperator::SubAssign
                    | BinaryOperator::MulAssign
                    | BinaryOperator::DivAssign
                    | BinaryOperator::AndAssign
                    | BinaryOperator::OrAssign
                    | BinaryOperator::XorAssign
                    | BinaryOperator::ShlAssign
                    | BinaryOperator::ShrAssign
                    | BinaryOperator::UshrAssign
                    | BinaryOperator::ModAssign => {
                        metadata.has_side_effects = true;
                        metadata.can_throw = false;
                    }
                    BinaryOperator::Div | BinaryOperator::Mod => {
                        metadata.has_side_effects = false;
                        metadata.can_throw = true; // Division by zero
                    }
                    _ => {
                        metadata.has_side_effects = false;
                        metadata.can_throw = false;
                    }
                }
            }
            TypedExpressionKind::New { .. } => {
                metadata.is_constant = false;
                metadata.has_side_effects = true; // Memory allocation
                metadata.can_throw = true; // Constructor can throw
                metadata.complexity_score = 5;
            }
            _ => {
                metadata.is_constant = false;
                metadata.has_side_effects = false;
                metadata.can_throw = false;
                metadata.complexity_score = 1;
            }
        }

        metadata
    }

    /// Convert an expression to a statement
    fn lower_expression_to_statement(
        &mut self,
        expr: &parser::Expr,
    ) -> Result<TypedStatement, LoweringError> {
        let typed_expr = self.lower_expression(expr)?;
        Ok(TypedStatement::Expression {
            expression: typed_expr,
            source_location: self.context.span_to_location(&expr.span),
        })
    }

    /// Convert a parser expression to a string representation
    /// Used for extracting metadata parameter values
    pub(crate) fn expr_to_string(&self, expr: &parser::Expr) -> String {
        match &expr.kind {
            parser::ExprKind::String(s) => s.clone(),
            parser::ExprKind::Ident(id) => id.clone(),
            parser::ExprKind::Int(n) => n.to_string(),
            parser::ExprKind::Float(f) => f.to_string(),
            parser::ExprKind::Bool(b) => b.to_string(),
            parser::ExprKind::Assign { left, op, right } => {
                format!(
                    "{} {:?} {}",
                    self.expr_to_string(left),
                    op,
                    self.expr_to_string(right)
                )
            }
            parser::ExprKind::Binary { left, op, right } => {
                format!(
                    "{} {:?} {}",
                    self.expr_to_string(left),
                    op,
                    self.expr_to_string(right)
                )
            }
            parser::ExprKind::Unary { op, expr: operand } => {
                format!("{:?}{}", op, self.expr_to_string(operand))
            }
            parser::ExprKind::Paren(inner) => {
                format!("({})", self.expr_to_string(inner))
            }
            parser::ExprKind::Field {
                expr: object,
                field,
                ..
            } => {
                format!("{}.{}", self.expr_to_string(object), field)
            }
            parser::ExprKind::Tuple(elements) => {
                let parts: Vec<_> = elements.iter().map(|e| self.expr_to_string(e)).collect();
                format!("({})", parts.join(", "))
            }
            _ => format!("{:?}", expr.kind), // Fallback for complex expressions
        }
    }

    /// Analyze if function body can throw exceptions
    pub(crate) fn analyze_can_throw(&self, body: &Option<std::sync::Arc<parser::Expr>>) -> bool {
        if let Some(body_expr) = body {
            self.expr_can_throw(body_expr)
        } else {
            false
        }
    }

    /// Check if an expression can throw
    fn expr_can_throw(&self, expr: &parser::Expr) -> bool {
        match &expr.kind {
            parser::ExprKind::Throw(_) => true,
            parser::ExprKind::Block(elements) => elements.iter().any(|elem| {
                if let parser::BlockElement::Expr(e) = elem {
                    self.expr_can_throw(e)
                } else {
                    false
                }
            }),
            parser::ExprKind::If {
                then_branch,
                else_branch,
                ..
            } => {
                self.expr_can_throw(then_branch)
                    || else_branch
                        .as_ref()
                        .map_or(false, |e| self.expr_can_throw(e))
            }
            parser::ExprKind::Switch { cases, default, .. } => {
                cases.iter().any(|c| self.expr_can_throw(&c.body))
                    || default.as_ref().map_or(false, |d| self.expr_can_throw(d))
            }
            parser::ExprKind::Try { .. } => false, // Try blocks handle exceptions
            parser::ExprKind::While { body, .. }
            | parser::ExprKind::DoWhile { body, .. }
            | parser::ExprKind::For { body, .. } => self.expr_can_throw(body),
            _ => false,
        }
    }

    /// Detect if function is async based on @:async metadata
    pub(crate) fn detect_async_kind(&self, meta: &[parser::haxe_ast::Metadata]) -> AsyncKind {
        for m in meta {
            let name = m.name.strip_prefix(':').unwrap_or(&m.name);
            if name == "async" {
                return AsyncKind::Async;
            }
        }
        AsyncKind::Sync
    }

    /// Analyze if function is pure (no side effects)
    pub(crate) fn analyze_is_pure(&self, body: &Option<std::sync::Arc<parser::Expr>>) -> bool {
        if let Some(body_expr) = body {
            self.expr_is_pure(body_expr)
        } else {
            true // No body means pure
        }
    }

    /// Check if an expression is pure
    fn expr_is_pure(&self, expr: &parser::Expr) -> bool {
        match &expr.kind {
            // Pure expressions
            parser::ExprKind::Int(_)
            | parser::ExprKind::Float(_)
            | parser::ExprKind::String(_)
            | parser::ExprKind::Bool(_)
            | parser::ExprKind::Null
            | parser::ExprKind::Ident(_) => true,

            // Assignments and mutations are impure
            parser::ExprKind::Assign { .. } => false,
            parser::ExprKind::Unary { op, .. } => !matches!(
                op,
                parser::UnaryOp::PreIncr
                    | parser::UnaryOp::PreDecr
                    | parser::UnaryOp::PostIncr
                    | parser::UnaryOp::PostDecr
                    | parser::UnaryOp::PostNot
            ),

            // Function calls might have side effects
            parser::ExprKind::Call { .. } | parser::ExprKind::New { .. } => false,

            // Recursively check compound expressions
            parser::ExprKind::Binary { left, right, .. } => {
                self.expr_is_pure(left) && self.expr_is_pure(right)
            }
            parser::ExprKind::Block(elements) => elements.iter().all(|elem| {
                if let parser::BlockElement::Expr(e) = elem {
                    self.expr_is_pure(e)
                } else {
                    true
                }
            }),

            _ => false, // Conservative: assume impure
        }
    }

    /// Calculate cyclomatic complexity of function body
    pub(crate) fn calculate_complexity(&self, body: &Option<std::sync::Arc<parser::Expr>>) -> u32 {
        if let Some(body_expr) = body {
            1 + self.expr_complexity(body_expr)
        } else {
            1
        }
    }

    /// Calculate expression complexity
    fn expr_complexity(&self, expr: &parser::Expr) -> u32 {
        match &expr.kind {
            parser::ExprKind::If {
                then_branch,
                else_branch,
                ..
            } => {
                1 + self.expr_complexity(then_branch)
                    + else_branch.as_ref().map_or(0, |e| self.expr_complexity(e))
            }
            parser::ExprKind::Switch { cases, default, .. } => {
                cases.len() as u32
                    + cases
                        .iter()
                        .map(|c| self.expr_complexity(&c.body))
                        .sum::<u32>()
                    + default.as_ref().map_or(0, |d| self.expr_complexity(d))
            }
            parser::ExprKind::While { body, .. }
            | parser::ExprKind::DoWhile { body, .. }
            | parser::ExprKind::For { body, .. } => 1 + self.expr_complexity(body),
            parser::ExprKind::Binary { op, left, right } => {
                let base = match op {
                    parser::BinaryOp::And | parser::BinaryOp::Or => 1,
                    _ => 0,
                };
                base + self.expr_complexity(left) + self.expr_complexity(right)
            }
            parser::ExprKind::Block(elements) => elements
                .iter()
                .map(|elem| {
                    if let parser::BlockElement::Expr(e) = elem {
                        self.expr_complexity(e)
                    } else {
                        0
                    }
                })
                .sum(),
            parser::ExprKind::Try { catches, .. } => catches.len() as u32,
            _ => 0,
        }
    }

    /// The class an extern class describes: a non-extern class compiled here
    /// under the same `@:native` path, which is what constructing the extern
    /// builds at runtime.
    fn native_class_behind_extern(&self, ty: TypeId) -> Option<TypeId> {
        use crate::tast::symbols::{SymbolFlags, SymbolKind};
        let extern_class = self.resolve_type_to_class_symbol(ty)?;
        let symbol = self.context.symbol_table.get_symbol(extern_class)?;
        if symbol.kind != SymbolKind::Class || !symbol.flags.contains(SymbolFlags::EXTERN) {
            return None;
        }
        let native = symbol.native_name?;
        let concrete = self
            .context
            .symbol_table
            .all_symbols()
            .find(|s| {
                s.id != extern_class
                    && s.kind == SymbolKind::Class
                    && s.native_name == Some(native)
                    && !s.flags.contains(SymbolFlags::EXTERN)
            })?
            .id;
        if self
            .context
            .symbol_table
            .get_class_type_params(concrete)
            .is_some_and(|params| !params.is_empty())
        {
            return None;
        }
        Some(
            self.context
                .type_table
                .borrow_mut()
                .create_class_type(concrete, Vec::new()),
        )
    }
}

mod binding;
mod calls;
mod exceptions;
mod fields;
mod loops;
mod operators;
mod patterns;
mod reify;
mod resources;
mod switch;
pub(crate) use switch::NEXT_PATTERN_BINDING;

impl<'a> AstLowering<'a> {
    /// `function foo() {...}` in statement position declares `foo`. The name
    /// is in scope inside its own body, closures nested in it included: a
    /// function that names itself is declared first and assigned after, so
    /// its closure captures the variable rather than the literal being built.
    pub(crate) fn lower_named_local_function(
        &mut self,
        expr: &Expr,
        func: &parser::Function,
    ) -> Result<Vec<TypedStatement>, LoweringError> {
        let names_itself = func.body.as_ref().is_some_and(|body| {
            let mut found = false;
            crate::tast::ast_lowering::walk_expr(body, &mut |e| {
                if matches!(&e.kind, ExprKind::Ident(n) if *n == func.name) {
                    found = true;
                }
            });
            found
        });
        let fn_name = self.context.intern_string(&func.name);
        let location = self.context.span_to_location(&expr.span);
        if !names_itself {
            let typed_expr = self.lower_expression(expr)?;
            let fn_type = typed_expr.expr_type;
            let fn_symbol = self.context.symbol_table.create_variable_with_type(
                fn_name,
                self.context.current_scope,
                fn_type,
            );
            if let Some(scope) = self
                .context
                .scope_tree
                .get_scope_mut(self.context.current_scope)
            {
                scope.add_symbol(fn_symbol, fn_name);
            }
            return Ok(vec![TypedStatement::VarDeclaration {
                symbol_id: fn_symbol,
                var_type: fn_type,
                initializer: Some(typed_expr),
                mutability: crate::tast::symbols::Mutability::Mutable,
                source_location: location,
            }]);
        }
        // A fully annotated signature types the name before its body is
        // read, so a call through it inside the body returns the real type.
        let annotated = match &func.return_type {
            Some(ret) if func.params.iter().all(|p| p.type_hint.is_some()) => {
                let params = func
                    .params
                    .iter()
                    .map(|p| self.lower_type(p.type_hint.as_ref().expect("checked above")))
                    .collect::<Result<Vec<_>, _>>()?;
                let ret = self.lower_type(ret)?;
                Some(
                    self.context
                        .type_table
                        .borrow_mut()
                        .create_function_type(params, ret),
                )
            }
            _ => None,
        };
        let placeholder =
            annotated.unwrap_or_else(|| self.context.type_table.borrow().dynamic_type());
        let fn_symbol = self.context.symbol_table.create_variable_with_type(
            fn_name,
            self.context.current_scope,
            placeholder,
        );
        if let Some(scope) = self
            .context
            .scope_tree
            .get_scope_mut(self.context.current_scope)
        {
            scope.add_symbol(fn_symbol, fn_name);
        }
        let typed_expr = self.lower_expression(expr)?;
        let fn_type = typed_expr.expr_type;
        self.context
            .symbol_table
            .update_symbol_type(fn_symbol, fn_type);
        let target = TypedExpression {
            kind: TypedExpressionKind::Variable {
                symbol_id: fn_symbol,
            },
            expr_type: fn_type,
            usage: VariableUsage::Borrow,
            lifetime_id: LifetimeId::from_raw(1),
            source_location: location,
            metadata: ExpressionMetadata::default(),
        };
        let null = TypedExpression {
            kind: TypedExpressionKind::Null,
            ..target.clone()
        };
        Ok(vec![
            TypedStatement::VarDeclaration {
                symbol_id: fn_symbol,
                var_type: fn_type,
                initializer: Some(null),
                mutability: crate::tast::symbols::Mutability::Mutable,
                source_location: location,
            },
            TypedStatement::Assignment {
                target,
                value: typed_expr,
                source_location: location,
            },
        ])
    }
}

impl<'a> AstLowering<'a> {
    /// An untyped `...r` reaches here as `haxe.Rest<Dynamic>` with the
    /// element sharing the wrapper's span. Haxe leaves the element open for
    /// the body to bind, so an element checked as `(r[i] : T)` makes it
    /// `haxe.Rest<T>`.
    fn literal_with_inferred_rest(func: &parser::Function) -> Option<parser::Function> {
        let body = func.body.as_deref()?;
        let mut rewritten = func.clone();
        let mut changed = false;
        for param in rewritten.params.iter_mut().filter(|p| p.rest) {
            let Some(parser::Type::Path { params, span, .. }) = &mut param.type_hint else {
                continue;
            };
            let untyped = matches!(
                params.as_slice(),
                [inner @ parser::Type::Path { path, params: args, .. }]
                    if inner.span() == *span
                        && path.package.is_empty()
                        && path.name == "Dynamic"
                        && args.is_empty()
            );
            if !untyped {
                continue;
            }
            let mut element = None;
            crate::tast::ast_lowering::walk_expr(body, &mut |e| {
                if element.is_none()
                    && let ExprKind::TypeCheck { expr, type_hint } = &e.kind
                    && let ExprKind::Index { expr: base, .. } = &expr.kind
                    && matches!(&base.kind, ExprKind::Ident(n) if *n == param.name)
                {
                    element = Some(type_hint.clone());
                }
            });
            if let Some(element) = element {
                params[0] = element;
                changed = true;
            }
        }
        changed.then_some(rewritten)
    }

    /// A function literal is only called through a value, which carries no
    /// defaults: a defaulted parameter arrives as null. The literal takes it
    /// as a hidden optional parameter and binds the declared name on entry,
    /// `var a:T = default; if (__opt_a != null) a = __opt_a;`, so the body
    /// sees `a` with its declared type.
    /// Whether `ty` is a type parameter of a callee rather than of the code
    /// being lowered: nothing in scope binds it yet, so it says nothing of
    /// what a lambda parameter is.
    fn is_unbound_callee_parameter(&self, ty: TypeId) -> bool {
        matches!(
            self.context.type_table.borrow().get(ty).map(|t| &t.kind),
            Some(TypeKind::TypeParameter { .. })
        ) && !self
            .context
            .type_parameter_stack
            .iter()
            .any(|scope| scope.values().any(|bound| *bound == ty))
    }

    fn literal_with_entry_defaults(func: &parser::Function) -> Option<parser::Function> {
        let defaulted = |p: &parser::FunctionParam| {
            p.default_value
                .as_ref()
                .is_some_and(|d| !matches!(d.kind, ExprKind::Null))
        };
        if !func.params.iter().any(defaulted) {
            return None;
        }
        let span = func.span;
        let mk = |kind| Expr { kind, span };
        let mut params = Vec::with_capacity(func.params.len());
        let mut prelude = Vec::new();
        for param in &func.params {
            if !defaulted(param) {
                params.push(param.clone());
                continue;
            }
            let hidden = format!("__opt_{}", param.name);
            let nullable = param.type_hint.as_ref().map(|t| parser::Type::Path {
                path: parser::TypePath {
                    package: Vec::new(),
                    name: "Null".to_string(),
                    sub: None,
                },
                params: vec![t.clone()],
                span,
            });
            params.push(parser::FunctionParam {
                name: hidden.clone(),
                type_hint: nullable,
                optional: true,
                default_value: None,
                ..param.clone()
            });
            prelude.push(parser::BlockElement::Expr(mk(ExprKind::Var {
                name: param.name.clone(),
                type_hint: param.type_hint.clone(),
                expr: param.default_value.clone(),
                attrs: Default::default(),
            })));
            let incoming = mk(ExprKind::Ident(hidden));
            prelude.push(parser::BlockElement::Expr(mk(ExprKind::If {
                cond: Box::new(mk(ExprKind::Binary {
                    left: Box::new(incoming.clone()),
                    op: BinaryOp::NotEq,
                    right: Box::new(mk(ExprKind::Null)),
                })),
                then_branch: Box::new(mk(ExprKind::Assign {
                    left: Box::new(mk(ExprKind::Ident(param.name.clone()))),
                    op: parser::AssignOp::Assign,
                    right: Box::new(incoming),
                })),
                else_branch: None,
            })));
        }
        let body = func.body.as_ref().map(|body| {
            let mut elements = prelude;
            match &body.kind {
                ExprKind::Block(inner) => elements.extend(inner.iter().cloned()),
                _ => elements.push(parser::BlockElement::Expr(match &body.kind {
                    ExprKind::Return(_) => (**body).clone(),
                    _ => mk(ExprKind::Return(Some(Box::new((**body).clone())))),
                })),
            }
            std::sync::Arc::new(mk(ExprKind::Block(elements)))
        });
        Some(parser::Function {
            params,
            body,
            ..func.clone()
        })
    }
}

impl<'a> AstLowering<'a> {
    /// The structure a type stands for, through aliases, typedefs registered
    /// as classes, and `Null<T>`.
    /// Whether `ty` is `Null<target>` for a non-nullable `target`.
    fn is_nullable_of(&self, ty: TypeId, target: TypeId) -> bool {
        use crate::tast::core::TypeKind;
        let tt = self.context.type_table.borrow();
        let target = Self::resolve_alias_chain(&tt, target);
        if matches!(
            tt.get(target).map(|t| &t.kind),
            Some(TypeKind::Optional { .. } | TypeKind::Dynamic) | None
        ) {
            return false;
        }
        match tt.get(Self::resolve_alias_chain(&tt, ty)).map(|t| &t.kind) {
            Some(TypeKind::Optional { inner_type }) => {
                Self::resolve_alias_chain(&tt, *inner_type) == target
            }
            _ => false,
        }
    }

    pub(crate) fn structure_fields(
        &self,
        ty: TypeId,
    ) -> Option<Vec<crate::tast::core::AnonymousField>> {
        use crate::tast::core::TypeKind;
        let tt = self.context.type_table.borrow();
        let mut ty = ty;
        for _ in 0..8 {
            match tt.get(ty).map(|t| &t.kind) {
                Some(TypeKind::Anonymous { fields }) => return Some(fields.clone()),
                Some(TypeKind::TypeAlias { target_type, .. }) => ty = *target_type,
                Some(TypeKind::Optional { inner_type }) => ty = *inner_type,
                Some(TypeKind::Intersection { types }) => {
                    return tt.merged_intersection_fields(types);
                }
                Some(TypeKind::Class { symbol_id, .. }) => {
                    let resolved = tt.resolve_type_alias(*symbol_id);
                    if resolved == ty || resolved == tt.dynamic_type() {
                        return None;
                    }
                    ty = resolved;
                }
                _ => return None,
            }
        }
        None
    }

    /// `trace` names the built-in global, not a declaration that shadows it.
    fn is_builtin_trace(&mut self) -> bool {
        let name = self.context.intern_string("trace");
        self.resolve_symbol_in_scope_hierarchy(name)
            .and_then(|id| self.context.symbol_table.get_symbol(id))
            .is_some_and(|s| {
                s.kind == crate::tast::SymbolKind::Function
                    && s.qualified_name.is_none()
                    && s.package_id.is_none()
                    && s.scope_id == ScopeId::first()
            })
    }

    /// The function type of structure `ty`'s field `name`, through `Null<>`,
    /// when the field holds a function.
    pub(crate) fn structure_function_field(
        &self,
        ty: TypeId,
        name: InternedString,
    ) -> Option<TypeId> {
        use crate::tast::core::TypeKind;
        // A `function f():T;` member is a class method on a class object.
        let field = self
            .structure_fields(ty)?
            .into_iter()
            .find(|field| field.name == name)
            .filter(|field| !field.access.is_method)?;
        let tt = self.context.type_table.borrow();
        let mut fn_type = field.type_id;
        for _ in 0..8 {
            match tt.get(fn_type).map(|t| &t.kind) {
                Some(TypeKind::Function { .. }) => return Some(fn_type),
                Some(TypeKind::Optional { inner_type }) => fn_type = *inner_type,
                Some(TypeKind::TypeAlias { target_type, .. }) => fn_type = *target_type,
                _ => return None,
            }
        }
        None
    }

    /// The element type of an array type, through aliases and `Null<T>`.
    fn array_element_of(&self, ty: TypeId) -> Option<TypeId> {
        use crate::tast::core::TypeKind;
        let tt = self.context.type_table.borrow();
        let mut ty = ty;
        for _ in 0..8 {
            match tt.get(ty).map(|t| &t.kind) {
                Some(TypeKind::Array { element_type }) => return Some(*element_type),
                Some(TypeKind::TypeAlias { target_type, .. }) => ty = *target_type,
                Some(TypeKind::Optional { inner_type }) => ty = *inner_type,
                Some(TypeKind::Class { symbol_id, .. }) => {
                    let resolved = tt.resolve_type_alias(*symbol_id);
                    if resolved == ty || resolved == tt.dynamic_type() {
                        return None;
                    }
                    ty = resolved;
                }
                _ => return None,
            }
        }
        None
    }

    /// An object literal bound where a structure is expected takes that
    /// structure's type, nested literals included, so it is laid out with
    /// the optional fields it omits and reads through the type find them.
    pub(crate) fn retype_literal_to(
        &self,
        mut expr: TypedExpression,
        target: TypeId,
    ) -> TypedExpression {
        if let TypedExpressionKind::Cast {
            target_type,
            cast_kind: CastKind::Unsafe,
            ..
        } = &mut expr.kind
        {
            *target_type = target;
            expr.expr_type = target;
            return expr;
        }
        // An abstract over a structure holds the structure itself.
        let underlying = match self
            .context
            .type_table
            .borrow()
            .get(target)
            .map(|t| &t.kind)
        {
            Some(crate::tast::core::TypeKind::Abstract {
                underlying: Some(u),
                ..
            }) => Some(*u),
            _ => None,
        };
        if let Some(u) = underlying
            && matches!(expr.kind, TypedExpressionKind::ObjectLiteral { .. })
        {
            return self.retype_literal_to(expr, u);
        }
        match &mut expr.kind {
            TypedExpressionKind::Conditional {
                then_expr,
                else_expr,
                ..
            } => {
                if self.structure_fields(target).is_none() {
                    return expr;
                }
                let value = std::mem::replace(then_expr.as_mut(), expr_placeholder(target));
                **then_expr = self.retype_literal_to(value, target);
                if let Some(otherwise) = else_expr {
                    let value = std::mem::replace(otherwise.as_mut(), expr_placeholder(target));
                    **otherwise = self.retype_literal_to(value, target);
                }
                let mut checker = crate::tast::TypeChecker::new(
                    self.context.type_table,
                    self.context.symbol_table,
                    self.context.scope_tree,
                    self.context.string_interner,
                );
                if checker.check_compatibility(then_expr.expr_type, target)
                    != crate::tast::type_checker::TypeCompatibility::Incompatible
                    && else_expr.as_ref().is_some_and(|other| {
                        checker.check_compatibility(other.expr_type, target)
                            != crate::tast::type_checker::TypeCompatibility::Incompatible
                    })
                {
                    expr.expr_type = target;
                }
                expr
            }
            TypedExpressionKind::ArrayComprehension {
                expression,
                element_type,
                ..
            } => {
                // The body is an element of the array the context expects, as
                // a literal's slots are; a type parameter or Dynamic element
                // leaves the inferred type to decide.
                if let Some(element) = self.array_element_of(target)
                    && !self.context.type_table.borrow().is_type_parameter(element)
                    && !matches!(
                        self.context
                            .type_table
                            .borrow()
                            .get(element)
                            .map(|ty| &ty.kind),
                        Some(crate::tast::TypeKind::Dynamic)
                    )
                {
                    let value = std::mem::replace(expression.as_mut(), expr_placeholder(element));
                    **expression = self.retype_literal_to(value, element);
                    let mut checker = crate::tast::TypeChecker::new(
                        self.context.type_table,
                        self.context.symbol_table,
                        self.context.scope_tree,
                        self.context.string_interner,
                    );
                    if checker.check_compatibility(expression.expr_type, element)
                        != crate::tast::type_checker::TypeCompatibility::Incompatible
                    {
                        *element_type = element;
                        expr.expr_type = target;
                    }
                }
                expr
            }
            TypedExpressionKind::ObjectLiteral { fields } => {
                let Some(target_fields) = self.structure_fields(target) else {
                    // A structure literal for a `@:structInit` class builds one.
                    let class = match self
                        .context
                        .type_table
                        .borrow()
                        .get(target)
                        .map(|t| &t.kind)
                    {
                        Some(crate::tast::core::TypeKind::Class { symbol_id, .. }) => {
                            Some(*symbol_id)
                        }
                        _ => None,
                    };
                    let struct_init = class
                        .and_then(|symbol| self.context.symbol_table.get_symbol(symbol))
                        .and_then(|symbol| symbol.qualified_name)
                        .and_then(|name| self.context.string_interner.get(name))
                        .zip(self.static_sig_index.as_ref())
                        .is_some_and(|(name, index)| index.borrow_mut().is_struct_init(name));
                    if struct_init {
                        expr.expr_type = target;
                    }
                    return expr;
                };
                // A field the structure lacks means the literal is not it.
                if !fields
                    .iter()
                    .all(|f| target_fields.iter().any(|t| t.name == f.name))
                {
                    return expr;
                }
                for field in fields.iter_mut() {
                    if let Some(t) = target_fields.iter().find(|t| t.name == field.name) {
                        let value = std::mem::replace(
                            &mut field.value,
                            TypedExpression {
                                kind: TypedExpressionKind::Null,
                                ..expr_placeholder(target)
                            },
                        );
                        field.value = self.retype_literal_to(value, t.type_id);
                    }
                }
                let source_fields = {
                    let table = self.context.type_table.borrow();
                    match table.get(expr.expr_type).map(|ty| &ty.kind) {
                        Some(crate::tast::TypeKind::Anonymous { fields }) => Some(fields.clone()),
                        _ => None,
                    }
                };
                if let Some(mut source_fields) = source_fields {
                    for source in &mut source_fields {
                        if let Some(target) = target_fields
                            .iter()
                            .find(|target| target.name == source.name)
                        {
                            source.access = target.access.clone();
                        }
                        if let Some(value) = fields.iter().find(|value| value.name == source.name) {
                            source.type_id = value.value.expr_type;
                        }
                    }
                    expr.expr_type = self.context.type_table.borrow_mut().create_type(
                        crate::tast::TypeKind::Anonymous {
                            fields: source_fields,
                        },
                    );
                }
                // Only a literal that leaves out an optional field is laid
                // out differently from its own type.
                let omits_optional = target_fields
                    .iter()
                    .any(|t| t.optional && !fields.iter().any(|f| f.name == t.name));
                if !omits_optional {
                    return expr;
                }
                // A typedef registered as a class (one that names itself)
                // is laid out as the structure it resolves to.
                expr.expr_type = {
                    let tt = self.context.type_table.borrow();
                    match tt.get(target).map(|t| &t.kind) {
                        Some(crate::tast::core::TypeKind::Class { symbol_id, .. }) => {
                            let resolved = tt.resolve_type_alias(*symbol_id);
                            if resolved == tt.dynamic_type() {
                                target
                            } else {
                                resolved
                            }
                        }
                        _ => target,
                    }
                };
                expr
            }
            TypedExpressionKind::ArrayLiteral { elements } => {
                if let Some(element) = self.array_element_of(target) {
                    for slot in elements.iter_mut() {
                        let value = std::mem::replace(
                            slot,
                            TypedExpression {
                                kind: TypedExpressionKind::Null,
                                ..expr_placeholder(target)
                            },
                        );
                        *slot = self.retype_literal_to(value, element);
                    }
                    let dynamic_element = matches!(
                        self.context
                            .type_table
                            .borrow()
                            .get(element)
                            .map(|ty| &ty.kind),
                        Some(crate::tast::TypeKind::Dynamic)
                    );
                    // Keep the contextual element type even when one slot fails;
                    // the array checker validates each slot against that type.
                    if !dynamic_element {
                        expr.expr_type = target;
                    }
                }
                expr
            }
            // An Int where a Float or Single is expected is that float.
            _ => {
                let (int_t, float_t, single_target) = {
                    let tt = self.context.type_table.borrow();
                    let single = matches!(
                        tt.get(target).map(|t| &t.kind),
                        Some(TypeKind::Abstract { symbol_id, .. })
                            if self.context.symbol_table.get_symbol(*symbol_id).is_some_and(|s| {
                                is_haxe_std_type(s, self.context.string_interner, &["Single"])
                            })
                    );
                    (tt.int_type(), tt.float_type(), single)
                };
                let float_target = target == float_t || single_target;
                if !float_target || expr.expr_type != int_t {
                    return expr;
                }
                let float_t = target;
                if let TypedExpressionKind::Literal {
                    value: LiteralValue::Int(n),
                } = expr.kind
                {
                    expr.kind = TypedExpressionKind::Literal {
                        value: LiteralValue::Float(n as f64),
                    };
                } else {
                    let inner = expr.clone();
                    expr.kind = TypedExpressionKind::Cast {
                        expression: Box::new(inner),
                        target_type: float_t,
                        cast_kind: CastKind::Implicit,
                    };
                }
                expr.expr_type = float_t;
                expr
            }
        }
    }
}

fn expr_placeholder(ty: TypeId) -> TypedExpression {
    TypedExpression {
        kind: TypedExpressionKind::Null,
        expr_type: ty,
        usage: VariableUsage::Copy,
        lifetime_id: LifetimeId::from_raw(1),
        source_location: SourceLocation::unknown(),
        metadata: ExpressionMetadata::default(),
    }
}
