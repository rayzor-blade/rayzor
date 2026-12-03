//! `var` binding, and the inference that fills an untyped one.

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
    /// Monomorph rewrite: if `arr_ast` names a var that was declared as an
    /// untyped empty array literal (still `Array<Dynamic>`), bind its element
    /// type from `elem_ast`'s peeked type. Called BEFORE lowering the
    /// `arr.push(e)` / `arr[i] = e`, so the receiver and every later reference
    /// resolve to the concrete `Array<T>` and route through the typed (e.g. f64)
    /// push/get path instead of the generic one that truncates floats.
    pub(crate) fn try_bind_inferred_array(&mut self, arr_ast: &Expr, elem_ast: &Expr) {
        let name = match &arr_ast.kind {
            ExprKind::Ident(n) => n.clone(),
            _ => return,
        };
        let interned = self.context.intern_string(&name);
        let sym = match self.resolve_symbol_in_scope_hierarchy(interned) {
            Some(s) => s,
            None => return,
        };
        if !self.empty_array_inferred.contains_key(&sym) {
            return;
        }
        // A use happened on an empty-inferred array. Resolve the element type:
        // cheap syntactic peek first, then lower Call/Field/Index args (e.g.
        // `a.push(x.getFlat(i))`) and function literals for their type — the
        // lowered result is discarded (the push re-lowers it).
        let elem_ty = self.peek_ast_expr_type(elem_ast).or_else(|| {
            if matches!(
                &elem_ast.kind,
                ExprKind::Call { .. }
                    | ExprKind::Field { .. }
                    | ExprKind::Index { .. }
                    | ExprKind::New { .. }
                    | ExprKind::Function(_)
                    | ExprKind::Arrow { .. }
            ) {
                self.lower_expression(elem_ast).ok().map(|te| te.expr_type)
            } else {
                None
            }
        });
        // Only bind to a CONCRETE element type; Dynamic/Unknown/None means the
        // type is uncertain at this use — mark it (a later peekable push can
        // still bind & clear it; if not, it warns at end of file).
        let concrete = elem_ty.filter(|t| {
            let tt = self.context.type_table.borrow();
            !matches!(
                tt.get(*t).map(|ty| &ty.kind),
                None | Some(TypeKind::Dynamic) | Some(TypeKind::Unknown) | Some(TypeKind::Error)
            )
        });
        match concrete {
            Some(t) => {
                let array_ty = self.context.type_table.borrow_mut().create_array_type(t);
                self.context.symbol_table.update_symbol_type(sym, array_ty);
                self.empty_array_inferred.remove(&sym);
                self.empty_array_used_uncertain.remove(&sym);
            }
            None => {
                self.empty_array_used_uncertain.insert(sym);
            }
        }
    }

    /// A comparison of an untyped empty array's element with a value of
    /// concrete type binds the element to that type, as Haxe unifies the
    /// monomorph there.
    pub(crate) fn try_bind_inferred_array_by_comparison(&mut self, left: &Expr, right: &Expr) {
        fn strip(mut e: &Expr) -> &Expr {
            while let ExprKind::Paren(inner) = &e.kind {
                e = inner;
            }
            e
        }
        for (element, other) in [(strip(left), right), (strip(right), left)] {
            let ExprKind::Index { expr: recv, .. } = &element.kind else {
                continue;
            };
            let concrete = self.peek_ast_expr_type(other).is_some_and(|t| {
                let tt = self.context.type_table.borrow();
                !matches!(
                    tt.get(t).map(|ty| &ty.kind),
                    None | Some(
                        TypeKind::Dynamic
                            | TypeKind::Unknown
                            | TypeKind::Error
                            | TypeKind::Placeholder { .. }
                    )
                )
            });
            if concrete {
                self.try_bind_inferred_array(recv, other);
                return;
            }
        }
    }

    /// An untyped empty array passed for an `Array<T>` formal with a concrete
    /// `T` is that array type, as the use binds Haxe's monomorph.
    pub(crate) fn try_bind_inferred_array_to_formal(&mut self, arg_ast: &Expr, formal: TypeId) {
        let ExprKind::Ident(name) = &arg_ast.kind else {
            return;
        };
        let interned = self.context.intern_string(name);
        let Some(sym) = self.resolve_symbol_in_scope_hierarchy(interned) else {
            return;
        };
        if !self.empty_array_inferred.contains_key(&sym) {
            return;
        }
        let concrete = {
            let tt = self.context.type_table.borrow();
            let formal = Self::resolve_alias_chain(&tt, formal);
            match tt.get(formal).map(|t| &t.kind) {
                Some(TypeKind::Array { element_type }) => (!matches!(
                    tt.get(*element_type).map(|t| &t.kind),
                    None | Some(
                        TypeKind::Dynamic
                            | TypeKind::Unknown
                            | TypeKind::Error
                            | TypeKind::TypeParameter { .. }
                    )
                ))
                .then_some(formal),
                _ => None,
            }
        };
        if let Some(array_ty) = concrete {
            self.context.symbol_table.update_symbol_type(sym, array_ty);
            self.empty_array_inferred.remove(&sym);
            self.empty_array_used_uncertain.remove(&sym);
        }
    }

    /// Drain the "untyped empty array, element type uncertain" warnings: symbols
    /// that were used but never bound to a concrete element type, so they stay
    /// `Array<Dynamic>`. Returns (declaration location, message) pairs for the
    /// pipeline to surface as `Correctness` warnings. Call after `lower_file`.
    pub fn take_empty_array_warnings(&mut self) -> Vec<(SourceLocation, String)> {
        let mut out = Vec::new();
        for sym in std::mem::take(&mut self.empty_array_used_uncertain) {
            if let Some(loc) = self.empty_array_inferred.get(&sym) {
                out.push((
                    *loc,
                    "type of array literal can not be inferred at assignment, \
                     this would fall back to Array<Dynamic>; annotate \
                     `var a:Array<T> = []` for deterministic behavior at runtime"
                        .to_string(),
                ));
            }
        }
        out
    }

    /// Infer generic type arguments from constructor argument types.
    /// When `new Container(42)` is written without explicit `<Int>`, this matches
    /// constructor param types (TypeParameter) against argument types to infer type args.
    /// Resolve `@:multiType` for the `haxe.ds.Map` abstract. When the
    /// caller writes `new Map<K, V>(...)`, replace the construction with
    /// the right concrete container based on K:
    ///
    ///   - K = String      → haxe.ds.StringMap<V>
    ///   - K = Int         → haxe.ds.IntMap<V>
    ///   - K = EnumValue   → haxe.ds.EnumValueMap<K, V>
    ///   - otherwise       → haxe.ds.ObjectMap<K, V>
    ///
    /// Returns `(class_type, type_args, class_name_override)`. When the
    /// receiver isn't `Map`, returns the inputs unchanged. This is a
    /// targeted shim — proper `@:multiType` parsing + general resolution
    /// is the long-term fix (would also unlock `EnumMap`, custom user
    /// abstracts that use the same dispatch trick, etc.). For now `Map`
    /// is the only abstract that needs this and using a non-Map abstract
    /// here would be a no-op pass-through.
    /// Reverse of `resolve_multitype_map_to_concrete` for the cases where
    /// the concrete arity dropped K. Returns the K TypeId given the
    /// concrete container's class symbol — e.g. `StringMap` ↦ `String`,
    /// `IntMap` ↦ `Int`. Returns `None` for `ObjectMap`/`EnumValueMap`
    /// (their K is already carried, so the caller doesn't need this) or
    /// unrecognized class names. Used when `var m:Map<String,V> = new Map()`
    /// has been annotation-resolved to `StringMap<V>` and we need the
    /// abstract's `<K, V>` type args back to re-run multiType cleanly at
    /// the New site.
    pub(crate) fn recover_map_key_type_from_concrete(
        &self,
        concrete_sym: SymbolId,
    ) -> Option<TypeId> {
        let name = self.context.symbol_table.get_symbol(concrete_sym)?.name;
        let name_str = self.context.string_interner.get(name)?.to_string();
        let tt = self.context.type_table.borrow();
        match name_str.as_str() {
            "StringMap" => Some(tt.string_type()),
            "IntMap" => Some(tt.int_type()),
            _ => None,
        }
    }

    /// The declared entry types of a Map literal, including concrete map classes.
    pub(crate) fn map_literal_entry_types(&self, mut ty: TypeId) -> Option<(TypeId, TypeId)> {
        let substitutions = crate::tast::type_substitution::TypeSubstitutions {
            type_table: self.context.type_table,
            symbol_table: self.context.symbol_table,
            class_type_params: Some(&self.class_type_params),
        };
        for _ in 0..32 {
            ty = substitutions.resolve_alias_type(ty);
            match self.context.type_table.borrow().get(ty).map(|t| &t.kind) {
                Some(TypeKind::Optional { inner_type }) => ty = *inner_type,
                _ => break,
            }
        }
        let tt = self.context.type_table.borrow();
        let mut remaining = tt.len();
        let (symbol, args) = loop {
            remaining = remaining.checked_sub(1)?;
            match &tt.get(ty)?.kind {
                TypeKind::TypeAlias { target_type, .. } => ty = *target_type,
                TypeKind::Map {
                    key_type,
                    value_type,
                } => return Some((*key_type, *value_type)),
                TypeKind::Class {
                    symbol_id,
                    type_args,
                }
                | TypeKind::Abstract {
                    symbol_id,
                    type_args,
                    ..
                } => break (*symbol_id, type_args),
                TypeKind::GenericInstance {
                    base_type,
                    type_args,
                    ..
                } => break (tt.get(*base_type)?.symbol_id()?, type_args),
                _ => return None,
            }
        };
        let name = self.context.symbol_table.get_symbol(symbol)?.name;
        match self.context.string_interner.get(name)?.rsplit('.').next()? {
            "StringMap" => Some((tt.string_type(), *args.first()?)),
            "IntMap" => Some((tt.int_type(), *args.first()?)),
            "Map" | "ObjectMap" | "EnumValueMap" => Some((*args.first()?, *args.get(1)?)),
            _ => None,
        }
    }

    /// Desugar f.bind(a, _, c) → function(b) { return f(a, b, c); }
    /// Handles partial application where `_` marks unbound parameters.
    pub(crate) fn lower_bind_expression(
        &mut self,
        expression: &Expr,
        receiver: TypedExpression,
        bind_args: &[Expr],
        null_safe: bool,
    ) -> LoweringResult<TypedExpression> {
        use crate::tast::core::TypeKind;

        // Get function type info
        let (func_params, func_return_type) = {
            let tt = self.context.type_table.borrow();
            if let Some(type_info) = tt.get(receiver.expr_type) {
                if let TypeKind::Function {
                    params,
                    return_type,
                    ..
                } = &type_info.kind
                {
                    (params.clone(), *return_type)
                } else {
                    return Err(LoweringError::IncompleteImplementation {
                        feature: "bind on non-function type".to_string(),
                        location: self.context.create_location(),
                    });
                }
            } else {
                return Err(LoweringError::IncompleteImplementation {
                    feature: "bind: unknown function type".to_string(),
                    location: self.context.create_location(),
                });
            }
        };

        let location = self
            .context
            .create_location_from_span(expression.span.clone());

        // The receiver and the bound arguments are evaluated at bind time: a
        // local receiver and each non-literal argument are copied into fresh
        // locals the lambda captures. A class method stays bound to `this`.
        let mut prelude: Vec<TypedStatement> = Vec::new();
        let receiver_is_local = match &receiver.kind {
            TypedExpressionKind::Variable { symbol_id } => {
                let is_method = self
                    .context
                    .class_context_stack
                    .last()
                    .and_then(|class| self.class_methods.get(class))
                    .is_some_and(|methods| methods.iter().any(|(_, sym, _)| sym == symbol_id));
                !is_method
                    && self
                        .context
                        .symbol_table
                        .get_symbol(*symbol_id)
                        .is_some_and(|s| {
                            matches!(
                                s.kind,
                                crate::tast::SymbolKind::Variable
                                    | crate::tast::SymbolKind::Parameter
                            )
                        })
            }
            _ => false,
        };
        let receiver = if receiver_is_local {
            self.bind_time_local(receiver, "_bound_receiver", location, &mut prelude)
        } else {
            receiver
        };
        let mut bound_values: Vec<Option<TypedExpression>> = Vec::with_capacity(bind_args.len());
        for (i, bind_arg) in bind_args.iter().enumerate() {
            if matches!(&bind_arg.kind, ExprKind::Ident(name) if name == "_") {
                bound_values.push(None);
                continue;
            }
            let value = self.lower_expression(bind_arg)?;
            let value = match value.kind {
                TypedExpressionKind::Literal { .. } | TypedExpressionKind::Null => value,
                _ => self.bind_time_local(value, &format!("_bound_{i}"), location, &mut prelude),
            };
            bound_values.push(Some(value));
        }
        // `f?.bind()` calls through `?.`: a null `f` gives null when called.
        let null_check_receiver = null_safe.then(|| receiver.clone());

        // Enter new function scope for the generated lambda
        let _function_scope = self.context.enter_scope(ScopeKind::Function);

        let mut lambda_params = Vec::new();
        let mut call_args: Vec<TypedExpression> = Vec::new();

        // Process bind args — `_` becomes a lambda parameter, others are bound values
        for (i, bind_arg) in bind_args.iter().enumerate() {
            let is_placeholder = matches!(&bind_arg.kind, ExprKind::Ident(name) if name == "_");

            if is_placeholder {
                // Create a lambda parameter for this placeholder
                let param_type = if i < func_params.len() {
                    func_params[i]
                } else {
                    self.context.type_table.borrow().dynamic_type()
                };
                let param_name = format!("_bind_{}", i);
                let param_interned = self.context.string_interner.intern(&param_name);
                let param_symbol = self.context.symbol_table.create_variable_with_type(
                    param_interned,
                    self.context.current_scope,
                    param_type,
                );

                lambda_params.push(TypedParameter {
                    symbol_id: param_symbol,
                    name: param_interned,
                    param_type,
                    is_optional: false,
                    default_value: None,
                    mutability: crate::tast::symbols::Mutability::Immutable,
                    ownership: Default::default(),
                    source_location: location,
                });

                // Reference to this parameter in the call
                call_args.push(TypedExpression {
                    kind: TypedExpressionKind::Variable {
                        symbol_id: param_symbol,
                    },
                    expr_type: param_type,
                    usage: VariableUsage::Copy,
                    lifetime_id: crate::tast::LifetimeId::default(),
                    source_location: location,
                    metadata: ExpressionMetadata::default(),
                });
            } else if let Some(value) = bound_values[i].take() {
                call_args.push(value);
            }
        }

        // Any remaining function params not covered by bind args become lambda params
        for i in bind_args.len()..func_params.len() {
            let param_type = func_params[i];
            let param_name = format!("_bind_{}", i);
            let param_interned = self.context.string_interner.intern(&param_name);
            let param_symbol = self.context.symbol_table.create_variable_with_type(
                param_interned,
                self.context.current_scope,
                param_type,
            );

            lambda_params.push(TypedParameter {
                symbol_id: param_symbol,
                name: param_interned,
                param_type,
                is_optional: false,
                default_value: None,
                mutability: crate::tast::symbols::Mutability::Immutable,
                ownership: Default::default(),
                source_location: location,
            });

            call_args.push(TypedExpression {
                kind: TypedExpressionKind::Variable {
                    symbol_id: param_symbol,
                },
                expr_type: param_type,
                usage: VariableUsage::Copy,
                lifetime_id: crate::tast::LifetimeId::default(),
                source_location: location,
                metadata: ExpressionMetadata::default(),
            });
        }

        // Body: return f(bound_args..., unbound_args...). A method value
        // (`tryOverflow.bind(a)`, `this.m.bind(a)`, `o.m.bind(a)`) is called
        // on its receiver, spelled out so the lambda captures it like any
        // other call; a bare name means `this`.
        // `this` is spelled as the variable so the lambda captures it.
        let this_var = |this_: &mut Self| {
            let this_name = this_.context.intern_string("this");
            let this_symbol = this_
                .resolve_symbol_in_scope_hierarchy(this_name)
                .unwrap_or_else(|| this_.context.symbol_table.create_variable(this_name));
            let this_type = this_
                .context
                .class_context_stack
                .last()
                .and_then(|cs| this_.context.symbol_table.get_symbol(*cs))
                .map(|s| s.type_id)
                .unwrap_or_else(|| this_.context.type_table.borrow().dynamic_type());
            TypedExpression {
                expr_type: this_type,
                kind: TypedExpressionKind::Variable {
                    symbol_id: this_symbol,
                },
                usage: VariableUsage::Copy,
                lifetime_id: crate::tast::LifetimeId::default(),
                source_location: location,
                metadata: ExpressionMetadata::default(),
            }
        };
        let bound_method = match &receiver.kind {
            TypedExpressionKind::Variable { symbol_id } => self
                .context
                .class_context_stack
                .last()
                .and_then(|class| self.class_methods.get(class))
                .and_then(|methods| {
                    methods
                        .iter()
                        .find(|(_, sym, is_static)| sym == symbol_id && !is_static)
                        .map(|(_, sym, _)| *sym)
                })
                .map(|method_symbol| (this_var(self), method_symbol)),
            TypedExpressionKind::MethodReference {
                receiver: method_receiver,
                method_symbol,
            } => {
                let receiver_expr =
                    if matches!(method_receiver.kind, TypedExpressionKind::This { .. }) {
                        this_var(self)
                    } else {
                        (**method_receiver).clone()
                    };
                Some((receiver_expr, *method_symbol))
            }
            _ => None,
        };
        let call_kind = if let Some((receiver_expr, method_symbol)) = bound_method {
            TypedExpressionKind::MethodCall {
                receiver: Box::new(receiver_expr),
                method_symbol,
                arguments: call_args,
                type_arguments: Vec::new(),
                is_optional: false,
            }
        } else {
            TypedExpressionKind::FunctionCall {
                function: Box::new(receiver),
                arguments: call_args,
                type_arguments: Vec::new(),
            }
        };
        let call_expr = TypedExpression {
            kind: call_kind,
            expr_type: func_return_type,
            usage: VariableUsage::Copy,
            lifetime_id: crate::tast::LifetimeId::default(),
            source_location: location,
            metadata: ExpressionMetadata::default(),
        };
        let call_expr = match null_check_receiver {
            Some(target) => {
                let bool_type = self.context.type_table.borrow().bool_type();
                let wrap = |kind, expr_type| TypedExpression {
                    kind,
                    expr_type,
                    usage: VariableUsage::Copy,
                    lifetime_id: crate::tast::LifetimeId::default(),
                    source_location: location,
                    metadata: ExpressionMetadata::default(),
                };
                let null = wrap(TypedExpressionKind::Null, target.expr_type);
                let is_null = wrap(
                    TypedExpressionKind::BinaryOp {
                        left: Box::new(target),
                        operator: crate::tast::node::BinaryOperator::Eq,
                        right: Box::new(null),
                    },
                    bool_type,
                );
                wrap(
                    TypedExpressionKind::Conditional {
                        condition: Box::new(is_null),
                        then_expr: Box::new(wrap(TypedExpressionKind::Null, func_return_type)),
                        else_expr: Some(Box::new(call_expr)),
                    },
                    func_return_type,
                )
            }
            None => call_expr,
        };

        // A Void function has no value to return: the call is the statement.
        let returns_void = self
            .context
            .type_table
            .borrow()
            .get(func_return_type)
            .is_some_and(|t| matches!(t.kind, TypeKind::Void));
        let body = if returns_void {
            vec![
                TypedStatement::Expression {
                    expression: call_expr,
                    source_location: location,
                },
                TypedStatement::Return {
                    value: None,
                    source_location: location,
                },
            ]
        } else {
            vec![TypedStatement::Return {
                value: Some(call_expr),
                source_location: location,
            }]
        };

        // Exit function scope
        self.context.exit_scope();

        // Compute Send-ness from the lambda's free variables. A lambda whose
        // captures are all `Send` produces a Function value that's itself
        // `Send` — safe to pass to `Thread.spawn` / `Future.create` / any
        // other Send sink. A lambda that captures non-Send state (an object
        // without `@:derive([Send])`, etc.) yields a Function value with
        // `is_send = false`, propagating the constraint through every
        // subsequent API the value passes through.
        //
        // Without this, the trait checker's `TypeKind::Function` rule has
        // to either reject ALL function values (over-restrictive: rejects
        // legitimate `Thread.spawn(named_fn)` calls and breaks `WorkerPool`,
        // `Future.all`, etc.) or accept ALL function values (unsound:
        // closures with non-Send captures escape to other threads). The
        // per-construction Send computation lets us be precise.
        let captures_are_send = {
            use crate::tast::capture_analyzer::CaptureAnalyzer;
            use crate::tast::trait_checker::TraitChecker;
            let analyzer = CaptureAnalyzer::new(crate::tast::ScopeId::invalid());
            let analysis = analyzer.analyze_function_literal(&lambda_params, &body);
            let trait_checker = TraitChecker::new(
                self.context.type_table,
                self.context.symbol_table,
                self.context.string_interner,
                &[],
            );
            analysis
                .captures
                .iter()
                .all(|c| !c.type_id.is_valid() || trait_checker.is_send(c.type_id))
        };

        // Result type: function from unbound params → return type
        let lambda_param_types: Vec<TypeId> = lambda_params.iter().map(|p| p.param_type).collect();
        let result_type = if captures_are_send {
            // Common case — route through the cached factory.
            self.context
                .type_table
                .borrow_mut()
                .create_function_type(lambda_param_types, func_return_type)
        } else {
            // Non-Send capture present — bypass the shape-keyed cache so
            // this lambda's TypeId carries the `is_send = false` bit
            // independently from any other lambda of the same signature.
            let mut effects = crate::tast::core::FunctionEffects::default();
            effects.is_send = false;
            self.context
                .type_table
                .borrow_mut()
                .create_function_type_with_effects(lambda_param_types, func_return_type, effects)
        };

        let lambda = TypedExpression {
            kind: TypedExpressionKind::FunctionLiteral {
                parameters: lambda_params,
                body,
                return_type: func_return_type,
            },
            expr_type: result_type,
            usage: VariableUsage::Copy,
            lifetime_id: crate::tast::LifetimeId::default(),
            source_location: location,
            metadata: ExpressionMetadata::default(),
        };
        if prelude.is_empty() {
            return Ok(lambda);
        }
        prelude.push(TypedStatement::Expression {
            expression: lambda,
            source_location: location,
        });
        Ok(TypedExpression {
            kind: TypedExpressionKind::Block {
                statements: prelude,
                scope_id: ScopeId::from_raw(self.context.next_scope_id()),
            },
            expr_type: result_type,
            usage: VariableUsage::Copy,
            lifetime_id: crate::tast::LifetimeId::default(),
            source_location: location,
            metadata: ExpressionMetadata::default(),
        })
    }

    /// `value` stored in a fresh local declared by `prelude`; a read of it.
    fn bind_time_local(
        &mut self,
        value: TypedExpression,
        name: &str,
        location: SourceLocation,
        prelude: &mut Vec<TypedStatement>,
    ) -> TypedExpression {
        let ty = value.expr_type;
        let interned = self.context.string_interner.intern(name);
        let symbol = self.context.symbol_table.create_variable_with_type(
            interned,
            self.context.current_scope,
            ty,
        );
        // Never reassigned: the lambda captures its value, not a cell.
        if let Some(sym) = self.context.symbol_table.get_symbol_mut(symbol) {
            sym.mutability = crate::tast::Mutability::Immutable;
        }
        prelude.push(TypedStatement::VarDeclaration {
            symbol_id: symbol,
            var_type: ty,
            initializer: Some(value),
            mutability: crate::tast::Mutability::Immutable,
            source_location: location,
        });
        TypedExpression {
            kind: TypedExpressionKind::Variable { symbol_id: symbol },
            expr_type: ty,
            usage: VariableUsage::Copy,
            lifetime_id: crate::tast::LifetimeId::default(),
            source_location: location,
            metadata: ExpressionMetadata::default(),
        }
    }
}

impl<'a> AstLowering<'a> {
    pub(crate) fn record_inferred_map(&mut self, symbol: SymbolId, init: &Expr, ty: TypeId) {
        if is_bare_new_map(init) && self.map_class_name(ty).as_deref() == Some("Map") {
            self.inferred_maps.insert(symbol, init.clone());
        }
    }

    pub(crate) fn try_bind_inferred_map(&mut self, map: &Expr, key: &Expr, value: &Expr) {
        let ExprKind::Ident(name) = &map.kind else {
            return;
        };
        let name = self.context.intern_string(name);
        let Some(symbol) = self.resolve_symbol_in_scope_hierarchy(name) else {
            return;
        };
        if !self.inferred_maps.contains_key(&symbol) {
            return;
        }
        if self
            .context
            .symbol_table
            .get_symbol(symbol)
            .is_some_and(|s| self.map_class_name(s.type_id).as_deref() != Some("Map"))
        {
            return;
        }
        let Some(key) = self.peek_map_operand_type(key) else {
            return;
        };
        let Some(value) = self.peek_map_operand_type(value) else {
            return;
        };
        if let Some(ty) = self.resolve_multitype_map_to_concrete(&[key, value]) {
            self.context.symbol_table.update_symbol_type(symbol, ty);
        }
    }

    pub(crate) fn finish_inferred_maps(&mut self, statements: &mut [TypedStatement]) {
        for statement in statements {
            let TypedStatement::VarDeclaration {
                symbol_id,
                var_type,
                initializer,
                ..
            } = statement
            else {
                continue;
            };
            let Some(source) = self.inferred_maps.remove(symbol_id) else {
                continue;
            };
            let Some(ty) = self
                .context
                .symbol_table
                .get_symbol(*symbol_id)
                .map(|s| s.type_id)
            else {
                continue;
            };
            if ty == *var_type {
                continue;
            }
            let previous = self.context.expected_new_type_hint.replace(ty);
            let lowered = self.lower_expression(&source);
            self.context.expected_new_type_hint = previous;
            match lowered {
                Ok(value) => {
                    *var_type = ty;
                    *initializer = Some(value);
                }
                Err(error) => self.collected_errors.push(error),
            }
        }
    }

    /// For each unannotated `var x = new Map()` in `elements`, the first later
    /// `x.set(k, v)` or `x[k] = v`, whose operands type the map's K and V.
    pub(crate) fn scan_map_ctor_uses(
        &self,
        elements: &[BlockElement],
    ) -> BTreeMap<(String, usize), (Expr, Expr)> {
        let mut uses = BTreeMap::new();
        for (i, elem) in elements.iter().enumerate() {
            let BlockElement::Expr(e) = elem else {
                continue;
            };
            let ExprKind::Var {
                name,
                type_hint: None,
                expr: Some(init),
                ..
            } = &e.kind
            else {
                continue;
            };
            if !is_bare_new_map(init) {
                continue;
            }
            // Uses end where a later declaration of the same name shadows this one.
            let found = elements[i + 1..]
                .iter()
                .take_while(|later| !redeclares(later, name))
                .find_map(|later| match later {
                    BlockElement::Expr(le) => first_map_use(le, name),
                    _ => None,
                });
            if let Some((k, v)) = found {
                // An operand declared after the map is read off its initializer:
                // the map's own declaration cannot see it yet.
                let declared_later = |operand: &Expr| -> Expr {
                    if let ExprKind::Ident(operand_name) = &operand.kind
                        && let Some(initializer) =
                            elements[i + 1..].iter().find_map(|later| match later {
                                BlockElement::Expr(Expr {
                                    kind:
                                        ExprKind::Var {
                                            name,
                                            type_hint: None,
                                            expr: Some(initializer),
                                            ..
                                        },
                                    ..
                                }) if name == operand_name => Some(initializer),
                                _ => None,
                            })
                    {
                        return (**initializer).clone();
                    }
                    operand.clone()
                };
                uses.insert(
                    (name.clone(), init.span.start),
                    (declared_later(k), declared_later(v)),
                );
            }
        }
        uses
    }

    /// The concrete map an unannotated `var x = new Map()` should construct,
    /// read off its first `set`; `None` leaves the declaration as it was.
    /// The concrete map class a `Map<K,V>` annotation resolved to, for
    /// building an empty-map literal `[]` as that class.
    /// `[]` where a Map is expected: the empty map, as `new` of the class the
    /// type picks.
    pub(crate) fn empty_map_literal(
        &self,
        expr: &parser::Expr,
        target_ty: Option<TypeId>,
    ) -> Option<parser::Expr> {
        if !matches!(&expr.kind, parser::ExprKind::Array(e) if e.is_empty()) {
            return None;
        }
        let name = self.map_class_name(target_ty?)?;
        Some(parser::Expr {
            kind: parser::ExprKind::New {
                type_path: parser::TypePath {
                    package: Vec::new(),
                    name,
                    sub: None,
                },
                params: Vec::new(),
                args: Vec::new(),
            },
            span: expr.span,
        })
    }

    pub(crate) fn map_class_name(&self, target_ty: TypeId) -> Option<String> {
        use crate::tast::core::TypeKind;
        let tt = self.context.type_table.borrow();
        let mut target_ty = target_ty;
        for _ in 0..32 {
            let kind = &tt.get(target_ty)?.kind;
            if let TypeKind::Class { symbol_id, .. }
            | TypeKind::Abstract { symbol_id, .. }
            | TypeKind::TypeAlias { symbol_id, .. } = kind
            {
                let name = self
                    .context
                    .symbol_table
                    .get_symbol(*symbol_id)
                    .and_then(|symbol| self.context.string_interner.get(symbol.name));
                if let Some(
                    name @ ("Map" | "StringMap" | "IntMap" | "ObjectMap" | "EnumValueMap"),
                ) = name
                {
                    return Some(name.to_owned());
                }
            }
            target_ty = match kind {
                TypeKind::TypeAlias { target_type, .. } => *target_type,
                TypeKind::GenericInstance { base_type, .. } => *base_type,
                _ => return None,
            };
        }
        None
    }

    pub(crate) fn map_ctor_hint(&mut self, var_name: &str, init: &Expr) -> Option<TypeId> {
        if !is_bare_new_map(init) {
            return None;
        }
        let (k, v) = self
            .map_first_uses
            .last()?
            .get(&(var_name.to_string(), init.span.start))?
            .clone();
        let kt = self.peek_map_operand_type(&k)?;
        let vt = self.peek_map_operand_type(&v)?;
        self.resolve_multitype_map_to_concrete(&[kt, vt])
    }

    fn peek_map_operand_type(&mut self, e: &Expr) -> Option<TypeId> {
        let ty = self.peek_ast_expr_type(e).or_else(|| {
            matches!(
                &e.kind,
                ExprKind::Call { .. }
                    | ExprKind::Field { .. }
                    | ExprKind::Index { .. }
                    | ExprKind::New { .. }
            )
            .then(|| self.lower_expression(e).ok().map(|te| te.expr_type))
            .flatten()
        })?;
        let tt = self.context.type_table.borrow();
        let concrete = !matches!(
            tt.get(ty).map(|t| &t.kind),
            None | Some(
                crate::tast::core::TypeKind::Dynamic
                    | crate::tast::core::TypeKind::Unknown
                    | crate::tast::core::TypeKind::TypeParameter { .. }
                    | crate::tast::core::TypeKind::Placeholder { .. }
            )
        );
        concrete.then_some(ty)
    }
}

/// Whether `e` declares a local named `name`.
fn redeclares(e: &BlockElement, name: &str) -> bool {
    matches!(e, BlockElement::Expr(x) if matches!(&x.kind,
        ExprKind::Var { name: n, .. } | ExprKind::Final { name: n, .. } if n == name))
}

fn is_bare_new_map(e: &Expr) -> bool {
    matches!(
        &e.kind,
        ExprKind::New { type_path, params, args }
            if matches!(type_path.name.as_str(), "Map" | "ObjectMap")
                && params.is_empty()
                && args.is_empty()
    )
}

/// The first `name.set(k, v)` or `name[k] = v` in `e`, in source order.
fn first_map_use<'e>(e: &'e Expr, name: &str) -> Option<(&'e Expr, &'e Expr)> {
    use parser::AssignOp;
    let is_var = |x: &Expr| matches!(&x.kind, ExprKind::Ident(n) if n == name);
    match &e.kind {
        ExprKind::Call { expr, args } => {
            if let ExprKind::Field {
                expr: recv, field, ..
            } = &expr.kind
            {
                if field == "set" && args.len() == 2 && is_var(recv) {
                    return Some((&args[0], &args[1]));
                }
            }
            first_map_use(expr, name).or_else(|| args.iter().find_map(|a| first_map_use(a, name)))
        }
        ExprKind::Assign { left, op, right } => {
            if let ExprKind::Index { expr: recv, index } = &left.kind {
                if matches!(op, AssignOp::Assign) && is_var(recv) {
                    return Some((index, right));
                }
            }
            first_map_use(left, name).or_else(|| first_map_use(right, name))
        }
        ExprKind::Field { expr, .. }
        | ExprKind::Unary { expr, .. }
        | ExprKind::Cast { expr, .. }
        | ExprKind::TypeCheck { expr, .. }
        | ExprKind::Untyped(expr)
        | ExprKind::Meta { expr, .. }
        | ExprKind::Paren(expr)
        | ExprKind::Inline(expr)
        | ExprKind::Throw(expr) => first_map_use(expr, name),
        ExprKind::Index { expr, index } => {
            first_map_use(expr, name).or_else(|| first_map_use(index, name))
        }
        ExprKind::New { args, .. } | ExprKind::Array(args) | ExprKind::Tuple(args) => {
            args.iter().find_map(|a| first_map_use(a, name))
        }
        ExprKind::Binary { left, right, .. } => {
            first_map_use(left, name).or_else(|| first_map_use(right, name))
        }
        ExprKind::Ternary {
            cond,
            then_expr,
            else_expr,
        } => first_map_use(cond, name)
            .or_else(|| first_map_use(then_expr, name))
            .or_else(|| first_map_use(else_expr, name)),
        ExprKind::Object(fields) => fields.iter().find_map(|f| first_map_use(&f.expr, name)),
        ExprKind::Block(elements) => elements.iter().find_map(|el| match el {
            BlockElement::Expr(x) => first_map_use(x, name),
            _ => None,
        }),
        ExprKind::Var { expr, .. } | ExprKind::Final { expr, .. } | ExprKind::Return(expr) => {
            expr.as_deref().and_then(|x| first_map_use(x, name))
        }
        ExprKind::If {
            cond,
            then_branch,
            else_branch,
        } => first_map_use(cond, name)
            .or_else(|| first_map_use(then_branch, name))
            .or_else(|| else_branch.as_deref().and_then(|x| first_map_use(x, name))),
        ExprKind::Switch {
            expr,
            cases,
            default,
        } => first_map_use(expr, name)
            .or_else(|| cases.iter().find_map(|c| first_map_use(&c.body, name)))
            .or_else(|| default.as_deref().and_then(|x| first_map_use(x, name))),
        ExprKind::For { iter, body, .. } => {
            first_map_use(iter, name).or_else(|| first_map_use(body, name))
        }
        ExprKind::While { cond, body } | ExprKind::DoWhile { body, cond } => {
            first_map_use(cond, name).or_else(|| first_map_use(body, name))
        }
        ExprKind::Try {
            expr,
            catches,
            finally_block,
        } => first_map_use(expr, name)
            .or_else(|| catches.iter().find_map(|c| first_map_use(&c.body, name)))
            .or_else(|| {
                finally_block
                    .as_deref()
                    .and_then(|x| first_map_use(x, name))
            }),
        ExprKind::Function(f) => f.body.as_deref().and_then(|x| first_map_use(x, name)),
        ExprKind::Arrow { expr, .. } => first_map_use(expr, name),
        ExprKind::ArrayComprehension { expr, .. } => first_map_use(expr, name),
        ExprKind::MapComprehension { key, value, .. } => {
            first_map_use(key, name).or_else(|| first_map_use(value, name))
        }
        _ => None,
    }
}

impl AstLowering<'_> {
    /// The type a `var x = null` local takes from its first assignment: the
    /// assigned type, or `Null<T>` for a scalar; none while the assigned type
    /// is itself unknown.
    pub(crate) fn null_local_binding(&self, assigned: TypeId) -> Option<TypeId> {
        let mut tt = self.context.type_table.borrow_mut();
        match tt.get(assigned).map(|t| &t.kind) {
            None
            | Some(TypeKind::Dynamic)
            | Some(TypeKind::Unknown)
            | Some(TypeKind::Error)
            | Some(TypeKind::Void) => None,
            Some(TypeKind::Int) | Some(TypeKind::Float) | Some(TypeKind::Bool) => {
                Some(tt.create_optional_type(assigned))
            }
            Some(_) => Some(assigned),
        }
    }
}
