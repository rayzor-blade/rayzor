//! `for`, comprehensions, and the iteration protocol.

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
    /// The abstract declaring the iterable's type, looked through generic
    /// instances. Its explicit iterator takes precedence over the underlying
    /// representation's iteration protocol.
    fn iterable_abstract(&self, iterable_ty: TypeId) -> Option<SymbolId> {
        let tt = self.context.type_table.borrow();
        let mut ty = iterable_ty;
        for _ in 0..8 {
            match tt.get(ty).map(|t| &t.kind) {
                Some(TypeKind::GenericInstance { base_type, .. }) => ty = *base_type,
                Some(TypeKind::Abstract { symbol_id, .. }) => return Some(*symbol_id),
                _ => return None,
            }
        }
        None
    }

    /// An abstract over a class instance that declares `keyValueIterator`:
    /// its representation has no builtin key-value shape to iterate.
    fn class_backed_kv_abstract(&self, iterable_ty: TypeId) -> bool {
        let Some(symbol) = self.iterable_abstract(iterable_ty) else {
            return false;
        };
        if !self.abstract_has_method(symbol, "keyValueIterator") {
            return false;
        }
        let tt = self.context.type_table.borrow();
        let declared = tt.resolve_abstract_underlying(symbol);
        let mut ty = iterable_ty;
        for _ in 0..8 {
            match tt.get(ty).map(|t| &t.kind) {
                Some(TypeKind::GenericInstance { base_type, .. }) => ty = *base_type,
                Some(TypeKind::Abstract { underlying, .. }) => match underlying.or(declared) {
                    Some(u) if u != ty => ty = u,
                    _ => return false,
                },
                Some(TypeKind::Class { .. }) => return true,
                _ => return false,
            }
        }
        false
    }

    fn abstract_has_method(&self, abstract_symbol: SymbolId, name: &str) -> bool {
        let name = self.context.string_interner.intern(name);
        self.resolve_class_method_symbol(abstract_symbol, name)
            .is_some()
    }

    /// Whether an abstract forwards `iterator` to the class instance it holds.
    /// Arrays and maps keep their builtin loops.
    fn forwards_class_iterator(&mut self, iterable_ty: TypeId, iterator: InternedString) -> bool {
        self.forwarded_method_receiver(iterable_ty, iterator)
            .is_some_and(|storage| {
                let table = self.context.type_table.borrow();
                let storage = Self::resolve_alias_chain(&table, storage);
                matches!(
                    table.get(storage).map(|t| &t.kind),
                    Some(TypeKind::Class { .. } | TypeKind::GenericInstance { .. })
                )
            })
    }

    /// An explicit iterator on an abstract, or a compatible `using` extension.
    fn iterable_iterator_call(&mut self, iterable_ty: TypeId, iter: &Expr) -> Option<Expr> {
        let iterator = self.context.string_interner.intern("iterator");
        let abstract_iterator = self
            .iterable_abstract(iterable_ty)
            .is_some_and(|symbol| self.abstract_has_method(symbol, "iterator"))
            || self.forwards_class_iterator(iterable_ty, iterator);
        if !abstract_iterator {
            let has_method = |name: &str| {
                let name = self.context.string_interner.intern(name);
                self.structural_method_return_type(iterable_ty, name)
                    .is_some()
                    || self
                        .resolve_type_to_class_symbol(iterable_ty)
                        .and_then(|symbol| self.resolve_class_method_symbol(symbol, name))
                        .and_then(|method| self.context.symbol_table.get_symbol(method))
                        .is_some_and(|method| {
                            matches!(
                                self.context
                                    .type_table
                                    .borrow()
                                    .get(method.type_id)
                                    .map(|t| &t.kind),
                                Some(TypeKind::Function { .. })
                            )
                        })
            };
            let builtin = matches!(
                self.context
                    .type_table
                    .borrow()
                    .get(iterable_ty)
                    .map(|t| &t.kind),
                Some(TypeKind::Array { .. } | TypeKind::Map { .. })
            );
            if builtin || has_method("iterator") || has_method("hasNext") && has_method("next") {
                return None;
            }
            self.find_static_extension_method(iterator, iterable_ty)?;
        }
        let span = iter.span;
        Some(Expr {
            kind: ExprKind::Call {
                expr: Box::new(Expr {
                    kind: ExprKind::Field {
                        expr: Box::new(iter.clone()),
                        field: "iterator".to_string(),
                        is_optional: false,
                    },
                    span,
                }),
                args: Vec::new(),
            },
            span,
        })
    }

    /// `for (k => v in e)` over a value that is not a builtin collection,
    /// desugared to `for (p in src) { var k = p.key; var v = p.value; body }`.
    /// `src` is `e.keyValueIterator()` when `e` declares one or a `using`
    /// extension supplies it, else `e` itself when it is the iterator.
    /// `None` leaves the loop to the generic path.
    fn key_value_iteration(
        &mut self,
        iterable_ty: TypeId,
        expression: &Expr,
        var: &str,
        key_var: &str,
        iter: &Expr,
        body: &Expr,
    ) -> LoweringResult<Option<Expr>> {
        let kind_of = |this: &Self, ty: TypeId| {
            this.context
                .type_table
                .borrow()
                .get(ty)
                .map(|t| t.kind.clone())
        };
        let kind = kind_of(self, iterable_ty);
        let primitive = matches!(kind, Some(TypeKind::Int | TypeKind::Float | TypeKind::Bool));
        let class_like = matches!(
            kind,
            Some(TypeKind::Class { .. } | TypeKind::Interface { .. } | TypeKind::Anonymous { .. })
        );
        let kv_abstract = self.class_backed_kv_abstract(iterable_ty);
        if !primitive && !class_like && !kv_abstract {
            return Ok(None);
        }
        let reject = |this: &Self, ty: TypeId| LoweringError::SemanticError {
            message: format!(
                "Cannot iterate on {}",
                super::super::macro_defer::render_type(
                    ty,
                    this.context.type_table,
                    &*this.context.symbol_table,
                    &*this.context.string_interner,
                    0,
                )
            ),
            location: this.context.create_location_from_span(expression.span),
        };
        // A concrete scalar where the protocol needs an iterator or a Bool.
        let scalar = |this: &Self, ty: TypeId, allow_bool: bool| match kind_of(this, ty) {
            Some(TypeKind::Int | TypeKind::Float | TypeKind::String | TypeKind::Void) => true,
            Some(TypeKind::Bool) => !allow_bool,
            _ => false,
        };
        let return_of = |this: &Self, ty: TypeId, name: &str| {
            let name = this.context.string_interner.intern(name);
            this.structural_method_return_type(ty, name)
                .or_else(|| this.class_method_return_type(ty, name))
        };
        let span = expression.span;
        let call_kv_iterator = || Expr {
            kind: ExprKind::Call {
                expr: Box::new(Expr {
                    kind: ExprKind::Field {
                        expr: Box::new(iter.clone()),
                        field: "keyValueIterator".to_string(),
                        is_optional: false,
                    },
                    span,
                }),
                args: Vec::new(),
            },
            span,
        };
        let source = if let Some(ret) = return_of(self, iterable_ty, "keyValueIterator") {
            if scalar(self, ret, false) {
                return Err(reject(self, ret));
            }
            call_kv_iterator()
        } else if kv_abstract {
            call_kv_iterator()
        } else if let Some(has_next) = return_of(self, iterable_ty, "hasNext") {
            if scalar(self, has_next, true) || return_of(self, iterable_ty, "next").is_none() {
                return Err(reject(self, iterable_ty));
            }
            iter.clone()
        } else if primitive {
            let kv = self.context.string_interner.intern("keyValueIterator");
            if self.find_static_extension_method(kv, iterable_ty).is_none() {
                return Err(reject(self, iterable_ty));
            }
            call_kv_iterator()
        } else {
            return Ok(None);
        };
        let pair = format!("__kv_{key_var}");
        let read = |field: &str| Expr {
            kind: ExprKind::Field {
                expr: Box::new(Expr {
                    kind: ExprKind::Ident(pair.clone()),
                    span,
                }),
                field: field.to_string(),
                is_optional: false,
            },
            span,
        };
        let bind = |name: &str, field: &str| {
            BlockElement::Expr(Expr {
                kind: ExprKind::Var {
                    name: name.to_string(),
                    type_hint: None,
                    expr: Some(Box::new(read(field))),
                    attrs: Default::default(),
                },
                span,
            })
        };
        let body = Expr {
            kind: ExprKind::Block(vec![
                bind(key_var, "key"),
                bind(var, "value"),
                BlockElement::Expr(body.clone()),
            ]),
            span,
        };
        Ok(Some(Expr {
            kind: ExprKind::For {
                var: pair.clone(),
                key_var: None,
                iter: Box::new(source),
                body: Box::new(body),
            },
            span,
        }))
    }

    /// Iterate the result of an abstract's iterator or a static extension.
    /// Receivers with their own hasNext()/next() keep that direct protocol.
    fn abstract_iteration(
        &mut self,
        iterable_ty: TypeId,
        expression: &Expr,
        var: &str,
        iter: &Expr,
        body: &Expr,
    ) -> Option<Expr> {
        let call = self.iterable_iterator_call(iterable_ty, iter)?;
        Some(Expr {
            kind: ExprKind::For {
                var: var.to_string(),
                key_var: None,
                iter: Box::new(call),
                body: Box::new(body.clone()),
            },
            span: expression.span,
        })
    }

    /// Lower a for-in loop expression (ExprKind::For).
    /// Extracted from lower_expression to reduce stack frame size.
    #[inline(never)]
    pub(crate) fn lower_for_expression(
        &mut self,
        expression: &Expr,
        var: &str,
        key_var: Option<&str>,
        iter: &Expr,
        body: &Expr,
    ) -> LoweringResult<TypedExpression> {
        // Check if the iterator is a range expression (0...len)
        // If so, desugar it to a while loop instead of trying to lower as iterable
        if let ExprKind::Binary {
            op: BinaryOp::Range,
            left,
            right,
        } = &iter.kind
        {
            // Desugar: for (i in start...end) { body }
            // Into: var i = start; while (i < end) { body; i++; }

            let start_expr = self.lower_expression(left)?;
            let end_expr = self.lower_expression(right)?;
            // Haxe evaluates both bounds once, start first: a non-literal end
            // is read into a local before the loop, and so is the start then.
            let mut bound_decls = Vec::new();
            let mut hoist_bound = |this: &mut Self, value: TypedExpression, suffix: &str| {
                let ty = value.expr_type;
                let name = this.context.intern_string(&format!("{var}__{suffix}"));
                let symbol = this.context.symbol_table.create_variable_with_type(
                    name,
                    this.context.current_scope,
                    ty,
                );
                bound_decls.push(TypedStatement::VarDeclaration {
                    symbol_id: symbol,
                    var_type: ty,
                    initializer: Some(value),
                    source_location: SourceLocation::unknown(),
                    mutability: crate::tast::Mutability::Immutable,
                });
                TypedExpression {
                    expr_type: ty,
                    kind: TypedExpressionKind::Variable { symbol_id: symbol },
                    usage: VariableUsage::Copy,
                    lifetime_id: LifetimeId::static_lifetime(),
                    source_location: SourceLocation::unknown(),
                    metadata: ExpressionMetadata::default(),
                }
            };
            let is_literal =
                |e: &TypedExpression| matches!(e.kind, TypedExpressionKind::Literal { .. });
            let (start_expr, end_expr) = if is_literal(&end_expr) {
                (start_expr, end_expr)
            } else {
                let start_expr = if is_literal(&start_expr) {
                    start_expr
                } else {
                    hoist_bound(self, start_expr, "start")
                };
                (start_expr, hoist_bound(self, end_expr, "end"))
            };

            // Create the loop body scope
            let loop_body_scope_id = ScopeId::from_raw(self.context.next_scope_id());

            // Create the loop variable
            let var_name = self.context.intern_string(var);
            let int_type = self.context.type_table.borrow().int_type();
            let var_symbol = self.context.symbol_table.create_variable_with_type(
                var_name,
                loop_body_scope_id,
                int_type,
            );
            // Haxe rebinds the loop variable EACH ITERATION, so a closure made
            // in the body captures that iteration's value. Driving the loop
            // with `i` itself gives every closure the one counter, holding the
            // value the loop stopped at. The counter is separate, and `i` is
            // declared from it inside the body.
            let counter_name = self.context.intern_string(&format!("{var}__counter"));
            let counter_symbol = self.context.symbol_table.create_variable_with_type(
                counter_name,
                loop_body_scope_id,
                int_type,
            );

            // Enter the loop body scope
            let old_scope = self.context.current_scope;
            self.context.current_scope = loop_body_scope_id;

            let body_stmt = self.convert_expression_to_statement(body)?;

            // Restore the previous scope
            self.context.current_scope = old_scope;

            // Create: var i = start
            let init_stmt = TypedStatement::VarDeclaration {
                symbol_id: counter_symbol,
                var_type: int_type,
                initializer: Some(start_expr),
                source_location: SourceLocation::unknown(),
                mutability: crate::tast::Mutability::Mutable,
            };

            // Create: i < end
            let var_ref = TypedExpression {
                expr_type: int_type,
                kind: TypedExpressionKind::Variable {
                    symbol_id: counter_symbol,
                },
                usage: VariableUsage::Copy,
                lifetime_id: LifetimeId::static_lifetime(),
                source_location: SourceLocation::unknown(),
                metadata: ExpressionMetadata::default(),
            };

            let condition = TypedExpression {
                expr_type: self.context.type_table.borrow().bool_type(),
                kind: TypedExpressionKind::BinaryOp {
                    left: Box::new(var_ref.clone()),
                    operator: BinaryOperator::Lt,
                    right: Box::new(end_expr),
                },
                usage: VariableUsage::Copy,
                lifetime_id: LifetimeId::static_lifetime(),
                source_location: SourceLocation::unknown(),
                metadata: ExpressionMetadata::default(),
            };

            // Create: i++
            let one_literal = TypedExpression {
                expr_type: int_type,
                kind: TypedExpressionKind::Literal {
                    value: LiteralValue::Int(1),
                },
                usage: VariableUsage::Copy,
                lifetime_id: LifetimeId::static_lifetime(),
                source_location: SourceLocation::unknown(),
                metadata: ExpressionMetadata::default(),
            };

            let increment = TypedExpression {
                expr_type: int_type,
                kind: TypedExpressionKind::BinaryOp {
                    left: Box::new(var_ref),
                    operator: BinaryOperator::AddAssign,
                    right: Box::new(one_literal),
                },
                usage: VariableUsage::Copy,
                lifetime_id: LifetimeId::static_lifetime(),
                source_location: SourceLocation::unknown(),
                metadata: ExpressionMetadata::default(),
            };

            // `var i = <counter>;` ahead of the body, so each iteration binds
            // its own `i` for any closure the body creates.
            let counter_ref = TypedExpression {
                expr_type: int_type,
                kind: TypedExpressionKind::Variable {
                    symbol_id: counter_symbol,
                },
                usage: VariableUsage::Copy,
                lifetime_id: LifetimeId::static_lifetime(),
                source_location: SourceLocation::unknown(),
                metadata: ExpressionMetadata::default(),
            };
            let bind_stmt = TypedStatement::VarDeclaration {
                symbol_id: var_symbol,
                var_type: int_type,
                initializer: Some(counter_ref),
                source_location: SourceLocation::unknown(),
                mutability: crate::tast::Mutability::Immutable,
            };
            let body_stmt = TypedStatement::Block {
                statements: vec![bind_stmt, body_stmt],
                scope_id: loop_body_scope_id,
                source_location: SourceLocation::unknown(),
            };

            // Create: for (var i = start; i < end; i++) { body }
            // Using TypedStatement::For separates the update from the body,
            // so `continue` properly executes i++ before jumping to condition.
            let for_stmt = TypedStatement::For {
                init: Some(Box::new(init_stmt)),
                condition: Some(condition),
                update: Some(increment),
                body: Box::new(body_stmt),
                source_location: SourceLocation::unknown(),
            };

            // Return block: { bounds; for (...) { body } }
            bound_decls.push(for_stmt);
            return Ok(TypedExpression {
                expr_type: self.context.type_table.borrow().void_type(),
                kind: TypedExpressionKind::Block {
                    statements: bound_decls,
                    scope_id: ScopeId::from_raw(self.context.next_scope_id()),
                },
                usage: VariableUsage::Move,
                lifetime_id: LifetimeId::static_lifetime(),
                source_location: SourceLocation::unknown(),
                metadata: ExpressionMetadata::default(),
            });
        }

        // Not a range - check if it's an Array (we can inline the iterator)

        // Lower the iterable expression first
        let iterable_expr = self.lower_expression(iter)?;

        if key_var.is_none() {
            if let Some(rewritten) =
                self.abstract_iteration(iterable_expr.expr_type, expression, var, iter, body)
            {
                return self.lower_expression(&rewritten);
            }
        }

        // Check if the iterable is an Array type - if so, we inline the iterator pattern
        // to avoid needing to compile ArrayIterator with its generic type parameters
        let is_array = {
            let type_table = self.context.type_table.borrow();
            if let Some(actual_type) = type_table.get(iterable_expr.expr_type) {
                matches!(&actual_type.kind, TypeKind::Array { .. })
            } else {
                false
            }
        };

        if is_array && key_var.is_none() {
            // INLINE ARRAY ITERATOR PATTERN:
            // for (x in arr) becomes:
            // {
            //     var _array = arr;
            //     var _i = 0;
            //     var _len = _array.length;
            //     while (_i < _len) {
            //         var x = _array[_i];
            //         body;
            //         _i++;
            //     }
            // }

            let loop_body_scope_id = ScopeId::from_raw(self.context.next_scope_id());
            let source_location = self.context.create_location_from_span(expression.span);
            let int_type = self.context.type_table.borrow().int_type();
            let bool_type = self.context.type_table.borrow().bool_type();
            let element_type = self.infer_element_type_from_iterable(&iterable_expr);

            // Calls and getters are evaluated once; local variables retain Haxe's
            // direct array access semantics when reassigned inside the body.
            let is_local = match iterable_expr.kind {
                TypedExpressionKind::Variable { symbol_id } => self
                    .context
                    .symbol_table
                    .get_symbol(symbol_id)
                    .is_some_and(|symbol| {
                        matches!(symbol.kind, SymbolKind::Variable | SymbolKind::Parameter)
                            && !symbol.is_static()
                            && !self.class_fields.values().any(|fields| {
                                fields.iter().any(|(_, field, _)| *field == symbol_id)
                            })
                    }),
                _ => false,
            };
            let (array_init, array_ref) = if is_local {
                (None, iterable_expr)
            } else {
                let array_type = iterable_expr.expr_type;
                let array_name = self.context.intern_string("_array");
                let array_symbol = self.context.symbol_table.create_variable_with_type(
                    array_name,
                    loop_body_scope_id,
                    array_type,
                );
                let array_init = TypedStatement::VarDeclaration {
                    symbol_id: array_symbol,
                    var_type: array_type,
                    initializer: Some(iterable_expr),
                    source_location,
                    mutability: crate::tast::Mutability::Immutable,
                };
                let array_ref = TypedExpression {
                    expr_type: array_type,
                    kind: TypedExpressionKind::Variable {
                        symbol_id: array_symbol,
                    },
                    usage: VariableUsage::Copy,
                    lifetime_id: LifetimeId::static_lifetime(),
                    source_location,
                    metadata: ExpressionMetadata::default(),
                };

                (Some(array_init), array_ref)
            };

            // Create loop variable
            let var_name = self.context.intern_string(var);
            let var_symbol = self.context.symbol_table.create_variable_with_type(
                var_name,
                loop_body_scope_id,
                element_type,
            );

            // Create internal _i counter
            let counter_name = self.context.intern_string("_i");
            let counter_symbol = self.context.symbol_table.create_variable_with_type(
                counter_name,
                loop_body_scope_id,
                int_type,
            );

            // Create internal _len variable
            let len_name = self.context.intern_string("_len");
            let len_symbol = self.context.symbol_table.create_variable_with_type(
                len_name,
                loop_body_scope_id,
                int_type,
            );

            // var _i = 0
            let zero_literal = TypedExpression {
                expr_type: int_type,
                kind: TypedExpressionKind::Literal {
                    value: LiteralValue::Int(0),
                },
                usage: VariableUsage::Copy,
                lifetime_id: LifetimeId::static_lifetime(),
                source_location,
                metadata: ExpressionMetadata::default(),
            };
            let counter_init = TypedStatement::VarDeclaration {
                symbol_id: counter_symbol,
                var_type: int_type,
                initializer: Some(zero_literal),
                source_location,
                mutability: crate::tast::Mutability::Mutable,
            };

            // var _len = arr.length (field access)
            // Create a symbol for the field access. The name "length" will be used during
            // HIR->MIR lowering to look up the stdlib runtime function (haxe_array_length)
            let length_name = self.context.intern_string("length");
            let length_symbol = self.context.symbol_table.create_variable(length_name);

            let length_access = TypedExpression {
                expr_type: int_type,
                kind: TypedExpressionKind::FieldAccess {
                    object: Box::new(array_ref.clone()),
                    field_symbol: length_symbol,
                    is_optional: false,
                },
                usage: VariableUsage::Copy,
                lifetime_id: LifetimeId::static_lifetime(),
                source_location,
                metadata: ExpressionMetadata::default(),
            };
            let len_init = TypedStatement::VarDeclaration {
                symbol_id: len_symbol,
                var_type: int_type,
                initializer: Some(length_access),
                source_location,
                mutability: crate::tast::Mutability::Immutable,
            };

            // _i < _len
            let counter_ref = TypedExpression {
                expr_type: int_type,
                kind: TypedExpressionKind::Variable {
                    symbol_id: counter_symbol,
                },
                usage: VariableUsage::Copy,
                lifetime_id: LifetimeId::static_lifetime(),
                source_location,
                metadata: ExpressionMetadata::default(),
            };
            let len_ref = TypedExpression {
                expr_type: int_type,
                kind: TypedExpressionKind::Variable {
                    symbol_id: len_symbol,
                },
                usage: VariableUsage::Copy,
                lifetime_id: LifetimeId::static_lifetime(),
                source_location,
                metadata: ExpressionMetadata::default(),
            };
            let condition = TypedExpression {
                expr_type: bool_type,
                kind: TypedExpressionKind::BinaryOp {
                    left: Box::new(counter_ref.clone()),
                    operator: BinaryOperator::Lt,
                    right: Box::new(len_ref),
                },
                usage: VariableUsage::Copy,
                lifetime_id: LifetimeId::static_lifetime(),
                source_location,
                metadata: ExpressionMetadata::default(),
            };

            // var x = arr[_i]
            let array_access = TypedExpression {
                expr_type: element_type,
                kind: TypedExpressionKind::ArrayAccess {
                    array: Box::new(array_ref),
                    index: Box::new(counter_ref.clone()),
                },
                usage: VariableUsage::Copy,
                lifetime_id: LifetimeId::static_lifetime(),
                source_location,
                metadata: ExpressionMetadata::default(),
            };
            let var_decl = TypedStatement::VarDeclaration {
                symbol_id: var_symbol,
                var_type: element_type,
                initializer: Some(array_access),
                source_location,
                mutability: crate::tast::Mutability::Immutable,
            };

            // Convert body
            let old_scope = self.context.current_scope;
            self.context.current_scope = loop_body_scope_id;
            let body_stmt = self.convert_expression_to_statement(body)?;
            self.context.current_scope = old_scope;

            // _i++
            let one_literal = TypedExpression {
                expr_type: int_type,
                kind: TypedExpressionKind::Literal {
                    value: LiteralValue::Int(1),
                },
                usage: VariableUsage::Copy,
                lifetime_id: LifetimeId::static_lifetime(),
                source_location,
                metadata: ExpressionMetadata::default(),
            };
            let increment = TypedExpression {
                expr_type: int_type,
                kind: TypedExpressionKind::BinaryOp {
                    left: Box::new(counter_ref),
                    operator: BinaryOperator::AddAssign,
                    right: Box::new(one_literal),
                },
                usage: VariableUsage::Copy,
                lifetime_id: LifetimeId::static_lifetime(),
                source_location,
                metadata: ExpressionMetadata::default(),
            };
            // for-body: { var x = arr[_i]; body }  — the _i++ is the loop UPDATE,
            // not a body statement. Using TypedStatement::For (like the range
            // desugar above) separates the update from the body so `continue`
            // executes _i++ before jumping to the condition; a `while` with _i++
            // at the end of the body would skip the increment on `continue` and
            // spin forever on the element at the `continue`.
            let for_body = TypedStatement::Block {
                statements: vec![var_decl, body_stmt],
                scope_id: loop_body_scope_id,
                source_location,
            };

            // for (; _i < _len; _i++) { var x = arr[_i]; body }
            let for_stmt = TypedStatement::For {
                init: None,
                condition: Some(condition),
                update: Some(increment),
                body: Box::new(for_body),
                source_location,
            };

            let mut statements = vec![counter_init, len_init, for_stmt];
            if let Some(array_init) = array_init {
                statements.insert(0, array_init);
            }

            // Return block: { var _i = 0; var _len = arr.length; for (...) }
            return Ok(TypedExpression {
                expr_type: self.context.type_table.borrow().void_type(),
                kind: TypedExpressionKind::Block {
                    statements,
                    scope_id: ScopeId::from_raw(self.context.next_scope_id()),
                },
                usage: VariableUsage::Move,
                lifetime_id: LifetimeId::static_lifetime(),
                source_location,
                metadata: ExpressionMetadata::default(),
            });
        }

        // For Map types (including IntMap/StringMap extern classes), emit a ForIn
        // statement that passes through to MIR level where keys_to_array + array
        // iteration handles it
        let map_key_value_types: Option<(TypeId, TypeId)> = {
            let type_table = self.context.type_table.borrow();
            // `Null<Map<K, V>>` iterates as the map it holds.
            let mut iterated = Self::resolve_alias_chain(&type_table, iterable_expr.expr_type);
            if let Some(TypeKind::Optional { inner_type }) =
                type_table.get(iterated).map(|t| &t.kind)
            {
                iterated = Self::resolve_alias_chain(&type_table, *inner_type);
            }
            if let Some(actual_type) = type_table.get(iterated) {
                match &actual_type.kind {
                    TypeKind::Map {
                        key_type,
                        value_type,
                    } => Some((*key_type, *value_type)),
                    TypeKind::Class {
                        symbol_id,
                        type_args,
                    } => {
                        // Check if this is IntMap<T> or StringMap<T> extern class
                        let class_name = self
                            .context
                            .symbol_table
                            .get_symbol(*symbol_id)
                            .and_then(|sym| self.context.string_interner.get(sym.name));
                        match class_name {
                            Some("IntMap") => {
                                let value_type = type_args
                                    .first()
                                    .copied()
                                    .unwrap_or_else(|| type_table.dynamic_type());
                                Some((type_table.int_type(), value_type))
                            }
                            Some("StringMap") => {
                                let value_type = type_args
                                    .first()
                                    .copied()
                                    .unwrap_or_else(|| type_table.dynamic_type());
                                Some((type_table.string_type(), value_type))
                            }
                            Some("ObjectMap") => {
                                // ObjectMap<K, V> has two type args
                                let key_type = type_args
                                    .first()
                                    .copied()
                                    .unwrap_or_else(|| type_table.dynamic_type());
                                let value_type = type_args
                                    .get(1)
                                    .copied()
                                    .unwrap_or_else(|| type_table.dynamic_type());
                                Some((key_type, value_type))
                            }
                            _ => None,
                        }
                    }
                    _ => None,
                }
            } else {
                None
            }
        };

        if let Some((key_type_id, value_type_id)) = map_key_value_types {
            let loop_body_scope_id = ScopeId::from_raw(self.context.next_scope_id());
            let source_location = self.context.create_location_from_span(expression.span);

            // The loop variable always binds the VALUE: `for (v in map)` iterates map
            // VALUES in Haxe (keys come from `for (k in map.keys())`), and
            // `for (k => v in map)` binds v to the value and k to the key. Previously
            // single-variable iteration bound the variable to the KEY type, so e.g.
            // `for (v in stringIntMap) sum += v` typed v as String → `sum += v`
            // compiled as string concat and the Int value was cast to a string
            // pointer → SIGSEGV.
            let var_name = self.context.intern_string(var);
            let var_type = value_type_id;
            let var_symbol = self.context.symbol_table.create_variable_with_type(
                var_name,
                loop_body_scope_id,
                var_type,
            );

            // Create key variable if key=>value syntax is used
            let key_sym = if let Some(ref key_name) = key_var {
                let key_interned = self.context.intern_string(key_name);
                Some(self.context.symbol_table.create_variable_with_type(
                    key_interned,
                    loop_body_scope_id,
                    key_type_id,
                ))
            } else {
                None
            };

            let old_scope = self.context.current_scope;
            self.context.current_scope = loop_body_scope_id;
            let body_stmt = self.convert_expression_to_statement(body)?;
            self.context.current_scope = old_scope;

            let for_in_stmt = TypedStatement::ForIn {
                value_var: var_symbol,
                key_var: key_sym,
                iterable: iterable_expr,
                body: Box::new(body_stmt),
                source_location,
            };

            return Ok(TypedExpression {
                expr_type: self.context.type_table.borrow().void_type(),
                kind: TypedExpressionKind::Block {
                    statements: vec![for_in_stmt],
                    scope_id: loop_body_scope_id,
                },
                usage: VariableUsage::Move,
                lifetime_id: LifetimeId::static_lifetime(),
                source_location,
                metadata: ExpressionMetadata::default(),
            });
        }

        if let Some(key_var) = key_var {
            if let Some(rewritten) = self.key_value_iteration(
                iterable_expr.expr_type,
                expression,
                var,
                key_var,
                iter,
                body,
            )? {
                return self.lower_expression(&rewritten);
            }
        }

        // For non-Array, non-Map types (classes with iterator protocol, interfaces, etc.),
        // emit a ForIn statement and let MIR handle the iteration dispatch.
        {
            let loop_body_scope_id = ScopeId::from_raw(self.context.next_scope_id());
            let source_location = self.context.create_location_from_span(expression.span);

            let var_name = self.context.intern_string(var);
            let element_type = self.infer_element_type_from_iterable(&iterable_expr);
            let var_symbol = self.context.symbol_table.create_variable_with_type(
                var_name,
                loop_body_scope_id,
                element_type,
            );

            let key_sym = if let Some(ref key_name) = key_var {
                let key_interned = self.context.intern_string(key_name);
                let int_type = self.context.type_table.borrow().int_type();
                Some(self.context.symbol_table.create_variable_with_type(
                    key_interned,
                    loop_body_scope_id,
                    int_type,
                ))
            } else {
                None
            };

            let old_scope = self.context.current_scope;
            self.context.current_scope = loop_body_scope_id;
            let body_stmt = self.convert_expression_to_statement(body)?;
            self.context.current_scope = old_scope;

            let for_in_stmt = TypedStatement::ForIn {
                value_var: var_symbol,
                key_var: key_sym,
                iterable: iterable_expr,
                body: Box::new(body_stmt),
                source_location,
            };

            return Ok(TypedExpression {
                expr_type: self.context.type_table.borrow().void_type(),
                kind: TypedExpressionKind::Block {
                    statements: vec![for_in_stmt],
                    scope_id: loop_body_scope_id,
                },
                usage: VariableUsage::Move,
                lifetime_id: LifetimeId::static_lifetime(),
                source_location,
                metadata: ExpressionMetadata::default(),
            });
        }
    }

    /// A comprehension's `for` head: a range stays the range the comprehension
    /// counts over, not the `IntIterator` a range value is.
    fn lower_iteration_head(&mut self, iter: &Expr) -> LoweringResult<TypedExpression> {
        let ExprKind::Binary {
            op: BinaryOp::Range,
            left,
            right,
        } = &iter.kind
        else {
            return self.lower_expression(iter);
        };
        let left = self.lower_expression(left)?;
        let right = self.lower_expression(right)?;
        let kind = TypedExpressionKind::BinaryOp {
            left: Box::new(left),
            operator: BinaryOperator::Range,
            right: Box::new(right),
        };
        let expr_type = self.infer_expression_type(&kind)?;
        Ok(TypedExpression {
            expr_type,
            usage: self.determine_variable_usage(&kind),
            lifetime_id: self.assign_lifetime(&kind, &expr_type),
            metadata: self.analyze_expression_metadata(&kind),
            source_location: self.context.span_to_location(&iter.span),
            kind,
        })
    }

    /// Lower array comprehension: [for (i in 0...10) i * 2]
    pub(crate) fn lower_array_comprehension(
        &mut self,
        for_parts: &[parser::ComprehensionFor],
        expr: &Expr,
        location: &SourceLocation,
    ) -> LoweringResult<TypedExpression> {
        // Create a new scope for the comprehension
        let comprehension_scope = self
            .context
            .scope_tree
            .create_scope(Some(self.context.current_scope));

        let previous_scope = self.context.current_scope;
        self.context.current_scope = comprehension_scope;

        // Lower all for parts
        let mut typed_for_parts = Vec::new();

        for for_part in for_parts {
            // Lower the iterator expression first
            let mut typed_iterator = self.lower_iteration_head(&for_part.iter)?;
            if let Some(call) =
                self.iterable_iterator_call(typed_iterator.expr_type, &for_part.iter)
            {
                typed_iterator = self.lower_expression(&call)?;
            }

            // Determine the element type from the iterator, as a `for`
            // statement over the same iterable would.
            let (mut element_type, key_type) = self.infer_iterator_types(&typed_iterator)?;
            if element_type == self.context.type_table.borrow().dynamic_type() {
                element_type = self.infer_element_type_from_iterable(&typed_iterator);
            }

            // Create symbol for the loop variable
            let var_name = self.context.intern_string(&for_part.var);
            let var_symbol = self.context.symbol_table.create_variable_with_type(
                var_name,
                comprehension_scope,
                element_type,
            );

            // Handle optional key variable for key-value iteration
            let key_var_symbol = if let Some(key_var) = &for_part.key_var {
                let key_type =
                    key_type.unwrap_or_else(|| self.context.type_table.borrow().int_type());
                let key_name = self.context.intern_string(key_var);
                let symbol = self.context.symbol_table.create_variable_with_type(
                    key_name,
                    comprehension_scope,
                    key_type,
                );
                Some(symbol)
            } else {
                None
            };

            typed_for_parts.push(TypedComprehensionFor {
                var_symbol,
                key_var_symbol,
                iterator: typed_iterator,
                var_type: element_type,
                key_type,
                scope_id: comprehension_scope,
                source_location: location.clone(),
            });
        }

        // The body is an element of the array the context expects, so an
        // untyped `cast` in it takes that element type.
        let expected_element = self
            .expected_arg_type_stack
            .last()
            .copied()
            .flatten()
            .or(self.context.expected_return_type)
            .and_then(
                |ty| match self.context.type_table.borrow().get(ty).map(|t| &t.kind) {
                    Some(TypeKind::Array { element_type }) => Some(*element_type),
                    _ => None,
                },
            );
        self.expected_arg_type_stack.push(expected_element);
        let typed_expr = self.lower_expression(expr);
        self.expected_arg_type_stack.pop();
        let typed_expr = typed_expr?;
        let element_type = typed_expr.expr_type;

        // Restore the previous scope
        self.context.current_scope = previous_scope;

        // Create the array type
        let array_type = self
            .context
            .type_table
            .borrow_mut()
            .create_array_type(element_type);

        Ok(TypedExpression {
            expr_type: array_type,
            kind: TypedExpressionKind::ArrayComprehension {
                for_parts: typed_for_parts,
                expression: Box::new(typed_expr),
                element_type,
            },
            usage: VariableUsage::Copy,
            lifetime_id: crate::tast::LifetimeId::first(),
            source_location: location.clone(),
            metadata: ExpressionMetadata::default(),
        })
    }

    /// Lower map comprehension: [for (i in 0...10) i => i * 2]
    pub(crate) fn lower_map_comprehension(
        &mut self,
        for_parts: &[parser::ComprehensionFor],
        key: &Expr,
        value: &Expr,
        location: &SourceLocation,
    ) -> LoweringResult<TypedExpression> {
        // Create a new scope for the comprehension
        let comprehension_scope = self
            .context
            .scope_tree
            .create_scope(Some(self.context.current_scope));

        let previous_scope = self.context.current_scope;
        self.context.current_scope = comprehension_scope;

        // Lower all for parts
        let mut typed_for_parts = Vec::new();

        for for_part in for_parts {
            // Lower the iterator expression first
            let mut typed_iterator = self.lower_iteration_head(&for_part.iter)?;
            if let Some(call) =
                self.iterable_iterator_call(typed_iterator.expr_type, &for_part.iter)
            {
                typed_iterator = self.lower_expression(&call)?;
            }

            // Determine the element type from the iterator, as a `for`
            // statement over the same iterable would.
            let (mut element_type, key_type) = self.infer_iterator_types(&typed_iterator)?;
            if element_type == self.context.type_table.borrow().dynamic_type() {
                element_type = self.infer_element_type_from_iterable(&typed_iterator);
            }

            // Create symbol for the loop variable
            let var_name = self.context.intern_string(&for_part.var);
            let var_symbol = self.context.symbol_table.create_variable_with_type(
                var_name,
                comprehension_scope,
                element_type,
            );

            // Handle optional key variable for key-value iteration
            let key_var_symbol = if let Some(key_var) = &for_part.key_var {
                let key_type =
                    key_type.unwrap_or_else(|| self.context.type_table.borrow().int_type());
                let key_name = self.context.intern_string(key_var);
                let symbol = self.context.symbol_table.create_variable_with_type(
                    key_name,
                    comprehension_scope,
                    key_type,
                );
                Some(symbol)
            } else {
                None
            };

            typed_for_parts.push(TypedComprehensionFor {
                var_symbol,
                key_var_symbol,
                iterator: typed_iterator,
                var_type: element_type,
                key_type,
                scope_id: comprehension_scope,
                source_location: location.clone(),
            });
        }

        // Lower the key and value expressions in the comprehension scope
        let typed_key = self.lower_expression(key)?;
        let typed_value = self.lower_expression(value)?;

        let mut key_value = &typed_key;
        while let TypedExpressionKind::Conditional {
            then_expr,
            else_expr: None,
            ..
        } = &key_value.kind
        {
            key_value = then_expr;
        }
        let key_type = key_value.expr_type;
        let value_type = typed_value.expr_type;

        // Restore the previous scope
        self.context.current_scope = previous_scope;

        // Typed like a map literal: the concrete map for K, so its methods
        // resolve with V known.
        let map_type = self
            .resolve_multitype_map_to_concrete(&[key_type, value_type])
            .unwrap_or_else(|| {
                self.context
                    .type_table
                    .borrow_mut()
                    .create_map_type(key_type, value_type)
            });

        Ok(TypedExpression {
            expr_type: map_type,
            kind: TypedExpressionKind::MapComprehension {
                for_parts: typed_for_parts,
                key_expr: Box::new(typed_key),
                value_expr: Box::new(typed_value),
                key_type,
                value_type,
            },
            usage: VariableUsage::Copy,
            lifetime_id: crate::tast::LifetimeId::first(),
            source_location: location.clone(),
            metadata: ExpressionMetadata::default(),
        })
    }

    /// Convert for-in loop to iterator-based while loop for TAST compatibility
    ///
    /// Haxe for-in loops use the iterator pattern:
    /// ```haxe
    /// for (x in iterable) { body }
    /// // becomes:
    /// var __iter = iterable.iterator();
    /// while (__iter.hasNext()) {
    ///     var x = __iter.next();
    ///     body;
    /// }
    /// ```
    fn convert_for_in_to_c_style_for(
        &mut self,
        variable: SymbolId,
        key_variable: Option<SymbolId>,
        iterable: TypedExpression,
        body: TypedStatement,
        loop_body_scope_id: ScopeId,
        source_location: SourceLocation,
    ) -> LoweringResult<TypedStatement> {
        // Infer element type from the iterable
        let element_type = self.infer_element_type_from_iterable(&iterable);
        let bool_type = self.context.type_table.borrow().bool_type();
        let int_type = self.context.type_table.borrow().int_type();

        // Create iterator type (Dynamic for now, should be Iterator<T> or KeyValueIterator<K,V>)
        let iter_type = self.context.type_table.borrow().dynamic_type();

        // Create: var __iter = iterable.iterator() or iterable.keyValueIterator()
        let iter_str = self.context.intern_string("__iter");
        let iterator_symbol = self.context.symbol_table.create_variable(iter_str);

        // Choose iterator method based on whether we have key-value iteration
        let iterator_method_name = if key_variable.is_some() {
            self.context.intern_string("keyValueIterator")
        } else {
            self.context.intern_string("iterator")
        };
        let iterator_method_symbol = self
            .context
            .symbol_table
            .create_variable(iterator_method_name);

        let iterator_call = TypedExpression {
            expr_type: iter_type,
            kind: TypedExpressionKind::MethodCall {
                receiver: Box::new(iterable),
                method_symbol: iterator_method_symbol,
                arguments: vec![],
                type_arguments: vec![],
                is_optional: false,
            },
            usage: VariableUsage::Move,
            lifetime_id: LifetimeId::static_lifetime(),
            source_location,
            metadata: ExpressionMetadata::default(),
        };

        let init_stmt = TypedStatement::VarDeclaration {
            symbol_id: iterator_symbol,
            var_type: iter_type,
            initializer: Some(iterator_call),
            source_location,
            mutability: crate::tast::Mutability::Mutable,
        };

        // Create iterator variable reference
        let iterator_var = TypedExpression {
            expr_type: iter_type,
            kind: TypedExpressionKind::Variable {
                symbol_id: iterator_symbol,
            },
            usage: VariableUsage::Copy,
            lifetime_id: LifetimeId::static_lifetime(),
            source_location,
            metadata: ExpressionMetadata::default(),
        };

        // Create condition: __iter.hasNext()
        let has_next_name = self.context.intern_string("hasNext");
        let has_next_symbol = self.context.symbol_table.create_variable(has_next_name);
        let condition = TypedExpression {
            expr_type: bool_type,
            kind: TypedExpressionKind::MethodCall {
                receiver: Box::new(iterator_var.clone()),
                method_symbol: has_next_symbol,
                arguments: vec![],
                type_arguments: vec![],
                is_optional: false,
            },
            usage: VariableUsage::Copy,
            lifetime_id: LifetimeId::static_lifetime(),
            source_location,
            metadata: ExpressionMetadata::default(),
        };

        // Create loop body statements
        let mut loop_statements = Vec::new();

        if let Some(key_sym) = key_variable {
            // Key-value iteration: for (key => value in iterable)
            // var __pair = __iter.next();
            // var key = __pair.key;
            // var value = __pair.value;

            let pair_type = self.context.type_table.borrow().dynamic_type();
            let pair_str = self.context.intern_string("__pair");
            let pair_symbol = self.context.symbol_table.create_variable(pair_str);

            let next_name = self.context.intern_string("next");
            let next_symbol = self.context.symbol_table.create_variable(next_name);
            let next_call = TypedExpression {
                expr_type: pair_type,
                kind: TypedExpressionKind::MethodCall {
                    receiver: Box::new(iterator_var),
                    method_symbol: next_symbol,
                    arguments: vec![],
                    type_arguments: vec![],
                    is_optional: false,
                },
                usage: VariableUsage::Move,
                lifetime_id: LifetimeId::static_lifetime(),
                source_location,
                metadata: ExpressionMetadata::default(),
            };

            let pair_decl = TypedStatement::VarDeclaration {
                symbol_id: pair_symbol,
                var_type: pair_type,
                initializer: Some(next_call),
                source_location,
                mutability: crate::tast::Mutability::Mutable,
            };
            loop_statements.push(pair_decl);

            // Create pair variable reference
            let pair_var = TypedExpression {
                expr_type: pair_type,
                kind: TypedExpressionKind::Variable {
                    symbol_id: pair_symbol,
                },
                usage: VariableUsage::Copy,
                lifetime_id: LifetimeId::static_lifetime(),
                source_location,
                metadata: ExpressionMetadata::default(),
            };

            // var key = __pair.key
            let key_field_name = self.context.intern_string("key");
            let key_field_symbol = self.context.symbol_table.create_variable(key_field_name);
            let key_access = TypedExpression {
                expr_type: int_type, // Keys are typically Int for arrays, could be other types for maps
                kind: TypedExpressionKind::FieldAccess {
                    object: Box::new(pair_var.clone()),
                    field_symbol: key_field_symbol,
                    is_optional: false,
                },
                usage: VariableUsage::Copy,
                lifetime_id: LifetimeId::static_lifetime(),
                source_location,
                metadata: ExpressionMetadata::default(),
            };

            let key_decl = TypedStatement::VarDeclaration {
                symbol_id: key_sym,
                var_type: int_type,
                initializer: Some(key_access),
                source_location,
                mutability: crate::tast::Mutability::Mutable,
            };
            loop_statements.push(key_decl);

            // var value = __pair.value
            let value_field_name = self.context.intern_string("value");
            let value_field_symbol = self.context.symbol_table.create_variable(value_field_name);
            let value_access = TypedExpression {
                expr_type: element_type,
                kind: TypedExpressionKind::FieldAccess {
                    object: Box::new(pair_var),
                    field_symbol: value_field_symbol,
                    is_optional: false,
                },
                usage: VariableUsage::Copy,
                lifetime_id: LifetimeId::static_lifetime(),
                source_location,
                metadata: ExpressionMetadata::default(),
            };

            let value_decl = TypedStatement::VarDeclaration {
                symbol_id: variable,
                var_type: element_type,
                initializer: Some(value_access),
                source_location,
                mutability: crate::tast::Mutability::Mutable,
            };
            loop_statements.push(value_decl);
        } else {
            // Simple iteration: for (value in iterable)
            // var value = __iter.next()
            let next_name = self.context.intern_string("next");
            let next_symbol = self.context.symbol_table.create_variable(next_name);
            let next_call = TypedExpression {
                expr_type: element_type,
                kind: TypedExpressionKind::MethodCall {
                    receiver: Box::new(iterator_var),
                    method_symbol: next_symbol,
                    arguments: vec![],
                    type_arguments: vec![],
                    is_optional: false,
                },
                usage: VariableUsage::Move,
                lifetime_id: LifetimeId::static_lifetime(),
                source_location,
                metadata: ExpressionMetadata::default(),
            };

            let value_decl = TypedStatement::VarDeclaration {
                symbol_id: variable,
                var_type: element_type,
                initializer: Some(next_call),
                source_location,
                mutability: crate::tast::Mutability::Mutable,
            };
            loop_statements.push(value_decl);
        }

        // Add the loop body
        loop_statements.push(body);

        // Create while body block
        let while_body = TypedStatement::Block {
            statements: loop_statements,
            scope_id: loop_body_scope_id,
            source_location,
        };

        // Create while loop: while (__iter.hasNext()) { ... }
        let while_stmt = TypedStatement::While {
            condition,
            body: Box::new(while_body),
            do_while: false,
            source_location,
        };

        // Return block: { var __iter = iterable.iterator(); while (__iter.hasNext()) { ... } }
        Ok(TypedStatement::Block {
            statements: vec![init_stmt, while_stmt],
            scope_id: ScopeId::from_raw(self.context.next_scope_id()),
            source_location,
        })
    }

    /// `xs.iterator()` yields what `xs` holds. The call's own type names the
    /// iterator class, whose element the class alone cannot say, so the
    /// receiver answers instead — the same element `for (x in xs)` binds.
    fn element_type_from_iterator_call(&self, iterable: &TypedExpression) -> Option<TypeId> {
        let (receiver, method_symbol) = match &iterable.kind {
            TypedExpressionKind::MethodCall {
                receiver,
                method_symbol,
                arguments,
                ..
            } if arguments.is_empty() => (receiver, *method_symbol),
            _ => return None,
        };
        let name = self
            .context
            .symbol_table
            .get_symbol(method_symbol)
            .and_then(|s| self.context.string_interner.get(s.name))?;
        if name != "iterator" {
            return None;
        }
        let tt = self.context.type_table.borrow();
        match tt.get(receiver.expr_type).map(|t| &t.kind) {
            Some(crate::tast::core::TypeKind::Array { element_type }) => Some(*element_type),
            Some(crate::tast::core::TypeKind::Map { value_type, .. }) => Some(*value_type),
            Some(crate::tast::core::TypeKind::Class { type_args, .. })
            | Some(crate::tast::core::TypeKind::Interface { type_args, .. })
                if type_args.len() == 1 =>
            {
                Some(type_args[0])
            }
            _ => None,
        }
    }

    /// Infer the element type from an iterable expression (array, map, etc.)
    fn infer_element_type_from_iterable(&self, iterable: &TypedExpression) -> TypeId {
        if let Some(elem) = self.element_type_from_iterator_call(iterable) {
            return elem;
        }
        let dynamic = self.context.type_table.borrow().dynamic_type();
        let mut ty = iterable.expr_type;
        let mut seen = std::collections::BTreeSet::new();
        for _ in 0..32 {
            if !seen.insert(ty) {
                break;
            }
            let kind = self
                .context
                .type_table
                .borrow()
                .get(ty)
                .map(|t| t.kind.clone());
            match kind {
                Some(TypeKind::Array { element_type }) => return element_type,
                Some(TypeKind::Map { value_type, .. }) => return value_type,
                // `Null<Array<T>>` iterates as its array.
                Some(TypeKind::Optional { inner_type }) => ty = inner_type,
                Some(TypeKind::Abstract {
                    symbol_id,
                    underlying,
                    ..
                }) => {
                    if let Some(element) = self.structural_element_type(ty) {
                        return element;
                    }
                    let Some(underlying) = underlying.or_else(|| {
                        self.context
                            .type_table
                            .borrow()
                            .resolve_abstract_underlying(symbol_id)
                    }) else {
                        break;
                    };
                    ty = self.substitute_receiver_type(underlying, ty);
                }
                Some(TypeKind::TypeAlias {
                    symbol_id,
                    target_type,
                    type_args,
                }) => {
                    if let Some(element) = self.structural_element_type(ty) {
                        return element;
                    }
                    ty = self.substitute_alias_args(
                        target_type,
                        &self.alias_bindings(symbol_id, &type_args),
                    );
                }
                // Keep the element's type parameter for MIR specialization.
                Some(TypeKind::Class { .. } | TypeKind::Anonymous { .. }) => {
                    return self.structural_element_type(ty).unwrap_or(dynamic);
                }
                _ => break,
            }
        }
        dynamic
    }

    fn is_bare_type_param(&self, ty: TypeId) -> bool {
        matches!(
            self.context.type_table.borrow().get(ty).map(|t| &t.kind),
            Some(TypeKind::TypeParameter { .. }) | Some(TypeKind::Placeholder { .. })
        )
    }

    /// The single type argument of a one-parameter protocol, which is what an
    /// unbound `next()` return stands for. A two-parameter iterator answers with
    /// a pair rather than a bare parameter, so it never reaches here.
    fn sole_type_arg(&self, ty: TypeId) -> Option<TypeId> {
        let tt = self.context.type_table.borrow();
        match tt.get(ty).map(|t| &t.kind) {
            Some(crate::tast::core::TypeKind::TypeAlias { type_args, .. })
            | Some(crate::tast::core::TypeKind::Class { type_args, .. })
            | Some(crate::tast::core::TypeKind::Interface { type_args, .. })
                if type_args.len() == 1 =>
            {
                Some(type_args[0])
            }
            _ => None,
        }
    }

    fn structural_element_type(&self, ty: TypeId) -> Option<TypeId> {
        let next = self.context.string_interner.intern("next");
        if let Some(elem) = self
            .structural_method_return_type(ty, next)
            .or_else(|| self.class_method_return_type(ty, next))
        {
            // A declaration restored from the cache can carry no parameter list
            // to bind against, leaving the element as the parameter itself; the
            // receiver's own argument is what that parameter stands for.
            if self.is_bare_type_param(elem) {
                if let Some(arg) = self.sole_type_arg(ty) {
                    return Some(arg);
                }
            }
            return Some(elem);
        }
        let iterator = self.context.string_interner.intern("iterator");
        let it = self
            .structural_method_return_type(ty, iterator)
            .or_else(|| self.class_method_return_type(ty, iterator))?;
        self.structural_method_return_type(it, next)
            .or_else(|| self.class_method_return_type(it, next))
    }

    /// A class or abstract method's return type, bound to the receiver.
    fn class_method_return_type(
        &self,
        ty: TypeId,
        method: crate::tast::InternedString,
    ) -> Option<TypeId> {
        let class_symbol = match self.context.type_table.borrow().get(ty).map(|t| &t.kind) {
            Some(TypeKind::Class { symbol_id, .. } | TypeKind::Abstract { symbol_id, .. }) => {
                *symbol_id
            }
            _ => return None,
        };
        let method_symbol = self.resolve_class_method_symbol(class_symbol, method)?;
        let method_type = self.context.symbol_table.get_symbol(method_symbol)?.type_id;
        let return_type = match self
            .context
            .type_table
            .borrow()
            .get(method_type)
            .map(|t| &t.kind)
        {
            Some(TypeKind::Function { return_type, .. }) => *return_type,
            _ => return None,
        };
        Some(self.substitute_receiver_type(return_type, ty))
    }

    /// Determine variable usage based on expression kind (simplified for TAST)
    pub(crate) fn determine_variable_usage(&self, kind: &TypedExpressionKind) -> VariableUsage {
        match kind {
            TypedExpressionKind::Literal { .. } => {
                // Literals are always copyable
                VariableUsage::Copy
            }
            _ => {
                // Default to copy for TAST - ownership analysis happens in semantic graph
                VariableUsage::Copy
            }
        }
    }
}
