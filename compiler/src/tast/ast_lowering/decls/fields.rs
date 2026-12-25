//! Fields, functions, parameters and signatures.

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
    /// Lower a function declaration (not used anymore - functions are in module fields)
    fn lower_function_declaration(
        &mut self,
        function_decl: &Function,
    ) -> LoweringResult<TypedDeclaration> {
        let function_name = self.context.intern_string(&function_decl.name);
        let function_symbol = self.context.symbol_table.create_function(function_name);

        // Enter function scope
        let function_scope = self.context.enter_scope(ScopeKind::Function);

        // Process type parameters
        let type_params = self.lower_type_parameters(&function_decl.type_params)?;
        let type_param_map: BTreeMap<InternedString, TypeId> = type_params
            .iter()
            .map(|tp| (tp.name, TypeId::invalid()))
            .collect();
        self.context.push_type_parameters(type_param_map);

        // Process parameters
        let mut parameters = Vec::with_capacity(function_decl.params.len());
        for param in &function_decl.params {
            parameters.push(self.lower_parameter(param)?);
        }

        // Process return type
        let return_type = if let Some(ret_type) = &function_decl.return_type {
            self.lower_type(ret_type)?
        } else {
            self.context.type_table.borrow().void_type()
        };

        // Process body
        let body = if let Some(body_expr) = &function_decl.body {
            // Convert expression to statement
            vec![self.lower_expression_as_statement(body_expr)?]
        } else {
            Vec::new()
        };

        // Process modifiers - skip for now

        self.context.pop_type_parameters();
        self.context.exit_scope();

        let typed_function = TypedFunction {
            symbol_id: function_symbol,
            name: function_name,
            parameters,
            return_type,
            body,
            visibility: Visibility::Public,
            effects: crate::tast::node::FunctionEffects::default(),
            type_parameters: type_params,
            is_static: false, // Top-level functions are not static
            source_location: self.context.create_location_from_span(function_decl.span),
            metadata: FunctionMetadata::default(),
        };

        Ok(TypedDeclaration::Function(typed_function))
    }

    /// Lower a field
    pub(crate) fn lower_field(&mut self, field: &ClassField) -> LoweringResult<TypedField> {
        self.lower_field_with_symbol(field, None)
    }

    /// Lower a field while optionally reusing a symbol created by a declaration
    /// pre-pass. Enum-abstract constants need stable SymbolIds: a method above
    /// the abstract resolves the pre-registered symbol, and the initializer
    /// lowered later must publish its value under that same symbol.
    pub(crate) fn lower_field_with_symbol(
        &mut self,
        field: &ClassField,
        pre_registered_symbol: Option<SymbolId>,
    ) -> LoweringResult<TypedField> {
        let (field_name, field_type, initializer, mutability, is_static, property_access) =
            match &field.kind {
                ClassFieldKind::Var {
                    name,
                    type_hint,
                    expr,
                } => {
                    // Lower initializer first so we can infer type from it
                    // A field's declared type seeds a bare `new Map()` initializer's
                    // type args, as a Var annotation does.
                    let hint = match type_hint {
                        Some(th) => Some(self.lower_type(th)?),
                        None => None,
                    };
                    let initializer = if let Some(expr) = expr {
                        let prev_hint = self.context.expected_new_type_hint;
                        self.context.expected_new_type_hint = hint;
                        let empty_map = self.empty_map_literal(expr, hint);
                        let recovered = self.module_recoveries.len();
                        let lowered = self.lower_expression(empty_map.as_ref().unwrap_or(expr));
                        self.context.expected_new_type_hint = prev_hint;
                        let lowered = lowered?;
                        // The field's type comes from the initializer.
                        if hint.is_none()
                            && let Some(error) = self.recovery_since(recovered)
                        {
                            return Err(error);
                        }
                        Some(lowered)
                    } else {
                        None
                    };

                    let field_type = if let Some(type_hint) = type_hint {
                        self.lower_type(type_hint)?
                    } else if let Some(ref init_expr) = initializer {
                        // Infer type from initializer expression
                        init_expr.expr_type
                    } else {
                        self.context.type_table.borrow().dynamic_type()
                    };

                    let is_static = field
                        .modifiers
                        .iter()
                        .any(|m| matches!(m, parser::Modifier::Static));

                    (
                        name.clone(),
                        field_type,
                        initializer,
                        crate::tast::Mutability::Mutable,
                        is_static,
                        None, // No property access for regular var fields
                    )
                }
                ClassFieldKind::Final {
                    name,
                    type_hint,
                    expr,
                } => {
                    // Lower initializer first so we can infer type from it
                    // A field's declared type seeds a bare `new Map()` initializer's
                    // type args, as a Var annotation does.
                    let hint = match type_hint {
                        Some(th) => Some(self.lower_type(th)?),
                        None => None,
                    };
                    let initializer = if let Some(expr) = expr {
                        let prev_hint = self.context.expected_new_type_hint;
                        self.context.expected_new_type_hint = hint;
                        let empty_map = self.empty_map_literal(expr, hint);
                        let recovered = self.module_recoveries.len();
                        let lowered = self.lower_expression(empty_map.as_ref().unwrap_or(expr));
                        self.context.expected_new_type_hint = prev_hint;
                        let lowered = lowered?;
                        // The field's type comes from the initializer.
                        if hint.is_none()
                            && let Some(error) = self.recovery_since(recovered)
                        {
                            return Err(error);
                        }
                        Some(lowered)
                    } else {
                        None
                    };

                    let field_type = if let Some(type_hint) = type_hint {
                        self.lower_type(type_hint)?
                    } else if let Some(ref init_expr) = initializer {
                        // Infer type from initializer expression
                        init_expr.expr_type
                    } else {
                        self.context.type_table.borrow().dynamic_type()
                    };

                    let is_static = field
                        .modifiers
                        .iter()
                        .any(|m| matches!(m, parser::Modifier::Static));

                    (
                        name.clone(),
                        field_type,
                        initializer,
                        crate::tast::Mutability::Immutable,
                        is_static,
                        None, // No property access for final fields
                    )
                }
                ClassFieldKind::Property {
                    name,
                    type_hint,
                    getter,
                    setter,
                    expr,
                } => {
                    let hint = type_hint
                        .as_ref()
                        .map(|ty| self.lower_type(ty))
                        .transpose()?;
                    let previous_hint = self.context.expected_new_type_hint;
                    self.context.expected_new_type_hint = hint;
                    let recovered = self.module_recoveries.len();
                    let initializer = expr
                        .as_ref()
                        .map(|expr| {
                            let empty_map = self.empty_map_literal(expr, hint);
                            self.lower_expression(empty_map.as_ref().unwrap_or(expr))
                        })
                        .transpose();
                    self.context.expected_new_type_hint = previous_hint;
                    let initializer = initializer?;
                    // The property's type comes from the initializer.
                    if hint.is_none()
                        && initializer.is_some()
                        && let Some(error) = self.recovery_since(recovered)
                    {
                        return Err(error);
                    }
                    let field_type = hint
                        .or_else(|| initializer.as_ref().map(|expr| expr.expr_type))
                        .unwrap_or_else(|| self.context.type_table.borrow().dynamic_type());
                    let is_static = field
                        .modifiers
                        .iter()
                        .any(|m| matches!(m, parser::Modifier::Static));

                    // Properties are generally mutable unless they only have getters
                    let mutability = match (getter, setter) {
                        (_, parser::PropertyAccess::Never) => crate::tast::Mutability::Immutable,
                        (_, parser::PropertyAccess::Null) => crate::tast::Mutability::Immutable,
                        _ => crate::tast::Mutability::Mutable,
                    };

                    // Convert parser PropertyAccess to TAST PropertyAccessor
                    // TODO: Resolve method names to SymbolIds in a second pass after all methods are lowered
                    let getter_accessor = self.convert_property_accessor(getter, name, true);
                    let setter_accessor = self.convert_property_accessor(setter, name, false);

                    // `@:isVar` marks the property physical, so the class
                    // layout reserves a slot its accessors work over.
                    let is_var = field
                        .meta
                        .iter()
                        .any(|m| m.name.strip_prefix(':').unwrap_or(&m.name) == "isVar");

                    let property_info = Some(crate::tast::PropertyAccessInfo {
                        getter: getter_accessor,
                        setter: setter_accessor,
                        is_var,
                    });

                    (
                        name.clone(),
                        field_type,
                        initializer,
                        mutability,
                        is_static,
                        property_info,
                    )
                }
                ClassFieldKind::Function(func) => {
                    // Functions should be handled separately as methods, not fields
                    // Return placeholder for now
                    let field_type = self.context.type_table.borrow().dynamic_type();
                    let is_static = field
                        .modifiers
                        .iter()
                        .any(|m| matches!(m, parser::Modifier::Static));

                    (
                        func.name.clone(),
                        field_type,
                        None,
                        crate::tast::Mutability::Immutable,
                        is_static,
                        None, // No property access for function fields
                    )
                }
            };
        // An initializer takes the declared type as a `var` does: an Int
        // initializing a Float field is that Float.
        let initializer = initializer.map(|init| {
            let init = self.coerce_arg_via_abstract_from(init, Some(field_type));
            self.retype_literal_to(init, field_type)
        });

        let interned_field_name = self.context.intern_string(&field_name);
        // A field pre-registered for forward references keeps its symbol: a
        // method lowered before this field (or on an earlier pass over the
        // file) already resolved that symbol, and a second one would leave it
        // typed Dynamic with no qualified name.
        let pre_registered_symbol = pre_registered_symbol.or_else(|| {
            let class_symbol = self.context.class_context_stack.last()?;
            let (_, symbol, _) = self
                .class_fields
                .get(class_symbol)?
                .iter()
                .find(|(name, _, _)| *name == interned_field_name)?;
            let symbol = *symbol;
            let sym = self.context.symbol_table.get_symbol_mut(symbol)?;
            // `Variable`: an earlier, failed attempt at this file lowered it.
            let reusable = sym.kind == crate::tast::SymbolKind::Field
                || (self.retrying_failed_attempt && sym.kind == crate::tast::SymbolKind::Variable);
            if !reusable {
                return None;
            }
            sym.kind = crate::tast::SymbolKind::Variable;
            Some(symbol)
        });
        let field_symbol = pre_registered_symbol.unwrap_or_else(|| {
            self.context
                .symbol_table
                .create_variable(interned_field_name)
        });

        // Update the field symbol with its type
        self.context
            .symbol_table
            .update_symbol_type(field_symbol, field_type);
        if let Some(symbol) = self.context.symbol_table.get_symbol_mut(field_symbol) {
            symbol.scope_id = self.context.current_scope;
        }
        let access = match &field.kind {
            ClassFieldKind::Final { .. } => parser::AnonFieldAccess {
                is_final: true,
                ..Default::default()
            },
            ClassFieldKind::Property { getter, setter, .. } => parser::AnonFieldAccess {
                is_final: false,
                getter: getter.clone(),
                setter: setter.clone(),
                is_method: false,
            },
            _ => parser::AnonFieldAccess::default(),
        };
        self.context
            .type_table
            .borrow_mut()
            .set_field_access(field_symbol, access);

        let mut field_flags = self.extract_metadata_flags(&field.meta, field_symbol);
        for modifier in &field.modifiers {
            use crate::tast::symbols::SymbolFlags;
            field_flags = field_flags.union(match modifier {
                parser::haxe_ast::Modifier::Static => SymbolFlags::STATIC,
                parser::haxe_ast::Modifier::Inline => SymbolFlags::INLINE,
                parser::haxe_ast::Modifier::Macro => SymbolFlags::MACRO,
                parser::haxe_ast::Modifier::Dynamic => SymbolFlags::DYNAMIC,
                parser::haxe_ast::Modifier::Override => SymbolFlags::OVERRIDE,
                parser::haxe_ast::Modifier::Final => SymbolFlags::FINAL,
                parser::haxe_ast::Modifier::Extern => SymbolFlags::EXTERN,
                parser::haxe_ast::Modifier::Overload => SymbolFlags::NONE,
            });
        }
        if !field_flags.is_empty() {
            self.context
                .symbol_table
                .add_symbol_flags(field_symbol, field_flags);
        }

        // Add field symbol to current class scope for resolution
        if let Some(scope) = self
            .context
            .scope_tree
            .get_scope_mut(self.context.current_scope)
        {
            scope.add_symbol(field_symbol, interned_field_name);
        }

        // Track field in the current class for implicit this resolution
        if let Some(class_symbol) = self.context.class_context_stack.last() {
            if let Some(field_list) = self.class_fields.get_mut(class_symbol) {
                if let Some(entry) = field_list
                    .iter_mut()
                    .find(|(_, symbol, _)| *symbol == field_symbol)
                {
                    *entry = (interned_field_name, field_symbol, is_static);
                } else {
                    field_list.push((interned_field_name, field_symbol, is_static));
                }
            }
        }

        // Process modifiers and access separately
        let modifier_info = self.lower_modifiers(&field.modifiers)?;
        let visibility = self.lower_access(&field.access);

        // QUALIFY STATIC FIELD SYMBOLS. A static's symbol carried
        // `qualified_name = None`, so every cross-module lookup downstream had
        // nothing to match on. Use `Class.field`, matching exactly how the
        // global is named where it is created in hir_to_mir.
        if modifier_info.is_static {
            if let Some(&class_symbol) = self.context.class_context_stack.last() {
                let class_name = self
                    .context
                    .symbol_table
                    .get_symbol(class_symbol)
                    .and_then(|c| self.context.string_interner.get(c.name))
                    .map(|s| s.to_string());
                let field_name_str = self
                    .context
                    .string_interner
                    .get(interned_field_name)
                    .map(|s| s.to_string());
                if let (Some(cn), Some(fname)) = (class_name, field_name_str) {
                    let qn = format!("{}.{}", cn, fname);
                    let qn_interned = self.context.string_interner.intern(&qn);
                    if let Some(sym) = self.context.symbol_table.get_symbol_mut(field_symbol) {
                        if sym.qualified_name.is_none() {
                            sym.qualified_name = Some(qn_interned);
                        }
                    }
                }
            }
        }

        // Extract @:default(value) metadata for @:derive(Default)
        let metadata_default = field
            .meta
            .iter()
            .find(|m| m.name == "default")
            .and_then(|m| m.params.first())
            .and_then(|expr| self.lower_expression(expr).ok());

        Ok(TypedField {
            symbol_id: field_symbol,
            name: interned_field_name,
            field_type,
            initializer,
            mutability,
            visibility, // Use visibility from access keyword (public/private), not from modifiers
            is_static: modifier_info.is_static,
            property_access,
            metadata_default,
            source_location: self.context.create_location_from_span(field.span),
        })
    }

    /// Lower a function object
    pub(crate) fn lower_function_object(
        &mut self,
        func: &Function,
        meta: &[parser::Metadata],
        modifiers: &[parser::Modifier],
    ) -> LoweringResult<TypedFunction> {
        let function_name = self.context.intern_string(&func.name);
        // A module-level function belongs to the module's scope, the way a class
        // declared in the same file does, so the types in that file can call it by
        // its bare name. Creating the symbol unscoped leaves it findable only by a
        // whole-table scan, which no call site performs.
        let function_symbol = self
            .context
            .symbol_table
            .create_function_in_scope(function_name, self.context.current_scope);
        let mut symbol_flags = self.extract_metadata_flags(meta, function_symbol);
        for modifier in modifiers {
            use crate::tast::symbols::SymbolFlags;
            symbol_flags = symbol_flags.union(match modifier {
                parser::haxe_ast::Modifier::Static => SymbolFlags::STATIC,
                parser::haxe_ast::Modifier::Inline => SymbolFlags::INLINE,
                parser::haxe_ast::Modifier::Macro => SymbolFlags::MACRO,
                parser::haxe_ast::Modifier::Dynamic => SymbolFlags::DYNAMIC,
                parser::haxe_ast::Modifier::Override => SymbolFlags::OVERRIDE,
                parser::haxe_ast::Modifier::Final => SymbolFlags::FINAL,
                parser::haxe_ast::Modifier::Extern => SymbolFlags::EXTERN,
                parser::haxe_ast::Modifier::Overload => SymbolFlags::NONE,
            });
        }
        if !symbol_flags.is_empty() {
            self.context
                .symbol_table
                .add_symbol_flags(function_symbol, symbol_flags);
        }
        let is_static = modifiers
            .iter()
            .any(|m| matches!(m, parser::haxe_ast::Modifier::Static));
        let is_inline = modifiers
            .iter()
            .any(|m| matches!(m, parser::haxe_ast::Modifier::Inline));

        // Enter function scope
        let function_scope = self.context.enter_scope(ScopeKind::Function);

        // Type parameters, so a call binds them from its arguments.
        let type_param_map = self.function_type_parameter_map(&func.type_params)?;
        self.context.push_type_parameters(type_param_map);
        let type_params = self.lower_type_parameters(&func.type_params)?;

        // Process parameters
        let mut parameters = Vec::new();
        for param in &func.params {
            parameters.push(self.lower_parameter(param)?);
        }

        let annotated_return_type = match &func.return_type {
            Some(ret_type) => Some(self.lower_type(ret_type)?),
            None => None,
        };

        let body = if let Some(body_expr) = &func.body {
            vec![self.lower_expression_as_statement(body_expr)?]
        } else {
            Vec::new()
        };

        // Unannotated: inferred from the body, as for a method.
        let return_type = match annotated_return_type {
            Some(ret_type) => ret_type,
            None => match body.first() {
                Some(TypedStatement::Expression {
                    expression:
                        TypedExpression {
                            kind: TypedExpressionKind::Block { statements, .. },
                            ..
                        },
                    ..
                }) => self.infer_return_type_from_body(statements),
                _ => self.infer_return_type_from_body(&body),
            },
        };

        self.context.pop_type_parameters();
        self.context.exit_scope();

        // Call sites type the result of a call from the callee symbol's type. Leaving
        // it invalid types the result as unknown, so a value returned into a Dynamic
        // parameter is passed without being boxed and is read back as a pointer.
        let param_types: Vec<TypeId> = parameters.iter().map(|p| p.param_type).collect();
        let labels = parameters
            .iter()
            .map(|p| crate::tast::core::FunctionArgLabel {
                name: Some(p.name),
                optional: p.is_optional || p.default_value.is_some(),
            })
            .collect();
        let function_type = self
            .context
            .type_table
            .borrow_mut()
            .create_labelled_function_type(param_types, return_type, Default::default(), labels);
        self.context
            .symbol_table
            .update_symbol_type(function_symbol, function_type);

        Ok(TypedFunction {
            symbol_id: function_symbol,
            name: function_name,
            parameters,
            return_type,
            body,
            visibility: Visibility::Public,
            effects: crate::tast::node::FunctionEffects {
                is_inline,
                ..crate::tast::node::FunctionEffects::default()
            },
            type_parameters: type_params,
            is_static,
            source_location: self.context.create_location(),
            metadata: FunctionMetadata::default(),
        })
    }

    pub(crate) fn lower_function_from_field(
        &mut self,
        field: &ClassField,
        func: &Function,
    ) -> LoweringResult<TypedFunction> {
        // A method body is never inside the coroutine body that lowering
        // may have been in when it reached this method.
        let coroutine_scopes = std::mem::take(&mut self.coroutine_scopes);
        let scope = self.context.current_scope;
        let parameters = self.context.type_parameter_stack.len();
        let return_type = self.context.expected_return_type;
        let new_hint = self.context.expected_new_type_hint;
        let switch_type = self.context.switch_discriminant_type;
        let static_method = self.in_static_method;
        let method_name = self.current_method_name;
        let closure_depth = self.closure_depth;
        let lambda_params = self.expected_lambda_params_stack.len();
        let argument_types = self.expected_arg_type_stack.len();
        let cases = self.context.case_type_bindings.clone();
        let callee = self.lowering_callee;
        let initializer = self.var_init_expected;
        let map_scopes = self.map_first_uses.len();
        let result = self.lower_function_from_field_inner(field, func);
        self.context.current_scope = scope;
        self.context.type_parameter_stack.truncate(parameters);
        self.context.expected_return_type = return_type;
        self.context.expected_new_type_hint = new_hint;
        self.context.switch_discriminant_type = switch_type;
        self.in_static_method = static_method;
        self.current_method_name = method_name;
        self.closure_depth = closure_depth;
        self.expected_lambda_params_stack.truncate(lambda_params);
        self.expected_arg_type_stack.truncate(argument_types);
        self.context.case_type_bindings = cases;
        self.lowering_callee = callee;
        self.var_init_expected = initializer;
        self.map_first_uses.truncate(map_scopes);
        self.coroutine_scopes = coroutine_scopes;
        result
    }

    fn lower_function_from_field_inner(
        &mut self,
        field: &ClassField,
        func: &Function,
    ) -> LoweringResult<TypedFunction> {
        let function_name = self.context.intern_string(&func.name);

        // Get function symbol - may have been pre-registered during class declaration
        // This ensures the method is associated with its class
        let current_class = self.context.class_context_stack.last().copied();

        // Use the current scope as the class scope since we're inside the class
        // The class symbol itself is in the parent scope, but methods are in the class scope
        let class_scope = if current_class.is_some() {
            self.context.current_scope
        } else {
            ScopeId::first() // Fallback to root scope
        };

        // Look up the pre-registered function symbol, or create a new one if not found
        // (constructors named "new" are not pre-registered since they're handled specially)
        let function_symbol = if let Some(existing) = self
            .context
            .symbol_table
            .lookup_symbol(class_scope, function_name)
        {
            existing.id
        } else {
            // Create the function symbol in the class scope (e.g., for constructors)
            self.context
                .symbol_table
                .create_function_in_scope(function_name, class_scope)
        };

        let mut function_flags = self.extract_metadata_flags(&field.meta, function_symbol);
        for modifier in &field.modifiers {
            use crate::tast::symbols::SymbolFlags;
            function_flags = function_flags.union(match modifier {
                parser::haxe_ast::Modifier::Static => SymbolFlags::STATIC,
                parser::haxe_ast::Modifier::Inline => SymbolFlags::INLINE,
                parser::haxe_ast::Modifier::Macro => SymbolFlags::MACRO,
                parser::haxe_ast::Modifier::Dynamic => SymbolFlags::DYNAMIC,
                parser::haxe_ast::Modifier::Override => SymbolFlags::OVERRIDE,
                parser::haxe_ast::Modifier::Final => SymbolFlags::FINAL,
                parser::haxe_ast::Modifier::Extern => SymbolFlags::EXTERN,
                parser::haxe_ast::Modifier::Overload => SymbolFlags::NONE,
            });
        }
        if !function_flags.is_empty() {
            self.context
                .symbol_table
                .add_symbol_flags(function_symbol, function_flags);
        }

        // Update qualified name (full path including class hierarchy)
        self.context.update_symbol_qualified_name(function_symbol);

        // DEBUG: Check if qualified name was set correctly
        if let Some(sym) = self.context.symbol_table.get_symbol(function_symbol) {
            let qname = sym
                .qualified_name
                .and_then(|qn| self.context.string_interner.get(qn))
                .unwrap_or("<none>");
        }

        let overloads: Vec<Function> = field
            .meta
            .iter()
            .filter(|m| m.name == "overload")
            .filter_map(|m| match &m.params.first()?.kind {
                ExprKind::Function(f) => Some(f.clone()),
                _ => None,
            })
            .collect();
        if !overloads.is_empty() {
            self.method_overloads.insert(function_symbol, overloads);
        }

        // Also track this method in our class_fields for field resolution
        if let Some(class_symbol) = current_class {
            if let Some(fields_list) = self.class_fields.get_mut(&class_symbol) {
                // Check if field has static modifier
                let is_static = field
                    .modifiers
                    .iter()
                    .any(|m| matches!(m, Modifier::Static));
                fields_list.push((function_name, function_symbol, is_static));
            }
        }

        // Enter function scope
        let function_scope = self.context.enter_scope(ScopeKind::Function);

        // Process type parameters
        let type_param_map = self.function_type_parameter_map(&func.type_params)?;
        self.context.push_type_parameters(type_param_map);
        let type_params = self.lower_type_parameters(&func.type_params)?;

        // Process parameters. An unannotated one takes the type recovered
        // when the class's signatures were registered, the way Haxe's own
        // unification would; a function registered elsewhere reads its
        // field stores here.
        let inferred = match self.inferred_param_types.get(&function_symbol) {
            Some(types) => types.clone(),
            None => self.param_types_from_field_stores(func),
        };
        let mut parameters = Vec::new();
        for param in &func.params {
            let hint = if param.type_hint.is_none() {
                let key = self.context.intern_string(&param.name);
                inferred.get(&key).copied()
            } else {
                None
            };
            parameters.push(self.lower_parameter_with_hint(param, hint)?);
        }

        // Check if this is a static method BEFORE lowering the body, so that
        // the implicit `this` logic in identifier resolution knows whether
        // `this` is available.
        let is_static_method = field
            .modifiers
            .iter()
            .any(|m| matches!(m, parser::Modifier::Static));
        let prev_static = self.in_static_method;
        self.in_static_method = is_static_method;
        let prev_method_name = self.current_method_name.replace(function_name);

        // Pre-lower an explicit return-type annotation (cheap — `lower_type`
        // just resolves a type reference) so bare enum-variant identifiers
        // in `return` statements can disambiguate against it (see
        // `expected_return_type` doc comment). Reused below as the final
        // `return_type` when present, so this isn't wasted work.
        let prev_expected_return = self.context.expected_return_type;
        let annotated_return_type = match &func.return_type {
            Some(ret_type) => Some(self.lower_type(ret_type)?),
            None => None,
        };
        self.context.expected_return_type = annotated_return_type;

        // Process body first (we need it to infer return type if not specified)
        let recovered = self.module_recoveries.len();
        let (body, body_statements_for_inference) = if let Some(body_expr) = &func.body {
            let typed_expr = self.lower_expression(body_expr)?;
            // Extract statements for return type inference
            let stmts_for_inference = match &typed_expr.kind {
                TypedExpressionKind::Block { statements, .. } => statements.clone(),
                _ => vec![],
            };
            let body = vec![TypedStatement::Expression {
                expression: typed_expr,
                source_location: self.context.span_to_location(&body_expr.span),
            }];
            (body, stmts_for_inference)
        } else {
            (Vec::new(), Vec::new())
        };
        self.context.expected_return_type = prev_expected_return;

        // Restore static method flag
        self.in_static_method = prev_static;
        self.current_method_name = prev_method_name;

        // An inferred return type comes from the body.
        if annotated_return_type.is_none()
            && let Some(error) = self.recovery_since(recovered)
        {
            return Err(error);
        }

        // Process return type - if not specified, infer from body.
        // Reuse the pre-lowered annotation from above instead of calling
        // `lower_type` again (avoids doing the resolution twice).
        let return_type = if let Some(ret_type) = annotated_return_type {
            ret_type
        } else {
            // Try to infer return type from return statements in the body.
            // Use the unwrapped block statements for inference since the body
            // is now wrapped in an Expression(Block(...)) for consistency.
            if body_statements_for_inference.is_empty() {
                self.infer_return_type_from_body(&body)
            } else {
                self.infer_return_type_from_body(&body_statements_for_inference)
            }
        };

        // Create function type and update symbol
        let param_types: Vec<TypeId> = parameters.iter().map(|p| p.param_type).collect();
        let function_type = self.declaration_function_type(&func.params, param_types, return_type);

        // Update the symbol with its type
        self.context
            .symbol_table
            .update_symbol_type(function_symbol, function_type);

        // Process field modifiers and access
        let modifier_info = self.lower_modifiers(&field.modifiers)?;
        let visibility = self.lower_access(&field.access);

        // Process @:overload metadata
        let overload_signatures = self.process_overload_metadata(&field.meta)?;

        // Process @:op metadata for operator overloading
        let operator_metadata = self.process_operator_metadata(&field.meta)?;

        // Check for @:arrayAccess metadata
        let is_array_access = self.has_array_access_metadata(&field.meta);
        if is_array_access {
            self.context.symbol_table.add_symbol_flags(
                function_symbol,
                crate::tast::symbols::SymbolFlags::ARRAY_ACCESS,
            );
        }

        // Check for @:from / @:to metadata (abstract implicit conversions)
        let is_from_conversion = field.meta.iter().any(|m| m.name == "from");
        let is_to_conversion = field.meta.iter().any(|m| m.name == "to");

        self.context.pop_type_parameters();
        self.context.exit_scope();

        let body_len = body.len();

        Ok(TypedFunction {
            symbol_id: function_symbol,
            name: function_name,
            parameters,
            return_type,
            body,
            visibility,
            effects: crate::tast::node::FunctionEffects {
                can_throw: self.analyze_can_throw(&func.body),
                async_kind: self.detect_async_kind(&field.meta),
                is_pure: self.analyze_is_pure(&func.body),
                is_inline: modifier_info.is_inline,
                exception_types: vec![],
                memory_effects: MemoryEffects::default(),
                resource_effects: ResourceEffects::default(),
            },
            type_parameters: type_params,
            is_static: modifier_info.is_static,
            source_location: self.context.create_location_from_span(field.span),
            metadata: FunctionMetadata {
                complexity_score: self.calculate_complexity(&func.body),
                statement_count: body_len,
                is_recursive: false, // Recursion detection requires call graph analysis
                call_count: 0,
                is_override: modifier_info.is_override,
                overload_signatures,
                operator_metadata,
                is_commutative: field.meta.iter().any(|m| m.name == "commutative"),
                is_array_access,
                is_from_conversion,
                is_to_conversion,
                memory_annotations: self.extract_memory_annotations(&field.meta),
            },
        })
    }

    /// Lower a function signature for interfaces (no body, just signature)
    pub(crate) fn lower_function_signature(
        &mut self,
        field: &ClassField,
        func: &Function,
    ) -> LoweringResult<TypedMethodSignature> {
        let function_name = self.context.intern_string(&func.name);
        let function_symbol = self.context.symbol_table.create_function(function_name);
        // An interface's methods are found across files by qualified name, the
        // way class methods are, so they take the interface scope as their own.
        let in_interface = self
            .context
            .scope_tree
            .get_scope(self.context.current_scope)
            .map(|s| matches!(s.kind, crate::tast::scopes::ScopeKind::Interface))
            .unwrap_or(false);
        if in_interface {
            let scope_id = self.context.current_scope;
            if let Some(sym) = self.context.symbol_table.get_symbol_mut(function_symbol) {
                sym.scope_id = scope_id;
            }
            if let Some(scope) = self.context.scope_tree.get_scope_mut(scope_id) {
                scope.add_symbol(function_symbol, function_name);
            }
            self.context.update_symbol_qualified_name(function_symbol);
        }

        // Enter function scope
        let function_scope = self.context.enter_scope(ScopeKind::Function);

        // Process type parameters
        let type_param_map = self.function_type_parameter_map(&func.type_params)?;
        self.context.push_type_parameters(type_param_map);
        let type_params = self.lower_type_parameters(&func.type_params)?;

        // Process parameters
        let mut parameters = Vec::new();
        for param in &func.params {
            parameters.push(self.lower_parameter(param)?);
        }

        // Process return type
        let return_type = if let Some(ret_type) = &func.return_type {
            self.lower_type(ret_type)?
        } else {
            self.context.type_table.borrow().void_type()
        };

        // Create function type and update symbol
        let param_types: Vec<TypeId> = parameters.iter().map(|p| p.param_type).collect();
        let function_type = self.declaration_function_type(&func.params, param_types, return_type);

        // Update the symbol with its type
        self.context
            .symbol_table
            .update_symbol_type(function_symbol, function_type);

        // Interface methods have no body
        let body: Vec<TypedStatement> = Vec::new();

        // Process field modifiers and access
        let modifier_info = self.lower_modifiers(&field.modifiers)?;
        let visibility = self.lower_access(&field.access);

        self.context.pop_type_parameters();
        self.context.exit_scope();

        Ok(TypedMethodSignature {
            name: function_name,
            parameters,
            return_type,
            effects: crate::tast::node::FunctionEffects {
                can_throw: false,            // Interface methods are pure signatures
                async_kind: AsyncKind::Sync, // Async detection not needed for now
                is_pure: true,               // Interface methods are pure signatures
                is_inline: modifier_info.is_inline,
                exception_types: vec![],
                memory_effects: MemoryEffects::default(),
                resource_effects: ResourceEffects::default(),
            },
            source_location: self.context.create_location_from_span(field.span),
        })
    }

    /// Haxe types an optional parameter (`?x:Int`, `?x:Int = 1`) or one
    /// defaulting to `null` (`x:Int = null`) as `Null<Int>`, and so an
    /// abstract over a basic type (`?f:EnumFlags<E>`); a reference keeps its type.
    pub(crate) fn optional_param_type(&self, param: &FunctionParam, ty: TypeId) -> TypeId {
        let null_default = matches!(
            param.default_value.as_deref().map(|d| &d.kind),
            Some(ExprKind::Null)
        );
        if !param.optional && !null_default {
            return ty;
        }
        let mut tt = self.context.type_table.borrow_mut();
        let mut cur = ty;
        // Bounded: abstracts and aliases can chain.
        for _ in 0..8 {
            match tt.get(cur).map(|t| t.kind.clone()) {
                Some(TypeKind::Int | TypeKind::Float | TypeKind::Bool) => {
                    return tt.create_optional_type(ty);
                }
                Some(TypeKind::Abstract {
                    underlying,
                    symbol_id,
                    ..
                }) => {
                    let handle = self
                        .context
                        .symbol_table
                        .get_symbol(symbol_id)
                        .is_some_and(|s| is_handle_abstract(s, self.context.string_interner));
                    if handle {
                        return ty;
                    }
                    // An instantiation (`EnumFlags<E>`) carries no underlying.
                    match underlying.or_else(|| tt.resolve_abstract_underlying(symbol_id)) {
                        Some(u) => cur = u,
                        None => return ty,
                    }
                }
                Some(TypeKind::TypeAlias { target_type, .. }) => cur = target_type,
                _ => return ty,
            }
        }
        ty
    }

    /// An `@:optional` var of a `@:structInit` class holding a basic type is
    /// `Null<T>`: an omitted field reads null, as on Haxe's dynamic targets.
    pub(crate) fn struct_init_optional_field_type(
        &self,
        class_meta: &[Metadata],
        field: &ClassField,
        ty: TypeId,
    ) -> TypeId {
        let has = |meta: &[Metadata], name: &str| {
            meta.iter()
                .any(|m| m.name.strip_prefix(':').unwrap_or(&m.name) == name)
        };
        let is_var = matches!(
            field.kind,
            ClassFieldKind::Var { .. } | ClassFieldKind::Final { .. }
        );
        if !is_var
            || field.modifiers.contains(&Modifier::Static)
            || !has(&field.meta, "optional")
            || !has(class_meta, "structInit")
        {
            return ty;
        }
        let mut tt = self.context.type_table.borrow_mut();
        let mut cur = ty;
        for _ in 0..8 {
            match tt.get(cur).map(|t| t.kind.clone()) {
                Some(TypeKind::Int | TypeKind::Float | TypeKind::Bool) => {
                    return tt.create_optional_type(ty);
                }
                Some(TypeKind::TypeAlias { target_type, .. }) => cur = target_type,
                _ => return ty,
            }
        }
        ty
    }

    pub(crate) fn lower_parameter(
        &mut self,
        parameter: &FunctionParam,
    ) -> LoweringResult<TypedParameter> {
        self.lower_parameter_with_hint(parameter, None)
    }

    pub(crate) fn declaration_function_type(
        &mut self,
        parameters: &[FunctionParam],
        types: Vec<TypeId>,
        result: TypeId,
    ) -> TypeId {
        let labels = parameters
            .iter()
            .map(|parameter| crate::tast::core::FunctionArgLabel {
                name: Some(self.context.intern_string(&parameter.name)),
                optional: parameter.optional || parameter.default_value.is_some(),
            })
            .collect();
        self.context
            .type_table
            .borrow_mut()
            .create_labelled_function_type(types, result, Default::default(), labels)
    }

    /// As `lower_parameter`, with a type recovered from the body for a
    /// parameter the source did not annotate.
    fn lower_parameter_with_hint(
        &mut self,
        parameter: &FunctionParam,
        inferred: Option<TypeId>,
    ) -> LoweringResult<TypedParameter> {
        let param_name = self.context.intern_string(&parameter.name);
        // Create the parameter symbol with the current scope
        let param_symbol = self
            .context
            .symbol_table
            .create_variable_in_scope(param_name, self.context.current_scope);

        // Add parameter to the current (function) scope so it can be resolved
        if let Some(scope) = self
            .context
            .scope_tree
            .get_scope_mut(self.context.current_scope)
        {
            scope.add_symbol(param_symbol, param_name);
        }

        let default_value = if let Some(default) = &parameter.default_value {
            Some(self.lower_expression(default)?)
        } else {
            None
        };

        // Scalar and enum defaults keep their value type in the parameter signature.
        let default_type = default_value.as_ref().map(|d| d.expr_type).filter(|t| {
            matches!(
                self.context.type_table.borrow().get(*t).map(|ti| &ti.kind),
                Some(
                    TypeKind::Int
                        | TypeKind::Float
                        | TypeKind::Bool
                        | TypeKind::String
                        | TypeKind::Enum { .. }
                )
            )
        });
        let param_type = if let Some(type_annotation) = &parameter.type_hint {
            let ty = self.lower_type(type_annotation)?;
            self.optional_param_type(parameter, ty)
        } else if let Some(ty) = inferred {
            self.optional_param_type(parameter, ty)
        } else if let Some(ty) = parameter
            .default_value
            .as_deref()
            .and_then(|d| self.literal_type(d))
            .or(default_type)
        {
            self.optional_param_type(parameter, ty)
        } else {
            self.context.type_table.borrow().dynamic_type()
        };
        if parameter.type_hint.is_some()
            && matches!(
                self.context
                    .type_table
                    .borrow()
                    .get(param_type)
                    .map(|t| &t.kind),
                Some(TypeKind::Dynamic)
            )
        {
            self.annotated_dynamic_params.insert(param_symbol);
        }

        // Update the parameter symbol with its type
        self.context
            .symbol_table
            .update_symbol_type(param_symbol, param_type);

        let location = self.context.create_location_from_span(parameter.span);
        if let Some(symbol) = self.context.symbol_table.get_symbol_mut(param_symbol) {
            symbol.definition_location = location;
        }

        Ok(TypedParameter {
            symbol_id: param_symbol,
            name: param_name,
            param_type: param_type,
            is_optional: parameter.optional,
            default_value,
            mutability: crate::tast::Mutability::Immutable,
            ownership: crate::tast::ParamOwnership::from_metadata(&parameter.meta),
            source_location: self.context.create_location_from_span(parameter.span),
        })
    }

    /// The type of a scalar literal or a resolved enum constant default.
    pub(crate) fn literal_type(&self, expr: &Expr) -> Option<TypeId> {
        let tt = self.context.type_table.borrow();
        match &expr.kind {
            ExprKind::Int(_) => Some(tt.int_type()),
            ExprKind::Float(_) => Some(tt.float_type()),
            ExprKind::Bool(_) => Some(tt.bool_type()),
            ExprKind::String(_) => Some(tt.string_type()),
            ExprKind::Ident(name) => {
                let name = self.context.string_interner.get_id(name)?;
                let symbol = self.resolve_symbol_in_scope_hierarchy(name)?;
                let symbol = self.visible_enum_variant(symbol).unwrap_or(symbol);
                let symbol = self.context.symbol_table.get_symbol(symbol)?;
                matches!(
                    tt.get(symbol.type_id).map(|ty| &ty.kind),
                    Some(TypeKind::Enum { .. })
                )
                .then_some(symbol.type_id)
            }
            ExprKind::Unary {
                op: UnaryOp::Neg,
                expr: inner,
            } => match &inner.kind {
                ExprKind::Int(_) => Some(tt.int_type()),
                ExprKind::Float(_) => Some(tt.float_type()),
                _ => None,
            },
            _ => None,
        }
    }

    /// Lower a function parameter, forcing its type to `param_type` (used
    /// when the surrounding call supplies an expected lambda signature
    /// and the parameter itself has no `type_hint`). Other than the type
    /// substitution this mirrors `lower_function_param` exactly.
    pub(crate) fn lower_function_param_with_type(
        &mut self,
        param: &parser::FunctionParam,
        param_type: TypeId,
    ) -> Result<TypedParameter, LoweringError> {
        let param_name = self.context.string_interner.intern(&param.name);
        let param_symbol = self
            .context
            .symbol_table
            .create_variable_in_scope(param_name, self.context.current_scope);

        self.context
            .symbol_table
            .update_symbol_type(param_symbol, param_type);
        let location = self.context.span_to_location(&param.span);
        if let Some(symbol) = self.context.symbol_table.get_symbol_mut(param_symbol) {
            symbol.definition_location = location;
        }

        let default_value = if let Some(default_expr) = &param.default_value {
            Some(self.lower_expression(default_expr)?)
        } else {
            None
        };

        Ok(TypedParameter {
            symbol_id: param_symbol,
            name: param_name,
            param_type,
            is_optional: param.optional,
            default_value,
            mutability: crate::tast::symbols::Mutability::Immutable,
            ownership: crate::tast::ParamOwnership::from_metadata(&param.meta),
            source_location: self.context.span_to_location(&param.span),
        })
    }

    pub(crate) fn lower_function_param(
        &mut self,
        param: &parser::FunctionParam,
    ) -> Result<TypedParameter, LoweringError> {
        self.lower_parameter_with_hint(param, None)
    }

    /// Lower a function body
    pub(crate) fn lower_function_body(
        &mut self,
        body: &parser::Expr,
    ) -> Result<Vec<TypedStatement>, LoweringError> {
        match &body.kind {
            parser::ExprKind::Block(elements) => {
                // Function body is a block - lower all elements with error recovery
                let mut statements = Vec::new();
                for element in elements {
                    match element {
                        parser::BlockElement::Expr(expr) => {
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
                                parser::ExprKind::Function(func) if !func.name.is_empty() => {
                                    match self.lower_named_local_function(expr, func) {
                                        Ok(declared) => statements.extend(declared),
                                        Err(e) => self.collected_errors.push(e),
                                    }
                                }
                                parser::ExprKind::Return(_) => {
                                    // Return expression - convert to TypedStatement::Return
                                    // so infer_return_type_from_body can extract the return type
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
                                                statements.push(TypedStatement::Expression {
                                                    expression: typed_expr,
                                                    source_location: self
                                                        .context
                                                        .span_to_location(&expr.span),
                                                });
                                            }
                                        }
                                        Err(e) => {
                                            self.collected_errors.push(e);
                                        }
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
                Ok(statements)
            }
            _ => {
                // Single expression body - wrap in expression statement
                match self.lower_expression(body) {
                    Ok(typed_expr) => Ok(vec![TypedStatement::Expression {
                        expression: typed_expr,
                        source_location: self.context.span_to_location(&body.span),
                    }]),
                    Err(e) => {
                        // Collect error and return empty statement list
                        self.collected_errors.push(e);
                        Ok(vec![])
                    }
                }
            }
        }
    }
}
