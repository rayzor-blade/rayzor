//! Type inference for expressions and calls.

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
    /// Recover an operator's declared result before callers infer generic bindings.
    fn infer_declared_operator_return(
        &mut self,
        left: TypeId,
        right: TypeId,
        operator: BinaryOperator,
    ) -> Option<TypeId> {
        let index = self.static_sig_index.as_ref()?.clone();
        for (operand, other, swapped) in [(left, right, false), (right, left, true)] {
            let owner = {
                let table = self.context.type_table.borrow();
                let mut ty = operand;
                for _ in 0..16 {
                    match table.get(ty).map(|t| &t.kind) {
                        Some(TypeKind::TypeAlias { target_type, .. }) => ty = *target_type,
                        _ => break,
                    }
                }
                match table.get(ty).map(|t| &t.kind) {
                    Some(
                        TypeKind::Abstract { symbol_id, .. } | TypeKind::Class { symbol_id, .. },
                    ) => *symbol_id,
                    _ => continue,
                }
            };
            let symbol = self.context.symbol_table.get_symbol(owner)?;
            let name = self
                .context
                .string_interner
                .get(symbol.qualified_name.unwrap_or(symbol.name))?
                .to_string();
            let methods = index.borrow_mut().binary_operator_methods(&name, operator);
            let mut best = None;
            for (name, is_static, commutative) in methods {
                if swapped && !commutative {
                    continue;
                }
                let name = self.context.intern_string(&name);
                let Some(method) = self.resolve_class_method_symbol(owner, name) else {
                    continue;
                };
                let mut method_type = self.context.symbol_table.get_symbol(method)?.type_id;
                if !matches!(
                    self.context
                        .type_table
                        .borrow()
                        .get(method_type)
                        .map(|t| &t.kind),
                    Some(TypeKind::Function { .. })
                ) {
                    let Some(sig) = self.resolve_declared_method_sig(owner, name, is_static) else {
                        continue;
                    };
                    method_type = self.apply_declared_sig(method, &sig);
                }
                let table = self.context.type_table.borrow();
                let Some(TypeKind::Function {
                    params,
                    return_type,
                    ..
                }) = table.get(method_type).map(|t| &t.kind)
                else {
                    continue;
                };
                if matches!(
                    table.get(*return_type).map(|t| &t.kind),
                    None | Some(
                        TypeKind::Dynamic | TypeKind::Unknown | TypeKind::TypeParameter { .. }
                    )
                ) {
                    continue;
                }
                let operands = if is_static {
                    vec![operand, other]
                } else {
                    vec![other]
                };
                let score = params
                    .iter()
                    .zip(operands)
                    .try_fold(0, |score, (formal, actual)| {
                        Some(score + table.operator_operand_score(*formal, actual)?)
                    });
                if let Some(score) = score {
                    if best.is_none_or(|(_, previous)| score > previous) {
                        best = Some((*return_type, score));
                    }
                }
            }
            if let Some((ret, _)) = best {
                return Some(self.substitute_receiver_type(ret, operand));
            }
        }
        None
    }

    /// Infer the element and optional key types from an iterator expression
    pub(crate) fn infer_iterator_types(
        &mut self,
        iterator: &TypedExpression,
    ) -> LoweringResult<(TypeId, Option<TypeId>)> {
        if let Some((key, value)) = self.map_literal_entry_types(iterator.expr_type) {
            return Ok((value, Some(key)));
        }
        let type_table = self.context.type_table.borrow();

        match type_table.get(iterator.expr_type) {
            Some(iter_type) => match &iter_type.kind {
                // Array<T> -> element type T, no key type
                crate::tast::core::TypeKind::Array { element_type } => Ok((*element_type, None)),
                // Map<K, V> -> value type V, key type K
                crate::tast::core::TypeKind::Map {
                    key_type,
                    value_type,
                } => Ok((*value_type, Some(*key_type))),
                // String -> Char elements, Int keys
                _ if iter_type.kind == crate::tast::core::TypeKind::String => {
                    // In Haxe, iterating over strings yields characters
                    let int_type = type_table.int_type();
                    drop(type_table);
                    let char_type = self
                        .context
                        .type_table
                        .borrow_mut()
                        .create_type(crate::tast::core::TypeKind::Char);
                    Ok((char_type, Some(int_type)))
                }
                // IntIterator (from range expressions like 0...10)
                _ if self.is_int_iterator_type(iterator.expr_type) => {
                    Ok((type_table.int_type(), None))
                }
                // Dynamic or unknown - default to dynamic element type
                _ => Ok((type_table.dynamic_type(), None)),
            },
            None => Ok((type_table.dynamic_type(), None)),
        }
    }

    /// Infer the iterator type name to load based on the iterable expression type
    /// Returns the qualified name of the iterator class to load (e.g., "haxe.iterators.ArrayIterator")
    fn infer_iterator_type_name(&self, type_id: &TypeId) -> Option<String> {
        let type_table = self.context.type_table.borrow();

        if let Some(actual_type) = type_table.get(*type_id) {
            match &actual_type.kind {
                TypeKind::Array { .. } => {
                    // Arrays use ArrayIterator from haxe.iterators
                    Some("haxe.iterators.ArrayIterator".to_string())
                }
                TypeKind::Map { .. } => {
                    // Maps might use a MapIterator (implementation dependent)
                    Some("haxe.iterators.MapIterator".to_string())
                }
                TypeKind::Class { symbol_id, .. } => {
                    // Check the class name to determine iterator type
                    if let Some(class_symbol) = self.context.symbol_table.get_symbol(*symbol_id) {
                        if let Some(class_name) =
                            self.context.string_interner.get(class_symbol.name)
                        {
                            match class_name {
                                "Array" => Some("haxe.iterators.ArrayIterator".to_string()),
                                "String" => Some("haxe.iterators.StringIterator".to_string()),
                                "IntIterator" => Some("haxe.iterators.IntIterator".to_string()),
                                _ => {
                                    // For other classes, try to infer from package
                                    // Could also look at implemented interfaces
                                    None
                                }
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                }
                _ => None,
            }
        } else {
            None
        }
    }

    /// Infer the type of an expression based on its kind
    /// `Array<S>` for `array.map(f)`, taking S from the callback's return.
    fn mapped_array_result(
        &mut self,
        method_symbol: SymbolId,
        receiver: &TypedExpression,
        arguments: &[TypedExpression],
    ) -> Option<TypeId> {
        let name = self
            .context
            .symbol_table
            .get_symbol(method_symbol)
            .and_then(|s| self.context.string_interner.get(s.name))?;
        if name != "map" || arguments.len() != 1 {
            return None;
        }
        let type_table = self.context.type_table.borrow();
        // Through `Null<T>` and typedefs (`?meta:Metadata`, Metadata an Array).
        let mut receiver_type = receiver.expr_type;
        for _ in 0..4 {
            match type_table.get(receiver_type).map(|t| &t.kind) {
                Some(crate::tast::core::TypeKind::Optional { inner_type }) => {
                    receiver_type = *inner_type
                }
                Some(crate::tast::core::TypeKind::TypeAlias { target_type, .. }) => {
                    receiver_type = *target_type
                }
                _ => break,
            }
        }
        if !matches!(
            type_table.get(receiver_type).map(|t| &t.kind),
            Some(crate::tast::core::TypeKind::Array { .. })
        ) {
            return None;
        }
        let returns = match type_table.get(arguments[0].expr_type).map(|t| &t.kind) {
            Some(crate::tast::core::TypeKind::Function { return_type, .. }) => *return_type,
            _ => return None,
        };
        drop(type_table);
        Some(
            self.context
                .type_table
                .borrow_mut()
                .create_array_type(returns),
        )
    }

    pub(crate) fn infer_expression_type(
        &mut self,
        kind: &TypedExpressionKind,
    ) -> LoweringResult<TypeId> {
        match kind {
            TypedExpressionKind::Literal { value } => {
                let type_table = self.context.type_table.borrow();
                match value {
                    LiteralValue::Bool(_) => Ok(type_table.bool_type()),
                    LiteralValue::Int(_) => Ok(type_table.int_type()),
                    LiteralValue::Float(_) => Ok(type_table.float_type()),
                    LiteralValue::String(_) => Ok(type_table.string_type()),
                    LiteralValue::Char(_) => Ok(type_table.string_type()), // Haxe treats char as string
                    LiteralValue::Regex(_) | LiteralValue::RegexWithFlags { .. } => {
                        // EReg type in Haxe — resolve as proper class type
                        drop(type_table);
                        let ereg_name = self.context.string_interner.intern("EReg");
                        if let Some(symbol_id) = self.resolve_symbol_in_scope_hierarchy(ereg_name) {
                            if let Some(symbol) = self.context.symbol_table.get_symbol(symbol_id) {
                                let tid = symbol.type_id;
                                if tid != TypeId::invalid() {
                                    return Ok(tid);
                                }
                                // EReg placeholder exists but has no TypeId yet —
                                // create a proper Class type and link it to the symbol.
                                let ereg_type = self.context.type_table.borrow_mut().create_type(
                                    crate::tast::core::TypeKind::Class {
                                        symbol_id,
                                        type_args: Vec::new(),
                                    },
                                );
                                self.context
                                    .symbol_table
                                    .update_symbol_type(symbol_id, ereg_type);
                                return Ok(ereg_type);
                            }
                        }
                        // Fallback to structural type
                        Ok(type_resolution::get_regex_type(
                            &self.context.type_table,
                            self.context.string_interner,
                        ))
                    }
                }
            }
            TypedExpressionKind::Variable { symbol_id } => {
                // Look up the symbol's type
                if let Some(symbol) = self.context.symbol_table.get_symbol(*symbol_id) {
                    Ok(symbol.type_id)
                } else {
                    Ok(self.context.type_table.borrow().dynamic_type())
                }
            }
            TypedExpressionKind::BinaryOp {
                left,
                operator,
                right,
            } => {
                if *operator == BinaryOperator::NullCoal {
                    return Ok(self.null_coal_type(left, right));
                }
                let string = self.context.type_table.borrow().string_type();
                if matches!(
                    operator,
                    BinaryOperator::Add
                        | BinaryOperator::Sub
                        | BinaryOperator::Mul
                        | BinaryOperator::Div
                        | BinaryOperator::Mod
                ) && !(matches!(operator, BinaryOperator::Add)
                    && (left.expr_type == string || right.expr_type == string))
                {
                    if let Some(result) = self.infer_declared_operator_return(
                        left.expr_type,
                        right.expr_type,
                        *operator,
                    ) {
                        return Ok(result);
                    }
                }
                let type_table = self.context.type_table.borrow();

                // Without a recoverable operator declaration, keep the user type
                // so arithmetic on wrapped values preserves their methods.
                // String concatenation wins over the @:op rules below: `"x" + v`
                // is a String no matter what `v` is. Without this the abstract
                // arms claim it — `"s=" + aSingle` typed as Single, so the MIR
                // called the concat (returning a String pointer) and then tried
                // to cast that pointer float→float.
                if matches!(operator, BinaryOperator::Add) {
                    let string_type = type_table.string_type();
                    if left.expr_type == string_type || right.expr_type == string_type {
                        return Ok(string_type);
                    }
                }

                if matches!(
                    operator,
                    BinaryOperator::Add
                        | BinaryOperator::Sub
                        | BinaryOperator::Mul
                        | BinaryOperator::Div
                        | BinaryOperator::Mod
                ) {
                    // An abstract over Int (Int32, UInt) meeting a Float is
                    // Float arithmetic: its `@:op` overloads for Float return
                    // Float, as Haxe types it.
                    let over_int = |ty: crate::tast::TypeId| {
                        let mut t = ty;
                        let mut saw_abstract = false;
                        for _ in 0..4 {
                            match type_table.get(t).map(|x| &x.kind) {
                                Some(crate::tast::core::TypeKind::Abstract {
                                    underlying: Some(u),
                                    ..
                                }) => {
                                    saw_abstract = true;
                                    t = *u;
                                }
                                Some(crate::tast::core::TypeKind::TypeAlias {
                                    target_type,
                                    ..
                                }) => t = *target_type,
                                _ => break,
                            }
                        }
                        saw_abstract
                            && matches!(
                                type_table.get(t).map(|x| &x.kind),
                                Some(crate::tast::core::TypeKind::Int)
                            )
                    };
                    let float_type = type_table.float_type();
                    if (over_int(left.expr_type) && right.expr_type == float_type)
                        || (over_int(right.expr_type) && left.expr_type == float_type)
                    {
                        return Ok(float_type);
                    }
                    // An enum abstract over Int is its Int in arithmetic (a quotient is
                    // a Float, as for any two Ints).
                    let int_type = type_table.int_type();
                    let enum_over_int = |ty: crate::tast::TypeId| {
                        over_int(ty)
                            && matches!(
                                type_table.get(ty).map(|x| &x.kind),
                                Some(crate::tast::core::TypeKind::Abstract { symbol_id, .. })
                                    if self.context.symbol_table.is_enum_abstract(*symbol_id)
                            )
                    };
                    let int_like = |ty: crate::tast::TypeId| ty == int_type || enum_over_int(ty);
                    if (enum_over_int(left.expr_type) && int_like(right.expr_type))
                        || (enum_over_int(right.expr_type) && int_like(left.expr_type))
                    {
                        return Ok(if matches!(operator, BinaryOperator::Div) {
                            float_type
                        } else {
                            int_type
                        });
                    }
                    let lhs_is_user_type = type_table
                        .get(left.expr_type)
                        .map(|t| {
                            matches!(
                                t.kind,
                                crate::tast::core::TypeKind::Class { .. }
                                    | crate::tast::core::TypeKind::Abstract { .. }
                            )
                        })
                        .unwrap_or(false);
                    if lhs_is_user_type {
                        return Ok(left.expr_type);
                    }
                    // Symmetric case: `<primitive> + <abstract>`. A stdlib-typed
                    // method whose return is an abstract can read back as its
                    // primitive (e.g. `Bytes.address()` → an integer, not `Usize`),
                    // so the abstract lands on the RHS instead. The @:op result is
                    // still the abstract type; without this the arithmetic default
                    // below hits `else => Float` and a `Usize` address silently
                    // decays to Float — every use then coerces the i64 pointer
                    // i64→f64→i64 (sitofp/bitcast), destroying it → SIGSEGV.
                    let rhs_is_user_type = type_table
                        .get(right.expr_type)
                        .map(|t| {
                            matches!(
                                t.kind,
                                crate::tast::core::TypeKind::Class { .. }
                                    | crate::tast::core::TypeKind::Abstract { .. }
                            )
                        })
                        .unwrap_or(false);
                    if rhs_is_user_type {
                        return Ok(right.expr_type);
                    }
                }

                // `Null<Int> - 1` is Int arithmetic: a nullable primitive
                // operand types as its primitive.
                let primitive = |ty: TypeId| match type_table.get(ty).map(|t| &t.kind) {
                    Some(TypeKind::Optional { inner_type })
                        if matches!(
                            type_table.get(*inner_type).map(|t| &t.kind),
                            Some(TypeKind::Int | TypeKind::Float | TypeKind::String)
                        ) =>
                    {
                        *inner_type
                    }
                    _ => ty,
                };
                match operator {
                    BinaryOperator::Add => {
                        // Add can be either string concatenation or numeric addition
                        let left_type = primitive(left.expr_type);
                        let right_type = primitive(right.expr_type);
                        let dynamic_type = type_table.dynamic_type();
                        let string_type = type_table.string_type();
                        let int_type = type_table.int_type();
                        let float_type = type_table.float_type();

                        // If either operand is Dynamic, result is Dynamic
                        if left_type == dynamic_type || right_type == dynamic_type {
                            Ok(dynamic_type)
                        }
                        // If either operand is string, result is string (concatenation)
                        else if left_type == string_type || right_type == string_type {
                            Ok(string_type)
                        }
                        // If either operand is Float, result is Float
                        else if left_type == float_type || right_type == float_type {
                            Ok(float_type)
                        }
                        // If both are Int, result is Int
                        else if left_type == int_type && right_type == int_type {
                            Ok(int_type)
                        }
                        // Default to Float for safety
                        else {
                            Ok(float_type)
                        }
                    }
                    BinaryOperator::Sub
                    | BinaryOperator::Mul
                    | BinaryOperator::Div
                    | BinaryOperator::Mod => {
                        // Purely numeric operations
                        let left_type = primitive(left.expr_type);
                        let right_type = primitive(right.expr_type);
                        let dynamic_type = type_table.dynamic_type();

                        // If either operand is Dynamic, result is Dynamic
                        if left_type == dynamic_type || right_type == dynamic_type {
                            Ok(dynamic_type)
                        }
                        // If either operand is Float, result is Float
                        else if left_type == type_table.float_type()
                            || right_type == type_table.float_type()
                        {
                            Ok(type_table.float_type())
                        }
                        // If both are Int, result is Int (except for division which returns Float)
                        else if left_type == type_table.int_type()
                            && right_type == type_table.int_type()
                        {
                            match operator {
                                BinaryOperator::Div => Ok(type_table.float_type()), // Division always returns Float in Haxe
                                _ => Ok(type_table.int_type()),
                            }
                        }
                        // Default to Float for safety
                        else {
                            Ok(type_table.float_type())
                        }
                    }
                    // Bitwise and shift operators are Int -> Int in Haxe.
                    // Without this arm they fell to the `_ => Dynamic`
                    // catch-all below, so `var r = x >> 13` typed `r` as
                    // Dynamic; a later `if (c) r = 0` then BOXED the constant
                    // (haxe_box_int_ptr) and the merge returned the box
                    // POINTER truncated to i32 — wrong values plus a 48-byte
                    // leak per assignment.
                    BinaryOperator::BitAnd
                    | BinaryOperator::BitOr
                    | BinaryOperator::BitXor
                    | BinaryOperator::Shl
                    | BinaryOperator::Shr
                    | BinaryOperator::Ushr => {
                        let left_type = left.expr_type;
                        let right_type = right.expr_type;
                        // A user Class/Abstract operand carries an @:op
                        // overload whose result is that type (e.g. masking a
                        // Usize address), so it wins over the Int default.
                        let is_user_type = |t: TypeId| {
                            type_table
                                .get(t)
                                .map(|x| {
                                    matches!(
                                        x.kind,
                                        crate::tast::core::TypeKind::Class { .. }
                                            | crate::tast::core::TypeKind::Abstract { .. }
                                    )
                                })
                                .unwrap_or(false)
                        };
                        if is_user_type(left_type) {
                            Ok(left_type)
                        } else if is_user_type(right_type) {
                            Ok(right_type)
                        } else {
                            Ok(type_table.int_type())
                        }
                    }
                    BinaryOperator::Eq
                    | BinaryOperator::Ne
                    | BinaryOperator::Lt
                    | BinaryOperator::Le
                    | BinaryOperator::Gt
                    | BinaryOperator::Ge => Ok(type_table.bool_type()),
                    BinaryOperator::And | BinaryOperator::Or => Ok(type_table.bool_type()),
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
                        // Assignment returns the type of the left operand
                        Ok(left.expr_type)
                    }
                    _ => Ok(type_table.dynamic_type()),
                }
            }
            TypedExpressionKind::FunctionCall {
                function,
                arguments,
                ..
            } => {
                // Extract return type from function signature
                let signature = crate::tast::type_substitution::TypeSubstitutions {
                    type_table: self.context.type_table,
                    symbol_table: self.context.symbol_table,
                    class_type_params: Some(&self.class_type_params),
                }
                .callable_type(function.expr_type);
                let type_table = self.context.type_table.borrow();
                match type_table.get(signature) {
                    Some(function_type) => match &function_type.kind {
                        crate::tast::core::TypeKind::Function {
                            params,
                            return_type,
                            ..
                        } => {
                            let ret = *return_type;
                            // If return type is a TypeParameter, infer concrete type from arguments
                            if type_table.is_type_parameter(ret) {
                                for (i, param_ty) in params.iter().enumerate() {
                                    if *param_ty == ret && i < arguments.len() {
                                        return Ok(arguments[i].expr_type);
                                    }
                                }
                            }
                            // A parameter reached through the arguments'
                            // structure (`Iterable<A>` against `{ iterator }`)
                            // is bound in the return type the same way.
                            let params = params.clone();
                            drop(type_table);
                            let mut bindings = Vec::new();
                            for (p, a) in params.iter().zip(arguments.iter()) {
                                self.unify_call_type_args(*p, a.expr_type, &mut bindings);
                            }
                            if bindings.is_empty() {
                                return Ok(ret);
                            }
                            Ok(self.substitute_alias_args(ret, &bindings))
                        }
                        _ => Ok(type_table.dynamic_type()),
                    },
                    None => Ok(type_table.dynamic_type()),
                }
            }
            TypedExpressionKind::New { class_type, .. } => Ok(*class_type),
            TypedExpressionKind::ArrayLiteral { elements } => {
                if let Some(first_element) = elements.first() {
                    let element_type = self
                        .literal_slot_type(elements.iter())
                        .unwrap_or(first_element.expr_type);
                    Ok(self
                        .context
                        .type_table
                        .borrow_mut()
                        .create_array_type(element_type))
                } else {
                    let dyn_type = self.context.type_table.borrow().dynamic_type();
                    Ok(self
                        .context
                        .type_table
                        .borrow_mut()
                        .create_array_type(dyn_type))
                }
            }
            TypedExpressionKind::Null => {
                Ok(type_resolution::get_null_type(&self.context.type_table))
            }
            TypedExpressionKind::This { this_type } => Ok(*this_type),
            TypedExpressionKind::Super { super_type } => Ok(*super_type),
            TypedExpressionKind::ObjectLiteral { fields } => {
                // For anonymous objects, infer type from fields; a quoted name
                // that is not an identifier is a key, not a member of the type.
                let field_types: Vec<(InternedString, TypeId)> = fields
                    .iter()
                    .filter(|f| {
                        self.context
                            .string_interner
                            .get(f.name)
                            .is_none_or(Self::is_identifier)
                    })
                    .map(|f| (f.name, f.value.expr_type))
                    .collect();
                Ok(type_resolution::create_anonymous_object_type(
                    &self.context.type_table,
                    field_types,
                ))
            }
            TypedExpressionKind::StringInterpolation { .. } => {
                Ok(self.context.type_table.borrow().string_type())
            }
            TypedExpressionKind::Cast { target_type, .. } => Ok(*target_type),
            TypedExpressionKind::Is { .. } => Ok(self.context.type_table.borrow().bool_type()),
            TypedExpressionKind::FieldAccess {
                object,
                field_symbol,
                ..
            } => {
                // PRIORITY: when the receiver is an anonymous type, read the
                // field type directly from the receiver's shape. The
                // symbol-table lookup below uses the field's NAME symbol
                // (shared across all anonymous types that use this name),
                // and its type_id is whichever anon happened to last set
                // it — typically a narrow/empty shape from another
                // literal. That stale type then propagates to bindings
                // (`var x = q.child`), and downstream `x.field` reads
                // miss the slot and return null. Reading the shape
                // directly off the receiver dodges the collision.
                let want_name = self
                    .context
                    .symbol_table
                    .get_symbol(*field_symbol)
                    .map(|s| s.name);
                if let Some(name) = want_name {
                    // Alias targets and parameter constraints retain their declared fields.
                    let mut pending = vec![(object.expr_type, false)];
                    let mut visited = std::collections::BTreeSet::new();
                    while let Some((current, through_constraint)) = pending.pop() {
                        if !visited.insert(current) || visited.len() > 32 {
                            continue;
                        }
                        let kind = {
                            let type_table = self.context.type_table.borrow();
                            type_table.get(current).map(|t| t.kind.clone())
                        };
                        let Some(kind) = kind else { continue };
                        match &kind {
                            crate::tast::core::TypeKind::Anonymous { fields } => {
                                if let Some(field) = fields.iter().find(|f| f.name == name) {
                                    return Ok(field.type_id);
                                }
                            }
                            crate::tast::core::TypeKind::TypeAlias { target_type, .. } => {
                                pending.push((*target_type, through_constraint));
                            }
                            crate::tast::core::TypeKind::TypeParameter { constraints, .. } => {
                                pending.extend(constraints.iter().rev().map(|ty| (*ty, true)));
                            }
                            // `Null<{p:String}>` from an erased `first()` still
                            // has the fields of the anon inside it. Without this
                            // arm the field decayed to Dynamic, and a local
                            // holding it took the Dynamic path once captured --
                            // `.length` read as an object slot -- and faulted.
                            crate::tast::core::TypeKind::Optional { inner_type } => {
                                pending.push((*inner_type, through_constraint));
                            }
                            // `v.ptr` with `T:IV`: the interface declares the field.
                            crate::tast::core::TypeKind::Interface { symbol_id, .. }
                                if through_constraint =>
                            {
                                if let Some(ty) = self
                                    .lookup_data_field(*symbol_id, name)
                                    .and_then(|s| self.context.symbol_table.get_symbol(s))
                                    .map(|s| s.type_id)
                                    .filter(|ty| ty.is_valid())
                                {
                                    return Ok(self.substitute_receiver_type(ty, current));
                                }
                            }
                            crate::tast::core::TypeKind::Class { symbol_id, .. } => {
                                if through_constraint {
                                    let member =
                                        self.lookup_data_field(*symbol_id, name).or_else(|| {
                                            self.resolve_class_method_symbol(*symbol_id, name)
                                        });
                                    if let Some(ty) = member
                                        .and_then(|s| self.context.symbol_table.get_symbol(s))
                                        .map(|s| s.type_id)
                                        .filter(|ty| ty.is_valid())
                                    {
                                        return Ok(self.substitute_receiver_type(ty, current));
                                    }
                                }
                                // Cross-module decay: this Class may actually be a
                                // structural typedef whose real Anonymous target
                                // lives elsewhere in the shared type table (see
                                // find_typedef_anonymous_target_by_qname). Recover
                                // it by qualified name before giving up.
                                let qname = self
                                    .context
                                    .symbol_table
                                    .get_symbol(*symbol_id)
                                    .and_then(|s| {
                                        s.qualified_name
                                            .and_then(|n| self.context.string_interner.get(n))
                                    })
                                    .map(|s| s.to_string());
                                if let Some(qname) = qname {
                                    if let Some(anon_ty) =
                                        self.find_typedef_anonymous_target_by_qname(&qname)
                                    {
                                        pending.push((anon_ty, through_constraint));
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
                // Look up field type from symbol table
                if let Some(symbol) = self.context.symbol_table.get_symbol(*field_symbol) {
                    // Check if this is a valid typed symbol
                    if symbol.type_id.is_valid() {
                        Ok(self.substitute_receiver_type(symbol.type_id, object.expr_type))
                    } else {
                        // Handle built-in method access for Array, String, etc.
                        self.infer_builtin_method_type(object.expr_type, *field_symbol)
                    }
                } else {
                    // Handle built-in method access for Array, String, etc.
                    self.infer_builtin_method_type(object.expr_type, *field_symbol)
                }
            }
            TypedExpressionKind::ArrayAccess { array, .. } => {
                // Extract element type from array type. For a class/abstract
                // receiver (e.g. an @:arrayAccess extern abstract like
                // SIMD16i8), resolve the element type from its `get` accessor
                // instead of collapsing to Dynamic — a Dynamic-typed read
                // boxes the extracted scalar (`cast i8 -> *void`) and poisons
                // all downstream arithmetic typing.
                // A typedef of the receiver's type (`V<T> = Vector<T>`) is
                // its target, arguments included.
                let mut receiver_ty = array.expr_type;
                let mut visited = std::collections::BTreeSet::new();
                while visited.len() < 32 && visited.insert(receiver_ty) {
                    let accessor_sym = {
                        let type_table = self.context.type_table.borrow();
                        match type_table.get(receiver_ty).map(|t| &t.kind) {
                            Some(TypeKind::TypeAlias { target_type, .. }) => {
                                receiver_ty = *target_type;
                                continue;
                            }
                            // `Null<Array<T>>` indexes as the array it holds.
                            Some(TypeKind::Optional { inner_type }) => {
                                receiver_ty = *inner_type;
                                continue;
                            }
                            Some(crate::tast::core::TypeKind::Array { element_type }) => {
                                return Ok(*element_type);
                            }
                            Some(crate::tast::core::TypeKind::Map { value_type, .. }) => {
                                // `m[k]` on a Map literal resolves to the value type.
                                return Ok(*value_type);
                            }
                            Some(TypeKind::Interface {
                                symbol_id,
                                type_args,
                            }) if self
                                .context
                                .symbol_table
                                .get_symbol(*symbol_id)
                                .and_then(|symbol| symbol.qualified_name)
                                .and_then(|name| self.context.string_interner.get(name))
                                .is_some_and(|name| {
                                    matches!(name, "haxe.IMap" | "haxe.Constraints.IMap")
                                }) =>
                            {
                                let value_type = type_args
                                    .get(1)
                                    .copied()
                                    .unwrap_or_else(|| type_table.dynamic_type());
                                drop(type_table);
                                return Ok(self
                                    .context
                                    .type_table
                                    .borrow_mut()
                                    .create_optional_type(value_type));
                            }
                            Some(crate::tast::core::TypeKind::Class {
                                symbol_id,
                                type_args,
                                ..
                            }) => {
                                // haxe.ds.IntMap/StringMap/ObjectMap are extern classes
                                // whose `get` yields the value type argument. Match on the
                                // qualified name so a user class named `IntMap` cannot collide.
                                let class_name = self
                                    .context
                                    .symbol_table
                                    .get_symbol(*symbol_id)
                                    .and_then(|s| s.qualified_name)
                                    .and_then(|n| self.context.string_interner.get(n));
                                match class_name {
                                    Some("haxe.ds.IntMap") | Some("haxe.ds.StringMap") => {
                                        return Ok(type_args
                                            .first()
                                            .copied()
                                            .unwrap_or_else(|| type_table.dynamic_type()));
                                    }
                                    Some("haxe.ds.ObjectMap") => {
                                        return Ok(type_args
                                            .get(1)
                                            .copied()
                                            .unwrap_or_else(|| type_table.dynamic_type()));
                                    }
                                    _ => Some(*symbol_id),
                                }
                            }
                            Some(crate::tast::core::TypeKind::Abstract { symbol_id, .. }) => {
                                Some(*symbol_id)
                            }
                            _ => None,
                        }
                    };
                    if let Some(class_sym) = accessor_sym {
                        let get_sym = {
                            let table = self.context.type_table.borrow();
                            let is_abstract = matches!(
                                table.get(receiver_ty).map(|t| &t.kind),
                                Some(TypeKind::Abstract { .. })
                            );
                            let is_accessor = |symbol: SymbolId| {
                                self.context.symbol_table.get_symbol(symbol).is_some_and(|s| {
                                    s.flags.contains(crate::tast::symbols::SymbolFlags::ARRAY_ACCESS)
                                        && !s.is_static()
                                        && matches!(table.get(s.type_id).map(|t| &t.kind), Some(TypeKind::Function { params, .. }) if params.len() == 1)
                                })
                            };
                            let named = self.find_wrapper_get_method(class_sym);
                            if is_abstract {
                                named
                                    .filter(|s| is_accessor(*s))
                                    .or_else(|| {
                                        self.class_methods
                                            .get(&class_sym)?
                                            .iter()
                                            .map(|(_, symbol, _)| *symbol)
                                            .find(|s| is_accessor(*s))
                                    })
                                    .or_else(|| {
                                        let scope = self
                                            .context
                                            .symbol_table
                                            .get_symbol(class_sym)?
                                            .scope_id;
                                        self.context
                                            .symbol_table
                                            .symbols_in_scope(scope)
                                            .into_iter()
                                            .map(|s| s.id)
                                            .find(|s| is_accessor(*s))
                                    })
                            } else {
                                named
                            }
                        };
                        if let Some(get_sym) = get_sym {
                            if let Ok(ret) =
                                self.infer_method_call_return_type(get_sym, receiver_ty)
                            {
                                if ret.is_valid() {
                                    return Ok(ret);
                                }
                            }
                        }
                    }
                    // Explicit accessors take priority over the instantiated storage type.
                    let underlying = match self
                        .context
                        .type_table
                        .borrow()
                        .get(receiver_ty)
                        .map(|t| &t.kind)
                    {
                        Some(TypeKind::Abstract {
                            symbol_id,
                            underlying,
                            ..
                        }) => underlying.or_else(|| {
                            // Instantiated abstract annotations may only retain
                            // their symbol and arguments. Resolve the storage
                            // type from the declaration before substituting them.
                            let declared = self.context.symbol_table.get_symbol(*symbol_id)?;
                            let table = self.context.type_table.borrow();
                            match table.get(declared.type_id).map(|t| &t.kind) {
                                Some(TypeKind::Abstract { underlying, .. }) => *underlying,
                                _ => None,
                            }
                        }),
                        _ => None,
                    };
                    let Some(underlying) = underlying else { break };
                    receiver_ty = self.substitute_receiver_type(underlying, receiver_ty);
                }
                Ok(self.context.type_table.borrow().dynamic_type())
            }
            TypedExpressionKind::MethodCall {
                receiver,
                method_symbol,
                arguments,
                ..
            } => {
                // `array.map(f)` is `Array<S>` where S is what f RETURNS. The
                // method's own signature says Array<T>, the source element
                // type, because the callback is not known where that is built
                // -- and a wrong element type reaches `join`, which reads a
                // String element as an Int and prints its address.
                if let Some(mapped) = self.mapped_array_result(*method_symbol, receiver, arguments)
                {
                    return Ok(mapped);
                }
                // Extract return type from method signature and substitute type parameters;
                // the method's own parameters bind from the arguments.
                let ret = self.infer_method_call_return_type(*method_symbol, receiver.expr_type)?;
                Ok(self.bind_return_type_params(ret, *method_symbol, arguments))
            }
            TypedExpressionKind::StaticMethodCall {
                method_symbol,
                arguments,
                ..
            } => {
                // Extract return type from static method signature
                if let Some(symbol) = self.context.symbol_table.get_symbol(*method_symbol) {
                    let type_table = self.context.type_table.borrow();
                    if let Some(method_type) = type_table.get(symbol.type_id) {
                        match &method_type.kind {
                            crate::tast::core::TypeKind::Function {
                                params,
                                return_type,
                                ..
                            } => {
                                let ret = *return_type;
                                // If return type is a TypeParameter, infer from arguments
                                if type_table.is_type_parameter(ret) {
                                    for (i, param_ty) in params.iter().enumerate() {
                                        if *param_ty == ret && i < arguments.len() {
                                            return Ok(arguments[i].expr_type);
                                        }
                                    }
                                }
                                drop(type_table);
                                Ok(self.bind_return_type_params(ret, *method_symbol, arguments))
                            }
                            _ => Ok(type_table.dynamic_type()),
                        }
                    } else {
                        Ok(type_table.dynamic_type())
                    }
                } else {
                    Ok(self.context.type_table.borrow().dynamic_type())
                }
            }
            TypedExpressionKind::UnaryOp { operator, operand } => {
                let type_table = self.context.type_table.borrow();
                match operator {
                    UnaryOperator::Not => Ok(type_table.bool_type()),
                    UnaryOperator::Neg | UnaryOperator::BitNot => {
                        let mut ty = operand.expr_type;
                        let mut seen = std::collections::BTreeSet::new();
                        while seen.insert(ty) {
                            match type_table.get(ty).map(|t| &t.kind) {
                                Some(TypeKind::TypeAlias { target_type, .. }) => ty = *target_type,
                                _ => break,
                            }
                        }
                        match type_table.get(ty).map(|t| &t.kind) {
                            Some(TypeKind::Optional { inner_type })
                                if matches!(
                                    type_table.get(*inner_type).map(|t| &t.kind),
                                    Some(TypeKind::Int | TypeKind::Float)
                                ) =>
                            {
                                Ok(*inner_type)
                            }
                            Some(TypeKind::Dynamic) => Ok(match operator {
                                UnaryOperator::BitNot => type_table.int_type(),
                                _ => type_table.float_type(),
                            }),
                            _ => Ok(operand.expr_type),
                        }
                    }
                    UnaryOperator::PreInc
                    | UnaryOperator::PostInc
                    | UnaryOperator::PreDec
                    | UnaryOperator::PostDec => Ok(operand.expr_type),
                }
            }
            TypedExpressionKind::Conditional {
                then_expr,
                else_expr,
                ..
            } => {
                let then_t = then_expr.expr_type;
                let Some(else_e) = else_expr else {
                    return Ok(then_t);
                };
                let else_t = else_e.expr_type;
                if then_t == else_t {
                    return Ok(then_t);
                }
                // `cond ? 2 : v` with v:Null<Int> is Null<Int>: a branch pair
                // of T and Null<T> unifies UP to the nullable side, the way
                // haxe types it. Anything else keeps the then-branch type —
                // notably Int/Float stays put on purpose; harmonising scalar
                // conditionals is its own minefield (boxing) and is not this
                // rule's business.
                let type_table = self.context.type_table.borrow();
                let nullable_inner = |id: TypeId| match type_table.get(id).map(|t| &t.kind) {
                    Some(crate::tast::core::TypeKind::Optional { inner_type }) => Some(*inner_type),
                    _ => None,
                };
                if nullable_inner(then_t) == Some(else_t) {
                    return Ok(then_t);
                }
                if nullable_inner(else_t) == Some(then_t) {
                    return Ok(else_t);
                }
                // An Int beside a `Null<Float>` is that Float: the branch is
                // `Null<Float>`, as Haxe unifies them.
                let (int, float) = (type_table.int_type(), type_table.float_type());
                if nullable_inner(then_t) == Some(float) && else_t == int {
                    return Ok(then_t);
                }
                if nullable_inner(else_t) == Some(float) && then_t == int {
                    return Ok(else_t);
                }
                let kind_of = |id: TypeId| type_table.get(id).map(|t| t.kind.clone());
                let (then_kind, else_kind) = (kind_of(then_t), kind_of(else_t));
                drop(type_table);
                // A null branch makes a scalar branch `Null<T>`.
                let scalar = |kind: &Option<TypeKind>| {
                    matches!(kind, Some(TypeKind::Int | TypeKind::Float | TypeKind::Bool))
                };
                let then_null = matches!(then_expr.kind, TypedExpressionKind::Null);
                let else_null = matches!(else_e.kind, TypedExpressionKind::Null);
                // A null branch next to a reference or nullable branch takes
                // that branch's type: null is a value of it.
                let reference = |kind: &Option<TypeKind>| {
                    matches!(
                        kind,
                        Some(
                            TypeKind::Optional { .. }
                                | TypeKind::String
                                | TypeKind::Array { .. }
                                | TypeKind::Map { .. }
                                | TypeKind::Function { .. }
                                | TypeKind::Class { .. }
                                | TypeKind::Interface { .. }
                                | TypeKind::Anonymous { .. }
                        )
                    )
                };
                if then_null && !else_null && reference(&else_kind) {
                    return Ok(else_t);
                }
                if else_null && !then_null && reference(&then_kind) {
                    return Ok(then_t);
                }
                // So does an empty array literal next to an array: its elements are
                // the other branch's.
                let empty_array = |e: &TypedExpression| matches!(&e.kind, TypedExpressionKind::ArrayLiteral { elements } if elements.is_empty());
                if empty_array(then_expr) && matches!(else_kind, Some(TypeKind::Array { .. })) {
                    return Ok(else_t);
                }
                if empty_array(else_e) && matches!(then_kind, Some(TypeKind::Array { .. })) {
                    return Ok(then_t);
                }
                // Int64 is a value type too: its null branch makes it nullable.
                let int64 = |kind: &Option<TypeKind>| match kind {
                    Some(TypeKind::Abstract { symbol_id, .. }) => self
                        .context
                        .symbol_table
                        .get_symbol(*symbol_id)
                        .is_some_and(|s| {
                            crate::tast::core::is_haxe_std_type(
                                s,
                                self.context.string_interner,
                                &["Int64"],
                            )
                        }),
                    _ => false,
                };
                let nullable = match (then_null, else_null) {
                    (true, false) if scalar(&else_kind) || int64(&else_kind) => Some(else_t),
                    (false, true) if scalar(&then_kind) || int64(&then_kind) => Some(then_t),
                    _ => None,
                };
                if let Some(ty) = nullable {
                    return Ok(self
                        .context
                        .type_table
                        .borrow_mut()
                        .create_optional_type(ty));
                }
                // Objects meet at a class, a structure, or an interface of two
                // classes (the branches are wrapped for it); scalars keep the
                // then-branch type.
                let both_classes = matches!(then_kind, Some(TypeKind::Class { .. }))
                    && matches!(else_kind, Some(TypeKind::Class { .. }));
                let unified = self.unify_min(&[then_t, else_t]).filter(|ty| {
                    match self.context.type_table.borrow().get(*ty).map(|t| &t.kind) {
                        Some(TypeKind::Class { .. } | TypeKind::Anonymous { .. }) => true,
                        Some(TypeKind::Interface { .. }) => both_classes,
                        _ => false,
                    }
                });
                // Bool beside a number has no common type but Dynamic.
                if matches!(
                    (&then_kind, &else_kind),
                    (Some(TypeKind::Bool), Some(TypeKind::Int | TypeKind::Float))
                        | (Some(TypeKind::Int | TypeKind::Float), Some(TypeKind::Bool))
                ) {
                    return Ok(self.context.type_table.borrow().dynamic_type());
                }
                Ok(unified.unwrap_or(then_t))
            }
            TypedExpressionKind::While { .. }
            | TypedExpressionKind::For { .. }
            | TypedExpressionKind::ForIn { .. } => Ok(self.context.type_table.borrow().void_type()),
            TypedExpressionKind::FunctionLiteral {
                parameters,
                return_type,
                ..
            } => {
                // Create a function type: (param1_type, param2_type, ...) -> return_type
                let param_types: Vec<TypeId> = parameters.iter().map(|p| p.param_type).collect();
                let labels = parameters
                    .iter()
                    .map(|p| crate::tast::core::FunctionArgLabel {
                        name: None,
                        optional: p.is_optional || p.default_value.is_some(),
                    })
                    .collect();
                Ok(self
                    .context
                    .type_table
                    .borrow_mut()
                    .create_labelled_function_type(
                        param_types,
                        *return_type,
                        Default::default(),
                        labels,
                    ))
            }
            TypedExpressionKind::Return { .. } => Ok(self.context.type_table.borrow().void_type()),
            TypedExpressionKind::Throw { .. } => Ok(self.context.type_table.borrow().void_type()),
            TypedExpressionKind::Break | TypedExpressionKind::Continue => {
                Ok(self.context.type_table.borrow().void_type())
            }
            TypedExpressionKind::Block { statements, .. } => {
                // Block type is the type of the last expression
                let type_table = self.context.type_table.borrow();
                if let Some(last_stmt) = statements.last() {
                    // Extract type from last statement
                    match last_stmt {
                        TypedStatement::Expression { expression, .. } => Ok(expression.expr_type),
                        _ => {
                            // Non-expression statements result in void type
                            Ok(type_table.void_type())
                        }
                    }
                } else {
                    // Empty block has void type
                    Ok(type_table.void_type())
                }
            }
            TypedExpressionKind::Meta { expression, .. } => Ok(expression.expr_type),
            TypedExpressionKind::DollarIdent { .. } => {
                Ok(self.context.type_table.borrow().dynamic_type()) // Macro-related
            }
            TypedExpressionKind::CompilerSpecific { .. } => {
                Ok(self.context.type_table.borrow().dynamic_type())
            }
            TypedExpressionKind::Switch {
                cases,
                default_case,
                ..
            } => {
                // Switch expression type is inferred from the branches
                // All branches should have compatible types
                let mut branch_types = Vec::new();

                // Collect types from case branches
                for case in cases {
                    // Extract expression type from the case body statement
                    match &case.body {
                        TypedStatement::Expression { expression, .. } => {
                            branch_types.push(expression.expr_type);
                            // eprintln!(
                            //     "DEBUG: Switch case expression type: {:?}",
                            //     expression.expr_type
                            // );

                            // For switch expressions (not statements), check for void type
                            // But only if this is truly a switch expression context
                            // TODO: Properly distinguish between switch expressions and statements
                        }
                        _ => {
                            // Non-expression statements in switch expression context
                            // This shouldn't happen for valid switch expressions
                            self.context.errors.push(LoweringError::InternalError {
                                message: "Switch expression case must be an expression".to_string(),
                                location: case.source_location,
                            });
                        }
                    }
                }

                // Add default case type if present
                if let Some(default) = default_case {
                    branch_types.push(default.expr_type);
                    // eprintln!(
                    //     "DEBUG: Switch default expression type: {:?}",
                    //     default.expr_type
                    // );

                    // For switch expressions (not statements), check for void type in default
                    // But only if this is truly a switch expression context
                    // TODO: Properly distinguish between switch expressions and statements
                }

                // If no branches have expressions, it's a void switch
                if branch_types.is_empty() {
                    return Ok(self.context.type_table.borrow().void_type());
                }

                // Filter out void types and use the first non-void type for expression result
                let void_type = self.context.type_table.borrow().void_type();
                let non_void_types: Vec<TypeId> = branch_types
                    .iter()
                    .filter(|&&t| t != void_type)
                    .copied()
                    .collect();

                if non_void_types.is_empty() {
                    // All branches are void, return void (but errors should have been generated above)
                    return Ok(void_type);
                }

                // Branches meet at a class, a structure or an interface of their
                // classes; a `null` branch beside scalars makes them `Null<T>`.
                let branches: Vec<&TypedExpression> = cases
                    .iter()
                    .filter_map(|case| match &case.body {
                        TypedStatement::Expression { expression, .. } => Some(expression),
                        _ => None,
                    })
                    .chain(default_case.iter().map(|d| &**d))
                    .filter(|e| e.expr_type != void_type)
                    .collect();
                // Scalars beside references (`(1.0:Single)`, `"text"`, `null`)
                // share no type but Dynamic; the first branch's would hold none
                // of the others.
                let mixed = {
                    let table = self.context.type_table.borrow();
                    let scalar = |ty: TypeId| {
                        let ty = Self::resolve_alias_chain(&table, ty);
                        matches!(
                            table.get(ty).map(|t| &t.kind),
                            Some(TypeKind::Int | TypeKind::Float | TypeKind::Bool)
                        ) || table.get(ty).is_some_and(|t| {
                            matches!(&t.kind, TypeKind::Abstract { symbol_id, .. }
                            if self.context.symbol_table.get_symbol(*symbol_id).is_some_and(|s| {
                                self.context.string_interner.get(s.name) == Some("Single")
                            }))
                        })
                    };
                    let reference = |ty: TypeId| {
                        let mut ty = Self::resolve_alias_chain(&table, ty);
                        // `Null<Brush>` is a reference as much as `Brush`.
                        if let Some(TypeKind::Optional { inner_type }) =
                            table.get(ty).map(|t| &t.kind)
                        {
                            ty = Self::resolve_alias_chain(&table, *inner_type);
                        }
                        matches!(
                            table.get(ty).map(|t| &t.kind),
                            Some(
                                TypeKind::String
                                    | TypeKind::Class { .. }
                                    | TypeKind::Interface { .. }
                                    | TypeKind::Array { .. }
                                    | TypeKind::Anonymous { .. }
                            )
                        )
                    };
                    // Only where Dynamic is what the result is wanted as: other
                    // mismatched branches stay an error of the first branch's type.
                    let wants_dynamic = self.context.expected_return_type.is_some_and(|ty| {
                        let mut ty = Self::resolve_alias_chain(&table, ty);
                        if let Some(TypeKind::Optional { inner_type }) =
                            table.get(ty).map(|t| &t.kind)
                        {
                            ty = *inner_type;
                        }
                        matches!(
                            table.get(ty).map(|t| &t.kind),
                            Some(TypeKind::Dynamic | TypeKind::TypeParameter { .. })
                        )
                    });
                    // Bool and a number have no common type but Dynamic.
                    let kind_is = |ty: TypeId, test: fn(&TypeKind) -> bool| {
                        table
                            .get(Self::resolve_alias_chain(&table, ty))
                            .is_some_and(|t| test(&t.kind))
                    };
                    let bool_beside_number = non_void_types
                        .iter()
                        .any(|t| kind_is(*t, |k| matches!(k, TypeKind::Bool)))
                        && non_void_types
                            .iter()
                            .any(|t| kind_is(*t, |k| matches!(k, TypeKind::Int | TypeKind::Float)));
                    // A scalar arm beside one typed by a type parameter, as a
                    // refined arm of a GADT switch is.
                    let scalar_beside_parameter = non_void_types.iter().any(|t| scalar(*t))
                        && non_void_types
                            .iter()
                            .any(|t| kind_is(*t, |k| matches!(k, TypeKind::TypeParameter { .. })));
                    wants_dynamic
                        && ((non_void_types.iter().any(|t| scalar(*t))
                            && non_void_types.iter().any(|t| reference(*t)))
                            || bool_beside_number
                            || scalar_beside_parameter)
                };
                Ok(self
                    .join_branches(&branches)
                    .or_else(|| self.common_branch_class(&non_void_types))
                    .unwrap_or_else(|| {
                        if mixed {
                            self.context.type_table.borrow().dynamic_type()
                        } else {
                            non_void_types[0]
                        }
                    }))
            }
            TypedExpressionKind::Try {
                try_expr,
                catch_clauses,
                ..
            } => {
                // The try block's type, unless that block only throws (Void):
                // then a catch body's value is the expression's.
                let try_ty = try_expr.expr_type;
                let try_is_void = matches!(
                    self.context
                        .type_table
                        .borrow()
                        .get(try_ty)
                        .map(|t| &t.kind),
                    None | Some(TypeKind::Void) | Some(TypeKind::Unknown)
                );
                if try_is_void {
                    for clause in catch_clauses {
                        if let Some(ty) = self.statement_value_type(&clause.body) {
                            return Ok(ty);
                        }
                    }
                }
                Ok(try_ty)
            }
            TypedExpressionKind::VarDeclarationExpr { var_type, .. } => Ok(*var_type),
            TypedExpressionKind::FinalDeclarationExpr { var_type, .. } => Ok(*var_type),
            TypedExpressionKind::MapLiteral { entries } => {
                // Keys and values each unify as an array literal's elements do.
                let (key_type, value_type) = if entries.is_empty() {
                    let dyn_type = self.context.type_table.borrow().dynamic_type();
                    (dyn_type, dyn_type)
                } else {
                    let first = &entries[0];
                    (
                        self.literal_slot_type(entries.iter().map(|e| &e.key))
                            .unwrap_or(first.key.expr_type),
                        self.literal_slot_type(entries.iter().map(|e| &e.value))
                            .unwrap_or(first.value.expr_type),
                    )
                };
                // Typed like `new Map<K, V>()`: the concrete map for K, so its
                // methods resolve with V known.
                if !entries.is_empty() {
                    if let Some(concrete) =
                        self.resolve_multitype_map_to_concrete(&[key_type, value_type])
                    {
                        return Ok(concrete);
                    }
                }
                Ok(type_resolution::create_map_type(
                    &self.context.type_table,
                    key_type,
                    value_type,
                ))
            }
            TypedExpressionKind::MacroExpression { .. } => {
                Ok(self.context.type_table.borrow().dynamic_type()) // Macro result type
            }
            TypedExpressionKind::ArrayComprehension { element_type, .. } => {
                // Array comprehension creates an Array<T> type
                Ok(self
                    .context
                    .type_table
                    .borrow_mut()
                    .create_array_type(*element_type))
            }
            TypedExpressionKind::MapComprehension {
                key_type,
                value_type,
                ..
            } => {
                // Typed like a map literal: the concrete map for K.
                if let Some(concrete) =
                    self.resolve_multitype_map_to_concrete(&[*key_type, *value_type])
                {
                    return Ok(concrete);
                }
                Ok(type_resolution::create_map_type(
                    &self.context.type_table,
                    *key_type,
                    *value_type,
                ))
            }
            TypedExpressionKind::FunctionCall { function, .. } => {
                // Extract return type from the function's type
                // For enum constructors, the function has a Function type where return_type is the enum type
                let type_table = self.context.type_table.borrow();
                if let Some(func_type) = type_table.get(function.expr_type) {
                    match &func_type.kind {
                        crate::tast::core::TypeKind::Function { return_type, .. } => {
                            Ok(*return_type)
                        }
                        // If it's already an enum type (for simple enum variants), use it directly
                        crate::tast::core::TypeKind::Enum { .. } => Ok(function.expr_type),
                        _ => Ok(type_table.dynamic_type()),
                    }
                } else {
                    Ok(type_table.dynamic_type())
                }
            }
            TypedExpressionKind::StaticFieldAccess { field_symbol, .. } => {
                // Look up the field symbol's type from the symbol table
                if let Some(sym) = self.context.symbol_table.get_symbol(*field_symbol) {
                    Ok(sym.type_id)
                } else {
                    Ok(self.context.type_table.borrow().dynamic_type())
                }
            }
            _ => {
                // Log unhandled case as warning but continue with dynamic type
                self.context
                    .add_error(LoweringError::IncompleteImplementation {
                        feature: format!("Type inference for expression kind: {:?}", kind),
                        location: self.context.create_location(),
                    });
                Ok(self.context.type_table.borrow().dynamic_type())
            }
        }
    }

    /// Infer the type of built-in methods like Array.push, String.charAt, etc.
    pub(crate) fn infer_builtin_method_type(
        &mut self,
        receiver_type: TypeId,
        field_symbol: SymbolId,
    ) -> LoweringResult<TypeId> {
        // Get the field name from the symbol
        let field_name = if let Some(symbol) = self.context.symbol_table.get_symbol(field_symbol) {
            self.context
                .string_interner
                .get(symbol.name)
                .unwrap_or("<unknown>")
                .to_string()
        } else {
            return Ok(self.context.type_table.borrow().dynamic_type());
        };

        // A typedef of a built-in, or `Null<>` of one, is that built-in here.
        let receiver_type = {
            let tt = self.context.type_table.borrow();
            let mut t = receiver_type;
            for _ in 0..4 {
                match tt.get(t).map(|i| &i.kind) {
                    Some(crate::tast::core::TypeKind::TypeAlias { target_type, .. }) => {
                        t = *target_type
                    }
                    Some(crate::tast::core::TypeKind::Optional { inner_type }) => t = *inner_type,
                    _ => break,
                }
            }
            t
        };

        // `EnumValueTools.getParameters` on an enum value returns `Array<Dynamic>`:
        // its `length` and elements are read statically, not by name.
        if field_name == "getParameters" {
            let enum_value = {
                let tt = self.context.type_table.borrow();
                match tt.get(receiver_type).map(|t| &t.kind) {
                    Some(TypeKind::Enum { .. }) => true,
                    Some(
                        TypeKind::Abstract { symbol_id, .. } | TypeKind::Class { symbol_id, .. },
                    ) => self
                        .context
                        .symbol_table
                        .get_symbol(*symbol_id)
                        .is_some_and(|s| {
                            crate::tast::core::is_haxe_std_type(
                                s,
                                self.context.string_interner,
                                &["EnumValue"],
                            )
                        }),
                    _ => false,
                }
            };
            if enum_value {
                let mut tt = self.context.type_table.borrow_mut();
                let dynamic = tt.dynamic_type();
                let parameters = tt.create_array_type(dynamic);
                return Ok(tt.create_function_type(Vec::new(), parameters));
            }
        }

        // Check the object type to see if it's a built-in type with known methods
        let type_table = self.context.type_table.borrow();
        if let Some(object_type_info) = type_table.get(receiver_type) {
            match &object_type_info.kind {
                crate::tast::core::TypeKind::Array { element_type } => {
                    match field_name.as_str() {
                        "push" => {
                            // push(item: T): Int, the new length
                            let int_type = type_table.int_type();
                            let element_type_copy = *element_type;
                            drop(type_table);
                            Ok(self
                                .context
                                .type_table
                                .borrow_mut()
                                .create_function_type(vec![element_type_copy], int_type))
                        }
                        "pop" | "shift" => {
                            // pop(): T, shift(): T
                            Ok(*element_type)
                        }
                        "length" => {
                            // length: Int
                            Ok(type_table.int_type())
                        }
                        "map" => {
                            // map(f: (T) -> S): Array<S>
                            // For now, return Array<T> (same element type as input)
                            // The actual return element type depends on the callback,
                            // but we preserve the array type so trace/dispatch works.
                            let elem = *element_type;
                            drop(type_table);
                            let arr_type =
                                self.context.type_table.borrow_mut().create_array_type(elem);
                            let func_type = {
                                let tt = self.context.type_table.borrow();
                                let callback_type = tt.dynamic_type();
                                drop(tt);
                                self.context
                                    .type_table
                                    .borrow_mut()
                                    .create_function_type(vec![callback_type], arr_type)
                            };
                            Ok(func_type)
                        }
                        "filter" => {
                            // filter(f: (T) -> Bool): Array<T>
                            let elem = *element_type;
                            drop(type_table);
                            let arr_type =
                                self.context.type_table.borrow_mut().create_array_type(elem);
                            let func_type = {
                                let tt = self.context.type_table.borrow();
                                let callback_type = tt.dynamic_type();
                                drop(tt);
                                self.context
                                    .type_table
                                    .borrow_mut()
                                    .create_function_type(vec![callback_type], arr_type)
                            };
                            Ok(func_type)
                        }
                        "sort" => {
                            // sort(f: (T, T) -> Int): Void
                            let void_type = type_table.void_type();
                            let callback_type = type_table.dynamic_type();
                            drop(type_table);
                            Ok(self
                                .context
                                .type_table
                                .borrow_mut()
                                .create_function_type(vec![callback_type], void_type))
                        }
                        "indexOf" | "lastIndexOf" => {
                            // indexOf(x: T, ?fromIndex: Int): Int
                            Ok(type_table.int_type())
                        }
                        "contains" => {
                            // contains(x: T): Bool
                            Ok(type_table.bool_type())
                        }
                        "join" => {
                            // join(sep: String): String
                            Ok(type_table.string_type())
                        }
                        "slice" | "splice" | "concat" | "copy" | "reverse" => {
                            // Returns Array<T>
                            let elem = *element_type;
                            drop(type_table);
                            Ok(self.context.type_table.borrow_mut().create_array_type(elem))
                        }
                        "remove" => {
                            // remove(x: T): Bool
                            Ok(type_table.bool_type())
                        }
                        "insert" | "unshift" => {
                            // insert(pos: Int, x: T): Void
                            Ok(type_table.void_type())
                        }
                        "toString" => Ok(type_table.string_type()),
                        "iterator" | "keyValueIterator" => {
                            let element = *element_type;
                            drop(type_table);
                            let name = if field_name == "iterator" {
                                "ArrayIterator"
                            } else {
                                "ArrayKeyValueIterator"
                            };
                            let base = self.lower_type(&Type::Path {
                                path: parser::TypePath {
                                    package: vec!["haxe".into(), "iterators".into()],
                                    name: name.into(),
                                    sub: None,
                                },
                                params: Vec::new(),
                                span: parser::Span::new(0, 0),
                            })?;
                            let iterator = {
                                let mut table = self.context.type_table.borrow_mut();
                                match table.get(base).map(|t| &t.kind) {
                                    Some(TypeKind::Class { symbol_id, .. }) => {
                                        let symbol = *symbol_id;
                                        table.create_class_type(symbol, vec![element])
                                    }
                                    _ => table.create_generic_instance(base, vec![element]),
                                }
                            };
                            Ok(self
                                .context
                                .type_table
                                .borrow_mut()
                                .create_function_type(Vec::new(), iterator))
                        }
                        _ => Ok(type_table.dynamic_type()),
                    }
                }
                crate::tast::core::TypeKind::String => {
                    match field_name.as_str() {
                        "length" => Ok(type_table.int_type()),
                        "charAt" => {
                            // charAt(index: Int): String
                            let string_type = type_table.string_type();
                            let int_type = type_table.int_type();
                            drop(type_table);
                            Ok(self
                                .context
                                .type_table
                                .borrow_mut()
                                .create_function_type(vec![int_type], string_type))
                        }
                        "charCodeAt" => {
                            // charCodeAt(index: Int): Null<Int>
                            let int_type = type_table.int_type();
                            drop(type_table);
                            let mut table = self.context.type_table.borrow_mut();
                            let code = table.create_optional_type(int_type);
                            Ok(table.create_function_type(vec![int_type], code))
                        }
                        "toUpperCase" | "toLowerCase" | "toString" | "trim" => {
                            // toUpperCase(): String, toLowerCase(): String, toString(): String, trim(): String
                            let string_type = type_table.string_type();
                            drop(type_table);
                            Ok(self
                                .context
                                .type_table
                                .borrow_mut()
                                .create_function_type(vec![], string_type))
                        }
                        "substring" | "substr" => {
                            // substring(startIndex: Int, ?endIndex: Int): String
                            let string_type = type_table.string_type();
                            let int_type = type_table.int_type();
                            drop(type_table);
                            // For simplicity, we'll create a function that takes two Int parameters
                            Ok(self
                                .context
                                .type_table
                                .borrow_mut()
                                .create_function_type(vec![int_type, int_type], string_type))
                        }
                        "indexOf" | "lastIndexOf" => {
                            // indexOf(str: String, ?startIndex: Int): Int
                            let string_type = type_table.string_type();
                            let int_type = type_table.int_type();
                            drop(type_table);
                            Ok(self
                                .context
                                .type_table
                                .borrow_mut()
                                .create_function_type(vec![string_type], int_type))
                        }
                        "split" => {
                            // split(delimiter: String): Array<String>
                            let string_type = type_table.string_type();
                            drop(type_table);
                            let array_of_strings = self
                                .context
                                .type_table
                                .borrow_mut()
                                .create_array_type(string_type);
                            Ok(self
                                .context
                                .type_table
                                .borrow_mut()
                                .create_function_type(vec![string_type], array_of_strings))
                        }
                        _ => Ok(type_table.dynamic_type()),
                    }
                }
                crate::tast::core::TypeKind::Abstract {
                    symbol_id,
                    underlying,
                    ..
                } => {
                    // For abstracts (including @:forward), resolve through underlying type
                    let resolved_underlying =
                        underlying.or_else(|| type_table.resolve_abstract_underlying(*symbol_id));
                    if let Some(underlying_type) = resolved_underlying {
                        drop(type_table);
                        self.infer_builtin_method_type(underlying_type, field_symbol)
                    } else {
                        Ok(type_table.dynamic_type())
                    }
                }
                crate::tast::core::TypeKind::GenericInstance { base_type, .. } => {
                    // For generic instances, resolve through base type
                    let base = *base_type;
                    drop(type_table);
                    self.infer_builtin_method_type(base, field_symbol)
                }
                crate::tast::core::TypeKind::Class { symbol_id, .. } => {
                    // For extern classes with known methods, provide proper return types
                    let class_name = self
                        .context
                        .symbol_table
                        .get_symbol(*symbol_id)
                        .and_then(|s| self.context.string_interner.get(s.name))
                        .unwrap_or("");
                    match (class_name, field_name.as_str()) {
                        ("EReg", "match" | "matchSub") => Ok(type_table.bool_type()),
                        ("EReg", "matched" | "matchedLeft" | "matchedRight" | "replace") => {
                            Ok(type_table.string_type())
                        }
                        ("EReg", "split") => {
                            let string_type = type_table.string_type();
                            drop(type_table);
                            let array_of_strings = self
                                .context
                                .type_table
                                .borrow_mut()
                                .create_array_type(string_type);
                            Ok(self
                                .context
                                .type_table
                                .borrow_mut()
                                .create_function_type(vec![string_type], array_of_strings))
                        }
                        // `rayzor.Bytes` is an `extern class` (compiler/haxe-std/rayzor/Bytes.hx)
                        // reached via the `haxe.io.Bytes` typedef. Its method signatures'
                        // return types are NOT established as symbol type_ids on import, so a
                        // bound `sub`/`toString` symbol is typeless and decays here. Without
                        // these arms the `_` fallback returns Dynamic, and a chained
                        // `.toString()` then mis-dispatches to an unrelated class's toString.
                        // Infer the declared return types: `sub`/`slice` yield the same Bytes
                        // type as the receiver; `toString`/`getString` yield String.
                        ("Bytes" | "rayzor_Bytes" | "haxe_io_Bytes", "sub" | "slice") => {
                            Ok(receiver_type)
                        }
                        ("Bytes" | "rayzor_Bytes" | "haxe_io_Bytes", "toString" | "getString") => {
                            Ok(type_table.string_type())
                        }
                        // `free` returns Void (the native `haxe_bytes_free` binding
                        // takes no return value). Without this arm the `_` fallback
                        // types the call as Dynamic, so the caller allocates a
                        // result register the callee never fills.
                        ("Bytes" | "rayzor_Bytes" | "haxe_io_Bytes", "free") => {
                            Ok(type_table.void_type())
                        }
                        _ => Ok(type_table.dynamic_type()),
                    }
                }
                _ => Ok(type_table.dynamic_type()),
            }
        } else {
            Ok(type_table.dynamic_type())
        }
    }

    pub(crate) fn lambda_body_return_hint(&self) -> Option<TypeId> {
        let tt = self.context.type_table.borrow();
        [
            self.expected_arg_type_stack.last().copied().flatten(),
            self.context.expected_return_type,
        ]
        .into_iter()
        .flatten()
        .find_map(|expected| {
            match tt
                .get(Self::resolve_alias_chain(&tt, expected))
                .map(|t| &t.kind)
            {
                Some(TypeKind::Function { return_type, .. }) => Some(*return_type),
                _ => None,
            }
        })
    }

    /// Nullable results and abstract conversions use the expected callback
    /// result. Dynamic results use the enclosing return declaration because
    /// generic formals can appear as Dynamic before inference.
    pub(crate) fn expected_lambda_return(&self, inferred: TypeId) -> TypeId {
        let tt = self.context.type_table.borrow();
        let unalias = |mut ty| {
            for _ in 0..16 {
                match tt.get(ty).map(|t| &t.kind) {
                    Some(TypeKind::TypeAlias { target_type, .. }) => ty = *target_type,
                    _ => break,
                }
            }
            ty
        };
        for expected in [
            self.expected_arg_type_stack.last().copied().flatten(),
            self.context.expected_return_type,
        ]
        .into_iter()
        .flatten()
        {
            let Some(TypeKind::Function { return_type, .. }) =
                tt.get(unalias(expected)).map(|t| &t.kind)
            else {
                continue;
            };
            if matches!(
                tt.get(unalias(inferred)).map(|t| &t.kind),
                Some(TypeKind::Dynamic)
            ) && matches!(
                tt.get(unalias(*return_type)).map(|t| &t.kind),
                Some(TypeKind::Int | TypeKind::Float | TypeKind::Bool | TypeKind::String)
            ) {
                return *return_type;
            }
            // `() -> 9999.0` where `Void->Dynamic` is expected returns a
            // Dynamic: the scalar or String is boxed where the caller reads a box.
            if matches!(
                tt.get(unalias(*return_type)).map(|t| &t.kind),
                Some(TypeKind::Dynamic)
            ) && matches!(
                tt.get(unalias(inferred)).map(|t| &t.kind),
                Some(TypeKind::Int | TypeKind::Float | TypeKind::Bool | TypeKind::String)
            ) {
                return *return_type;
            }
            if !matches!(
                tt.get(unalias(*return_type)).map(|t| &t.kind),
                Some(TypeKind::Dynamic | TypeKind::Void)
            ) && self.abstract_symbol_of(inferred).is_some_and(|symbol| {
                self.abstract_casts
                    .get(&symbol)
                    .is_some_and(|(_, targets)| {
                        targets.iter().any(|target| {
                            unalias(*target) == unalias(*return_type)
                                || tt.get(unalias(*target)).map(|t| &t.kind)
                                    == tt.get(unalias(*return_type)).map(|t| &t.kind)
                        })
                    })
            }) {
                return *return_type;
            }
            // An abstract the inferred value converts to by its `from` clause
            // (`Int->Single` over `x * 2.5`) is what the lambda returns.
            if self.abstract_symbol_of(*return_type).is_some_and(|symbol| {
                self.abstract_casts
                    .get(&symbol)
                    .is_some_and(|(sources, _)| {
                        sources.iter().any(|source| {
                            unalias(*source) == unalias(inferred)
                                || tt.get(unalias(*source)).map(|t| &t.kind)
                                    == tt.get(unalias(inferred)).map(|t| &t.kind)
                        })
                    })
            }) {
                return *return_type;
            }
            // A class returned where an interface is expected is that interface,
            // so the result is wrapped for the caller's dispatch.
            let interface_of = |ty: TypeId| match tt.get(unalias(ty)).map(|t| &t.kind) {
                Some(TypeKind::Optional { inner_type }) => tt.get(unalias(*inner_type)),
                _ => tt.get(unalias(ty)),
            };
            if matches!(
                interface_of(*return_type).map(|t| &t.kind),
                Some(TypeKind::Interface { .. })
            ) && matches!(
                interface_of(inferred).map(|t| &t.kind),
                Some(TypeKind::Class { .. })
            ) {
                return *return_type;
            }
            let Some(TypeKind::Optional { inner_type }) =
                tt.get(unalias(*return_type)).map(|t| &t.kind)
            else {
                continue;
            };
            // A nullable enum is a box as a nullable scalar is: a lambda returning
            // `cond ? Variant : null` returns the expected `Null<E>`.
            let inner = tt.get(unalias(*inner_type)).map(|t| &t.kind);
            if !matches!(
                inner,
                Some(TypeKind::Int | TypeKind::Float | TypeKind::Bool | TypeKind::Enum { .. })
            ) {
                continue;
            }
            let mut value = unalias(inferred);
            if let Some(TypeKind::Optional { inner_type }) = tt.get(value).map(|t| &t.kind) {
                value = unalias(*inner_type);
            }
            let value = tt.get(value).map(|t| &t.kind);
            if value == inner
                || matches!(value, Some(TypeKind::Dynamic))
                || matches!((value, inner), (Some(TypeKind::Int), Some(TypeKind::Float)))
            {
                return *return_type;
            }
        }
        let Some(expected) = self.context.expected_return_type else {
            return inferred;
        };
        let Some(TypeKind::Function { return_type, .. }) = tt.get(expected).map(|t| &t.kind) else {
            return inferred;
        };
        let expected_is_dynamic = matches!(
            tt.get(*return_type).map(|t| &t.kind),
            Some(TypeKind::Dynamic)
        );
        let inferred_is_concrete = matches!(
            tt.get(inferred).map(|t| &t.kind),
            Some(TypeKind::Int | TypeKind::Float | TypeKind::Bool | TypeKind::String)
        );
        if expected_is_dynamic && inferred_is_concrete {
            *return_type
        } else {
            inferred
        }
    }

    /// The nearest instantiated class shared by all branch types.
    fn common_branch_class(&self, types: &[TypeId]) -> Option<TypeId> {
        let chains: Vec<_> = types
            .iter()
            .map(|&ty| self.instantiated_class_chain(ty))
            .collect();
        chains.first()?.iter().copied().find(|&base| {
            chains
                .iter()
                .all(|chain| chain.iter().any(|&ty| self.same_type(ty, base)))
        })
    }

    /// The one function type differing function types of one arity all
    /// unify to, as haxe types an array of them: each parameter narrows to
    /// the class every other one's is or extends, the results meet at their
    /// common class. `None` when they are alike or do not meet.
    fn common_function_type(&self, types: &[TypeId]) -> Option<TypeId> {
        let sigs = {
            let tt = self.context.type_table.borrow();
            types
                .iter()
                .map(|&ty| match tt.get(ty).map(|t| &t.kind) {
                    Some(TypeKind::Function {
                        params,
                        return_type,
                        ..
                    }) => Some((params.clone(), *return_type)),
                    _ => None,
                })
                .collect::<Option<Vec<_>>>()?
        };
        let (first_params, _) = sigs.first()?;
        if sigs.iter().all(|sig| *sig == sigs[0])
            || sigs.iter().any(|(p, _)| p.len() != first_params.len())
        {
            return None;
        }
        // `narrow` is `wide` or a subclass: the class they share is `wide`'s own.
        let extends = |narrow: TypeId, wide: TypeId| {
            narrow == wide
                || self
                    .common_branch_class(&[narrow, wide])
                    .is_some_and(|shared| self.common_branch_class(&[wide]) == Some(shared))
        };
        let mut params = Vec::with_capacity(first_params.len());
        for i in 0..first_params.len() {
            let column: Vec<TypeId> = sigs.iter().map(|(p, _)| p[i]).collect();
            params.push(
                column
                    .iter()
                    .copied()
                    .find(|&c| column.iter().all(|&t| extends(c, t)))?,
            );
        }
        let results: Vec<TypeId> = sigs.iter().map(|(_, r)| *r).collect();
        let result = if results.iter().all(|&r| r == results[0]) {
            results[0]
        } else {
            self.common_branch_class(&results)?
        };
        Some(
            self.context
                .type_table
                .borrow_mut()
                .create_function_type(params, result),
        )
    }

    /// The type values of `branches` share: a `null` beside scalars of one type
    /// makes them `Null<T>`; objects meet at a class or structure, or at an
    /// interface when every branch is a class. `None` when nothing is found.
    fn join_branches(&self, branches: &[&TypedExpression]) -> Option<TypeId> {
        let values: Vec<&TypedExpression> = branches
            .iter()
            .copied()
            .filter(|e| !matches!(e.kind, TypedExpressionKind::Null))
            .collect();
        let had_null = values.len() != branches.len();
        // Only a macro probe types a `null` branch as `Null<T>`; compiled code
        // keeps the branches' own type.
        if had_null && self.macro_probe_depth == 0 {
            return None;
        }
        let types: Vec<TypeId> = values.iter().map(|e| e.expr_type).collect();
        let first = *types.first()?;
        let kinds: Vec<Option<TypeKind>> = {
            let tt = self.context.type_table.borrow();
            types
                .iter()
                .map(|&t| tt.get(t).map(|t| t.kind.clone()))
                .collect()
        };
        let scalar = |kind: &Option<TypeKind>| {
            matches!(kind, Some(TypeKind::Int | TypeKind::Float | TypeKind::Bool))
        };
        if had_null && kinds.iter().all(scalar) && types.iter().all(|&t| self.same_type(t, first)) {
            return self.nullable_slot(first);
        }
        let all_classes = kinds
            .iter()
            .all(|k| matches!(k, Some(TypeKind::Class { .. })));
        let joined = self.unify_min(&types).filter(|&ty| {
            match self.context.type_table.borrow().get(ty).map(|t| &t.kind) {
                Some(TypeKind::Class { .. } | TypeKind::Anonymous { .. }) => true,
                Some(TypeKind::Interface { .. }) => all_classes,
                _ => false,
            }
        });
        let joined = joined?;
        Some(if had_null {
            self.nullable_slot(joined).unwrap_or(joined)
        } else {
            joined
        })
    }

    /// The element type of a literal holding `values`: their common function
    /// type, else their `unify_min`, made `Null<T>` for a reference type when
    /// a `null` is among them.
    fn literal_slot_type<'e>(
        &self,
        values: impl Iterator<Item = &'e TypedExpression>,
    ) -> Option<TypeId> {
        let values: Vec<&TypedExpression> = values.collect();
        let types: Vec<TypeId> = values.iter().map(|e| e.expr_type).collect();
        let non_null: Vec<TypeId> = values
            .iter()
            .filter(|e| !matches!(e.kind, TypedExpressionKind::Null))
            .map(|e| e.expr_type)
            .collect();
        let unified = self.unify_min(&non_null).and_then(|ty| {
            if non_null.len() == values.len() {
                Some(ty)
            } else {
                self.nullable_slot(ty)
            }
        });
        self.common_function_type(&types).or(unified)
    }

    /// The type haxe's `unify_min` gives values of `types`: the most general
    /// of them when each of the others unifies with it; else, for object
    /// literals of one shape, that shape with each field unified; else the
    /// first class or interface of that type's hierarchy all of them unify
    /// with. `None` when nothing is found.
    pub(crate) fn unify_min(&self, types: &[TypeId]) -> Option<TypeId> {
        let mut most_general = *types.first()?;
        let mut conflict = false;
        for &ty in &types[1..] {
            if self.unifies_with(ty, most_general) {
                continue;
            }
            if self.unifies_with(most_general, ty) {
                most_general = ty;
                continue;
            }
            conflict = true;
            break;
        }
        if !conflict {
            return Some(most_general);
        }
        // Numbers of differing kinds (Int, Float, Single) meet at Float.
        let numeric = |ty: TypeId| {
            let ty = self.unalias(ty);
            let table = self.context.type_table.borrow();
            match table.get(ty).map(|t| &t.kind) {
                Some(TypeKind::Int | TypeKind::Float) => true,
                Some(TypeKind::Abstract { symbol_id, .. }) => self
                    .context
                    .symbol_table
                    .get_symbol(*symbol_id)
                    .is_some_and(|s| self.context.string_interner.get(s.name) == Some("Single")),
                _ => false,
            }
        };
        if types.iter().all(|&ty| numeric(ty)) {
            return Some(self.context.type_table.borrow().float_type());
        }
        if let Some(shape) = self.unify_min_fields(types) {
            return Some(shape);
        }
        self.base_types(most_general)
            .into_iter()
            .find(|&base| types.iter().all(|&ty| self.unifies_with(ty, base)))
    }

    /// Object literals with the same field names, each field unified.
    fn unify_min_fields(&self, types: &[TypeId]) -> Option<TypeId> {
        let shapes = types
            .iter()
            .map(|&ty| {
                let ty = self.unalias(ty);
                match self.context.type_table.borrow().get(ty).map(|t| &t.kind) {
                    Some(TypeKind::Anonymous { fields }) => Some(fields.clone()),
                    _ => None,
                }
            })
            .collect::<Option<Vec<_>>>()?;
        let first = shapes.first()?;
        let mut fields = Vec::with_capacity(first.len());
        for field in first {
            let column = shapes
                .iter()
                .map(|shape| {
                    (shape.len() == first.len())
                        .then(|| shape.iter().find(|f| f.name == field.name))
                        .flatten()
                        .map(|f| f.type_id)
                })
                .collect::<Option<Vec<_>>>()?;
            fields.push((field.name, self.unify_min(&column)?));
        }
        Some(type_resolution::create_anonymous_object_type(
            &self.context.type_table,
            fields,
        ))
    }

    /// Whether a value of `from` can be used as `to`, for `unify_min`.
    /// Classes extend or implement; structures match on the fields `to`
    /// names. A class instance is not taken as a structure: it is not laid out as
    /// one. Generic class ancestors retain their instantiated arguments.
    fn unifies_with(&self, from: TypeId, to: TypeId) -> bool {
        let (from, to) = (self.unalias(from), self.unalias(to));
        if from == to {
            return true;
        }
        let (from_kind, to_kind) = {
            let tt = self.context.type_table.borrow();
            match (tt.get(from), tt.get(to)) {
                (Some(f), Some(t)) => (f.kind.clone(), t.kind.clone()),
                _ => return false,
            }
        };
        if from_kind == to_kind {
            return true;
        }
        match (&from_kind, &to_kind) {
            (TypeKind::Dynamic, _) | (_, TypeKind::Dynamic) | (TypeKind::Int, TypeKind::Float) => {
                true
            }
            (TypeKind::Optional { inner_type: a }, TypeKind::Optional { inner_type: b }) => {
                self.unifies_with(*a, *b)
            }
            (_, TypeKind::Optional { inner_type }) => self.unifies_with(from, *inner_type),
            (TypeKind::Optional { inner_type }, _) => self.unifies_with(*inner_type, to),
            (TypeKind::Class { .. }, TypeKind::Class { .. }) => self
                .instantiated_class_chain(from)
                .into_iter()
                .any(|base| self.same_type(base, to)),
            (TypeKind::Class { symbol_id, .. }, TypeKind::Anonymous { fields }) => {
                self.class_has_fields(*symbol_id, fields)
            }
            (
                TypeKind::Class {
                    symbol_id: class,
                    type_args: class_args,
                }
                | TypeKind::Interface {
                    symbol_id: class,
                    type_args: class_args,
                },
                TypeKind::Interface {
                    symbol_id: interface,
                    type_args: interface_args,
                },
            ) => {
                class_args.is_empty()
                    && interface_args.is_empty()
                    && self.type_declares_interface(*class, *interface)
            }
            // Fields are read by name-sorted slot, so `to`'s fields must take
            // the same slots in `from`.
            (TypeKind::Anonymous { fields: have }, TypeKind::Anonymous { fields: want }) => {
                let sorted = |fields: &[AnonymousField]| {
                    let mut names: Vec<(&str, TypeId)> = fields
                        .iter()
                        .map(|f| {
                            let name = self.context.string_interner.get(f.name);
                            (name.unwrap_or_default(), f.type_id)
                        })
                        .collect();
                    names.sort_by(|a, b| a.0.cmp(&b.0));
                    names
                };
                let (have, want) = (sorted(have.as_slice()), sorted(want.as_slice()));
                want.len() <= have.len()
                    && want
                        .iter()
                        .zip(&have)
                        .all(|((wn, wt), (hn, ht))| wn == hn && self.same_type(*ht, *wt))
            }
            _ => false,
        }
    }

    fn is_identifier(name: &str) -> bool {
        let mut chars = name.chars();
        chars.next().is_some_and(|c| c == '_' || c.is_alphabetic())
            && chars.all(|c| c == '_' || c.is_alphanumeric())
    }

    /// Whether instances of `class` have every public field `fields` names, with its type.
    fn class_has_fields(&self, class: SymbolId, fields: &[AnonymousField]) -> bool {
        !fields.is_empty()
            && fields.iter().all(|want| {
                let Some(symbol) = self.lookup_data_field(class, want.name) else {
                    return false;
                };
                self.context
                    .symbol_table
                    .get_symbol(symbol)
                    .is_some_and(|field| {
                        field.visibility == crate::tast::symbols::Visibility::Public
                            && self.same_type(field.type_id, want.type_id)
                    })
            })
    }

    /// Whether two types are the same type: named types by declaration and
    /// (recursively) arguments, so equal arguments held under different type
    /// ids, such as a forward reference and the type it names, still match.
    pub(crate) fn same_type(&self, a: TypeId, b: TypeId) -> bool {
        self.same_type_at(a, b, 0)
    }

    fn same_type_at(&self, a: TypeId, b: TypeId, depth: usize) -> bool {
        let (a, b) = (self.unalias(a), self.unalias(b));
        if a == b {
            return true;
        }
        let tt = self.context.type_table.borrow();
        let (Some(left), Some(right)) = (tt.get(a).map(|t| &t.kind), tt.get(b).map(|t| &t.kind))
        else {
            return false;
        };
        if left == right {
            return true;
        }
        if depth > 16 {
            return false;
        }
        let arguments = |x: &[TypeId], y: &[TypeId]| {
            x.len() == y.len()
                && x.iter()
                    .zip(y)
                    .all(|(x, y)| self.same_type_at(*x, *y, depth + 1))
        };
        match (left, right) {
            (
                TypeKind::Class {
                    symbol_id: x,
                    type_args: p,
                },
                TypeKind::Class {
                    symbol_id: y,
                    type_args: q,
                },
            )
            | (
                TypeKind::Interface {
                    symbol_id: x,
                    type_args: p,
                },
                TypeKind::Interface {
                    symbol_id: y,
                    type_args: q,
                },
            )
            | (
                TypeKind::Enum {
                    symbol_id: x,
                    type_args: p,
                },
                TypeKind::Enum {
                    symbol_id: y,
                    type_args: q,
                },
            )
            | (
                TypeKind::Abstract {
                    symbol_id: x,
                    type_args: p,
                    ..
                },
                TypeKind::Abstract {
                    symbol_id: y,
                    type_args: q,
                    ..
                },
            ) => x == y && arguments(p, q),
            (
                TypeKind::GenericInstance {
                    base_type: x,
                    type_args: p,
                    ..
                },
                TypeKind::GenericInstance {
                    base_type: y,
                    type_args: q,
                    ..
                },
            ) => self.same_type_at(*x, *y, depth + 1) && arguments(p, q),
            (TypeKind::Array { element_type: x }, TypeKind::Array { element_type: y })
            | (TypeKind::Optional { inner_type: x }, TypeKind::Optional { inner_type: y }) => {
                self.same_type_at(*x, *y, depth + 1)
            }
            _ => false,
        }
    }

    /// `a ?? b` as Haxe types it: the operands' `unify_min`, out of `Null`
    /// unless `b` is itself `Null<T>`; a `b` that never completes leaves `a`'s
    /// type out of `Null`. A `Dynamic` or untyped `b` keeps `a`'s type, as
    /// does a result other than a basic type, `String`, class, array or
    /// structure: an interface or abstract is laid out apart from its operands.
    fn null_coal_type(&self, left: &TypedExpression, right: &TypedExpression) -> TypeId {
        let lt = left.expr_type;
        let (li, right_kind) = {
            let tt = self.context.type_table.borrow();
            let li = match tt.get(self.unalias(lt)).map(|t| &t.kind) {
                Some(TypeKind::Optional { inner_type }) => *inner_type,
                _ => lt,
            };
            let right_kind = tt
                .get(self.unalias(right.expr_type))
                .map(|t| t.kind.clone());
            (li, right_kind)
        };
        let out_of_null = |ty: TypeId| {
            let ty = self.unalias(ty);
            let tt = self.context.type_table.borrow();
            let inner = match tt.get(ty).map(|t| &t.kind) {
                Some(TypeKind::Optional { inner_type }) => self.unalias(*inner_type),
                _ => ty,
            };
            let plain = matches!(
                tt.get(inner).map(|t| &t.kind),
                Some(
                    TypeKind::Int
                        | TypeKind::Float
                        | TypeKind::Bool
                        | TypeKind::String
                        | TypeKind::Class { .. }
                        | TypeKind::Array { .. }
                        | TypeKind::Anonymous { .. }
                )
            );
            plain.then_some(inner)
        };
        if matches!(
            right.kind,
            TypedExpressionKind::Throw { .. }
                | TypedExpressionKind::Return { .. }
                | TypedExpressionKind::Break
                | TypedExpressionKind::Continue
        ) {
            return out_of_null(li).unwrap_or(lt);
        }
        if matches!(right.kind, TypedExpressionKind::Null)
            || matches!(
                right_kind,
                None | Some(
                    TypeKind::Optional { .. }
                        | TypeKind::Dynamic
                        | TypeKind::Unknown
                        | TypeKind::Void
                        | TypeKind::TypeParameter { .. }
                )
            )
        {
            return lt;
        }
        self.unify_min(&[lt, right.expr_type])
            .and_then(out_of_null)
            .unwrap_or(lt)
    }

    fn unalias(&self, mut ty: TypeId) -> TypeId {
        let tt = self.context.type_table.borrow();
        for _ in 0..16 {
            match tt.get(ty).map(|t| &t.kind) {
                Some(TypeKind::TypeAlias { target_type, .. }) => ty = *target_type,
                _ => break,
            }
        }
        ty
    }

    /// `class` and its ancestors, nearest first.
    fn class_chain(&self, class: SymbolId) -> Vec<SymbolId> {
        let mut chain = vec![class];
        while let Some(parent) = chain.last().and_then(|c| self.parent_class_symbol(*c)) {
            if chain.contains(&parent) {
                break;
            }
            chain.push(parent);
        }
        chain
    }

    /// Instantiated ancestors, nearest first, with parameters bound at each step.
    fn instantiated_class_chain(&self, ty: TypeId) -> Vec<TypeId> {
        let mut chain = Vec::new();
        let mut visited = std::collections::BTreeSet::new();
        let mut current = self.unalias(ty);
        loop {
            let symbol = match self
                .context
                .type_table
                .borrow()
                .get(current)
                .map(|ty| &ty.kind)
            {
                Some(TypeKind::Class { symbol_id, .. }) => *symbol_id,
                _ => break,
            };
            if !visited.insert(symbol) {
                break;
            }
            chain.push(current);
            let parent = self
                .context
                .symbol_table
                .get_class_super_type(symbol)
                .or_else(|| {
                    self.parent_class_symbol(symbol)
                        .and_then(|parent| self.context.symbol_table.get_symbol(parent))
                        .map(|parent| parent.type_id)
                });
            let Some(parent) = parent else { break };
            current = self.unalias(self.substitute_receiver_type(parent, current));
        }
        chain
    }

    /// Classes followed by interfaces in Haxe's `unify_min` order.
    fn base_types(&self, ty: TypeId) -> Vec<TypeId> {
        let (symbol, is_interface) = match self
            .context
            .type_table
            .borrow()
            .get(self.unalias(ty))
            .map(|t| &t.kind)
        {
            Some(TypeKind::Class { symbol_id, .. }) => (*symbol_id, false),
            Some(TypeKind::Interface { symbol_id, .. }) => (*symbol_id, true),
            _ => return Vec::new(),
        };
        let mut bases = self.instantiated_class_chain(ty);
        let mut interfaces = Vec::new();
        if is_interface {
            self.push_interface(symbol, &mut interfaces);
        }
        for &class in self.class_chain(symbol).iter().rev() {
            for interface in self.direct_interfaces(class).into_iter().rev() {
                self.push_interface(interface, &mut interfaces);
            }
        }
        bases.extend(interfaces.into_iter().filter_map(|symbol| {
            let ty = self.context.symbol_table.get_symbol(symbol)?.type_id;
            let plain = match self.context.type_table.borrow().get(ty).map(|t| &t.kind) {
                Some(TypeKind::Interface {
                    symbol_id,
                    type_args,
                }) => *symbol_id == symbol && type_args.is_empty(),
                _ => false,
            };
            plain.then_some(ty)
        }));
        bases
    }

    fn push_interface(&self, interface: SymbolId, out: &mut Vec<SymbolId>) {
        if out.contains(&interface) {
            return;
        }
        out.push(interface);
        for parent in self.direct_interfaces(interface).into_iter().rev() {
            self.push_interface(parent, out);
        }
    }

    /// The interfaces a class implements, or an interface extends, directly.
    fn direct_interfaces(&self, symbol: SymbolId) -> Vec<SymbolId> {
        let Some(index) = &self.static_sig_index else {
            return Vec::new();
        };
        let interner = &self.context.string_interner;
        let Some(name) = self
            .context
            .symbol_table
            .get_symbol(symbol)
            .and_then(|s| interner.get(s.qualified_name.unwrap_or(s.name)))
            .map(str::to_owned)
        else {
            return Vec::new();
        };
        let names = index.borrow_mut().interfaces_of(&name);
        names
            .iter()
            .filter_map(|name| {
                self.context
                    .symbol_table
                    .all_symbols()
                    .find(|s| {
                        s.kind == crate::tast::SymbolKind::Interface
                            && interner.get(s.qualified_name.unwrap_or(s.name))
                                == Some(name.as_str())
                    })
                    .map(|s| s.id)
            })
            .collect()
    }

    /// `Null<ty>` for an array slot of a reference, which `Null` leaves as
    /// it is; `None` for any other type.
    fn nullable_slot(&self, ty: TypeId) -> Option<TypeId> {
        let wraps = matches!(
            self.context.type_table.borrow().get(ty).map(|t| &t.kind),
            Some(
                TypeKind::Class { .. }
                    | TypeKind::Interface { .. }
                    | TypeKind::Int
                    | TypeKind::Float
                    | TypeKind::Bool
            )
        );
        wraps.then(|| {
            self.context
                .type_table
                .borrow_mut()
                .create_optional_type(ty)
        })
    }

    /// The value a statement used as a block's result carries: an expression
    /// statement's type, or a block's last statement's. None for Void.
    fn statement_value_type(&self, stmt: &TypedStatement) -> Option<TypeId> {
        let ty = match stmt {
            TypedStatement::Expression { expression, .. } => expression.expr_type,
            TypedStatement::Block { statements, .. } => {
                return statements.last().and_then(|s| self.statement_value_type(s));
            }
            _ => return None,
        };
        let concrete = !matches!(
            self.context.type_table.borrow().get(ty).map(|t| &t.kind),
            None | Some(TypeKind::Void) | Some(TypeKind::Unknown)
        );
        concrete.then_some(ty)
    }

    pub(crate) fn infer_return_type_from_body(&self, body: &[TypedStatement]) -> TypeId {
        // The first return site is not necessarily the informative one:
        // `if (l.length == 1) return l.first(); return OpBlock(l);` returns
        // `Null<T>` with T still the formal at the first site and the enum at
        // the second. Prefer a site whose type says something.
        let mut first: Option<TypeId> = None;
        for stmt in body {
            let Some(return_type) = self.find_return_type_in_statement(stmt) else {
                continue;
            };
            if first.is_none() {
                first = Some(return_type);
            }
            if self.return_type_is_informative(return_type) {
                return return_type;
            }
        }
        // No informative site: the first one, or void if there was none.
        first.unwrap_or_else(|| self.context.type_table.borrow().void_type())
    }

    /// A return type naming a concrete type, as opposed to an unbound type
    /// parameter (bare or under `Null`), Dynamic or Unknown.
    fn return_type_is_informative(&self, ty: TypeId) -> bool {
        use crate::tast::core::TypeKind;
        let tt = self.context.type_table.borrow();
        let mut cur = ty;
        for _ in 0..4 {
            match tt.get(cur).map(|t| &t.kind) {
                Some(TypeKind::Optional { inner_type }) => cur = *inner_type,
                Some(TypeKind::TypeParameter { .. })
                | Some(TypeKind::Dynamic)
                | Some(TypeKind::Unknown)
                | None => return false,
                _ => return true,
            }
        }
        true
    }
}
