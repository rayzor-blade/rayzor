//! Unary and binary operators.

use super::*;
use crate::ir::drop_analysis::{DropBehavior, DropPointAnalyzer, DropPoints};
use crate::ir::hir::*;
use crate::ir::{
    BinaryOp, CallingConvention, CompareOp, EnvironmentLayout, FunctionKind,
    FunctionSignatureBuilder, IrBasicBlock, IrBlockId, IrBuilder, IrEnumVariant, IrField,
    IrFunction, IrFunctionId, IrFunctionSignature, IrGlobal, IrGlobalId, IrId, IrInstruction,
    IrLocal, IrModule, IrParameter, IrPhiNode, IrSourceLocation, IrTerminator, IrType, IrTypeDef,
    IrTypeDefId, IrTypeDefinition, IrValue, Linkage, UnaryOp,
};
use crate::stdlib::{IrTypeDescriptor, MethodSignature, StdlibMapping};
use crate::tast::symbols::SymbolFlags;
use crate::tast::{
    InternedString, SourceLocation, StringInterner, SymbolId, SymbolTable, TypeId, TypeKind,
    TypeTable,
};
use log::{debug, trace, warn};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

impl<'a> HirToMirContext<'a> {
    fn emit_dynamic_arithmetic(
        &mut self,
        code: i32,
        lhs: IrId,
        lhs_ty: TypeId,
        rhs: IrId,
        rhs_ty: TypeId,
    ) -> Option<IrId> {
        let ptr = IrType::Ptr(Box::new(IrType::U8));
        let operand = |ctx: &mut Self, value, ty| {
            let reg_ty = ctx.builder.get_register_type(value)?;
            let boxed = if let Some(boxed) = ctx.box_primitive_to_dynamic(value, reg_ty) {
                ctx.boxed_value_regs.insert(boxed);
                boxed
            } else {
                ctx.maybe_box_value(
                    value,
                    ctx.resolve_storage_type(ty),
                    ctx.type_table.dynamic_type(),
                )?
            };
            ctx.coerce_reg_to(boxed, &ptr)
        };
        let lhs = operand(self, lhs, lhs_ty)?;
        let rhs = operand(self, rhs, rhs_ty)?;
        let function = self.get_or_register_extern_function(
            "haxe_dynamic_arith",
            vec![IrType::I32, ptr.clone(), ptr.clone()],
            ptr.clone(),
        );
        let code = self.builder.build_const(IrValue::I32(code))?;
        let result = self
            .builder
            .build_call_direct(function, vec![code, lhs, rhs], ptr)?;
        self.boxed_value_regs.insert(result);
        Some(result)
    }

    /// The stepped scalar written back where `opened` came from: a `NullInt`
    /// sign-extends, a box re-boxes.
    fn close_nullable_scalar(&mut self, opened: IrId, value: IrId) -> Option<IrId> {
        if self.builder.get_register_type(opened) == Some(IrType::NullInt) {
            return self.to_null_int(value);
        }
        self.box_scalar_register(value)
    }

    /// `x + 1` or `x - 1` for `++`/`--`; a Dynamic operand is a box or a raw
    /// slot, so it steps through the runtime's Dynamic arithmetic.
    fn step_value(&mut self, old: IrId, operand_ty: TypeId, increment: bool) -> Option<IrId> {
        let one = self.builder.build_const(IrValue::I32(1))?;
        let is_dynamic = matches!(
            self.type_table.get(operand_ty).map(|t| &t.kind),
            Some(TypeKind::Dynamic)
        );
        if !is_dynamic {
            let op = if increment {
                BinaryOp::Add
            } else {
                BinaryOp::Sub
            };
            return self.builder.build_binop(op, old, one);
        }
        let ptr_u8 = IrType::Ptr(Box::new(IrType::U8));
        let as_ptr = |slf: &mut Self, reg: IrId| -> Option<IrId> {
            match slf.builder.get_register_type(reg) {
                Some(IrType::Ptr(inner)) if *inner == IrType::U8 => Some(reg),
                Some(other) => slf.builder.build_cast(reg, other, ptr_u8.clone()),
                None => Some(reg),
            }
        };
        let lhs = as_ptr(self, old)?;
        let boxed_one = self.box_scalar_register(one)?;
        let rhs = as_ptr(self, boxed_one)?;
        let f = self.get_or_register_extern_function(
            "haxe_dynamic_arith",
            vec![IrType::I32, ptr_u8.clone(), ptr_u8.clone()],
            ptr_u8.clone(),
        );
        let code = self
            .builder
            .build_const(IrValue::I32(if increment { 0 } else { 1 }))?;
        let out = self
            .builder
            .build_call_direct(f, vec![code, lhs, rhs], ptr_u8)?;
        self.boxed_value_regs.insert(out);
        Some(out)
    }

    pub(crate) fn lower_unary(&mut self, expr: &HirExpr) -> Option<IrId> {
        let HirExprKind::Unary { op, operand } = &expr.kind else {
            unreachable!("lower_unary on a non-Unary expression")
        };
        match op {
            HirUnaryOp::PostIncr
            | HirUnaryOp::PreIncr
            | HirUnaryOp::PostDecr
            | HirUnaryOp::PreDecr => {
                let is_increment = matches!(op, HirUnaryOp::PostIncr | HirUnaryOp::PreIncr);

                // `a[i]++` reads and writes the same element, so the receiver and
                // the index are lowered once here and both halves reuse them. The
                // `HirLValue` entry points lower each of them again per access,
                // which would evaluate `i` in `a[i()]++` more than once. Without
                // this the store is dropped entirely and the increment does
                // nothing, silently, on arrays and maps alike.
                // `load_index_with_regs` picks the read that matches the
                // receiver — a Map through its get, an array by indexing its
                // data pointer — and `store_index_with_regs` writes the value
                // back the same way, so the two halves agree on the element.
                //
                // A Map element travels back through the map's set as a 64-bit
                // slot, so a Map takes this path only when its value type is a
                // number: adding one to a String or an object handle would put
                // a pointer into the map that no longer addresses the value.
                // Any other value type falls through to the generic tail below,
                // which reads the element and leaves it alone.
                let map_value_is_numeric = match &operand.kind {
                    HirExprKind::Index { object, .. } => match self.map_index_info(object.ty) {
                        Some((_, _, value_ty)) => {
                            let value_ir = self.convert_type(value_ty);
                            value_ir.is_integer() || value_ir.is_float()
                        }
                        None => true,
                    },
                    _ => true,
                };
                if let (true, HirExprKind::Index { object, index }) =
                    (map_value_is_numeric, &operand.kind)
                {
                    let obj_reg = self.lower_expression(object)?;
                    let idx_reg = self.lower_index_operand(object.ty, index)?;
                    let loaded =
                        self.load_index_with_regs(obj_reg, idx_reg, object.ty, Some(operand.ty))?;
                    // A `Null<scalar>` element is a box: open it, count, close it.
                    let opened = self.open_nullable_scalar(loaded, operand.ty);
                    let old_value = opened.unwrap_or(loaded);
                    let new_value = self.step_value(old_value, operand.ty, is_increment)?;
                    let (old_value, new_value, stored) = if opened.is_some() {
                        let stored = self.close_nullable_scalar(loaded, new_value)?;
                        (loaded, stored, stored)
                    } else {
                        (old_value, new_value, new_value)
                    };
                    let result_type = self.convert_type(expr.ty);
                    let src_loc = self.convert_source_location(&expr.source_location);
                    if let Some(func) = self.builder.current_function_mut() {
                        func.locals.insert(
                            new_value,
                            crate::ir::IrLocal {
                                name: format!("_incr{}", new_value.0),
                                ty: result_type,
                                mutable: false,
                                source_location: src_loc,
                                allocation: crate::ir::AllocationHint::Stack,
                            },
                        );
                    }
                    self.store_index_with_regs(obj_reg, idx_reg, object.ty, stored);
                    return Some(match op {
                        HirUnaryOp::PostIncr | HirUnaryOp::PostDecr => old_value,
                        _ => new_value,
                    });
                }

                // `o.n++` reads and writes the same field, so the receiver is
                // lowered once here and both halves take that register: through
                // the plain read and then the lvalue write it is evaluated
                // twice, and `get().n++` calls `get` twice. The write also has
                // to reach every receiver an assignment reaches -- an anonymous
                // structure, a Dynamic, a `@:cstruct`, a property setter, a
                // static -- which a GEP-and-store covers only for a class
                // instance, so on every other receiver the increment was
                // silently dropped.
                // An enum-variant access (`Color.Red`) is also a Field, but its
                // object is the enum TYPE rather than a value:
                // `lower_field_expr` answers it from the variant table before a
                // receiver exists, so it has none to share and stays on the
                // plain path.
                let field_receiver_is_enum_type = match &operand.kind {
                    HirExprKind::Field { object, .. } => match &object.kind {
                        HirExprKind::Variable { symbol, .. } => self
                            .symbol_table
                            .get_symbol(*symbol)
                            .map(|s| s.kind == crate::tast::SymbolKind::Enum)
                            .unwrap_or(false),
                        _ => false,
                    },
                    _ => false,
                };
                if let (false, HirExprKind::Field { object, field }) =
                    (field_receiver_is_enum_type, &operand.kind)
                {
                    let obj_reg = self.lower_expression(object)?;
                    let loaded = self.lower_field_expr_with_receiver(operand, obj_reg)?;
                    let opened = self.open_nullable_scalar(loaded, operand.ty);
                    let old_value = opened.unwrap_or(loaded);
                    let new_value = self.step_value(old_value, operand.ty, is_increment)?;
                    let (old_value, new_value, stored) = if opened.is_some() {
                        let stored = self.close_nullable_scalar(loaded, new_value)?;
                        (loaded, stored, stored)
                    } else {
                        (old_value, new_value, new_value)
                    };
                    let result_type = self.convert_type(expr.ty);
                    let src_loc = self.convert_source_location(&expr.source_location);
                    if let Some(func) = self.builder.current_function_mut() {
                        func.locals.insert(
                            new_value,
                            crate::ir::IrLocal {
                                name: format!("_incr{}", new_value.0),
                                ty: result_type,
                                mutable: false,
                                source_location: src_loc,
                                allocation: crate::ir::AllocationHint::Stack,
                            },
                        );
                    }
                    let result = self.store_field_with_regs(obj_reg, object, field, stored)?;
                    return Some(match op {
                        HirUnaryOp::PostIncr | HirUnaryOp::PostDecr => old_value,
                        _ => result,
                    });
                }

                let loaded = self.lower_expression(operand)?;
                let opened = self.open_nullable_scalar(loaded, operand.ty);
                let old_value = opened.unwrap_or(loaded);
                let new_value = self.step_value(old_value, operand.ty, is_increment)?;
                let (old_value, new_value) = if opened.is_some() {
                    (loaded, self.close_nullable_scalar(loaded, new_value)?)
                } else {
                    (old_value, new_value)
                };

                let result_type = self.convert_type(expr.ty);
                let src_loc = self.convert_source_location(&expr.source_location);
                if let Some(func) = self.builder.current_function_mut() {
                    func.locals.insert(
                        new_value,
                        crate::ir::IrLocal {
                            name: format!("_incr{}", new_value.0),
                            ty: result_type.clone(),
                            mutable: false,
                            source_location: src_loc.clone(),
                            allocation: crate::ir::AllocationHint::Stack,
                        },
                    );
                }

                let mut assigned_value = new_value;
                match &operand.kind {
                    HirExprKind::This => {
                        self.symbol_map.insert(SymbolId::from_raw(0), new_value);
                    }
                    HirExprKind::Variable { symbol, .. } => {
                        // A bare static field lives in GLOBAL storage, not an
                        // SSA local, so the write must go through the global.
                        if let Some(setter) = self.static_property_accessor(*symbol, false) {
                            assigned_value = self.builder.build_call_direct(
                                setter,
                                vec![new_value],
                                result_type.clone(),
                            )?;
                        } else if let Some(global_id) = self.static_global_for(*symbol) {
                            self.builder.build_store_global(global_id, new_value);
                        } else if let Some(&cell) = self.capture_cells.get(symbol) {
                            self.store_capture_cell(cell, new_value);
                            self.symbol_map.insert(*symbol, new_value);
                        } else {
                            // If we're inside a lambda with captured variables, also store back to environment
                            if let Some(ref env_layout) = self.current_env_layout {
                                if env_layout.find_field(*symbol).is_some() {
                                    let env_ptr = IrId::new(0); // First parameter in lambda is environment pointer
                                    env_layout.store_field(
                                        &mut self.builder,
                                        env_ptr,
                                        *symbol,
                                        new_value,
                                    );
                                }
                            }

                            self.symbol_map.insert(*symbol, new_value);
                        }
                    }
                    _ => {}
                }

                let result_reg = match op {
                    HirUnaryOp::PostIncr | HirUnaryOp::PostDecr => old_value,
                    HirUnaryOp::PreIncr | HirUnaryOp::PreDecr => assigned_value,
                    _ => unreachable!(),
                };

                Some(result_reg)
            }
            _ => {
                let mut operand_reg = self.lower_expression(operand)?;
                if matches!(op, HirUnaryOp::Neg | HirUnaryOp::BitNot) {
                    operand_reg = self
                        .open_nullable_scalar(operand_reg, self.resolve_through_aliases(operand.ty))
                        .unwrap_or(operand_reg);
                }
                if matches!(op, HirUnaryOp::BitNot)
                    && matches!(
                        self.builder.get_register_type(operand_reg),
                        Some(IrType::Ptr(_))
                    )
                    && matches!(
                        self.type_table
                            .get(self.resolve_through_aliases(operand.ty))
                            .map(|t| &t.kind),
                        Some(TypeKind::Dynamic)
                    )
                {
                    let unbox = self.get_or_register_extern_function(
                        "haxe_coerce_dynamic_to_int",
                        vec![IrType::Ptr(Box::new(IrType::U8))],
                        IrType::I64,
                    );
                    let raw =
                        self.builder
                            .build_call_direct(unbox, vec![operand_reg], IrType::I64)?;
                    operand_reg = self.builder.build_cast(raw, IrType::I64, IrType::I32)?;
                }
                if matches!(op, HirUnaryOp::Not) {
                    operand_reg = self.truth_of(operand_reg, operand.ty)?;
                }
                // `-x` on a Dynamic value negates the number in its box.
                if matches!(op, HirUnaryOp::Neg)
                    && matches!(
                        self.builder.get_register_type(operand_reg),
                        Some(IrType::Ptr(_))
                    )
                {
                    let ptr_u8 = IrType::Ptr(Box::new(IrType::U8));
                    let zero = self.builder.build_const(IrValue::I32(0))?;
                    let boxed_zero = self.box_scalar_register(zero)?;
                    let operand_ptr = match self.builder.get_register_type(operand_reg) {
                        Some(IrType::Ptr(inner)) if *inner == IrType::U8 => operand_reg,
                        Some(other) => {
                            self.builder
                                .build_cast(operand_reg, other, ptr_u8.clone())?
                        }
                        None => operand_reg,
                    };
                    let f = self.get_or_register_extern_function(
                        "haxe_dynamic_arith",
                        vec![IrType::I32, ptr_u8.clone(), ptr_u8.clone()],
                        ptr_u8.clone(),
                    );
                    let sub = self.builder.build_const(IrValue::I32(1))?;
                    let out = self.builder.build_call_direct(
                        f,
                        vec![sub, boxed_zero, operand_ptr],
                        ptr_u8,
                    )?;
                    self.boxed_value_regs.insert(out);
                    let dynamic_ty = self.type_table.dynamic_type();
                    return self.maybe_unbox_value(out, dynamic_ty, expr.ty);
                }
                let result_type = self.convert_type(expr.ty);
                if matches!(op, HirUnaryOp::Neg) && result_type.is_float() {
                    let operand_type = self
                        .builder
                        .get_register_type(operand_reg)
                        .unwrap_or_else(|| self.convert_type(operand.ty));
                    if operand_type != result_type {
                        operand_reg =
                            self.builder
                                .build_cast(operand_reg, operand_type, result_type)?;
                    }
                }
                let result_reg = self
                    .builder
                    .build_unop(self.convert_unary_op(*op), operand_reg)?;

                // Register the result with its type so Cranelift can find it
                let result_type = self.convert_type(expr.ty);
                let src_loc = self.convert_source_location(&expr.source_location);
                if let Some(func) = self.builder.current_function_mut() {
                    func.locals.insert(
                        result_reg,
                        crate::ir::IrLocal {
                            name: format!("_temp{}", result_reg.0),
                            ty: result_type,
                            mutable: false,
                            source_location: src_loc,
                            allocation: crate::ir::AllocationHint::Stack,
                        },
                    );
                }

                Some(result_reg)
            }
        }
    }

    pub(crate) fn lower_binary(&mut self, expr: &HirExpr) -> Option<IrId> {
        let HirExprKind::Binary { op, lhs, rhs } = &expr.kind else {
            unreachable!("lower_binary on a non-Binary expression")
        };
        match op {
            HirBinaryOp::And => return self.lower_logical_and(lhs, rhs),
            HirBinaryOp::Or => return self.lower_logical_or(lhs, rhs),
            HirBinaryOp::NullCoalesce => return self.lower_null_coalesce(lhs, rhs, expr.ty),
            _ => {}
        }

        if matches!(
            op,
            HirBinaryOp::BitAnd
                | HirBinaryOp::BitOr
                | HirBinaryOp::BitXor
                | HirBinaryOp::Shl
                | HirBinaryOp::Shr
                | HirBinaryOp::Ushr
        ) && [lhs, rhs].iter().any(|operand| {
            matches!(
                self.type_table
                    .get(self.resolve_through_aliases(operand.ty))
                    .map(|t| &t.kind),
                Some(TypeKind::Dynamic)
            )
        }) {
            let mut integer_operand = |operand: &HirExpr| {
                let reg = self.lower_expression(operand)?;
                let ty = self.resolve_through_aliases(operand.ty);
                let reg =
                    if matches!(
                        self.type_table.get(ty).map(|t| &t.kind),
                        Some(TypeKind::Dynamic)
                    ) && matches!(self.builder.get_register_type(reg), Some(IrType::Ptr(_)))
                    {
                        let unbox = self.get_or_register_extern_function(
                            "haxe_coerce_dynamic_to_int",
                            vec![IrType::Ptr(Box::new(IrType::U8))],
                            IrType::I64,
                        );
                        self.builder
                            .build_call_direct(unbox, vec![reg], IrType::I64)?
                    } else {
                        self.open_nullable_scalar(reg, ty).unwrap_or(reg)
                    };
                self.coerce_reg_to(reg, &IrType::I32)
            };
            let lhs = integer_operand(lhs)?;
            let rhs = integer_operand(rhs)?;
            let MirBinaryOp::Binary(op) = self.convert_binary_op_to_mir(*op) else {
                unreachable!()
            };
            return self.builder.build_binop(op, lhs, rhs);
        }

        // Special handling for string concatenation with +
        if matches!(op, HirBinaryOp::Add) {
            let lhs_type_raw = self.convert_type(lhs.ty);
            let rhs_type_raw = self.convert_type(rhs.ty);

            // Override types with resolved IR types for pattern-bound variables
            let lhs_type = self.resolve_expr_ir_type(lhs, lhs_type_raw);
            let rhs_type = self.resolve_expr_ir_type(rhs, rhs_type_raw);

            let lhs_is_string = matches!(&lhs_type, IrType::String)
                || matches!(&lhs_type, IrType::Ptr(inner) if matches!(inner.as_ref(), IrType::String));
            let rhs_is_string = matches!(&rhs_type, IrType::String)
                || matches!(&rhs_type, IrType::Ptr(inner) if matches!(inner.as_ref(), IrType::String));

            // String concat chain detection: `prev + x` where `prev` is itself a
            // Binary Add producing a string. The HIR type may erase to Dynamic, so we
            // recursively inspect the LHS to detect string concat chains.
            fn is_string_concat_chain(expr: &HirExpr) -> bool {
                if let HirExprKind::Binary {
                    op: HirBinaryOp::Add,
                    lhs,
                    rhs,
                } = &expr.kind
                {
                    if matches!(&lhs.kind, HirExprKind::Literal(HirLiteral::String(_)))
                        || matches!(&rhs.kind, HirExprKind::Literal(HirLiteral::String(_)))
                    {
                        return true;
                    }
                    return is_string_concat_chain(lhs) || is_string_concat_chain(rhs);
                }
                false
            }
            let lhs_is_string = lhs_is_string || is_string_concat_chain(lhs);
            let rhs_is_string = rhs_is_string || is_string_concat_chain(rhs);

            if lhs_is_string || rhs_is_string {
                let lhs_reg = self.lower_expression(lhs)?;
                let rhs_reg = self.lower_expression(rhs)?;

                // Use MIR register types (from runtime mapping) instead of HIR types,
                // which may be unresolved generics (e.g. Ptr(Void) for Vec<Int>.length())
                let lhs_mir_type = self
                    .builder
                    .get_register_type(lhs_reg)
                    .unwrap_or(lhs_type.clone());
                let rhs_mir_type = self
                    .builder
                    .get_register_type(rhs_reg)
                    .unwrap_or(rhs_type.clone());

                let lhs_is_string_mir = matches!(&lhs_mir_type, IrType::String)
                    || matches!(&lhs_mir_type, IrType::Ptr(inner) if matches!(inner.as_ref(), IrType::String))
                    // Defensive: if HIR type says String but MIR register is Ptr(Void)
                    // (e.g. extern/stdlib string returns), trust the HIR type
                    || (lhs_is_string && matches!(&lhs_mir_type, IrType::Ptr(inner) if matches!(inner.as_ref(), IrType::Void)));
                let rhs_is_string_mir = matches!(&rhs_mir_type, IrType::String)
                    || matches!(&rhs_mir_type, IrType::Ptr(inner) if matches!(inner.as_ref(), IrType::String))
                    || (rhs_is_string
                        && matches!(&rhs_mir_type, IrType::Ptr(inner) if matches!(inner.as_ref(), IrType::Void)));

                // An abstract converts through its own `@:to String` or
                // `toString` even when its value is already a String.
                let lhs_converted = self
                    .abstract_to_string(lhs_reg, lhs.ty)
                    .or_else(|| self.try_call_abstract_tostring(lhs_reg, lhs.ty));
                let lhs_str_val = if let Some(converted) = lhs_converted {
                    converted
                } else if !lhs_is_string_mir {
                    if self.expr_is_value_type_expr(lhs) {
                        self.convert_value_type_to_string(lhs_reg)?
                    } else if let Some(reg) =
                        self.try_call_tostring(lhs_reg, self.resolve_expr_type_id(lhs))?
                    {
                        reg
                    } else {
                        self.convert_to_string_with_hint(lhs_reg, &lhs_mir_type, Some(lhs.ty))?
                    }
                } else {
                    lhs_reg
                };

                // An abstract converts through its own `@:to String` or
                // `toString` even when its value is already a String.
                let rhs_converted = self
                    .abstract_to_string(rhs_reg, rhs.ty)
                    .or_else(|| self.try_call_abstract_tostring(rhs_reg, rhs.ty));
                let rhs_str_val = if let Some(converted) = rhs_converted {
                    converted
                } else if !rhs_is_string_mir {
                    if self.expr_is_value_type_expr(rhs) {
                        self.convert_value_type_to_string(rhs_reg)?
                    } else if let Some(reg) =
                        self.try_call_tostring(rhs_reg, self.resolve_expr_type_id(rhs))?
                    {
                        reg
                    } else {
                        self.convert_to_string_with_hint(rhs_reg, &rhs_mir_type, Some(rhs.ty))?
                    }
                } else {
                    rhs_reg
                };

                // String values are already *HaxeString (both literals and the
                // conversion helpers return pointers), which is what
                // string_concat expects, so pass them through unwrapped.
                let string_ptr_ty = IrType::Ptr(Box::new(IrType::String));
                let concat_func_id = self.register_stdlib_mir_forward_ref(
                    "string_concat",
                    vec![string_ptr_ty.clone(), string_ptr_ty.clone()],
                    string_ptr_ty.clone(),
                );

                return self.builder.build_call_direct(
                    concat_func_id,
                    vec![lhs_str_val, rhs_str_val],
                    string_ptr_ty,
                );
            }
        }

        // Interface values are fat pointers `[obj][slots..]`, a fresh one per
        // conversion: they compare by the object they wrap.
        let is_null_literal = |e: &HirExpr| matches!(&e.kind, HirExprKind::Null);
        if matches!(op, HirBinaryOp::Eq | HirBinaryOp::Ne)
            && !is_null_literal(lhs)
            && !is_null_literal(rhs)
            && (self.is_interface_value_type(lhs.ty) || self.is_interface_value_type(rhs.ty))
        {
            let lhs_reg = self.lower_expression(lhs)?;
            let rhs_reg = self.lower_expression(rhs)?;
            let ptr_u8 = IrType::Ptr(Box::new(IrType::U8));
            let identity = self.get_or_register_extern_function(
                "haxe_iface_identity",
                vec![ptr_u8.clone()],
                ptr_u8.clone(),
            );
            let mut sides = [lhs_reg, rhs_reg];
            for (side, ty) in sides.iter_mut().zip([lhs.ty, rhs.ty]) {
                *side = self.coerce_reg_to(*side, &ptr_u8)?;
                if self.is_interface_value_type(ty) {
                    *side =
                        self.builder
                            .build_call_direct(identity, vec![*side], ptr_u8.clone())?;
                }
            }
            let cmp_op = if matches!(op, HirBinaryOp::Eq) {
                CompareOp::Eq
            } else {
                CompareOp::Ne
            };
            return self.builder.build_cmp(cmp_op, sides[0], sides[1]);
        }

        // Two tag-only enum values compare by discriminant. Either may be a
        // `Null<E>` view, also once a null test narrows it to `E`; a null
        // view reads as `NULL_INT`.
        if matches!(op, HirBinaryOp::Eq | HirBinaryOp::Ne)
            && !is_null_literal(lhs)
            && !is_null_literal(rhs)
        {
            let tag_enum = |this: &Self, ty: TypeId| {
                let ty = this.resolve_through_aliases(ty);
                match this.type_table.get(ty).map(|t| &t.kind) {
                    Some(TypeKind::Optional { inner_type }) => {
                        this.is_tag_only_enum_type(*inner_type)
                    }
                    _ => this.is_tag_only_enum_type(ty),
                }
            };
            if tag_enum(self, lhs.ty) && tag_enum(self, rhs.ty) {
                let mut sides = [self.lower_expression(lhs)?, self.lower_expression(rhs)?];
                // A view is a `*u8`; any other pointer register carries the
                // discriminant's bits.
                let view = IrType::Ptr(Box::new(IrType::U8));
                for side in &mut sides {
                    match self.builder.get_register_type(*side) {
                        Some(ty) if ty == view => *side = self.tag_enum_from_view(*side)?,
                        Some(IrType::Ptr(_)) => {
                            *side = self.builder.build_bitcast(*side, IrType::I64)?
                        }
                        _ => {}
                    }
                }
                let cmp_op = if matches!(op, HirBinaryOp::Eq) {
                    CompareOp::Eq
                } else {
                    CompareOp::Ne
                };
                return self.builder.build_cmp(cmp_op, sides[0], sides[1]);
            }
        }

        // A tag-only enum value against null: null is `NULL_INT`, never a
        // discriminant.
        if matches!(op, HirBinaryOp::Eq | HirBinaryOp::Ne) {
            let enum_side = if is_null_literal(rhs) && self.is_tag_only_enum_type(lhs.ty) {
                Some(lhs)
            } else if is_null_literal(lhs) && self.is_tag_only_enum_type(rhs.ty) {
                Some(rhs)
            } else {
                None
            };
            if let Some(side) = enum_side {
                let reg = self.lower_expression(side)?;
                let is_null = self.enum_tag_is_null(reg)?;
                if matches!(op, HirBinaryOp::Eq) {
                    return Some(is_null);
                }
                let no = self.builder.build_bool(false)?;
                return self.builder.build_cmp(CompareOp::Eq, is_null, no);
            }
        }

        // Comparison against a type parameter. A generic body is lowered ONCE
        // with its parameters erased to i64, so `a == b` on `T` compiles to a
        // raw integer compare: correct for Int, wrong for every value whose
        // identity is not its bits. Two equal Strings arrive as two different
        // HaxeString pointers and compare unequal -- and since a generic
        // `eq<T>(a, b)` is what test helpers are made of, that reads as the
        // program computing the wrong answer.
        //
        // `haxe_reflect_compare_typed` already decides by type tag, and the
        // tag is a placeholder that monomorphisation replaces with the
        // concrete one, the same way Reflect.compare inside a generic gets it.
        if matches!(op, HirBinaryOp::Eq | HirBinaryOp::Ne) {
            let type_param_of = |ty: crate::tast::TypeId| -> Option<String> {
                let ti = self.type_table.get(ty)?;
                match &ti.kind {
                    crate::tast::core::TypeKind::TypeParameter { symbol_id, .. } => self
                        .symbol_table
                        .get_symbol(*symbol_id)
                        .and_then(|sym| self.string_interner.get(sym.name))
                        .map(|n| n.to_string()),
                    _ => None,
                }
            };
            // The tag describes BOTH slots. Taking it from whichever side is a
            // type parameter is a lie about the other one: `a == someDynamic`
            // inside `f<T>(a:T, b:Dynamic)` compares T's value against a box
            // ADDRESS, and for T = String dereferences that box header as a
            // HaxeString and segfaults. Only a pair that shares the parameter
            // qualifies -- against a literal null the tag is still honest,
            // since 0 is null in every representation.
            let lhs_tp = type_param_of(lhs.ty);
            let rhs_tp = type_param_of(rhs.ty);
            let shared_tp = match (&lhs_tp, &rhs_tp) {
                (Some(l), Some(r)) if l == r => lhs_tp.clone(),
                (Some(_), None) if matches!(&rhs.kind, HirExprKind::Null) => lhs_tp.clone(),
                (None, Some(_)) if matches!(&lhs.kind, HirExprKind::Null) => rhs_tp.clone(),
                _ => None,
            };
            if let Some(tp_name) = shared_tp {
                let lhs_reg = self.lower_expression(lhs)?;
                let rhs_reg = self.lower_expression(rhs)?;
                // Floats must reach the i64 slot by BITCAST: tag 4 reads the
                // bits back as an f64, and a numeric conversion would have
                // turned 1.5 into 1 on the way in.
                let lhs_i64 = self.erase_reflect_compare_arg(lhs_reg);
                let rhs_i64 = self.erase_reflect_compare_arg(rhs_reg);

                let tag = self.builder.build_const(IrValue::I32(0))?;
                if let Some(func) = self.builder.current_function_mut() {
                    func.type_param_tag_fixups.push((tag, tp_name));
                }

                let cmp_func = self.get_or_register_extern_function(
                    "haxe_reflect_compare_typed",
                    vec![IrType::I64, IrType::I64, IrType::I32],
                    IrType::I64,
                );
                let ordering = self.builder.build_call_direct(
                    cmp_func,
                    vec![lhs_i64, rhs_i64, tag],
                    IrType::I64,
                )?;
                let zero = self.builder.build_const(IrValue::I64(0))?;
                let cmp_op = if matches!(op, HirBinaryOp::Eq) {
                    CompareOp::Eq
                } else {
                    CompareOp::Ne
                };
                return self.builder.build_cmp(cmp_op, ordering, zero);
            }

            // One side is the parameter, the other is Dynamic. One tag cannot
            // describe both, so hand the runtime each side's own provenance:
            // the erased slot with its tag, and the box as a box.
            let is_dyn = |me: &Self, ty: crate::tast::TypeId| {
                matches!(
                    me.type_table.get(ty).map(|t| &t.kind),
                    Some(crate::tast::core::TypeKind::Dynamic)
                )
            };
            let tp_vs_dyn = match (&lhs_tp, &rhs_tp) {
                (Some(n), None) if is_dyn(self, rhs.ty) => Some((n.clone(), true)),
                (None, Some(n)) if is_dyn(self, lhs.ty) => Some((n.clone(), false)),
                _ => None,
            };
            if let Some((tp_name, tp_is_lhs)) = tp_vs_dyn {
                let lhs_reg = self.lower_expression(lhs)?;
                let rhs_reg = self.lower_expression(rhs)?;
                let (tp_reg, dyn_reg) = if tp_is_lhs {
                    (lhs_reg, rhs_reg)
                } else {
                    (rhs_reg, lhs_reg)
                };
                let tp_i64 = self.erase_reflect_compare_arg(tp_reg);

                let tag = self.builder.build_const(IrValue::I32(0))?;
                if let Some(func) = self.builder.current_function_mut() {
                    func.type_param_tag_fixups.push((tag, tp_name));
                }

                let ptr_void = IrType::Ptr(Box::new(IrType::Void));
                let eq_func = self.get_or_register_extern_function(
                    "haxe_dynamic_equals_typed",
                    vec![IrType::I64, IrType::I32, ptr_void],
                    IrType::Bool,
                );
                let eq = self.builder.build_call_direct(
                    eq_func,
                    vec![tp_i64, tag, dyn_reg],
                    IrType::Bool,
                )?;
                if matches!(op, HirBinaryOp::Eq) {
                    return Some(eq);
                }
                let ffalse = self.builder.build_const(IrValue::Bool(false))?;
                return self.builder.build_cmp(CompareOp::Eq, eq, ffalse);
            }

            // Type values are runtime IDs, while Dynamic holds boxed type
            // tokens. Compare their reflective IDs before treating the raw
            // integer as an ordinary Int.
            let type_token = |me: &Self, e: &HirExpr| -> bool {
                let HirExprKind::Variable { symbol, .. } = &e.kind else {
                    return false;
                };
                matches!(
                    me.symbol_table.get_symbol(*symbol).map(|sym| sym.kind),
                    Some(
                        crate::tast::SymbolKind::Class
                            | crate::tast::SymbolKind::Enum
                            | crate::tast::SymbolKind::Interface
                    )
                )
            };
            let token_vs_dyn = (is_dyn(self, rhs.ty) && type_token(self, lhs))
                || (is_dyn(self, lhs.ty) && type_token(self, rhs));
            if token_vs_dyn {
                let lhs_reg = self.lower_expression(lhs)?;
                let rhs_reg = self.lower_expression(rhs)?;
                let lhs_i64 = self.erase_reflect_compare_arg(lhs_reg);
                let rhs_i64 = self.erase_reflect_compare_arg(rhs_reg);
                let tag = self.builder.build_const(IrValue::I32(6))?;
                let compare = self.get_or_register_extern_function(
                    "haxe_reflect_compare_typed",
                    vec![IrType::I64, IrType::I64, IrType::I32],
                    IrType::I64,
                );
                let order = self.builder.build_call_direct(
                    compare,
                    vec![lhs_i64, rhs_i64, tag],
                    IrType::I64,
                )?;
                let zero = self.builder.build_const(IrValue::I64(0))?;
                let compare_op = if matches!(op, HirBinaryOp::Eq) {
                    CompareOp::Eq
                } else {
                    CompareOp::Ne
                };
                return self.builder.build_cmp(compare_op, order, zero);
            }

            // The same split, with the tag known statically: a concretely
            // typed operand against a Dynamic box. Comparing the registers
            // instead would compare a value against a box ADDRESS, so a boxed
            // "hello" never equals the literal.
            let scalar_tag = |me: &mut Self, e: &HirExpr| -> Option<i32> {
                let raw = me.convert_type(e.ty);
                match me.resolve_expr_ir_type(e, raw) {
                    IrType::String => Some(5),
                    IrType::Ptr(inner) if matches!(inner.as_ref(), IrType::String) => Some(5),
                    IrType::Bool => Some(2),
                    IrType::F32 | IrType::F64 => Some(4),
                    IrType::NullInt => Some(rayzor_runtime::type_system::ValueTag::NullInt as i32),
                    ty if ty.is_integer() => Some(1),
                    _ => None,
                }
            };
            let dyn_vs_concrete = if is_dyn(self, rhs.ty) && !is_dyn(self, lhs.ty) {
                scalar_tag(self, lhs).map(|tag| (tag, true))
            } else if is_dyn(self, lhs.ty) && !is_dyn(self, rhs.ty) {
                scalar_tag(self, rhs).map(|tag| (tag, false))
            } else {
                None
            };
            if let Some((tag, concrete_is_lhs)) = dyn_vs_concrete {
                let lhs_reg = self.lower_expression(lhs)?;
                let rhs_reg = self.lower_expression(rhs)?;
                let (concrete_reg, dyn_reg) = if concrete_is_lhs {
                    (lhs_reg, rhs_reg)
                } else {
                    (rhs_reg, lhs_reg)
                };
                // An erased field type can still load an unboxed scalar.
                if self
                    .builder
                    .get_register_type(dyn_reg)
                    .is_some_and(|ty| ty.is_integer() || ty.is_float() || ty == IrType::Bool)
                    && tag != 5
                {
                    let cmp = if matches!(op, HirBinaryOp::Eq) {
                        CompareOp::Eq
                    } else {
                        CompareOp::Ne
                    };
                    return self.builder.build_cmp(cmp, lhs_reg, rhs_reg);
                }
                // A `Null<Int>` already held as a Dynamic box (a generic abstract's
                // `this` over `Null<Int>`) meets the other side as two Dynamics.
                if tag == rayzor_runtime::type_system::ValueTag::NullInt as i32
                    && matches!(
                        self.builder.get_register_type(concrete_reg),
                        Some(IrType::Ptr(_))
                    )
                {
                    let ptr_u8 = IrType::Ptr(Box::new(IrType::U8));
                    let lhs = self.builder.build_bitcast(concrete_reg, ptr_u8.clone())?;
                    let rhs = self.builder.build_bitcast(dyn_reg, ptr_u8.clone())?;
                    let equals = self.get_or_register_extern_function(
                        "haxe_dynamic_equals",
                        vec![ptr_u8.clone(), ptr_u8],
                        IrType::Bool,
                    );
                    let eq =
                        self.builder
                            .build_call_direct(equals, vec![lhs, rhs], IrType::Bool)?;
                    if matches!(op, HirBinaryOp::Eq) {
                        return Some(eq);
                    }
                    let ffalse = self.builder.build_const(IrValue::Bool(false))?;
                    return self.builder.build_cmp(CompareOp::Eq, eq, ffalse);
                }
                // Floats reach the i64 slot by bitcast, as tag 4 reads them back.
                let concrete_i64 = self.erase_reflect_compare_arg(concrete_reg);
                let tag = self.builder.build_const(IrValue::I32(tag))?;
                let ptr_void = IrType::Ptr(Box::new(IrType::Void));
                let eq_func = self.get_or_register_extern_function(
                    "haxe_dynamic_equals_typed",
                    vec![IrType::I64, IrType::I32, ptr_void],
                    IrType::Bool,
                );
                let eq = self.builder.build_call_direct(
                    eq_func,
                    vec![concrete_i64, tag, dyn_reg],
                    IrType::Bool,
                )?;
                if matches!(op, HirBinaryOp::Eq) {
                    return Some(eq);
                }
                let ffalse = self.builder.build_const(IrValue::Bool(false))?;
                return self.builder.build_cmp(CompareOp::Eq, eq, ffalse);
            }
        }

        // String comparison: Eq/Ne/Lt/Le/Gt/Ge on strings need content comparison
        if matches!(
            op,
            HirBinaryOp::Eq
                | HirBinaryOp::Ne
                | HirBinaryOp::Lt
                | HirBinaryOp::Le
                | HirBinaryOp::Gt
                | HirBinaryOp::Ge
        ) {
            let lhs_type_raw = self.convert_type(lhs.ty);
            let rhs_type_raw = self.convert_type(rhs.ty);
            let lhs_type = self.resolve_expr_ir_type(lhs, lhs_type_raw);
            let rhs_type = self.resolve_expr_ir_type(rhs, rhs_type_raw);

            let lhs_is_string = matches!(&lhs_type, IrType::String)
                || matches!(&lhs_type, IrType::Ptr(inner) if matches!(inner.as_ref(), IrType::String));
            let rhs_is_string = matches!(&rhs_type, IrType::String)
                || matches!(&rhs_type, IrType::Ptr(inner) if matches!(inner.as_ref(), IrType::String));

            if lhs_is_string && rhs_is_string {
                let lhs_reg = self.lower_expression(lhs)?;
                let rhs_reg = self.lower_expression(rhs)?;
                let string_ptr_ty = IrType::Ptr(Box::new(IrType::String));
                let cmp_func = self.get_or_register_extern_function(
                    "haxe_string_compare",
                    vec![string_ptr_ty.clone(), string_ptr_ty.clone()],
                    IrType::I32,
                );
                let cmp_result = self.builder.build_call_direct(
                    cmp_func,
                    vec![lhs_reg, rhs_reg],
                    IrType::I32,
                )?;
                let zero = self.builder.build_const(IrValue::I32(0))?;
                let cmp_op = match op {
                    HirBinaryOp::Eq => CompareOp::Eq,
                    HirBinaryOp::Ne => CompareOp::Ne,
                    HirBinaryOp::Lt => CompareOp::Lt,
                    HirBinaryOp::Le => CompareOp::Le,
                    HirBinaryOp::Gt => CompareOp::Gt,
                    HirBinaryOp::Ge => CompareOp::Ge,
                    _ => unreachable!(),
                };
                return self.builder.build_cmp(cmp_op, cmp_result, zero);
            }
        }

        if matches!(op, HirBinaryOp::Eq | HirBinaryOp::Ne) {
            let function = |ctx: &Self, ty| {
                matches!(
                    ctx.type_table
                        .get(ctx.resolve_through_aliases(ty))
                        .map(|t| &t.kind),
                    Some(TypeKind::Function { .. })
                )
            };
            if function(self, lhs.ty) && function(self, rhs.ty) {
                let ptr = IrType::Ptr(Box::new(IrType::U8));
                let lhs = self.lower_expression(lhs)?;
                let rhs = self.lower_expression(rhs)?;
                let lhs = self.coerce_reg_to(lhs, &ptr)?;
                let rhs = self.coerce_reg_to(rhs, &ptr)?;
                let compare = self.get_or_register_extern_function(
                    "haxe_closure_equals",
                    vec![ptr.clone(), ptr],
                    IrType::Bool,
                );
                let equal =
                    self.builder
                        .build_call_direct(compare, vec![lhs, rhs], IrType::Bool)?;
                return if matches!(op, HirBinaryOp::Eq) {
                    Some(equal)
                } else {
                    let no = self.builder.build_const(IrValue::Bool(false))?;
                    self.builder.build_cmp(CompareOp::Eq, equal, no)
                };
            }
        }

        // @:derive(PartialEq) field-by-field equality for class instances
        if matches!(op, HirBinaryOp::Eq | HirBinaryOp::Ne) {
            let class_sym = {
                let type_table = self.type_table;
                let lhs_sym = type_table.get(lhs.ty).and_then(|t| {
                    if let TypeKind::Class { symbol_id, .. } = &t.kind {
                        Some(*symbol_id)
                    } else {
                        None
                    }
                });
                let rhs_sym = type_table.get(rhs.ty).and_then(|t| {
                    if let TypeKind::Class { symbol_id, .. } = &t.kind {
                        Some(*symbol_id)
                    } else {
                        None
                    }
                });
                match (lhs_sym, rhs_sym) {
                    (Some(l), Some(r)) if l == r && self.derive_partial_eq_classes.contains(&l) => {
                        Some(l)
                    }
                    _ => None,
                }
            };
            if let Some(sym) = class_sym {
                return self.lower_derived_equality(op, lhs, rhs, sym);
            }

            // Null<prim> equality routes through null-guarded unboxing compares:
            // the nullable is a box, so a raw cmp would compare box pointers.
            // `x == null` keeps the pointer compare.
            if !matches!(&lhs.kind, HirExprKind::Null) && !matches!(&rhs.kind, HirExprKind::Null) {
                if let Some(res) = self.lower_nullable_prim_eq(op, lhs, rhs) {
                    return Some(res);
                }
            }
        }

        // @:derive(PartialOrd) lexicographic ordering for class instances
        if matches!(
            op,
            HirBinaryOp::Lt | HirBinaryOp::Le | HirBinaryOp::Gt | HirBinaryOp::Ge
        ) {
            let class_sym = {
                let type_table = self.type_table;
                let lhs_sym = type_table.get(lhs.ty).and_then(|t| {
                    if let TypeKind::Class { symbol_id, .. } = &t.kind {
                        Some(*symbol_id)
                    } else {
                        None
                    }
                });
                let rhs_sym = type_table.get(rhs.ty).and_then(|t| {
                    if let TypeKind::Class { symbol_id, .. } = &t.kind {
                        Some(*symbol_id)
                    } else {
                        None
                    }
                });
                match (lhs_sym, rhs_sym) {
                    (Some(l), Some(r))
                        if l == r && self.derive_partial_ord_classes.contains(&l) =>
                    {
                        Some(l)
                    }
                    _ => None,
                }
            };
            if let Some(sym) = class_sym {
                return self.lower_derived_ordering(op, lhs, rhs, sym);
            }
        }

        // Dynamic arithmetic: a Dynamic HIR type may still lower to a raw concrete
        // value, so the MIR register type after lowering decides whether an operand
        // is a boxed DynamicValue. Dynamic-ness itself comes from the HIR TypeKind,
        // not from MIR Ptr(Void) — class types lower to Ptr(Void) but are not boxes.
        {
            let (lhs_is_dyn, rhs_is_dyn) = {
                let type_table = self.type_table;
                let lhs_dyn = type_table
                    .get(self.resolve_storage_type(lhs.ty))
                    .map(|t| matches!(t.kind, TypeKind::Dynamic))
                    .unwrap_or(false);
                let rhs_dyn = type_table
                    .get(self.resolve_storage_type(rhs.ty))
                    .map(|t| matches!(t.kind, TypeKind::Dynamic))
                    .unwrap_or(false);
                (lhs_dyn, rhs_dyn)
            };

            if lhs_is_dyn && rhs_is_dyn {
                let is_supported = matches!(
                    op,
                    HirBinaryOp::Add
                        | HirBinaryOp::Sub
                        | HirBinaryOp::Mul
                        | HirBinaryOp::Div
                        | HirBinaryOp::Mod
                        | HirBinaryOp::Eq
                        | HirBinaryOp::Lt
                        | HirBinaryOp::Gt
                        | HirBinaryOp::Le
                        | HirBinaryOp::Ge
                        | HirBinaryOp::Ne
                );
                if is_supported {
                    let mut lhs_reg = self.lower_expression(lhs)?;
                    let mut rhs_reg = self.lower_expression(rhs)?;
                    // A `Null<Int>` under a Dynamic type compares as its box.
                    for reg in [&mut lhs_reg, &mut rhs_reg] {
                        if self.builder.get_register_type(*reg) == Some(IrType::NullInt) {
                            *reg = self.null_int_to_dynamic(*reg)?;
                        }
                    }

                    // SIMD vector short-circuit: @:coreType abstracts like SIMD4f
                    // have HIR type Dynamic but lower to Vector register type.
                    // Emit VectorBinOp directly for vector+vector arithmetic.
                    {
                        let lhs_rty = self.builder.get_register_type(lhs_reg);
                        let rhs_rty = self.builder.get_register_type(rhs_reg);
                        let lhs_is_vec = matches!(&lhs_rty, Some(IrType::Vector { .. }));
                        let rhs_is_vec = matches!(&rhs_rty, Some(IrType::Vector { .. }));
                        if lhs_is_vec || rhs_is_vec {
                            let vec_ty = if lhs_is_vec {
                                lhs_rty.unwrap()
                            } else {
                                rhs_rty.unwrap()
                            };
                            let bin_op = match op {
                                HirBinaryOp::Add => BinaryOp::Add,
                                HirBinaryOp::Sub => BinaryOp::Sub,
                                HirBinaryOp::Mul => BinaryOp::Mul,
                                HirBinaryOp::Div => BinaryOp::Div,
                                _ => {
                                    return self.builder.build_vector_binop(
                                        BinaryOp::Add,
                                        lhs_reg,
                                        rhs_reg,
                                        vec_ty,
                                    );
                                }
                            };
                            return self
                                .builder
                                .build_vector_binop(bin_op, lhs_reg, rhs_reg, vec_ty);
                        }
                    }

                    // Whether an operand is a boxed DynamicValue: variables are
                    // tracked in boxed_dynamic_symbols (a lambda param can be
                    // Dynamic yet hold a raw i64); anything else is judged by its
                    // MIR register type, since a concrete type is never a box.
                    let is_concrete_ir_type = |ty: &IrType| -> bool {
                        matches!(
                            ty,
                            IrType::I8
                                | IrType::I16
                                | IrType::I32
                                | IrType::I64
                                | IrType::U8
                                | IrType::U16
                                | IrType::U32
                                | IrType::U64
                                | IrType::F32
                                | IrType::F64
                                | IrType::Bool
                        )
                    };

                    let is_concrete = |reg| {
                        self.builder
                            .get_register_type(reg)
                            .as_ref()
                            .map(|t| is_concrete_ir_type(t))
                            .unwrap_or(false)
                    };
                    // A register the boxing helpers produced is typed
                    // Ptr(Dynamic). That is a POSITIVE answer; the fallbacks
                    // below can only infer from a symbol table that covers
                    // named locals, or from the absence of a concrete type.
                    let marked_box = |ty: &Option<IrType>| matches!(ty, Some(IrType::Ptr(inner)) if **inner == IrType::Dynamic);
                    let boxed_operand = |slf: &Self, expr: &HirExpr, reg| {
                        let ty = slf.builder.get_register_type(reg);
                        if marked_box(&ty) || slf.boxed_value_regs.contains(&reg) {
                            return true;
                        }
                        match &expr.kind {
                            HirExprKind::Variable { symbol, .. } => {
                                slf.boxed_dynamic_symbols.contains(symbol)
                            }
                            _ => !ty.as_ref().map(|t| is_concrete_ir_type(t)).unwrap_or(false),
                        }
                    };
                    let lhs_boxed = boxed_operand(self, lhs, lhs_reg);
                    let rhs_boxed = boxed_operand(self, rhs, rhs_reg);
                    // Eq/Ne on two pointer-shaped Dynamic operands cannot be decided
                    // here: a box and a lambda param holding a raw i64 are both
                    // Ptr(Void) and neither is tracked. The runtime validates each
                    // side before dereferencing and falls back to the raw value.
                    if matches!(op, HirBinaryOp::Eq | HirBinaryOp::Ne)
                        && !is_concrete(lhs_reg)
                        && !is_concrete(rhs_reg)
                    {
                        let ptr_void = IrType::Ptr(Box::new(IrType::Void));
                        let eq_func = self.get_or_register_extern_function(
                            "haxe_dynamic_equals",
                            vec![ptr_void.clone(), ptr_void],
                            IrType::Bool,
                        );
                        let eq = self.builder.build_call_direct(
                            eq_func,
                            vec![lhs_reg, rhs_reg],
                            IrType::Bool,
                        )?;
                        if matches!(op, HirBinaryOp::Eq) {
                            return Some(eq);
                        }
                        let f = self.builder.build_const(IrValue::Bool(false))?;
                        return self.builder.build_cmp(CompareOp::Eq, eq, f);
                    }

                    // Two pointer-shaped Dynamic operands, neither known to be
                    // a scalar: the runtime reads each as the box it is or the
                    // raw slot it is, so a String concatenates, an Int stays an
                    // Int and a decayed raw value is not dereferenced.
                    if !is_concrete(lhs_reg) && !is_concrete(rhs_reg) {
                        let ptr_u8 = IrType::Ptr(Box::new(IrType::U8));
                        let as_ptr = |slf: &mut Self, reg: IrId| -> Option<IrId> {
                            match slf.builder.get_register_type(reg) {
                                Some(IrType::Ptr(inner)) if *inner == IrType::U8 => Some(reg),
                                Some(other) => slf.builder.build_cast(reg, other, ptr_u8.clone()),
                                None => Some(reg),
                            }
                        };
                        let l = as_ptr(self, lhs_reg)?;
                        let r = as_ptr(self, rhs_reg)?;
                        let arith = match op {
                            HirBinaryOp::Add => Some(0),
                            HirBinaryOp::Sub => Some(1),
                            HirBinaryOp::Mul => Some(2),
                            HirBinaryOp::Div => Some(3),
                            HirBinaryOp::Mod => Some(4),
                            _ => None,
                        };
                        if let Some(code) = arith {
                            let f = self.get_or_register_extern_function(
                                "haxe_dynamic_arith",
                                vec![IrType::I32, ptr_u8.clone(), ptr_u8.clone()],
                                ptr_u8.clone(),
                            );
                            let code = self.builder.build_const(IrValue::I32(code))?;
                            let out =
                                self.builder
                                    .build_call_direct(f, vec![code, l, r], ptr_u8)?;
                            self.boxed_value_regs.insert(out);
                            return self.maybe_unbox_value(
                                out,
                                self.type_table.dynamic_type(),
                                expr.ty,
                            );
                        }
                        let cmp_op = match op {
                            HirBinaryOp::Lt => CompareOp::Lt,
                            HirBinaryOp::Le => CompareOp::Le,
                            HirBinaryOp::Gt => CompareOp::Gt,
                            HirBinaryOp::Ge => CompareOp::Ge,
                            _ => unreachable!(),
                        };
                        let f = self.get_or_register_extern_function(
                            "haxe_dynamic_order",
                            vec![ptr_u8.clone(), ptr_u8],
                            IrType::I32,
                        );
                        let order = self.builder.build_call_direct(f, vec![l, r], IrType::I32)?;
                        let zero = self.builder.build_const(IrValue::I32(0))?;
                        return self.builder.build_cmp(cmp_op, order, zero);
                    }

                    if lhs_boxed && rhs_boxed {
                        let ptr_void = IrType::Ptr(Box::new(IrType::Void));
                        let unbox_func = self.get_or_register_extern_function(
                            "haxe_unbox_float_ptr",
                            vec![ptr_void.clone()],
                            IrType::F64,
                        );
                        let lhs_f64 = self.builder.build_call_direct(
                            unbox_func,
                            vec![lhs_reg],
                            IrType::F64,
                        )?;
                        let rhs_f64 = self.builder.build_call_direct(
                            unbox_func,
                            vec![rhs_reg],
                            IrType::F64,
                        )?;

                        let is_comparison = matches!(
                            op,
                            HirBinaryOp::Eq
                                | HirBinaryOp::Ne
                                | HirBinaryOp::Lt
                                | HirBinaryOp::Le
                                | HirBinaryOp::Gt
                                | HirBinaryOp::Ge
                        );

                        if is_comparison {
                            // Eq/Ne go through the runtime, which dispatches on the
                            // box tag; unboxing to f64 would equate 1 and "1" and
                            // read a string as a double. Ordering stays numeric.
                            if matches!(op, HirBinaryOp::Eq | HirBinaryOp::Ne) {
                                let ptr_void = IrType::Ptr(Box::new(IrType::Void));
                                let eq_func = self.get_or_register_extern_function(
                                    "haxe_dynamic_equals",
                                    vec![ptr_void.clone(), ptr_void],
                                    IrType::Bool,
                                );
                                let eq = self.builder.build_call_direct(
                                    eq_func,
                                    vec![lhs_reg, rhs_reg],
                                    IrType::Bool,
                                )?;
                                if matches!(op, HirBinaryOp::Eq) {
                                    return Some(eq);
                                }
                                let f = self.builder.build_const(IrValue::Bool(false))?;
                                return self.builder.build_cmp(CompareOp::Eq, eq, f);
                            }
                            let cmp_op = match op {
                                HirBinaryOp::Lt => CompareOp::Lt,
                                HirBinaryOp::Le => CompareOp::Le,
                                HirBinaryOp::Gt => CompareOp::Gt,
                                HirBinaryOp::Ge => CompareOp::Ge,
                                _ => unreachable!(),
                            };
                            return self.builder.build_cmp(cmp_op, lhs_f64, rhs_f64);
                        } else {
                            let bin_op = match op {
                                HirBinaryOp::Add => BinaryOp::FAdd,
                                HirBinaryOp::Sub => BinaryOp::FSub,
                                HirBinaryOp::Mul => BinaryOp::FMul,
                                HirBinaryOp::Div => BinaryOp::FDiv,
                                HirBinaryOp::Mod => BinaryOp::FRem,
                                _ => unreachable!(),
                            };
                            let result_f64 = self.builder.build_binop(bin_op, lhs_f64, rhs_f64)?;

                            let box_func = self.get_or_register_extern_function(
                                "haxe_box_float_ptr",
                                vec![IrType::F64],
                                IrType::Ptr(Box::new(IrType::U8)),
                            );
                            return self.builder.build_call_direct(
                                box_func,
                                vec![result_f64],
                                IrType::Ptr(Box::new(IrType::U8)),
                            );
                        }
                    }

                    // At least one operand is a raw concrete value carrying a
                    // Dynamic HIR type; unbox the other side if it is a box.
                    let mut effective_lhs = lhs_reg;
                    let mut effective_rhs = rhs_reg;

                    if lhs_boxed && !rhs_boxed {
                        let rhs_ty = self
                            .builder
                            .get_register_type(rhs_reg)
                            .unwrap_or(IrType::I64);
                        let ptr_void = IrType::Ptr(Box::new(IrType::Void));
                        if matches!(rhs_ty, IrType::F32 | IrType::F64) {
                            let unbox = self.get_or_register_extern_function(
                                "haxe_unbox_float_ptr",
                                vec![ptr_void],
                                IrType::F64,
                            );
                            effective_lhs = self.builder.build_call_direct(
                                unbox,
                                vec![lhs_reg],
                                IrType::F64,
                            )?;
                        } else {
                            let unbox = self.get_or_register_extern_function(
                                "haxe_unbox_int_ptr",
                                vec![ptr_void],
                                IrType::I64,
                            );
                            effective_lhs = self.builder.build_call_direct(
                                unbox,
                                vec![lhs_reg],
                                IrType::I64,
                            )?;
                        }
                    } else if !lhs_boxed && rhs_boxed {
                        let lhs_ty = self
                            .builder
                            .get_register_type(lhs_reg)
                            .unwrap_or(IrType::I64);
                        let ptr_void = IrType::Ptr(Box::new(IrType::Void));
                        if matches!(lhs_ty, IrType::F32 | IrType::F64) {
                            let unbox = self.get_or_register_extern_function(
                                "haxe_unbox_float_ptr",
                                vec![ptr_void],
                                IrType::F64,
                            );
                            effective_rhs = self.builder.build_call_direct(
                                unbox,
                                vec![rhs_reg],
                                IrType::F64,
                            )?;
                        } else {
                            let unbox = self.get_or_register_extern_function(
                                "haxe_unbox_int_ptr",
                                vec![ptr_void],
                                IrType::I64,
                            );
                            effective_rhs = self.builder.build_call_direct(
                                unbox,
                                vec![rhs_reg],
                                IrType::I64,
                            )?;
                        }
                    }

                    let eff_lhs_ty = self
                        .builder
                        .get_register_type(effective_lhs)
                        .unwrap_or(IrType::I64);
                    let eff_rhs_ty = self
                        .builder
                        .get_register_type(effective_rhs)
                        .unwrap_or(IrType::I64);

                    let l_is_int = matches!(
                        eff_lhs_ty,
                        IrType::I8
                            | IrType::I16
                            | IrType::I32
                            | IrType::I64
                            | IrType::U8
                            | IrType::U16
                            | IrType::U32
                            | IrType::U64
                    );
                    let r_is_int = matches!(
                        eff_rhs_ty,
                        IrType::I8
                            | IrType::I16
                            | IrType::I32
                            | IrType::I64
                            | IrType::U8
                            | IrType::U16
                            | IrType::U32
                            | IrType::U64
                    );
                    let l_is_float = matches!(eff_lhs_ty, IrType::F32 | IrType::F64);
                    let r_is_float = matches!(eff_rhs_ty, IrType::F32 | IrType::F64);

                    if l_is_int && r_is_float {
                        effective_lhs = self.builder.build_cast(
                            effective_lhs,
                            eff_lhs_ty.clone(),
                            IrType::F64,
                        )?;
                    }
                    if r_is_int && l_is_float {
                        effective_rhs = self.builder.build_cast(
                            effective_rhs,
                            eff_rhs_ty.clone(),
                            IrType::F64,
                        )?;
                    }
                    if matches!(op, HirBinaryOp::Div) && l_is_int && r_is_int {
                        effective_lhs = self.builder.build_cast(
                            effective_lhs,
                            eff_lhs_ty.clone(),
                            IrType::F64,
                        )?;
                        effective_rhs = self.builder.build_cast(
                            effective_rhs,
                            eff_rhs_ty.clone(),
                            IrType::F64,
                        )?;
                    }

                    let result_reg = match self.convert_binary_op_to_mir(*op) {
                        MirBinaryOp::Binary(bin_op) => {
                            self.builder
                                .build_binop(bin_op, effective_lhs, effective_rhs)?
                        }
                        MirBinaryOp::Compare(cmp_op) => {
                            self.builder
                                .build_cmp(cmp_op, effective_lhs, effective_rhs)?
                        }
                    };
                    return Some(result_reg);
                }
            }

            // Mixed Dynamic + concrete arithmetic. Boxed DynamicValue* (Ptr(U8))
            // and type-erased raw values (Ptr(Void)) differ: only Ptr(U8) may be
            // unboxed, Ptr(Void) is cast to integer.
            // `x == null` is a pointer comparison, not a Dynamic one. `null`
            // carries no type, so it lands on the Dynamic side and the mixed
            // path below coerces it through `haxe_coerce_dynamic_to_int` -- a
            // runtime call, a cast and a compare, to ask whether a pointer is
            // zero. A tree walk is mostly null checks, so that call is per
            // node in the hottest code a recursive structure has.
            //
            // Only a literal null qualifies. A Dynamic VARIABLE compared
            // against a reference still needs the coercion, because a boxed
            // DynamicValue's address is not its contents.
            let comparing_to_null = matches!(op, HirBinaryOp::Eq | HirBinaryOp::Ne)
                && (matches!(lhs.kind, HirExprKind::Null) || matches!(rhs.kind, HirExprKind::Null));

            // A boxed `Null<T>` compared against the literal: its ADDRESS is
            // never zero, so the pointer comparison below always answers
            // "not null". The tag is what carries it.
            if comparing_to_null {
                let value_expr = if matches!(lhs.kind, HirExprKind::Null) {
                    rhs
                } else {
                    lhs
                };
                // A `Null<Int>` is null exactly when it holds `NULL_INT`.
                if self.is_null_int_type(value_expr.ty) {
                    let reg = self.lower_expression(value_expr)?;
                    let reg = self.to_null_int(reg)?;
                    let null = self.builder.build_null_int()?;
                    let cmp = if matches!(op, HirBinaryOp::Eq) {
                        CompareOp::Eq
                    } else {
                        CompareOp::Ne
                    };
                    return self.builder.build_cmp(cmp, reg, null);
                }
                // Only a `Null<primitive>` is a BOX. `Null<SomeClass>` is the
                // object pointer itself, with no header to read, so it keeps
                // the pointer comparison.
                let boxed = match self.type_table.get(value_expr.ty).map(|t| &t.kind) {
                    Some(TypeKind::Optional { inner_type }) => {
                        self.optional_inner_is_boxable_primitive(*inner_type)
                    }
                    Some(TypeKind::Dynamic) => true,
                    _ => false,
                };
                if boxed {
                    let reg = self.lower_expression(value_expr)?;
                    if self.builder.get_register_type(reg) == Some(IrType::NullInt) {
                        let null = self.builder.build_null_int()?;
                        let cmp = if matches!(op, HirBinaryOp::Eq) {
                            CompareOp::Eq
                        } else {
                            CompareOp::Ne
                        };
                        return self.builder.build_cmp(cmp, reg, null);
                    }
                    if matches!(self.builder.get_register_type(reg), Some(IrType::Ptr(_))) {
                        let is_null_fn = self.get_or_register_extern_function(
                            "haxe_dynamic_is_null",
                            vec![IrType::Ptr(Box::new(IrType::U8))],
                            IrType::Bool,
                        );
                        let is_null =
                            self.builder
                                .build_call_direct(is_null_fn, vec![reg], IrType::Bool)?;
                        if matches!(op, HirBinaryOp::Eq) {
                            return Some(is_null);
                        }
                        let no = self.builder.build_const(IrValue::Bool(false))?;
                        return self.builder.build_cmp(CompareOp::Eq, is_null, no);
                    }
                }
            }

            // Dynamic against a reference compares identity, whichever side
            // is boxed: never as integers.
            if !comparing_to_null
                && matches!(op, HirBinaryOp::Eq | HirBinaryOp::Ne)
                && (lhs_is_dyn != rhs_is_dyn)
            {
                let concrete = if lhs_is_dyn { rhs } else { lhs };
                let concrete_ty = self.resolve_through_aliases(concrete.ty);
                let is_reference = matches!(
                    self.type_table.get(concrete_ty).map(|t| &t.kind),
                    Some(
                        TypeKind::Class { .. }
                            | TypeKind::Interface { .. }
                            | TypeKind::Anonymous { .. }
                            | TypeKind::Array { .. }
                            | TypeKind::Function { .. }
                    )
                );
                if is_reference {
                    let ptr_u8 = IrType::Ptr(Box::new(IrType::U8));
                    let lhs_reg = self.lower_expression(lhs)?;
                    let rhs_reg = self.lower_expression(rhs)?;
                    let lhs_ptr = self.coerce_reg_to(lhs_reg, &ptr_u8)?;
                    let rhs_ptr = self.coerce_reg_to(rhs_reg, &ptr_u8)?;
                    let (dynamic_ptr, raw_ptr) = if lhs_is_dyn {
                        (lhs_ptr, rhs_ptr)
                    } else {
                        (rhs_ptr, lhs_ptr)
                    };
                    let equals = self.get_or_register_extern_function(
                        "haxe_dynamic_ref_equals",
                        vec![ptr_u8.clone(), ptr_u8],
                        IrType::Bool,
                    );
                    let eq = self.builder.build_call_direct(
                        equals,
                        vec![dynamic_ptr, raw_ptr],
                        IrType::Bool,
                    )?;
                    if matches!(op, HirBinaryOp::Eq) {
                        return Some(eq);
                    }
                    let no = self.builder.build_const(IrValue::Bool(false))?;
                    return self.builder.build_cmp(CompareOp::Eq, eq, no);
                }
            }

            if !comparing_to_null && (lhs_is_dyn || rhs_is_dyn) && !(lhs_is_dyn && rhs_is_dyn) {
                let is_arith = matches!(
                    op,
                    HirBinaryOp::Add
                        | HirBinaryOp::Sub
                        | HirBinaryOp::Mul
                        | HirBinaryOp::Div
                        | HirBinaryOp::Mod
                        | HirBinaryOp::Eq
                        | HirBinaryOp::Lt
                        | HirBinaryOp::Gt
                        | HirBinaryOp::Le
                        | HirBinaryOp::Ge
                        | HirBinaryOp::Ne
                );
                if is_arith {
                    let mut lhs_reg = self.lower_expression(lhs)?;
                    let mut rhs_reg = self.lower_expression(rhs)?;

                    let arithmetic_code = match op {
                        HirBinaryOp::Add => Some(0),
                        HirBinaryOp::Sub => Some(1),
                        HirBinaryOp::Mul => Some(2),
                        HirBinaryOp::Div => Some(3),
                        HirBinaryOp::Mod => Some(4),
                        _ => None,
                    };
                    if let Some(code) = arithmetic_code {
                        let has_pointer_operand = matches!(
                            self.builder.get_register_type(lhs_reg),
                            Some(IrType::Ptr(_))
                        ) || matches!(
                            self.builder.get_register_type(rhs_reg),
                            Some(IrType::Ptr(_))
                        );
                        if has_pointer_operand
                            && matches!(
                                self.type_table
                                    .get(self.resolve_storage_type(expr.ty))
                                    .map(|t| &t.kind),
                                Some(TypeKind::Dynamic)
                            )
                        {
                            return self
                                .emit_dynamic_arithmetic(code, lhs_reg, lhs.ty, rhs_reg, rhs.ty);
                        }
                    }

                    let concrete_ty = if lhs_is_dyn {
                        // A Null<prim> right operand is a box; unbox it and
                        // coerce the Dynamic side to the inner primitive, not
                        // the box pointer.
                        let inner = self.optional_inner_type(rhs.ty);
                        if let Some(inner_ty) = inner {
                            if let Some(unboxed) =
                                self.maybe_unbox_optional(rhs_reg, rhs.ty, inner_ty)
                            {
                                rhs_reg = unboxed;
                            }
                            self.convert_type(inner_ty)
                        } else {
                            self.builder
                                .get_register_type(rhs_reg)
                                .unwrap_or(IrType::I32)
                        }
                    } else {
                        let inner = self.optional_inner_type(lhs.ty);
                        if let Some(inner_ty) = inner {
                            if let Some(unboxed) =
                                self.maybe_unbox_optional(lhs_reg, lhs.ty, inner_ty)
                            {
                                lhs_reg = unboxed;
                            }
                            self.convert_type(inner_ty)
                        } else {
                            self.builder
                                .get_register_type(lhs_reg)
                                .unwrap_or(IrType::I32)
                        }
                    };

                    let is_float = matches!(concrete_ty, IrType::F32 | IrType::F64);

                    // Coerce the Dynamic-side register to the concrete type through
                    // haxe_coerce_dynamic_to_int/float, which accepts both boxed
                    // DynamicValue* and type-erased raw integers.
                    let coerce_dyn = |s: &mut Self, reg: IrId| -> Option<IrId> {
                        let reg_ty = s.builder.get_register_type(reg);
                        if reg_ty == Some(IrType::NullInt) {
                            let target = if is_float {
                                IrType::F64
                            } else {
                                concrete_ty.clone()
                            };
                            return s.null_int_to_ir(reg, &target);
                        }
                        if reg_ty
                            .as_ref()
                            .map(|t| {
                                matches!(
                                    t,
                                    IrType::I32
                                        | IrType::I64
                                        | IrType::F32
                                        | IrType::F64
                                        | IrType::Bool
                                )
                            })
                            .unwrap_or(false)
                        {
                            return Some(reg);
                        }
                        let ptr_void = IrType::Ptr(Box::new(IrType::Void));
                        if is_float {
                            let f = s.get_or_register_extern_function(
                                "haxe_coerce_dynamic_to_float",
                                vec![ptr_void],
                                IrType::F64,
                            );
                            s.builder.build_call_direct(f, vec![reg], IrType::F64)
                        } else {
                            let f = s.get_or_register_extern_function(
                                "haxe_coerce_dynamic_to_int",
                                vec![ptr_void],
                                IrType::I64,
                            );
                            let v = s.builder.build_call_direct(f, vec![reg], IrType::I64)?;
                            Some(
                                s.builder
                                    .build_cast(v, IrType::I64, concrete_ty.clone())
                                    .unwrap_or(v),
                            )
                        }
                    };

                    if lhs_is_dyn {
                        lhs_reg = coerce_dyn(self, lhs_reg)?;
                    } else {
                        rhs_reg = coerce_dyn(self, rhs_reg)?;
                    }
                    // A Dynamic operand can already be a raw scalar.
                    if let (Some(left), Some(right)) = (
                        self.builder.get_register_type(lhs_reg),
                        self.builder.get_register_type(rhs_reg),
                    ) && (left.is_integer() || left.is_float())
                        && (right.is_integer() || right.is_float())
                    {
                        let target = if left.is_float()
                            || right.is_float()
                            || matches!(op, HirBinaryOp::Div)
                        {
                            IrType::F64
                        } else if left != right {
                            IrType::I64
                        } else {
                            left.clone()
                        };
                        if left != target {
                            lhs_reg = self.builder.build_cast(lhs_reg, left, target.clone())?;
                        }
                        if right != target {
                            rhs_reg = self.builder.build_cast(rhs_reg, right, target)?;
                        }
                    }
                    let mir_op = self.convert_binary_op_to_mir(*op);
                    let result_reg = match mir_op {
                        MirBinaryOp::Binary(arith_op) => {
                            self.builder.build_binop(arith_op, lhs_reg, rhs_reg)?
                        }
                        MirBinaryOp::Compare(cmp_op) => {
                            self.builder.build_cmp(cmp_op, lhs_reg, rhs_reg)?
                        }
                    };
                    return Some(result_reg);
                }
            }
        }

        let mut lhs_reg = self.lower_expression(lhs)?;
        let mut rhs_reg = self.lower_expression(rhs)?;

        // Primitive arithmetic must not run on raw DynamicValue* pointers, so
        // unbox Null<T> operands using each operand's OWN inner primitive type —
        // expr.ty may still be Optional after typechecking unified to Null<Int>.
        // A comparison against a scalar (`parsed >= 128`) unboxes the same way;
        // one against `null` keeps the box, which is what it tests.
        let scalar_side = |ctx: &Self, e: &HirExpr| {
            matches!(
                ctx.type_table.get(e.ty).map(|t| &t.kind),
                Some(TypeKind::Int) | Some(TypeKind::Float) | Some(TypeKind::Bool)
            ) || ctx.is_optional_primitive(e.ty)
                || ctx.is_null_int_type(e.ty)
        };
        let is_arith = matches!(
            op,
            HirBinaryOp::Add
                | HirBinaryOp::Sub
                | HirBinaryOp::Mul
                | HirBinaryOp::Div
                | HirBinaryOp::Mod
                | HirBinaryOp::BitAnd
                | HirBinaryOp::BitOr
                | HirBinaryOp::BitXor
                | HirBinaryOp::Shl
                | HirBinaryOp::Shr
                | HirBinaryOp::Ushr
        );
        let is_scalar_cmp = matches!(
            op,
            HirBinaryOp::Lt
                | HirBinaryOp::Gt
                | HirBinaryOp::Le
                | HirBinaryOp::Ge
                | HirBinaryOp::Eq
                | HirBinaryOp::Ne
        ) && scalar_side(self, lhs)
            && scalar_side(self, rhs);
        let null_int_operand = |ctx: &Self, reg: IrId, ty: TypeId| {
            ctx.builder.get_register_type(reg) == Some(IrType::NullInt) || ctx.is_null_int_type(ty)
        };
        let nullable_comparison = if is_scalar_cmp
            && (self.is_optional_primitive(lhs.ty)
                || self.is_optional_primitive(rhs.ty)
                || null_int_operand(self, lhs_reg, lhs.ty)
                || null_int_operand(self, rhs_reg, rhs.ty))
        {
            let mut nulls = Vec::with_capacity(2);
            for (reg, ty) in [(lhs_reg, lhs.ty), (rhs_reg, rhs.ty)] {
                let is_null = if null_int_operand(self, reg, ty) {
                    let reg = self.to_null_int(reg)?;
                    self.null_int_is_null(reg)?
                } else if self.is_optional_primitive(ty)
                    && matches!(self.builder.get_register_type(reg), Some(IrType::Ptr(_)))
                {
                    let check = self.get_or_register_extern_function(
                        "haxe_dynamic_is_null",
                        vec![IrType::Ptr(Box::new(IrType::U8))],
                        IrType::Bool,
                    );
                    self.builder
                        .build_call_direct(check, vec![reg], IrType::Bool)?
                } else {
                    self.builder.build_bool(false)?
                };
                nulls.push(is_null);
            }
            Some((nulls[0], nulls[1]))
        } else {
            None
        };
        // An unboxed operand is typed by its inner primitive from here on.
        let mut lhs_ty = lhs.ty;
        let mut rhs_ty = rhs.ty;
        if is_arith || is_scalar_cmp {
            // A `Null<Int>` operand reads its Int; null is 0 (the null flags
            // above already settled a comparison against null).
            let int_ty = self.type_table.int_type();
            if null_int_operand(self, lhs_reg, lhs.ty) {
                let n = self.to_null_int(lhs_reg)?;
                lhs_reg = self.null_int_to_ir(n, &IrType::I32)?;
                lhs_ty = int_ty;
            }
            if null_int_operand(self, rhs_reg, rhs.ty) {
                let n = self.to_null_int(rhs_reg)?;
                rhs_reg = self.null_int_to_ir(n, &IrType::I32)?;
                rhs_ty = int_ty;
            }
            if self.is_optional_primitive(lhs.ty) {
                if let Some(inner) = self.optional_inner_type(lhs.ty) {
                    if let Some(unboxed) = self.maybe_unbox_optional(lhs_reg, lhs.ty, inner) {
                        lhs_reg = unboxed;
                        lhs_ty = inner;
                    }
                }
            }
            if self.is_optional_primitive(rhs.ty) {
                if let Some(inner) = self.optional_inner_type(rhs.ty) {
                    if let Some(unboxed) = self.maybe_unbox_optional(rhs_reg, rhs.ty, inner) {
                        rhs_reg = unboxed;
                        rhs_ty = inner;
                    }
                }
            }
        }

        // Under RAYZOR_ERASED_WORDS a T operand of numeric arithmetic or an
        // ordering is a word; it decodes to the scalar it holds.
        let word_side = |ctx: &Self, e: &HirExpr| ctx.array_element_is_word(e.ty);
        let numeric_word = |ctx: &Self, me: &HirExpr, other: &HirExpr| {
            word_side(ctx, me)
                && match op {
                    _ if is_arith => true,
                    HirBinaryOp::Lt | HirBinaryOp::Gt | HirBinaryOp::Le | HirBinaryOp::Ge => {
                        scalar_side(ctx, other) || word_side(ctx, other)
                    }
                    _ => false,
                }
        };
        let (decode_lhs, decode_rhs) = (numeric_word(self, lhs, rhs), numeric_word(self, rhs, lhs));
        if decode_lhs || decode_rhs {
            let int_result = matches!(
                op,
                HirBinaryOp::BitAnd
                    | HirBinaryOp::BitOr
                    | HirBinaryOp::BitXor
                    | HirBinaryOp::Shl
                    | HirBinaryOp::Shr
                    | HirBinaryOp::Ushr
            ) || (is_arith
                && matches!(
                    self.type_table.get(expr.ty).map(|t| &t.kind),
                    Some(TypeKind::Int)
                ));
            let (want, want_ty) = if int_result {
                (IrType::I32, self.type_table.int_type())
            } else {
                (IrType::F64, self.type_table.float_type())
            };
            if decode_lhs {
                lhs_reg = self.from_word(lhs_reg, &want)?;
                lhs_ty = want_ty;
            }
            if decode_rhs {
                rhs_reg = self.from_word(rhs_reg, &want)?;
                rhs_ty = want_ty;
            }
        }

        // A float operand's width is its register's: `Single - Single` is typed
        // Float but computed in f32.
        let operand_type = |ctx: &Self, reg: IrId, ty: TypeId| match (
            ctx.convert_type(ty),
            ctx.builder.get_register_type(reg),
        ) {
            (IrType::F32 | IrType::F64, Some(have @ (IrType::F32 | IrType::F64))) => have,
            (t, _) => t,
        };
        let lhs_type = operand_type(self, lhs_reg, lhs_ty);
        let rhs_type = operand_type(self, rhs_reg, rhs_ty);

        let lhs_is_int = matches!(
            lhs_type,
            IrType::I8
                | IrType::I16
                | IrType::I32
                | IrType::I64
                | IrType::U8
                | IrType::U16
                | IrType::U32
                | IrType::U64
        );
        let rhs_is_int = matches!(
            rhs_type,
            IrType::I8
                | IrType::I16
                | IrType::I32
                | IrType::I64
                | IrType::U8
                | IrType::U16
                | IrType::U32
                | IrType::U64
        );
        let lhs_is_float = matches!(lhs_type, IrType::F32 | IrType::F64);
        let rhs_is_float = matches!(rhs_type, IrType::F32 | IrType::F64);

        // An Int beside a float takes that float's width: the operands of a
        // binary op must share a type.
        if lhs_is_int && rhs_is_float {
            lhs_reg = self
                .builder
                .build_cast(lhs_reg, lhs_type.clone(), rhs_type.clone())?;
        }
        if rhs_is_int && lhs_is_float {
            rhs_reg = self
                .builder
                .build_cast(rhs_reg, rhs_type.clone(), lhs_type.clone())?;
        }

        // Haxe division always yields Float, so int operands are promoted first.
        // Not for Int64: its `/` is the abstract's integer division, with an
        // Int on the other side widened.
        let int64_div = matches!(op, HirBinaryOp::Div)
            && lhs_is_int
            && rhs_is_int
            && (self.is_int64_type(lhs.ty) || self.is_int64_type(rhs.ty));
        if int64_div {
            if lhs_type != IrType::I64 {
                lhs_reg = self
                    .builder
                    .build_cast(lhs_reg, lhs_type.clone(), IrType::I64)?;
            }
            if rhs_type != IrType::I64 {
                rhs_reg = self
                    .builder
                    .build_cast(rhs_reg, rhs_type.clone(), IrType::I64)?;
            }
        }
        if matches!(op, HirBinaryOp::Div) && lhs_is_int && rhs_is_int && !int64_div {
            lhs_reg = self
                .builder
                .build_cast(lhs_reg, lhs_type.clone(), IrType::F64)?;
            rhs_reg = self
                .builder
                .build_cast(rhs_reg, rhs_type.clone(), IrType::F64)?;
        }

        // Two floats of differing width. A binary op's operands must share a
        // type, and nothing downstream reconciles them: Cranelift's x86-64
        // lowering asserts on the mismatch, while aarch64 silently drops the
        // operation and yields the untouched left operand. Settle it at the
        // expression's own float type, so `s + 1.0` on a Single is f32
        // arithmetic -- which is what Single means -- rather than an f64 add
        // rounded once at the store.
        if lhs_is_float && rhs_is_float && lhs_type != rhs_type {
            let target = match self.convert_type(expr.ty) {
                t @ (IrType::F32 | IrType::F64) => t,
                // A comparison yields Bool and a Dynamic result says nothing
                // about width; f64 is the one that cannot lose what either
                // side already carries.
                _ => IrType::F64,
            };
            if lhs_type != target {
                lhs_reg = self
                    .builder
                    .build_cast(lhs_reg, lhs_type.clone(), target.clone())?;
            }
            if rhs_type != target {
                rhs_reg = self
                    .builder
                    .build_cast(rhs_reg, rhs_type.clone(), target.clone())?;
            }
        }

        // Vector-ness is decided from the operand register types rather than
        // convert_type(expr.ty): @:coreType abstracts may not resolve through it.
        let lhs_actual_type = self
            .builder
            .get_register_type(lhs_reg)
            .unwrap_or(IrType::I64);
        let rhs_actual_type = self
            .builder
            .get_register_type(rhs_reg)
            .unwrap_or(IrType::I64);
        let result_type = if lhs_actual_type.is_vector() {
            lhs_actual_type.clone()
        } else if rhs_actual_type.is_vector() {
            rhs_actual_type.clone()
        } else {
            self.convert_type(expr.ty)
        };
        let mut result_reg = if result_type.is_vector() {
            let bin_op = match op {
                HirBinaryOp::Add => BinaryOp::Add,
                HirBinaryOp::Sub => BinaryOp::Sub,
                HirBinaryOp::Mul => BinaryOp::Mul,
                HirBinaryOp::Div => BinaryOp::Div,
                _ => {
                    debug!("Unsupported vector binary op: {:?}", op);
                    return None;
                }
            };
            self.builder
                .build_vector_binop(bin_op, lhs_reg, rhs_reg, result_type.clone())?
        } else {
            match self.convert_binary_op_to_mir(*op) {
                MirBinaryOp::Binary(bin_op) => {
                    self.builder.build_binop(bin_op, lhs_reg, rhs_reg)?
                }
                MirBinaryOp::Compare(cmp_op) => self.builder.build_cmp(cmp_op, lhs_reg, rhs_reg)?,
            }
        };
        // Null equals only null and is unordered; opening its numeric box
        // must not make it compare as zero.
        if let Some((lhs_null, rhs_null)) = nullable_comparison {
            let either_null = self.builder.build_binop(BinaryOp::Or, lhs_null, rhs_null)?;
            let neither_null = self.builder.build_unop(UnaryOp::Not, either_null)?;
            result_reg = self
                .builder
                .build_binop(BinaryOp::And, neither_null, result_reg)?;
            if matches!(op, HirBinaryOp::Eq | HirBinaryOp::Ne) {
                let null_result = self.builder.build_binop(
                    if matches!(op, HirBinaryOp::Eq) {
                        BinaryOp::And
                    } else {
                        BinaryOp::Xor
                    },
                    lhs_null,
                    rhs_null,
                )?;
                result_reg = self
                    .builder
                    .build_binop(BinaryOp::Or, null_result, result_reg)?;
            }
        }
        let src_loc = self.convert_source_location(&expr.source_location);
        if let Some(func) = self.builder.current_function_mut() {
            func.locals.insert(
                result_reg,
                crate::ir::IrLocal {
                    name: format!("_temp{}", result_reg.0),
                    ty: result_type,
                    mutable: false,
                    source_location: src_loc,
                    allocation: crate::ir::AllocationHint::Stack,
                },
            );
        }

        Some(result_reg)
    }
}
