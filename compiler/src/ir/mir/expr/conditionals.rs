//! Operators that lower to branches: short-circuit `&&`/`||`, `??`, and `?:`.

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
    fn box_conditional_arm(
        &mut self,
        value: IrId,
        ty: TypeId,
        ir: IrType,
        result: Option<TypeId>,
        other: &IrType,
    ) -> Option<IrId> {
        // A payload enum or a function value is a pointer in either register
        // type; only a Dynamic result takes it boxed.
        let dynamic_result = result.is_none_or(|r| {
            matches!(
                self.type_table
                    .get(self.resolve_through_aliases(r))
                    .map(|t| &t.kind),
                Some(TypeKind::Dynamic)
            )
        });
        let is_function = matches!(
            self.type_table
                .get(self.resolve_through_aliases(ty))
                .map(|t| &t.kind),
            Some(TypeKind::Function { .. })
        );
        if is_function && !dynamic_result {
            return self.builder.build_bitcast(value, other.clone());
        }
        // So is an array, an object or a string an element read left in i64.
        let is_reference = matches!(
            self.type_table
                .get(self.resolve_through_aliases(ty))
                .map(|t| &t.kind),
            Some(
                TypeKind::Array { .. }
                    | TypeKind::Class { .. }
                    | TypeKind::Interface { .. }
                    | TypeKind::Anonymous { .. }
                    | TypeKind::String
            )
        );
        if is_reference && ir == IrType::I64 && !dynamic_result {
            return self.builder.build_bitcast(value, other.clone());
        }
        if self.resolve_enum_symbol(ty).is_some() {
            if !dynamic_result && !self.is_tag_only_enum_type(ty) {
                return self.builder.build_bitcast(value, other.clone());
            }
            return self.maybe_box_value(value, ty, self.type_table.dynamic_type());
        }
        if let Some(TypeKind::TypeParameter { symbol_id, .. }) = self
            .type_table
            .get(self.resolve_through_aliases(ty))
            .map(|t| &t.kind)
            && let Some(boxed) = self.box_type_param_for_dynamic(value, *symbol_id)
        {
            return Some(boxed);
        }
        self.box_primitive_to_dynamic(value, ir)
    }

    /// Give each conditional arm the result's raw or boxed representation.
    pub(crate) fn convert_dynamic_if_result(
        &mut self,
        value: IrId,
        source: TypeId,
        target: TypeId,
    ) -> Option<IrId> {
        let source = self.resolve_through_aliases(source);
        let source_kind = self.type_table.get(source).map(|ty| &ty.kind);
        let target_kind = self
            .type_table
            .get(self.resolve_through_aliases(target))
            .map(|ty| &ty.kind);
        let concrete = |kind: Option<&TypeKind>| {
            matches!(
                kind,
                Some(
                    TypeKind::Int
                        | TypeKind::Float
                        | TypeKind::Bool
                        | TypeKind::String
                        | TypeKind::Array { .. }
                        | TypeKind::Anonymous { .. }
                        | TypeKind::Function { .. }
                        | TypeKind::Enum { .. }
                )
            )
        };
        // A class instance, or a nullable one, enters a Dynamic result as
        // its reference box, as an assignment to Dynamic boxes it.
        let instance = |ty: TypeId| {
            let ty = self.resolve_through_aliases(ty);
            match self.type_table.get(ty).map(|t| &t.kind) {
                Some(TypeKind::Class { .. } | TypeKind::Interface { .. }) => Some(ty),
                Some(TypeKind::Optional { inner_type }) => {
                    let inner = self.resolve_through_aliases(*inner_type);
                    matches!(
                        self.type_table.get(inner).map(|t| &t.kind),
                        Some(TypeKind::Class { .. } | TypeKind::Interface { .. })
                    )
                    .then_some(inner)
                }
                _ => None,
            }
        };
        if matches!(source_kind, Some(TypeKind::Dynamic)) && concrete(target_kind) {
            self.maybe_unbox_value(value, source, target)
        } else if matches!(target_kind, Some(TypeKind::Dynamic)) && concrete(source_kind) {
            self.maybe_box_value(value, source, target)
        } else if matches!(target_kind, Some(TypeKind::Dynamic))
            && let Some(class) = instance(source)
        {
            self.maybe_box_value(value, class, target)
        } else {
            Some(value)
        }
    }

    /// An operand that runs on one edge into `merge` only (the right side of
    /// `&&`, `||`, `??`): each variable it rebound gets a phi at `merge`, with
    /// the earlier value on the `skip` edge, so no later use reads a register
    /// that does not dominate it.
    fn merge_one_sided_bindings(
        &mut self,
        before: &BTreeMap<SymbolId, IrId>,
        merge: IrBlockId,
        skip: IrBlockId,
        taken: IrBlockId,
    ) {
        let changed: Vec<(SymbolId, IrId)> = self
            .symbol_map
            .iter()
            .filter(|(sym, reg)| before.get(sym) != Some(reg))
            .map(|(sym, reg)| (*sym, *reg))
            .collect();
        for (sym, after) in changed {
            let Some(&earlier) = before.get(&sym) else {
                self.symbol_map.remove(&sym);
                continue;
            };
            let local = self
                .builder
                .current_function()
                .and_then(|f| f.locals.get(&earlier).or_else(|| f.locals.get(&after)))
                .cloned();
            let Some(ty) = local
                .as_ref()
                .map(|l| l.ty.clone())
                .or_else(|| self.builder.get_register_type(earlier))
            else {
                self.symbol_map.insert(sym, earlier);
                continue;
            };
            let Some(phi) = self.builder.build_phi(merge, ty.clone()) else {
                self.symbol_map.insert(sym, earlier);
                continue;
            };
            self.builder.add_phi_incoming(merge, phi, skip, earlier);
            self.builder.add_phi_incoming(merge, phi, taken, after);
            if let Some(local) = local
                && let Some(func) = self.builder.current_function_mut()
            {
                func.locals.insert(
                    phi,
                    crate::ir::IrLocal {
                        name: format!("{}_phi", local.name),
                        ty,
                        mutable: true,
                        source_location: local.source_location,
                        allocation: crate::ir::AllocationHint::Register,
                    },
                );
            }
            self.symbol_map.insert(sym, phi);
        }
    }

    pub(crate) fn lower_logical_and(&mut self, lhs: &HirExpr, rhs: &HirExpr) -> Option<IrId> {
        // Short-circuit AND: if lhs is false, don't evaluate rhs.
        let eval_rhs = self.builder.create_block()?;
        let merge = self.builder.create_block()?;

        let lhs_val = self.lower_expression(lhs)?;
        let lhs_val = self.truth_of(lhs_val, lhs.ty)?;

        // Build false_val before branching so it lives in this block's scope.
        let false_val = self.builder.build_bool(false)?;

        // Capture the block LHS was evaluated in, before branching.
        let lhs_block = self.builder.current_block()?;

        self.builder.build_cond_branch(lhs_val, eval_rhs, merge)?;
        let before_rhs = self.symbol_map.clone();

        self.builder.switch_to_block(eval_rhs);
        let rhs_val = self.lower_expression(rhs)?;
        let rhs_val = self.truth_of(rhs_val, rhs.ty)?;
        let rhs_block = self.builder.current_block()?;
        self.builder.build_branch(merge)?;

        self.builder.switch_to_block(merge);
        self.merge_one_sided_bindings(&before_rhs, merge, lhs_block, rhs_block);
        let result = self.builder.build_phi(merge, IrType::Bool)?;
        // lhs_block is where we came from if LHS was false (short-circuit path)
        self.builder
            .add_phi_incoming(merge, result, lhs_block, false_val)?;
        self.builder
            .add_phi_incoming(merge, result, rhs_block, rhs_val)?;

        Some(result)
    }

    pub(crate) fn lower_logical_or(&mut self, lhs: &HirExpr, rhs: &HirExpr) -> Option<IrId> {
        // Short-circuit OR: if lhs is true, don't evaluate rhs.
        let eval_rhs = self.builder.create_block()?;
        let merge = self.builder.create_block()?;

        let lhs_val = self.lower_expression(lhs)?;
        let lhs_val = self.truth_of(lhs_val, lhs.ty)?;

        // Build true_val before branching so it lives in this block's scope.
        let true_val = self.builder.build_bool(true)?;

        // Capture the block LHS was evaluated in, before branching.
        let lhs_block = self.builder.current_block()?;

        self.builder.build_cond_branch(lhs_val, merge, eval_rhs)?;
        let before_rhs = self.symbol_map.clone();

        self.builder.switch_to_block(eval_rhs);
        let rhs_val = self.lower_expression(rhs)?;
        let rhs_val = self.truth_of(rhs_val, rhs.ty)?;
        let rhs_block = self.builder.current_block()?;
        self.builder.build_branch(merge)?;

        self.builder.switch_to_block(merge);
        self.merge_one_sided_bindings(&before_rhs, merge, lhs_block, rhs_block);
        let result = self.builder.build_phi(merge, IrType::Bool)?;
        // lhs_block is where we came from if LHS was true (short-circuit path)
        self.builder
            .add_phi_incoming(merge, result, lhs_block, true_val)?;
        self.builder
            .add_phi_incoming(merge, result, rhs_block, rhs_val)?;

        Some(result)
    }

    /// Lower `Null<prim>` equality. The nullable is a DynamicValue box, so the
    /// generic compare would test the box pointer against the value. Routes
    /// Optional<Int|Float|Bool> vs bare prim (either order) and Optional vs
    /// Optional through null-guarded tag-aware runtime compares. Returns None
    /// when the shape doesn't apply (caller falls through to the generic
    /// compare); `x == null` never reaches here (HirExprKind::Null operands are
    /// excluded at the call site).
    pub(crate) fn lower_nullable_prim_eq(
        &mut self,
        op: &HirBinaryOp,
        lhs: &HirExpr,
        rhs: &HirExpr,
    ) -> Option<IrId> {
        use crate::tast::TypeKind;
        #[derive(Clone, Copy, PartialEq)]
        enum Prim {
            Int,
            Float,
            Bool,
            /// The native i64 behind haxe.Int64: an Int box with a 64-bit payload.
            Int64,
        }
        let classify = |me: &Self, ty: crate::tast::TypeId| -> (Option<Prim>, Option<Prim>) {
            // (optional_inner_prim, bare_prim)
            let tt = me.type_table;
            // An abstract compares as the type it stores.
            let ty = match tt.get(ty).map(|t| &t.kind) {
                Some(TypeKind::Abstract { .. }) if !me.is_int64_type(ty) => {
                    me.resolve_storage_type(ty)
                }
                _ => ty,
            };
            let prim_of = |t: crate::tast::TypeId| match tt.get(t).map(|x| &x.kind) {
                Some(TypeKind::Int) => Some(Prim::Int),
                Some(TypeKind::Float) => Some(Prim::Float),
                Some(TypeKind::Bool) => Some(Prim::Bool),
                _ if me.is_int64_type(t) => Some(Prim::Int64),
                _ => None,
            };
            match tt.get(ty).map(|t| &t.kind) {
                Some(TypeKind::Optional { inner_type }) => (prim_of(*inner_type), None),
                _ => (None, prim_of(ty)),
            }
        };
        if let Some(eq) = self.lower_null_int_eq(op, lhs, rhs) {
            return eq;
        }
        let (lhs_opt, lhs_bare) = classify(self, lhs.ty);
        let (rhs_opt, rhs_bare) = classify(self, rhs.ty);

        let ptr_u8 = IrType::Ptr(Box::new(IrType::U8));
        // Widen a bare prim register for the helper ABI.
        let widen_int = |me: &mut Self, reg: IrId, from: Prim| -> Option<IrId> {
            match from {
                Prim::Int => me.builder.build_cast(reg, IrType::I32, IrType::I64),
                Prim::Bool => me.builder.build_cast(reg, IrType::Bool, IrType::I64),
                Prim::Int64 => Some(reg),
                Prim::Float => None, // routed to the float helper instead
            }
        };
        let widen_float = |me: &mut Self, reg: IrId, from: Prim| -> Option<IrId> {
            match from {
                Prim::Float => Some(reg), // Haxe Float is already f64
                Prim::Int => me.builder.build_cast(reg, IrType::I32, IrType::F64),
                Prim::Int64 => me.builder.build_cast(reg, IrType::I64, IrType::F64),
                Prim::Bool => me.builder.build_cast(reg, IrType::Bool, IrType::F64),
            }
        };
        // The null-eq helpers take the Optional operand as a *DynamicValue box
        // pointer. Most Optional<prim> values already are one (a variable, a
        // user-fn return), but some stdlib calls return a raw primitive despite
        // a Null<T> type — Std.parseInt returns i64 (i64::MIN = null) — and the
        // helper would dereference that raw value as a pointer. Detect "raw" by
        // the register not being a pointer and box it, as `var x:Null<T> = ...`
        // would.
        let box_if_raw = |me: &mut Self, reg: IrId, inner: Prim| -> Option<IrId> {
            if matches!(me.builder.get_register_type(reg), Some(IrType::Ptr(_))) {
                return Some(reg);
            }
            if me.builder.get_register_type(reg) == Some(IrType::NullInt) {
                return me.null_int_to_dynamic(reg);
            }
            let boxed_ptr = IrType::Ptr(Box::new(IrType::U8));
            let (name, arg_ty) = match inner {
                Prim::Int | Prim::Int64 => ("haxe_box_int_ptr", IrType::I64),
                Prim::Bool => ("haxe_box_bool_ptr", IrType::Bool),
                Prim::Float => ("haxe_box_float_ptr", IrType::F64),
            };
            let cur = me
                .builder
                .get_register_type(reg)
                .unwrap_or_else(|| arg_ty.clone());
            let v = if cur != arg_ty {
                me.builder.build_cast(reg, cur, arg_ty.clone())?
            } else {
                reg
            };
            let f = me.get_or_register_extern_function(name, vec![arg_ty], boxed_ptr.clone());
            me.builder.build_call_direct(f, vec![v], boxed_ptr)
        };

        // Dynamic vs Optional<prim>: coerce the Dynamic side to the Optional's
        // inner primitive and compare tag-aware against the box. `classify`
        // returns (None, None) for Dynamic, so this shape is otherwise
        // invisible to the match below and would fall through to a raw
        // pointer compare.
        let lhs_is_dyn = matches!(
            self.type_table.get(lhs.ty).map(|t| &t.kind),
            Some(TypeKind::Dynamic)
        );
        let rhs_is_dyn = matches!(
            self.type_table.get(rhs.ty).map(|t| &t.kind),
            Some(TypeKind::Dynamic)
        );
        if lhs_is_dyn != rhs_is_dyn {
            if let Some(inner) = if rhs_is_dyn { lhs_opt } else { rhs_opt } {
                let opt_first = rhs_is_dyn; // Optional is on the left iff rhs is Dynamic
                let opt_expr = if opt_first { lhs } else { rhs };
                let dyn_expr = if opt_first { rhs } else { lhs };
                let opt_reg = self.lower_expression(opt_expr)?;
                let opt_reg = box_if_raw(self, opt_reg, inner)?;
                let dyn_reg = self.lower_expression(dyn_expr)?;
                let use_float = inner == Prim::Float;
                let (coerce_name, coerce_ret) = if use_float {
                    ("haxe_coerce_dynamic_to_float", IrType::F64)
                } else {
                    ("haxe_coerce_dynamic_to_int", IrType::I64)
                };
                let cf = self.get_or_register_extern_function(
                    coerce_name,
                    vec![ptr_u8.clone()],
                    coerce_ret.clone(),
                );
                let coerced =
                    self.builder
                        .build_call_direct(cf, vec![dyn_reg], coerce_ret.clone())?;
                let eq_name = if use_float {
                    "haxe_null_float_eq"
                } else {
                    "haxe_null_int_eq"
                };
                let f = self.get_or_register_extern_function(
                    eq_name,
                    vec![ptr_u8, coerce_ret],
                    IrType::Bool,
                );
                let eq = self
                    .builder
                    .build_call_direct(f, vec![opt_reg, coerced], IrType::Bool)?;
                if matches!(op, HirBinaryOp::Ne) {
                    let ffalse = self.builder.build_bool(false)?;
                    return self.builder.build_cmp(CompareOp::Eq, eq, ffalse);
                }
                return Some(eq);
            }
        }

        let eq_result = match (lhs_opt, lhs_bare, rhs_opt, rhs_bare) {
            // Optional<prim> vs bare prim (either order)
            (Some(inner), _, None, Some(bare)) | (None, Some(bare), Some(inner), _) => {
                let opt_first = lhs_opt.is_some();
                let (opt_expr, bare_expr) = if opt_first { (lhs, rhs) } else { (rhs, lhs) };
                let opt_reg = self.lower_expression(opt_expr)?;
                let opt_reg = box_if_raw(self, opt_reg, inner)?;
                let bare_reg = self.lower_expression(bare_expr)?;
                let use_float = inner == Prim::Float || bare == Prim::Float;
                if use_float {
                    let v = widen_float(self, bare_reg, bare)?;
                    let f = self.get_or_register_extern_function(
                        "haxe_null_float_eq",
                        vec![ptr_u8, IrType::F64],
                        IrType::Bool,
                    );
                    self.builder
                        .build_call_direct(f, vec![opt_reg, v], IrType::Bool)?
                } else {
                    let v = widen_int(self, bare_reg, bare)?;
                    let f = self.get_or_register_extern_function(
                        "haxe_null_int_eq",
                        vec![ptr_u8, IrType::I64],
                        IrType::Bool,
                    );
                    self.builder
                        .build_call_direct(f, vec![opt_reg, v], IrType::Bool)?
                }
            }
            // Optional<prim> vs Optional<prim>
            (Some(li), _, Some(ri), _) => {
                let lreg = self.lower_expression(lhs)?;
                let lreg = box_if_raw(self, lreg, li)?;
                let rreg = self.lower_expression(rhs)?;
                let rreg = box_if_raw(self, rreg, ri)?;
                let name = if li == Prim::Float || ri == Prim::Float {
                    "haxe_null_null_eq_float"
                } else {
                    "haxe_null_null_eq_int"
                };
                let f = self.get_or_register_extern_function(
                    name,
                    vec![ptr_u8.clone(), ptr_u8],
                    IrType::Bool,
                );
                self.builder
                    .build_call_direct(f, vec![lreg, rreg], IrType::Bool)?
            }
            _ => return None,
        };

        if matches!(op, HirBinaryOp::Ne) {
            let f = self.builder.build_bool(false)?;
            self.builder.build_cmp(CompareOp::Eq, eq_result, f)
        } else {
            Some(eq_result)
        }
    }

    /// `==`/`!=` with a `Null<Int>` side, against another `Null<Int>`, an Int,
    /// a Bool, a Float or a Dynamic: null equals only null. `None` when the
    /// shape does not apply; `Some(None)` when lowering failed.
    fn lower_null_int_eq(
        &mut self,
        op: &HirBinaryOp,
        lhs: &HirExpr,
        rhs: &HirExpr,
    ) -> Option<Option<IrId>> {
        use crate::tast::TypeKind;
        let lhs_ni = self.is_null_int_type(lhs.ty);
        let rhs_ni = self.is_null_int_type(rhs.ty);
        if !lhs_ni && !rhs_ni {
            return None;
        }
        let (ni_expr, other_expr) = if lhs_ni { (lhs, rhs) } else { (rhs, lhs) };
        let other_dyn = matches!(
            self.type_table
                .get(self.resolve_through_aliases(other_expr.ty))
                .map(|t| &t.kind),
            Some(TypeKind::Dynamic)
        );
        let other_ir = self.convert_type(other_expr.ty);
        let applies = other_dyn
            || matches!(
                other_ir,
                IrType::NullInt | IrType::I32 | IrType::Bool | IrType::F64 | IrType::F32
            );
        if !applies {
            return None;
        }
        Some(self.lower_null_int_eq_operands(op, ni_expr, other_expr, other_dyn, &other_ir))
    }

    fn lower_null_int_eq_operands(
        &mut self,
        op: &HirBinaryOp,
        ni_expr: &HirExpr,
        other_expr: &HirExpr,
        other_dyn: bool,
        other_ir: &IrType,
    ) -> Option<IrId> {
        let ni_reg = self.lower_expression(ni_expr)?;
        let ni_reg = self.to_null_int(ni_reg)?;
        let other_reg = self.lower_expression(other_expr)?;
        let other_reg_ty = self.builder.get_register_type(other_reg);
        let eq = if other_dyn && other_reg_ty != Some(IrType::NullInt) {
            // The runtime reads the Dynamic side as its box or raw slot.
            let tag = self.builder.build_const(IrValue::I32(
                rayzor_runtime::type_system::ValueTag::NullInt as i32,
            ))?;
            let ptr_void = IrType::Ptr(Box::new(IrType::Void));
            let other_ptr = self.coerce_reg_to(other_reg, &ptr_void)?;
            // The tag reads the bits, `NULL_INT` included.
            let bits = self
                .builder
                .build_cast(ni_reg, IrType::NullInt, IrType::I64)?;
            let f = self.get_or_register_extern_function(
                "haxe_dynamic_equals_typed",
                vec![IrType::I64, IrType::I32, ptr_void],
                IrType::Bool,
            );
            self.builder
                .build_call_direct(f, vec![bits, tag, other_ptr], IrType::Bool)?
        } else if matches!(other_ir, IrType::F64 | IrType::F32) {
            let is_null = self.null_int_is_null(ni_reg)?;
            let value = self.null_int_to_ir(ni_reg, &IrType::F64)?;
            let other = match other_reg_ty {
                Some(IrType::F32) => {
                    self.builder
                        .build_cast(other_reg, IrType::F32, IrType::F64)?
                }
                _ => other_reg,
            };
            let same = self.builder.build_cmp(CompareOp::Eq, value, other)?;
            let no = self.builder.build_bool(false)?;
            let present = self.builder.build_cmp(CompareOp::Eq, is_null, no)?;
            self.builder.build_binop(BinaryOp::And, present, same)?
        } else {
            let other = self.to_null_int(other_reg)?;
            self.builder.build_cmp(CompareOp::Eq, ni_reg, other)?
        };
        if matches!(op, HirBinaryOp::Ne) {
            let no = self.builder.build_bool(false)?;
            self.builder.build_cmp(CompareOp::Eq, eq, no)
        } else {
            Some(eq)
        }
    }

    /// `a ?? b` with `a` a `Null<Int>`: `a` unless it holds `NULL_INT`.
    fn lower_null_int_coalesce(
        &mut self,
        lhs: &HirExpr,
        rhs: &HirExpr,
        result_ty: TypeId,
    ) -> Option<IrId> {
        let lhs_pass = self.builder.create_block()?;
        let eval_rhs = self.builder.create_block()?;
        let merge = self.builder.create_block()?;

        let lhs_val = self.lower_expression(lhs)?;
        let lhs_val = self.to_null_int(lhs_val)?;
        let null = self.builder.build_null_int()?;
        let present = self.builder.build_cmp(CompareOp::Ne, lhs_val, null)?;
        self.builder
            .build_cond_branch(present, lhs_pass, eval_rhs)?;

        let result_type = self.convert_type(result_ty);
        self.builder.switch_to_block(lhs_pass);
        let lhs_final = self.null_int_to_ir(lhs_val, &result_type)?;
        let lhs_pass_block = self.builder.current_block()?;
        self.builder.build_branch(merge)?;

        self.builder.switch_to_block(eval_rhs);
        let before_rhs = self.symbol_map.clone();
        let rhs_incoming = self.lower_null_coal_rhs(rhs, result_ty, merge)?;
        self.finish_null_coalesce(
            merge,
            result_type,
            (lhs_pass_block, lhs_final),
            rhs_incoming,
            &before_rhs,
        )
    }

    /// `b` of `a ?? b` in the result's representation, branching to `merge`;
    /// `None` inside when `b` never completes (`?? throw e`).
    fn lower_null_coal_rhs(
        &mut self,
        rhs: &HirExpr,
        result_ty: TypeId,
        merge: IrBlockId,
    ) -> Option<Option<(IrBlockId, IrId)>> {
        let rhs_val = self.lower_expression(rhs);
        if self.is_terminated() {
            return Some(None);
        }
        let rhs_val = self.coerce_null_coal_operand(rhs_val?, rhs.ty, result_ty)?;
        let rhs_block = self.builder.current_block()?;
        self.builder.build_branch(merge)?;
        Some(Some((rhs_block, rhs_val)))
    }

    fn finish_null_coalesce(
        &mut self,
        merge: IrBlockId,
        result_type: IrType,
        lhs_incoming: (IrBlockId, IrId),
        rhs_incoming: Option<(IrBlockId, IrId)>,
        before_rhs: &BTreeMap<SymbolId, IrId>,
    ) -> Option<IrId> {
        self.builder.switch_to_block(merge);
        match rhs_incoming {
            Some((rhs_block, _)) => {
                self.merge_one_sided_bindings(before_rhs, merge, lhs_incoming.0, rhs_block)
            }
            None => self.symbol_map = before_rhs.clone(),
        }
        let result = self.builder.build_phi(merge, result_type)?;
        self.builder
            .add_phi_incoming(merge, result, lhs_incoming.0, lhs_incoming.1)?;
        if let Some((block, value)) = rhs_incoming {
            self.builder.add_phi_incoming(merge, result, block, value)?;
        }
        Some(result)
    }

    /// A `??` operand as the result's representation: a box for a nullable
    /// result, the opened and converted scalar for a plain one.
    fn coerce_null_coal_operand(
        &mut self,
        value: IrId,
        from_ty: TypeId,
        result_ty: TypeId,
    ) -> Option<IrId> {
        let want = self.convert_type(result_ty);
        let Some(have) = self.builder.get_register_type(value) else {
            return Some(value);
        };
        if have == want {
            return Some(value);
        }
        if have == IrType::NullInt || want == IrType::NullInt {
            return self.coerce_null_int(value, &want).or(Some(value));
        }
        let scalar = |t: &IrType| {
            matches!(
                t,
                IrType::I32 | IrType::I64 | IrType::F32 | IrType::F64 | IrType::Bool
            )
        };
        match (&have, &want) {
            (IrType::Ptr(_), w) if scalar(w) => {
                let inner = match self.type_table.get(from_ty).map(|t| &t.kind) {
                    Some(TypeKind::Optional { inner_type }) => *inner_type,
                    _ => return Some(value),
                };
                let opened = self
                    .maybe_unbox_optional(value, from_ty, inner)
                    .unwrap_or(value);
                match self.builder.get_register_type(opened) {
                    Some(h) if h != want && scalar(&h) => {
                        self.builder.build_cast(opened, h, want.clone())
                    }
                    _ => Some(opened),
                }
            }
            (h, IrType::Ptr(_)) if scalar(h) => {
                let wants_float = matches!(
                    self.type_table.get(result_ty).map(|t| &t.kind),
                    Some(TypeKind::Optional { inner_type })
                        if matches!(
                            self.type_table.get(*inner_type).map(|t| &t.kind),
                            Some(TypeKind::Float)
                        )
                );
                let value = if wants_float && matches!(h, IrType::I32 | IrType::I64) {
                    self.builder.build_cast(value, h.clone(), IrType::F64)?
                } else {
                    value
                };
                self.maybe_box_for_optional(value, from_ty, result_ty)
                    .or_else(|| self.maybe_box_value(value, from_ty, result_ty))
                    .or(Some(value))
            }
            (h, w) if scalar(h) && scalar(w) => {
                self.builder.build_cast(value, h.clone(), w.clone())
            }
            (IrType::Ptr(_), IrType::Ptr(_)) => self.builder.build_bitcast(value, want.clone()),
            _ => Some(value),
        }
    }

    pub(crate) fn lower_null_coalesce(
        &mut self,
        lhs: &HirExpr,
        rhs: &HirExpr,
        result_ty: TypeId,
    ) -> Option<IrId> {
        if self.is_null_int_type(lhs.ty) {
            return self.lower_null_int_coalesce(lhs, rhs, result_ty);
        }
        let result_type = self.convert_type(result_ty);
        let lhs_val = self.lower_expression(lhs)?;
        // A raw scalar is never null: `b` is not evaluated.
        if matches!(
            self.builder.get_register_type(lhs_val),
            Some(IrType::I32 | IrType::F32 | IrType::F64 | IrType::Bool)
        ) {
            return self.coerce_null_coal_operand(lhs_val, lhs.ty, result_ty);
        }

        // Intermediary blocks (as for ternary) avoid Cranelift phi issues when
        // br_if targets a merge block directly.
        let lhs_pass = self.builder.create_block()?;
        let eval_rhs = self.builder.create_block()?;
        let merge = self.builder.create_block()?;

        // The test is on the box, not its payload: a boxed `false` is not null.
        // A tag-only enum's null is `NULL_INT`.
        let is_not_null = if self.is_tag_only_enum_type(lhs.ty) {
            let is_null = self.enum_tag_is_null(lhs_val)?;
            let no = self.builder.build_bool(false)?;
            self.builder.build_cmp(CompareOp::Eq, is_null, no)?
        } else {
            let zero = self.builder.build_const(IrValue::I64(0))?;
            self.builder.build_cmp(CompareOp::Ne, lhs_val, zero)?
        };
        self.builder
            .build_cond_branch(is_not_null, lhs_pass, eval_rhs)?;

        self.builder.switch_to_block(lhs_pass);
        let lhs_final = self.coerce_null_coal_operand(lhs_val, lhs.ty, result_ty)?;
        let lhs_pass_block = self.builder.current_block()?;
        self.builder.build_branch(merge)?;

        self.builder.switch_to_block(eval_rhs);
        let before_rhs = self.symbol_map.clone();
        let rhs_incoming = self.lower_null_coal_rhs(rhs, result_ty, merge)?;
        self.finish_null_coalesce(
            merge,
            result_type,
            (lhs_pass_block, lhs_final),
            rhs_incoming,
            &before_rhs,
        )
    }

    pub(crate) fn lower_conditional(
        &mut self,
        cond: &HirExpr,
        then_expr: &HirExpr,
        else_expr: &HirExpr,
    ) -> Option<IrId> {
        self.lower_conditional_typed(cond, then_expr, else_expr, None)
    }

    pub(crate) fn lower_conditional_typed(
        &mut self,
        cond: &HirExpr,
        then_expr: &HirExpr,
        else_expr: &HirExpr,
        result_ty: Option<TypeId>,
    ) -> Option<IrId> {
        let then_block = self.builder.create_block()?;
        let else_block = self.builder.create_block()?;
        let merge_block = self.builder.create_block()?;
        let cond_val = self.lower_expression(cond)?;
        let cond_val = self.truth_of(cond_val, cond.ty)?;

        // Snapshot symbol_map before branches so each branch can be lowered
        // against the same starting bindings -- after the condition, whose
        // side effects (`a++ > 0`) both branches see.
        let symbol_map_before = self.symbol_map.clone();

        // Branch-phi for effectful Call results.
        //
        // Cranelift's egraph elaboration panics when an effectful instruction's
        // dest is referenced by another instruction in a different block (i.e.,
        // a cross-block direct SSA reference). Classic trigger:
        //
        //     v = call @effectful_extern    (in cond_eval block)
        //     brif cond, then, else
        //     then: <use v>                 <-- cross-block use of v
        //
        // Route v through a phi/block-arg at branch entry to sidestep this.
        let cond_eval_block = self.builder.current_block()?;
        let effectful_call_result_regs: BTreeSet<IrId> = {
            let mut regs = BTreeSet::new();
            if let Some(func) = self.builder.current_function() {
                if let Some(block) = func.cfg.blocks.get(&cond_eval_block) {
                    for inst in &block.instructions {
                        match inst {
                            IrInstruction::CallDirect { dest: Some(d), .. }
                            | IrInstruction::CallIndirect { dest: Some(d), .. } => {
                                regs.insert(*d);
                            }
                            _ => {}
                        }
                    }
                }
            }
            regs
        };

        let mut branch_phi_rebind: Vec<(SymbolId, IrId, IrId)> = Vec::new();
        if !effectful_call_result_regs.is_empty() {
            let mut candidates: Vec<(SymbolId, IrId)> = symbol_map_before
                .iter()
                .filter(|(_, r)| effectful_call_result_regs.contains(r))
                .map(|(s, r)| (*s, *r))
                .collect();
            candidates.sort_by_key(|(s, _)| *s);

            for (sym, reg) in candidates {
                let var_ty = match self.builder.get_register_type(reg) {
                    Some(t) => t,
                    None => continue,
                };
                if !matches!(
                    var_ty,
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
                        | IrType::Ptr(_)
                ) {
                    continue;
                }
                let then_phi = match self.builder.build_phi(then_block, var_ty.clone()) {
                    Some(p) => p,
                    None => continue,
                };
                self.builder
                    .add_phi_incoming(then_block, then_phi, cond_eval_block, reg);
                let else_phi = match self.builder.build_phi(else_block, var_ty.clone()) {
                    Some(p) => p,
                    None => continue,
                };
                self.builder
                    .add_phi_incoming(else_block, else_phi, cond_eval_block, reg);
                if let Some(func) = self.builder.current_function_mut() {
                    if let Some(local) = func.locals.get(&reg).cloned() {
                        func.locals.insert(
                            then_phi,
                            crate::ir::IrLocal {
                                name: format!("{}_then_branchphi", local.name),
                                ty: var_ty.clone(),
                                mutable: local.mutable,
                                source_location: local.source_location,
                                allocation: crate::ir::AllocationHint::Register,
                            },
                        );
                        func.locals.insert(
                            else_phi,
                            crate::ir::IrLocal {
                                name: format!("{}_else_branchphi", local.name),
                                ty: var_ty,
                                mutable: local.mutable,
                                source_location: local.source_location,
                                allocation: crate::ir::AllocationHint::Register,
                            },
                        );
                    }
                }
                branch_phi_rebind.push((sym, then_phi, else_phi));
            }
        }

        self.builder
            .build_cond_branch(cond_val, then_block, else_block)?;

        self.builder.switch_to_block(then_block);
        // Rebind effectful-call-bound symbols to the then-branch phi.
        for (sym, then_phi, _) in &branch_phi_rebind {
            self.symbol_map.insert(*sym, *then_phi);
        }
        let mut then_val = self.lower_expression(then_expr);
        let then_terminated = self.is_terminated();
        // Box primitive values for Optional<primitive> result types
        if !then_terminated {
            if let (Some(val), Some(rty)) = (then_val, result_ty) {
                let val = self.convert_dynamic_if_result(val, then_expr.ty, rty)?;
                then_val = Some(val);
                if let Some(boxed) = self.maybe_box_for_optional(val, then_expr.ty, rty) {
                    then_val = Some(boxed);
                }
            }
            // Branch building is deferred until after type harmonization.
        }
        let then_end_block = self.builder.current_block()?;
        let symbol_map_after_then = self.symbol_map.clone();

        // Reset to before-branch state.
        self.symbol_map = symbol_map_before.clone();
        // Rebind effectful-call-bound symbols to the else-branch phi.
        for (sym, _, else_phi) in &branch_phi_rebind {
            self.symbol_map.insert(*sym, *else_phi);
        }
        self.builder.switch_to_block(else_block);
        let mut else_val = self.lower_expression(else_expr);
        let else_terminated = self.is_terminated();
        // Box primitive values for Optional<primitive> result types
        if !else_terminated {
            if let (Some(val), Some(rty)) = (else_val, result_ty) {
                let val = self.convert_dynamic_if_result(val, else_expr.ty, rty)?;
                else_val = Some(val);
                if let Some(boxed) = self.maybe_box_for_optional(val, else_expr.ty, rty) {
                    else_val = Some(boxed);
                }
            }
            // Branch building is deferred until after type harmonization.
        }
        let else_end_block = self.builder.current_block()?;
        let symbol_map_after_else = self.symbol_map.clone();

        // Type harmonization: if one branch produces Ptr (e.g. null) and other produces
        // a primitive (e.g. i64 from field access), box the primitive to make the phi valid.
        // This handles Null<T> return types where if(x==null) null else x.field merges
        // incompatible types.
        if let (Some(tv), Some(ev)) = (then_val, else_val) {
            if !then_terminated && !else_terminated {
                let then_rty = self.builder.get_register_type(tv);
                let else_rty = self.builder.get_register_type(ev);
                let then_is_ptr = matches!(then_rty, Some(IrType::Ptr(_)));
                let else_is_ptr = matches!(else_rty, Some(IrType::Ptr(_)));
                let then_is_prim = matches!(
                    then_rty,
                    Some(IrType::I32 | IrType::I64 | IrType::F64 | IrType::F32 | IrType::Bool)
                );
                let else_is_prim = matches!(
                    else_rty,
                    Some(IrType::I32 | IrType::I64 | IrType::F64 | IrType::F32 | IrType::Bool)
                );

                // When the conditional's own result type is a concrete scalar,
                // harmonise down to that scalar instead of boxing the live branch
                // up to a pointer: the pointer side is a synthesised null for a
                // missing else (tast_to_hir::make_null_literal) and is never the
                // value the expression yields, while boxing it leaves a dead phi
                // fed by haxe_box_float_ptr that allocates on every execution
                // (haxe_box_* is invisible to insert_free.rs). Skipping the
                // harmonisation is not an option — the phi would merge f64 with
                // Ptr. Null<T> cases such as `if (x == null) null else x.field`
                // have a Dynamic/Null result type and keep the boxing path. An
                // erased type parameter is a raw slot whose null is zero too.
                let result_is_scalar = result_ty
                    .and_then(|t| self.type_table.get(t))
                    .map(|t| {
                        matches!(
                            t.kind,
                            TypeKind::Float
                                | TypeKind::Int
                                | TypeKind::Bool
                                | TypeKind::TypeParameter { .. }
                        )
                    })
                    .unwrap_or(false);
                // A tag-only enum result takes `NULL_INT` for the null side.
                let result_is_tag_enum = result_ty.is_some_and(|t| self.is_tag_only_enum_type(t));

                // ...and only when the pointer side is literally `null`. A pointer
                // branch carrying a real value (e.g. `x` in `(x == null) ? 0 : x`
                // where x is Null<Int>) must keep the box/unbox path; zeroing it
                // there would silently yield the wrong value.
                let then_is_null_lit = matches!(then_expr.kind, HirExprKind::Null);
                let else_is_null_lit = matches!(else_expr.kind, HirExprKind::Null);

                // An enum with a payload, an object or a structure carried in a
                // scalar register is already a nullable reference: the null
                // arm is that register's zero, and the value stays unboxed.
                let is_scalar_reference = |this: &Self, ty: TypeId| {
                    let mut ty = this.resolve_through_aliases(ty);
                    if let Some(TypeKind::Optional { inner_type }) =
                        this.type_table.get(ty).map(|t| &t.kind)
                    {
                        ty = this.resolve_through_aliases(*inner_type);
                    }
                    if let Some(TypeKind::GenericInstance { base_type, .. }) =
                        this.type_table.get(ty).map(|t| &t.kind)
                    {
                        ty = *base_type;
                    }
                    !this.is_tag_only_enum_type(ty)
                        && matches!(
                            this.type_table.get(ty).map(|t| &t.kind),
                            Some(
                                TypeKind::Enum { .. }
                                    | TypeKind::Class { .. }
                                    | TypeKind::Anonymous { .. }
                            )
                        )
                };
                let then_reference_beside_null = then_is_prim
                    && else_is_ptr
                    && else_is_null_lit
                    && is_scalar_reference(self, then_expr.ty);
                let else_reference_beside_null = else_is_prim
                    && then_is_ptr
                    && then_is_null_lit
                    && is_scalar_reference(self, else_expr.ty);

                // A `Null<Int>` arm meeting another shape: both take the
                // result's type, or `NullInt` when there is none.
                let then_ni = then_rty == Some(IrType::NullInt);
                let else_ni = else_rty == Some(IrType::NullInt);
                if then_reference_beside_null || else_reference_beside_null {
                    let (null_block, scalar_ty) = if then_reference_beside_null {
                        (else_end_block, then_rty.clone().unwrap())
                    } else {
                        (then_end_block, else_rty.clone().unwrap())
                    };
                    self.builder.switch_to_block(null_block);
                    if let Some(z) = self.zero_of_ir_type(&scalar_ty) {
                        if then_reference_beside_null {
                            else_val = Some(z);
                        } else {
                            then_val = Some(z);
                        }
                    }
                } else if then_ni != else_ni {
                    // Against a scalar arm the result is Null<Int> even when the
                    // expression's type decayed to a pointer: boxing the
                    // Null<Int> arm would leave a pointer in a scalar phi.
                    let other_scalar = matches!(
                        if then_ni { &else_rty } else { &then_rty },
                        Some(IrType::I32 | IrType::I64 | IrType::Bool)
                    );
                    let result_ir = result_ty
                        .map(|t| self.convert_type(t))
                        .filter(|t| *t != IrType::NullInt)
                        .filter(|t| !(other_scalar && matches!(t, IrType::Ptr(_))));
                    let (ni_block, ni_val, other_block, other_val) = if then_ni {
                        (then_end_block, tv, else_end_block, ev)
                    } else {
                        (else_end_block, ev, then_end_block, tv)
                    };
                    let (ni_out, other_out) = match &result_ir {
                        Some(target) => {
                            self.builder.switch_to_block(ni_block);
                            let out = self.null_int_to_ir(ni_val, target);
                            self.builder.switch_to_block(other_block);
                            (out, self.coerce_null_int(other_val, target))
                        }
                        None => {
                            self.builder.switch_to_block(other_block);
                            (Some(ni_val), self.to_null_int(other_val))
                        }
                    };
                    let (ni_out, other_out) =
                        (ni_out.unwrap_or(ni_val), other_out.unwrap_or(other_val));
                    if then_ni {
                        then_val = Some(ni_out);
                        else_val = Some(other_out);
                    } else {
                        else_val = Some(ni_out);
                        then_val = Some(other_out);
                    }
                } else if (result_is_scalar || result_is_tag_enum)
                    && then_is_ptr
                    && else_is_prim
                    && then_is_null_lit
                {
                    let cur = self.builder.current_block();
                    self.builder.switch_to_block(then_end_block);
                    let z = if result_is_tag_enum {
                        self.builder.build_const(IrValue::null_int())
                    } else {
                        result_ty
                            .and_then(|t| self.type_param_null(t))
                            .or_else(|| self.zero_of_ir_type(&else_rty.clone().unwrap()))
                    };
                    if let Some(z) = z {
                        then_val = Some(z);
                    }
                    if let Some(c) = cur {
                        self.builder.switch_to_block(c);
                    }
                } else if (result_is_scalar || result_is_tag_enum)
                    && else_is_ptr
                    && then_is_prim
                    && else_is_null_lit
                {
                    let cur = self.builder.current_block();
                    self.builder.switch_to_block(else_end_block);
                    let z = if result_is_tag_enum {
                        self.builder.build_const(IrValue::null_int())
                    } else {
                        result_ty
                            .and_then(|t| self.type_param_null(t))
                            .or_else(|| self.zero_of_ir_type(&then_rty.clone().unwrap()))
                    };
                    if let Some(z) = z {
                        else_val = Some(z);
                    }
                    if let Some(c) = cur {
                        self.builder.switch_to_block(c);
                    }
                } else if then_is_ptr && else_is_prim {
                    // Box the else value (primitive) to match the then pointer
                    self.builder.switch_to_block(else_end_block);
                    let boxed = self.box_conditional_arm(
                        ev,
                        else_expr.ty,
                        else_rty.unwrap(),
                        result_ty,
                        then_rty.as_ref().unwrap(),
                    );
                    if let Some(b) = boxed {
                        else_val = Some(b);
                    }
                } else if else_is_ptr && then_is_prim {
                    // Box the then value (primitive) to match the else pointer
                    self.builder.switch_to_block(then_end_block);
                    let boxed = self.box_conditional_arm(
                        tv,
                        then_expr.ty,
                        then_rty.unwrap(),
                        result_ty,
                        else_rty.as_ref().unwrap(),
                    );
                    if let Some(b) = boxed {
                        then_val = Some(b);
                    }
                }
            }
        }

        // Per-branch interface wrap for divergent-class conditionals. When the
        // two branches are different concrete classes upcast to a shared
        // interface, phi-ing the raw objects and wrapping once downstream binds
        // every vtable slot to the then-branch's class (find_common_supertype
        // returns the first type), so the else branch's object dispatches through
        // the wrong method table. Wrapping inside each branch block makes the phi
        // merge two already-correct fat pointers.
        let mut branch_iface_wrapped = false;
        if !then_terminated && !else_terminated {
            if let (Some(tv), Some(ev)) = (then_val, else_val) {
                if let (Some(tc), Some(ec)) = (
                    self.get_class_symbol(then_expr.ty),
                    self.get_class_symbol(else_expr.ty),
                ) {
                    if tc != ec {
                        if let Some(iface) = self.shared_interface_for(tc, ec) {
                            self.builder.switch_to_block(then_end_block);
                            if let Some(w) = self.wrap_in_interface_fat_ptr(tv, tc, iface) {
                                self.interface_wrapped_args.insert(w);
                                then_val = Some(w);
                                branch_iface_wrapped = true;
                            }
                            self.builder.switch_to_block(else_end_block);
                            if let Some(w) = self.wrap_in_interface_fat_ptr(ev, ec, iface) {
                                self.interface_wrapped_args.insert(w);
                                else_val = Some(w);
                            }
                        }
                    }
                }
            }
        }

        // Arms of different scalar types under an erased type parameter's
        // result (a Bool beside an Int, as a refined GADT switch yields) share
        // no representation, so each is encoded as a word before the merge.
        if crate::debug_flags::erased_words()
            && !then_terminated
            && !else_terminated
            && result_ty.is_some_and(|t| {
                matches!(
                    self.type_table
                        .get(self.resolve_through_aliases(t))
                        .map(|ty| &ty.kind),
                    Some(TypeKind::TypeParameter { .. })
                )
            })
            && let (Some(tv), Some(ev)) = (then_val, else_val)
        {
            let scalar = |ty: Option<IrType>| {
                matches!(
                    ty,
                    Some(IrType::I32 | IrType::Bool | IrType::F64 | IrType::F32)
                )
            };
            let (then_ir, else_ir) = (
                self.builder.get_register_type(tv),
                self.builder.get_register_type(ev),
            );
            if scalar(then_ir.clone()) && scalar(else_ir.clone()) && then_ir != else_ir {
                self.builder.switch_to_block(then_end_block);
                if let Some(word) = self.into_word(tv) {
                    then_val = Some(word);
                }
                self.builder.switch_to_block(else_end_block);
                if let Some(word) = self.into_word(ev) {
                    else_val = Some(word);
                }
            }
        }

        // A result of type parameter `T`, or an arm that is the erased `?T`
        // slot, makes both arms that slot: an arm left in another
        // representation (a parameter's raw `i64`) would merge with the other's
        // and reinterpret wrongly once `T` is bound.
        let arm_slot = [then_val, else_val].into_iter().flatten().find_map(|reg| {
            match self.builder.get_register_type(reg) {
                Some(ty @ IrType::TypeVar(_)) => Some(ty),
                _ => None,
            }
        });
        let result_slot = result_ty
            .map(|t| self.convert_type(t))
            .filter(|ty| matches!(ty, IrType::TypeVar(_)));
        if let Some(slot) = result_slot.or(arm_slot) {
            for (terminated, end_block, val) in [
                (then_terminated, then_end_block, &mut then_val),
                (else_terminated, else_end_block, &mut else_val),
            ] {
                let Some(reg) = *val else { continue };
                if terminated || self.builder.get_register_type(reg).as_ref() == Some(&slot) {
                    continue;
                }
                self.builder.switch_to_block(end_block);
                if let Some(cast) = self.builder.build_bitcast(reg, slot.clone()) {
                    *val = Some(cast);
                }
            }
        }

        // Now build branches for non-terminated blocks
        if !then_terminated {
            self.builder.switch_to_block(then_end_block);
            self.builder.build_branch(merge_block)?;
        }
        if !else_terminated {
            self.builder.switch_to_block(else_end_block);
            self.builder.build_branch(merge_block)?;
        }
        // Both branches returned/broke/continued: there is no value, and the
        // merge block would be unreachable.
        if then_terminated && else_terminated {
            return None;
        }

        self.builder.switch_to_block(merge_block);

        // Find variables that were modified in either branch
        let mut modified_symbols = std::collections::BTreeSet::new();

        for (sym, reg_after_then) in &symbol_map_after_then {
            if symbol_map_before.get(sym) != Some(reg_after_then) {
                modified_symbols.insert(*sym);
            }
        }
        for (sym, reg_after_else) in &symbol_map_after_else {
            if symbol_map_before.get(sym) != Some(reg_after_else) {
                modified_symbols.insert(*sym);
            }
        }

        for symbol_id in &modified_symbols {
            let before_reg = symbol_map_before.get(symbol_id).copied();
            let then_reg = symbol_map_after_then.get(symbol_id).copied();
            let else_reg = symbol_map_after_else.get(symbol_id).copied();

            // Take the type from the "before" register (the variable declaration):
            // registers created by assignments have no locals entry.
            // A parameter has no locals entry either; its register is typed.
            let type_lookup_reg = before_reg.or(then_reg).or(else_reg);
            let var_type = match type_lookup_reg.and_then(|r| {
                self.builder
                    .current_function()
                    .and_then(|f| f.locals.get(&r))
                    .map(|local| local.ty.clone())
                    .or_else(|| before_reg.and_then(|b| self.builder.get_register_type(b)))
            }) {
                Some(t) => t,
                None => {
                    continue;
                }
            };

            // Only phi variables that have a value from every non-terminated
            // branch; branch-local variables would produce an invalid phi.
            let has_then_value = !then_terminated && (then_reg.is_some() || before_reg.is_some());
            let has_else_value = !else_terminated && (else_reg.is_some() || before_reg.is_some());

            if (!then_terminated && !has_then_value) || (!else_terminated && !has_else_value) {
                continue;
            }

            let sample_reg = then_reg.or(else_reg).or(before_reg).unwrap();

            let phi_reg = match self.builder.build_phi(merge_block, var_type.clone()) {
                Some(r) => r,
                None => {
                    continue;
                }
            };

            // Add incoming edges for non-terminated branches.
            if !then_terminated {
                // then_reg if it exists, otherwise before_reg; else_reg here would
                // violate SSA dominance.
                if let Some(val) = then_reg.or(before_reg) {
                    self.builder
                        .add_phi_incoming(merge_block, phi_reg, then_end_block, val);
                }
            }
            if !else_terminated {
                // else_reg if it exists, otherwise before_reg; then_reg here would
                // violate SSA dominance.
                if let Some(val) = else_reg.or(before_reg) {
                    self.builder
                        .add_phi_incoming(merge_block, phi_reg, else_end_block, val);
                }
            }

            if let Some(func) = self.builder.current_function_mut() {
                if let Some(local) = func.locals.get(&sample_reg).cloned() {
                    func.locals.insert(
                        phi_reg,
                        crate::ir::IrLocal {
                            name: format!("{}_phi", local.name),
                            ty: var_type.clone(),
                            mutable: true,
                            source_location: local.source_location,
                            allocation: crate::ir::AllocationHint::Register,
                        },
                    );
                }
            }

            self.symbol_map.insert(*symbol_id, phi_reg);
        }

        // Create phi for expression result if both branches returned values
        let mut result_phi = None;

        // Asymmetric case: one branch terminated (throw / return / unreachable
        // infinite loop) while the other produced a value. The if-as-expression
        // still has that value at the merge point, unconditionally, and the merge
        // block has a single predecessor — reuse the live value rather than
        // building a phi. Returning None would lower
        // `var x:Int = if (cond) 42 else throw "..."` to `Return(None)`, which
        // the cranelift backend rejects for a typed-return function.
        if !then_terminated && else_terminated && then_val.is_some() {
            return then_val;
        }
        if then_terminated && !else_terminated && else_val.is_some() {
            return else_val;
        }

        // Expression-style ifs only get a result phi when both branches yield a
        // value; only one yielding a value is a type error.
        if then_val.is_some() && else_val.is_some() {
            // Take the result type from the register types after harmonization,
            // not the original HIR type (which may be pre-boxing, e.g. I32 before
            // harmonization boxed it to Ptr(U8) to match a null branch).
            let result_type = if let Some(tv) = then_val {
                self.builder
                    .get_register_type(tv)
                    .unwrap_or_else(|| self.convert_type(then_expr.ty))
            } else {
                self.convert_type(then_expr.ty)
            };
            // An `if` statement whose arms are void calls yields nothing to merge.
            if result_type == IrType::Void {
                return None;
            }
            let result = match self.builder.build_phi(merge_block, result_type.clone()) {
                Some(r) => r,
                None => {
                    return None;
                }
            };
            // The branches were wrapped to a shared interface above, so the phi
            // is itself an interface fat pointer — mark it so the enclosing sink
            // (Let/return/call-arg) doesn't class-wrap it a second time.
            if branch_iface_wrapped {
                self.interface_wrapped_args.insert(result);
            }
            if result_ty.is_some_and(|ty| {
                matches!(
                    self.type_table
                        .get(self.resolve_through_aliases(ty))
                        .map(|ty| &ty.kind),
                    Some(TypeKind::Dynamic)
                )
            }) && then_val
                .into_iter()
                .chain(else_val)
                .any(|reg| self.boxed_value_regs.contains(&reg))
            {
                self.boxed_value_regs.insert(result);
            }

            if !then_terminated {
                let val = then_val.unwrap(); // Safe because we checked is_some() above
                self.builder
                    .add_phi_incoming(merge_block, result, then_end_block, val);
            }
            if !else_terminated {
                let val = else_val.unwrap(); // Safe because we checked is_some() above
                self.builder
                    .add_phi_incoming(merge_block, result, else_end_block, val);
            }
            // Cross-context interface-return propagation through the phi. When
            // both arms are interface method calls whose concrete return type
            // was recovered (tracked in `interface_call_result_types`) and they
            // agree, the merged result is that same concrete type. Without this
            // a `cond ? iface.a() : iface.b()` result stays erased to Dynamic,
            // and a downstream `var x:T = …` unboxes a raw pointer. Require
            // agreement so a mixed merge is never mislabelled.
            if let (Some(tv), Some(ev)) = (then_val, else_val) {
                if let (Some(&t_ty), Some(&e_ty)) = (
                    self.interface_call_result_types.get(&tv),
                    self.interface_call_result_types.get(&ev),
                ) {
                    if t_ty == e_ty {
                        self.interface_call_result_types.insert(result, t_ty);
                    }
                }
            }
            result_phi = Some(result);
        }

        result_phi
    }
}
