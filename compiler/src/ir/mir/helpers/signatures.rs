//! Signature construction, default arguments, and call-site argument fixups.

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
    pub(crate) fn build_function_signature(
        &self,
        func: &HirFunction,
    ) -> crate::ir::IrFunctionSignature {
        let mut builder = FunctionSignatureBuilder::new();

        for type_param in &func.type_params {
            let param_name = self
                .string_interner
                .get(type_param.name)
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("T{}", type_param.name.as_raw()));
            let constraints = if type_param
                .bounds
                .iter()
                .any(|ty| self.is_object_constraint(*ty))
            {
                vec!["{}".to_owned()]
            } else {
                Vec::new()
            };
            builder = builder.type_param_with_constraints(param_name, constraints);
        }

        for param in &func.params {
            let param_type = self.param_ir_type(func, param);
            let param_name = self
                .string_interner
                .get(param.name)
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("arg{}", param.name.as_raw()));
            builder = builder.param(param_name, param_type);
        }

        let return_type = self.convert_type(func.return_type);
        builder = builder.returns(return_type);

        if func.is_extern {
            builder = builder.calling_convention(CallingConvention::C);
        }

        builder.build()
    }

    /// Build function signature with class type parameters (for generic class methods)
    pub(crate) fn build_function_signature_with_class_type_params(
        &self,
        func: &HirFunction,
        class_type_params: &[HirTypeParam],
    ) -> crate::ir::IrFunctionSignature {
        let mut builder = FunctionSignatureBuilder::new();

        // Collect all type param names (class + method) for TypeVar resolution
        let mut type_param_names: Vec<String> = Vec::new();

        // Class type parameters precede the method's own.
        for type_param in class_type_params {
            let param_name = self
                .string_interner
                .get(type_param.name)
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("T{}", type_param.name.as_raw()));
            type_param_names.push(param_name.clone());
            let constraints = if type_param
                .bounds
                .iter()
                .any(|ty| self.is_object_constraint(*ty))
            {
                vec!["{}".to_owned()]
            } else {
                Vec::new()
            };
            builder = builder.type_param_with_constraints(param_name, constraints);
        }

        for type_param in &func.type_params {
            let param_name = self
                .string_interner
                .get(type_param.name)
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("T{}", type_param.name.as_raw()));
            type_param_names.push(param_name.clone());
            let constraints = if type_param
                .bounds
                .iter()
                .any(|ty| self.is_object_constraint(*ty))
            {
                vec!["{}".to_owned()]
            } else {
                Vec::new()
            };
            builder = builder.type_param_with_constraints(param_name, constraints);
        }

        for param in &func.params {
            let param_type = self.param_ir_type(func, param);
            let param_name = self
                .string_interner
                .get(param.name)
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("arg{}", param.name.as_raw()));
            builder = builder.param(param_name, param_type);
        }

        // Use TypeVar only for return type so the monomorphizer and call-site
        // can resolve the concrete return type. Parameters stay I64 (type-erased)
        // to keep the function body compilable as a generic template.
        let return_type = self.convert_type_or_type_var(func.return_type, &type_param_names);
        builder = builder.returns(return_type);

        if func.is_extern {
            builder = builder.calling_convention(CallingConvention::C);
        }

        builder.build()
    }

    /// Build function signature for an instance method with implicit 'this' parameter
    pub(crate) fn build_instance_method_signature(
        &self,
        func: &HirFunction,
        class_type_id: TypeId,
    ) -> crate::ir::IrFunctionSignature {
        let mut builder = FunctionSignatureBuilder::new();

        for type_param in &func.type_params {
            let param_name = self
                .string_interner
                .get(type_param.name)
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("T{}", type_param.name.as_raw()));
            builder = builder.type_param(param_name);
        }

        // Implicit 'this' comes first and is always a pointer to the instance.
        let this_type = match self.convert_type(class_type_id) {
            IrType::Ptr(_) => IrType::Ptr(Box::new(IrType::Void)),
            // Also when convert_type couldn't resolve it (uninstantiated generic class).
            _ => IrType::Ptr(Box::new(IrType::Void)),
        };

        builder = builder.param("this".to_string(), this_type);

        for param in &func.params {
            let param_name = self
                .string_interner
                .get(param.name)
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("param_{}", param.symbol_id.as_raw()));
            let param_type = self.convert_type(param.ty);
            builder = builder.param(param_name, param_type);
        }

        let return_type = self.convert_type(func.return_type);
        builder = builder.returns(return_type);

        if func.is_extern {
            builder = builder.calling_convention(CallingConvention::C);
        }

        builder.build()
    }

    /// A plain `Int` parameter with a non-null default. Haxe applies a
    /// default in the callee, so a body taking one declares it `NullInt`: an
    /// omitted or null argument arrives as null and the body substitutes its
    /// own default, the receiver's on a virtual call. The body still reads
    /// an Int (`bind_defaulted_int_param`). Overrides and implementations
    /// agree on the slot because Haxe requires them to match the parent's
    /// optional flags and parameter types.
    pub(crate) fn param_defaults_in_callee(&self, param: &HirParam) -> bool {
        if crate::debug_flags::null_int_boxed() {
            return false;
        }
        param
            .default
            .as_ref()
            .is_some_and(|default| !matches!(default.kind, HirExprKind::Null))
            && matches!(
                self.type_table.get(param.ty).map(|t| &t.kind),
                Some(TypeKind::Int)
            )
    }

    /// Whether `func`'s body defaults `param` itself (an async body is
    /// rewritten into a closure and keeps the declared type).
    pub(crate) fn param_defaulted_in_body(&self, func: &HirFunction, param: &HirParam) -> bool {
        func.body.is_some() && self.param_uses_defaulted_int_abi(func, param)
    }

    /// Abstract declarations and implementations share the defaulted parameter slot.
    pub(crate) fn param_uses_defaulted_int_abi(
        &self,
        func: &HirFunction,
        param: &HirParam,
    ) -> bool {
        !func.is_async && self.param_defaults_in_callee(param)
    }

    /// A parameter's type in `func`'s signature.
    pub(crate) fn param_ir_type(&self, func: &HirFunction, param: &HirParam) -> IrType {
        if self.param_uses_defaulted_int_abi(func, param) {
            IrType::NullInt
        } else {
            self.convert_type(param.ty)
        }
    }

    /// Whether `func_id` takes parameter `index` (`this` excluded) as a
    /// `NullInt` it defaults itself. An imported callee says so in its
    /// compiled signature: `NullInt` where the declared type is a plain Int.
    pub(crate) fn callee_defaults_int(&self, func_id: IrFunctionId, index: usize) -> bool {
        if let Some(flags) = self.callee_defaulted_ints.get(&func_id) {
            return flags.get(index).copied().unwrap_or(false);
        }
        let (Some(ir), Some(declared)) = (
            self.external_function_param_types.get(&func_id),
            self.function_param_hir_types.get(&func_id),
        ) else {
            return false;
        };
        let offset = match ir.len().checked_sub(declared.len()) {
            Some(offset @ (0 | 1)) => offset,
            _ => return false,
        };
        ir.get(index + offset) == Some(&IrType::NullInt)
            && declared.get(index).is_some_and(|ty| {
                matches!(
                    self.type_table.get(*ty).map(|t| &t.kind),
                    Some(TypeKind::Int)
                )
            })
    }

    /// The parameter types of a call through a class slot, one per argument
    /// (the receiver first), with each parameter the callee defaults itself
    /// as the `NullInt` its slot takes.
    pub(crate) fn class_slot_param_types(
        &self,
        func_id: Option<IrFunctionId>,
        args: &[IrId],
        mut params: Vec<IrType>,
    ) -> Vec<IrType> {
        for arg in args.iter().skip(params.len()) {
            params.push(self.builder.get_register_type(*arg).unwrap_or(IrType::I64));
        }
        if let Some(func_id) = func_id {
            for (i, param) in params.iter_mut().enumerate().skip(1) {
                if self.callee_defaults_int(func_id, i - 1) {
                    *param = IrType::NullInt;
                }
            }
        }
        params
    }

    /// The Int a body reads for a parameter it defaults itself: its default
    /// when the `NullInt` argument is null, else the argument.
    pub(crate) fn bind_defaulted_int_param(&mut self, param: &HirParam, reg: IrId) -> IrId {
        let Some(default) = param.default.as_ref() else {
            return reg;
        };
        // The default is evaluated only when the argument is null: it may
        // have side effects.
        (|| {
            let is_null = self.null_int_is_null(reg)?;
            let value = self.builder.build_cast(reg, IrType::NullInt, IrType::I32)?;
            let value_block = self.builder.current_block()?;
            let use_default = self.builder.create_block()?;
            let merge = self.builder.create_block()?;
            self.builder
                .build_cond_branch(is_null, use_default, merge)?;
            self.builder.switch_to_block(use_default);
            let fallback = self.lower_expression(default)?;
            let fallback = self.coerce_reg_to(fallback, &IrType::I32)?;
            let default_block = self.builder.current_block()?;
            self.builder.build_branch(merge)?;
            self.builder.switch_to_block(merge);
            let result = self.builder.build_phi(merge, IrType::I32)?;
            self.builder
                .add_phi_incoming(merge, result, value_block, value)?;
            self.builder
                .add_phi_incoming(merge, result, default_block, fallback)?;
            Some(result)
        })()
        .unwrap_or(reg)
    }

    /// A pointer-typed parameter with a non-null default takes the default
    /// when its argument is null, as Haxe does in the callee: a caller in
    /// another module that cannot evaluate the default passes null.
    pub(crate) fn bind_defaulted_ref_param(
        &mut self,
        func: &HirFunction,
        param: &HirParam,
        reg: IrId,
    ) -> IrId {
        let Some(default) = param.default.as_ref() else {
            return reg;
        };
        if func.is_async || func.body.is_none() || matches!(default.kind, HirExprKind::Null) {
            return reg;
        }
        // Only a reference whose default is of its own representation: a
        // `Null<scalar>` or Dynamic slot boxes its default elsewhere.
        if !matches!(
            self.type_table.get(param.ty).map(|t| &t.kind),
            Some(
                TypeKind::Class { .. }
                    | TypeKind::Enum { .. }
                    | TypeKind::String
                    | TypeKind::Array { .. }
            )
        ) {
            return reg;
        }
        // A payload enum is its cell pointer in an i64; a tag-only one's 0 is
        // its first constructor, not null.
        let payload_enum =
            self.resolve_enum_symbol(param.ty).is_some() && !self.is_tag_only_enum_type(param.ty);
        let ty = match self.builder.get_register_type(reg) {
            Some(ty @ (IrType::Ptr(_) | IrType::String)) => ty,
            Some(IrType::I64) if payload_enum => IrType::I64,
            _ => return reg,
        };
        (|| {
            let null = if ty == IrType::I64 {
                self.builder.build_const(IrValue::I64(0))?
            } else {
                let null = self.builder.build_const(IrValue::Null)?;
                self.builder.build_bitcast(null, ty.clone())?
            };
            let is_null = self.builder.build_cmp(CompareOp::Eq, reg, null)?;
            let value_block = self.builder.current_block()?;
            let use_default = self.builder.create_block()?;
            let merge = self.builder.create_block()?;
            self.builder
                .build_cond_branch(is_null, use_default, merge)?;
            self.builder.switch_to_block(use_default);
            let fallback = self.lower_expression(default)?;
            let fallback = self.coerce_reg_to(fallback, &ty)?;
            let default_block = self.builder.current_block()?;
            self.builder.build_branch(merge)?;
            self.builder.switch_to_block(merge);
            let result = self.builder.build_phi(merge, ty.clone())?;
            self.builder
                .add_phi_incoming(merge, result, value_block, reg)?;
            self.builder
                .add_phi_incoming(merge, result, default_block, fallback)?;
            Some(result)
        })()
        .unwrap_or(reg)
    }

    /// Place supplied arguments in the parameters they can actually occupy,
    /// filling any LEADING optional the caller skipped.
    ///
    /// `f(?a:Int, b:String)` called as `f("x")` binds `b`, not `a` -- Haxe lets
    /// a caller omit an optional and supply what follows. Binding positionally
    /// put the String in the Int slot, which reads back as a raw pointer and,
    /// when the parameter is a Bool the body branches on, reaches the backend as
    /// a pointer where a condition belongs. `optional_binding_plan` decides.
    pub(crate) fn bind_skipped_optional_args(
        &mut self,
        func_id: IrFunctionId,
        arg_regs: &mut Vec<IrId>,
        arg_types: &[TypeId],
        has_implicit_this: bool,
    ) {
        let Some(param_types) = self.function_param_hir_types.get(&func_id).cloned() else {
            return;
        };
        // An optional parameter need not carry a default: `?a:Int` is Null<Int>
        // and is filled with nothing rather than with a value.
        let defaults = self
            .function_param_defaults
            .get(&func_id)
            .cloned()
            .unwrap_or_else(|| vec![None; param_types.len()]);

        let offset = usize::from(has_implicit_this);
        let supplied = arg_regs.len().saturating_sub(offset);
        let Some(plan) =
            self.optional_binding_plan(func_id, &arg_types[..supplied.min(arg_types.len())])
        else {
            return;
        };
        let symbols = self
            .function_param_symbols
            .get(&func_id)
            .cloned()
            .unwrap_or_default();

        let supplied_regs: Vec<IrId> = arg_regs[offset..].to_vec();
        let mut rebound: Vec<IrId> = arg_regs[..offset].to_vec();
        let callee_applies = self.functions_applying_defaults.contains(&func_id);
        for (p_idx, slot) in plan.iter().enumerate() {
            match slot {
                Some(a_idx) => rebound.push(supplied_regs[*a_idx]),
                // A skipped `Null<Int>` is null, as when it is left off the end.
                None if self.callee_defaults_int(func_id, p_idx)
                    || (self.convert_type(param_types[p_idx]) == IrType::NullInt
                        && (callee_applies || !matches!(defaults.get(p_idx), Some(Some(_))))) =>
                {
                    let Some(reg) = self.builder.build_null_int() else {
                        return;
                    };
                    rebound.push(reg);
                }
                None => {
                    let reg = match defaults.get(p_idx) {
                        Some(Some(default_expr)) => {
                            let default_expr = default_expr.clone();
                            self.lower_param_default(
                                &default_expr,
                                &symbols,
                                &rebound,
                                has_implicit_this,
                            )
                        }
                        // A skipped tag-only enum is null.
                        _ if self.is_tag_only_enum_type(param_types[p_idx]) => {
                            self.builder.build_const(IrValue::null_int())
                        }
                        // Skipped and undefaulted: the parameter is Null<T>, so
                        // it reads as absent rather than as a value.
                        _ => {
                            let empty = match self.convert_type(param_types[p_idx]) {
                                IrType::I32 | IrType::U32 => IrValue::I32(0),
                                IrType::F32 => IrValue::F32(0.0),
                                IrType::F64 => IrValue::F64(0.0),
                                IrType::Bool => IrValue::Bool(false),
                                _ => IrValue::I64(0),
                            };
                            self.builder.build_const(empty)
                        }
                    };
                    let Some(reg) = reg else {
                        return;
                    };
                    rebound.push(reg);
                }
            }
        }
        *arg_regs = rebound;
    }

    /// Which supplied argument each parameter takes when the caller skipped
    /// a leading optional: `plan[p] = Some(arg)`. None when nothing was
    /// skipped or an argument finds no home -- the call then binds as written.
    ///
    /// Only a mismatch that could not possibly be a conversion moves anything:
    /// a reference offered to a scalar, a scalar to a reference, or a Float or
    /// Bool to an Int (an Int may still fill a Float).
    pub(crate) fn optional_binding_plan(
        &self,
        func_id: IrFunctionId,
        arg_types: &[TypeId],
    ) -> Option<Vec<Option<usize>>> {
        let optional = self.function_param_optional.get(&func_id)?;
        let param_types = self.function_param_hir_types.get(&func_id)?;
        let supplied = arg_types.len();
        // Only a caller that left something out can have skipped anything.
        if supplied == 0 || supplied >= param_types.len() {
            return None;
        }
        // Read from the Haxe types: a `Null<Int>` slot takes an Int, never a
        // String, whatever both look like as registers.
        #[derive(PartialEq)]
        enum Shape {
            Open,
            Int,
            Float,
            Bool,
            Str,
            Ref,
        }
        let shape = |ty: TypeId| -> Shape {
            let mut ty = ty;
            for _ in 0..4 {
                match self.type_table.get(ty).map(|t| &t.kind) {
                    Some(TypeKind::Optional { inner_type }) => ty = *inner_type,
                    Some(TypeKind::TypeAlias { target_type, .. }) => ty = *target_type,
                    _ => break,
                }
            }
            match self.type_table.get(ty).map(|t| &t.kind) {
                Some(TypeKind::Int) => Shape::Int,
                Some(TypeKind::Float) => Shape::Float,
                Some(TypeKind::Bool) => Shape::Bool,
                Some(TypeKind::String) => Shape::Str,
                Some(TypeKind::Dynamic) | Some(TypeKind::TypeParameter { .. }) | None => {
                    Shape::Open
                }
                _ => Shape::Ref,
            }
        };
        let bindable = |a: TypeId, p: TypeId| -> bool {
            let (a, p) = (shape(a), shape(p));
            a == Shape::Open || p == Shape::Open || a == p || (a == Shape::Int && p == Shape::Float)
        };

        let mut plan: Vec<Option<usize>> = Vec::with_capacity(param_types.len());
        let mut next_arg = 0usize;
        for (p_idx, p_ty) in param_types.iter().enumerate() {
            if next_arg >= supplied {
                plan.push(None);
                continue;
            }
            let can_skip = optional.get(p_idx).copied().unwrap_or(false);
            if !bindable(arg_types[next_arg], *p_ty) && can_skip {
                plan.push(None);
            } else {
                plan.push(Some(next_arg));
                next_arg += 1;
            }
        }
        // Trailing parameters left out are not skips; `fill_default_args`
        // owns those.
        let last_supplied = plan.iter().rposition(|slot| slot.is_some());
        let skipped = last_supplied.is_some_and(|last| plan[..last].iter().any(|s| s.is_none()));
        (next_arg == supplied && skipped).then_some(plan)
    }

    /// The parameter each supplied argument fills, after any skip.
    pub(crate) fn arg_param_indices(
        &self,
        func_id: IrFunctionId,
        arg_types: &[TypeId],
    ) -> Vec<usize> {
        let mut out: Vec<usize> = (0..arg_types.len()).collect();
        if let Some(plan) = self.optional_binding_plan(func_id, arg_types) {
            for (p_idx, slot) in plan.iter().enumerate() {
                if let Some(a_idx) = slot {
                    out[*a_idx] = p_idx;
                }
            }
        }
        out
    }

    /// A nullable argument for a defaulted scalar parameter: Haxe applies the
    /// default when the value is null (`get(inull)` on `get(a = 2)`). Only a
    /// literal default is substituted here, so evaluating it is free of
    /// effects. None when the rule does not apply.
    pub(crate) fn default_for_null_arg(
        &mut self,
        func_id: IrFunctionId,
        param_index: usize,
        arg_expr: &HirExpr,
        arg_reg: IrId,
    ) -> Option<IrId> {
        // A callee that defaults the parameter itself takes the null.
        if self.callee_defaults_int(func_id, param_index) {
            if matches!(arg_expr.kind, HirExprKind::Null) {
                return self.builder.build_null_int();
            }
            let nullable = matches!(
                self.type_table
                    .get(self.resolve_through_aliases(arg_expr.ty))
                    .map(|t| &t.kind),
                Some(TypeKind::Optional { .. }) | Some(TypeKind::Dynamic)
            );
            return match self.builder.get_register_type(arg_reg) {
                Some(IrType::NullInt) => Some(arg_reg),
                Some(IrType::Ptr(_)) if nullable => self.to_null_int(arg_reg),
                _ => None,
            };
        }
        let default_expr = self
            .function_param_defaults
            .get(&func_id)?
            .get(param_index)?
            .clone()?;
        if !matches!(default_expr.kind, HirExprKind::Literal(_)) {
            return None;
        }
        let param_ty = *self
            .function_param_hir_types
            .get(&func_id)?
            .get(param_index)?;
        let formal = self.convert_type(param_ty);
        let (unbox_fn, unboxed_ty) = match formal {
            IrType::I32 => ("haxe_unbox_int_ptr", IrType::I64),
            IrType::F64 => ("haxe_unbox_float_ptr", IrType::F64),
            IrType::Bool => ("haxe_unbox_bool_ptr", IrType::Bool),
            _ => return None,
        };
        if matches!(arg_expr.kind, HirExprKind::Null) {
            return self.lower_expression(&default_expr);
        }
        // A `Null<Int>` argument: the default when it holds `NULL_INT`.
        if self.builder.get_register_type(arg_reg) == Some(IrType::NullInt) {
            let is_null = self.null_int_is_null(arg_reg)?;
            let value = self.null_int_to_ir(arg_reg, &formal)?;
            let default = self.lower_expression(&default_expr)?;
            let default = match self.builder.get_register_type(default) {
                Some(have @ (IrType::I32 | IrType::I64)) if formal == IrType::F64 => self
                    .builder
                    .build_cast(default, have, IrType::F64)
                    .unwrap_or(default),
                _ => default,
            };
            return self.builder.build_select(is_null, default, value);
        }
        let nullable = matches!(
            self.type_table
                .get(self.resolve_through_aliases(arg_expr.ty))
                .map(|t| &t.kind),
            Some(TypeKind::Optional { .. }) | Some(TypeKind::Dynamic)
        );
        if !nullable
            || !matches!(
                self.builder.get_register_type(arg_reg),
                Some(IrType::Ptr(_))
            )
        {
            return None;
        }
        let ptr_u8 = IrType::Ptr(Box::new(IrType::U8));
        let f = self.get_or_register_extern_function(
            unbox_fn,
            vec![ptr_u8.clone()],
            unboxed_ty.clone(),
        );
        let raw = self
            .builder
            .build_call_direct(f, vec![arg_reg], unboxed_ty.clone())?;
        let value = if unboxed_ty == IrType::I64 {
            self.builder.build_cast(raw, IrType::I64, IrType::I32)?
        } else {
            raw
        };
        let null = self.builder.build_const(IrValue::Null)?;
        let null = self
            .builder
            .build_cast(null, IrType::Ptr(Box::new(IrType::Void)), ptr_u8)?;
        let is_null = self.builder.build_cmp(CompareOp::Eq, arg_reg, null)?;
        let default = self.lower_expression(&default_expr)?;
        self.builder.build_select(is_null, default, value)
    }

    /// Lower a parameter's default at the call site. A default reads the
    /// callee's earlier parameters (`b:Int = a`) and its `this`: while it
    /// lowers, those names are the arguments already in place. A method's
    /// symbol list leaves `this` out, so it sits one before the list; a
    /// constructor's list starts with it. `this` lowers through SymbolId(0).
    fn lower_param_default(
        &mut self,
        default_expr: &HirExpr,
        symbols: &[SymbolId],
        bound: &[IrId],
        has_implicit_this: bool,
    ) -> Option<IrId> {
        let this_symbol = SymbolId::from_raw(0);
        let list_offset = usize::from(has_implicit_this);
        let saved: Vec<(SymbolId, Option<IrId>)> = symbols
            .iter()
            .chain(std::iter::once(&this_symbol))
            .map(|s| (*s, self.symbol_map.get(s).copied()))
            .collect();
        for (j, sym) in symbols.iter().enumerate() {
            if let Some(reg) = bound.get(j + list_offset) {
                self.symbol_map.insert(*sym, *reg);
            }
        }
        if has_implicit_this {
            if let Some(this_reg) = bound.first() {
                self.symbol_map.insert(this_symbol, *this_reg);
            }
        }
        let reg = self.lower_expression(default_expr);
        for (sym, prev) in saved {
            match prev {
                Some(reg) => {
                    self.symbol_map.insert(sym, reg);
                }
                None => {
                    self.symbol_map.remove(&sym);
                }
            }
        }
        reg
    }

    pub(crate) fn fill_default_args(
        &mut self,
        func_id: IrFunctionId,
        arg_regs: &mut Vec<IrId>,
        has_implicit_this: bool,
    ) {
        let user_arg_count = if has_implicit_this {
            arg_regs.len().saturating_sub(1)
        } else {
            arg_regs.len()
        };

        if std::env::var_os("RAYZOR_DEFAULTS_DEBUG").is_some() {
            let name = self
                .builder
                .module
                .functions
                .get(&func_id)
                .map(|f| f.name.clone())
                .unwrap_or_else(|| "<unknown>".to_string());
            eprintln!(
                "[defaults] {} id={:?} args={} implicit_this={} has_defaults={} has_optional={}",
                name,
                func_id,
                arg_regs.len(),
                has_implicit_this,
                self.function_param_defaults.contains_key(&func_id),
                self.function_param_optional.contains_key(&func_id),
            );
        }

        // Try HIR-level defaults first (available for freshly compiled functions)
        if let Some(defaults) = self.function_param_defaults.get(&func_id).cloned() {
            if user_arg_count >= defaults.len() {
                return; // All args provided
            }
            let symbols = self
                .function_param_symbols
                .get(&func_id)
                .cloned()
                .unwrap_or_default();
            let callee_applies = self.functions_applying_defaults.contains(&func_id);
            for i in user_arg_count..defaults.len() {
                // An omitted, undefaulted tag-only enum is null.
                if defaults[i].is_none()
                    && self
                        .function_param_hir_types
                        .get(&func_id)
                        .and_then(|types| types.get(i))
                        .is_some_and(|ty| self.is_tag_only_enum_type(*ty))
                {
                    if let Some(reg) = self.builder.build_const(IrValue::null_int()) {
                        arg_regs.push(reg);
                    }
                    continue;
                }
                let null_int_formal = self
                    .function_param_hir_types
                    .get(&func_id)
                    .and_then(|types| types.get(i))
                    .is_some_and(|ty| self.convert_type(*ty) == IrType::NullInt);
                // An omitted `Null<Int>` is null when it has no default, or
                // when the callee applies its own: a virtual call then gets
                // the default of the receiver's class.
                if self.callee_defaults_int(func_id, i)
                    || (null_int_formal && (callee_applies || defaults[i].is_none()))
                {
                    if let Some(reg) = self.builder.build_null_int() {
                        arg_regs.push(reg);
                    }
                    continue;
                }
                if let Some(ref default_expr) = defaults[i] {
                    if let Some(reg) = self.lower_param_default(
                        default_expr,
                        &symbols,
                        arg_regs,
                        has_implicit_this,
                    ) {
                        // A scalar default for a `Null<scalar>` formal travels
                        // boxed, as a passed argument does.
                        let optional_formal = self
                            .function_param_hir_types
                            .get(&func_id)
                            .and_then(|types| types.get(i))
                            .is_some_and(|ty| {
                                matches!(
                                    self.type_table
                                        .get(self.resolve_through_aliases(*ty))
                                        .map(|t| &t.kind),
                                    Some(TypeKind::Optional { .. })
                                )
                            });
                        let reg = if optional_formal
                            && self.optional_inner_is_boxable_primitive(
                                self.resolve_through_aliases(default_expr.ty),
                            ) {
                            self.maybe_materialize_for_call(default_expr, reg, Some(func_id), i)
                        } else {
                            reg
                        };
                        arg_regs.push(reg);
                    }
                } else {
                    // Every omitted parameter keeps its slot before later defaults.
                    let ty = self
                        .function_param_hir_types
                        .get(&func_id)
                        .and_then(|types| types.get(i))
                        .map(|ty| self.convert_type(*ty))
                        .unwrap_or(IrType::I64);
                    if let Some(reg) = self
                        .zero_of_ir_type(&ty)
                        .or_else(|| self.builder.build_const(IrValue::I64(0)))
                    {
                        arg_regs.push(reg);
                    }
                }
            }
            return;
        }

        // BLADE-cached and cross-module functions have no HIR defaults: fill the missing
        // params with zero of the signature's type, looking in both local functions and
        // extern declarations.
        let sig_params: Vec<IrType> = self
            .builder
            .module
            .functions
            .get(&func_id)
            .map(|f| {
                f.signature
                    .parameters
                    .iter()
                    .map(|p| p.ty.clone())
                    .collect()
            })
            .or_else(|| {
                self.builder.module.extern_functions.get(&func_id).map(|f| {
                    f.signature
                        .parameters
                        .iter()
                        .map(|p| p.ty.clone())
                        .collect()
                })
            })
            .or_else(|| self.external_function_param_types.get(&func_id).cloned())
            .unwrap_or_default();

        let sig_param_count = if sig_params.is_empty() {
            self.external_constructor_param_counts
                .get(&func_id)
                .copied()
                .unwrap_or(0)
        } else {
            sig_params.len()
        };

        let total_provided = arg_regs.len();
        if total_provided < sig_param_count {
            for i in total_provided..sig_param_count {
                // An omitted tag-only enum is null.
                let enum_formal = i
                    .checked_sub(usize::from(has_implicit_this))
                    .and_then(|h| {
                        self.function_param_hir_types
                            .get(&func_id)
                            .and_then(|types| types.get(h))
                            .copied()
                    })
                    .is_some_and(|ty| self.is_tag_only_enum_type(ty));
                if enum_formal && matches!(sig_params.get(i), Some(IrType::I64) | None) {
                    if let Some(reg) = self.builder.build_const(IrValue::null_int()) {
                        arg_regs.push(reg);
                    }
                    continue;
                }
                let default_val = if i < sig_params.len() {
                    match &sig_params[i] {
                        // An omitted `Null<Int>` is null, not 0.
                        IrType::NullInt => {
                            if let Some(reg) = self.builder.build_null_int() {
                                arg_regs.push(reg);
                            }
                            continue;
                        }
                        IrType::I32 | IrType::U32 => IrValue::I32(0),
                        IrType::F32 => IrValue::F32(0.0),
                        IrType::F64 => IrValue::F64(0.0),
                        IrType::Bool => IrValue::Bool(false),
                        _ => IrValue::I64(0), // pointers, strings, etc.
                    }
                } else {
                    IrValue::I64(0)
                };
                if let Some(reg) = self.builder.build_const(default_val) {
                    arg_regs.push(reg);
                }
            }
        }
    }

    /// A declared literal default as a constant of the slot's type; None when
    /// the literal cannot fill that type.
    pub(crate) fn declared_default_const(
        &mut self,
        literal: &parser::ExprKind,
        ty: &IrType,
    ) -> Option<IrId> {
        let value = match (literal, ty) {
            (parser::ExprKind::Int(v), IrType::I32 | IrType::U32) => IrValue::I32(*v as i32),
            (parser::ExprKind::Int(v), IrType::I64) => IrValue::I64(*v),
            (parser::ExprKind::Int(v), IrType::F64) => IrValue::F64(*v as f64),
            (parser::ExprKind::Int(v), IrType::F32) => IrValue::F32(*v as f32),
            (parser::ExprKind::Float(v), IrType::F64) => IrValue::F64(*v),
            (parser::ExprKind::Float(v), IrType::F32) => IrValue::F32(*v as f32),
            (parser::ExprKind::Bool(v), IrType::Bool) => IrValue::Bool(*v),
            (parser::ExprKind::String(v), IrType::String) => IrValue::String(v.clone()),
            _ => return None,
        };
        self.builder.build_const(value)
    }

    pub(crate) fn record_constrained_params(
        &mut self,
        func_id: IrFunctionId,
        hir_func: &HirFunction,
        has_this: bool,
    ) {
        let mut constrained = Vec::new();
        for (i, param) in hir_func.params.iter().enumerate() {
            let type_table = self.type_table;
            if let Some(type_info) = type_table.get(param.ty) {
                if let TypeKind::TypeParameter { constraints, .. } = &type_info.kind {
                    // Find the first interface constraint
                    for constraint_id in constraints {
                        if let Some(constraint_type) = type_table.get(*constraint_id) {
                            if let TypeKind::Interface { symbol_id, .. } = &constraint_type.kind {
                                // param_index in MIR includes 'this' offset
                                let mir_index = if has_this { i + 1 } else { i };
                                constrained.push((mir_index, *symbol_id));
                                break;
                            }
                        }
                    }
                }
            }
        }
        if !constrained.is_empty() {
            self.constrained_param_interfaces
                .insert(func_id, constrained);
        }
    }

    /// Strip a synthetic class "receiver" from static-call args when present.
    pub(crate) fn effective_static_call_args<'b>(&self, args: &'b [HirExpr]) -> &'b [HirExpr] {
        if args.is_empty() {
            return args;
        }
        if self.is_class_symbol_expr(&args[0]) {
            return &args[1..];
        }
        args
    }

    /// @:derive(Copy) — copy any Copy-typed variable arguments at call boundaries.
    /// Returns new arg_regs with copies substituted for Copy-type variables.
    pub(crate) fn maybe_copy_call_args(
        &mut self,
        args: &[HirExpr],
        arg_regs: Vec<IrId>,
    ) -> Vec<IrId> {
        if self.derive_copy_classes.is_empty() {
            return arg_regs;
        }
        args.iter()
            .zip(arg_regs)
            .map(|(arg_expr, reg)| {
                if let HirExprKind::Variable { .. } = &arg_expr.kind {
                    if let Some(class_sym) = self.get_copy_class_symbol(arg_expr.ty) {
                        if let Some(copy_ptr) = self.emit_shallow_copy(reg, class_sym) {
                            return copy_ptr;
                        }
                    }
                }
                reg
            })
            .collect()
    }

    /// Check if an expression produces a value backed by an anon view, and if so,
    /// materialize it into a real AnonObject handle. Used at escape points (call args).
    /// A known box typed Dynamic, unboxed for a concrete formal. An erased
    /// `T` keeps the box: a local generic reaches the monomorphizer, which
    /// binds T to Dynamic and compares the boxes structurally.
    fn unbox_known_box_for_formal(
        &mut self,
        arg_reg: IrId,
        arg_ty: TypeId,
        param_ty: TypeId,
    ) -> Option<IrId> {
        if !matches!(
            self.type_table.get(arg_ty).map(|t| &t.kind),
            Some(TypeKind::Dynamic)
        ) {
            return None;
        }
        match self.type_table.get(param_ty).map(|t| &t.kind) {
            Some(TypeKind::Dynamic) | Some(TypeKind::TypeParameter { .. }) | None => None,
            _ => self
                .maybe_unbox_value(arg_reg, arg_ty, param_ty)
                .filter(|out| *out != arg_reg),
        }
    }

    pub(crate) fn unbox_dynamic_numeric_call_arg(
        &mut self,
        arg: &HirExpr,
        reg: IrId,
        func_id: IrFunctionId,
        param_index: usize,
    ) -> IrId {
        let Some(param_ty) = self
            .function_param_hir_types
            .get(&func_id)
            .and_then(|params| params.get(param_index))
            .copied()
        else {
            return reg;
        };
        let param_ty = self.resolve_through_aliases(param_ty);
        let arg_ty = self.resolve_through_aliases(arg.ty);
        if matches!(
            self.type_table.get(param_ty).map(|t| &t.kind),
            Some(TypeKind::Int | TypeKind::Float)
        ) && matches!(
            self.type_table.get(arg_ty).map(|t| &t.kind),
            Some(TypeKind::Dynamic)
        ) {
            self.maybe_unbox_value(reg, arg_ty, param_ty).unwrap_or(reg)
        } else {
            reg
        }
    }

    /// Also handles direct class→anon or wider-anon→anon conversion at call boundaries
    /// when the callee expects an anonymous-typed parameter.
    /// The declared parameter types of imported functions, so a call into
    /// another module converts its arguments as a local call does. A generic
    /// callee is left out: its erased formals are bound where it is lowered.
    pub(crate) fn seed_external_param_types(&mut self) {
        for (symbol, func_id) in &self.external_function_map {
            if self.function_param_hir_types.contains_key(func_id) {
                continue;
            }
            let Some(ty) = self.symbol_table.get_symbol(*symbol).map(|s| s.type_id) else {
                continue;
            };
            let Some(TypeKind::Function { params, .. }) = self.type_table.get(ty).map(|t| &t.kind)
            else {
                continue;
            };
            let erased = params.iter().any(|p| {
                let mut p = *p;
                if let Some(TypeKind::Optional { inner_type }) =
                    self.type_table.get(p).map(|t| &t.kind)
                {
                    p = *inner_type;
                }
                matches!(
                    self.type_table.get(p).map(|t| &t.kind),
                    Some(TypeKind::TypeParameter { .. })
                )
            });
            if !erased {
                self.function_param_hir_types
                    .insert(*func_id, params.clone());
            }
        }
    }

    /// The `Any` abstract, which holds a value as Dynamic does.
    pub(crate) fn is_any_type(&self, ty: TypeId) -> bool {
        match self.type_table.get(ty).map(|t| &t.kind) {
            Some(TypeKind::Abstract { symbol_id, .. }) => {
                self.symbol_table
                    .get_symbol(*symbol_id)
                    .and_then(|s| self.string_interner.get(s.name))
                    == Some("Any")
            }
            _ => false,
        }
    }

    /// This module's constant default arguments, for modules that call in.
    pub(crate) fn exported_param_defaults(&self) -> crate::ir::mir::ParamDefaults {
        let constant = |e: &HirExpr| match &e.kind {
            HirExprKind::Literal(_) => true,
            HirExprKind::Unary { operand, .. } => matches!(operand.kind, HirExprKind::Literal(_)),
            _ => false,
        };
        self.function_map
            .iter()
            .filter_map(|(symbol, func_id)| {
                let defaults = self.function_param_defaults.get(func_id)?;
                if !defaults.iter().flatten().all(constant) {
                    return None;
                }
                let symbols = self.function_param_symbols.get(func_id)?.clone();
                Some((*symbol, (defaults.clone(), symbols)))
            })
            .collect()
    }

    /// Default arguments of imported functions, so a call that leaves them
    /// out passes the declared values rather than zeros.
    pub(crate) fn seed_external_param_defaults(
        &mut self,
        defaults: &crate::ir::mir::ParamDefaults,
    ) {
        for (symbol, func_id) in &self.external_function_map {
            if self.function_param_defaults.contains_key(func_id) {
                continue;
            }
            if let Some((values, symbols)) = defaults.get(symbol) {
                self.function_param_defaults
                    .insert(*func_id, values.clone());
                self.function_param_symbols
                    .insert(*func_id, symbols.clone());
            }
        }
    }

    /// The declared parameter types of a constructor compiled in another
    /// module, read off its class's constructor symbol.
    fn external_constructor_param_types(&self, func_id: IrFunctionId) -> Option<Vec<TypeId>> {
        let class = self
            .external_function_map
            .iter()
            .find_map(|(symbol, id)| (*id == func_id).then_some(*symbol))
            .and_then(|symbol| self.symbol_table.get_symbol(symbol))
            .filter(|symbol| symbol.kind == crate::tast::SymbolKind::Class)?;
        let ctor = self.symbol_table.get_class_constructor(class.id)?;
        let ty = self.symbol_table.get_symbol(ctor)?.type_id;
        match self.type_table.get(ty).map(|t| &t.kind) {
            Some(TypeKind::Function { params, .. }) => Some(params.clone()),
            _ => None,
        }
    }

    /// The declared type of a callee's formal, read off its typed symbol
    /// when the callee belongs to another module.
    pub(crate) fn declared_formal_type(
        &self,
        func_id: IrFunctionId,
        index: usize,
    ) -> Option<TypeId> {
        if let Some(types) = self.function_param_hir_types.get(&func_id) {
            return types.get(index).copied();
        }
        let symbol = self
            .external_function_map
            .iter()
            .find_map(|(symbol, id)| (*id == func_id).then_some(*symbol))?;
        let ty = self.symbol_table.get_symbol(symbol)?.type_id;
        match self.type_table.get(ty).map(|t| &t.kind) {
            Some(TypeKind::Function { params, .. }) => params.get(index).copied(),
            _ => None,
        }
    }

    /// A `Dynamic` argument for a class or heap-enum formal opens its reference
    /// box, which a raw object or enum cell is not. A `null` literal holds none,
    /// and a call on it would hide the null from the optimizer. None when the
    /// argument or the formal is not of that kind.
    pub(crate) fn open_reference_box_for_formal(
        &mut self,
        arg_expr: &HirExpr,
        arg_reg: IrId,
        formal: TypeId,
    ) -> Option<IrId> {
        let resolved_arg = self.resolve_through_aliases(arg_expr.ty);
        let resolved_param = self.resolve_through_aliases(formal);
        let opens = !matches!(arg_expr.kind, HirExprKind::Null)
            && matches!(
                self.type_table.get(resolved_arg).map(|t| &t.kind),
                Some(TypeKind::Dynamic)
            )
            && {
                let storage = self.resolve_storage_type(resolved_param);
                match self.type_table.get(storage).map(|t| t.kind.clone()) {
                    Some(TypeKind::Class { .. }) => {
                        matches!(self.convert_type(storage), IrType::Ptr(_))
                            && self.get_interface_symbol(storage).is_none()
                    }
                    Some(TypeKind::Enum { symbol_id, .. }) => self.enum_is_boxed(symbol_id),
                    _ => false,
                }
            };
        if !opens {
            return None;
        }
        let ptr_u8 = IrType::Ptr(Box::new(IrType::U8));
        let open = self.get_or_register_extern_function(
            "haxe_open_reference_box",
            vec![ptr_u8.clone()],
            ptr_u8.clone(),
        );
        let reg_ty = self
            .builder
            .get_register_type(arg_reg)
            .unwrap_or(ptr_u8.clone());
        let as_ptr = if reg_ty == ptr_u8 {
            Some(arg_reg)
        } else {
            self.builder.build_bitcast(arg_reg, ptr_u8.clone())
        };
        let opened = as_ptr.and_then(|p| {
            self.builder
                .build_call_direct(open, vec![p], ptr_u8.clone())
        })?;
        let formal_ir = self.convert_type(formal);
        if formal_ir == ptr_u8 {
            return Some(opened);
        }
        self.builder.build_bitcast(opened, formal_ir)
    }

    /// An argument of a call to a function this context has only a stub for,
    /// converted to the formal its symbol declares.
    pub(crate) fn convert_arg_to_declared_formal(
        &mut self,
        arg_expr: &HirExpr,
        arg_reg: IrId,
        formal: Option<TypeId>,
    ) -> IrId {
        formal
            .and_then(|formal| self.open_reference_box_for_formal(arg_expr, arg_reg, formal))
            .unwrap_or(arg_reg)
    }

    /// Record `arg_reg` as a native handle when it fills a bare type
    /// parameter's slot with an instance of a runtime-managed class: the
    /// generic call then passes it as itself instead of opening it as a box.
    fn note_native_reference_argument(
        &mut self,
        arg_expr: &HirExpr,
        arg_reg: IrId,
        callee_func_id: Option<IrFunctionId>,
        param_index: usize,
    ) {
        let Some(formal) = callee_func_id.and_then(|f| self.declared_formal_type(f, param_index))
        else {
            return;
        };
        if !matches!(
            self.type_table.get(formal).map(|t| &t.kind),
            Some(TypeKind::TypeParameter { .. })
        ) {
            return;
        }
        let arg_ty = self.resolve_through_aliases(arg_expr.ty);
        if self.get_drop_behavior(arg_ty) != DropBehavior::RuntimeManaged
            || !matches!(
                self.type_table.get(arg_ty).map(|t| &t.kind),
                Some(TypeKind::Class { .. } | TypeKind::GenericInstance { .. })
            )
        {
            return;
        }
        if let Some(function) = self.builder.current_function_mut() {
            function.native_reference_regs.insert(arg_reg);
        }
    }

    pub(crate) fn maybe_materialize_for_call(
        &mut self,
        arg_expr: &HirExpr,
        arg_reg: IrId,
        callee_func_id: Option<IrFunctionId>,
        param_index: usize,
    ) -> IrId {
        // Path 1: Variable with existing anon_views entry → materialize from backing
        if let HirExprKind::Variable { symbol, .. } = &arg_expr.kind {
            if self.anon_views.contains_key(symbol) {
                if let Some(materialized) =
                    self.materialize_anon_view(arg_reg, *symbol, arg_expr.ty)
                {
                    return materialized;
                }
            }
        }

        self.note_native_reference_argument(arg_expr, arg_reg, callee_func_id, param_index);

        // Imported parameter names retain protocol identity even when a
        // restored method symbol supplied an erased local signature.
        let imported_param_name = callee_func_id
            .and_then(|id| self.external_function_param_iface_names.get(&id))
            .and_then(|names| names.get(param_index))
            .cloned()
            .flatten();
        if let Some(name) = imported_param_name
            .filter(|name| matches!(name.rsplit('.').next(), Some("Iterable" | "Iterator")))
        {
            if self
                .lookup_interface_symbol_by_qualified_name(&name)
                .is_none()
            {
                if let Some(handle) =
                    self.maybe_wrap_for_named_iter_protocol(arg_reg, arg_expr.ty, &name)
                {
                    return handle;
                }
            }
        }

        // Path 2: direct class→anon or wider-anon→anon conversion at the call boundary.
        // A `Null<T>` into a bare type parameter's slot opens to `T`.
        if let Some(formal) = callee_func_id.and_then(|f| self.declared_formal_type(f, param_index))
            && let Some(opened) = self.type_param_from_optional(arg_reg, arg_expr.ty, formal)
        {
            return opened;
        }
        if let Some(func_id) = callee_func_id {
            let param_types = self
                .function_param_hir_types
                .get(&func_id)
                .cloned()
                .or_else(|| self.external_constructor_param_types(func_id));
            if let Some(param_types) = param_types {
                if let Some(&param_type_id) = param_types.get(param_index) {
                    let resolved_param = self.resolve_through_aliases(param_type_id);
                    let resolved_arg = self.resolve_through_aliases(arg_expr.ty);

                    if let Some(null) = self.null_for_enum_formal(func_id, param_index, arg_expr) {
                        return null;
                    }

                    // A parameter typed `Iterable<T>`/`Iterator<T>` takes an
                    // iteration handle, built here while the argument's concrete
                    // type is still known. This precedes the anon handling below
                    // because both protocols are structural, and materializing one
                    // as a plain anonymous structure would drop the entry points.
                    if let Some(handle) =
                        self.maybe_wrap_for_iter_protocol(arg_reg, arg_expr.ty, param_type_id)
                    {
                        return handle;
                    }

                    // The inverse for an erased formal: a `Null<scalar>` travels as a
                    // box, but a `T` slot carries the scalar's own bits, as a plain Int
                    // passed there does — so the callee's `a == b` compares values.
                    if let Some(erased) =
                        self.unbox_optional_for_erased_formal(arg_reg, resolved_arg, resolved_param)
                    {
                        return erased;
                    }
                    self.mark_int_array_for_erased_view(arg_reg, arg_expr, param_type_id);
                    // A `Null<Int>` meets any other formal by value: a box slot
                    // (`Null<T>`, Dynamic) takes its box, an Int its value.
                    if self.builder.get_register_type(arg_reg) == Some(IrType::NullInt) {
                        let formal_ir = self.convert_type(param_type_id);
                        if formal_ir != IrType::NullInt {
                            if let Some(converted) = self.null_int_to_ir(arg_reg, &formal_ir) {
                                return converted;
                            }
                        }
                    }
                    // A register KNOWN to hold a box (a Dynamic call's result)
                    // handed to a typed or erased formal comes out of it.
                    if self.boxed_value_regs.contains(&arg_reg) {
                        if let Some(out) =
                            self.unbox_known_box_for_formal(arg_reg, resolved_arg, resolved_param)
                        {
                            return out;
                        }
                    }

                    // A tag-only enum bound for a `Null<T>` or `Null<E>` formal is
                    // its view, so the first constructor does not read as null.
                    if self.is_tag_only_enum_type(resolved_arg)
                        && self.builder.get_register_type(arg_reg) == Some(IrType::I64)
                        && matches!(
                            self.type_table.get(param_type_id).map(|t| &t.kind),
                            Some(TypeKind::Optional { inner_type })
                                if self.optional_inner_is_type_param(*inner_type)
                                    || self.is_tag_only_enum_type(*inner_type)
                        )
                        && let Some(view) = self
                            .resolve_enum_symbol(resolved_arg)
                            .and_then(|symbol| self.build_tag_enum_dynamic(symbol, arg_reg))
                    {
                        return view;
                    }
                    // Concrete → Dynamic at the call boundary must box, as Let/Assign and
                    // the Cast→Dynamic path do: a raw primitive would be read back as a
                    // bogus Dynamic pointer.
                    let param_is_dynamic = {
                        let type_table = self.type_table;
                        // `Null<scalar>` is also a boxed DynamicValue* (see convert_type),
                        // so gating on Dynamic alone would let a raw scalar travel into a
                        // Ptr(U8) slot the callee then unboxes.
                        // `Null<T>` takes a box too when the argument is a
                        // concrete scalar: raw 0 would read as null.
                        let arg_is_scalar = self.optional_inner_is_boxable_primitive(resolved_arg);
                        let param_is_optional_scalar =
                            match type_table.get(resolved_param).map(|t| &t.kind) {
                                Some(TypeKind::Optional { inner_type }) => {
                                    self.optional_inner_is_boxable_primitive(*inner_type)
                                        || (arg_is_scalar
                                            && self.optional_inner_is_type_param(*inner_type))
                                }
                                _ => false,
                            };
                        matches!(
                            type_table.get(resolved_param).map(|t| &t.kind),
                            Some(TypeKind::Dynamic)
                        ) || self.is_any_type(resolved_param)
                            || param_is_optional_scalar
                    };
                    // A `T` into a generic callee's Dynamic formal stays raw: an
                    // unannotated parameter of a generic function decays to
                    // Dynamic while its body reads the slot as the `T` it is.
                    let erased_into_generic = matches!(
                        self.type_table.get(resolved_arg).map(|t| &t.kind),
                        Some(TypeKind::TypeParameter { .. })
                    ) && self
                        .builder
                        .module
                        .functions
                        .get(&func_id)
                        .is_some_and(|f| !f.signature.type_params.is_empty());
                    if param_is_dynamic && !erased_into_generic {
                        let source_ty = if matches!(
                            self.type_table.get(resolved_arg).map(|ty| &ty.kind),
                            Some(TypeKind::Dynamic)
                        ) {
                            match &arg_expr.kind {
                                HirExprKind::Variable { symbol, .. } => self
                                    .symbol_table
                                    .get_symbol(*symbol)
                                    .map(|symbol| symbol.type_id)
                                    .unwrap_or(arg_expr.ty),
                                _ => arg_expr.ty,
                            }
                        } else {
                            arg_expr.ty
                        };
                        let box_target = if self.is_any_type(resolved_param) {
                            self.type_table.dynamic_type()
                        } else {
                            param_type_id
                        };
                        if let Some(boxed) = self.maybe_box_value(arg_reg, source_ty, box_target) {
                            if boxed != arg_reg {
                                return boxed;
                            }
                        }
                        // The typer may call the value Dynamic or an abstract
                        // (`i64.high` is an Int32) while the register holds a
                        // scalar; the slot still takes a box, never raw bits.
                        if let Some(boxed) = self.box_scalar_register(arg_reg) {
                            return boxed;
                        }
                    }

                    // Dynamic -> concrete is the inverse, with the rule a Let
                    // applies: the callee reads its formal raw. A scalar formal
                    // always unboxes; a String, Array or anonymous formal
                    // unboxes by tag, which leaves a raw one alone (none begins
                    // with its tag). Class formals are left as they are -- a
                    // Dynamic-typed expression can hold a raw object pointer
                    // (an inlined call's result does), and a class box is not
                    // distinguishable from one.
                    let param_unboxes = {
                        let type_table = self.type_table;
                        matches!(
                            type_table.get(resolved_param).map(|t| &t.kind),
                            Some(TypeKind::Int)
                                | Some(TypeKind::Float)
                                | Some(TypeKind::Bool)
                                | Some(TypeKind::String)
                                | Some(TypeKind::Array { .. })
                                | Some(TypeKind::Anonymous { .. })
                        ) || self.convert_type(resolved_param) == IrType::F32
                    };
                    if param_unboxes {
                        if let Some(unboxed) =
                            self.maybe_unbox_value(arg_reg, resolved_arg, resolved_param)
                        {
                            if unboxed != arg_reg {
                                return unboxed;
                            }
                        }
                    }
                    if let Some(opened) =
                        self.open_reference_box_for_formal(arg_expr, arg_reg, param_type_id)
                    {
                        return opened;
                    }

                    let param_is_anon = {
                        let type_table = self.type_table;
                        type_table
                            .get(resolved_param)
                            .map(|t| matches!(t.kind, TypeKind::Anonymous { .. }))
                            .unwrap_or(false)
                    };

                    if param_is_anon {
                        let arg_kind = {
                            let type_table = self.type_table;
                            type_table.get(resolved_arg).map(|t| t.kind.clone())
                        };

                        match arg_kind {
                            Some(TypeKind::Class { .. }) => {
                                // Class→anon: build temporary AnonBacking::Class and materialize
                                if let Some(handle) = self.materialize_class_to_anon(
                                    arg_reg,
                                    resolved_arg,
                                    resolved_param,
                                ) {
                                    return handle;
                                }
                            }
                            Some(TypeKind::Anonymous { .. }) => {
                                // Wider-anon→narrower-anon: materialize with index remapping
                                if resolved_arg != resolved_param {
                                    if let Some(handle) = self.materialize_wider_anon_to_anon(
                                        arg_reg,
                                        resolved_arg,
                                        resolved_param,
                                    ) {
                                        return handle;
                                    }
                                }
                            }
                            _ => {}
                        }
                    }

                    // Path 3: Class → Interface at the call boundary. An interface-typed
                    // parameter needs a fat pointer, or dispatch on it reads garbage off
                    // the raw class pointer. `wrap_in_interface_fat_ptr` handles vtable
                    // presence itself, with a lazy-build fallback for (class, interface)
                    // pairs that eager registration missed.
                    if let Some(iface_sym) = self.get_interface_symbol(resolved_param) {
                        // Don't double-wrap an already-fat interface value.
                        if self.interface_wrapped_args.contains(&arg_reg) {
                            return arg_reg;
                        }
                        // Already a fat pointer of this same interface (the receiver of
                        // `iface.method()`, a forwarded interface-typed local): wrapping
                        // again would resolve a class through the drift-prone
                        // type→SymbolId path and overwrite the real vtable with an empty
                        // one, so pass it through.
                        if self.get_interface_symbol(resolved_arg) == Some(iface_sym)
                            || self.is_abstract_over_interface(resolved_arg)
                        {
                            return arg_reg;
                        }
                        // A syntactic `new ClassName()` (optionally behind a Cast) carries
                        // an authoritative class name, so it resolves by FQN ONLY and never
                        // falls through to `get_class_symbol`, whose type→SymbolId lookup
                        // drifts across compile contexts. Resolvable here → normal vtable
                        // wrap; not materialized in this context → by-name wrap with
                        // forward-ref thunks that dedupe at merge.
                        if let Some(class_fqn) = self.new_arg_class_fqn(arg_expr) {
                            if let Some(class_sym) = self.lookup_class_symbol_by_name(&class_fqn) {
                                if let Some(wrapped) = self.wrap_in_interface_fat_ptr_for(
                                    arg_reg,
                                    arg_expr.ty,
                                    class_sym,
                                    iface_sym,
                                ) {
                                    self.interface_wrapped_args.insert(wrapped);
                                    return wrapped;
                                }
                            }
                            if let Some(wrapped) = self
                                .wrap_new_class_as_interface_by_name(arg_reg, &class_fqn, iface_sym)
                            {
                                self.interface_wrapped_args.insert(wrapped);
                                return wrapped;
                            }
                        }
                        // Not a `new` expr: the static class of the variable/field/call is
                        // the trustworthy handle, recovered from the register's class hint
                        // when the typechecker promoted the arg to the interface.
                        let class_sym = self
                            .get_class_symbol(resolved_arg)
                            .or_else(|| self.map_container_class_symbol(resolved_arg))
                            .or_else(|| self.recover_arg_concrete_class(arg_expr, arg_reg));
                        if let Some(class_sym) = class_sym {
                            if let Some(wrapped) = self.wrap_in_interface_fat_ptr_for(
                                arg_reg,
                                arg_expr.ty,
                                class_sym,
                                iface_sym,
                            ) {
                                // The fat pointer may escape through the callee (pushed
                                // into a long-lived Array<I>), so marking it escaped keeps
                                // callers from pushing it to `temp_heap_values` and freeing
                                // it on return.
                                self.interface_wrapped_args.insert(wrapped);
                                return wrapped;
                            }
                        }
                    }
                }
            }
        }

        // Path 3 fallback for imported callees, whose HIR never went through this
        // context's lowering so their param types are absent from
        // `function_param_hir_types`: resolve the interface symbol from the per-param
        // qualified names in `external_function_param_iface_names` and run the same wrap.
        if let Some(func_id) = callee_func_id {
            if !self.function_param_hir_types.contains_key(&func_id) {
                if let Some(names) = self
                    .external_function_param_iface_names
                    .get(&func_id)
                    .cloned()
                {
                    if let Some(Some(param_name)) = names.get(param_index) {
                        // The name is all this context holds of an imported
                        // callee's signature, and it can only mean one thing:
                        // an interface's name, or a protocol's. Resolving the
                        // interface first settles which, so a program that
                        // declares its own `Iterator`/`Iterable` interface keeps
                        // the fat pointer its callee dispatches through.
                        let iface_sym = self.lookup_interface_symbol_by_qualified_name(param_name);
                        // A parameter the callee declares as `Iterable<T>`/
                        // `Iterator<T>` takes an iteration handle, built here
                        // while the argument's concrete type is still known.
                        // Both protocols are structural, so a value that reaches
                        // the callee as a plain pointer arrives with no entry
                        // points at all.
                        if iface_sym.is_none() {
                            if let Some(handle) = self.maybe_wrap_for_named_iter_protocol(
                                arg_reg,
                                arg_expr.ty,
                                param_name,
                            ) {
                                return handle;
                            }
                        }
                        if let Some(iface_sym) = iface_sym {
                            // Don't double-wrap a value that is already a fat pointer: the
                            // nested wrapper would become the callee's `this`.
                            if self.interface_wrapped_args.contains(&arg_reg) {
                                return arg_reg;
                            }
                            // Already an interface value of this same interface (see the
                            // primary path): re-wrapping would build a bogus-class fat ptr.
                            if self.get_interface_symbol(arg_expr.ty) == Some(iface_sym) {
                                return arg_reg;
                            }
                            // As in the primary path, a syntactic `new ClassName()`
                            // resolves by FQN only: resolvable here → normal vtable wrap;
                            // otherwise by-name wrap with forward-ref thunks.
                            if let Some(class_fqn) = self.new_arg_class_fqn(arg_expr) {
                                if let Some(class_sym) =
                                    self.lookup_class_symbol_by_name(&class_fqn)
                                {
                                    self.interface_vtables.remove(&(class_sym, iface_sym));
                                    if let Some(wrapped) = self.wrap_in_interface_fat_ptr_for(
                                        arg_reg,
                                        arg_expr.ty,
                                        class_sym,
                                        iface_sym,
                                    ) {
                                        self.interface_wrapped_args.insert(wrapped);
                                        return wrapped;
                                    }
                                }
                                if let Some(wrapped) = self.wrap_new_class_as_interface_by_name(
                                    arg_reg, &class_fqn, iface_sym,
                                ) {
                                    self.interface_wrapped_args.insert(wrapped);
                                    return wrapped;
                                }
                            }
                            // Not a `new` expr: the typechecker often promotes the arg to
                            // the interface, erasing the class from `arg_expr.ty` while the
                            // register still holds a raw class object, recoverable from the
                            // class hint. Any pre-cached vtable is dropped first — its
                            // method SymbolIds may come from the class's originating
                            // context, so the lazy name-based rebuild must resolve against
                            // the current symbol table.
                            let class_sym = self
                                .get_class_symbol(arg_expr.ty)
                                .or_else(|| self.recover_arg_concrete_class(arg_expr, arg_reg));
                            if let Some(class_sym) = class_sym {
                                self.interface_vtables.remove(&(class_sym, iface_sym));
                                if let Some(wrapped) = self.wrap_in_interface_fat_ptr_for(
                                    arg_reg,
                                    arg_expr.ty,
                                    class_sym,
                                    iface_sym,
                                ) {
                                    self.interface_wrapped_args.insert(wrapped);
                                    return wrapped;
                                }
                            }
                        }
                    }
                }
            }
        }

        arg_reg
    }
}

impl<'a> HirToMirContext<'a> {
    /// An abstract whose underlying type is an interface: its values are
    /// already interface fat pointers. A generic abstract's instance leaves
    /// the underlying type to its declaration.
    pub(crate) fn is_abstract_over_interface(&self, ty: TypeId) -> bool {
        let Some(TypeKind::Abstract {
            symbol_id,
            underlying,
            ..
        }) = self.type_table.get(ty).map(|t| &t.kind)
        else {
            return false;
        };
        let underlying = underlying.or_else(|| {
            let declared = self.symbol_table.get_symbol(*symbol_id)?.type_id;
            match self.type_table.get(declared).map(|t| &t.kind) {
                Some(TypeKind::Abstract { underlying, .. }) => *underlying,
                _ => None,
            }
        });
        underlying.is_some_and(|u| {
            self.get_interface_symbol(self.resolve_through_aliases(u))
                .is_some()
        })
    }
}
