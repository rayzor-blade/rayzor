//! Calls whose target is not yet defined: resolved by name, or registered as
//! a forward reference for a later module.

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
use crate::tast::symbols::{SymbolFlags, SymbolKind};
use crate::tast::{
    InternedString, SourceLocation, StringInterner, SymbolId, SymbolTable, TypeId, TypeKind,
    TypeTable,
};
use log::{debug, trace, warn};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

impl<'a> HirToMirContext<'a> {
    /// The formal types a function symbol declares, receiver excluded.
    fn declared_call_formals(&self, function: SymbolId) -> Vec<TypeId> {
        self.symbol_table
            .get_symbol(function)
            .and_then(|symbol| self.resolve_function_type_signature(symbol.type_id))
            .map(|(params, _)| params)
            .unwrap_or_default()
    }

    pub(crate) fn try_forward_declared_call(
        &mut self,
        expr: &HirExpr,
        result_type: IrType,
        fell_through: &mut bool,
    ) -> Option<IrId> {
        let HirExprKind::Call {
            callee,
            args,
            is_method,
            type_args,
            ..
        } = &expr.kind
        else {
            unreachable!("try_forward_declared_call on a non-Call expression")
        };
        if let HirExprKind::Variable { symbol, .. } = &callee.kind {
            let unresolved_call_args = if !*is_method {
                self.effective_static_call_args(args)
            } else {
                args
            };
            if let Some(sym_info) = self.symbol_table.get_symbol(*symbol) {
                // Only a function can be the target of a direct call resolved by
                // name. A variable that merely holds a function value carries a
                // qualified name too — statics are qualified `Class.field` — so
                // without this it is taken for a function whose body has not been
                // compiled yet, and the call is emitted against a stub that no
                // later module ever defines. Falling through instead lowers it as
                // an indirect call through the variable, which is what it is.
                if sym_info.kind != SymbolKind::Function {
                    *fell_through = true;
                    return None;
                }
                if let Some(qual_name) = sym_info.qualified_name {
                    if let Some(qual_name_str) = self.string_interner.get(qual_name) {
                        let _method_name = self
                            .string_interner
                            .get(sym_info.name)
                            .unwrap_or("<unknown>");
                        debug!("[PRE-CHECK] Qualified name: '{}'", qual_name_str);

                        // An already-compiled function is in the name map.
                        if let Some(&existing_func_id) =
                            self.external_function_name_map.get(qual_name_str)
                        {
                            self.builder.call_label =
                                Some(format!("NAME_MAP_HIT:{}", qual_name_str));
                            debug!(
                                "[NAME MAP HIT] Found '{}' in external_function_name_map -> {:?}",
                                qual_name_str, existing_func_id
                            );

                            // The callee is not lowered here, so the formals its symbol
                            // declares say what each argument must be.
                            let formals = self.declared_call_formals(*symbol);
                            let offset = usize::from(*is_method);
                            let mut arg_regs: Vec<_> = Vec::new();
                            for (i, a) in unresolved_call_args.iter().enumerate() {
                                if let Some(reg) = self.lower_expression(a) {
                                    let formal =
                                        i.checked_sub(offset).and_then(|p| formals.get(p).copied());
                                    arg_regs
                                        .push(self.convert_arg_to_declared_formal(a, reg, formal));
                                }
                            }
                            if arg_regs.len() == unresolved_call_args.len() {
                                let types: Vec<TypeId> =
                                    unresolved_call_args.iter().map(|a| a.ty).collect();
                                let params: Vec<usize> = (0..types.len()).collect();
                                self.box_int64_args_for_box_slots(
                                    existing_func_id,
                                    &mut arg_regs,
                                    &types,
                                    &params,
                                );
                            }

                            let type_args = type_args
                                .iter()
                                .map(|ty| self.convert_type_arg(*ty))
                                .collect::<Vec<_>>();
                            return if type_args.is_empty() {
                                self.builder.build_call_direct(
                                    existing_func_id,
                                    arg_regs,
                                    result_type,
                                )
                            } else {
                                self.builder.build_call_direct_with_type_args(
                                    existing_func_id,
                                    arg_regs,
                                    result_type,
                                    type_args,
                                )
                            };
                        }

                        self.builder.call_label = Some(format!("FORWARD_REF:{}", qual_name_str));
                        debug!(
                            "[FORWARD REF] Registering forward reference for unresolved call to '{}'",
                            qual_name_str
                        );

                        let formals = self.declared_call_formals(*symbol);
                        let offset = usize::from(*is_method);
                        let mut arg_regs = Vec::new();
                        let mut param_types = Vec::new();
                        for (i, arg) in unresolved_call_args.iter().enumerate() {
                            if let Some(reg) = self.lower_expression(arg) {
                                let formal =
                                    i.checked_sub(offset).and_then(|p| formals.get(p).copied());
                                arg_regs
                                    .push(self.convert_arg_to_declared_formal(arg, reg, formal));
                                param_types.push(self.convert_type(arg.ty));
                            }
                        }

                        // Keyed by qualified name; resolved during module linking.
                        let forward_func_id = self.register_stdlib_mir_forward_ref(
                            qual_name_str,
                            param_types,
                            result_type.clone(),
                        );

                        debug!(
                            "[FORWARD REF] Registered forward ref to '{}' with ID {:?}",
                            qual_name_str, forward_func_id
                        );

                        let type_args = type_args
                            .iter()
                            .map(|ty| self.convert_type_arg(*ty))
                            .collect::<Vec<_>>();
                        return if type_args.is_empty() {
                            self.builder
                                .build_call_direct(forward_func_id, arg_regs, result_type)
                        } else {
                            self.builder.build_call_direct_with_type_args(
                                forward_func_id,
                                arg_regs,
                                result_type,
                                type_args,
                            )
                        };
                    }
                }
            }
        }
        *fell_through = true;
        None
    }
}
