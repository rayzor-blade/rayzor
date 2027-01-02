//! Assignment targets: the read side of compound assignment, and the write.

use super::*;
use crate::ir::drop_analysis::{DropBehavior, DropPointAnalyzer, DropPoints};
use crate::ir::hir::*;
use crate::ir::{
    ArrayField, BinaryOp, CallingConvention, CompareOp, EnvironmentLayout, FunctionKind,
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
    pub(crate) fn lower_lvalue_read(&mut self, lvalue: &HirLValue) -> Option<IrId> {
        match lvalue {
            HirLValue::Variable(symbol) => {
                if let Some(getter) = self.static_property_accessor(*symbol, true) {
                    let ty = self
                        .symbol_table
                        .get_symbol(*symbol)
                        .map(|s| self.convert_type(s.type_id))
                        .unwrap_or(IrType::I32);
                    return self.builder.build_call_direct(getter, Vec::new(), ty);
                }
                if let Some(global) = self.static_global_for(*symbol) {
                    return self
                        .builder
                        .build_load_global(global, self.global_type_of(global));
                }
                if let Some(&cell) = self.capture_cells.get(symbol) {
                    let ty = self
                        .symbol_table
                        .get_symbol(*symbol)
                        .map(|sym| self.convert_type(sym.type_id))
                        .or_else(|| {
                            self.symbol_map
                                .get(symbol)
                                .and_then(|reg| self.builder.get_register_type(*reg))
                        })
                        .unwrap_or(IrType::I64);
                    self.builder.build_load(cell, ty)
                } else {
                    self.symbol_map.get(symbol).copied()
                }
            }
            HirLValue::Field { object, field } => {
                if let Some(obj_reg) = self.lower_expression(object) {
                    let receiver_ty = object.ty;
                    // TODO: look up the field type from the symbol table; the runtime
                    // call path does not need it.
                    let field_ty = TypeId(u32::MAX);
                    self.lower_field_access(
                        obj_reg,
                        *field,
                        receiver_ty,
                        field_ty,
                        matches!(object.kind, HirExprKind::Super),
                    )
                } else {
                    None
                }
            }
            HirLValue::Index { object, index } => {
                if let Some(obj_reg) = self.lower_expression(object) {
                    if let Some(idx_reg) = self.lower_index_operand(object.ty, index) {
                        self.load_index_with_regs(obj_reg, idx_reg, object.ty, None)
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
        }
    }

    pub(crate) fn lower_lvalue_write(&mut self, lvalue: &HirLValue, value: IrId) -> Option<IrId> {
        match lvalue {
            HirLValue::Variable(symbol) => {
                if let Some(setter) = self.static_property_accessor(*symbol, false) {
                    let return_ty = self
                        .symbol_table
                        .get_symbol(*symbol)
                        .map(|s| self.convert_type(s.type_id))
                        .unwrap_or(IrType::I32);
                    return self
                        .builder
                        .build_call_direct(setter, vec![value], return_ty);
                }
                // A binding of this function is never a global, whatever its name.
                let is_local =
                    self.symbol_map.contains_key(symbol) || self.capture_cells.contains_key(symbol);
                let global_id = (!is_local)
                    .then(|| self.static_global_for(*symbol))
                    .flatten()
                    .or_else(|| {
                        if is_local {
                            return None;
                        }
                        // Name-based fallback: SymbolIds may differ between contexts
                        let sym_name = self
                            .symbol_table
                            .get_symbol(*symbol)
                            .and_then(|s| self.string_interner.get(s.name))?;
                        for (&gsym, &gid) in &self.global_symbol_map {
                            if let Some(gsym_info) = self.symbol_table.get_symbol(gsym) {
                                if let Some(gname) = self.string_interner.get(gsym_info.name) {
                                    if gname == sym_name {
                                        return Some(gid);
                                    }
                                }
                            }
                        }
                        // Also search module globals by name suffix
                        for global in self.builder.module.globals.values() {
                            if global.name.ends_with(&format!(".{}", sym_name))
                                || global.name == sym_name
                            {
                                return Some(global.id);
                            }
                        }
                        None
                    });
                let global_id = global_id.or_else(|| {
                    if is_local {
                        None
                    } else {
                        self.forward_static_global(*symbol)
                    }
                });
                if let Some(global_id) = global_id {
                    self.builder.build_store_global(global_id, value);
                    // Untrack from drop system — value escapes to global storage
                    self.owned_heap_values.remove(symbol);
                    return Some(value);
                }

                if let Some(&cell) = self.capture_cells.get(symbol) {
                    let _ = self.store_capture_cell(cell, value);
                    self.symbol_map.insert(*symbol, value);
                    return Some(value);
                }

                // Kept for the type of the previous binding.
                let old_reg = self.symbol_map.get(symbol).copied();

                self.symbol_map.insert(*symbol, value);

                // The new value register needs a local entry for phi node tracking.
                if let Some(func) = self.builder.current_function_mut() {
                    if !func.locals.contains_key(&value) {
                        let var_type = old_reg
                            .and_then(|r| func.locals.get(&r))
                            .map(|local| local.ty.clone())
                            .unwrap_or(IrType::Ptr(Box::new(IrType::Void)));

                        let var_name = self
                            .symbol_table
                            .get_symbol(*symbol)
                            .and_then(|s| self.string_interner.get(s.name))
                            .map(|s| s.to_string())
                            .unwrap_or_else(|| format!("var_{}", symbol.as_raw()));

                        func.locals.insert(
                            value,
                            crate::ir::IrLocal {
                                name: format!("{}_v{}", var_name, value.0),
                                ty: var_type,
                                mutable: true,
                                source_location: crate::ir::IrSourceLocation::unknown(),
                                allocation: crate::ir::AllocationHint::Register,
                            },
                        );
                    }
                }
            }
            HirLValue::Field { object, field } => {
                if let Some(obj_reg) = self.lower_expression(object) {
                    return self.store_field_with_regs(obj_reg, object, field, value);
                }
            }
            HirLValue::Index { object, index } => {
                if let Some(obj_reg) = self.lower_expression(object) {
                    if let Some(idx_reg) = self.lower_index_operand(object.ty, index) {
                        self.store_index_with_regs(obj_reg, idx_reg, object.ty, value);
                    }
                }
            }
        }
        Some(value)
    }

    /// Store `value` into `obj_reg`'s `field`, given the receiver ALREADY
    /// lowered. Read-modify-write targets — `o.n++` — must evaluate the
    /// receiver once, so they cannot go through the `HirLValue` entry point,
    /// which lowers it itself. Sharing the one body also keeps a compound
    /// target reaching every receiver an assignment reaches: an anonymous
    /// structure, a Dynamic, a `@:cstruct`, a static.
    pub(crate) fn store_field_with_regs(
        &mut self,
        obj_reg: IrId,
        object: &HirExpr,
        field: &SymbolId,
        value: IrId,
    ) -> Option<IrId> {
        // A static property named through an instance calls its setter with
        // no receiver.
        if let Some(setter) = self.static_property_accessor(*field, false) {
            let return_ty = self
                .builder
                .module
                .functions
                .get(&setter)
                .map(|f| f.signature.return_type.clone())
                .unwrap_or(IrType::Void);
            return self
                .builder
                .build_call_direct(setter, vec![value], return_ty);
        }
        // `___Int64`'s constructor writes its words; the value is a native
        // i64 built by `Int64_make`, so there is no slot to write.
        if self.is_int64_type(object.ty) {
            return Some(value);
        }
        // A type parameter's value is written by name, as it is read.
        if matches!(
            self.type_table
                .get(self.resolve_through_aliases(object.ty))
                .map(|t| &t.kind),
            Some(TypeKind::TypeParameter { .. })
        ) {
            let ptr_ty = IrType::Ptr(Box::new(IrType::U8));
            let name = self
                .symbol_table
                .get_symbol(*field)
                .and_then(|s| self.string_interner.get(s.name))
                .map(str::to_owned)?;
            self.dynamic_member_names.insert(name.clone());
            let name_reg = self.builder.build_const(IrValue::String(name))?;
            let value_ty = self.builder.get_register_type(value);
            let boxed = if matches!(&value_ty, Some(IrType::String))
                || matches!(&value_ty, Some(IrType::Ptr(inner)) if matches!(inner.as_ref(), IrType::String))
            {
                self.box_value_for_dynamic(value, self.type_table.string_type())
            } else {
                value_ty.and_then(|ty| self.box_primitive_to_dynamic(value, ty))
            }
            .unwrap_or(value);
            let object_ptr = self.coerce_reg_to(obj_reg, &ptr_ty)?;
            let setter = self.get_or_register_extern_function(
                "haxe_reflect_set_field",
                vec![ptr_ty.clone(), ptr_ty.clone(), ptr_ty],
                IrType::Void,
            );
            self.builder
                .build_call_direct(setter, vec![object_ptr, name_reg, boxed], IrType::Void);
            return Some(value);
        }
        if self.get_interface_symbol(object.ty).is_some() {
            if let Some(crate::tast::PropertyAccessor::Method(setter)) = self
                .interface_property_access(object.ty, *field)
                .map(|info| info.setter)
            {
                let result_ty = self.builder.get_register_type(value).unwrap_or(IrType::I32);
                return self.call_interface_accessor(
                    obj_reg,
                    object.ty,
                    setter,
                    Some(value),
                    result_ty,
                );
            }
            let ptr_ty = IrType::Ptr(Box::new(IrType::U8));
            let Some(object_ptr) = self.builder.build_load(obj_reg, ptr_ty.clone()) else {
                return Some(value);
            };
            let Some(name) = self
                .symbol_table
                .get_symbol(*field)
                .and_then(|s| self.string_interner.get(s.name))
                .map(str::to_owned)
            else {
                return Some(value);
            };
            self.dynamic_member_names.insert(name.clone());
            let Some(name_reg) = self.builder.build_const(IrValue::String(name)) else {
                return Some(value);
            };
            // Box scalars so the runtime can convert to the implementing
            // field's declared storage (e.g. an Int interface writes Float).
            let stored_value = value;
            let value = self
                .builder
                .get_register_type(value)
                .and_then(|ty| self.box_primitive_to_dynamic(value, ty))
                .unwrap_or(value);
            let setter = self.get_or_register_extern_function(
                "haxe_reflect_set_field",
                vec![ptr_ty.clone(), ptr_ty.clone(), ptr_ty],
                IrType::Void,
            );
            self.builder
                .build_call_direct(setter, vec![object_ptr, name_reg, value], IrType::Void);
            return Some(stored_value);
        }
        // Check if this is a property with a custom setter.
        // Clone the info so the immutable borrow of `self` is released
        // before any of the per-arm fallbacks that need `&mut self`.
        let property_info_owned = self
            .property_access_map
            .get(field)
            .or_else(|| {
                self.abstract_property_accessors
                    .get(field)
                    .filter(|info| matches!(info.setter, crate::tast::PropertyAccessor::Method(_)))
            })
            .cloned();
        if let Some(property_info) = property_info_owned
            .as_ref()
            .filter(|_| !self.bypass_accessors)
        {
            match &property_info.setter {
                // The guard keeps `this.p = v` inside `p`'s own setter on the
                // backing slot, where calling the setter would re-enter the
                // function being lowered.
                crate::tast::PropertyAccessor::Method(setter_method_name)
                    if matches!(object.kind, HirExprKind::Super)
                        || !self.is_inside_own_accessor(obj_reg, *setter_method_name) =>
                {
                    let setter_func_id = self
                        .resolve_method_function_id(object.ty, *setter_method_name)
                        .or_else(|| {
                            let ty = self.resolve_through_aliases(object.ty);
                            let TypeKind::Abstract { symbol_id, .. } =
                                &self.type_table.get(ty)?.kind
                            else {
                                return None;
                            };
                            let method =
                                self.resolve_class_method_symbol(*symbol_id, *setter_method_name)?;
                            self.resolve_function_id_with_qualified_fallback(method)
                        });
                    let receiver_ty = object.ty;
                    // An extern class's accessor is a runtime function of its
                    // own (`sys.thread.Tls.set_value`), so it has no function
                    // id here, and the scan below would find another class's
                    // accessor of that name.
                    if setter_func_id.is_none()
                        && self
                            .try_property_call_via_stdlib(
                                receiver_ty,
                                *setter_method_name,
                                vec![obj_reg, value],
                                IrType::Void,
                            )
                            .is_some()
                    {
                        return Some(value);
                    }
                    let setter_func_id = setter_func_id.or_else(|| {
                        self.function_map
                            .iter()
                            .find(|(sym_id, _)| {
                                self.symbol_table
                                    .get_symbol(**sym_id)
                                    .is_some_and(|symbol| symbol.name == *setter_method_name)
                            })
                            .map(|(_, func_id)| *func_id)
                    });

                    if let Some(func_id) = setter_func_id {
                        // Setters take (this, value) and return the value set.
                        let return_type = self
                            .builder
                            .module
                            .functions
                            .get(&func_id)
                            .map(|func| func.signature.return_type.clone())
                            .or_else(|| self.builder.get_register_type(value))
                            .unwrap_or(IrType::I32);
                        // A static's setter takes the value alone.
                        let is_static = self
                            .builder
                            .module
                            .functions
                            .get(&func_id)
                            .is_some_and(|f| f.signature.parameters.len() == 1);
                        if is_static {
                            return self.builder.build_call_direct(
                                func_id,
                                vec![value],
                                return_type,
                            );
                        }

                        return self.call_instance_accessor(
                            object.ty,
                            *setter_method_name,
                            func_id,
                            vec![obj_reg, value],
                            return_type,
                            matches!(object.kind, HirExprKind::Super),
                        );
                    }

                    let method_name_str = self
                        .string_interner
                        .get(*setter_method_name)
                        .unwrap_or("<unknown>");

                    // A setter declared on a class whose module lowers later
                    // (a placeholder parent) links by its qualified name, as
                    // a call to such a method does.
                    let owner_qn = self
                        .class_qualified_name_of_type(receiver_ty)
                        .or_else(|| self.field_class_names.get(field).cloned())
                        .map(|start| {
                            // The ancestor that declares the setter, per the
                            // declaration index; the receiver's class if none does.
                            let Some(index) = self.static_sig_index.clone() else {
                                return start;
                            };
                            let mut index = index.borrow_mut();
                            let mut cur = Some(start.clone());
                            for _ in 0..16 {
                                let Some(c) = cur else { break };
                                if index.declares_instance_method(&c, method_name_str) {
                                    return c;
                                }
                                cur = index.parent_of(&c);
                            }
                            start
                        });
                    if let Some(owner) = owner_qn {
                        let value_ty = self.builder.get_register_type(value).unwrap_or(IrType::I64);
                        let forward = self.register_stdlib_mir_forward_ref(
                            &format!("{owner}.{method_name_str}"),
                            vec![IrType::Ptr(Box::new(IrType::Void)), value_ty.clone()],
                            value_ty.clone(),
                        );
                        return self.call_instance_accessor(
                            receiver_ty,
                            *setter_method_name,
                            forward,
                            vec![obj_reg, value],
                            value_ty,
                            matches!(object.kind, HirExprKind::Super),
                        );
                    }

                    self.add_error(
                        &format!("Property setter method '{}' not found", method_name_str),
                        SourceLocation::unknown(),
                    );
                    return Some(value);
                }
                crate::tast::PropertyAccessor::Null => {
                    // `null` setter = writable from inside the class only;
                    // access control is enforced in the type checker, so
                    // lowering falls through to direct field access.
                }
                crate::tast::PropertyAccessor::Never => {
                    self.add_error(
                        "Cannot write to read-only property (never setter)",
                        SourceLocation::unknown(),
                    );
                    return Some(value);
                }
                crate::tast::PropertyAccessor::Default | crate::tast::PropertyAccessor::Dynamic => {
                    // Fall through to direct field access
                }
                crate::tast::PropertyAccessor::Method(_) => {
                    // An `@:isVar` property written from inside its own setter:
                    // fall through to a direct store into the backing slot.
                }
            }
        }

        // Structural subtyping: if object is a variable with an anon view,
        // redirect field store to the backing representation
        if let HirExprKind::Variable {
            symbol: obj_sym, ..
        } = &object.kind
        {
            if let Some(backing) = self.anon_views.get(obj_sym).cloned() {
                let field_name = self
                    .symbol_table
                    .get_symbol(*field)
                    .and_then(|s| self.string_interner.get(s.name))
                    .map(|s| s.to_string());

                if let Some(field_name) = field_name {
                    match &backing {
                        AnonBacking::Class { field_map, .. } => {
                            if let Some((_, gep_idx, field_type_id)) =
                                field_map.iter().find(|(n, ..)| *n == field_name)
                            {
                                let field_ir_ty = self.convert_type(*field_type_id);
                                let idx_const =
                                    self.builder.build_const(IrValue::I64(*gep_idx as i64));
                                if let Some(idx_c) = idx_const {
                                    let field_ptr = self.builder.build_gep(
                                        obj_reg,
                                        vec![idx_c],
                                        field_ir_ty.clone(),
                                    );
                                    if let Some(fp) = field_ptr {
                                        self.builder.build_store(fp, value);
                                        return Some(value);
                                    }
                                }
                            }
                        }
                        AnonBacking::WiderAnon { field_map, .. } => {
                            if let Some((_, src_idx, field_type_id)) =
                                field_map.iter().find(|(n, ..)| *n == field_name)
                            {
                                let anon_set_id = self.get_or_register_extern_function(
                                    "rayzor_anon_set_field_by_index",
                                    vec![
                                        IrType::Ptr(Box::new(IrType::U8)),
                                        IrType::I32,
                                        IrType::I64,
                                    ],
                                    IrType::Void,
                                );
                                let coerced = self.coerce_to_i64(value, *field_type_id);
                                let idx_val =
                                    self.builder.build_const(IrValue::I32(*src_idx as i32));
                                if let (Some(cv), Some(iv)) = (coerced, idx_val) {
                                    self.builder.build_call_direct(
                                        anon_set_id,
                                        vec![obj_reg, iv, cv],
                                        IrType::Void,
                                    );
                                    return Some(value);
                                }
                            }
                        }
                    }
                }
            }
        }

        // Anonymous types (or typedef aliases to one) store by sorted
        // field index through rayzor_anon_set_field_by_index.
        {
            let resolved_obj_ty = self.resolve_storage_type(object.ty);
            let is_anon = {
                let type_table = self.type_table;
                if let Some(ty_info) = type_table.get(resolved_obj_ty) {
                    matches!(ty_info.kind, TypeKind::Anonymous { .. })
                } else {
                    false
                }
            };

            if is_anon {
                let field_name = self
                    .symbol_table
                    .get_symbol(*field)
                    .and_then(|s| self.string_interner.get(s.name))
                    .map(|s| s.to_string());

                if let Some(field_name) = field_name {
                    // With an optional field the object may lack slots the type
                    // names, so its indices are not the type's: write by name.
                    let optional_field_type =
                        match self.type_table.get(resolved_obj_ty).map(|t| &t.kind) {
                            Some(TypeKind::Anonymous { fields })
                                if fields.iter().any(|f| f.optional) =>
                            {
                                fields
                                    .iter()
                                    .find(|f| {
                                        self.string_interner.get(f.name)
                                            == Some(field_name.as_str())
                                    })
                                    .map(|f| f.type_id)
                            }
                            _ => None,
                        };
                    if let Some(field_ty) = optional_field_type {
                        let ptr_ty = IrType::Ptr(Box::new(IrType::U8));
                        self.dynamic_member_names.insert(field_name.clone());
                        let name_reg = self.builder.build_const(IrValue::String(field_name))?;
                        let dynamic = self.type_table.dynamic_type();
                        let field_ty = self.abstract_field_storage(field_ty);
                        let boxed = self.maybe_box_value(value, field_ty, dynamic)?;
                        let object_ptr = self.coerce_reg_to(obj_reg, &ptr_ty)?;
                        let setter = self.get_or_register_extern_function(
                            "haxe_reflect_set_field",
                            vec![ptr_ty.clone(), ptr_ty.clone(), ptr_ty],
                            IrType::Void,
                        );
                        self.builder.build_call_direct(
                            setter,
                            vec![object_ptr, name_reg, boxed],
                            IrType::Void,
                        );
                        return Some(value);
                    }
                    let sorted_index = {
                        let type_table = self.type_table;
                        if let Some(ty_info) = type_table.get(resolved_obj_ty) {
                            if let TypeKind::Anonymous {
                                fields: anon_fields,
                            } = &ty_info.kind
                            {
                                let mut field_names: Vec<String> = anon_fields
                                    .iter()
                                    .filter_map(|f| {
                                        self.string_interner.get(f.name).map(|s| s.to_string())
                                    })
                                    .collect();
                                field_names.sort();
                                field_names.iter().position(|n| *n == field_name)
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    };

                    if let Some(sorted_idx) = sorted_index {
                        // Anon storage is i64; coerce via the field's
                        // declared type when the symbol has one.
                        let field_type_id = self
                            .symbol_table
                            .get_symbol(*field)
                            .map(|s| s.type_id)
                            .unwrap_or(TypeId(u32::MAX));
                        // A Float occupies the slot by its BITS -- the read
                        // side decodes with the structure's own field type and
                        // bitcasts back -- so the value register is what says
                        // so. A structure literal's field symbol carries a type
                        // that converts to neither, and taking it rounds 9.25
                        // to the integer 9, which reads back as a denormal.
                        let value_ir_type = self.builder.get_register_type(value);
                        let val_i64 = match &value_ir_type {
                            Some(IrType::F64) => self
                                .builder
                                .build_bitcast(value, IrType::I64)
                                .unwrap_or(value),
                            Some(IrType::F32) => {
                                let widened = self
                                    .builder
                                    .build_cast(value, IrType::F32, IrType::F64)
                                    .unwrap_or(value);
                                self.builder
                                    .build_bitcast(widened, IrType::I64)
                                    .unwrap_or(widened)
                            }
                            _ => self.coerce_to_i64(value, field_type_id).unwrap_or(value),
                        };

                        self.structural_field_set(
                            obj_reg,
                            resolved_obj_ty,
                            sorted_idx,
                            &field_name,
                            val_i64,
                        );
                        return Some(value);
                    }
                }
            }
        }

        // A Dynamic receiver has no static layout: a slot found by NAME on
        // some other class wrote through an anonymous object's bounds. It
        // takes the reflective write below, which the value's tag drives. A
        // register with a class hint is a raw instance of a known class (a
        // derived clone, a wrapper's return) and keeps its slot.
        let receiver_is_dynamic = matches!(
            self.type_table.get(object.ty).map(|t| &t.kind),
            Some(TypeKind::Dynamic)
        ) && self.class_hint(obj_reg).is_none()
            && !matches!(&object.kind, HirExprKind::Variable { symbol, .. }
                if self.monomorphized_var_types.contains_key(symbol));

        // Look up the field index (with fallback to name lookup)
        let field_index_opt = if receiver_is_dynamic {
            None
        } else {
            self.field_index_map
                .get(field)
                .map(|&(_, idx)| idx)
                .or_else(|| {
                    // Fallback: disambiguate by receiver type when multiple classes
                    // have the same field name (e.g., StringBuf.length vs List.length)
                    let field_name = self.symbol_table.get_symbol(*field).map(|s| s.name)?;
                    let receiver_ty = object.ty;
                    self.resolve_field_index_by_name(field_name, receiver_ty)
                        .map(|(_, idx)| idx)
                })
        };

        if let Some(field_index) = field_index_opt {
            // @:cstruct: use byte-offset PtrAdd instead of GEP
            let obj_type_id = object.ty;
            if self.is_cstruct_class(obj_type_id) {
                if let Some(layout) = self.get_or_compute_cstruct_layout(obj_type_id) {
                    let field_layout = layout
                        .fields
                        .iter()
                        .find(|f| f.symbol_id == *field)
                        .or_else(|| {
                            let fname = self
                                .symbol_table
                                .get_symbol(*field)
                                .and_then(|s| self.string_interner.get(s.name));
                            fname.and_then(|n| layout.fields.iter().find(|f| f.name == n))
                        });
                    if let Some(fl) = field_layout {
                        let offset_const = self
                            .builder
                            .build_const(IrValue::I64(fl.byte_offset as i64));
                        if let Some(offset_const) = offset_const {
                            let field_ptr = self.builder.build_ptr_add(
                                obj_reg,
                                offset_const,
                                IrType::Ptr(Box::new(IrType::U8)),
                            );
                            if let Some(field_ptr) = field_ptr {
                                self.builder.build_store(field_ptr, value);
                            }
                        }
                        return Some(value);
                    }
                }
            }

            // @:gpuStruct: byte-offset PtrAdd with f64→f32 truncation on write
            if self.is_gpu_struct_class(obj_type_id) {
                if let Some(layout) = self.get_or_compute_gpu_struct_layout(obj_type_id) {
                    let field_layout = layout
                        .fields
                        .iter()
                        .find(|f| f.symbol_id == *field)
                        .or_else(|| {
                            let fname = self
                                .symbol_table
                                .get_symbol(*field)
                                .and_then(|s| self.string_interner.get(s.name));
                            fname.and_then(|n| layout.fields.iter().find(|f| f.name == n))
                        })
                        .cloned();
                    if let Some(fl) = field_layout {
                        let offset_const = self
                            .builder
                            .build_const(IrValue::I64(fl.byte_offset as i64));
                        if let Some(offset_const) = offset_const {
                            let field_ptr = self.builder.build_ptr_add(
                                obj_reg,
                                offset_const,
                                IrType::Ptr(Box::new(IrType::U8)),
                            );
                            if let Some(field_ptr) = field_ptr {
                                // GPU structs use f32 for Float — truncate f64→f32 on write
                                let store_val = if fl.ir_type == IrType::F32 {
                                    self.builder
                                        .build_cast(value, IrType::F64, IrType::F32)
                                        .unwrap_or(value)
                                } else if fl.ir_type == IrType::I32 {
                                    self.builder
                                        .build_cast(value, IrType::I64, IrType::I32)
                                        .unwrap_or(value)
                                } else {
                                    value
                                };
                                self.builder.build_store(field_ptr, store_val);
                            }
                        }
                        return Some(value);
                    }
                }
            }

            if let Some(index_const) = self.builder.build_const(IrValue::I32(field_index as i32)) {
                // The field's declared type in the symbol table wins; the
                // name scan below only runs when it converts to void*.
                let field_ty = self.symbol_table.get_symbol(*field)
                    .and_then(|s| {
                        let converted = self.convert_type(s.type_id);
                        let dynamic_storage = matches!(
                            self.type_table.get(self.resolve_storage_type(s.type_id)).map(|ty| &ty.kind),
                            Some(TypeKind::Dynamic)
                        );
                        if !dynamic_storage && matches!(&converted, IrType::Ptr(inner) if matches!(**inner, IrType::Void)) {
                            None
                        } else {
                            Some(converted)
                        }
                    })
                    .unwrap_or_else(|| {
                        let field_name = self.symbol_table.get_symbol(*field).map(|s| s.name);
                        for (sym, _) in &self.field_index_map {
                            if let Some(sym_info) = self.symbol_table.get_symbol(*sym) {
                                if field_name == Some(sym_info.name) {
                                    return self.convert_type(sym_info.type_id);
                                }
                            }
                        }
                        IrType::I32
                    });

                // Build struct context for typed field access
                let store_struct_ctx = self.field_class_names.get(field).map(|cn| {
                    crate::ir::instructions::StructFieldRef {
                        struct_name: cn.clone(),
                        field_name: self
                            .symbol_table
                            .get_symbol(*field)
                            .and_then(|s| self.string_interner.get(s.name))
                            .unwrap_or("<unknown>")
                            .to_string(),
                        field_index: field_index as u32,
                    }
                });
                if let Some(field_ptr) = self.builder.build_gep_with_context(
                    obj_reg,
                    vec![index_const],
                    field_ty.clone(),
                    store_struct_ctx,
                ) {
                    // Type erasure coercion: if field is I64 (erased type param)
                    // but value is a concrete type, coerce before storing
                    let words = crate::debug_flags::erased_words() && self.field_is_erased(*field);
                    let store_value = if field_ty == IrType::I64 {
                        if let Some(val_ty) = self.builder.get_register_type(value) {
                            if words && crate::ir::erased_word::is_word_scalar(&val_ty) {
                                self.into_word(value).unwrap_or(value)
                            } else if val_ty != IrType::I64 {
                                match val_ty {
                                    IrType::F64 | IrType::F32 => self
                                        .builder
                                        .build_bitcast(value, IrType::I64)
                                        .unwrap_or(value),
                                    // A `*void` source is either a boxed scalar
                                    // or a reference: the same lowered store
                                    // serves every instantiation of an erased
                                    // type parameter. Unwrap only a real scalar
                                    // box and let a reference keep its bits;
                                    // casting the pointer would store the box
                                    // address as the value.
                                    IrType::Ptr(ref inner) if matches!(**inner, IrType::Void) => {
                                        let coerce = self.get_or_register_extern_function(
                                            "haxe_unbox_scalar_or_addr",
                                            vec![IrType::Ptr(Box::new(IrType::Void))],
                                            IrType::I64,
                                        );
                                        self.builder
                                            .build_call_direct(coerce, vec![value], IrType::I64)
                                            .unwrap_or(value)
                                    }
                                    _ => self
                                        .builder
                                        .build_cast(value, val_ty, IrType::I64)
                                        .unwrap_or(value),
                                }
                            } else {
                                value
                            }
                        } else {
                            value
                        }
                    } else {
                        value
                    };
                    self.builder.build_store(field_ptr, store_value);
                }
            }
        } else {
            // Dynamic field WRITE fallback via Reflect API.
            // If the object is Dynamic (anonymous object boxed as Dynamic),
            // unbox and use haxe_reflect_set_field.
            let is_dynamic = {
                let type_table = self.type_table;
                type_table
                    .get(object.ty)
                    .map(|t| matches!(t.kind, TypeKind::Dynamic))
                    .unwrap_or(false)
            };
            if is_dynamic {
                let field_name_str = self
                    .symbol_table
                    .get_symbol(*field)
                    .and_then(|s| self.string_interner.get(s.name))
                    .map(|s| s.to_string());
                if let Some(fname) = field_name_str {
                    let ptr_u8 = IrType::Ptr(Box::new(IrType::U8));
                    // Unbox Dynamic to get the anonymous object handle.
                    let unbox_ref_id = self.get_or_register_extern_function(
                        "haxe_unbox_reference_ptr",
                        vec![ptr_u8.clone()],
                        ptr_u8.clone(),
                    );
                    if let Some(handle) =
                        self.builder
                            .build_call_direct(unbox_ref_id, vec![obj_reg], ptr_u8.clone())
                    {
                        // Box the value by its HIR type where the assignment
                        // recorded one -- a handle and a box share a register
                        // type -- else by the register type.
                        let value_ir_type = self.builder.get_register_type(value);
                        let typed_box = self.pending_store_value_ty.and_then(|ty| {
                            let dynamic_ty = self.type_table.dynamic_type();
                            self.maybe_box_value(value, ty, dynamic_ty)
                                .filter(|b| *b != value)
                        });
                        let boxed_value = match (&typed_box, &value_ir_type) {
                            (Some(b), _) => Some(*b),
                            (None, Some(IrType::F64)) | (None, Some(IrType::F32)) => {
                                let box_id = self.get_or_register_extern_function(
                                    "haxe_box_float_ptr",
                                    vec![IrType::F64],
                                    ptr_u8.clone(),
                                );
                                self.builder
                                    .build_call_direct(box_id, vec![value], ptr_u8.clone())
                            }
                            (None, Some(IrType::Bool)) => {
                                let box_id = self.get_or_register_extern_function(
                                    "haxe_box_bool_ptr",
                                    vec![IrType::Bool],
                                    ptr_u8.clone(),
                                );
                                self.builder
                                    .build_call_direct(box_id, vec![value], ptr_u8.clone())
                            }
                            (None, Some(IrType::String)) => {
                                let string_ty = self.type_table.string_type();
                                self.box_value_for_dynamic(value, string_ty)
                            }
                            (None, Some(IrType::Ptr(_))) => {
                                // Already a pointer — pass through as-is
                                Some(value)
                            }
                            _ => {
                                // Int or other integer types
                                let box_id = self.get_or_register_extern_function(
                                    "haxe_box_int_ptr",
                                    vec![IrType::I64],
                                    ptr_u8.clone(),
                                );
                                self.builder
                                    .build_call_direct(box_id, vec![value], ptr_u8.clone())
                            }
                        };
                        if let Some(boxed) = boxed_value {
                            let field_name_reg = self.builder.build_const(IrValue::String(fname));
                            if let Some(field_name_reg) = field_name_reg {
                                let set_field_id = self.get_or_register_extern_function(
                                    "haxe_reflect_set_field",
                                    vec![ptr_u8.clone(), ptr_u8.clone(), ptr_u8],
                                    IrType::Void,
                                );
                                self.builder.build_call_direct(
                                    set_field_id,
                                    vec![handle, field_name_reg, boxed],
                                    IrType::Void,
                                );
                            }
                        }
                    }
                    return Some(value);
                }
            }
            // Check if this is a static field that should be written as a global
            let field_name_str = self
                .symbol_table
                .get_symbol(*field)
                .and_then(|s| self.string_interner.get(s.name))
                .unwrap_or("<unknown>");
            let global_lookup = self.global_symbol_map.get(field).copied().or_else(|| {
                self.builder
                    .module
                    .globals
                    .values()
                    .find(|g| g.name.ends_with(&format!(".{}", field_name_str)))
                    .map(|g| g.id)
            });
            let global_lookup = global_lookup.or_else(|| self.forward_static_global(*field));
            if let Some(global_id) = global_lookup {
                self.builder.build_store_global(global_id, value);
                return Some(value);
            }
            let field_name = self
                .symbol_table
                .get_symbol(*field)
                .map(|s| self.interned_str(s.name).to_string())
                .unwrap_or_else(|| format!("{:?}", field));
            self.add_error(
                &format!(
                    "Field '{}' ({:?}) index not found for write - class may not be registered",
                    field_name, field
                ),
                SourceLocation::unknown(),
            );
        }
        Some(value)
    }

    /// Read `obj_reg[idx_reg]`, given the receiver and index ALREADY lowered.
    /// The read counterpart of `store_index_with_regs`, so a read-modify-write
    /// target — `a[i]++`, `m[k]++` — uses one pair of registers for both halves.
    ///
    /// A Map reads through its get, which takes the key by value; every other
    /// receiver is array-style storage, read by indexing its data pointer.
    pub(crate) fn load_index_with_regs(
        &mut self,
        obj_reg: IrId,
        idx_reg: IrId,
        object_ty: TypeId,
        element_ty: Option<TypeId>,
    ) -> Option<IrId> {
        if matches!(
            self.type_table
                .get(self.resolve_storage_type(object_ty))
                .map(|t| &t.kind),
            Some(TypeKind::Dynamic)
        ) {
            return self.load_erased_array_index(obj_reg, idx_reg, self.type_table.dynamic_type());
        }
        if self.map_index_info(object_ty).is_some() {
            let raw = self.load_map_index_with_regs(obj_reg, idx_reg, object_ty)?;
            return self.narrow_map_slot(raw, object_ty);
        }
        if let Some(class) = self.vec_index_class(object_ty) {
            let elem = element_ty
                .or_else(|| {
                    self.type_table
                        .get(self.resolve_through_aliases(object_ty))
                        .and_then(|ty| match &ty.kind {
                            TypeKind::Class { type_args, .. }
                            | TypeKind::Abstract { type_args, .. }
                            | TypeKind::GenericInstance { type_args, .. } => {
                                type_args.first().copied()
                            }
                            _ => None,
                        })
                })
                .unwrap_or_else(|| self.type_table.dynamic_type());
            return self.load_vec_index_with_regs(&class, obj_reg, idx_reg, elem);
        }
        let element = element_ty
            .or_else(|| self.get_array_element_type(self.resolve_storage_type(object_ty)))
            .unwrap_or(object_ty);
        self.lower_index_access(obj_reg, idx_reg, element)
    }

    /// Store `value` into `obj_reg[idx_reg]`, given the receiver and index
    /// ALREADY lowered. Read-modify-write targets — `a[i]++` — must evaluate the
    /// receiver and the index once, so they cannot go through the `HirLValue`
    /// entry point, which lowers both itself.
    pub(crate) fn store_index_with_regs(
        &mut self,
        obj_reg: IrId,
        idx_reg: IrId,
        object_ty: TypeId,
        value: IrId,
    ) {
        // `m[k] = v` on a Map is Map.set, not an array store --
        // the mirror of the get path in field/access.rs. Falling
        // through to the array setter passed the KEY as an INDEX,
        // and a string or enum key is a pointer: the array grew to
        // cover it and zero-filled, which is gigabytes for one
        // insert. With a real Map behind it the write simply went
        // nowhere and the value was silently lost.
        if let Some(class) = self.vec_index_class(object_ty) {
            self.store_vec_index_with_regs(&class, obj_reg, idx_reg, value);
            return;
        }
        if let Some((set_fn_name, key_ir_type)) = self.map_index_set_info(object_ty) {
            let ptr_void = IrType::Ptr(Box::new(IrType::Void));
            let key_reg = self.coerce_map_key(idx_reg, &key_ir_type);
            // `m[k] = v` into a Dynamic value slot boxes `v` by its own type.
            let value = match (
                self.pending_store_value_ty,
                self.map_index_info(self.resolve_storage_type(object_ty)),
            ) {
                (Some(ty), Some((_, _, element))) if !self.boxed_value_regs.contains(&value) => {
                    self.maybe_box_value(value, ty, element).unwrap_or(value)
                }
                _ => value,
            };
            // The setter takes the value as a 64-bit slot, so a
            // float or pointer is reinterpreted rather than
            // converted -- the get side bitcasts it back.
            let value_i64 = match self.builder.get_register_type(value) {
                Some(IrType::I64) => value,
                Some(IrType::F64)
                | Some(IrType::F32)
                | Some(IrType::Ptr(_))
                | Some(IrType::TypeVar(_)) => self
                    .builder
                    .build_bitcast(value, IrType::I64)
                    .unwrap_or(value),
                Some(other) => self
                    .builder
                    .build_cast(value, other, IrType::I64)
                    .unwrap_or(value),
                None => value,
            };
            let mut values = vec![obj_reg, key_reg, value_i64];
            let mut types = vec![ptr_void, key_ir_type, IrType::I64];
            let typed_runtime =
                self.append_native_map_layout(set_fn_name, object_ty, &mut values, &mut types);
            let set_fn = self.get_or_register_extern_function(
                typed_runtime.as_deref().unwrap_or(set_fn_name),
                types,
                IrType::Void,
            );
            self.builder.build_call_direct(set_fn, values, IrType::Void);
            return;
        }
        let idx_i64 = {
            let idx_ty = self.builder.get_register_type(idx_reg);
            match idx_ty {
                Some(IrType::I64) => idx_reg,
                // A `Null<Int>` index is its Int: null reads as 0.
                Some(IrType::NullInt) => self
                    .null_int_to_ir(idx_reg, &IrType::I64)
                    .unwrap_or(idx_reg),
                Some(IrType::I32) => self
                    .builder
                    .build_cast(idx_reg, IrType::I32, IrType::I64)
                    .unwrap_or(idx_reg),
                Some(IrType::Bool) => self
                    .builder
                    .build_cast(idx_reg, IrType::Bool, IrType::I64)
                    .unwrap_or(idx_reg),
                Some(IrType::Ptr(_)) => self
                    .builder
                    .build_bitcast(idx_reg, IrType::I64)
                    .unwrap_or(idx_reg),
                Some(other) => self
                    .builder
                    .build_cast(idx_reg, other, IrType::I64)
                    .unwrap_or(idx_reg),
                None => idx_reg,
            }
        };

        let element_ty = self
            .type_table
            .get(self.resolve_storage_type(object_ty))
            .and_then(|ty| match &ty.kind {
                TypeKind::Array { element_type } => Some(*element_type),
                _ => None,
            });
        let dynamic_elements = element_ty.is_some_and(|element| {
            matches!(
                self.type_table.get(element).map(|ty| &ty.kind),
                Some(TypeKind::Dynamic)
            )
        });
        if matches!(
            self.type_table
                .get(self.resolve_storage_type(object_ty))
                .map(|t| &t.kind),
            Some(TypeKind::Dynamic)
        ) || dynamic_elements
        {
            let ptr = IrType::Ptr(Box::new(IrType::U8));
            let typed = self
                .pending_store_value_ty
                .filter(|_| !self.boxed_value_regs.contains(&value))
                .and_then(|ty| self.maybe_box_value(value, ty, self.type_table.dynamic_type()))
                .filter(|boxed| *boxed != value);
            let boxed = typed
                .or_else(|| {
                    let ty = self.builder.get_register_type(value)?;
                    if matches!(&ty, IrType::String)
                        || matches!(&ty, IrType::Ptr(inner) if **inner == IrType::String)
                    {
                        let func = self.get_or_register_extern_function(
                            "haxe_box_haxestring_ptr",
                            vec![ptr.clone()],
                            ptr.clone(),
                        );
                        self.builder
                            .build_call_direct(func, vec![value], ptr.clone())
                    } else {
                        self.box_primitive_to_dynamic(value, ty)
                    }
                })
                .unwrap_or(value);
            let setter = self.get_or_register_extern_function(
                "haxe_array_set_erased",
                vec![ptr.clone(), IrType::I64, ptr],
                IrType::Bool,
            );
            self.builder
                .build_call_direct(setter, vec![obj_reg, idx_i64, boxed], IrType::Bool);
            return;
        }

        // An `Array<Null<Int>>` slot holds the `NullInt`; a store past the end
        // opens slots that read as null.
        if self.array_of_null_int(object_ty) {
            let value = match self.pending_store_value_ty {
                Some(ty) => self.to_null_int_typed(value, ty),
                None => self.to_null_int(value),
            }
            .unwrap_or(value);
            let setter = self.get_or_register_extern_function(
                "haxe_array_set_null_int",
                vec![
                    IrType::Ptr(Box::new(IrType::Void)),
                    IrType::I64,
                    IrType::NullInt,
                ],
                IrType::Bool,
            );
            self.build_array_store(obj_reg, idx_i64, value, IrType::NullInt, setter, element_ty);
            return;
        }
        let value_ir_type = self.builder.get_register_type(value);
        match &value_ir_type {
            Some(IrType::F32) | Some(IrType::F64) => {
                let func_id = self.get_or_register_extern_function(
                    "haxe_array_set_f64",
                    vec![
                        IrType::Ptr(Box::new(IrType::Void)),
                        IrType::I64,
                        IrType::F64,
                    ],
                    IrType::Bool,
                );
                let value_f64 = match value_ir_type.clone() {
                    Some(IrType::F64) => value,
                    Some(IrType::F32) => self
                        .builder
                        .build_cast(value, IrType::F32, IrType::F64)
                        .unwrap_or(value),
                    Some(other) => self
                        .builder
                        .build_cast(value, other, IrType::F64)
                        .unwrap_or(value),
                    None => value,
                };
                self.build_array_store(
                    obj_reg,
                    idx_i64,
                    value_f64,
                    IrType::F64,
                    func_id,
                    element_ty,
                );
            }
            _ => {
                // For Int, Bool, null, pointers: use haxe_array_set_i64
                // null=0, bool=0/1, pointers=address - all fit in i64
                let func_id = self.get_or_register_extern_function(
                    "haxe_array_set_i64",
                    vec![
                        IrType::Ptr(Box::new(IrType::Void)),
                        IrType::I64,
                        IrType::I64,
                    ],
                    IrType::Bool,
                );
                let value_i64 = match value_ir_type.clone() {
                    Some(IrType::I64) => value,
                    // Any other array holds a `Null<Int>` as its Int.
                    Some(IrType::NullInt) => {
                        self.null_int_to_ir(value, &IrType::I64).unwrap_or(value)
                    }
                    Some(IrType::I32) => self
                        .builder
                        .build_cast(value, IrType::I32, IrType::I64)
                        .unwrap_or(value),
                    Some(IrType::Bool) => self
                        .builder
                        .build_cast(value, IrType::Bool, IrType::I64)
                        .unwrap_or(value),
                    Some(IrType::Ptr(_)) => self
                        .builder
                        .build_bitcast(value, IrType::I64)
                        .unwrap_or(value),
                    Some(IrType::F64) => self
                        .builder
                        .build_bitcast(value, IrType::I64)
                        .unwrap_or(value),
                    Some(IrType::F32) => {
                        let as_i32 = self
                            .builder
                            .build_bitcast(value, IrType::I32)
                            .unwrap_or(value);
                        self.builder
                            .build_cast(as_i32, IrType::I32, IrType::I64)
                            .unwrap_or(as_i32)
                    }
                    Some(other) => self
                        .builder
                        .build_cast(value, other, IrType::I64)
                        .unwrap_or(value),
                    None => value,
                };
                self.build_array_store(
                    obj_reg,
                    idx_i64,
                    value_i64,
                    IrType::I64,
                    func_id,
                    element_ty,
                );
            }
        }
    }

    /// `arr[idx] = value` for a HaxeArray: an index inside `len` stores into
    /// its 8-byte slot inline, as `lower_index_access` reads it. Growth and
    /// arrays with header flags (a `Bytes.getData()` view, whose writes must
    /// reach the byte buffer) go through the runtime setter `set_fn`.
    fn build_array_store(
        &mut self,
        obj: IrId,
        idx64: IrId,
        value: IrId,
        slot_type: IrType,
        set_fn: IrFunctionId,
        element_ty: Option<TypeId>,
    ) {
        // Header reads never fault; a null array is reported on the slow path.
        let in_bounds = (|| {
            let len = self.builder.build_array_header(obj, ArrayField::Len)?;
            let below_len = self.builder.build_cmp(CompareOp::ULt, idx64, len)?;
            let flags = self.builder.build_array_header(obj, ArrayField::Flags)?;
            let plain = self.array_is_plain(flags, element_ty)?;
            self.builder.build_binop(BinaryOp::And, below_len, plain)
        })();
        let (Some(in_bounds), Some(fast), Some(slow), Some(merge)) = (
            in_bounds,
            self.builder.create_block(),
            self.builder.create_block(),
            self.builder.create_block(),
        ) else {
            self.builder
                .build_call_direct(set_fn, vec![obj, idx64, value], IrType::Bool);
            return;
        };
        self.builder.build_cond_branch(in_bounds, fast, slow);

        self.builder.switch_to_block(fast);
        if let Some(data) = self.builder.build_array_header(obj, ArrayField::Data) {
            if let Some(slot) = self.builder.build_gep(data, vec![idx64], slot_type) {
                self.builder.build_store(slot, value);
            }
        }
        self.builder.build_branch(merge);

        self.builder.switch_to_block(slow);
        let _ = self.build_null_array_check(obj);
        let descriptor = element_ty.and_then(|ty| self.array_element_descriptor(ty));
        if let Some((tag, metadata)) = descriptor {
            let bits = self.coerce_reg_to(value, &IrType::I64).unwrap_or(value);
            let setter = self.get_or_register_extern_function(
                "haxe_array_set_typed",
                vec![
                    IrType::Ptr(Box::new(IrType::U8)),
                    IrType::I64,
                    IrType::I64,
                    IrType::I32,
                    IrType::U64,
                ],
                IrType::Bool,
            );
            self.builder.build_call_direct(
                setter,
                vec![obj, idx64, bits, tag, metadata],
                IrType::Bool,
            );
        } else {
            self.builder
                .build_call_direct(set_fn, vec![obj, idx64, value], IrType::Bool);
        }
        self.builder.build_branch(merge);

        self.builder.switch_to_block(merge);
    }
}
