//! Literals and aggregate construction — arrays, maps, objects, interpolation.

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
    pub(crate) fn lower_literal(&mut self, lit: &HirLiteral, type_id: TypeId) -> Option<IrId> {
        match lit {
            HirLiteral::Int(i) => {
                // Use the actual type from type checking instead of always using I64
                let mut ir_type = self.convert_type(type_id);
                // An Int literal typed `Null<Int>` is its `NullInt` value.
                if ir_type == IrType::NullInt {
                    let reg = self
                        .builder
                        .build_const(IrValue::I64(i64::from(*i as i32)))?;
                    self.builder.set_register_type(reg, IrType::NullInt);
                    return Some(reg);
                }
                // A literal too wide for the slot the typer picked is widened
                // rather than cut: `3000000000000` typed `Int` was emitted as
                // its low 32 bits and printed 2112827392, and
                // `9223372036854775807i64` printed -1.
                if i32::try_from(*i).is_err()
                    && matches!(ir_type, IrType::I8 | IrType::I16 | IrType::I32)
                {
                    ir_type = IrType::I64;
                }
                let result = self.builder.build_int(*i, ir_type);
                if result.is_none() {
                    // Fallback to I32 if the type is unrecognized (e.g., Ptr(Void) from inlined static fields)
                    let raw = self.builder.build_int(*i, IrType::I32)?;
                    // A constant of an abstract over `Null<Int>` is boxed like
                    // every other value of that type.
                    let storage = self.resolve_storage_type(type_id);
                    let null_int = match self.type_table.get(storage).map(|t| &t.kind) {
                        Some(TypeKind::Optional { inner_type }) => matches!(
                            self.type_table.get(*inner_type).map(|t| &t.kind),
                            Some(TypeKind::Int)
                        ),
                        _ => false,
                    };
                    if null_int {
                        return self.box_scalar_register(raw).or(Some(raw));
                    }
                    return Some(raw);
                }
                result
            }
            HirLiteral::Float(f) => {
                let ir_type = self.convert_type(type_id);
                match ir_type {
                    IrType::F32 => self.builder.build_const(IrValue::F32(*f as f32)),
                    IrType::F64 => self.builder.build_const(IrValue::F64(*f)),
                    _ => self.builder.build_const(IrValue::F64(*f)),
                }
            }
            HirLiteral::String(s) => {
                let string_content = self
                    .string_interner
                    .get(*s)
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| String::new());
                self.builder.build_string(string_content)
            }
            HirLiteral::Bool(b) => self.builder.build_bool(*b),
            HirLiteral::Regex { pattern, flags } => {
                // ~/pattern/flags => haxe_ereg_new("pattern", "flags")
                let pattern_str = self
                    .string_interner
                    .get(*pattern)
                    .map(|s| s.to_string())
                    .unwrap_or_default();
                let flags_str = self
                    .string_interner
                    .get(*flags)
                    .map(|s| s.to_string())
                    .unwrap_or_default();
                let pattern_val = self.builder.build_string(pattern_str)?;
                let flags_val = self.builder.build_string(flags_str)?;
                let ereg_new = self.get_or_register_extern_function(
                    "haxe_ereg_new",
                    vec![IrType::String, IrType::String],
                    IrType::Ptr(Box::new(IrType::U8)),
                );
                self.builder.build_call_direct(
                    ereg_new,
                    vec![pattern_val, flags_val],
                    IrType::Ptr(Box::new(IrType::U8)),
                )
            }
        }
    }

    pub(crate) fn lower_array_literal(
        &mut self,
        elements: &[HirExpr],
        array_type: TypeId,
    ) -> Option<IrId> {
        self.lower_array_literal_with_context(elements, array_type, false)
    }

    pub(crate) fn lower_contextual_array_literal(
        &mut self,
        elements: &[HirExpr],
        array_type: TypeId,
    ) -> Option<IrId> {
        self.lower_array_literal_with_context(elements, array_type, true)
    }

    fn lower_array_literal_with_context(
        &mut self,
        elements: &[HirExpr],
        array_type: TypeId,
        contextual: bool,
    ) -> Option<IrId> {
        // Elements of an interface-typed array must be stored as fat pointers,
        // so resolve the element type's interface symbol once up front.
        //
        // Limitation: if the target `Array<Interface>` type doesn't propagate
        // into the literal's own `expr.ty`, this yields None and elements are
        // stored as raw class pointers. Fixing it needs typechecker-side
        // Class→Interface coercion, or the target type plumbed down here.
        let element_type_id = {
            let type_table = self.type_table;
            type_table.get(array_type).and_then(|t| match &t.kind {
                TypeKind::Array { element_type } => Some(*element_type),
                _ => None,
            })
        };
        let elem_iface_sym = element_type_id.and_then(|et| self.get_interface_symbol(et));
        let structure_elements = element_type_id.is_some_and(|et| {
            matches!(
                self.type_table
                    .get(self.resolve_through_aliases(et))
                    .map(|t| &t.kind),
                Some(TypeKind::Anonymous { .. })
            )
        });
        // An `Array<Null<Int>>` slot holds the `NullInt` itself. Int elements
        // beside a null or a `Null<Int>` take that layout too: `[1, null]` is
        // an `Array<Null<Int>>` even where it was typed `Array<Int>`, and an
        // `Array<Int>` reads a non-null slot the same way.
        let null_int_elements = element_type_id.is_some_and(|et| {
            self.is_null_int_type(et)
                || (self.optional_inner_is_null_int(et)
                    && elements.iter().any(|e| {
                        matches!(e.kind, HirExprKind::Null) || self.is_null_int_type(e.ty)
                    }))
        });
        // Every Dynamic slot holds a box, including homogeneous scalar literals.
        let dynamic_elements = matches!(
            self.type_table.get(array_type).map(|ty| &ty.kind),
            Some(TypeKind::Dynamic)
        ) || element_type_id
            .is_some_and(|et| self.array_element_is_boxed(et));
        // A literal whose elements all carry one concrete Haxe type is
        // homogeneous whatever registers they arrive in (a String literal
        // and `String.fromCharCode(..)` differ as registers, not as values).
        // The literal's own type is only its first element's, so every
        // element is read.
        let typed_homogeneous = {
            let kind_tag = |ty: TypeId| -> Option<(u8, Option<SymbolId>)> {
                match self.type_table.get(ty).map(|t| &t.kind) {
                    Some(TypeKind::Int) => Some((1, None)),
                    Some(TypeKind::Float) => Some((2, None)),
                    Some(TypeKind::Bool) => Some((3, None)),
                    Some(TypeKind::String) => Some((4, None)),
                    Some(TypeKind::Class { symbol_id, .. }) => Some((5, Some(*symbol_id))),
                    _ => None,
                }
            };
            let first = elements.first().and_then(|e| kind_tag(e.ty));
            // Function values arrive as closure records or bare function
            // references; both are one pointer slot.
            let all_functions = !elements.is_empty()
                && elements.iter().all(|e| {
                    matches!(
                        self.type_table.get(e.ty).map(|t| &t.kind),
                        Some(TypeKind::Function { .. })
                    )
                });
            all_functions || (first.is_some() && elements.iter().all(|e| kind_tag(e.ty) == first))
        };
        // The HaxeArray struct must live on the heap: a stack allocation is a
        // use-after-free once the array is stored in a global and read back
        // after the function returns.

        let element_count = elements.len();

        // HaxeArray is 5 x i64 = 40 bytes: { ptr, len, cap, elem_size, flags }
        let malloc_func_id = self.get_or_register_extern_function(
            "malloc",
            vec![IrType::U64],
            IrType::Ptr(Box::new(IrType::U8)),
        );
        let header_size = self.builder.build_const(IrValue::U64(40))?;
        let array_ptr = self.builder.build_call_direct(
            malloc_func_id,
            vec![header_size],
            IrType::Ptr(Box::new(IrType::U8)),
        )?;

        // Zero-initialize the HaxeArray struct fields
        if let Some(zero_i64) = self.builder.build_const(IrValue::I64(0)) {
            // Zero out ptr field (offset 0)
            if let Some(index_0) = self.builder.build_const(IrValue::I32(0)) {
                if let Some(ptr_field) =
                    self.builder
                        .build_gep(array_ptr, vec![index_0], IrType::I64)
                {
                    self.builder.build_store(ptr_field, zero_i64);
                }
            }
            // Zero out len field (offset 8)
            if let Some(index_1) = self.builder.build_const(IrValue::I32(1)) {
                if let Some(len_field) =
                    self.builder
                        .build_gep(array_ptr, vec![index_1], IrType::I64)
                {
                    self.builder.build_store(len_field, zero_i64);
                }
            }
            // Zero out cap field (offset 16)
            if let Some(index_2) = self.builder.build_const(IrValue::I32(2)) {
                if let Some(cap_field) =
                    self.builder
                        .build_gep(array_ptr, vec![index_2], IrType::I64)
                {
                    self.builder.build_store(cap_field, zero_i64);
                }
            }
            // Set elem_size field to 8 bytes (offset 24) - assume pointer size
            if let Some(elem_size_val) = self.builder.build_const(IrValue::I64(8)) {
                if let Some(index_3) = self.builder.build_const(IrValue::I32(3)) {
                    if let Some(elem_size_field) =
                        self.builder
                            .build_gep(array_ptr, vec![index_3], IrType::I64)
                    {
                        self.builder.build_store(elem_size_field, elem_size_val);
                    }
                }
            }
            // Zero out flags field (offset 32)
            if let Some(index_4) = self.builder.build_const(IrValue::I32(4)) {
                if let Some(flags_field) =
                    self.builder
                        .build_gep(array_ptr, vec![index_4], IrType::I64)
                {
                    self.builder.build_store(flags_field, zero_i64);
                }
            }
        }

        if !elements.is_empty() {
            self.init_array_element_layout(array_ptr, array_type)?;
        }
        // Erased code reads a concrete array's elements as words, which needs
        // their native kind.
        if crate::debug_flags::erased_words()
            && let Some(element) = element_type_id
            && !self.array_element_is_word(element)
        {
            let kind = self.erased_array_slot_layout(element, 0);
            if matches!(kind, 2 | 3 | 4 | 8) {
                let ptr = IrType::Ptr(Box::new(IrType::U8));
                let mark = self.get_or_register_extern_function(
                    "haxe_array_mark_elem_kind",
                    vec![ptr.clone(), IrType::U64],
                    IrType::Void,
                );
                let array = self.coerce_reg_to(array_ptr, &ptr)?;
                let kind = self.builder.build_const(IrValue::U64(kind))?;
                self.builder
                    .build_call_direct(mark, vec![array, kind], IrType::Void);
            }
        }

        // Word elements are pushed as words, which the runtime stores in
        // their native form.
        if element_count > 0 && element_type_id.is_some_and(|ty| self.array_element_is_word(ty)) {
            let ptr = IrType::Ptr(Box::new(IrType::U8));
            let push = self.get_or_register_extern_function(
                "haxe_array_push_typed",
                vec![ptr.clone(), IrType::I64, IrType::I32, IrType::U64],
                IrType::I32,
            );
            let array = self.coerce_reg_to(array_ptr, &ptr)?;
            for elem in elements {
                let value = self.lower_expression(elem)?;
                let word = self.into_word(value)?;
                let word = self.coerce_reg_to(word, &IrType::I64)?;
                let (tag, metadata) = self.array_element_descriptor(element_type_id?)?;
                self.builder
                    .build_call_direct(push, vec![array, word, tag, metadata], IrType::I32);
            }
            return Some(array_ptr);
        }

        // For non-empty arrays, push each element using the appropriate
        // typed runtime function. This avoids cross-type bitcasts that lose
        // precision on WASM32 (where IrType::I64 lowers to WASM i32).
        if element_count > 0 {
            // Register haxe_array_push_i64: fn(arr: *HaxeArray, val: i64) -> void
            let push_i64_func_id = self.get_or_register_extern_function(
                "haxe_array_push_i64",
                vec![
                    IrType::Ptr(Box::new(IrType::I64)), // arr pointer
                    IrType::I64,                        // value (i64 for pointer-sized values)
                ],
                IrType::Void,
            );
            // Register haxe_array_push_f64: fn(arr: *HaxeArray, val: f64) -> void
            let push_f64_func_id = self.get_or_register_extern_function(
                "haxe_array_push_f64",
                vec![IrType::Ptr(Box::new(IrType::I64)), IrType::F64],
                IrType::Void,
            );

            // Pre-pass to learn each element's MIR type. Elements with mixed
            // register types must each be boxed as a `DynamicValue*`, otherwise
            // different-typed bytes share one `i64` slot and read back as
            // nonsense; homogeneous arrays stay on the fast path. The HIR
            // `TypeKind` is kept so boxing can pick the right `haxe_box_*`.
            let lowered: Vec<Option<(IrId, Option<IrType>, Option<crate::tast::TypeKind>)>> =
                elements
                    .iter()
                    .map(|elem| {
                        // A nested literal is only ever read dynamically from
                        // here, so its own elements are boxes too.
                        let (v, storage_ty) = match &elem.kind {
                            HirExprKind::Array { elements: inner } if dynamic_elements => {
                                (self.lower_array_literal(inner, array_type)?, array_type)
                            }
                            // A structure literal takes the element's declared
                            // layout, as a `let` of that type would.
                            HirExprKind::ObjectLiteral { .. } if structure_elements => {
                                let prev = self
                                    .object_literal_target_ty
                                    .replace(element_type_id.expect("structure element type"));
                                let v = self.lower_expression(elem);
                                self.object_literal_target_ty = prev;
                                (v?, elem.ty)
                            }
                            _ => (self.lower_expression(elem)?, elem.ty),
                        };
                        // An element escapes into the array: the local no longer owns it.
                        if let HirExprKind::Variable { symbol, .. } = &elem.kind {
                            self.owned_heap_values.remove(symbol);
                        }
                        let v = if let Some(iface_sym) = elem_iface_sym {
                            let class_sym = self.get_class_symbol(elem.ty);
                            if let Some(class_sym) = class_sym {
                                // Not gated on `interface_vtables.contains_key`:
                                // wrap_in_interface_fat_ptr builds the
                                // (class, iface) vtable lazily when it wasn't
                                // built eagerly.
                                if let Some(wrapped) =
                                    self.wrap_in_interface_fat_ptr(v, class_sym, iface_sym)
                                {
                                    self.interface_wrapped_args.insert(wrapped);
                                    wrapped
                                } else {
                                    v
                                }
                            } else {
                                v
                            }
                        } else {
                            v
                        };
                        let class_token_id = if dynamic_elements
                            && matches!(
                                self.type_table.get(elem.ty).map(|t| &t.kind),
                                Some(TypeKind::TypeAlias { .. }) | None
                            ) {
                            match &elem.kind {
                                HirExprKind::Variable { symbol, .. }
                                    if self.symbol_table.get_symbol(*symbol).is_some_and(|s| {
                                        s.kind == crate::tast::symbols::SymbolKind::Class
                                    }) =>
                                {
                                    self.deterministic_class_type_id(*symbol)
                                }
                                _ => None,
                            }
                        } else {
                            None
                        };
                        let v = if let Some(type_id) = class_token_id {
                            let ptr_u8 = IrType::Ptr(Box::new(IrType::U8));
                            let value_ptr = self.builder.build_bitcast(v, ptr_u8.clone())?;
                            let type_id = self.builder.build_const(IrValue::U32(type_id))?;
                            let boxer = self.get_or_register_extern_function(
                                "haxe_box_reference_ptr",
                                vec![ptr_u8.clone(), IrType::U32],
                                ptr_u8.clone(),
                            );
                            self.builder.build_call_direct(
                                boxer,
                                vec![value_ptr, type_id],
                                ptr_u8,
                            )?
                        } else if dynamic_elements
                            && !matches!(
                                self.type_table.get(elem.ty).map(|t| &t.kind),
                                Some(TypeKind::Dynamic) | Some(TypeKind::Unknown) | None
                            )
                        {
                            let dynamic = self.type_table.dynamic_type();
                            self.maybe_box_value(v, storage_ty, dynamic)
                                .filter(|boxed| *boxed != v)
                                .or_else(|| self.box_scalar_register(v))
                                .unwrap_or(v)
                        } else {
                            v
                        };
                        // Concrete slots contain their payload, even when a literal's
                        // element expression arrives through Dynamic.
                        let v = if contextual
                            && !dynamic_elements
                            && !null_int_elements
                            && let Some(target) = element_type_id
                            && !matches!(
                                self.type_table.get(target).map(|ty| &ty.kind),
                                Some(TypeKind::TypeParameter { .. })
                            ) {
                            let v = self.maybe_box_value(v, storage_ty, target).unwrap_or(v);
                            let v = self.maybe_unbox_value(v, storage_ty, target).unwrap_or(v);
                            if matches!(
                                self.type_table
                                    .get(self.resolve_storage_type(target))
                                    .map(|ty| &ty.kind),
                                Some(TypeKind::Int | TypeKind::Float | TypeKind::Bool)
                            ) {
                                self.coerce_reg_to(v, &self.convert_type(target))?
                            } else {
                                v
                            }
                        } else {
                            v
                        };
                        let v = if null_int_elements {
                            self.null_int_slot_bits(v, elem.ty)?
                        } else {
                            v
                        };
                        // A number in a literal of Float (or Single) elements
                        // takes that width, so Int and Single beside Float do
                        // not make the literal a boxed one.
                        let float_slot = element_type_id
                            .map(|et| self.convert_type(et))
                            .filter(|t| matches!(t, IrType::F64 | IrType::F32));
                        let v = match (float_slot, self.builder.get_register_type(v)) {
                            (
                                Some(slot),
                                Some(IrType::I32 | IrType::I64 | IrType::F32 | IrType::F64),
                            ) if self.builder.get_register_type(v) != Some(slot.clone()) => {
                                self.coerce_reg_to(v, &slot)?
                            }
                            _ => v,
                        };
                        let t = self.builder.get_register_type(v);
                        let hir_kind = {
                            let type_table = self.type_table;
                            type_table.get(elem.ty).map(|tr| tr.kind.clone())
                        };
                        Some((v, t, hir_kind))
                    })
                    .collect();
            let heterogeneous = !typed_homogeneous && {
                let normalize = |t: &Option<IrType>| match t {
                    Some(IrType::I32) | Some(IrType::I64) => 1u8,
                    Some(IrType::F32) | Some(IrType::F64) => 2u8,
                    Some(IrType::Bool) => 3u8,
                    Some(IrType::Ptr(_)) | Some(IrType::String) => 4u8,
                    _ => 5u8,
                };
                let first = lowered
                    .iter()
                    .find_map(|p| p.as_ref())
                    .map(|(_, t, _)| normalize(t));
                first.map_or(false, |first_kind| {
                    lowered
                        .iter()
                        .filter_map(|p| p.as_ref())
                        .any(|(_, t, _)| normalize(t) != first_kind)
                })
            };

            if heterogeneous {
                let offset = self.builder.build_const(IrValue::I64(32))?;
                let ptr = self.builder.build_ptr_add(
                    array_ptr,
                    offset,
                    IrType::Ptr(Box::new(IrType::U8)),
                )?;
                let flag = self.builder.build_const(IrValue::I64(
                    rayzor_runtime::haxe_array::HAXE_ARRAY_BOXED_ELEMS as i64,
                ))?;
                self.builder.build_store(ptr, flag)?;
            }
            for entry in lowered {
                let (elem_val, elem_type, hir_kind) = match entry {
                    Some(triple) => triple,
                    None => continue,
                };
                // Heterogeneous-array path: box every primitive element so the
                // runtime walking the array sees a uniform sequence of
                // `DynamicValue*`s and can dispatch type-aware formatting.
                if heterogeneous {
                    let ptr_u8 = IrType::Ptr(Box::new(IrType::U8));
                    let boxed = match &elem_type {
                        Some(IrType::Bool) => {
                            let f = self.get_or_register_extern_function(
                                "haxe_box_bool_ptr",
                                vec![IrType::Bool],
                                ptr_u8.clone(),
                            );
                            self.builder
                                .build_call_direct(f, vec![elem_val], ptr_u8.clone())
                        }
                        Some(IrType::I32) => {
                            let ext =
                                self.builder
                                    .build_cast(elem_val, IrType::I32, IrType::I64)?;
                            let f = self.get_or_register_extern_function(
                                "haxe_box_int_ptr",
                                vec![IrType::I64],
                                ptr_u8.clone(),
                            );
                            self.builder.build_call_direct(f, vec![ext], ptr_u8.clone())
                        }
                        Some(IrType::I64) => {
                            let f = self.get_or_register_extern_function(
                                "haxe_box_int_ptr",
                                vec![IrType::I64],
                                ptr_u8.clone(),
                            );
                            self.builder
                                .build_call_direct(f, vec![elem_val], ptr_u8.clone())
                        }
                        Some(IrType::F32) => {
                            let promoted =
                                self.builder
                                    .build_cast(elem_val, IrType::F32, IrType::F64)?;
                            let f = self.get_or_register_extern_function(
                                "haxe_box_float_ptr",
                                vec![IrType::F64],
                                ptr_u8.clone(),
                            );
                            self.builder
                                .build_call_direct(f, vec![promoted], ptr_u8.clone())
                        }
                        Some(IrType::F64) => {
                            let f = self.get_or_register_extern_function(
                                "haxe_box_float_ptr",
                                vec![IrType::F64],
                                ptr_u8.clone(),
                            );
                            self.builder
                                .build_call_direct(f, vec![elem_val], ptr_u8.clone())
                        }
                        Some(IrType::String) => {
                            // `IrType::String` is a `HaxeString*`, not a generic
                            // `Ptr`; wrap it so readers see a `TYPE_STRING`
                            // DynamicValue header at offset 0.
                            let f = self.get_or_register_extern_function(
                                "haxe_box_haxestring_ptr",
                                vec![ptr_u8.clone()],
                                ptr_u8.clone(),
                            );
                            let cast = self
                                .builder
                                .build_bitcast(elem_val, ptr_u8.clone())
                                .unwrap_or(elem_val);
                            self.builder
                                .build_call_direct(f, vec![cast], ptr_u8.clone())
                        }
                        Some(IrType::Ptr(_)) => {
                            // `null`, class instances and pre-boxed
                            // `DynamicValue*`s carry the right shape
                            // already (or are null) — pass through.
                            Some(elem_val)
                        }
                        _ => Some(elem_val),
                    };
                    let push_val = boxed
                        .and_then(|b| self.builder.build_bitcast(b, IrType::I64))
                        .unwrap_or(elem_val);
                    self.builder.build_call_direct(
                        push_i64_func_id,
                        vec![array_ptr, push_val],
                        IrType::Void,
                    );
                    continue;
                }

                // For F64 elements, use the dedicated f64 push function to
                // preserve the full 64 bits on WASM32.
                if matches!(elem_type, Some(IrType::F64)) {
                    self.builder.build_call_direct(
                        push_f64_func_id,
                        vec![array_ptr, elem_val],
                        IrType::Void,
                    );
                    continue;
                }

                // Convert element to i64 to match haxe_array_push_i64's signature.
                let push_val = match &elem_type {
                    Some(IrType::Ptr(_)) => {
                        // Pointer → i64: bitcast (reinterpret pointer as integer)
                        self.builder
                            .build_bitcast(elem_val, IrType::I64)
                            .unwrap_or(elem_val)
                    }
                    Some(IrType::I32) => {
                        // I32 → I64: sign-extend (not bitcast)
                        self.builder
                            .build_cast(elem_val, IrType::I32, IrType::I64)
                            .unwrap_or(elem_val)
                    }
                    Some(IrType::F32) => {
                        // F32 → F64 → push_f64 (use the float path)
                        let as_f64 = self
                            .builder
                            .build_cast(elem_val, IrType::F32, IrType::F64)
                            .unwrap_or(elem_val);
                        self.builder.build_call_direct(
                            push_f64_func_id,
                            vec![array_ptr, as_f64],
                            IrType::Void,
                        );
                        continue;
                    }
                    _ => elem_val,
                };

                self.builder.build_call_direct(
                    push_i64_func_id,
                    vec![array_ptr, push_val],
                    IrType::Void,
                );
            }
        }

        if matches!(
            self.type_table.get(array_type).map(|ty| &ty.kind),
            Some(TypeKind::Dynamic)
        ) {
            let ptr = IrType::Ptr(Box::new(IrType::U8));
            let layout = self.builder.build_const(IrValue::U64(0))?;
            let boxer = self.get_or_register_extern_function(
                "haxe_box_array_ptr",
                vec![ptr.clone(), IrType::U64],
                ptr.clone(),
            );
            self.builder
                .build_call_direct(boxer, vec![array_ptr, layout], ptr)
        } else {
            Some(array_ptr)
        }
    }

    pub(crate) fn lower_map_literal(
        &mut self,
        entries: &[(HirExpr, HirExpr)],
        map_type: TypeId,
    ) -> Option<IrId> {
        // Map literal: [key1 => val1, key2 => val2, ...]
        //
        // Determine key type from first entry and use appropriate runtime:
        // - Int keys → IntMap (haxe_intmap_new/set)
        // - String keys → StringMap (haxe_stringmap_new/set)
        // - Object keys → ObjectMap (haxe_objectmap_new/set, pointer identity)

        if entries.is_empty() {
            let constructor = match self.map_index_info(map_type).map(|(get, _, _)| get) {
                Some("haxe_intmap_get") => "haxe_intmap_new",
                Some("haxe_objectmap_get") => "haxe_objectmap_new",
                _ => "haxe_stringmap_new",
            };
            let new_fn = self.get_or_register_extern_function(
                constructor,
                vec![],
                IrType::Ptr(Box::new(IrType::Void)),
            );
            return self.builder.build_call_direct(
                new_fn,
                vec![],
                IrType::Ptr(Box::new(IrType::Void)),
            );
        }

        let key_type_kind = {
            let type_table = self.type_table;
            type_table.get(entries[0].0.ty).map(|t| t.kind.clone())
        };
        let is_int_key = matches!(
            key_type_kind,
            Some(crate::tast::TypeKind::Int) | Some(crate::tast::TypeKind::Bool)
        );
        let is_string_key = matches!(key_type_kind, Some(crate::tast::TypeKind::String));

        let map_ptr_type = IrType::Ptr(Box::new(IrType::Void));

        if is_int_key {
            // IntMap
            let new_fn = self.get_or_register_extern_function(
                "haxe_intmap_new",
                vec![],
                map_ptr_type.clone(),
            );
            let map_ptr = self
                .builder
                .build_call_direct(new_fn, vec![], map_ptr_type.clone())?;

            let set_fn = self.get_or_register_extern_function(
                "haxe_intmap_set_typed",
                vec![
                    map_ptr_type.clone(),
                    IrType::I64,
                    IrType::U64,
                    IrType::I32,
                    IrType::U64,
                ],
                IrType::Void,
            );

            for (key, value) in entries.iter() {
                let key_val = self.lower_expression(key)?;
                let value_val = self.lower_expression(value)?;
                // Keys and values escape into the map: their locals no longer own them.
                for entry in [key, value] {
                    if let HirExprKind::Variable { symbol, .. } = &entry.kind {
                        self.owned_heap_values.remove(symbol);
                    }
                }

                // Cast key to i64
                let key_type = self.convert_type(key.ty);
                let key_i64 = if key_type != IrType::I64 {
                    self.builder
                        .build_cast(key_val, key_type, IrType::I64)
                        .unwrap_or(key_val)
                } else {
                    key_val
                };

                // Cast value to u64 for raw storage
                let val_type = self.convert_type(value.ty);
                let val_u64 = match &val_type {
                    IrType::F64 => self
                        .builder
                        .build_bitcast(value_val, IrType::U64)
                        .unwrap_or(value_val),
                    IrType::U64 => value_val,
                    _ => self
                        .builder
                        .build_cast(value_val, val_type, IrType::U64)
                        .unwrap_or(value_val),
                };

                let (tag, metadata) = self.array_element_descriptor(value.ty)?;
                self.builder.build_call_direct(
                    set_fn,
                    vec![map_ptr, key_i64, val_u64, tag, metadata],
                    IrType::Void,
                );
            }

            Some(map_ptr)
        } else if is_string_key {
            // StringMap
            let new_fn = self.get_or_register_extern_function(
                "haxe_stringmap_new",
                vec![],
                map_ptr_type.clone(),
            );
            let map_ptr = self
                .builder
                .build_call_direct(new_fn, vec![], map_ptr_type.clone())?;

            let set_fn = self.get_or_register_extern_function(
                "haxe_stringmap_set_typed",
                vec![
                    map_ptr_type.clone(),
                    IrType::Ptr(Box::new(IrType::U8)),
                    IrType::U64,
                    IrType::I32,
                    IrType::U64,
                ],
                IrType::Void,
            );

            for (key, value) in entries.iter() {
                let key_val = self.lower_expression(key)?;
                let value_val = self.lower_expression(value)?;
                // Keys and values escape into the map: their locals no longer own them.
                for entry in [key, value] {
                    if let HirExprKind::Variable { symbol, .. } = &entry.kind {
                        self.owned_heap_values.remove(symbol);
                    }
                }

                // Cast value to u64 for raw storage
                let val_type = self.convert_type(value.ty);
                let val_u64 = match &val_type {
                    IrType::F64 => self
                        .builder
                        .build_bitcast(value_val, IrType::U64)
                        .unwrap_or(value_val),
                    IrType::U64 => value_val,
                    _ => self
                        .builder
                        .build_cast(value_val, val_type, IrType::U64)
                        .unwrap_or(value_val),
                };

                let (tag, metadata) = self.array_element_descriptor(value.ty)?;
                self.builder.build_call_direct(
                    set_fn,
                    vec![map_ptr, key_val, val_u64, tag, metadata],
                    IrType::Void,
                );
            }

            Some(map_ptr)
        } else {
            // ObjectMap (object/pointer keys, identity-based)
            let new_fn = self.get_or_register_extern_function(
                "haxe_objectmap_new",
                vec![],
                map_ptr_type.clone(),
            );
            let map_ptr = self
                .builder
                .build_call_direct(new_fn, vec![], map_ptr_type.clone())?;

            let set_fn = self.get_or_register_extern_function(
                "haxe_objectmap_set_typed",
                vec![
                    map_ptr_type.clone(),
                    IrType::U64,
                    IrType::U64,
                    IrType::I32,
                    IrType::U64,
                ],
                IrType::Void,
            );

            for (key, value) in entries.iter() {
                let key_val = self.lower_expression(key)?;
                let value_val = self.lower_expression(value)?;
                // Keys and values escape into the map: their locals no longer own them.
                for entry in [key, value] {
                    if let HirExprKind::Variable { symbol, .. } = &entry.kind {
                        self.owned_heap_values.remove(symbol);
                    }
                }

                // Cast key pointer to u64 for identity-based lookup
                let key_type = self.convert_type(key.ty);
                let key_u64 = match &key_type {
                    IrType::U64 | IrType::I64 => key_val,
                    _ => self
                        .builder
                        .build_cast(key_val, key_type, IrType::U64)
                        .unwrap_or(key_val),
                };

                // Cast value to u64 for raw storage
                let val_type = self.convert_type(value.ty);
                let val_u64 = match &val_type {
                    IrType::F64 => self
                        .builder
                        .build_bitcast(value_val, IrType::U64)
                        .unwrap_or(value_val),
                    IrType::U64 => value_val,
                    _ => self
                        .builder
                        .build_cast(value_val, val_type, IrType::U64)
                        .unwrap_or(value_val),
                };

                let (tag, metadata) = self.array_element_descriptor(value.ty)?;
                self.builder.build_call_direct(
                    set_fn,
                    vec![map_ptr, key_u64, val_u64, tag, metadata],
                    IrType::Void,
                );
            }

            Some(map_ptr)
        }
    }

    /// The class `class` extends, from its declaration in this module.
    pub(crate) fn parent_class_symbol(&self, class: SymbolId) -> Option<SymbolId> {
        self.current_hir_types.values().find_map(|d| match d {
            HirTypeDecl::Class(c) if c.symbol_id == class => c.extends_symbol.or_else(|| {
                c.extends
                    .and_then(|t| self.type_table.get(t))
                    .and_then(|t| match &t.kind {
                        TypeKind::Class { symbol_id, .. } => Some(*symbol_id),
                        _ => None,
                    })
            }),
            _ => None,
        })
    }

    /// A class's instance slots with its ancestors'; inherited slots keep
    /// their indices in the subclass layout.
    fn struct_init_storage_fields(
        &self,
        class_symbol: SymbolId,
    ) -> Option<Vec<(SymbolId, TypeId, u32)>> {
        let mut fields = self.class_slots(class_symbol)?;
        let mut seen = vec![class_symbol];
        let mut current = class_symbol;
        while let Some(parent) = self.parent_class_symbol(current) {
            if seen.contains(&parent) {
                break;
            }
            seen.push(parent);
            if let Some(inherited) = self.class_slots(parent) {
                fields.extend(inherited);
            }
            current = parent;
        }
        // The ancestors of a class another module declares are known by name.
        let mut named: Vec<String> = self
            .class_owner_name(current)
            .map(str::to_string)
            .into_iter()
            .collect();
        while let Some(parent) = named.last().and_then(|owner| {
            self.static_sig_index
                .as_ref()?
                .borrow_mut()
                .parent_of(owner)
        }) {
            if named.contains(&parent) {
                break;
            }
            fields.extend(self.imported_slots(&parent));
            named.push(parent);
        }
        Some(fields)
    }

    /// A class's own instance slots: from its declaration when this module
    /// lowers it, else from the field layout imported under its name. That
    /// layout holds each field's class, so the type is its symbol's.
    fn class_slots(&self, class_symbol: SymbolId) -> Option<Vec<(SymbolId, TypeId, u32)>> {
        if let Some(fields) = self.class_instance_fields.get(&class_symbol) {
            return Some(fields.clone());
        }
        let fields = self.imported_slots(self.class_owner_name(class_symbol)?);
        (!fields.is_empty()).then_some(fields)
    }

    /// The name a class's fields are imported under.
    fn class_owner_name(&self, class_symbol: SymbolId) -> Option<&str> {
        self.symbol_table
            .get_symbol(class_symbol)?
            .qualified_name
            .and_then(|name| self.string_interner.get(name))
    }

    /// The instance slots imported under the class name `owner`.
    fn imported_slots(&self, owner: &str) -> Vec<(SymbolId, TypeId, u32)> {
        self.field_index_map
            .iter()
            .filter(|(field, _)| {
                self.field_class_names.get(field).map(String::as_str) == Some(owner)
            })
            .filter_map(|(field, (_, index))| {
                let ty = self.symbol_table.get_symbol(*field)?.type_id;
                Some((*field, ty, *index))
            })
            .collect()
    }

    /// A value stored into a struct-init field: an Int for a Float (or
    /// `Null<Float>`) field is that Float, a scalar for a `Null<Float>` or
    /// `Null<Bool>` field is its box, and a `Null<Int>` slot gets a `NullInt`.
    fn struct_init_field_value(
        &mut self,
        value: IrId,
        value_ty: TypeId,
        field_type: TypeId,
        is_int: bool,
    ) -> IrId {
        let field_ir_type = self.convert_type(field_type);
        let optional_inner = match self.type_table.get(field_type).map(|t| &t.kind) {
            Some(TypeKind::Optional { inner_type }) => {
                self.type_table.get(*inner_type).map(|t| t.kind.clone())
            }
            _ => None,
        };
        let wants_float =
            field_ir_type == IrType::F64 || matches!(optional_inner, Some(TypeKind::Float));
        let value = match self.builder.get_register_type(value) {
            Some(have @ (IrType::I32 | IrType::I64)) if is_int && wants_float => self
                .builder
                .build_cast(value, have, IrType::F64)
                .unwrap_or(value),
            _ => value,
        };
        let value = if matches!(optional_inner, Some(TypeKind::Float | TypeKind::Bool)) {
            self.maybe_box_for_optional(value, value_ty, field_type)
                .unwrap_or(value)
        } else {
            value
        };
        self.coerce_null_int(value, &field_ir_type).unwrap_or(value)
    }

    /// A literal of a declaration's syntax as an expression to lower.
    fn declared_literal(
        &self,
        literal: Option<parser::ExprKind>,
        lifetime: crate::tast::LifetimeId,
        location: SourceLocation,
    ) -> HirExpr {
        let (kind, ty) = match literal {
            Some(parser::ExprKind::Int(v)) => (
                HirExprKind::Literal(HirLiteral::Int(v)),
                self.type_table.int_type(),
            ),
            Some(parser::ExprKind::Float(v)) => (
                HirExprKind::Literal(HirLiteral::Float(v)),
                self.type_table.float_type(),
            ),
            Some(parser::ExprKind::Bool(v)) => (
                HirExprKind::Literal(HirLiteral::Bool(v)),
                self.type_table.bool_type(),
            ),
            Some(parser::ExprKind::String(v)) => (
                HirExprKind::Literal(HirLiteral::String(self.string_interner.intern(&v))),
                self.type_table.string_type(),
            ),
            _ => (HirExprKind::Null, self.type_table.dynamic_type()),
        };
        HirExpr::new(kind, ty, lifetime, location)
    }

    /// The literal initializer of a field this module does not lower, from the
    /// declaration of the class that owns it.
    fn imported_field_literal(&self, field: SymbolId) -> Option<HirExpr> {
        let owner = self.field_class_names.get(&field)?;
        let name = self
            .string_interner
            .get(self.symbol_table.get_symbol(field)?.name)?;
        let literal = self
            .static_sig_index
            .as_ref()?
            .borrow_mut()
            .field_literal(owner, name)?;
        Some(self.declared_literal(
            Some(literal),
            crate::tast::LifetimeId::from_raw(0),
            SourceLocation::unknown(),
        ))
    }

    /// `new C(..)` for a struct-init literal of a class another module
    /// declares: its fields are the declared constructor's arguments by name,
    /// and an omitted one takes its literal default, else null.
    fn imported_struct_init_new(
        &self,
        fields: &[(InternedString, HirExpr)],
        class_type: TypeId,
        class_symbol: SymbolId,
    ) -> Option<HirExpr> {
        let owner = self
            .symbol_table
            .get_symbol(class_symbol)?
            .qualified_name
            .and_then(|name| self.string_interner.get(name))?;
        let (names, defaults) = self
            .static_sig_index
            .as_ref()?
            .borrow_mut()
            .constructor_parameters(owner)?;
        if names.is_empty() && !fields.is_empty() {
            return None;
        }
        let named = |name: &str| {
            fields
                .iter()
                .find(|(field, _)| self.string_interner.get(*field) == Some(name))
                .map(|(_, e)| e.clone())
        };
        let (lifetime, location) = fields
            .first()
            .map(|(_, e)| (e.lifetime, e.source_location))
            .unwrap_or((
                crate::tast::LifetimeId::from_raw(0),
                SourceLocation::unknown(),
            ));
        let last = names.iter().rposition(|name| named(name).is_some());
        let mut args = Vec::new();
        for (index, name) in names.iter().take(last.map_or(0, |l| l + 1)).enumerate() {
            if let Some(arg) = named(name) {
                args.push(arg);
                continue;
            }
            let default = defaults.get(index).cloned().flatten();
            args.push(self.declared_literal(default, lifetime, location));
        }
        Some(HirExpr::new(
            HirExprKind::New {
                class_type,
                type_args: Vec::new(),
                args,
                class_name: None,
            },
            class_type,
            lifetime,
            location,
        ))
    }

    fn lower_struct_init_class_literal(
        &mut self,
        fields: &[(InternedString, HirExpr)],
        class_type: TypeId,
        class_symbol: SymbolId,
    ) -> Option<IrId> {
        // By symbol: the literal's class TypeId need not be the declaration's.
        let hir_class = self.current_hir_types.values().find_map(|decl| match decl {
            HirTypeDecl::Class(class) if class.symbol_id == class_symbol => Some(class.clone()),
            _ => None,
        });
        // A declared constructor builds the object: the literal's fields are
        // its arguments by parameter name, and an omitted one its default.
        // A parameterless constructor with fields to set is the synthesized one.
        if let Some(ctor) = hir_class
            .as_ref()
            .and_then(|c| c.constructor.as_ref())
            .filter(|ctor| !ctor.params.is_empty() || fields.is_empty())
        {
            let named = |name: InternedString| {
                fields
                    .iter()
                    .find(|(field, _)| *field == name)
                    .map(|(_, e)| e.clone())
            };
            let last = ctor.params.iter().rposition(|p| named(p.name).is_some());
            let (lifetime, location) = fields
                .first()
                .map(|(_, e)| (e.lifetime, e.source_location))
                .unwrap_or((
                    crate::tast::LifetimeId::from_raw(0),
                    SourceLocation::unknown(),
                ));
            let mut args = Vec::new();
            for param in ctor.params.iter().take(last.map_or(0, |l| l + 1)) {
                let arg = named(param.name)
                    .or_else(|| param.default.clone())
                    .unwrap_or_else(|| {
                        HirExpr::new(HirExprKind::Null, param.ty, lifetime, location)
                    });
                args.push(arg);
            }
            let new = HirExpr::new(
                HirExprKind::New {
                    class_type,
                    type_args: Vec::new(),
                    args,
                    class_name: None,
                },
                class_type,
                lifetime,
                location,
            );
            return self.lower_expression(&new);
        }
        if hir_class.is_none()
            && let Some(new) = self.imported_struct_init_new(fields, class_type, class_symbol)
        {
            return self.lower_expression(&new);
        }
        let storage_fields = self.struct_init_storage_fields(class_symbol)?;
        let class_name = self
            .symbol_table
            .get_symbol(class_symbol)
            .and_then(|symbol| {
                symbol
                    .qualified_name
                    .and_then(|name| self.string_interner.get(name))
                    .or_else(|| self.string_interner.get(symbol.name))
            });
        let layout_size = storage_fields
            .iter()
            .map(|(_, _, index)| (*index as u64 + 1) * 8)
            .max()
            .unwrap_or(16)
            .max(16);
        let object_size = self
            .class_alloc_sizes
            .get(&class_symbol)
            .copied()
            .or_else(|| {
                class_name.and_then(|name| self.class_alloc_sizes_by_name.get(name).copied())
            })
            .unwrap_or(layout_size)
            .max(layout_size);

        let raw_type_id = self.runtime_type_id(class_type);
        let runtime_type_id = if raw_type_id != 0 {
            raw_type_id
        } else {
            self.deterministic_class_type_id(class_symbol)
                .unwrap_or(raw_type_id)
        } as i64;
        let header = self.builder.build_const(IrValue::I64(runtime_type_id));
        let object = self.build_heap_alloc_with_header(object_size, header)?;

        // malloc leaves every field after the header uninitialized. Initialize
        // the complete storage shape before applying the literal so omitted
        // optional/default fields have deterministic Haxe defaults.
        // An omitted field takes its initializer when that is a literal;
        // anything else could read `this` before it exists.
        for &(field_symbol, field_type, index) in &storage_fields {
            let literal_init = hir_class
                .as_ref()
                .and_then(|c| c.fields.iter().find(|f| f.symbol_id == field_symbol))
                .and_then(|f| f.init.clone())
                .filter(|init| matches!(init.kind, HirExprKind::Literal(_) | HirExprKind::Null))
                .or_else(|| self.imported_field_literal(field_symbol));
            let field_ir_type = self.convert_type(field_type);
            let value = match literal_init {
                Some(init) => {
                    let value = self.lower_expression(&init)?;
                    self.struct_init_field_value(value, init.ty, field_type, true)
                }
                None => {
                    let value = self.build_type_default(field_type)?;
                    self.coerce_null_int(value, &field_ir_type).unwrap_or(value)
                }
            };
            let index = self.builder.build_const(IrValue::I64(index as i64))?;
            let field_ptr = self.builder.build_gep(object, vec![index], field_ir_type)?;
            self.builder.build_store(field_ptr, value);
        }

        for (literal_name, expression) in fields {
            let literal_name = self
                .string_interner
                .get(*literal_name)
                .unwrap_or("<unknown>");
            let (field_type, index) =
                storage_fields
                    .iter()
                    .find_map(|(field_symbol, field_type, index)| {
                        let field_name = self
                            .symbol_table
                            .get_symbol(*field_symbol)
                            .and_then(|symbol| self.string_interner.get(symbol.name))?;
                        (field_name == literal_name).then_some((*field_type, *index))
                    })?;
            let value = self.lower_expression(expression)?;
            let (value, _) = self.maybe_wrap_for_interface(value, expression.ty, field_type);
            let is_int = matches!(
                self.type_table.get(expression.ty).map(|t| &t.kind),
                Some(TypeKind::Int)
            );
            let value = self.struct_init_field_value(value, expression.ty, field_type, is_int);
            let field_ir_type = self.convert_type(field_type);
            let index = self.builder.build_const(IrValue::I64(index as i64))?;
            let field_ptr = self.builder.build_gep(object, vec![index], field_ir_type)?;
            self.builder.build_store(field_ptr, value);
        }

        Some(object)
    }

    /// An abstract whose underlying type is a class.
    pub(crate) fn is_abstract_over_class(&self, ty: TypeId) -> bool {
        let ty = self.resolve_through_aliases(ty);
        match self.type_table.get(ty).map(|t| &t.kind) {
            Some(TypeKind::Abstract {
                underlying: Some(u),
                ..
            }) => {
                let u = self.resolve_through_aliases(*u);
                matches!(
                    self.type_table.get(u).map(|t| &t.kind),
                    Some(TypeKind::Class { .. })
                )
            }
            _ => false,
        }
    }

    /// A non-nullable Float or Bool, held raw.
    fn is_plain_scalar(&self, ty: TypeId) -> bool {
        matches!(
            self.type_table
                .get(self.resolve_through_aliases(ty))
                .map(|t| &t.kind),
            Some(TypeKind::Float | TypeKind::Bool)
        )
    }

    /// A `Null<scalar>` other than `Null<Int>`, held as a box or null.
    fn is_boxed_null_scalar(&self, ty: TypeId) -> bool {
        !self.is_null_int_type(ty)
            && matches!(
                self.type_table.get(self.resolve_through_aliases(ty)).map(|t| &t.kind),
                Some(TypeKind::Optional { inner_type })
                    if self.optional_inner_is_boxable_primitive(*inner_type)
            )
    }

    pub(crate) fn lower_object_literal(
        &mut self,
        fields: &[(InternedString, HirExpr)],
        expr_type: TypeId,
    ) -> Option<IrId> {
        // Lowered to an Arc-based anonymous object: fields are sorted
        // alphabetically into a shape, then set by slot index.

        let mut literal_field_names: Vec<(String, usize)> = Vec::with_capacity(fields.len());
        for (i, (interned_name, _expr)) in fields.iter().enumerate() {
            let name = self
                .string_interner
                .get(*interned_name)
                .unwrap_or("<unknown>")
                .to_string();
            literal_field_names.push((name, i));
        }

        // Check if the expression type (resolved through aliases) has additional
        // optional fields not present in the literal. The literal's own
        // `expr_type` is its narrow inferred shape (just its own fields); if a
        // wider typedef is expected at the use site (return, let, assign, call
        // arg), prefer that — otherwise optional fields are silently dropped
        // from the slot layout and reader/writer slot indices diverge.
        let effective_ty = self.object_literal_target_ty.unwrap_or(expr_type);
        let mut resolved_ty = self.resolve_through_aliases(effective_ty);
        // An abstract over a `@:structInit` class is built as that class.
        if let Some(TypeKind::Abstract {
            underlying: Some(u),
            ..
        }) = self.type_table.get(resolved_ty).map(|t| &t.kind)
        {
            let underlying = self.resolve_through_aliases(*u);
            if matches!(
                self.type_table.get(underlying).map(|t| &t.kind),
                Some(TypeKind::Class { .. })
            ) {
                resolved_ty = underlying;
            }
        }
        let class_symbol = self
            .type_table
            .get(resolved_ty)
            .and_then(|ty| match &ty.kind {
                TypeKind::Class { symbol_id, .. } => Some(*symbol_id),
                TypeKind::GenericInstance { base_type, .. } => self
                    .type_table
                    .get(*base_type)
                    .and_then(|base| match &base.kind {
                        TypeKind::Class { symbol_id, .. } => Some(*symbol_id),
                        _ => None,
                    }),
                _ => None,
            });
        if let Some(class_symbol) = class_symbol {
            return self.lower_struct_init_class_literal(fields, resolved_ty, class_symbol);
        }
        let mut optional_defaults: Vec<String> = Vec::new();
        {
            let type_table = self.type_table;
            if let Some(ty_info) = type_table.get(resolved_ty) {
                if let TypeKind::Anonymous {
                    fields: anon_fields,
                } = &ty_info.kind
                {
                    let literal_names: std::collections::BTreeSet<&str> = literal_field_names
                        .iter()
                        .map(|(n, _)| n.as_str())
                        .collect();
                    for af in anon_fields {
                        if af.optional {
                            if let Some(fname) = self.string_interner.get(af.name) {
                                if !literal_names.contains(fname) {
                                    optional_defaults.push(fname.to_string());
                                }
                            }
                        }
                    }
                }
            }
        }

        // Build sorted (name, source) list — source is either an index into literal fields
        // or None for optional defaults
        let mut named_fields: Vec<(String, Option<usize>)> = literal_field_names
            .into_iter()
            .map(|(name, idx)| (name, Some(idx)))
            .collect();
        for opt_name in &optional_defaults {
            named_fields.push((opt_name.clone(), None));
        }
        // Sort by field name for canonical ordering (matches runtime shape table)
        named_fields.sort_by(|a, b| a.0.cmp(&b.0));

        let total_field_count = named_fields.len();

        // Map field name → declared target type (from the anon typedef), so a
        // class value assigned to an interface-typed field is wrapped in the
        // interface fat pointer (invariant: interface-typed anon fields hold a
        // fat pointer, never a raw class object).
        let field_target_types: BTreeMap<String, TypeId> = {
            let type_table = self.type_table;
            match type_table.get(resolved_ty).map(|t| &t.kind) {
                Some(TypeKind::Anonymous {
                    fields: anon_fields,
                }) => anon_fields
                    .iter()
                    .filter_map(|af| {
                        self.string_interner
                            .get(af.name)
                            .map(|n| (n.to_string(), af.type_id))
                    })
                    .collect(),
                _ => BTreeMap::new(),
            }
        };

        // Build shape descriptor string: "name1:type_id1,name2:type_id2,..."
        // Type IDs: 0=Void, 1=Null, 2=Bool, 3=Int, 4=Float, 5=String
        let descriptor = {
            let mut parts = Vec::with_capacity(named_fields.len());
            for (name, source) in &named_fields {
                parts.push(match source {
                    // Nullable Int fields use the declared slot representation.
                    Some(orig_idx) => {
                        let target = field_target_types.get(name).copied();
                        let ty = target
                            .filter(|t| {
                                self.is_null_int_type(*t)
                                    || self.is_boxed_null_scalar(*t)
                                    || (self.is_plain_scalar(*t)
                                        && self.is_boxed_null_scalar(fields[*orig_idx].1.ty))
                                    || (self.is_null_int_type(fields[*orig_idx].1.ty)
                                        && self.convert_type(*t) == IrType::I32)
                                    || matches!(fields[*orig_idx].1.kind, HirExprKind::Null)
                            })
                            .unwrap_or(fields[*orig_idx].1.ty);
                        self.anon_field_descriptor(name, ty)
                    }
                    None => format!("{name}:1"),
                });
            }
            parts.join(",")
        };
        let shape_id = Self::anon_shape_id(&descriptor);

        // Register rayzor_ensure_shape extern: (shape_id: u32, descriptor: HaxeString*) -> void
        let ensure_shape_id = self.get_or_register_extern_function(
            "rayzor_ensure_shape",
            vec![IrType::I32, IrType::String],
            IrType::Void,
        );

        // Emit: rayzor_ensure_shape(shape_id, descriptor) — idempotent, registers once
        let shape_id_const = self.builder.build_const(IrValue::I32(shape_id as i32))?;
        let desc_str = self.builder.build_const(IrValue::String(descriptor))?;
        self.builder.build_call_direct(
            ensure_shape_id,
            vec![shape_id_const, desc_str],
            IrType::Void,
        );

        // Register rayzor_anon_new extern: (shape_id: u32, field_count: u32) -> *mut u8
        let anon_new_id = self.get_or_register_extern_function(
            "rayzor_anon_new",
            vec![IrType::I32, IrType::I32],
            IrType::Ptr(Box::new(IrType::U8)),
        );

        // Register rayzor_anon_set_field_by_index extern: (handle: *mut u8, index: u32, value: u64) -> void
        let anon_set_id = self.get_or_register_extern_function(
            "rayzor_anon_set_field_by_index",
            vec![IrType::Ptr(Box::new(IrType::U8)), IrType::I32, IrType::I64],
            IrType::Void,
        );

        // Field values are evaluated in source order; the stores below go by
        // sorted index.
        let mut source_order: Vec<usize> = named_fields.iter().filter_map(|(_, s)| *s).collect();
        source_order.sort_unstable();
        let mut lowered_values: BTreeMap<usize, IrId> = BTreeMap::new();
        for orig_idx in source_order {
            let value = self.lower_expression(&fields[orig_idx].1)?;
            // A field value escapes into the object: the local no longer owns it.
            if let HirExprKind::Variable { symbol, .. } = &fields[orig_idx].1.kind {
                self.owned_heap_values.remove(symbol);
            }
            lowered_values.insert(orig_idx, value);
        }

        // Emit: handle = rayzor_anon_new(shape_id, total_field_count)
        let shape_id_val = self.builder.build_const(IrValue::I32(shape_id as i32))?;
        let field_count_val = self
            .builder
            .build_const(IrValue::I32(total_field_count as i32))?;
        let handle = self.builder.build_call_direct(
            anon_new_id,
            vec![shape_id_val, field_count_val],
            IrType::Ptr(Box::new(IrType::U8)),
        )?;

        // Lower each field value and store at its sorted index
        for (sorted_idx, (field_name, source)) in named_fields.iter().enumerate() {
            let idx_val = self.builder.build_const(IrValue::I32(sorted_idx as i32))?;

            match source {
                Some(orig_idx) => {
                    let field_expr = &fields[*orig_idx].1;
                    let field_val = *lowered_values.get(orig_idx)?;
                    // Wrap a class value into an interface fat pointer when the
                    // field's declared type is that interface.
                    let (field_val, field_val_ty) =
                        if let Some(&target_ty) = field_target_types.get(field_name) {
                            let (wrapped, did_wrap) =
                                self.maybe_wrap_for_interface(field_val, field_expr.ty, target_ty);
                            if did_wrap {
                                (wrapped, target_ty)
                            } else {
                                (field_val, field_expr.ty)
                            }
                        } else {
                            (field_val, field_expr.ty)
                        };
                    // A field typed by a bare type parameter holds raw bits, as an
                    // erased formal does, so a `Null<T>` box gives up its payload.
                    let erased_target = field_target_types
                        .get(field_name)
                        .and_then(|t| self.type_table.get(*t))
                        .map(|t| matches!(t.kind, TypeKind::TypeParameter { .. }))
                        .unwrap_or(false);
                    let boxed_source = self
                        .type_table
                        .get(field_val_ty)
                        .map(|t| matches!(t.kind, TypeKind::Optional { .. } | TypeKind::Dynamic))
                        .unwrap_or(false);
                    let null_int_target = field_target_types
                        .get(field_name)
                        .copied()
                        .filter(|t| self.is_null_int_type(*t));
                    let boxed_scalar_target = field_target_types
                        .get(field_name)
                        .copied()
                        .filter(|t| self.is_boxed_null_scalar(*t));
                    let val_as_i64 = if let Some(target_ty) = null_int_target {
                        // A `Null<Int>` anon slot holds a box or null.
                        self.coerce_to_i64(field_val, target_ty)?
                    } else if let Some(target_ty) = boxed_scalar_target {
                        // A `Null<Float>` or `Null<Bool>` slot holds a box or null.
                        let boxed = self
                            .maybe_box_for_optional(field_val, field_val_ty, target_ty)
                            .unwrap_or(field_val);
                        self.coerce_to_i64(boxed, target_ty)?
                    } else if let Some(target_ty) =
                        field_target_types.get(field_name).copied().filter(|t| {
                            self.is_boxed_null_scalar(field_val_ty) && self.is_plain_scalar(*t)
                        })
                    {
                        // A plain scalar slot takes the value out of its `Null<T>` box.
                        let raw = self
                            .maybe_unbox_value(field_val, field_val_ty, target_ty)
                            .unwrap_or(field_val);
                        self.coerce_to_i64(raw, target_ty)?
                    } else if self.builder.get_register_type(field_val) == Some(IrType::NullInt)
                        && field_target_types
                            .get(field_name)
                            .is_some_and(|t| self.convert_type(*t) == IrType::I32)
                    {
                        // A concrete Int slot stores the payload, not the nullable box.
                        self.null_int_to_ir(field_val, &IrType::I64)?
                    } else if erased_target
                        && self.builder.get_register_type(field_val) == Some(IrType::NullInt)
                    {
                        self.null_int_to_ir(field_val, &IrType::I64)?
                    } else if erased_target && boxed_source {
                        self.unbox_generic_value(field_val, *field_target_types.get(field_name)?)?
                    } else {
                        self.coerce_to_i64(field_val, field_val_ty)?
                    };
                    self.builder.build_call_direct(
                        anon_set_id,
                        vec![handle, idx_val, val_as_i64],
                        IrType::Void,
                    );
                }
                None => {
                    // Optional field with default value (0/null)
                    let zero = self.builder.build_const(IrValue::I64(0))?;
                    self.builder.build_call_direct(
                        anon_set_id,
                        vec![handle, idx_val, zero],
                        IrType::Void,
                    );
                }
            }
        }

        Some(handle)
    }

    pub(crate) fn lower_string_interpolation(&mut self, parts: &[HirStringPart]) -> Option<IrId> {
        if parts.is_empty() {
            return self.builder.build_string(String::new());
        }

        let string_ptr_ty = IrType::Ptr(Box::new(IrType::String));

        // Pre-register extern functions for type conversion and concatenation
        let concat_fn = self.get_or_register_extern_function(
            "haxe_string_concat",
            vec![string_ptr_ty.clone(), string_ptr_ty.clone()],
            string_ptr_ty.clone(),
        );

        let mut result: Option<IrId> = None;

        for part in parts {
            let part_str = match part {
                HirStringPart::Literal(s) => {
                    let text = self.interned_str(*s).to_string();
                    self.builder.build_string(text)?
                }
                HirStringPart::Interpolation(expr) => {
                    let expr_val = self.lower_expression(expr)?;

                    if self.expr_is_value_type_expr(expr) {
                        self.convert_value_type_to_string(expr_val)?
                    } else {
                        let expr_type_kind = {
                            let type_table = self.type_table;
                            type_table.get(expr.ty).map(|ti| ti.kind.clone())
                        };

                        match expr_type_kind.as_ref() {
                            _ if self.builder.get_register_type(expr_val)
                                == Some(IrType::NullInt) =>
                            {
                                self.convert_to_string(expr_val, &IrType::NullInt)?
                            }
                            Some(TypeKind::String) => expr_val, // already a string
                            Some(TypeKind::Int) => {
                                let conv_fn = self.get_or_register_extern_function(
                                    "haxe_string_from_int",
                                    vec![IrType::I64],
                                    string_ptr_ty.clone(),
                                );
                                self.builder.build_call_direct(
                                    conv_fn,
                                    vec![expr_val],
                                    string_ptr_ty.clone(),
                                )?
                            }
                            Some(TypeKind::Float) => {
                                let conv_fn = self.get_or_register_extern_function(
                                    "haxe_string_from_float",
                                    vec![IrType::F64],
                                    string_ptr_ty.clone(),
                                );
                                self.builder.build_call_direct(
                                    conv_fn,
                                    vec![expr_val],
                                    string_ptr_ty.clone(),
                                )?
                            }
                            Some(TypeKind::Bool) => {
                                let conv_fn = self.get_or_register_extern_function(
                                    "haxe_string_from_bool",
                                    vec![IrType::I32],
                                    string_ptr_ty.clone(),
                                );
                                self.builder.build_call_direct(
                                    conv_fn,
                                    vec![expr_val],
                                    string_ptr_ty.clone(),
                                )?
                            }
                            Some(TypeKind::Array { element_type }) => {
                                self.build_array_to_string(expr_val, *element_type)?
                            }
                            _ => {
                                // Fallback: treat as int (prints raw i64 value)
                                let conv_fn = self.get_or_register_extern_function(
                                    "haxe_string_from_int",
                                    vec![IrType::I64],
                                    string_ptr_ty.clone(),
                                );
                                self.builder.build_call_direct(
                                    conv_fn,
                                    vec![expr_val],
                                    string_ptr_ty.clone(),
                                )?
                            }
                        }
                    }
                }
            };

            result = match result {
                None => Some(part_str),
                Some(acc) => self.builder.build_call_direct(
                    concat_fn,
                    vec![acc, part_str],
                    string_ptr_ty.clone(),
                ),
            };
        }

        result
    }
}
