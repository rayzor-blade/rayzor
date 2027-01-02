//! Field and index reads, including the dynamic and anonymous-structure fallbacks.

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
    /// Whether the access being lowered is `this.p` inside `p`'s own accessor.
    ///
    /// Haxe reads and writes the backing slot at that position, so dispatching
    /// to the accessor here re-enters the function being lowered. The receiver
    /// must be `this`: the same accessor reaching the property on another
    /// instance still goes through that instance's accessor.
    pub(crate) fn is_inside_own_accessor(&self, obj: IrId, accessor: InternedString) -> bool {
        // Captured `this` has its own symbol and is reloaded on each access.
        if !self.symbol_map.iter().any(|(symbol, reg)| {
            *reg == obj
                && (*symbol == SymbolId::from_raw(0)
                    || self
                        .symbol_table
                        .get_symbol(*symbol)
                        .is_some_and(|s| self.string_interner.get(s.name) == Some("this")))
        }) {
            return false;
        }
        let Some(accessor_name) = self.string_interner.get(accessor) else {
            return false;
        };
        [
            self.builder.current_function(),
            self.enclosing_function
                .and_then(|id| self.builder.module.functions.get(&id)),
        ]
        .into_iter()
        .flatten()
        .any(|f| {
            f.name == accessor_name
                || f.qualified_name
                    .as_deref()
                    .and_then(|q| q.rsplit('.').next())
                    == Some(accessor_name)
        })
    }

    /// The accessors of `field` as a property the receiver's abstract declares,
    /// in this module or an imported one.
    fn abstract_property(
        &self,
        receiver_ty: TypeId,
        field: SymbolId,
    ) -> Option<crate::tast::PropertyAccessInfo> {
        let Some(TypeKind::Abstract { symbol_id, .. }) =
            self.type_table.get(receiver_ty).map(|t| &t.kind)
        else {
            return None;
        };
        if let Some(info) = self.abstract_property_accessors.get(&field) {
            return Some(info.clone());
        }
        // The symbol can be shared with a same-named field of the underlying
        // class, so the property's recorded owner decides.
        let owner = self
            .symbol_table
            .get_symbol(*symbol_id)
            .and_then(|s| self.string_interner.get(s.qualified_name.unwrap_or(s.name)))?;
        (self.field_class_names.get(&field).map(String::as_str) == Some(owner))
            .then(|| self.property_access_map.get(&field).cloned())
            .flatten()
    }

    /// `x.p` for a property `p` of an abstract whose getter is a method:
    /// a call to it. None when the field is no such property or the getter
    /// cannot be found.
    fn read_abstract_property(
        &mut self,
        obj: IrId,
        field: SymbolId,
        receiver_ty: TypeId,
        field_ty: TypeId,
    ) -> Option<IrId> {
        let info = self.abstract_property_accessors.get(&field).cloned()?;
        let crate::tast::PropertyAccessor::Method(getter) = info.getter else {
            return None;
        };
        let func_id = self
            .resolve_method_function_id(receiver_ty, getter)
            .or_else(|| {
                self.function_map
                    .iter()
                    .find(|(sym, _)| {
                        self.symbol_table
                            .get_symbol(**sym)
                            .is_some_and(|s| s.name == getter)
                    })
                    .map(|(_, id)| *id)
            })?;
        let result_type = self
            .builder
            .module
            .functions
            .get(&func_id)
            .map(|f| f.signature.return_type.clone())
            .unwrap_or_else(|| self.convert_type(field_ty));
        self.builder
            .build_call_direct(func_id, vec![obj], result_type)
    }

    fn int64_word_read(&mut self, obj: IrId, field: SymbolId, receiver_ty: TypeId) -> Option<IrId> {
        // The receiver's type, or the field's owning class when the type is
        // not resolved here (an inlined getter body).
        let owned_by_int64 = self
            .field_class_names
            .get(&field)
            .is_some_and(|c| c == "haxe.___Int64" || c.ends_with(".___Int64"));
        // `Null<Int64>` is a box around the i64.
        let optional_inner = match self.type_table.get(receiver_ty).map(|t| &t.kind) {
            Some(crate::tast::TypeKind::Optional { inner_type }) => Some(*inner_type),
            _ => None,
        };
        let boxed = optional_inner.is_some_and(|inner| self.is_int64_type(inner));
        if !boxed && !self.is_int64_type(receiver_ty) && !owned_by_int64 {
            return None;
        }
        let wrapper = match self
            .symbol_table
            .get_symbol(field)
            .and_then(|s| self.string_interner.get(s.name))?
        {
            "high" => "Int64_getHigh",
            "low" => "Int64_getLow",
            _ => return None,
        };
        let value = if boxed {
            let ptr_u8 = IrType::Ptr(Box::new(IrType::U8));
            let unbox = self.get_or_register_extern_function(
                "haxe_unbox_int_ptr",
                vec![ptr_u8],
                IrType::I64,
            );
            self.builder
                .build_call_direct(unbox, vec![obj], IrType::I64)?
        } else {
            match self.builder.get_register_type(obj) {
                Some(IrType::I64) => obj,
                _ => self.builder.build_bitcast(obj, IrType::I64)?,
            }
        };
        let f = self.register_stdlib_mir_forward_ref(wrapper, vec![IrType::I64], IrType::I32);
        self.builder.build_call_direct(f, vec![value], IrType::I32)
    }

    /// The declared type of `field` in the object slot `slot`. Only a field of
    /// the same name there carries it; other classes' symbols may share the
    /// slot, so otherwise the access's own type stands.
    fn slot_field_type(&self, slot: (TypeId, u32), field: SymbolId, field_ty: TypeId) -> TypeId {
        let name = self.symbol_table.get_symbol(field).map(|s| s.name);
        self.field_index_map
            .iter()
            .filter(|(_, at)| **at == slot)
            .filter_map(|(sym, _)| self.symbol_table.get_symbol(*sym))
            .find(|si| Some(si.name) == name)
            .map(|si| si.type_id)
            .unwrap_or(field_ty)
    }

    pub(crate) fn lower_field_access(
        &mut self,
        obj: IrId,
        field: SymbolId,
        receiver_ty: TypeId,
        field_ty: TypeId,
        receiver_is_super: bool,
    ) -> Option<IrId> {
        // `Null<String>` is the same pointer as `String`, so its members resolve
        // through the inner type (an alias likewise through its target).
        let receiver_ty = self.resolve_through_aliases(receiver_ty);
        // String and Array constraints retain the reference's native layout.
        let constrained_reference = match self.type_table.get(receiver_ty).map(|t| &t.kind) {
            Some(TypeKind::TypeParameter { constraints, .. }) => constraints
                .iter()
                .map(|ty| self.resolve_through_aliases(*ty))
                .find(|ty| {
                    matches!(
                        self.type_table.get(*ty).map(|t| &t.kind),
                        Some(TypeKind::String | TypeKind::Array { .. })
                    )
                }),
            _ => None,
        };
        let (obj, receiver_ty) = if let Some(ty) = constrained_reference {
            (self.coerce_reg_to(obj, &self.convert_type(ty))?, ty)
        } else {
            (obj, receiver_ty)
        };
        // `___Int64.high` / `.low` are the words of the native i64.
        if let Some(word) = self.int64_word_read(obj, field, receiver_ty) {
            return Some(word);
        }
        // A static property named through an instance -- a bare name inside a
        // method -- calls its getter with no receiver.
        if let Some(getter) = self.static_property_accessor(field, true) {
            let return_ty = self
                .builder
                .module
                .functions
                .get(&getter)
                .map(|f| f.signature.return_type.clone())
                .unwrap_or_else(|| self.convert_type(field_ty));
            return self
                .builder
                .build_call_direct(getter, Vec::new(), return_ty);
        }
        // Type erasure: if field_ty is a TypeParameter, resolve to concrete type
        // using the receiver's type arguments (e.g., Container<Float>.value → Float)
        let resolved_field_ty = self.resolve_type_param_from_receiver(field_ty, receiver_ty);
        let field_ty = resolved_field_ty.unwrap_or(field_ty);

        // A constrained parameter has no fixed class or anonymous-object layout.
        if matches!(
            self.type_table.get(receiver_ty).map(|t| &t.kind),
            Some(TypeKind::TypeParameter { .. })
        ) {
            let ptr_ty = IrType::Ptr(Box::new(IrType::U8));
            let obj = self.coerce_reg_to(obj, &ptr_ty)?;
            let obj = self.interface_bounded_object(obj, receiver_ty)?;
            let receiver_param = match self.type_table.get(receiver_ty).map(|t| &t.kind) {
                Some(TypeKind::TypeParameter { symbol_id, .. }) => self
                    .symbol_table
                    .get_symbol(*symbol_id)
                    .and_then(|sym| self.string_interner.get(sym.name))
                    .map(str::to_string),
                _ => None,
            };
            let value =
                self.raw_anon_reflect_field_read_in(obj, field, field_ty, receiver_param)?;
            // The read is boxed by the implementing class's RTTI shape, which
            // the static type here need not match, so the box's own kind says
            // how to recover the slot word.
            use crate::ir::IrFieldShape;
            let reference = matches!(
                self.field_shape(field_ty),
                IrFieldShape::Class | IrFieldShape::Array | IrFieldShape::Anonymous
            ) || matches!(
                self.type_table
                    .get(self.resolve_storage_type(field_ty))
                    .map(|t| &t.kind),
                Some(
                    TypeKind::Class { .. }
                        | TypeKind::Interface { .. }
                        | TypeKind::Function { .. }
                        | TypeKind::Array { .. }
                        | TypeKind::Anonymous { .. }
                )
            );
            if reference {
                let word = self.get_or_register_extern_function(
                    "haxe_reflect_slot_word",
                    vec![ptr_ty.clone()],
                    ptr_ty.clone(),
                );
                return self.builder.build_call_direct(word, vec![value], ptr_ty);
            }
            return Some(value);
        }

        let receiver_is_interface = self.get_interface_symbol(receiver_ty).is_some();
        let interface_receiver = obj;
        let obj = if receiver_is_interface {
            self.builder
                .build_load(obj, IrType::Ptr(Box::new(IrType::U8)))?
        } else {
            obj
        };

        // A Dynamic receiver is unboxed to the actual object pointer.
        let (obj, receiver_ty) = {
            let type_table = self.type_table;
            let obj_ir_type = self.builder.get_register_type(obj);
            if let Some(ty) = type_table.get(receiver_ty) {
                if matches!(ty.kind, TypeKind::Dynamic) {
                    // A `Dynamic` HIR type does not imply a boxed DynamicValue: a
                    // raw pointer to a stdlib reference type (HaxeString,
                    // HaxeArray, Bytes) can flow here from a typed producer under
                    // an erased type, and the unbox-then-class-or-reflect path
                    // below would read those bytes as a `DynamicValue` header.
                    // Dispatch known reference-class properties by name first;
                    // class instances retain their `__type_id` header and are
                    // handled by `field_exists_in_any_class` after unboxing.
                    if matches!(&obj_ir_type, Some(IrType::String))
                        || matches!(&obj_ir_type, Some(IrType::Ptr(inner)) if matches!(inner.as_ref(), IrType::String))
                    {
                        let fname = self
                            .symbol_table
                            .get_symbol(field)
                            .and_then(|s| self.string_interner.get(s.name));
                        if fname == Some("length") {
                            let len_id = self.get_or_register_extern_function(
                                "haxe_string_length",
                                vec![IrType::String],
                                IrType::I64,
                            );
                            let raw =
                                self.builder
                                    .build_call_direct(len_id, vec![obj], IrType::I64)?;
                            // Erased field type ⇒ downstream consumers speak
                            // the Dynamic box protocol; concrete Int callers
                            // take the raw value.
                            let field_erased = type_table.get(field_ty).map(|t| {
                                matches!(
                                    t.kind,
                                    TypeKind::Dynamic
                                        | TypeKind::Placeholder { .. }
                                        | TypeKind::Unknown
                                )
                            });
                            if field_erased == Some(true) {
                                return self.box_primitive_as_dynamic(
                                    raw,
                                    IrType::I64,
                                    PrimBoxKind::Int,
                                );
                            }
                            return Some(raw);
                        }
                    }
                    if let Some(IrType::Ptr(inner)) = &obj_ir_type {
                        if matches!(**inner, IrType::Void) {
                            // The box's tag says what it holds; a field name
                            // alone does not (`length` is an array's, a
                            // string's and a List's), and reading a class slot
                            // off whatever the name matched faulted.
                            return self.dynamic_reflect_field_read(obj, field, field_ty);
                        }
                    }
                    // Dynamic values have no statically known class layout. Field
                    // names alone cannot select one: unrelated classes and anonymous
                    // objects commonly share names such as `value` and `name`.
                    if matches!(&obj_ir_type, Some(IrType::I64)) {
                        if self.field_exists_in_any_class(field) {
                            return self.lower_field_access_for_class(obj, field, field_ty);
                        }
                        return self.dynamic_reflect_field_read(obj, field, field_ty);
                    }
                    return self.dynamic_reflect_field_read(obj, field, field_ty);
                } else {
                    (obj, receiver_ty)
                }
            } else {
                (obj, receiver_ty)
            }
        };

        // @:coreType extern classes have no real fields; property access maps to
        // a runtime call (Array.length → haxe_array_length). Gated on
        // is_known_user_field: get_stdlib_runtime_info also matches by bare name
        // and would bind a user field to an unrelated stdlib method. A
        // Placeholder receiver (unresolved extern class such as rayzor.Bytes) is
        // never a user field and must go through stdlib dispatch.
        // A Placeholder receiver, an Array or a String never carries a user
        // field: `Array<T>.length` with a parameter element must not be
        // taken for `List.length` because the two share a name.
        let receiver_is_placeholder = {
            let type_table = self.type_table;
            type_table.get(receiver_ty).is_some_and(|t| {
                matches!(
                    t.kind,
                    TypeKind::Placeholder { .. } | TypeKind::Array { .. } | TypeKind::String
                )
            })
        };
        // Existence probe only (gates stdlib property dispatch): ambiguity
        // still means "a user field of this name exists" — the erroring
        // resolver is reserved for callers that consume the slot.
        let is_known_user_field = !receiver_is_placeholder
            && (self.field_index_map.contains_key(&field)
                || !matches!(
                    self.resolve_field_index_candidates(
                        self.symbol_table
                            .get_symbol(field)
                            .map(|s| s.name)
                            .unwrap_or_default(),
                        receiver_ty,
                    ),
                    FieldIndexResolution::None
                ));

        let field_name_debug = self
            .symbol_table
            .get_symbol(field)
            .and_then(|s| self.string_interner.get(s.name))
            .unwrap_or("<unknown>");
        // Abstract properties belong to the abstract, even when it wraps a
        // structure or a built-in with a property of the same name.
        let abstract_property = self.abstract_property(receiver_ty, field);
        let has_abstract_getter = abstract_property
            .as_ref()
            .is_some_and(|info| matches!(info.getter, crate::tast::PropertyAccessor::Method(_)));
        if !is_known_user_field {
            if let Some((_class_match, _method, runtime_call)) = self
                .get_stdlib_runtime_info(field, receiver_ty, Some(0), None)
                .filter(|(class, ..)| {
                    !(has_abstract_getter && matches!(&**class, "Array" | "String"))
                })
            {
                let runtime_func = runtime_call.runtime_name;
                debug!(
                    "[lower_field_access] Found stdlib property! runtime_func={}",
                    runtime_func
                );

                let result_type = if !runtime_call.needs_out_param && runtime_call.has_return {
                    let field_kind = {
                        let type_table = self.type_table;
                        type_table.get(field_ty).map(|t| t.kind.clone())
                    };

                    match field_kind {
                        Some(crate::tast::TypeKind::Int) => IrType::I32,
                        Some(crate::tast::TypeKind::Float) => IrType::F64,
                        Some(crate::tast::TypeKind::Bool) => IrType::Bool,
                        _ => {
                            warn!(
                                "Unexpected field kind {:?} for primitive-returning function {}",
                                field_kind, runtime_func
                            );
                            self.convert_type(field_ty)
                        }
                    }
                } else {
                    self.convert_type(field_ty)
                };

                debug!(
                    "[lower_field_access] result_type for {} = {:?} (needs_out_param={}, has_return={})",
                    runtime_func,
                    result_type,
                    runtime_call.needs_out_param,
                    runtime_call.has_return
                );

                // Property getters take the object as their only parameter; opaque
                // stdlib objects (Array, String, ...) pass as Ptr(Void). A MIR
                // wrapper is a stdlib function the merge binds by name, so it
                // is a forward reference, not an extern.
                let param_types = vec![IrType::Ptr(Box::new(IrType::Void))];
                let runtime_func_id = if runtime_call.is_mir_wrapper {
                    self.register_stdlib_mir_forward_ref(
                        &runtime_func,
                        param_types,
                        result_type.clone(),
                    )
                } else {
                    self.get_or_register_extern_function(
                        &runtime_func,
                        param_types,
                        result_type.clone(),
                    )
                };

                let result_reg =
                    self.builder
                        .build_call_direct(runtime_func_id, vec![obj], result_type.clone());

                if let Some(reg) = result_reg {
                    if let Some(reg_type) = self.builder.get_register_type(reg) {
                        debug!(
                            "[lower_field_access] result_reg={}, register_type={:?}",
                            reg, reg_type
                        );
                    } else {
                        debug!(
                            "[lower_field_access] result_reg={} has no type in builder",
                            reg
                        );
                    }
                }

                return result_reg;
            } else {
                debug!(
                    "[lower_field_access] get_stdlib_runtime_info returned None for field='{}' ({:?}), receiver_ty={:?}",
                    field_name_debug, field, receiver_ty
                );
            }
        }

        // Property with a custom getter: SymbolId lookup first, then by name.
        let mut property_info_owned = if receiver_is_interface {
            self.interface_property_access(receiver_ty, field)
        } else {
            abstract_property
                .clone()
                .or_else(|| self.property_access_map.get(&field).cloned())
        };
        // An anonymous object's field is its own, and a built-in (Array,
        // String, Map) has no user properties: a same-named property getter on
        // some class (`StringBuf.length`, `Vector.length`) must not answer
        // `{length: 0.5}.length` or an array's `length`.
        // Inside an abstract's own method `this` still carries the abstract
        // type; its underlying is what the field belongs to.
        let receiver_is_anon = {
            let mut ty = self.resolve_through_aliases(receiver_ty);
            for _ in 0..2 {
                match self.type_table.get(ty).map(|t| &t.kind) {
                    Some(TypeKind::Abstract {
                        underlying: Some(u),
                        ..
                    }) => ty = self.resolve_through_aliases(*u),
                    _ => break,
                }
            }
            matches!(
                self.type_table.get(ty).map(|t| &t.kind),
                Some(
                    TypeKind::Anonymous { .. }
                        | TypeKind::Array { .. }
                        | TypeKind::String
                        | TypeKind::Map { .. }
                )
            )
        };
        // Structural fields do not inherit accessors from same-named class fields.
        if receiver_is_anon && abstract_property.is_none() {
            property_info_owned = None;
        }
        if property_info_owned.is_none() && !receiver_is_anon && !receiver_is_interface {
            // Name-based fallback: SymbolIds may differ between import and user modules.
            // Prefer entries with `Method(...)` getters over `Default` — orphan entries
            // from prior BLADE cache loads (with empty class_name and Default getter)
            // can shadow the real definition when iteration order surfaces them first.
            if let Some(field_name) = self.symbol_table.get_symbol(field).map(|s| s.name) {
                // Keep the name-based match from crossing class boundaries: a
                // candidate whose owner class is known to differ from the receiver's
                // belongs to an unrelated class. Owner from `field_class_names`
                // (forwarded from imports); both unknown falls through to the
                // ambiguity check below — a UNIQUE getter target may still
                // dispatch, but multiple distinct targets with unconfirmed
                // ownership is a guess and hard-fails (E0802).
                let receiver_class_name = self.receiver_type_class_name(receiver_ty);

                let mut method_matches: Vec<(Option<String>, crate::tast::PropertyAccessInfo)> =
                    Vec::new();
                let mut default_match: Option<crate::tast::PropertyAccessInfo> = None;
                for (sym_id, info) in &self.property_access_map {
                    let sym_name = match self.symbol_table.get_symbol(*sym_id) {
                        Some(s) => s.name,
                        None => continue,
                    };
                    if sym_name != field_name {
                        continue;
                    }
                    // With the receiver's class known, only a property confirmed
                    // to be its own answers; one of unknown owner is a guess.
                    if let Some(recv) = receiver_class_name.as_ref() {
                        match self.field_class_names.get(sym_id) {
                            Some(owner) if Self::class_names_match(owner, recv) => {}
                            _ => continue,
                        }
                    }
                    match info.getter {
                        crate::tast::PropertyAccessor::Method(_) => {
                            method_matches
                                .push((self.field_class_names.get(sym_id).cloned(), info.clone()));
                        }
                        _ => {
                            if default_match.is_none() {
                                default_match = Some(info.clone());
                            }
                        }
                    }
                }
                // A candidate whose owner is confirmed to be the receiver's class
                // beats unconfirmed ones.
                if let Some(recv) = receiver_class_name.as_ref() {
                    let confirmed: Vec<_> = method_matches
                        .iter()
                        .filter(|(owner, _)| {
                            owner
                                .as_ref()
                                .is_some_and(|o| Self::class_names_match(o, recv))
                        })
                        .cloned()
                        .collect();
                    if !confirmed.is_empty() {
                        method_matches = confirmed;
                    }
                }
                // Same getter method name = same target; only distinct targets
                // are ambiguous.
                let mut getter_names: Vec<_> = method_matches
                    .iter()
                    .filter_map(|(_, info)| match &info.getter {
                        crate::tast::PropertyAccessor::Method(g) => Some(*g),
                        _ => None,
                    })
                    .collect();
                getter_names.sort_unstable();
                getter_names.dedup();
                if getter_names.len() > 1 {
                    let field_str = self
                        .string_interner
                        .get(field_name)
                        .unwrap_or("<unknown>")
                        .to_string();
                    let owners = method_matches
                        .iter()
                        .map(|(owner, _)| owner.as_deref().unwrap_or("<unknown class>"))
                        .collect::<Vec<_>>()
                        .join(", ");
                    let loc = self
                        .symbol_table
                        .get_symbol(field)
                        .map(|s| s.definition_location)
                        .unwrap_or(SourceLocation::unknown());
                    self.add_error(
                        &format!(
                            "E0802: ambiguous property access: `{}` matches getters on multiple classes ({}) and the receiver's class could not be confirmed. Annotate the receiver's type",
                            field_str, owners
                        ),
                        loc,
                    );
                    return None;
                }
                property_info_owned = method_matches
                    .into_iter()
                    .next()
                    .map(|(_, info)| info)
                    .or(default_match);
            }
        }
        if let Some(property_info) = property_info_owned
            .as_ref()
            .filter(|_| !self.bypass_accessors)
        {
            match &property_info.getter {
                // The guard keeps `this.p` inside `p`'s own getter on the
                // backing slot, where calling the getter would re-enter the
                // function being lowered.
                crate::tast::PropertyAccessor::Method(getter_method_name)
                    if receiver_is_super
                        || !self.is_inside_own_accessor(obj, *getter_method_name) =>
                {
                    if receiver_is_interface {
                        return self.call_interface_accessor(
                            interface_receiver,
                            receiver_ty,
                            *getter_method_name,
                            None,
                            self.convert_type(field_ty),
                        );
                    }
                    // The receiver's own class first. The scans below match on the
                    // BARE method name across every module in the session, and
                    // `get_length` is declared by several stdlib classes — the
                    // first one iteration reaches wins and is called with this
                    // receiver, reading another class's layout (`StringBuf.length`
                    // came back as `haxe.io.BytesBuffer`'s buffer capacity). Only
                    // fall back to the bare-name scan when the receiver's class is
                    // unresolvable, which is where those scans earn their keep.
                    let getter_func_id = self
                        .resolve_method_function_id(receiver_ty, *getter_method_name)
                        // An abstract's getter is the abstract's own method: a
                        // by-name scan would hand `rest.length` another class's.
                        .or_else(|| {
                            let abstract_sym = match self
                                .type_table
                                .get(self.resolve_through_aliases(receiver_ty))
                                .map(|t| &t.kind)
                            {
                                Some(TypeKind::Abstract { symbol_id, .. }) => Some(*symbol_id),
                                _ => None,
                            }?;
                            let method = self
                                .resolve_class_method_symbol(abstract_sym, *getter_method_name)?;
                            self.resolve_function_id_with_qualified_fallback(method)
                        });
                    // An extern class's accessor is a runtime function of its
                    // own (`sys.thread.Tls.get_value`), so it has no function
                    // id here, and the scans below would find another class's
                    // accessor of that name.
                    if getter_func_id.is_none() {
                        let result_type = self.convert_type(field_ty);
                        if let Some(result) = self.try_property_call_via_stdlib(
                            receiver_ty,
                            *getter_method_name,
                            vec![obj],
                            result_type,
                        ) {
                            return Some(result);
                        }
                    }
                    let getter_func_id = getter_func_id
                        .or_else(|| {
                            self.function_map
                                .iter()
                                .find(|(sym_id, _)| {
                                    if let Some(symbol) = self.symbol_table.get_symbol(**sym_id) {
                                        symbol.name == *getter_method_name
                                    } else {
                                        false
                                    }
                                })
                                .map(|(_, func_id)| *func_id)
                        })
                        .or_else(|| {
                            self.external_function_map
                                .iter()
                                .find(|(sym_id, _)| {
                                    if let Some(symbol) = self.symbol_table.get_symbol(**sym_id) {
                                        symbol.name == *getter_method_name
                                    } else {
                                        false
                                    }
                                })
                                .map(|(_, func_id)| *func_id)
                        });

                    if let Some(func_id) = getter_func_id {
                        // Determine the result type: check the function signature first,
                        // then try the definition-site field symbol (from property_access_map),
                        // finally fall back to the expression-level field_ty.
                        let result_type = self
                            .builder
                            .module
                            .functions
                            .get(&func_id)
                            .map(|f| f.signature.return_type.clone())
                            .unwrap_or_else(|| {
                                // Function not in module (forward ref from import).
                                // The access-site field symbol may have unresolved type.
                                // Try the definition-site symbol from property_access_map
                                // which was populated from the defining module.
                                // The access-site type wins when it resolved; the
                                // by-name scan can land on any same-named property.
                                let site_resolved = field_ty != TypeId::invalid()
                                    && !matches!(
                                        self.type_table.get(field_ty).map(|t| &t.kind),
                                        Some(
                                            TypeKind::Unknown
                                                | TypeKind::Error
                                                | TypeKind::Placeholder { .. }
                                        )
                                    );
                                let def_sym_type = (!site_resolved)
                                    .then(|| {
                                        self.property_access_map.iter().find_map(|(def_sym, _)| {
                                            let sym = self.symbol_table.get_symbol(*def_sym)?;
                                            let name = self.symbol_table.get_symbol(field)?.name;
                                            if sym.name == name && sym.type_id.as_raw() != u32::MAX
                                            {
                                                Some(sym.type_id)
                                            } else {
                                                None
                                            }
                                        })
                                    })
                                    .flatten();
                                let ty = def_sym_type.unwrap_or(field_ty);
                                self.convert_type(ty)
                            });
                        // An instance getter takes `this`; one that takes
                        // nothing is a static's, named through an instance.
                        let is_static = self
                            .builder
                            .module
                            .functions
                            .get(&func_id)
                            .is_some_and(|f| f.signature.parameters.is_empty());
                        if is_static {
                            return self.builder.build_call_direct(
                                func_id,
                                Vec::new(),
                                result_type,
                            );
                        }
                        return self.call_instance_accessor(
                            receiver_ty,
                            *getter_method_name,
                            func_id,
                            vec![obj],
                            result_type,
                            receiver_is_super,
                        );
                    }

                    // Getter not found — fall through to other paths (stdlib dispatch, GEP, etc.)
                }
                crate::tast::PropertyAccessor::Null | crate::tast::PropertyAccessor::Never => {
                    self.add_error(
                        "Cannot read from write-only property (Null or Never getter)",
                        SourceLocation::unknown(),
                    );
                    return None;
                }
                crate::tast::PropertyAccessor::Default | crate::tast::PropertyAccessor::Dynamic => {
                    // Fall through to direct field access
                }
                crate::tast::PropertyAccessor::Method(_) => {
                    // An `@:isVar` property read from inside its own getter:
                    // fall through to a direct read of the backing slot.
                }
            }
        }

        // Interfaces carry an object pointer followed by method slots, not
        // the implementing class's field layout. Resolve the physical field
        // against that object's RTTI, which also handles inherited fields and
        // differing numeric storage types across implementations.
        if receiver_is_interface {
            let field_ty = self.resolve_through_aliases(field_ty);
            let field_ty = if matches!(
                self.type_table.get(field_ty).map(|t| &t.kind),
                None | Some(TypeKind::Dynamic | TypeKind::Placeholder { .. })
            ) {
                self.symbol_table
                    .get_symbol(field)
                    .map(|s| s.type_id)
                    .unwrap_or(field_ty)
            } else {
                field_ty
            };
            let value = self.raw_anon_reflect_field_read(obj, field, field_ty)?;
            if matches!(
                self.type_table.get(field_ty).map(|t| &t.kind),
                Some(TypeKind::Enum { .. })
            ) {
                // Both enum discriminants and boxed-enum addresses occupy i64
                // class slots. RTTI boxes that slot as Int in either case.
                let unbox = self.get_or_register_extern_function(
                    "haxe_unbox_int_ptr",
                    vec![IrType::Ptr(Box::new(IrType::U8))],
                    IrType::I64,
                );
                return self
                    .builder
                    .build_call_direct(unbox, vec![value], IrType::I64);
            }
            if matches!(
                self.type_table.get(field_ty).map(|t| &t.kind),
                Some(
                    TypeKind::Class { .. }
                        | TypeKind::Array { .. }
                        | TypeKind::Anonymous { .. }
                        | TypeKind::Interface { .. }
                        | TypeKind::Map { .. }
                        | TypeKind::Function { .. }
                )
            ) {
                let ptr_ty = IrType::Ptr(Box::new(IrType::U8));
                let unbox = self.get_or_register_extern_function(
                    "haxe_unbox_reference_ptr",
                    vec![ptr_ty.clone()],
                    ptr_ty.clone(),
                );
                return self.builder.build_call_direct(unbox, vec![value], ptr_ty);
            }
            let actual = self.builder.get_register_type(value)?;
            let expected = self.convert_type(field_ty);
            return if actual == IrType::I64 && expected == IrType::I32 {
                self.builder.build_cast(value, actual, expected)
            } else {
                Some(value)
            };
        }

        // An anonymous receiver (or a typedef alias to one) reads through
        // rayzor_anon_get_field_by_index.
        {
            let mut resolved_receiver_ty = self.resolve_storage_type(receiver_ty);
            let type_table = self.type_table;
            let mut is_anon = matches!(
                type_table.get(resolved_receiver_ty).map(|t| &t.kind),
                Some(TypeKind::Anonymous { .. })
            );
            // Cross-module, a structural typedef return can decay to a synthetic
            // Class carrying the typedef's qualified name instead of resolving to
            // its Anonymous target; no Placeholder is involved, so
            // `resolve_through_aliases` never sees it. Detect that shape (a Class
            // with no fields of its own) and recover the target from a same-named
            // TypeAlias whose target is Anonymous.
            if !is_anon {
                if let Some(TypeKind::Class { symbol_id, .. }) =
                    type_table.get(resolved_receiver_ty).map(|t| &t.kind)
                {
                    let has_own_fields = self
                        .field_index_map
                        .values()
                        .any(|(cty, _)| *cty == resolved_receiver_ty);
                    if !has_own_fields {
                        if let Some(qname) =
                            self.symbol_table.get_symbol(*symbol_id).and_then(|s| {
                                s.qualified_name.and_then(|n| self.string_interner.get(n))
                            })
                        {
                            if let Some(anon_target) =
                                self.find_typedef_anonymous_target_by_name(qname)
                            {
                                resolved_receiver_ty = anon_target;
                                is_anon = true;
                            }
                        }
                    }
                }
            }
            if is_anon {
                let field_name = self
                    .symbol_table
                    .get_symbol(field)
                    .and_then(|s| self.string_interner.get(s.name))
                    .map(|s| s.to_string());

                if let Some(field_name) = field_name {
                    // Anonymous fields are addressed by their name-sorted position;
                    // take the declared type, not the possibly-Dynamic expr type.
                    let sorted_result = if let Some(ty_info) = type_table.get(resolved_receiver_ty)
                    {
                        if let TypeKind::Anonymous {
                            fields: anon_fields,
                        } = &ty_info.kind
                        {
                            let mut named_fields: Vec<(String, TypeId)> = anon_fields
                                .iter()
                                .filter_map(|f| {
                                    self.string_interner
                                        .get(f.name)
                                        .map(|s| (s.to_string(), f.type_id))
                                })
                                .collect();
                            named_fields.sort_by(|a, b| a.0.cmp(&b.0));
                            named_fields
                                .iter()
                                .enumerate()
                                .find(|(_, (n, _))| *n == field_name)
                                .map(|(idx, (_, ty))| (idx, *ty))
                        } else {
                            None
                        }
                    } else {
                        None
                    };

                    // A function-typed member (optional or not) is read by name:
                    // a class instance under the structural type has a method
                    // there, not a slot, and an optional one may be absent.
                    let function_member = |ty: TypeId| match type_table.get(ty).map(|t| &t.kind) {
                        Some(TypeKind::Function { .. }) => true,
                        Some(TypeKind::Optional { inner_type }) => matches!(
                            type_table.get(*inner_type).map(|t| &t.kind),
                            Some(TypeKind::Function { .. })
                        ),
                        _ => false,
                    };
                    if let Some((_, member_ty)) = sorted_result
                        && function_member(member_ty)
                    {
                        let dynamic_ty = type_table.dynamic_type();
                        let member = self.raw_anon_reflect_field_read(obj, field, dynamic_ty)?;
                        let ptr_u8 = IrType::Ptr(Box::new(IrType::U8));
                        let unwrap = self.get_or_register_extern_function(
                            "haxe_unbox_if_tag",
                            vec![ptr_u8.clone(), IrType::U32],
                            ptr_u8.clone(),
                        );
                        let function_tag = self.builder.build_const(IrValue::U32(u32::MAX - 1))?;
                        let closure = self.builder.build_call_direct(
                            unwrap,
                            vec![member, function_tag],
                            ptr_u8.clone(),
                        )?;
                        let to = self.convert_type(member_ty);
                        return self.builder.build_bitcast(closure, to);
                    }
                    if let Some((sorted_idx, actual_field_ty)) = sorted_result {
                        let raw_val = self.structural_field_get(
                            obj,
                            resolved_receiver_ty,
                            sorted_idx,
                            &field_name,
                        )?;

                        // Coerce with the struct's field type; the expression-level
                        // type may be Dynamic.
                        let stored_ty = self.abstract_field_storage(actual_field_ty);
                        if self
                            .resolve_enum_symbol(stored_ty)
                            .is_some_and(|symbol| self.enum_is_boxed(symbol))
                        {
                            let value = self.unbox_generic_value(raw_val, stored_ty)?;
                            return self
                                .builder
                                .build_bitcast(value, self.convert_type_arg(actual_field_ty));
                        }
                        // Structural assignment can leave a boxed String in a
                        // field declared String or Null<String> by the reader.
                        let mut string_ty = self.resolve_through_aliases(actual_field_ty);
                        if let Some(TypeKind::Optional { inner_type }) =
                            self.type_table.get(string_ty).map(|ty| &ty.kind)
                        {
                            string_ty = self.resolve_through_aliases(*inner_type);
                        }
                        if matches!(
                            self.type_table.get(string_ty).map(|ty| &ty.kind),
                            Some(TypeKind::String)
                        ) {
                            let ptr = IrType::Ptr(Box::new(IrType::U8));
                            let raw = self.builder.build_bitcast(raw_val, ptr.clone())?;
                            let tag = self.builder.build_const(IrValue::U32(5))?;
                            let unbox = self.get_or_register_extern_function(
                                "haxe_unbox_if_tag",
                                vec![ptr.clone(), IrType::U32],
                                ptr,
                            );
                            let value = self.builder.build_call_direct(
                                unbox,
                                vec![raw, tag],
                                IrType::String,
                            )?;
                            return Some(value);
                        }
                        return self.coerce_from_i64(raw_val, actual_field_ty);
                    }
                }
            }
        }

        // The passed-in field_ty may be Dynamic when the TAST could not resolve
        // the field (e.g. forward-referenced classes in the same file), so also
        // capture the declared type from the symbol table.
        let (class_type_id, field_index, actual_field_ty) = match self
            .field_index_map
            .get(&field)
            .copied()
        {
            Some((class_ty, idx)) => {
                // SymbolIds come from a global monotonic counter, so an imported
                // receiver's field id can alias another field_index_map entry —
                // a different class, or a different field of the same class — and
                // GEP the wrong offset. The name + receiver-type probe is the
                // authoritative slot (field name, disambiguated by the stable
                // receiver type), so prefer its unique result and keep the
                // SymbolId fast path only when the probe is None/Ambiguous (e.g.
                // inherited fields it cannot attribute to the receiver's own
                // class). The probe never emits E0803.
                let mut chosen = (class_ty, idx);
                let mut probe_tag = "no-name";
                if let Some(fname) = self.symbol_table.get_symbol(field).map(|s| s.name) {
                    match self.resolve_field_index_candidates(fname, receiver_ty) {
                        FieldIndexResolution::Unique(nct, nidx) => {
                            chosen = (nct, nidx);
                            probe_tag = "unique";
                        }
                        FieldIndexResolution::Ambiguous(_) => probe_tag = "ambiguous",
                        FieldIndexResolution::None => probe_tag = "none",
                    }
                }
                if std::env::var("RAYZOR_FIELD_DEBUG").is_ok() {
                    let fname = self
                        .symbol_table
                        .get_symbol(field)
                        .and_then(|si| self.string_interner.get(si.name))
                        .unwrap_or("?");
                    if fname == "finishReason" {
                        let recv_kind = {
                            let tt = self.type_table;
                            format!("{:?}", tt.get(receiver_ty).map(|t| &t.kind))
                        };
                        eprintln!(
                            "[FLD] {} sym={:?} direct=({:?},{}) probe={} chosen=({:?},{}) recv={:?} {}",
                            fname,
                            field,
                            class_ty,
                            idx,
                            probe_tag,
                            chosen.0,
                            chosen.1,
                            receiver_ty,
                            &recv_kind[..recv_kind.len().min(90)]
                        );
                    }
                }
                let sym_type = if chosen == (class_ty, idx) {
                    self.symbol_table
                        .get_symbol(field)
                        .map(|s| s.type_id)
                        .unwrap_or(field_ty)
                } else {
                    self.slot_field_type(chosen, field, field_ty)
                };
                (chosen.0, chosen.1, sym_type)
            }
            None => {
                // The same field carries different SymbolIds in different scopes,
                // so fall back to a name lookup.
                let field_name = self
                    .symbol_table
                    .get_symbol(field)
                    .map(|s| s.name)
                    .or_else(|| None)?;

                let field_name_str = self.string_interner.get(field_name).unwrap_or("<unknown>");

                // Disambiguates by receiver type when several classes share a field
                // name (StringBuf.length vs List.length).
                let found_result = self
                    .resolve_field_index_by_name(field_name, receiver_ty)
                    .map(|(class_ty, idx)| {
                        (
                            class_ty,
                            idx,
                            self.slot_field_type((class_ty, idx), field, field_ty),
                        )
                    });

                // Derive-trait returns (e.g. clone()) leave the receiver's HIR type
                // Dynamic but set a class hint on the register.
                let found_result = found_result.or_else(|| {
                    let class_hint = self.class_hint(obj)?;
                    for (sym_id, fields) in &self.class_instance_fields {
                        let sym_name = self
                            .symbol_table
                            .get_symbol(*sym_id)
                            .and_then(|s| self.string_interner.get(s.name));
                        if sym_name == Some(class_hint.as_str()) {
                            for &(f_sym, f_type, gep_idx) in fields {
                                let f_name = self
                                    .symbol_table
                                    .get_symbol(f_sym)
                                    .and_then(|s| self.string_interner.get(s.name));
                                if f_name == Some(field_name_str) {
                                    return Some((receiver_ty, gep_idx, f_type));
                                }
                            }
                        }
                    }
                    None
                });

                let found_result = found_result.or_else(|| {
                    let class_sym = match self.type_table.get(receiver_ty).map(|ti| &ti.kind) {
                        Some(TypeKind::Class { symbol_id, .. }) => *symbol_id,
                        _ => return None,
                    };
                    let sym = self.symbol_table.get_symbol(class_sym)?;
                    // Qualified name first (exact, collision-proof); bare name
                    // second (routes through the alias map, which refuses
                    // ambiguous bare names rather than guessing).
                    let gep_idx = sym
                        .qualified_name
                        .and_then(|q| self.string_interner.get(q))
                        .and_then(|qn| lookup_class_field_gep(qn, field_name_str))
                        .or_else(|| {
                            self.string_interner
                                .get(sym.name)
                                .and_then(|cn| lookup_class_field_gep(cn, field_name_str))
                        })?;
                    Some((receiver_ty, gep_idx, field_ty))
                });

                match found_result {
                    Some(result) => result,
                    None => {
                        // Typedef anonymous-struct fields are accessed with freshly
                        // created symbols at the access site, and receiver_ty may be
                        // the typedef's TypeId or its aliased anonymous struct, so
                        // all registered typedefs are searched as well.
                        let mut typedef_lookup = self
                            .typedef_field_map
                            .get(&(receiver_ty, field_name))
                            .copied();

                        if typedef_lookup.is_none() {
                            for ((typedef_ty, fname), &idx) in &self.typedef_field_map {
                                if *fname == field_name {
                                    typedef_lookup = Some(idx);
                                    return Some(self.lower_typedef_field_access(
                                        obj,
                                        *typedef_ty,
                                        idx,
                                        field_ty,
                                    )?);
                                }
                            }
                        }

                        if let Some(typedef_field_idx) = typedef_lookup {
                            (receiver_ty, typedef_field_idx, field_ty)
                        } else {
                            // Last resort for cross-module typedef access, where the
                            // typedef was registered in a different HIR→MIR pass:
                            // find any anonymous struct carrying this field name.
                            let type_table = self.type_table;

                            let field_name_str = self
                                .string_interner
                                .get(field_name)
                                .map(|s| s.to_string())
                                .unwrap_or_default();

                            let mut found_field = None;
                            for (type_id, type_info) in type_table.iter() {
                                if let TypeKind::Anonymous { fields } = &type_info.kind {
                                    for (idx, anon_field) in fields.iter().enumerate() {
                                        let anon_field_name = self
                                            .string_interner
                                            .get(anon_field.name)
                                            .map(|s| s.to_string())
                                            .unwrap_or_default();
                                        if anon_field_name == field_name_str {
                                            found_field = Some((type_id, idx as u32));
                                            break;
                                        }
                                    }
                                    if found_field.is_some() {
                                        break;
                                    }
                                }
                            }

                            if let Some((found_type_id, field_idx)) = found_field {
                                let actual_field_ty = {
                                    let type_table = self.type_table;
                                    if let Some(type_info) = type_table.get(found_type_id) {
                                        if let TypeKind::Anonymous { fields } = &type_info.kind {
                                            if let Some(field) = fields.get(field_idx as usize) {
                                                field.type_id
                                            } else {
                                                field_ty
                                            }
                                        } else {
                                            field_ty
                                        }
                                    } else {
                                        field_ty
                                    }
                                };
                                return Some(self.lower_typedef_field_access(
                                    obj,
                                    receiver_ty,
                                    field_idx,
                                    actual_field_ty,
                                )?);
                            }

                            // Check if this is actually a static field accessed as instance field
                            let global_lookup =
                                self.global_symbol_map.get(&field).copied().or_else(|| {
                                    self.builder
                                        .module
                                        .globals
                                        .values()
                                        .find(|g| g.name.ends_with(&format!(".{}", field_name_str)))
                                        .map(|g| g.id)
                                });
                            if let Some(global_id) = global_lookup {
                                let global_type = self.global_type_of(global_id);
                                return self.builder.build_load_global(global_id, global_type);
                            }

                            // A property of an abstract with no slot of its own
                            // reads through its getter method.
                            if let Some(result) =
                                self.read_abstract_property(obj, field, receiver_ty, field_ty)
                            {
                                return Some(result);
                            }

                            if std::env::var_os("RAYZOR_E0100_DEBUG").is_some() {
                                let recv_kind = self
                                    .type_table
                                    .get(receiver_ty)
                                    .map(|ti| format!("{:?}", ti.kind));
                                eprintln!(
                                    "[E0100] field='{}' sym={:?} receiver_ty={:?} kind={:?}",
                                    field_name_str, field, receiver_ty, recv_kind
                                );
                                let class_sym =
                                    match self.type_table.get(receiver_ty).map(|ti| &ti.kind) {
                                        Some(TypeKind::Class { symbol_id, .. }) => Some(*symbol_id),
                                        _ => None,
                                    };
                                let class_name = class_sym.and_then(|cs| {
                                    self.symbol_table
                                        .get_symbol(cs)
                                        .and_then(|s| self.string_interner.get(s.name))
                                });
                                let by_id = class_sym
                                    .map(|cs| self.class_instance_fields.contains_key(&cs))
                                    .unwrap_or(false);
                                let by_name = class_name
                                    .map(|cn| {
                                        self.class_instance_fields.keys().any(|k| {
                                            self.symbol_table
                                                .get_symbol(*k)
                                                .and_then(|s| self.string_interner.get(s.name))
                                                == Some(cn)
                                        })
                                    })
                                    .unwrap_or(false);
                                if let Ok(reg) = class_field_layouts().lock() {
                                    let mut keys: Vec<&String> = reg.keys().collect();
                                    keys.sort();
                                    eprintln!(
                                        "[E0100]   GLOBAL registry: {} classes, has_this={}, keys={:?}",
                                        reg.len(),
                                        class_name.map(|c| reg.contains_key(c)).unwrap_or(false),
                                        keys.iter().take(12).collect::<Vec<_>>()
                                    );
                                }
                                eprintln!(
                                    "[E0100]   class_name={:?} in_cif_by_id={} in_cif_by_name={} cif_len={} type_meta_calls={} cur_fn={:?}",
                                    class_name,
                                    by_id,
                                    by_name,
                                    self.class_instance_fields.len(),
                                    self.dbg_type_meta_calls,
                                    self.builder.current_function
                                );
                            }
                            self.add_error(
                                &format!(
                                    "Cannot access field '{}': class not registered or field does not exist",
                                    field_name_str,
                                ),
                                SourceLocation::unknown(),
                            );
                            return None;
                        }
                    }
                }
            }
        };

        // Use the declared type from the class metadata; the expression-level
        // field_ty may be Dynamic.
        let field_ir_ty = self.convert_type(actual_field_ty);

        // Type-erased fields are stored as I64 whatever the concrete type, so a
        // TypeParameter field uses an I64 GEP stride.
        let field_is_type_param = {
            let declared_type_id = self.symbol_table.get_symbol(field).map(|s| s.type_id);
            if let Some(decl_id) = declared_type_id {
                let type_table = self.type_table;
                type_table.get(decl_id).map_or(false, |ti| {
                    matches!(ti.kind, crate::tast::TypeKind::TypeParameter { .. })
                })
            } else {
                false
            }
        };
        let gep_element_ty = if field_is_type_param {
            IrType::I64
        } else {
            field_ir_ty.clone()
        };

        // @:cstruct addresses fields by byte offset (PtrAdd), not index-based GEP.
        let cstruct_type = if self.is_cstruct_class(class_type_id) {
            Some(class_type_id)
        } else if self.is_cstruct_class(receiver_ty) {
            Some(receiver_ty)
        } else {
            None
        };
        if let Some(cstruct_ty) = cstruct_type {
            if let Some(layout) = self.get_or_compute_cstruct_layout(cstruct_ty) {
                if let Some(field_layout) = layout.fields.iter().find(|f| f.symbol_id == field) {
                    let offset_const = self
                        .builder
                        .build_const(IrValue::I64(field_layout.byte_offset as i64))?;
                    let byte_ptr_ty = IrType::Ptr(Box::new(IrType::U8));
                    let field_ptr = self.builder.build_ptr_add(obj, offset_const, byte_ptr_ty)?;
                    let field_value = self.builder.build_load(field_ptr, field_ir_ty.clone())?;
                    self.builder.set_register_type(field_value, field_ir_ty);
                    return Some(field_value);
                }
                // Field not found by symbol_id — try by name
                let field_name = self.symbol_table.get_symbol(field).map(|s| s.name);
                if let Some(fname) = field_name {
                    let fname_str = self.string_interner.get(fname).unwrap_or("");
                    if let Some(field_layout) = layout.fields.iter().find(|f| f.name == fname_str) {
                        let offset_const = self
                            .builder
                            .build_const(IrValue::I64(field_layout.byte_offset as i64))?;
                        let byte_ptr_ty = IrType::Ptr(Box::new(IrType::U8));
                        let field_ptr =
                            self.builder.build_ptr_add(obj, offset_const, byte_ptr_ty)?;
                        let field_value =
                            self.builder.build_load(field_ptr, field_ir_ty.clone())?;
                        self.builder.set_register_type(field_value, field_ir_ty);
                        return Some(field_value);
                    }
                }
            }
        }

        // @:gpuStruct: byte-offset PtrAdd with f32→f64 promotion on read
        let gpu_struct_type = if self.is_gpu_struct_class(class_type_id) {
            Some(class_type_id)
        } else if self.is_gpu_struct_class(receiver_ty) {
            Some(receiver_ty)
        } else {
            None
        };
        if let Some(gpu_ty) = gpu_struct_type {
            if let Some(layout) = self.get_or_compute_gpu_struct_layout(gpu_ty) {
                let find_field = |layout: &GpuStructLayout| -> Option<GpuStructFieldLayout> {
                    layout
                        .fields
                        .iter()
                        .find(|f| f.symbol_id == field)
                        .cloned()
                        .or_else(|| {
                            let fname = self
                                .symbol_table
                                .get_symbol(field)
                                .and_then(|s| self.string_interner.get(s.name));
                            fname.and_then(|n| layout.fields.iter().find(|f| f.name == n).cloned())
                        })
                };
                if let Some(fl) = find_field(&layout) {
                    let offset_const = self
                        .builder
                        .build_const(IrValue::I64(fl.byte_offset as i64))?;
                    let byte_ptr_ty = IrType::Ptr(Box::new(IrType::U8));
                    let field_ptr = self.builder.build_ptr_add(obj, offset_const, byte_ptr_ty)?;
                    let raw_value = self.builder.build_load(field_ptr, fl.ir_type.clone())?;
                    // Promote f32→f64 so Haxe Float semantics work on CPU
                    let promoted = if fl.ir_type == IrType::F32 {
                        let cast = self.builder.build_cast(raw_value, IrType::F32, IrType::F64);
                        cast.unwrap_or(raw_value)
                    } else if fl.ir_type == IrType::I32 && field_ir_ty == IrType::I64 {
                        let cast = self.builder.build_cast(raw_value, IrType::I32, IrType::I64);
                        cast.unwrap_or(raw_value)
                    } else {
                        raw_value
                    };
                    self.builder.set_register_type(promoted, field_ir_ty);
                    return Some(promoted);
                }
            }
        }

        let index_const = self.builder.build_const(IrValue::I32(field_index as i32))?;

        let field_ptr = self
            .builder
            .build_gep(obj, vec![index_const], gep_element_ty.clone())?;

        let field_value = self.builder.build_load(field_ptr, gep_element_ty.clone())?;

        // An erased type param loads as I64 and must be coerced to the caller's
        // concrete type. field_ir_ty is I64 for every type param, so only the
        // resolved field_ty says whether coercion is needed.
        let expected_ir_ty = self.convert_type(field_ty);
        if field_is_type_param && expected_ir_ty != IrType::I64 {
            if let Some(value) = self.erased_field_word(field_value, &expected_ir_ty) {
                return Some(value);
            }
            let coerced = self.coerce_from_i64(field_value, field_ty)?;
            self.builder.set_register_type(coerced, expected_ir_ty);
            return Some(coerced);
        }

        // Inside the generic body the word enters a T register, which
        // specialization decodes.
        if field_is_type_param
            && let Some(value) = self.erased_value_as_type_var(field_value, field_ty)
        {
            return Some(value);
        }

        // Later instructions (e.g. Cmp) read the register type.
        self.builder.set_register_type(field_value, field_ir_ty);

        Some(field_value)
    }

    pub(crate) fn lower_index_access(&mut self, obj: IrId, idx: IrId, ty: TypeId) -> Option<IrId> {
        // The slot kind follows the element's own type, not an alias of it.
        let ty = self.resolve_through_aliases(ty);
        // The element address is computed inline rather than through an
        // `haxe_array_get_ptr` call: a non-inlinable call per element is an
        // optimization barrier that blocks bounds-check hoisting and loop
        // vectorization (a `for (x in a) s += x` reduction cannot become a SIMD
        // addv, and on wasm it is a host-import boundary). HaxeArray is #[repr(C)]
        // { ptr@0, len@8, cap@16, elem_size@24 } with uniform 8-byte element slots,
        // so the address is `*(arr.ptr) + idx*8` — the same i64-slot GEP used for
        // object fields (build_gep with IrType::I64 scales the index by 8), and
        // `obj` is the struct pointer whose first field is the data buffer.
        //
        // An index outside `len` reads as null/0, as Haxe reads it. The check
        // is a branch, not a select on the address and on the value: those
        // put compare latency in front of every element load. BCE only runs
        // in the AOT/pipeline PassManager, not the JIT path.
        let ptr_u8 = IrType::Ptr(Box::new(IrType::U8));
        let idx64 = match self.builder.get_register_type(idx) {
            Some(IrType::I64) | Some(IrType::U64) => idx,
            // A `Null<Int>` index is its Int: null reads as 0.
            Some(IrType::NullInt) => self.null_int_to_ir(idx, &IrType::I64)?,
            Some(from) => self.builder.build_cast(idx, from, IrType::I64)?,
            None => idx,
        };
        // Header reads never fault (a null array reads as empty), so passes
        // may hoist them; a null array is reported on the out-of-bounds path.
        let len = self.builder.build_array_header(obj, ArrayField::Len)?;
        let in_bounds = self.builder.build_cmp(CompareOp::ULt, idx64, len)?;

        // Slots are always 8 bytes, so load the storage type and narrow after
        // (Int→I32, Bool). A `Null<Int>` slot holds the `NullInt` itself.
        let (load_type, target_type) = if self.is_null_int_type(ty) {
            (IrType::NullInt, IrType::NullInt)
        } else if self.convert_type(ty) == IrType::F32 {
            // A Single slot holds its Float bits.
            (IrType::F64, IrType::F32)
        } else {
            let type_table = self.type_table;
            match type_table.get(ty).map(|ti| &ti.kind) {
                Some(crate::tast::TypeKind::String) => {
                    let t = IrType::Ptr(Box::new(IrType::String));
                    (t.clone(), t)
                }
                Some(crate::tast::TypeKind::Float) => (IrType::F64, IrType::F64),
                Some(crate::tast::TypeKind::Int) => (IrType::I64, IrType::I32),
                Some(crate::tast::TypeKind::Bool) => (IrType::I64, IrType::Bool),
                // A Dynamic element is a box: the slot is its address.
                Some(crate::tast::TypeKind::Dynamic) => (IrType::I64, ptr_u8.clone()),
                Some(TypeKind::Optional { inner_type })
                    if matches!(
                        self.type_table.get(*inner_type).map(|ty| &ty.kind),
                        Some(TypeKind::Float | TypeKind::Bool)
                    ) =>
                {
                    (IrType::I64, ptr_u8.clone())
                }
                Some(crate::tast::TypeKind::Anonymous { .. }) => {
                    (IrType::I64, IrType::Ptr(Box::new(IrType::Void)))
                }
                _ => {
                    let t = IrType::I64;
                    (t.clone(), t)
                }
            }
        };
        let zero = match &load_type {
            IrType::NullInt => self.builder.build_null_int()?,
            IrType::F64 => self.builder.build_const(IrValue::F64(0.0))?,
            IrType::Ptr(_) => {
                let null = self.builder.build_const(IrValue::Null)?;
                self.builder.build_bitcast(null, load_type.clone())?
            }
            _ => self.builder.build_const(IrValue::I64(0))?,
        };
        let (tag, _) = self.array_element_descriptor(ty)?;
        let read_block = self.builder.create_block()?;
        let out_of_bounds = self.builder.create_block()?;
        let merge = self.builder.create_block()?;
        self.builder
            .build_cond_branch(in_bounds, read_block, out_of_bounds)?;

        self.builder.switch_to_block(out_of_bounds);
        self.build_null_array_check(obj)?;
        let oob_exit = self.builder.current_block()?;
        self.builder.build_branch(merge)?;

        self.builder.switch_to_block(read_block);
        let flags = self.builder.build_array_header(obj, ArrayField::Flags)?;
        let plain = self.array_is_plain(flags, Some(ty))?;
        let fast_block = self.builder.create_block()?;
        let slow_block = self.builder.create_block()?;
        self.builder
            .build_cond_branch(plain, fast_block, slow_block)?;
        self.builder.switch_to_block(fast_block);
        let data_ptr = self.builder.build_array_header(obj, ArrayField::Data)?;
        let elem_ptr = self.builder.build_gep(data_ptr, vec![idx64], IrType::I64)?;
        let loaded = self.builder.build_load(elem_ptr, load_type.clone())?;
        self.builder.build_branch(merge)?;

        self.builder.switch_to_block(slow_block);
        let getter = self.get_or_register_extern_function(
            "haxe_array_get_typed",
            vec![ptr_u8, IrType::I64, IrType::I32],
            IrType::I64,
        );
        let converted =
            self.builder
                .build_call_direct(getter, vec![obj, idx64, tag], IrType::I64)?;
        let converted = match &load_type {
            IrType::I64 => converted,
            IrType::F64 | IrType::Ptr(_) => {
                self.builder.build_bitcast(converted, load_type.clone())?
            }
            _ => self
                .builder
                .build_cast(converted, IrType::I64, load_type.clone())?,
        };
        self.builder.build_branch(merge)?;
        self.builder.switch_to_block(merge);
        let value = self.builder.build_phi(merge, load_type.clone())?;
        self.builder
            .add_phi_incoming(merge, value, fast_block, loaded)?;
        self.builder
            .add_phi_incoming(merge, value, slow_block, converted)?;
        self.builder
            .add_phi_incoming(merge, value, oob_exit, zero)?;

        let semantic_type = self.convert_type_or_type_var(ty, &self.current_type_param_names());
        if matches!(semantic_type, IrType::TypeVar(_)) {
            return self.builder.build_bitcast(value, semantic_type);
        }
        let value = if load_type != target_type {
            self.builder.build_cast(value, load_type, target_type)?
        } else {
            value
        };
        if self.array_element_is_boxed(self.resolve_storage_type(ty)) {
            self.boxed_value_regs.insert(value);
        }
        Some(value)
    }

    /// On a path that reached an array's out-of-bounds case: raise the
    /// null access when the array itself is null, as dereferencing it would.
    /// Leaves the builder in the block where the non-null case continues.
    pub(crate) fn build_null_array_check(&mut self, array: IrId) -> Option<()> {
        let null = self.builder.build_const(IrValue::I64(0))?;
        let is_null = self.builder.build_cmp(CompareOp::Eq, array, null)?;
        let null_block = self.builder.create_block()?;
        let rest = self.builder.create_block()?;
        self.builder.build_cond_branch(is_null, null_block, rest)?;
        self.builder.switch_to_block(null_block);
        let raise =
            self.get_or_register_extern_function("rayzor_null_access", vec![], IrType::Void);
        self.builder.build_call_direct(raise, vec![], IrType::Void);
        self.builder.build_branch(rest)?;
        self.builder.switch_to_block(rest);
        Some(())
    }

    pub(crate) fn lower_field_expr(&mut self, expr: &HirExpr) -> Option<IrId> {
        let HirExprKind::Field { object, field } = &expr.kind else {
            unreachable!("lower_field_expr on a non-Field expression")
        };
        // For an enum variant access (Color.Red) the object is an Enum type
        // symbol, not a value.
        if let HirExprKind::Variable { symbol, .. } = &object.kind {
            if let Some(sym) = self.symbol_table.get_symbol(*symbol) {
                use crate::tast::SymbolKind;
                if sym.kind == SymbolKind::Enum {
                    let enum_name = self.string_interner.get(sym.name).unwrap_or("<unknown>");
                    let field_sym = self.symbol_table.get_symbol(*field);
                    let field_name = field_sym
                        .and_then(|s| self.string_interner.get(s.name))
                        .unwrap_or("<unknown>");

                    if let Some(variants) = self.symbol_table.get_enum_variants(*symbol) {
                        for (idx, variant_id) in variants.iter().enumerate() {
                            let variant_sym = self.symbol_table.get_symbol(*variant_id);
                            let variant_name = variant_sym
                                .and_then(|s| self.string_interner.get(s.name))
                                .unwrap_or("<unknown>");
                            // Compare by name: the field symbol may differ from the
                            // variant symbol.
                            if *variant_id == *field || variant_name == field_name {
                                // A parameterized variant forces every variant boxed.
                                if self.enum_is_boxed(*symbol) {
                                    return self.build_boxed_enum_tag_only(*symbol, idx as i32);
                                }
                                return self.builder.build_const(IrValue::I64(idx as i64));
                            }
                        }
                    }
                    // Not a variant: fall through to regular field access.
                }
            }
        }

        debug!("[Field expression] About to lower object");
        let obj_reg = self.lower_expression(object)?;
        debug!(
            "[Field expression] Object lowered to reg={}, now calling lower_field_access",
            obj_reg
        );

        self.lower_field_expr_with_receiver(expr, obj_reg)
    }

    /// The rest of `lower_field_expr`, entered with the receiver already
    /// lowered. A read-modify-write on a field — `o.n++` — reads and writes
    /// through one evaluation of the receiver, so it lowers the receiver itself
    /// and hands the same register to both halves.
    pub(crate) fn lower_field_expr_with_receiver(
        &mut self,
        expr: &HirExpr,
        obj_reg: IrId,
    ) -> Option<IrId> {
        let HirExprKind::Field { object, field } = &expr.kind else {
            unreachable!("lower_field_expr_with_receiver on a non-Field expression")
        };

        // `Int64.high` / `.low` are the words of the native i64, whichever
        // path the property would otherwise take.
        if let Some(word) = self.int64_word_read(obj_reg, *field, object.ty) {
            return Some(word);
        }

        // @:move strict-move tracking: prepend a CheckLive guard if
        // the field's receiver register is a strict-move local. The
        // inner Variable arm may have already emitted one when the
        // object expression is a bare local; this covers paths that
        // bypass that arm (e.g. `this`-redirects, anon views).
        if self.strict_move_locals.contains(&obj_reg) {
            let loc = self.convert_source_location(&expr.source_location);
            let _ = self.builder.build_check_live(obj_reg, loc);
        }

        // A Class return type means the value was heap-allocated via malloc;
        // runtime/extern functions return primitives, strings or Dynamic instead.
        let is_owned_heap_value = matches!(
            &object.kind,
            HirExprKind::New { .. } | HirExprKind::Call { .. }
        ) && self.get_drop_behavior(object.ty) == DropBehavior::AutoDrop;

        // Only `new` expressions register as temporaries: a method call often
        // returns a reference to an existing object, and freeing that after the
        // field-access chain would corrupt the heap.
        let is_new_expr = matches!(&object.kind, HirExprKind::New { .. });
        if is_owned_heap_value && is_new_expr {
            self.temp_heap_values.push(obj_reg);
        }

        let receiver_ty = object.ty;

        // Structural subtyping: if object is a variable with an anon view,
        // redirect field access to the backing representation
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
                                    self.builder.build_const(IrValue::I64(*gep_idx as i64))?;
                                let field_ptr = self.builder.build_gep(
                                    obj_reg,
                                    vec![idx_const],
                                    field_ir_ty.clone(),
                                )?;
                                return Some(self.builder.build_load(field_ptr, field_ir_ty)?);
                            }
                        }
                        AnonBacking::WiderAnon { field_map, .. } => {
                            if let Some((_, src_idx, field_type_id)) =
                                field_map.iter().find(|(n, ..)| *n == field_name)
                            {
                                let anon_get_id = self.get_or_register_extern_function(
                                    "rayzor_anon_get_field_by_index",
                                    vec![IrType::Ptr(Box::new(IrType::U8)), IrType::I32],
                                    IrType::I64,
                                );
                                let idx_val =
                                    self.builder.build_const(IrValue::I32(*src_idx as i32))?;
                                let raw_val = self.builder.build_call_direct(
                                    anon_get_id,
                                    vec![obj_reg, idx_val],
                                    IrType::I64,
                                )?;
                                return self.coerce_from_i64(raw_val, *field_type_id);
                            }
                        }
                    }
                }
            }
        }

        // Raw anonymous object handle: use haxe_reflect_field directly
        // without haxe_unbox_reference_ptr (the handle is NOT a boxed DynamicValue*)
        if let HirExprKind::Variable {
            symbol: obj_sym, ..
        } = &object.kind
        {
            // Skip raw_anon path if variable has a class hint (e.g., from @:derive(Clone))
            if self.raw_anon_symbols.contains(obj_sym)
                && self.class_hint(obj_reg).is_none()
                && !self.monomorphized_var_types.contains_key(obj_sym)
            {
                return self.raw_anon_reflect_field_read(obj_reg, *field, expr.ty);
            }
        }

        // Recover an invalid receiver type (cross-module the typechecker
        // can leave a local unresolved, e.g. `var b = Bytes.ofString(s)`)
        // from the object variable's symbol type, then a class hint —
        // an unresolved receiver has no class handle for field dispatch.
        let receiver_ty = if receiver_ty == TypeId::invalid() {
            let from_symbol = if let HirExprKind::Variable { symbol, .. } = &object.kind {
                self.symbol_table
                    .get_symbol(*symbol)
                    .map(|s| s.type_id)
                    .filter(|t| *t != TypeId::invalid())
            } else {
                None
            };
            // Class name from either a register hint or the object
            // variable's tracked stdlib class (`monomorphized_var_types`,
            // set by `detect_stdlib_class_from_call` for factory results
            // like `Bytes.ofString`).
            let hint_name: Option<String> = self.class_hint(obj_reg).cloned().or_else(|| {
                if let HirExprKind::Variable { symbol, .. } = &object.kind {
                    self.monomorphized_var_types.get(symbol).cloned()
                } else {
                    None
                }
            });
            from_symbol
                .or_else(|| self.find_class_type_by_name(hint_name.as_deref()?))
                .unwrap_or(receiver_ty)
        } else {
            receiver_ty
        };

        // When receiver is Dynamic but has a class hint (e.g., from @:derive(Clone)),
        // resolve receiver_ty to the actual class type for correct GEP field access.
        let receiver_ty = {
            let is_dynamic = {
                let type_table = self.type_table;
                type_table
                    .get(receiver_ty)
                    .map_or(false, |t| matches!(t.kind, TypeKind::Dynamic))
            };
            if is_dynamic {
                if let Some(class_hint) = self.class_hint(obj_reg).cloned() {
                    let class_type = self.find_class_type_by_name(&class_hint);
                    class_type.unwrap_or(receiver_ty)
                } else {
                    receiver_ty
                }
            } else {
                receiver_ty
            }
        };

        // Reference-class property on an unresolved receiver: when the
        // local's type stayed invalid cross-module but a class hint
        // survives (e.g. `Bytes.ofString(...)` result), resolve the
        // property directly against the stdlib mapping by class name so
        // it doesn't fall through to a same-named getter on an
        // unrelated class.
        if receiver_ty == TypeId::invalid() {
            if let Some(result) =
                self.try_stdlib_property_by_hint(obj_reg, &object.kind, *field, expr.ty)
            {
                return Some(result);
            }
        }

        let result = self.lower_field_access(
            obj_reg,
            *field,
            receiver_ty,
            expr.ty,
            matches!(object.kind, HirExprKind::Super),
        );
        debug!(
            "[Field expression] lower_field_access returned {:?}",
            result
        );
        result
    }

    pub(crate) fn lower_index_expr(&mut self, expr: &HirExpr) -> Option<IrId> {
        let HirExprKind::Index { object, index } = &expr.kind else {
            unreachable!("lower_index_expr on a non-Index expression")
        };
        let obj_reg = self.lower_expression(object)?;

        // SIMD abstracts (SIMD4f) lower to v128 register values, not heap
        // pointers, so a Vector object extracts a lane directly instead of taking
        // the heap-array path.
        if let Some(IrType::Vector { element, count }) = self.builder.get_register_type(obj_reg) {
            let elem_ty = (*element).clone();
            let lane_count = count;
            // Constant lane index: emit VectorExtract directly with that lane.
            if let HirExprKind::Literal(HirLiteral::Int(lane_val)) = &index.kind {
                if *lane_val >= 0 && (*lane_val as usize) < lane_count as usize {
                    let lane = *lane_val as u8;
                    let extracted =
                        self.builder
                            .build_vector_extract(obj_reg, lane, elem_ty.clone())?;
                    // Haxe `Float` is f64. F32 lanes always widen to F64 so downstream
                    // consumers (string concat, float_to_string, arithmetic) see the
                    // expected Float type. The HIR expr.ty is often Dynamic (@:coreType
                    // abstracts erase to Dynamic), so we cannot rely on it.
                    if matches!(elem_ty, IrType::F32) {
                        return self.builder.build_cast(extracted, IrType::F32, IrType::F64);
                    }
                    // Same for narrow int lanes: Haxe `Int` is i32, so
                    // widen with the accessor's SIGNED contract (the MIR
                    // int cast zero-extends on Cranelift; `(x<<s)>>s`
                    // arithmetic recovers the sign, and folds away
                    // under a following `& 0xFF`). A raw i8 register
                    // here otherwise degrades downstream typing.
                    if matches!(elem_ty, IrType::I8 | IrType::I16) {
                        let shift = if matches!(elem_ty, IrType::I8) {
                            24
                        } else {
                            16
                        };
                        let widened =
                            self.builder
                                .build_cast(extracted, elem_ty.clone(), IrType::I32)?;
                        let sh = self.builder.build_const(IrValue::I32(shift))?;
                        let shl = self.builder.build_binop(BinaryOp::Shl, widened, sh)?;
                        return self.builder.build_binop(BinaryOp::Shr, shl, sh);
                    }
                    return Some(extracted);
                }
            }
            // VectorExtract needs a constant lane, so a computed lane falls
            // through to the runtime SIMD4f_extract wrapper below.
            // TODO: the wrapper only handles lane 0; it needs a runtime lane
            // switch.
            let _ = lane_count;
        }

        let idx_reg = self.lower_index_operand(object.ty, index)?;

        // Map index: `a[k]` where `a` is a Map (or IntMap/StringMap/ObjectMap
        // extern class) must call the map's get, not GEP into array storage.
        // The element type is the map's value type.
        if self.map_index_info(object.ty).is_some() {
            let raw = self.load_map_index_with_regs(obj_reg, idx_reg, object.ty)?;
            return self.narrow_map_slot(raw, object.ty);
        }
        if let Some(class) = self.vec_index_class(object.ty) {
            return self.load_vec_index_with_regs(&class, obj_reg, idx_reg, expr.ty);
        }

        if matches!(
            self.type_table
                .get(self.resolve_through_aliases(object.ty))
                .map(|t| &t.kind),
            Some(TypeKind::Dynamic)
        ) {
            return self.load_erased_array_index(obj_reg, idx_reg, expr.ty);
        }

        self.lower_index_access(obj_reg, idx_reg, expr.ty)
    }

    /// An index operand; a Dynamic one opens to Int unless the receiver is a
    /// map, whose key it is.
    pub(crate) fn lower_index_operand(
        &mut self,
        object_ty: TypeId,
        index: &HirExpr,
    ) -> Option<IrId> {
        let idx_reg = self.lower_expression(index)?;
        let dynamic_index = matches!(
            self.type_table
                .get(self.resolve_through_aliases(index.ty))
                .map(|t| &t.kind),
            Some(TypeKind::Dynamic)
        );
        if !dynamic_index || self.map_index_info(object_ty).is_some() {
            return Some(idx_reg);
        }
        let int_ty = self.type_table.int_type();
        self.maybe_unbox_value(idx_reg, index.ty, int_ty)
    }

    pub(crate) fn load_erased_array_index(
        &mut self,
        obj_reg: IrId,
        idx_reg: IrId,
        element_ty: TypeId,
    ) -> Option<IrId> {
        let result_ty = self.convert_type(element_ty);
        let tag = match &result_ty {
            IrType::I32 | IrType::I64 => 1,
            IrType::F32 | IrType::F64 => 2,
            IrType::Bool => 3,
            IrType::String => 5,
            _ => 0,
        };
        let tag_reg = self.builder.build_const(IrValue::I32(tag))?;
        let index = self.builder.build_cast(
            idx_reg,
            self.builder.get_register_type(idx_reg)?,
            IrType::I64,
        )?;
        let function = self.get_or_register_extern_function(
            "haxe_array_get_erased",
            vec![
                IrType::Ptr(Box::new(IrType::Void)),
                IrType::I64,
                IrType::I32,
            ],
            IrType::I64,
        );
        let value =
            self.builder
                .build_call_direct(function, vec![obj_reg, index, tag_reg], IrType::I64)?;
        let value = self.coerce_from_i64(value, element_ty)?;
        if matches!(
            self.type_table.get(element_ty).map(|ty| &ty.kind),
            Some(TypeKind::Dynamic)
        ) {
            self.boxed_value_regs.insert(value);
        }
        Some(value)
    }

    /// The monomorph (`VecI32`, `VecF64`, `VecPtr`, …) a `rayzor.Vec<T>`
    /// receiver dispatches to, following aliases; None for anything else.
    pub(crate) fn vec_index_class(&self, obj_ty: TypeId) -> Option<String> {
        let resolved = self.resolve_through_aliases(obj_ty);
        let (symbol_id, type_args) = match self.type_table.get(resolved).map(|t| &t.kind) {
            Some(crate::tast::TypeKind::Class {
                symbol_id,
                type_args,
                ..
            })
            | Some(crate::tast::TypeKind::Abstract {
                symbol_id,
                type_args,
                ..
            }) => (*symbol_id, type_args.clone()),
            _ => return None,
        };
        let sym = self.symbol_table.get_symbol(symbol_id)?;
        let qualified = sym
            .qualified_name
            .and_then(|q| self.string_interner.get(q))
            .or_else(|| self.string_interner.get(sym.name))?;
        if qualified.rsplit('.').next() != Some("Vec")
            || !sym
                .flags
                .contains(crate::tast::symbols::SymbolFlags::EXTERN)
        {
            return None;
        }
        let suffix = match type_args
            .first()
            .and_then(|t| self.type_table.get(*t))
            .map(|t| &t.kind)
        {
            Some(crate::tast::TypeKind::Int) => "I32",
            Some(crate::tast::TypeKind::Float) => "F64",
            Some(crate::tast::TypeKind::Bool) => "Bool",
            Some(crate::tast::TypeKind::Class { symbol_id, .. })
                if self.symbol_table.get_symbol(*symbol_id).is_some_and(|s| {
                    crate::tast::core::is_haxe_std_type(s, self.string_interner, &["Int64"])
                }) =>
            {
                "I64"
            }
            _ => "Ptr",
        };
        Some(format!("Vec{}", suffix))
    }

    /// `v[i]` on a `rayzor.Vec<T>` is its `get`; the wrapper's own signature
    /// says what it returns, and an element type narrower than the slot
    /// (Int, Bool) is cast to what the reader expects.
    pub(crate) fn load_vec_index_with_regs(
        &mut self,
        class: &str,
        obj_reg: IrId,
        idx_reg: IrId,
        elem_ty: TypeId,
    ) -> Option<IrId> {
        let name = format!("{}_get", class);
        let (params, ret) = self.get_stdlib_mir_wrapper_signature(&name)?;
        let idx = self.coerce_reg_to(idx_reg, &IrType::I64)?;
        let func = self.register_stdlib_mir_forward_ref(&name, params, ret.clone());
        let value = self
            .builder
            .build_call_direct(func, vec![obj_reg, idx], ret.clone())?;
        let want = self.convert_type(elem_ty);
        if want != ret && !matches!(want, IrType::Ptr(_) | IrType::Any) {
            return self.coerce_reg_to(value, &want);
        }
        Some(value)
    }

    /// `v[i] = x` on a `rayzor.Vec<T>` is its `set`.
    pub(crate) fn store_vec_index_with_regs(
        &mut self,
        class: &str,
        obj_reg: IrId,
        idx_reg: IrId,
        value: IrId,
    ) -> Option<()> {
        let name = format!("{}_set", class);
        let (params, ret) = self.get_stdlib_mir_wrapper_signature(&name)?;
        let idx = self.coerce_reg_to(idx_reg, &IrType::I64)?;
        let value = match params.get(2) {
            Some(want) => self.coerce_reg_to(value, want)?,
            None => value,
        };
        let func = self.register_stdlib_mir_forward_ref(&name, params, ret.clone());
        self.builder
            .build_call_direct(func, vec![obj_reg, idx, value], ret);
        Some(())
    }

    /// A register as `want`: integer widths cast, float bits and pointers
    /// reinterpret, a match passes through.
    pub(crate) fn coerce_reg_to(&mut self, reg: IrId, want: &IrType) -> Option<IrId> {
        let have = self.builder.get_register_type(reg).unwrap_or(IrType::I64);
        if have == *want {
            return Some(reg);
        }
        if self.boxed_value_regs.contains(&reg)
            && matches!(have, IrType::Ptr(_))
            && matches!(want, IrType::I32 | IrType::F64 | IrType::Bool)
        {
            let ptr = IrType::Ptr(Box::new(IrType::U8));
            let reg = self.builder.build_bitcast(reg, ptr.clone())?;
            let (name, ret) = match want {
                IrType::F64 => ("haxe_coerce_dynamic_to_float", IrType::F64),
                IrType::Bool => ("haxe_dynamic_truthy", IrType::Bool),
                _ => ("haxe_coerce_dynamic_to_int", IrType::I64),
            };
            let function = self.get_or_register_extern_function(name, vec![ptr], ret.clone());
            let value = self
                .builder
                .build_call_direct(function, vec![reg], ret.clone())?;
            return if ret == *want {
                Some(value)
            } else {
                self.builder.build_cast(value, ret, want.clone())
            };
        }
        // `Null<Int>` converts by value, except through an 8-byte slot, which
        // keeps its bits.
        let slot = |t: &IrType| matches!(t, IrType::I64 | IrType::U64);
        if *want == IrType::NullInt && !slot(&have) {
            return self.to_null_int(reg);
        }
        if have == IrType::NullInt && !slot(want) {
            return self.null_int_to_ir(reg, want);
        }
        if matches!(want, IrType::TypeVar(_)) && !matches!(have, IrType::TypeVar(_)) {
            let bits = self.erase_reflect_compare_arg(reg);
            return self.builder.build_bitcast(bits, want.clone());
        }
        if matches!(have, IrType::Function { .. } | IrType::TypeVar(_))
            || matches!(want, IrType::Function { .. } | IrType::TypeVar(_))
        {
            return self.builder.build_bitcast(reg, want.clone());
        }
        match (&have, want) {
            (IrType::F64 | IrType::F32, IrType::I64 | IrType::Ptr(_))
            | (IrType::I64 | IrType::Ptr(_), IrType::F64 | IrType::F32) => {
                self.builder.build_bitcast(reg, want.clone())
            }
            (IrType::Ptr(_), IrType::Ptr(_)) | (IrType::Ptr(_), IrType::I64) => {
                self.builder.build_bitcast(reg, want.clone())
            }
            (IrType::I64, IrType::Ptr(_)) => self.builder.build_cast(reg, have, want.clone()),
            _ => self.builder.build_cast(reg, have, want.clone()),
        }
    }

    /// For a Map-typed assignment target, return `(set_fn_name, key IrType)`.
    ///
    /// The write counterpart of `map_index_info`. Without it `m[k] = v` fell
    /// through to the array setter, which takes the key as an INDEX: a string or
    /// enum key is a pointer, so `haxe_array_set_i64` grew the backing store to
    /// cover that index and zero-filled it. `None` for arrays and strings, which
    /// really are indexed.
    pub(crate) fn map_index_set_info(&self, obj_ty: TypeId) -> Option<(&'static str, IrType)> {
        let (get_fn, key_ir, _) = self.map_index_info(obj_ty)?;
        let set_fn = match get_fn {
            "haxe_intmap_get" => "haxe_intmap_set",
            "haxe_stringmap_get" => "haxe_stringmap_set",
            "haxe_objectmap_get" => "haxe_objectmap_set",
            _ => return None,
        };
        Some((set_fn, key_ir))
    }

    /// For a Map-typed index target, return `(get_fn_name, key IrType, value TypeId)`.
    /// `None` when the object is an array/string, which use array-style indexing.
    pub(crate) fn map_index_info(&self, obj_ty: TypeId) -> Option<(&'static str, IrType, TypeId)> {
        let mut object_kind = self
            .type_table
            .get(self.resolve_storage_type(obj_ty))?
            .kind
            .clone();
        if let TypeKind::GenericInstance {
            base_type,
            type_args,
            ..
        } = &object_kind
        {
            let mut base_kind = self.type_table.get(*base_type)?.kind.clone();
            if let TypeKind::Class {
                type_args: arguments,
                ..
            } = &mut base_kind
            {
                *arguments = type_args.clone();
                object_kind = base_kind;
            }
        }
        let (key_type, value_type) = match Some(&object_kind) {
            Some(crate::tast::TypeKind::Map {
                key_type,
                value_type,
            }) => (*key_type, *value_type),
            Some(crate::tast::TypeKind::Class {
                symbol_id,
                type_args,
                ..
            }) => {
                let class_name = self
                    .symbol_table
                    .get_symbol(*symbol_id)
                    .and_then(|s| self.string_interner.get(s.name));
                match class_name {
                    Some("IntMap") => (
                        self.type_table.int_type(),
                        type_args
                            .first()
                            .copied()
                            .unwrap_or_else(|| self.type_table.dynamic_type()),
                    ),
                    Some("StringMap") => (
                        self.type_table.string_type(),
                        type_args
                            .first()
                            .copied()
                            .unwrap_or_else(|| self.type_table.dynamic_type()),
                    ),
                    Some("ObjectMap") => (
                        type_args
                            .first()
                            .copied()
                            .unwrap_or_else(|| self.type_table.dynamic_type()),
                        type_args
                            .get(1)
                            .copied()
                            .unwrap_or_else(|| self.type_table.dynamic_type()),
                    ),
                    _ => return None,
                }
            }
            _ => return None,
        };
        let key_kind = self.type_table.get(key_type).map(|t| &t.kind);
        let is_int_key = matches!(
            key_kind,
            Some(crate::tast::TypeKind::Int) | Some(crate::tast::TypeKind::Bool)
        );
        let is_string_key = matches!(key_kind, Some(crate::tast::TypeKind::String));
        let (fn_name, key_ir) = if is_int_key {
            ("haxe_intmap_get", IrType::I64)
        } else if is_string_key {
            ("haxe_stringmap_get", IrType::Ptr(Box::new(IrType::U8)))
        } else {
            ("haxe_objectmap_get", IrType::Ptr(Box::new(IrType::U8)))
        };
        Some((fn_name, key_ir, value_type))
    }

    /// Coerce an already-lowered index register to the key type a map's get and
    /// set take. An int key travels in the runtime's 64-bit key slot; a string
    /// or object key is already a pointer and passes through.
    ///
    /// Shared by the read and the write so one key register cannot be coerced
    /// one way going in and another coming out.
    pub(crate) fn coerce_map_key(&mut self, idx_reg: IrId, key_ir_type: &IrType) -> IrId {
        if *key_ir_type != IrType::I64 {
            return idx_reg;
        }
        let idx_ty = self
            .builder
            .get_register_type(idx_reg)
            .unwrap_or(IrType::I64);
        if idx_ty == IrType::I64 {
            return idx_reg;
        }
        self.builder
            .build_cast(idx_reg, idx_ty, IrType::I64)
            .unwrap_or(idx_reg)
    }

    /// A map slot read as the map's value type: the runtime answers an I64
    /// slot, which an Int or Bool value narrows.
    pub(crate) fn narrow_map_slot(&mut self, raw: IrId, object_ty: TypeId) -> Option<IrId> {
        let (_, _, value_ty) = self.map_index_info(object_ty)?;
        let target = self.convert_type(value_ty);
        match (self.builder.get_register_type(raw), &target) {
            (Some(IrType::I64), IrType::I32 | IrType::Bool) => {
                self.builder.build_cast(raw, IrType::I64, target)
            }
            _ => Some(raw),
        }
    }

    /// Read `obj_reg[idx_reg]` out of a Map, with the receiver and the key
    /// ALREADY lowered. The one implementation of the map read, behind both
    /// `m[k]` and the read half of `m[k]++`.
    ///
    /// The caller establishes that the receiver is a map: a non-map belongs on
    /// the array path, and `None` here means the get could not be built.
    pub(crate) fn load_map_index_with_regs(
        &mut self,
        obj_reg: IrId,
        idx_reg: IrId,
        object_ty: TypeId,
    ) -> Option<IrId> {
        let (get_fn_name, key_ir_type, value_type_id) = self.map_index_info(object_ty)?;
        let ptr_void = IrType::Ptr(Box::new(IrType::Void));
        let key_reg = self.coerce_map_key(idx_reg, &key_ir_type);
        let mut values = vec![obj_reg, key_reg];
        let mut types = vec![ptr_void, key_ir_type];
        let typed_runtime =
            self.append_native_map_layout(get_fn_name, object_ty, &mut values, &mut types);
        let get_fn = self.get_or_register_extern_function(
            typed_runtime.as_deref().unwrap_or(get_fn_name),
            types,
            IrType::I64,
        );
        let raw_value = self
            .builder
            .build_call_direct(get_fn, values, IrType::I64)?;
        // Strings are stored as a `*mut HaxeString` pointer in map slots,
        // not as the StringPtr struct convert_type yields — mirror
        // lower_index_access so trace/string-concat see a String, not an Int.
        let is_string = matches!(
            self.type_table.get(value_type_id).map(|t| &t.kind),
            Some(crate::tast::TypeKind::String)
        );
        if is_string {
            let ptr_string = IrType::Ptr(Box::new(IrType::String));
            return self
                .builder
                .build_bitcast(raw_value, ptr_string)
                .or(Some(raw_value));
        }
        let value_ir_type = self.convert_type(value_type_id);
        match &value_ir_type {
            IrType::Ptr(_) | IrType::F64 | IrType::F32 => self
                .builder
                .build_bitcast(raw_value, value_ir_type)
                .or(Some(raw_value)),
            _ => Some(raw_value),
        }
    }
}
