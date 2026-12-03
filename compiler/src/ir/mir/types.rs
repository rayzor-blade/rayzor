//! HIR-to-MIR conversion of types and operators, plus the scalar coercions
//! and Dynamic boxing used at every call boundary.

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
    pub(crate) fn convert_value_type_to_string(&mut self, value: IrId) -> Option<IrId> {
        let string_ptr_ty = IrType::Ptr(Box::new(IrType::String));
        let conv_fn = self.get_or_register_extern_function(
            "haxe_string_from_value_type",
            vec![IrType::I64],
            string_ptr_ty.clone(),
        );
        self.builder
            .build_call_direct(conv_fn, vec![value], string_ptr_ty)
    }

    pub(crate) fn convert_binary_op(&self, op: HirBinaryOp) -> BinaryOp {
        match op {
            HirBinaryOp::Add => BinaryOp::Add,
            HirBinaryOp::Sub => BinaryOp::Sub,
            HirBinaryOp::Mul => BinaryOp::Mul,
            HirBinaryOp::Div => BinaryOp::Div,
            HirBinaryOp::Mod => BinaryOp::Rem,
            HirBinaryOp::BitAnd => BinaryOp::And,
            HirBinaryOp::BitOr => BinaryOp::Or,
            HirBinaryOp::BitXor => BinaryOp::Xor,
            HirBinaryOp::Shl => BinaryOp::Shl,
            HirBinaryOp::Shr => BinaryOp::Shr,
            HirBinaryOp::Ushr => BinaryOp::Ushr,
            _ => BinaryOp::Add, // Default fallback
        }
    }

    pub(crate) fn convert_binary_op_to_mir(&self, op: HirBinaryOp) -> MirBinaryOp {
        match op {
            HirBinaryOp::Add => MirBinaryOp::Binary(BinaryOp::Add),
            HirBinaryOp::Sub => MirBinaryOp::Binary(BinaryOp::Sub),
            HirBinaryOp::Mul => MirBinaryOp::Binary(BinaryOp::Mul),
            HirBinaryOp::Div => MirBinaryOp::Binary(BinaryOp::Div),
            HirBinaryOp::Mod => MirBinaryOp::Binary(BinaryOp::Rem),
            HirBinaryOp::Eq => MirBinaryOp::Compare(CompareOp::Eq),
            HirBinaryOp::Ne => MirBinaryOp::Compare(CompareOp::Ne),
            HirBinaryOp::Lt => MirBinaryOp::Compare(CompareOp::Lt),
            HirBinaryOp::Le => MirBinaryOp::Compare(CompareOp::Le),
            HirBinaryOp::Gt => MirBinaryOp::Compare(CompareOp::Gt),
            HirBinaryOp::Ge => MirBinaryOp::Compare(CompareOp::Ge),
            HirBinaryOp::BitAnd => MirBinaryOp::Binary(BinaryOp::And),
            HirBinaryOp::BitOr => MirBinaryOp::Binary(BinaryOp::Or),
            HirBinaryOp::BitXor => MirBinaryOp::Binary(BinaryOp::Xor),
            HirBinaryOp::Shl => MirBinaryOp::Binary(BinaryOp::Shl),
            HirBinaryOp::Shr => MirBinaryOp::Binary(BinaryOp::Shr),
            HirBinaryOp::Ushr => MirBinaryOp::Binary(BinaryOp::Ushr),
            _ => MirBinaryOp::Binary(BinaryOp::Add), // Default
        }
    }

    pub(crate) fn convert_unary_op(&self, op: HirUnaryOp) -> UnaryOp {
        match op {
            HirUnaryOp::Not => UnaryOp::Not,
            HirUnaryOp::Neg => UnaryOp::Neg,
            HirUnaryOp::BitNot => UnaryOp::Not, // Reuse Not for bit not
            _ => UnaryOp::Neg,                  // Default
        }
    }

    /// The type argument standing in for a generic abstract's underlying.
    ///
    /// `abstract Val<T>(T)` writes its underlying as its own type parameter, so
    /// converting that directly reports the erased representation rather than
    /// the instantiation's. `Val<Float>` carries Float in its type_args; this
    /// hands it back so the conversion sees an f64.
    ///
    /// Bind a bare storage parameter using the declaration's parameter order.
    pub(crate) fn substitute_abstract_type_arg(
        &self,
        abstract_symbol: SymbolId,
        underlying: TypeId,
        type_args: &[TypeId],
    ) -> Option<TypeId> {
        let Some(TypeKind::TypeParameter { symbol_id, .. }) =
            self.type_table.get(underlying).map(|t| &t.kind)
        else {
            return None;
        };
        let params = self.symbol_table.get_class_type_params(abstract_symbol)?;
        let position = params.iter().position(|param| {
            matches!(self.type_table.get(*param).map(|t| &t.kind),
                Some(TypeKind::TypeParameter { symbol_id: param_symbol, .. }) if param_symbol == symbol_id)
        }).or_else(|| {
            // Imported declarations can retain another symbol for the same parameter.
            let name = self.symbol_table.get_symbol(*symbol_id)?.name;
            params.iter().position(|param| {
                matches!(self.type_table.get(*param).map(|t| &t.kind),
                    Some(TypeKind::TypeParameter { symbol_id: param_symbol, .. })
                    if self.symbol_table.get_symbol(*param_symbol).is_some_and(|s| s.name == name))
            })
        })?;
        type_args.get(position).copied()
    }

    /// The reference kind of a field slot, for reflection; the IrType of
    /// every reference type is `*void`. Aliases and `Null<T>` see through.
    pub(crate) fn field_shape(&self, type_id: TypeId) -> crate::ir::IrFieldShape {
        use crate::ir::IrFieldShape;
        use crate::tast::TypeKind;
        let mut cur = type_id;
        for _ in 0..4 {
            match self.type_table.get(cur).map(|t| &t.kind) {
                Some(TypeKind::Class { .. }) => return IrFieldShape::Class,
                Some(TypeKind::Array { .. }) => return IrFieldShape::Array,
                Some(TypeKind::Anonymous { .. }) => return IrFieldShape::Anonymous,
                Some(TypeKind::Enum { .. }) => {
                    return IrFieldShape::Enum(self.runtime_type_id(cur));
                }
                Some(TypeKind::TypeParameter { .. }) if crate::debug_flags::erased_words() => {
                    return IrFieldShape::Erased;
                }
                Some(TypeKind::TypeAlias { target_type, .. }) => cur = *target_type,
                Some(TypeKind::Optional { inner_type }) => {
                    if self.optional_inner_is_null_int(*inner_type) {
                        return IrFieldShape::NullInt;
                    }
                    if self.optional_inner_is_boxable_primitive(*inner_type) {
                        return IrFieldShape::Boxed;
                    }
                    cur = *inner_type;
                }
                _ => return IrFieldShape::Unknown,
            }
        }
        IrFieldShape::Unknown
    }

    /// `haxe.___Int64`, the two-word class under the `Int64` abstract -- or
    /// the abstract's own symbol seen as a class (a typedef and its target
    /// share a root symbol here).
    pub(crate) fn is_int64_underlying_class(&self, symbol_id: SymbolId) -> bool {
        self.symbol_table.get_symbol(symbol_id).is_some_and(|s| {
            crate::tast::core::is_haxe_std_type(
                s,
                self.string_interner,
                &["Int64", "__Int64", "___Int64"],
            )
        })
    }

    /// `Int64`, or the class under it, through aliases: the native i64.
    pub(crate) fn is_int64_type(&self, type_id: TypeId) -> bool {
        use crate::tast::TypeKind;
        let mut cur = type_id;
        for _ in 0..4 {
            match self.type_table.get(cur).map(|t| &t.kind) {
                Some(TypeKind::Class { symbol_id, .. }) => {
                    return self.is_int64_underlying_class(*symbol_id);
                }
                Some(TypeKind::Abstract { symbol_id, .. }) => {
                    return self.symbol_table.get_symbol(*symbol_id).is_some_and(|s| {
                        crate::tast::core::is_haxe_std_type(s, self.string_interner, &["Int64"])
                    });
                }
                Some(TypeKind::TypeAlias { target_type, .. }) => cur = *target_type,
                _ => return false,
            }
        }
        false
    }

    /// The qualified name of a receiver's class: a resolved class's symbol
    /// name, or a placeholder's own name (the class its module has not
    /// lowered yet).
    pub(crate) fn class_qualified_name_of_type(&self, type_id: TypeId) -> Option<String> {
        use crate::tast::TypeKind;
        let mut cur = type_id;
        for _ in 0..4 {
            match self.type_table.get(cur).map(|t| &t.kind) {
                Some(TypeKind::Class { symbol_id, .. }) => {
                    return self.class_qualified_name(*symbol_id);
                }
                Some(TypeKind::Placeholder { name }) => {
                    return self.string_interner.get(*name).map(str::to_owned);
                }
                Some(TypeKind::TypeAlias { target_type, .. }) => cur = *target_type,
                _ => return None,
            }
        }
        None
    }

    /// The class symbol of a receiver type, through aliases.
    pub(crate) fn class_symbol_of_type(&self, type_id: TypeId) -> Option<SymbolId> {
        use crate::tast::TypeKind;
        let mut cur = type_id;
        for _ in 0..4 {
            match self.type_table.get(cur).map(|t| &t.kind) {
                Some(TypeKind::Class { symbol_id, .. }) => return Some(*symbol_id),
                Some(TypeKind::TypeAlias { target_type, .. }) => cur = *target_type,
                _ => return None,
            }
        }
        None
    }

    /// The IR type a type argument binds. A payload enum binds as its cell
    /// pointer so a generic body's by-tag helpers can name the value.
    pub(crate) fn convert_type_arg(&self, type_id: TypeId) -> IrType {
        let resolved = self.resolve_through_aliases(type_id);
        if matches!(
            self.type_table
                .get(self.resolve_storage_type(resolved))
                .map(|t| &t.kind),
            Some(TypeKind::Dynamic)
        ) {
            return IrType::dynamic_ptr();
        }
        if let Some(TypeKind::TypeParameter { symbol_id, .. }) =
            self.type_table.get(resolved).map(|ty| &ty.kind)
            && self
                .symbol_table
                .get_symbol(*symbol_id)
                .is_some_and(|symbol| symbol.flags.contains(SymbolFlags::EXISTENTIAL))
        {
            return IrType::dynamic_ptr();
        }
        if let Some(name) = self.resolve_type_param_name(resolved)
            && self.current_type_param_names().contains(&name)
        {
            return IrType::TypeVar(name);
        }
        if self.is_int64_type(resolved) {
            return IrType::Ptr(Box::new(IrType::Opaque {
                name: "__haxe_int64".to_string(),
                size: 0,
                align: 8,
            }));
        }
        let mut storage = self.resolve_storage_type(resolved);
        if let Some(TypeKind::Optional { inner_type }) =
            self.type_table.get(storage).map(|ty| &ty.kind)
        {
            let inner = self.resolve_storage_type(*inner_type);
            if !self.is_int64_type(inner)
                && self.get_interface_symbol(inner).is_none()
                && matches!(
                    self.type_table.get(inner).map(|ty| &ty.kind),
                    Some(TypeKind::Class { .. } | TypeKind::Array { .. })
                )
            {
                storage = inner;
            }
        }
        match self.type_table.get(storage).map(|ty| &ty.kind) {
            Some(TypeKind::Array { element_type }) => {
                return IrType::Ptr(Box::new(IrType::Array(
                    Box::new(self.convert_type_arg(*element_type)),
                    0,
                )));
            }
            Some(TypeKind::Class { .. }) if self.get_interface_symbol(storage).is_none() => {
                return IrType::Ptr(Box::new(IrType::Opaque {
                    name: format!("__haxe_reference:{}", self.runtime_type_id(storage)),
                    size: 0,
                    align: 8,
                }));
            }
            _ => {}
        }
        let enum_type = match self.type_table.get(resolved).map(|t| &t.kind) {
            Some(TypeKind::Optional { inner_type }) => self.resolve_through_aliases(*inner_type),
            _ => resolved,
        };
        if let Some(crate::tast::TypeKind::Enum { symbol_id, .. }) =
            self.type_table.get(enum_type).map(|t| &t.kind)
        {
            if self.enum_is_boxed(*symbol_id) {
                return IrType::enum_ptr();
            }
            if enum_type == resolved {
                return IrType::tag_enum(self.enum_runtime_id(*symbol_id));
            }
        }
        self.convert_type(type_id)
    }

    pub(crate) fn convert_type(&self, type_id: TypeId) -> IrType {
        use crate::tast::TypeKind;

        let type_table = self.type_table;
        let type_ref = type_table.get(type_id);

        match type_ref.as_ref().map(|t| &t.kind) {
            Some(TypeKind::Int) => IrType::I32,
            Some(TypeKind::Float) => IrType::F64,
            Some(TypeKind::Bool) => IrType::Bool,
            Some(TypeKind::Void) => IrType::Void,
            Some(TypeKind::String) => IrType::String,

            Some(TypeKind::Function {
                params,
                return_type,
                ..
            }) => {
                let param_types: Vec<IrType> =
                    params.iter().map(|p| self.convert_type(*p)).collect();

                let ret_type = Box::new(self.convert_type(*return_type));

                IrType::Function {
                    params: param_types,
                    return_type: ret_type,
                    varargs: false,
                }
            }

            Some(TypeKind::Class { symbol_id, .. }) => {
                if self.get_interface_symbol(type_id).is_some() {
                    return IrType::interface_ptr();
                }
                // Int64's underlying two-word class is the native i64 as well:
                // the abstract's own methods read `this.high`/`this.low` on it.
                if self.is_int64_underlying_class(*symbol_id) {
                    return IrType::I64;
                }
                IrType::Ptr(Box::new(IrType::Void))
            }
            Some(TypeKind::Interface { .. }) => IrType::interface_ptr(),
            Some(TypeKind::Enum { .. }) => IrType::I64, // Enums as discriminant values (i64 to match Haxe Int)
            Some(TypeKind::Array { element_type, .. }) => {
                // HaxeArray is an opaque runtime structure, represented as Ptr(Void)
                // regardless of element type. Element type information is tracked at runtime.
                IrType::Ptr(Box::new(IrType::Void))
            }
            Some(TypeKind::Optional { inner_type }) => {
                // Null<T>: primitives need boxing to distinguish null from 0/0.0/false.
                // Reference types are already nullable pointers — no boxing needed.
                // An enum with a payload is one of those: its values are heap
                // objects carried as i64, so null is 0 and nothing else is.
                // Only a pure discriminant enum shares Int's ambiguity.
                let heap_enum = match self.type_table.get(*inner_type).map(|t| &t.kind) {
                    Some(TypeKind::Enum { symbol_id, .. }) => self.enum_is_boxed(*symbol_id),
                    _ => false,
                };
                let inner_ir = self.convert_type(*inner_type);
                if heap_enum {
                    return inner_ir;
                }
                // `Null<Int>` is held unboxed, null being `NULL_INT`.
                if inner_ir == IrType::I32 && self.optional_inner_is_null_int(*inner_type) {
                    return IrType::NullInt;
                }
                match inner_ir {
                    IrType::I32 | IrType::I64 | IrType::F64 | IrType::F32 | IrType::Bool => {
                        IrType::Ptr(Box::new(IrType::U8)) // Boxed DynamicValue*
                    }
                    _ => inner_ir,
                }
            }

            Some(TypeKind::Abstract {
                underlying,
                symbol_id,
                type_args,
            }) => {
                // Pointer-sized abstracts (Usize, Ptr, Ref, Box) are I64 regardless
                // of their declared underlying type: they carry machine addresses
                // and must never be truncated.
                let sym = self.symbol_table.get_symbol(*symbol_id);
                let name_str = sym
                    .and_then(|s| self.string_interner.get(s.name))
                    .unwrap_or("");
                let native = sym
                    .and_then(|s| s.native_name)
                    .and_then(|n| self.string_interner.get(n));
                if native.is_some_and(|n| crate::tast::core::HANDLE_NATIVES.contains(&n)) {
                    return IrType::I64;
                }
                // Int64 is a real 64-bit integer here. Haxe declares it as an
                // abstract over a two-word object because some of its targets
                // have no 64-bit integer to lower to; rayzor does, so carrying
                // a high/low pair -- and an allocation per value -- buys
                // nothing. It was reaching the underlying-type fallback below
                // and coming out as I32, which does not merely cost
                // performance: every Int64 was being truncated to 32 bits.
                if sym.is_some_and(|s| {
                    crate::tast::core::is_haxe_std_type(
                        s,
                        self.string_interner,
                        &["Int64", "__Int64", "___Int64"],
                    )
                }) {
                    return IrType::I64;
                }
                // EnumValue carries any enum's pointer or discriminant bits.
                if sym.is_some_and(|s| {
                    crate::tast::core::is_haxe_std_type(s, self.string_interner, &["EnumValue"])
                }) {
                    return IrType::I64;
                }
                // `Single`'s `to`/`from Float` are cast compatibility, not identity:
                // the representation is 32-bit. Decided here with the other
                // representation-bearing coreTypes, before the underlying/opaque
                // fallback, which would hand it an 8-byte slot holding f64 bits.
                if name_str == "Single" {
                    return IrType::F32;
                }

                // A SIMD coreType's representation follows from its IDENTITY, so it
                // is decided ahead of both the underlying type and the
                // `is_systems_type` check below — the latter claims them (SIMD* are
                // mir_wrapper classes) and returns I64, truncating the vector to a
                // 64-bit param, while the former hands back whatever nominal
                // underlying the declaration carries (a BLADE manifest records the
                // absent one as `Dynamic`, which lowers to a pointer). Match on
                // native_name, qualified_name or bare name: a coreType SIMD abstract
                // reached through a function parameter may not carry native_name in
                // this view.
                let type_names = self.symbol_table.get_symbol(*symbol_id).map(|sym| {
                    let native = sym
                        .native_name
                        .and_then(|nn| self.string_interner.get(nn))
                        .unwrap_or("");
                    let qualified = sym
                        .qualified_name
                        .and_then(|qn| self.string_interner.get(qn))
                        .unwrap_or("");
                    let bare = self.string_interner.get(sym.name).unwrap_or("");
                    (native, qualified, bare)
                });
                if let Some((native, qualified, bare)) = type_names {
                    let is = |simd: &str| {
                        native == format!("rayzor::{}", simd)
                            || qualified == format!("rayzor.{}", simd)
                            || bare == simd
                    };
                    if is("SIMD4f") {
                        return IrType::vector(IrType::F32, 4);
                    }
                    if is("SIMD4i32") {
                        return IrType::vector(IrType::I32, 4);
                    }
                    if is("SIMD16i8") {
                        return IrType::vector(IrType::I8, 16);
                    }
                    if is("SIMD8i32") {
                        return IrType::vector(IrType::I32, 8);
                    }
                    if is("SIMD32i8") {
                        return IrType::vector(IrType::I8, 32);
                    }
                    if native == "rayzor::Atomic" {
                        return IrType::Ptr(Box::new(IrType::I32));
                    }
                }

                // Recover storage from the declaration while retaining this
                // instantiation's arguments for representation selection.
                let underlying = underlying
                    .or_else(|| {
                        let declared = self.symbol_table.get_symbol(*symbol_id)?;
                        match self.type_table.get(declared.type_id).map(|t| &t.kind) {
                            Some(TypeKind::Abstract { underlying, .. }) => *underlying,
                            _ => None,
                        }
                    })
                    .or_else(|| self.type_table.resolve_abstract_underlying(*symbol_id));
                if let Some(underlying_type) = underlying {
                    // A generic abstract's underlying is written in terms of its
                    // own type parameter -- `abstract Val<T>(T)` -- so converting
                    // it directly asks what representation `T` has, and gets the
                    // erased one. The instantiation already carries the answer in
                    // type_args: substitute before converting, or `Val<Float>`
                    // reports the erasure rather than an f64.
                    let resolved = self
                        .substitute_abstract_type_arg(*symbol_id, underlying_type, type_args)
                        .unwrap_or(underlying_type);
                    self.convert_type(resolved)
                } else {
                    // Systems types (Ptr, Ref, Box, Usize) are pointer-sized abstracts.
                    let is_systems_type = self
                        .symbol_table
                        .get_symbol(*symbol_id)
                        .and_then(|sym| {
                            let qn = sym
                                .qualified_name
                                .and_then(|qn| self.string_interner.get(qn))
                                .map(|qn| qn.replace(".", "_"))
                                .or_else(|| {
                                    sym.native_name
                                        .and_then(|nn| self.string_interner.get(nn))
                                        .map(|nn| nn.replace("::", "_"))
                                });
                            qn.filter(|name| {
                                self.stdlib_mapping
                                    .class_key(name)
                                    .is_some_and(|k| self.stdlib_mapping.is_mir_wrapper_class(k))
                            })
                        })
                        .is_some();
                    if std::env::var_os("RAYZOR_RESOLVE_TRACE").is_some() {
                        eprintln!(
                            "[RESOLVE_TRACE] abstract-underlying-NONE type={:?} name='{}' systems={}",
                            type_id, name_str, is_systems_type
                        );
                    }
                    if is_systems_type {
                        IrType::I64
                    } else {
                        IrType::I32
                    }
                }
            }

            // Type erasure: type params are pointer-sized so one struct layout serves
            // every instantiation; coercion happens at generic boundaries (field access,
            // calls). Constrained params (T:Interface) become Ptr(Void) for vtable-based
            // dispatch. Callers that need TypeVar for generic dispatch extract the type
            // param name separately via resolve_type_param_name().
            Some(TypeKind::TypeParameter { constraints, .. }) => {
                if !constraints.is_empty() && self.has_interface_constraint(&constraints) {
                    IrType::Ptr(Box::new(IrType::Void))
                } else {
                    IrType::I64
                }
            }
            Some(TypeKind::Dynamic) => {
                // Also the stdlib placeholder for unresolved generic type params. A
                // dynamic value can be an object/pointer, so it stays pointer-sized
                // to avoid truncation.
                IrType::Ptr(Box::new(IrType::Void))
            }

            Some(TypeKind::Unknown) | Some(TypeKind::Error) => {
                // May be unresolved generic class instances; pointer-sized to avoid
                // truncating the full 64-bit value.
                warn!("Unknown/Error type {:?}, defaulting to Ptr(Void)", type_id);
                IrType::Ptr(Box::new(IrType::Void))
            }

            Some(TypeKind::GenericInstance { .. }) => IrType::Ptr(Box::new(IrType::Void)),

            Some(TypeKind::Map { .. }) => IrType::Ptr(Box::new(IrType::Void)),

            Some(TypeKind::Anonymous { .. }) => IrType::Ptr(Box::new(IrType::Void)),

            Some(TypeKind::Union { .. }) => IrType::Ptr(Box::new(IrType::Void)),

            Some(TypeKind::Intersection { .. }) => IrType::Ptr(Box::new(IrType::Void)),

            Some(TypeKind::TypeAlias { target_type, .. }) => self.convert_type(*target_type),

            Some(TypeKind::Placeholder { .. }) => {
                if self.get_interface_symbol(type_id).is_some() {
                    IrType::interface_ptr()
                } else {
                    IrType::Ptr(Box::new(IrType::Void))
                }
            }

            Some(TypeKind::Char) => IrType::I32,

            None => {
                // Usually an unresolved generic type parameter; Ptr(Void) avoids
                // truncating values that are actually pointers/objects.
                // TODO: resolve generic type parameters from instantiation context.
                warn!(
                    "Type {:?} not found in type table, defaulting to Ptr(Void)",
                    type_id
                );
                IrType::Ptr(Box::new(IrType::Void))
            }

            Some(other) => {
                warn!(
                    "Unhandled type kind for {:?}: {:?}, defaulting to Ptr(Void)",
                    type_id, other
                );
                IrType::Ptr(Box::new(IrType::Void))
            }
        }
    }

    pub(crate) fn convert_source_location(&self, loc: &SourceLocation) -> IrSourceLocation {
        IrSourceLocation {
            file_id: loc.file_id,
            line: loc.line,
            column: loc.column,
        }
    }

    /// Coerce cross-module arguments using both the erased ABI and specialization.
    /// An Int64 argument bound for an external box slot (`Null<Int64>`,
    /// `Dynamic`) travels as its two-word class, as a local call boxes it.
    /// `params[i]` is the formal argument `i` binds.
    pub(crate) fn box_int64_args_for_box_slots(
        &mut self,
        func_id: IrFunctionId,
        arg_regs: &mut [IrId],
        arg_types: &[TypeId],
        params: &[usize],
    ) {
        let Some(formals) = self.external_function_param_types.get(&func_id).cloned() else {
            return;
        };
        for (i, reg) in arg_regs.iter_mut().enumerate() {
            let (Some(&ty), Some(&param)) = (arg_types.get(i), params.get(i)) else {
                continue;
            };
            let box_slot = matches!(
                formals.get(param),
                Some(IrType::Ptr(inner)) if matches!(**inner, IrType::U8 | IrType::Void)
            );
            if !box_slot
                || !self.is_int64_type(ty)
                || self.builder.get_register_type(*reg) != Some(IrType::I64)
            {
                continue;
            }
            let ptr = IrType::Ptr(Box::new(IrType::U8));
            let box_fn = self.get_or_register_extern_function(
                "haxe_box_int64_ptr",
                vec![IrType::I64],
                ptr.clone(),
            );
            if let Some(boxed) = self.builder.build_call_direct(box_fn, vec![*reg], ptr) {
                *reg = boxed;
            }
        }
    }

    pub(crate) fn coerce_args_for_cross_module_call(
        &mut self,
        func_id: IrFunctionId,
        arg_regs: &mut [IrId],
        skip_first: bool, // true if first arg is implicit 'this'
        type_args: &[TypeId],
    ) {
        // Only coerce for external (cross-module) functions
        let param_types = match self.external_function_param_types.get(&func_id) {
            Some(types) => types.clone(),
            None => return,
        };

        let start = if skip_first { 1 } else { 0 };
        let mut boxed_params = BTreeSet::new();
        // A constructor is keyed by its class: its signature is the class's
        // constructor, and the type arguments bind the class's parameters.
        let owner = self
            .external_function_map
            .iter()
            .find_map(|(symbol, id)| (*id == func_id).then_some(*symbol))
            .and_then(|symbol| self.symbol_table.get_symbol(symbol));
        let (signature, declared) = match owner {
            Some(class) if class.kind == SymbolKind::Class => (
                self.symbol_table
                    .get_class_constructor(class.id)
                    .and_then(|ctor| self.symbol_table.get_symbol(ctor))
                    .map(|ctor| ctor.type_id),
                self.symbol_table
                    .get_class_type_params(class.id)
                    .map(|params| {
                        params
                            .iter()
                            .filter_map(|param| {
                                match self.type_table.get(*param).map(|t| &t.kind) {
                                    Some(TypeKind::TypeParameter { symbol_id, .. }) => {
                                        Some(*symbol_id)
                                    }
                                    _ => None,
                                }
                            })
                            .collect::<Vec<_>>()
                    }),
            ),
            Some(function) => (Some(function.type_id), None),
            None => (None, None),
        };
        if !type_args.is_empty()
            && let Some(signature) = signature
            && let Some(TypeKind::Function { params, .. }) =
                self.type_table.get(signature).map(|ty| &ty.kind)
        {
            let variables: Vec<SymbolId> = match declared {
                Some(declared) => declared,
                None => {
                    let mut variables = BTreeSet::new();
                    let mut seen = BTreeSet::new();
                    let mut pending = vec![signature];
                    while let Some(ty) = pending.pop() {
                        if !seen.insert(ty) {
                            continue;
                        }
                        match self.type_table.get(ty).map(|ty| &ty.kind) {
                            Some(TypeKind::TypeParameter { symbol_id, .. }) => {
                                variables.insert(*symbol_id);
                            }
                            Some(TypeKind::Function {
                                params,
                                return_type,
                                ..
                            }) => {
                                pending.extend(params);
                                pending.push(*return_type);
                            }
                            Some(TypeKind::Array { element_type }) => pending.push(*element_type),
                            Some(TypeKind::Optional { inner_type }) => pending.push(*inner_type),
                            Some(TypeKind::Anonymous { fields }) => {
                                pending.extend(fields.iter().map(|f| f.type_id))
                            }
                            Some(
                                TypeKind::Class { type_args, .. }
                                | TypeKind::Enum { type_args, .. }
                                | TypeKind::Abstract { type_args, .. }
                                | TypeKind::TypeAlias { type_args, .. }
                                | TypeKind::GenericInstance { type_args, .. },
                            ) => pending.extend(type_args),
                            _ => {}
                        }
                    }
                    variables.into_iter().collect()
                }
            };
            if variables.len() == type_args.len() {
                let bindings: BTreeMap<_, _> = variables.into_iter().zip(type_args).collect();
                for (index, param) in params.iter().enumerate() {
                    if let Some(TypeKind::TypeParameter { symbol_id, .. }) =
                        self.type_table.get(*param).map(|ty| &ty.kind)
                        && let Some(bound) = bindings.get(symbol_id)
                        && matches!(
                            self.type_table.get(**bound).map(|ty| &ty.kind),
                            Some(TypeKind::Dynamic)
                        )
                    {
                        boxed_params.insert(index + start);
                    }
                }
            }
        }
        for (i, arg_reg) in arg_regs.iter_mut().enumerate().skip(start) {
            if let Some(expected_ty) = param_types.get(i) {
                if let Some(converted) = self.coerce_null_int(*arg_reg, expected_ty) {
                    *arg_reg = converted;
                    continue;
                }
                let actual_ty = self.builder.get_register_type(*arg_reg);
                // An Int, Float or Single bound for a Float or Single formal
                // converts by value, as `build_call_direct` does in-module.
                if let Some(actual) = actual_ty.as_ref().filter(|actual| {
                    matches!(
                        (actual, expected_ty),
                        (IrType::I32 | IrType::I64, IrType::F64 | IrType::F32)
                            | (IrType::F64, IrType::F32)
                            | (IrType::F32, IrType::F64)
                    )
                }) {
                    if let Some(cast_reg) =
                        self.builder
                            .build_cast(*arg_reg, actual.clone(), expected_ty.clone())
                    {
                        *arg_reg = cast_reg;
                    }
                }
                // A register known to hold a box (a Dynamic call's result)
                // bound for anything but a box slot comes out of it: an erased
                // slot takes the payload's bits, a String its pointer, a
                // scalar its value.
                let expects_box = boxed_params.contains(&i)
                    || matches!(expected_ty, IrType::Ptr(inner) if matches!(**inner, IrType::U8 | IrType::Void));
                if self.boxed_value_regs.contains(arg_reg) && !expects_box {
                    let ptr_u8 = IrType::Ptr(Box::new(IrType::U8));
                    let (f, ret) = match expected_ty {
                        IrType::F64 | IrType::F32 => ("haxe_dynamic_to_f64", IrType::F64),
                        IrType::Bool => ("haxe_dynamic_truthy", IrType::Bool),
                        _ => ("haxe_dynamic_to_slot", IrType::I64),
                    };
                    let f = self.get_or_register_extern_function(f, vec![ptr_u8], ret.clone());
                    if let Some(out) =
                        self.builder
                            .build_call_direct(f, vec![*arg_reg], ret.clone())
                    {
                        *arg_reg = if ret == *expected_ty {
                            out
                        } else {
                            self.builder
                                .build_cast(out, ret, expected_ty.clone())
                                .unwrap_or(out)
                        };
                    }
                }
                // An erased slot takes a Float's bits, not its value.
                if matches!(expected_ty, IrType::I64 | IrType::TypeVar(_)) {
                    match self.builder.get_register_type(*arg_reg) {
                        Some(IrType::F64) => {
                            if let Some(bits) = self.builder.build_bitcast(*arg_reg, IrType::I64) {
                                *arg_reg = bits;
                            }
                        }
                        Some(IrType::F32) => {
                            if let Some(wide) =
                                self.builder.build_cast(*arg_reg, IrType::F32, IrType::F64)
                            {
                                if let Some(bits) = self.builder.build_bitcast(wide, IrType::I64) {
                                    *arg_reg = bits;
                                }
                            }
                        }
                        _ => {}
                    }
                }
                // A `Dynamic` or `Null<scalar>` formal is a box slot: a scalar
                // bound for it travels boxed, never as its bits.
                if matches!(expected_ty, IrType::Ptr(inner) if matches!(**inner, IrType::U8)) {
                    if let Some(boxed) = self.box_scalar_register(*arg_reg) {
                        *arg_reg = boxed;
                    }
                }
            }
        }
    }

    /// The erased-formal rule where the callee is known by function id: a
    /// `Null<scalar>` box bound for an I64 or `TypeVar` slot hands over the
    /// scalar's bits, as a plain Int passed there does.
    /// `arg_types` are the HIR types aligned with `arg_regs` (None for a
    /// receiver that has no HIR expression).
    /// Hand an imported callee's erased slot raw bits, not a box address.
    ///
    /// A function whose return type is INFERRED from `Map.get` records
    /// `Dynamic` rather than `Null<Int>`, so the Optional unboxing above does
    /// not recognise it and the erased slot carries the box ADDRESS -- which
    /// the callee prints as a huge integer. Only the runtime knows what the
    /// box holds, so it decides: an Int or Bool comes back as its value, and
    /// anything genuinely a reference keeps its address.
    ///
    /// This is confined to IMPORTED callees, whose erased slots follow the
    /// raw-bits convention. A local generic still reaches the monomorphizer,
    /// which needs to see the box to keep `Dynamic == Dynamic` structural.
    pub(crate) fn normalize_dynamic_args_for_erased_formals(
        &mut self,
        func_id: IrFunctionId,
        arg_regs: &mut [IrId],
        arg_types: &[Option<crate::tast::TypeId>],
        skip_first: bool,
    ) {
        let Some(param_types) = self.external_function_param_types.get(&func_id).cloned() else {
            return;
        };
        let start = if skip_first { 1 } else { 0 };
        // Slots sharing a type parameter must agree on representation: with
        // nothing binding it concretely, a known box keeps its box below, so
        // every Dynamic sibling keeps its own.
        let is_dynamic = |me: &Self, t: Option<crate::tast::TypeId>| {
            t.is_some_and(|t| {
                matches!(
                    me.type_table.get(t).map(|t| &t.kind),
                    Some(TypeKind::Dynamic)
                )
            })
        };
        let any_concrete = arg_types.iter().enumerate().skip(start).any(|(j, t)| {
            matches!(param_types.get(j), Some(IrType::I64 | IrType::TypeVar(_)))
                && t.is_some_and(|t| {
                    !matches!(
                        self.type_table.get(t).map(|ti| &ti.kind),
                        None | Some(TypeKind::Dynamic)
                            | Some(TypeKind::TypeParameter { .. })
                            | Some(TypeKind::Unknown)
                    )
                })
        });
        let keeps_a_box = arg_regs.iter().enumerate().skip(start).any(|(i, reg)| {
            matches!(param_types.get(i), Some(IrType::I64))
                && self.boxed_value_regs.contains(reg)
                && is_dynamic(self, arg_types.get(i).copied().flatten())
        });
        if !any_concrete && keeps_a_box {
            return;
        }
        for (i, arg_reg) in arg_regs.iter_mut().enumerate().skip(start) {
            if !matches!(param_types.get(i), Some(IrType::I64)) {
                continue;
            }
            if !matches!(
                self.builder.get_register_type(*arg_reg),
                Some(IrType::Ptr(_))
            ) {
                continue;
            }
            let Some(Some(hir_ty)) = arg_types.get(i).copied() else {
                continue;
            };
            if !matches!(
                self.type_table.get(hir_ty).map(|t| &t.kind),
                Some(TypeKind::Dynamic)
            ) {
                continue;
            }
            // A register KNOWN to hold a box hands over its whole payload (a
            // String box its pointer) when another erased argument binds the
            // type parameter to a concrete type; with only Dynamic arguments
            // the parameter IS Dynamic and the slot keeps the box. An unknown
            // register hands over only a scalar's value, since a raw object
            // also starts with a plausible tag.
            let known_box = self.boxed_value_regs.contains(arg_reg);
            let concrete_sibling = arg_types.iter().enumerate().any(|(j, t)| {
                j != i
                    && j >= start
                    && matches!(param_types.get(j), Some(IrType::I64 | IrType::TypeVar(_)))
                    && t.is_some_and(|t| {
                        !matches!(
                            self.type_table.get(t).map(|ti| &ti.kind),
                            None | Some(TypeKind::Dynamic)
                                | Some(TypeKind::TypeParameter { .. })
                                | Some(TypeKind::Unknown)
                        )
                    })
            });
            if known_box && !concrete_sibling {
                continue;
            }
            let words = crate::debug_flags::erased_words();
            let unbox_fn = match (known_box, words) {
                (true, true) => "haxe_dynamic_to_word_slot",
                (true, false) => "haxe_dynamic_to_slot",
                (false, true) => "haxe_scalar_or_addr_word",
                (false, false) => "haxe_unbox_scalar_or_addr",
            };
            let unbox = self.get_or_register_extern_function(
                unbox_fn,
                vec![IrType::Ptr(Box::new(IrType::U8))],
                IrType::I64,
            );
            if let Some(raw) = self
                .builder
                .build_call_direct(unbox, vec![*arg_reg], IrType::I64)
            {
                *arg_reg = raw;
            }
        }
    }

    pub(crate) fn unbox_optional_args_for_erased_formals(
        &mut self,
        func_id: IrFunctionId,
        arg_regs: &mut [IrId],
        arg_types: &[Option<crate::tast::TypeId>],
        skip_first: bool,
    ) {
        // An import's formals live in the external table; a local callee's in
        // its own signature.
        let param_types: Vec<IrType> = match self.external_function_param_types.get(&func_id) {
            Some(types) => types.clone(),
            None => match self.builder.module.functions.get(&func_id) {
                Some(f) => f
                    .signature
                    .parameters
                    .iter()
                    .map(|p| p.ty.clone())
                    .collect(),
                None => return,
            },
        };
        let start = if skip_first { 1 } else { 0 };
        for (i, arg_reg) in arg_regs.iter_mut().enumerate().skip(start) {
            // A generic formal survives as `TypeVar` where the callee's own
            // signature is known, and as the erased I64 otherwise; a scalar
            // formal takes the scalar itself.
            let formal = match param_types.get(i) {
                Some(IrType::I64) | Some(IrType::TypeVar(_)) => None,
                Some(t @ (IrType::I32 | IrType::F64 | IrType::F32 | IrType::Bool)) => {
                    Some(t.clone())
                }
                _ => continue,
            };
            // A Class or Enum value is an Int-sized handle, 0 for null: an erased
            // slot holds null as its null word, not as the Int 0.
            if formal.is_none()
                && crate::debug_flags::erased_words()
                && self.builder.get_register_type(*arg_reg) == Some(IrType::I32)
                && let Some(Some(hir_ty)) = arg_types.get(i).copied()
                && self.is_type_handle(hir_ty)
                && let Some(word) = self.into_word(*arg_reg)
                && let Some(wide) = self.builder.build_cast(*arg_reg, IrType::I32, IrType::I64)
                && let Some(zero) = self.builder.build_const(IrValue::I64(0))
                && let Some(is_null) = self.builder.build_cmp(CompareOp::Eq, wide, zero)
                && let Some(chosen) = self.builder.build_select(is_null, zero, word)
            {
                *arg_reg = chosen;
                continue;
            }
            // A `NullInt` takes an erased slot as its null word, or as its Int's word.
            if formal.is_none()
                && crate::debug_flags::erased_words()
                && self.builder.get_register_type(*arg_reg) == Some(IrType::NullInt)
                && let Some(word) = self.null_int_to_word(*arg_reg)
            {
                *arg_reg = word;
                continue;
            }
            // A `NullInt` hands an erased slot its Int sign-extended (null is 0).
            if self.builder.get_register_type(*arg_reg) == Some(IrType::NullInt) {
                let target = formal.clone().unwrap_or(IrType::I64);
                if let Some(converted) = self.null_int_to_ir(*arg_reg, &target) {
                    *arg_reg = converted;
                }
                continue;
            }
            if !matches!(
                self.builder.get_register_type(*arg_reg),
                Some(IrType::Ptr(_))
            ) {
                continue;
            }
            let Some(Some(hir_ty)) = arg_types.get(i).copied() else {
                continue;
            };
            // A `Null<scalar>` by type, or a register known to hold a box the
            // typer called the bare scalar (`n++` on a `Null<Int>`).
            let inner = match self.type_table.get(hir_ty).map(|t| &t.kind) {
                Some(TypeKind::Optional { inner_type }) => *inner_type,
                Some(TypeKind::Int | TypeKind::Float | TypeKind::Bool)
                    if self.boxed_value_regs.contains(arg_reg) =>
                {
                    hir_ty
                }
                _ => continue,
            };
            // `Null<T>` over an unbound type parameter: the box holds a scalar
            // of a kind only the runtime knows; its payload is the slot.
            if self.optional_inner_is_type_param(inner) {
                let ptr_u8 = IrType::Ptr(Box::new(IrType::U8));
                let f = self.get_or_register_extern_function(
                    "haxe_dynamic_to_slot",
                    vec![ptr_u8],
                    IrType::I64,
                );
                if let Some(bits) = self
                    .builder
                    .build_call_direct(f, vec![*arg_reg], IrType::I64)
                {
                    *arg_reg = match formal {
                        Some(IrType::F64) => self
                            .builder
                            .build_bitcast(bits, IrType::F64)
                            .unwrap_or(bits),
                        Some(f) => self
                            .builder
                            .build_cast(bits, IrType::I64, f)
                            .unwrap_or(bits),
                        None => bits,
                    };
                }
                continue;
            }
            // An erased slot takes a `Null<Bool>` as its word: the box opened to
            // `true` or `false`, null staying the null word.
            if formal.is_none()
                && crate::debug_flags::erased_words()
                && matches!(
                    self.type_table.get(inner).map(|t| &t.kind),
                    Some(TypeKind::Bool)
                )
            {
                let ptr_u8 = IrType::Ptr(Box::new(IrType::U8));
                let f = self.get_or_register_extern_function(
                    "haxe_word_from_dynamic",
                    vec![ptr_u8],
                    IrType::I64,
                );
                if let Some(word) = self
                    .builder
                    .build_call_direct(f, vec![*arg_reg], IrType::I64)
                {
                    *arg_reg = word;
                    continue;
                }
            }
            if !self.optional_inner_is_boxable_primitive(inner) {
                continue;
            }
            let scalar = if inner == hir_ty {
                let ptr_u8 = IrType::Ptr(Box::new(IrType::U8));
                let (f, out) = match self.type_table.get(inner).map(|t| &t.kind) {
                    Some(TypeKind::Float) => ("haxe_unbox_float_ptr", IrType::F64),
                    Some(TypeKind::Bool) => ("haxe_unbox_bool_ptr", IrType::Bool),
                    _ => ("haxe_unbox_int_ptr", IrType::I64),
                };
                let f = self.get_or_register_extern_function(f, vec![ptr_u8], out.clone());
                let Some(raw) = self
                    .builder
                    .build_call_direct(f, vec![*arg_reg], out.clone())
                else {
                    continue;
                };
                if matches!(out, IrType::I64) {
                    match self.builder.build_cast(raw, IrType::I64, IrType::I32) {
                        Some(v) => v,
                        None => continue,
                    }
                } else {
                    raw
                }
            } else {
                match self.maybe_unbox_optional(*arg_reg, hir_ty, inner) {
                    Some(s) => s,
                    None => continue,
                }
            };
            match formal {
                None => {
                    if let Some(erased) = self.coerce_to_i64(scalar, inner) {
                        *arg_reg = erased;
                    }
                }
                Some(formal) => {
                    let have = self.builder.get_register_type(scalar);
                    *arg_reg = match have {
                        Some(h) if h != formal => {
                            self.builder.build_cast(scalar, h, formal).unwrap_or(scalar)
                        }
                        _ => scalar,
                    };
                }
            }
        }
        self.normalize_dynamic_args_for_erased_formals(func_id, arg_regs, arg_types, skip_first);
    }

    /// `Std.string` of an array whose element type is known statically.
    pub(crate) fn build_array_to_string(
        &mut self,
        array: IrId,
        element_type: TypeId,
    ) -> Option<IrId> {
        let string_ptr = IrType::Ptr(Box::new(IrType::String));
        let ptr_void = IrType::Ptr(Box::new(IrType::Void));
        let enum_symbol = match self
            .type_table
            .get(self.resolve_through_aliases(element_type))
            .map(|t| &t.kind)
        {
            Some(crate::tast::TypeKind::Enum { symbol_id, .. }) => Some(*symbol_id),
            _ => None,
        };
        if let Some(enum_symbol) = enum_symbol {
            let type_id = self.enum_runtime_id(enum_symbol);
            let boxed = self.enum_is_boxed(enum_symbol);
            let func = self.get_or_register_extern_function(
                "haxe_array_to_string_enum",
                vec![ptr_void, IrType::U32, IrType::Bool],
                string_ptr.clone(),
            );
            let tid = self.builder.build_const(IrValue::U32(type_id as u32))?;
            let boxed = self.builder.build_const(IrValue::Bool(boxed))?;
            return self
                .builder
                .build_call_direct(func, vec![array, tid, boxed], string_ptr);
        }
        // Nested arrays print through their slot layout; the untyped
        // formatter cannot tell an inner array from an integer.
        let layout = self.erased_array_slot_layout(element_type, 0);
        if layout & 0xff == 7 && self.array_to_string_fn(element_type) == "haxe_array_to_string" {
            let func = self.get_or_register_extern_function(
                "haxe_array_to_string_layout",
                vec![ptr_void, IrType::U64],
                string_ptr.clone(),
            );
            let layout = self.builder.build_const(IrValue::U64(layout))?;
            return self
                .builder
                .build_call_direct(func, vec![array, layout], string_ptr);
        }
        let func = self.get_or_register_extern_function(
            self.array_to_string_fn(element_type),
            vec![ptr_void],
            string_ptr.clone(),
        );
        self.builder
            .build_call_direct(func, vec![array], string_ptr)
    }

    /// The array formatter for a statically known element type; the untyped
    /// one guesses what each raw slot holds and reads a zero as `null`.
    pub(crate) fn array_to_string_fn(&self, element_type: TypeId) -> &'static str {
        if self.is_null_int_type(element_type) {
            return "haxe_array_to_string_i64";
        }
        let mut ty = element_type;
        for _ in 0..4 {
            match self.type_table.get(ty).map(|t| &t.kind) {
                Some(crate::tast::TypeKind::TypeAlias { target_type, .. }) => ty = *target_type,
                _ => break,
            }
        }
        match self.type_table.get(ty).map(|t| &t.kind) {
            Some(crate::tast::TypeKind::Int) => "haxe_array_to_string_i64",
            Some(crate::tast::TypeKind::Bool) => "haxe_array_to_string_bool",
            Some(crate::tast::TypeKind::Float) => "haxe_array_to_string_f64",
            Some(crate::tast::TypeKind::String) => "haxe_array_to_string_string",
            _ => "haxe_array_to_string",
        }
    }

    /// Like convert_type but returns TypeVar for TypeParameter types that match
    /// a known type param name. This preserves generic type info in function signatures
    /// so the monomorphizer can specialize them.
    pub(crate) fn convert_type_or_type_var(
        &self,
        type_id: crate::tast::TypeId,
        type_param_names: &[String],
    ) -> IrType {
        if !type_param_names.is_empty() {
            if let Some(name) = self.resolve_type_param_name(type_id) {
                if type_param_names.contains(&name) {
                    return IrType::TypeVar(name);
                }
            }
            if let Some(TypeKind::Function {
                params,
                return_type,
                ..
            }) = self.type_table.get(type_id).map(|t| &t.kind)
            {
                return IrType::Function {
                    params: params
                        .iter()
                        .map(|ty| self.convert_type_or_type_var(*ty, type_param_names))
                        .collect(),
                    return_type: Box::new(
                        self.convert_type_or_type_var(*return_type, type_param_names),
                    ),
                    varargs: false,
                };
            }
        }
        self.convert_type(type_id)
    }

    pub(crate) fn current_type_param_names(&self) -> Vec<String> {
        self.builder
            .current_function
            .and_then(|id| self.builder.module.functions.get(&id))
            .map(|function| {
                function
                    .signature
                    .type_params
                    .iter()
                    .map(|param| param.name.clone())
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Convert a value to a string pointer
    /// Uses the appropriate *_to_string MIR wrapper based on the source type.
    /// If hir_type_id is provided and is a TypeParameter, uses tag-based generic dispatch.
    pub(crate) fn convert_to_string_with_hint(
        &mut self,
        value: IrId,
        from_type: &IrType,
        hir_type_id: Option<crate::tast::TypeId>,
    ) -> Option<IrId> {
        if *from_type == IrType::NullInt
            || self.builder.get_register_type(value) == Some(IrType::NullInt)
        {
            return self.convert_to_string(value, &IrType::NullInt);
        }
        // Check HIR type for Array (maps to Ptr(Void) in MIR, indistinguishable from Dynamic)
        if let Some(type_id) = hir_type_id {
            let type_kind = self.type_table.get(type_id).map(|ti| ti.kind.clone());
            // An enum is an i64 in MIR: a heap pointer when a variant carries
            // parameters, else the discriminant. Its name comes from the RTTI.
            if let Some(TypeKind::Enum { symbol_id, .. }) = type_kind.as_ref() {
                if self.symbol_table.get_symbol(*symbol_id).is_some() {
                    let string_ptr = IrType::Ptr(Box::new(IrType::String));
                    let enum_type_id = self.enum_runtime_id(*symbol_id);
                    let as_i64 = if matches!(from_type, IrType::I64) {
                        value
                    } else {
                        self.builder.build_bitcast(value, IrType::I64)?
                    };
                    return if self.enum_is_boxed(*symbol_id) {
                        let tid = self.builder.build_const(IrValue::U32(enum_type_id))?;
                        let ptr = self
                            .builder
                            .build_bitcast(as_i64, IrType::Ptr(Box::new(IrType::I8)))?;
                        let f = self.get_or_register_extern_function(
                            "haxe_enum_to_string_boxed",
                            vec![IrType::U32, IrType::Ptr(Box::new(IrType::I8))],
                            string_ptr.clone(),
                        );
                        self.builder
                            .build_call_direct(f, vec![tid, ptr], string_ptr)
                    } else {
                        let tid = self
                            .builder
                            .build_const(IrValue::I64(enum_type_id as i64))?;
                        let f = self.get_or_register_extern_function(
                            "haxe_enum_to_string",
                            vec![IrType::I64, IrType::I64],
                            string_ptr.clone(),
                        );
                        self.builder
                            .build_call_direct(f, vec![tid, as_i64], string_ptr)
                    };
                }
            }
            if let Some(TypeKind::Array { element_type }) = type_kind.as_ref() {
                return self.build_array_to_string(value, *element_type);
            }
            // An abstract over an array prints as the array it wraps.
            if let Some(TypeKind::Abstract {
                symbol_id,
                underlying,
                ..
            }) = type_kind.as_ref()
            {
                let underlying = underlying
                    .or_else(|| self.type_table.resolve_abstract_underlying(*symbol_id))
                    .map(|u| self.resolve_through_aliases(u));
                if let Some(TypeKind::Array { element_type }) = underlying
                    .and_then(|u| self.type_table.get(u))
                    .map(|t| &t.kind)
                {
                    let element_type = *element_type;
                    return self.build_array_to_string(value, element_type);
                }
            }
        }
        // An anonymous object prints through its box: the stringifier reads
        // the tag, and a raw handle has none.
        if let Some(type_id) = hir_type_id {
            let is_anon = matches!(
                self.type_table
                    .get(self.resolve_through_aliases(type_id))
                    .map(|t| &t.kind),
                Some(TypeKind::Anonymous { .. })
            );
            // An element read from an erased slot holds the handle in an i64.
            let value = if is_anon && matches!(from_type, IrType::I64) {
                self.builder
                    .build_bitcast(value, IrType::Ptr(Box::new(IrType::U8)))?
            } else {
                value
            };
            if is_anon && matches!(from_type, IrType::Ptr(_) | IrType::I64) {
                let dynamic_ty = self.type_table.dynamic_type();
                let boxed = self
                    .maybe_box_value(value, type_id, dynamic_ty)
                    .unwrap_or(value);
                return self.convert_dynamic_to_string(boxed);
            }
        }
        // Check if the HIR type is a TypeParameter — if so, use tag-based dispatch
        // even though the MIR type is I64 (type-erased).
        if let Some(type_id) = hir_type_id {
            if let Some(type_param_name) = self.resolve_type_param_name(type_id) {
                let (tag_reg, metadata) = self.type_param_value_descriptor(type_param_name, 0)?;
                let func_id = self.get_or_register_extern_function(
                    "haxe_value_to_string_with_metadata",
                    vec![IrType::I64, IrType::I32, IrType::U64],
                    IrType::Ptr(Box::new(IrType::String)),
                );
                let val_as_i64 = self
                    .builder
                    .build_bitcast(value, IrType::I64)
                    .unwrap_or(value);
                return self.builder.build_call_direct(
                    func_id,
                    vec![val_as_i64, tag_reg, metadata],
                    IrType::String,
                );
            }
        }
        // A raw-value extern such as `Map.get` hands a String back in an integer
        // or untyped pointer register: the HIR type is the only thing that
        // still says it is a String, not a number or a Dynamic box.
        if let Some(type_id) = hir_type_id {
            // `Map.get` declares `Null<V>`, so the String sits inside an
            // Optional at the call site even though the register is the same
            // pointer either way.
            let names_a_string = {
                let direct = self
                    .type_table
                    .get(type_id)
                    .map(|ti| matches!(ti.kind, TypeKind::String))
                    .unwrap_or(false);
                direct
                    || self
                        .type_table
                        .get(type_id)
                        .and_then(|ti| match ti.kind {
                            TypeKind::Optional { inner_type } => self
                                .type_table
                                .get(inner_type)
                                .map(|inner| matches!(inner.kind, TypeKind::String)),
                            _ => None,
                        })
                        .unwrap_or(false)
            };
            let untyped_ptr = matches!(from_type, IrType::Ptr(inner) if **inner == IrType::Void);
            if (matches!(from_type, IrType::I64 | IrType::U64) || untyped_ptr) && names_a_string {
                let string = self.builder.build_bitcast(value, IrType::String)?;
                return self.normalize_nullable_string(string, &IrType::String);
            }
        }

        // A class that declares `toString` renders through it, which is also
        // how a map reaches the renderer that knows its value type. Everything
        // else declines and keeps the conversion below.
        if let Some(type_id) = hir_type_id {
            let resolved = self.resolve_through_aliases(type_id);
            if let Some(Some(reg)) = self.try_call_tostring(value, resolved) {
                return Some(reg);
            }
        }

        self.convert_to_string(value, from_type)
    }

    /// Keep nullable String values printable without changing their pointer type.
    fn normalize_nullable_string(&mut self, value: IrId, string_ty: &IrType) -> Option<IrId> {
        let bits = self.builder.build_bitcast(value, IrType::I64)?;
        let zero = self.builder.build_const(IrValue::I64(0))?;
        let is_null = self.builder.build_cmp(CompareOp::Eq, bits, zero)?;
        let null_string = self.builder.build_string("null".to_string())?;
        let null_string = if *string_ty == IrType::String {
            null_string
        } else {
            self.builder.build_bitcast(null_string, string_ty.clone())?
        };
        self.builder.build_select(is_null, null_string, value)
    }

    /// Convert a value to a string pointer.
    /// A nullable String renders as the literal "null".
    pub(crate) fn convert_to_string(&mut self, value: IrId, from_type: &IrType) -> Option<IrId> {
        if *from_type == IrType::NullInt {
            let value = self.to_null_int(value)?;
            let string_ptr = IrType::Ptr(Box::new(IrType::String));
            let f = self.get_or_register_extern_function(
                "haxe_null_int_to_string",
                vec![IrType::NullInt],
                string_ptr.clone(),
            );
            return self.builder.build_call_direct(f, vec![value], string_ptr);
        }
        let mir_wrapper = match from_type {
            IrType::I32 | IrType::I64 => "int_to_string",
            IrType::F32 | IrType::F64 => "float_to_string",
            IrType::Bool => "bool_to_string",
            IrType::String => {
                return self.normalize_nullable_string(value, from_type);
            }
            IrType::Ptr(inner) if matches!(inner.as_ref(), IrType::String) => {
                return self.normalize_nullable_string(value, from_type);
            }
            IrType::Ptr(inner) if matches!(inner.as_ref(), IrType::Void) => {
                // Ptr(Void) could be Array, Class or DynBox; the class hint is
                // the only thing that identifies an Array here.
                let is_array = self
                    .class_hint(value)
                    .map(|h| h == "Array")
                    .unwrap_or(false);
                if is_array {
                    let func_id = self.get_or_register_extern_function(
                        "haxe_array_to_string",
                        vec![IrType::Ptr(Box::new(IrType::Void))],
                        IrType::Ptr(Box::new(IrType::String)),
                    );
                    return self.builder.build_call_direct(
                        func_id,
                        vec![value],
                        IrType::Ptr(Box::new(IrType::String)),
                    );
                }
                return self.convert_dynamic_to_string(value);
            }
            IrType::Ptr(_) => {
                return self.convert_dynamic_to_string(value);
            }
            IrType::TypeVar(type_param_name) => {
                // The tag is a placeholder (0) resolved during inlining or
                // monomorphization via type_param_tag_fixups.
                let (tag_reg, metadata) =
                    self.type_param_value_descriptor(type_param_name.clone(), 0)?;
                let func_id = self.get_or_register_extern_function(
                    "haxe_value_to_string_with_metadata",
                    vec![IrType::I64, IrType::I32, IrType::U64],
                    IrType::Ptr(Box::new(IrType::String)),
                );
                let val_as_i64 = self
                    .builder
                    .build_bitcast(value, IrType::I64)
                    .unwrap_or(value);
                return self.builder.build_call_direct(
                    func_id,
                    vec![val_as_i64, tag_reg, metadata],
                    IrType::String,
                );
            }
            IrType::Any => {
                return self.convert_dynamic_to_string(value);
            }
            _ => "int_to_string", // Fallback
        };

        debug!(
            "[CONVERT TO STRING] Using {} for type {:?}",
            mir_wrapper, from_type
        );

        // Declare each wrapper with its own signature, never the caller's type:
        // wrappers are registered by name, so the first caller would otherwise pin
        // the parameter (one `Single` f32 argument would make every later `Float`
        // truncate on the way in). Arg-side coercion widens/narrows to these, and
        // the Cranelift C ABI auto-cast covers I32↔I64 promotion at the call site.
        let param_ty = match mir_wrapper {
            "int_to_string" => IrType::I64,
            "float_to_string" => IrType::F64,
            "bool_to_string" => IrType::Bool,
            _ => from_type.clone(),
        };
        let func_id =
            self.register_stdlib_mir_forward_ref(mir_wrapper, vec![param_ty], IrType::String);

        self.builder
            .build_call_direct(func_id, vec![value], IrType::String)
    }

    /// Convert a dynamic/unknown-type value to string using runtime dispatch.
    /// Calls haxe_std_string_ptr(ptr) which reads DynBox and dispatches to_string.
    pub(crate) fn convert_dynamic_to_string(&mut self, value: IrId) -> Option<IrId> {
        let func_id = self.get_or_register_extern_function(
            "haxe_std_string_ptr",
            vec![IrType::Ptr(Box::new(IrType::U8))],
            IrType::Ptr(Box::new(IrType::String)),
        );

        let ptr_val = self
            .builder
            .build_bitcast(value, IrType::Ptr(Box::new(IrType::U8)))
            .unwrap_or(value);

        self.builder.build_call_direct(
            func_id,
            vec![ptr_val],
            IrType::Ptr(Box::new(IrType::String)),
        )
    }

    /// Box a `Channel<T>` send payload into a self-describing DynamicValue so
    /// the receive side can tag-dispatch (see `haxe_channel_unbox_erased`).
    /// References carry their real class id (keeps `Std.is`/`Type.typeof`
    /// honest); String uses the HaxeString wrapper; primitives take the
    /// extern-boxing path. Only `Channel_send`/`Channel_trySend` route here.
    pub(crate) fn box_channel_payload(
        &mut self,
        value: IrId,
        value_ty: TypeId,
        actual_ty: &IrType,
        expected_ty: &IrType,
    ) -> Option<IrId> {
        use crate::tast::TypeKind;
        let value_kind = self.type_table.get(value_ty).map(|t| t.kind.clone());
        let ptr_u8 = IrType::Ptr(Box::new(IrType::U8));
        match &value_kind {
            Some(TypeKind::Class { .. })
            | Some(TypeKind::Enum { .. })
            | Some(TypeKind::Interface { .. })
            | Some(TypeKind::Anonymous { .. })
            | Some(TypeKind::Array { .. }) => {
                let stable_id = match self.runtime_type_id(value_ty) {
                    0 => value_ty.as_raw(),
                    stable => stable,
                };
                let type_id_const = self.builder.build_const(IrValue::U32(stable_id))?;
                let box_func_id = self.get_or_register_extern_function(
                    "haxe_box_reference_ptr",
                    vec![ptr_u8.clone(), IrType::U32],
                    ptr_u8.clone(),
                );
                self.builder
                    .build_call_direct(box_func_id, vec![value, type_id_const], ptr_u8)
            }
            Some(TypeKind::String) => {
                let value_as_ptr = self
                    .builder
                    .build_bitcast(value, ptr_u8.clone())
                    .unwrap_or(value);
                let box_func_id = self.get_or_register_extern_function(
                    "haxe_box_haxestring_ptr",
                    vec![ptr_u8.clone()],
                    ptr_u8.clone(),
                );
                self.builder
                    .build_call_direct(box_func_id, vec![value_as_ptr], ptr_u8)
            }
            Some(TypeKind::Function { .. }) => self.box_value_for_dynamic(value, value_ty),
            // Primitives (Int/Float/Bool) and anything else take the extern-boxing path.
            _ => self.maybe_box_for_extern_call(value, actual_ty, expected_ty),
        }
    }

    /// Tag-aware unbox for `Channel<T>` receive/tryReceive returns. The payload
    /// is always a self-describing DynamicValue (see `box_channel_payload`).
    /// Mirrors `maybe_unbox_for_extern_return` except in two arms: the erased
    /// I64 arm tag-dispatches via `haxe_channel_unbox_erased` to resolve the
    /// boxed-prim-vs-ref ambiguity, and the reference arm unboxes. A
    /// `tryReceive` reference payload (Ptr(U8) erased, Ptr(Void) concrete)
    /// unboxes null-guarded, so an empty channel (0) resolves to null and
    /// `!= null` keeps working; prim payloads take the typed arms below.
    pub(crate) fn unbox_channel_return(
        &mut self,
        value: IrId,
        resolved_expected: &IrType,
        is_try: bool,
    ) -> Option<IrId> {
        let ptr_u8 = IrType::Ptr(Box::new(IrType::U8));

        // A `Null<Int>` payload: the box or null converts to a `NullInt`.
        if *resolved_expected == IrType::NullInt {
            return self.to_null_int(value);
        }

        if is_try {
            if let IrType::Ptr(inner) = resolved_expected {
                match inner.as_ref() {
                    // Ptr(U8) (erased/inferred) and Ptr(Void) (explicit class, and
                    // Null<prim>) are statically indistinguishable here: a class
                    // payload must unwrap to the raw object ptr, while a Null<prim>
                    // payload must keep its box. Only the DynamicValue tag can tell
                    // them apart, so dispatch at runtime (null-guarded).
                    IrType::Void | IrType::U8 => {
                        let f = self.get_or_register_extern_function(
                            "haxe_channel_unbox_try",
                            vec![ptr_u8.clone()],
                            resolved_expected.clone(),
                        );
                        return self.builder.build_call_direct(
                            f,
                            vec![value],
                            resolved_expected.clone(),
                        );
                    }
                    _ => {}
                }
            }
        }

        // Null<prim> nullable -> inner primitive (same unwrap as maybe_unbox).
        let target_type = match resolved_expected {
            IrType::Ptr(inner) => match inner.as_ref() {
                IrType::I32 | IrType::I64 | IrType::Bool | IrType::F32 | IrType::F64 => {
                    inner.as_ref()
                }
                _ => resolved_expected,
            },
            _ => resolved_expected,
        };

        match target_type {
            IrType::I32 => {
                let f = self.get_or_register_extern_function(
                    "haxe_unbox_int_ptr",
                    vec![ptr_u8],
                    IrType::I64,
                );
                let v = self
                    .builder
                    .build_call_direct(f, vec![value], IrType::I64)?;
                self.builder.build_cast(v, IrType::I64, IrType::I32)
            }
            IrType::I64 => {
                // Erased receive: the DynamicValue tag decides prim value vs raw ref ptr.
                let f = self.get_or_register_extern_function(
                    "haxe_channel_unbox_erased",
                    vec![ptr_u8],
                    IrType::I64,
                );
                self.builder.build_call_direct(f, vec![value], IrType::I64)
            }
            IrType::Bool => {
                let f = self.get_or_register_extern_function(
                    "haxe_unbox_bool_ptr",
                    vec![ptr_u8],
                    IrType::Bool,
                );
                self.builder.build_call_direct(f, vec![value], IrType::Bool)
            }
            IrType::F32 => {
                let f = self.get_or_register_extern_function(
                    "haxe_unbox_float_ptr",
                    vec![ptr_u8],
                    IrType::F64,
                );
                let v = self
                    .builder
                    .build_call_direct(f, vec![value], IrType::F64)?;
                self.builder.build_cast(v, IrType::F64, IrType::F32)
            }
            IrType::F64 => {
                let f = self.get_or_register_extern_function(
                    "haxe_unbox_float_ptr",
                    vec![ptr_u8],
                    IrType::F64,
                );
                self.builder.build_call_direct(f, vec![value], IrType::F64)
            }
            IrType::String => {
                let f = self.get_or_register_extern_function(
                    "haxe_unbox_reference_ptr",
                    vec![ptr_u8],
                    IrType::String,
                );
                self.builder
                    .build_call_direct(f, vec![value], IrType::String)
            }
            // Reference payload (class/enum/anon/array): recover the raw ref and
            // type it as the expected pointer for downstream access.
            other => {
                let ret_ty = if matches!(other, IrType::Ptr(_)) {
                    other.clone()
                } else {
                    ptr_u8.clone()
                };
                let f = self.get_or_register_extern_function(
                    "haxe_unbox_reference_ptr",
                    vec![ptr_u8],
                    ret_ty.clone(),
                );
                self.builder.build_call_direct(f, vec![value], ret_ty)
            }
        }
    }

    pub(crate) fn box_primitive_to_dynamic(&mut self, value: IrId, reg_ty: IrType) -> Option<IrId> {
        let ptr_u8 = IrType::Ptr(Box::new(IrType::U8));
        match reg_ty {
            IrType::NullInt => self.null_int_to_dynamic(value),
            IrType::I32 | IrType::I64 => {
                let v64 = if matches!(reg_ty, IrType::I32) {
                    self.builder.build_cast(value, IrType::I32, IrType::I64)?
                } else {
                    value
                };
                let box_func = self.get_or_register_extern_function(
                    "haxe_box_int_ptr",
                    vec![IrType::I64],
                    ptr_u8.clone(),
                );
                self.builder.build_call_direct(box_func, vec![v64], ptr_u8)
            }
            IrType::F64 | IrType::F32 => {
                let v64 = if matches!(reg_ty, IrType::F32) {
                    self.builder.build_cast(value, IrType::F32, IrType::F64)?
                } else {
                    value
                };
                let box_func = self.get_or_register_extern_function(
                    "haxe_box_float_ptr",
                    vec![IrType::F64],
                    ptr_u8.clone(),
                );
                self.builder.build_call_direct(box_func, vec![v64], ptr_u8)
            }
            IrType::Bool => {
                let v64 = self.builder.build_cast(value, IrType::Bool, IrType::I64)?;
                let box_func = self.get_or_register_extern_function(
                    "haxe_box_bool_ptr",
                    vec![IrType::I64],
                    ptr_u8.clone(),
                );
                self.builder.build_call_direct(box_func, vec![v64], ptr_u8)
            }
            _ => None,
        }
    }

    /// Box a primitive MIR value into a `DynamicValue*` via the
    /// corresponding `haxe_box_*_ptr` runtime helper. Centralised so
    /// the runtime-symbol names live in one place; widening (i32 → i64
    /// for the int boxer) is handled here.
    pub(crate) fn box_primitive_as_dynamic(
        &mut self,
        value: IrId,
        value_ty: IrType,
        kind: PrimBoxKind,
    ) -> Option<IrId> {
        let dyn_ptr = IrType::Ptr(Box::new(IrType::Dynamic));
        if value_ty == IrType::NullInt {
            let boxed = self.null_int_to_dynamic(value)?;
            return self.builder.build_bitcast(boxed, dyn_ptr);
        }
        let (box_fn, box_arg_ty) = match kind {
            PrimBoxKind::Int => ("haxe_box_int_ptr", IrType::I64),
            PrimBoxKind::Float => ("haxe_box_float_ptr", IrType::F64),
            PrimBoxKind::Bool => ("haxe_box_bool_ptr", IrType::Bool),
        };
        let widened = if matches!(kind, PrimBoxKind::Int) && matches!(value_ty, IrType::I32) {
            self.builder.build_cast(value, IrType::I32, IrType::I64)?
        } else {
            value
        };
        let box_id =
            self.get_or_register_extern_function(box_fn, vec![box_arg_ty], dyn_ptr.clone());
        self.builder
            .build_call_direct(box_id, vec![widened], dyn_ptr)
    }

    /// Box a raw value as a DynamicValue* for functions that expect Dynamic parameters.
    /// Resolves TypeParameter types through the current class context.
    /// Returns Some(boxed_reg) on success, None if value is already Dynamic or can't be resolved.
    pub(crate) fn box_value_for_dynamic(&mut self, value: IrId, type_id: TypeId) -> Option<IrId> {
        if matches!(
            self.type_table.get(type_id).map(|t| &t.kind),
            Some(TypeKind::Optional { .. })
        ) && matches!(
            self.type_table
                .get(self.resolve_storage_type(type_id))
                .map(|t| &t.kind),
            Some(TypeKind::Dynamic)
        ) {
            return Some(value);
        }
        if matches!(
            self.type_table.get(type_id).map(|ty| &ty.kind),
            Some(
                TypeKind::Class { .. }
                    | TypeKind::GenericInstance { .. }
                    | TypeKind::Array { .. }
                    | TypeKind::Anonymous { .. }
                    | TypeKind::Interface { .. }
            )
        ) {
            return self.maybe_box_value(value, type_id, self.type_table.dynamic_type());
        }
        let dyn_ptr = IrType::Ptr(Box::new(IrType::Dynamic));

        // Resolve the concrete type — handles TypeParameter through class context
        let concrete_type_id = {
            let type_table = self.type_table;
            if let Some(ti) = type_table.get(type_id) {
                match &ti.kind {
                    crate::tast::TypeKind::TypeParameter { .. } => {
                        if let Some(this_ty) = self.current_this_type {
                            self.resolve_type_param_from_receiver(type_id, this_ty)
                                .unwrap_or(type_id)
                        } else {
                            type_id
                        }
                    }
                    crate::tast::TypeKind::Dynamic => {
                        // Already Dynamic (boxed) — no boxing needed
                        return None;
                    }
                    _ => type_id,
                }
            } else {
                type_id
            }
        };

        // Still a type parameter: the tag is the instance's to fill in.
        if let Some(TypeKind::TypeParameter { symbol_id, .. }) =
            self.type_table.get(concrete_type_id).map(|t| &t.kind)
        {
            let symbol_id = *symbol_id;
            if let Some(boxed) = self.box_type_param_for_dynamic(value, symbol_id) {
                return Some(boxed);
            }
        }

        let ir_type = self.convert_type(concrete_type_id);
        if ir_type == IrType::NullInt
            || self.builder.get_register_type(value) == Some(IrType::NullInt)
        {
            let as_null_int = self.to_null_int(value)?;
            let boxed = self.null_int_to_dynamic(as_null_int)?;
            return self.builder.build_bitcast(boxed, dyn_ptr);
        }
        if self.is_int64_type(concrete_type_id) {
            let box_func = self.get_or_register_extern_function(
                "haxe_box_int64_ptr",
                vec![IrType::I64],
                dyn_ptr.clone(),
            );
            return self
                .builder
                .build_call_direct(box_func, vec![value], dyn_ptr);
        }
        let (is_string, is_enum, is_function, is_class_like) = {
            let type_table = self.type_table;
            let ti = type_table.get(concrete_type_id);
            (
                ti.map(|t| matches!(t.kind, crate::tast::TypeKind::String))
                    .unwrap_or(false),
                ti.map(|t| matches!(t.kind, crate::tast::TypeKind::Enum { .. }))
                    .unwrap_or(false),
                ti.map(|t| matches!(t.kind, crate::tast::TypeKind::Function { .. }))
                    .unwrap_or(false),
                // Class / Interface / Anonymous / Array share the
                // "pointer-with-type_id-header" runtime representation. Without
                // this branch the catch-all below boxes them via
                // `haxe_box_haxestring_ptr`, mis-tagging them as `TYPE_STRING`
                // and breaking `Type.typeof`/`Type.getClass` on the `Dynamic`.
                ti.map(|t| {
                    matches!(
                        t.kind,
                        crate::tast::TypeKind::Class { .. }
                            | crate::tast::TypeKind::Interface { .. }
                            | crate::tast::TypeKind::Anonymous { .. }
                            | crate::tast::TypeKind::Array { .. }
                    )
                })
                .unwrap_or(false),
            )
        };

        // Enum values need haxe_box_reference_ptr to preserve the enum's type_id.
        // Tag with the stable runtime id, not the context-local TypeId, so the
        // box agrees with RTTI registration and with `is`/reflection lookups.
        if is_enum {
            if let Some(TypeKind::Enum { symbol_id, .. }) =
                self.type_table.get(concrete_type_id).map(|t| &t.kind)
                && !self.enum_is_boxed(*symbol_id)
                && self.builder.get_register_type(value) == Some(IrType::I64)
            {
                return self.build_tag_enum_dynamic(*symbol_id, value);
            }
            let type_id_u32 = self.runtime_type_id(concrete_type_id);
            let type_id_const = self.builder.build_const(IrValue::U32(type_id_u32))?;
            let dyn_ptr = IrType::Ptr(Box::new(IrType::Dynamic));
            // Cast the raw i64 discriminant (or boxed enum ptr) to *u8
            let actual_reg_type = self
                .builder
                .get_register_type(value)
                .unwrap_or(ir_type.clone());
            let as_ptr = if matches!(&actual_reg_type, IrType::Ptr(_)) {
                value
            } else {
                self.builder
                    .build_cast(value, actual_reg_type, dyn_ptr.clone())
                    .unwrap_or(value)
            };
            let box_func = self.get_or_register_extern_function(
                "haxe_box_reference_ptr",
                vec![dyn_ptr.clone(), IrType::U32],
                dyn_ptr.clone(),
            );
            return self
                .builder
                .build_call_direct(box_func, vec![as_ptr, type_id_const], dyn_ptr);
        }

        if is_function {
            // Function values are represented as closure pointers at runtime.
            // Normalize to *u8 and tag with TYPE_FUNCTION for Reflect/Type parity.
            let actual_reg_type = self
                .builder
                .get_register_type(value)
                .unwrap_or(ir_type.clone());
            let as_ptr = if matches!(&actual_reg_type, IrType::Ptr(_)) {
                value
            } else if matches!(&actual_reg_type, IrType::Function { .. }) {
                let as_i64 = self
                    .builder
                    .build_bitcast(value, IrType::I64)
                    .unwrap_or(value);
                self.builder
                    .build_cast(as_i64, IrType::I64, dyn_ptr.clone())
                    .unwrap_or(as_i64)
            } else {
                self.builder
                    .build_cast(value, actual_reg_type, dyn_ptr.clone())
                    .unwrap_or(value)
            };
            let box_func = self.get_or_register_extern_function(
                "haxe_box_function_ptr",
                vec![dyn_ptr.clone()],
                dyn_ptr.clone(),
            );
            return self
                .builder
                .build_call_direct(box_func, vec![as_ptr], dyn_ptr);
        }

        if is_class_like {
            // `haxe_box_class_instance` reads the runtime type_id from the
            // instance's `__type_id` header at offset 0 rather than taking a
            // TypeId argument: the TAST TypeId here need not match the IR TypeId
            // in the header (different id namespaces). Header-driven tagging is
            // what lets `Type.typeof`/`Type.getClass` recover the class identity.
            let actual_reg_type = self
                .builder
                .get_register_type(value)
                .unwrap_or(ir_type.clone());
            let as_ptr = if matches!(&actual_reg_type, IrType::Ptr(_)) {
                value
            } else {
                self.builder
                    .build_cast(value, actual_reg_type, dyn_ptr.clone())
                    .unwrap_or(value)
            };
            let box_func = self.get_or_register_extern_function(
                "haxe_box_class_instance",
                vec![dyn_ptr.clone()],
                dyn_ptr.clone(),
            );
            self.builder
                .build_call_direct(box_func, vec![as_ptr], dyn_ptr)
        } else if is_string || matches!(&ir_type, IrType::Ptr(_)) {
            // String, plus any `Ptr` fallback that isn't class/interface/anon/array
            // (e.g. type-erased opaque pointers from extern declarations), boxes as
            // a HaxeString DynamicValue. The register may be I64 (type-erased) even
            // though the resolved type is Ptr.
            let actual_reg_type = self
                .builder
                .get_register_type(value)
                .unwrap_or(ir_type.clone());
            let as_ptr = if matches!(&actual_reg_type, IrType::Ptr(_)) {
                value
            } else {
                // i64 → *u8 cast (for type-erased string pointers)
                self.builder
                    .build_cast(value, actual_reg_type, dyn_ptr.clone())
                    .unwrap_or(value)
            };
            let box_func = self.get_or_register_extern_function(
                "haxe_box_haxestring_ptr",
                vec![dyn_ptr.clone()],
                dyn_ptr.clone(),
            );
            self.builder
                .build_call_direct(box_func, vec![as_ptr], dyn_ptr)
        } else if matches!(&ir_type, IrType::I32) {
            let as_i64 = self
                .builder
                .build_cast(value, IrType::I32, IrType::I64)
                .unwrap_or(value);
            let box_func = self.get_or_register_extern_function(
                "haxe_box_int_ptr",
                vec![IrType::I64],
                dyn_ptr.clone(),
            );
            self.builder
                .build_call_direct(box_func, vec![as_i64], dyn_ptr)
        } else if matches!(&ir_type, IrType::I64) {
            // i64 — box as int (type-erased int or fallback)
            let box_func = self.get_or_register_extern_function(
                "haxe_box_int_ptr",
                vec![IrType::I64],
                dyn_ptr.clone(),
            );
            self.builder
                .build_call_direct(box_func, vec![value], dyn_ptr)
        } else if matches!(&ir_type, IrType::F64) {
            let box_func = self.get_or_register_extern_function(
                "haxe_box_float_ptr",
                vec![IrType::F64],
                dyn_ptr.clone(),
            );
            self.builder
                .build_call_direct(box_func, vec![value], dyn_ptr)
        } else if matches!(&ir_type, IrType::Bool) {
            let box_func = self.get_or_register_extern_function(
                "haxe_box_bool_ptr",
                vec![IrType::Bool],
                dyn_ptr.clone(),
            );
            self.builder
                .build_call_direct(box_func, vec![value], dyn_ptr)
        } else {
            // Unknown type — can't box
            None
        }
    }

    /// Coerce a value to i64 for anonymous object field storage.
    /// Ints pass through, floats are bitcast, pointers are cast to i64.
    pub(crate) fn coerce_to_i64(&mut self, value: IrId, type_id: TypeId) -> Option<IrId> {
        if matches!(
            self.builder.get_register_type(value),
            Some(IrType::TypeVar(_))
        ) {
            return self.builder.build_bitcast(value, IrType::I64);
        }
        let ir_type = self.convert_type(type_id);
        // A `Null<Int>` slot here still holds a box (or null), as the runtime
        // reads these slots.
        if ir_type == IrType::NullInt
            || self.builder.get_register_type(value) == Some(IrType::NullInt)
        {
            let as_null_int = self.to_null_int(value)?;
            let boxed = self.null_int_to_dynamic(as_null_int)?;
            return self.builder.build_bitcast(boxed, IrType::I64);
        }
        match &ir_type {
            IrType::I64 => Some(value),
            IrType::I32 | IrType::U64 | IrType::Bool => {
                self.builder.build_cast(value, ir_type.clone(), IrType::I64)
            }
            IrType::F64 => {
                // Float: bitcast f64 to i64 (preserves bits)
                self.builder.build_bitcast(value, IrType::I64)
            }
            IrType::F32 => {
                let as_f64 = self.builder.build_cast(value, IrType::F32, IrType::F64)?;
                self.builder.build_bitcast(as_f64, IrType::I64)
            }
            IrType::Ptr(_) => self.builder.build_cast(value, ir_type.clone(), IrType::I64),
            _ => self.builder.build_cast(value, ir_type.clone(), IrType::I64),
        }
    }

    /// Reconcile an extern call's native return type with the Haxe-declared
    /// type at the callsite.
    ///
    /// A native `i64` count consumed as Haxe `Int` must narrow to `i32`, and an
    /// `i64`/`f64` mismatch must convert by value. Left at the native width, the
    /// downstream arg-adaptation in `IrBuilder::build_call_direct` treats an
    /// `I64 -> F64` pairing as generic type erasure and bitcasts it.
    ///
    /// Only numeric scalars are reconciled: `Any`/pointer/void declarations
    /// are genuine erased slots where the bits, not the value, are wanted.
    pub(crate) fn reconcile_extern_return(
        &mut self,
        value: IrId,
        native_ty: &IrType,
        declared_ty: &IrType,
    ) -> IrId {
        if native_ty == declared_ty {
            return value;
        }
        // `Null<Int>` meeting a scalar: an Int widens to it, it narrows to a
        // scalar (null reads as 0), and a pointer slot takes a Dynamic.
        if *declared_ty == IrType::NullInt || *native_ty == IrType::NullInt {
            return self.coerce_null_int(value, declared_ty).unwrap_or(value);
        }
        let is_numeric = |t: &IrType| {
            matches!(
                t,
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
            )
        };
        if !is_numeric(native_ty) || !is_numeric(declared_ty) {
            return value;
        }
        self.builder
            .build_cast(value, native_ty.clone(), declared_ty.clone())
            .unwrap_or(value)
    }

    /// Coerce a raw i64 value from anonymous object storage back to the target
    /// type. Inverse of `coerce_to_i64`.
    pub(crate) fn coerce_from_i64(&mut self, value: IrId, type_id: TypeId) -> Option<IrId> {
        let ir_type = self.convert_type(type_id);
        // The slot holds a box, null, or an erased raw Int.
        if ir_type == IrType::NullInt {
            let as_ptr = match self.builder.get_register_type(value) {
                Some(IrType::Ptr(_)) | Some(IrType::NullInt) => value,
                _ => self
                    .builder
                    .build_bitcast(value, IrType::Ptr(Box::new(IrType::U8)))?,
            };
            return self.to_null_int(as_ptr);
        }
        match &ir_type {
            IrType::I64 => Some(value),
            IrType::I32 | IrType::U64 | IrType::Bool => {
                self.builder.build_cast(value, IrType::I64, ir_type.clone())
            }
            IrType::F64 => {
                // i64 -> f64 bitcast (preserves bits)
                self.builder.build_bitcast(value, IrType::F64)
            }
            IrType::F32 => {
                let as_f64 = self.builder.build_bitcast(value, IrType::F64)?;
                self.builder.build_cast(as_f64, IrType::F64, IrType::F32)
            }
            IrType::Ptr(_) => self.builder.build_cast(value, IrType::I64, ir_type.clone()),
            _ => self.builder.build_cast(value, IrType::I64, ir_type.clone()),
        }
    }
}
