//! Resolves enum symbols, variant discriminants, and payload types.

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
    /// Resolve the discriminant value for an enum variant by name.
    /// Looks up the enum type → symbol → variants, then finds the matching variant index.
    pub(crate) fn resolve_enum_variant_discriminant(
        &self,
        enum_type: TypeId,
        variant_name: InternedString,
    ) -> Option<i64> {
        let enum_symbol = self.resolve_enum_symbol(enum_type);

        if let Some(enum_sym) = enum_symbol {
            if let Some(variants) = self.symbol_table.get_enum_variants(enum_sym) {
                for (idx, &variant_id) in variants.iter().enumerate() {
                    if let Some(variant_sym) = self.symbol_table.get_symbol(variant_id) {
                        if variant_sym.name == variant_name {
                            return Some(idx as i64);
                        }
                    }
                }
            }
        }

        // Fallback for an enum_type that maps to no symbol: scan every enum
        // variant in the symbol table for this name.
        let variant_name_str = self.string_interner.get(variant_name)?;
        for sym in self.symbol_table.all_symbols() {
            if sym.kind == crate::tast::symbols::SymbolKind::EnumVariant {
                let sym_name = self.string_interner.get(sym.name).unwrap_or("");
                if sym_name == variant_name_str {
                    if let Some(parent_id) =
                        self.symbol_table.find_parent_enum_for_constructor(sym.id)
                    {
                        if let Some(variants) = self.symbol_table.get_enum_variants(parent_id) {
                            for (idx, &vid) in variants.iter().enumerate() {
                                if vid == sym.id {
                                    return Some(idx as i64);
                                }
                            }
                        }
                    }
                }
            }
        }

        None
    }

    /// Resolve an enum TypeId to its SymbolId
    pub(crate) fn resolve_enum_symbol(&self, enum_type: TypeId) -> Option<SymbolId> {
        let mut current = self.resolve_through_aliases(enum_type);
        for _ in 0..32 {
            match self.type_table.get(current).map(|ty| &ty.kind) {
                Some(TypeKind::Enum { symbol_id, .. }) => return Some(*symbol_id),
                Some(TypeKind::GenericInstance { base_type, .. }) => {
                    current = self.resolve_through_aliases(*base_type);
                }
                Some(TypeKind::Optional { inner_type }) => {
                    current = self.resolve_through_aliases(*inner_type);
                }
                Some(TypeKind::Class { symbol_id, .. })
                    if self
                        .symbol_table
                        .get_symbol(*symbol_id)
                        .is_some_and(|symbol| symbol.kind == crate::tast::SymbolKind::Enum) =>
                {
                    return Some(*symbol_id);
                }
                // Dynamic and primitive types cannot identify an enum.
                _ => return None,
            }
        }
        None
    }

    /// The enum an abstract instance wraps, with the abstract's type arguments
    /// substituted into the enum's.
    pub(crate) fn abstract_enum_instance(&self, ty: TypeId) -> Option<(TypeId, Vec<TypeId>)> {
        let ty = self.resolve_through_aliases(ty);
        let Some(TypeKind::Abstract {
            symbol_id,
            type_args: actual,
            ..
        }) = self.type_table.get(ty).map(|t| &t.kind)
        else {
            return None;
        };
        let declared = self.symbol_table.get_symbol(*symbol_id)?.type_id;
        let Some(TypeKind::Abstract {
            underlying: Some(underlying),
            ..
        }) = self.type_table.get(declared).map(|t| &t.kind)
        else {
            return None;
        };
        // An abstract with no type parameters still wraps the enum's own arguments.
        let params = self
            .symbol_table
            .get_class_type_params(*symbol_id)
            .cloned()
            .unwrap_or_default();
        let mut bindings = BTreeMap::new();
        for (&param, &arg) in params.iter().zip(actual) {
            self.bind_type_parameters(param, arg, &mut bindings, 0);
        }
        let underlying = self.resolve_through_aliases(*underlying);
        let args = match self.type_table.get(underlying).map(|t| &t.kind) {
            Some(TypeKind::Enum { type_args, .. }) => type_args,
            Some(TypeKind::GenericInstance {
                base_type,
                type_args,
                ..
            }) if matches!(
                self.type_table.get(*base_type).map(|t| &t.kind),
                Some(TypeKind::Enum { .. })
            ) =>
            {
                type_args
            }
            _ => return None,
        };
        let args = args
            .iter()
            .map(|&arg| self.resolve_payload_type_id(arg, &bindings, 0))
            .collect();
        Some((underlying, args))
    }

    /// Resolve the concrete IrTypes and TypeIds for an enum variant's fields.
    /// Handles generic type parameter substitution (e.g., Result<Int,String>.Ok → [(I32, IntTypeId)]).
    pub(crate) fn get_enum_variant_field_types(
        &self,
        enum_type: TypeId,
        variant_name: InternedString,
    ) -> Vec<(IrType, TypeId)> {
        // An abstract over a generic enum matches as that enum, its own type
        // arguments substituted into the underlying type.
        let abstract_enum = self.abstract_enum_instance(enum_type);
        let enum_type = abstract_enum.as_ref().map_or(enum_type, |(ty, _)| *ty);
        // Step 1: Resolve enum_type to base enum SymbolId and optional generic type_args
        let (enum_symbol, generic_type_args) = {
            let type_table = self.type_table;
            if let Some(type_info) = type_table.get(enum_type) {
                match &type_info.kind {
                    crate::tast::TypeKind::GenericInstance {
                        base_type,
                        type_args,
                        ..
                    } => {
                        // Generic enum: Result<Int, String>
                        let base_sym =
                            self.symbol_table
                                .get_symbol_from_type(*base_type)
                                .or_else(|| {
                                    if let Some(base_info) = type_table.get(*base_type) {
                                        if let crate::tast::TypeKind::Enum { symbol_id, .. } =
                                            &base_info.kind
                                        {
                                            return Some(*symbol_id);
                                        }
                                    }
                                    None
                                });
                        (base_sym, Some((*base_type, type_args.clone())))
                    }
                    crate::tast::TypeKind::Enum {
                        symbol_id,
                        type_args,
                        ..
                    } => {
                        if !type_args.is_empty() {
                            // Find the base enum type (with TypeParameter type_args) via symbol
                            let base_type = self
                                .symbol_table
                                .get_symbol(*symbol_id)
                                .map(|sym| sym.type_id)
                                .unwrap_or(enum_type);
                            (Some(*symbol_id), Some((base_type, type_args.clone())))
                        } else {
                            (Some(*symbol_id), None)
                        }
                    }
                    _ => {
                        let sym = self.symbol_table.get_symbol_from_type(enum_type);
                        (sym, None)
                    }
                }
            } else {
                (self.symbol_table.get_symbol_from_type(enum_type), None)
            }
        };

        let enum_sym = match enum_symbol {
            Some(s) => s,
            None => return vec![],
        };
        let generic_type_args = match abstract_enum {
            Some((base, arguments)) if !arguments.is_empty() => Some((base, arguments)),
            _ => generic_type_args,
        };

        // Constructor parameters can differ from the enum's parameters and order.
        let generic_type_args = generic_type_args.map(|(base, arguments)| {
            let result = self
                .symbol_table
                .get_enum_variants(enum_sym)
                .and_then(|variants| {
                    variants.iter().find_map(|variant| {
                        let symbol = self.symbol_table.get_symbol(*variant)?;
                        if symbol.name != variant_name {
                            return None;
                        }
                        match self.type_table.get(symbol.type_id).map(|ty| &ty.kind) {
                            Some(TypeKind::Function { return_type, .. }) => Some(*return_type),
                            _ => None,
                        }
                    })
                })
                .unwrap_or(base);
            (result, arguments)
        });

        // Step 2: Find the variant by name and get its field TypeIds from HIR
        let variant_name_str = self.string_interner.get(variant_name).unwrap_or("");
        for (_type_id, type_decl) in self.current_hir_types.iter() {
            if let HirTypeDecl::Enum(enum_decl) = type_decl {
                if enum_decl.symbol_id == enum_sym {
                    for variant in &enum_decl.variants {
                        let vname = self.string_interner.get(variant.name).unwrap_or("");
                        if vname == variant_name_str {
                            return variant
                                .fields
                                .iter()
                                .map(|field| {
                                    let ir_type =
                                        self.resolve_field_type(field.ty, &generic_type_args);
                                    let type_id =
                                        self.resolve_field_type_id(field.ty, &generic_type_args);
                                    (ir_type, type_id)
                                })
                                .collect();
                        }
                    }
                }
            }
        }

        // Step 3: Fallback — symbol table lookup for imported enums
        if let Some(variants) = self.symbol_table.get_enum_variants(enum_sym) {
            for &variant_id in variants.iter() {
                if let Some(variant_sym) = self.symbol_table.get_symbol(variant_id) {
                    if variant_sym.name == variant_name {
                        let type_table = self.type_table;
                        if let Some(type_info) = type_table.get(variant_sym.type_id) {
                            if let crate::tast::core::TypeKind::Function { params, .. } =
                                &type_info.kind
                            {
                                return params
                                    .iter()
                                    .map(|p| {
                                        let ir_type =
                                            self.resolve_field_type(*p, &generic_type_args);
                                        let type_id =
                                            self.resolve_field_type_id(*p, &generic_type_args);
                                        (ir_type, type_id)
                                    })
                                    .collect();
                            }
                        }
                    }
                }
            }
        }

        vec![]
    }

    /// Which payloads of `variant` are declared at a type parameter: erased
    /// slots, holding a word under `RAYZOR_ERASED_WORDS`.
    pub(crate) fn enum_variant_erased_fields(
        &self,
        enum_type: TypeId,
        variant_name: InternedString,
    ) -> Vec<bool> {
        // An abstract over an enum reads its underlying enum's payloads.
        let enum_type = self
            .abstract_enum_instance(enum_type)
            .map_or(enum_type, |(underlying, _)| underlying);
        self.resolve_enum_symbol(enum_type)
            .and_then(|enum_sym| self.symbol_table.get_enum_variants(enum_sym))
            .and_then(|variants| {
                variants.iter().copied().find(|v| {
                    self.symbol_table
                        .get_symbol(*v)
                        .is_some_and(|s| s.name == variant_name)
                })
            })
            .map_or_else(Vec::new, |v| self.variant_erased_fields(v))
    }

    pub(crate) fn variant_erased_fields(&self, variant: SymbolId) -> Vec<bool> {
        let ty = self.symbol_table.get_symbol(variant).map(|s| s.type_id);
        match ty.and_then(|ty| self.type_table.get(ty)).map(|t| &t.kind) {
            Some(TypeKind::Function { params, .. }) => params
                .iter()
                .map(|p| {
                    matches!(
                        self.type_table.get(*p).map(|t| &t.kind),
                        Some(TypeKind::TypeParameter { .. })
                    )
                })
                .collect(),
            _ => Vec::new(),
        }
    }

    pub(crate) fn get_enum_variant_field_count(
        &self,
        enum_symbol: SymbolId,
        variant_idx: usize,
    ) -> usize {
        // First check current module's HIR types
        for (_type_id, type_decl) in self.current_hir_types.iter() {
            if let HirTypeDecl::Enum(enum_decl) = type_decl {
                if enum_decl.symbol_id == enum_symbol {
                    if let Some(variant) = enum_decl.variants.get(variant_idx) {
                        return variant.fields.len();
                    }
                }
            }
        }
        // Fallback: check symbol table for enums from other modules (e.g. StdTypes.hx)
        if let Some(variants) = self.symbol_table.get_enum_variants(enum_symbol) {
            if let Some(&variant_id) = variants.get(variant_idx) {
                if let Some(variant_sym) = self.symbol_table.get_symbol(variant_id) {
                    let type_table = self.type_table;
                    if let Some(type_info) = type_table.get(variant_sym.type_id) {
                        if let crate::tast::core::TypeKind::Function { params, .. } =
                            &type_info.kind
                        {
                            return params.len();
                        }
                    }
                }
            }
        }
        0 // Default: no fields
    }
}
