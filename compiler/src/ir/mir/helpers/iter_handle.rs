//! Iteration handles: how a value reaches a slot typed `Iterable<T>`/`Iterator<T>`.
//!
//! `Iterator<T>` and `Iterable<T>` are structural — `StdTypes.hx` declares them as
//! anonymous structures of methods, not classes — so a value typed as either
//! carries nothing a call can dispatch through. An `Array` in particular is a
//! bare `HaxeArray`, whose first word is its data pointer rather than a type id,
//! so nothing about it can be recovered at run time.
//!
//! What the concrete type IS, though, is known where the value crosses into the
//! protocol-typed slot. A handle is built there, carrying the collection
//! alongside the three entry points a loop needs:
//!
//! ```text
//! [0]  tag       ITER_HANDLE_TAG
//! [8]  obj       the collection, or the iterator itself
//! [16] iterator  returns obj's iterator; null when obj already IS the iterator
//! [24] hasNext   on the iterator that slot 16 returns
//! [32] next      on that same iterator
//! [40] source    ITER_SOURCE_ARRAY when obj is an array, ITER_SOURCE_ARRAY_BOX
//!                when it is a Dynamic box holding one, else 0
//! ```
//!
//! Slots 24 and 32 describe the iterator slot 16 produces, which is why the
//! iterator is fetched at loop entry rather than at the boundary: the same
//! `Iterable` value then iterates from the start every time it is looped over.
//!
//! The tag is what makes partial coverage safe. A receiver that reaches a loop
//! without passing a boundary has no handle, and the loop checks the tag before
//! reading any slot, so it iterates zero times instead of calling through a
//! collection's length field.

use super::*;
use crate::tast::core::AnonymousField;

/// Marks an allocation as an iteration handle. Loops read it before trusting any
/// other slot, so it must not collide with a plausible first word of anything
/// else that can arrive in a protocol-typed slot.
pub(crate) const ITER_HANDLE_TAG: i64 = 0x52_5A_49_54_45_52_00_01;

/// Slot 40 of a handle over a raw array, which is what `Std.string` of the
/// handle prints. The runtime reads the same values (`iter_handle.rs`).
const ITER_SOURCE_ARRAY: i64 = 1;

/// Total bytes: tag, object, three entry points and the source.
const ITER_HANDLE_SIZE: u64 = 48;

/// Which protocol a type names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum IterProtocol {
    /// Declares `iterator()`.
    Iterable,
    /// Declares `hasNext()` and `next()`.
    Iterator,
}

/// What a structure's `next` closure answers, which fixes how the runtime
/// hands its result to a consumer that reads words.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum IterElement {
    Word,
    Int,
    Int64,
    Float,
    Bool,
}

impl IterElement {
    /// The runtime entry that steps an iterator value of this element type.
    fn next_entry(self) -> &'static str {
        match self {
            Self::Word => "rayzor_iter_value_next",
            Self::Int => "rayzor_iter_value_next_int",
            Self::Int64 => "rayzor_iter_value_next_int64",
            Self::Float => "rayzor_iter_value_next_float",
            Self::Bool => "rayzor_iter_value_next_bool",
        }
    }
}

/// How a concrete value supplies the protocol.
#[derive(Debug, Clone)]
pub(crate) enum IterSource {
    /// A `HaxeArray`, iterated through the array iterator wrappers.
    Array,
    /// A class declaring `iterator()`; the iterator's own class is named so
    /// `hasNext`/`next` resolve against it rather than against the collection.
    ClassIterable {
        class_sym: SymbolId,
        iterator_class: Option<SymbolId>,
        element: IterElement,
    },
    /// A class that is itself an iterator.
    ClassIterator { class_sym: SymbolId },
    /// A stdlib iterator recognised from the register's class hint, for a value
    /// whose static type says only `Dynamic` — the shape `a.iterator()` has.
    StdlibIterator {
        has_next: String,
        has_next_is_mir: bool,
        next: String,
        next_is_mir: bool,
    },
    /// A map, which supplies its values. They are copied into an array when the
    /// handle is built, and the array iterator wrappers carry it from there --
    /// the same reading of a map that the `for`-in form takes.
    MapValues { values_fn: &'static str },
    /// A Dynamic: its box says at run time whether it holds an array or an
    /// array iterator, so the runtime builds the handle, given the array
    /// wrappers' entry points. Anything else yields no handle.
    Dynamic,
    /// A structure `{ iterator: f }`: the runtime reads the closure. When `f`
    /// is declared to return a class, that class's methods step the result.
    AnonIterable {
        iterator_class: Option<SymbolId>,
        element: IterElement,
    },
    /// A structure `{ hasNext: f, next: f }`, stepped through its closures.
    AnonIterator { element: IterElement },
}

impl<'a> HirToMirContext<'a> {
    /// The protocol `type_id` names, if it names one.
    ///
    /// Matched by name: `Iterator` and `Iterable` are the language's own two
    /// protocol shapes, so their slots are fixed rather than derived from a
    /// canonical ordering over arbitrary structures.
    pub(crate) fn iter_protocol_of(&self, type_id: TypeId) -> Option<IterProtocol> {
        let type_table = self.type_table;
        let mut tid = type_id;
        let mut seen = BTreeSet::new();
        loop {
            if !seen.insert(tid) {
                return None;
            }
            let ty = type_table.get(tid)?;
            // A type parameter constrained to a protocol holds that protocol's
            // handles, built where a value crosses into it.
            if let TypeKind::TypeParameter { constraints, .. } = &ty.kind {
                return constraints.iter().find_map(|c| self.iter_protocol_of(*c));
            }
            let sym = match &ty.kind {
                TypeKind::Class { symbol_id, .. }
                | TypeKind::Interface { symbol_id, .. }
                | TypeKind::TypeAlias { symbol_id, .. } => Some(*symbol_id),
                TypeKind::GenericInstance { base_type, .. } => {
                    tid = *base_type;
                    continue;
                }
                _ => None,
            };
            let name = sym
                .and_then(|s| self.symbol_table.get_symbol(s))
                .and_then(|s| self.string_interner.get(s.name));
            match name {
                Some("Iterator") | Some("KeyValueIterator") => return Some(IterProtocol::Iterator),
                Some("Iterable") => return Some(IterProtocol::Iterable),
                _ => {}
            }
            // Follow aliases and transparent abstract wrappers to the protocol.
            match &ty.kind {
                TypeKind::TypeAlias { target_type, .. } => tid = *target_type,
                TypeKind::Abstract {
                    symbol_id,
                    underlying,
                    ..
                } => {
                    // An abstract with its own protocol uses those methods;
                    // a transparent wrapper keeps the underlying handle.
                    if ["iterator", "hasNext", "next"].iter().any(|name| {
                        let name = self.string_interner.intern(name);
                        self.class_method_symbols.contains_key(&(*symbol_id, name))
                            || self.class_method_by_name.contains_key(&(*symbol_id, name))
                    }) {
                        return None;
                    }
                    tid = underlying
                        .or_else(|| type_table.resolve_abstract_underlying(*symbol_id))?;
                }
                _ => return None,
            }
        }
    }

    /// Classify the concrete type a value has where it crosses into a
    /// protocol-typed slot. `None` means no handle can be built, and the value
    /// is left exactly as it is today.
    pub(crate) fn iter_source_of(&self, type_id: TypeId) -> Option<IterSource> {
        let type_table = self.type_table;
        let mut tid = type_id;
        let mut seen = BTreeSet::new();
        loop {
            if !seen.insert(tid) {
                return None;
            }
            let ty = type_table.get(tid)?;
            match &ty.kind {
                TypeKind::Array { .. } => return Some(IterSource::Array),
                TypeKind::Map { key_type, .. } => {
                    return Some(IterSource::MapValues {
                        values_fn: self.map_values_fn_for_key(*key_type)?,
                    });
                }
                TypeKind::Class { symbol_id, .. } => {
                    let class_sym = *symbol_id;
                    let name = self
                        .symbol_table
                        .get_symbol(class_sym)
                        .and_then(|s| self.string_interner.get(s.name));
                    if name == Some("Array") {
                        return Some(IterSource::Array);
                    }
                    // The three concrete map containers supply their values, which
                    // is the reading `for`-in takes of them. This precedes the
                    // method probes below because a map declares `iterator()` as
                    // well, and that one returns a structure rather than a class,
                    // so it names no entry points.
                    match name {
                        Some("IntMap") => {
                            return Some(IterSource::MapValues {
                                values_fn: "haxe_intmap_values_to_array",
                            });
                        }
                        Some("StringMap") => {
                            return Some(IterSource::MapValues {
                                values_fn: "haxe_stringmap_values_to_array",
                            });
                        }
                        Some("ObjectMap") => {
                            return Some(IterSource::MapValues {
                                values_fn: "haxe_objectmap_values_to_array",
                            });
                        }
                        _ => {}
                    }
                    let has = |m: &str| {
                        let interned = self.string_interner.intern(m);
                        self.class_method_symbols
                            .contains_key(&(class_sym, interned))
                            || self
                                .class_method_by_name
                                .contains_key(&(class_sym, interned))
                    };
                    if has("hasNext") && has("next") {
                        return Some(IterSource::ClassIterator { class_sym });
                    }
                    if has("iterator") {
                        return Some(IterSource::ClassIterable {
                            class_sym,
                            iterator_class: self.iterator_class_of(class_sym),
                            element: self
                                .iterator_method_type(class_sym)
                                .map_or(IterElement::Word, |ty| self.iterable_element_of(ty)),
                        });
                    }
                    return None;
                }
                TypeKind::Anonymous { fields } => {
                    let has = |m: &str| {
                        let interned = self.string_interner.intern(m);
                        fields.iter().any(|f| f.name == interned)
                    };
                    if has("hasNext") && has("next") {
                        return Some(IterSource::AnonIterator {
                            element: self.next_field_element(fields),
                        });
                    }
                    let iterator_name = self.string_interner.intern("iterator");
                    if let Some(field) = fields.iter().find(|f| f.name == iterator_name) {
                        return Some(IterSource::AnonIterable {
                            iterator_class: self.returned_iterator_class(field.type_id),
                            element: self.iterable_element_of(field.type_id),
                        });
                    }
                    return None;
                }
                TypeKind::TypeAlias { target_type, .. } => tid = *target_type,
                TypeKind::GenericInstance { base_type, .. } => tid = *base_type,
                // An abstract is its underlying value at run time, so a value
                // that reaches a protocol slot through one supplies the protocol
                // the way that underlying type does.
                TypeKind::Abstract {
                    symbol_id,
                    underlying,
                    type_args,
                } => {
                    // An instantiation records its arguments and leaves the
                    // underlying off, so the underlying is read from the
                    // declaration the symbol carries.
                    let declared = match underlying {
                        Some(u) => Some(*u),
                        None => match self
                            .symbol_table
                            .get_symbol(*symbol_id)
                            .and_then(|s| type_table.get(s.type_id))
                            .map(|t| &t.kind)
                        {
                            Some(TypeKind::Abstract { underlying, .. }) => *underlying,
                            _ => None,
                        },
                    }?;
                    // `abstract Foo<T>(T)` names its own parameter as the
                    // underlying, and an instantiation binds that parameter in
                    // `type_args` rather than substituting it. One parameter says
                    // which binding that is; several do not, so the walk keeps the
                    // parameter and classifies nothing. This is the rule
                    // `convert_type` reads a generic abstract's representation by.
                    tid = match type_table.get(declared).map(|t| &t.kind) {
                        Some(TypeKind::TypeParameter { .. }) if type_args.len() == 1 => {
                            type_args[0]
                        }
                        _ => declared,
                    };
                }
                _ => return None,
            }
        }
    }

    /// Which runtime call copies a map's values into an array, chosen by the key
    /// type the way the map form of `for`-in chooses it.
    ///
    /// `None` for an enum key, whose container is a balanced tree rather than one
    /// of the three hash maps, so nothing is classified for it.
    fn map_values_fn_for_key(&self, key_type: TypeId) -> Option<&'static str> {
        match self.type_table.get(key_type).map(|t| &t.kind) {
            Some(TypeKind::Int) | Some(TypeKind::Bool) => Some("haxe_intmap_values_to_array"),
            Some(TypeKind::String) => Some("haxe_stringmap_values_to_array"),
            Some(TypeKind::Enum { .. }) => None,
            _ => Some("haxe_objectmap_values_to_array"),
        }
    }

    /// The element a scalar type names, or `Word`.
    fn iter_element_of(&self, ty: TypeId) -> IterElement {
        let mut tid = ty;
        for _ in 0..8 {
            let Some(t) = self.type_table.get(tid) else {
                break;
            };
            match &t.kind {
                TypeKind::Int => return IterElement::Int,
                TypeKind::Float => return IterElement::Float,
                TypeKind::Bool => return IterElement::Bool,
                TypeKind::TypeAlias { target_type, .. } => tid = *target_type,
                TypeKind::Abstract {
                    symbol_id,
                    underlying,
                    ..
                } => {
                    let named = self
                        .symbol_table
                        .get_symbol(*symbol_id)
                        .and_then(|s| self.string_interner.get(s.name));
                    if named == Some("Int64") {
                        return IterElement::Int64;
                    }
                    match underlying {
                        Some(u) => tid = *u,
                        None => break,
                    }
                }
                _ => break,
            }
        }
        IterElement::Word
    }

    /// The element a structure's `next` field answers.
    fn next_field_element(&self, fields: &[AnonymousField]) -> IterElement {
        let next_name = self.string_interner.intern("next");
        fields
            .iter()
            .find(|f| f.name == next_name)
            .and_then(|f| match &self.type_table.get(f.type_id)?.kind {
                TypeKind::Function { return_type, .. } => Some(self.iter_element_of(*return_type)),
                _ => None,
            })
            .unwrap_or(IterElement::Word)
    }

    /// The element an `Iterable` field or method of function type `fn_ty`
    /// hands out: the one its returned iterator steps through.
    fn iterable_element_of(&self, fn_ty: TypeId) -> IterElement {
        let Some(TypeKind::Function { return_type, .. }) =
            self.type_table.get(fn_ty).map(|t| &t.kind)
        else {
            return IterElement::Word;
        };
        let mut tid = *return_type;
        for _ in 0..8 {
            let Some(t) = self.type_table.get(tid) else {
                break;
            };
            match &t.kind {
                TypeKind::Anonymous { fields } => return self.next_field_element(fields),
                TypeKind::TypeAlias {
                    target_type,
                    type_args,
                    ..
                } => match type_args.first() {
                    Some(arg) if self.iter_protocol_of(tid) == Some(IterProtocol::Iterator) => {
                        return self.iter_element_of(*arg);
                    }
                    _ => tid = *target_type,
                },
                TypeKind::GenericInstance {
                    base_type,
                    type_args,
                    ..
                } => match type_args.first() {
                    Some(arg)
                        if self.iter_protocol_of(*base_type) == Some(IterProtocol::Iterator) =>
                    {
                        return self.iter_element_of(*arg);
                    }
                    _ => tid = *base_type,
                },
                _ => break,
            }
        }
        IterElement::Word
    }

    /// The type of a class's `iterator()` method.
    fn iterator_method_type(&self, class_sym: SymbolId) -> Option<TypeId> {
        let iterator_name = self.string_interner.intern("iterator");
        let method_sym = self
            .class_method_symbols
            .get(&(class_sym, iterator_name))
            .copied()
            .or_else(|| {
                self.class_method_by_name
                    .get(&(class_sym, iterator_name))
                    .copied()
            })?;
        Some(self.symbol_table.get_symbol(method_sym)?.type_id)
    }

    /// The class a collection's `iterator()` returns, read off the method's own
    /// declared return type.
    fn iterator_class_of(&self, class_sym: SymbolId) -> Option<SymbolId> {
        let iterator_name = self.string_interner.intern("iterator");
        let method_sym = self
            .class_method_symbols
            .get(&(class_sym, iterator_name))
            .copied()
            .or_else(|| {
                self.class_method_by_name
                    .get(&(class_sym, iterator_name))
                    .copied()
            })?;
        self.returned_iterator_class(self.symbol_table.get_symbol(method_sym)?.type_id)
    }

    /// The class a function type returns; `Iterator<T>` names the protocol,
    /// not a class with entry points.
    fn returned_iterator_class(&self, fn_ty: TypeId) -> Option<SymbolId> {
        let TypeKind::Function { return_type, .. } = &self.type_table.get(fn_ty)?.kind else {
            return None;
        };
        if self.iter_protocol_of(*return_type).is_some() {
            return None;
        }
        let mut ty = *return_type;
        for _ in 0..4 {
            match &self.type_table.get(ty)?.kind {
                TypeKind::Class { symbol_id, .. } => return Some(*symbol_id),
                TypeKind::GenericInstance { base_type, .. } => ty = *base_type,
                _ => return None,
            }
        }
        None
    }

    /// The entry point for one protocol method on one class, as a thunk that can
    /// sit in a handle slot.
    ///
    /// Slots hold thunks rather than raw methods because indirect calls use the
    /// closure ABI on every backend, so a bare `(this, args)` method placed in a
    /// slot would read its receiver as the environment.
    fn iter_thunk_for_class(&mut self, class_sym: SymbolId, method: &str) -> Option<IrFunctionId> {
        let class = self.symbol_table.get_symbol(class_sym)?;
        if class
            .qualified_name
            .and_then(|name| self.string_interner.get(name))
            == Some("haxe.iterators.ArrayIterator")
        {
            let (name, ret) = match method {
                "hasNext" => ("ArrayIterator_hasNext", IrType::I32),
                "next" => ("ArrayIterator_next", IrType::I64),
                _ => return None,
            };
            return self.iter_thunk_for_runtime(name, true, ret);
        }
        let interned = self.string_interner.intern(method);
        let method_sym = self
            .class_method_symbols
            .get(&(class_sym, interned))
            .copied()
            .or_else(|| {
                self.class_method_by_name
                    .get(&(class_sym, interned))
                    .copied()
            })?;
        let func_id = self
            .function_map
            .get(&method_sym)
            .copied()
            .or_else(|| self.external_function_map.get(&method_sym).copied())?;
        if method == "next"
            && crate::debug_flags::erased_words()
            && let Some(thunk) = self.iter_word_next_thunk(method_sym, func_id)
        {
            return Some(thunk);
        }
        self.ensure_vtable_dispatch_thunk(func_id)
            .or_else(|| self.ensure_cross_module_dispatch_thunk(method_sym, func_id))
    }

    /// `(env, this) -> word` over a class's `next`: a handle's `next` yields a
    /// word under `RAYZOR_ERASED_WORDS`, whatever the method returns.
    fn iter_word_next_thunk(
        &mut self,
        method_sym: SymbolId,
        func_id: IrFunctionId,
    ) -> Option<IrFunctionId> {
        let name = {
            let symbol = self.symbol_table.get_symbol(method_sym)?;
            let qname = self
                .string_interner
                .get(symbol.qualified_name.unwrap_or(symbol.name))?;
            let sanitized: String = qname
                .chars()
                .map(|c| if c.is_alphanumeric() { c } else { '_' })
                .collect();
            format!("__iter_word_next__{sanitized}")
        };
        if let Some((id, _)) = self
            .builder
            .module
            .functions
            .iter()
            .find(|(_, f)| f.name == name)
        {
            return Some(*id);
        }
        let ret = match self.builder.module.functions.get(&func_id) {
            Some(function) => function.signature.return_type.clone(),
            None => {
                let ty = self.symbol_table.get_symbol(method_sym)?.type_id;
                let (_, ret) = self.resolve_function_type_signature(ty)?;
                self.convert_type(ret)
            }
        };
        let ptr_u8 = IrType::Ptr(Box::new(IrType::U8));
        let ptr_void = IrType::Ptr(Box::new(IrType::Void));
        let sig = FunctionSignatureBuilder::new()
            .param("env".to_owned(), ptr_u8)
            .param("this".to_owned(), ptr_void)
            .returns(IrType::I64)
            .calling_convention(CallingConvention::Haxe)
            .build();
        let symbol = SymbolId::from_raw(u32::MAX - 9000 - self.next_wrapper_id);
        self.next_wrapper_id += 1;
        let saved_function = self.builder.current_function;
        let saved_block = self.builder.current_block;
        let saved_symbols = std::mem::take(&mut self.symbol_map);
        let saved_boxes = std::mem::take(&mut self.boxed_value_regs);
        let id = self.builder.start_function(symbol, name, sig);
        let body = (|| {
            let this = self.builder.current_function()?.get_param_reg(1)?;
            let value = self
                .builder
                .build_call_direct(func_id, vec![this], ret.clone())?;
            let word = self.into_word(value)?;
            let word = self.coerce_reg_to(word, &IrType::I64)?;
            self.builder.build_return(Some(word))
        })();
        self.builder.finish_function();
        self.builder.current_function = saved_function;
        self.builder.current_block = saved_block;
        self.symbol_map = saved_symbols;
        self.boxed_value_regs = saved_boxes;
        body.map(|_| id)
    }

    /// The entry point for a stdlib iterator method named by its runtime symbol.
    fn iter_thunk_for_runtime(
        &mut self,
        name: &str,
        is_mir: bool,
        ret: IrType,
    ) -> Option<IrFunctionId> {
        let ptr_void = IrType::Ptr(Box::new(IrType::Void));
        let func_id = if is_mir {
            self.register_stdlib_mir_forward_ref(name, vec![ptr_void], ret)
        } else {
            self.get_or_register_extern_function(name, vec![ptr_void], ret)
        };
        self.ensure_vtable_dispatch_thunk(func_id).or(Some(func_id))
    }

    /// The entry point for one of the array iterator wrappers.
    fn iter_thunk_for_wrapper(
        &mut self,
        name: &str,
        params: Vec<IrType>,
        ret: IrType,
    ) -> Option<IrFunctionId> {
        let func_id = self.register_stdlib_mir_forward_ref(name, params, ret);
        self.ensure_vtable_dispatch_thunk(func_id).or(Some(func_id))
    }

    /// Build a handle over `obj_reg`, whose concrete type is `source`.
    ///
    /// `None` leaves the caller's value untouched, so a source whose entry points
    /// cannot all be named produces no handle rather than a half-filled one.
    pub(crate) fn build_iter_handle(&mut self, obj_reg: IrId, source: &IterSource) -> Option<IrId> {
        let ptr_void = IrType::Ptr(Box::new(IrType::Void));
        if matches!(source, IterSource::Dynamic) {
            return self.build_iter_handle_from_dynamic(obj_reg);
        }
        // A map hands its values over as an array, and from there the handle
        // carries an array like any other. The copy is taken here, where the map
        // itself is in hand, because the wrappers the slots below name read an
        // array and nothing else.
        let obj_reg = match source {
            IterSource::MapValues { values_fn } => {
                let values_fn = *values_fn;
                let map_ptr = {
                    let ty = self
                        .builder
                        .get_register_type(obj_reg)
                        .unwrap_or(IrType::I64);
                    if matches!(ty, IrType::Ptr(_)) {
                        obj_reg
                    } else {
                        self.builder.build_bitcast(obj_reg, ptr_void.clone())?
                    }
                };
                let values = self.get_or_register_extern_function(
                    values_fn,
                    vec![ptr_void.clone()],
                    ptr_void.clone(),
                );
                self.builder
                    .build_call_direct(values, vec![map_ptr], ptr_void.clone())?
            }
            _ => obj_reg,
        };
        let (iterator_fn, has_next_fn, next_fn) = match source {
            IterSource::Array | IterSource::MapValues { .. } => (
                Some(self.iter_thunk_for_wrapper(
                    "array_iterator",
                    vec![ptr_void.clone()],
                    ptr_void.clone(),
                )?),
                self.iter_thunk_for_wrapper(
                    "ArrayIterator_hasNext",
                    vec![ptr_void.clone()],
                    IrType::I32,
                )?,
                self.iter_thunk_for_wrapper(
                    "ArrayIterator_next",
                    vec![ptr_void.clone()],
                    IrType::I64,
                )?,
            ),
            IterSource::ClassIterable {
                class_sym,
                iterator_class,
                element,
            } => match *iterator_class {
                Some(it_class) => (
                    Some(self.iter_thunk_for_class(*class_sym, "iterator")?),
                    self.iter_thunk_for_class(it_class, "hasNext")?,
                    self.iter_thunk_for_class(it_class, "next")?,
                ),
                // `iterator():Iterator<T>` answers a handle or a structure,
                // which the runtime steps.
                None => (
                    Some(self.iter_thunk_for_class(*class_sym, "iterator")?),
                    self.iter_thunk_for_runtime("rayzor_iter_value_has_next", false, IrType::I32)?,
                    self.iter_thunk_for_runtime(element.next_entry(), false, IrType::I64)?,
                ),
            },
            IterSource::ClassIterator { class_sym } => (
                None,
                self.iter_thunk_for_class(*class_sym, "hasNext")?,
                self.iter_thunk_for_class(*class_sym, "next")?,
            ),
            IterSource::StdlibIterator {
                has_next,
                has_next_is_mir,
                next,
                next_is_mir,
            } => {
                let hn =
                    self.iter_thunk_for_runtime(&has_next.clone(), *has_next_is_mir, IrType::I32)?;
                let nx = self.iter_thunk_for_runtime(&next.clone(), *next_is_mir, IrType::I64)?;
                (None, hn, nx)
            }
            IterSource::AnonIterable {
                iterator_class,
                element,
            } => {
                let make = self.iter_thunk_for_runtime(
                    "rayzor_anon_iterable_iterator",
                    false,
                    ptr_void.clone(),
                )?;
                let by_class = iterator_class.and_then(|class| {
                    Some((
                        self.iter_thunk_for_class(class, "hasNext")?,
                        self.iter_thunk_for_class(class, "next")?,
                    ))
                });
                let (has_next, next) = match by_class {
                    Some(pair) => pair,
                    None => (
                        self.iter_thunk_for_runtime(
                            "rayzor_iter_value_has_next",
                            false,
                            IrType::I32,
                        )?,
                        self.iter_thunk_for_runtime(element.next_entry(), false, IrType::I64)?,
                    ),
                };
                (Some(make), has_next, next)
            }
            IterSource::AnonIterator { element } => (
                None,
                self.iter_thunk_for_runtime("rayzor_iter_value_has_next", false, IrType::I32)?,
                self.iter_thunk_for_runtime(element.next_entry(), false, IrType::I64)?,
            ),
            IterSource::Dynamic => return self.build_iter_handle_from_dynamic(obj_reg),
        };

        let malloc_fn = self.get_or_register_extern_function(
            "malloc",
            vec![IrType::U64],
            IrType::Ptr(Box::new(IrType::U8)),
        );
        let size_reg = self.builder.build_const(IrValue::U64(ITER_HANDLE_SIZE))?;
        let handle = self.builder.build_call_direct(
            malloc_fn,
            vec![size_reg],
            IrType::Ptr(Box::new(IrType::U8)),
        )?;

        let tag = self.builder.build_const(IrValue::I64(ITER_HANDLE_TAG))?;
        self.builder.build_store(handle, tag);

        let obj_as_i64 = {
            let obj_ty = self
                .builder
                .get_register_type(obj_reg)
                .unwrap_or(IrType::I64);
            if matches!(obj_ty, IrType::Ptr(_)) {
                self.builder.build_bitcast(obj_reg, IrType::I64)?
            } else {
                obj_reg
            }
        };
        self.store_handle_slot_value(handle, 8, obj_as_i64)?;

        // A source that is already an iterator has no `iterator()` to call, and
        // the loop reads a null slot as "obj is the iterator".
        let iterator_val = match iterator_fn {
            Some(f) => self.builder.build_function_ref(f)?,
            None => self.builder.build_const(IrValue::I64(0))?,
        };
        self.store_handle_slot_value(handle, 16, iterator_val)?;
        let hn = self.builder.build_function_ref(has_next_fn)?;
        self.store_handle_slot_value(handle, 24, hn)?;
        let nx = self.builder.build_function_ref(next_fn)?;
        self.store_handle_slot_value(handle, 32, nx)?;
        let array_source = if matches!(source, IterSource::Array) {
            ITER_SOURCE_ARRAY
        } else {
            0
        };
        let array_source = self.builder.build_const(IrValue::I64(array_source))?;
        self.store_handle_slot_value(handle, 40, array_source)?;

        self.iter_handle_regs.insert(handle);
        Some(handle)
    }

    /// The handle for a Dynamic, built by the runtime from the box's tag with
    /// the array wrappers' entry points in hand: an array iterates through
    /// `array_iterator`, an array iterator is one already. Any other value
    /// gets a null handle, which the loop reads as nothing to iterate.
    fn build_iter_handle_from_dynamic(&mut self, box_reg: IrId) -> Option<IrId> {
        let ptr_void = IrType::Ptr(Box::new(IrType::Void));
        let ptr_u8 = IrType::Ptr(Box::new(IrType::U8));
        let iterator_fn = self.iter_thunk_for_wrapper(
            "array_iterator",
            vec![ptr_void.clone()],
            ptr_void.clone(),
        )?;
        let has_next_fn = self.iter_thunk_for_wrapper(
            "ArrayIterator_hasNext",
            vec![ptr_void.clone()],
            IrType::I32,
        )?;
        let next_fn =
            self.iter_thunk_for_wrapper("ArrayIterator_next", vec![ptr_void.clone()], IrType::I64)?;
        let iterator_ref = self.builder.build_function_ref(iterator_fn)?;
        let has_next_ref = self.builder.build_function_ref(has_next_fn)?;
        let next_ref = self.builder.build_function_ref(next_fn)?;
        let iterator_tag = self
            .builder
            .build_const(IrValue::U32(Self::fnv1a_class_type_id(
                "haxe.iterators.ArrayIterator",
            )))?;
        let handle_tag = self.builder.build_const(IrValue::I64(ITER_HANDLE_TAG))?;
        let build = self.get_or_register_extern_function(
            "haxe_iter_handle_from_dynamic",
            vec![
                ptr_u8.clone(),
                IrType::I64,
                IrType::I64,
                IrType::I64,
                IrType::I64,
                IrType::U32,
            ],
            ptr_u8.clone(),
        );
        let as_ptr = self.builder.build_bitcast(box_reg, ptr_u8.clone())?;
        let handle = self.builder.build_call_direct(
            build,
            vec![
                as_ptr,
                handle_tag,
                iterator_ref,
                has_next_ref,
                next_ref,
                iterator_tag,
            ],
            ptr_u8,
        )?;
        self.iter_handle_regs.insert(handle);
        Some(handle)
    }

    fn store_handle_slot_value(&mut self, handle: IrId, offset: i64, value: IrId) -> Option<()> {
        let off = self.builder.build_const(IrValue::I64(offset))?;
        let slot = self
            .builder
            .build_ptr_add(handle, off, IrType::Ptr(Box::new(IrType::U8)))?;
        self.builder.build_store(slot, value);
        Some(())
    }

    /// Whether a protocol type's arguments are still type parameters.
    fn protocol_mentions_type_parameter(&self, type_id: TypeId) -> bool {
        let type_table = self.type_table;
        let mut tid = type_id;
        let mut seen = BTreeSet::new();
        loop {
            if !seen.insert(tid) {
                return false;
            }
            let Some(ty) = type_table.get(tid) else {
                return false;
            };
            let args = match &ty.kind {
                TypeKind::Class { type_args, .. } => type_args.clone(),
                TypeKind::GenericInstance {
                    base_type,
                    type_args,
                    ..
                } => {
                    if type_args.iter().any(|a| self.is_type_parameter(*a)) {
                        return true;
                    }
                    tid = *base_type;
                    continue;
                }
                TypeKind::TypeAlias { target_type, .. } => {
                    tid = *target_type;
                    continue;
                }
                _ => return false,
            };
            return args.iter().any(|a| self.is_type_parameter(*a));
        }
    }

    fn is_type_parameter(&self, type_id: TypeId) -> bool {
        matches!(
            self.type_table.get(type_id).map(|t| &t.kind),
            Some(TypeKind::TypeParameter { .. }) | Some(TypeKind::Placeholder { .. })
        )
    }

    /// Classify a source, falling back to the register's class hint when the
    /// static type carries nothing. `a.iterator()` is typed `Dynamic`, and its
    /// hint is the only record of which iterator it produced.
    fn iter_source_for(&mut self, value_reg: IrId, source_ty: TypeId) -> Option<IterSource> {
        // A nullable reference is the reference itself.
        let source_ty = match self.type_table.get(source_ty).map(|t| &t.kind) {
            Some(TypeKind::Optional { inner_type })
                if matches!(
                    self.type_table.get(*inner_type).map(|t| &t.kind),
                    Some(
                        TypeKind::Array { .. }
                            | TypeKind::Class { .. }
                            | TypeKind::Interface { .. }
                            | TypeKind::Map { .. }
                    )
                ) =>
            {
                *inner_type
            }
            _ => source_ty,
        };
        if let Some(src) = self.iter_source_of(source_ty) {
            return Some(src);
        }
        if let Some(src) = self.iter_source_from_hint(value_reg) {
            return Some(src);
        }
        let is_dynamic = matches!(
            self.type_table.get(source_ty).map(|t| &t.kind),
            Some(TypeKind::Dynamic)
        );
        let is_ptr = matches!(
            self.builder.get_register_type(value_reg),
            Some(IrType::Ptr(_))
        );
        (is_dynamic && is_ptr).then_some(IterSource::Dynamic)
    }

    /// The stdlib iterator a register's class hint names.
    fn iter_source_from_hint(&mut self, value_reg: IrId) -> Option<IterSource> {
        let hint = self.class_hint(value_reg).cloned()?;
        let key = self.stdlib_mapping.class_key(&hint)?;
        let (_, hn) = self.stdlib_mapping.find_by_name(key, "hasNext")?;
        let has_next = hn.runtime_name.to_string();
        let has_next_is_mir = hn.is_mir_wrapper;
        let (_, nx) = self.stdlib_mapping.find_by_name(key, "next")?;
        let next = nx.runtime_name.to_string();
        let next_is_mir = nx.is_mir_wrapper;
        Some(IterSource::StdlibIterator {
            has_next,
            has_next_is_mir,
            next,
            next_is_mir,
        })
    }

    /// Wrap `value_reg` for a slot typed `Iterable<T>`/`Iterator<T>`.
    ///
    /// Returns `None` when the target names no protocol, when the source is
    /// already a handle, or when the source cannot be classified — in each case
    /// the caller keeps the value it had.
    pub(crate) fn maybe_wrap_for_iter_protocol(
        &mut self,
        value_reg: IrId,
        source_ty: TypeId,
        target_ty: TypeId,
    ) -> Option<IrId> {
        self.iter_protocol_of(target_ty)?;
        // An unbound element type is no obstacle: the callee reads its entry points
        // from the handle, not from the element's type, so the same handle serves
        // a template and an instantiation alike.
        // A value already typed as the protocol carries a handle if it has one;
        // rewrapping would bury it a level deeper.
        if self.iter_protocol_of(source_ty).is_some() {
            return None;
        }
        let source = self.iter_source_for(value_reg, source_ty)?;
        self.build_iter_handle(value_reg, &source)
    }

    /// Wrap `value_reg` for a parameter an imported callee declares as
    /// `Iterable<T>`/`Iterator<T>`, recognised from the parameter's type name.
    ///
    /// An imported callee's parameter types belong to the context that compiled
    /// it, so all this one holds of its signature is a per-parameter type name.
    /// The name says which protocol the slot takes; the handle itself is built
    /// from the argument's concrete type, exactly as at a typed boundary.
    ///
    /// The match is on the whole final segment of the name, because the two
    /// protocols are the language's own: a concrete class whose name merely ends
    /// in one of them, `haxe.iterators.ArrayIterator`, is a different type that
    /// carries its own dispatch already.
    pub(crate) fn maybe_wrap_for_named_iter_protocol(
        &mut self,
        value_reg: IrId,
        source_ty: TypeId,
        param_name: &str,
    ) -> Option<IrId> {
        let leaf = param_name.rsplit('.').next().unwrap_or(param_name);
        if !matches!(leaf, "Iterable" | "Iterator") {
            return None;
        }
        // A value already typed as the protocol carries a handle if it has one,
        // and one built at an earlier boundary is a handle already: rewrapping
        // either buries the entry points a level deeper.
        if self.iter_protocol_of(source_ty).is_some() || self.iter_handle_regs.contains(&value_reg)
        {
            return None;
        }
        let source = self.iter_source_for(value_reg, source_ty)?;
        self.build_iter_handle(value_reg, &source)
    }

    /// Wrap a stdlib call's result for the protocol its declared return type
    /// names. The runtime hands back the concrete iterator the call's class hint
    /// records, so the call itself is the boundary.
    pub(crate) fn wrap_stdlib_iter_result(
        &mut self,
        result_reg: IrId,
        ret_ty: TypeId,
    ) -> Option<IrId> {
        self.iter_protocol_of(ret_ty)?;
        if self.iter_handle_regs.contains(&result_reg) {
            return None;
        }
        let source = self.iter_source_from_hint(result_reg)?;
        self.build_iter_handle(result_reg, &source)
    }
}

impl<'a> HirToMirContext<'a> {
    /// Lower `for (x in it)` where `it` is typed `Iterable<T>`/`Iterator<T>`.
    ///
    /// Returns false when the receiver names no protocol, leaving the caller to
    /// lower the loop as it does today.
    ///
    /// The receiver is only assumed to be a handle after its tag matches. A value
    /// that reached here without crossing a boundary is some other object, whose
    /// first word is its own data rather than the tag, so the loop is skipped
    /// instead of calling through whatever that word holds.
    pub(crate) fn try_lower_for_in_iter_handle(
        &mut self,
        pattern: &HirPattern,
        iter_expr: &HirExpr,
        body: &HirBlock,
        label: Option<&SymbolId>,
    ) -> bool {
        if self.iter_protocol_of(iter_expr.ty).is_none() {
            return false;
        }
        // Inside a generic template the body is lowered once for a receiver no call
        // site has supplied, and emitting the handle loop there leaves the template
        // uncompilable. A specialisation, whose element type is concrete, does take
        // this path.
        // An unbound element type is no obstacle: the loop reads its entry points
        // from the handle rather than from the element's type, so the body it
        // emits is the same whatever the element turns out to be.
        let Some(handle_raw) = self.lower_expression(iter_expr) else {
            return true;
        };
        self.lower_for_in_iter_handle_reg(pattern, handle_raw, body, label);
        true
    }

    /// The handle loop over an already-lowered `Iterator`/`Iterable` value.
    pub(crate) fn lower_for_in_iter_handle_reg(
        &mut self,
        pattern: &HirPattern,
        handle_raw: IrId,
        body: &HirBlock,
        label: Option<&SymbolId>,
    ) {
        let ptr_void = IrType::Ptr(Box::new(IrType::Void));
        let ptr_u8 = IrType::Ptr(Box::new(IrType::U8));

        let handle = {
            let ty = self
                .builder
                .get_register_type(handle_raw)
                .unwrap_or(IrType::I64);
            if matches!(ty, IrType::Ptr(_)) {
                handle_raw
            } else {
                match self.builder.build_bitcast(handle_raw, ptr_u8.clone()) {
                    Some(p) => p,
                    None => return,
                }
            }
        };

        // Variables the body assigns cross blocks through stack slots, the way
        // every other loop here carries them.
        let mut modified_vars = {
            let mut modified = BTreeSet::new();
            for stmt in &body.statements {
                self.find_modified_variables_in_statement(stmt, &mut modified);
            }
            modified
        };
        // `n++` writes `n`, and the shared walker records only assignments, so a
        // counter incremented in the body would otherwise leave the loop through a
        // register the exit block cannot see.
        for stmt in &body.statements {
            collect_incremented_symbols(stmt, &mut modified_vars);
        }
        let mut var_slots: BTreeMap<SymbolId, (IrId, IrType)> = BTreeMap::new();
        for sym in &modified_vars {
            if let Some(&current_reg) = self.symbol_map.get(sym) {
                let ty = self
                    .builder
                    .get_register_type(current_reg)
                    .unwrap_or(IrType::I64);
                if let Some(slot) = self.builder.build_alloc(ty.clone(), None) {
                    self.builder.build_store(slot, current_reg);
                    var_slots.insert(*sym, (slot, ty));
                }
            }
        }

        let (Some(obj_slot), Some(hn_slot), Some(nx_slot)) = (
            self.builder.build_alloc(IrType::I64, None),
            self.builder.build_alloc(IrType::I64, None),
            self.builder.build_alloc(IrType::I64, None),
        ) else {
            return;
        };

        let (
            Some(setup_block),
            Some(call_iter_block),
            Some(cond_block),
            Some(body_block),
            Some(exit_block),
        ) = (
            self.builder.create_block(),
            self.builder.create_block(),
            self.builder.create_block(),
            self.builder.create_block(),
            self.builder.create_block(),
        )
        else {
            return;
        };

        // Tag check. A null receiver never reaches the load.
        let Some(handle_i) = self.builder.build_bitcast(handle, IrType::I64) else {
            return;
        };
        let (Some(zero), Some(tag_const)) = (
            self.builder.build_const(IrValue::I64(0)),
            self.builder.build_const(IrValue::I64(ITER_HANDLE_TAG)),
        ) else {
            return;
        };
        let Some(not_null) = self.builder.build_cmp(CompareOp::Ne, handle_i, zero) else {
            return;
        };
        let Some(read_tag_block) = self.builder.create_block() else {
            return;
        };
        self.builder
            .build_cond_branch(not_null, read_tag_block, exit_block);

        self.builder.switch_to_block(read_tag_block);
        let Some(tag) = self.builder.build_load(handle, IrType::I64) else {
            return;
        };
        let Some(is_handle) = self.builder.build_cmp(CompareOp::Eq, tag, tag_const) else {
            return;
        };
        self.builder
            .build_cond_branch(is_handle, setup_block, exit_block);

        // Setup: read the object and the three entry points out of the handle.
        self.builder.switch_to_block(setup_block);
        let mut slot_of = |ctx: &mut Self, off: i64| -> Option<IrId> {
            let o = ctx.builder.build_const(IrValue::I64(off))?;
            let p = ctx.builder.build_ptr_add(handle, o, ptr_u8.clone())?;
            ctx.builder.build_load(p, IrType::I64)
        };
        let (Some(obj0), Some(it_fn), Some(hn_fn), Some(nx_fn)) = (
            slot_of(self, 8),
            slot_of(self, 16),
            slot_of(self, 24),
            slot_of(self, 32),
        ) else {
            return;
        };
        self.builder.build_store(obj_slot, obj0);
        self.builder.build_store(hn_slot, hn_fn);
        self.builder.build_store(nx_slot, nx_fn);
        let Some(zero2) = self.builder.build_const(IrValue::I64(0)) else {
            return;
        };
        let Some(needs_iter) = self.builder.build_cmp(CompareOp::Ne, it_fn, zero2) else {
            return;
        };
        self.builder
            .build_cond_branch(needs_iter, call_iter_block, cond_block);

        // A collection hands over its iterator here, at loop entry, so looping the
        // same value twice starts from the beginning both times.
        self.builder.switch_to_block(call_iter_block);
        let iter_sig = IrType::Function {
            params: vec![ptr_void.clone()],
            return_type: Box::new(ptr_void.clone()),
            varargs: false,
        };
        if let Some(it_obj) = self
            .builder
            .build_call_indirect(it_fn, vec![obj0], iter_sig)
        {
            let stored = self
                .builder
                .build_bitcast(it_obj, IrType::I64)
                .unwrap_or(it_obj);
            self.builder.build_store(obj_slot, stored);
        }
        self.builder.build_branch(cond_block);

        self.loop_stack.push(LoopContext {
            continue_block: cond_block,
            break_block: exit_block,
            label: label.cloned(),
            exit_phi_nodes: BTreeMap::new(),
            continue_phi_nodes: BTreeMap::new(),
            carried_slots: var_slots.clone(),
        });

        self.builder.switch_to_block(cond_block);
        let bool_sig = IrType::Function {
            params: vec![ptr_void.clone()],
            return_type: Box::new(IrType::Bool),
            varargs: false,
        };
        let (Some(obj_c), Some(hn_c)) = (
            self.builder.build_load(obj_slot, IrType::I64),
            self.builder.build_load(hn_slot, IrType::I64),
        ) else {
            self.loop_stack.pop();
            return;
        };
        let Some(more) = self
            .builder
            .build_call_indirect(hn_c, vec![obj_c], bool_sig)
        else {
            self.loop_stack.pop();
            return;
        };
        self.builder.build_cond_branch(more, body_block, exit_block);

        self.builder.switch_to_block(body_block);
        for (sym, (slot, ty)) in &var_slots {
            if let Some(loaded) = self.builder.build_load(*slot, ty.clone()) {
                // The body's `if` merges only variables whose register is a
                // declared local, so a value the loop reloads each iteration is
                // declared here; without it a conditional `n++` never reaches
                // the merge and the slot keeps the pre-`if` value.
                let name = self
                    .symbol_table
                    .get_symbol(*sym)
                    .and_then(|s| self.string_interner.get(s.name))
                    .unwrap_or("iter_carried")
                    .to_string();
                if let Some(func) = self.builder.current_function_mut() {
                    func.locals.entry(loaded).or_insert(crate::ir::IrLocal {
                        name,
                        ty: ty.clone(),
                        mutable: true,
                        source_location: crate::ir::IrSourceLocation::unknown(),
                        allocation: crate::ir::AllocationHint::Register,
                    });
                }
                self.symbol_map.insert(*sym, loaded);
            }
        }
        let next_sig = IrType::Function {
            params: vec![ptr_void],
            return_type: Box::new(IrType::I64),
            varargs: false,
        };
        let (Some(obj_b), Some(nx_b)) = (
            self.builder.build_load(obj_slot, IrType::I64),
            self.builder.build_load(nx_slot, IrType::I64),
        ) else {
            self.loop_stack.pop();
            return;
        };
        if let Some(value) = self
            .builder
            .build_call_indirect(nx_b, vec![obj_b], next_sig)
        {
            if let HirPattern::Variable { symbol, .. } = pattern {
                let target = self.symbol_table.get_symbol(*symbol).map(|s| s.type_id);
                let value = match target {
                    Some(t) => {
                        let target =
                            self.convert_type_or_type_var(t, &self.current_type_param_names());
                        self.array_iterator_next_result(value, t, &target)
                            .unwrap_or(value)
                    }
                    None => value,
                };
                self.symbol_map.insert(*symbol, value);
            }
        }

        self.loop_carried_symbols
            .push(var_slots.keys().copied().collect());
        self.enter_drop_scope();
        self.lower_block(body);
        if !self.is_terminated() {
            for (sym, (slot, _ty)) in &var_slots {
                if let Some(&current_reg) = self.symbol_map.get(sym) {
                    self.builder.build_store(*slot, current_reg);
                }
            }
            self.exit_drop_scope();
            self.builder.build_branch(cond_block);
        } else {
            self.exit_drop_scope();
        }
        self.loop_carried_symbols.pop();
        self.loop_stack.pop();

        self.builder.switch_to_block(exit_block);
        for (sym, (slot, ty)) in &var_slots {
            if let Some(loaded) = self.builder.build_load(*slot, ty.clone()) {
                self.symbol_map.insert(*sym, loaded);
            }
        }
    }
}

/// Symbols an expression statement increments or decrements.
///
/// Written here rather than added to the shared walker because every loop form
/// depends on that one, and widening what it reports changes how they all carry
/// their variables.
pub(super) fn collect_incremented_symbols(stmt: &HirStatement, out: &mut BTreeSet<SymbolId>) {
    fn walk_expr(e: &HirExpr, out: &mut BTreeSet<SymbolId>) {
        match &e.kind {
            HirExprKind::Unary { op, operand } => {
                if matches!(
                    op,
                    HirUnaryOp::PostIncr
                        | HirUnaryOp::PreIncr
                        | HirUnaryOp::PostDecr
                        | HirUnaryOp::PreDecr
                ) {
                    if let HirExprKind::Variable { symbol, .. } = &operand.kind {
                        out.insert(*symbol);
                    }
                }
                walk_expr(operand, out);
            }
            HirExprKind::Binary { lhs, rhs, .. } => {
                walk_expr(lhs, out);
                walk_expr(rhs, out);
            }
            HirExprKind::Call { args, .. } => {
                for a in args {
                    walk_expr(a, out);
                }
            }
            HirExprKind::If {
                condition,
                then_expr,
                else_expr,
            } => {
                walk_expr(condition, out);
                walk_expr(then_expr, out);
                walk_expr(else_expr, out);
            }
            HirExprKind::Block(block) => {
                for s in &block.statements {
                    collect_incremented_symbols(s, out);
                }
            }
            _ => {}
        }
    }
    match stmt {
        HirStatement::Expr(e) => walk_expr(e, out),
        HirStatement::Let { init: Some(e), .. } => walk_expr(e, out),
        HirStatement::Assign { rhs, .. } => walk_expr(rhs, out),
        HirStatement::If {
            condition,
            then_branch,
            else_branch,
        } => {
            walk_expr(condition, out);
            for s in &then_branch.statements {
                collect_incremented_symbols(s, out);
            }
            if let Some(b) = else_branch {
                for s in &b.statements {
                    collect_incremented_symbols(s, out);
                }
            }
        }
        HirStatement::While { body, .. } | HirStatement::DoWhile { body, .. } => {
            for s in &body.statements {
                collect_incremented_symbols(s, out);
            }
        }
        _ => {}
    }
}

impl<'a> HirToMirContext<'a> {
    /// Lower `it.iterator()`, `i.hasNext()` and `i.next()` written out by hand on a
    /// receiver typed `Iterable<T>`/`Iterator<T>`.
    ///
    /// The handle already describes these three entry points, so each is the slot
    /// load and indirect call the loop makes. `iterator()` additionally hands back
    /// an `Iterator<T>`, which is itself a handle: the parent's `hasNext`/`next`
    /// already describe the iterator it returns, so the child is built from them
    /// with no iterator of its own.
    ///
    /// A receiver that carries no handle answers as an exhausted iterator rather
    /// than calling through whatever its first word holds.
    /// IR type of `T` for a receiver typed `Iterator<T>`/`Iterable<T>`, or None
    /// when the element is unbound.
    fn iter_elem_ir_type(&mut self, iter_ty: TypeId) -> Option<IrType> {
        let mut tid = iter_ty;
        for _ in 0..8 {
            let kind = self.type_table.get(tid)?.kind.clone();
            // `KeyValueIterator<K, V>` is `Iterator<{key: K, value: V}>`: its
            // element is the pair, not its first type argument.
            let is_kv = |me: &Self, sym: SymbolId| {
                me.symbol_table
                    .get_symbol(sym)
                    .and_then(|s| me.string_interner.get(s.name))
                    == Some("KeyValueIterator")
            };
            let elem = match kind {
                TypeKind::TypeAlias { symbol_id, .. } | TypeKind::Class { symbol_id, .. }
                    if is_kv(self, symbol_id) =>
                {
                    return Some(IrType::Ptr(Box::new(IrType::U8)));
                }
                TypeKind::TypeAlias {
                    target_type,
                    type_args,
                    ..
                } => match type_args.first() {
                    Some(&t) => t,
                    None => {
                        tid = target_type;
                        continue;
                    }
                },
                TypeKind::Class { type_args, .. } => *type_args.first()?,
                TypeKind::GenericInstance { type_args, .. } => *type_args.first()?,
                _ => return None,
            };
            let elem_kind = &self.type_table.get(elem)?.kind;
            if matches!(elem_kind, TypeKind::Dynamic) {
                return None;
            }
            return Some(self.convert_type_or_type_var(elem, &self.current_type_param_names()));
        }
        None
    }

    /// A handle's `next` thunk answers in a bare I64; give the caller the
    /// element's own representation.
    pub(super) fn iter_elem_from_i64(&mut self, value: IrId, target: &IrType) -> Option<IrId> {
        match target {
            IrType::I64 => Some(value),
            // A box, null, a raw Int or an `Array<Null<Int>>` slot's `NullInt`.
            IrType::NullInt => {
                let as_ptr = self
                    .builder
                    .build_bitcast(value, IrType::Ptr(Box::new(IrType::U8)))?;
                self.to_null_int(as_ptr)
            }
            IrType::I32
            | IrType::I16
            | IrType::I8
            | IrType::U8
            | IrType::U16
            | IrType::U32
            | IrType::Bool => self.builder.build_cast(value, IrType::I64, target.clone()),
            IrType::F64 => self.builder.build_bitcast(value, IrType::F64),
            _ => self.builder.build_bitcast(value, target.clone()),
        }
    }

    /// An iterator's `next` result as type `ty`. Under `RAYZOR_ERASED_WORDS`
    /// every iterator yields a word, which decodes by the consumer's type.
    pub(crate) fn array_iterator_next_result(
        &mut self,
        value: IrId,
        ty: TypeId,
        target: &IrType,
    ) -> Option<IrId> {
        if crate::debug_flags::erased_words() {
            return self.iterator_word_result(value, ty, target);
        }
        self.slot_value_result(value, ty, target)
    }

    fn iterator_word_result(&mut self, word: IrId, ty: TypeId, target: &IrType) -> Option<IrId> {
        let word = self.coerce_reg_to(word, &IrType::I64)?;
        if let Some(value) = self.erased_value_as_type_var(word, ty) {
            return Some(value);
        }
        if self.is_null_int_type(ty) {
            let boxer = self.get_or_register_extern_function(
                "haxe_word_to_dynamic",
                vec![IrType::I64],
                IrType::Ptr(Box::new(IrType::U8)),
            );
            let boxed = self.builder.build_call_direct(
                boxer,
                vec![word],
                IrType::Ptr(Box::new(IrType::U8)),
            )?;
            return self.to_null_int(boxed);
        }
        // A Dynamic consumer boxes a scalar word, whatever IR type holds it.
        let dynamic = self.is_any_type(ty)
            || matches!(
                self.type_table
                    .get(self.resolve_storage_type(ty))
                    .map(|t| &t.kind),
                Some(TypeKind::Dynamic)
            );
        if dynamic {
            let boxed = self.erased_field_word(word, &IrType::dynamic_ptr())?;
            self.boxed_value_regs.insert(boxed);
            return self.coerce_reg_to(boxed, target);
        }
        if let Some(value) = self.erased_field_word(word, target) {
            return Some(value);
        }
        self.coerce_reg_to(word, target)
    }

    /// A raw or boxed slot as type `ty`, by its tag.
    pub(crate) fn slot_value_result(
        &mut self,
        value: IrId,
        ty: TypeId,
        target: &IrType,
    ) -> Option<IrId> {
        // An `Array<Null<Int>>` slot holds the `NullInt` itself.
        if self.is_null_int_type(ty) {
            return self.iter_elem_from_i64(value, &IrType::NullInt);
        }
        let (tag, _) = self.array_element_descriptor(ty)?;
        let ptr = IrType::Ptr(Box::new(IrType::U8));
        let value = self.builder.build_bitcast(value, ptr.clone())?;
        let unbox = self.get_or_register_extern_function(
            "haxe_unbox_generic_return",
            vec![ptr, IrType::I32],
            IrType::I64,
        );
        let value = self
            .builder
            .build_call_direct(unbox, vec![value, tag], IrType::I64)?;
        let generic_target = self.convert_type_or_type_var(ty, &self.current_type_param_names());
        let target = if matches!(generic_target, IrType::TypeVar(_)) {
            &generic_target
        } else {
            target
        };
        let value = self.iter_elem_from_i64(value, target)?;
        if matches!(
            self.type_table
                .get(self.resolve_storage_type(ty))
                .map(|t| &t.kind),
            Some(TypeKind::Dynamic)
        ) {
            self.boxed_value_regs.insert(value);
        }
        Some(value)
    }

    pub(crate) fn try_iter_handle_method_call(
        &mut self,
        expr: &HirExpr,
        fell_through: &mut bool,
    ) -> Option<IrId> {
        let HirExprKind::Call {
            callee,
            args,
            is_method,
            ..
        } = &expr.kind
        else {
            *fell_through = true;
            return None;
        };
        let decline = |ft: &mut bool| {
            *ft = true;
            None::<IrId>
        };
        if !*is_method || args.is_empty() {
            return decline(fell_through);
        }
        let HirExprKind::Variable { symbol, .. } = &callee.kind else {
            return decline(fell_through);
        };
        let receiver = &args[0];
        if std::env::var_os("RAYZOR_ITER_DISPATCH").is_some() {
            let mname = self
                .symbol_table
                .get_symbol(*symbol)
                .and_then(|s| self.string_interner.get(s.name))
                .unwrap_or("?")
                .to_string();
            let rk = self
                .type_table
                .get(receiver.ty)
                .map(|t| std::mem::discriminant(&t.kind));
            eprintln!(
                "[ITERDISP] m={mname} recv_ty={:?} recv_kind={rk:?} protocol={:?}",
                receiver.ty,
                self.iter_protocol_of(receiver.ty)
            );
        }
        // The receiver's own type names the protocol, or the value it holds is
        // known to be a handle. The second case is how the result of
        // `it.iterator()` dispatches: its declared type says only what the
        // structure declares, while the register records what it carries.
        let protocol = match self.iter_protocol_of(receiver.ty) {
            Some(p) => p,
            None => {
                let holds_handle = match &receiver.kind {
                    HirExprKind::Variable { symbol, .. } => self
                        .symbol_map
                        .get(symbol)
                        .is_some_and(|r| self.iter_handle_regs.contains(r)),
                    _ => false,
                };
                if !holds_handle {
                    return decline(fell_through);
                }
                IterProtocol::Iterator
            }
        };
        // An unbound element type is no obstacle here, unlike at a coercion site:
        // the entry points come from the handle rather than from the element's
        // type, and a receiver carrying no handle is caught by the tag check.
        let Some(method) = self
            .symbol_table
            .get_symbol(*symbol)
            .and_then(|s| self.string_interner.get(s.name))
            .map(|s| s.to_string())
        else {
            return decline(fell_through);
        };
        let ptr_u8 = IrType::Ptr(Box::new(IrType::U8));
        let ptr_void = IrType::Ptr(Box::new(IrType::Void));
        // Which entry point the call names, and what an exhausted iterator answers.
        let (slot_off, ret_ty) = match (protocol, method.as_str()) {
            (IterProtocol::Iterator, "hasNext") => (24i64, IrType::Bool),
            (IterProtocol::Iterator, "next") => (32i64, IrType::I64),
            (IterProtocol::Iterable, "iterator") => (16i64, IrType::I64),
            other => {
                if std::env::var_os("RAYZOR_ITER_DISPATCH").is_some() {
                    eprintln!("[ITERDISP]   DECLINE: unmatched pair {other:?}");
                }
                return decline(fell_through);
            }
        };

        let Some(handle_raw) = self.lower_expression(receiver) else {
            if std::env::var_os("RAYZOR_ITER_DISPATCH").is_some() {
                eprintln!("[ITERDISP]   DECLINE: receiver did not lower");
            }
            return decline(fell_through);
        };
        let handle = {
            let ty = self
                .builder
                .get_register_type(handle_raw)
                .unwrap_or(IrType::I64);
            if matches!(ty, IrType::Ptr(_)) {
                handle_raw
            } else {
                self.builder.build_bitcast(handle_raw, ptr_u8.clone())?
            }
        };
        let result_slot = self.builder.build_alloc(ret_ty.clone(), None)?;

        let handle_i = self.builder.build_bitcast(handle, IrType::I64)?;
        let zero = self.builder.build_const(IrValue::I64(0))?;
        let not_null = self.builder.build_cmp(CompareOp::Ne, handle_i, zero)?;
        let read_tag = self.builder.create_block()?;
        let call_block = self.builder.create_block()?;
        let empty_block = self.builder.create_block()?;
        let join_block = self.builder.create_block()?;
        self.builder
            .build_cond_branch(not_null, read_tag, empty_block);

        self.builder.switch_to_block(read_tag);
        let tag = self.builder.build_load(handle, IrType::I64)?;
        let tag_const = self.builder.build_const(IrValue::I64(ITER_HANDLE_TAG))?;
        let is_handle = self.builder.build_cmp(CompareOp::Eq, tag, tag_const)?;
        self.builder
            .build_cond_branch(is_handle, call_block, empty_block);

        self.builder.switch_to_block(call_block);
        let load_slot = |ctx: &mut Self, off: i64| -> Option<IrId> {
            let o = ctx.builder.build_const(IrValue::I64(off))?;
            let p = ctx.builder.build_ptr_add(handle, o, ptr_u8.clone())?;
            ctx.builder.build_load(p, IrType::I64)
        };
        let obj = load_slot(self, 8)?;
        let entry = load_slot(self, slot_off)?;
        match protocol {
            IterProtocol::Iterable => {
                // The iterator object, then a handle over it carrying the entry
                // points this handle already holds for it.
                let sig = IrType::Function {
                    params: vec![ptr_void.clone()],
                    return_type: Box::new(ptr_void.clone()),
                    varargs: false,
                };
                let it_obj = self.builder.build_call_indirect(entry, vec![obj], sig)?;
                let hn = load_slot(self, 24)?;
                let nx = load_slot(self, 32)?;
                let malloc_fn = self.get_or_register_extern_function(
                    "malloc",
                    vec![IrType::U64],
                    ptr_u8.clone(),
                );
                let size = self.builder.build_const(IrValue::U64(ITER_HANDLE_SIZE))?;
                let child =
                    self.builder
                        .build_call_direct(malloc_fn, vec![size], ptr_u8.clone())?;
                let child_tag = self.builder.build_const(IrValue::I64(ITER_HANDLE_TAG))?;
                self.builder.build_store(child, child_tag);
                let it_i = self
                    .builder
                    .build_bitcast(it_obj, IrType::I64)
                    .unwrap_or(it_obj);
                let none = self.builder.build_const(IrValue::I64(0))?;
                self.store_handle_slot_value(child, 8, it_i)?;
                self.store_handle_slot_value(child, 16, none)?;
                self.store_handle_slot_value(child, 24, hn)?;
                self.store_handle_slot_value(child, 32, nx)?;
                self.store_handle_slot_value(child, 40, none)?;
                self.iter_handle_regs.insert(child);
                let child_i = self
                    .builder
                    .build_bitcast(child, IrType::I64)
                    .unwrap_or(child);
                self.iter_handle_regs.insert(child_i);
                self.builder.build_store(result_slot, child_i);
            }
            IterProtocol::Iterator => {
                let sig = IrType::Function {
                    params: vec![ptr_void.clone()],
                    return_type: Box::new(ret_ty.clone()),
                    varargs: false,
                };
                let r = self.builder.build_call_indirect(entry, vec![obj], sig)?;
                self.builder.build_store(result_slot, r);
            }
        }
        self.builder.build_branch(join_block);

        self.builder.switch_to_block(empty_block);
        let empty_val = match ret_ty {
            IrType::Bool => self.builder.build_const(IrValue::Bool(false))?,
            _ => self.builder.build_const(IrValue::I64(0))?,
        };
        self.builder.build_store(result_slot, empty_val);
        self.builder.build_branch(join_block);

        self.builder.switch_to_block(join_block);
        let result = self.builder.build_load(result_slot, ret_ty)?;
        if matches!(protocol, IterProtocol::Iterator) && method == "next" {
            if let Some(elem_ty) = self.iter_elem_ir_type(receiver.ty) {
                return self.array_iterator_next_result(result, expr.ty, &elem_ty);
            }
            if crate::debug_flags::erased_words() {
                let target = self.convert_type(expr.ty);
                return self.array_iterator_next_result(result, expr.ty, &target);
            }
            if matches!(
                self.type_table
                    .get(self.resolve_storage_type(expr.ty))
                    .map(|t| &t.kind),
                Some(TypeKind::Dynamic)
            ) {
                let boxed = self.builder.build_bitcast(result, ptr_u8)?;
                self.boxed_value_regs.insert(boxed);
                return Some(boxed);
            }
        }
        // `iterator()` yields a handle, and what it is bound to is this register,
        // so a later `hasNext`/`next` on that binding can find it.
        if matches!(protocol, IterProtocol::Iterable) {
            self.iter_handle_regs.insert(result);
        }
        Some(result)
    }
}
