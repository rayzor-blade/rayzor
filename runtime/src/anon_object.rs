//! Anonymous Object runtime for Haxe Dynamic/Any values
//!
//! Implements Arc-based refcounting. Haxe structures are references: every
//! handle onto one object sees a write through any of them.
//! Two storage modes:
//! - Inline: fixed-layout fields (compile-time known shape)
//! - Map: HashMap for runtime-flexible objects (Reflect.setField/deleteField)
//!
//! ## Handle Layout
//!
//! Each JIT variable holding an anon object stores a `*mut u8` that points to
//! a boxed tag word and `Arc<AnonObject>`, so each variable owns a handle and
//! dropping it releases one reference.

use std::collections::HashMap;
use std::sync::{Arc, RwLock};

use crate::type_system::{
    DynamicValue, TYPE_ARRAY, TYPE_BOOL, TYPE_DYNAMIC_TOKEN, TYPE_FLOAT, TYPE_INT, TYPE_NULL,
    TYPE_STRING, TypeId,
};

/// Type ID for anonymous objects in the DynamicValue type system
pub const TYPE_ANON_OBJECT: TypeId = TypeId(6);

/// Sentinel shape_id for Map-backed (dynamic) anonymous objects
pub const DYNAMIC_SHAPE: u32 = u32::MAX;

/// Anonymous object with Arc-based refcounting
#[derive(Clone)]
pub struct AnonObject {
    pub shape_id: u32,
    pub data: AnonData,
}

/// Storage for anonymous object fields
#[derive(Clone)]
pub enum AnonData {
    /// Fixed-layout: fields stored by index (sorted by field name)
    Inline(Vec<u64>),
    /// Dynamic: runtime-flexible fields (type_id, raw_value, array_slot_layout)
    Map(HashMap<String, (u32, u64, u64)>),
}

/// Describes the field layout of an optimized anonymous object shape
#[derive(Clone, Debug)]
pub struct ShapeDescriptor {
    pub field_names: Vec<String>,
    pub field_types: Vec<u32>,
    pub array_slot_layouts: Vec<u64>,
}

/// Global shape table
/// Keyed by shape id: compiler-emitted ids are hashes of the field names
/// (see `anon_shape_id`), so the table is sparse; ids handed out at runtime
/// by `rayzor_register_shape` count up from `FIRST_DYNAMIC_SHAPE`, below the
/// hashed range.
static SHAPE_TABLE: RwLock<Option<HashMap<u32, ShapeDescriptor>>> = RwLock::new(None);

const KEY_VALUE_SHAPE: u32 = 1001;
const FIRST_DYNAMIC_SHAPE: u32 = 1002;
static NEXT_DYNAMIC_SHAPE: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(FIRST_DYNAMIC_SHAPE);

fn ensure_shape_table() {
    let mut table = SHAPE_TABLE.write().unwrap();
    if table.is_none() {
        *table = Some(HashMap::new());
    }
}

/// Register builtin shapes used by compiler-generated code.
/// Called during runtime initialization.
pub fn register_builtin_shapes() {
    ensure_shape_table();
    let mut table = SHAPE_TABLE.write().unwrap();
    let shapes = table.as_mut().unwrap();

    // Shape 1001: {key: Int, value: Int} for ArrayKeyValueIterator.next()
    // Fields sorted alphabetically: key(idx 0, type 3=Int), value(idx 1, type 3=Int)
    // Note: value is stored as raw i64 from haxe_array_get_i64, so type 3 (Int) is correct.
    shapes.insert(
        KEY_VALUE_SHAPE,
        ShapeDescriptor {
            field_names: vec!["key".to_string(), "value".to_string()],
            field_types: vec![3, 3], // 3 = Int, 3 = Int
            array_slot_layouts: vec![0, 0],
        },
    );
}

/// Register a new shape, returns shape_id
#[unsafe(no_mangle)]
pub extern "C" fn rayzor_register_shape(
    field_names_ptr: *const *const u8,
    field_name_lens_ptr: *const u32,
    field_types_ptr: *const u32,
    count: u32,
) -> u32 {
    ensure_shape_table();

    let mut field_names = Vec::with_capacity(count as usize);
    let mut field_types = Vec::with_capacity(count as usize);

    unsafe {
        for i in 0..count as usize {
            let name_ptr = *field_names_ptr.add(i);
            let name_len = *field_name_lens_ptr.add(i) as usize;
            let name_bytes = std::slice::from_raw_parts(name_ptr, name_len);
            let name = String::from_utf8_lossy(name_bytes).to_string();
            field_names.push(name);
            field_types.push(*field_types_ptr.add(i));
        }
    }

    let shape = ShapeDescriptor {
        array_slot_layouts: vec![0; field_names.len()],
        field_names,
        field_types,
    };

    let mut table = SHAPE_TABLE.write().unwrap();
    let table = table.as_mut().unwrap();
    let shape_id = NEXT_DYNAMIC_SHAPE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    table.insert(shape_id, shape);
    shape_id
}

/// `(shape, slot, type, array layout) -> shape id` of each retyped variant.
type RetypedShapes = HashMap<(u32, usize, u32, u64), u32>;

/// `shape` with slot `idx` typed `type_id`, registered once per variant.
fn retyped_shape(
    shape_id: u32,
    shape: &ShapeDescriptor,
    idx: usize,
    type_id: u32,
    layout: u64,
) -> u32 {
    static RETYPED: RwLock<Option<RetypedShapes>> = RwLock::new(None);
    let key = (shape_id, idx, type_id, layout);
    if let Some(&id) = RETYPED.read().unwrap().as_ref().and_then(|m| m.get(&key)) {
        return id;
    }
    let mut retyped = shape.clone();
    retyped.field_types[idx] = type_id;
    retyped.array_slot_layouts[idx] = layout;
    ensure_shape_table();
    let id = NEXT_DYNAMIC_SHAPE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    SHAPE_TABLE
        .write()
        .unwrap()
        .as_mut()
        .unwrap()
        .insert(id, retyped);
    RETYPED
        .write()
        .unwrap()
        .get_or_insert_with(HashMap::new)
        .insert(key, id);
    id
}

/// Ensure a shape is registered at the given shape_id.
///
/// descriptor_hs: HaxeString pointer with comma-separated `name:type[:array_layout]`
/// fields, sorted alphabetically by name.
/// Type IDs: 0=Void, 1=Null, 2=Bool, 3=Int, 4=Float, 5=String
///
/// Idempotent: if shape_id is already registered, this is a no-op.
#[unsafe(no_mangle)]
pub extern "C" fn rayzor_ensure_shape(shape_id: u32, descriptor_hs: *mut u8) {
    ensure_shape_table();

    // Fast path: check if already registered (read lock only)
    {
        let table = SHAPE_TABLE.read().unwrap();
        if let Some(ref t) = *table
            && t.get(&shape_id).is_some_and(|s| !s.field_names.is_empty())
        {
            return;
        }
    }

    // Extract string data from HaxeString pointer
    if descriptor_hs.is_null() {
        return;
    }
    let hs = unsafe { &*(descriptor_hs as *const crate::haxe_string::HaxeString) };
    if hs.ptr.is_null() || hs.len == 0 {
        return;
    }
    let desc_str = unsafe {
        std::str::from_utf8_unchecked(std::slice::from_raw_parts(hs.ptr as *const u8, hs.len))
    };

    let mut field_names = Vec::new();
    let mut field_types = Vec::new();
    let mut array_slot_layouts = Vec::new();

    for part in desc_str.split(',') {
        if part.is_empty() {
            continue;
        }
        if let Some((name, type_str)) = part.split_once(':') {
            let (type_str, layout) = type_str.split_once(':').unwrap_or((type_str, "0"));
            field_names.push(name.to_string());
            field_types.push(type_str.parse::<u32>().unwrap_or(0));
            array_slot_layouts.push(layout.parse::<u64>().unwrap_or(0));
        } else {
            field_names.push(part.to_string());
            field_types.push(0);
            array_slot_layouts.push(0);
        }
    }

    let shape = ShapeDescriptor {
        field_names,
        field_types,
        array_slot_layouts,
    };

    // Write lock to register
    let mut table = SHAPE_TABLE.write().unwrap();
    table.as_mut().unwrap().insert(shape_id, shape);
}

/// Get shape descriptor by ID (internal helper)
/// An optional field the literal omitted: still unset under the null tag.
fn slot_absent(shape: &ShapeDescriptor, fields: &[u64], i: usize) -> bool {
    shape.field_types.get(i) == Some(&TYPE_NULL.0) && fields.get(i).copied().unwrap_or(0) == 0
}

fn get_shape(shape_id: u32) -> Option<ShapeDescriptor> {
    let table = SHAPE_TABLE.read().unwrap();
    table.as_ref()?.get(&shape_id).cloned()
}

// ============================================================================
// Handle helpers: Box<AnonHandle> stored as *mut u8
// ============================================================================

/// First word of a handle: a non-canonical address, so no class instance
/// (type id), array or string (data pointer) or box (type id) starts with it.
const ANON_HANDLE_TAG: u64 = 0x52_5A_41_4E_4F_4E_00_01;

#[repr(C)]
struct AnonHandle {
    tag: u64,
    arc: Arc<AnonObject>,
}

fn new_handle(arc: Arc<AnonObject>) -> *mut u8 {
    Box::into_raw(Box::new(AnonHandle {
        tag: ANON_HANDLE_TAG,
        arc,
    })) as *mut u8
}

/// Whether `ptr` is a handle from `rayzor_anon_new` and friends, rather than
/// another reference a structural type was given (an array, a class instance).
pub(crate) fn is_anon_handle(ptr: *mut u8) -> bool {
    let addr = ptr as usize;
    addr >= 0x1000 && addr & 7 == 0 && unsafe { *(ptr as *const u64) } == ANON_HANDLE_TAG
}

/// A weak reference to the object behind an anonymous-object handle.
pub(crate) fn weak_of_handle(ptr: *mut u8) -> Option<std::sync::Weak<AnonObject>> {
    is_anon_handle(ptr).then(|| Arc::downgrade(unsafe { borrow_arc(ptr) }))
}

/// Borrow the Arc from a handle pointer (does NOT take ownership)
///
/// # Safety
/// ptr must be a valid handle returned by rayzor_anon_new or rayzor_anon_clone
unsafe fn borrow_arc(ptr: *mut u8) -> &'static Arc<AnonObject> {
    unsafe { &(*(ptr as *const AnonHandle)).arc }
}

/// The object a handle points to, for writing in place.
///
/// # Safety
/// ptr must be a valid handle, and no other reference to the object may be
/// live for the duration of the borrow.
unsafe fn object_mut(ptr: *mut u8) -> &'static mut AnonObject {
    unsafe { &mut *(Arc::as_ptr(borrow_arc(ptr)) as *mut AnonObject) }
}

// ============================================================================
// Core API
// ============================================================================

/// Create a new anonymous object with the given shape
#[unsafe(no_mangle)]
pub extern "C" fn rayzor_anon_new(shape_id: u32, field_count: u32) -> *mut u8 {
    let data = if shape_id == DYNAMIC_SHAPE {
        AnonData::Map(HashMap::new())
    } else {
        AnonData::Inline(vec![0u64; field_count as usize])
    };

    new_handle(Arc::new(AnonObject { shape_id, data }))
}

/// Clone an anonymous object handle (creates new handle sharing the same Arc)
#[unsafe(no_mangle)]
pub extern "C" fn rayzor_anon_clone(ptr: *mut u8) -> *mut u8 {
    if ptr.is_null() {
        return std::ptr::null_mut();
    }
    unsafe { new_handle(Arc::clone(borrow_arc(ptr))) }
}

/// Drop an anonymous object handle (decrements Arc refcount, frees if zero)
#[unsafe(no_mangle)]
pub extern "C" fn rayzor_anon_drop(ptr: *mut u8) {
    if ptr.is_null() {
        return;
    }
    unsafe {
        let _boxed: Box<AnonHandle> = Box::from_raw(ptr as *mut AnonHandle);
        // Box dropped here → Arc dropped → refcount decremented → object freed if zero
    }
}

/// Get field by index (optimized path for known shapes). A null object
/// inside a `try` throws, as a null class field read does; elsewhere it reads
/// as null.
#[unsafe(no_mangle)]
pub extern "C" fn rayzor_anon_get_field_by_index(ptr: *mut u8, index: u32) -> u64 {
    let ptr = crate::type_system::haxe_unbox_reference_ptr(ptr);
    if ptr.is_null() {
        if crate::exception::has_handler() {
            crate::exception::throw_with_message("Null Object Reference".to_string());
        }
        return 0;
    }
    unsafe {
        let arc_ref = borrow_arc(ptr);
        match &arc_ref.data {
            AnonData::Inline(fields) => fields.get(index as usize).copied().unwrap_or(0),
            AnonData::Map(map) => map_nth_value(map, index as usize).unwrap_or(0),
        }
    }
}

/// The value of the `index`th field in name order, the order a typed reader
/// numbers a structure's fields in.
fn map_nth_value(map: &HashMap<String, (u32, u64, u64)>, index: usize) -> Option<u64> {
    let mut names: Vec<&String> = map.keys().collect();
    names.sort();
    names
        .get(index)
        .and_then(|name| map.get(*name))
        .map(|&(_, value, _)| value)
}

/// A structure's field `name` out of `ptr`. `index` is where an object of
/// shape `shape`, the structure's own layout, keeps it; any other anonymous
/// object is searched by name, and a class instance read through its fields.
#[unsafe(no_mangle)]
pub extern "C" fn rayzor_anon_get_struct_field(
    ptr: *mut u8,
    index: u32,
    shape: u32,
    name: *mut u8,
    want: u32,
) -> u64 {
    if ptr.is_null() {
        return rayzor_anon_get_field_by_index(ptr, index);
    }
    let target = crate::reflect::structural_target(ptr);
    if is_anon_handle(target) {
        let arc = unsafe { borrow_arc(target) };
        if let AnonData::Inline(fields) = &arc.data
            && arc.shape_id == shape
        {
            return fields.get(index as usize).copied().unwrap_or(0);
        }
        return crate::reflect::field_name_str(name)
            .and_then(|field| {
                let bits = anon_raw_field(target, field)?;
                Some(adapt_field_bits(
                    bits,
                    anon_field_tag(arc.shape_id, field),
                    want,
                ))
            })
            .unwrap_or(0);
    }
    // A class holds `Null<Int>` unboxed where a structure's slot holds the box.
    let stored = crate::reflect::field_name_str(name)
        .and_then(|name| crate::reflect::class_instance_slot(target, name));
    if let Some((slot, ty)) = stored {
        let bits = unsafe { std::ptr::read_unaligned(slot) };
        return match ty {
            crate::type_system::ParamType::NullInt => {
                crate::type_system::haxe_null_int_to_dynamic(bits as i64) as u64
            }
            _ => bits,
        };
    }
    // A property with no storage reads through its `get_` accessor.
    match crate::reflect::property_accessor(target, "get_", name) {
        Some((code, env)) => {
            let getter: extern "C" fn(usize) -> *mut u8 = unsafe { std::mem::transmute(code) };
            crate::type_system::haxe_unbox_erased_return(getter(env)) as u64
        }
        None => 0,
    }
}

/// The runtime type tag a shape gives its field `name`.
fn anon_field_tag(shape_id: u32, name: &str) -> Option<u32> {
    let shape = get_shape(shape_id)?;
    let i = shape.field_names.iter().position(|n| n == name)?;
    shape.field_types.get(i).copied()
}

/// A field's bits as the reader's structure holds them: a `Null<Float>`,
/// `Null<Bool>` or `Null<Int>` slot holds a box, a `Float` or `Bool` slot the raw value.
fn adapt_field_bits(bits: u64, stored: Option<u32>, wanted: u32) -> u64 {
    use crate::type_system::{TYPE_BOOL, TYPE_DYNAMIC_TOKEN, TYPE_FLOAT};
    let Some(stored) = stored else {
        return bits;
    };
    let boxed = TYPE_DYNAMIC_TOKEN.0;
    // A type parameter's slot shares the box tag but holds raw bits: only a
    // real scalar box is opened.
    let scalar_box = || {
        crate::type_system::dynamic_box_at(bits as *mut u8).is_some_and(|d| {
            matches!(
                d.type_id,
                TYPE_FLOAT | TYPE_BOOL | crate::type_system::TYPE_INT
            )
        })
    };
    if stored == boxed && wanted == TYPE_FLOAT.0 && scalar_box() {
        crate::type_system::haxe_coerce_dynamic_to_float(bits as *mut u8).to_bits()
    } else if stored == boxed && wanted == TYPE_BOOL.0 && scalar_box() {
        crate::type_system::haxe_dynamic_truthy(bits as *mut u8) as u64
    } else if stored == TYPE_FLOAT.0 && wanted == boxed {
        crate::type_system::haxe_box_float_ptr(f64::from_bits(bits)) as u64
    } else if stored == TYPE_BOOL.0 && wanted == boxed {
        crate::type_system::haxe_box_bool_ptr(bits != 0) as u64
    } else if stored == crate::type_system::TYPE_INT.0 && wanted == boxed {
        crate::type_system::haxe_box_int_ptr(bits as i32 as i64) as u64
    } else {
        bits
    }
}

/// Store `value` into a structure's field `name`; see `rayzor_anon_get_struct_field`.
#[unsafe(no_mangle)]
pub extern "C" fn rayzor_anon_set_struct_field(
    ptr: *mut u8,
    index: u32,
    shape: u32,
    name: *mut u8,
    value: u64,
) {
    if ptr.is_null() {
        return;
    }
    let target = crate::reflect::structural_target(ptr);
    if !is_anon_handle(target) {
        if let Some((slot, ty)) = crate::reflect::field_name_str(name)
            .and_then(|name| crate::reflect::class_instance_slot(target, name))
        {
            let bits = match ty {
                crate::type_system::ParamType::NullInt => {
                    crate::type_system::haxe_null_int_from_dynamic(value as *mut u8) as u64
                }
                _ => value,
            };
            unsafe { std::ptr::write_unaligned(slot, bits) };
        }
        return;
    }
    let obj = unsafe { object_mut(target) };
    if obj.shape_id == shape
        && let AnonData::Inline(fields) = &mut obj.data
    {
        if let Some(slot) = fields.get_mut(index as usize) {
            *slot = value;
        }
        return;
    }
    let Some(name) = crate::reflect::field_name_str(name) else {
        return;
    };
    match &mut obj.data {
        AnonData::Inline(fields) => {
            let position = get_shape(obj.shape_id)
                .and_then(|shape| shape.field_names.iter().position(|n| n == name));
            if let Some(slot) = position.and_then(|i| fields.get_mut(i)) {
                *slot = value;
            }
        }
        AnonData::Map(map) => {
            if let Some(entry) = map.get_mut(name) {
                entry.1 = value;
            }
        }
    }
}

/// Set field by index (optimized path for known shapes)
#[unsafe(no_mangle)]
pub extern "C" fn rayzor_anon_set_field_by_index(ptr: *mut u8, index: u32, value: u64) {
    if ptr.is_null() {
        return;
    }
    unsafe {
        let obj = object_mut(ptr);
        if let AnonData::Inline(fields) = &mut obj.data
            && (index as usize) < fields.len()
        {
            fields[index as usize] = value;
        }
    }
}

/// Check if field exists by name
#[unsafe(no_mangle)]
pub extern "C" fn rayzor_anon_has_field(ptr: *mut u8, name_ptr: *const u8, name_len: u32) -> bool {
    if !is_anon_handle(ptr) || name_ptr.is_null() {
        return false;
    }
    unsafe {
        let arc_ref = borrow_arc(ptr);
        let name =
            std::str::from_utf8_unchecked(std::slice::from_raw_parts(name_ptr, name_len as usize));

        match &arc_ref.data {
            AnonData::Inline(fields) => {
                if let Some(shape) = get_shape(arc_ref.shape_id) {
                    shape
                        .field_names
                        .iter()
                        .position(|n| n == name)
                        .is_some_and(|i| !slot_absent(&shape, fields, i))
                } else {
                    false
                }
            }
            AnonData::Map(map) => map.contains_key(name),
        }
    }
}

/// A field's stored bits, by name; `None` when the object has no such field.
pub(crate) fn anon_raw_field(ptr: *mut u8, name: &str) -> Option<u64> {
    if !is_anon_handle(ptr) {
        return None;
    }
    let arc_ref = unsafe { borrow_arc(ptr) };
    match &arc_ref.data {
        AnonData::Inline(fields) => {
            let shape = get_shape(arc_ref.shape_id)?;
            let idx = shape.field_names.iter().position(|n| n == name)?;
            fields.get(idx).copied()
        }
        AnonData::Map(map) => map.get(name).map(|&(_, v, _)| v),
    }
}

/// Get field by name as a DynamicValue pointer; Dynamic slots return their stored box.
#[unsafe(no_mangle)]
pub extern "C" fn rayzor_anon_get_field(
    ptr: *mut u8,
    name_ptr: *const u8,
    name_len: u32,
) -> *mut u8 {
    if !is_anon_handle(ptr) || name_ptr.is_null() {
        return std::ptr::null_mut();
    }
    unsafe {
        let arc_ref = borrow_arc(ptr);
        let name =
            std::str::from_utf8_unchecked(std::slice::from_raw_parts(name_ptr, name_len as usize));

        match &arc_ref.data {
            AnonData::Inline(fields) => {
                if let Some(shape) = get_shape(arc_ref.shape_id) {
                    if let Some(idx) = shape.field_names.iter().position(|n| n == name) {
                        let value = fields[idx];
                        let type_id = shape.field_types[idx];
                        box_value_with_layout(type_id, value, shape.array_slot_layouts[idx])
                    } else {
                        std::ptr::null_mut()
                    }
                } else {
                    std::ptr::null_mut()
                }
            }
            AnonData::Map(map) => {
                if let Some(&(type_id, value, layout)) = map.get(name) {
                    box_value_with_layout(type_id, value, layout)
                } else {
                    std::ptr::null_mut()
                }
            }
        }
    }
}

/// Set field by name (dynamic path)
/// value_ptr: pointer to DynamicValue containing the value to store
#[unsafe(no_mangle)]
pub extern "C" fn rayzor_anon_set_field(
    ptr: *mut u8,
    name_ptr: *const u8,
    name_len: u32,
    value_ptr: *mut u8,
) {
    if ptr.is_null() || name_ptr.is_null() {
        return;
    }
    let name = unsafe {
        String::from_utf8_lossy(std::slice::from_raw_parts(name_ptr, name_len as usize)).to_string()
    };

    // Extract type_id and raw value from DynamicValue pointer. A scalar word
    // is its own value; a Dynamic slot keeps the word itself.
    let word = crate::erased_word::scalar_word(value_ptr);
    let (type_id, raw_value) = if let Some(word) = word {
        match word {
            crate::erased_word::Scalar::Int(i) => (TYPE_INT.0, i as i64 as u64),
            crate::erased_word::Scalar::Float(f) => (TYPE_FLOAT.0, f.to_bits()),
        }
    } else if value_ptr.is_null() {
        (TYPE_NULL.0, 0u64)
    } else {
        unsafe {
            let dv = *(value_ptr as *const DynamicValue);
            if dv.value_ptr.is_null() {
                (dv.type_id.0, 0u64)
            } else if dv.type_id == TYPE_BOOL {
                (dv.type_id.0, *(dv.value_ptr as *const bool) as u64)
            } else if dv.type_id == TYPE_INT || dv.type_id == TYPE_FLOAT {
                // Primitive types: dereference to get the raw value
                (dv.type_id.0, *(dv.value_ptr as *const u64))
            } else {
                // Reference types (String, AnonObject, Array, user types):
                // store the pointer itself, not the dereferenced value.
                // StringPtr is 16 bytes — dereferencing would lose the length.
                (dv.type_id.0, dv.value_ptr as u64)
            }
        }
    };

    let layout = if word.is_some() {
        0
    } else {
        crate::type_system::boxed_array_slot_layout(value_ptr).unwrap_or(0)
    };

    unsafe {
        let obj = object_mut(ptr);

        match &mut obj.data {
            AnonData::Inline(fields) => {
                // Check if field exists in shape
                if let Some(shape) = get_shape(obj.shape_id)
                    && let Some(idx) = shape.field_names.iter().position(|n| n == &name)
                {
                    if shape.field_types[idx] == TYPE_DYNAMIC_TOKEN.0 {
                        fields[idx] = value_ptr as u64;
                        return;
                    }
                    fields[idx] = raw_value;
                    // A slot that held `null` (or another type) now reads as
                    // what was stored; the layout and indices stay the same.
                    if type_id != TYPE_NULL.0
                        && (shape.field_types[idx] != type_id
                            || shape.array_slot_layouts[idx] != layout)
                    {
                        obj.shape_id = retyped_shape(obj.shape_id, &shape, idx, type_id, layout);
                    }
                    return;
                }
                // Field not in shape → promote to Map
                let mut map = HashMap::new();
                if let Some(shape) = get_shape(obj.shape_id) {
                    for (i, field_name) in shape.field_names.iter().enumerate() {
                        map.insert(
                            field_name.clone(),
                            (shape.field_types[i], fields[i], shape.array_slot_layouts[i]),
                        );
                    }
                }
                map.insert(name, (type_id, raw_value, layout));
                obj.shape_id = DYNAMIC_SHAPE;
                obj.data = AnonData::Map(map);
            }
            AnonData::Map(map) => {
                let value = if map
                    .get(&name)
                    .is_some_and(|(ty, _, _)| *ty == TYPE_DYNAMIC_TOKEN.0)
                {
                    (TYPE_DYNAMIC_TOKEN.0, value_ptr as u64, 0)
                } else {
                    (type_id, raw_value, layout)
                };
                map.insert(name, value);
            }
        }
    }
}

/// Delete field by name (returns true if field existed)
#[unsafe(no_mangle)]
pub extern "C" fn rayzor_anon_delete_field(
    ptr: *mut u8,
    name_ptr: *const u8,
    name_len: u32,
) -> bool {
    if ptr.is_null() || name_ptr.is_null() {
        return false;
    }
    let name = unsafe {
        String::from_utf8_lossy(std::slice::from_raw_parts(name_ptr, name_len as usize)).to_string()
    };

    unsafe {
        let obj = object_mut(ptr);

        match &mut obj.data {
            AnonData::Inline(fields) => {
                // Must promote to Map to delete a field
                if let Some(shape) = get_shape(obj.shape_id) {
                    let mut map = HashMap::new();
                    let mut found = false;
                    for (i, field_name) in shape.field_names.iter().enumerate() {
                        if field_name == &name {
                            found = true;
                            continue;
                        }
                        map.insert(
                            field_name.clone(),
                            (shape.field_types[i], fields[i], shape.array_slot_layouts[i]),
                        );
                    }
                    obj.shape_id = DYNAMIC_SHAPE;
                    obj.data = AnonData::Map(map);
                    found
                } else {
                    false
                }
            }
            AnonData::Map(map) => map.remove(&name).is_some(),
        }
    }
}

/// Get all field names as a HaxeArray of HaxeString pointers
#[unsafe(no_mangle)]
pub extern "C" fn rayzor_anon_fields(ptr: *mut u8) -> *mut u8 {
    use crate::haxe_array::HaxeArray;
    use crate::haxe_string::HaxeString;

    if ptr.is_null() {
        return std::ptr::null_mut();
    }

    let field_names: Vec<String> = unsafe {
        let arc_ref = borrow_arc(ptr);
        match &arc_ref.data {
            AnonData::Inline(fields) => {
                if let Some(shape) = get_shape(arc_ref.shape_id) {
                    (0..shape.field_names.len())
                        .filter(|&i| !slot_absent(&shape, fields, i))
                        .map(|i| shape.field_names[i].clone())
                        .collect()
                } else {
                    Vec::new()
                }
            }
            AnonData::Map(map) => {
                let mut keys: Vec<String> = map.keys().cloned().collect();
                keys.sort();
                keys
            }
        }
    };

    unsafe {
        let arr_layout = std::alloc::Layout::new::<HaxeArray>();
        let arr_ptr = std::alloc::alloc(arr_layout) as *mut HaxeArray;
        if arr_ptr.is_null() {
            return std::ptr::null_mut();
        }
        crate::haxe_array::haxe_array_new(arr_ptr, std::mem::size_of::<*mut HaxeString>());

        for name in &field_names {
            // Create a HaxeString for this field name
            let hs_layout = std::alloc::Layout::new::<HaxeString>();
            let hs_ptr = std::alloc::alloc(hs_layout) as *mut HaxeString;
            if !hs_ptr.is_null() {
                crate::haxe_string::haxe_string_from_bytes(hs_ptr, name.as_ptr(), name.len());
                // Push the HaxeString pointer into the array
                crate::haxe_array::haxe_array_push(
                    arr_ptr,
                    &hs_ptr as *const *mut HaxeString as *const u8,
                );
            }
        }

        arr_ptr as *mut u8
    }
}

/// Deep copy an anonymous object (creates independent clone)
#[unsafe(no_mangle)]
pub extern "C" fn rayzor_anon_copy(ptr: *mut u8) -> *mut u8 {
    if ptr.is_null() {
        return std::ptr::null_mut();
    }
    unsafe { new_handle(Arc::new((**borrow_arc(ptr)).clone())) }
}

// ============================================================================
// Helpers
// ============================================================================

fn box_value_with_layout(type_id: u32, value: u64, layout: u64) -> *mut u8 {
    if type_id == TYPE_ARRAY.0 && value != 0 {
        crate::type_system::haxe_box_array_ptr(value as *mut u8, layout)
    } else {
        box_value_as_dynamic(type_id, value)
    }
}

/// Box a raw u64 value as a DynamicValue pointer based on type_id
fn box_value_as_dynamic(type_id: u32, value: u64) -> *mut u8 {
    match TypeId(type_id) {
        // Dynamic slots already hold a box describing the payload's concrete type.
        t if t == TYPE_DYNAMIC_TOKEN => value as *mut u8,
        t if t == TYPE_INT => {
            crate::type_system::BOX_INT_VIA_ANON.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            crate::type_system::haxe_box_int_ptr(value as i64)
        }
        t if t == TYPE_FLOAT => crate::type_system::haxe_box_float_ptr(f64::from_bits(value)),
        t if t == TYPE_BOOL => crate::type_system::haxe_box_bool_ptr(value != 0),
        t if t == TYPE_STRING && value == 0 => std::ptr::null_mut(),
        t if t == TYPE_STRING => {
            crate::type_system::haxe_box_reference_ptr(value as *mut u8, TYPE_STRING.0)
        }
        t if t == TYPE_NULL => std::ptr::null_mut(),
        // An enum slot holds a discriminant or a cell; 0 is null only for a cell.
        t if crate::type_system::get_type_info(t).is_some_and(|i| i.enum_info.is_some()) => {
            crate::type_system::box_enum_slot(value, type_id)
        }
        _ if value == 0 => std::ptr::null_mut(),
        _ => {
            // Object or anon type — the value is a pointer
            crate::type_system::haxe_box_reference_ptr(value as *mut u8, type_id)
        }
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_anon_new_and_drop() {
        let handle = rayzor_anon_new(DYNAMIC_SHAPE, 0);
        assert!(!handle.is_null());
        rayzor_anon_drop(handle);
    }

    #[test]
    fn test_inline_get_set() {
        // Create an inline object with 3 fields
        let handle = rayzor_anon_new(0, 3);
        rayzor_anon_set_field_by_index(handle, 0, 42);
        rayzor_anon_set_field_by_index(handle, 1, 100);
        rayzor_anon_set_field_by_index(handle, 2, f64::to_bits(2.78));

        assert_eq!(rayzor_anon_get_field_by_index(handle, 0), 42);
        assert_eq!(rayzor_anon_get_field_by_index(handle, 1), 100);
        assert_eq!(
            f64::from_bits(rayzor_anon_get_field_by_index(handle, 2)),
            2.78
        );

        rayzor_anon_drop(handle);
    }

    #[test]
    fn bool_field_reads_only_the_payload_byte() {
        let handle = rayzor_anon_new(DYNAMIC_SHAPE, 0);
        let payload = 0xffffffffffffff00u64;
        let value = DynamicValue {
            pad: 0,
            type_id: TYPE_BOOL,
            value_ptr: (&payload as *const u64).cast_mut().cast(),
        };
        rayzor_anon_set_field(
            handle,
            b"value".as_ptr(),
            5,
            (&value as *const DynamicValue).cast_mut().cast(),
        );
        assert_eq!(rayzor_anon_get_field_by_index(handle, 0), 0);
        rayzor_anon_drop(handle);
    }

    #[test]
    fn test_clone_shares_object() {
        // Create object with 2 fields
        let a = rayzor_anon_new(DYNAMIC_SHAPE, 0);
        rayzor_anon_drop(a);

        let a = rayzor_anon_new(0, 2);
        rayzor_anon_set_field_by_index(a, 0, 10);
        rayzor_anon_set_field_by_index(a, 1, 20);

        // Clone: a and b are two handles onto one object
        let b = rayzor_anon_clone(a);

        // A write through either handle is seen through both
        rayzor_anon_set_field_by_index(b, 0, 99);

        assert_eq!(rayzor_anon_get_field_by_index(a, 0), 99);
        assert_eq!(rayzor_anon_get_field_by_index(b, 0), 99);

        rayzor_anon_drop(a);
        rayzor_anon_drop(b);
    }

    #[test]
    fn test_deep_copy() {
        let a = rayzor_anon_new(0, 2);
        rayzor_anon_set_field_by_index(a, 0, 42);
        rayzor_anon_set_field_by_index(a, 1, 99);

        let b = rayzor_anon_copy(a);
        rayzor_anon_set_field_by_index(b, 0, 1000);

        assert_eq!(rayzor_anon_get_field_by_index(a, 0), 42);
        assert_eq!(rayzor_anon_get_field_by_index(b, 0), 1000);

        rayzor_anon_drop(a);
        rayzor_anon_drop(b);
    }
}
