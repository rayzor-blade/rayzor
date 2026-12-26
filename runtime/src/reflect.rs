//! Haxe Reflect and Type API runtime implementation
//!
//! Implements the core Reflect methods (hasField, field, setField, deleteField, fields,
//! isObject, isFunction, copy) and Type.typeof for anonymous objects.
//!
//! All functions receive raw `*mut u8` pointers from JIT code:
//! - `obj`: anonymous object handle (see `anon_object`)
//! - `field`: HaxeString pointer containing the field name
//! - `value`: DynamicValue pointer for set operations

use crate::anon_object;
use crate::haxe_string::HaxeString;
use crate::type_system::{
    DynamicValue, ParamType, TYPE_ARRAY, TYPE_BOOL, TYPE_CLASS_TOKEN, TYPE_DYNAMIC_TOKEN,
    TYPE_ENUM_TOKEN, TYPE_FLOAT, TYPE_FUNCTION, TYPE_INT, TYPE_NULL, TYPE_STRING, TYPE_VOID,
    TypeId, box_class_field_as_dynamic, dynamic_box_at, enum_constructor_field, get_type_info,
    haxe_box_int_ptr, is_class_type, lookup_class_field, reflected_class_token,
};

mod strings;

/// Haxe ValueType constructor ordinals (matches Type.hx ValueType order)
pub const TVALUETYPE_TNULL: i32 = 0;
pub const TVALUETYPE_TINT: i32 = 1;
pub const TVALUETYPE_TINT64: i32 = 2;
pub const TVALUETYPE_TFLOAT: i32 = 3;
pub const TVALUETYPE_TBOOL: i32 = 4;
pub const TVALUETYPE_TOBJECT: i32 = 5;
pub const TVALUETYPE_TFUNCTION: i32 = 6;
pub const TVALUETYPE_TCLASS: i32 = 7;
pub const TVALUETYPE_TENUM: i32 = 8;
pub const TVALUETYPE_TUNKNOWN: i32 = 9;

// ============================================================================
// Helper: extract field name bytes from HaxeString pointer
// ============================================================================

/// Extract (ptr, len) from a HaxeString pointer
///
/// # Safety
/// field_ptr must be a valid HaxeString pointer or null
unsafe fn extract_field_name(field_ptr: *mut u8) -> Option<(*const u8, u32)> {
    unsafe {
        // A name typed Dynamic arrives in its String box.
        let field_ptr = match dynamic_box_at(field_ptr) {
            Some(d) if d.type_id == TYPE_STRING => d.value_ptr,
            _ => field_ptr,
        };
        if field_ptr.is_null() {
            return None;
        }
        let hs = &*(field_ptr as *const HaxeString);
        if hs.ptr.is_null() || hs.len == 0 {
            return None;
        }
        Some((hs.ptr as *const u8, hs.len as u32))
    }
}

// ============================================================================
// Reflect API
// ============================================================================

/// Try to unwrap a DynamicValue* that wraps an anonymous object.
///
/// If `ptr` points to a DynamicValue with type_id == TYPE_ANON_OBJECT,
/// returns the inner `value_ptr` (the actual anon handle). Otherwise returns
/// `ptr` unchanged. This enables Reflect methods to work on both raw anon
/// handles and DynamicValue-wrapped anon objects (e.g. from Json.parse).
///
/// Safety: the first 4 bytes of a raw anon handle are its tag, never 6.
/// So the `type_id == 6` check reliably distinguishes the two cases.
/// What a builtin-tagged box holds, for the entries that expect an object:
/// an array or string (which answer `length`), or a scalar or function
/// (which has no fields). An anonymous object's or a class instance's box is
/// unwrapped by the caller.
enum BuiltinBox {
    Array(*mut u8),
    String(*mut u8),
    Scalar,
}

fn builtin_box(ptr: *mut u8) -> Option<BuiltinBox> {
    let d = dynamic_box_at(ptr)?;
    match d.type_id {
        TYPE_ARRAY => Some(BuiltinBox::Array(d.value_ptr)),
        TYPE_STRING => Some(BuiltinBox::String(d.value_ptr)),
        TYPE_VOID | TYPE_NULL | TYPE_BOOL | TYPE_INT | TYPE_FLOAT | TYPE_FUNCTION => {
            Some(BuiltinBox::Scalar)
        }
        _ => None,
    }
}

fn builtin_length(b: &BuiltinBox) -> Option<i64> {
    match b {
        BuiltinBox::Array(p) if !p.is_null() => Some(crate::haxe_array::haxe_array_length(
            *p as *const crate::haxe_array::HaxeArray,
        ) as i64),
        BuiltinBox::String(p) if !p.is_null() => {
            Some(crate::haxe_string::haxe_string_length(*p as *const HaxeString) as i64)
        }
        _ => None,
    }
}

fn builtin_field(b: &BuiltinBox, name: &str) -> *mut u8 {
    if name == "length" {
        // Not `.map(haxe_box_int_ptr)`: an extern fn item is not an `FnOnce` on every toolchain.
        return match builtin_length(b) {
            Some(length) => haxe_box_int_ptr(length),
            None => std::ptr::null_mut(),
        };
    }
    match b {
        BuiltinBox::String(receiver) => strings::field(*receiver as *const HaxeString, name),
        _ => std::ptr::null_mut(),
    }
}

/// The object a Dynamic box holds: an anonymous object's handle, or the
/// instance a class box wraps, which may itself sit in an anonymous box.
unsafe fn unwrap_anon_dynamic(ptr: *mut u8) -> *mut u8 {
    unsafe {
        let mut ptr = ptr;
        let type_id = std::ptr::read_unaligned(ptr as *const u32);
        if type_id == anon_object::TYPE_ANON_OBJECT.0 {
            let dv = std::ptr::read_unaligned(ptr as *const DynamicValue);
            if !dv.value_ptr.is_null() {
                ptr = dv.value_ptr;
            }
        } else if crate::type_system::is_reference_box(ptr)
            && let Some(dv) = crate::type_system::dynamic_box_at(ptr)
            && anon_object::is_anon_handle(dv.value_ptr)
        {
            // A box typed by an erased parameter still holds a handle.
            ptr = dv.value_ptr;
        }
        crate::type_system::class_box_instance(ptr).unwrap_or(ptr)
    }
}

/// Read the runtime type_id at offset 0 of an object pointer.
/// Returns the lower 32 bits as `u32` (rayzor's class type_ids fit
/// in u32; the slot is i64 with the high half zeroed).
///
/// # Safety
/// `obj` must point to a class instance with the standard
/// `[type_id: i64, fields...]` layout or to anon-shaped memory
/// (where the first 4 bytes are the low bits of a heap pointer
/// rather than a type_id). Callers MUST gate the interpretation
/// via [`is_class_type`] before treating the value as a class id.
unsafe fn read_class_type_id(obj: *mut u8) -> u32 {
    unsafe { std::ptr::read_unaligned(obj as *const u32) }
}

/// The object a structure-typed value is: the anonymous handle or class
/// instance behind `ptr`, with any Dynamic box removed.
pub(crate) fn structural_target(ptr: *mut u8) -> *mut u8 {
    unsafe { unwrap_anon_dynamic(ptr) }
}

/// The slot of instance field `name` when `obj` is a class instance, with its kind.
pub(crate) fn class_instance_slot(obj: *mut u8, name: &str) -> Option<(*mut u64, ParamType)> {
    unsafe {
        let type_id = read_class_type_id(obj);
        if !is_class_type(type_id) {
            return None;
        }
        let (offset, ty) = lookup_class_field(type_id, name)?;
        Some((obj.add(offset) as *mut u64, ty))
    }
}

/// The name a field-name argument holds.
pub(crate) fn field_name_str<'a>(field: *mut u8) -> Option<&'a str> {
    unsafe {
        let (ptr, len) = extract_field_name(field)?;
        Some(std::str::from_utf8_unchecked(std::slice::from_raw_parts(
            ptr,
            len as usize,
        )))
    }
}

/// Reflect.hasField(obj, field) -> Bool
///
/// Handles class instances (via `lookup_class_field`) and anon
/// objects (via `rayzor_anon_get_field`). DynamicValue-wrapped
/// anons get unwrapped first.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_reflect_has_field(obj: *mut u8, field: *mut u8) -> bool {
    if obj.is_null() {
        return false;
    }
    unsafe {
        let (name_ptr, name_len) = match extract_field_name(field) {
            Some(p) => p,
            None => return false,
        };
        // A class used as a value is its 32-bit type id: its statics.
        if (obj as usize) >> 32 == 0 {
            let name = std::str::from_utf8_unchecked(std::slice::from_raw_parts(
                name_ptr,
                name_len as usize,
            ));
            return get_type_info(TypeId(obj as u32))
                .and_then(|info| info.class_info)
                .is_some_and(|class| class.static_fields.contains(&name));
        }
        if let Some(b) = builtin_box(obj) {
            let name = std::str::from_utf8_unchecked(std::slice::from_raw_parts(
                name_ptr,
                name_len as usize,
            ));
            return name == "length" && builtin_length(&b).is_some();
        }
        let actual = unwrap_anon_dynamic(obj);
        // Class-instance fast path: type_id at offset 0 maps to a
        // registered class? Walk the hierarchy via
        // `lookup_class_field`.
        let type_id_lo = read_class_type_id(actual);
        if is_class_type(type_id_lo) {
            let name = std::str::from_utf8_unchecked(std::slice::from_raw_parts(
                name_ptr,
                name_len as usize,
            ));
            return lookup_class_field(type_id_lo, name).is_some();
        }
        anon_object::rayzor_anon_has_field(actual, name_ptr, name_len)
    }
}

/// Reflect.field(obj, field) -> Dynamic
///
/// Handles both class instances (via the RTTI field-lookup table)
/// and anonymous objects (via the shape map). Returns null when the
/// field doesn't exist.
///
/// obj: class-instance pointer, anon-object handle, or
/// DynamicValue wrapping either.
/// field: HaxeString pointer.
/// Returns: `DynamicValue*`, or null on miss.
/// Getter and setter thunk codes of class statics, by type id and name.
type StaticAccessors = std::collections::HashMap<(u32, String), (usize, usize)>;
static STATIC_FIELDS: std::sync::RwLock<Option<StaticAccessors>> = std::sync::RwLock::new(None);

/// Records a class static's accessors: `getter(env) -> box`,
/// `setter(env, box)`; either record may be null.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_register_static_field(
    type_id: i64,
    name: *mut u8,
    getter: *const u8,
    setter: *const u8,
) {
    let Some((ptr, len)) = (unsafe { extract_field_name(name) }) else {
        return;
    };
    let name =
        unsafe { std::str::from_utf8_unchecked(std::slice::from_raw_parts(ptr, len as usize)) };
    let code = |record: *const u8| {
        if record.is_null() {
            0
        } else {
            unsafe { *(record as *const usize) }
        }
    };
    STATIC_FIELDS
        .write()
        .unwrap()
        .get_or_insert_with(Default::default)
        .insert(
            (type_id as u32, name.to_string()),
            (code(getter), code(setter)),
        );
}

fn static_accessors(type_id: u32, field: *mut u8) -> Option<(usize, usize)> {
    let (ptr, len) = unsafe { extract_field_name(field)? };
    let name =
        unsafe { std::str::from_utf8_unchecked(std::slice::from_raw_parts(ptr, len as usize)) };
    STATIC_FIELDS
        .read()
        .unwrap()
        .as_ref()?
        .get(&(type_id, name.to_string()))
        .copied()
}

/// The class a value names when it is a class used as a value: its bare
/// 32-bit type id, or that id in a box.
fn class_token_of(obj: *mut u8) -> Option<u32> {
    if obj.is_null() {
        return None;
    }
    if (obj as usize) >> 32 == 0 {
        return Some(obj as u32);
    }
    let d = dynamic_box_at(obj)?;
    let token = d.value_ptr as usize;
    (token != 0 && token >> 32 == 0 && token as u32 == d.type_id.0).then_some(token as u32)
}

fn static_field_get(type_id: u32, field: *mut u8) -> Option<*mut u8> {
    let (getter, _) = static_accessors(type_id, field)?;
    if getter == 0 {
        return None;
    }
    let getter: extern "C" fn(*mut u8) -> *mut u8 = unsafe { std::mem::transmute(getter) };
    Some(getter(std::ptr::null_mut()))
}

/// A field read through a class or enum used as a value: a class's static,
/// or an enum's constructor.
fn type_value_field(type_id: u32, field: *mut u8) -> *mut u8 {
    static_field_get(type_id, field)
        .or_else(|| {
            let (ptr, len) = unsafe { extract_field_name(field)? };
            let name = unsafe { std::slice::from_raw_parts(ptr, len as usize) };
            enum_constructor_field(type_id, std::str::from_utf8(name).ok()?)
        })
        .unwrap_or(std::ptr::null_mut())
}

fn static_field_set(type_id: u32, field: *mut u8, value: *mut u8) {
    if let Some((_, setter)) = static_accessors(type_id, field)
        && setter != 0
    {
        let setter: extern "C" fn(*mut u8, *mut u8) = unsafe { std::mem::transmute(setter) };
        setter(std::ptr::null_mut(), value);
    }
}

/// `haxe_reflect_field` of a value bound to a type parameter: the
/// specialisation's `tag` says what a raw String or Array is, as neither
/// carries a type of its own.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_reflect_field_typed(obj: *mut u8, field: *mut u8, tag: i32) -> *mut u8 {
    use crate::type_system::ValueTag;
    let type_id = match ValueTag::from_i32(crate::erased_word::element_tag(tag)) {
        Some(ValueTag::String) => TYPE_STRING,
        Some(ValueTag::Array) => TYPE_ARRAY,
        _ => return haxe_reflect_field(obj, field),
    };
    if obj.is_null() || builtin_box(obj).is_some() {
        return haxe_reflect_field(obj, field);
    }
    let mut boxed = DynamicValue {
        type_id,
        pad: 0,
        value_ptr: obj,
    };
    haxe_reflect_field((&mut boxed as *mut DynamicValue).cast(), field)
}

#[unsafe(no_mangle)]
pub extern "C" fn haxe_reflect_field(obj: *mut u8, field: *mut u8) -> *mut u8 {
    // A scalar word has no fields.
    if obj.is_null() || crate::erased_word::scalar_word(obj).is_some() {
        return std::ptr::null_mut();
    }
    // A class or enum used as a value.
    if let Some(class) = class_token_of(obj) {
        return type_value_field(class, field);
    }
    unsafe {
        let (name_ptr, name_len) = match extract_field_name(field) {
            Some(p) => p,
            None => return std::ptr::null_mut(),
        };
        if let Some(b) = builtin_box(obj) {
            let name = std::str::from_utf8_unchecked(std::slice::from_raw_parts(
                name_ptr,
                name_len as usize,
            ));
            return builtin_field(&b, name);
        }
        let actual = unwrap_anon_dynamic(obj);
        let type_id_lo = read_class_type_id(actual);
        if is_class_type(type_id_lo) {
            let name = std::str::from_utf8_unchecked(std::slice::from_raw_parts(
                name_ptr,
                name_len as usize,
            ));
            return class_field_of(type_id_lo, actual, name);
        }
        anon_object::rayzor_anon_get_field(actual, name_ptr, name_len)
    }
}

/// `obj.name` for an instance of the registered class `type_id`: the field's
/// slot, boxed; or, for a method, a function-tagged box carrying the object
/// (it answers `!= null` and `Reflect.isFunction`; nothing here can bind it
/// into a callable closure); else null.
unsafe fn class_field_of(type_id: u32, obj: *mut u8, name: &str) -> *mut u8 {
    unsafe {
        match lookup_class_field(type_id, name) {
            Some((offset, ty)) => {
                let slot_ptr = obj.add(offset) as *const u64;
                let value = std::ptr::read_unaligned(slot_ptr);
                match crate::type_system::lookup_class_field_enum(type_id, name) {
                    Some(enum_id) => crate::type_system::box_enum_slot(value, enum_id),
                    None => box_class_field_as_dynamic(value, ty),
                }
            }
            // A method with a registered thunk (under its run-time name,
            // which `@:native` may change) is a callable bound closure;
            // another declared method a function-tagged box of the object.
            None => match method_code_in_chain(type_id, name) {
                Some(code) => crate::type_system::haxe_box_reference_ptr(
                    crate::closure_entries::bound_method_record(code, obj),
                    TYPE_FUNCTION.0,
                ),
                None if class_declares_method(type_id, name) => {
                    crate::type_system::haxe_box_reference_ptr(obj, TYPE_FUNCTION.0)
                }
                None => std::ptr::null_mut(),
            },
        }
    }
}

/// The instance accessor `prefix + name` of the class `obj` is, as a
/// dynamic-entry closure `(code, env)`.
pub(crate) fn property_accessor(
    obj: *mut u8,
    prefix: &str,
    field: *mut u8,
) -> Option<(usize, usize)> {
    let (ptr, len) = unsafe { extract_field_name(field)? };
    let name =
        unsafe { std::str::from_utf8_unchecked(std::slice::from_raw_parts(ptr, len as usize)) };
    let actual = unsafe { unwrap_anon_dynamic(obj) };
    let type_id = unsafe { read_class_type_id(actual) };
    if !is_class_type(type_id) {
        return None;
    }
    let code = method_code_in_chain(type_id, &format!("{prefix}{name}"))?;
    let record = crate::closure_entries::bound_method_record(code, actual);
    let view = crate::closure_entries::haxe_closure_dynamic_view(record);
    if view.is_null() {
        return None;
    }
    unsafe { Some((*(view as *const usize), *(view as *const usize).add(1))) }
}

/// Reflect.getProperty: through the `get_` accessor when the class has one.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_reflect_get_property(obj: *mut u8, field: *mut u8) -> *mut u8 {
    if !obj.is_null()
        && class_token_of(obj).is_none()
        && let Some((code, env)) = property_accessor(obj, "get_", field)
    {
        let getter: extern "C" fn(usize) -> *mut u8 = unsafe { std::mem::transmute(code) };
        return getter(env);
    }
    haxe_reflect_field(obj, field)
}

/// Reflect.setProperty: through the `set_` accessor when the class has one.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_reflect_set_property(obj: *mut u8, field: *mut u8, value: *mut u8) {
    if !obj.is_null()
        && class_token_of(obj).is_none()
        && let Some((code, env)) = property_accessor(obj, "set_", field)
    {
        let setter: extern "C" fn(usize, *mut u8) -> *mut u8 = unsafe { std::mem::transmute(code) };
        setter(env, value);
        return;
    }
    haxe_reflect_set_field(obj, field, value)
}

/// The bound thunk registered for `name` on the class or its nearest parent.
fn method_code_in_chain(start_type_id: u32, name: &str) -> Option<usize> {
    let mut current = Some(start_type_id);
    while let Some(tid) = current {
        if let Some(code) = crate::closure_entries::method_code(tid, name) {
            return Some(code);
        }
        current = get_type_info(TypeId(tid))?
            .class_info
            .as_ref()?
            .super_type_id;
    }
    None
}

/// Whether `name` is an instance method of the class or one of its parents.
fn class_declares_method(start_type_id: u32, name: &str) -> bool {
    let mut current = Some(start_type_id);
    while let Some(tid) = current {
        let Some(info) = get_type_info(TypeId(tid)) else {
            return false;
        };
        let Some(class_info) = info.class_info.as_ref() else {
            return false;
        };
        if class_info.instance_methods.contains(&name) {
            return true;
        }
        current = class_info.super_type_id;
    }
    false
}

/// `d.field` for a Dynamic `d`: read through the box's tag.
///
/// A Dynamic is a `DynamicValue` box, and only its tag says what the
/// payload is -- an array or string exposes its builtin fields, a
/// scalar has no fields, an anonymous object or class instance goes to
/// `haxe_reflect_field` on the payload. A slot that is not a box at all is
/// taken as the object itself.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_dynamic_field(obj: *mut u8, field: *mut u8) -> *mut u8 {
    // A scalar word has no fields.
    if obj.is_null() || crate::erased_word::scalar_word(obj).is_some() {
        return std::ptr::null_mut();
    }
    // A class or enum used as a value.
    if let Some(class) = class_token_of(obj) {
        return type_value_field(class, field);
    }
    if crate::type_system::is_raw_class_instance(obj) {
        return haxe_reflect_field(obj, field);
    }
    // A raw anonymous-object handle starts with an Arc pointer. Its low word
    // can look like a user type ID, but only registered IDs name Dynamic boxes.
    let tag = unsafe { std::ptr::read_unaligned(obj as *const u32) };
    if tag > TYPE_ARRAY.0 && get_type_info(TypeId(tag)).is_none() {
        return haxe_reflect_field(obj, field);
    }
    let Some(d) = dynamic_box_at(obj).filter(|d| d.tag_is_known()) else {
        return haxe_reflect_field(obj, field);
    };
    let name = unsafe {
        match extract_field_name(field) {
            Some((ptr, len)) => {
                std::str::from_utf8_unchecked(std::slice::from_raw_parts(ptr, len as usize))
            }
            None => return std::ptr::null_mut(),
        }
    };
    match builtin_box(obj) {
        Some(b) => builtin_field(&b, name),
        // An anonymous object reflects on its handle. A class instance is
        // read by the class the box names: a runtime-implemented class (an
        // iterator, a map) carries no header of its own to name it.
        None if d.type_id == anon_object::TYPE_ANON_OBJECT => {
            haxe_reflect_field(d.value_ptr, field)
        }
        None if is_class_type(d.type_id.0) && !d.value_ptr.is_null() => unsafe {
            class_field_of(d.type_id.0, d.value_ptr, name)
        },
        None => std::ptr::null_mut(),
    }
}

/// Reflect.setField(obj, field, value) -> Void
///
/// Handles both class instances and anonymous objects (see
/// `haxe_reflect_field` for the dispatch rationale).
///
/// For class instances the value is extracted from the supplied
/// `DynamicValue` according to the field's declared `ParamType`,
/// then written into the 8-byte slot. Mismatched value types are
/// best-effort coerced (e.g. an `Int` value into a `Float` slot
/// stores the int bits — same behaviour as the corresponding
/// `box_class_field_as_dynamic` direction).
#[unsafe(no_mangle)]
pub extern "C" fn haxe_reflect_set_field(obj: *mut u8, field: *mut u8, value: *mut u8) {
    if obj.is_null() {
        return;
    }
    // A class used as a value: a write of its statics.
    if let Some(class) = class_token_of(obj) {
        static_field_set(class, field, value);
        return;
    }
    unsafe {
        let actual = unwrap_anon_dynamic(obj);
        let (name_ptr, name_len) = match extract_field_name(field) {
            Some(p) => p,
            None => return,
        };
        let type_id_lo = read_class_type_id(actual);
        if is_class_type(type_id_lo) {
            let name = std::str::from_utf8_unchecked(std::slice::from_raw_parts(
                name_ptr,
                name_len as usize,
            ));
            if let Some((offset, ty)) = lookup_class_field(type_id_lo, name) {
                let raw = match crate::type_system::lookup_class_field_enum(type_id_lo, name) {
                    Some(enum_id) => crate::type_system::enum_slot_value(value, enum_id),
                    None => raw_value_to_slot(value, ty),
                };
                let slot_ptr = actual.add(offset) as *mut u64;
                std::ptr::write_unaligned(slot_ptr, raw);
            }
            return;
        }
        anon_object::rayzor_anon_set_field(actual, name_ptr, name_len, value);
    }
}

/// Convert the raw `value: *mut u8` argument received by
/// `haxe_reflect_set_field` into the 8-byte slot representation for
/// a class field of `ParamType` `ty`.
///
/// Rayzor's MIR passes `Dynamic`-typed function arguments raw
/// rather than wrapping them in a `DynamicValue` (verified by
/// inspecting the MIR of `Reflect.setField(obj, name, "literal")`
/// — the literal is passed directly as `*mut u8`). For String and
/// object fields the value pointer is the slot bytes; for primitive
/// fields we re-interpret the pointer bits as the value.
///
/// # Safety
/// `value` must match the layout implied by `ty`: a HaxeString
/// pointer for `String`, a class-instance / array / anon-handle
/// pointer for `Object`, or the bitcast of the primitive value into
/// `*mut u8` for `Int`/`Float`/`Bool`.
unsafe fn raw_value_to_slot(value: *mut u8, ty: ParamType) -> u64 {
    if ty == ParamType::NullInt {
        return crate::type_system::haxe_null_int_from_dynamic(value) as u64;
    }
    // A class instance that arrives boxed stores the instance.
    if matches!(ty, ParamType::Object)
        && let Some(instance) = crate::type_system::class_box_instance(value)
    {
        return instance as u64;
    }
    if matches!(ty, ParamType::String)
        && let Some(d) = dynamic_box_at(value)
        && d.type_id == TYPE_STRING
    {
        return d.value_ptr as u64;
    }
    // A scalar that arrives boxed stores its payload, not the box.
    if matches!(ty, ParamType::Int | ParamType::Bool | ParamType::Float)
        && let Some(d) = dynamic_box_at(value)
        && !d.value_ptr.is_null()
    {
        let payload = unsafe {
            match (d.type_id, ty) {
                (TYPE_INT, ParamType::Float) => {
                    Some((*(d.value_ptr as *const i64) as f64).to_bits())
                }
                (TYPE_INT, _) => Some(*(d.value_ptr as *const i64) as u64),
                (TYPE_FLOAT, ParamType::Float) => Some((*(d.value_ptr as *const f64)).to_bits()),
                (TYPE_FLOAT, _) => Some(*(d.value_ptr as *const f64) as i64 as u64),
                (TYPE_BOOL, _) => Some(*(d.value_ptr as *const bool) as u64),
                _ => None,
            }
        };
        if let Some(payload) = payload {
            return payload;
        }
    }
    // Under the unboxed-Dynamic switch a scalar arrives as its word.
    if crate::erased_word::unboxed_dynamic_scalars()
        && matches!(ty, ParamType::Int | ParamType::Bool | ParamType::Float)
        && let Some(word) = crate::erased_word::scalar_word(value)
    {
        return match (word, ty) {
            (crate::erased_word::Scalar::Int(i), ParamType::Float) => (i as f64).to_bits(),
            (crate::erased_word::Scalar::Int(i), _) => i as i64 as u64,
            (crate::erased_word::Scalar::Float(f), ParamType::Float) => f.to_bits(),
            (crate::erased_word::Scalar::Float(f), _) => f as i64 as u64,
        };
    }
    match ty {
        // Primitive payloads are bitcast into the `*mut u8` slot by
        // the caller (rayzor's Dynamic-arg ABI). Read the bits back
        // out as the primitive's representation.
        ParamType::Int | ParamType::Bool => value as i64 as u64,
        ParamType::Float => {
            // The float's bits live in the pointer slot. On 64-bit
            // platforms this fits exactly; on 32-bit we'd need a
            // different ABI but rayzor is 64-bit-only today.
            value as u64
        }
        ParamType::String
        | ParamType::Object
        | ParamType::Dynamic
        | ParamType::Array
        | ParamType::Anon
        | ParamType::Boxed
        | ParamType::NullInt => value as u64,
        // A Dynamic written into a word slot opens into the word.
        ParamType::Word => crate::erased_word::haxe_word_from_dynamic(value),
    }
}

/// Reflect.deleteField(obj, field) -> Bool
///
/// obj: anonymous object handle or DynamicValue wrapping one
/// field: HaxeString pointer
/// Returns: true if field existed and was deleted
#[unsafe(no_mangle)]
pub extern "C" fn haxe_reflect_delete_field(obj: *mut u8, field: *mut u8) -> bool {
    if obj.is_null() || (obj as usize) >> 32 == 0 || builtin_box(obj).is_some() {
        return false;
    }
    unsafe {
        let actual = unwrap_anon_dynamic(obj);
        if is_class_type(read_class_type_id(actual)) {
            return false;
        }
        if let Some((name_ptr, name_len)) = extract_field_name(field) {
            anon_object::rayzor_anon_delete_field(actual, name_ptr, name_len)
        } else {
            false
        }
    }
}

/// Reflect.fields(obj) -> Array<String>
///
/// Returns stored instance fields, including inherited fields, or anon fields.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_reflect_fields(obj: *mut u8) -> *mut u8 {
    if obj.is_null() {
        return std::ptr::null_mut();
    }
    // A class used as a value is its 32-bit type id: its fields are the statics.
    if (obj as usize) >> 32 == 0 {
        return crate::type_system::haxe_type_get_class_fields(obj as i64);
    }
    unsafe {
        if builtin_box(obj).is_some() {
            // Not an object: no fields, as Haxe's other targets answer.
            let arr = std::alloc::alloc(std::alloc::Layout::new::<crate::haxe_array::HaxeArray>())
                as *mut crate::haxe_array::HaxeArray;
            if arr.is_null() {
                return std::ptr::null_mut();
            }
            crate::haxe_array::haxe_array_new(arr, std::mem::size_of::<*mut HaxeString>());
            return arr as *mut u8;
        }
        let actual = unwrap_anon_dynamic(obj);
        let type_id_lo = read_class_type_id(actual);
        if is_class_type(type_id_lo) {
            return crate::type_system::reflect_instance_fields(type_id_lo);
        }
        anon_object::rayzor_anon_fields(actual)
    }
}

/// Reflect.isObject(v) -> Bool
///
/// Returns true if v is an anonymous object or class instance
/// v: DynamicValue pointer
#[unsafe(no_mangle)]
pub extern "C" fn haxe_reflect_is_object(v: *mut u8) -> bool {
    // A raw scalar in a Dynamic slot (an array element, an iterator yield)
    // is not a box and not an object; reading it as a box faulted on it.
    let Some(dv) = dynamic_box_at(v) else {
        return false;
    };
    if dv.type_id == TYPE_FUNCTION {
        return false;
    }
    // Anon objects, registered class instances, or other
    // user-defined heap types all qualify. The `>= 1000`
    // fallback covers extern abstract / interface types that
    // aren't always in the runtime class registry but still
    // have non-primitive type ids.
    dv.type_id == anon_object::TYPE_ANON_OBJECT
        || is_class_type(dv.type_id.0)
        || dv.type_id.0 >= 1000
}

/// Reflect.isFunction(v) -> Bool
///
/// Returns true if v is a function/closure
/// v: DynamicValue pointer
#[unsafe(no_mangle)]
pub extern "C" fn haxe_reflect_is_function(v: *mut u8) -> bool {
    // A scalar word is no function.
    if v.is_null() || crate::erased_word::scalar_word(v as *const u8).is_some() {
        return false;
    }
    unsafe {
        let dv = *(v as *const DynamicValue);
        dv.type_id == TYPE_FUNCTION
    }
}

/// Reflect.compareMethods(f1, f2) -> Bool
///
/// Returns true if f1 and f2 are the same function or method closure.
/// Closures compare by `haxe_closure_equals`.
/// f1, f2: DynamicValue pointers (boxed functions) or raw closure/function pointers
#[unsafe(no_mangle)]
pub extern "C" fn haxe_reflect_compare_methods(f1: *mut u8, f2: *mut u8) -> bool {
    if f1.is_null() && f2.is_null() {
        return true;
    }
    if f1.is_null() || f2.is_null() {
        return false;
    }

    // Fast path: identical pointers
    if f1 == f2 {
        return true;
    }

    // Try to unwrap DynamicValue boxes to get the raw closure pointer.
    // Only dereference if the pointer is properly aligned for DynamicValue.
    let unwrap = |ptr: *mut u8| -> *mut u8 {
        if !(ptr as usize).is_multiple_of(std::mem::align_of::<DynamicValue>()) {
            return ptr;
        }
        unsafe {
            let dv = std::ptr::read(ptr as *const DynamicValue);
            if dv.type_id == TYPE_FUNCTION && !dv.value_ptr.is_null() {
                dv.value_ptr
            } else {
                ptr
            }
        }
    };

    let p1 = crate::closure_entries::closure_identity(unwrap(f1));
    let p2 = crate::closure_entries::closure_identity(unwrap(f2));

    // Same closure pointer after unwrapping
    if p1 == p2 {
        return true;
    }

    // Compare closure records {code, env}, as `==` on two functions does.
    // Only if both pointers are 8-byte aligned (valid closure structs)
    if !p1.is_null()
        && !p2.is_null()
        && (p1 as usize).is_multiple_of(8)
        && (p2 as usize).is_multiple_of(8)
    {
        if let Some(equal) = strings::compare_methods(p1, p2) {
            return equal;
        }
        return crate::closure_entries::haxe_closure_equals(p1, p2);
    }

    false
}

/// Reflect.copy(obj) -> Dynamic
///
/// Deep copies an anonymous object
/// obj: anonymous object handle pointer
/// Returns: new anonymous object handle pointer
#[unsafe(no_mangle)]
pub extern "C" fn haxe_reflect_copy(obj: *mut u8) -> *mut u8 {
    if obj.is_null() {
        return std::ptr::null_mut();
    }
    anon_object::rayzor_anon_copy(obj)
}

// ============================================================================
// Reflect.compare + Reflect.isEnumValue
// ============================================================================

/// Reflect.compare(a, b) -> Int
///
/// Compares two Dynamic values. Returns negative if a < b, 0 if equal, positive if a > b.
/// Both arguments are DynamicValue pointers (boxed values).
#[unsafe(no_mangle)]
pub extern "C" fn haxe_reflect_compare(a: *mut u8, b: *mut u8) -> i64 {
    // A scalar word reads as a box on this stack frame.
    if let Some(mut word) = crate::erased_word::WordBox::of(a as *const u8) {
        return haxe_reflect_compare(word.ptr(), b);
    }
    if let Some(mut word) = crate::erased_word::WordBox::of(b as *const u8) {
        return haxe_reflect_compare(a, word.ptr());
    }
    if a.is_null() && b.is_null() {
        return 0;
    }
    if a.is_null() {
        return -1;
    }
    if b.is_null() {
        return 1;
    }
    if let (Some(a), Some(b)) = (class_token_of(a), class_token_of(b)) {
        return a.cmp(&b) as i64;
    }
    unsafe {
        let dv_a = *(a as *const DynamicValue);
        let dv_b = *(b as *const DynamicValue);

        // Int × Int, either side possibly an Int64
        if let (Some(va), Some(vb)) = (
            crate::type_system::boxed_integer_value(dv_a),
            crate::type_system::boxed_integer_value(dv_b),
        ) {
            return va.cmp(&vb) as i64;
        }

        // Float × Float
        if dv_a.type_id == TYPE_FLOAT && dv_b.type_id == TYPE_FLOAT {
            let va = *(dv_a.value_ptr as *const f64);
            let vb = *(dv_b.value_ptr as *const f64);
            return if va < vb {
                -1
            } else if va > vb {
                1
            } else {
                0
            };
        }

        // Int × Float or Float × Int
        if (dv_a.type_id == TYPE_INT && dv_b.type_id == TYPE_FLOAT)
            || (dv_a.type_id == TYPE_FLOAT && dv_b.type_id == TYPE_INT)
        {
            let fa = if dv_a.type_id == TYPE_FLOAT {
                *(dv_a.value_ptr as *const f64)
            } else {
                *(dv_a.value_ptr as *const i64) as f64
            };
            let fb = if dv_b.type_id == TYPE_FLOAT {
                *(dv_b.value_ptr as *const f64)
            } else {
                *(dv_b.value_ptr as *const i64) as f64
            };
            return if fa < fb {
                -1
            } else if fa > fb {
                1
            } else {
                0
            };
        }

        // String × String
        if dv_a.type_id == TYPE_STRING && dv_b.type_id == TYPE_STRING {
            let sa = &*(dv_a.value_ptr as *const crate::haxe_string::HaxeString);
            let sb = &*(dv_b.value_ptr as *const crate::haxe_string::HaxeString);
            let bytes_a = if sa.len == 0 {
                &[]
            } else {
                std::slice::from_raw_parts(sa.ptr, sa.len)
            };
            let bytes_b = if sb.len == 0 {
                &[]
            } else {
                std::slice::from_raw_parts(sb.ptr, sb.len)
            };
            return match bytes_a.cmp(bytes_b) {
                std::cmp::Ordering::Less => -1,
                std::cmp::Ordering::Equal => 0,
                std::cmp::Ordering::Greater => 1,
            };
        }

        // Bool × Bool
        if dv_a.type_id == TYPE_BOOL && dv_b.type_id == TYPE_BOOL {
            let va = *(dv_a.value_ptr as *const bool) as i64;
            let vb = *(dv_b.value_ptr as *const bool) as i64;
            return va - vb;
        }

        // Two references of one kind are equal only when they are the same
        // object, else ordered by address.
        if dv_a.type_id == dv_b.type_id
            && !matches!(
                dv_a.type_id,
                TYPE_INT | TYPE_FLOAT | TYPE_BOOL | TYPE_STRING
            )
        {
            return (dv_a.value_ptr as usize).cmp(&(dv_b.value_ptr as usize)) as i64;
        }

        // Mismatched or unhandled types
        0
    }
}

/// Reflect.compare typed variant — compares raw type-erased i64 values.
///
/// Unlike haxe_reflect_compare (which expects DynamicValue* pointers), this function
/// accepts raw i64 values and interprets them based on a type_tag parameter.
/// This is used for generic code where values are type-erased to i64 and boxing
/// would require knowing the concrete type at compile time.
///
/// type_tag values: 1=Int, 2=Bool, 4=Float, 5=String, 6=Reference/Dynamic,
/// 9=Function
#[unsafe(no_mangle)]
pub extern "C" fn haxe_reflect_compare_typed(a: i64, b: i64, type_tag: i32) -> i64 {
    // A null word equals only null and sorts first; a raw-hint slot holds
    // its value's bits.
    if crate::erased_word::is_word_tag(type_tag)
        && !crate::erased_word::is_raw_hint(type_tag)
        && (a == 0) != (b == 0)
    {
        return if a == 0 { -1 } else { 1 };
    }
    let (b, b_tag) = crate::erased_word::native_value(b, type_tag);
    let (a, type_tag) = crate::erased_word::native_value(a, type_tag);
    // Two words of different numeric kinds compare as numbers.
    let float = crate::type_system::ValueTag::Float as i32;
    let int = crate::type_system::ValueTag::Int as i32;
    if type_tag != b_tag && [type_tag, b_tag].iter().all(|t| *t == int || *t == float) {
        let number = |v: i64, t: i32| {
            if t == int {
                v as i32 as f64
            } else {
                f64::from_bits(v as u64)
            }
        };
        return number(a, type_tag)
            .partial_cmp(&number(b, b_tag))
            .map_or(1, |o| o as i64);
    }
    match type_tag {
        1 | 3 => {
            // Int comparison (type_tag 1=TYPE_INT, 3=legacy)
            // Class values are represented by integer type IDs, while a
            // Dynamic array stores the same class value in a box.
            if ((a >= 0 && a <= u32::MAX as i64 && b > u32::MAX as i64)
                || (b >= 0 && b <= u32::MAX as i64 && a > u32::MAX as i64))
                && let (Some(a_id), Some(b_id)) = (type_token_id(a), type_token_id(b))
            {
                return (a_id as i64 - b_id as i64).signum();
            }
            a.cmp(&b) as i64
        }
        2 => {
            // Bool comparison
            let ba = (a != 0) as i64;
            let bb = (b != 0) as i64;
            ba - bb
        }
        4 => {
            // Float comparison — i64 bits reinterpreted as f64
            let fa = f64::from_bits(a as u64);
            let fb = f64::from_bits(b as u64);
            if fa < fb {
                -1
            } else if fa > fb {
                1
            } else {
                0
            }
        }
        5 => {
            // Erased generic slots can carry a raw string or a box of its pointer.
            let a = crate::type_system::haxe_unbox_erased_return(a as *mut u8);
            let b = crate::type_system::haxe_unbox_erased_return(b as *mut u8);
            if a == 0 && b == 0 {
                return 0;
            }
            if a == 0 {
                return -1;
            }
            if b == 0 {
                return 1;
            }
            unsafe {
                let sa = &*(a as *const crate::haxe_string::HaxeString);
                let sb = &*(b as *const crate::haxe_string::HaxeString);
                let bytes_a = if sa.len == 0 {
                    &[]
                } else {
                    std::slice::from_raw_parts(sa.ptr, sa.len)
                };
                let bytes_b = if sb.len == 0 {
                    &[]
                } else {
                    std::slice::from_raw_parts(sb.ptr, sb.len)
                };
                match bytes_a.cmp(bytes_b) {
                    std::cmp::Ordering::Less => -1,
                    std::cmp::Ordering::Equal => 0,
                    std::cmp::Ordering::Greater => 1,
                }
            }
        }
        // Reference or Dynamic. The compiler emits this tag for every operand
        // that lowers to a pointer, and cannot tell a boxed DynamicValue from a
        // class instance -- both are Ptr in MIR.
        6 | 12 => compare_reference_slot(a, b),
        8 => {
            let a = crate::type_system::haxe_iface_identity(a as *mut u8) as i64;
            let b = crate::type_system::haxe_iface_identity(b as *mut u8) as i64;
            compare_reference_slot(a, b)
        }
        // Each evaluation of a function value allocates a fresh record.
        9 if crate::closure_entries::haxe_closure_equals(a as *mut u8, b as *mut u8) => 0,
        // Unboxed `Null<Int>`: null equals only null and sorts first.
        10 => {
            let null = crate::type_system::NULL_INT;
            match (a == null, b == null) {
                (true, true) => 0,
                (true, false) => -1,
                (false, true) => 1,
                (false, false) => (i64::from(a as i32) - i64::from(b as i32)).signum(),
            }
        }
        _ => {
            // A generic slot can hold the same array as a raw pointer or a box.
            if same_array_reference(a, b) {
                0
            } else {
                (a - b).signum()
            }
        }
    }
}

fn same_array_reference(a: i64, b: i64) -> bool {
    crate::type_system::boxed_array_points_to(a as usize, b as usize)
        || crate::type_system::boxed_array_points_to(b as usize, a as usize)
}

/// Recover a reflective type ID from either its scalar or boxed representation.
pub(crate) fn type_token_id(value: i64) -> Option<u32> {
    if value >= 0 && value <= u32::MAX as i64 {
        return Some(value as u32);
    }
    // A token carried as an Int word, as an Int box carries one.
    if let Some(crate::erased_word::Scalar::Int(id)) =
        crate::erased_word::scalar_word(value as *const u8)
    {
        return u32::try_from(id).ok();
    }
    let boxed = crate::type_system::dynamic_value_if_boxed(value as *mut u8)?;
    if boxed.type_id == TYPE_INT && !boxed.value_ptr.is_null() {
        let raw_id = unsafe { *(boxed.value_ptr as *const i64) };
        return u32::try_from(raw_id).ok();
    }
    let payload = boxed.value_ptr as usize;
    if payload > u32::MAX as usize {
        return None;
    }
    let id = payload as u32;
    if id <= 100 {
        return None;
    }
    if boxed.type_id.0 == id {
        return Some(id);
    }
    let registry = crate::type_system::TYPE_REGISTRY.read().unwrap();
    registry
        .as_ref()?
        .get(&TypeId(id))
        .filter(|info| info.class_info.is_some() || info.enum_info.is_some())
        .map(|_| id)
}

/// Check a value against a class or enum token held in a Dynamic slot.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_std_is_dynamic_type(value: *mut u8, expected_token: i64) -> bool {
    // A scalar word reads as a box on this stack frame.
    if let Some(mut word) = crate::erased_word::WordBox::of(value as *const u8) {
        return haxe_std_is_dynamic_type(word.ptr(), expected_token);
    }
    let Some(expected_id) = type_token_id(expected_token) else {
        return false;
    };
    let expected_name = get_type_info(TypeId(expected_id)).map(|info| info.name);
    if expected_id == crate::type_system::TYPE_DYNAMIC_TOKEN.0 || expected_name == Some("Dynamic") {
        return !value.is_null();
    }
    if expected_id == 0 {
        return false;
    }
    let wants_class =
        expected_id == crate::type_system::TYPE_CLASS_TOKEN.0 || expected_name == Some("Class");
    let wants_enum =
        expected_id == crate::type_system::TYPE_ENUM_TOKEN.0 || expected_name == Some("Enum");
    if wants_class || wants_enum {
        let Some(actual_id) = type_token_id(value as i64) else {
            return false;
        };
        let Some(info) = get_type_info(TypeId(actual_id)) else {
            return false;
        };
        return if wants_class {
            info.class_info.is_some()
        } else {
            info.enum_info.is_some()
        };
    }
    if let Some(actual_id) = type_token_id(value as i64)
        && let Some(info) = get_type_info(TypeId(actual_id))
        && (info.class_info.is_some() || info.enum_info.is_some())
    {
        return false;
    }
    let expected_id = match expected_name {
        Some("Bool") => TYPE_BOOL.0,
        Some("Int") => TYPE_INT.0,
        Some("Float") => TYPE_FLOAT.0,
        Some("String") => TYPE_STRING.0,
        Some("Array") => TYPE_ARRAY.0,
        _ => expected_id,
    };
    crate::type_system::haxe_std_is(value, expected_id as i64)
}

/// Order two pointer-shaped slots of unknown provenance.
///
/// Subtracting the two addresses is the right answer for objects, which Haxe
/// compares by reference, and the wrong one for boxes: two separate boxes hold
/// the same value and would report unequal.
///
/// The two cases are not distinguishable from the tag, so the box reading has
/// to earn its keep. A class or enum instance can easily start with a small
/// integer field, which alone reads as a plausible box header -- an enum whose
/// constructor index is 1 would be mistaken for a boxed null and every such
/// value would compare EQUAL to every other. So only a header naming one of
/// the four scalar payload types, and pointing at a payload that is itself a
/// plausible address, is read as a box. Everything else keeps the reference
/// identity it had before.
fn compare_reference_slot(a: i64, b: i64) -> i64 {
    if a == b {
        return 0;
    }
    if same_array_reference(a, b) {
        return 0;
    }
    if a == 0 {
        return -1;
    }
    if b == 0 {
        return 1;
    }
    // Two boxes of one enum value.
    let enum_box = |v: i64| {
        crate::type_system::dynamic_value_if_boxed(v as *mut u8)
            .and_then(|d| crate::type_system::enum_box_slot(&d).map(|slot| (d.type_id, slot)))
    };
    if let (Some(x), Some(y)) = (enum_box(a), enum_box(b))
        && x == y
    {
        return 0;
    }
    // Boxes of class instances order by the instance, so two boxes of one
    // object are equal and the order does not depend on which box is held.
    let object_box = |v: i64| {
        crate::type_system::dynamic_value_if_boxed(v as *mut u8)
            .filter(|d| crate::type_system::is_class_type(d.type_id.0) && !d.value_ptr.is_null())
            .map(|d| d.value_ptr as i64)
    };
    if let (Some(x), Some(y)) = (object_box(a), object_box(b)) {
        return (x - y).signum();
    }
    let a_token = type_token_id(a);
    let b_token = type_token_id(b);
    if let (Some(a_id), Some(b_id)) = (a_token, b_token) {
        return (a_id as i64 - b_id as i64).signum();
    }
    let function_box = |v: i64| {
        crate::type_system::dynamic_value_if_boxed(v as *mut u8)
            .filter(|d| d.type_id == TYPE_FUNCTION)
            .map(|d| d.value_ptr)
    };
    if let (Some(fa), Some(fb)) = (function_box(a), function_box(b))
        && crate::closure_entries::haxe_closure_equals(fa, fb)
    {
        return 0;
    }
    let scalar_box = |v: i64| -> Option<DynamicValue> {
        if v >= 0 && v <= u32::MAX as i64 {
            return None;
        }
        let d = crate::type_system::dynamic_value_if_boxed(v as *mut u8)?;
        let scalar = d.type_id == TYPE_BOOL
            || d.type_id == TYPE_INT
            || d.type_id == TYPE_FLOAT
            || d.type_id == TYPE_STRING;
        let payload = d.value_ptr as usize;
        if scalar && payload >= 0x1000 && (payload & 7) == 0 {
            Some(d)
        } else {
            None
        }
    };
    if let (Some(da), Some(db)) = (scalar_box(a), scalar_box(b)) {
        // Delegate only the pairs haxe_reflect_compare actually decides. It
        // answers 0 for everything else, and calling two distinct values
        // equal is the wrong answer this function exists to avoid.
        let numeric = |t: TypeId| t == TYPE_INT || t == TYPE_FLOAT;
        let decided = (numeric(da.type_id) && numeric(db.type_id))
            || (da.type_id == db.type_id && (da.type_id == TYPE_STRING || da.type_id == TYPE_BOOL));
        if decided {
            return haxe_reflect_compare(a as *mut u8, b as *mut u8);
        }
    }
    if a < b { -1 } else { 1 }
}

/// Reflect.isEnumValue(v) -> Bool
///
/// Returns true if v is an enum value (has enum_info in the type registry).
/// v: DynamicValue pointer
#[unsafe(no_mangle)]
pub extern "C" fn haxe_reflect_is_enum_value(v: *mut u8) -> bool {
    if v.is_null() || class_token_of(v).is_some() {
        return false;
    }
    unsafe {
        let dv = *(v as *const DynamicValue);
        let registry = crate::type_system::TYPE_REGISTRY.read().unwrap();
        if let Some(ref map) = *registry
            && let Some(info) = map.get(&dv.type_id)
        {
            return info.enum_info.is_some();
        }
        false
    }
}

// ============================================================================
// Type API
// ============================================================================

/// Allocate a boxed enum payload with one i64 constructor parameter.
/// Layout: [tag:i32][pad:i32][field0:i64] => returned as i64 pointer.
unsafe fn alloc_boxed_enum_with_i64(tag: i32, field0: i64) -> i64 {
    unsafe {
        let ptr = libc::malloc(16) as *mut u8;
        if ptr.is_null() {
            return 0;
        }
        std::ptr::write_bytes(ptr, 0, 16);
        *(ptr as *mut i32) = tag;
        *(ptr.add(4) as *mut u32) = crate::type_system::stable_class_type_id("enum:ValueType");
        *(ptr.add(8) as *mut i64) = field0;
        ptr as i64
    }
}

fn valuetype_tag_only(tag: i32) -> i64 {
    crate::type_system::haxe_enum_nullary_cell(
        crate::type_system::stable_class_type_id("enum:ValueType"),
        tag,
    ) as i64
}

fn valuetype_tclass(type_id: i64) -> i64 {
    unsafe { alloc_boxed_enum_with_i64(TVALUETYPE_TCLASS, type_id) }
}

fn valuetype_tenum(type_id: i64) -> i64 {
    unsafe { alloc_boxed_enum_with_i64(TVALUETYPE_TENUM, type_id) }
}

/// Type.typeof(v) -> ValueType
///
/// Returns the ValueType ordinal for a value.
/// v: DynamicValue pointer
/// Returns: i32 ordinal (TNull=0, TInt=1, TFloat=2, TBool=3, TObject=4,
///          TFunction=5, TClass=6, TEnum=7, TUnknown=8)
#[unsafe(no_mangle)]
pub extern "C" fn haxe_type_typeof(v: *mut u8) -> i32 {
    // A scalar word reads as a box on this stack frame.
    if let Some(mut word) = crate::erased_word::WordBox::of(v as *const u8) {
        return haxe_type_typeof(word.ptr());
    }
    if v.is_null() {
        return TVALUETYPE_TNULL;
    }
    if anon_object::is_anon_handle(v) {
        return TVALUETYPE_TOBJECT;
    }
    // Class and enum values are type tokens rather than heap pointers.
    if (v as usize) >> 32 == 0 {
        return TVALUETYPE_TOBJECT;
    }
    unsafe {
        let dv = *(v as *const DynamicValue);
        if dv.type_id == TYPE_NULL {
            return TVALUETYPE_TNULL;
        }
        if matches!(
            dv.type_id,
            TYPE_CLASS_TOKEN | TYPE_ENUM_TOKEN | TYPE_DYNAMIC_TOKEN
        ) {
            return TVALUETYPE_TOBJECT;
        }
        if dv.type_id == TYPE_INT {
            return TVALUETYPE_TINT;
        }
        if dv.type_id == TYPE_FLOAT {
            return TVALUETYPE_TFLOAT;
        }
        if dv.type_id == TYPE_BOOL {
            return TVALUETYPE_TBOOL;
        }
        if dv.type_id == TYPE_FUNCTION {
            return TVALUETYPE_TFUNCTION;
        }
        if dv.type_id == anon_object::TYPE_ANON_OBJECT {
            return TVALUETYPE_TOBJECT;
        }
        if dv.type_id == TYPE_STRING || dv.type_id == TYPE_ARRAY {
            // Haxe treats String and Array as classes
            return TVALUETYPE_TCLASS;
        }

        if let Some(type_info) = get_type_info(dv.type_id) {
            if dv.value_ptr as usize == dv.type_id.0 as usize {
                return TVALUETYPE_TOBJECT;
            }
            if type_info.enum_info.is_some() {
                return TVALUETYPE_TENUM;
            }
            if type_info.class_info.is_some() {
                return TVALUETYPE_TCLASS;
            }
        }

        if dv.type_id.0 >= 1000 {
            // Unregistered user-defined runtime type: treat as class by convention.
            return TVALUETYPE_TCLASS;
        }

        TVALUETYPE_TUNKNOWN
    }
}

/// `TInt64`, for a value the compiler knows is an Int64: there is no Int64
/// box tag for `haxe_type_typeof` to find.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_type_typeof_int64() -> i64 {
    valuetype_tag_only(TVALUETYPE_TINT64)
}

/// Build a boxed `ValueType` runtime enum value from the ordinal returned by
/// `haxe_type_typeof`.
///
/// This keeps the low-level typeof contract simple (`i32`) while allowing
/// compiler lowering to request a real enum value when needed.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_type_typeof_value(v: *mut u8) -> i64 {
    // A scalar word reads as a box on this stack frame.
    if let Some(mut word) = crate::erased_word::WordBox::of(v as *const u8) {
        return haxe_type_typeof_value(word.ptr());
    }
    let tag = haxe_type_typeof(v);
    match tag {
        TVALUETYPE_TCLASS => {
            let type_id = unsafe {
                if v.is_null() {
                    -1
                } else {
                    let dv = *(v as *const DynamicValue);
                    reflected_class_token(dv.type_id.0) as i64
                }
            };
            valuetype_tclass(type_id)
        }
        TVALUETYPE_TENUM => {
            let type_id = unsafe {
                if v.is_null() {
                    -1
                } else {
                    let dv = *(v as *const DynamicValue);
                    dv.type_id.0 as i64
                }
            };
            valuetype_tenum(type_id)
        }
        _ => valuetype_tag_only(tag),
    }
}

fn format_value_type(value: i64) -> String {
    if value == 0 {
        return "TNull".to_string();
    }

    let is_ptr_like = value > 0x1000;
    let tag = if is_ptr_like {
        unsafe { *(value as *const i32) }
    } else {
        value as i32
    };

    let payload = if is_ptr_like {
        unsafe { *((value as *const u8).add(8) as *const i64) }
    } else {
        -1
    };

    match tag {
        TVALUETYPE_TNULL => "TNull".to_string(),
        TVALUETYPE_TINT => "TInt".to_string(),
        TVALUETYPE_TINT64 => "TInt64".to_string(),
        TVALUETYPE_TFLOAT => "TFloat".to_string(),
        TVALUETYPE_TBOOL => "TBool".to_string(),
        TVALUETYPE_TOBJECT => "TObject".to_string(),
        TVALUETYPE_TFUNCTION => "TFunction".to_string(),
        TVALUETYPE_TCLASS => {
            if payload >= 0 {
                if let Some(type_info) = get_type_info(crate::type_system::TypeId(payload as u32)) {
                    format!("TClass({})", type_info.name)
                } else {
                    format!("TClass({})", payload)
                }
            } else {
                "TClass".to_string()
            }
        }
        TVALUETYPE_TENUM => {
            if payload >= 0 {
                if let Some(type_info) = get_type_info(crate::type_system::TypeId(payload as u32)) {
                    format!("TEnum({})", type_info.name)
                } else {
                    format!("TEnum({})", payload)
                }
            } else {
                "TEnum".to_string()
            }
        }
        TVALUETYPE_TUNKNOWN => "TUnknown".to_string(),
        _ => format!("<ValueType:{}>", tag),
    }
}

/// Trace a boxed ValueType enum returned by `haxe_type_typeof_value`.
///
/// This avoids relying on enum RTTI registration for `ValueType` and provides
/// stable output for `trace(Type.typeof(x))`.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_trace_value_type(value: i64) {
    let text = format_value_type(value);
    crate::haxe_sys::haxe_trace_string(text.as_ptr(), text.len());
}

/// Convert a boxed ValueType payload to a HaxeString.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_string_from_value_type(value: i64) -> *mut crate::haxe_string::HaxeString {
    let text = format_value_type(value);
    crate::haxe_sys::haxe_string_from_string(text.as_ptr(), text.len())
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::type_system::{haxe_box_float_ptr, haxe_box_function_ptr, haxe_box_int_ptr};

    #[test]
    fn typed_string_comparison_accepts_erased_boxes() {
        let raw = crate::haxe_sys::haxe_string_literal(b"held".as_ptr(), 4).cast::<u8>();
        let later = crate::haxe_sys::haxe_string_literal(b"later".as_ptr(), 5).cast::<u8>();
        for value in [
            raw,
            crate::type_system::haxe_box_haxestring_ptr(raw),
            crate::type_system::haxe_box_reference_ptr(raw, 0),
            haxe_box_int_ptr(raw as i64),
        ] {
            assert_eq!(haxe_reflect_compare_typed(raw as i64, value as i64, 5), 0);
            assert_eq!(
                haxe_reflect_compare_typed(value as i64, later as i64, 5),
                -1
            );
            assert_eq!(haxe_reflect_compare_typed(later as i64, value as i64, 5), 1);
            assert_eq!(haxe_reflect_compare_typed(0, value as i64, 5), -1);
        }
    }

    #[test]
    fn dynamic_field_accepts_raw_and_boxed_class_instances() {
        let type_id = 0x7331_0503;
        crate::type_system::register_class_from_mir(
            type_id,
            "DynamicFieldClass",
            None,
            &["value".to_owned()],
            &[ParamType::Int],
            &[],
        );
        let mut object = [i64::from(type_id), 42];
        let raw = object.as_mut_ptr().cast::<u8>();
        let name = crate::haxe_sys::haxe_string_literal(b"value".as_ptr(), 5).cast();
        for object in [
            raw,
            crate::type_system::haxe_box_reference_ptr(raw, type_id),
        ] {
            assert_eq!(
                crate::type_system::haxe_unbox_int_ptr(haxe_dynamic_field(object, name)),
                42
            );
        }
    }

    unsafe extern "C" fn dummy_to_string(_ptr: *const u8) -> crate::type_system::StringPtr {
        crate::type_system::StringPtr {
            ptr: std::ptr::null(),
            len: 0,
        }
    }

    fn decode_valuetype_tag(v: i64) -> i32 {
        assert_ne!(v, 0, "ValueType should be boxed (non-null pointer)");
        unsafe { *(v as *const i32) }
    }

    fn decode_valuetype_payload(v: i64) -> i64 {
        assert_ne!(v, 0, "ValueType should be boxed (non-null pointer)");
        unsafe { *((v as *const u8).add(8) as *const i64) }
    }

    #[test]
    fn test_typeof_int() {
        let boxed = haxe_box_int_ptr(42);
        assert_eq!(haxe_type_typeof(boxed), TVALUETYPE_TINT);
        // Note: leaking for test simplicity
    }

    #[test]
    fn test_typeof_float() {
        let boxed = haxe_box_float_ptr(3.1);
        assert_eq!(haxe_type_typeof(boxed), TVALUETYPE_TFLOAT);
    }

    #[test]
    fn test_typeof_null() {
        assert_eq!(haxe_type_typeof(std::ptr::null_mut()), TVALUETYPE_TNULL);
    }

    #[test]
    fn test_reflect_is_function_true_for_boxed_function() {
        let closure_ptr = Box::into_raw(Box::new([0u8; 16])) as *mut u8;
        let boxed_fn = haxe_box_function_ptr(closure_ptr);
        assert!(haxe_reflect_is_function(boxed_fn));
        let vt = haxe_type_typeof_value(boxed_fn);
        assert_eq!(decode_valuetype_tag(vt), TVALUETYPE_TFUNCTION);
    }

    #[test]
    fn test_typeof_string_is_tclass_with_payload() {
        let mut hs = Box::new(crate::haxe_string::HaxeString::EMPTY);
        crate::haxe_string::haxe_string_from_bytes(hs.as_mut(), b"x".as_ptr(), 1);
        let s = Box::into_raw(hs) as *mut u8;
        let dv = Box::into_raw(Box::new(DynamicValue {
            pad: 0,
            type_id: TYPE_STRING,
            value_ptr: s,
        })) as *mut u8;
        let vt = haxe_type_typeof_value(dv);
        assert_eq!(decode_valuetype_tag(vt), TVALUETYPE_TCLASS);
        // The payload is the String class token, as `Type.getClass` reports it.
        assert_eq!(
            decode_valuetype_payload(vt),
            crate::type_system::reflected_class_token(TYPE_STRING.0) as i64
        );
    }

    #[test]
    fn test_typeof_unknown_is_tunknown() {
        let fake = Box::into_raw(Box::new(DynamicValue {
            pad: 0,
            type_id: crate::type_system::TypeId(999),
            value_ptr: std::ptr::null_mut(),
        })) as *mut u8;
        let vt = haxe_type_typeof_value(fake);
        assert_eq!(decode_valuetype_tag(vt), TVALUETYPE_TUNKNOWN);
    }

    #[test]
    fn test_typeof_registered_user_type_is_tclass() {
        crate::type_system::register_type(
            crate::type_system::TypeId(4242),
            crate::type_system::TypeInfo {
                name: "UserClass",
                size: 8,
                align: 8,
                to_string: dummy_to_string,
                enum_info: None,
                class_info: Some(Box::leak(Box::new(crate::type_system::ClassInfo {
                    instance_methods: &[],
                    name: "UserClass",
                    super_type_id: None,
                    instance_fields: Box::leak(vec!["__type_id"].into_boxed_slice()),
                    static_fields: Box::leak(Vec::<&'static str>::new().into_boxed_slice()),
                    instance_field_types: &[],
                }))),
            },
        );

        let dv = Box::into_raw(Box::new(DynamicValue {
            pad: 0,
            type_id: crate::type_system::TypeId(4242),
            value_ptr: std::ptr::null_mut(),
        })) as *mut u8;
        let vt = haxe_type_typeof_value(dv);
        assert_eq!(decode_valuetype_tag(vt), TVALUETYPE_TCLASS);
        assert_eq!(decode_valuetype_payload(vt), 4242);
    }

    #[test]
    fn test_typeof_value_primitive_int_not_tclass() {
        let boxed = haxe_box_int_ptr(7);
        let vt = haxe_type_typeof_value(boxed);
        assert_eq!(decode_valuetype_tag(vt), TVALUETYPE_TINT);
    }
}
