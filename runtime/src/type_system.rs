//! Runtime Type System for Dynamic values
//!
//! This module implements runtime type information (RTTI) for Haxe Dynamic values.
//! Each Dynamic value is represented as a tagged union: (type_id, value_ptr)
//!
//! ## Architecture
//!
//! - TypeId: Unique identifier for each type (Int, Float, Bool, String, classes, etc.)
//! - TypeInfo: Metadata for each type (size, alignment, toString, etc.)
//! - Type Registry: Global registry mapping TypeId -> TypeInfo
//!
//! ## Usage
//!
//! 1. Boxing: Convert a concrete value to Dynamic
//!    ```ignore
//!    let dynamic = box_int(42);  // Returns (TYPE_INT, ptr)
//!    ```
//!
//! 2. Unboxing: Extract concrete value from Dynamic
//!    ```ignore
//!    let value = unbox_int(dynamic);  // Returns 42
//!    ```
//!
//! 3. toString: Convert any Dynamic value to String
//!    ```ignore
//!    let s = dynamic_to_string(dynamic);  // Dispatches based on type_id
//!    ```

use log::debug;
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Once, RwLock};

/// Ensures primitive types are registered exactly once
static INIT_PRIMITIVES: Once = Once::new();

thread_local! {
    static STRINGIFYING: RefCell<HashSet<usize>> = RefCell::new(HashSet::new());
}

/// Tracks payloads on the active formatting path, allowing shared references.
pub(crate) struct StringifyGuard(usize);

impl StringifyGuard {
    pub(crate) fn enter(ptr: *const u8) -> Option<Self> {
        STRINGIFYING.with(|active| {
            let inserted = active.borrow_mut().insert(ptr as usize);
            inserted.then(|| Self(ptr as usize))
        })
    }
}

impl Drop for StringifyGuard {
    fn drop(&mut self) {
        STRINGIFYING.with(|active| active.borrow_mut().remove(&self.0));
    }
}

/// Runtime type identifier
///
/// Each type in the Haxe type system gets a unique TypeId.
/// Primitive types have fixed IDs, classes get dynamic IDs.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TypeId(pub u32);

// Fixed type IDs for primitive types
pub const TYPE_VOID: TypeId = TypeId(0);
pub const TYPE_NULL: TypeId = TypeId(1);
pub const TYPE_BOOL: TypeId = TypeId(2);
pub const TYPE_INT: TypeId = TypeId(3);
pub const TYPE_FLOAT: TypeId = TypeId(4);
pub const TYPE_STRING: TypeId = TypeId(5);
pub const TYPE_FUNCTION: TypeId = TypeId(u32::MAX - 1);
pub const TYPE_DYNAMIC_TOKEN: TypeId = TypeId(u32::MAX - 2);
pub const TYPE_CLASS_TOKEN: TypeId = TypeId(u32::MAX - 3);
pub const TYPE_ENUM_TOKEN: TypeId = TypeId(u32::MAX - 4);
/// A thrown class instance: the type id is its header's, read at the throw.
pub const TYPE_FROM_HEADER: TypeId = TypeId(u32::MAX - 5);

// Compound type IDs (6 = anon object defined in anon_object.rs, 7 = array)
pub const TYPE_ARRAY: TypeId = TypeId(7);

static ARRAY_BOXES: RwLock<Option<HashMap<usize, (usize, u64)>>> = RwLock::new(None);
static ENUM_ARRAY_TYPES: RwLock<Option<HashMap<usize, (u32, bool)>>> = RwLock::new(None);
static ENUM_VALUE_TYPES: RwLock<Option<HashMap<usize, u32>>> = RwLock::new(None);
type EnumValueParameters = HashMap<usize, Vec<Option<usize>>>;
static ENUM_VALUE_PARAMETERS: RwLock<Option<EnumValueParameters>> = RwLock::new(None);

/// An enum cell retains the concrete boxes of its immutable parameters.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_enum_register_parameter(cell: *mut u8, index: i32, value: *mut u8) {
    let Ok(index) = usize::try_from(index) else {
        return;
    };
    if cell.is_null() {
        return;
    }
    let mut parameters = ENUM_VALUE_PARAMETERS.write().unwrap();
    let values = parameters
        .get_or_insert_with(HashMap::new)
        .entry(cell as usize)
        .or_default();
    values.resize(values.len().max(index + 1), None);
    values[index] = Some(value as usize);
}

fn boxed_enum_parameter(cell: *const u8, index: usize) -> Option<*mut u8> {
    ENUM_VALUE_PARAMETERS
        .read()
        .unwrap()
        .as_ref()?
        .get(&(cell as usize))?
        .get(index)
        .copied()
        .flatten()
        .map(|value| value as *mut u8)
}

/// Record a runtime-built enum cell's enum, and stamp it into the cell's pad
/// word as compiled constructors do.
fn register_reflected_enum_value(value: i64, type_id: u32) {
    if value != 0 {
        unsafe { *(value as *mut u32).add(1) = type_id };
        ENUM_VALUE_TYPES
            .write()
            .unwrap()
            .get_or_insert_with(HashMap::new)
            .insert(value as usize, type_id);
    }
}

/// The enum of a registered enum cell. Only an address-shaped value is looked
/// up, so an ordinary Int never takes the lock.
fn registered_enum_cell_type(value: i64) -> Option<u32> {
    let addr = value as usize;
    if addr <= u32::MAX as usize || (addr & 7) != 0 || (addr >> 47) != 0 {
        return None;
    }
    ENUM_VALUE_TYPES
        .read()
        .unwrap()
        .as_ref()?
        .get(&addr)
        .copied()
}

/// The enum of a boxed enum cell, read from the type id in its pad word. The
/// tag must be a variant of that enum, so a pointer to anything else is not
/// taken for a cell.
pub(crate) fn stamped_enum_cell_type(value: i64) -> Option<u32> {
    let addr = value as usize;
    if addr <= u32::MAX as usize || (addr & 7) != 0 || (addr >> 47) != 0 {
        return None;
    }
    let (tag, type_id) = unsafe { (*(addr as *const i32), *(addr as *const u32).add(1)) };
    let info = get_type_info(TypeId(type_id))?.enum_info?;
    let boxed = info.variants.iter().any(|v| v.param_count > 0);
    (boxed && usize::try_from(tag).is_ok_and(|tag| tag < info.variants.len())).then_some(type_id)
}

/// An enum box's payload as the enum's I64 slot: a tag-only enum's
/// discriminant, else its cell. None for any other box.
pub(crate) fn enum_box_slot(d: &DynamicValue) -> Option<i64> {
    (d.type_id.0 > 100 && get_type_info(d.type_id).is_some_and(|ti| ti.enum_info.is_some()))
        .then_some(d.value_ptr as i64)
}

pub(crate) fn reflected_enum_array_type(
    array: *const crate::haxe_array::HaxeArray,
) -> Option<(u32, bool)> {
    ENUM_ARRAY_TYPES
        .read()
        .unwrap()
        .as_ref()
        .and_then(|arrays| arrays.get(&(array as usize)).copied())
}

pub(crate) fn forget_reflected_enum_array(array: *const crate::haxe_array::HaxeArray) {
    if let Some(arrays) = ENUM_ARRAY_TYPES.write().unwrap().as_mut() {
        arrays.remove(&(array as usize));
    }
}

pub(crate) fn boxed_array_points_to(boxed: usize, raw: usize) -> bool {
    ARRAY_BOXES
        .read()
        .unwrap()
        .as_ref()
        .and_then(|boxes| boxes.get(&boxed))
        .is_some_and(|(value, _)| *value == raw)
}

pub(crate) fn boxed_array_slot_layout(boxed: *mut u8) -> Option<u64> {
    ARRAY_BOXES
        .read()
        .unwrap()
        .as_ref()
        .and_then(|boxes| boxes.get(&(boxed as usize)).map(|(_, layout)| *layout))
}

// Starting ID for user-defined types (classes, enums, etc.)
pub const TYPE_USER_START: u32 = 1000;

/// How to read a type-erased 64-bit slot, for the two entry points that take a
/// `type_tag`: `haxe_value_to_string_by_tag` and `haxe_box_typed_ptr`.
///
/// NOT a `TypeId`, though both travel as small integers through `i32`/`i64`
/// slots. The two spaces disagree where they overlap -- `Int` is 1 here while
/// `TYPE_INT` is 3, and 6 is a reference here but an anon object there -- so a
/// value of one must never reach a reader expecting the other. A `ValueTag` is
/// emitted by the compiler from an `IrType` and never read off a heap object;
/// a `TypeId` is the reverse.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValueTag {
    /// The compiler could not resolve the type parameter. Both consumers fall
    /// back to `Int`, so an un-fixed-up tag stringifies as a number.
    Unresolved = 0,
    Int = 1,
    Bool = 2,
    Float = 4,
    String = 5,
    /// Any pointer: class instance, enum, anon object, array.
    Reference = 6,
    /// Interface wrapper or its raw class instance, compared by object identity.
    Interface = 8,
    /// Closure record `{code, env}`; other readers treat it as `Int`.
    Function = 9,
    /// Unboxed `Null<Int>`: `NULL_INT` is null, anything else an Int.
    NullInt = 10,
    /// A payload enum's cell, which names its enum in its pad word.
    Enum = 11,
    /// An already boxed Dynamic value bound to a generic parameter.
    Dynamic = 12,
    /// An array pointer with its slot layout supplied as metadata.
    Array = 13,
    /// Native Int64 bits, boxed as the Haxe two-word integer class.
    Int64 = 14,
    /// An erased-slot word (`erased_word.rs`), which describes itself.
    Word = 15,
}

impl ValueTag {
    pub fn from_i32(tag: i32) -> Option<Self> {
        match tag {
            0 => Some(ValueTag::Unresolved),
            1 => Some(ValueTag::Int),
            2 => Some(ValueTag::Bool),
            4 => Some(ValueTag::Float),
            5 => Some(ValueTag::String),
            6 => Some(ValueTag::Reference),
            8 => Some(ValueTag::Interface),
            9 => Some(ValueTag::Function),
            10 => Some(ValueTag::NullInt),
            11 => Some(ValueTag::Enum),
            12 => Some(ValueTag::Dynamic),
            13 => Some(ValueTag::Array),
            14 => Some(ValueTag::Int64),
            15 => Some(ValueTag::Word),
            _ => None,
        }
    }
}

/// Dynamic value: tagged union of (type_id, value_ptr)
///
/// This is the runtime representation of Haxe's Dynamic type.
/// The value_ptr points to heap-allocated memory containing the actual value.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DynamicValue {
    pub type_id: TypeId,
    /// Zero or one of the box marks: what tells a box from an object whose
    /// first word is a pointer with small low bits.
    pub pad: u32,
    pub value_ptr: *mut u8,
}

impl DynamicValue {
    /// Builtin tags, `TYPE_VOID..=TYPE_ARRAY`.
    pub(crate) fn tag_is_builtin(&self) -> bool {
        self.type_id.0 <= TYPE_ARRAY.0
    }

    /// A tag this runtime can name: a builtin, or a user type. The gap between
    /// is not a valid tag, so a slot carrying one is not a box.
    pub(crate) fn tag_is_known(&self) -> bool {
        self.tag_is_builtin() || self.type_id.0 > 100
    }

    /// The window the numeric coercions accept. Narrower than `tag_is_known`
    /// at both ends: it drops the compound builtins, which have no numeric
    /// value, and the reserved tags at the top of the space.
    pub(crate) fn tag_is_coercible(&self) -> bool {
        let tid = self.type_id.0;
        tid <= TYPE_STRING.0 || (tid > 100 && tid < u32::MAX - 10)
    }
}

/// Read a pointer-shaped slot as a `DynamicValue`, if its address could be one.
///
/// THE single address test separating a box from a raw value in a
/// pointer-shaped slot: a `DynamicValue` is heap-allocated and 8-aligned, an
/// erased scalar is neither. Every reader that must tell them apart comes
/// through here, so two readers of one value cannot disagree. The tag is NOT
/// checked -- callers differ on which tags they accept and each applies its own
/// `tag_is_*` predicate.
pub(crate) fn dynamic_box_at(p: *mut u8) -> Option<DynamicValue> {
    let addr = p as usize;
    // On 64-bit targets a u32 runtime type ID is a raw token, not a box.
    if usize::BITS > 32 && addr <= u32::MAX as usize {
        return None;
    }
    // Erased slots also carry raw f64 bits; a finite double's exponent sits
    // above the 47-bit user address space, so it is never a box.
    if addr < 0x1000 || (addr & 7) != 0 || (addr >> 47) != 0 {
        return None;
    }
    // An enum cell (its tag, then its enum's id) has a box's shape, and a
    // tag of 2 or 3 reads as a Bool or Int box. Only a second word other
    // than 0 or the reference mark needs the lookup.
    let second = unsafe { *(p as *const u32).add(1) };
    if second != 0 && second != REFERENCE_BOX_MARK && stamped_enum_cell_type(addr as i64).is_some()
    {
        return None;
    }
    Some(unsafe { *(p as *const DynamicValue) })
}

/// Whether `p`, readable, carries a box's second word. Every box writes it; an
/// object led by a pointer, such as a string, has the pointer's high half there.
pub(crate) fn has_box_word(p: *const u8) -> bool {
    let second = unsafe { *(p as *const u32).add(1) };
    matches!(second, 0 | REFERENCE_BOX_MARK | ERASED_BOX_MARK)
}

/// Function pointer type for toString implementations
///
/// Takes a pointer to the value and returns a String pointer (ptr + len)
pub type ToStringFn = unsafe extern "C" fn(*const u8) -> StringPtr;

/// String representation: pointer + length
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct StringPtr {
    pub ptr: *const u8,
    pub len: usize,
}

/// Parameter type tag for RTTI
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum ParamType {
    Int = 0,     // i64
    Float = 1,   // f64
    Bool = 2,    // bool
    String = 3,  // HaxeString pointer
    Object = 4,  // Generic pointer
    Dynamic = 5, // Unknown/generic type parameter — print as i64
    Array = 6,   // HaxeArray pointer
    Anon = 7,    // anonymous object handle
    Boxed = 8,   // DynamicValue pointer or null (a `Null<scalar>` slot)
    NullInt = 9, // unboxed `Null<Int>`: `NULL_INT` is null, else an Int
    Word = 10,   // erased-slot word (`erased_word.rs`), which describes itself
}

/// Enum variant metadata
#[derive(Clone)]
pub struct EnumVariantInfo {
    /// Variant name (e.g., "Red", "Ok")
    pub name: &'static str,
    /// Number of parameters (0 for simple variants like Color.Red)
    pub param_count: usize,
    /// Parameter types for this variant (empty for parameterless variants)
    pub param_types: &'static [ParamType],
}

/// Enum type metadata
#[derive(Clone)]
pub struct EnumInfo {
    /// Enum type name (e.g., "Color", "Option")
    pub name: &'static str,
    /// Variant metadata indexed by discriminant
    pub variants: &'static [EnumVariantInfo],
}

/// Class field metadata
#[derive(Clone)]
pub struct ClassFieldInfo {
    /// Field name
    pub name: &'static str,
    /// Whether this is a static field
    pub is_static: bool,
}

/// Class type metadata
#[derive(Clone)]
pub struct ClassInfo {
    /// Qualified class name (e.g., "Main", "Animal")
    pub name: &'static str,
    /// Super class type id (None if no parent)
    pub super_type_id: Option<u32>,
    /// Instance fields (including inherited).
    ///
    /// **Layout invariant**: instance field at index `i` lives at
    /// byte offset `(i + 1) * 8` in the class instance (slot 0 is
    /// the `__type_id` header). `Reflect.field`/`setField` rely on
    /// this for class-instance reflection.
    pub instance_fields: &'static [&'static str],
    /// Instance field types (parallel to `instance_fields`). Used by
    /// `Reflect.field` to box the raw 8-byte slot value into a
    /// `DynamicValue` of the correct tag.
    pub instance_field_types: &'static [ParamType],
    /// Own instance methods; these do not occupy object slots.
    pub instance_methods: &'static [&'static str],
    /// Static fields (own class only)
    pub static_fields: &'static [&'static str],
}

/// Type metadata
///
/// Contains all runtime information needed for a type:
/// - Size and alignment for memory allocation
/// - toString function for string conversion
/// - Type name for debugging
/// - Optional enum info for enum types
/// - Optional class info for class types
#[derive(Clone)]
pub struct TypeInfo {
    pub name: &'static str,
    pub size: usize,
    pub align: usize,
    pub to_string: ToStringFn,
    /// Enum-specific metadata (None for non-enum types)
    pub enum_info: Option<&'static EnumInfo>,
    /// Class-specific metadata (None for non-class types)
    pub class_info: Option<&'static ClassInfo>,
}

/// Global type registry
///
/// Maps TypeId -> TypeInfo for runtime type dispatch
pub(crate) static TYPE_REGISTRY: RwLock<Option<HashMap<TypeId, TypeInfo>>> = RwLock::new(None);

/// Global class name registry for Type.resolveClass
///
/// Maps qualified class name -> TypeId
static CLASS_NAME_REGISTRY: RwLock<Option<HashMap<String, u32>>> = RwLock::new(None);

/// Global enum name registry for Type.resolveEnum
///
/// Maps qualified enum name -> TypeId
static ENUM_NAME_REGISTRY: RwLock<Option<HashMap<String, u32>>> = RwLock::new(None);

/// Runtime registry of interface implementations:
/// class type_id -> set of interface type_ids implemented by that class.
static INTERFACE_IMPL_REGISTRY: RwLock<Option<HashMap<u32, HashSet<u32>>>> = RwLock::new(None);

pub(crate) fn stable_class_type_id(name: &str) -> u32 {
    let mut hash = 0x811c9dc5u32;
    for byte in name.bytes() {
        hash ^= byte as u32;
        hash = hash.wrapping_mul(0x01000193);
    }
    0x1000_0000 | (hash & 0x0fff_ffff)
}

pub(crate) fn reflected_class_token(type_id: u32) -> u32 {
    match TypeId(type_id) {
        TYPE_STRING => stable_class_type_id("String"),
        TYPE_ARRAY => stable_class_type_id("Array"),
        _ => type_id,
    }
}

static STRING_CLASS_INFO: ClassInfo = ClassInfo {
    name: "String",
    super_type_id: None,
    instance_fields: &[],
    instance_field_types: &[],
    instance_methods: &[],
    static_fields: &[],
};

/// Initialize the type registry with primitive types
pub fn init_type_system() {
    let mut registry = HashMap::new();

    // Register primitive types
    registry.insert(
        TYPE_VOID,
        TypeInfo {
            name: "Void",
            size: 0,
            align: 1,
            to_string: void_to_string,
            enum_info: None,
            class_info: None,
        },
    );

    registry.insert(
        TYPE_NULL,
        TypeInfo {
            name: "Null",
            size: 0,
            align: 1,
            to_string: null_to_string,
            enum_info: None,
            class_info: None,
        },
    );

    registry.insert(
        TYPE_BOOL,
        TypeInfo {
            name: "Bool",
            size: std::mem::size_of::<bool>(),
            align: std::mem::align_of::<bool>(),
            to_string: bool_to_string,
            enum_info: None,
            class_info: None,
        },
    );

    registry.insert(
        TYPE_INT,
        TypeInfo {
            name: "Int",
            size: std::mem::size_of::<i64>(),
            align: std::mem::align_of::<i64>(),
            to_string: int_to_string,
            enum_info: None,
            class_info: None,
        },
    );

    registry.insert(
        TYPE_FLOAT,
        TypeInfo {
            name: "Float",
            size: std::mem::size_of::<f64>(),
            align: std::mem::align_of::<f64>(),
            to_string: float_to_string,
            enum_info: None,
            class_info: None,
        },
    );

    registry.insert(
        TYPE_STRING,
        TypeInfo {
            name: "String",
            size: std::mem::size_of::<StringPtr>(),
            align: std::mem::align_of::<StringPtr>(),
            to_string: string_to_string,
            enum_info: None,
            class_info: None,
        },
    );

    let string_class_id = stable_class_type_id("String");
    registry.insert(
        TypeId(string_class_id),
        TypeInfo {
            name: "String",
            size: std::mem::size_of::<StringPtr>(),
            align: std::mem::align_of::<StringPtr>(),
            to_string: string_to_string,
            enum_info: None,
            class_info: Some(&STRING_CLASS_INFO),
        },
    );
    CLASS_NAME_REGISTRY
        .write()
        .unwrap()
        .get_or_insert_with(HashMap::new)
        .insert("String".to_string(), string_class_id);

    registry.insert(
        TYPE_FUNCTION,
        TypeInfo {
            name: "Function",
            size: std::mem::size_of::<usize>(),
            align: std::mem::align_of::<usize>(),
            to_string: function_to_string,
            enum_info: None,
            class_info: None,
        },
    );

    registry.insert(
        crate::anon_object::TYPE_ANON_OBJECT,
        TypeInfo {
            name: "Object",
            size: std::mem::size_of::<usize>(),
            align: std::mem::align_of::<usize>(),
            to_string: anon_object_to_string,
            enum_info: None,
            class_info: None,
        },
    );

    registry.insert(
        TYPE_ARRAY,
        TypeInfo {
            name: "Array",
            size: std::mem::size_of::<usize>(),
            align: std::mem::align_of::<usize>(),
            to_string: array_to_string,
            enum_info: None,
            class_info: None,
        },
    );

    *TYPE_REGISTRY.write().unwrap() = Some(registry);
}

/// Register a user-defined type (class, enum, etc.)
pub fn register_type(type_id: TypeId, info: TypeInfo) {
    // Ensure primitives are initialized first
    ensure_primitives_registered();

    let mut registry = TYPE_REGISTRY.write().unwrap();
    if let Some(ref mut map) = *registry {
        map.insert(type_id, info);
    }
}

fn register_enum_name(name: &str, type_id: u32) {
    let mut guard = ENUM_NAME_REGISTRY.write().unwrap();
    let registry = guard.get_or_insert_with(HashMap::new);
    registry.insert(name.to_string(), type_id);
}

/// Get type info for a TypeId
///
/// Primitive types (Void, Null, Bool, Int, Float, String) are lazily initialized
/// and always available. No explicit init_type_system() call is needed for primitives.
pub fn get_type_info(type_id: TypeId) -> Option<TypeInfo> {
    // Lazily initialize primitive types on first access
    ensure_primitives_registered();

    let registry = TYPE_REGISTRY.read().unwrap();
    registry.as_ref()?.get(&type_id).cloned()
}

/// Ensure primitive types are registered (called lazily)
fn ensure_primitives_registered() {
    INIT_PRIMITIVES.call_once(|| {
        init_type_system();
    });
}

/// Get enum variant name by type ID and discriminant
/// Returns None if not an enum type or discriminant is out of range
pub fn get_enum_variant_name(type_id: TypeId, discriminant: i64) -> Option<&'static str> {
    ensure_primitives_registered();
    let registry = TYPE_REGISTRY.read().unwrap();
    let type_info = registry.as_ref()?.get(&type_id)?;
    let enum_info = type_info.enum_info?;
    let idx = discriminant as usize;
    if idx < enum_info.variants.len() {
        Some(enum_info.variants[idx].name)
    } else {
        None
    }
}

/// Get enum variant info by type ID and discriminant
pub fn get_enum_variant_info(
    type_id: TypeId,
    discriminant: i64,
) -> Option<&'static EnumVariantInfo> {
    let registry = TYPE_REGISTRY.read().unwrap();
    let type_info = registry.as_ref()?.get(&type_id)?;
    let enum_info = type_info.enum_info?;
    let idx = discriminant as usize;
    enum_info.variants.get(idx)
}

/// Register an enum type with its variant metadata
#[unsafe(no_mangle)]
pub extern "C" fn haxe_register_enum(
    type_id: u32,
    name_ptr: *const u8,
    name_len: usize,
    variants_ptr: *const EnumVariantInfo,
    variants_len: usize,
) {
    // Safety: We trust the compiler to pass valid pointers
    // The variant data must be static (lifetime 'static)
    unsafe {
        let name_slice = std::slice::from_raw_parts(name_ptr, name_len);
        let name_str = std::str::from_utf8_unchecked(name_slice);
        // SAFETY: The compiler ensures this data lives for 'static
        let name: &'static str = std::mem::transmute(name_str);

        let variants: &'static [EnumVariantInfo] =
            std::slice::from_raw_parts(variants_ptr, variants_len);

        // Create a static EnumInfo - we need to leak it since TypeInfo expects &'static
        let enum_info = Box::leak(Box::new(EnumInfo { name, variants }));

        let type_info = TypeInfo {
            name,
            size: std::mem::size_of::<i64>(), // Enums are represented as i64 discriminants
            align: std::mem::align_of::<i64>(),
            to_string: enum_to_string,
            enum_info: Some(enum_info),
            class_info: None,
        };

        register_type(TypeId(type_id), type_info);
        register_enum_name(name, type_id);
    }
}

// ============================================================================
// Rust-native enum RTTI registration (called from compiler backends directly)
// ============================================================================

/// Register enum RTTI directly from MIR metadata, bypassing generated code.
/// `variants` is a slice of (name, param_count, param_types) tuples.
pub fn register_enum_from_mir(
    type_id: u32,
    name: &str,
    variants: &[(String, usize, Vec<ParamType>)],
) {
    let enum_name_static: &'static str = Box::leak(name.to_string().into_boxed_str());

    let variant_infos: Vec<EnumVariantInfo> = variants
        .iter()
        .map(|(vname, param_count, param_types)| EnumVariantInfo {
            name: Box::leak(vname.clone().into_boxed_str()),
            param_count: *param_count,
            param_types: Box::leak(param_types.clone().into_boxed_slice()),
        })
        .collect();

    let variants_static: &'static [EnumVariantInfo] = Box::leak(variant_infos.into_boxed_slice());

    let enum_info = Box::leak(Box::new(EnumInfo {
        name: enum_name_static,
        variants: variants_static,
    }));

    let type_info = TypeInfo {
        name: enum_name_static,
        size: std::mem::size_of::<i64>(),
        align: std::mem::align_of::<i64>(),
        to_string: enum_to_string,
        enum_info: Some(enum_info),
        class_info: None,
    };

    register_type(TypeId(type_id), type_info);
    register_enum_name(name, type_id);
}

// ============================================================================
// Class RTTI registration (called from compiler backends)
// ============================================================================

/// Register class RTTI directly from MIR metadata.
/// `instance_fields` are all instance field names (including inherited).
/// `instance_field_types` must be parallel to `instance_fields` —
/// used by `Reflect.field`/`setField` to box raw 8-byte slot values
/// into `DynamicValue` of the correct tag.
/// `static_fields` are own static field names.
pub fn register_class_from_mir(
    type_id: u32,
    name: &str,
    super_type_id: Option<u32>,
    instance_fields: &[String],
    instance_field_types: &[ParamType],
    static_fields: &[String],
) {
    register_class_with_methods_from_mir(
        type_id,
        name,
        super_type_id,
        instance_fields,
        instance_field_types,
        static_fields,
        &[],
    );
}

pub fn register_class_with_methods_from_mir(
    type_id: u32,
    name: &str,
    super_type_id: Option<u32>,
    instance_fields: &[String],
    instance_field_types: &[ParamType],
    static_fields: &[String],
    instance_methods: &[String],
) {
    let class_name_static: &'static str = Box::leak(name.to_string().into_boxed_str());

    let instance_fields_static: &'static [&'static str] = Box::leak(
        instance_fields
            .iter()
            .map(|f| -> &'static str { Box::leak(f.clone().into_boxed_str()) })
            .collect::<Vec<&'static str>>()
            .into_boxed_slice(),
    );

    // Length-align: pad `instance_field_types` with `Dynamic` if it's
    // shorter than `instance_fields` (callers that don't yet supply
    // field types still produce well-formed RTTI; reflection will
    // box those slots as i64 / pointer fallback).
    let mut types_vec: Vec<ParamType> = instance_field_types.to_vec();
    while types_vec.len() < instance_fields.len() {
        types_vec.push(ParamType::Dynamic);
    }
    types_vec.truncate(instance_fields.len());
    let instance_field_types_static: &'static [ParamType] = Box::leak(types_vec.into_boxed_slice());

    let static_fields_static: &'static [&'static str] = Box::leak(
        static_fields
            .iter()
            .map(|f| -> &'static str { Box::leak(f.clone().into_boxed_str()) })
            .collect::<Vec<&'static str>>()
            .into_boxed_slice(),
    );

    let class_size = ((instance_fields.len() + 1) * 8).max(16);

    let class_info = Box::leak(Box::new(ClassInfo {
        name: class_name_static,
        super_type_id,
        instance_fields: instance_fields_static,
        instance_field_types: instance_field_types_static,
        instance_methods: Box::leak(
            instance_methods
                .iter()
                .map(|name| -> &'static str { Box::leak(name.clone().into_boxed_str()) })
                .collect::<Vec<_>>()
                .into_boxed_slice(),
        ),
        static_fields: static_fields_static,
    }));

    let type_info = TypeInfo {
        name: class_name_static,
        // Class instance layout in Rayzor is 8-byte slots with header at slot 0.
        // Keep a runtime fallback size for reflective empty construction.
        size: class_size,
        align: 8,
        to_string: void_to_string,
        enum_info: None,
        class_info: Some(class_info),
    };

    register_type(TypeId(type_id), type_info);

    // Also register in the name-to-TypeId reverse map
    let mut guard = CLASS_NAME_REGISTRY.write().unwrap();
    let registry = guard.get_or_insert_with(HashMap::new);
    registry.insert(name.to_string(), type_id);
}

/// Reflective constructor registry.
/// Maps class type_id -> closure pointer (`{fn_ptr, env_ptr}`) created by FunctionRef.
static CONSTRUCTOR_REGISTRY: RwLock<Option<HashMap<u32, i64>>> = RwLock::new(None);

// ============================================================================
// Class RTTI query functions (called from JIT'd code)
// ============================================================================

/// Helper: allocate a HaxeString from a &str, using the C API.
unsafe fn alloc_haxe_string(s: &str) -> *mut u8 {
    unsafe {
        let hs_layout = std::alloc::Layout::new::<crate::haxe_string::HaxeString>();
        let hs_ptr = std::alloc::alloc(hs_layout) as *mut crate::haxe_string::HaxeString;
        if hs_ptr.is_null() {
            return std::ptr::null_mut();
        }
        crate::haxe_string::haxe_string_from_bytes(hs_ptr, s.as_ptr(), s.len());
        hs_ptr as *mut u8
    }
}

/// Helper: build a HaxeArray of HaxeStrings from a slice of &str.
unsafe fn build_string_array(names: &[&str]) -> *mut u8 {
    unsafe {
        let arr_layout = std::alloc::Layout::new::<crate::haxe_array::HaxeArray>();
        let arr_ptr = std::alloc::alloc(arr_layout) as *mut crate::haxe_array::HaxeArray;
        if arr_ptr.is_null() {
            return std::ptr::null_mut();
        }
        crate::haxe_array::haxe_array_new(
            arr_ptr,
            std::mem::size_of::<*mut crate::haxe_string::HaxeString>(),
        );
        for name in names {
            let hs_ptr = alloc_haxe_string(name);
            if !hs_ptr.is_null() {
                crate::haxe_array::haxe_array_push(arr_ptr, &hs_ptr as *const *mut u8 as *const u8);
            }
        }
        arr_ptr as *mut u8
    }
}

unsafe fn build_i64_array(values: &[i64]) -> *mut u8 {
    unsafe {
        let arr_layout = std::alloc::Layout::new::<crate::haxe_array::HaxeArray>();
        let arr_ptr = std::alloc::alloc(arr_layout) as *mut crate::haxe_array::HaxeArray;
        if arr_ptr.is_null() {
            return std::ptr::null_mut();
        }
        crate::haxe_array::haxe_array_new(arr_ptr, 8);
        for &value in values {
            crate::haxe_array::haxe_array_push_i64(arr_ptr, value);
        }
        arr_ptr as *mut u8
    }
}

/// Type values stored in Dynamic slots carry their ID inside a box: their
/// own, or an Int box when they crossed a Dynamic boundary as an integer.
fn reflected_type_id(value: i64) -> u32 {
    if value > u32::MAX as i64
        && let Some(boxed) = dynamic_value_if_boxed(value as *mut u8)
    {
        let payload = boxed.value_ptr as usize;
        if payload <= u32::MAX as usize {
            return payload as u32;
        }
        if boxed.type_id == TYPE_INT {
            return unsafe { *(boxed.value_ptr as *const i64) } as u32;
        }
    }
    value as u32
}

/// A `Class<T>` or `Enum<T>` read out of a Dynamic slot: its type id.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_unbox_type_handle(value: *mut u8) -> i64 {
    reflected_type_id(value as i64) as i64
}

/// Type.getClassName(c) -> String
/// Takes a type_id (i64), returns the class name as a HaxeString pointer.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_type_get_class_name(type_id: i64) -> *mut u8 {
    let guard = TYPE_REGISTRY.read().unwrap();
    if let Some(registry) = guard.as_ref()
        && let Some(type_info) = registry.get(&TypeId(reflected_type_id(type_id)))
        && let Some(class_info) = &type_info.class_info
    {
        return unsafe { alloc_haxe_string(class_info.name) };
    }
    std::ptr::null_mut()
}

/// Type.getSuperClass(c) -> Class<Dynamic> (returns super's type_id, or -1 if none)
#[unsafe(no_mangle)]
pub extern "C" fn haxe_type_get_super_class(type_id: i64) -> i64 {
    let guard = TYPE_REGISTRY.read().unwrap();
    if let Some(registry) = guard.as_ref()
        && let Some(type_info) = registry.get(&TypeId(reflected_type_id(type_id)))
        && let Some(class_info) = &type_info.class_info
        && let Some(super_id) = class_info.super_type_id
    {
        return super_id as i64;
    }
    -1
}

/// Type.getInstanceFields(c) -> Array<String>
/// Returns an array of instance field names (including inherited).
#[unsafe(no_mangle)]
pub extern "C" fn haxe_type_get_instance_fields(type_id: i64) -> *mut u8 {
    let guard = TYPE_REGISTRY.read().unwrap();
    if let Some(registry) = guard.as_ref()
        && let Some(type_info) = registry.get(&TypeId(reflected_type_id(type_id)))
        && let Some(class_info) = &type_info.class_info
    {
        let mut names = class_info.instance_fields.to_vec();
        let mut current = Some(*class_info);
        let mut visited = HashSet::new();
        while let Some(info) = current {
            for name in info.instance_methods {
                if !names.contains(name) {
                    names.push(name);
                }
            }
            current = info
                .super_type_id
                .filter(|id| visited.insert(*id))
                .and_then(|id| registry.get(&TypeId(id)))
                .and_then(|info| info.class_info);
        }
        return unsafe { build_string_array(&names) };
    }
    unsafe { build_string_array(&[]) }
}

/// Type.getClassFields(c) -> Array<String>
/// Returns an array of static field names (own class only).
#[unsafe(no_mangle)]
pub extern "C" fn haxe_type_get_class_fields(type_id: i64) -> *mut u8 {
    let guard = TYPE_REGISTRY.read().unwrap();
    if let Some(registry) = guard.as_ref()
        && let Some(type_info) = registry.get(&TypeId(reflected_type_id(type_id)))
        && let Some(class_info) = &type_info.class_info
    {
        return unsafe { build_string_array(class_info.static_fields) };
    }
    unsafe { build_string_array(&[]) }
}

pub(crate) fn reflect_instance_fields(type_id: u32) -> *mut u8 {
    let fields = get_type_info(TypeId(type_id))
        .and_then(|info| info.class_info)
        .map(|info| info.instance_fields)
        .unwrap_or(&[]);
    unsafe { build_string_array(fields) }
}

/// Type.resolveClass(name) -> Class<Dynamic> (returns type_id, or -1 if not found)
#[unsafe(no_mangle)]
pub extern "C" fn haxe_type_resolve_class(name_ptr: *mut u8) -> i64 {
    if name_ptr.is_null() {
        return -1;
    }
    let name = unsafe {
        let hs = &*(name_ptr as *const crate::haxe_string::HaxeString);
        if hs.ptr.is_null() || hs.len == 0 {
            return -1;
        }
        let bytes = std::slice::from_raw_parts(hs.ptr, hs.len);
        String::from_utf8_lossy(bytes).to_string()
    };
    let guard = CLASS_NAME_REGISTRY.read().unwrap();
    if let Some(registry) = guard.as_ref()
        && let Some(&type_id) = registry.get(&name)
    {
        return type_id as i64;
    }
    -1
}

/// Type.resolveEnum(name) -> Enum<Dynamic> (returns type_id, or -1 if not found)
#[unsafe(no_mangle)]
pub extern "C" fn haxe_type_resolve_enum(name_ptr: *mut u8) -> i64 {
    if name_ptr.is_null() {
        return -1;
    }
    let name = unsafe {
        let hs = &*(name_ptr as *const crate::haxe_string::HaxeString);
        if hs.ptr.is_null() || hs.len == 0 {
            return -1;
        }
        let bytes = std::slice::from_raw_parts(hs.ptr, hs.len);
        String::from_utf8_lossy(bytes).to_string()
    };
    let guard = ENUM_NAME_REGISTRY.read().unwrap();
    if let Some(registry) = guard.as_ref()
        && let Some(&type_id) = registry.get(&name)
    {
        return type_id as i64;
    }
    -1
}

/// Type.getEnum(e:EnumValue):Enum<Dynamic> — get enum type id from enum value.
///
/// The compiler injects `type_id` as a hidden argument because enum values can be
/// unboxed discriminants and don't carry runtime type metadata by themselves.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_type_get_enum(value: i64, type_id: i32) -> i64 {
    // A `Dynamic` receiver carries its enum identity in the box, not in a
    // compiler-injected constant.
    let (_, type_id) = resolve_dynamic_enum(value, type_id);
    if type_id == 0 {
        return -1;
    }
    let guard = TYPE_REGISTRY.read().unwrap();
    if let Some(registry) = guard.as_ref()
        && let Some(type_info) = registry.get(&TypeId(type_id))
        && type_info.enum_info.is_some()
    {
        return type_id as i64;
    }
    -1
}

/// Type.createEmptyInstance(c) -> T
/// Allocates a zero-initialized class instance without invoking the constructor.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_type_create_empty_instance(type_id: i64) -> *mut u8 {
    let type_id = reflected_type_id(type_id) as i64;
    if type_id <= 0 {
        return std::ptr::null_mut();
    }

    let alloc_size = {
        let guard = TYPE_REGISTRY.read().unwrap();
        let registry = match guard.as_ref() {
            Some(registry) => registry,
            None => return std::ptr::null_mut(),
        };
        let info = match registry.get(&TypeId(type_id as u32)) {
            Some(info) => info,
            None => return std::ptr::null_mut(),
        };
        let class_info = match info.class_info.as_ref() {
            Some(class_info) => class_info,
            None => return std::ptr::null_mut(),
        };

        let has_header_field = class_info
            .instance_fields
            .first()
            .is_some_and(|name| *name == "__type_id");
        let slot_count = if has_header_field {
            class_info.instance_fields.len()
        } else {
            class_info.instance_fields.len().saturating_add(1)
        };
        let fallback_size = (slot_count * 8).max(16);
        info.size.max(fallback_size).max(16)
    };

    unsafe {
        // Keep allocator semantics aligned with compiler-emitted `free` calls.
        let obj_ptr = libc::malloc(alloc_size.max(1)) as *mut u8;
        if obj_ptr.is_null() {
            return std::ptr::null_mut();
        }
        std::ptr::write_bytes(obj_ptr, 0, alloc_size);
        // Object header slot 0 always stores the runtime class type_id.
        *(obj_ptr as *mut i64) = type_id;
        obj_ptr
    }
}

/// Register a constructor closure for reflective Type.createInstance calls.
///
/// `ctor_closure_ptr` is a pointer to closure layout `{fn_ptr: i64, env_ptr: i64}`.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_type_register_constructor(type_id: i64, ctor_closure_ptr: i64) {
    if type_id <= 0 || ctor_closure_ptr == 0 {
        return;
    }
    let mut registry = CONSTRUCTOR_REGISTRY.write().unwrap();
    let map = registry.get_or_insert_with(HashMap::new);
    map.insert(type_id as u32, ctor_closure_ptr);
}

/// The class's own `toString()`, `fn(this) -> HaxeString*`, keyed by the
/// class id the object header carries; `Std.string` of a class instance
/// calls it. A class without one prints its name.
static TO_STRING_REGISTRY: RwLock<Option<HashMap<u32, usize>>> = RwLock::new(None);

#[unsafe(no_mangle)]
pub extern "C" fn haxe_type_register_to_string(type_id: i64, fn_ptr: i64) {
    if type_id <= 0 || fn_ptr == 0 {
        return;
    }
    let mut registry = TO_STRING_REGISTRY.write().unwrap();
    let map = registry.get_or_insert_with(HashMap::new);
    map.insert(type_id as u32, fn_ptr as usize);
}

/// `Std.string` of a class instance: its `toString()` if it declares one,
/// else the class name.
pub(crate) fn class_instance_to_string(
    type_id: u32,
    obj: *mut u8,
) -> *mut crate::haxe_string::HaxeString {
    if type_id == stable_class_type_id("haxe.___Int64") {
        return crate::haxe_sys::haxe_string_from_int(unsafe { int64_from_object(obj) });
    }
    let to_string = {
        let registry = TO_STRING_REGISTRY.read().unwrap();
        registry.as_ref().and_then(|m| m.get(&type_id).copied())
    };
    // A `fn_ref` is a closure record `[code, env]` whose code speaks the
    // closure ABI: the env first, then the arguments, as the constructor
    // wrappers are called above.
    if let Some(closure) = to_string.filter(|c| *c >= 0x1000 && c & 7 == 0) {
        let (code, env) = unsafe {
            (
                *(closure as *const usize),
                *(closure as *const usize).add(1),
            )
        };
        if code != 0 {
            let f: extern "C" fn(usize, *mut u8) -> *mut crate::haxe_string::HaxeString =
                unsafe { std::mem::transmute(code) };
            return f(env, obj);
        }
    }
    let name = get_type_info(TypeId(type_id))
        .map(|ti| ti.name)
        .unwrap_or("<object>");
    unsafe { alloc_haxe_string(name) as *mut crate::haxe_string::HaxeString }
}

/// Type.createInstance(c, args) -> T
/// Allocates an object, then invokes its registered constructor wrapper.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_type_create_instance(type_id: i64, args_ptr: *mut u8) -> *mut u8 {
    let type_id = reflected_type_id(type_id) as i64;
    let obj = haxe_type_create_empty_instance(type_id);
    if obj.is_null() {
        return std::ptr::null_mut();
    }

    let ctor_closure = {
        let registry = CONSTRUCTOR_REGISTRY.read().unwrap();
        registry
            .as_ref()
            .and_then(|map| map.get(&(type_id as u32)).copied())
    };

    if let Some(closure_ptr_i64) = ctor_closure {
        unsafe {
            let closure_addr = closure_ptr_i64 as usize;
            // Tier-0 interpreter may register non-pointer function tokens.
            // Ignore those here (constructor invocation requires native closure layout).
            if closure_addr < 0x1000 || (closure_addr & 0x7) != 0 {
                return obj;
            }
            let closure_ptr = closure_ptr_i64 as *const i64;
            if !closure_ptr.is_null() {
                // Closure layout: [fn_ptr:i64, env_ptr:i64]
                let fn_ptr = *closure_ptr;
                let env_ptr = *closure_ptr.add(1);
                if fn_ptr != 0 {
                    type CtorThunk =
                        unsafe extern "C" fn(i64, *mut u8, *mut crate::haxe_array::HaxeArray);
                    let ctor: CtorThunk = std::mem::transmute(fn_ptr as usize);
                    ctor(env_ptr, obj, args_ptr as *mut crate::haxe_array::HaxeArray);
                }
            }
        }
    }

    obj
}

/// Type.getEnumConstructs(e) -> Array<String>
/// Takes an enum type_id, returns array of constructor names.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_type_get_enum_constructs(type_id: i64) -> *mut u8 {
    let guard = TYPE_REGISTRY.read().unwrap();
    if let Some(registry) = guard.as_ref()
        && let Some(type_info) = registry.get(&TypeId(reflected_type_id(type_id)))
        && let Some(enum_info) = &type_info.enum_info
    {
        let names: Vec<&str> = enum_info.variants.iter().map(|v| v.name).collect();
        return unsafe { build_string_array(&names) };
    }
    unsafe { build_string_array(&[]) }
}

/// Type.getEnumName(e) -> String
#[unsafe(no_mangle)]
pub extern "C" fn haxe_type_get_enum_name(type_id: i64) -> *mut u8 {
    let guard = TYPE_REGISTRY.read().unwrap();
    if let Some(registry) = guard.as_ref()
        && let Some(type_info) = registry.get(&TypeId(reflected_type_id(type_id)))
        && let Some(enum_info) = &type_info.enum_info
    {
        return unsafe { alloc_haxe_string(enum_info.name) };
    }
    std::ptr::null_mut()
}

fn enum_variant_from_value(
    type_id: u32,
    value: i64,
) -> Option<(i64, bool, &'static EnumVariantInfo)> {
    let guard = TYPE_REGISTRY.read().unwrap();
    let registry = guard.as_ref()?;
    let type_info = registry.get(&TypeId(type_id))?;
    let enum_info = type_info.enum_info?;

    // Unboxed enum case: value is discriminant, only valid for zero-param variants.
    if value >= 0 {
        let idx = value as usize;
        if let Some(variant) = enum_info.variants.get(idx)
            && variant.param_count == 0
        {
            return Some((value, false, variant));
        }
    }

    // Boxed enum case: value is pointer with tag at offset 0.
    let ptr = value as *const u8;
    if ptr.is_null() {
        return None;
    }
    let tag = unsafe { *(ptr as *const i32) as i64 };
    let idx = usize::try_from(tag).ok()?;
    let variant = enum_info.variants.get(idx)?;
    Some((tag, true, variant))
}

unsafe fn haxe_string_ptr_eq(a: i64, b: i64) -> bool {
    unsafe {
        if a == b {
            return true;
        }
        if a == 0 || b == 0 {
            return false;
        }
        let sa = &*(a as *const crate::haxe_string::HaxeString);
        let sb = &*(b as *const crate::haxe_string::HaxeString);
        if sa.len != sb.len {
            return false;
        }
        if sa.ptr.is_null() || sb.ptr.is_null() {
            return false;
        }
        let a_bytes = std::slice::from_raw_parts(sa.ptr, sa.len);
        let b_bytes = std::slice::from_raw_parts(sb.ptr, sb.len);
        a_bytes == b_bytes
    }
}

/// Type.allEnums(e) -> Array<T>
/// Returns all parameterless constructors for an enum type.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_type_all_enums(type_id: i64) -> *mut u8 {
    let guard = TYPE_REGISTRY.read().unwrap();
    if let Some(registry) = guard.as_ref()
        && let Some(type_info) = registry.get(&TypeId(reflected_type_id(type_id)))
        && let Some(enum_info) = &type_info.enum_info
    {
        let mut values = Vec::new();
        let boxed = enum_info
            .variants
            .iter()
            .any(|variant| variant.param_count > 0);
        for (idx, variant) in enum_info.variants.iter().enumerate() {
            if variant.param_count == 0 {
                let value = if boxed {
                    haxe_enum_nullary_cell(reflected_type_id(type_id), idx as i32) as i64
                } else {
                    idx as i64
                };
                values.push(value);
            }
        }
        let array = unsafe { build_i64_array(&values) };
        if !array.is_null() {
            ENUM_ARRAY_TYPES
                .write()
                .unwrap()
                .get_or_insert_with(HashMap::new)
                .insert(array as usize, (reflected_type_id(type_id), boxed));
        }
        return array;
    }
    unsafe { build_i64_array(&[]) }
}

/// Type.enumEq(a, b) -> Bool
/// Deep equality for enum values (constructor + parameters).
///
/// Compiler injects `type_id` as hidden argument because enum values can be unboxed,
/// and `string_params`, the parameter slots (counted through the constructors in
/// order) its instantiation binds to String: an erased payload cannot say so itself.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_type_enum_eq(a: i64, b: i64, type_id: i32, string_params: i64) -> bool {
    // One slot is one value, null included.
    if a == b {
        return true;
    }
    let (a, enum_a) = resolve_dynamic_enum(a, type_id);
    let (b, enum_b) = resolve_dynamic_enum(b, type_id);
    if enum_a == 0 || enum_a != enum_b {
        return false;
    }
    let type_id = enum_a as i32;
    if type_id <= 0 {
        return false;
    }
    let enum_type = type_id as u32;
    // Every value of an enum with payloads is a cell, so a zero slot is null.
    if (a == 0 || b == 0) && enum_is_boxed(enum_type) {
        return false;
    }
    let Some((tag_a, boxed_a, variant_a)) = enum_variant_from_value(enum_type, a) else {
        return false;
    };
    let Some((tag_b, boxed_b, variant_b)) = enum_variant_from_value(enum_type, b) else {
        return false;
    };

    if tag_a != tag_b {
        return false;
    }
    if variant_a.param_count == 0 {
        return true;
    }
    if variant_a.param_count != variant_b.param_count {
        return false;
    }
    if !boxed_a || !boxed_b {
        return false;
    }

    let ptr_a = a as *const u8;
    let ptr_b = b as *const u8;
    if ptr_a.is_null() || ptr_b.is_null() {
        return false;
    }
    let first_slot: usize = get_type_info(TypeId(enum_type))
        .and_then(|info| info.enum_info)
        .map_or(0, |info| {
            info.variants
                .iter()
                .take(tag_a as usize)
                .map(|v| v.param_count)
                .sum()
        });

    unsafe {
        for i in 0..variant_a.param_count {
            let va = *(ptr_a.add(8 + i * 8) as *const i64);
            let vb = *(ptr_b.add(8 + i * 8) as *const i64);
            let nested_enum = ENUM_PARAM_ENUMS
                .read()
                .unwrap()
                .as_ref()
                .and_then(|params| params.get(&(enum_type, tag_a as usize, i)).copied());
            if let Some(nested_enum) = nested_enum {
                if !haxe_type_enum_eq(va, vb, nested_enum as i32, 0) {
                    return false;
                }
                continue;
            }
            if let (Some(a), Some(b)) = (
                boxed_enum_parameter(ptr_a, i),
                boxed_enum_parameter(ptr_b, i),
            ) {
                let nested = |value| {
                    dynamic_value_if_boxed(value)
                        .and_then(|d| enum_box_slot(&d).map(|slot| (d.type_id.0, slot)))
                };
                let equal = match (nested(a), nested(b)) {
                    (Some((a_type, a_value)), Some((b_type, b_value))) => {
                        a_type == b_type && haxe_type_enum_eq(a_value, b_value, a_type as i32, 0)
                    }
                    _ => haxe_dynamic_equals(a, b),
                };
                if !equal {
                    return false;
                }
                continue;
            }
            let slot = first_slot + i;
            let param_type = if slot < 64 && string_params & (1i64 << slot) != 0 {
                ParamType::String
            } else {
                variant_a
                    .param_types
                    .get(i)
                    .copied()
                    .unwrap_or(ParamType::Dynamic)
            };
            let equal = match param_type {
                ParamType::Int
                | ParamType::Bool
                | ParamType::Object
                | ParamType::Dynamic
                | ParamType::Array
                | ParamType::Anon
                | ParamType::Boxed
                | ParamType::NullInt
                | ParamType::Word => va == vb,
                ParamType::Float => f64::from_bits(va as u64) == f64::from_bits(vb as u64),
                ParamType::String => haxe_string_ptr_eq(va, vb),
            };
            if !equal {
                return false;
            }
        }
    }
    true
}

/// The registered variants of enum `type_id`. The `'static` info is copied out
/// so no registry lock is held when a reflective construction throws.
fn registered_enum_info(type_id: u32) -> Option<&'static EnumInfo> {
    TYPE_REGISTRY
        .read()
        .unwrap()
        .as_ref()
        .and_then(|registry| registry.get(&TypeId(type_id)))
        .and_then(|type_info| type_info.enum_info)
}

/// Variant `index` of a registered enum, after Haxe's argument checks: a
/// constructor with parameters needs an array, one without takes none.
fn create_registered_enum(
    type_id: u32,
    enum_info: &EnumInfo,
    index: usize,
    params_ptr: *mut u8,
) -> i64 {
    let variant = &enum_info.variants[index];
    let given = (!params_ptr.is_null())
        .then(|| unsafe { (*(params_ptr as *const crate::haxe_array::HaxeArray)).len });
    match given {
        None if variant.param_count > 0 => crate::exception::throw_with_message(format!(
            "Constructor {} need parameters",
            variant.name
        )),
        Some(n) if n > 0 && variant.param_count == 0 => crate::exception::throw_with_message(
            format!("Constructor {} does not need parameters", variant.name),
        ),
        _ => {}
    }
    let boxed = enum_info
        .variants
        .iter()
        .any(|variant| variant.param_count > 0);
    if boxed && variant.param_count == 0 {
        return haxe_enum_nullary_cell(type_id, index as i32) as i64;
    }
    let value = create_enum_value(
        index as i32,
        variant.param_count,
        variant.param_types,
        params_ptr,
        boxed,
    );
    if boxed {
        register_reflected_enum_value(value, type_id);
    }
    value
}

/// Type.createEnum(e, constr, ?params) -> T
/// Creates an enum value dynamically by constructor name.
/// All constructors use the enum's registered boxed or unboxed representation.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_type_create_enum(
    type_id: i64,
    constr_ptr: *mut u8,
    params_ptr: *mut u8,
) -> i64 {
    let constr_name = if constr_ptr.is_null() {
        return 0;
    } else {
        unsafe {
            let hs = &*(constr_ptr as *const crate::haxe_string::HaxeString);
            std::str::from_utf8_unchecked(std::slice::from_raw_parts(hs.ptr, hs.len))
        }
    };
    let type_id = reflected_type_id(type_id);
    let Some(enum_info) = registered_enum_info(type_id) else {
        return 0;
    };
    match enum_info
        .variants
        .iter()
        .position(|variant| variant.name == constr_name)
    {
        Some(index) => create_registered_enum(type_id, enum_info, index, params_ptr),
        None => crate::exception::throw_with_message(format!("No such constructor {constr_name}")),
    }
}

/// Type.createEnumIndex(e, index, ?params) -> T
/// Creates an enum value dynamically by constructor index.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_type_create_enum_index(
    type_id: i64,
    index: i64,
    params_ptr: *mut u8,
) -> i64 {
    let type_id = reflected_type_id(type_id);
    let Some(enum_info) = registered_enum_info(type_id) else {
        return 0;
    };
    if index < 0 || index as usize >= enum_info.variants.len() {
        crate::exception::throw_with_message(format!(
            "{index} is not a valid enum constructor index"
        ));
    }
    create_registered_enum(type_id, enum_info, index as usize, params_ptr)
}

/// Helper: create an enum value (unboxed tag or boxed struct) from the
/// parameters in the HaxeArray at `params_ptr`, if any.
fn create_enum_value(
    tag: i32,
    param_count: usize,
    param_types: &[ParamType],
    params_ptr: *mut u8,
    boxed: bool,
) -> i64 {
    let slots: Vec<i64> = if params_ptr.is_null() {
        Vec::new()
    } else {
        let arr = params_ptr as *const crate::haxe_array::HaxeArray;
        let len = unsafe { (*arr).len };
        (0..param_count.min(len))
            .map(|i| crate::haxe_array::haxe_array_get_i64(arr, i))
            .collect()
    };
    create_enum_value_from_slots(tag, param_count, param_types, &slots, boxed)
}

/// An enum value whose leading parameters are `slots`, each a raw value or a
/// Dynamic box.
fn create_enum_value_from_slots(
    tag: i32,
    param_count: usize,
    param_types: &[ParamType],
    slots: &[i64],
    boxed: bool,
) -> i64 {
    if !boxed {
        // Unboxed: just the tag
        return tag as i64;
    }

    // Boxed: allocate [tag:i32][pad:i32][field0:i64][field1:i64]...
    let size = 8 + param_count * 8;
    unsafe {
        let layout = std::alloc::Layout::from_size_align(size, 8).unwrap();
        let ptr = std::alloc::alloc_zeroed(layout);
        if ptr.is_null() {
            return 0;
        }
        // Write tag
        *(ptr as *mut i32) = tag;

        for (i, &slot) in slots.iter().take(param_count).enumerate() {
            let mut val = slot;
            // Array<Dynamic> holds boxed values, while an enum field uses
            // its declared representation. Match only the expected box tag
            // so a raw pointer cannot be mistaken for a DynamicValue. A
            // `Null<Int>` field takes the box (or null) as a `NullInt`.
            if param_types.get(i) == Some(&ParamType::NullInt) {
                val = haxe_null_int_from_dynamic(val as *mut u8);
            } else if crate::erased_word::unboxed_dynamic_scalars()
                && let Some(param_type) = param_types.get(i)
                && let Some(word) = crate::erased_word::scalar_word(val as *const u8)
            {
                // Under the unboxed-Dynamic switch a scalar arrives as its
                // word. As with a box, only the matching kind opens it.
                val = match (word, param_type) {
                    (crate::erased_word::Scalar::Int(i), ParamType::Int | ParamType::Bool) => {
                        i as i64
                    }
                    (crate::erased_word::Scalar::Float(f), ParamType::Float) => f.to_bits() as i64,
                    _ => val,
                };
            } else if let Some(param_type) = param_types.get(i)
                && let Some(dynamic) =
                    dynamic_box_at(val as *mut u8).filter(|_| stamped_enum_cell_type(val).is_none())
            {
                val = match (param_type, dynamic.type_id) {
                    (_, type_id)
                        if is_reference_box(val as *mut u8)
                            && get_type_info(type_id)
                                .is_some_and(|info| info.enum_info.is_some()) =>
                    {
                        dynamic.value_ptr as i64
                    }
                    (ParamType::String, TYPE_STRING) => dynamic.value_ptr as i64,
                    (ParamType::Int, TYPE_INT) | (ParamType::Bool, TYPE_BOOL) => {
                        haxe_unbox_int(dynamic)
                    }
                    (ParamType::Float, TYPE_FLOAT) => haxe_unbox_float(dynamic).to_bits() as i64,
                    (ParamType::Anon | ParamType::Object, crate::anon_object::TYPE_ANON_OBJECT) => {
                        dynamic.value_ptr as i64
                    }
                    (ParamType::Anon | ParamType::Object | ParamType::Array, _)
                        if is_reference_box(val as *mut u8) =>
                    {
                        dynamic.value_ptr as i64
                    }
                    (_, TYPE_NULL) => 0,
                    _ => val,
                };
            }
            let field_ptr = ptr.add(8 + i * 8);
            *(field_ptr as *mut i64) = val;
            let slot_box = dynamic_box_at(slot as *mut u8).filter(|d| {
                stamped_enum_cell_type(slot).is_none()
                    && (d.tag_is_builtin() || is_reference_box(slot as *mut u8))
            });
            let boxed_parameter = match slot_box {
                Some(_) => slot as *mut u8,
                // A scalar word is already a Dynamic.
                None if crate::erased_word::unboxed_dynamic_scalars()
                    && crate::erased_word::scalar_word(slot as *const u8).is_some() =>
                {
                    slot as *mut u8
                }
                None if param_types.get(i) == Some(&ParamType::NullInt) => {
                    haxe_null_int_to_dynamic(val)
                }
                None => stamped_enum_cell_type(val)
                    .map(|type_id| box_enum_slot(val as u64, type_id))
                    .unwrap_or_else(|| {
                        box_class_field_as_dynamic(
                            val as u64,
                            param_types.get(i).copied().unwrap_or(ParamType::Dynamic),
                        )
                    }),
            };
            haxe_enum_register_parameter(ptr, i as i32, boxed_parameter);
        }

        ptr as i64
    }
}

/// `Reflect.field(E, "C")`, boxed as Dynamic: the value of a constructor
/// without parameters, or a function building the value of one with them.
pub(crate) fn enum_constructor_field(type_id: u32, name: &str) -> Option<*mut u8> {
    let enum_info = registered_enum_info(type_id)?;
    let index = enum_info.variants.iter().position(|v| v.name == name)?;
    if enum_info.variants[index].param_count == 0 {
        let value = create_registered_enum(type_id, enum_info, index, std::ptr::null_mut());
        return Some(haxe_box_reference_ptr(value as *mut u8, type_id));
    }
    let env = Box::into_raw(Box::new([type_id as usize, index])) as usize;
    let code = enum_constructor_entry as *const () as usize;
    let record = Box::into_raw(Box::new([code, env])) as *mut u8;
    Some(haxe_box_function_ptr(record))
}

/// Code of a closure from `enum_constructor_field`, in the shape of a dynamic
/// entry: env is `[type id, constructor index]`, arguments and result are
/// Dynamic boxes. Its arity matches the call `haxe_call_method_dynamic` makes.
#[allow(clippy::too_many_arguments)]
extern "C" fn enum_constructor_entry(
    env: *const usize,
    a0: i64,
    a1: i64,
    a2: i64,
    a3: i64,
    a4: i64,
    a5: i64,
    a6: i64,
) -> *mut u8 {
    let (type_id, index) = unsafe { (*env as u32, *env.add(1)) };
    let Some(enum_info) = registered_enum_info(type_id) else {
        return std::ptr::null_mut();
    };
    let variant = &enum_info.variants[index];
    let args = [a0, a1, a2, a3, a4, a5, a6];
    let count = variant.param_count.min(args.len());
    let value = create_enum_value_from_slots(
        index as i32,
        variant.param_count,
        variant.param_types,
        &args[..count],
        true,
    );
    register_reflected_enum_value(value, type_id);
    haxe_box_reference_ptr(value as *mut u8, type_id)
}

// ============================================================================
// Simpler per-variant registration API (easier to call from generated code)
// ============================================================================

/// Variant data collected during registration: (name, param_count, param_types)
type EnumVariantBuilder = (String, usize, Vec<ParamType>);

/// Enum registration state: (enum_name, variants, expected_variant_count)
type EnumBuilderEntry = (String, Vec<EnumVariantBuilder>, usize);

/// Storage for enum registrations in progress
/// Maps type_id -> EnumBuilderEntry
static ENUM_BUILDER: RwLock<Option<HashMap<u32, EnumBuilderEntry>>> = RwLock::new(None);

/// Start registering an enum type - call this first, then call register_enum_variant for each variant
/// Finally call register_enum_finish to complete registration
/// Note: name_str is a HaxeString pointer (from IrValue::String), not raw *const u8
#[unsafe(no_mangle)]
pub extern "C" fn haxe_register_enum_start(
    type_id: u32,
    name_str: *const crate::string::HaxeString,
    _name_len: usize, // Kept for ABI compatibility, but we use HaxeString.len
    variant_count: usize,
) {
    unsafe {
        // Extract the actual string data from HaxeString
        let name = if name_str.is_null() {
            String::from("<null>")
        } else {
            let haxe_str = &*name_str;
            let name_slice = std::slice::from_raw_parts(haxe_str.ptr as *const u8, haxe_str.len);
            String::from_utf8_lossy(name_slice).to_string()
        };

        let mut builder = ENUM_BUILDER.write().unwrap();
        if builder.is_none() {
            *builder = Some(HashMap::new());
        }
        builder.as_mut().unwrap().insert(
            type_id,
            (name, Vec::with_capacity(variant_count), variant_count),
        );
    }
}

/// Register a single enum variant - call after register_enum_start for each variant
/// Note: name_str is a HaxeString pointer (from IrValue::String), not raw *const u8
/// param_types_ptr: pointer to array of ParamType (u8), or null if no params
#[unsafe(no_mangle)]
pub extern "C" fn haxe_register_enum_variant(
    type_id: u32,
    _variant_index: usize,
    name_str: *const crate::string::HaxeString,
    _name_len: usize, // Kept for ABI compatibility, but we use HaxeString.len
    param_count: usize,
    param_types_ptr: *const u8, // Array of ParamType (u8) values
) {
    unsafe {
        // Extract the actual string data from HaxeString
        let name = if name_str.is_null() {
            String::from("<null>")
        } else {
            let haxe_str = &*name_str;
            let name_slice = std::slice::from_raw_parts(haxe_str.ptr as *const u8, haxe_str.len);
            String::from_utf8_lossy(name_slice).to_string()
        };

        // Extract param types
        let param_types: Vec<ParamType> = if param_types_ptr.is_null() || param_count == 0 {
            Vec::new()
        } else {
            let types_slice = std::slice::from_raw_parts(param_types_ptr, param_count);
            types_slice
                .iter()
                .map(|&t| match t {
                    0 => ParamType::Int,
                    1 => ParamType::Float,
                    2 => ParamType::Bool,
                    3 => ParamType::String,
                    5 => ParamType::Dynamic,
                    10 => ParamType::Word,
                    _ => ParamType::Object,
                })
                .collect()
        };

        let mut builder = ENUM_BUILDER.write().unwrap();
        if let Some(ref mut map) = *builder
            && let Some((_, variants, _)) = map.get_mut(&type_id)
        {
            variants.push((name, param_count, param_types));
        }
    }
}

/// Finish enum registration - call after all variants have been registered
/// This creates the final TypeInfo and registers it
#[unsafe(no_mangle)]
pub extern "C" fn haxe_register_enum_finish(type_id: u32) {
    let mut builder = ENUM_BUILDER.write().unwrap();
    if let Some(ref mut map) = *builder
        && let Some((enum_name, variants, _)) = map.remove(&type_id)
    {
        // Convert to static storage
        let enum_name_static: &'static str = Box::leak(enum_name.into_boxed_str());

        // Build static variant info array
        let variant_infos: Vec<EnumVariantInfo> = variants
            .into_iter()
            .map(|(name, param_count, param_types)| EnumVariantInfo {
                name: Box::leak(name.into_boxed_str()),
                param_count,
                param_types: Box::leak(param_types.into_boxed_slice()),
            })
            .collect();

        let variants_static: &'static [EnumVariantInfo] =
            Box::leak(variant_infos.into_boxed_slice());

        let enum_info = Box::leak(Box::new(EnumInfo {
            name: enum_name_static,
            variants: variants_static,
        }));

        let type_info = TypeInfo {
            name: enum_name_static,
            size: std::mem::size_of::<i64>(),
            align: std::mem::align_of::<i64>(),
            to_string: enum_to_string,
            enum_info: Some(enum_info),
            class_info: None,
        };

        register_type(TypeId(type_id), type_info);
        register_enum_name(enum_name_static, type_id);

        debug!(
            "Registered enum '{}' with {} variants at type_id {}",
            enum_name_static,
            variants_static.len(),
            type_id
        );
    }
}

/// toString implementation for enum types
/// Takes a pointer to (type_id: u32, discriminant: i64) tuple
unsafe extern "C" fn enum_to_string(value_ptr: *const u8) -> StringPtr {
    unsafe {
        // Enum values are stored as just the discriminant (i64)
        // We need to look up the type from context - for now return the discriminant as string
        let discriminant = *(value_ptr as *const i64);

        // For now, just format the discriminant - proper lookup requires type_id context
        // This will be improved when we have proper Dynamic boxing with type_id
        let s = format!("{}", discriminant);
        let leaked = Box::leak(s.into_boxed_str());
        StringPtr {
            ptr: leaked.as_ptr(),
            len: leaked.len(),
        }
    }
}

/// Get enum variant name as a HaxeString pointer
/// Get the discriminant index of an enum value.
/// For unboxed enums (is_boxed=0): value IS the discriminant, return directly.
/// For boxed enums (is_boxed!=0): value is a pointer, read i32 tag from offset 0.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_enum_get_index(value: i64, is_boxed: i32) -> i64 {
    if is_boxed == 0 {
        value
    } else {
        let ptr = value as *const u8;
        if ptr.is_null() {
            return -1;
        }
        unsafe { *(ptr as *const i32) as i64 }
    }
}

/// Get the name of an enum value.
/// For unboxed enums (is_boxed=0): value is the discriminant.
/// For boxed enums (is_boxed!=0): value is a pointer, read i32 tag from offset 0.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_enum_get_name(
    type_id: u32,
    value: i64,
    is_boxed: i32,
) -> *mut crate::haxe_string::HaxeString {
    let discriminant = if is_boxed == 0 {
        value
    } else {
        let ptr = value as *const u8;
        if ptr.is_null() {
            return std::ptr::null_mut();
        }
        unsafe { *(ptr as *const i32) as i64 }
    };
    haxe_enum_variant_name(type_id, discriminant)
}

/// Returns the variant name for the given type_id and discriminant
/// Returns null if not an enum or discriminant is out of range
#[unsafe(no_mangle)]
pub extern "C" fn haxe_enum_variant_name(
    type_id: u32,
    discriminant: i64,
) -> *mut crate::haxe_string::HaxeString {
    use crate::haxe_string::HaxeString;

    if let Some(name) = get_enum_variant_name(TypeId(type_id), discriminant) {
        // Create a HaxeString from the static variant name
        // cap=0 indicates static/borrowed string that shouldn't be freed
        let result = Box::new(HaxeString::from_parts(
            name.as_ptr() as *mut u8,
            name.len(),
            0,
        ));
        Box::into_raw(result)
    } else {
        std::ptr::null_mut()
    }
}

/// Get name of a boxed enum value (heap-allocated with tag at offset 0).
/// Reads the i32 tag from the struct, then looks up the variant name via RTTI.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_enum_get_name_boxed(
    type_id: u32,
    ptr: *const u8,
) -> *mut crate::haxe_string::HaxeString {
    if ptr.is_null() {
        return std::ptr::null_mut();
    }
    unsafe {
        let tag = *(ptr as *const i32) as i64;
        haxe_enum_variant_name(type_id, tag)
    }
}

/// Get parameters of an enum value as a HaxeArray.
/// For unboxed enums (is_boxed=0): returns empty array.
/// For boxed enums (is_boxed!=0): reads fields from heap struct and boxes them as Dynamic.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_enum_get_parameters(
    type_id: u32,
    value: i64,
    is_boxed: i32,
) -> *mut crate::haxe_array::HaxeArray {
    use crate::haxe_array::HaxeArray;
    use std::alloc::{Layout, alloc};

    // Allocate a HaxeArray on the heap
    let arr = unsafe {
        let layout = Layout::new::<HaxeArray>();
        let ptr = alloc(layout) as *mut HaxeArray;
        if ptr.is_null() {
            panic!("Failed to allocate HaxeArray for getParameters");
        }
        crate::haxe_array::haxe_array_new(ptr, 8); // elem_size=8 for i64/pointer elements
        (*ptr).flags = crate::haxe_array::HAXE_ARRAY_BOXED_ELEMS;
        ptr
    };

    if is_boxed == 0 {
        // Unboxed enum: no parameters, return empty array
        return arr;
    }

    // Boxed enum: value is a pointer to [tag:i32][pad:i32][field0:i64][field1:i64]...
    let ptr = value as *const u8;
    if ptr.is_null() {
        return arr;
    }

    unsafe {
        let tag = *(ptr as *const i32) as i64;
        if let Some(variant_info) = get_enum_variant_info(TypeId(type_id), tag) {
            for i in 0..variant_info.param_count {
                let field_ptr = ptr.add(8 + i * 8);
                let raw_val = *(field_ptr as *const i64);
                let nested = ENUM_PARAM_ENUMS
                    .read()
                    .unwrap()
                    .as_ref()
                    .and_then(|params| params.get(&(type_id, tag as usize, i)).copied());
                if let Some(nested) = nested {
                    let boxed = box_enum_slot(raw_val as u64, nested);
                    crate::haxe_array::haxe_array_push_i64(arr, boxed as i64);
                    continue;
                }
                if let Some(boxed) = boxed_enum_parameter(ptr, i) {
                    crate::haxe_array::haxe_array_push_i64(arr, boxed as i64);
                    continue;
                }
                let param_type = variant_info
                    .param_types
                    .get(i)
                    .copied()
                    .unwrap_or(ParamType::Dynamic);
                let boxed = box_class_field_as_dynamic(raw_val as u64, param_type);
                crate::haxe_array::haxe_array_push_i64(arr, boxed as i64);
            }
        }
    }

    arr
}

/// Walk the class hierarchy to check if actual_type_id is or extends expected_type_id.
pub(crate) fn type_id_matches_with_hierarchy(actual_type_id: i64, expected_type_id: i64) -> bool {
    if actual_type_id == expected_type_id {
        return true;
    }
    let registry = TYPE_REGISTRY.read().unwrap();
    if let Some(ref registry) = *registry {
        let mut current = TypeId(actual_type_id as u32);
        while let Some(type_info) = registry.get(&current) {
            if let Some(class_info) = &type_info.class_info {
                if let Some(parent_id) = class_info.super_type_id {
                    if parent_id as i64 == expected_type_id {
                        return true;
                    }
                    current = TypeId(parent_id);
                } else {
                    break;
                }
            } else {
                break;
            }
        }
    }
    false
}

fn class_implements_interface(class_type_id: u32, interface_type_id: u32) -> bool {
    let impl_guard = INTERFACE_IMPL_REGISTRY.read().unwrap();
    let Some(impl_registry) = impl_guard.as_ref() else {
        return false;
    };

    let type_guard = TYPE_REGISTRY.read().unwrap();
    let type_registry = type_guard.as_ref();

    let mut current = Some(class_type_id);
    while let Some(cid) = current {
        if impl_registry
            .get(&cid)
            .map(|set| set.contains(&interface_type_id))
            .unwrap_or(false)
        {
            return true;
        }

        current = type_registry
            .and_then(|r| r.get(&TypeId(cid)))
            .and_then(|info| info.class_info)
            .and_then(|class_info| class_info.super_type_id);
    }

    false
}

/// Exact `class implements interface` test for ids arriving as i64 from
/// generated code. Both sides now carry the same stable name-hash id, so the
/// match is exact: no id-space guessing. (This used to also try each id ±1000
/// to bridge a legacy `symbol_id + 1000` space. Those extra candidates could
/// only ever make a check succeed that should have failed — a wrong-type cast
/// — and are no longer reachable now that classes, interfaces and enums all
/// register under the name-hash id.)
fn class_implements_interface_id(class_type_id: i64, interface_type_id: i64) -> bool {
    if class_type_id <= 0 || interface_type_id <= 0 {
        return false;
    }
    class_implements_interface(class_type_id as u32, interface_type_id as u32)
}

/// Register that a class implements an interface.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_register_interface_impl(class_type_id: i64, interface_type_id: i64) {
    if class_type_id <= 0 || interface_type_id <= 0 {
        return;
    }
    let class_id = class_type_id as u32;
    let iface_id = interface_type_id as u32;
    let mut guard = INTERFACE_IMPL_REGISTRY.write().unwrap();
    let registry = guard.get_or_insert_with(HashMap::new);
    let set = registry.entry(class_id).or_default();
    set.insert(iface_id);
    drop(guard);
    // Empty interfaces still need a table so a cast can build their value.
    IFACE_VTABLE_REGISTRY
        .write()
        .unwrap()
        .get_or_insert_with(HashMap::new)
        .entry((class_id, iface_id))
        .or_default();
}

/// Per class, which instance fields hold a value this object OWNS: bit `i` set
/// means field `i` -- byte offset `(i + 1) * 8`, since slot 0 is `__type_id` --
/// holds the only pointer to a heap object that dies with its holder.
///
/// Kept apart from `ClassInfo` on purpose. `ClassInfo` is registered by a Rust
/// call from the compiler process, so an AOT-built binary has none of it; this
/// table is filled by `__vtable_init__`, which is emitted code and runs under
/// every backend. Hanging the mask off `ClassInfo` would make deep-free a
/// silent no-op in exactly the builds that ship.
static OWNED_FIELD_MASKS: RwLock<Option<HashMap<u32, u64>>> = RwLock::new(None);

/// Declare which of a class's fields own their referent.
///
/// The compiler proves this per field and defaults to NOT owned. That default
/// is the whole safety argument: freeing a field that is merely a REFERENCE
/// corrupts the heap, while declining to free one that is owned only leaks.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_register_owned_mask(class_type_id: i64, mask: i64) {
    if class_type_id <= 0 || mask == 0 {
        return;
    }
    let mut guard = OWNED_FIELD_MASKS.write().unwrap();
    guard
        .get_or_insert_with(HashMap::new)
        .insert(class_type_id as u32, mask as u64);
}

/// Release a class instance and everything it owns.
///
/// Walks the owned-field mask, releasing each owned child before the object
/// itself, so a tree is reclaimed from the leaves up.
///
/// There is deliberately NO visited set and no mark bit. Neither would make
/// this safe, because the danger is not revisiting a node: a field pointing at
/// a shared singleton is freed on FIRST visit, and no amount of cycle
/// detection catches that. Safety comes from the compiler only setting a bit
/// when it has proved the referent is unaliased, which also makes cycles
/// impossible -- a cycle needs two paths to some node, and the second one is
/// an alias. A visited set would also cost more than the free it guards: the
/// tree kernel allocates tens of millions of nodes.
///
/// Recursion depth follows the owned graph, which is the object's own depth --
/// a 2^16-node tree is 17 frames, not 65535.
///
/// # Safety
/// `ptr` must be a live class instance allocated by the compiler's object
/// allocator, with its `__type_id` header intact, and must not be reachable
/// from anywhere else.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn haxe_object_free_deep(ptr: *mut u8) {
    if ptr.is_null() {
        return;
    }
    let type_id = unsafe { *(ptr as *const i64) };
    let mask = if type_id > 0 {
        OWNED_FIELD_MASKS
            .read()
            .ok()
            .and_then(|g| g.as_ref().and_then(|m| m.get(&(type_id as u32)).copied()))
            .unwrap_or(0)
    } else {
        0
    };

    let mut bits = mask;
    while bits != 0 {
        let index = bits.trailing_zeros() as usize;
        bits &= bits - 1;
        // Field i sits at (i + 1) * 8; slot 0 is the type-id header.
        let slot = unsafe { ptr.add((index + 1) * 8) as *const i64 };
        let child = unsafe { *slot };
        if child != 0 {
            unsafe { haxe_object_free_deep(child as *mut u8) };
        }
    }

    crate::object_pool::rayzor_object_free(ptr);
}

/// Runtime type check for Dynamic/boxed values.
/// Checks if a boxed DynamicValue has the given type_id, walking the class hierarchy.
/// Used by `Std.is()` and `(expr is Type)` for Dynamic-typed values.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_std_is(value_ptr: *mut u8, expected_type_id: i64) -> bool {
    // A scalar word reads as a box on this stack frame.
    if let Some(mut word) = crate::erased_word::WordBox::of(value_ptr as *const u8) {
        return haxe_std_is(word.ptr(), expected_type_id);
    }
    if value_ptr.is_null() {
        return false;
    }
    let dynamic = unsafe { *(value_ptr as *const DynamicValue) };
    let actual_type_id = dynamic.type_id.0 as i64;
    if type_id_matches_with_hierarchy(actual_type_id, expected_type_id) {
        return true;
    }
    // An Int is a Float.
    if actual_type_id == TYPE_INT.0 as i64 && expected_type_id == TYPE_FLOAT.0 as i64 {
        return true;
    }
    if actual_type_id == TYPE_FLOAT.0 as i64 && expected_type_id == TYPE_INT.0 as i64 {
        let value = unsafe { *(dynamic.value_ptr as *const f64) };
        return value.is_finite()
            && value.fract() == 0.0
            && value >= i32::MIN as f64
            && value <= i32::MAX as f64;
    }
    class_implements_interface_id(actual_type_id, expected_type_id)
}

/// Runtime downcast for Dynamic/boxed values.
/// Returns the value pointer if the type matches (with hierarchy walking), null otherwise.
/// Used by `Std.downcast()`.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_std_downcast(value_ptr: *mut u8, expected_type_id: i64) -> *mut u8 {
    // A scalar word is no instance of a class.
    if value_ptr.is_null() || crate::erased_word::scalar_word(value_ptr).is_some() {
        return std::ptr::null_mut();
    }
    // Class tokens use stable IDs; boxed Array and String values use builtin tags.
    let expected_type_id = match expected_type_id as u32 {
        id if id == stable_class_type_id("Array") => TYPE_ARRAY.0 as i64,
        id if id == stable_class_type_id("String") => TYPE_STRING.0 as i64,
        _ => expected_type_id,
    };
    unsafe {
        // A Dynamic can hold a class instance itself (an erased slot's word)
        // rather than its reference box: the instance's header is its class
        // id, with no box mark beside it.
        let header = *(value_ptr as *const u32);
        if is_raw_class_instance(value_ptr) {
            return as_expected(header as i64, value_ptr, expected_type_id);
        }
        let dynamic = *(value_ptr as *const DynamicValue);
        as_expected(
            dynamic.type_id.0 as i64,
            dynamic.value_ptr,
            expected_type_id,
        )
    }
}

/// A downcast's value of type `actual` as the expected type holds it: the
/// instance itself for one of its classes, a fat pointer to it for an
/// interface its class implements, else null.
fn as_expected(actual: i64, instance: *mut u8, expected_type_id: i64) -> *mut u8 {
    if type_id_matches_with_hierarchy(actual, expected_type_id) {
        return haxe_iface_value(instance, expected_type_id as i32);
    }
    if is_raw_class_instance(instance) {
        return haxe_iface_fat_ptr_build(instance, expected_type_id as i32);
    }
    std::ptr::null_mut()
}

// ============================================================================
// Type API enum wrappers (accept boxed DynamicValue* from Haxe Type API)
// ============================================================================

/// Determine whether an enum's runtime representation is **boxed**
/// (heap-allocated `[tag:i32][pad:i32][fields...]`) or **unboxed**
/// (raw i64 discriminant).
///
/// Rayzor's MIR lowers enum constructors uniformly per enum: if any
/// variant carries parameters, ALL variants of that enum compile to
/// heap-allocated boxed values (so a pattern match on `Maybe.None`
/// vs `Maybe.Some(7)` has a consistent shape). Tag-only enums where
/// every variant has zero parameters can stay unboxed.
///
/// This helper inspects [`EnumInfo`] to make the same decision at
/// runtime, used by `Type.enumIndex` / `enumConstructor` /
/// `enumParameters` to dereference `value` correctly.
pub(crate) fn enum_is_boxed(type_id: u32) -> bool {
    let guard = TYPE_REGISTRY.read().unwrap();
    guard
        .as_ref()
        .and_then(|r| r.get(&TypeId(type_id)))
        .and_then(|ti| ti.enum_info)
        .map(|ei| ei.variants.iter().any(|v| v.param_count > 0))
        .unwrap_or(false)
}

/// Recover `(value, type_id)` for a Type-API enum call whose receiver was
/// statically `Dynamic`: the compiler has no enum type to inject, so it passes
/// `type_id == 0` and the boxed `DynamicValue*` as the value. Rewrites ONLY
/// when the box's own type_id resolves to a registered enum, so a genuine raw
/// discriminant is never misread as a pointer.
fn resolve_dynamic_enum(value: i64, type_id: i32) -> (i64, u32) {
    if type_id != 0 {
        if is_reference_box(value as *mut u8)
            && let Some(dynamic) = dynamic_box_at(value as *mut u8)
            && dynamic.type_id.0 == type_id as u32
        {
            return (dynamic.value_ptr as i64, type_id as u32);
        }
        return (value, type_id as u32);
    }
    if let Some(reflected_type) = ENUM_VALUE_TYPES
        .read()
        .unwrap()
        .as_ref()
        .and_then(|values| values.get(&(value as usize)).copied())
    {
        return (value, reflected_type);
    }
    let addr = value as usize;
    if addr < 0x1000 || (addr & 7) != 0 {
        return (value, 0);
    }
    let (boxed_type_id, boxed_value) = unsafe {
        let dynamic = *(value as *const DynamicValue);
        (dynamic.type_id.0, dynamic.value_ptr as i64)
    };
    let is_enum = TYPE_REGISTRY
        .read()
        .unwrap()
        .as_ref()
        .and_then(|r| r.get(&TypeId(boxed_type_id)))
        .map(|ti| ti.enum_info.is_some())
        .unwrap_or(false);
    if is_enum {
        (boxed_value, boxed_type_id)
    } else if let Some(type_id) = stamped_enum_cell_type(value) {
        (value, type_id)
    } else {
        (value, 0)
    }
}

/// Type.enumIndex(e:EnumValue):Int — get enum index.
///
/// The compiler injects `type_id` at the call site (matching the
/// existing convention for `enumConstructor` / `enumParameters`)
/// so the runtime can determine whether `value` is a raw
/// discriminant or a heap-pointer to a `[tag:i32, ...]` box.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_type_enum_index(value: i64, type_id: i32) -> i64 {
    let (value, type_id) = resolve_dynamic_enum(value, type_id);
    let is_boxed = if enum_is_boxed(type_id) { 1 } else { 0 };
    haxe_enum_get_index(value, is_boxed)
}

/// Type.enumConstructor(e:EnumValue):String — get constructor name.
/// Takes raw i64 value + type_id (injected by compiler).
#[unsafe(no_mangle)]
pub extern "C" fn haxe_type_enum_constructor(
    value: i64,
    type_id: i32,
) -> *mut crate::haxe_string::HaxeString {
    let (value, type_id) = resolve_dynamic_enum(value, type_id);
    let is_boxed = if enum_is_boxed(type_id) { 1 } else { 0 };
    haxe_enum_get_name(type_id, value, is_boxed)
}

/// Type.enumParameters(e:EnumValue):Array<Dynamic> — get parameters.
/// Takes raw i64 value + type_id (injected by compiler).
#[unsafe(no_mangle)]
pub extern "C" fn haxe_type_enum_parameters(
    value: i64,
    type_id: i32,
) -> *mut crate::haxe_array::HaxeArray {
    let (value, type_id) = resolve_dynamic_enum(value, type_id);
    let is_boxed = if enum_is_boxed(type_id) { 1 } else { 0 };
    haxe_enum_get_parameters(type_id, value, is_boxed)
}

/// Trace an enum value by type_id and discriminant
/// Prints the variant name if available, otherwise the discriminant
#[unsafe(no_mangle)]
pub extern "C" fn haxe_trace_enum(type_id: i64, discriminant: i64) {
    // A tag-only enum's null.
    if discriminant == NULL_INT {
        println!("null");
    } else if let Some(name) = get_enum_variant_name(TypeId(type_id as u32), discriminant) {
        println!("{}", name);
    } else {
        // Fallback to discriminant if enum not registered
        println!("{}", discriminant);
    }
}

/// The enum each enum-typed constructor argument holds, by enum id, variant
/// index and argument index: a tag-only enum's argument is a bare
/// discriminant, so only this names it.
type EnumParamEnums = HashMap<(u32, usize, usize), u32>;
static ENUM_PARAM_ENUMS: RwLock<Option<EnumParamEnums>> = RwLock::new(None);

/// Record the enums of `enum_id`'s constructor arguments, as
/// `(variant index, argument index, argument's enum id)`.
pub fn register_enum_param_enums(enum_id: u32, params: &[(usize, usize, u32)]) {
    let mut guard = ENUM_PARAM_ENUMS.write().unwrap();
    let map = guard.get_or_insert_with(HashMap::new);
    for &(variant, index, param_enum) in params {
        map.insert((enum_id, variant, index), param_enum);
    }
}

/// The constructor name an enum-typed argument holds when its enum is
/// tag-only: the slot is the discriminant, or a box of it.
fn enum_argument_name(
    enum_id: u32,
    variant: usize,
    index: usize,
    value: i64,
) -> Option<&'static str> {
    let param_enum = *ENUM_PARAM_ENUMS
        .read()
        .unwrap()
        .as_ref()?
        .get(&(enum_id, variant, index))?;
    if enum_is_boxed(param_enum) {
        return None;
    }
    let discriminant = match dynamic_box_at(value as *mut u8) {
        Some(d) if d.type_id.0 == param_enum => d.value_ptr as i64,
        _ => value,
    };
    get_enum_variant_name(TypeId(param_enum), discriminant)
}

/// `VariantName` or `VariantName(p1, p2)` for a heap enum value with the
/// layout `[tag:i32][pad:i32][field0:i64][field1:i64]...`.
fn format_enum_boxed(type_id: u32, ptr: *const u8) -> String {
    if ptr.is_null() {
        return "null".to_string();
    }
    let Some(_guard) = StringifyGuard::enter(ptr) else {
        return "<...>".to_string();
    };
    unsafe {
        let tag = *(ptr as *const i32);
        let Some(variant_info) = get_enum_variant_info(TypeId(type_id), tag as i64) else {
            return format!("<enum {}::{}>", type_id, tag);
        };
        let mut out = String::from(variant_info.name);
        if variant_info.param_count == 0 {
            return out;
        }
        out.push('(');
        for i in 0..variant_info.param_count {
            if i > 0 {
                out.push(',');
            }
            if let Some(boxed) = boxed_enum_parameter(ptr, i) {
                let text = haxe_std_string_ptr(boxed);
                match text.as_ref() {
                    Some(text) if !text.ptr.is_null() => {
                        let bytes = std::slice::from_raw_parts(text.ptr as *const u8, text.len);
                        out.push_str(&String::from_utf8_lossy(bytes));
                    }
                    _ => out.push_str("null"),
                }
                continue;
            }
            let field_ptr = ptr.add(8 + i * 8);
            let param_type = variant_info
                .param_types
                .get(i)
                .copied()
                .unwrap_or(ParamType::Int);
            match param_type {
                // An enum argument with payloads is a stamped cell.
                ParamType::Int | ParamType::Dynamic => {
                    let val = *(field_ptr as *const i64);
                    match stamped_enum_cell_type(val) {
                        Some(nested) => out.push_str(&format_enum_boxed(nested, val as *const u8)),
                        None => match enum_argument_name(type_id, tag as usize, i, val) {
                            Some(name) => out.push_str(name),
                            None => out.push_str(&val.to_string()),
                        },
                    }
                }
                ParamType::NullInt => {
                    let val = *(field_ptr as *const i64);
                    if val == NULL_INT {
                        out.push_str("null");
                    } else {
                        out.push_str(&(val as i32).to_string());
                    }
                }
                ParamType::Boxed => {
                    let val = *(field_ptr as *const i64);
                    let text = if val == 0 {
                        std::ptr::null_mut()
                    } else {
                        haxe_std_string_ptr(val as *mut u8)
                    };
                    match text.as_ref() {
                        Some(text) if !text.ptr.is_null() => {
                            let bytes = std::slice::from_raw_parts(text.ptr as *const u8, text.len);
                            out.push_str(&String::from_utf8_lossy(bytes));
                        }
                        _ => out.push_str("null"),
                    }
                }
                ParamType::Float => out.push_str(&(*(field_ptr as *const f64)).to_string()),
                ParamType::Bool => out.push_str(&(*(field_ptr as *const i64) != 0).to_string()),
                ParamType::String => {
                    let str_ptr = *(field_ptr as *const *const crate::haxe_string::HaxeString);
                    if str_ptr.is_null() {
                        out.push_str("null");
                    } else {
                        let haxe_str = &*str_ptr;
                        let bytes =
                            std::slice::from_raw_parts(haxe_str.ptr as *const u8, haxe_str.len);
                        match std::str::from_utf8(bytes) {
                            Ok(s) => out.push_str(s),
                            Err(_) => out.push_str("<invalid utf8>"),
                        }
                    }
                }
                ParamType::Object | ParamType::Array | ParamType::Anon => {
                    let val = *(field_ptr as *const i64);
                    out.push_str(&format!("<object@0x{:x}>", val));
                }
                // A word prints as the Dynamic it opens into.
                ParamType::Word => {
                    let val = *(field_ptr as *const u64);
                    let text = haxe_std_string_ptr(crate::erased_word::haxe_word_to_dynamic(val));
                    if !text.is_null() {
                        let text = &*text;
                        let bytes = std::slice::from_raw_parts(text.ptr as *const u8, text.len);
                        out.push_str(&String::from_utf8_lossy(bytes));
                    }
                }
            }
        }
        out.push(')');
        out
    }
}

/// Trace a boxed enum value (heap-allocated with parameters)
/// Memory layout: [tag:i32][pad:i32][field0:i64][field1:i64]...
/// Prints "VariantName(param1, param2, ...)" format
#[unsafe(no_mangle)]
pub extern "C" fn haxe_trace_enum_boxed(type_id: u32, ptr: *const u8) {
    println!("{}", format_enum_boxed(type_id, ptr));
}

/// `Std.string` of a heap enum value, as a HaxeString.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_enum_to_string_boxed(type_id: u32, ptr: *const u8) -> *mut u8 {
    unsafe { alloc_haxe_string(&format_enum_boxed(type_id, ptr)) }
}

/// `Std.string` of an `Array<E>` whose elements are values of enum `type_id`:
/// heap values when `boxed`, discriminants otherwise.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_to_string_enum(
    arr: *const crate::haxe_array::HaxeArray,
    type_id: u32,
    boxed: bool,
) -> *mut u8 {
    let mut out = String::from("[");
    if !arr.is_null() {
        unsafe {
            let arr = &*arr;
            let data = arr.ptr as *const i64;
            for i in 0..arr.len {
                if i > 0 {
                    out.push(',');
                }
                let slot = *data.add(i);
                if boxed {
                    out.push_str(&format_enum_boxed(type_id, slot as *const u8));
                } else {
                    match get_enum_variant_name(TypeId(type_id), slot) {
                        Some(name) => out.push_str(name),
                        None if slot == NULL_INT => out.push_str("null"),
                        None => out.push_str(&slot.to_string()),
                    }
                }
            }
        }
    }
    out.push(']');
    unsafe { alloc_haxe_string(&out) }
}

/// `Std.string` of a plain enum value (a discriminant), as a HaxeString.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_enum_to_string(type_id: i64, discriminant: i64) -> *mut u8 {
    let text = match get_enum_variant_name(TypeId(type_id as u32), discriminant) {
        Some(name) => name.to_string(),
        None if discriminant == NULL_INT => "null".to_string(),
        None => discriminant.to_string(),
    };
    unsafe { alloc_haxe_string(&text) }
}

/// Trace a boxed enum value with explicit param types from type inference.
/// Called when the compiler knows the concrete types at the call site (e.g. Result<Int, String>).
/// param_types_ptr: pointer to array of ParamType (u8) values, one per variant field.
/// param_count: number of entries in param_types_ptr.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_trace_enum_boxed_typed(
    type_id: u32,
    ptr: *const u8,
    param_types_ptr: *const u8,
    param_count: usize,
) {
    if ptr.is_null() {
        println!("null");
        return;
    }

    unsafe {
        let tag = *(ptr as *const i32);

        // Look up variant name from RTTI (we still need the name)
        let variant_info = get_enum_variant_info(TypeId(type_id), tag as i64);
        let variant_name = variant_info
            .as_ref()
            .map(|info| info.name.to_string())
            .unwrap_or_else(|| format!("variant{}", tag));
        // The caller describes the enum's widest constructor; this one may
        // carry fewer parameters.
        let param_count = variant_info
            .as_ref()
            .map_or(param_count, |info| param_count.min(info.param_count));

        // Build param types from the caller-provided array
        let caller_types: Vec<ParamType> = if param_types_ptr.is_null() || param_count == 0 {
            Vec::new()
        } else {
            let types_slice = std::slice::from_raw_parts(param_types_ptr, param_count);
            types_slice
                .iter()
                .map(|&t| match t {
                    0 => ParamType::Int,
                    1 => ParamType::Float,
                    2 => ParamType::Bool,
                    3 => ParamType::String,
                    5 => ParamType::Dynamic,
                    10 => ParamType::Word,
                    _ => ParamType::Object,
                })
                .collect()
        };

        if caller_types.is_empty() {
            println!("{}", variant_name);
        } else {
            print!("{}(", variant_name);
            for (i, &param_type) in caller_types.iter().enumerate() {
                if i > 0 {
                    print!(", ");
                }
                let field_ptr = ptr.add(8 + i * 8);

                match param_type {
                    ParamType::Int => {
                        let val = *(field_ptr as *const i64);
                        print!("{}", val);
                    }
                    ParamType::NullInt => {
                        let val = *(field_ptr as *const i64);
                        if val == NULL_INT {
                            print!("null");
                        } else {
                            print!("{}", val as i32);
                        }
                    }
                    ParamType::Float => {
                        let val = *(field_ptr as *const f64);
                        print!("{}", val);
                    }
                    ParamType::Bool => {
                        let val = *(field_ptr as *const i64) != 0;
                        print!("{}", val);
                    }
                    ParamType::String => {
                        let str_ptr = *(field_ptr as *const *const crate::haxe_string::HaxeString);
                        if str_ptr.is_null() {
                            print!("null");
                        } else {
                            let haxe_str = &*str_ptr;
                            let bytes =
                                std::slice::from_raw_parts(haxe_str.ptr as *const u8, haxe_str.len);
                            match std::str::from_utf8(bytes) {
                                Ok(s) => print!("\"{}\"", s),
                                Err(_) => print!("<invalid utf8>"),
                            }
                        }
                    }
                    ParamType::Object
                    | ParamType::Dynamic
                    | ParamType::Array
                    | ParamType::Anon
                    | ParamType::Boxed => {
                        let val = *(field_ptr as *const i64);
                        print!("{}", val);
                    }
                    ParamType::Word => {
                        let val = *(field_ptr as *const u64);
                        let text =
                            haxe_std_string_ptr(crate::erased_word::haxe_word_to_dynamic(val));
                        if !text.is_null() {
                            let text = &*text;
                            let bytes = std::slice::from_raw_parts(text.ptr as *const u8, text.len);
                            print!("{}", String::from_utf8_lossy(bytes));
                        }
                    }
                }
            }
            println!(")");
        }
    }
}

// ============================================================================
// toString implementations for primitive types
// ============================================================================

unsafe extern "C" fn void_to_string(_value_ptr: *const u8) -> StringPtr {
    let s = "void";
    StringPtr {
        ptr: s.as_ptr(),
        len: s.len(),
    }
}

unsafe extern "C" fn null_to_string(_value_ptr: *const u8) -> StringPtr {
    let s = "null";
    StringPtr {
        ptr: s.as_ptr(),
        len: s.len(),
    }
}

unsafe extern "C" fn bool_to_string(value_ptr: *const u8) -> StringPtr {
    unsafe {
        let value = *(value_ptr as *const bool);
        let s = if value { "true" } else { "false" };
        StringPtr {
            ptr: s.as_ptr(),
            len: s.len(),
        }
    }
}

unsafe extern "C" fn int_to_string(value_ptr: *const u8) -> StringPtr {
    unsafe {
        let value = *(value_ptr as *const i64);
        let s = value.to_string();
        // UNSAFE: Leaking memory! Need proper string management
        // TODO: Use a string pool or return owned strings
        let s_static = Box::leak(s.into_boxed_str());
        StringPtr {
            ptr: s_static.as_ptr(),
            len: s_static.len(),
        }
    }
}

unsafe extern "C" fn float_to_string(value_ptr: *const u8) -> StringPtr {
    unsafe {
        let value = *(value_ptr as *const f64);
        let s = value.to_string();
        // UNSAFE: Leaking memory! Need proper string management
        let s_static = Box::leak(s.into_boxed_str());
        StringPtr {
            ptr: s_static.as_ptr(),
            len: s_static.len(),
        }
    }
}

unsafe extern "C" fn string_to_string(value_ptr: *const u8) -> StringPtr {
    unsafe {
        // String is already a StringPtr, just return it
        *(value_ptr as *const StringPtr)
    }
}

unsafe extern "C" fn function_to_string(_value_ptr: *const u8) -> StringPtr {
    let s = "<function>";
    StringPtr {
        ptr: s.as_ptr(),
        len: s.len(),
    }
}

unsafe extern "C" fn anon_object_to_string(value_ptr: *const u8) -> StringPtr {
    // A structural type can be given any reference; only a handle from
    // `rayzor_anon_new` is an object whose fields can be listed.
    if !crate::anon_object::is_anon_handle(value_ptr as *mut u8) {
        let text = match crate::iter_handle::handle_array_source(value_ptr as *mut u8) {
            Some((array, true)) => haxe_std_string_ptr(array),
            Some((array, false)) => crate::haxe_array::haxe_array_to_string(
                array as *const crate::haxe_array::HaxeArray,
            ),
            None => haxe_std_string_ptr(value_ptr as *mut u8),
        };
        return unsafe {
            StringPtr {
                ptr: (*text).ptr,
                len: (*text).len,
            }
        };
    }
    let Some(_guard) = StringifyGuard::enter(value_ptr) else {
        return StringPtr {
            ptr: b"<...>".as_ptr(),
            len: 5,
        };
    };
    unsafe {
        // A structure with a `toString` function prints as what it returns.
        let name = "toString";
        let method = crate::anon_object::rayzor_anon_get_field(
            value_ptr as *mut u8,
            name.as_ptr(),
            name.len() as u32,
        );
        if dynamic_value_if_boxed(method).is_some_and(|d| d.type_id == TYPE_FUNCTION) {
            let result =
                crate::closure_entries::haxe_call_method_dynamic(method, std::ptr::null_mut());
            let hs = haxe_std_string_ptr(result);
            if !hs.is_null() {
                return StringPtr {
                    ptr: (*hs).ptr,
                    len: (*hs).len,
                };
            }
        }
        // value_ptr is an anon object handle — stringify it
        let mut buf = String::from("{object}");
        // Try to list fields
        let fields_arr = crate::anon_object::rayzor_anon_fields(value_ptr as *mut u8);
        if !fields_arr.is_null() {
            let arr = &*(fields_arr as *const crate::haxe_array::HaxeArray);
            if arr.len == 0 {
                buf = String::from("{}");
            } else {
                buf.clear();
                buf.push('{');
                for i in 0..arr.len {
                    let name_hs_ptr = *(arr.ptr.add(i * 8) as *const *mut u8);
                    if !name_hs_ptr.is_null() {
                        let name_hs = &*(name_hs_ptr as *const crate::haxe_string::HaxeString);
                        if !name_hs.ptr.is_null() && name_hs.len > 0 {
                            if i > 0 {
                                buf.push_str(", ");
                            }
                            let name = std::str::from_utf8(std::slice::from_raw_parts(
                                name_hs.ptr,
                                name_hs.len,
                            ))
                            .unwrap_or("?");
                            buf.push_str(name);
                            buf.push_str(": ");
                            // Get field value and stringify
                            let val = crate::anon_object::rayzor_anon_get_field(
                                value_ptr as *mut u8,
                                name_hs.ptr,
                                name_hs.len as u32,
                            );
                            if val.is_null() {
                                buf.push_str("null");
                            } else {
                                let hs = haxe_std_string_ptr(val);
                                if !hs.is_null() {
                                    let h = &*hs;
                                    if !h.ptr.is_null() && h.len > 0 {
                                        let s = std::str::from_utf8(std::slice::from_raw_parts(
                                            h.ptr, h.len,
                                        ))
                                        .unwrap_or("?");
                                        buf.push_str(s);
                                    } else {
                                        buf.push_str("null");
                                    }
                                } else {
                                    buf.push_str("null");
                                }
                            }
                        }
                    }
                }
                buf.push('}');
            }
        }
        let s_static = Box::leak(buf.into_boxed_str());
        StringPtr {
            ptr: s_static.as_ptr(),
            len: s_static.len(),
        }
    }
}

unsafe extern "C" fn array_to_string(value_ptr: *const u8) -> StringPtr {
    array_to_string_with_layout(value_ptr, 0)
}

fn array_to_string_with_layout(value_ptr: *const u8, layout: u64) -> StringPtr {
    if value_ptr.is_null() {
        let s = "null";
        return StringPtr {
            ptr: s.as_ptr(),
            len: s.len(),
        };
    }
    let s_static = Box::leak(array_text_with_layout(value_ptr, layout).into_boxed_str());
    StringPtr {
        ptr: s_static.as_ptr(),
        len: s_static.len(),
    }
}

/// `Std.string` of an array whose slots `layout` describes, as a HaxeString.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_to_string_layout(arr: *const u8, layout: u64) -> *mut u8 {
    unsafe { alloc_haxe_string(&array_text_with_layout(arr, layout)) }
}

/// `[e0,e1,...]` for a HaxeArray whose slots `layout` describes.
fn array_text_with_layout(value_ptr: *const u8, layout: u64) -> String {
    if value_ptr.is_null() {
        return "null".to_string();
    }
    let Some(_guard) = StringifyGuard::enter(value_ptr) else {
        return "<...>".to_string();
    };
    unsafe {
        let arr = &*(value_ptr as *const crate::haxe_array::HaxeArray);
        let mut buf = String::from("[");
        for i in 0..arr.len {
            if i > 0 {
                buf.push(',');
            }
            let slot = *(arr.ptr.add(i * 8) as *const u64);
            let elem = crate::haxe_array::box_erased_array_slot(slot, layout);
            if elem.is_null() {
                buf.push_str("null");
            } else {
                let hs = haxe_std_string_ptr(elem);
                if !hs.is_null() {
                    let h = &*hs;
                    if !h.ptr.is_null() {
                        if let Ok(s) = std::str::from_utf8(std::slice::from_raw_parts(h.ptr, h.len))
                        {
                            buf.push_str(s);
                        } else {
                            buf.push('?');
                        }
                    } else {
                        buf.push_str("null");
                    }
                } else {
                    buf.push_str("null");
                }
            }
        }
        buf.push(']');
        buf
    }
}

// ============================================================================
// Boxing functions: Convert concrete values to Dynamic
// ============================================================================

/// Box an Int as Dynamic
#[unsafe(no_mangle)]
pub extern "C" fn haxe_box_int(value: i64) -> DynamicValue {
    unsafe {
        let ptr = libc::malloc(std::mem::size_of::<i64>()) as *mut i64;
        *ptr = value;
        DynamicValue {
            pad: 0,
            type_id: TYPE_INT,
            value_ptr: ptr as *mut u8,
        }
    }
}

/// Box a Float as Dynamic
#[unsafe(no_mangle)]
pub extern "C" fn haxe_box_float(value: f64) -> DynamicValue {
    unsafe {
        let ptr = libc::malloc(std::mem::size_of::<f64>()) as *mut f64;
        *ptr = value;
        DynamicValue {
            pad: 0,
            type_id: TYPE_FLOAT,
            value_ptr: ptr as *mut u8,
        }
    }
}

/// Box a Bool as Dynamic
#[unsafe(no_mangle)]
pub extern "C" fn haxe_box_bool(value: bool) -> DynamicValue {
    unsafe {
        let ptr = libc::malloc(std::mem::size_of::<bool>()) as *mut bool;
        *ptr = value;
        DynamicValue {
            pad: 0,
            type_id: TYPE_BOOL,
            value_ptr: ptr as *mut u8,
        }
    }
}

/// Box a String as Dynamic
#[unsafe(no_mangle)]
pub extern "C" fn haxe_box_string(str_ptr: *const u8, len: usize) -> DynamicValue {
    unsafe {
        // The payload is a `HaxeString`, which is what unboxing a String reads;
        // cap 0 borrows the bytes.
        use crate::haxe_string::HaxeString;
        let ptr = libc::malloc(std::mem::size_of::<HaxeString>()) as *mut HaxeString;
        ptr.write(HaxeString::from_parts(str_ptr as *mut u8, len, 0));
        DynamicValue {
            pad: 0,
            type_id: TYPE_STRING,
            value_ptr: ptr as *mut u8,
        }
    }
}

/// Box null as Dynamic
#[unsafe(no_mangle)]
pub extern "C" fn haxe_box_null() -> DynamicValue {
    DynamicValue {
        pad: 0,
        type_id: TYPE_NULL,
        value_ptr: std::ptr::null_mut(),
    }
}

// ============================================================================
// Unboxing functions: Extract concrete values from Dynamic
// ============================================================================

/// Unbox a Dynamic as Int (handles Float→Int truncation, returns 0 for other types)
#[unsafe(no_mangle)]
pub extern "C" fn haxe_unbox_int(dynamic: DynamicValue) -> i64 {
    if dynamic.type_id == TYPE_INT {
        unsafe { *(dynamic.value_ptr as *const i64) }
    } else if dynamic.type_id.0 == stable_class_type_id("haxe.___Int64") {
        unsafe { int64_from_object(dynamic.value_ptr) }
    } else if dynamic.type_id == TYPE_FLOAT {
        unsafe { *(dynamic.value_ptr as *const f64) as i64 }
    } else if dynamic.type_id == TYPE_BOOL {
        unsafe {
            if *(dynamic.value_ptr as *const bool) {
                1
            } else {
                0
            }
        }
    } else {
        // An enum lowers to I64, so an erased T reads its box back here.
        enum_box_slot(&dynamic).unwrap_or(0)
    }
}

/// Unbox a Dynamic as Float (handles Int→Float promotion, returns 0.0 for other types)
#[unsafe(no_mangle)]
pub extern "C" fn haxe_unbox_float(dynamic: DynamicValue) -> f64 {
    if dynamic.type_id == TYPE_FLOAT {
        unsafe { *(dynamic.value_ptr as *const f64) }
    } else if dynamic.type_id == TYPE_INT {
        unsafe { *(dynamic.value_ptr as *const i64) as f64 }
    } else if dynamic.type_id == TYPE_BOOL {
        unsafe {
            if *(dynamic.value_ptr as *const bool) {
                1.0
            } else {
                0.0
            }
        }
    } else {
        0.0
    }
}

/// Unbox a Dynamic as Bool (returns false if wrong type)
#[unsafe(no_mangle)]
pub extern "C" fn haxe_unbox_bool(dynamic: DynamicValue) -> bool {
    if dynamic.type_id == TYPE_BOOL {
        unsafe { *(dynamic.value_ptr as *const bool) }
    } else {
        false
    }
}

/// Unbox a Dynamic as String (returns empty string if wrong type)
#[unsafe(no_mangle)]
pub extern "C" fn haxe_unbox_string(dynamic: DynamicValue) -> StringPtr {
    if dynamic.type_id == TYPE_STRING {
        unsafe { *(dynamic.value_ptr as *const StringPtr) }
    } else {
        StringPtr {
            ptr: std::ptr::null(),
            len: 0,
        }
    }
}

// ============================================================================
// Std.string() implementation with runtime type dispatch
// ============================================================================

/// Convert a Dynamic value to String using runtime type dispatch
///
/// This is the implementation of Std.string(Dynamic)
#[unsafe(no_mangle)]
pub extern "C" fn haxe_std_string(dynamic: DynamicValue) -> StringPtr {
    // Handle null specially
    if dynamic.type_id == TYPE_NULL || dynamic.value_ptr.is_null() {
        return unsafe { null_to_string(std::ptr::null()) };
    }
    if dynamic.type_id.0 == stable_class_type_id("haxe.___Int64") {
        let value = unsafe { int64_from_object(dynamic.value_ptr) };
        return unsafe { int_to_string((&value as *const i64).cast()) };
    }

    // Look up type info and call toString
    if let Some(type_info) = get_type_info(dynamic.type_id) {
        unsafe { (type_info.to_string)(dynamic.value_ptr) }
    } else {
        // Unknown type, return type name or error
        let s = format!("<unknown type {}>", dynamic.type_id.0);
        let s_static = Box::leak(s.into_boxed_str());
        StringPtr {
            ptr: s_static.as_ptr(),
            len: s_static.len(),
        }
    }
}

/// Convert a Dynamic value to HaxeString pointer using runtime type dispatch
///
/// This is the pointer-returning version of Std.string(Dynamic)
/// Returns *mut HaxeString for proper ABI compatibility
#[unsafe(no_mangle)]
pub extern "C" fn haxe_std_string_ptr(dynamic_ptr: *mut u8) -> *mut crate::haxe_string::HaxeString {
    // A scalar word reads as a box on this stack frame.
    if let Some(mut word) = crate::erased_word::WordBox::of(dynamic_ptr as *const u8) {
        return haxe_std_string_ptr(word.ptr());
    }
    use crate::haxe_string::HaxeString;

    if dynamic_ptr.is_null() {
        // Return "null" for null pointer
        let s = "null";
        return Box::into_raw(Box::new(HaxeString::from_parts(
            s.as_ptr() as *mut u8,
            s.len(),
            0,
        )));
    }

    if let Some(type_id) = ENUM_VALUE_TYPES
        .read()
        .unwrap()
        .as_ref()
        .and_then(|values| values.get(&(dynamic_ptr as usize)).copied())
    {
        return haxe_enum_to_string_boxed(type_id, dynamic_ptr) as *mut HaxeString;
    }
    // A payload enum's cell names its enum in its pad word; read as a box, its
    // variant index would pass for a builtin tag.
    if let Some(type_id) = stamped_enum_cell_type(dynamic_ptr as i64) {
        return haxe_enum_to_string_boxed(type_id, dynamic_ptr) as *mut HaxeString;
    }

    // A raw anonymous-object handle prints as the structure it is.
    if crate::anon_object::is_anon_handle(dynamic_ptr) {
        return haxe_std_string_ptr(haxe_box_reference_ptr(
            dynamic_ptr,
            crate::anon_object::TYPE_ANON_OBJECT.0,
        ));
    }
    // A Dynamic slot holding an erased primitive carries the VALUE, not a box:
    // an array element, an iterator yield, a `Map.get` result. Reading one as a
    // pointer is what faulted on the element's own bits, so validate the
    // address first and stringify a non-box as the integer it is.
    let Some(dynamic) = dynamic_box_at(dynamic_ptr) else {
        return crate::haxe_sys::haxe_string_from_int(dynamic_ptr as usize as i64);
    };
    // A raw class instance is itself: read as a box, an instance with no
    // fields would be a class box holding null.
    if is_raw_class_instance(dynamic_ptr) {
        return class_instance_to_string(dynamic.type_id.0, dynamic_ptr);
    }
    if let Some(object) = interface_value_object(dynamic_ptr) {
        return haxe_std_string_ptr(object);
    }

    // An `Iterable` built over an array prints as that array.
    if let Some((array, boxed)) = crate::iter_handle::handle_array_source(dynamic_ptr) {
        return if boxed {
            haxe_std_string_ptr(array)
        } else {
            crate::haxe_array::haxe_array_to_string(array as *const crate::haxe_array::HaxeArray)
        };
    }

    // An enum in a box: a tag-only one carries its discriminant, one with
    // parameters a pointer to its cell.
    let is_enum = TYPE_REGISTRY
        .read()
        .unwrap()
        .as_ref()
        .and_then(|r| r.get(&dynamic.type_id))
        .is_some_and(|ti| ti.enum_info.is_some());
    if is_enum {
        let tid = dynamic.type_id.0;
        let text = if enum_is_boxed(tid) {
            (!dynamic.value_ptr.is_null()).then(|| format_enum_boxed(tid, dynamic.value_ptr))
        } else {
            get_enum_variant_name(dynamic.type_id, dynamic.value_ptr as i64).map(str::to_string)
        };
        if let Some(text) = text {
            let leaked = Box::leak(text.into_boxed_str());
            return Box::into_raw(Box::new(HaxeString::from_parts(
                leaked.as_ptr() as *mut u8,
                leaked.len(),
                0,
            )));
        }
    }

    unsafe {
        // Handle null type
        if dynamic.type_id == TYPE_NULL || dynamic.value_ptr.is_null() {
            let s = "null";
            return Box::into_raw(Box::new(HaxeString::from_parts(
                s.as_ptr() as *mut u8,
                s.len(),
                0,
            )));
        }

        // Look up type info and call toString, then convert to HaxeString
        if let Some(type_info) = get_type_info(dynamic.type_id) {
            if type_info.class_info.is_some() {
                return class_instance_to_string(dynamic.type_id.0, dynamic.value_ptr);
            }
            let str_ptr = if dynamic.type_id == TYPE_ARRAY {
                array_to_string_with_layout(
                    dynamic.value_ptr,
                    boxed_array_slot_layout(dynamic_ptr).unwrap_or(0),
                )
            } else {
                (type_info.to_string)(dynamic.value_ptr)
            };
            // Convert StringPtr to HaxeString (adding cap=0)
            // cap=0: StringPtr strings are either static or leaked
            Box::into_raw(Box::new(HaxeString::from_parts(
                str_ptr.ptr as *mut u8,
                str_ptr.len,
                0,
            )))
        } else {
            // type_id not recognized — this pointer may be a raw HaxeArray*, not a DynamicValue*.
            // When the compiler passes Array pointers through Std.string(), they arrive unboxed.
            // Detect by checking if the fourth field (elem_size) is a typical element size (1, 2, 4, 8).
            let maybe_array = &*(dynamic_ptr as *const crate::haxe_array::HaxeArray);
            if (maybe_array.elem_size == 4 || maybe_array.elem_size == 8)
                && maybe_array.cap >= maybe_array.len
                && maybe_array.len < 100_000_000
            // sanity: not garbage
            {
                return crate::haxe_array::haxe_array_to_string(
                    dynamic_ptr as *const crate::haxe_array::HaxeArray,
                );
            }

            // Truly unknown type
            let s = format!("<unknown type {}>", dynamic.type_id.0);
            let bytes = s.into_bytes();
            let len = bytes.len();
            let cap = bytes.capacity();
            let ptr = bytes.as_ptr() as *mut u8;
            std::mem::forget(bytes);
            Box::into_raw(Box::new(HaxeString::from_parts(ptr, len, cap)))
        }
    }
}

/// Free a Dynamic value
#[unsafe(no_mangle)]
pub extern "C" fn haxe_free_dynamic(dynamic: DynamicValue) {
    if !dynamic.value_ptr.is_null() {
        // The boxed value may be a compiler-allocated object, which now comes
        // from the pool; `rayzor_object_free` routes anything else to libc.
        crate::object_pool::rayzor_object_free(dynamic.value_ptr);
    }
}

// ============================================================================
// Std class functions
// ============================================================================

/// Convert a Float to an Int, rounded towards 0
/// Implements Std.int(x:Float):Int
#[unsafe(no_mangle)]
pub extern "C" fn haxe_std_int(x: f64) -> i64 {
    // Truncate towards zero (same as casting in Rust)
    // Handle special cases
    if x.is_nan() {
        return 0;
    }
    if x.is_infinite() {
        if x.is_sign_positive() {
            return i64::MAX;
        } else {
            return i64::MIN;
        }
    }
    x.trunc() as i64
}

/// Whether a `Null<T>` box holds null. A BOX's address is never zero, so
/// comparing the pointer answers false for a boxed null; only its tag says.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_dynamic_is_null(ptr: *mut u8) -> bool {
    if ptr.is_null() {
        return true;
    }
    // An enum box's payload 0 is its first constructor, not null.
    match dynamic_value_if_boxed(ptr) {
        Some(d) => d.type_id == TYPE_NULL || (d.value_ptr.is_null() && enum_box_slot(&d).is_none()),
        None => false,
    }
}

/// An unboxed `Null<Int>`: the Int sign-extended to 64 bits, and null this
/// value, which lies outside the i32 range and truncates to 0.
pub const NULL_INT: i64 = 1 << 32;

/// The null of a type parameter's value by its binding's tag: `NULL_INT`
/// for a `Null<Int>` or a tag-only enum, whose slots hold the raw value,
/// else 0.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_generic_null(type_tag: i32) -> i64 {
    if crate::erased_word::element_tag(type_tag) == ValueTag::NullInt as i32 {
        NULL_INT
    } else {
        0
    }
}

/// A `Null<T>` read as its `T` in a generic body, by the binding's tag: a
/// scalar opens from its word or box, a `Null<Int>` or tag-only enum from its
/// view (null is `NULL_INT`), and a reference is itself.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_generic_from_nullable(value: *mut u8, type_tag: i32) -> i64 {
    match ValueTag::from_i32(crate::erased_word::element_tag(type_tag)) {
        Some(ValueTag::NullInt) => haxe_null_int_from_dynamic(value),
        // A word or box opens; a raw Int is itself.
        Some(ValueTag::Int) => haxe_coerce_dynamic_to_int(value) as i32 as i64,
        Some(ValueTag::Float) if !value.is_null() => haxe_unbox_float_ptr(value).to_bits() as i64,
        // A Bool binding's word is 6 or 7, and a raw Bool 0 or 1; neither is
        // a box.
        Some(ValueTag::Bool)
            if crate::erased_word::kind(value as u64) == crate::erased_word::WordKind::Bool =>
        {
            i64::from(crate::erased_word::haxe_word_to_bool(value as u64))
        }
        Some(ValueTag::Bool) if (value as usize) < 0x1000 => i64::from(!value.is_null()),
        Some(ValueTag::Bool) => i64::from(haxe_unbox_bool_ptr(value)),
        Some(ValueTag::Float) => 0,
        _ => value as i64,
    }
}

/// Generic metadata naming a tag-only enum: this code, the enum's runtime id
/// in the bits above it.
pub const TAG_ENUM_METADATA: u64 = 11;

/// A `Null<Int>` bound for a Dynamic slot: null for null, else an Int box.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_null_int_to_dynamic(value: i64) -> *mut u8 {
    if value == NULL_INT {
        return std::ptr::null_mut();
    }
    haxe_box_int_ptr(value as i32 as i64)
}

/// A Dynamic read as an unboxed `Null<Int>`: null or a null box is
/// `NULL_INT`, a box gives its number as an Int, and a raw scalar in the
/// pointer slot keeps its low 32 bits. An erased slot read out of an
/// `Array<Null<Int>>` may hold `NULL_INT` itself, which is never a box.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_null_int_from_dynamic(ptr: *mut u8) -> i64 {
    if ptr as usize as u64 == NULL_INT as u64 || haxe_dynamic_is_null(ptr) {
        return NULL_INT;
    }
    match dynamic_value_if_boxed(ptr) {
        Some(d) => haxe_unbox_int(d) as i32 as i64,
        None => ptr as usize as i32 as i64,
    }
}

/// An erased slot read as an unboxed `Null<Int>`: `NULL_INT` is null, a
/// value in the i32 range is that Int (0 included), anything else a box.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_null_int_from_slot(bits: i64) -> i64 {
    if bits == NULL_INT || i32::try_from(bits).is_ok() {
        return bits;
    }
    haxe_null_int_from_dynamic(bits as usize as *mut u8)
}

/// A Dynamic read as a condition: null and a false or zero box are false,
/// any other box or raw non-zero value is true.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_dynamic_truthy(ptr: *mut u8) -> bool {
    // A scalar word reads as a box on this stack frame.
    if let Some(mut word) = crate::erased_word::WordBox::of(ptr as *const u8) {
        return haxe_dynamic_truthy(word.ptr());
    }
    if ptr.is_null() {
        return false;
    }
    match dynamic_value_if_boxed(ptr) {
        Some(d) if d.type_id == TYPE_NULL => false,
        Some(d) if d.type_id == TYPE_BOOL => haxe_unbox_bool(d),
        Some(d) if d.type_id == TYPE_INT => haxe_unbox_int(d) != 0,
        Some(_) => true,
        None => true,
    }
}

/// Parse a String to an Int
/// Implements Std.parseInt(x:String):Null<Int>
/// Returns the parsed value, or i64::MIN as a sentinel for null
/// (caller should check for this and convert to null)
#[unsafe(no_mangle)]
pub extern "C" fn haxe_std_parse_int(str_ptr: *const crate::haxe_string::HaxeString) -> i64 {
    if str_ptr.is_null() {
        return i64::MIN; // Sentinel for null
    }

    let haxe_str = unsafe { &*str_ptr };
    if haxe_str.ptr.is_null() || haxe_str.len == 0 {
        return i64::MIN; // Sentinel for null
    }

    let bytes = unsafe { std::slice::from_raw_parts(haxe_str.ptr, haxe_str.len) };
    let s = match std::str::from_utf8(bytes) {
        Ok(s) => s,
        Err(_) => return i64::MIN,
    };

    // Trim leading whitespace
    let s = s.trim_start();
    if s.is_empty() {
        return i64::MIN;
    }

    // Handle optional sign
    let (sign, s) = if let Some(rest) = s.strip_prefix('-') {
        (-1i64, rest)
    } else if let Some(rest) = s.strip_prefix('+') {
        (1i64, rest)
    } else {
        (1i64, s)
    };

    // Check for hex prefix (0x or 0X)
    let (radix, s) = if s.starts_with("0x") || s.starts_with("0X") {
        (16, &s[2..])
    } else {
        (10, s)
    };

    // Parse digits until invalid character
    let mut result: i64 = 0;
    let mut has_digits = false;

    for c in s.chars() {
        let digit = match c.to_digit(radix) {
            Some(d) => d as i64,
            None => break, // Stop at invalid character
        };
        has_digits = true;
        result = result.saturating_mul(radix as i64).saturating_add(digit);
    }

    if !has_digits {
        return i64::MIN; // No valid digits found
    }

    sign.saturating_mul(result)
}

/// `Std.parseInt` as Haxe types it, `Null<Int>`: an Int box, or null when the
/// string holds no number.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_std_parse_int_box(
    str_ptr: *const crate::haxe_string::HaxeString,
) -> *mut u8 {
    match haxe_std_parse_int(str_ptr) {
        i64::MIN => std::ptr::null_mut(),
        value => haxe_box_int_ptr(value as i32 as i64),
    }
}

/// `Std.parseInt` as an unboxed `Null<Int>`: the Int, or `NULL_INT` when the
/// string holds no number.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_std_parse_int_null_int(
    str_ptr: *const crate::haxe_string::HaxeString,
) -> i64 {
    match haxe_std_parse_int(str_ptr) {
        i64::MIN => NULL_INT,
        value => value as i32 as i64,
    }
}

/// Parse a String to a Float
/// Implements Std.parseFloat(x:String):Float
/// Returns NaN if parsing fails
#[unsafe(no_mangle)]
pub extern "C" fn haxe_std_parse_float(str_ptr: *const crate::haxe_string::HaxeString) -> f64 {
    if str_ptr.is_null() {
        return f64::NAN;
    }

    let haxe_str = unsafe { &*str_ptr };
    if haxe_str.ptr.is_null() || haxe_str.len == 0 {
        return f64::NAN;
    }

    let bytes = unsafe { std::slice::from_raw_parts(haxe_str.ptr, haxe_str.len) };
    let s = match std::str::from_utf8(bytes) {
        Ok(s) => s,
        Err(_) => return f64::NAN,
    };

    // Trim leading whitespace
    let s = s.trim_start();
    if s.is_empty() {
        return f64::NAN;
    }

    // Try to parse as much as possible
    // Rust's parse is strict, so we need to find the valid prefix
    let mut end_idx = 0;
    let mut _has_dot = false;
    let mut _has_exp = false;
    let chars: Vec<char> = s.chars().collect();

    // Handle optional sign
    if !chars.is_empty() && (chars[0] == '-' || chars[0] == '+') {
        end_idx = 1;
    }

    // Parse integer part
    while end_idx < chars.len() && chars[end_idx].is_ascii_digit() {
        end_idx += 1;
    }

    // Parse decimal part
    if end_idx < chars.len() && chars[end_idx] == '.' {
        _has_dot = true;
        end_idx += 1;
        while end_idx < chars.len() && chars[end_idx].is_ascii_digit() {
            end_idx += 1;
        }
    }

    // Parse exponent part
    if end_idx < chars.len() && (chars[end_idx] == 'e' || chars[end_idx] == 'E') {
        let exp_start = end_idx;
        end_idx += 1;
        if end_idx < chars.len() && (chars[end_idx] == '-' || chars[end_idx] == '+') {
            end_idx += 1;
        }
        let exp_digits_start = end_idx;
        while end_idx < chars.len() && chars[end_idx].is_ascii_digit() {
            end_idx += 1;
        }
        // Only include exponent if there were digits after e/E
        if end_idx == exp_digits_start {
            end_idx = exp_start; // Revert to before 'e'
        } else {
            _has_exp = true;
        }
    }

    if end_idx == 0 || (end_idx == 1 && (chars[0] == '-' || chars[0] == '+')) {
        return f64::NAN;
    }

    let parse_str: String = chars[..end_idx].iter().collect();
    parse_str.parse::<f64>().unwrap_or(f64::NAN)
}

/// Return a random integer between 0 (inclusive) and max (exclusive)
/// Implements Std.random(x:Int):Int
#[unsafe(no_mangle)]
pub extern "C" fn haxe_std_random(max: i64) -> i64 {
    if max <= 1 {
        return 0;
    }

    // Use a simple LCG (Linear Congruential Generator) with thread-local state
    use std::cell::Cell;
    thread_local! {
        static SEED: Cell<u64> = Cell::new(
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(12345)
        );
    }

    SEED.with(|seed| {
        // LCG parameters (same as glibc)
        let a: u64 = 1103515245;
        let c: u64 = 12345;
        let m: u64 = 1 << 31;

        let new_seed = (a.wrapping_mul(seed.get()).wrapping_add(c)) % m;
        seed.set(new_seed);

        (new_seed as i64) % max
    })
}

// ============================================================================
// Pointer-based boxing/unboxing wrappers for MIR (simpler ABI)
// ============================================================================

// ---- TEMPORARY box-leak trace (RAYZOR_BOX_TRACE=1) ----------------------
// `haxe_box_int_ptr` leaks by construction (`Box::into_raw`, no matching
// free). A serve was measured making ~3.08M calls from pool worker threads,
// yet the call appears in NEITHER the LLVM module nor any dumped CLIF
// function — so we cannot tell statically who calls it. These counters
// answer it dynamically: if the per-wrapper counters stay ~0 while
// `calls` runs into millions, the JIT calls the helper directly.
pub static BOX_INT_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static BOX_INT_VIA_ARRAY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static BOX_INT_VIA_ANON: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static BOX_INT_VIA_THREAD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub fn box_trace_enabled() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var("RAYZOR_BOX_TRACE").as_deref() == Ok("1"))
}

/// Interval between `[box-trace]` lines (default 250k calls).
fn box_trace_interval() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("RAYZOR_BOX_TRACE_INTERVAL")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|v| *v > 0)
            .unwrap_or(250_000)
    })
}

/// Value-shape buckets. What gets boxed tells us WHO boxes it without needing
/// a (frame-pointer-less) JIT backtrace: source line/col constants land in
/// SMALL, data in MID, heap/JIT addresses in PTR.
pub static BOX_V_ZERO: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static BOX_V_SMALL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0); // 1..=1023
pub static BOX_V_MID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0); // 1024..=0xFFFFFF
pub static BOX_V_PTR: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0); // >= 0x1_0000_0000
pub static BOX_V_NEG: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[inline]
fn box_trace_tick(value: i64) {
    if !box_trace_enabled() {
        return;
    }
    use std::sync::atomic::Ordering::Relaxed;
    match value {
        v if v < 0 => &BOX_V_NEG,
        0 => &BOX_V_ZERO,
        1..=1023 => &BOX_V_SMALL,
        1024..=0xFF_FFFF => &BOX_V_MID,
        _ => &BOX_V_PTR,
    }
    .fetch_add(1, Relaxed);

    let n = BOX_INT_CALLS.fetch_add(1, Relaxed);
    if !n.is_multiple_of(box_trace_interval()) {
        return;
    }
    eprintln!(
        "[box-trace] calls={} value={} (0x{:x})  zero={} small={} mid={} ptr={} neg={}  \
         via_array={} via_anon={} via_thread={} thread={:?}",
        n,
        value,
        value,
        BOX_V_ZERO.load(Relaxed),
        BOX_V_SMALL.load(Relaxed),
        BOX_V_MID.load(Relaxed),
        BOX_V_PTR.load(Relaxed),
        BOX_V_NEG.load(Relaxed),
        BOX_INT_VIA_ARRAY.load(Relaxed),
        BOX_INT_VIA_ANON.load(Relaxed),
        BOX_INT_VIA_THREAD.load(Relaxed),
        std::thread::current().id(),
    );
    // Caller IPs. JIT frames won't symbolicate, but the ADDRESS is what we
    // need — it resolves against the JIT symbol map, and a repeated address
    // pins the single hot call site.
    let mut depth = 0;
    backtrace::trace(|frame| {
        let ip = frame.ip();
        let mut named = false;
        backtrace::resolve_frame(frame, |sym| {
            if let Some(name) = sym.name() {
                eprintln!("[box-trace]    #{depth} {name}");
                named = true;
            }
        });
        if !named {
            eprintln!("[box-trace]    #{depth} ip={ip:p} (unsymbolicated / JIT)");
        }
        depth += 1;
        depth < 8
    });
}

/// Box an Int as Dynamic (returns opaque pointer to DynamicValue)
#[unsafe(no_mangle)]
pub extern "C" fn haxe_box_int_ptr(value: i64) -> *mut u8 {
    // An Int is its own Dynamic, unboxed, under the switch; a value wider
    // than 32 bits (an Int64's) keeps its box.
    if crate::erased_word::unboxed_dynamic_scalars() && i32::try_from(value).is_ok() {
        return crate::erased_word::encode_int(value as i32) as *mut u8;
    }
    box_int_heap(value)
}

/// An Int in a heap box: the representation a type token or an enum
/// discriminant keeps, which readers tell from an Int by the box.
fn box_int_heap(value: i64) -> *mut u8 {
    box_trace_tick(value);
    let dynamic = haxe_box_int(value);
    let boxed = Box::new(dynamic);
    Box::into_raw(boxed) as *mut u8
}

/// Box a native Int64 with the type ID of its Haxe backing class.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_box_int64_ptr(value: i64) -> *mut u8 {
    let type_id = stable_class_type_id("haxe.___Int64");
    // Class slots expose high/low to reflection and reconstruct the native i64.
    let payload =
        Box::into_raw(Box::new([type_id as i64, value >> 32, value as i32 as i64])) as *mut u8;
    haxe_box_reference_ptr(payload, type_id)
}

/// Whether `p` is a Dynamic box of an Int64.
pub(crate) fn is_int64_box(p: *mut u8) -> bool {
    dynamic_box_at(p).is_some_and(|d| d.type_id.0 == stable_class_type_id("haxe.___Int64"))
}

/// The integer a box holds: an Int, or an Int64 object.
pub(crate) fn boxed_integer_value(dynamic: DynamicValue) -> Option<i64> {
    if dynamic.value_ptr.is_null() {
        return None;
    }
    if dynamic.type_id == TYPE_INT {
        Some(unsafe { *(dynamic.value_ptr as *const i64) })
    } else if dynamic.type_id.0 == stable_class_type_id("haxe.___Int64") {
        Some(unsafe { int64_from_object(dynamic.value_ptr) })
    } else {
        None
    }
}

unsafe fn int64_from_object(obj: *const u8) -> i64 {
    unsafe {
        let words = obj as *const i64;
        (*words.add(1) << 32) | (*words.add(2) as u32 as i64)
    }
}

/// Box a Float as Dynamic (returns opaque pointer to DynamicValue)
#[unsafe(no_mangle)]
pub extern "C" fn haxe_box_float_ptr(value: f64) -> *mut u8 {
    // A Float is its own Dynamic, unboxed, under the switch.
    if crate::erased_word::unboxed_dynamic_scalars() {
        return crate::erased_word::encode_float(value) as *mut u8;
    }
    let dynamic = haxe_box_float(value);
    let boxed = Box::new(dynamic);
    Box::into_raw(boxed) as *mut u8
}

/// Box a Bool as Dynamic (returns opaque pointer to DynamicValue)
#[unsafe(no_mangle)]
pub extern "C" fn haxe_box_bool_ptr(value: bool) -> *mut u8 {
    // A Bool box is never written or freed, so every Bool Dynamic shares one
    // of two, made once.
    static BOXES: std::sync::OnceLock<[usize; 2]> = std::sync::OnceLock::new();
    let boxes = BOXES
        .get_or_init(|| [false, true].map(|v| Box::into_raw(Box::new(haxe_box_bool(v))) as usize));
    boxes[usize::from(value)] as *mut u8
}

/// Box a null-terminated **C string** as Dynamic.
///
/// **Do NOT call this from the compiler when boxing a Rayzor `String`** —
/// Rayzor strings are HaxeString structs (`{ptr, len, cap}`) passed by
/// pointer, not C strings. Calling `strlen` on a HaxeString* reads the
/// inner `ptr` field's bytes (essentially garbage from a UTF-8 standpoint)
/// and the resulting Dynamic round-trips as `<invalid utf8>` / empty.
/// Use [`haxe_box_haxestring_ptr`] instead for HaxeString pointers.
///
/// This function is preserved for FFI users that genuinely have a
/// null-terminated C string (e.g. embedded Rayzor in C-style hosts).
#[unsafe(no_mangle)]
pub extern "C" fn haxe_box_cstring_ptr(str_ptr: *const u8) -> *mut u8 {
    let len = if str_ptr.is_null() {
        0
    } else {
        unsafe { libc::strlen(str_ptr as *const libc::c_char) }
    };
    let dynamic = haxe_box_string(str_ptr, len);
    let boxed = Box::new(dynamic);
    Box::into_raw(boxed) as *mut u8
}

/// Deprecated misleading name — kept as a stub that forwards to
/// `haxe_box_cstring_ptr`, since older external callers / older BLADE
/// caches reference the symbol by name. New code MUST NOT call this:
/// it does NOT do what its name suggests for Rayzor strings (see
/// `haxe_box_cstring_ptr` doc).
#[unsafe(no_mangle)]
pub extern "C" fn haxe_box_string_ptr(str_ptr: *const u8) -> *mut u8 {
    haxe_box_cstring_ptr(str_ptr)
}

/// Box a HaxeString pointer as Dynamic.
/// Unlike haxe_box_cstring_ptr (which expects a null-terminated C string),
/// this takes a pointer to an existing HaxeString struct and wraps it directly.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_box_haxestring_ptr(hs_ptr: *mut u8) -> *mut u8 {
    if hs_ptr.is_null() {
        let dynamic = haxe_box_null();
        let boxed = Box::new(dynamic);
        return Box::into_raw(boxed) as *mut u8;
    }
    let dynamic = DynamicValue {
        pad: 0,
        type_id: TYPE_STRING,
        value_ptr: hs_ptr,
    };
    let boxed = Box::new(dynamic);
    Box::into_raw(boxed) as *mut u8
}

/// Box a function/closure pointer as Dynamic.
/// The value pointer is expected to be a closure object pointer
/// (`{fn_ptr, env_ptr}`) or another callable runtime representation.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_box_function_ptr(fn_ptr: *mut u8) -> *mut u8 {
    if fn_ptr.is_null() {
        let dynamic = haxe_box_null();
        let boxed = Box::new(dynamic);
        return Box::into_raw(boxed) as *mut u8;
    }
    let dynamic = DynamicValue {
        pad: 0,
        type_id: TYPE_FUNCTION,
        value_ptr: fn_ptr,
    };
    let boxed = Box::new(dynamic);
    Box::into_raw(boxed) as *mut u8
}

/// Unbox an Int from Dynamic (takes opaque pointer to DynamicValue)
#[unsafe(no_mangle)]
pub extern "C" fn haxe_unbox_int_ptr(ptr: *mut u8) -> i64 {
    // A scalar word reads as a box on this stack frame.
    if let Some(mut word) = crate::erased_word::WordBox::of(ptr as *const u8) {
        return haxe_unbox_int_ptr(word.ptr());
    }
    if ptr.is_null() {
        return 0;
    }
    if is_raw_class_instance(ptr)
        && unsafe { *(ptr as *const u32) } == stable_class_type_id("haxe.___Int64")
    {
        return unsafe { int64_from_object(ptr) };
    }
    unsafe {
        let dynamic_ptr = ptr as *const DynamicValue;
        let dynamic = *dynamic_ptr;
        haxe_unbox_int(dynamic)
    }
}

/// Safely coerce a Dynamic-typed value to an integer.
/// If the pointer is a genuinely boxed DynamicValue* (properly aligned, valid type_id),
/// unbox it. Otherwise, treat the pointer value itself as a raw integer.
/// This handles the ambiguity between boxed DynamicValue* and type-erased raw integers.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_coerce_dynamic_to_int(ptr: *mut u8) -> i64 {
    // A scalar word reads as a box on this stack frame.
    if let Some(mut word) = crate::erased_word::WordBox::of(ptr as *const u8) {
        return haxe_coerce_dynamic_to_int(word.ptr());
    }
    if ptr.is_null() {
        return 0;
    }
    if let Some(d) = dynamic_box_at(ptr).filter(|d| d.tag_is_coercible()) {
        return haxe_unbox_int(d);
    }
    // Not a box -- the slot carries the raw value.
    ptr as usize as i64
}

/// Unwrap a boxed scalar, or pass a non-box pointer through unchanged.
///
/// A field whose type is an erased type parameter is a scalar slot, but the
/// value reaching it is `*void` for every instantiation: a boxed number for
/// `<Int>`, an object reference for `<String>`. Only a `DynamicValue` carrying
/// a primitive tag is unwrapped; anything else keeps its bits, so a reference
/// survives the round trip. This is deliberately stricter than
/// `haxe_coerce_dynamic_to_int`, which accepts class ids as boxes.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_unbox_scalar_or_addr(ptr: *mut u8) -> i64 {
    if ptr.is_null() {
        return 0;
    }
    let is_int_or_bool = |d: &DynamicValue| d.type_id == TYPE_INT || d.type_id == TYPE_BOOL;
    if let Some(d) = dynamic_box_at(ptr).filter(is_int_or_bool) {
        return haxe_unbox_int(d);
    }
    ptr as usize as i64
}

/// An iteration handle for a Dynamic, or null when its box holds nothing
/// iterable. The layout is the compiler's (`iter_handle.rs`): the tag, the
/// object, then `iterator`, `hasNext` and `next` entry points, then the
/// source, which says the object is a boxed array. An array
/// iterates through `iterator_fn`; a value tagged `iterator_tag` (an array
/// iterator) is the iterator already, and slot 16 is left null to say so.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_iter_handle_from_dynamic(
    ptr: *mut u8,
    handle_tag: i64,
    iterator_fn: i64,
    has_next_fn: i64,
    next_fn: i64,
    iterator_tag: u32,
) -> *mut u8 {
    let Some(d) = dynamic_box_at(ptr) else {
        return std::ptr::null_mut();
    };
    if crate::iter_handle::is_handle(ptr as i64) {
        return ptr;
    }
    if !d.tag_is_known() {
        return std::ptr::null_mut();
    }
    let iterator_slot = if d.type_id == TYPE_ARRAY {
        iterator_fn
    } else if d.type_id.0 == iterator_tag {
        0
    } else {
        return std::ptr::null_mut();
    };
    let words: Box<[i64; 6]> = Box::new([
        handle_tag,
        if d.type_id == TYPE_ARRAY {
            ptr as i64
        } else {
            d.value_ptr as i64
        },
        iterator_slot,
        has_next_fn,
        next_fn,
        if d.type_id == TYPE_ARRAY {
            crate::iter_handle::ITER_SOURCE_ARRAY_BOX
        } else {
            0
        },
    ]);
    Box::into_raw(words) as *mut u8
}

/// The tag of a Dynamic value's box, or 0 for a slot that is not one.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_dynamic_tag(ptr: *mut u8) -> u32 {
    // A scalar word reads as a box on this stack frame.
    if let Some(mut word) = crate::erased_word::WordBox::of(ptr as *const u8) {
        return haxe_dynamic_tag(word.ptr());
    }
    dynamic_box_at(ptr)
        .filter(|d| d.tag_is_known())
        .map_or(0, |d| d.type_id.0)
}

/// Unwrap a box carrying `tag`, or pass anything else through unchanged.
///
/// For an array, string or anonymous object the raw value begins with a
/// data pointer, which can never read as the small builtin tag, so this
/// tells the box from the object without a heuristic.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_unbox_if_tag(ptr: *mut u8, tag: u32) -> *mut u8 {
    // Erased bits are what the reader's type says: a String's are the string,
    // a scalar's are read from the box's cell.
    if let Some(bits) = erased_box_bits(ptr) {
        if tag == TYPE_STRING.0 {
            return bits as *mut u8;
        }
        if [TYPE_INT.0, TYPE_FLOAT.0, TYPE_BOOL.0].contains(&tag)
            && let Some(d) = dynamic_box_at(ptr)
        {
            return d.value_ptr;
        }
    }
    match dynamic_box_at(ptr) {
        Some(d) if d.type_id.0 == tag => d.value_ptr,
        Some(d) if d.type_id == TYPE_NULL => std::ptr::null_mut(),
        // A scalar read as a String is its string, as `Std.string` spells it.
        Some(d)
            if tag == TYPE_STRING.0 && matches!(d.type_id, TYPE_INT | TYPE_FLOAT | TYPE_BOOL) =>
        {
            haxe_std_string_ptr(ptr) as *mut u8
        }
        _ => ptr,
    }
}

/// Unwrap the return of an erased generic method to the bits the caller's T
/// expects, or pass a non-box through unchanged.
///
/// Scalar boxes store their bits in a separate cell. Reference boxes carry
/// the payload directly and identify themselves with the reference-box mark.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_unbox_erased_return(ptr: *mut u8) -> i64 {
    if ptr.is_null() {
        return 0;
    }
    if stamped_enum_cell_type(ptr as i64).is_some() {
        return ptr as i64;
    }
    if let Some(d) = dynamic_box_at(ptr) {
        if is_reference_box(ptr) {
            return boxed_integer_value(d).unwrap_or(d.value_ptr as i64);
        }
        if d.type_id == TYPE_INT || d.type_id == TYPE_BOOL {
            return haxe_unbox_int(d);
        }
        if d.type_id == TYPE_FLOAT {
            return haxe_unbox_float(d).to_bits() as i64;
        }
        if d.type_id == TYPE_NULL {
            return 0;
        }
        if matches!(d.type_id, TYPE_STRING | TYPE_FUNCTION) {
            return d.value_ptr as i64;
        }
    }
    ptr as usize as i64
}

/// A generic method's Dynamic-view result at a concrete type: under unboxed
/// Dynamic scalars an Int or Float word opens as its box would, and any
/// other value as `haxe_unbox_generic_return` takes it.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_unbox_dynamic_return(ptr: *mut u8, type_tag: i32) -> i64 {
    if crate::erased_word::unboxed_dynamic_scalars()
        && matches!(
            ValueTag::from_i32(type_tag),
            Some(ValueTag::Int | ValueTag::Float | ValueTag::Bool)
        )
        && let Some(mut word) = crate::erased_word::WordBox::of(ptr as *const u8)
    {
        return haxe_unbox_generic_return(word.ptr(), type_tag);
    }
    haxe_unbox_generic_return(ptr, type_tag)
}

/// A generic Dynamic keeps its box; concrete type arguments consume its payload.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_unbox_generic_return(ptr: *mut u8, type_tag: i32) -> i64 {
    // A word is its own result; a box in the slot opens into one, a
    // reference box by the hint where it names a reference type.
    if crate::erased_word::is_raw_hint(type_tag) {
        return haxe_unbox_generic_return(ptr, crate::erased_word::element_tag(type_tag));
    }
    if type_tag & 0xff == ValueTag::Word as i32 {
        let hint = crate::erased_word::element_tag(type_tag);
        let scalar = matches!(
            ValueTag::from_i32(hint),
            None | Some(
                ValueTag::Unresolved
                    | ValueTag::Int
                    | ValueTag::Float
                    | ValueTag::Bool
                    | ValueTag::NullInt
                    | ValueTag::Dynamic
            )
        );
        return match crate::erased_word::kind(ptr as u64) {
            crate::erased_word::WordKind::Reference => {
                // A scalar box opens to its word whatever the hint names.
                let word = crate::erased_word::haxe_word_from_dynamic(ptr) as i64;
                if scalar || word != ptr as i64 {
                    word
                } else {
                    haxe_unbox_generic_return(ptr, hint)
                }
            }
            _ => ptr as i64,
        };
    }
    // A Bool word is no Dynamic, as an Int or Float word is; its box is.
    if type_tag == ValueTag::Dynamic as i32
        && crate::erased_word::unboxed_dynamic_scalars()
        && crate::erased_word::kind(ptr as u64) == crate::erased_word::WordKind::Bool
    {
        return haxe_box_bool_ptr(crate::erased_word::haxe_word_to_bool(ptr as u64)) as i64;
    }
    if type_tag == ValueTag::Dynamic as i32
        || (type_tag == ValueTag::Int64 as i32 && !int64_slot_may_be_object(ptr))
    {
        ptr as i64
    } else if type_tag == ValueTag::Int64 as i32
        && is_raw_class_instance(ptr)
        && unsafe { *(ptr as *const u32) } == stable_class_type_id("haxe.___Int64")
    {
        unsafe { int64_from_object(ptr) }
    } else {
        haxe_unbox_erased_return(ptr)
    }
}

/// An erased Int64 slot holds either the raw value or an `___Int64` object.
/// A raw value can look like an aligned address, so only a value the heap
/// owns is probed as an object; any other is the value itself.
fn int64_slot_may_be_object(ptr: *mut u8) -> bool {
    // A malloc zone owns every object; the lookup reads no memory at `ptr`.
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn malloc_zone_from_ptr(ptr: *const libc::c_void) -> *mut libc::c_void;
        }
        !unsafe { malloc_zone_from_ptr(ptr as *const libc::c_void) }.is_null()
    }
    #[cfg(target_os = "linux")]
    {
        crate::haxe_sys::addr_is_readable(ptr as usize, 8)
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        let _ = ptr;
        true
    }
}

/// Refined values keep their representation when a generic result is boxed.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_adapt_generic_value(
    value: i64,
    source_tag: i32,
    target_tag: i32,
    metadata: u64,
) -> i64 {
    if source_tag == target_tag {
        return value;
    }
    let (value, source_tag) = crate::erased_word::native_value(value, source_tag);
    if crate::erased_word::is_word_tag(target_tag) {
        // A slot bound to Dynamic holds the Dynamic view: a String's box.
        let dynamic = ValueTag::Dynamic as i32;
        if crate::erased_word::element_tag(target_tag) == dynamic && source_tag != dynamic {
            let boxed = haxe_box_generic_ptr(value, source_tag, metadata);
            return crate::erased_word::haxe_word_from_dynamic(boxed) as i64;
        }
        return crate::erased_word::word_from_native(value, source_tag);
    }
    if target_tag == ValueTag::Dynamic as i32 {
        haxe_box_generic_ptr(value, source_tag, metadata) as i64
    } else if source_tag == ValueTag::Dynamic as i32 {
        haxe_unbox_generic_return(value as *mut u8, target_tag)
    } else {
        value
    }
}

/// Safely coerce a Dynamic-typed value to a float.
/// Same heuristic as haxe_coerce_dynamic_to_int.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_coerce_dynamic_to_float(ptr: *mut u8) -> f64 {
    // A scalar word reads as a box on this stack frame.
    if let Some(mut word) = crate::erased_word::WordBox::of(ptr as *const u8) {
        return haxe_coerce_dynamic_to_float(word.ptr());
    }
    if ptr.is_null() {
        return 0.0;
    }
    if let Some(d) = dynamic_box_at(ptr).filter(|d| d.tag_is_coercible()) {
        return haxe_unbox_float(d);
    }
    ptr as usize as i64 as f64
}

/// Unbox a Float from Dynamic (takes opaque pointer to DynamicValue)
#[unsafe(no_mangle)]
pub extern "C" fn haxe_unbox_float_ptr(ptr: *mut u8) -> f64 {
    // A scalar word reads as a box on this stack frame.
    if let Some(mut word) = crate::erased_word::WordBox::of(ptr as *const u8) {
        return haxe_unbox_float_ptr(word.ptr());
    }
    if ptr.is_null() {
        return 0.0;
    }
    if let Some(bits) = erased_box_bits(ptr) {
        return f64::from_bits(bits as u64);
    }
    unsafe {
        let dynamic_ptr = ptr as *const DynamicValue;
        let dynamic = *dynamic_ptr;
        haxe_unbox_float(dynamic)
    }
}

/// Read a pointer-shaped slot as a boxed DynamicValue, if it plausibly is one.
///
/// A caller cannot always tell a boxed DynamicValue from a raw i64 that merely
/// has Dynamic type -- an untyped lambda parameter holds the latter, and both
/// arrive as a pointer-shaped register. Validate before dereferencing: a real
/// box is aligned, above the first page, and carries a known type tag. Anything
/// else is `None`, and the caller must treat the slot as the raw value it is.
/// Whether Dynamic `dynamic` is the reference `raw`, held raw or in a box.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_dynamic_ref_equals(dynamic: *mut u8, raw: *mut u8) -> bool {
    dynamic == raw
        || (!dynamic.is_null()
            && !raw.is_null()
            && dynamic_value_if_boxed(dynamic).is_some_and(|d| {
                if d.type_id == TYPE_FUNCTION {
                    crate::closure_entries::haxe_closure_equals(d.value_ptr, raw)
                } else {
                    d.value_ptr == raw
                }
            }))
}

pub(crate) fn dynamic_value_if_boxed(p: *mut u8) -> Option<DynamicValue> {
    dynamic_box_at(p).filter(|d| d.tag_is_known())
}

/// Structural equality for two boxed Dynamic values.
///
/// `Dynamic == Dynamic` used to compile to a comparison of the BOX ADDRESSES,
/// so two separate boxes holding 42 were unequal while `a == a` was true. The
/// fallback that did exist unboxed both sides to f64, which is wrong for
/// strings and cannot distinguish `1` from `"1"`.
///
/// Haxe semantics: numbers compare numerically across Int/Float, Bool and
/// String compare by value, everything else compares by reference. Two nulls
/// are equal; null is equal to nothing else.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_dynamic_equals(a: *mut u8, b: *mut u8) -> bool {
    // A scalar word reads as a box on this stack frame.
    if let Some(mut word) = crate::erased_word::WordBox::of(a as *const u8) {
        return haxe_dynamic_equals(word.ptr(), b);
    }
    if let Some(mut word) = crate::erased_word::WordBox::of(b as *const u8) {
        return haxe_dynamic_equals(a, word.ptr());
    }
    if a == b {
        return true;
    }
    let a_box = dynamic_value_if_boxed(a);
    let b_box = dynamic_value_if_boxed(b);
    if a.is_null() || b.is_null() {
        // A box of a null String or Array is null. Class tags are left out:
        // a raw object's header can read as one.
        let null_box = |d: Option<DynamicValue>| {
            d.is_some_and(|d| {
                d.type_id == TYPE_NULL
                    || (d.value_ptr.is_null()
                        && (d.type_id == TYPE_STRING || d.type_id == TYPE_ARRAY))
            })
        };
        return null_box(a_box) || null_box(b_box);
    }
    // A reference can arrive raw on one side and boxed through Dynamic on the other.
    if boxed_array_points_to(a as usize, b as usize)
        || boxed_array_points_to(b as usize, a as usize)
    {
        return true;
    }
    if a_box.is_some() != b_box.is_some()
        && let (Some(a_id), Some(b_id)) = (
            crate::reflect::type_token_id(a as i64),
            crate::reflect::type_token_id(b as i64),
        )
    {
        return a_id == b_id;
    }

    let (da, db) = match (a_box, b_box) {
        (Some(x), Some(y)) => (x, y),
        // At least one side is a raw value: pointer identity is the only
        // meaningful answer, and it was already checked above.
        _ => return false,
    };

    // An unboxed enum's first constructor is discriminant 0: a null payload
    // under an enum tag is that value, not null.
    let is_enum = |t: TypeId| get_type_info(t).is_some_and(|ti| ti.enum_info.is_some());
    let is_null =
        |d: &DynamicValue| d.type_id == TYPE_NULL || (d.value_ptr.is_null() && !is_enum(d.type_id));
    if is_null(&da) || is_null(&db) {
        return is_null(&da) && is_null(&db);
    }

    let numeric = |t: TypeId| t == TYPE_INT || t == TYPE_FLOAT;
    if numeric(da.type_id) && numeric(db.type_id) {
        // Int and Float compare numerically, matching `1 == 1.0`.
        return haxe_unbox_float(da) == haxe_unbox_float(db);
    }

    if da.type_id != db.type_id {
        return false;
    }

    if da.type_id == TYPE_BOOL {
        return unsafe { *(da.value_ptr as *const bool) == *(db.value_ptr as *const bool) };
    }

    if da.type_id == TYPE_STRING {
        return crate::haxe_string::haxe_string_compare(
            da.value_ptr as *const crate::haxe_string::HaxeString,
            db.value_ptr as *const crate::haxe_string::HaxeString,
        ) == 0;
    }

    if da.type_id == TYPE_FUNCTION {
        return crate::closure_entries::haxe_closure_equals(da.value_ptr, db.value_ptr);
    }

    // Objects, arrays, enums: reference identity.
    da.value_ptr == db.value_ptr
}

/// A Dynamic operand's number: a box's numeric payload, a null box 0, and a
/// raw slot (no box at that address) its bits as an integer. None for a box
/// holding something that is not a number.
fn dynamic_number(p: *mut u8) -> Option<f64> {
    if p.is_null() {
        return Some(0.0);
    }
    match dynamic_value_if_boxed(p) {
        Some(d) if d.type_id == TYPE_NULL => Some(0.0),
        Some(d) if d.type_id == TYPE_INT || d.type_id == TYPE_BOOL => {
            Some(haxe_unbox_int(d) as f64)
        }
        Some(d) if d.type_id == TYPE_FLOAT => Some(haxe_unbox_float(d)),
        Some(_) => None,
        None => Some(p as usize as i64 as f64),
    }
}

fn dynamic_is_integral(p: *mut u8) -> bool {
    match dynamic_value_if_boxed(p) {
        Some(d) => d.type_id == TYPE_INT || d.type_id == TYPE_BOOL || d.type_id == TYPE_NULL,
        None => true,
    }
}

/// `a OP b` on two Dynamic operands (0 add, 1 sub, 2 mul, 3 div, 4 mod).
/// `+` with a String on either side concatenates; two integral operands
/// (other than `/`) give an Int box, anything else a Float box.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_dynamic_arith(op: i32, a: *mut u8, b: *mut u8) -> *mut u8 {
    // A scalar word reads as a box on this stack frame.
    if let Some(mut word) = crate::erased_word::WordBox::of(a as *const u8) {
        return haxe_dynamic_arith(op, word.ptr(), b);
    }
    if let Some(mut word) = crate::erased_word::WordBox::of(b as *const u8) {
        return haxe_dynamic_arith(op, a, word.ptr());
    }
    let is_string =
        |p: *mut u8| dynamic_value_if_boxed(p).is_some_and(|d| d.type_id == TYPE_STRING);
    if op == 0 && (is_string(a) || is_string(b)) {
        // The two HaxeString definitions share one layout.
        let sa = haxe_std_string_ptr(a) as *const crate::string::HaxeString;
        let sb = haxe_std_string_ptr(b) as *const crate::string::HaxeString;
        let joined = crate::string::haxe_string_concat(sa, sb);
        return haxe_box_haxestring_ptr(joined as *mut u8);
    }
    let (Some(x), Some(y)) = (dynamic_number(a), dynamic_number(b)) else {
        return Box::into_raw(Box::new(haxe_box_null())) as *mut u8;
    };
    let integral = op != 3 && dynamic_is_integral(a) && dynamic_is_integral(b);
    let r = match op {
        0 => x + y,
        1 => x - y,
        2 => x * y,
        3 => x / y,
        _ => x % y,
    };
    if integral {
        haxe_box_int_ptr(r as i64)
    } else {
        haxe_box_float_ptr(r)
    }
}

/// Ordering of two Dynamic operands: numbers numerically, Strings by
/// value, else by address. -1, 0 or 1.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_dynamic_order(a: *mut u8, b: *mut u8) -> i32 {
    // A scalar word reads as a box on this stack frame.
    if let Some(mut word) = crate::erased_word::WordBox::of(a as *const u8) {
        return haxe_dynamic_order(word.ptr(), b);
    }
    if let Some(mut word) = crate::erased_word::WordBox::of(b as *const u8) {
        return haxe_dynamic_order(a, word.ptr());
    }
    let strings = match (dynamic_value_if_boxed(a), dynamic_value_if_boxed(b)) {
        (Some(x), Some(y)) if x.type_id == TYPE_STRING && y.type_id == TYPE_STRING => Some((x, y)),
        _ => None,
    };
    if let Some((x, y)) = strings {
        return crate::haxe_string::haxe_string_compare(
            x.value_ptr as *const crate::haxe_string::HaxeString,
            y.value_ptr as *const crate::haxe_string::HaxeString,
        )
        .signum();
    }
    match (dynamic_number(a), dynamic_number(b)) {
        (Some(x), Some(y)) => {
            if x < y {
                -1
            } else if x > y {
                1
            } else {
                0
            }
        }
        _ => (a as usize).cmp(&(b as usize)) as i32,
    }
}

/// Equality between a tag-described raw slot and a Dynamic operand.
///
/// A generic body erases its type parameter to one i64 whose meaning only the
/// type tag knows, while the other operand is a boxed DynamicValue. Comparing
/// the two registers directly compares a value against a box ADDRESS, and
/// describing the box with the parameter's tag reads its header as an Int or a
/// HaxeString. Each side is read the way its own provenance says.
///
/// Tags: 1=Int, 2=Bool, 4=Float, 5=String, 6=Reference/Dynamic, 0=unresolved.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_dynamic_equals_typed(raw: i64, type_tag: i32, other: *mut u8) -> bool {
    // A scalar word reads as a box on this stack frame.
    if let Some(mut word) = crate::erased_word::WordBox::of(other as *const u8) {
        return haxe_dynamic_equals_typed(raw, type_tag, word.ptr());
    }
    let (raw, type_tag) = crate::erased_word::native_value(raw, type_tag);
    if type_tag == ValueTag::Interface as i32 {
        let object = haxe_iface_identity(raw as *mut u8);
        return if object.is_null() {
            haxe_dynamic_equals(object, other)
        } else {
            haxe_dynamic_ref_equals(other, object)
        };
    }
    // Null only equals null; zero is a value here.
    if type_tag == ValueTag::NullInt as i32 {
        let other_null = haxe_dynamic_is_null(other);
        if other_null || raw == NULL_INT {
            return other_null && raw == NULL_INT;
        }
        return haxe_dynamic_equals_typed(raw, ValueTag::Int as i32, other);
    }
    // Reference/Dynamic, and the placeholder a monomorphisation never filled
    // in, both leave `raw` pointer-shaped: neither side is a described value.
    if type_tag == 6 || type_tag == 12 || type_tag == 0 {
        return haxe_dynamic_equals(raw as *mut u8, other);
    }

    let Some(d) = dynamic_value_if_boxed(other) else {
        // Not a box after all: the slot holds the raw value it looks like.
        return raw == other as i64;
    };
    if d.type_id == TYPE_NULL || d.value_ptr.is_null() {
        return raw == 0;
    }

    unsafe {
        match type_tag {
            1 | 3 | 11 => match d.type_id {
                TYPE_INT => *(d.value_ptr as *const i64) == raw,
                TYPE_FLOAT => *(d.value_ptr as *const f64) == raw as f64,
                // An enum is I64 too.
                _ => enum_box_slot(&d) == Some(raw),
            },
            2 => d.type_id == TYPE_BOOL && *(d.value_ptr as *const bool) == (raw != 0),
            4 => {
                let f = f64::from_bits(raw as u64);
                match d.type_id {
                    TYPE_FLOAT => *(d.value_ptr as *const f64) == f,
                    TYPE_INT => *(d.value_ptr as *const i64) as f64 == f,
                    _ => false,
                }
            }
            5 => {
                if d.type_id != TYPE_STRING {
                    return false;
                }
                if raw == 0 {
                    return d.value_ptr.is_null();
                }
                crate::haxe_string::haxe_string_compare(
                    raw as *const crate::haxe_string::HaxeString,
                    d.value_ptr as *const crate::haxe_string::HaxeString,
                ) == 0
            }
            _ => raw == other as i64,
        }
    }
}

/// Unbox a Bool from Dynamic (takes opaque pointer to DynamicValue)
#[unsafe(no_mangle)]
pub extern "C" fn haxe_unbox_bool_ptr(ptr: *mut u8) -> bool {
    // A scalar word reads as a box on this stack frame.
    if let Some(mut word) = crate::erased_word::WordBox::of(ptr as *const u8) {
        return haxe_unbox_bool_ptr(word.ptr());
    }
    if ptr.is_null() {
        return false;
    }
    unsafe {
        let dynamic_ptr = ptr as *const DynamicValue;
        let dynamic = *dynamic_ptr;
        haxe_unbox_bool(dynamic)
    }
}

/// Box a value as Dynamic with a runtime type tag.
/// Used by monomorphized generic code where the concrete type is determined
/// at specialization time via type_param_tag_fixups.
/// Tags: 1=Int, 2=Bool, 4=Float, 5=String, 6=Reference/Object
#[unsafe(no_mangle)]
pub extern "C" fn haxe_box_typed_ptr(value: i64, type_tag: i32) -> *mut u8 {
    let (value, type_tag) = crate::erased_word::native_value(value, type_tag);
    match ValueTag::from_i32(type_tag) {
        Some(ValueTag::Dynamic) => value as *mut u8,
        Some(ValueTag::Array) if value == 0 => std::ptr::null_mut(),
        Some(ValueTag::Array) => haxe_box_array_ptr(value as *mut u8, 0),
        Some(ValueTag::Int64) => haxe_box_int64_ptr(value),
        Some(ValueTag::Function) => haxe_box_function_ptr(value as *mut u8),
        Some(ValueTag::Interface) => {
            let object = haxe_iface_identity(value as *mut u8);
            haxe_box_typed_ptr(object as i64, ValueTag::Reference as i32)
        }
        Some(ValueTag::Int) => {
            // An enum lowers to I64 too: a registered cell boxes as its enum.
            if let Some(type_id) = registered_enum_cell_type(value) {
                return haxe_box_reference_ptr(value as *mut u8, type_id);
            }
            haxe_box_int_ptr(value)
        }
        Some(ValueTag::NullInt) => haxe_null_int_to_dynamic(value),
        Some(ValueTag::Bool) => {
            // Bool: box as bool
            haxe_box_bool_ptr(value != 0)
        }
        Some(ValueTag::Float) => {
            // Float: reinterpret bits as f64
            haxe_box_float_ptr(f64::from_bits(value as u64))
        }
        Some(ValueTag::String) => {
            // String: value IS a HaxeString* pointer, store directly as value_ptr
            if value == 0 {
                let dynamic = haxe_box_null();
                let boxed = Box::new(dynamic);
                return Box::into_raw(boxed) as *mut u8;
            }
            let dynamic = DynamicValue {
                pad: 0,
                type_id: TYPE_STRING,
                value_ptr: value as *mut u8,
            };
            let boxed = Box::new(dynamic);
            Box::into_raw(boxed) as *mut u8
        }
        // A class instance carries its id in its header; any other pointer
        // (array, anon) has no header to read and boxes untyped.
        Some(ValueTag::Reference | ValueTag::Enum) => {
            let p = value as *mut u8;
            // `Null<T>` over a reference is the reference: its null is null.
            if p.is_null() {
                return std::ptr::null_mut();
            }
            // A `T` bound to Dynamic may hold an unboxed scalar word: it is
            // already that Dynamic.
            if crate::erased_word::scalar_word(p).is_some() {
                return p;
            }
            // A Bool word is no Dynamic; its box is.
            if type_tag == ValueTag::Reference as i32
                && crate::erased_word::unboxed_dynamic_scalars()
                && crate::erased_word::kind(value as u64) == crate::erased_word::WordKind::Bool
            {
                return haxe_box_bool_ptr(crate::erased_word::haxe_word_to_bool(value as u64));
            }
            // A type token or a tag-only enum's discriminant has no header.
            if (p as usize) <= u32::MAX as usize {
                return box_int_heap(value);
            }
            // An enum cell boxes as its enum; its first word, the variant
            // index, would read as a builtin box's tag.
            if let Some(type_id) =
                stamped_enum_cell_type(value).or_else(|| registered_enum_cell_type(value))
            {
                return haxe_box_reference_ptr(p, type_id);
            }
            if crate::anon_object::is_anon_handle(p) {
                return haxe_box_reference_ptr(p, crate::anon_object::TYPE_ANON_OBJECT.0);
            }
            // An interface value boxes as the object it wraps.
            if let Some(object) = interface_value_object(p) {
                return haxe_box_typed_ptr(object as i64, ValueTag::Reference as i32);
            }
            // A `T` bound to Dynamic already holds a box.
            let builtin_box = || {
                dynamic_box_at(p).is_some_and(|d| {
                    (TYPE_NULL.0..=TYPE_ARRAY.0).contains(&d.type_id.0)
                        || matches!(
                            d.type_id,
                            TYPE_FUNCTION | TYPE_DYNAMIC_TOKEN | TYPE_CLASS_TOKEN | TYPE_ENUM_TOKEN
                        )
                })
            };
            if is_reference_box(p) || builtin_box() {
                return p;
            }
            let header = haxe_object_get_type_id(p) as u32;
            let tag = if is_class_type(header) { header } else { 0 };
            haxe_box_reference_ptr(p, tag)
        }
        // Unresolved, or a tag from outside the space.
        _ => box_int_heap(value),
    }
}

/// Box generic bits using the semantic type information retained at the call site.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_box_generic_ptr(value: i64, type_tag: i32, metadata: u64) -> *mut u8 {
    let (value, type_tag) = crate::erased_word::native_value(value, type_tag);
    match metadata & 0xff {
        7 if value != 0 => haxe_box_array_ptr(value as *mut u8, metadata >> 8),
        6 if value != 0 && is_raw_class_instance(value as *mut u8) => {
            haxe_box_class_instance(value as *mut u8)
        }
        6 if value != 0 => haxe_box_reference_ptr(value as *mut u8, (metadata >> 8) as u32),
        TAG_ENUM_METADATA => haxe_enum_tag_dynamic((metadata >> 8) as u32, value),
        _ => haxe_box_typed_ptr(value, type_tag),
    }
}

// ============================================================================
// Reference type boxing/unboxing (Classes, Enums, Anonymous, Arrays, etc.)
// ============================================================================

/// Written into the padding word of every reference box. A class instance
/// shares its first word with a box over it, but its header is an i64 whose
/// high half is zero, so this word tells the two apart.
const REFERENCE_BOX_MARK: u32 = 0x5258_4258;

/// Written into the padding word of a box holding an erased type parameter's
/// bits. It reads as an Int; a reader whose own type is known reads the bits.
const ERASED_BOX_MARK: u32 = 0x4552_4153;

/// Box the bits of an erased type parameter's value.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_box_erased_ptr(bits: i64) -> *mut u8 {
    let boxed = box_int_heap(bits);
    unsafe { *(boxed as *mut u32).add(1) = ERASED_BOX_MARK };
    boxed
}

/// The bits a box from `haxe_box_erased_ptr` holds.
fn erased_box_bits(ptr: *mut u8) -> Option<i64> {
    let d = dynamic_box_at(ptr)?;
    let marked = d.type_id == TYPE_INT && unsafe { *(ptr as *const u32).add(1) } == ERASED_BOX_MARK;
    marked.then(|| boxed_integer_value(d)).flatten()
}

/// Whether `obj` is a box made by `haxe_box_reference_ptr`.
pub(crate) fn is_reference_box(obj: *mut u8) -> bool {
    let addr = obj as usize;
    if addr <= u32::MAX as usize || (addr & 7) != 0 || (addr >> 47) != 0 {
        return false;
    }
    unsafe { *(obj as *const u32).add(1) == REFERENCE_BOX_MARK }
}

/// The instance a class box wraps, when `obj` is such a box rather than the
/// instance itself.
pub(crate) fn class_box_instance(obj: *mut u8) -> Option<*mut u8> {
    if !is_reference_box(obj) || !is_class_type(unsafe { *(obj as *const u32) }) {
        return None;
    }
    let instance = unsafe { *(obj as *const *mut u8).add(1) };
    (!instance.is_null()).then_some(instance)
}

/// Box a reference type (class, enum, anonymous object, array, etc.)
/// The value is already a pointer, so we just wrap it with type metadata
#[unsafe(no_mangle)]
pub extern "C" fn haxe_box_reference_ptr(value_ptr: *mut u8, type_id: u32) -> *mut u8 {
    let dynamic = DynamicValue {
        pad: 0,
        type_id: TypeId(type_id),
        value_ptr,
    };
    let boxed = Box::new(dynamic);
    let boxed_ptr = Box::into_raw(boxed) as *mut u8;
    unsafe { *(boxed_ptr as *mut u32).add(1) = REFERENCE_BOX_MARK };
    if type_id == TYPE_ARRAY.0 {
        ARRAY_BOXES
            .write()
            .unwrap()
            .get_or_insert_with(HashMap::new)
            .insert(boxed_ptr as usize, (value_ptr as usize, 0));
    }
    boxed_ptr
}

/// Box an array without changing its shared storage. The low byte names the
/// slot kind; reference IDs and nested array layouts occupy the upper bytes.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_box_array_ptr(value_ptr: *mut u8, slot_layout: u64) -> *mut u8 {
    let slot_layout = if value_ptr.is_null() {
        slot_layout
    } else {
        let array = value_ptr.cast::<crate::haxe_array::HaxeArray>();
        if crate::haxe_array::stored_slot_layout(unsafe { &*array }).is_none() && slot_layout != 0 {
            crate::haxe_array::haxe_array_mark_slot_layout(array, slot_layout);
        }
        crate::haxe_array::stored_slot_layout(unsafe { &*array }).unwrap_or(slot_layout)
    };
    let boxed = haxe_box_reference_ptr(value_ptr, TYPE_ARRAY.0);
    ARRAY_BOXES
        .write()
        .unwrap()
        .as_mut()
        .unwrap()
        .insert(boxed as usize, (value_ptr as usize, slot_layout));
    boxed
}

/// A reference box's payload; any other value, a raw object or enum cell
/// included, as it came.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_open_reference_box(ptr: *mut u8) -> *mut u8 {
    if is_reference_box(ptr) {
        unsafe { *(ptr as *const *mut u8).add(1) }
    } else {
        ptr
    }
}

/// Unbox a reference type - just extract the pointer
#[unsafe(no_mangle)]
pub extern "C" fn haxe_unbox_reference_ptr(ptr: *mut u8) -> *mut u8 {
    if ptr.is_null() {
        return std::ptr::null_mut();
    }
    // Debug: Check for suspicious pointer values (like boolean 1 being passed as pointer)
    let ptr_val = ptr as usize;
    if ptr_val < 0x1000 {
        debug!(
            "WARNING: haxe_unbox_reference_ptr received suspicious pointer: {:p} (value={})",
            ptr, ptr_val
        );
        return std::ptr::null_mut();
    }
    if is_raw_class_instance(ptr)
        || stamped_enum_cell_type(ptr as i64).is_some()
        || crate::anon_object::is_anon_handle(ptr)
    {
        return ptr;
    }
    match dynamic_box_at(ptr) {
        Some(dynamic)
            if is_reference_box(ptr)
                || dynamic.type_id == TYPE_FUNCTION
                || (dynamic.type_id.0 != 0 && dynamic.tag_is_builtin()) =>
        {
            dynamic.value_ptr
        }
        _ => ptr,
    }
}

/// The slot word behind a reflective field read of a reference-typed field:
/// a reference or function box's pointer, an Int box's value (a slot
/// reflection boxes raw), the value itself when it arrived unboxed.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_reflect_slot_word(ptr: *mut u8) -> *mut u8 {
    if ptr.is_null() {
        return ptr;
    }
    if is_raw_class_instance(ptr)
        || stamped_enum_cell_type(ptr as i64).is_some()
        || crate::anon_object::is_anon_handle(ptr)
    {
        return ptr;
    }
    match dynamic_box_at(ptr) {
        Some(dynamic) if is_reference_box(ptr) || dynamic.type_id == TYPE_FUNCTION => {
            dynamic.value_ptr
        }
        Some(dynamic) if dynamic.type_id == TYPE_INT => haxe_unbox_int(dynamic) as *mut u8,
        _ => ptr,
    }
}

/// A class instance that reached a Dynamic slot unboxed: its i64 header
/// names a class, where a box over one carries the mark in its high half.
pub(crate) fn is_raw_class_instance(ptr: *mut u8) -> bool {
    let addr = ptr as usize;
    if addr <= u32::MAX as usize || (addr & 7) != 0 || (addr >> 47) != 0 {
        return false;
    }
    let words = ptr as *const u32;
    let (type_id, high) = unsafe { (*words, *words.add(1)) };
    high == 0 && is_class_type(type_id)
}

/// Channel-scoped tag-aware unbox for the statically-erased receive arm.
/// Channel payloads are always self-describing DynamicValue boxes: primitives
/// via haxe_box_*_ptr, references via haxe_box_reference_ptr with their real
/// class id. When the receiver type erases to i64 the compiler cannot tell a
/// boxed primitive from a boxed reference, so the tag decides: numeric prim
/// tags return the scalar value, every other tag (string/class/enum/anon/array)
/// returns the raw payload pointer. A null box (empty channel) -> 0.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_channel_unbox_erased(box_ptr: *mut u8) -> i64 {
    // A scalar word reads as a box on this stack frame.
    if let Some(mut word) = crate::erased_word::WordBox::of(box_ptr as *const u8) {
        return haxe_channel_unbox_erased(word.ptr());
    }
    if box_ptr.is_null() {
        return 0;
    }
    unsafe {
        let dynamic = *(box_ptr as *const DynamicValue);
        if dynamic.type_id == TYPE_INT
            || dynamic.type_id == TYPE_FLOAT
            || dynamic.type_id == TYPE_BOOL
        {
            haxe_unbox_int(dynamic)
        } else {
            dynamic.value_ptr as i64
        }
    }
}

/// Null-guarded equality for `Null<prim> == prim`. The nullable is a
/// DynamicValue box; the raw cmp compared the BOX POINTER to the value
/// (`Null<Int> == 9` was always false). Tag-aware via haxe_unbox_int, so a
/// FLOAT/BOOL-tagged box still compares by value.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_null_int_eq(box_ptr: *mut u8, value: i64) -> bool {
    // A scalar word reads as a box on this stack frame.
    if let Some(mut word) = crate::erased_word::WordBox::of(box_ptr as *const u8) {
        return haxe_null_int_eq(word.ptr(), value);
    }
    if box_ptr.is_null() {
        return false;
    }
    unsafe { haxe_unbox_int(*(box_ptr as *const DynamicValue)) == value }
}

/// Float variant of `haxe_null_int_eq` (either side statically Float).
#[unsafe(no_mangle)]
pub extern "C" fn haxe_null_float_eq(box_ptr: *mut u8, value: f64) -> bool {
    // A scalar word reads as a box on this stack frame.
    if let Some(mut word) = crate::erased_word::WordBox::of(box_ptr as *const u8) {
        return haxe_null_float_eq(word.ptr(), value);
    }
    if box_ptr.is_null() {
        return false;
    }
    unsafe { haxe_unbox_float(*(box_ptr as *const DynamicValue)) == value }
}

/// Both sides nullable: null == null is true, null == value is false,
/// otherwise compare the unboxed values.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_null_null_eq_int(a: *mut u8, b: *mut u8) -> bool {
    // A scalar word reads as a box on this stack frame.
    if let Some(mut word) = crate::erased_word::WordBox::of(a as *const u8) {
        return haxe_null_null_eq_int(word.ptr(), b);
    }
    if let Some(mut word) = crate::erased_word::WordBox::of(b as *const u8) {
        return haxe_null_null_eq_int(a, word.ptr());
    }
    match (a.is_null(), b.is_null()) {
        (true, true) => true,
        (true, false) | (false, true) => false,
        _ => unsafe {
            haxe_unbox_int(*(a as *const DynamicValue))
                == haxe_unbox_int(*(b as *const DynamicValue))
        },
    }
}

/// Float variant of `haxe_null_null_eq_int`.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_null_null_eq_float(a: *mut u8, b: *mut u8) -> bool {
    // A scalar word reads as a box on this stack frame.
    if let Some(mut word) = crate::erased_word::WordBox::of(a as *const u8) {
        return haxe_null_null_eq_float(word.ptr(), b);
    }
    if let Some(mut word) = crate::erased_word::WordBox::of(b as *const u8) {
        return haxe_null_null_eq_float(a, word.ptr());
    }
    match (a.is_null(), b.is_null()) {
        (true, true) => true,
        (true, false) | (false, true) => false,
        _ => unsafe {
            haxe_unbox_float(*(a as *const DynamicValue))
                == haxe_unbox_float(*(b as *const DynamicValue))
        },
    }
}

/// Tag-aware unbox for `tryReceive` results whose static target is a nullable
/// POINTER type. At the MIR boundary `Ptr(U8)`/`Ptr(Void)` covers BOTH
/// `Null<prim>` and class payloads — statically indistinguishable, so the tag
/// decides: reference tags unwrap to the raw object pointer (field access
/// works, `!= null` works); primitive tags keep the BOX (it IS the nullable
/// representation — `Null<Int>` machinery null-checks and unboxes it
/// downstream; unwrapping here handed back the malloc'd value slot, which
/// read as garbage). Null (empty channel) stays null either way.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_channel_unbox_try(box_ptr: *mut u8) -> *mut u8 {
    // A scalar word is its own nullable, as a primitive's box is.
    if box_ptr.is_null() || crate::erased_word::scalar_word(box_ptr as *const u8).is_some() {
        return box_ptr;
    }
    unsafe {
        let dynamic = *(box_ptr as *const DynamicValue);
        if dynamic.type_id == TYPE_INT
            || dynamic.type_id == TYPE_FLOAT
            || dynamic.type_id == TYPE_BOOL
        {
            box_ptr
        } else {
            dynamic.value_ptr
        }
    }
}

// Dynamic arithmetic is handled at the compiler level:
// 1. Unbox both Dynamic operands to f64 via haxe_unbox_float_ptr
// 2. Perform normal MIR arithmetic (FAdd, FSub, etc.)
// 3. Box result via haxe_box_float_ptr (or leave as raw i64 for comparisons)
// This reuses the existing unbox/box infrastructure without dedicated runtime functions.

// ============================================================================
// Object Header Introspection
// ============================================================================

/// Walk the class hierarchy from `start_type_id` looking for an
/// instance field named `name`. Returns `(byte_offset, ParamType)`
/// on match — `byte_offset` already accounts for the `__type_id`
/// header at slot 0 (so it's `(field_index + 1) * 8`).
///
/// `start_type_id` is the class instance's runtime type_id (read
/// from offset 0 of the instance). The walk follows
/// `ClassInfo::super_type_id` to find inherited fields when the
/// class's own `instance_fields` table doesn't already include
/// them.
pub fn lookup_class_field(start_type_id: u32, name: &str) -> Option<(usize, ParamType)> {
    let guard = TYPE_REGISTRY.read().unwrap();
    let registry = guard.as_ref()?;
    let mut current = Some(TypeId(start_type_id));
    while let Some(tid) = current {
        let type_info = registry.get(&tid)?;
        let class_info = type_info.class_info.as_ref()?;
        if let Some(idx) = class_info.instance_fields.iter().position(|n| *n == name) {
            let offset = (idx + 1) * 8;
            let ty = class_info
                .instance_field_types
                .get(idx)
                .copied()
                .unwrap_or(ParamType::Dynamic);
            return Some((offset, ty));
        }
        current = class_info.super_type_id.map(TypeId);
    }
    None
}

/// The enum each enum-typed instance slot holds, by class id and field
/// index: the slot is a discriminant or a cell, so only this names its enum.
static CLASS_FIELD_ENUMS: RwLock<Option<HashMap<(u32, usize), u32>>> = RwLock::new(None);

/// Record the enums of a class's instance fields; `enum_ids` parallels its
/// instance fields, 0 for a field of any other type.
pub fn register_class_field_enums(type_id: u32, enum_ids: &[u32]) {
    let mut guard = CLASS_FIELD_ENUMS.write().unwrap();
    let map = guard.get_or_insert_with(HashMap::new);
    for (idx, &enum_id) in enum_ids.iter().enumerate() {
        if enum_id != 0 {
            map.insert((type_id, idx), enum_id);
        }
    }
}

/// The enum of the instance field `name`, found as `lookup_class_field`
/// finds the field.
pub fn lookup_class_field_enum(start_type_id: u32, name: &str) -> Option<u32> {
    let enums = CLASS_FIELD_ENUMS.read().unwrap();
    let enums = enums.as_ref()?;
    let guard = TYPE_REGISTRY.read().unwrap();
    let registry = guard.as_ref()?;
    let mut current = Some(TypeId(start_type_id));
    while let Some(tid) = current {
        let class_info = registry.get(&tid)?.class_info.as_ref()?;
        if let Some(idx) = class_info.instance_fields.iter().position(|n| *n == name) {
            return enums.get(&(tid.0, idx)).copied();
        }
        current = class_info.super_type_id.map(TypeId);
    }
    None
}

/// An enum slot's value boxed under its enum, as a Dynamic read sees it. A
/// zero is null only for an enum of cells: a tag-only enum's 0 is a variant.
pub fn box_enum_slot(value: u64, enum_id: u32) -> *mut u8 {
    if value == 0 && enum_is_boxed(enum_id) {
        return std::ptr::null_mut();
    }
    haxe_box_reference_ptr(value as *mut u8, enum_id)
}

/// The slot bits for an enum value stored through Dynamic: a box of that
/// enum stores its payload; a raw discriminant or cell is stored as it is.
pub fn enum_slot_value(value: *mut u8, enum_id: u32) -> u64 {
    match dynamic_box_at(value) {
        Some(d) if d.type_id.0 == enum_id => d.value_ptr as u64,
        _ => value as u64,
    }
}

/// Returns `true` if `type_id` corresponds to a registered class
/// (i.e. has a non-null `class_info`). Used by `Reflect.*` to
/// distinguish class instances from anon objects.
pub fn is_class_type(type_id: u32) -> bool {
    let guard = TYPE_REGISTRY.read().unwrap();
    guard
        .as_ref()
        .and_then(|r| r.get(&TypeId(type_id)))
        .map(|ti| ti.class_info.is_some())
        .unwrap_or(false)
}

/// Box a raw 8-byte slot value into a `DynamicValue*` using a
/// `ParamType` tag. Mirrors `anon_object::box_value_as_dynamic` but
/// keyed on `ParamType` rather than a runtime `TypeId` — used by
/// class-instance `Reflect.field`.
///
/// `Dynamic` falls through to a `haxe_box_reference_ptr` with
/// `TYPE_INT` tag (the slot may be a tagged pointer, an int, or a
/// f64 bit pattern — without a static type the caller gets back an
/// untyped i64 which they can re-interpret).
pub unsafe fn box_class_field_as_dynamic(value: u64, ty: ParamType) -> *mut u8 {
    match ty {
        // A null reference reads as null, not as an empty value of its type.
        ParamType::String | ParamType::Array | ParamType::Anon if value == 0 => {
            std::ptr::null_mut()
        }
        ParamType::Int => haxe_box_int_ptr(value as i64),
        ParamType::Float => haxe_box_float_ptr(f64::from_bits(value)),
        ParamType::Bool => haxe_box_bool_ptr(value != 0),
        ParamType::String => haxe_box_reference_ptr(value as *mut u8, TYPE_STRING.0),
        ParamType::Object => {
            // The slot holds either a class-instance pointer (with
            // its own `__type_id` header at offset 0) or a generic
            // heap pointer. Read the header lazily so the box gets
            // the *actual* runtime type rather than a generic
            // `TYPE_OBJECT` tag.
            let p = value as *mut u8;
            if p.is_null() {
                return std::ptr::null_mut();
            }
            // An extern class's slot can hold a packed native value; only an
            // aligned heap address has a header to read.
            let addr = value as usize;
            if addr < 0x1000 || addr & 7 != 0 || addr >> 47 != 0 {
                return haxe_box_reference_ptr(p, TYPE_INT.0);
            }
            if crate::anon_object::is_anon_handle(p) {
                return haxe_box_reference_ptr(p, crate::anon_object::TYPE_ANON_OBJECT.0);
            }
            let inner_type_id = haxe_object_get_type_id(p as *const u8) as u32;
            // A non-class pointer (e.g. an Array, HaxeString) won't
            // have a registered class; fall back to TYPE_INT tag
            // (Dynamic untyped pointer).
            let tag = if is_class_type(inner_type_id) {
                inner_type_id
            } else {
                TYPE_INT.0
            };
            haxe_box_reference_ptr(p, tag)
        }
        ParamType::Dynamic => box_int_heap(value as i64),
        ParamType::Array => haxe_box_reference_ptr(value as *mut u8, crate::json::TYPE_ARRAY.0),
        ParamType::Anon => {
            haxe_box_reference_ptr(value as *mut u8, crate::anon_object::TYPE_ANON_OBJECT.0)
        }
        ParamType::Boxed => value as *mut u8,
        ParamType::NullInt => haxe_null_int_to_dynamic(value as i64),
        ParamType::Word => crate::erased_word::haxe_word_to_dynamic(value),
    }
}

/// Box a class instance as `Dynamic` (`DynamicValue*`), tagging the
/// resulting Dynamic with the instance's *actual* runtime type_id —
/// read from its `__type_id` header at offset 0.
///
/// Why this exists alongside `haxe_box_reference_ptr`: the
/// compile-time TAST TypeId at the boxing call site doesn't always
/// match the IR TypeId that gets stored in the instance header
/// (different id namespaces in TAST vs IR). For class / interface
/// / anonymous / array values the header has the authoritative
/// type_id; reading from there guarantees `Type.typeof` /
/// `Type.getClass` recover the correct class identity from the
/// resulting Dynamic.
///
/// Returns null when `obj_ptr` is null.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_box_class_instance(obj_ptr: *mut u8) -> *mut u8 {
    if obj_ptr.is_null() {
        return std::ptr::null_mut();
    }
    let type_id = unsafe { *(obj_ptr as *const i64) } as u32;
    haxe_box_reference_ptr(obj_ptr, type_id)
}

/// Read the runtime type_id from an object's header (first 8 bytes at offset 0).
/// All class instances have a `__type_id: i64` field at GEP index 0.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_object_get_type_id(obj_ptr: *const u8) -> i64 {
    if obj_ptr.is_null() {
        return -1;
    }
    unsafe { *(obj_ptr as *const i64) }
}

/// `Type.getClass(v)`: the class id from the header of a class instance,
/// null (0) for null and for any other value.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_type_get_class(obj_ptr: *const u8) -> i64 {
    // A class value is a 32-bit id, not an object.
    if obj_ptr.is_null() || (obj_ptr as usize) >> 32 == 0 {
        return 0;
    }
    // A String or Array arrives boxed; the box's u32 tag is followed by
    // uninitialised padding, so only the low half of the word is the tag.
    let value = unsafe { &*(obj_ptr as *const DynamicValue) };
    if matches!(value.type_id, TYPE_STRING | TYPE_ARRAY) {
        return if value.value_ptr.is_null() {
            0
        } else {
            reflected_class_token(value.type_id.0) as i64
        };
    }
    if is_reference_box(obj_ptr as *mut u8) && is_class_type(value.type_id.0) {
        if value.value_ptr.is_null() || value.value_ptr as usize <= u32::MAX as usize {
            return 0;
        }
        // Runtime classes need no object header; user instances retain their actual subclass.
        return if is_raw_class_instance(value.value_ptr) {
            unsafe { *(value.value_ptr as *const i64) }
        } else {
            i64::from(value.type_id.0)
        };
    }
    if let Some(instance) = class_box_instance(obj_ptr as *mut u8) {
        return haxe_type_get_class(instance);
    }
    let header = unsafe { *(obj_ptr as *const i64) };
    match u32::try_from(header) {
        Ok(id) if is_class_type(id) => header,
        _ => 0,
    }
}

static ENUM_NULLARY_CELLS: RwLock<Option<HashMap<(u32, i32), usize>>> = RwLock::new(None);

/// The `[tag:i32][pad:i32]` cell of a parameterless variant of an enum whose
/// other variants carry payloads: one per (enum, tag), so the variant is a
/// singleton as in Haxe and `==` holds between two of them.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_enum_nullary_cell(type_id: u32, tag: i32) -> *mut u8 {
    if let Some(&cell) = ENUM_NULLARY_CELLS
        .read()
        .unwrap()
        .as_ref()
        .and_then(|cells| cells.get(&(type_id, tag)))
    {
        return cell as *mut u8;
    }
    let mut cells = ENUM_NULLARY_CELLS.write().unwrap();
    let cells = cells.get_or_insert_with(HashMap::new);
    let cell = *cells.entry((type_id, tag)).or_insert_with(|| {
        let value = create_enum_value(tag, 0, &[], std::ptr::null_mut(), true);
        register_reflected_enum_value(value, type_id);
        value as usize
    });
    cell as *mut u8
}

static ENUM_TAG_BOXES: RwLock<Option<HashMap<(u32, i64), usize>>> = RwLock::new(None);

/// The Dynamic view of a tag-only enum value, which is also its `Null<E>`:
/// one reference box per (enum, discriminant), owned here, so a view never
/// allocates per value and two views of one constructor are `==`.
/// `NULL_INT`, the enum's null, is null.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_enum_tag_dynamic(type_id: u32, tag: i64) -> *mut u8 {
    if tag == NULL_INT {
        return std::ptr::null_mut();
    }
    if let Some(&boxed) = ENUM_TAG_BOXES
        .read()
        .unwrap()
        .as_ref()
        .and_then(|boxes| boxes.get(&(type_id, tag)))
    {
        return boxed as *mut u8;
    }
    let mut boxes = ENUM_TAG_BOXES.write().unwrap();
    let boxes = boxes.get_or_insert_with(HashMap::new);
    *boxes
        .entry((type_id, tag))
        .or_insert_with(|| haxe_box_reference_ptr(tag as *mut u8, type_id) as usize) as *mut u8
}

/// Safe downcast for class instances using object headers.
/// Reads the type_id from offset 0, walks the class hierarchy, and returns
/// the object pointer on match or null on failure.
/// Used by `cast(expr, Type)` for class→class safe casts.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_safe_downcast_class(obj_ptr: *mut u8, target_type_id: i64) -> *mut u8 {
    if haxe_object_is_instance(obj_ptr, target_type_id) != 0 {
        obj_ptr
    } else {
        std::ptr::null_mut()
    }
}

/// A checked object cast preserves null and throws on an incompatible type.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_checked_cast_object(obj: *mut u8, target: i64) -> *mut u8 {
    if obj.is_null() || haxe_object_is_instance(obj, target) != 0 {
        obj
    } else {
        crate::exception::throw_with_message("Invalid cast".to_string())
    }
}

/// A checked cast from a Dynamic box validates its type before unboxing.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_checked_cast_dynamic(value: *mut u8, target: i64) -> *mut u8 {
    if haxe_dynamic_is_null(value) {
        return std::ptr::null_mut();
    }
    let object = haxe_std_downcast(value, target);
    if object.is_null() {
        crate::exception::throw_with_message("Invalid cast".to_string())
    } else {
        object
    }
}

/// `cast(value, T)` for a basic `T` (Int, Float, Bool, String) over a box:
/// the box itself when its tag fits -- an Int fits Float -- and a throw
/// otherwise. Null passes, as it does for a class target.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_checked_cast_basic(value: *mut u8, target: i64) -> *mut u8 {
    if haxe_dynamic_is_null(value) {
        return std::ptr::null_mut();
    }
    // A scalar word fits its own kind, and an Int fits Float.
    if let Some(word) = crate::erased_word::scalar_word(value) {
        let fits = match word {
            crate::erased_word::Scalar::Int(_) => {
                target == TYPE_INT.0 as i64 || target == TYPE_FLOAT.0 as i64
            }
            crate::erased_word::Scalar::Float(_) => target == TYPE_FLOAT.0 as i64,
        };
        if fits {
            return value;
        }
        crate::exception::throw_with_message("Class cast error".to_string())
    }
    let fits = dynamic_box_at(value).is_some_and(|d| {
        d.type_id.0 as i64 == target || (target == TYPE_FLOAT.0 as i64 && d.type_id == TYPE_INT)
    });
    if fits {
        value
    } else {
        crate::exception::throw_with_message("Class cast error".to_string())
    }
}

/// Check if an object is an instance of (or subclass of) a target type.
/// Walks the class hierarchy via TYPE_REGISTRY super_type_id chain.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_object_is_instance(obj_ptr: *const u8, target_type_id: i64) -> i64 {
    if obj_ptr.is_null() {
        return 0;
    }
    // The id is the header's low half: a box over an instance marks the high one.
    let actual_type_id = unsafe { *(obj_ptr as *const u32) } as i64;
    if actual_type_id == target_type_id {
        return 1;
    }
    // Walk parent chain via TYPE_REGISTRY
    let registry = TYPE_REGISTRY.read().unwrap();
    if let Some(ref registry) = *registry {
        let mut current = TypeId(actual_type_id as u32);
        while let Some(type_info) = registry.get(&current) {
            if let Some(class_info) = &type_info.class_info {
                if let Some(parent_id) = class_info.super_type_id {
                    if parent_id as i64 == target_type_id {
                        return 1;
                    }
                    current = TypeId(parent_id);
                } else {
                    break; // No parent
                }
            } else {
                break; // Not a class
            }
        }
    }
    if class_implements_interface_id(actual_type_id, target_type_id) {
        return 1;
    }

    0
}

// ============================================================================
// Class Virtual Method Dispatch (Vtable Registry)
// ============================================================================

/// Global vtable registry: type_id (as u32) -> Vec of closure pointers (i64).
/// Each closure pointer points to a `{fn_code_ptr, env_ptr}` struct allocated
/// by `build_function_ref` in the compiler.
///
/// Uses a flat array indexed by type_id for O(1) lock-free lookup.
/// Init/set_slot run during single-threaded startup (__vtable_init__),
/// then lookup is read-only during execution — no synchronization needed.
static VTABLE_REGISTRY: RwLock<Option<HashMap<u32, Vec<i64>>>> = RwLock::new(None);

/// Flat vtable entry: pointer to start of slots array + slot count.
#[derive(Clone, Copy)]
struct FlatVtable {
    slots: *const i64,
    len: usize,
}

/// The vtables of type ids past the dense table's cap -- every class whose id
/// is hashed from its name -- frozen in an open-addressed table, so a dispatch
/// costs a multiply and a probe or two rather than a SipHash lookup.
struct SparseVtables {
    keys: Vec<u32>,
    entries: Vec<FlatVtable>,
    mask: usize,
}

impl SparseVtables {
    const EMPTY: u32 = u32::MAX;

    fn build(items: Vec<(u32, FlatVtable)>) -> Self {
        let cap = (items.len() * 2).next_power_of_two().max(8);
        let mut table = SparseVtables {
            keys: vec![Self::EMPTY; cap],
            entries: vec![
                FlatVtable {
                    slots: std::ptr::null(),
                    len: 0,
                };
                cap
            ],
            mask: cap - 1,
        };
        for (id, entry) in items {
            if id == Self::EMPTY {
                continue;
            }
            let mut i = Self::home(id) & table.mask;
            while table.keys[i] != Self::EMPTY {
                i = (i + 1) & table.mask;
            }
            table.keys[i] = id;
            table.entries[i] = entry;
        }
        table
    }

    #[inline]
    fn home(id: u32) -> usize {
        id.wrapping_mul(0x9E37_79B1) as usize
    }

    #[inline]
    fn get(&self, id: u32) -> Option<&FlatVtable> {
        let mut i = Self::home(id) & self.mask;
        loop {
            let key = self.keys[i];
            if key == id {
                return Some(&self.entries[i]);
            }
            if key == Self::EMPTY {
                return None;
            }
            i = (i + 1) & self.mask;
        }
    }
}

/// Fast flat vtable array indexed by type_id. Populated lazily on first
/// lookup (after __vtable_init__ completes). Read-only during execution —
/// no locks on the hot path.
static mut VTABLE_FLAT: *const Vec<FlatVtable> = std::ptr::null();
/// Owns the copied slot data so pointers in VTABLE_FLAT remain valid.
static mut VTABLE_FLAT_SLOTS: *const Vec<Vec<i64>> = std::ptr::null();

/// Initialize a vtable for a class with the given type_id and slot count.
/// Called at program startup before any user code.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_vtable_init(type_id: i32, slot_count: i32) {
    // Invalidate flat cache — will be rebuilt on next lookup.
    // Must free slots BEFORE flat table since flat entries point into slots.
    unsafe {
        let old_slots = VTABLE_FLAT_SLOTS as *mut Vec<Vec<i64>>;
        let old_flat = VTABLE_FLAT as *mut Vec<FlatVtable>;
        let old_sparse = VTABLE_SPARSE as *mut SparseVtables;
        VTABLE_FLAT = std::ptr::null();
        VTABLE_FLAT_SLOTS = std::ptr::null();
        VTABLE_SPARSE = std::ptr::null();
        if !old_flat.is_null() {
            let _ = Box::from_raw(old_flat);
        }
        if !old_sparse.is_null() {
            let _ = Box::from_raw(old_sparse);
        }
        if !old_slots.is_null() {
            let _ = Box::from_raw(old_slots);
        }
    }
    let mut registry = VTABLE_REGISTRY.write().unwrap();
    let map = registry.get_or_insert_with(HashMap::new);
    map.insert(type_id as u32, vec![0i64; slot_count as usize]);
}

/// `vtable` with every zero slot filled from the class's ancestors' tables,
/// walking RTTI `super_type_id`; a slot no ancestor sets stays zero.
fn inherit_vtable_slots(map: &HashMap<u32, Vec<i64>>, type_id: u32, vtable: &[i64]) -> Vec<i64> {
    let mut slots = vtable.to_vec();
    if slots.iter().all(|&v| v != 0) {
        return slots;
    }
    let mut parent =
        get_type_info(TypeId(type_id)).and_then(|t| t.class_info.and_then(|c| c.super_type_id));
    let mut hops = 0;
    while let Some(pid) = parent {
        if let Some(pt) = map.get(&pid) {
            for (i, slot) in slots.iter_mut().enumerate() {
                if *slot == 0
                    && let Some(&v) = pt.get(i)
                {
                    *slot = v;
                }
            }
        }
        hops += 1;
        if hops > 32 || slots.iter().all(|&v| v != 0) {
            break;
        }
        parent =
            get_type_info(TypeId(pid)).and_then(|t| t.class_info.and_then(|c| c.super_type_id));
    }
    slots
}

/// Store a closure pointer at a vtable slot for a class type_id.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_vtable_set_slot(type_id: i32, slot_index: i32, closure_ptr: i64) {
    let mut registry = VTABLE_REGISTRY.write().unwrap();
    if let Some(map) = registry.as_mut()
        && let Some(vtable) = map.get_mut(&(type_id as u32))
        && (slot_index as usize) < vtable.len()
    {
        vtable[slot_index as usize] = closure_ptr;
    }
}

/// Per-(class_type_id, iface_type_id) closure-pointer table. Populated
/// from `__vtable_init__` so that iface-to-iface casts (Module →
/// CausalLanguageModel etc.) can rebuild a fat pointer with the
/// correct method slots for the target interface, without the
/// compiler needing to know the runtime class at the cast site.
type IfaceVtableMap = HashMap<(u32, u32), Vec<i64>>;
static IFACE_VTABLE_REGISTRY: RwLock<Option<IfaceVtableMap>> = RwLock::new(None);

/// Whether `RAYZOR_IFACE_DEBUG` is set, read once. Both callers sit on the
/// interface dispatch path, where a `getenv` per call is pure overhead.
fn iface_debug_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("RAYZOR_IFACE_DEBUG").is_some())
}

/// Register one (class, iface, slot) → closure_ptr entry. Called once
/// per (class, iface, method) tuple during program startup from
/// `__vtable_init__`.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_iface_vtable_set_slot(
    class_type_id: i32,
    iface_type_id: i32,
    slot_index: i32,
    closure_ptr: i64,
) {
    if iface_debug_enabled() {
        // Slot values are FunctionRef closures {fn_ptr, env}; symbolize the
        // inner fn_ptr, which is the dispatch thunk (or the method itself).
        // dladdr is Unix-only; on Windows the address itself is the best this
        // diagnostic can offer without a symbol-handler dependency.
        #[cfg(unix)]
        let symbolize = |addr: i64| -> String {
            unsafe {
                let mut info: libc::Dl_info = std::mem::zeroed();
                if libc::dladdr(addr as *const libc::c_void, &mut info) != 0
                    && !info.dli_sname.is_null()
                {
                    std::ffi::CStr::from_ptr(info.dli_sname)
                        .to_string_lossy()
                        .into_owned()
                } else {
                    String::from("?")
                }
            }
        };
        #[cfg(not(unix))]
        let symbolize = |addr: i64| -> String { format!("0x{:x}", addr) };
        let inner_fn = if closure_ptr > 0x1000 {
            unsafe { *(closure_ptr as *const i64) }
        } else {
            0
        };
        eprintln!(
            "[iface_set_slot] class={} iface={} slot={} ptr={:#x} fn={:#x} fn_sym={}",
            class_type_id as u32,
            iface_type_id as u32,
            slot_index,
            closure_ptr,
            inner_fn,
            symbolize(inner_fn)
        );
    }
    let mut registry = IFACE_VTABLE_REGISTRY.write().unwrap();
    let map = registry.get_or_insert_with(HashMap::new);
    let key = (class_type_id as u32, iface_type_id as u32);
    let slots = map.entry(key).or_default();
    let idx = slot_index as usize;
    while slots.len() <= idx {
        slots.push(0);
    }
    slots[idx] = closure_ptr;
}

/// Build a fresh interface fat pointer from a class instance, looking
/// up the (class, target_iface) vtable in the runtime registry. Used
/// by iface-to-iface casts (e.g. `cast(model:Module, CausalLanguageModel)`)
/// where the source fat pointer's vtable doesn't cover the target
/// interface's full method set.
///
/// Returns null if the object's class doesn't implement the target
/// interface (no registry entry).
#[unsafe(no_mangle)]
pub extern "C" fn haxe_iface_fat_ptr_build(obj_ptr: *mut u8, iface_type_id: i32) -> *mut u8 {
    let debug = iface_debug_enabled();
    if obj_ptr.is_null() || (obj_ptr as usize) < 0x1000 {
        if debug {
            eprintln!(
                "[iface_fat_ptr_build] null/low obj_ptr={:p} iface={}",
                obj_ptr, iface_type_id
            );
        }
        return std::ptr::null_mut();
    }
    let class_type_id = unsafe { *(obj_ptr as *const i64) } as u32;
    let registry = IFACE_VTABLE_REGISTRY.read().unwrap();
    let Some(map) = registry.as_ref() else {
        if debug {
            eprintln!(
                "[iface_fat_ptr_build] registry EMPTY (no module ran register_interface_impl); class_id={} iface={}",
                class_type_id, iface_type_id
            );
        }
        return std::ptr::null_mut();
    };
    let key = (class_type_id, iface_type_id as u32);
    let Some(vtable) = map.get(&key) else {
        if debug {
            eprintln!(
                "[iface_fat_ptr_build] MISS class_id={} iface={} (registry has {} entries)",
                class_type_id,
                iface_type_id,
                map.len()
            );
        }
        return std::ptr::null_mut();
    };
    let total_size = 8 + 8 * vtable.len();
    let new_ptr = unsafe { libc::malloc(total_size) as *mut u8 };
    if new_ptr.is_null() {
        return std::ptr::null_mut();
    }
    unsafe {
        *(new_ptr as *mut *mut u8) = obj_ptr;
        for (i, &fn_p) in vtable.iter().enumerate() {
            *(new_ptr.add(8 + 8 * i) as *mut i64) = fn_p;
        }
    }
    new_ptr
}

/// An interface value for `iface_type_id`: `ptr` when it already is one (or
/// null), else a class instance that reached an interface slot unwrapped --
/// through a cast between instantiations of a generic -- in a new fat pointer.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_iface_value(ptr: *mut u8, iface_type_id: i32) -> *mut u8 {
    if is_raw_class_instance(ptr) {
        let built = haxe_iface_fat_ptr_build(ptr, iface_type_id);
        if !built.is_null() {
            return built;
        }
    }
    ptr
}

/// The object `ptr` wraps when it is an interface value: word 0 is a class
/// instance whose class implements an interface. None for anything else,
/// the instance itself and a Dynamic box included.
pub(crate) fn interface_value_object(ptr: *mut u8) -> Option<*mut u8> {
    if dynamic_box_at(ptr).is_none() || is_reference_box(ptr) || is_raw_class_instance(ptr) {
        return None;
    }
    let object = unsafe { *(ptr as *const *mut u8) };
    if !is_raw_class_instance(object) {
        return None;
    }
    let class_id = unsafe { *(object as *const u32) };
    let registry = IFACE_VTABLE_REGISTRY.read().unwrap();
    registry
        .as_ref()?
        .keys()
        .any(|(class, _)| *class == class_id)
        .then_some(object)
}

/// The object an interface value stands for: word 0 of a fat pointer
/// `[obj][slots..]`. A class instance (word 0 is its 32-bit type id) and
/// null are their own identity.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_iface_identity(ptr: *mut u8) -> *mut u8 {
    if ptr.is_null() || (ptr as usize) >> 32 == 0 {
        return ptr;
    }
    let word = unsafe { *(ptr as *const usize) };
    if word >> 32 == 0 {
        ptr
    } else {
        word as *mut u8
    }
}

/// Freeze the vtable registry into a flat array for O(1) lookup.
/// Copies slot data so the flat table owns everything and survives
/// registry mutations between benchmark runs.
// Dispatch counters. Atomic because the code that bumps them is JIT-compiled
// and can be running on more than one thread, and because a shared reference
// to a `static mut` is undefined behaviour the moment two of them exist.
pub static VT_CALLS: AtomicU64 = AtomicU64::new(0);
pub static VT_SLOW: AtomicU64 = AtomicU64::new(0);
pub static VT_REBUILD: AtomicU64 = AtomicU64::new(0);
pub static VT_NANOS: AtomicU64 = AtomicU64::new(0);
pub static VT_MAX_NANOS: AtomicU64 = AtomicU64::new(0);
/// Frozen alongside VTABLE_FLAT: entries whose type_id exceeds the dense cap.
static mut VTABLE_SPARSE: *const SparseVtables = std::ptr::null();

/// Called at exit when `RAYZOR_VTABLE_STATS=1`.
pub fn report_vtable_stats() {
    if std::env::var("RAYZOR_VTABLE_STATS").is_ok() {
        eprintln!(
            "[vtable] calls={} slow_path={} flat_rebuilds={}",
            VT_CALLS.load(Ordering::Relaxed),
            VT_SLOW.load(Ordering::Relaxed),
            VT_REBUILD.load(Ordering::Relaxed)
        );
    }
}

fn ensure_flat_vtable() {
    unsafe {
        if !VTABLE_FLAT.is_null() {
            return;
        }
        let t_lock = std::time::Instant::now();
        let registry = VTABLE_REGISTRY.read().unwrap();
        let lock_wait = t_lock.elapsed();
        if std::env::var("RAYZOR_VTABLE_STATS").is_ok() {
            eprintln!("[vtable] freeze: read-lock wait {:?}", lock_wait);
        }
        if let Some(map) = registry.as_ref() {
            // Size the dense table by the largest SANE id, not the largest id.
            // One registered type_id has been observed pointer-sized
            // (347,876,344), and densifying over the maximum then allocates a
            // multi-gigabyte table -- zero-faulting it took over a second, on
            // the first virtual dispatch of the program, on every tier, and it
            // dominated deltablue end to end. Outliers go in a frozen map that
            // the lookup consults without taking a lock.
            const DENSE_CAP: usize = 1 << 16;
            let max_dense = map
                .keys()
                .copied()
                .filter(|&id| (id as usize) < DENSE_CAP)
                .max()
                .unwrap_or(0) as usize;
            let mut owned_slots: Vec<Vec<i64>> = Vec::with_capacity(map.len());
            let mut flat: Vec<FlatVtable> = (0..=max_dense)
                .map(|_| FlatVtable {
                    slots: std::ptr::null(),
                    len: 0,
                })
                .collect();
            // First pass: copy all vtable data, an unset slot taking the
            // nearest ancestor's (a subclass compiled apart from its parent
            // registers only the slots it implements).
            for (&type_id, vtable) in map.iter() {
                owned_slots.push(inherit_vtable_slots(map, type_id, vtable));
            }
            // Store owned slots; point the dense table (or the sparse map, for
            // outlier ids) into them.
            let owned_ptr = Box::into_raw(Box::new(owned_slots));
            let owned_ref = &*owned_ptr;
            let mut sparse: Vec<(u32, FlatVtable)> = Vec::new();
            for (slot_idx, (&type_id, _vtable)) in map.iter().enumerate() {
                let owned_vec = &owned_ref[slot_idx];
                let entry = FlatVtable {
                    slots: owned_vec.as_ptr(),
                    len: owned_vec.len(),
                };
                if (type_id as usize) < DENSE_CAP {
                    flat[type_id as usize] = entry;
                } else {
                    sparse.push((type_id, entry));
                }
            }
            VTABLE_FLAT_SLOTS = owned_ptr as *const Vec<Vec<i64>>;
            VTABLE_SPARSE = Box::into_raw(Box::new(SparseVtables::build(sparse)));
            VTABLE_FLAT = Box::into_raw(Box::new(flat));
        }
    }
}

/// Is dispatch instrumentation on? Resolved once.
///
/// The counters below are cheap; the TIMESTAMPS are not. `Instant::now()` is a
/// `mach_absolute_time` on macOS, and taking two per dispatch costs more than
/// the lookup it measures -- deltablue makes a million virtual calls and paid
/// ~37ms for the clock alone. Reading the env var per call is worse still, so
/// it is resolved once and the hot path tests a bool.
fn vtable_stats_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("RAYZOR_VTABLE_STATS").is_some())
}

/// Look up an object's vtable slot, throwing if the receiver or slot is invalid.
///
/// Every virtual call goes through here, so the common case -- frozen tables,
/// no instrumentation -- is a few loads; everything else is out of line.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_vtable_lookup(obj_ptr: *const u8, slot_index: i32) -> i64 {
    unsafe {
        if !obj_ptr.is_null() && !VTABLE_FLAT.is_null() && !vtable_stats_enabled() {
            let type_id = *(obj_ptr as *const i64) as usize;
            let flat = &*VTABLE_FLAT;
            let entry = if type_id < flat.len() {
                Some(&flat[type_id])
            } else if !VTABLE_SPARSE.is_null() {
                (*VTABLE_SPARSE).get(type_id as u32)
            } else {
                None
            };
            if let Some(entry) = entry
                && (slot_index as usize) < entry.len
            {
                return *entry.slots.add(slot_index as usize);
            }
        }
    }
    vtable_lookup_slow(obj_ptr, slot_index)
}

/// `haxe_vtable_lookup` for a receiver whose static class the compiler knew;
/// the class only guides compile-time devirtualization.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_vtable_lookup_in(obj_ptr: *const u8, slot_index: i32, _class: i32) -> i64 {
    haxe_vtable_lookup(obj_ptr, slot_index)
}

#[cold]
#[inline(never)]
fn vtable_lookup_slow(obj_ptr: *const u8, slot_index: i32) -> i64 {
    if obj_ptr.is_null() {
        crate::exception::throw_with_message(format!(
            "interface call on a null receiver (vtable slot {slot_index}) — \
             the interface value was null or was never wrapped in a fat pointer"
        ));
    }
    let type_id = unsafe { *(obj_ptr as *const i64) } as usize;
    let slot = slot_index as usize;

    unsafe {
        // `RAYZOR_VTABLE_STATS=1` counts which path each dispatch takes. The
        // flat table is an array index; the registry fallback takes a read lock
        // and hashes, so a dispatch landing there costs orders of magnitude
        // more and nothing distinguishes the two from outside.
        //
        // Counted only when asked. An atomic read-modify-write on a line every
        // thread dispatches through is not a diagnostic anyone is paying for
        // by default.
        let stats = vtable_stats_enabled();
        if stats {
            VT_CALLS.fetch_add(1, Ordering::Relaxed);
        }
        let _t_in = stats.then(std::time::Instant::now);
        if stats && VT_CALLS.load(Ordering::Relaxed).is_multiple_of(1_000_000) {
            eprintln!(
                "[vtable] calls={} slow_path={} flat_rebuilds={} ns_total={} ns_avg={} ns_max_single={}",
                VT_CALLS.load(Ordering::Relaxed),
                VT_SLOW.load(Ordering::Relaxed),
                VT_REBUILD.load(Ordering::Relaxed),
                VT_NANOS.load(Ordering::Relaxed),
                VT_NANOS.load(Ordering::Relaxed) / VT_CALLS.load(Ordering::Relaxed).max(1),
                VT_MAX_NANOS.load(Ordering::Relaxed)
            );
        }
        let _guard = ();
        // Lazy freeze on first call
        if VTABLE_FLAT.is_null() {
            if stats {
                VT_REBUILD.fetch_add(1, Ordering::Relaxed);
            }
            ensure_flat_vtable();
        }
        if !VTABLE_FLAT.is_null() {
            let flat = &*VTABLE_FLAT;
            if type_id < flat.len() {
                let entry = &flat[type_id];
                if slot < entry.len {
                    let v = *entry.slots.add(slot);
                    let ns = _t_in.map_or(0, |t| t.elapsed().as_nanos() as u64);
                    if stats {
                        VT_NANOS.fetch_add(ns, Ordering::Relaxed);
                    }
                    if ns > VT_MAX_NANOS.load(Ordering::Relaxed) {
                        VT_MAX_NANOS.store(ns, Ordering::Relaxed);
                        if ns > 1_000_000 && stats {
                            eprintln!(
                                "[vtable] SLOW call #{} took {}ms on {:?} (type_id={} slot={})",
                                VT_CALLS.load(Ordering::Relaxed),
                                ns / 1_000_000,
                                std::thread::current().id(),
                                type_id,
                                slot
                            );
                        }
                    }
                    return v;
                }
            } else if !VTABLE_SPARSE.is_null() {
                // Outlier type_id (bigger than the dense cap): frozen at the
                // same freeze as the flat table, read without a lock.
                let sparse = &*VTABLE_SPARSE;
                if let Some(entry) = sparse.get(type_id as u32)
                    && slot < entry.len
                {
                    let v = *entry.slots.add(slot);
                    VT_NANOS.fetch_add(
                        _t_in.map_or(0, |t| t.elapsed().as_nanos() as u64),
                        Ordering::Relaxed,
                    );
                    return v;
                }
            }
        }
    }

    // Slow path fallback
    if vtable_stats_enabled() {
        VT_SLOW.fetch_add(1, Ordering::Relaxed);
    }
    let registry = VTABLE_REGISTRY.read().unwrap();
    if let Some(map) = registry.as_ref()
        && let Some(vtable) = map.get(&(type_id as u32))
    {
        if slot < vtable.len() {
            let v = vtable[slot];
            if v != 0 {
                return v;
            }
            let inherited = inherit_vtable_slots(map, type_id as u32, vtable);
            if inherited[slot] != 0 {
                return inherited[slot];
            }
        }
        crate::exception::throw_with_message(format!(
            "interface dispatch: vtable slot {slot} out of range for type_id \
                 {type_id} (vtable has {} slots)",
            vtable.len()
        ));
    }
    // A class with no virtual methods of its own has no table; it dispatches
    // through its nearest registered ancestor's.
    if let Some(map) = registry.as_ref() {
        let super_of = |id: u32| {
            get_type_info(TypeId(id)).and_then(|t| t.class_info.and_then(|c| c.super_type_id))
        };
        let mut parent = super_of(type_id as u32);
        for _ in 0..32 {
            let Some(pid) = parent else { break };
            if let Some(vtable) = map.get(&pid) {
                if let Some(&v) = inherit_vtable_slots(map, pid, vtable).get(slot)
                    && v != 0
                {
                    return v;
                }
                break;
            }
            parent = super_of(pid);
        }
    }
    crate::exception::throw_with_message(format!(
        "interface dispatch: no vtable registered for type_id {type_id} \
         (slot {slot}) — the receiver is not a registered class instance, or \
         its object header was overwritten"
    ));
}

/// Boxed metadata objects, kept alive for the lifetime of the loaded program.
static RUNTIME_METADATA: RwLock<Option<HashMap<(u32, String), usize>>> = RwLock::new(None);

pub fn register_runtime_metadata(type_id: u32, kind: &str, json: &str) {
    let string =
        crate::haxe_string::HaxeString::from_parts(json.as_ptr() as *mut u8, json.len(), 0);
    let value = crate::json::haxe_json_parse(&string as *const _ as *const u8);
    RUNTIME_METADATA
        .write()
        .unwrap()
        .get_or_insert_with(HashMap::new)
        .insert((type_id, kind.to_owned()), value as usize);
}

fn runtime_metadata(type_id: i64, kind: &str) -> *mut u8 {
    if let Some(value) = RUNTIME_METADATA
        .read()
        .unwrap()
        .as_ref()
        .and_then(|map| map.get(&(type_id as u32, kind.to_owned())).copied())
    {
        return value as *mut u8;
    }
    let empty = b"{}";
    let string = crate::haxe_string::HaxeString::from_parts(empty.as_ptr() as *mut u8, 2, 0);
    crate::json::haxe_json_parse(&string as *const _ as *const u8)
}
#[unsafe(no_mangle)]
pub extern "C" fn haxe_meta_get_type(type_id: i64) -> *mut u8 {
    runtime_metadata(type_id, "type")
}
#[unsafe(no_mangle)]
pub extern "C" fn haxe_meta_get_fields(type_id: i64) -> *mut u8 {
    runtime_metadata(type_id, "fields")
}
#[unsafe(no_mangle)]
pub extern "C" fn haxe_meta_get_statics(type_id: i64) -> *mut u8 {
    runtime_metadata(type_id, "statics")
}

#[cfg(test)]
mod value_tag_tests {
    use super::*;

    #[test]
    fn erased_slots_preserve_raw_strings_and_null_enum_parameters() {
        let text = unsafe { alloc_haxe_string("bar") };
        assert_eq!(
            crate::closure_entries::haxe_dynamic_to_slot(text.cast()),
            text as i64
        );
        let boxed = haxe_box_haxestring_ptr(text);
        assert_eq!(
            crate::closure_entries::haxe_dynamic_to_slot(boxed),
            text as i64
        );
        let cell = create_enum_value_from_slots(0, 1, &[ParamType::NullInt], &[0], true);
        assert_eq!(unsafe { *((cell as *const i64).add(1)) }, NULL_INT);
    }

    #[test]
    fn generic_array_metadata_keeps_float_slots_and_shared_storage() {
        let mut array = crate::haxe_array::HaxeArray {
            ptr: std::ptr::null_mut(),
            len: 0,
            cap: 0,
            elem_size: 8,
            flags: 0,
        };
        crate::haxe_array::haxe_array_new(&mut array, 8);
        crate::haxe_array::haxe_array_push_f64(&mut array, 1.5);
        let boxed = haxe_box_generic_ptr(
            (&mut array as *mut crate::haxe_array::HaxeArray) as i64,
            ValueTag::Array as i32,
            7 | (4 << 8),
        );
        assert_eq!(boxed_array_slot_layout(boxed), Some(4));
        assert_eq!(
            crate::haxe_array::haxe_array_get_erased(boxed, 0, 2),
            1.5f64.to_bits()
        );
        crate::haxe_array::haxe_array_set_f64(&mut array, 0, -2.5);
        assert_eq!(
            crate::haxe_array::haxe_array_get_erased(boxed, 0, 2),
            (-2.5f64).to_bits()
        );
        assert_eq!(
            haxe_unbox_reference_ptr(boxed),
            (&mut array as *mut crate::haxe_array::HaxeArray).cast()
        );
        assert!(haxe_box_generic_ptr(0, ValueTag::Array as i32, 7 | (4 << 8)).is_null());
    }

    #[test]
    fn reflected_generic_enum_parameters_keep_their_concrete_boxes() {
        let type_id = 61_301;
        register_enum_from_mir(
            type_id,
            "CapturedParameter",
            &[("Payload".to_owned(), 1, vec![ParamType::Int])],
        );
        let make = |text: &str| {
            let string = unsafe { alloc_haxe_string(text) };
            let boxed = haxe_box_haxestring_ptr(string);
            let cell = create_enum_value_from_slots(0, 1, &[ParamType::Int], &[boxed as i64], true);
            register_reflected_enum_value(cell, type_id);
            (cell, boxed)
        };
        let (a, boxed) = make("hello");
        let (b, _) = make("hello");
        let (c, _) = make("other");
        assert_eq!(format_enum_boxed(type_id, a as *const u8), "Payload(hello)");
        assert!(haxe_type_enum_eq(a, b, type_id as i32, 0));
        assert!(!haxe_type_enum_eq(a, c, type_id as i32, 0));
        let parameters = haxe_enum_get_parameters(type_id, a, 1);
        assert_eq!(
            crate::haxe_array::haxe_array_get_i64(parameters, 0),
            boxed as i64
        );
    }

    #[test]
    fn erased_reference_boxing_preserves_function_boxes() {
        let mut closure = [0i64; 2];
        let boxed = haxe_box_function_ptr(closure.as_mut_ptr().cast());
        let returned = haxe_box_typed_ptr(boxed as i64, ValueTag::Reference as i32);
        assert_eq!(returned, boxed);
        assert!(crate::reflect::haxe_reflect_is_function(returned));
        assert_eq!(
            haxe_unbox_generic_return(returned, ValueTag::Dynamic as i32),
            boxed as i64
        );
    }

    #[test]
    fn generic_refinements_preserve_boxed_float_and_string_values() {
        use crate::haxe_string::HaxeString;

        let dynamic = ValueTag::Dynamic as i32;
        let float = ValueTag::Float as i32;
        let string = ValueTag::String as i32;
        for value in [12.5_f64, 7.5, 0.0, -0.0] {
            let bits = value.to_bits() as i64;
            assert_eq!(haxe_adapt_generic_value(bits, float, float, 0), bits);
            let boxed = heap_float_box(value) as i64;
            assert_eq!(haxe_adapt_generic_value(boxed, dynamic, float, 0), bits);
            assert_eq!(haxe_adapt_generic_value(boxed, dynamic, dynamic, 0), boxed);
        }
        let left = heap_float_box(0.0) as i64;
        let right = heap_float_box(-0.0) as i64;
        assert_eq!(
            crate::reflect::haxe_reflect_compare_typed(left, right, dynamic),
            0
        );
        let mut a_bytes = b"equal text".to_vec();
        let mut b_bytes = b"equal text".to_vec();
        let mut a = HaxeString::from_parts(a_bytes.as_mut_ptr(), a_bytes.len(), a_bytes.capacity());
        let mut b = HaxeString::from_parts(b_bytes.as_mut_ptr(), b_bytes.len(), b_bytes.capacity());
        let left = haxe_adapt_generic_value(&mut a as *mut HaxeString as i64, string, dynamic, 0);
        let right = haxe_adapt_generic_value(&mut b as *mut HaxeString as i64, string, dynamic, 0);
        assert_eq!(
            crate::reflect::haxe_reflect_compare_typed(left, right, dynamic),
            0
        );
    }

    #[test]
    fn recursive_stringification_releases_its_active_path() {
        let object = crate::anon_object::rayzor_anon_new(crate::anon_object::DYNAMIC_SHAPE, 0);
        let boxed = haxe_box_reference_ptr(object, crate::anon_object::TYPE_ANON_OBJECT.0);
        crate::anon_object::rayzor_anon_set_field(object, b"rec".as_ptr(), 3, boxed);
        for _ in 0..2 {
            let text = unsafe { anon_object_to_string(object) };
            let bytes = unsafe { std::slice::from_raw_parts(text.ptr, text.len) };
            assert_eq!(bytes, b"{rec: <...>}");
        }
        let mut array = crate::haxe_array::HaxeArray {
            ptr: std::ptr::null_mut(),
            len: 0,
            cap: 0,
            elem_size: 8,
            flags: 0,
        };
        crate::haxe_array::haxe_array_new(&mut array, 8);
        let ptr = (&mut array as *mut crate::haxe_array::HaxeArray).cast();
        let boxed = haxe_box_array_ptr(ptr, 0);
        crate::haxe_array::haxe_array_push_i64(&mut array, boxed as i64);
        assert_eq!(array_text_with_layout(ptr, 0), "[<...>]");
        assert_eq!(array_text_with_layout(ptr, 0), "[<...>]");
    }

    #[test]
    fn erased_return_opens_scalar_and_reference_boxes() {
        assert_eq!(haxe_unbox_erased_return(box_int_heap(-7)), -7);
        for value in [1, 0x1_ffff_ffff, -0x8000_0001] {
            assert_eq!(haxe_unbox_erased_return(haxe_box_int64_ptr(value)), value);
        }
        let type_id = stable_class_type_id("haxe.___Int64");
        register_class_from_mir(
            type_id,
            "haxe.___Int64",
            None,
            &["high".to_owned(), "low".to_owned()],
            &[ParamType::Int, ParamType::Int],
            &[],
        );
        let mut native_integer = [type_id as i64, 1, -1];
        let native_pointer = native_integer.as_mut_ptr().cast::<u8>();
        assert_eq!(
            haxe_unbox_erased_return(native_pointer),
            native_pointer as i64
        );
        assert_eq!(haxe_unbox_int_ptr(native_pointer), 0x1_ffff_ffff);
        assert_eq!(haxe_unbox_erased_return(haxe_box_bool_ptr(true)), 1);
        assert_eq!(
            haxe_unbox_erased_return(heap_float_box(1.5)),
            1.5f64.to_bits() as i64
        );
        let mut object = [0x1234_5678i64, 99];
        let ptr = object.as_mut_ptr().cast::<u8>();
        assert_eq!(haxe_unbox_erased_return(ptr), ptr as i64);
        assert_eq!(
            haxe_unbox_erased_return(haxe_box_reference_ptr(ptr, object[0] as u32)),
            ptr as i64
        );
        let mut empty = [0i64, 0, 0, 8, 0];
        let ptr = empty.as_mut_ptr().cast::<u8>();
        assert_eq!(haxe_unbox_erased_return(ptr), ptr as i64);
        assert_eq!(haxe_unbox_reference_ptr(ptr), ptr);
        let mut nonempty = [0x3_0000_0100i64, 2, 2, 8, 0];
        let ptr = nonempty.as_mut_ptr().cast::<u8>();
        assert_eq!(haxe_unbox_reference_ptr(ptr), ptr);
        let string = unsafe { alloc_haxe_string("raw string") };
        assert_eq!(haxe_unbox_reference_ptr(string), string);
        assert_eq!(
            haxe_unbox_reference_ptr(haxe_box_haxestring_ptr(string)),
            string
        );
    }

    #[test]
    fn generic_dynamic_returns_keep_their_boxes() {
        let boxed = heap_float_box(1.5);
        assert_eq!(
            haxe_unbox_generic_return(boxed, ValueTag::Dynamic as i32),
            boxed as i64
        );
        assert_eq!(
            haxe_unbox_generic_return(boxed, ValueTag::Float as i32),
            1.5f64.to_bits() as i64
        );
    }

    #[test]
    fn dynamic_enum_equality_compares_boxed_payloads() {
        let type_id = 0x7331_0502;
        register_enum_from_mir(
            type_id,
            "DynamicEqualityEnum",
            &[("Payload".to_owned(), 1, vec![ParamType::Int])],
        );
        let mut left = [i64::from(type_id) << 32, 9];
        let mut right = [i64::from(type_id) << 32, 9];
        let left = left.as_mut_ptr().cast::<u8>();
        let right = right.as_mut_ptr().cast::<u8>();
        let boxed_left = haxe_box_reference_ptr(left, type_id);
        let boxed_right = haxe_box_reference_ptr(right, type_id);
        assert!(haxe_type_enum_eq(
            boxed_left as i64,
            boxed_right as i64,
            0,
            0
        ));
        assert!(haxe_type_enum_eq(boxed_left as i64, right as i64, 0, 0));
        assert!(haxe_type_enum_eq(
            boxed_left as i64,
            right as i64,
            type_id as i32,
            0
        ));
        assert_eq!(haxe_type_enum_index(boxed_left as i64, type_id as i32), 0);
        unsafe { *right.cast::<i64>().add(1) = 10 };
        assert!(!haxe_type_enum_eq(
            boxed_left as i64,
            boxed_right as i64,
            0,
            0
        ));
    }

    #[test]
    fn reference_unboxing_preserves_raw_enum_and_anon_values() {
        let type_id = 0x7331_0501;
        register_enum_from_mir(
            type_id,
            "ReferenceUnboxingEnum",
            &[("Payload".to_owned(), 1, vec![ParamType::Int])],
        );
        let mut cell = [i64::from(type_id) << 32, 9];
        let ptr = cell.as_mut_ptr().cast::<u8>();
        assert_eq!(haxe_unbox_reference_ptr(ptr), ptr);
        assert_eq!(haxe_unbox_erased_return(ptr), ptr as i64);
        assert_eq!(
            haxe_unbox_reference_ptr(haxe_box_reference_ptr(ptr, type_id)),
            ptr
        );
        let anon = crate::anon_object::rayzor_anon_new(0, 0);
        assert_eq!(haxe_unbox_reference_ptr(anon), anon);
        let typed = haxe_box_typed_ptr(anon as i64, ValueTag::Reference as i32);
        assert_eq!(
            dynamic_box_at(typed).unwrap().type_id,
            crate::anon_object::TYPE_ANON_OBJECT
        );
        assert_eq!(
            haxe_unbox_reference_ptr(haxe_box_reference_ptr(anon, 6)),
            anon
        );
    }

    #[test]
    fn reflected_enum_creation_unboxes_marked_object_arguments() {
        let anon = crate::anon_object::rayzor_anon_new(0, 0);
        for tag in [0, crate::anon_object::TYPE_ANON_OBJECT.0] {
            let boxed = haxe_box_reference_ptr(anon, tag);
            let cell =
                create_enum_value_from_slots(0, 1, &[ParamType::Object], &[boxed as i64], true);
            assert_eq!(unsafe { *(cell as *const i64).add(1) }, anon as i64);
        }
    }

    #[test]
    fn erased_iterator_keeps_its_existing_handle() {
        let mut handle = [0x52_5A_49_54_45_52_00_01i64, 0, 0, 0, 0, 0];
        let ptr = handle.as_mut_ptr().cast::<u8>();
        assert_eq!(
            haxe_iter_handle_from_dynamic(ptr, handle[0], 0, 0, 0, 0),
            ptr
        );
    }

    #[test]
    fn erased_iterator_rejects_scalar_bits() {
        for bits in [0, 42, u32::MAX as u64, 1.5f64.to_bits()] {
            assert!(haxe_iter_handle_from_dynamic(bits as *mut u8, 0, 0, 0, 0, 0).is_null());
        }
    }

    // The discriminants are the wire format between the compiler's
    // `IrType::value_tag` and the two runtime entry points that take a
    // `type_tag`. Changing one without the other silently misreads values.
    #[test]
    fn wire_values_are_fixed() {
        assert_eq!(ValueTag::Unresolved as i32, 0);
        assert_eq!(ValueTag::Int as i32, 1);
        assert_eq!(ValueTag::Bool as i32, 2);
        assert_eq!(ValueTag::Float as i32, 4);
        assert_eq!(ValueTag::String as i32, 5);
        assert_eq!(ValueTag::Reference as i32, 6);
        assert_eq!(ValueTag::Function as i32, 9);
        assert_eq!(ValueTag::NullInt as i32, 10);
        assert_eq!(ValueTag::from_i32(10), Some(ValueTag::NullInt));
        assert_eq!(ValueTag::Enum as i32, 11);
        assert_eq!(ValueTag::from_i32(11), Some(ValueTag::Enum));
        assert_eq!(ValueTag::Dynamic as i32, 12);
        assert_eq!(ValueTag::from_i32(12), Some(ValueTag::Dynamic));
    }

    // ValueTag and TypeId are different spaces. Where they collide, a reader
    // that confuses them gets a wrong answer rather than a crash, so pin it.
    #[test]
    fn tag_space_is_not_the_type_id_space() {
        assert_ne!(ValueTag::Int as u32, TYPE_INT.0);
        assert_eq!(ValueTag::Int as u32, TYPE_NULL.0);
    }

    #[test]
    fn unknown_tags_have_no_variant() {
        assert_eq!(ValueTag::from_i32(3), None);
        assert_eq!(ValueTag::from_i32(7), None);
        assert_eq!(ValueTag::from_i32(-1), None);
    }
}

#[cfg(test)]
mod channel_unbox_tests {
    use super::*;

    // The null-safety crux the whole uniform-boxing scheme exists for:
    // a sent 0 is a real non-null box that unboxes to 0, and must stay
    // distinct from an empty channel (a null box).
    #[test]
    fn boxed_zero_is_not_empty() {
        let boxed = haxe_box_int_ptr(0);
        assert!(
            !boxed.is_null(),
            "boxed 0 must be a real heap box, not null"
        );
        assert_eq!(haxe_channel_unbox_erased(boxed), 0);
        assert_eq!(haxe_channel_unbox_erased(std::ptr::null_mut()), 0);
    }

    #[test]
    fn numeric_prims_return_value() {
        assert_eq!(haxe_channel_unbox_erased(haxe_box_int_ptr(42)), 42);
        assert_eq!(haxe_channel_unbox_erased(haxe_box_float_ptr(2.5)), 2); // f64->i64 trunc
        assert_eq!(haxe_channel_unbox_erased(haxe_box_bool_ptr(false)), 0);
        assert_eq!(haxe_channel_unbox_erased(haxe_box_bool_ptr(true)), 1);
    }

    #[test]
    fn reference_returns_raw_payload_ptr() {
        let mut obj: u64 = 0xABCD;
        let obj_ptr = &mut obj as *mut u64 as *mut u8;
        // Real class id (>= 6) — not a numeric prim tag — must round-trip the ptr.
        let boxed = haxe_box_reference_ptr(obj_ptr, 1000);
        assert_eq!(haxe_channel_unbox_erased(boxed), obj_ptr as i64);
    }
}

/// A Float in a heap box: what a foreign producer hands over, whatever the
/// build's own representation of a Dynamic Float.
#[cfg(test)]
fn heap_float_box(value: f64) -> *mut u8 {
    Box::into_raw(Box::new(haxe_box_float(value))) as *mut u8
}

#[cfg(test)]
mod null_int_tests {
    use super::*;

    #[test]
    fn null_is_outside_int_and_reads_as_zero() {
        assert!(i32::try_from(NULL_INT).is_err());
        assert_eq!(NULL_INT as i32, 0);
    }

    #[test]
    fn null_round_trips_through_dynamic() {
        assert!(haxe_null_int_to_dynamic(NULL_INT).is_null());
        assert_eq!(haxe_null_int_from_dynamic(std::ptr::null_mut()), NULL_INT);
        let null_box = Box::into_raw(Box::new(haxe_box_null())) as *mut u8;
        assert_eq!(haxe_null_int_from_dynamic(null_box), NULL_INT);
        assert_eq!(
            haxe_null_int_from_dynamic(NULL_INT as usize as *mut u8),
            NULL_INT
        );
    }

    // Zero is a value, not null: the distinction the unboxed form exists for.
    #[test]
    fn values_round_trip_through_dynamic() {
        for v in [0i64, 1, -1, i32::MAX as i64, i32::MIN as i64] {
            let boxed = haxe_null_int_to_dynamic(v);
            assert!(!boxed.is_null());
            assert_eq!(haxe_unbox_int_ptr(boxed), v);
            assert_eq!(haxe_null_int_from_dynamic(boxed), v);
        }
    }

    #[test]
    fn null_int_tag_reads_the_sentinel_as_null() {
        let tag = ValueTag::NullInt as i32;
        assert!(haxe_box_typed_ptr(NULL_INT, tag).is_null());
        assert_eq!(haxe_unbox_int_ptr(haxe_box_typed_ptr(-3, tag)), -3);
        assert!(haxe_dynamic_equals_typed(
            NULL_INT,
            tag,
            std::ptr::null_mut()
        ));
        assert!(!haxe_dynamic_equals_typed(0, tag, std::ptr::null_mut()));
        assert!(haxe_dynamic_equals_typed(7, tag, haxe_box_int_ptr(7)));
        assert!(!haxe_dynamic_equals_typed(
            NULL_INT,
            tag,
            haxe_box_int_ptr(0)
        ));
    }

    #[test]
    fn producers_return_null_int() {
        use crate::haxe_sys::{haxe_string_char_code_at_null_int, haxe_string_from_string};
        let parse =
            |s: &str| haxe_std_parse_int_null_int(haxe_string_from_string(s.as_ptr(), s.len()));
        assert_eq!(parse("42"), 42);
        assert_eq!(parse("-7"), -7);
        assert_eq!(parse("0"), 0);
        assert_eq!(parse("x"), NULL_INT);
        assert_eq!(parse(""), NULL_INT);
        assert_eq!(haxe_std_parse_int_null_int(std::ptr::null()), NULL_INT);
        let abc = haxe_string_from_string(b"abc".as_ptr(), 3);
        assert_eq!(haxe_string_char_code_at_null_int(abc, 1), 98);
        assert_eq!(haxe_string_char_code_at_null_int(abc, 3), NULL_INT);
        assert_eq!(haxe_string_char_code_at_null_int(abc, -1), NULL_INT);
        assert_eq!(
            haxe_string_char_code_at_null_int(std::ptr::null(), 0),
            NULL_INT
        );
    }

    #[test]
    fn foreign_boxes_and_raw_scalars_read_as_int() {
        assert_eq!(haxe_null_int_from_dynamic(heap_float_box(2.5)), 2);
        assert_eq!(haxe_null_int_from_dynamic(haxe_box_bool_ptr(true)), 1);
        assert_eq!(haxe_null_int_from_dynamic(7usize as *mut u8), 7);
    }
}

#[cfg(all(test, unix))]
mod box_recognition_tests {
    use super::*;

    /// A string whose bytes start on a 4 GiB boundary has a first word with
    /// zero low bits, the void tag, and is still a string.
    #[test]
    fn a_string_at_a_4gib_boundary_is_not_a_box() {
        const PAGE: usize = 4096;
        let page = (0x11usize..0x40)
            .map(|high| high << 32)
            .map(|at| unsafe {
                libc::mmap(
                    at as *mut libc::c_void,
                    PAGE,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_PRIVATE | libc::MAP_ANON,
                    -1,
                    0,
                )
            })
            .find(|p| *p as usize & 0xffff_ffff == 0 && !p.is_null());
        // The kernel may honour none of the hints.
        let Some(page) = page else { return };
        unsafe { std::ptr::copy_nonoverlapping(b"hello".as_ptr(), page.cast(), 5) };
        let s = crate::haxe_sys::haxe_string_literal(page.cast(), 5);
        assert!(!has_box_word(s.cast()));
    }

    #[test]
    fn a_box_is_recognised_in_memory_that_held_other_bytes() {
        for value in 0..64 {
            let junk = Box::into_raw(Box::new([!0u64; 2]));
            drop(unsafe { Box::from_raw(junk) });
            let boxed = box_int_heap(value);
            let d = dynamic_box_at(boxed).expect("an Int box");
            assert_eq!(d.type_id, TYPE_INT);
            assert!(has_box_word(boxed));
        }
    }
}
