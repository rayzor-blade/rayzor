//! Haxe Array runtime implementation
//!
//! Generic dynamic array supporting any element type
//! Memory layout: [length: usize, capacity: usize, elements...]

use crate::haxe_string::HaxeString;
use log::debug;
use std::alloc::{Layout, alloc, dealloc, realloc};
use std::ptr;

/// Haxe Array representation (generic via element size)
#[repr(C)]
#[derive(Copy, Clone)]
pub struct HaxeArray {
    pub ptr: *mut u8,     // Pointer to array data
    pub len: usize,       // Number of elements
    pub cap: usize,       // Capacity (number of elements)
    pub elem_size: usize, // Size of each element in bytes
    /// HAXE_ARRAY_VIEW and future bits; compiled code stores inline only
    /// while this is zero.
    pub flags: usize,
}

/// A `Bytes.getData()` view: stores must keep the byte buffer in sync, so
/// they go through `haxe_array_set_*`.
pub const HAXE_ARRAY_VIEW: usize = 1;

/// An `Array<Int>` that has been handed to an `Array<Any>`/`Array<Dynamic>`
/// slot: a Float pushed through that view is stored as an Int.
pub const HAXE_ARRAY_INT_ELEMS: usize = 2;

/// Slots are Dynamic boxes even when accessed through a concrete array type.
pub const HAXE_ARRAY_BOXED_ELEMS: usize = 4;

/// The upper bytes describe raw slots exposed through an erased array view.
pub const HAXE_ARRAY_SLOT_LAYOUT: usize = 8;

/// Bits 56..63: the elements' native kind, as an `erased_array_slot_layout`
/// code, recorded for erased code that moves words in and out. Compiled
/// concrete code ignores them: every bit that keeps it off the inline path
/// lies in the low 32 bits, which is all its plain test reads.
pub const HAXE_ARRAY_KIND_SHIFT: u32 = 56;
pub const HAXE_ARRAY_KIND_MASK: usize = 0xff << HAXE_ARRAY_KIND_SHIFT;

/// Record `kind` as `arr`'s native element kind unless one is set.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_mark_elem_kind(arr: *mut HaxeArray, kind: u64) {
    if arr.is_null() || kind == 0 {
        return;
    }
    unsafe {
        if (*arr).flags & HAXE_ARRAY_KIND_MASK == 0 {
            (*arr).flags |= ((kind as usize) & 0xff) << HAXE_ARRAY_KIND_SHIFT;
        }
    }
}

/// The native element kind: recorded, else the erased-view layout's.
fn elem_kind(array: &HaxeArray) -> u64 {
    match (array.flags & HAXE_ARRAY_KIND_MASK) >> HAXE_ARRAY_KIND_SHIFT {
        0 => stored_slot_layout(array).map_or(0, |layout| layout & 0xff),
        kind => kind as u64,
    }
}

/// The element kind a word tag's hint names, 0 when it names none.
fn hinted_kind(tag: i32) -> u64 {
    use crate::type_system::ValueTag;
    match ValueTag::from_i32((tag >> 8) & 0xff) {
        Some(ValueTag::Int) => 3,
        Some(ValueTag::Float) => 4,
        Some(ValueTag::Bool) => 2,
        Some(ValueTag::NullInt) => 8,
        Some(ValueTag::Int64) => 9,
        Some(ValueTag::String) => 5,
        Some(
            ValueTag::Reference
            | ValueTag::Interface
            | ValueTag::Function
            | ValueTag::Enum
            | ValueTag::Array,
        ) => 6,
        _ => 0,
    }
}

/// Record the hinted kind of a word access on an array with none.
fn apply_kind_hint(array: *mut HaxeArray, tag: i32) {
    if unsafe { elem_kind(&*array) } == 0 {
        haxe_array_mark_elem_kind(array, hinted_kind(tag));
    }
}

/// A native slot as an erased-slot word.
fn slot_to_word(array: &HaxeArray, bits: i64) -> i64 {
    if array.flags & HAXE_ARRAY_BOXED_ELEMS != 0 {
        return crate::erased_word::haxe_word_from_dynamic(bits as *mut u8) as i64;
    }
    slot_word_of_kind(bits, elem_kind(array))
}

/// A native slot of element kind `kind` as a word; a reference is itself.
fn slot_word_of_kind(bits: i64, elem: u64) -> i64 {
    use crate::erased_word::*;
    let null_int = bits == crate::type_system::NULL_INT;
    (match elem {
        2 => encode_bool(bits != 0),
        3 | 8 if null_int => 0,
        3 | 8 => encode_int(bits as i32),
        4 => encode_float(f64::from_bits(bits as u64)),
        9 => crate::type_system::haxe_box_int64_ptr(bits) as u64,
        _ => bits as u64,
    }) as i64
}

/// An erased-slot word as `array`'s native slot. An array with no recorded
/// kind takes the first scalar word's. Only the raw pointer is used, since
/// recording the kind writes the header.
fn word_to_slot(array: *mut HaxeArray, word: i64) -> i64 {
    use crate::erased_word::*;
    let word = word as u64;
    let (boxed, mut kind_code) = unsafe {
        (
            (*array).flags & HAXE_ARRAY_BOXED_ELEMS != 0,
            elem_kind(&*array),
        )
    };
    if boxed {
        return haxe_word_to_dynamic(word) as i64;
    }
    if kind_code == 0 {
        kind_code = match kind(word) {
            WordKind::Int => 3,
            WordKind::Float => 4,
            WordKind::Bool => 2,
            // An Int64 comes as its box, and a first one makes the array one.
            WordKind::Reference
                if unsafe { (*array).len == 0 }
                    && crate::type_system::is_int64_box(word as *mut u8) =>
            {
                9
            }
            WordKind::Reference => 0,
        };
        haxe_array_mark_elem_kind(array, kind_code);
    }
    match kind_code {
        2 => i64::from(haxe_word_to_bool(word)),
        3 => i64::from(haxe_word_to_int(word)),
        8 if word == 0 => crate::type_system::NULL_INT,
        8 => i64::from(haxe_word_to_int(word)),
        4 => haxe_word_to_float(word).to_bits() as i64,
        9 => crate::type_system::haxe_unbox_int_ptr(word as *mut u8),
        // A String slot holds the string, not its box.
        5 if word != 0 => crate::type_system::haxe_unbox_generic_return(
            word as *mut u8,
            crate::type_system::ValueTag::String as i32,
        ),
        _ => word as i64,
    }
}

/// `bits` as `arr`'s slot for a write tagged `tag`. The first write to an
/// empty array with no layout records the element tag, whichever writer it is.
fn encode_slot(arr: *mut HaxeArray, bits: i64, tag: i32, metadata: u64) -> i64 {
    if unsafe { (*arr).len == 0 && stored_slot_layout(&*arr).is_none() } {
        haxe_array_init_element_tag(arr, tag);
    }
    // A raw hint's value is the element itself, not a word.
    if crate::erased_word::is_word_tag(tag) && !crate::erased_word::is_raw_hint(tag) {
        apply_kind_hint(arr, tag);
        word_to_slot(arr, bits)
    } else {
        let tag = crate::erased_word::element_tag(tag);
        encode_typed_array_slot(unsafe { &*arr }, bits, tag, metadata)
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_init_element_tag(arr: *mut HaxeArray, tag: i32) {
    let tag = crate::erased_word::element_tag(tag);
    if !arr.is_null() && tag == crate::type_system::ValueTag::Dynamic as i32 {
        unsafe { (*arr).flags |= HAXE_ARRAY_BOXED_ELEMS };
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_mark_slot_layout(arr: *mut HaxeArray, layout: u64) {
    if arr.is_null() {
        return;
    }
    unsafe {
        if (*arr).flags & HAXE_ARRAY_BOXED_ELEMS == 0 {
            (*arr).flags |= HAXE_ARRAY_SLOT_LAYOUT | (layout as usize) << 8;
            if layout == 3 {
                (*arr).flags |= HAXE_ARRAY_INT_ELEMS;
            }
        }
    }
}

pub(crate) fn stored_slot_layout(array: &HaxeArray) -> Option<u64> {
    if array.flags & HAXE_ARRAY_BOXED_ELEMS != 0 {
        Some(0)
    } else if array.flags & HAXE_ARRAY_SLOT_LAYOUT != 0 {
        Some(((array.flags & !HAXE_ARRAY_KIND_MASK) >> 8) as u64)
    } else if array.flags & (HAXE_ARRAY_INT_ELEMS | HAXE_ARRAY_VIEW) != 0 {
        Some(3)
    } else {
        None
    }
}

/// Read shared storage using the caller's element type.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_get_typed(arr: *const HaxeArray, index: i64, tag: i32) -> i64 {
    use crate::type_system::*;
    // A raw hint's reader takes the element itself, not a word.
    let tag = if crate::erased_word::is_raw_hint(tag) {
        crate::erased_word::element_tag(tag)
    } else {
        tag
    };
    let null = if tag == ValueTag::NullInt as i32 {
        NULL_INT
    } else {
        0
    };
    if arr.is_null() || index < 0 {
        return null;
    }
    unsafe {
        let array = &*arr;
        if index as usize >= array.len {
            return null;
        }
        if let Some(byte) = crate::haxe_sys::bytes_data_get(array, index as usize) {
            return match ValueTag::from_i32(tag) {
                Some(ValueTag::Dynamic) => haxe_box_int_ptr(byte) as i64,
                Some(ValueTag::Float) => (byte as f64).to_bits() as i64,
                _ => byte,
            };
        }
        let bits = ptr::read_unaligned(array.ptr.add(index as usize * 8).cast::<i64>());
        if crate::erased_word::is_word_tag(tag) {
            apply_kind_hint(arr as *mut HaxeArray, tag);
            // A reader with no hint, or a Dynamic one, cannot tell a String
            // from another reference, so it gets the String's box.
            let dynamic_reader = matches!(
                ValueTag::from_i32(crate::erased_word::element_tag(tag)),
                Some(ValueTag::Unresolved | ValueTag::Dynamic)
            );
            if dynamic_reader && elem_kind(&*arr) == 5 && bits != 0 {
                return box_erased_array_slot(bits as u64, 5) as i64;
            }
            return slot_to_word(&*arr, bits);
        }
        if tag == ValueTag::Unresolved as i32 {
            return if array.flags & HAXE_ARRAY_BOXED_ELEMS != 0 {
                haxe_unbox_erased_return(bits as *mut u8)
            } else {
                bits
            };
        }
        let Some(layout) = stored_slot_layout(array) else {
            return bits;
        };
        let same_layout = match ValueTag::from_i32(tag) {
            Some(ValueTag::Int) => layout & 0xff == 3,
            Some(ValueTag::Bool) => layout & 0xff == 2,
            Some(ValueTag::Float) => layout & 0xff == 4,
            Some(ValueTag::String) => layout & 0xff == 5,
            Some(
                ValueTag::Reference | ValueTag::Enum | ValueTag::Function | ValueTag::Interface,
            ) => layout & 0xff == 6,
            Some(ValueTag::Array) => layout & 0xff == 7,
            Some(ValueTag::NullInt) => matches!(layout & 0xff, 3 | 8),
            Some(ValueTag::Int64) => layout & 0xff == 9,
            _ => false,
        };
        if same_layout {
            return bits;
        }
        let value = box_erased_array_slot(bits as u64, layout);
        match ValueTag::from_i32(tag) {
            Some(ValueTag::Int | ValueTag::Int64) => haxe_unbox_int_ptr(value),
            Some(ValueTag::Bool) => i64::from(haxe_unbox_bool_ptr(value)),
            Some(ValueTag::Float) => haxe_unbox_float_ptr(value).to_bits() as i64,
            Some(ValueTag::NullInt) => haxe_null_int_from_dynamic(value),
            Some(
                ValueTag::String
                | ValueTag::Reference
                | ValueTag::Array
                | ValueTag::Enum
                | ValueTag::Function
                | ValueTag::Interface,
            ) => haxe_unbox_reference_ptr(value) as i64,
            _ => value as i64,
        }
    }
}

fn encode_typed_array_slot(array: &HaxeArray, bits: i64, tag: i32, metadata: u64) -> i64 {
    use crate::type_system::*;
    if array.flags & HAXE_ARRAY_BOXED_ELEMS != 0 {
        return haxe_box_generic_ptr(bits, tag, metadata) as i64;
    }
    if tag == ValueTag::Dynamic as i32
        && let Some(layout) = stored_slot_layout(array)
    {
        let value = bits as *mut u8;
        return match layout & 0xff {
            2 => i64::from(haxe_unbox_bool_ptr(value)),
            3 => haxe_coerce_dynamic_to_int(value),
            4 => haxe_unbox_float_ptr(value).to_bits() as i64,
            8 => haxe_null_int_from_dynamic(value),
            9 => haxe_unbox_int_ptr(value),
            5..=7 => haxe_unbox_reference_ptr(value) as i64,
            _ => bits,
        };
    }
    if array.flags & HAXE_ARRAY_INT_ELEMS != 0 && tag == ValueTag::Float as i32 {
        return f64::from_bits(bits as u64) as i64;
    }
    bits
}

/// Write a concrete element without changing an array's shared storage layout.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_set_typed(
    arr: *mut HaxeArray,
    index: usize,
    bits: i64,
    tag: i32,
    metadata: u64,
) -> bool {
    if arr.is_null() {
        return false;
    }
    let value = encode_slot(arr, bits, tag, metadata);
    if tag == crate::type_system::ValueTag::NullInt as i32
        && unsafe { (*arr).flags & HAXE_ARRAY_BOXED_ELEMS == 0 }
    {
        haxe_array_set_null_int(arr, index, value)
    } else {
        haxe_array_set_i64(arr, index, value)
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_push_typed(
    arr: *mut HaxeArray,
    bits: i64,
    tag: i32,
    metadata: u64,
) -> i32 {
    if arr.is_null() {
        return 0;
    }
    let value = encode_slot(arr, bits, tag, metadata);
    haxe_array_push_i64(arr, value);
    unsafe { (*arr).len as i32 }
}

/// `haxe_array_push_typed` under a second name, for the slow path of the
/// inline form the LLVM tier emits under the first.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_push_typed_slow(
    arr: *mut HaxeArray,
    bits: i64,
    tag: i32,
    metadata: u64,
) -> i32 {
    haxe_array_push_typed(arr, bits, tag, metadata)
}

#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_push_typed_f64(arr: *mut HaxeArray, value: f64) -> i32 {
    if arr.is_null() {
        return 0;
    }
    haxe_array_push_any_f64(arr, value);
    unsafe { (*arr).len as i32 }
}

#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_unshift_typed(
    arr: *mut HaxeArray,
    bits: i64,
    tag: i32,
    metadata: u64,
) {
    if arr.is_null() {
        return;
    }
    let value = encode_slot(arr, bits, tag, metadata);
    haxe_array_unshift(arr, value);
}

#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_insert_typed(
    arr: *mut HaxeArray,
    index: i32,
    bits: i64,
    tag: i32,
    metadata: u64,
) {
    if arr.is_null() {
        return;
    }
    let value = encode_slot(arr, bits, tag, metadata);
    haxe_array_insert(arr, index, (&value as *const i64).cast());
}

#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_take_typed(arr: *mut HaxeArray, from_end: bool, tag: i32) -> i64 {
    if arr.is_null() || unsafe { (*arr).len } == 0 {
        return if crate::erased_word::element_tag(tag)
            == crate::type_system::ValueTag::NullInt as i32
        {
            crate::type_system::NULL_INT
        } else {
            0
        };
    }
    let index = if from_end {
        unsafe { (*arr).len as i64 - 1 }
    } else {
        0
    };
    let value = haxe_array_get_typed(arr, index, tag);
    if from_end {
        haxe_array_pop_i64(arr);
    } else {
        haxe_array_shift(arr);
    }
    value
}

const INITIAL_CAPACITY: usize = 8;

/// Grows `arr` to hold at least `min_cap` elements, doubling from
/// `INITIAL_CAPACITY`; an unallocated array (cap 0) gets a fresh block.
/// False when the allocator fails.
unsafe fn reserve(arr: &mut HaxeArray, min_cap: usize) -> bool {
    if min_cap <= arr.cap {
        return true;
    }
    let mut new_cap = arr.cap.max(INITIAL_CAPACITY);
    while new_cap < min_cap {
        new_cap *= 2;
    }
    let new_size = new_cap * arr.elem_size;
    let new_ptr = unsafe {
        if arr.ptr.is_null() || arr.cap == 0 {
            alloc(Layout::from_size_align_unchecked(new_size, 8))
        } else {
            let old_layout = Layout::from_size_align_unchecked(arr.cap * arr.elem_size, 8);
            realloc(arr.ptr, old_layout, new_size)
        }
    };
    if new_ptr.is_null() {
        return false;
    }
    arr.ptr = new_ptr;
    arr.cap = new_cap;
    true
}

// ============================================================================
// Array Creation
// ============================================================================

/// Create a new empty array
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_new(out: *mut HaxeArray, elem_size: usize) {
    crate::panic_guard::guarded_call(|| unsafe {
        let total_size = INITIAL_CAPACITY * elem_size;
        let layout = Layout::from_size_align_unchecked(total_size, 8);
        let ptr = alloc(layout);

        if ptr.is_null() {
            panic!("Failed to allocate memory for Array");
        }

        (*out).ptr = ptr;
        (*out).len = 0;
        (*out).cap = INITIAL_CAPACITY;
        (*out).elem_size = elem_size;
        (*out).flags = 0;
    })
}

/// Create array from existing elements
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_from_elements(
    out: *mut HaxeArray,
    elements: *const u8,
    count: usize,
    elem_size: usize,
) {
    if count == 0 {
        haxe_array_new(out, elem_size);
        return;
    }

    unsafe {
        let cap = count.max(INITIAL_CAPACITY);
        let total_size = cap * elem_size;
        let layout = Layout::from_size_align_unchecked(total_size, 8);
        let ptr = alloc(layout);

        if ptr.is_null() {
            panic!("Failed to allocate memory for Array");
        }

        // Copy elements
        ptr::copy_nonoverlapping(elements, ptr, count * elem_size);

        (*out).ptr = ptr;
        (*out).len = count;
        (*out).cap = cap;
        (*out).elem_size = elem_size;
        (*out).flags = 0;
    }
}

// ============================================================================
// Array Properties
// ============================================================================

/// Get array length
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_length(arr: *const HaxeArray) -> usize {
    debug!("[haxe_array_length] Called with arr={:?}", arr);
    if arr.is_null() {
        debug!("[haxe_array_length] arr is null, returning 0");
        return 0;
    }
    unsafe {
        let arr_ref = &*arr;
        debug!(
            "[haxe_array_length] arr.len={}, arr.cap={}, arr.elem_size={}, arr.ptr={:?}",
            arr_ref.len, arr_ref.cap, arr_ref.elem_size, arr_ref.ptr
        );

        // If it's an array of pointers (elem_size=8), print first few elements
        if arr_ref.elem_size == 8 && arr_ref.len > 0 && !arr_ref.ptr.is_null() {
            debug!("[haxe_array_length] First few i64 values:");
            let i64_ptr = arr_ref.ptr as *const i64;
            for i in 0..arr_ref.len.min(5) {
                let val = *i64_ptr.add(i);
                debug!("  [{}] = 0x{:x} ({})", i, val, val);
            }
        }

        arr_ref.len
    }
}

// ============================================================================
// Element Access
// ============================================================================

/// Get element at index (copies to out buffer)
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_get(arr: *const HaxeArray, index: usize, out: *mut u8) -> bool {
    if arr.is_null() || out.is_null() {
        return false;
    }

    unsafe {
        let arr_ref = &*arr;
        if index >= arr_ref.len {
            return false;
        }

        if arr_ref.elem_size == 8
            && let Some(value) = crate::haxe_sys::bytes_data_get(arr, index)
        {
            ptr::copy_nonoverlapping((&value as *const i64).cast::<u8>(), out, 8);
            return true;
        }

        let elem_ptr = arr_ref.ptr.add(index * arr_ref.elem_size);
        ptr::copy_nonoverlapping(elem_ptr, out, arr_ref.elem_size);
        true
    }
}

/// Set element at index (copies from data buffer)
/// Auto-expands array if index is beyond current length (Haxe semantics)
/// If data is null, stores zeros (null) at the index
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_set(arr: *mut HaxeArray, index: usize, data: *const u8) -> bool {
    debug!(
        "[haxe_array_set] Called with arr={:?}, index={}, data={:?}",
        arr, index, data
    );
    if arr.is_null() {
        debug!("[haxe_array_set] arr is null, returning false");
        return false;
    }

    // Allow null data - will store zeros (null) at the index
    let store_null = data.is_null();

    unsafe {
        let arr_ref = &mut *arr;
        debug!(
            "[haxe_array_set] arr.len={}, arr.elem_size={}",
            arr_ref.len, arr_ref.elem_size
        );

        // Auto-expand if index is beyond current length
        let new_len = index + 1;
        if new_len > arr_ref.len {
            // Ensure we have enough capacity
            if !reserve(arr_ref, new_len) {
                debug!("[haxe_array_set] Failed to allocate memory");
                return false;
            }

            // Zero-initialize the new elements between old len and index
            if arr_ref.len < new_len {
                let start_offset = arr_ref.len * arr_ref.elem_size;
                let zero_bytes = (new_len - arr_ref.len) * arr_ref.elem_size;
                ptr::write_bytes(arr_ref.ptr.add(start_offset), 0, zero_bytes);
            }

            arr_ref.len = new_len;
            debug!(
                "[haxe_array_set] Auto-expanded array to len={}, cap={}",
                arr_ref.len, arr_ref.cap
            );
        }

        let elem_ptr = arr_ref.ptr.add(index * arr_ref.elem_size);
        if store_null {
            // Store zeros (null) at the index
            debug!(
                "[haxe_array_set] Storing null (zeros) at {:?}, {} bytes",
                elem_ptr, arr_ref.elem_size
            );
            ptr::write_bytes(elem_ptr, 0, arr_ref.elem_size);
        } else {
            debug!(
                "[haxe_array_set] Copying {} bytes from {:?} to {:?}",
                arr_ref.elem_size, data, elem_ptr
            );
            ptr::copy_nonoverlapping(data, elem_ptr, arr_ref.elem_size);
        }
        if arr_ref.elem_size == 8 {
            crate::haxe_sys::bytes_data_set(arr, index, *(elem_ptr as *const i64));
        }
        debug!("[haxe_array_set] Successfully set element, returning true");
        true
    }
}

/// Set element at index by value (i64) - avoids boxing overhead
/// Auto-expands array if index is beyond current length (Haxe semantics)
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_set_i64(arr: *mut HaxeArray, index: usize, value: i64) -> bool {
    if arr.is_null() {
        return false;
    }
    unsafe {
        let arr_ref = &mut *arr;

        // Auto-expand if needed
        let new_len = index + 1;
        if new_len > arr_ref.len {
            if !reserve(arr_ref, new_len) {
                return false;
            }
            // Zero-fill gap
            if arr_ref.len < new_len {
                let start = arr_ref.len * arr_ref.elem_size;
                let bytes = (new_len - arr_ref.len) * arr_ref.elem_size;
                ptr::write_bytes(arr_ref.ptr.add(start), 0, bytes);
            }
            arr_ref.len = new_len;
        }

        let elem_ptr = arr_ref.ptr.add(index * arr_ref.elem_size) as *mut i64;
        *elem_ptr = value;
        if arr_ref.elem_size == 8 {
            crate::haxe_sys::bytes_data_set(arr, index, value);
        }
        true
    }
}

/// Set element at index by value (f64) - avoids boxing overhead
/// Auto-expands array if index is beyond current length (Haxe semantics)
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_set_f64(arr: *mut HaxeArray, index: usize, value: f64) -> bool {
    if arr.is_null() {
        return false;
    }
    unsafe {
        let arr_ref = &mut *arr;

        // Auto-expand if needed
        let new_len = index + 1;
        if new_len > arr_ref.len {
            if !reserve(arr_ref, new_len) {
                return false;
            }
            if arr_ref.len < new_len {
                let start = arr_ref.len * arr_ref.elem_size;
                let bytes = (new_len - arr_ref.len) * arr_ref.elem_size;
                ptr::write_bytes(arr_ref.ptr.add(start), 0, bytes);
            }
            arr_ref.len = new_len;
        }

        let elem_ptr = arr_ref.ptr.add(index * arr_ref.elem_size) as *mut f64;
        *elem_ptr = value;
        true
    }
}

/// Set element at index to null (store zeros)
/// Auto-expands array if index is beyond current length (Haxe semantics)
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_set_null(arr: *mut HaxeArray, index: usize) -> bool {
    if arr.is_null() {
        return false;
    }
    unsafe {
        let arr_ref = &mut *arr;

        // Auto-expand if needed
        let new_len = index + 1;
        if new_len > arr_ref.len {
            if !reserve(arr_ref, new_len) {
                return false;
            }
            if arr_ref.len < new_len {
                let start = arr_ref.len * arr_ref.elem_size;
                let bytes = (new_len - arr_ref.len) * arr_ref.elem_size;
                ptr::write_bytes(arr_ref.ptr.add(start), 0, bytes);
            }
            arr_ref.len = new_len;
        }

        // Write zeros for null
        let elem_ptr = arr_ref.ptr.add(index * arr_ref.elem_size);
        ptr::write_bytes(elem_ptr, 0, arr_ref.elem_size);
        true
    }
}

/// Fill slots `from..to` with `NULL_INT`, the null of an `Array<Null<Int>>`.
unsafe fn fill_null_int(arr: *mut HaxeArray, from: usize, to: usize) {
    unsafe {
        let arr_ref = &mut *arr;
        if arr_ref.elem_size != 8 {
            return;
        }
        let data = arr_ref.ptr as *mut i64;
        for i in from..to.min(arr_ref.len) {
            *data.add(i) = crate::type_system::NULL_INT;
        }
    }
}

/// `haxe_array_set_i64` for an `Array<Null<Int>>`: slots a store past the
/// end opens read as null.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_set_null_int(arr: *mut HaxeArray, index: usize, value: i64) -> bool {
    if arr.is_null() {
        return false;
    }
    let old_len = unsafe { (*arr).len };
    let stored = haxe_array_set_i64(arr, index, value);
    if stored && index > old_len {
        unsafe { fill_null_int(arr, old_len, index) };
    }
    stored
}

/// Get pointer to element (for direct access)
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_get_ptr(arr: *const HaxeArray, index: usize) -> *mut u8 {
    debug!(
        "[haxe_array_get_ptr] Called with arr={:?}, index={}",
        arr, index
    );
    if arr.is_null() {
        debug!("[haxe_array_get_ptr] arr is null, returning null");
        return ptr::null_mut();
    }

    unsafe {
        let arr_ref = &*arr;
        debug!(
            "[haxe_array_get_ptr] arr.len={}, arr.elem_size={}",
            arr_ref.len, arr_ref.elem_size
        );
        if index >= arr_ref.len {
            debug!(
                "[haxe_array_get_ptr] index {} >= len {}, returning null",
                index, arr_ref.len
            );
            return ptr::null_mut();
        }

        let elem_ptr = arr_ref.ptr.add(index * arr_ref.elem_size);
        debug!("[haxe_array_get_ptr] Returning elem_ptr={:?}", elem_ptr);
        elem_ptr
    }
}

// ============================================================================
// Array Modification
// ============================================================================

/// Push element onto array
#[unsafe(no_mangle)]
/// Whether `RAYZOR_ARRAY_GUARD` is set, read once.
///
/// `haxe_array_push` is on the hot path of any array-building program, and a
/// `getenv` there is a scan of the environment block per element appended.
fn array_guard_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("RAYZOR_ARRAY_GUARD").is_some())
}

pub extern "C" fn haxe_array_push(arr: *mut HaxeArray, data: *const u8) {
    debug!(
        "[haxe_array_push] Called with arr={:?}, data={:?}",
        arr, data
    );
    if arr.is_null() || data.is_null() {
        debug!("[haxe_array_push] arr or data is null, returning");
        return;
    }

    // RAYZOR_ARRAY_GUARD=1: trap on an uninitialized header (MallocScribble
    // fills fresh allocations with 0xAA) so a debugger stops with the array
    // address in hand for malloc_history.
    if array_guard_enabled() {
        unsafe {
            let a = &*arr;
            if (a.ptr as usize) & 0xFFFF_FFFF == 0xAAAA_AAAA
                || a.len & 0xFFFF_FFFF == 0xAAAA_AAAA
                || a.cap & 0xFFFF_FFFF == 0xAAAA_AAAA
            {
                eprintln!(
                    "[array-guard] UNINIT header arr={:p} ptr={:p} len={:#x} cap={:#x} elem={:#x}",
                    arr, a.ptr, a.len, a.cap, a.elem_size
                );
                let _ = std::fs::write("/tmp/rayzor_guard_addr.txt", format!("{:p}", arr));
                std::process::abort();
            }
        }
    }

    crate::panic_guard::guarded_call(|| unsafe {
        let arr_ref = &mut *arr;
        debug!(
            "[haxe_array_push] Before push: len={}, cap={}, elem_size={}",
            arr_ref.len, arr_ref.cap, arr_ref.elem_size
        );

        // Check if we need to grow
        if !reserve(arr_ref, arr_ref.len + 1) {
            panic!("Failed to allocate/reallocate memory for Array");
        }

        // Add element
        let elem_ptr = arr_ref.ptr.add(arr_ref.len * arr_ref.elem_size);
        ptr::copy_nonoverlapping(data, elem_ptr, arr_ref.elem_size);
        arr_ref.len += 1;
        debug!(
            "[haxe_array_push] After push: len={}, element added successfully",
            arr_ref.len
        );
    })
}

/// Pop element from array (original version with out param)
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_pop(arr: *mut HaxeArray, out: *mut u8) -> bool {
    if arr.is_null() {
        return false;
    }

    unsafe {
        let arr_ref = &mut *arr;
        if arr_ref.len == 0 {
            return false;
        }

        arr_ref.len -= 1;

        if !out.is_null() {
            let elem_ptr = arr_ref.ptr.add(arr_ref.len * arr_ref.elem_size);
            ptr::copy_nonoverlapping(elem_ptr, out, arr_ref.elem_size);
        }

        true
    }
}

/// Pop element from array and return it as i64 (for Array<Int>)
/// Returns 0 if array is empty (Haxe's Null<Int> semantics)
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_pop_i64(arr: *mut HaxeArray) -> i64 {
    if arr.is_null() {
        return 0;
    }

    unsafe {
        let arr_ref = &mut *arr;
        if arr_ref.len == 0 {
            return 0; // Null<Int> -> 0
        }

        arr_ref.len -= 1;

        // Get pointer to the element we're popping
        let elem_ptr = arr_ref.ptr.add(arr_ref.len * arr_ref.elem_size);

        // Read as i64 (elem_size should be 8 for Int arrays)
        if arr_ref.elem_size == 8 {
            *(elem_ptr as *const i64)
        } else if arr_ref.elem_size == 4 {
            *(elem_ptr as *const i32) as i64
        } else {
            0
        }
    }
}

/// Pop element from array and return it as a boxed Dynamic value
/// Returns null if array is empty
/// The returned pointer is a DynamicValue* suitable for haxe_trace_any
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_pop_ptr(arr: *mut HaxeArray) -> *mut u8 {
    if arr.is_null() {
        return ptr::null_mut();
    }

    unsafe {
        let arr_ref = &mut *arr;
        if arr_ref.len == 0 {
            return ptr::null_mut();
        }

        arr_ref.len -= 1;

        // Get pointer to the element we're popping
        let elem_ptr = arr_ref.ptr.add(arr_ref.len * arr_ref.elem_size);

        // Box the value as a DynamicValue so it can be used with trace() and other dynamic operations
        if arr_ref.elem_size == 8 {
            let value = *(elem_ptr as *const i64);
            // Use haxe_box_int_ptr to create a proper DynamicValue*
            crate::type_system::BOX_INT_VIA_ARRAY
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            crate::type_system::haxe_box_int_ptr(value)
        } else if arr_ref.elem_size == 4 {
            let value = *(elem_ptr as *const i32);
            crate::type_system::BOX_INT_VIA_ARRAY
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            crate::type_system::haxe_box_int_ptr(value as i64)
        } else {
            // For other sizes (objects, etc.), the value is already a pointer
            // Return the pointer directly - caller must handle boxing if needed
            *(elem_ptr as *const *mut u8)
        }
    }
}

/// `pop` of an `Array<Null<Int>>`: `NULL_INT` when empty.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_pop_null_int(arr: *mut HaxeArray) -> i64 {
    if arr.is_null() || unsafe { (*arr).len } == 0 {
        return crate::type_system::NULL_INT;
    }
    haxe_array_pop_i64(arr)
}

/// Insert element at index
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_insert(arr: *mut HaxeArray, index: i32, data: *const u8) {
    if arr.is_null() || data.is_null() {
        return;
    }

    unsafe {
        let arr_ref = &mut *arr;
        let insert_pos = (index.max(0) as usize).min(arr_ref.len);

        if !reserve(arr_ref, arr_ref.len + 1) {
            panic!("Failed to reallocate memory for Array");
        }

        // Shift elements to the right
        if insert_pos < arr_ref.len {
            let src = arr_ref.ptr.add(insert_pos * arr_ref.elem_size);
            let dst = src.add(arr_ref.elem_size);
            let count = (arr_ref.len - insert_pos) * arr_ref.elem_size;
            ptr::copy(src, dst, count);
        }

        // Insert new element
        let elem_ptr = arr_ref.ptr.add(insert_pos * arr_ref.elem_size);
        ptr::copy_nonoverlapping(data, elem_ptr, arr_ref.elem_size);
        arr_ref.len += 1;
    }
}

/// Remove element at index
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_remove(arr: *mut HaxeArray, index: usize) -> bool {
    if arr.is_null() {
        return false;
    }

    unsafe {
        let arr_ref = &mut *arr;
        if index >= arr_ref.len {
            return false;
        }

        // Shift elements to the left
        if index < arr_ref.len - 1 {
            let src = arr_ref.ptr.add((index + 1) * arr_ref.elem_size);
            let dst = arr_ref.ptr.add(index * arr_ref.elem_size);
            let count = (arr_ref.len - index - 1) * arr_ref.elem_size;
            ptr::copy(src, dst, count);
        }

        arr_ref.len -= 1;
        true
    }
}

/// `Array.remove(x)`: drop the first element equal to `x`, by bits, as
/// `indexOf` compares. False when none is.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_remove_value(arr: *mut HaxeArray, value: i64) -> bool {
    let index = haxe_array_index_of(arr, value, 0);
    if index < 0 {
        return false;
    }
    haxe_array_remove(arr, index as usize)
}

/// `Array.remove(s)` over strings: the compiler found `index` (or nothing,
/// `found` false) by string equality; drop that element.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_remove_at(arr: *mut HaxeArray, index: i64, found: bool) -> bool {
    if !found || index < 0 {
        return false;
    }
    haxe_array_remove(arr, index as usize)
}

/// Reverse array in place
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_reverse(arr: *mut HaxeArray) {
    if arr.is_null() {
        return;
    }

    unsafe {
        let arr_ref = &mut *arr;
        if arr_ref.len <= 1 {
            return;
        }

        let elem_size = arr_ref.elem_size;
        let mut i = 0;
        let mut j = arr_ref.len - 1;

        // Allocate temp buffer for swapping
        let temp_layout = Layout::from_size_align_unchecked(elem_size, 8);
        let temp = alloc(temp_layout);

        while i < j {
            let left = arr_ref.ptr.add(i * elem_size);
            let right = arr_ref.ptr.add(j * elem_size);

            // Swap via temp buffer
            ptr::copy_nonoverlapping(left, temp, elem_size);
            ptr::copy_nonoverlapping(right, left, elem_size);
            ptr::copy_nonoverlapping(temp, right, elem_size);

            i += 1;
            j -= 1;
        }

        dealloc(temp, temp_layout);
    }
}

/// Copy array
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_copy(out: *mut HaxeArray, arr: *const HaxeArray) {
    if arr.is_null() {
        return;
    }

    unsafe {
        let arr_ref = &*arr;
        haxe_array_from_elements(out, arr_ref.ptr, arr_ref.len, arr_ref.elem_size);
        (*out).flags = arr_ref.flags & !HAXE_ARRAY_VIEW;
    }
}

/// Slice array
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_slice(
    out: *mut HaxeArray,
    arr: *const HaxeArray,
    start: usize,
    end: usize,
) {
    debug!(
        "[haxe_array_slice] Called with out={:?}, arr={:?}, start={}, end={}",
        out, arr, start, end
    );
    if arr.is_null() {
        debug!("[haxe_array_slice] arr is null, returning");
        return;
    }

    unsafe {
        let arr_ref = &*arr;
        debug!(
            "[haxe_array_slice] arr.len={}, arr.cap={}, arr.elem_size={}",
            arr_ref.len, arr_ref.cap, arr_ref.elem_size
        );
        let actual_start = start.min(arr_ref.len);
        let actual_end = end.min(arr_ref.len);
        debug!(
            "[haxe_array_slice] actual_start={}, actual_end={}",
            actual_start, actual_end
        );

        if actual_start >= actual_end {
            debug!("[haxe_array_slice] Creating empty array (start >= end)");
            haxe_array_new(out, arr_ref.elem_size);
            (*out).flags = arr_ref.flags & !HAXE_ARRAY_VIEW;
            return;
        }

        let count = actual_end - actual_start;
        let start_ptr = arr_ref.ptr.add(actual_start * arr_ref.elem_size);
        debug!(
            "[haxe_array_slice] Copying {} elements from offset {}",
            count, actual_start
        );
        haxe_array_from_elements(out, start_ptr, count, arr_ref.elem_size);
        (*out).flags = arr_ref.flags & !HAXE_ARRAY_VIEW;
        debug!("[haxe_array_slice] Done");
    }
}

// ============================================================================
// Memory Management
// ============================================================================

/// Env-gated (`RZT_DBG_ARRFREE=1`) call counter. haxe_array_free was
/// historically never emitted, so a nonzero count proves the InsertFree
/// array-release path actually fires at runtime.
fn arrfree_dbg_count() {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering};
    static ON: OnceLock<bool> = OnceLock::new();
    static N: AtomicU64 = AtomicU64::new(0);
    if !*ON.get_or_init(|| std::env::var_os("RZT_DBG_ARRFREE").is_some()) {
        return;
    }
    let n = N.fetch_add(1, Ordering::Relaxed) + 1;
    if n == 1 || n.is_multiple_of(1000) {
        eprintln!("[arrfree] count={n}");
    }
}

/// Free array memory
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_free(arr: *mut HaxeArray) {
    if arr.is_null() {
        return;
    }
    crate::haxe_sys::bytes_data_forget(arr);
    crate::type_system::forget_reflected_enum_array(arr);
    arrfree_dbg_count();

    unsafe {
        let arr_ref = &*arr;
        if !arr_ref.ptr.is_null() && arr_ref.cap > 0 {
            let total_size = arr_ref.cap * arr_ref.elem_size;
            let layout = Layout::from_size_align_unchecked(total_size, 8);
            dealloc(arr_ref.ptr, layout);
        }
    }
}

// ============================================================================
// Specialized Integer Array Functions
// ============================================================================

/// Push i32 onto array
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_push_i32(arr: *mut HaxeArray, value: i32) {
    haxe_array_push(arr, &value as *const i32 as *const u8);
}

/// Get i32 from array
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_get_i32(arr: *const HaxeArray, index: usize) -> i32 {
    let mut value: i32 = 0;
    if haxe_array_get(arr, index, &mut value as *mut i32 as *mut u8) {
        value
    } else {
        0
    }
}

/// Push i64 onto array
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_push_i64(arr: *mut HaxeArray, value: i64) {
    haxe_array_push(arr, &value as *const i64 as *const u8);
}

/// Get i64 from array
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_get_i64(arr: *const HaxeArray, index: usize) -> i64 {
    let mut value: i64 = 0;
    if haxe_array_get(arr, index, &mut value as *mut i64 as *mut u8) {
        value
    } else {
        0
    }
}

/// Push f64 onto array
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_push_f64(arr: *mut HaxeArray, value: f64) {
    haxe_array_push(arr, &value as *const f64 as *const u8);
}

/// Mark `arr` as holding Ints (`HAXE_ARRAY_INT_ELEMS`). A box over an
/// array marks the array it holds.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_mark_int_elems(arr: *mut HaxeArray) {
    let arr =
        crate::type_system::haxe_unbox_if_tag(arr as *mut u8, crate::type_system::TYPE_ARRAY.0)
            as *mut HaxeArray;
    if !arr.is_null() {
        unsafe {
            if (*arr).flags & HAXE_ARRAY_BOXED_ELEMS == 0 {
                (*arr).flags |= HAXE_ARRAY_INT_ELEMS;
            }
        };
    }
}

/// Push a Float through an `Array<Any>`/`Array<Dynamic>` view: an Int array
/// stores it as an Int, any other array its f64 bits.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_push_any_f64(arr: *mut HaxeArray, value: f64) {
    if !arr.is_null() && unsafe { (*arr).flags } & HAXE_ARRAY_INT_ELEMS != 0 {
        haxe_array_push_i64(arr, value as i64);
    } else if !arr.is_null() && unsafe { (*arr).flags } & HAXE_ARRAY_BOXED_ELEMS != 0 {
        haxe_array_push_i64(arr, crate::type_system::haxe_box_float_ptr(value) as i64);
    } else {
        haxe_array_push_f64(arr, value);
    }
}

/// Get f64 from array
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_get_f64(arr: *const HaxeArray, index: usize) -> f64 {
    let mut value: f64 = 0.0;
    if haxe_array_get(arr, index, &mut value as *mut f64 as *mut u8) {
        value
    } else {
        0.0
    }
}

// ============================================================================
// Array Join (for string arrays)
// ============================================================================

/// Join array elements with a separator, returning a new string
/// arr: pointer to array of HaxeString pointers
/// sep: separator string
/// Returns: pointer to a new HaxeString (caller should manage memory)
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_join(
    arr: *const HaxeArray,
    sep: *const HaxeString,
) -> *mut HaxeString {
    unsafe {
        // Allocate result string
        let result_layout = Layout::new::<HaxeString>();
        let result_ptr = alloc(result_layout) as *mut HaxeString;
        if result_ptr.is_null() {
            panic!("Failed to allocate HaxeString for join result");
        }

        if arr.is_null() {
            // Empty array -> empty string
            crate::haxe_string::haxe_string_new(result_ptr);
            return result_ptr;
        }

        let arr_ref = &*arr;

        if arr_ref.len == 0 {
            // Empty array -> empty string
            crate::haxe_string::haxe_string_new(result_ptr);
            return result_ptr;
        }

        // Get separator string data
        let (sep_ptr, sep_len) = if sep.is_null() {
            (ptr::null(), 0usize)
        } else {
            let sep_ref = &*sep;
            (sep_ref.ptr as *const u8, sep_ref.len)
        };

        // Calculate total length needed
        let mut total_len: usize = 0;

        // The array contains pointers to HaxeString
        // elem_size should be sizeof(*HaxeString) = sizeof(usize) typically
        for i in 0..arr_ref.len {
            // Get pointer to the HaxeString pointer stored in the array
            let elem_ptr = arr_ref.ptr.add(i * arr_ref.elem_size) as *const *const HaxeString;
            let string_ptr = *elem_ptr;

            if !string_ptr.is_null() {
                total_len += (*string_ptr).len;
            }

            // Add separator length (except for last element)
            if i < arr_ref.len - 1 {
                total_len += sep_len;
            }
        }

        // Allocate result buffer
        let buf_cap = total_len + 1; // +1 for null terminator
        let buf_layout = Layout::from_size_align_unchecked(buf_cap, 1);
        let buf_ptr = alloc(buf_layout);
        if buf_ptr.is_null() {
            panic!("Failed to allocate buffer for join result");
        }

        // Copy strings with separator
        let mut offset: usize = 0;
        for i in 0..arr_ref.len {
            let elem_ptr = arr_ref.ptr.add(i * arr_ref.elem_size) as *const *const HaxeString;
            let string_ptr = *elem_ptr;

            if !string_ptr.is_null() {
                let s = &*string_ptr;
                if s.len > 0 && !s.ptr.is_null() {
                    ptr::copy_nonoverlapping(s.ptr, buf_ptr.add(offset), s.len);
                    offset += s.len;
                }
            }

            // Add separator (except for last element)
            if i < arr_ref.len - 1 && sep_len > 0 && !sep_ptr.is_null() {
                ptr::copy_nonoverlapping(sep_ptr, buf_ptr.add(offset), sep_len);
                offset += sep_len;
            }
        }

        // Null terminate
        *buf_ptr.add(offset) = 0;

        // Set up result HaxeString
        ptr::write(
            result_ptr,
            HaxeString::from_parts(buf_ptr, total_len, buf_cap),
        );

        result_ptr
    }
}

/// Type-aware `Array.join`. The plain `haxe_array_join` assumes every element
/// is a `HaxeString` pointer — true only for `Array<String>`; for `Array<Int>`
/// etc. the raw values are dereferenced as pointers and SIGSEGV. Here each
/// element is first converted to a `HaxeString` via `haxe_value_to_string_by_tag`
/// (tag 5 = already a String pointer — fast path; 1/2/4/6 = Int/Bool/Float/Ref).
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_join_typed(
    arr: *const HaxeArray,
    sep: *const HaxeString,
    elem_tag: i32,
) -> *mut HaxeString {
    if let Some((type_id, boxed)) = crate::type_system::reflected_enum_array_type(arr) {
        return haxe_array_join_enum(arr, sep, type_id, i32::from(boxed));
    }
    unsafe {
        let result_layout = Layout::new::<HaxeString>();
        let result_ptr = alloc(result_layout) as *mut HaxeString;
        if result_ptr.is_null() {
            panic!("Failed to allocate HaxeString for join result");
        }
        if arr.is_null() || (*arr).len == 0 {
            crate::haxe_string::haxe_string_new(result_ptr);
            return result_ptr;
        }
        let arr_ref = &*arr;
        let (sep_ptr, sep_len) = if sep.is_null() {
            (ptr::null(), 0usize)
        } else {
            ((*sep).ptr as *const u8, (*sep).len)
        };

        // Convert each element (a raw i64 value) to its string form.
        let mut strs: Vec<*mut HaxeString> = Vec::with_capacity(arr_ref.len);
        for i in 0..arr_ref.len {
            let value = *(arr_ref.ptr.add(i * arr_ref.elem_size) as *const i64);
            let string = if arr_ref.flags & HAXE_ARRAY_BOXED_ELEMS != 0 {
                crate::type_system::haxe_std_string_ptr(value as *mut u8)
            } else if elem_tag == 5 {
                // A String inferred through an initially Dynamic array may be boxed.
                crate::type_system::dynamic_value_if_boxed(value as *mut u8)
                    .filter(|d| d.type_id == crate::type_system::TYPE_STRING)
                    .map(|d| d.value_ptr as *mut HaxeString)
                    .unwrap_or(value as *mut HaxeString)
            } else if elem_tag == 1 && value == crate::type_system::NULL_INT {
                crate::haxe_sys::haxe_null_int_to_string(value)
            } else {
                crate::haxe_sys::haxe_value_to_string_by_tag(value, elem_tag)
            };
            strs.push(string);
        }

        let mut total_len: usize = 0;
        for (i, &sp) in strs.iter().enumerate() {
            if !sp.is_null() {
                total_len += (*sp).len;
            }
            if i < arr_ref.len - 1 {
                total_len += sep_len;
            }
        }

        let buf_cap = total_len + 1;
        let buf_layout = Layout::from_size_align_unchecked(buf_cap, 1);
        let buf_ptr = alloc(buf_layout);
        if buf_ptr.is_null() {
            panic!("Failed to allocate buffer for join result");
        }

        let mut offset: usize = 0;
        for (i, &sp) in strs.iter().enumerate() {
            if !sp.is_null() {
                let s = &*sp;
                if s.len > 0 && !s.ptr.is_null() {
                    ptr::copy_nonoverlapping(s.ptr, buf_ptr.add(offset), s.len);
                    offset += s.len;
                }
            }
            if i < arr_ref.len - 1 && sep_len > 0 && !sep_ptr.is_null() {
                ptr::copy_nonoverlapping(sep_ptr, buf_ptr.add(offset), sep_len);
                offset += sep_len;
            }
        }
        *buf_ptr.add(offset) = 0;

        ptr::write(
            result_ptr,
            HaxeString::from_parts(buf_ptr, total_len, buf_cap),
        );
        result_ptr
    }
}

/// Join enum values using the enum's registered constructor names.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_join_enum(
    arr: *const HaxeArray,
    sep: *const HaxeString,
    type_id: u32,
    is_boxed: i32,
) -> *mut HaxeString {
    if arr.is_null() {
        return haxe_array_join(arr, sep);
    }
    unsafe {
        let source = &*arr;
        let mut names = Vec::with_capacity(source.len);
        for index in 0..source.len {
            let value =
                std::ptr::read_unaligned(source.ptr.add(index * source.elem_size) as *const i64);
            let name = if is_boxed != 0 {
                crate::type_system::haxe_enum_to_string_boxed(type_id, value as *const u8)
            } else {
                crate::type_system::haxe_enum_to_string(type_id as i64, value)
            };
            names.push(name as i64);
        }
        let names_array = HaxeArray {
            ptr: names.as_mut_ptr().cast::<u8>(),
            len: names.len(),
            cap: names.capacity(),
            elem_size: 8,
            flags: 0,
        };
        haxe_array_join(&names_array, sep)
    }
}

// ============================================================================
// Higher-Order Array Methods
// ============================================================================

/// Map: apply callback to each element, collect results into a new array.
/// Callback signature: fn(env_ptr: *mut u8, element: i64) -> i64
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_map(
    out: *mut HaxeArray,
    arr: *const HaxeArray,
    fn_ptr: usize,
    env_ptr: *mut u8,
) {
    if arr.is_null() || out.is_null() || fn_ptr == 0 {
        // Initialize empty output array
        if !out.is_null() {
            haxe_array_new(out, 8);
        }
        return;
    }

    unsafe {
        let arr_ref = &*arr;
        let len = arr_ref.len;
        let elem_size = arr_ref.elem_size;

        // Initialize output array with same length capacity
        let out_cap = len.max(INITIAL_CAPACITY);
        let out_total = out_cap * 8; // result elements are always i64 (8 bytes)
        let layout = Layout::from_size_align_unchecked(out_total, 8);
        let out_ptr = alloc(layout);
        if out_ptr.is_null() {
            panic!("Failed to allocate memory for Array.map result");
        }

        // The slot-shaped entry: a callback declared on i32, Bool or f64
        // reads its argument and returns its result as a 64-bit slot.
        let dynamic_entry = (arr_ref.flags & HAXE_ARRAY_BOXED_ELEMS != 0)
            .then(|| crate::closure_entries::closure_dynamic_code(fn_ptr))
            .flatten();
        let callback: extern "C" fn(*mut u8, i64) -> i64 = std::mem::transmute(
            dynamic_entry.unwrap_or_else(|| crate::closure_entries::closure_slot_code(fn_ptr)),
        );

        for i in 0..len {
            // Read element as i64
            let elem = if elem_size == 8 {
                *(arr_ref.ptr.add(i * elem_size) as *const i64)
            } else if elem_size == 4 {
                *(arr_ref.ptr.add(i * elem_size) as *const i32) as i64
            } else {
                0i64
            };

            // Call the callback
            let result = callback(env_ptr, elem);

            // Store result
            *(out_ptr.add(i * 8) as *mut i64) = result;
        }

        (*out).ptr = out_ptr;
        (*out).len = len;
        (*out).cap = out_cap;
        (*out).elem_size = 8;
        (*out).flags = if dynamic_entry.is_some() {
            HAXE_ARRAY_BOXED_ELEMS
        } else {
            0
        };
    }
}

/// Filter: keep elements where callback returns non-zero.
/// Callback signature: fn(env_ptr: *mut u8, element: i64) -> i64 (0 = false, non-zero = true)
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_filter(
    out: *mut HaxeArray,
    arr: *const HaxeArray,
    fn_ptr: usize,
    env_ptr: *mut u8,
) {
    if arr.is_null() || out.is_null() || fn_ptr == 0 {
        if !out.is_null() {
            haxe_array_new(out, 8);
        }
        return;
    }

    unsafe {
        let arr_ref = &*arr;
        let len = arr_ref.len;
        let elem_size = arr_ref.elem_size;

        // Allocate output with same capacity as input (worst case: all pass)
        let out_cap = len.max(INITIAL_CAPACITY);
        let out_total = out_cap * 8;
        let layout = Layout::from_size_align_unchecked(out_total, 8);
        let out_ptr = alloc(layout);
        if out_ptr.is_null() {
            panic!("Failed to allocate memory for Array.filter result");
        }

        let dynamic_entry = (arr_ref.flags & HAXE_ARRAY_BOXED_ELEMS != 0)
            .then(|| crate::closure_entries::closure_dynamic_code(fn_ptr))
            .flatten();
        let callback: extern "C" fn(*mut u8, i64) -> i64 = std::mem::transmute(
            dynamic_entry.unwrap_or_else(|| crate::closure_entries::closure_slot_code(fn_ptr)),
        );

        let mut out_len = 0usize;
        for i in 0..len {
            let elem = if elem_size == 8 {
                *(arr_ref.ptr.add(i * elem_size) as *const i64)
            } else if elem_size == 4 {
                *(arr_ref.ptr.add(i * elem_size) as *const i32) as i64
            } else {
                0i64
            };

            let keep = callback(env_ptr, elem);
            let keep = if dynamic_entry.is_some() {
                crate::type_system::haxe_dynamic_truthy(keep as *mut u8)
            } else {
                keep != 0
            };
            if keep {
                *(out_ptr.add(out_len * 8) as *mut i64) = elem;
                out_len += 1;
            }
        }

        (*out).ptr = out_ptr;
        (*out).len = out_len;
        (*out).cap = out_cap;
        (*out).elem_size = 8;
        (*out).flags = arr_ref.flags & !HAXE_ARRAY_VIEW;
    }
}

// ============================================================================
// Search & Query Methods
// ============================================================================

/// indexOf: find first occurrence of value, searching from fromIndex forward.
/// Returns index or -1 if not found. Compares raw i64 values.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_index_of(arr: *const HaxeArray, value: i64, from_index: i64) -> i64 {
    if arr.is_null() {
        return -1;
    }

    unsafe {
        let arr_ref = &*arr;
        let len = arr_ref.len as i64;

        // Resolve fromIndex (negative = from end)
        let start = if from_index < 0 {
            (len + from_index).max(0) as usize
        } else {
            from_index as usize
        };

        if start >= arr_ref.len {
            return -1;
        }

        let data = arr_ref.ptr as *const i64;
        for i in start..arr_ref.len {
            if *data.add(i) == value {
                return i as i64;
            }
        }
        -1
    }
}

/// lastIndexOf: find last occurrence of value, searching from fromIndex backward.
/// Returns index or -1 if not found.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_last_index_of(
    arr: *const HaxeArray,
    value: i64,
    from_index: i64,
) -> i64 {
    if arr.is_null() {
        return -1;
    }

    unsafe {
        let arr_ref = &*arr;
        let len = arr_ref.len as i64;

        if arr_ref.len == 0 {
            return -1;
        }

        // Resolve fromIndex (negative = from end, default = last element)
        let start = if from_index < 0 {
            let resolved = len + from_index;
            if resolved < 0 {
                return -1;
            }
            resolved as usize
        } else if from_index >= len {
            arr_ref.len - 1
        } else {
            from_index as usize
        };

        let data = arr_ref.ptr as *const i64;
        let mut i = start as isize;
        while i >= 0 {
            if *data.add(i as usize) == value {
                return i as i64;
            }
            i -= 1;
        }
        -1
    }
}

/// contains: check if array contains value. Returns 1 (true) or 0 (false).
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_contains(arr: *const HaxeArray, value: i64) -> i64 {
    if haxe_array_index_of(arr, value, 0) >= 0 {
        1
    } else {
        0
    }
}

// ============================================================================
// Array Mutation Methods
// ============================================================================

/// shift: remove and return first element as raw i64. Returns 0 if empty.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_shift(arr: *mut HaxeArray) -> i64 {
    if arr.is_null() {
        return 0;
    }

    unsafe {
        let arr_ref = &mut *arr;
        if arr_ref.len == 0 {
            return 0;
        }

        let first = match arr_ref.elem_size {
            8 => *(arr_ref.ptr as *const i64),
            4 => *(arr_ref.ptr as *const i32) as i64,
            _ => 0,
        };

        // Shift all elements left by one
        if arr_ref.len > 1 {
            let src = arr_ref.ptr.add(arr_ref.elem_size);
            let dst = arr_ref.ptr;
            let bytes = (arr_ref.len - 1) * arr_ref.elem_size;
            ptr::copy(src, dst, bytes);
        }

        arr_ref.len -= 1;
        first
    }
}

/// shift_ptr: remove and return first element as a boxed DynamicValue*.
/// Returns null if empty. Matches the pattern of haxe_array_pop_ptr.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_shift_ptr(arr: *mut HaxeArray) -> *mut u8 {
    if arr.is_null() {
        return ptr::null_mut();
    }

    unsafe {
        let arr_ref = &mut *arr;
        if arr_ref.len == 0 {
            return ptr::null_mut();
        }

        // Read first element
        let elem_ptr = arr_ref.ptr;

        // Box the value
        let boxed = if arr_ref.elem_size == 8 {
            let value = *(elem_ptr as *const i64);
            crate::type_system::haxe_box_int_ptr(value)
        } else if arr_ref.elem_size == 4 {
            let value = *(elem_ptr as *const i32);
            crate::type_system::haxe_box_int_ptr(value as i64)
        } else {
            *(elem_ptr as *const *mut u8)
        };

        // Shift all elements left by one
        if arr_ref.len > 1 {
            let src = arr_ref.ptr.add(arr_ref.elem_size);
            let dst = arr_ref.ptr;
            let bytes = (arr_ref.len - 1) * arr_ref.elem_size;
            ptr::copy(src, dst, bytes);
        }

        arr_ref.len -= 1;
        boxed
    }
}

/// `shift` of an `Array<Null<Int>>`: `NULL_INT` when empty.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_shift_null_int(arr: *mut HaxeArray) -> i64 {
    if arr.is_null() || unsafe { (*arr).len } == 0 {
        return crate::type_system::NULL_INT;
    }
    haxe_array_shift(arr)
}

/// unshift: add element at the beginning of the array
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_unshift(arr: *mut HaxeArray, value: i64) {
    if arr.is_null() {
        return;
    }

    unsafe {
        let arr_ref = &mut *arr;

        // Ensure capacity
        if !reserve(arr_ref, arr_ref.len + 1) {
            panic!("Failed to reallocate memory for Array.unshift");
        }

        // Shift all elements right by one
        if arr_ref.len > 0 {
            let src = arr_ref.ptr;
            let dst = arr_ref.ptr.add(arr_ref.elem_size);
            let bytes = arr_ref.len * arr_ref.elem_size;
            ptr::copy(src, dst, bytes);
        }

        // Store new element at position 0
        let data = arr_ref.ptr as *mut i64;
        *data = value;
        arr_ref.len += 1;
    }
}

/// concat: create new array from elements of arr followed by elements of other
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_concat(
    out: *mut HaxeArray,
    arr: *const HaxeArray,
    other: *const HaxeArray,
) {
    if out.is_null() {
        return;
    }

    unsafe {
        let (arr_ptr, arr_len, elem_size) = if !arr.is_null() {
            let a = &*arr;
            (a.ptr, a.len, a.elem_size)
        } else {
            (ptr::null_mut(), 0, 8)
        };

        let (other_ptr, other_len, other_elem_size) = if !other.is_null() {
            let o = &*other;
            (o.ptr, o.len, o.elem_size)
        } else {
            (ptr::null_mut(), 0, 8)
        };

        let es = if elem_size > 0 {
            elem_size
        } else {
            other_elem_size
        };
        let total_len = arr_len + other_len;
        let cap = total_len.max(INITIAL_CAPACITY);
        let total_size = cap * es;
        let layout = Layout::from_size_align_unchecked(total_size, 8);
        let new_ptr = alloc(layout);
        if new_ptr.is_null() {
            panic!("Failed to allocate memory for Array.concat");
        }

        // Copy first array
        if arr_len > 0 && !arr_ptr.is_null() {
            ptr::copy_nonoverlapping(arr_ptr, new_ptr, arr_len * es);
        }

        // Copy second array
        if other_len > 0 && !other_ptr.is_null() {
            ptr::copy_nonoverlapping(other_ptr, new_ptr.add(arr_len * es), other_len * es);
        }

        (*out).ptr = new_ptr;
        (*out).len = total_len;
        (*out).cap = cap;
        (*out).elem_size = es;
        let first_flags = if arr.is_null() {
            0
        } else {
            (*arr).flags & !HAXE_ARRAY_VIEW
        };
        let second_flags = if other.is_null() {
            0
        } else {
            (*other).flags & !HAXE_ARRAY_VIEW
        };
        (*out).flags = if arr_len == 0 {
            second_flags
        } else {
            first_flags
        };
        if arr_len > 0 && other_len > 0 && first_flags != second_flags {
            let first_layout = stored_slot_layout(&*arr);
            let second_layout = stored_slot_layout(&*other);
            if let (Some(first), Some(second)) = (first_layout, second_layout) {
                for i in 0..total_len {
                    let slot = new_ptr.add(i * es).cast::<u64>();
                    let layout = if i < arr_len { first } else { second };
                    *slot = box_erased_array_slot(*slot, layout) as u64;
                }
                (*out).flags = HAXE_ARRAY_BOXED_ELEMS;
            }
        }
    }
}

/// splice: remove `len` elements starting at `pos`, return them in `out`.
/// Modifies `arr` in place.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_splice(out: *mut HaxeArray, arr: *mut HaxeArray, pos: i64, len: i64) {
    if arr.is_null() || out.is_null() {
        if !out.is_null() {
            haxe_array_new(out, 8);
        }
        return;
    }

    unsafe {
        let arr_ref = &mut *arr;
        let arr_len = arr_ref.len as i64;
        let es = arr_ref.elem_size;

        // Resolve pos (negative = from end)
        let actual_pos = if pos < 0 {
            (arr_len + pos).max(0) as usize
        } else {
            (pos as usize).min(arr_ref.len)
        };

        // Handle invalid len
        if len <= 0 || actual_pos >= arr_ref.len {
            haxe_array_new(out, es);
            (*out).flags = arr_ref.flags & !HAXE_ARRAY_VIEW;
            return;
        }

        let actual_len = (len as usize).min(arr_ref.len - actual_pos);

        // Copy removed elements to out
        let removed_ptr = arr_ref.ptr.add(actual_pos * es);
        haxe_array_from_elements(out, removed_ptr, actual_len, es);
        (*out).flags = arr_ref.flags & !HAXE_ARRAY_VIEW;

        // Shift remaining elements left
        let remaining = arr_ref.len - actual_pos - actual_len;
        if remaining > 0 {
            let src = arr_ref.ptr.add((actual_pos + actual_len) * es);
            let dst = arr_ref.ptr.add(actual_pos * es);
            ptr::copy(src, dst, remaining * es);
        }

        arr_ref.len -= actual_len;
    }
}

/// resize: set array length. Truncates or zero-extends.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_resize(arr: *mut HaxeArray, new_len: i64) {
    if arr.is_null() || new_len < 0 {
        return;
    }

    let new_len = new_len as usize;

    unsafe {
        let arr_ref = &mut *arr;

        if new_len <= arr_ref.len {
            // Truncate
            arr_ref.len = new_len;
            return;
        }

        if !reserve(arr_ref, new_len) {
            panic!("Failed to allocate memory for Array.resize");
        }

        // Zero-fill new elements
        let start = arr_ref.len * arr_ref.elem_size;
        let bytes = (new_len - arr_ref.len) * arr_ref.elem_size;
        ptr::write_bytes(arr_ref.ptr.add(start), 0, bytes);
        arr_ref.len = new_len;
    }
}

/// `resize` of an `Array<Null<Int>>`: new slots read as null.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_resize_null_int(arr: *mut HaxeArray, new_len: i64) {
    if arr.is_null() || new_len < 0 {
        return;
    }
    let old_len = unsafe { (*arr).len };
    haxe_array_resize(arr, new_len);
    if unsafe { (*arr).flags & HAXE_ARRAY_BOXED_ELEMS == 0 } {
        unsafe { fill_null_int(arr, old_len, new_len as usize) };
    }
}

/// toString for an Array whose elements are all `f64` — `Array<Float>`
/// or `Array<rayzor.Double>`. Renders each 8-byte slot via the standard
/// `Std.string(f64)` formatter rather than the generic
/// `format_array_slot` heuristic (which would misclassify f64 bit
/// patterns as either small ints or pointer-shaped garbage).
///
/// The compiler dispatches `Array<Float>.toString` to this variant when
/// the element type is statically known to be F64.
/// `toString` for an array whose element type is statically an integer.
///
/// The untyped formatter has to guess what a raw slot holds and reads 0 as
/// `null`, so `[0, 2, 4]` printed `[null, 2, 4]`. When the element type is
/// known there is nothing to guess. `NULL_INT` is never a sign-extended Int:
/// it is the null a `[1, null]` literal stores.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_to_string_i64(arr: *const HaxeArray) -> *mut HaxeString {
    unsafe {
        array_to_string_typed(arr, |v| {
            if v == crate::type_system::NULL_INT {
                "null".to_string()
            } else {
                v.to_string()
            }
        })
    }
}

/// `toString` for an array whose element type is statically `Bool`.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_to_string_bool(arr: *const HaxeArray) -> *mut HaxeString {
    unsafe { array_to_string_typed(arr, |v| if v != 0 { "true" } else { "false" }.to_string()) }
}

/// `toString` for an array whose element type is statically `String`: an
/// empty string is `""`, not a null.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_to_string_string(arr: *const HaxeArray) -> *mut HaxeString {
    unsafe {
        array_to_string_typed(arr, |v| {
            let s = v as *const HaxeString;
            if s.is_null() {
                return "null".to_string();
            }
            let s = &*s;
            if s.ptr.is_null() || s.len == 0 {
                return String::new();
            }
            String::from_utf8_lossy(std::slice::from_raw_parts(s.ptr as *const u8, s.len))
                .into_owned()
        })
    }
}

/// Shared body for the typed array formatters: every slot rendered by the
/// caller's element formatter, no null heuristic.
unsafe fn array_to_string_typed(
    arr: *const HaxeArray,
    render: impl Fn(i64) -> String,
) -> *mut HaxeString {
    unsafe {
        let result_layout = Layout::new::<HaxeString>();
        let result_ptr = alloc(result_layout) as *mut HaxeString;
        if result_ptr.is_null() {
            panic!("Failed to allocate HaxeString for toString");
        }
        if arr.is_null() || (*arr).len == 0 {
            crate::haxe_string::haxe_string_from_bytes(result_ptr, b"[]".as_ptr(), 2);
            return result_ptr;
        }
        let arr_ref = &*arr;
        let mut s = String::with_capacity(arr_ref.len * 4 + 2);
        s.push('[');
        let data = arr_ref.ptr as *const i64;
        for i in 0..arr_ref.len {
            if i > 0 {
                s.push(',');
            }
            if arr_ref.flags & HAXE_ARRAY_BOXED_ELEMS != 0 {
                s.push_str(&crate::haxe_sys::format_array_slot_for_string(*data.add(i)));
            } else {
                s.push_str(&render(*data.add(i)));
            }
        }
        s.push(']');
        let bytes = s.as_bytes();
        crate::haxe_string::haxe_string_from_bytes(result_ptr, bytes.as_ptr(), bytes.len());
        result_ptr
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_to_string_f64(arr: *const HaxeArray) -> *mut HaxeString {
    unsafe {
        let result_layout = Layout::new::<HaxeString>();
        let result_ptr = alloc(result_layout) as *mut HaxeString;
        if result_ptr.is_null() {
            panic!("Failed to allocate HaxeString for toString");
        }
        if arr.is_null() || (*arr).len == 0 {
            crate::haxe_string::haxe_string_from_bytes(result_ptr, b"[]".as_ptr(), 2);
            return result_ptr;
        }
        let arr_ref = &*arr;
        let mut s = String::with_capacity(arr_ref.len * 8 + 2);
        s.push('[');
        let data = arr_ref.ptr as *const f64;
        for i in 0..arr_ref.len {
            if i > 0 {
                s.push(',');
            }
            if arr_ref.flags & HAXE_ARRAY_BOXED_ELEMS != 0 {
                let value = ptr::read_unaligned(arr_ref.ptr.add(i * 8).cast::<i64>());
                s.push_str(&crate::haxe_sys::format_array_slot_for_string(value));
            } else {
                let v = *data.add(i);
                s.push_str(&crate::haxe_sys::format_f64_for_string(v));
            }
        }
        s.push(']');
        let bytes = s.as_bytes();
        crate::haxe_string::haxe_string_from_bytes(result_ptr, bytes.as_ptr(), bytes.len());
        result_ptr
    }
}

/// toString: create string representation "[elem0, elem1, ...]"
///
/// Each `i64` slot is rendered with the same heuristic as
/// `haxe_trace_array` in `haxe_sys`: small integers stay raw,
/// pointer-shaped values that resolve to a known `DynamicValue` are
/// formatted via `haxe_std_string_ptr`. This mirrors the boxing the
/// compiler does for heterogeneous-element array literals so
/// `Std.string([true, "hi", 3.14])` reads back as
/// `"[true, hi, 3.14]"` rather than raw bytes.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_to_string(arr: *const HaxeArray) -> *mut HaxeString {
    unsafe {
        let result_layout = Layout::new::<HaxeString>();
        let result_ptr = alloc(result_layout) as *mut HaxeString;
        if result_ptr.is_null() {
            panic!("Failed to allocate HaxeString for toString");
        }

        if arr.is_null() || (*arr).len == 0 {
            crate::haxe_string::haxe_string_from_bytes(result_ptr, b"[]".as_ptr(), 2);
            return result_ptr;
        }

        let Some(_guard) = crate::type_system::StringifyGuard::enter(arr.cast()) else {
            crate::haxe_string::haxe_string_from_bytes(result_ptr, b"<...>".as_ptr(), 5);
            return result_ptr;
        };

        let arr_ref = &*arr;

        // Build string representation
        let mut s = String::with_capacity(arr_ref.len * 4 + 2);
        s.push('[');

        let data = arr_ref.ptr as *const i64;
        for i in 0..arr_ref.len {
            if i > 0 {
                s.push(',');
            }
            let val = *data.add(i);
            s.push_str(&crate::haxe_sys::format_array_slot_for_string(val));
        }

        s.push(']');

        let bytes = s.as_bytes();
        crate::haxe_string::haxe_string_from_bytes(result_ptr, bytes.as_ptr(), bytes.len());

        result_ptr
    }
}

// ============================================================================
// Higher-Order Array Methods
// ============================================================================

/// A stable bottom-up merge sort into a new Vec, as each comparison may be a
/// call into Haxe: O(n log n) calls, and no abort when `after` is not a total
/// order. An item moves before an earlier one only when `after(earlier, it)`.
pub(crate) fn merge_sorted<T: Copy>(items: &[T], mut after: impl FnMut(T, T) -> bool) -> Vec<T> {
    let len = items.len();
    let mut src = items.to_vec();
    let mut dst = items.to_vec();
    let mut width = 1;
    while width < len {
        for start in (0..len).step_by(2 * width) {
            let mid = (start + width).min(len);
            let end = (start + 2 * width).min(len);
            let (mut i, mut j, mut k) = (start, mid, start);
            while i < mid && j < end {
                if after(src[i], src[j]) {
                    dst[k] = src[j];
                    j += 1;
                } else {
                    dst[k] = src[i];
                    i += 1;
                }
                k += 1;
            }
            dst[k..k + (mid - i)].copy_from_slice(&src[i..mid]);
            k += mid - i;
            dst[k..end].copy_from_slice(&src[j..end]);
        }
        std::mem::swap(&mut src, &mut dst);
        width *= 2;
    }
    src
}

/// Sort: in-place sort using comparator callback.
/// Callback signature: fn(env_ptr: *mut u8, a: i64, b: i64) -> i32
/// Returns negative if a < b, 0 if equal, positive if a > b.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_sort(arr: *mut HaxeArray, fn_ptr: usize, env_ptr: *mut u8) {
    if arr.is_null() || fn_ptr == 0 {
        return;
    }

    unsafe {
        let arr_ref = &mut *arr;
        let len = arr_ref.len;
        if len <= 1 {
            return;
        }

        let dynamic_entry = (arr_ref.flags & HAXE_ARRAY_BOXED_ELEMS != 0)
            .then(|| crate::closure_entries::closure_dynamic_code(fn_ptr))
            .flatten();
        let callback: extern "C" fn(*mut u8, i64, i64) -> i64 = std::mem::transmute(
            dynamic_entry.unwrap_or_else(|| crate::closure_entries::closure_slot_code(fn_ptr)),
        );

        // `a` goes after `b`: the comparator's sign, its result opened when
        // it is a Dynamic.
        let after = |a: i64, b: i64| {
            let cmp = callback(env_ptr, a, b);
            let cmp = if dynamic_entry.is_some() {
                crate::type_system::haxe_unbox_int_ptr(cmp as *mut u8)
            } else {
                cmp
            };
            cmp > 0
        };
        // The sorted slots replace the array's at the end, where the
        // comparator may have moved its storage.
        let src = merge_sorted(
            std::slice::from_raw_parts(arr_ref.ptr as *const i64, len),
            after,
        );
        let array = &mut *arr;
        let kept = array.len.min(len);
        std::slice::from_raw_parts_mut(array.ptr as *mut i64, kept).copy_from_slice(&src[..kept]);
    }
}

/// Function search preserves identity across typed call adapters.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn haxe_array_function_index_of(
    arr: *const HaxeArray,
    value: *mut u8,
    from: i64,
    reverse: i32,
) -> i64 {
    unsafe {
        if arr.is_null() || (*arr).len == 0 {
            return -1;
        }
        let array = &*arr;
        let len = array.len as i64;
        let start = if from < 0 { len + from } else { from };
        let mut i = if reverse != 0 {
            start.min(len - 1)
        } else {
            start.max(0)
        };
        while i >= 0 && i < len {
            let element = *(array.ptr as *const *mut u8).add(i as usize);
            if crate::closure_entries::haxe_closure_equals(element, value) {
                return i;
            }
            i += if reverse != 0 { -1 } else { 1 };
        }
        -1
    }
}

/// Dynamic array searches compare values through the same equality as `==`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn haxe_array_dynamic_index_of(
    arr: *const HaxeArray,
    value: *mut u8,
    from: i64,
    reverse: i32,
) -> i64 {
    let function_of = |slot: *mut u8| {
        crate::type_system::dynamic_value_if_boxed(slot)
            .filter(|d| d.type_id == crate::type_system::TYPE_FUNCTION)
            .map(|d| d.value_ptr)
    };
    let wanted = function_of(value);
    unsafe {
        if arr.is_null() || (*arr).len == 0 {
            return -1;
        }
        let array = &*arr;
        let len = array.len as i64;
        let start = if from < 0 { len + from } else { from };
        let mut i = if reverse != 0 {
            start.min(len - 1)
        } else {
            start.max(0)
        };
        while i >= 0 && i < len {
            let element = haxe_array_get_erased(arr as *mut u8, i, 0) as *mut u8;
            if crate::type_system::haxe_dynamic_equals(element, value)
                || wanted.is_some_and(|f| {
                    function_of(element)
                        .is_some_and(|g| crate::closure_entries::haxe_closure_equals(f, g))
                })
            {
                return i;
            }
            i += if reverse != 0 { -1 } else { 1 };
        }
        -1
    }
}

/// Search an erased array the way `==` on its type parameter compares, by
/// the `haxe_reflect_compare_typed` tag the parameter was resolved to.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn haxe_array_typed_index_of(
    arr: *const HaxeArray,
    value: i64,
    from: i64,
    reverse: i32,
    tag: i32,
) -> i64 {
    unsafe {
        if arr.is_null() || (*arr).len == 0 {
            return -1;
        }
        let array = &*arr;
        let len = array.len as i64;
        let start = if from < 0 { len + from } else { from };
        let mut i = if reverse != 0 {
            start.min(len - 1)
        } else {
            start.max(0)
        };
        while i >= 0 && i < len {
            let element = haxe_array_get_typed(arr, i, tag);
            if crate::reflect::haxe_reflect_compare_typed(element, value, tag) == 0 {
                return i;
            }
            i += if reverse != 0 { -1 } else { 1 };
        }
        -1
    }
}

/// String search compares contents; the generic search compares raw slots.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn haxe_array_string_index_of(
    arr: *const HaxeArray,
    value: *const HaxeString,
    from: i64,
    reverse: i32,
) -> i64 {
    unsafe {
        if arr.is_null() || (*arr).len == 0 {
            return -1;
        }
        let array = &*arr;
        let len = array.len as i64;
        let start = if from < 0 { (len + from).max(0) } else { from };
        let mut i = if reverse != 0 {
            start.min(len - 1)
        } else {
            start
        };
        while i >= 0 && i < len {
            let element = *(array.ptr as *const *const HaxeString).add(i as usize);
            if crate::haxe_string::haxe_string_compare(element, value) == 0 {
                return i;
            }
            i += if reverse != 0 { -1 } else { 1 };
        }
        -1
    }
}

/// Index an erased array, boxing raw slots according to the layout retained
/// when the array was boxed. JSON arrays already contain boxed slots.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_get_erased(array: *mut u8, index: i64, target: i32) -> u64 {
    use crate::type_system::*;
    if array.is_null() || index < 0 {
        return 0;
    }
    let word = crate::erased_word::is_word_tag(target);
    if let Some(value) = crate::generic_vec::get_erased_vector(array, index as usize) {
        if word {
            return crate::erased_word::haxe_word_from_dynamic(value);
        }
        return match target {
            1 => haxe_coerce_dynamic_to_int(value) as u64,
            2 => haxe_coerce_dynamic_to_float(value).to_bits(),
            3 => haxe_dynamic_truthy(value) as u64,
            5 => haxe_unbox_reference_ptr(value) as u64,
            _ => value as u64,
        };
    }
    unsafe {
        let boxed = std::ptr::read_unaligned(array as *const u32) == TYPE_ARRAY.0;
        let slot_layout = if boxed {
            boxed_array_slot_layout(array).unwrap_or(0)
        } else {
            0
        };
        let array = if boxed {
            (*(array as *const DynamicValue)).value_ptr
        } else {
            array
        };
        if array.is_null() {
            return 0;
        }
        let array = &*(array as *const HaxeArray);
        if index as usize >= array.len {
            return 0;
        }
        if let Some(value) = crate::haxe_sys::bytes_data_get(array, index as usize) {
            if word {
                return crate::erased_word::encode_int(value as i32);
            }
            return if target == 0 {
                haxe_box_int_ptr(value) as u64
            } else {
                value as u64
            };
        }
        let value = std::ptr::read_unaligned(array.ptr.add(index as usize * 8) as *const u64);
        // A word target reads the slot as a word. Through a Dynamic box the
        // reader is Dynamic, so a reference element comes back in its box,
        // as the box's layout makes it.
        if word {
            let own = elem_kind(array);
            let kind = if own == 0 && boxed {
                slot_layout & 0xff
            } else {
                own
            };
            if boxed && matches!(kind, 5..=7) {
                let value = box_erased_array_slot(value, slot_layout);
                return crate::erased_word::haxe_word_from_dynamic(value);
            }
            if array.flags & HAXE_ARRAY_BOXED_ELEMS != 0 {
                return slot_to_word(array, value as i64) as u64;
            }
            return slot_word_of_kind(value as i64, kind) as u64;
        }
        let slot_layout = stored_slot_layout(array).or_else(|| boxed.then_some(slot_layout));
        let Some(slot_layout) = slot_layout else {
            return value;
        };
        let value = box_erased_array_slot(value, slot_layout);
        if value.is_null() {
            return 0;
        }
        match target {
            1 => haxe_unbox_int_ptr(value) as u64,
            2 => haxe_unbox_float_ptr(value).to_bits(),
            3 => haxe_unbox_bool_ptr(value) as u64,
            5 => haxe_unbox_reference_ptr(value) as u64,
            _ => value as u64,
        }
    }
}

/// Convert one raw slot to the Dynamic representation described by its array box.
pub(crate) fn box_erased_array_slot(value: u64, layout: u64) -> *mut u8 {
    use crate::type_system::*;
    match layout & 0xff {
        2 => haxe_box_bool_ptr(value != 0),
        // `NULL_INT` is never a sign-extended Int: an `Array<Int>` typed
        // `[1, null]` literal holds it for its null.
        3 if value as i64 == NULL_INT => std::ptr::null_mut(),
        3 => haxe_box_int_ptr(value as i64),
        8 => haxe_null_int_to_dynamic(value as i64),
        9 => haxe_box_int64_ptr(value as i64),
        4 => haxe_box_float_ptr(f64::from_bits(value)),
        5 if value != 0 => haxe_box_reference_ptr(value as *mut u8, TYPE_STRING.0),
        6 if value != 0 && layout >> 8 == 0 => {
            haxe_box_typed_ptr(value as i64, ValueTag::Reference as i32)
        }
        6 if value != 0 => haxe_box_generic_ptr(value as i64, ValueTag::Reference as i32, layout),
        7 if value != 0 => haxe_box_array_ptr(value as *mut u8, layout >> 8),
        _ => value as *mut u8,
    }
}

/// Store through an erased array while preserving its shared raw-slot representation.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_array_set_erased(array: *mut u8, index: i64, value: *mut u8) -> bool {
    use crate::type_system::*;
    if array.is_null() || index < 0 {
        return false;
    }
    if let Some(stored) = crate::generic_vec::set_erased_vector(array, index as usize, value) {
        return stored;
    }
    unsafe {
        let boxed = std::ptr::read_unaligned(array as *const u32) == TYPE_ARRAY.0;
        let layout = if boxed {
            boxed_array_slot_layout(array).unwrap_or(0)
        } else {
            0
        };
        let raw = if boxed {
            (*(array as *const DynamicValue)).value_ptr
        } else {
            array
        };
        let array = raw as *mut HaxeArray;
        let index = index as usize;
        let layout = if raw.is_null() {
            layout
        } else {
            stored_slot_layout(&*array).unwrap_or(layout)
        };
        match layout & 0xff {
            2 => haxe_array_set_i64(array, index, i64::from(haxe_unbox_bool_ptr(value))),
            3 => haxe_array_set_i64(array, index, haxe_coerce_dynamic_to_int(value)),
            4 => haxe_array_set_f64(array, index, haxe_unbox_float_ptr(value)),
            5..=7 => haxe_array_set_i64(array, index, haxe_unbox_reference_ptr(value) as i64),
            8 => haxe_array_set_null_int(array, index, haxe_null_int_from_dynamic(value)),
            9 => haxe_array_set_i64(array, index, haxe_unbox_int_ptr(value)),
            _ => haxe_array_set_i64(array, index, value as i64),
        }
    }
}

#[cfg(test)]
mod null_int_tests {
    use super::*;
    use crate::type_system::NULL_INT;

    fn slots(arr: &HaxeArray) -> Vec<i64> {
        (0..arr.len)
            .map(|i| unsafe { *(arr.ptr as *const i64).add(i) })
            .collect()
    }

    #[test]
    fn holes_pops_and_resizes_read_as_null() {
        let mut arr = HaxeArray {
            ptr: ptr::null_mut(),
            len: 0,
            cap: 0,
            elem_size: 0,
            flags: 0,
        };
        haxe_array_new(&mut arr, 8);
        assert!(haxe_array_set_null_int(&mut arr, 2, 5));
        assert_eq!(slots(&arr), [NULL_INT, NULL_INT, 5]);
        haxe_array_resize_null_int(&mut arr, 4);
        assert_eq!(slots(&arr), [NULL_INT, NULL_INT, 5, NULL_INT]);
        assert_eq!(haxe_array_shift_null_int(&mut arr), NULL_INT);
        assert_eq!(haxe_array_pop_null_int(&mut arr), NULL_INT);
        assert_eq!(haxe_array_pop_null_int(&mut arr), 5);
        assert_eq!(haxe_array_pop_null_int(&mut arr), NULL_INT);
        assert_eq!(haxe_array_pop_null_int(&mut arr), NULL_INT);
        assert_eq!(haxe_array_shift_null_int(&mut arr), NULL_INT);
    }

    #[test]
    fn null_int_slots_box_as_null_or_int() {
        assert!(box_erased_array_slot(NULL_INT as u64, 8).is_null());
        let boxed = box_erased_array_slot(-4i64 as u64, 8);
        assert_eq!(crate::type_system::haxe_unbox_int_ptr(boxed), -4);
    }
}

#[cfg(test)]
mod shared_array_layout_tests {
    use super::*;
    use crate::type_system::*;

    fn array() -> HaxeArray {
        let mut array = HaxeArray {
            ptr: ptr::null_mut(),
            len: 0,
            cap: 0,
            elem_size: 8,
            flags: 0,
        };
        haxe_array_new(&mut array, 8);
        array
    }

    #[test]
    fn concrete_accesses_keep_boxed_slots_and_aliases() {
        let mut array = array();
        haxe_array_init_element_tag(&mut array, ValueTag::Dynamic as i32);
        haxe_array_push_typed(&mut array, 0, ValueTag::Int as i32, 0);
        haxe_array_push_typed(
            &mut array,
            1.5f64.to_bits() as i64,
            ValueTag::Float as i32,
            0,
        );
        assert_eq!(haxe_array_get_typed(&array, 0, ValueTag::Int as i32), 0);
        assert_eq!(
            haxe_array_get_typed(&array, 1, ValueTag::Float as i32),
            1.5f64.to_bits() as i64
        );
        haxe_array_set_typed(&mut array, 0, 7, ValueTag::Int as i32, 0);
        let boxed = haxe_array_get_typed(&array, 0, ValueTag::Dynamic as i32) as *mut u8;
        assert_eq!(haxe_unbox_int_ptr(boxed), 7);
        haxe_array_set_typed(
            &mut array,
            1,
            (-2.25f64).to_bits() as i64,
            ValueTag::Float as i32,
            0,
        );
        assert_eq!(
            haxe_array_take_typed(&mut array, true, ValueTag::Float as i32),
            (-2.25f64).to_bits() as i64
        );
        assert_eq!(array.len, 1);
        let boxed_array = haxe_box_array_ptr((&mut array as *mut HaxeArray).cast(), 3);
        assert_eq!(boxed_array_slot_layout(boxed_array), Some(0));
        assert_eq!(haxe_array_get_erased(boxed_array, 0, 1), 7);
        haxe_array_free(&mut array);
    }

    #[test]
    fn word_accessors_keep_native_storage() {
        use crate::erased_word::*;
        let word = ValueTag::Word as i32;
        let mut floats = array();
        haxe_array_push_typed(&mut floats, encode_float(0.25) as i64, word, 0);
        haxe_array_unshift_typed(&mut floats, encode_float(2.5) as i64, word, 0);
        assert_eq!(elem_kind(&floats), 4);
        let slot = unsafe { ptr::read_unaligned(floats.ptr.cast::<f64>()) };
        assert_eq!(slot, 2.5);
        assert_eq!(
            haxe_array_get_typed(&floats, 1, word),
            encode_float(0.25) as i64
        );
        assert_eq!(
            haxe_array_take_typed(&mut floats, true, word),
            encode_float(0.25) as i64
        );
        haxe_array_free(&mut floats);

        let mut ints = array();
        haxe_array_push_typed(&mut ints, encode_int(-4) as i64, word, 0);
        let slot = unsafe { ptr::read_unaligned(ints.ptr.cast::<i64>()) };
        assert_eq!(slot, -4);
        assert_eq!(haxe_array_get_typed(&ints, 0, word), encode_int(-4) as i64);
        haxe_array_free(&mut ints);

        // A hint names the kind before the first word does: an Int word
        // pushed into an Array<Float> is stored as a Float.
        let float_hint = word | (ValueTag::Float as i32) << 8;
        let mut hinted = array();
        haxe_array_push_typed(&mut hinted, encode_int(3) as i64, float_hint, 0);
        assert_eq!(elem_kind(&hinted), 4);
        let slot = unsafe { ptr::read_unaligned(hinted.ptr.cast::<f64>()) };
        assert_eq!(slot, 3.0);
        haxe_array_free(&mut hinted);

        // A Dynamic reader of a String array gets the String's box, and a
        // box written back is stored as the string.
        let dynamic_hint = word | (ValueTag::Dynamic as i32) << 8;
        let text = crate::haxe_string::boxed_string(b"x".to_vec());
        let mut strings = array();
        haxe_array_mark_elem_kind(&mut strings, 5);
        haxe_array_push_typed(&mut strings, text as i64, word, 0);
        let boxed = haxe_array_get_typed(&strings, 0, dynamic_hint);
        assert_ne!(boxed, text as i64);
        assert_eq!(haxe_unbox_reference_ptr(boxed as *mut u8), text as *mut u8);
        haxe_array_set_typed(&mut strings, 0, boxed, dynamic_hint, 0);
        let slot = unsafe { ptr::read_unaligned(strings.ptr.cast::<i64>()) };
        assert_eq!(slot, text as i64);
        haxe_array_free(&mut strings);
    }

    #[test]
    fn erased_writes_keep_raw_integer_storage() {
        let mut array = array();
        haxe_array_mark_slot_layout(&mut array, 3);
        haxe_array_push_typed(
            &mut array,
            haxe_box_float_ptr(3.9) as i64,
            ValueTag::Dynamic as i32,
            0,
        );
        assert_eq!(haxe_array_get_i64(&array, 0), 3);
        assert_eq!(
            haxe_unbox_int_ptr(haxe_array_get_typed(&array, 0, ValueTag::Dynamic as i32) as *mut u8),
            3
        );
        let mut copy = HaxeArray {
            ptr: ptr::null_mut(),
            len: 0,
            cap: 0,
            elem_size: 8,
            flags: 0,
        };
        haxe_array_copy(&mut copy, &array);
        assert_eq!(copy.flags, array.flags);
        haxe_array_free(&mut copy);
        haxe_array_free(&mut array);
    }
}
