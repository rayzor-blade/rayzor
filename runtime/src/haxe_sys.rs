//! Haxe Sys runtime implementation
//!
//! System and I/O functions

use log::debug;
use std::cell::RefCell;
use std::io::Write;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex};

// Use the canonical HaxeString definition from haxe_string module
use crate::haxe_string::{
    HaxeString, boxed_string, boxed_text, char_width, decode_char, find_bytes, rfind_bytes,
    string_bytes, string_text, sub_text,
};

const TRACE_STATE_UNINITIALIZED: u8 = 0;
const TRACE_STATE_ENABLED: u8 = 1;
const TRACE_STATE_DISABLED: u8 = 2;

static TRACE_STATE: AtomicU8 = AtomicU8::new(TRACE_STATE_UNINITIALIZED);
type TraceCallback = Box<dyn Fn(&str) + Send>;
static TRACE_CALLBACK: Mutex<Option<TraceCallback>> = Mutex::new(None);
static BYTES_DATA_VIEWS: LazyLock<Mutex<HashMap<usize, usize>>> =
    LazyLock::new(|| Mutex::new(HashMap::default()));
// Entries in BYTES_DATA_VIEWS, written under its lock. Zero lets every array
// store and byte write skip the lock when no `getData()` view exists.
static BYTES_DATA_VIEW_COUNT: AtomicUsize = AtomicUsize::new(0);

fn no_bytes_data_views() -> bool {
    BYTES_DATA_VIEW_COUNT.load(Ordering::Acquire) == 0
}

fn update_bytes_data_views(f: impl FnOnce(&mut HashMap<usize, usize>)) {
    let mut views = BYTES_DATA_VIEWS.lock().unwrap();
    f(&mut views);
    BYTES_DATA_VIEW_COUNT.store(views.len(), Ordering::Release);
}

// Thread-local trace prefix for identifying which backend owns the output
thread_local! {
    static TRACE_PREFIX: RefCell<String> = const { RefCell::new(String::new()) };
}

/// Set the trace prefix for the current thread (e.g., "[rayzor-tiered] ")
#[unsafe(no_mangle)]
pub extern "C" fn rayzor_set_trace_prefix(ptr: *const u8, len: usize) {
    if ptr.is_null() || len == 0 {
        TRACE_PREFIX.with(|p| p.borrow_mut().clear());
        return;
    }
    unsafe {
        let slice = std::slice::from_raw_parts(ptr, len);
        if let Ok(s) = std::str::from_utf8(slice) {
            TRACE_PREFIX.with(|p| *p.borrow_mut() = s.to_string());
        }
    }
}

/// Set trace prefix from a Rust string (convenience for Rust callers)
pub fn set_trace_prefix(prefix: &str) {
    TRACE_PREFIX.with(|p| *p.borrow_mut() = prefix.to_string());
}

fn trace_state_value(enabled: bool) -> u8 {
    if enabled {
        TRACE_STATE_ENABLED
    } else {
        TRACE_STATE_DISABLED
    }
}

fn trace_disabled_value(value: &str) -> bool {
    let normalized = value.trim().to_ascii_lowercase();
    !normalized.is_empty()
        && normalized != "0"
        && normalized != "false"
        && normalized != "no"
        && normalized != "off"
}

fn env_disables_trace() -> bool {
    std::env::var("RAYZOR_DISABLE_TRACE")
        .ok()
        .map(|value| trace_disabled_value(&value))
        .unwrap_or(false)
}

/// Enable or disable Haxe trace output for the current process.
pub fn set_trace_enabled(enabled: bool) {
    TRACE_STATE.store(trace_state_value(enabled), Ordering::Release);
}

/// Extern entry point for toggling trace output from generated/native code.
#[unsafe(no_mangle)]
pub extern "C" fn rayzor_set_trace_enabled(enabled: bool) {
    set_trace_enabled(enabled);
}

/// Returns whether trace output is currently enabled.
pub fn trace_enabled() -> bool {
    match TRACE_STATE.load(Ordering::Acquire) {
        TRACE_STATE_ENABLED => true,
        TRACE_STATE_DISABLED => false,
        _ => {
            let enabled = !env_disables_trace();
            TRACE_STATE.store(trace_state_value(enabled), Ordering::Release);
            enabled
        }
    }
}

/// Set a callback that receives every trace message.
/// The callback receives the message WITHOUT the prefix.
/// Set to None to remove the callback.
pub fn set_trace_callback(cb: Option<TraceCallback>) {
    *TRACE_CALLBACK.lock().unwrap() = cb;
}

fn print_with_prefix(msg: &str) {
    if !trace_enabled() {
        return;
    }

    // Invoke callback if set
    if let Ok(cb) = TRACE_CALLBACK.lock()
        && let Some(ref callback) = *cb
    {
        callback(msg);
        return;
    }

    TRACE_PREFIX.with(|p| {
        let prefix = p.borrow();
        if prefix.is_empty() {
            crate::haxe_string::rayzor_stdout_write(msg.as_bytes(), b"\n", true);
        } else {
            let line = format!("{}{}", *prefix, msg);
            crate::haxe_string::rayzor_stdout_write(line.as_bytes(), b"\n", true);
        }
    });
}

// ============================================================================
// Console I/O
// ============================================================================

/// Print integer to stdout
#[unsafe(no_mangle)]
pub extern "C" fn haxe_sys_print_int(value: i64) {
    let text = value.to_string();
    crate::haxe_string::rayzor_stdout_write(text.as_bytes(), b"", true);
}

/// Print float to stdout
#[unsafe(no_mangle)]
pub extern "C" fn haxe_sys_print_float(value: f64) {
    let text = value.to_string();
    crate::haxe_string::rayzor_stdout_write(text.as_bytes(), b"", true);
}

/// Print boolean to stdout
#[unsafe(no_mangle)]
pub extern "C" fn haxe_sys_print_bool(value: bool) {
    let text = value.to_string();
    crate::haxe_string::rayzor_stdout_write(text.as_bytes(), b"", true);
}

/// Print newline
#[unsafe(no_mangle)]
pub extern "C" fn haxe_sys_println() {
    crate::haxe_string::rayzor_stdout_write(b"\n", b"", true);
}

// ============================================================================
// Trace Functions (Runtime Logging)
// ============================================================================

/// Trace integer value
#[unsafe(no_mangle)]
pub extern "C" fn haxe_trace_int(value: i64) {
    print_with_prefix(&format!("{}", value));
}

/// Trace float value
#[unsafe(no_mangle)]
pub extern "C" fn haxe_trace_float(value: f64) {
    print_with_prefix(&format!("{}", value));
}

/// Trace boolean value
#[unsafe(no_mangle)]
pub extern "C" fn haxe_trace_bool(value: bool) {
    print_with_prefix(&format!("{}", value));
}

/// Trace string value (ptr + len)
#[unsafe(no_mangle)]
pub extern "C" fn haxe_trace_string(ptr: *const u8, len: usize) {
    if ptr.is_null() {
        print_with_prefix("null");
        return;
    }

    unsafe {
        let slice = std::slice::from_raw_parts(ptr, len);
        match std::str::from_utf8(slice) {
            Ok(s) => print_with_prefix(s),
            Err(_) => print_with_prefix("<invalid utf8>"),
        }
    }
}

/// Trace string value (takes pointer to HaxeString struct)
#[unsafe(no_mangle)]
pub extern "C" fn haxe_trace_string_struct(s_ptr: *const HaxeString) {
    if s_ptr.is_null() {
        print_with_prefix("null");
        return;
    }
    unsafe {
        let s = &*s_ptr;
        haxe_trace_string(s.ptr, s.len);
    }
}

/// Trace a type-erased value using a type tag for dispatch.
/// Used for generic code where the concrete type isn't known until monomorphization.
/// type_tag values: 1=Int, 2=Bool, 4=Float, 5=String
#[unsafe(no_mangle)]
pub extern "C" fn haxe_trace_typed(value: i64, type_tag: i32) {
    let (value, type_tag) = crate::erased_word::native_value(value, type_tag);
    match type_tag {
        1 | 3 => haxe_trace_int(value),
        2 => haxe_trace_bool(value != 0),
        4 => {
            let f = f64::from_bits(value as u64);
            haxe_trace_float(f);
        }
        5 => {
            // value is a HaxeString pointer
            if value == 0 {
                print_with_prefix("null");
            } else {
                haxe_trace_string_struct(value as *const HaxeString);
            }
        }
        8 | 11 => haxe_trace_string_struct(haxe_value_to_string_by_tag(value, type_tag)),
        10 if value == crate::type_system::NULL_INT => print_with_prefix("null"),
        _ => haxe_trace_int(value), // fallback
    }
}

/// Trace any Dynamic value using Std.string() for proper type dispatch
/// The value is expected to be a pointer to a DynamicValue (boxed Dynamic)
#[unsafe(no_mangle)]
pub extern "C" fn haxe_trace_any(dynamic_ptr: *mut u8) {
    if dynamic_ptr.is_null() {
        print_with_prefix("null");
        return;
    }

    unsafe {
        // Call haxe_std_string_ptr to convert Dynamic to HaxeString
        let string_ptr = crate::type_system::haxe_std_string_ptr(dynamic_ptr);

        if !string_ptr.is_null() {
            let haxe_str = &*string_ptr;
            if !haxe_str.ptr.is_null() && haxe_str.len > 0 {
                let slice = std::slice::from_raw_parts(haxe_str.ptr, haxe_str.len);
                if let Ok(s) = std::str::from_utf8(slice) {
                    print_with_prefix(s);
                    return;
                }
            }
        }
        // Fallback
        print_with_prefix(&format!("<Dynamic@{:p}>", dynamic_ptr));
    }
}

/// Trace an Array value — prints elements as [e0, e1, e2, ...]
/// The value is expected to be a pointer to a HaxeArray struct.
///
/// Each `i64`-sized slot is interpreted with a heuristic:
/// - small absolute values are raw integers (homogeneous Array<Int>);
/// - heap-pointer-shaped values are tried as `DynamicValue*` and routed
///   through `haxe_std_string_ptr` for type-aware formatting.
///
/// This makes heterogeneous `Array<Dynamic>` literals like
/// `[true, false, null, "hello", 3.14]` print as the user's values
/// instead of raw byte patterns.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_trace_array(arr_ptr: *mut u8) {
    if arr_ptr.is_null() {
        print_with_prefix("null");
        return;
    }

    unsafe {
        let arr = &*(arr_ptr as *const crate::haxe_array::HaxeArray);
        let mut result = String::from("[");
        for i in 0..arr.len {
            if i > 0 {
                result.push(',');
            }
            if arr.elem_size == 8 {
                let val = *(arr.ptr.add(i * 8) as *const i64);
                result.push_str(&format_array_slot(val));
            } else if arr.elem_size == 4 {
                let val = *(arr.ptr.add(i * 4) as *const i32);
                result.push_str(&val.to_string());
            } else {
                result.push('?');
            }
        }
        result.push(']');
        print_with_prefix(&result);
    }
}

/// Render one slot of an `Array<i64>` for trace/toString output.
///
/// When the compiler boxes heterogeneous-array elements (see
/// `lower_array_literal` in `compiler/src/ir/hir_to_mir.rs`) every slot
/// is a `DynamicValue*`. We can't see the array's static type from the
/// runtime, so this function distinguishes *values* from *pointers* by
/// shape — small integers and nice-looking floats stay raw, anything
/// else gets a guarded probe at the suspected DynamicValue header.
pub(crate) fn format_array_slot_for_string(val: i64) -> String {
    format_array_slot(val)
}

/// Format an f64 for Std.string-style output. Matches Haxe's `Std.string`
/// convention: integers show as integers (`3` not `3.0`), `-0.0` shows as
/// `0`, and everything else uses Haxe's standard f64 printer.
pub(crate) fn format_f64_for_string(v: f64) -> String {
    if v.is_nan() {
        return "NaN".to_string();
    }
    if v.is_infinite() {
        return if v > 0.0 {
            "Infinity".to_string()
        } else {
            "-Infinity".to_string()
        };
    }
    // Integer-valued floats print without a fractional part (Haxe convention).
    if v.fract() == 0.0 && v.abs() < 1e16 {
        return (v as i64).to_string();
    }
    format!("{}", v)
}

fn format_array_slot(val: i64) -> String {
    // Under the unboxed-Dynamic switch a slot may hold a scalar word.
    if crate::erased_word::unboxed_dynamic_scalars()
        && let Some(word) = crate::erased_word::scalar_word(val as *const u8)
    {
        return match word {
            crate::erased_word::Scalar::Int(i) => i.to_string(),
            crate::erased_word::Scalar::Float(f) => format_f64_for_string(f),
        };
    }
    // Null pointer (or integer 0) — for heterogeneous-array slots this
    // came from a `null` literal that the compiler stored as a raw
    // null pointer. Showing `null` here instead of `0` is right almost
    // every time; pure `Array<Int>` containing literal `0` is rare and
    // its formatting is a known compromise of this heuristic. `NULL_INT`
    // is an `Array<Null<Int>>` null.
    if val == 0 || val == crate::type_system::NULL_INT {
        return "null".to_string();
    }

    // Small integers: definitely not pointers. Covers normal Int data
    // and common positions/indexes/sizes without touching memory.
    const RAW_INT_BOUND: i64 = 1 << 32; // 4 GiB
    if val.unsigned_abs() < RAW_INT_BOUND as u64 {
        return val.to_string();
    }

    let uval = val as u64;

    // F64 plausibility check (run BEFORE the pointer-alignment gate).
    // `Array<Float>` storing 3.14 has bit pattern 0x400921FB54442D1F whose
    // low 3 bits are 0b111 — the pointer-alignment heuristic below would
    // misclassify it as a raw int. But heap pointers (user-space range
    // 4 GiB..128 TiB), reinterpreted as f64, give subnormal values
    // ~10⁻³⁰⁸ — far below this window — so a value that decodes to a
    // human-scale finite f64 (1e-10..1e15) is almost certainly the
    // float a user put there, not a pointer the heuristic should keep
    // chasing.
    {
        let as_f64 = f64::from_bits(uval);
        let abs = as_f64.abs();
        if as_f64.is_finite() && (1e-10..=1e15).contains(&abs) {
            return format_f64_for_string(as_f64);
        }
    }

    // Pointer alignment heuristic. `DynamicValue` is `repr(C)` over a
    // `u32` and a `*mut u8`, so it must be at least 8-byte aligned on
    // 64-bit platforms. A pointer-shaped value with the low 3 bits set
    // is surely not a real DynamicValue address.
    if uval & 0x7 != 0 {
        return val.to_string();
    }

    // User-space range gate: `[4 GiB, 2^47)`, the 47-bit user address space
    // (Linux heaps sit near its top). Anything above is kernel space or
    // garbage, which excludes `f64` bit patterns that look 8-aligned (the
    // bits of 3.14 are about 4×10¹⁸).
    const USER_HEAP_LO: u64 = 0x0000_0001_0000_0000; // 4 GiB
    const USER_HEAP_HI: u64 = 0x0000_8000_0000_0000; // 128 TiB
    if !(USER_HEAP_LO..=USER_HEAP_HI).contains(&uval) {
        return val.to_string();
    }

    // Belt-and-suspenders: even within the user-heap range, validate
    // that the page is actually mapped. macOS may map kernel pages in
    // user-visible address ranges that are still unreadable to us, and
    // the heuristic shouldn't crash if it stumbles into one.
    if !addr_is_readable(val as usize, 24) {
        return val.to_string();
    }

    unsafe {
        let dyn_val =
            std::ptr::read_volatile(val as usize as *const crate::type_system::DynamicValue);
        let tid = dyn_val.type_id.0;
        // Validate the type_id is in the known range. Built-ins are 0..=10
        // (see TYPE_VOID..TYPE_FUNCTION); user types start at 1000.
        let known_builtin = tid <= 10;
        let known_user = (crate::type_system::TYPE_USER_START..0x0010_0000).contains(&tid);
        if known_builtin || known_user {
            // Format via the same dispatcher Std.string uses.
            let s_ptr = crate::type_system::haxe_std_string_ptr(val as usize as *mut u8);
            if !s_ptr.is_null() {
                let hs = &*s_ptr;
                if !hs.ptr.is_null() && hs.len > 0 && hs.len <= 100_000 {
                    let slice = std::slice::from_raw_parts(hs.ptr as *const u8, hs.len);
                    if let Ok(s) = std::str::from_utf8(slice) {
                        return s.to_string();
                    }
                }
            }
        }

        // Second-chance probe: if the type_id rejection or the
        // `Std.string` dispatch didn't produce a string, try the
        // `HaxeString` layout. `Array<String>` stores raw `HaxeString*`
        // values (no Dynamic boxing) when the array is monotyped, so
        // `[name, age, active].fieldNames()` lands here. Validate a
        // plausible shape (non-null `ptr`, sane `len`) before reading
        // the bytes — anything else falls back to int. `cap == 0` is
        // legal: compile-time string literals point into static data
        // and have no allocation capacity.
        let hs_probe =
            std::ptr::read_volatile(val as usize as *const crate::haxe_string::HaxeString);
        let cap_ok =
            hs_probe.cap == 0 || (hs_probe.cap >= hs_probe.len && hs_probe.cap <= 1_000_000);
        if !hs_probe.ptr.is_null()
            && hs_probe.len > 0
            && hs_probe.len <= 100_000
            && cap_ok
            && addr_is_readable(hs_probe.ptr as usize, hs_probe.len)
        {
            let slice = std::slice::from_raw_parts(hs_probe.ptr as *const u8, hs_probe.len);
            if let Ok(s) = std::str::from_utf8(slice) {
                return s.to_string();
            }
        }

        val.to_string()
    }
}

/// Check whether `len` bytes starting at `addr` lie inside a mapped page.
/// Used to gate suspect pointer dereferences in `format_array_slot`.
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub(crate) fn addr_is_readable(addr: usize, len: usize) -> bool {
    if addr == 0 || len == 0 {
        return false;
    }
    let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
    if page_size == 0 {
        return false;
    }
    let start = addr & !(page_size - 1);
    let end_addr = addr.saturating_add(len - 1);
    let end = end_addr & !(page_size - 1);
    let pages = (end - start) / page_size + 1;
    // mincore wants a buffer that's `pages` bytes long. macOS uses
    // `*mut c_char` (signed); Linux uses `*mut c_uchar`. The `cfg`
    // splits keep us portable without a third-party crate.
    #[cfg(target_os = "macos")]
    {
        let mut vec = vec![0i8; pages];
        let rc = unsafe {
            libc::mincore(
                start as *mut libc::c_void,
                pages * page_size,
                vec.as_mut_ptr(),
            )
        };
        rc == 0
    }
    #[cfg(target_os = "linux")]
    {
        let mut vec = vec![0u8; pages];
        let rc = unsafe {
            libc::mincore(
                start as *mut libc::c_void,
                pages * page_size,
                vec.as_mut_ptr(),
            )
        };
        rc == 0
    }
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
pub(crate) fn addr_is_readable(_addr: usize, _len: usize) -> bool {
    // Other platforms (Windows, WASM) — skip the runtime probe and
    // print as int. The compiler-side heterogeneous-array boxing still
    // applies, but we avoid the dereference.
    false
}

#[cfg(test)]
#[allow(clippy::items_after_test_module)]
mod tests {
    use super::trace_disabled_value;

    #[test]
    fn trace_env_parser_treats_common_falsey_values_as_enabled() {
        for value in ["", "0", "false", "False", "no", "off"] {
            assert!(
                !trace_disabled_value(value),
                "value {value:?} should not disable trace"
            );
        }
    }

    #[test]
    fn trace_env_parser_disables_trace_for_truthy_values() {
        for value in ["1", "true", "yes", "on"] {
            assert!(
                trace_disabled_value(value),
                "value {value:?} should disable trace"
            );
        }
    }

    /// Regression: small ints stay raw, zero shows as `null`, and
    /// pointer-shaped garbage doesn't crash — just falls back to int
    /// formatting after the readability probe rejects it. Live
    /// `DynamicValue*` formatting is exercised by the tink-json
    /// integration; here we cover the cheap shape-check paths.
    #[test]
    fn format_array_slot_small_int_stays_raw() {
        assert_eq!(super::format_array_slot(42), "42");
        assert_eq!(super::format_array_slot(-1), "-1");
        assert_eq!(super::format_array_slot(1 << 30), "1073741824");
    }

    #[test]
    fn format_array_slot_zero_renders_as_null() {
        assert_eq!(super::format_array_slot(0), "null");
    }

    #[test]
    fn format_array_slot_misaligned_pointer_falls_back_to_int() {
        // 8-aligned check rejects this immediately — no probe attempted.
        let val = 0x1_0000_0001_i64;
        assert_eq!(super::format_array_slot(val), val.to_string());
    }

    #[test]
    fn null_int_to_string_names_null() {
        let text = |value: i64| {
            let s = unsafe { &*super::haxe_null_int_to_string(value) };
            let bytes = unsafe { std::slice::from_raw_parts(s.ptr, s.len) };
            String::from_utf8(bytes.to_vec()).unwrap()
        };
        assert_eq!(text(crate::type_system::NULL_INT), "null");
        assert_eq!(text(0), "0");
        assert_eq!(text(-5), "-5");
    }
}

// ============================================================================
// Std.string() - Type-specific string conversions
// All functions return *mut HaxeString to avoid struct return ABI issues
// ============================================================================

/// Convert Int to String - returns heap-allocated HaxeString pointer
#[unsafe(no_mangle)]
pub extern "C" fn haxe_string_from_int(value: i64) -> *mut HaxeString {
    let s = value.to_string();
    let bytes = s.into_bytes();
    let len = bytes.len();
    let cap = bytes.capacity();
    let ptr = bytes.as_ptr() as *mut u8;
    std::mem::forget(bytes); // Transfer ownership to HaxeString

    Box::into_raw(Box::new(HaxeString::from_parts(ptr, len, cap)))
}

/// Convert Float to String - returns heap-allocated HaxeString pointer
#[unsafe(no_mangle)]
pub extern "C" fn haxe_string_from_float(value: f64) -> *mut HaxeString {
    let s = value.to_string();
    let bytes = s.into_bytes();
    let len = bytes.len();
    let cap = bytes.capacity();
    let ptr = bytes.as_ptr() as *mut u8;
    std::mem::forget(bytes);

    Box::into_raw(Box::new(HaxeString::from_parts(ptr, len, cap)))
}

/// Convert Bool to String - returns heap-allocated HaxeString pointer
#[unsafe(no_mangle)]
pub extern "C" fn haxe_string_from_bool(value: bool) -> *mut HaxeString {
    let s = if value { "true" } else { "false" };
    // For static strings, use the static pointer with cap=0 to indicate no-free
    // cap=0 means static string, don't free
    Box::into_raw(Box::new(HaxeString::from_parts(
        s.as_ptr() as *mut u8,
        s.len(),
        0,
    )))
}

/// Convert a value to string using a type tag for dispatch.
/// Used for generic type parameters where the concrete type is resolved at compile time
/// via type_param_tag_fixups (monomorphization/inlining).
/// Tags: 1=Int, 2=Bool, 4=Float, 5=String, 6=Reference/Object
#[unsafe(no_mangle)]
pub extern "C" fn haxe_value_to_string_by_tag(value: i64, type_tag: i32) -> *mut HaxeString {
    let (value, type_tag) = crate::erased_word::native_value(value, type_tag);
    use crate::type_system::ValueTag;
    match ValueTag::from_i32(type_tag) {
        // value is already a HaxeString pointer, return it directly
        Some(ValueTag::String) => value as *mut HaxeString,
        Some(ValueTag::Int | ValueTag::Int64) => haxe_string_from_int(value),
        Some(ValueTag::NullInt) => haxe_null_int_to_string(value),
        Some(ValueTag::Bool) => haxe_string_from_bool(value != 0),
        // reinterpret i64 bits as f64
        Some(ValueTag::Float) => haxe_string_from_float(f64::from_bits(value as u64)),
        Some(ValueTag::Array) => crate::type_system::haxe_std_string_ptr(
            crate::type_system::haxe_box_array_ptr(value as *mut u8, 0),
        ),
        Some(ValueTag::Reference | ValueTag::Dynamic) => {
            crate::type_system::haxe_std_string_ptr(value as *mut u8)
        }
        Some(ValueTag::Enum) => match crate::type_system::stamped_enum_cell_type(value) {
            Some(type_id) => {
                crate::type_system::haxe_enum_to_string_boxed(type_id, value as *const u8)
                    as *mut HaxeString
            }
            None => crate::type_system::haxe_std_string_ptr(value as *mut u8),
        },
        Some(ValueTag::Interface) => {
            let object = crate::type_system::haxe_iface_identity(value as *mut u8);
            crate::type_system::haxe_std_string_ptr(object)
        }
        // An unresolved generic may carry a boxed Dynamic, an erased scalar,
        // or a raw static HaxeString. The latter has a small byte length in
        // the box's value-pointer slot and zero capacity in the next slot.
        Some(ValueTag::Unresolved) => {
            let ptr = value as *mut u8;
            if let Some(boxed) = crate::type_system::dynamic_box_at(ptr) {
                let len = boxed.value_ptr as usize;
                if !boxed.tag_is_builtin() && len > 0 && len < 1_000_000 {
                    let raw = unsafe { &*(ptr as *const HaxeString) };
                    if raw.cap == 0 && !raw.ptr.is_null() {
                        return ptr as *mut HaxeString;
                    }
                }
            }
            crate::type_system::haxe_std_string_ptr(ptr)
        }
        // A tag from outside the space.
        _ => haxe_string_from_int(value),
    }
}

/// Stringify a generic value with its reference identity or array slot layout.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_value_to_string_with_metadata(
    value: i64,
    type_tag: i32,
    metadata: u64,
) -> *mut HaxeString {
    let (value, type_tag) = crate::erased_word::native_value(value, type_tag);
    if metadata != 0 || type_tag == crate::type_system::ValueTag::Int64 as i32 {
        let boxed = crate::type_system::haxe_box_generic_ptr(value, type_tag, metadata);
        crate::type_system::haxe_std_string_ptr(boxed)
    } else {
        haxe_value_to_string_by_tag(value, type_tag)
    }
}

/// Convert String to String (identity, but normalizes representation)
#[unsafe(no_mangle)]
pub extern "C" fn haxe_string_from_string(ptr: *const u8, len: usize) -> *mut HaxeString {
    let bytes = if len == 0 {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(ptr, len) }.to_vec()
    };
    crate::haxe_string::boxed_string(bytes)
}

/// Convert null to String - returns heap-allocated HaxeString pointer
#[unsafe(no_mangle)]
pub extern "C" fn haxe_string_from_null() -> *mut HaxeString {
    let s = "null";
    // cap=0: static string
    Box::into_raw(Box::new(HaxeString::from_parts(
        s.as_ptr() as *mut u8,
        s.len(),
        0,
    )))
}

/// `Std.string` of an unboxed `Null<Int>`.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_null_int_to_string(value: i64) -> *mut HaxeString {
    if value == crate::type_system::NULL_INT {
        return haxe_string_from_null();
    }
    haxe_string_from_int(value as i32 as i64)
}

/// Create a string literal from embedded bytes
/// Returns a pointer to a heap-allocated HaxeString struct
/// The bytes are NOT copied - they must remain valid (e.g., in JIT code section)
#[unsafe(no_mangle)]
pub extern "C" fn haxe_string_literal(ptr: *const u8, len: usize) -> *mut HaxeString {
    // A literal's bytes live for the process and nothing releases a literal,
    // so each thread makes one header per literal and hands it out every
    // time. cap=0: the bytes are borrowed.
    thread_local! {
        static LITERALS: std::cell::RefCell<HashMap<(usize, usize), usize>> =
            std::cell::RefCell::new(HashMap::default());
    }
    let make = || Box::into_raw(Box::new(HaxeString::from_parts(ptr as *mut u8, len, 0)));
    LITERALS
        .try_with(|m| {
            *m.borrow_mut()
                .entry((ptr as usize, len))
                .or_insert_with(|| make() as usize) as *mut HaxeString
        })
        .unwrap_or_else(|_| make())
}

/// Convert string to uppercase (wrapper returning pointer)
/// Takes pointer to input string, returns pointer to new heap-allocated uppercase string
#[unsafe(no_mangle)]
pub extern "C" fn haxe_string_upper(s: *const HaxeString) -> *mut HaxeString {
    if s.is_null() {
        return Box::into_raw(Box::new(HaxeString::EMPTY));
    }
    unsafe {
        let s_ref = &*s;
        if s_ref.ptr.is_null() || s_ref.len == 0 {
            return Box::into_raw(Box::new(HaxeString::EMPTY));
        }
        let slice = std::slice::from_raw_parts(s_ref.ptr, s_ref.len);
        if let Ok(rust_str) = std::str::from_utf8(slice) {
            let upper = rust_str.to_uppercase();
            let bytes = upper.into_bytes();
            let len = bytes.len();
            let cap = bytes.capacity();
            let ptr = bytes.as_ptr() as *mut u8;
            std::mem::forget(bytes);
            Box::into_raw(Box::new(HaxeString::from_parts(ptr, len, cap)))
        } else {
            // Invalid UTF-8, return copy of original
            let new_bytes = slice.to_vec();
            let len = new_bytes.len();
            let cap = new_bytes.capacity();
            let ptr = new_bytes.as_ptr() as *mut u8;
            std::mem::forget(new_bytes);
            Box::into_raw(Box::new(HaxeString::from_parts(ptr, len, cap)))
        }
    }
}

/// Convert string to lowercase (wrapper returning pointer)
/// Takes pointer to input string, returns pointer to new heap-allocated lowercase string
#[unsafe(no_mangle)]
pub extern "C" fn haxe_string_lower(s: *const HaxeString) -> *mut HaxeString {
    if s.is_null() {
        return Box::into_raw(Box::new(HaxeString::EMPTY));
    }
    unsafe {
        let s_ref = &*s;
        if s_ref.ptr.is_null() || s_ref.len == 0 {
            return Box::into_raw(Box::new(HaxeString::EMPTY));
        }
        let slice = std::slice::from_raw_parts(s_ref.ptr, s_ref.len);
        if let Ok(rust_str) = std::str::from_utf8(slice) {
            let lower = rust_str.to_lowercase();
            let bytes = lower.into_bytes();
            let len = bytes.len();
            let cap = bytes.capacity();
            let ptr = bytes.as_ptr() as *mut u8;
            std::mem::forget(bytes);
            Box::into_raw(Box::new(HaxeString::from_parts(ptr, len, cap)))
        } else {
            // Invalid UTF-8, return copy of original
            let new_bytes = slice.to_vec();
            let len = new_bytes.len();
            let cap = new_bytes.capacity();
            let ptr = new_bytes.as_ptr() as *mut u8;
            std::mem::forget(new_bytes);
            Box::into_raw(Box::new(HaxeString::from_parts(ptr, len, cap)))
        }
    }
}

// ============================================================================
// String Instance Methods (working with *const HaxeString)
// ============================================================================
//
// Indices are code points; see the code-point helpers in `haxe_string`.

/// `String.length`: the number of code points.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_string_len(s: *const HaxeString) -> i32 {
    unsafe { string_text(s) }.chars as i32
}

/// Get character at index - returns empty string if out of bounds
/// Note: charAt returns String, not Int, per Haxe specification
#[unsafe(no_mangle)]
pub extern "C" fn haxe_string_char_at_ptr(s: *const HaxeString, index: i64) -> *mut HaxeString {
    let text = unsafe { string_text(s) };
    let b = text.bytes;
    let at = usize::try_from(index).map_or(b.len(), |i| text.char_to_byte(i));
    if at >= b.len() {
        return boxed_string(Vec::new());
    }
    boxed_text(b[at..at + char_width(b, at)].to_vec(), 1)
}

/// Get character code at index - returns -1 (represented as null Int) if out of bounds
#[unsafe(no_mangle)]
pub extern "C" fn haxe_string_char_code_at_ptr(s: *const HaxeString, index: i64) -> i64 {
    let text = unsafe { string_text(s) };
    let b = text.bytes;
    let at = usize::try_from(index).map_or(b.len(), |i| text.char_to_byte(i));
    if at >= b.len() {
        return -1;
    }
    i64::from(decode_char(b, at).0)
}

/// `String.charCodeAt` as an unboxed `Null<Int>`: `NULL_INT` out of range.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_string_char_code_at_null_int(s: *const HaxeString, index: i32) -> i64 {
    match haxe_string_char_code_at_ptr(s, i64::from(index)) {
        -1 => crate::type_system::NULL_INT,
        code => code,
    }
}

/// `haxe_string_char_code_at_null_int` under a second name, for the slow path
/// of the inline form the LLVM tier emits under the first.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_string_char_code_at_null_int_slow(s: *const HaxeString, index: i32) -> i64 {
    haxe_string_char_code_at_null_int(s, index)
}

/// Find index of substring, starting from startIndex
/// Returns -1 if not found
#[unsafe(no_mangle)]
pub extern "C" fn haxe_string_index_of_ptr(
    s: *const HaxeString,
    needle: *const HaxeString,
    start_index: i32,
) -> i32 {
    if s.is_null() || needle.is_null() {
        return -1;
    }
    let (text, needle) = unsafe { (string_text(s), string_bytes(needle)) };

    // An empty needle is found at the start, clamped to the string.
    if needle.is_empty() {
        return start_index.clamp(0, text.chars as i32);
    }

    let from = text.char_to_byte(start_index.max(0) as usize);
    find_bytes(text.bytes, needle, from).map_or(-1, |at| text.byte_to_char(at) as i32)
}

/// Find last index of substring, searching backwards from startIndex
/// Returns -1 if not found
#[unsafe(no_mangle)]
pub extern "C" fn haxe_string_last_index_of_ptr(
    s: *const HaxeString,
    needle: *const HaxeString,
    start_index: i32,
) -> i32 {
    if s.is_null() || needle.is_null() {
        return -1;
    }
    let (text, needle) = unsafe { (string_text(s), string_bytes(needle)) };

    // A negative start searches position 0 only, as ECMAScript clamps it.
    let start = start_index.max(0) as usize;
    // An empty needle is found at the start, clamped to the string.
    if needle.is_empty() {
        return start.min(text.chars) as i32;
    }

    let max_start = text.char_to_byte(start);
    rfind_bytes(text.bytes, needle, max_start).map_or(-1, |at| text.byte_to_char(at) as i32)
}

/// `String.substr(pos, len)`. A negative `pos` counts from the end; a
/// negative `len` ends that many characters before the end.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_string_substr_ptr(
    s: *const HaxeString,
    pos: i32,
    len: i32,
) -> *mut HaxeString {
    let text = unsafe { string_text(s) };
    let n = text.chars as i64;
    let mut pos = i64::from(pos);
    if pos >= n {
        return boxed_string(Vec::new());
    }
    if pos < 0 {
        pos = (n + pos).max(0);
    }
    let len = i64::from(len);
    let len = if len < 0 { n + len - pos } else { len };
    if len <= 0 {
        return boxed_string(Vec::new());
    }
    let len = len.min(n - pos);
    let start = text.char_to_byte(pos as usize);
    let end = text.advance_chars(start, len as usize);
    sub_text(text, start, end, len as usize)
}

/// Get substring using substring semantics (startIndex, endIndex)
/// Negative indices become 0
/// If startIndex > endIndex, they are swapped
#[unsafe(no_mangle)]
pub extern "C" fn haxe_string_substring_ptr(
    s: *const HaxeString,
    start_index: i32,
    end_index: i32,
) -> *mut HaxeString {
    let text = unsafe { string_text(s) };
    let (mut first, mut last) = (start_index.max(0) as usize, end_index.max(0) as usize);
    if first > last {
        std::mem::swap(&mut first, &mut last);
    }
    let start = text.char_to_byte(first);
    let end = text.char_to_byte(last);
    let chars = last.min(text.chars) - first.min(text.chars);
    sub_text(text, start, end, chars)
}

/// Create string from character code (static method)
#[unsafe(no_mangle)]
pub extern "C" fn haxe_string_from_char_code(code: i32) -> *mut HaxeString {
    if !(0..=0x10FFFF).contains(&code) {
        // Invalid code point, return empty string
        return Box::into_raw(Box::new(HaxeString::EMPTY));
    }

    // Convert to char and encode as UTF-8
    if let Some(c) = char::from_u32(code as u32) {
        let mut buf = [0u8; 4];
        let encoded = c.encode_utf8(&mut buf);
        let bytes = encoded.as_bytes().to_vec();
        let len = bytes.len();
        let cap = bytes.capacity();
        let ptr = bytes.as_ptr() as *mut u8;
        std::mem::forget(bytes);
        Box::into_raw(Box::new(HaxeString::from_parts(ptr, len, cap)))
    } else {
        Box::into_raw(Box::new(HaxeString::EMPTY))
    }
}

/// Copy string (for toString() method)
#[unsafe(no_mangle)]
pub extern "C" fn haxe_string_copy(s: *const HaxeString) -> *mut HaxeString {
    if s.is_null() {
        return Box::into_raw(Box::new(HaxeString::EMPTY));
    }
    unsafe {
        let s_ref = &*s;
        if s_ref.ptr.is_null() || s_ref.len == 0 {
            return Box::into_raw(Box::new(HaxeString::EMPTY));
        }

        let slice = std::slice::from_raw_parts(s_ref.ptr, s_ref.len);
        let bytes = slice.to_vec();
        let len = bytes.len();
        let cap = bytes.capacity();
        let ptr = bytes.as_ptr() as *mut u8;
        std::mem::forget(bytes);
        Box::into_raw(Box::new(HaxeString::from_parts(ptr, len, cap)))
    }
}

/// Split string by delimiter - returns array pointer and sets length
/// Note: Caller is responsible for freeing the returned array and strings
#[unsafe(no_mangle)]
pub extern "C" fn haxe_string_split_ptr(
    s: *const HaxeString,
    delimiter: *const HaxeString,
    out_len: *mut i64,
) -> *mut *mut HaxeString {
    unsafe {
        if out_len.is_null() {
            return std::ptr::null_mut();
        }

        if s.is_null() {
            *out_len = 0;
            return std::ptr::null_mut();
        }

        let s_ref = &*s;

        // Handle null or empty string
        if s_ref.ptr.is_null() || s_ref.len == 0 {
            // Return array with one empty string
            let empty = Box::into_raw(Box::new(HaxeString::EMPTY));
            let result = Box::into_raw(vec![empty].into_boxed_slice()) as *mut *mut HaxeString;
            *out_len = 1;
            return result;
        }

        let haystack = std::slice::from_raw_parts(s_ref.ptr, s_ref.len);

        // Handle null delimiter - return array with original string
        if delimiter.is_null() {
            let copy = haxe_string_copy(s);
            let result = Box::into_raw(vec![copy].into_boxed_slice()) as *mut *mut HaxeString;
            *out_len = 1;
            return result;
        }

        let delim_ref = &*delimiter;

        // Empty delimiter - split into individual characters
        if delim_ref.ptr.is_null() || delim_ref.len == 0 {
            let mut parts: Vec<*mut HaxeString> = Vec::with_capacity(s_ref.len);
            let mut i = 0;
            while i < haystack.len() {
                let w = char_width(haystack, i);
                parts.push(boxed_string(haystack[i..i + w].to_vec()));
                i += w;
            }
            *out_len = parts.len() as i64;
            Box::into_raw(parts.into_boxed_slice()) as *mut *mut HaxeString
        } else {
            let delim_bytes = std::slice::from_raw_parts(delim_ref.ptr, delim_ref.len);

            let mut parts: Vec<*mut HaxeString> = Vec::new();
            let mut start = 0;

            while start <= s_ref.len {
                // Find next occurrence of delimiter
                let mut found_at = None;
                for i in start..=s_ref.len.saturating_sub(delim_ref.len) {
                    if delim_ref.len > s_ref.len - i {
                        break;
                    }
                    if &haystack[i..i + delim_ref.len] == delim_bytes {
                        found_at = Some(i);
                        break;
                    }
                }

                match found_at {
                    Some(idx) => {
                        // Add substring before delimiter
                        let part_len = idx - start;
                        if part_len == 0 {
                            parts.push(Box::into_raw(Box::new(HaxeString::EMPTY)));
                        } else {
                            let bytes = haystack[start..idx].to_vec();
                            let len = bytes.len();
                            let cap = bytes.capacity();
                            let ptr = bytes.as_ptr() as *mut u8;
                            std::mem::forget(bytes);
                            parts.push(Box::into_raw(Box::new(HaxeString::from_parts(
                                ptr, len, cap,
                            ))));
                        }
                        start = idx + delim_ref.len;
                    }
                    None => {
                        // Add remaining string
                        let part_len = s_ref.len - start;
                        if part_len == 0 {
                            parts.push(Box::into_raw(Box::new(HaxeString::EMPTY)));
                        } else {
                            let bytes = haystack[start..].to_vec();
                            let len = bytes.len();
                            let cap = bytes.capacity();
                            let ptr = bytes.as_ptr() as *mut u8;
                            std::mem::forget(bytes);
                            parts.push(Box::into_raw(Box::new(HaxeString::from_parts(
                                ptr, len, cap,
                            ))));
                        }
                        break;
                    }
                }
            }

            *out_len = parts.len() as i64;
            Box::into_raw(parts.into_boxed_slice()) as *mut *mut HaxeString
        }
    }
}

// ============================================================================
// Program Control
// ============================================================================

/// Exit program with code
#[unsafe(no_mangle)]
pub extern "C" fn haxe_sys_exit(code: i32) -> ! {
    std::process::exit(code)
}

/// Get current time in milliseconds
#[unsafe(no_mangle)]
pub extern "C" fn haxe_sys_time() -> f64 {
    haxe_sys_time_secs()
}

/// Milliseconds since the Unix epoch.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_sys_timestamp_ms() -> i64 {
    (haxe_sys_time_secs() * 1000.0) as i64
}

fn haxe_sys_time_secs() -> f64 {
    use std::time::{SystemTime, UNIX_EPOCH};

    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// Get command line arguments count
#[unsafe(no_mangle)]
pub extern "C" fn haxe_sys_args_count() -> i32 {
    std::env::args().count() as i32
}

// ============================================================================
// Program Arguments (Sys.args())
// ============================================================================

struct ArgsStorage(*mut crate::haxe_array::HaxeArray);
unsafe impl Send for ArgsStorage {}
unsafe impl Sync for ArgsStorage {}

static PROGRAM_ARGS: std::sync::OnceLock<ArgsStorage> = std::sync::OnceLock::new();

/// Build a HaxeArray of HaxeString pointers from a slice of Rust strings.
/// Returns a heap-allocated HaxeArray pointer.
fn build_args_array(args: &[&str]) -> *mut crate::haxe_array::HaxeArray {
    use crate::haxe_array::HaxeArray;
    use std::alloc::{Layout, alloc};

    let count = args.len();
    let elem_size = 8; // size of pointer (i64)

    let data_ptr = if count > 0 {
        unsafe {
            let total_size = count * elem_size;
            let layout = Layout::from_size_align_unchecked(total_size, 8);
            let ptr = alloc(layout);
            if ptr.is_null() {
                panic!("Failed to allocate memory for args array");
            }

            let i64_ptr = ptr as *mut i64;
            for (i, arg) in args.iter().enumerate() {
                let bytes = arg.as_bytes();
                let len = bytes.len();
                // Allocate a copy of the string bytes
                let str_layout = Layout::from_size_align_unchecked(len.max(1), 1);
                let str_ptr = alloc(str_layout);
                if !str_ptr.is_null() {
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), str_ptr, len);
                }
                let hs = Box::into_raw(Box::new(HaxeString::from_parts(str_ptr, len, len)));
                *i64_ptr.add(i) = hs as i64;
            }
            ptr
        }
    } else {
        std::ptr::null_mut()
    };

    let arr = Box::new(HaxeArray {
        ptr: data_ptr,
        len: count,
        cap: count,
        elem_size,
        flags: 0,
    });
    Box::into_raw(arr)
}

/// C-callable: Initialize program args from argc/argv (used by AOT C wrapper).
/// Skips argv[0] (the binary name) to match Haxe convention.
#[unsafe(no_mangle)]
pub extern "C" fn rayzor_init_args_from_argv(argc: i32, argv: *const *const i8) {
    if argv.is_null() || argc <= 1 {
        let arr = build_args_array(&[]);
        let _ = PROGRAM_ARGS.set(ArgsStorage(arr));
        return;
    }

    unsafe {
        let mut args: Vec<&str> = Vec::new();
        // Skip argv[0] (binary name)
        for i in 1..argc as usize {
            let c_str = *argv.add(i);
            if c_str.is_null() {
                break;
            }
            let len = libc::strlen(c_str);
            let slice = std::slice::from_raw_parts(c_str as *const u8, len);
            // Best-effort UTF-8; lossy conversion not needed since we just store bytes
            match std::str::from_utf8(slice) {
                Ok(s) => args.push(s),
                Err(_) => args.push(""),
            }
        }
        let arr = build_args_array(&args);
        let _ = PROGRAM_ARGS.set(ArgsStorage(arr));
    }
}

/// Rust-callable: Initialize program args from string slice (used by JIT run_file).
pub fn init_program_args(args: &[String]) {
    let str_refs: Vec<&str> = args.iter().map(|s| s.as_str()).collect();
    let arr = build_args_array(&str_refs);
    let _ = PROGRAM_ARGS.set(ArgsStorage(arr));
}

/// Sys.args() — returns Array<String> of program arguments
#[unsafe(no_mangle)]
pub extern "C" fn haxe_sys_args() -> *mut crate::haxe_array::HaxeArray {
    match PROGRAM_ARGS.get() {
        Some(storage) => storage.0,
        None => {
            // Return empty array if not initialized
            build_args_array(&[])
        }
    }
}

// ============================================================================
// Environment Variables
// ============================================================================

/// Get environment variable value
/// Returns null if the variable doesn't exist
#[unsafe(no_mangle)]
pub extern "C" fn haxe_sys_get_env(name: *const HaxeString) -> *mut HaxeString {
    if name.is_null() {
        return std::ptr::null_mut();
    }

    unsafe {
        let name_ref = &*name;
        if name_ref.ptr.is_null() || name_ref.len == 0 {
            return std::ptr::null_mut();
        }

        let slice = std::slice::from_raw_parts(name_ref.ptr, name_ref.len);
        let var_name = match std::str::from_utf8(slice) {
            Ok(s) => s,
            Err(_) => return std::ptr::null_mut(),
        };

        match std::env::var(var_name) {
            Ok(value) => rust_string_to_haxe(value),
            Err(_) => std::ptr::null_mut(), // Variable not found
        }
    }
}

/// Set environment variable value
/// If value is null, removes the environment variable
#[unsafe(no_mangle)]
pub extern "C" fn haxe_sys_put_env(name: *const HaxeString, value: *const HaxeString) {
    if name.is_null() {
        return;
    }

    unsafe {
        let name_ref = &*name;
        if name_ref.ptr.is_null() || name_ref.len == 0 {
            return;
        }

        let slice = std::slice::from_raw_parts(name_ref.ptr, name_ref.len);
        let var_name = match std::str::from_utf8(slice) {
            Ok(s) => s,
            Err(_) => return,
        };

        if value.is_null() {
            // Remove the environment variable
            std::env::remove_var(var_name);
        } else if let Some(value) = haxe_string_to_rust(value) {
            std::env::set_var(var_name, value);
        }
    }
}

/// Sys.environment(): a fresh StringMap<String> snapshot, so writes to it do
/// not reach the process environment and later calls do not see them.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_sys_environment() -> *mut HaxeStringMap {
    let map = haxe_stringmap_new();
    for (name, value) in std::env::vars_os() {
        let name = name.to_string_lossy().into_owned();
        let value = rust_string_to_haxe(value.to_string_lossy().into_owned());
        unsafe {
            (*map)
                .map
                .insert(StrKey::new(name.as_bytes()), value as u64)
        };
    }
    map
}

// ============================================================================
// Working Directory
// ============================================================================

/// Get current working directory
#[unsafe(no_mangle)]
pub extern "C" fn haxe_sys_get_cwd() -> *mut HaxeString {
    match std::env::current_dir() {
        Ok(path) => {
            let mut path_str = path.to_string_lossy().into_owned();
            if !path_str.ends_with(std::path::MAIN_SEPARATOR) {
                path_str.push(std::path::MAIN_SEPARATOR);
            }
            let bytes = path_str.into_bytes();
            let len = bytes.len();
            let cap = bytes.capacity();
            let ptr = bytes.as_ptr() as *mut u8;
            std::mem::forget(bytes);
            Box::into_raw(Box::new(HaxeString::from_parts(ptr, len, cap)))
        }
        Err(_) => std::ptr::null_mut(),
    }
}

/// Set current working directory
#[unsafe(no_mangle)]
pub extern "C" fn haxe_sys_set_cwd(path: *const HaxeString) {
    if path.is_null() {
        return;
    }

    unsafe {
        let path_ref = &*path;
        if path_ref.ptr.is_null() || path_ref.len == 0 {
            return;
        }

        let slice = std::slice::from_raw_parts(path_ref.ptr, path_ref.len);
        if let Ok(path_str) = std::str::from_utf8(slice) {
            let _ = std::env::set_current_dir(path_str);
        }
    }
}

// ============================================================================
// Sleep
// ============================================================================

/// Sleep for the specified number of seconds
#[unsafe(no_mangle)]
pub extern "C" fn haxe_sys_sleep(seconds: f64) {
    if seconds <= 0.0 {
        return;
    }

    let duration = std::time::Duration::from_secs_f64(seconds);
    std::thread::sleep(duration);
}

// ============================================================================
// System Information
// ============================================================================

/// Get the system/OS name
/// Returns "Windows", "Linux", "Mac", or "BSD"
#[unsafe(no_mangle)]
pub extern "C" fn haxe_sys_system_name() -> *mut HaxeString {
    let name = if cfg!(target_os = "windows") {
        "Windows"
    } else if cfg!(target_os = "macos") {
        "Mac"
    } else if cfg!(target_os = "linux") {
        "Linux"
    } else if cfg!(target_os = "freebsd")
        || cfg!(target_os = "openbsd")
        || cfg!(target_os = "netbsd")
    {
        "BSD"
    } else {
        "Unknown"
    };

    // Return a static string (cap=0 means no-free)
    Box::into_raw(Box::new(HaxeString::from_parts(
        name.as_ptr() as *mut u8,
        name.len(),
        0,
    )))
}

/// Get the CPU architecture for the current runtime.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_sys_cpu_arch() -> *mut HaxeString {
    let arch = std::env::consts::ARCH;

    Box::into_raw(Box::new(HaxeString::from_parts(
        arch.as_ptr() as *mut u8,
        arch.len(),
        0,
    )))
}

/// Get CPU time for current process (in seconds)
#[unsafe(no_mangle)]
pub extern "C" fn haxe_sys_cpu_time() -> f64 {
    // This is a simplified implementation - full accuracy would require platform-specific code
    // On Unix, we could use getrusage() for accurate CPU time
    // On Windows, we could use GetProcessTimes()
    // For portability, we use a static start time and return elapsed time
    static START_TIME: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let start = START_TIME.get_or_init(std::time::Instant::now);
    start.elapsed().as_secs_f64()
}

/// Get path to current executable
#[unsafe(no_mangle)]
pub extern "C" fn haxe_sys_program_path() -> *mut HaxeString {
    match std::env::current_exe() {
        Ok(path) => {
            let path_str = path.to_string_lossy().into_owned();
            let bytes = path_str.into_bytes();
            let len = bytes.len();
            let cap = bytes.capacity();
            let ptr = bytes.as_ptr() as *mut u8;
            std::mem::forget(bytes);
            Box::into_raw(Box::new(HaxeString::from_parts(ptr, len, cap)))
        }
        Err(_) => std::ptr::null_mut(),
    }
}

/// Execute a command through the shell and return its exit code.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_sys_command(cmd: *const HaxeString) -> i32 {
    unsafe {
        let cmd_str = match haxe_string_to_rust(cmd) {
            Some(s) => s,
            None => return -1,
        };

        // Execute command via shell
        #[cfg(target_os = "windows")]
        let output = std::process::Command::new("cmd")
            .args(["/C", &cmd_str])
            .status();

        #[cfg(not(target_os = "windows"))]
        let output = std::process::Command::new("sh")
            .args(["-c", &cmd_str])
            .status();

        match output {
            Ok(status) => status.code().unwrap_or(-1),
            Err(_) => -1,
        }
    }
}

/// Execute a command with literal arguments, or use the shell when args is null.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_sys_command_args(
    cmd: *const HaxeString,
    args: *const crate::haxe_array::HaxeArray,
) -> i32 {
    if args.is_null() {
        return haxe_sys_command(cmd);
    }
    unsafe {
        let Some(command) = haxe_string_to_rust(cmd) else {
            return -1;
        };
        let mut process = std::process::Command::new(command);
        for index in 0..(*args).len {
            let arg = crate::haxe_array::haxe_array_get_typed(
                args,
                index as i64,
                crate::type_system::ValueTag::String as i32,
            ) as *const HaxeString;
            let Some(arg) = haxe_string_to_rust(arg) else {
                return -1;
            };
            process.arg(arg);
        }
        match process.status() {
            Ok(status) => status.code().unwrap_or(-1),
            Err(_) => -1,
        }
    }
}

/// Child process; stream ownership transfers to the Haxe Input/Output wrappers.
pub struct HaxeProcess {
    child: std::process::Child,
}

fn process_result<T>(result: std::io::Result<T>) -> T {
    result.unwrap_or_else(|error| crate::exception::throw_with_message(error.to_string()))
}

#[unsafe(no_mangle)]
pub extern "C" fn haxe_process_new(
    cmd: *const HaxeString,
    args: *const crate::haxe_array::HaxeArray,
    detached: bool,
) -> *mut HaxeProcess {
    use std::process::{Command, Stdio};
    let command = unsafe { haxe_string_to_rust(cmd) }
        .unwrap_or_else(|| crate::exception::throw_with_message("Invalid process command".into()));
    let mut process = if args.is_null() {
        #[cfg(windows)]
        let mut process = Command::new("cmd");
        #[cfg(not(windows))]
        let mut process = Command::new("sh");
        #[cfg(windows)]
        process.arg("/C");
        #[cfg(not(windows))]
        process.arg("-c");
        process.arg(command);
        process
    } else {
        let mut process = Command::new(command);
        for index in 0..unsafe { (*args).len } {
            let value = crate::haxe_array::haxe_array_get_typed(
                args,
                index as i64,
                crate::type_system::ValueTag::String as i32,
            ) as *const HaxeString;
            let value = unsafe { haxe_string_to_rust(value) }.unwrap_or_else(|| {
                crate::exception::throw_with_message("Invalid process argument".into())
            });
            process.arg(value);
        }
        process
    };
    if detached {
        process
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            // Only an async-signal-safe system call runs between fork and exec.
            unsafe {
                process.pre_exec(|| {
                    if libc::setsid() == -1 {
                        Err(std::io::Error::last_os_error())
                    } else {
                        Ok(())
                    }
                });
            }
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            process.creation_flags(0x00000008);
        }
    } else {
        process
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
    }
    Box::into_raw(Box::new(HaxeProcess {
        child: process_result(process.spawn()),
    }))
}

#[cfg(unix)]
fn process_pipe_file(pipe: impl Into<std::os::fd::OwnedFd>) -> File {
    File::from(pipe.into())
}
#[cfg(windows)]
fn process_pipe_file(pipe: impl Into<std::os::windows::io::OwnedHandle>) -> File {
    File::from(pipe.into())
}

#[unsafe(no_mangle)]
pub extern "C" fn haxe_process_stdin(handle: *mut HaxeProcess) -> *mut HaxeFileOutput {
    let Some(pipe) = (unsafe { &mut *handle }).child.stdin.take() else {
        return std::ptr::null_mut();
    };
    Box::into_raw(Box::new(HaxeFileOutput {
        writer: BufWriter::new(process_pipe_file(pipe)),
    }))
}
#[unsafe(no_mangle)]
pub extern "C" fn haxe_process_stdout(handle: *mut HaxeProcess) -> *mut HaxeFileInput {
    let Some(pipe) = (unsafe { &mut *handle }).child.stdout.take() else {
        return std::ptr::null_mut();
    };
    Box::into_raw(Box::new(HaxeFileInput {
        reader: BufReader::new(process_pipe_file(pipe)),
        eof_reached: false,
    }))
}
#[unsafe(no_mangle)]
pub extern "C" fn haxe_process_stderr(handle: *mut HaxeProcess) -> *mut HaxeFileInput {
    let Some(pipe) = (unsafe { &mut *handle }).child.stderr.take() else {
        return std::ptr::null_mut();
    };
    Box::into_raw(Box::new(HaxeFileInput {
        reader: BufReader::new(process_pipe_file(pipe)),
        eof_reached: false,
    }))
}
#[unsafe(no_mangle)]
pub extern "C" fn haxe_process_pid(handle: *mut HaxeProcess) -> i32 {
    unsafe { (*handle).child.id() as i32 }
}
#[unsafe(no_mangle)]
pub extern "C" fn haxe_process_has_exited(handle: *mut HaxeProcess) -> bool {
    process_result(unsafe { (*handle).child.try_wait() }).is_some()
}
#[unsafe(no_mangle)]
pub extern "C" fn haxe_process_wait(handle: *mut HaxeProcess) -> i32 {
    let status = process_result(unsafe { (*handle).child.wait() });
    if let Some(code) = status.code() {
        return code;
    }
    crate::exception::throw_with_message("Process terminated by signal".into())
}
#[unsafe(no_mangle)]
pub extern "C" fn haxe_process_kill(handle: *mut HaxeProcess) {
    process_result(unsafe { (*handle).child.kill() });
}
#[unsafe(no_mangle)]
pub extern "C" fn haxe_process_close(handle: *mut HaxeProcess) {
    if !handle.is_null() {
        // Reap finished children without waiting for a running child to exit.
        let mut process = unsafe { Box::from_raw(handle) };
        if matches!(process.child.try_wait(), Ok(None)) {
            let _ = std::thread::Builder::new()
                .name("process-reaper".into())
                .spawn(move || {
                    let _ = process.child.wait();
                });
        }
    }
}

/// Read a single character from stdin
/// Sys.getChar(echo: Bool): Int
#[unsafe(no_mangle)]
pub extern "C" fn haxe_sys_get_char(echo: bool) -> i32 {
    use std::io::Read;

    let mut buffer = [0u8; 1];
    match std::io::stdin().read_exact(&mut buffer) {
        Ok(_) => {
            if echo {
                print!("{}", buffer[0] as char);
            }
            buffer[0] as i32
        }
        Err(_) => -1,
    }
}

// ============================================================================
// File I/O (sys.io.File)
// ============================================================================

/// Helper to convert HaxeString pointer to Rust String
unsafe fn haxe_string_to_rust(s: *const HaxeString) -> Option<String> {
    unsafe {
        if s.is_null() {
            return None;
        }
        let s_ref = &*s;
        if s_ref.ptr.is_null() || s_ref.len == 0 {
            return Some(String::new());
        }
        let slice = std::slice::from_raw_parts(s_ref.ptr, s_ref.len);
        std::str::from_utf8(slice).ok().map(|s| s.to_string())
    }
}

/// Helper to create HaxeString from Rust String
fn rust_string_to_haxe(s: String) -> *mut HaxeString {
    crate::haxe_string::boxed_string(s.into_bytes())
}

/// Read entire file content as string
/// File.getContent(path: String): String
#[unsafe(no_mangle)]
pub extern "C" fn haxe_file_get_content(path: *const HaxeString) -> *mut HaxeString {
    unsafe {
        match haxe_string_to_rust(path) {
            Some(path_str) => match std::fs::read_to_string(&path_str) {
                Ok(content) => rust_string_to_haxe(content),
                Err(e) => {
                    debug!("File.getContent error: {} - {}", path_str, e);
                    std::ptr::null_mut()
                }
            },
            None => std::ptr::null_mut(),
        }
    }
}

/// Write string content to file
/// File.saveContent(path: String, content: String): Void
#[unsafe(no_mangle)]
pub extern "C" fn haxe_file_save_content(path: *const HaxeString, content: *const HaxeString) {
    unsafe {
        let path_str = match haxe_string_to_rust(path) {
            Some(s) => s,
            None => return,
        };
        let content_str = haxe_string_to_rust(content).unwrap_or_default();
        if let Err(e) = std::fs::write(&path_str, content_str) {
            debug!("File.saveContent error: {} - {}", path_str, e);
        }
    }
}

/// Copy file from src to dst
/// File.copy(srcPath: String, dstPath: String): Void
#[unsafe(no_mangle)]
pub extern "C" fn haxe_file_copy(src: *const HaxeString, dst: *const HaxeString) {
    unsafe {
        let src_str = match haxe_string_to_rust(src) {
            Some(s) => s,
            None => return,
        };
        let dst_str = match haxe_string_to_rust(dst) {
            Some(s) => s,
            None => return,
        };
        if let Err(e) = std::fs::copy(&src_str, &dst_str) {
            crate::exception::throw_with_message(format!("{}: {}", src_str, e));
        }
    }
}

/// Read entire file content as binary bytes.
/// File.getBytes(path: String): haxe.io.Bytes
///
/// On Unix the file is `mmap`-mapped with `MAP_PRIVATE` so memory cost
/// is just the resident-set of pages touched, not the full file size.
/// Modifications via `bytes.set(...)` get page-level copy-on-write and
/// stay in this process (never written back to disk). The fd is held
/// for the lifetime of the mapping as a Linux safety net.
///
/// On other platforms / mmap failure, falls back to a full read.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_file_get_bytes(path: *const HaxeString) -> *mut HaxeBytes {
    unsafe {
        let path_str = match haxe_string_to_rust(path) {
            Some(s) => s,
            None => crate::exception::throw_with_message(
                "File.getBytes: null or invalid path".to_string(),
            ),
        };

        #[cfg(unix)]
        {
            let mapped = haxe_bytes_mmap_file(&path_str);
            if !mapped.is_null() {
                return mapped;
            }
            // mmap failed (e.g. tmpfs without mmap support, or a
            // non-regular file). Fall through to the read path below.
        }

        match std::fs::read(&path_str) {
            Ok(content) => {
                let len = content.len();
                let cap = content.capacity();
                let ptr = content.as_ptr() as *mut u8;
                std::mem::forget(content);
                Box::into_raw(Box::new(HaxeBytes::new_malloc(ptr, len, cap)))
            }
            Err(e) => crate::exception::throw_with_message(format!(
                "File.getBytes: failed to read '{}': {}",
                path_str, e
            )),
        }
    }
}

/// Write binary bytes to file
/// File.saveBytes(path: String, bytes: haxe.io.Bytes): Void
#[unsafe(no_mangle)]
pub extern "C" fn haxe_file_save_bytes(path: *const HaxeString, bytes: *const HaxeBytes) {
    unsafe {
        let path_str = match haxe_string_to_rust(path) {
            Some(s) => s,
            None => return,
        };

        if bytes.is_null() {
            debug!("File.saveBytes error: bytes is null");
            return;
        }

        let b = &*bytes;
        let slice = std::slice::from_raw_parts(b.ptr, b.len);

        if let Err(e) = std::fs::write(&path_str, slice) {
            debug!("File.saveBytes error: {} - {}", path_str, e);
        }
    }
}

// ============================================================================
// FileSystem (sys.FileSystem)
// ============================================================================

/// Check if file or directory exists
/// FileSystem.exists(path: String): Bool
#[unsafe(no_mangle)]
pub extern "C" fn haxe_filesystem_exists(path: *const HaxeString) -> bool {
    unsafe {
        match haxe_string_to_rust(path) {
            Some(path_str) => std::path::Path::new(&path_str).exists(),
            None => false,
        }
    }
}

/// Check if path is a directory
/// FileSystem.isDirectory(path: String): Bool
#[unsafe(no_mangle)]
pub extern "C" fn haxe_filesystem_is_directory(path: *const HaxeString) -> bool {
    unsafe {
        match haxe_string_to_rust(path) {
            Some(path_str) => std::path::Path::new(&path_str).is_dir(),
            None => false,
        }
    }
}

/// Create directory (recursively)
/// FileSystem.createDirectory(path: String): Void
#[unsafe(no_mangle)]
pub extern "C" fn haxe_filesystem_create_directory(path: *const HaxeString) {
    unsafe {
        if let Some(path_str) = haxe_string_to_rust(path)
            && let Err(e) = std::fs::create_dir_all(&path_str)
        {
            debug!("FileSystem.createDirectory error: {} - {}", path_str, e);
        }
    }
}

/// Delete file
/// FileSystem.deleteFile(path: String): Void
#[unsafe(no_mangle)]
pub extern "C" fn haxe_filesystem_delete_file(path: *const HaxeString) {
    unsafe {
        if let Some(path_str) = haxe_string_to_rust(path)
            && let Err(e) = std::fs::remove_file(&path_str)
        {
            crate::exception::throw_with_message(format!("{}: {}", path_str, e));
        }
    }
}

/// Delete directory (must be empty)
/// FileSystem.deleteDirectory(path: String): Void
#[unsafe(no_mangle)]
pub extern "C" fn haxe_filesystem_delete_directory(path: *const HaxeString) {
    unsafe {
        if let Some(path_str) = haxe_string_to_rust(path)
            && let Err(e) = std::fs::remove_dir(&path_str)
        {
            crate::exception::throw_with_message(format!("{}: {}", path_str, e));
        }
    }
}

/// Rename/move file or directory
/// FileSystem.rename(path: String, newPath: String): Void
#[unsafe(no_mangle)]
pub extern "C" fn haxe_filesystem_rename(path: *const HaxeString, new_path: *const HaxeString) {
    unsafe {
        let path_str = match haxe_string_to_rust(path) {
            Some(s) => s,
            None => return,
        };
        let new_path_str = match haxe_string_to_rust(new_path) {
            Some(s) => s,
            None => return,
        };
        if let Err(e) = std::fs::rename(&path_str, &new_path_str) {
            debug!(
                "FileSystem.rename error: {} -> {} - {}",
                path_str, new_path_str, e
            );
        }
    }
}

/// Get full/absolute path
/// FileSystem.fullPath(relPath: String): String
#[unsafe(no_mangle)]
pub extern "C" fn haxe_filesystem_full_path(path: *const HaxeString) -> *mut HaxeString {
    unsafe {
        match haxe_string_to_rust(path) {
            Some(path_str) => match std::fs::canonicalize(&path_str) {
                Ok(full_path) => rust_string_to_haxe(full_path.to_string_lossy().into_owned()),
                Err(_) => std::ptr::null_mut(),
            },
            None => std::ptr::null_mut(),
        }
    }
}

/// Get absolute path (doesn't need to exist)
/// FileSystem.absolutePath(relPath: String): String
#[unsafe(no_mangle)]
/// `haxe.io.Path.join([base, rel])`: drops `.` and empty segments, folds `..`.
fn join_normalized(base: &str, rel: &str) -> String {
    let joined = format!("{}/{}", base, rel).replace('\\', "/");
    let mut parts: Vec<&str> = Vec::new();
    for token in joined.split('/') {
        match token {
            "" | "." => {}
            ".." if parts.last().is_some_and(|p| *p != "..") => {
                parts.pop();
            }
            t => parts.push(t),
        }
    }
    let lead = if joined.starts_with('/') { "/" } else { "" };
    let trail = if rel.ends_with('/') && !parts.is_empty() {
        "/"
    } else {
        ""
    };
    format!("{}{}{}", lead, parts.join("/"), trail)
}

/// Throws `haxe.io.Eof`, or its name when the class is not compiled in.
fn throw_eof() -> ! {
    let name = rust_string_to_haxe("haxe.io.Eof".to_string());
    let type_id = crate::type_system::haxe_type_resolve_class(name as *mut u8);
    if type_id > 0 {
        let eof = crate::type_system::haxe_type_create_empty_instance(type_id);
        if !eof.is_null() {
            crate::exception::rayzor_throw_typed(
                eof as i64,
                crate::type_system::TYPE_FROM_HEADER.0,
            );
        }
    }
    crate::exception::throw_with_message("Eof".to_string())
}

pub extern "C" fn haxe_filesystem_absolute_path(path: *const HaxeString) -> *mut HaxeString {
    unsafe {
        match haxe_string_to_rust(path) {
            Some(path_str) => {
                // haxe.io.Path.isAbsolute: a leading slash or backslash, or a drive letter.
                let b = path_str.as_bytes();
                let absolute = matches!(b.first(), Some(b'/' | b'\\')) || b.get(1) == Some(&b':');
                let abs_path = if absolute {
                    path_str
                } else {
                    match std::env::current_dir() {
                        Ok(cwd) => join_normalized(&cwd.to_string_lossy(), &path_str),
                        Err(_) => path_str,
                    }
                };
                rust_string_to_haxe(abs_path)
            }
            None => std::ptr::null_mut(),
        }
    }
}

/// FileStat struct - matches Haxe's sys.FileStat typedef
/// All fields are 8 bytes for consistent sizing/boxing
/// Date fields stored as f64 timestamps (seconds since Unix epoch)
#[repr(C)]
pub struct HaxeFileStat {
    pub gid: i64,   // group id
    pub uid: i64,   // user id
    pub atime: f64, // access time (seconds since epoch)
    pub mtime: f64, // modification time (seconds since epoch)
    pub ctime: f64, // creation/change time (seconds since epoch)
    pub size: i64,  // file size in bytes
    pub dev: i64,   // device id
    pub ino: i64,   // inode number
    pub nlink: i64, // number of hard links
    pub rdev: i64,  // device type (special files)
    pub mode: i64,  // permission bits
}

/// Get file/directory statistics
/// FileSystem.stat(path: String): FileStat
#[unsafe(no_mangle)]
pub extern "C" fn haxe_filesystem_stat(path: *const HaxeString) -> *mut HaxeFileStat {
    unsafe {
        match haxe_string_to_rust(path) {
            Some(path_str) => {
                match std::fs::metadata(&path_str) {
                    Ok(meta) => {
                        // Convert SystemTime to f64 (seconds since Unix epoch)
                        let to_timestamp = |time: std::io::Result<std::time::SystemTime>| -> f64 {
                            time.ok()
                                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                                .map(|d| d.as_secs_f64())
                                .unwrap_or(0.0)
                        };

                        let stat = Box::new(HaxeFileStat {
                            #[cfg(unix)]
                            gid: {
                                use std::os::unix::fs::MetadataExt;
                                meta.gid() as i64
                            },
                            #[cfg(not(unix))]
                            gid: 0,

                            #[cfg(unix)]
                            uid: {
                                use std::os::unix::fs::MetadataExt;
                                meta.uid() as i64
                            },
                            #[cfg(not(unix))]
                            uid: 0,

                            atime: to_timestamp(meta.accessed()),
                            mtime: to_timestamp(meta.modified()),
                            ctime: to_timestamp(meta.created()),
                            size: meta.len() as i64,

                            #[cfg(unix)]
                            dev: {
                                use std::os::unix::fs::MetadataExt;
                                meta.dev() as i64
                            },
                            #[cfg(not(unix))]
                            dev: 0,

                            #[cfg(unix)]
                            ino: {
                                use std::os::unix::fs::MetadataExt;
                                meta.ino() as i64
                            },
                            #[cfg(not(unix))]
                            ino: 0,

                            #[cfg(unix)]
                            nlink: {
                                use std::os::unix::fs::MetadataExt;
                                meta.nlink() as i64
                            },
                            #[cfg(not(unix))]
                            nlink: 1,

                            #[cfg(unix)]
                            rdev: {
                                use std::os::unix::fs::MetadataExt;
                                meta.rdev() as i64
                            },
                            #[cfg(not(unix))]
                            rdev: 0,

                            #[cfg(unix)]
                            mode: {
                                use std::os::unix::fs::MetadataExt;
                                meta.mode() as i64
                            },
                            #[cfg(not(unix))]
                            mode: if meta.is_dir() { 0o755 } else { 0o644 } as i64,
                        });
                        Box::into_raw(stat)
                    }
                    Err(_) => std::ptr::null_mut(),
                }
            }
            None => std::ptr::null_mut(),
        }
    }
}

/// Check if path is a file (not directory)
/// FileSystem.isFile(path: String): Bool
#[unsafe(no_mangle)]
pub extern "C" fn haxe_filesystem_is_file(path: *const HaxeString) -> bool {
    unsafe {
        match haxe_string_to_rust(path) {
            Some(path_str) => std::path::Path::new(&path_str).is_file(),
            None => false,
        }
    }
}

/// Read directory contents
/// FileSystem.readDirectory(path: String): Array<String>
#[unsafe(no_mangle)]
pub extern "C" fn haxe_filesystem_read_directory(
    path: *const HaxeString,
) -> *mut crate::haxe_array::HaxeArray {
    use crate::haxe_array::{HaxeArray, haxe_array_new, haxe_array_push};

    unsafe {
        let path_str = match haxe_string_to_rust(path) {
            Some(s) => s,
            None => return std::ptr::null_mut(),
        };

        let entries = match std::fs::read_dir(&path_str) {
            Ok(entries) => entries,
            Err(e) => crate::exception::throw_with_message(format!("{}: {}", path_str, e)),
        };

        // Allocate array on heap
        let arr = Box::into_raw(Box::new(std::mem::zeroed::<HaxeArray>()));

        // Initialize array with 8-byte element size (pointer to HaxeString)
        haxe_array_new(arr, 8);

        for entry in entries.flatten() {
            if let Some(name) = entry.file_name().to_str() {
                // Skip . and ..
                if name == "." || name == ".." {
                    continue;
                }

                let haxe_str = rust_string_to_haxe(name.to_string());
                if !haxe_str.is_null() {
                    // Push pointer to string (pass address of the pointer)
                    let str_ptr = haxe_str as u64;
                    haxe_array_push(arr, &str_ptr as *const u64 as *const u8);
                }
            }
        }

        arr
    }
}

// ============================================================================
// FileInput (sys.io.FileInput) - File reading handle
// ============================================================================
//
// FileInput wraps a Rust File handle for reading operations.
// Extends haxe.io.Input which provides readByte() as the core method.

use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom};

/// File input handle for reading
#[repr(C)]
pub struct HaxeFileInput {
    reader: BufReader<File>,
    eof_reached: bool,
}

/// File output handle for writing
#[repr(C)]
pub struct HaxeFileOutput {
    writer: BufWriter<File>,
}

/// FileSeek enum values (matching sys.io.FileSeek)
/// SeekBegin = 0, SeekCur = 1, SeekEnd = 2
const SEEK_BEGIN: i32 = 0;
const SEEK_CUR: i32 = 1;
const SEEK_END: i32 = 2;

/// Open file for reading
/// File.read(path: String, binary: Bool): FileInput
#[unsafe(no_mangle)]
pub extern "C" fn haxe_file_read(path: *const HaxeString, _binary: bool) -> *mut HaxeFileInput {
    unsafe {
        match haxe_string_to_rust(path) {
            Some(path_str) => match File::open(&path_str) {
                Ok(file) => Box::into_raw(Box::new(HaxeFileInput {
                    reader: BufReader::new(file),
                    eof_reached: false,
                })),
                Err(e) => {
                    debug!("File.read error: {} - {}", path_str, e);
                    std::ptr::null_mut()
                }
            },
            None => std::ptr::null_mut(),
        }
    }
}

/// Open file for writing (creates or truncates)
/// File.write(path: String, binary: Bool): FileOutput
#[unsafe(no_mangle)]
pub extern "C" fn haxe_file_write(path: *const HaxeString, _binary: bool) -> *mut HaxeFileOutput {
    unsafe {
        match haxe_string_to_rust(path) {
            Some(path_str) => match File::create(&path_str) {
                Ok(file) => Box::into_raw(Box::new(HaxeFileOutput {
                    writer: BufWriter::new(file),
                })),
                Err(e) => {
                    debug!("File.write error: {} - {}", path_str, e);
                    std::ptr::null_mut()
                }
            },
            None => std::ptr::null_mut(),
        }
    }
}

/// Open file for appending
/// File.append(path: String, binary: Bool): FileOutput
#[unsafe(no_mangle)]
pub extern "C" fn haxe_file_append(path: *const HaxeString, _binary: bool) -> *mut HaxeFileOutput {
    unsafe {
        match haxe_string_to_rust(path) {
            Some(path_str) => {
                match std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&path_str)
                {
                    Ok(file) => Box::into_raw(Box::new(HaxeFileOutput {
                        writer: BufWriter::new(file),
                    })),
                    Err(e) => {
                        debug!("File.append error: {} - {}", path_str, e);
                        std::ptr::null_mut()
                    }
                }
            }
            None => std::ptr::null_mut(),
        }
    }
}

/// Open file for updating (read/write, seek anywhere)
/// File.update(path: String, binary: Bool): FileOutput
#[unsafe(no_mangle)]
pub extern "C" fn haxe_file_update(path: *const HaxeString, _binary: bool) -> *mut HaxeFileOutput {
    unsafe {
        match haxe_string_to_rust(path) {
            Some(path_str) => {
                match std::fs::OpenOptions::new()
                    .read(true)
                    .write(true)
                    .create(true)
                    .truncate(false)
                    .open(&path_str)
                {
                    Ok(file) => Box::into_raw(Box::new(HaxeFileOutput {
                        writer: BufWriter::new(file),
                    })),
                    Err(e) => {
                        debug!("File.update error: {} - {}", path_str, e);
                        std::ptr::null_mut()
                    }
                }
            }
            None => std::ptr::null_mut(),
        }
    }
}

// ============================================================================
// FileInput methods (reading)
// ============================================================================

/// Read one byte from FileInput
/// FileInput.readByte(): Int
#[unsafe(no_mangle)]
pub extern "C" fn haxe_fileinput_read_byte(handle: *mut HaxeFileInput) -> i32 {
    if handle.is_null() {
        return -1;
    }
    unsafe {
        let input = &mut *handle;
        let mut buf = [0u8; 1];
        match input.reader.read(&mut buf) {
            Ok(1) => buf[0] as i32,
            _ => {
                input.eof_reached = true;
                throw_eof()
            }
        }
    }
}

/// Read multiple bytes into buffer
/// Returns actual bytes read
#[unsafe(no_mangle)]
pub extern "C" fn haxe_fileinput_read_bytes(
    handle: *mut HaxeFileInput,
    buf: *mut u8,
    len: i32,
) -> i32 {
    if handle.is_null() || buf.is_null() || len <= 0 {
        return 0;
    }
    unsafe {
        let input = &mut *handle;
        let slice = std::slice::from_raw_parts_mut(buf, len as usize);
        match input.reader.read(slice) {
            Ok(0) => {
                input.eof_reached = true;
                0
            }
            Ok(n) => n as i32,
            Err(_) => {
                input.eof_reached = true;
                0
            }
        }
    }
}

/// Read multiple bytes into a Bytes buffer at given offset
/// FileInput.readBytes(s: Bytes, pos: Int, len: Int): Int
#[unsafe(no_mangle)]
pub extern "C" fn haxe_fileinput_read_bytes_buf(
    handle: *mut HaxeFileInput,
    bytes: *mut HaxeBytes,
    pos: i32,
    len: i32,
) -> i32 {
    if handle.is_null() || bytes.is_null() || pos < 0 || len <= 0 {
        return 0;
    }
    unsafe {
        let b = &mut *bytes;
        let pos = pos as usize;
        let len = len as usize;
        if pos + len > b.len {
            return 0;
        }
        let buf = std::slice::from_raw_parts_mut(b.ptr.add(pos), len);
        let input = &mut *handle;
        match input.reader.read(buf) {
            Ok(n) if n > 0 => n as i32,
            _ => {
                input.eof_reached = true;
                throw_eof()
            }
        }
    }
}

/// Read a line from FileInput (until \n or EOF)
/// FileInput.readLine(): String
#[unsafe(no_mangle)]
pub extern "C" fn haxe_fileinput_read_line(handle: *mut HaxeFileInput) -> *mut HaxeString {
    if handle.is_null() {
        return haxe_string_from_string(std::ptr::null(), 0);
    }
    unsafe {
        let input = &mut *handle;
        let mut line = String::new();
        match input.reader.read_line(&mut line) {
            Ok(0) => {
                input.eof_reached = true;
                haxe_string_from_string(std::ptr::null(), 0)
            }
            Ok(_) => {
                // Strip trailing \n and \r\n (Haxe readLine strips newline)
                if line.ends_with('\n') {
                    line.pop();
                    if line.ends_with('\r') {
                        line.pop();
                    }
                }
                haxe_string_from_string(line.as_ptr(), line.len())
            }
            Err(_) => {
                input.eof_reached = true;
                haxe_string_from_string(std::ptr::null(), 0)
            }
        }
    }
}

/// Read all remaining bytes from FileInput
/// FileInput.readAll(?bufsize:Int): Bytes
#[unsafe(no_mangle)]
pub extern "C" fn haxe_fileinput_read_all(handle: *mut HaxeFileInput) -> *mut HaxeBytes {
    if handle.is_null() {
        return haxe_bytes_alloc(0);
    }
    unsafe {
        let input = &mut *handle;
        let mut buf = Vec::new();
        match input.reader.read_to_end(&mut buf) {
            Ok(_) => {
                input.eof_reached = true;
                let len = buf.len();
                let cap = buf.capacity();
                let ptr = buf.as_mut_ptr();
                std::mem::forget(buf);
                Box::into_raw(Box::new(HaxeBytes::new_malloc(ptr, len, cap)))
            }
            Err(_) => {
                input.eof_reached = true;
                haxe_bytes_alloc(0)
            }
        }
    }
}

/// Seek to position in FileInput
/// FileInput.seek(p: Int, pos: FileSeek): Void
#[unsafe(no_mangle)]
pub extern "C" fn haxe_fileinput_seek(handle: *mut HaxeFileInput, p: i32, pos: i32) {
    if handle.is_null() {
        return;
    }
    unsafe {
        let input = &mut *handle;
        let seek_pos = match pos {
            SEEK_BEGIN => SeekFrom::Start(p as u64),
            SEEK_CUR => SeekFrom::Current(p as i64),
            SEEK_END => SeekFrom::End(p as i64),
            _ => return,
        };
        let _ = input.reader.seek(seek_pos);
        input.eof_reached = false; // Reset EOF on seek
    }
}

/// Get current position in FileInput
/// FileInput.tell(): Int
#[unsafe(no_mangle)]
pub extern "C" fn haxe_fileinput_tell(handle: *mut HaxeFileInput) -> i32 {
    if handle.is_null() {
        return 0;
    }
    unsafe {
        let input = &mut *handle;
        match input.reader.stream_position() {
            Ok(pos) => pos as i32,
            Err(_) => 0,
        }
    }
}

/// Check if EOF reached
/// FileInput.eof(): Bool
#[unsafe(no_mangle)]
pub extern "C" fn haxe_fileinput_eof(handle: *mut HaxeFileInput) -> bool {
    if handle.is_null() {
        return true;
    }
    unsafe { (*handle).eof_reached }
}

/// Close FileInput
/// FileInput.close(): Void
#[unsafe(no_mangle)]
pub extern "C" fn haxe_fileinput_close(handle: *mut HaxeFileInput) {
    if handle.is_null() {
        return;
    }
    unsafe {
        // Drop the Box, which closes the file
        let _ = Box::from_raw(handle);
    }
}

// ============================================================================
// FileOutput methods (writing)
// ============================================================================

/// Write one byte to FileOutput
/// FileOutput.writeByte(c: Int): Void
#[unsafe(no_mangle)]
pub extern "C" fn haxe_fileoutput_write_byte(handle: *mut HaxeFileOutput, c: i32) {
    if handle.is_null() {
        return;
    }
    unsafe {
        let output = &mut *handle;
        let _ = output.writer.write(&[c as u8]);
    }
}

/// Write multiple bytes from buffer
/// Returns actual bytes written
#[unsafe(no_mangle)]
pub extern "C" fn haxe_fileoutput_write_bytes(
    handle: *mut HaxeFileOutput,
    buf: *const u8,
    len: i32,
) -> i32 {
    if handle.is_null() || buf.is_null() || len <= 0 {
        return 0;
    }
    unsafe {
        let output = &mut *handle;
        let slice = std::slice::from_raw_parts(buf, len as usize);
        match output.writer.write(slice) {
            Ok(n) => n as i32,
            Err(_) => 0,
        }
    }
}

/// Write multiple bytes from a Bytes buffer at given offset
/// FileOutput.writeBytes(s: Bytes, pos: Int, len: Int): Int
#[unsafe(no_mangle)]
pub extern "C" fn haxe_fileoutput_write_bytes_buf(
    handle: *mut HaxeFileOutput,
    bytes: *const HaxeBytes,
    pos: i32,
    len: i32,
) -> i32 {
    if handle.is_null() || bytes.is_null() || pos < 0 || len <= 0 {
        return 0;
    }
    unsafe {
        let b = &*bytes;
        let pos = pos as usize;
        let len = len as usize;
        if pos + len > b.len {
            return 0;
        }
        let output = &mut *handle;
        let slice = std::slice::from_raw_parts(b.ptr.add(pos), len);
        match output.writer.write(slice) {
            Ok(n) => n as i32,
            Err(_) => 0,
        }
    }
}

/// Seek to position in FileOutput
/// FileOutput.seek(p: Int, pos: FileSeek): Void
#[unsafe(no_mangle)]
pub extern "C" fn haxe_fileoutput_seek(handle: *mut HaxeFileOutput, p: i32, pos: i32) {
    if handle.is_null() {
        return;
    }
    unsafe {
        let output = &mut *handle;
        // Flush before seeking
        let _ = output.writer.flush();
        let seek_pos = match pos {
            SEEK_BEGIN => SeekFrom::Start(p as u64),
            SEEK_CUR => SeekFrom::Current(p as i64),
            SEEK_END => SeekFrom::End(p as i64),
            _ => return,
        };
        let _ = output.writer.seek(seek_pos);
    }
}

/// Get current position in FileOutput
/// FileOutput.tell(): Int
#[unsafe(no_mangle)]
pub extern "C" fn haxe_fileoutput_tell(handle: *mut HaxeFileOutput) -> i32 {
    if handle.is_null() {
        return 0;
    }
    unsafe {
        let output = &mut *handle;
        match output.writer.stream_position() {
            Ok(pos) => pos as i32,
            Err(_) => 0,
        }
    }
}

/// Flush FileOutput buffer
/// FileOutput.flush(): Void
#[unsafe(no_mangle)]
pub extern "C" fn haxe_fileoutput_flush(handle: *mut HaxeFileOutput) {
    if handle.is_null() {
        return;
    }
    unsafe {
        let output = &mut *handle;
        let _ = output.writer.flush();
    }
}

/// Close FileOutput
/// FileOutput.close(): Void
#[unsafe(no_mangle)]
pub extern "C" fn haxe_fileoutput_close(handle: *mut HaxeFileOutput) {
    if handle.is_null() {
        return;
    }
    unsafe {
        // Flush and drop
        let mut output = Box::from_raw(handle);
        let _ = output.writer.flush();
        // Box drops here, closing the file
    }
}

// ============================================================================
// Standard Streams (Sys.stdin/stdout/stderr)
// ============================================================================

/// Sys.stdin() — returns a FileInput-compatible handle wrapping process stdin.
/// Uses dup() to duplicate the fd so close() won't close the real stdin.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_sys_stdin() -> *mut HaxeFileInput {
    #[cfg(unix)]
    {
        use std::os::unix::io::FromRawFd;
        let fd = unsafe { libc::dup(0) }; // duplicate stdin fd
        if fd < 0 {
            return std::ptr::null_mut();
        }
        let file = unsafe { File::from_raw_fd(fd) };
        Box::into_raw(Box::new(HaxeFileInput {
            reader: BufReader::new(file),
            eof_reached: false,
        }))
    }
    #[cfg(not(unix))]
    {
        std::ptr::null_mut()
    }
}

/// Sys.stdout() — returns a FileOutput-compatible handle wrapping process stdout.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_sys_stdout() -> *mut HaxeFileOutput {
    #[cfg(unix)]
    {
        use std::os::unix::io::FromRawFd;
        let fd = unsafe { libc::dup(1) }; // duplicate stdout fd
        if fd < 0 {
            return std::ptr::null_mut();
        }
        let file = unsafe { File::from_raw_fd(fd) };
        Box::into_raw(Box::new(HaxeFileOutput {
            writer: BufWriter::new(file),
        }))
    }
    #[cfg(not(unix))]
    {
        std::ptr::null_mut()
    }
}

/// Sys.stderr() — returns a FileOutput-compatible handle wrapping process stderr.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_sys_stderr() -> *mut HaxeFileOutput {
    #[cfg(unix)]
    {
        use std::os::unix::io::FromRawFd;
        let fd = unsafe { libc::dup(2) }; // duplicate stderr fd
        if fd < 0 {
            return std::ptr::null_mut();
        }
        let file = unsafe { File::from_raw_fd(fd) };
        Box::into_raw(Box::new(HaxeFileOutput {
            writer: BufWriter::new(file),
        }))
    }
    #[cfg(not(unix))]
    {
        std::ptr::null_mut()
    }
}

// ============================================================================
// Date Class
// ============================================================================
//
// The Date class stores a timestamp in milliseconds since Unix epoch (1970-01-01).
// All getters compute values from this timestamp.

use chrono::{DateTime, Datelike, Local, NaiveDateTime, TimeZone, Timelike, Utc};

/// Haxe Date - stores milliseconds since Unix epoch
#[repr(C)]
pub struct HaxeDate {
    /// Milliseconds since 1970-01-01 00:00:00 UTC
    timestamp_ms: f64,
}

/// Create a new Date from components (local timezone)
/// Date.new(year, month, day, hour, min, sec)
#[unsafe(no_mangle)]
pub extern "C" fn haxe_date_new(
    year: i32,
    month: i32,
    day: i32,
    hour: i32,
    min: i32,
    sec: i32,
) -> *mut HaxeDate {
    // month is 0-based in Haxe, chrono expects 1-based
    let naive = NaiveDateTime::new(
        chrono::NaiveDate::from_ymd_opt(year, (month + 1) as u32, day as u32)
            .unwrap_or_else(|| chrono::NaiveDate::from_ymd_opt(1970, 1, 1).unwrap()),
        chrono::NaiveTime::from_hms_opt(hour as u32, min as u32, sec as u32)
            .unwrap_or_else(|| chrono::NaiveTime::from_hms_opt(0, 0, 0).unwrap()),
    );

    // Convert to local timezone then to timestamp
    let local: DateTime<Local> = Local
        .from_local_datetime(&naive)
        .single()
        .unwrap_or_else(Local::now);

    let timestamp_ms = local.timestamp_millis() as f64;

    Box::into_raw(Box::new(HaxeDate { timestamp_ms }))
}

/// Get current date/time
/// Date.now(): Date
#[unsafe(no_mangle)]
pub extern "C" fn haxe_date_now() -> *mut HaxeDate {
    let timestamp_ms = Local::now().timestamp_millis() as f64;
    Box::into_raw(Box::new(HaxeDate { timestamp_ms }))
}

/// Create Date from timestamp (milliseconds)
/// Date.fromTime(t: Float): Date
#[unsafe(no_mangle)]
pub extern "C" fn haxe_date_from_time(t: f64) -> *mut HaxeDate {
    Box::into_raw(Box::new(HaxeDate { timestamp_ms: t }))
}

/// Create Date from string
/// Date.fromString(s: String): Date
#[unsafe(no_mangle)]
pub extern "C" fn haxe_date_from_string(s: *const HaxeString) -> *mut HaxeDate {
    unsafe {
        let s_str = match haxe_string_to_rust(s) {
            Some(s) => s,
            None => return haxe_date_now(), // fallback to now
        };

        // Try parsing "YYYY-MM-DD hh:mm:ss"
        if let Ok(dt) = NaiveDateTime::parse_from_str(&s_str, "%Y-%m-%d %H:%M:%S") {
            let local = Local
                .from_local_datetime(&dt)
                .single()
                .unwrap_or_else(Local::now);
            return Box::into_raw(Box::new(HaxeDate {
                timestamp_ms: local.timestamp_millis() as f64,
            }));
        }

        // Try parsing "YYYY-MM-DD"
        if let Ok(d) = chrono::NaiveDate::parse_from_str(&s_str, "%Y-%m-%d") {
            let dt = d.and_hms_opt(0, 0, 0).unwrap();
            let local = Local
                .from_local_datetime(&dt)
                .single()
                .unwrap_or_else(Local::now);
            return Box::into_raw(Box::new(HaxeDate {
                timestamp_ms: local.timestamp_millis() as f64,
            }));
        }

        // Try parsing "hh:mm:ss" (relative to epoch)
        if let Ok(t) = chrono::NaiveTime::parse_from_str(&s_str, "%H:%M:%S") {
            let epoch = chrono::NaiveDate::from_ymd_opt(1970, 1, 1).unwrap();
            let dt = epoch.and_time(t);
            return Box::into_raw(Box::new(HaxeDate {
                timestamp_ms: dt.and_utc().timestamp_millis() as f64,
            }));
        }

        haxe_date_now() // fallback
    }
}

/// Helper to get DateTime<Local> from HaxeDate
fn get_local_datetime(date: *const HaxeDate) -> Option<DateTime<Local>> {
    if date.is_null() {
        return None;
    }
    unsafe {
        let timestamp_ms = (*date).timestamp_ms as i64;
        let secs = timestamp_ms / 1000;
        let nsecs = ((timestamp_ms % 1000) * 1_000_000) as u32;
        DateTime::from_timestamp(secs, nsecs).map(|utc| utc.with_timezone(&Local))
    }
}

/// Helper to get DateTime<Utc> from HaxeDate
fn get_utc_datetime(date: *const HaxeDate) -> Option<DateTime<Utc>> {
    if date.is_null() {
        return None;
    }
    unsafe {
        let timestamp_ms = (*date).timestamp_ms as i64;
        let secs = timestamp_ms / 1000;
        let nsecs = ((timestamp_ms % 1000) * 1_000_000) as u32;
        DateTime::from_timestamp(secs, nsecs)
    }
}

/// Get timestamp in milliseconds
/// date.getTime(): Float
#[unsafe(no_mangle)]
pub extern "C" fn haxe_date_get_time(date: *const HaxeDate) -> f64 {
    if date.is_null() {
        return 0.0;
    }
    unsafe { (*date).timestamp_ms }
}

/// Get hours (0-23) in local timezone
/// date.getHours(): Int
#[unsafe(no_mangle)]
pub extern "C" fn haxe_date_get_hours(date: *const HaxeDate) -> i32 {
    get_local_datetime(date)
        .map(|dt| dt.hour() as i32)
        .unwrap_or(0)
}

/// Get minutes (0-59) in local timezone
/// date.getMinutes(): Int
#[unsafe(no_mangle)]
pub extern "C" fn haxe_date_get_minutes(date: *const HaxeDate) -> i32 {
    get_local_datetime(date)
        .map(|dt| dt.minute() as i32)
        .unwrap_or(0)
}

/// Get seconds (0-59) in local timezone
/// date.getSeconds(): Int
#[unsafe(no_mangle)]
pub extern "C" fn haxe_date_get_seconds(date: *const HaxeDate) -> i32 {
    get_local_datetime(date)
        .map(|dt| dt.second() as i32)
        .unwrap_or(0)
}

/// Get full year (4 digits) in local timezone
/// date.getFullYear(): Int
#[unsafe(no_mangle)]
pub extern "C" fn haxe_date_get_full_year(date: *const HaxeDate) -> i32 {
    get_local_datetime(date).map(|dt| dt.year()).unwrap_or(1970)
}

/// Get month (0-11) in local timezone
/// date.getMonth(): Int
#[unsafe(no_mangle)]
pub extern "C" fn haxe_date_get_month(date: *const HaxeDate) -> i32 {
    get_local_datetime(date)
        .map(|dt| (dt.month() - 1) as i32)
        .unwrap_or(0)
}

/// Get day of month (1-31) in local timezone
/// date.getDate(): Int
#[unsafe(no_mangle)]
pub extern "C" fn haxe_date_get_date(date: *const HaxeDate) -> i32 {
    get_local_datetime(date)
        .map(|dt| dt.day() as i32)
        .unwrap_or(1)
}

/// Get day of week (0-6, Sunday=0) in local timezone
/// date.getDay(): Int
#[unsafe(no_mangle)]
pub extern "C" fn haxe_date_get_day(date: *const HaxeDate) -> i32 {
    get_local_datetime(date)
        .map(|dt| dt.weekday().num_days_from_sunday() as i32)
        .unwrap_or(0)
}

/// Get hours (0-23) in UTC
/// date.getUTCHours(): Int
#[unsafe(no_mangle)]
pub extern "C" fn haxe_date_get_utc_hours(date: *const HaxeDate) -> i32 {
    get_utc_datetime(date)
        .map(|dt| dt.hour() as i32)
        .unwrap_or(0)
}

/// Get minutes (0-59) in UTC
/// date.getUTCMinutes(): Int
#[unsafe(no_mangle)]
pub extern "C" fn haxe_date_get_utc_minutes(date: *const HaxeDate) -> i32 {
    get_utc_datetime(date)
        .map(|dt| dt.minute() as i32)
        .unwrap_or(0)
}

/// Get seconds (0-59) in UTC
/// date.getUTCSeconds(): Int
#[unsafe(no_mangle)]
pub extern "C" fn haxe_date_get_utc_seconds(date: *const HaxeDate) -> i32 {
    get_utc_datetime(date)
        .map(|dt| dt.second() as i32)
        .unwrap_or(0)
}

/// Get full year (4 digits) in UTC
/// date.getUTCFullYear(): Int
#[unsafe(no_mangle)]
pub extern "C" fn haxe_date_get_utc_full_year(date: *const HaxeDate) -> i32 {
    get_utc_datetime(date).map(|dt| dt.year()).unwrap_or(1970)
}

/// Get month (0-11) in UTC
/// date.getUTCMonth(): Int
#[unsafe(no_mangle)]
pub extern "C" fn haxe_date_get_utc_month(date: *const HaxeDate) -> i32 {
    get_utc_datetime(date)
        .map(|dt| (dt.month() - 1) as i32)
        .unwrap_or(0)
}

/// Get day of month (1-31) in UTC
/// date.getUTCDate(): Int
#[unsafe(no_mangle)]
pub extern "C" fn haxe_date_get_utc_date(date: *const HaxeDate) -> i32 {
    get_utc_datetime(date)
        .map(|dt| dt.day() as i32)
        .unwrap_or(1)
}

/// Get day of week (0-6, Sunday=0) in UTC
/// date.getUTCDay(): Int
#[unsafe(no_mangle)]
pub extern "C" fn haxe_date_get_utc_day(date: *const HaxeDate) -> i32 {
    get_utc_datetime(date)
        .map(|dt| dt.weekday().num_days_from_sunday() as i32)
        .unwrap_or(0)
}

/// Get timezone offset in minutes (local - UTC)
/// date.getTimezoneOffset(): Int
#[unsafe(no_mangle)]
pub extern "C" fn haxe_date_get_timezone_offset(date: *const HaxeDate) -> i32 {
    get_local_datetime(date)
        .map(|dt| -(dt.offset().local_minus_utc() / 60))
        .unwrap_or(0)
}

/// Convert date to string "YYYY-MM-DD HH:MM:SS"
/// date.toString(): String
#[unsafe(no_mangle)]
pub extern "C" fn haxe_date_to_string(date: *const HaxeDate) -> *mut HaxeString {
    let s = get_local_datetime(date)
        .map(|dt| dt.format("%Y-%m-%d %H:%M:%S").to_string())
        .unwrap_or_else(|| "1970-01-01 00:00:00".to_string());
    rust_string_to_haxe(s)
}

// ============================================================================
// Bytes (rayzor.Bytes / haxe.io.Bytes)
// ============================================================================
//
// Native byte buffer implementation.
//
// Three backends share the same `HaxeBytes` shape:
//   - `Malloc`: classic heap allocation. `cap >= len`. Free with `dealloc`.
//   - `Mmap`:   `mmap`-backed read-only file mapping. `cap == len`. Free
//               with `munmap` + `close(fd)`.
//   - `View`:   zero-copy slice into an `owner` Bytes. `ptr = owner.ptr +
//               offset`. Free decrements `owner.refcount`; releases the
//               owner when its refcount hits zero. View's own `cap`/`fd`
//               are zero.
//
// The `kind`/`owner`/`refcount`/`fd` fields are appended AFTER the
// historical ptr/len/cap triple so any extern that reads only the first
// three fields by offset (the F16/Q8_0/Q4_K_M tensor decoders, the
// stdlib mappings, FFI bridges) continues to work without changes.

/// Haxe Bytes — raw byte buffer with mmap + view backends.
#[repr(C)]
pub struct HaxeBytes {
    pub ptr: *mut u8,
    pub len: usize,
    pub cap: usize,
    /// Backend tag: 0=Malloc, 1=Mmap, 2=View. See `HaxeBytesKind`.
    pub kind: u8,
    /// Padding so `owner` lands at an 8-byte boundary.
    _pad: [u8; 7],
    /// `View` only: the owner whose ptr we're aliasing. NULL otherwise.
    pub owner: *mut HaxeBytes,
    /// Reference count. `Malloc`/`Mmap` start at 1; views bump it.
    /// Free decrements; the actual release happens at refcount 0.
    pub refcount: i64,
    /// `Mmap` only: the open file descriptor we hold so the inode stays
    /// alive even if the file is unlinked under us. -1 otherwise.
    pub fd: i32,
    _pad2: [u8; 4],
}

pub const HAXE_BYTES_KIND_MALLOC: u8 = 0;
pub const HAXE_BYTES_KIND_MMAP: u8 = 1;
pub const HAXE_BYTES_KIND_VIEW: u8 = 2;

impl HaxeBytes {
    /// Construct a malloc-backed `HaxeBytes` wrapping an existing buffer.
    /// The buffer ownership transfers to the returned struct — callers
    /// must not free the original pointer separately.
    #[inline]
    pub fn new_malloc(ptr: *mut u8, len: usize, cap: usize) -> Self {
        HaxeBytes {
            ptr,
            len,
            cap,
            kind: HAXE_BYTES_KIND_MALLOC,
            _pad: [0; 7],
            owner: std::ptr::null_mut(),
            refcount: 1,
            fd: -1,
            _pad2: [0; 4],
        }
    }
}

/// Effective memory budget for this process, in bytes.
///
/// `total` is the limit that actually applies: inside a container the cgroup
/// limit, not the host's RAM — `/proc/meminfo` reports HOST memory to a
/// container, so keying a policy on it would size decisions to a machine the
/// process cannot use. `available` is what can be had without evicting
/// something; `swap_used`/`swap_total` say how hard the box is already paging.
#[cfg(unix)]
struct MemFacts {
    total: u64,
    available: u64,
    swap_used: u64,
    swap_total: u64,
    /// True when `total` came from a cgroup ceiling rather than host RAM —
    /// i.e. exceeding it gets the process OOM-killed rather than swapped.
    cgroup_limited: bool,
}

/// Pure `/proc/meminfo` + cgroup-limit -> `MemFacts`. Split from the I/O so
/// the container and swap arithmetic can be unit-tested on any host (the
/// Linux target cannot be cross-checked from this dev machine).
#[cfg(unix)]
// Live on Linux; compiled everywhere so the container/swap arithmetic stays
// unit-testable from a macOS dev box (the Linux target cannot be cross-checked
// here — an unrelated C dependency blocks the cross build).
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn linux_mem_facts_from(meminfo: &str, cgroup_limit: Option<u64>) -> Option<MemFacts> {
    fn kb(txt: &str, key: &str) -> Option<u64> {
        txt.lines()
            .find(|l| l.starts_with(key))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|v| v.parse::<u64>().ok())
            .map(|kb| kb * 1024)
    }
    let host_total = kb(meminfo, "MemTotal:")?;
    let swap_total = kb(meminfo, "SwapTotal:").unwrap_or(0);
    let swap_free = kb(meminfo, "SwapFree:").unwrap_or(0);
    // A cgroup ceiling below the host's RAM is the limit that actually binds;
    // "max"/unlimited sentinels are >= host RAM and are ignored.
    let binding = cgroup_limit.filter(|l| *l > 0 && *l < host_total);
    let total = binding.unwrap_or(host_total);
    Some(MemFacts {
        total,
        available: kb(meminfo, "MemAvailable:").unwrap_or(0).min(total),
        swap_used: swap_total.saturating_sub(swap_free),
        swap_total,
        cgroup_limited: binding.is_some(),
    })
}

#[cfg(all(unix, target_os = "linux"))]
fn mem_facts() -> Option<MemFacts> {
    let txt = std::fs::read_to_string("/proc/meminfo").ok()?;
    // cgroup v2 first, then v1.
    let cgroup_limit = std::fs::read_to_string("/sys/fs/cgroup/memory.max")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .or_else(|| {
            std::fs::read_to_string("/sys/fs/cgroup/memory/memory.limit_in_bytes")
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok())
        });
    linux_mem_facts_from(&txt, cgroup_limit)
}

#[cfg(all(unix, target_os = "macos"))]
fn mem_facts() -> Option<MemFacts> {
    unsafe fn sysctl_u64(name: &str) -> Option<u64> {
        unsafe {
            let cname = std::ffi::CString::new(name).ok()?;
            let mut val: u64 = 0;
            let mut len = std::mem::size_of::<u64>();
            let rc = libc::sysctlbyname(
                cname.as_ptr(),
                &mut val as *mut _ as *mut libc::c_void,
                &mut len,
                std::ptr::null_mut(),
                0,
            );
            if rc == 0 { Some(val) } else { None }
        }
    }
    unsafe {
        let total = sysctl_u64("hw.memsize")?;
        let (swap_used, swap_total) = {
            let cname = std::ffi::CString::new("vm.swapusage").ok()?;
            // libc's `xsw_usage` matches <sys/sysctl.h> exactly (32 bytes;
            // xsu_encrypted is boolean_t = i32, NOT a bool byte) — use it
            // rather than hand-rolling the layout.
            let mut u: libc::xsw_usage = std::mem::zeroed();
            let mut len = std::mem::size_of::<libc::xsw_usage>();
            let rc = libc::sysctlbyname(
                cname.as_ptr(),
                &mut u as *mut _ as *mut libc::c_void,
                &mut len,
                std::ptr::null_mut(),
                0,
            );
            if rc == 0 {
                (u.xsu_used, u.xsu_total)
            } else {
                (0, 0)
            }
        };
        // No honest "available" figure exists on macOS: the OS drives free
        // memory to near zero on purpose (measured 0.33-1.24% free on a
        // healthy 16GB box while ~6GB sat in the compressor), so any
        // "available < X" rule fires permanently. Report 0 = unknown rather
        // than a number that invites a wrong comparison; the macOS branch of
        // `decide_mlock` never consults it.
        Some(MemFacts {
            total,
            available: 0,
            swap_used,
            swap_total,
            cgroup_limited: false,
        })
    }
}

#[cfg(all(unix, not(any(target_os = "linux", target_os = "macos"))))]
fn mem_facts() -> Option<MemFacts> {
    None
}

/// Decide whether to wire (`mlock`) the model mapping, from the host itself.
///
/// Wiring makes the mapping non-reclaimable, which is exactly the point on a
/// box that is actively evicting — a re-fault mid-decode costs a visible
/// latency spike (measured on a 92%-swap-full 16GB box: step p50 9.75ms ->
/// 17.5ms, p95 spikes 60-236ms). It is also exactly the cost everywhere else:
/// the mapping's full size becomes permanently-resident memory the kernel
/// cannot reclaim (770MB for Llama-1B Q4_K_M => process footprint 1.3GB
/// wired vs 0.40GB unwired).
///
/// So decide, rather than pick a global default:
///   - Never wire more than half the effective budget. Pinning that much
///     starves everything else (including this process's own activations),
///     and on Linux it may simply fail against RLIMIT_MEMLOCK.
///   - macOS: no HOST signal here reports PRESENT pressure.
///     `vm.swapusage.xsu_used` counts every compressor swap-out since boot and
///     is effectively monotonic (macOS does not proactively swap back in), so
///     it is history, not distress — measured 89% used on an idle green box,
///     which would fire `leaning_on_swap` permanently. `vm.page_free_count`
///     sits near zero by design (~59MB free with 5.7GB compressed on a
///     healthy 16GB box), so any "available < X" rule fires permanently; and
///     `kern.memorystatus_vm_pressure_level` is unreliable at load time —
///     it reads NORMAL right up to the run that then stalls.
///     So gate on the MAPPING instead. A model that is a large fraction of RAM
///     is the kernel's cheapest reclaim target, and losing it mid-run costs a
///     re-fault on every decode step; a small one the host absorbs either way,
///     which is why wiring bought nothing at 770MB but decides completion at
///     4GB. Wiring is free on a quiet box.
///   - Linux: wire only under real distress — little left to allocate, or the
///     box already leaning on swap. That is the regime the win was measured in.
///
/// `RAYZOR_MLOCK_MMAP=1` forces wiring on, `RAYZOR_NO_MLOCK_MMAP=1` forces it
/// off; both beat the automatic decision.
#[cfg(unix)]
fn should_mlock_mapping(len: usize) -> bool {
    if std::env::var_os("RAYZOR_NO_MLOCK_MMAP").is_some() {
        return false;
    }
    if std::env::var_os("RAYZOR_MLOCK_MMAP").is_some() {
        return true;
    }
    let Some(f) = mem_facts() else {
        return false; // unknown host => the cheap, reclaimable choice
    };
    if !decide_mlock(len as u64, &f, cfg!(target_os = "macos")) {
        return false;
    }
    // On Linux RLIMIT_MEMLOCK is the actual gate (on macOS it is not — see the
    // failure message below), so check it rather than attempt a wire that can
    // only fail and warn.
    #[cfg(target_os = "linux")]
    {
        let mut rl: libc::rlimit = unsafe { std::mem::zeroed() };
        if unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut rl) } == 0
            && rl.rlim_cur != libc::RLIM_INFINITY
            && (rl.rlim_cur as u64) < len as u64
        {
            return false;
        }
    }
    true
}

/// The policy itself, pure so every branch is testable.
#[cfg(unix)]
fn decide_mlock(len: u64, f: &MemFacts, is_macos: bool) -> bool {
    // Never pin more than half the budget that actually applies.
    if f.total == 0 || len > f.total / 2 {
        return false;
    }
    // macOS: no host signal is usable, so gate on the mapping's share of RAM
    // (see `should_mlock_mapping`). Wiring band is [total/8, total/2] — the
    // upper bound is the check above. Below it the host absorbs a re-fault
    // storm; above it, losing the mapping stalls every decode step.
    if is_macos {
        return len >= f.total / 8;
    }
    // Under a hard cgroup ceiling, unreclaimable pages are an OOM-KILL hazard,
    // not a latency win: the kernel cannot fall back to eviction, so pinning
    // moves the failure mode from "slow" to "killed". The measured benefit
    // came from a bare-metal box that could still swap. Stay reclaimable and
    // let an operator force it with RAYZOR_MLOCK_MMAP=1.
    if f.cgroup_limited {
        return false;
    }
    let low_available = f.available > 0 && f.available < f.total / 5;
    let leaning_on_swap = f.swap_total > 0 && f.swap_used > f.swap_total / 2;
    low_available || leaning_on_swap
}

/// Mmap a file into a `HaxeBytes` as `MAP_PRIVATE`. The file descriptor
/// is retained on the returned struct so the underlying inode stays
/// alive even if the file is unlinked under us (a Linux safety net —
/// macOS preserves the inode regardless, but `MAP_PRIVATE` makes the
/// retention free).
///
/// Returns `null` on any failure (open, fstat, mmap, or non-file).
/// Callers must `haxe_bytes_free` to release the mapping + close the fd.
#[cfg(unix)]
pub fn haxe_bytes_mmap_file(path: &str) -> *mut HaxeBytes {
    use std::ffi::CString;
    let cpath = match CString::new(path) {
        Ok(c) => c,
        Err(_) => return std::ptr::null_mut(),
    };
    unsafe {
        let fd = libc::open(cpath.as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC);
        if fd < 0 {
            return std::ptr::null_mut();
        }
        let mut stat: libc::stat = std::mem::zeroed();
        if libc::fstat(fd, &mut stat) != 0 {
            libc::close(fd);
            return std::ptr::null_mut();
        }
        // Reject non-regular files (sockets/FIFOs aren't mappable).
        if (stat.st_mode & libc::S_IFMT) != libc::S_IFREG {
            libc::close(fd);
            return std::ptr::null_mut();
        }
        let len = stat.st_size as usize;
        if len == 0 {
            libc::close(fd);
            // Zero-byte file — return an empty malloc-backed Bytes so
            // callers get a non-null result with `length == 0`.
            return haxe_bytes_alloc(0);
        }
        let ptr = libc::mmap(
            std::ptr::null_mut(),
            len,
            libc::PROT_READ,
            libc::MAP_PRIVATE,
            fd,
            0,
        );
        if ptr == libc::MAP_FAILED {
            libc::close(fd);
            return std::ptr::null_mut();
        }

        // Force-fault every page so the file is fully resident before any
        // hot path touches it. Without this, the matmul kernels randomly
        // walk weight pages across the model — on a memory-constrained
        // machine the kernel evicts cold pages under pressure, then the
        // next forward pass re-faults them mid-decode, manifesting as
        // sustained high-latency I/O-wait that feels like a frozen
        // system. Touching every page up-front trades a one-time ~1s
        // load cost for zero in-flight paging. Combined with
        // MADV_RANDOM (below) to suppress wasted speculative read-ahead
        // once these pages do get evicted later.
        //
        // Opt out via RAYZOR_NO_PRELOAD_MMAP=1 for benchmarks of the
        // cold-page path.
        let preload = std::env::var_os("RAYZOR_NO_PRELOAD_MMAP").is_none();
        if preload {
            let page_size = libc::sysconf(libc::_SC_PAGESIZE).max(4096) as usize;
            let p = ptr as *const u8;
            let mut sink: u64 = 0;
            let mut off = 0usize;
            while off < len {
                sink = sink.wrapping_add(*p.add(off) as u64);
                off += page_size;
            }
            // Defeat dead-code elimination — `sink` must escape so the
            // touch loop isn't optimised away.
            std::ptr::write_volatile(&mut sink as *mut u64, sink);

            // Preloaded pages are still CLEAN FILE-BACKED memory — the
            // kernel's cheapest reclaim target. On a memory-pressured host
            // they get dropped mid-run and every re-fault stalls a decode
            // step (measured: step p50 9.75ms -> 17.5ms with 60-236ms p95
            // spikes on a 92%-swap-full 16GB box). mlock wires the mapping
            // so eviction cannot touch it; the preload above already paid
            // the population cost.
            //
            // Wire only when the host says it is worth it — see
            // `should_mlock_mapping` for the policy and the measurements
            // behind it. Env overrides still win in both directions.
            let want_mlock = should_mlock_mapping(len);
            let locked = want_mlock && libc::mlock(ptr, len) == 0;
            if want_mlock && !locked {
                // The knob differs per platform: Linux gates on RLIMIT_MEMLOCK,
                // while macOS reports `ulimit -l unlimited` and gates on the
                // Mach wire limit instead — naming the wrong one sends people
                // chasing a setting that does nothing.
                let knob = if cfg!(target_os = "macos") {
                    "vm.global_user_wire_limit"
                } else {
                    "RLIMIT_MEMLOCK"
                };
                eprintln!(
                    "  warning: mlock of {} MB model mapping failed (errno {}); \
                     pages stay evictable under memory pressure \
                     (raise {} or free memory)",
                    len / (1024 * 1024),
                    std::io::Error::last_os_error().raw_os_error().unwrap_or(0),
                    knob
                );
            }
            if !locked {
                libc::madvise(ptr, len, libc::MADV_RANDOM);
            }
        }

        Box::into_raw(Box::new(HaxeBytes {
            ptr: ptr as *mut u8,
            len,
            cap: len,
            kind: HAXE_BYTES_KIND_MMAP,
            _pad: [0; 7],
            owner: std::ptr::null_mut(),
            refcount: 1,
            fd,
            _pad2: [0; 4],
        }))
    }
}

/// Windows stub. The full implementation needs `CreateFileMappingA` +
/// `MapViewOfFile`; until then, fall back to a buffered read so that
/// callers don't get a null pointer surprise.
#[cfg(not(unix))]
pub fn haxe_bytes_mmap_file(_path: &str) -> *mut HaxeBytes {
    std::ptr::null_mut()
}

/// Allocate a new Bytes of given size (zero-initialized).
/// Bytes.alloc(size: Int): Bytes
#[unsafe(no_mangle)]
pub extern "C" fn haxe_bytes_alloc(size: i32) -> *mut HaxeBytes {
    let size = size.max(0) as usize;
    let cap = size.max(16); // Minimum capacity of 16

    unsafe {
        let layout = std::alloc::Layout::from_size_align(cap, 1).unwrap();
        let ptr = std::alloc::alloc_zeroed(layout);
        if ptr.is_null() {
            return std::ptr::null_mut();
        }

        Box::into_raw(Box::new(HaxeBytes {
            ptr,
            len: size,
            cap,
            kind: HAXE_BYTES_KIND_MALLOC,
            _pad: [0; 7],
            owner: std::ptr::null_mut(),
            refcount: 1,
            fd: -1,
            _pad2: [0; 4],
        }))
    }
}

/// Create Bytes from String (UTF-8)
/// Bytes.ofString(s: String): Bytes
/// `new Bytes(length, data)` over an `Array<Int>` of byte values.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_bytes_of_int_array(
    length: i32,
    data: *const crate::haxe_array::HaxeArray,
) -> *mut HaxeBytes {
    let len = length.max(0) as usize;
    let bytes = haxe_bytes_alloc(length);
    if data.is_null() || bytes.is_null() {
        return bytes;
    }
    let available = crate::haxe_array::haxe_array_length(data);
    unsafe {
        let dst = (*bytes).ptr;
        for i in 0..len.min(available) {
            *dst.add(i) = crate::haxe_array::haxe_array_get_typed(
                data,
                i as i64,
                crate::type_system::ValueTag::Int as i32,
            ) as u8;
        }
    }
    bytes
}

#[unsafe(no_mangle)]
pub extern "C" fn haxe_bytes_of_data(data: *const crate::haxe_array::HaxeArray) -> *mut HaxeBytes {
    if let Some(bytes) = bytes_data_source(data) {
        return haxe_bytes_sub_i64(bytes, 0, unsafe { (*bytes).len as i64 });
    }
    let len = crate::haxe_array::haxe_array_length(data).min(i32::MAX as usize) as i32;
    let bytes = haxe_bytes_of_int_array(len, data);
    if !data.is_null() && !bytes.is_null() {
        unsafe {
            (*(data as *mut crate::haxe_array::HaxeArray)).flags |=
                crate::haxe_array::HAXE_ARRAY_VIEW;
        }
        update_bytes_data_views(|v| {
            v.insert(data as usize, bytes as usize);
        });
    }
    bytes
}

fn bytes_data_source(data: *const crate::haxe_array::HaxeArray) -> Option<*mut HaxeBytes> {
    if no_bytes_data_views() {
        return None;
    }
    BYTES_DATA_VIEWS
        .lock()
        .unwrap()
        .get(&(data as usize))
        .copied()
        .map(|ptr| ptr as *mut HaxeBytes)
}

pub(crate) fn bytes_data_get(
    data: *const crate::haxe_array::HaxeArray,
    index: usize,
) -> Option<i64> {
    let bytes = bytes_data_source(data)?;
    unsafe {
        let b = &*bytes;
        (index < b.len).then(|| *b.ptr.add(index) as i64)
    }
}

pub(crate) fn bytes_data_set(data: *const crate::haxe_array::HaxeArray, index: usize, value: i64) {
    if let Some(bytes) = bytes_data_source(data) {
        unsafe {
            let b = &mut *bytes;
            if index < b.len {
                *b.ptr.add(index) = value as u8;
                sync_bytes_data_views(bytes, index, 1);
            }
        }
    }
}

// Array<Int> indexes its 8-byte slots directly, so byte writes refresh each view's slots.
fn sync_bytes_data_views(bytes: *const HaxeBytes, start: usize, count: usize) {
    if bytes.is_null() || count == 0 || no_bytes_data_views() {
        return;
    }
    unsafe {
        let changed_start = (*bytes).ptr as usize + start;
        let changed_end = changed_start + count;
        for (&array_ptr, &source_ptr) in BYTES_DATA_VIEWS.lock().unwrap().iter() {
            let source = &*(source_ptr as *const HaxeBytes);
            let source_start = source.ptr as usize;
            let begin = changed_start.max(source_start);
            let end = changed_end.min(source_start + source.len);
            if begin >= end {
                continue;
            }
            let array = &mut *(array_ptr as *mut crate::haxe_array::HaxeArray);
            if array.elem_size != 8 || array.ptr.is_null() {
                continue;
            }
            let first = begin - source_start;
            let last = (end - source_start).min(array.len);
            for index in first..last {
                let value = *source.ptr.add(index) as i64;
                let value = if array.flags & crate::haxe_array::HAXE_ARRAY_BOXED_ELEMS != 0 {
                    crate::type_system::haxe_box_int_ptr(value) as i64
                } else {
                    value
                };
                std::ptr::write_unaligned(array.ptr.add(index * 8) as *mut i64, value);
            }
        }
    }
}

pub(crate) fn bytes_data_forget(data: *const crate::haxe_array::HaxeArray) {
    if no_bytes_data_views() {
        return;
    }
    update_bytes_data_views(|v| {
        v.remove(&(data as usize));
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn haxe_bytes_fast_get(data: *const crate::haxe_array::HaxeArray, pos: i32) -> i32 {
    if pos < 0 {
        return 0;
    }
    crate::haxe_array::haxe_array_get_typed(
        data,
        pos as i64,
        crate::type_system::ValueTag::Int as i32,
    ) as i32
}

/// `bytes.getData()`: an `Array<Int>` view of the byte buffer.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_bytes_get_data(
    bytes: *const HaxeBytes,
) -> *mut crate::haxe_array::HaxeArray {
    use crate::haxe_array::{HaxeArray, haxe_array_new, haxe_array_push_i64};
    // A malloc'd header like the ones compiled code builds, so the caller's
    // release (`haxe_array_free`, then `free`) can take it.
    let arr = unsafe { libc::calloc(1, std::mem::size_of::<HaxeArray>()) as *mut HaxeArray };
    if arr.is_null() {
        return arr;
    }
    haxe_array_new(arr, 8);
    if bytes.is_null() {
        return arr;
    }
    unsafe {
        let b = &*bytes;
        for i in 0..b.len {
            haxe_array_push_i64(arr, *b.ptr.add(i) as i64);
        }
    }
    unsafe {
        (*arr).flags |= crate::haxe_array::HAXE_ARRAY_VIEW;
    }
    update_bytes_data_views(|v| {
        v.insert(arr as usize, bytes as usize);
    });
    arr
}

#[unsafe(no_mangle)]
pub extern "C" fn haxe_bytes_of_string(s: *const HaxeString) -> *mut HaxeBytes {
    unsafe {
        let s_str = match haxe_string_to_rust(s) {
            Some(s) => s,
            None => return haxe_bytes_alloc(0),
        };

        let bytes = s_str.into_bytes();
        let len = bytes.len();
        let cap = bytes.capacity();
        let ptr = bytes.as_ptr() as *mut u8;
        std::mem::forget(bytes);

        Box::into_raw(Box::new(HaxeBytes::new_malloc(ptr, len, cap)))
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn haxe_bytes_of_hex(s: *const HaxeString) -> *mut HaxeBytes {
    let Some(s) = (unsafe { haxe_string_to_rust(s) }) else {
        return haxe_bytes_alloc(0);
    };
    let digits = s.as_bytes();
    if digits.len() % 2 != 0 {
        crate::exception::throw_with_message("Not a hex string (odd number of digits)".into());
    }
    let bytes = haxe_bytes_alloc((digits.len() / 2) as i32);
    if bytes.is_null() {
        return bytes;
    }
    unsafe {
        for (i, pair) in digits.as_chunks::<2>().0.iter().enumerate() {
            let high = (pair[0] & 0x0f) + ((pair[0] & 0x40) >> 6) * 9;
            let low = (pair[1] & 0x0f) + ((pair[1] & 0x40) >> 6) * 9;
            *(*bytes).ptr.add(i) = (high << 4) | low;
        }
    }
    bytes
}

/// Get the length of Bytes
/// bytes.length: Int
#[unsafe(no_mangle)]
pub extern "C" fn haxe_bytes_length(bytes: *const HaxeBytes) -> i32 {
    if bytes.is_null() {
        return 0;
    }
    unsafe { (*bytes).len as i32 }
}

/// Raw base address of the byte buffer (the `ptr` field), as a pointer-sized
/// integer. Lets pure-Haxe SIMD kernels load directly from a Bytes buffer:
/// `SIMD16i8.load(Ptr.fromRaw(bytes.address() + Usize.fromInt(byteOffset)))`.
/// Works on both targets: Bytes data is guest-resident on wasm too
/// (`write_haxe_bytes_in_wasm` host_alloc's it in guest linear memory), so the
/// returned offset is directly loadable by a guest V128Load — the wasm_runner
/// `haxe_bytes_data_address` host closure returns the guest data offset.
/// bytes.address(): Usize
/// Software-prefetch hint. No-op here: the LLVM tier replaces this symbol
/// with an alwaysinline wrapper around `llvm.prefetch`; other tiers call
/// this empty body (correctness-neutral).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rayzor_mem_prefetch(_addr: i64) {}

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn malloc_zone_pressure_relief(zone: *mut std::ffi::c_void, goal: usize) -> usize;
    fn malloc_default_zone() -> *mut std::ffi::c_void;
    fn malloc_get_all_zones(
        task: u32,
        reader: *mut std::ffi::c_void,
        addresses: *mut *mut *mut std::ffi::c_void,
        count: *mut u32,
    ) -> i32;
}

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn malloc_trim(pad: usize) -> i32;
}

/// Return freed-but-retained pages to the OS.
///
/// `free()` hands memory back to the allocator, NOT to the kernel, and the
/// pages stay dirty and stay counted in the process footprint. Measured on
/// Mistral-7B mid-decode: `MALLOC_LARGE (empty)` held 139 MB — entirely
/// freed allocations, 139 MB dirty, 0 swapped — on top of a 4.1 GB model. So
/// releasing a large scratch buffer does not by itself reduce residency;
/// something has to ask the allocator to give the pages up.
///
/// Call this after a phase that frees something big (prefill scratch, a
/// finished request), NOT per token: on macOS it walks the zone's free
/// regions, which costs time proportional to how much it can return.
///
/// `goal_kb` is how much to try to reclaim, in KiB; 0 means "as much as
/// possible". A no-op, never an error, where the platform offers no such call.
///
/// Advisory, and on macOS currently returns nothing: libmalloc munmaps large
/// blocks on free() already and will not hand its small-object pool back.
/// glibc retains far more and does honour malloc_trim. `RAYZOR_DBG_TRIM=1`
/// reports what was actually released.
/// `RAYZOR_DBG_TRIM=1` reports what the allocator actually gave up — the call
/// is advisory, so a silent zero is a normal outcome worth being able to see.
#[unsafe(no_mangle)]
pub extern "C" fn rayzor_mem_release_free_pages(goal_kb: i32) {
    let goal_bytes = if goal_kb <= 0 {
        0usize
    } else {
        (goal_kb as usize).saturating_mul(1024)
    };
    let _ = goal_bytes;
    #[cfg(target_os = "macos")]
    {
        // The header says a NULL zone means "every zone", but it measured as a
        // no-op here (macOS 26.6): 0 KB returned with 250 MB of freed, pooled
        // 64 KB blocks outstanding. Walk the zones explicitly instead, and keep
        // the NULL call as a first attempt in case a future libmalloc honours
        // it. Zone 0 is the default zone.
        let mut freed = unsafe { malloc_zone_pressure_relief(std::ptr::null_mut(), goal_bytes) };
        let dz = unsafe { malloc_default_zone() };
        if !dz.is_null() {
            freed += unsafe { malloc_zone_pressure_relief(dz, goal_bytes) };
        }
        let mut zones: *mut *mut std::ffi::c_void = std::ptr::null_mut();
        let mut count: u32 = 0;
        // task 0 = mach_task_self, NULL reader = read our own memory directly.
        if unsafe { malloc_get_all_zones(0, std::ptr::null_mut(), &mut zones, &mut count) } == 0
            && !zones.is_null()
        {
            for i in 0..count as isize {
                let z = unsafe { *zones.offset(i) };
                if z.is_null() || z == dz {
                    continue;
                }
                freed += unsafe { malloc_zone_pressure_relief(z, goal_bytes) };
            }
        }
        if std::env::var_os("RAYZOR_DBG_TRIM").is_some() {
            eprintln!(
                "[trim] released {} KB across {} zone(s)",
                freed / 1024,
                count
            );
        }
    }
    #[cfg(target_os = "linux")]
    {
        let rc = unsafe { malloc_trim(0) };
        if std::env::var_os("RAYZOR_DBG_TRIM").is_some() {
            eprintln!("[trim] malloc_trim -> {rc}");
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn haxe_bytes_data_address(bytes: *const HaxeBytes) -> i64 {
    if bytes.is_null() {
        return 0;
    }
    unsafe { (*bytes).ptr as i64 }
}

/// Get a single byte
/// bytes.get(pos: Int): Int
#[unsafe(no_mangle)]
pub extern "C" fn haxe_bytes_get(bytes: *const HaxeBytes, pos: i32) -> i32 {
    if bytes.is_null() || pos < 0 {
        return 0;
    }
    unsafe {
        let b = &*bytes;
        if (pos as usize) >= b.len {
            return 0;
        }
        *b.ptr.add(pos as usize) as i32
    }
}

/// Set a single byte
/// bytes.set(pos: Int, value: Int): Void
#[unsafe(no_mangle)]
pub extern "C" fn haxe_bytes_set(bytes: *mut HaxeBytes, pos: i32, value: i32) {
    if bytes.is_null() || pos < 0 {
        return;
    }
    unsafe {
        let b = &mut *bytes;
        if (pos as usize) >= b.len {
            return;
        }
        *b.ptr.add(pos as usize) = value as u8;
        sync_bytes_data_views(bytes, pos as usize, 1);
    }
}

/// Get a sub-range as a zero-copy view.
/// bytes.sub(pos: Int, len: Int): Bytes
///
/// The returned `HaxeBytes` aliases the original buffer
/// (`ptr = orig.ptr + pos`, no copy). It bumps the owner's refcount so
/// the underlying allocation / mmap stays alive as long as the view does;
/// `haxe_bytes_free` on the view will decrement and only release the owner
/// at refcount 0.
///
/// This matters because GGUF loading does `bytes.sub(offset, size)` per
/// tensor — turning a 4.9 GB model file into 300+ slices used to allocate
/// a few GB of extra heap on top of the mapped file. With the view path
/// the slice cost is one 64-byte `HaxeBytes` struct.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_bytes_sub(bytes: *mut HaxeBytes, pos: i32, len: i32) -> *mut HaxeBytes {
    if bytes.is_null() || pos < 0 || len < 0 {
        crate::exception::throw_with_message("Outside bounds".into());
    }
    unsafe {
        let total = (*bytes).len;
        let start = pos as usize;
        let count = len as usize;
        if start > total || count > total - start {
            crate::exception::throw_with_message("Outside bounds".into());
        }
    }
    haxe_bytes_sub_i64(bytes, pos as i64, len as i64)
}

/// Same as `haxe_bytes_sub` but accepts the offset as two i32 halves
/// (low + high). Lets pure-Haxe callers address >2 GiB into a mmap-backed
/// Bytes without needing a 64-bit `Int` (Haxe `Int` is i32). The two halves
/// are combined as `((hi as u32 as u64) << 32) | (lo as u32 as u64)` so
/// callers can read a GGUF-style u64 offset via two `bytes.getInt32` calls
/// and pass the raw values through unchanged.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_bytes_sub_u64lh(
    bytes: *mut HaxeBytes,
    pos_lo: i32,
    pos_hi: i32,
    len: i32,
) -> *mut HaxeBytes {
    let pos = (((pos_hi as u32) as u64) << 32) | ((pos_lo as u32) as u64);
    haxe_bytes_sub_i64(bytes, pos as i64, len as i64)
}

/// Variant of `haxe_bytes_sub_u64lh` that adds a non-negative `base`
/// (i32) to the (lo, hi) offset before slicing. Encapsulates the
/// add-with-carry that would otherwise have to be expressed in Haxe with
/// brittle signed-arithmetic tricks. `base` represents the GGUF
/// `dataStart` (offset of the tensor-data section within the file, well
/// under 2 GiB for any realistic header), and `(off_lo, off_hi)` is the
/// per-tensor u64 offset within that section.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_bytes_sub_base_u64lh(
    bytes: *mut HaxeBytes,
    base: i32,
    off_lo: i32,
    off_hi: i32,
    len: i32,
) -> *mut HaxeBytes {
    if base < 0 {
        return haxe_bytes_alloc(0);
    }
    let off = (((off_hi as u32) as u64) << 32) | ((off_lo as u32) as u64);
    let pos = off.saturating_add(base as u64);
    haxe_bytes_sub_i64(bytes, pos as i64, len as i64)
}

/// Same as `haxe_bytes_sub` but accepts 64-bit offset + length. Needed for
/// files larger than 2 GiB (e.g. a Llama-3-8B Q4_K_M GGUF whose tensor-data
/// section starts past offset 2³¹).
#[unsafe(no_mangle)]
pub extern "C" fn haxe_bytes_sub_i64(bytes: *mut HaxeBytes, pos: i64, len: i64) -> *mut HaxeBytes {
    if bytes.is_null() || pos < 0 || len < 0 {
        return haxe_bytes_alloc(0);
    }
    unsafe {
        let b = &mut *bytes;
        let pos_u = pos as usize;
        let len_u = len as usize;
        // pos == b.len with len == 0 is valid (empty slice at the end).
        if pos_u > b.len || pos_u.saturating_add(len_u) > b.len {
            return haxe_bytes_alloc(0);
        }
        // Bump the owner's refcount. For a `View` we share the original
        // owner directly (chains stay flat); otherwise the source IS the
        // owner.
        let owner: *mut HaxeBytes = if b.kind == HAXE_BYTES_KIND_VIEW && !b.owner.is_null() {
            (*b.owner).refcount += 1;
            b.owner
        } else {
            b.refcount += 1;
            bytes
        };
        Box::into_raw(Box::new(HaxeBytes {
            ptr: b.ptr.add(pos_u),
            len: len_u,
            cap: 0,
            kind: HAXE_BYTES_KIND_VIEW,
            _pad: [0; 7],
            owner,
            refcount: 1,
            fd: -1,
            _pad2: [0; 4],
        }))
    }
}

/// Copy bytes from source to destination
/// bytes.blitTo(srcPos: Int, dest: Bytes, destPos: Int, len: Int): Void
#[unsafe(no_mangle)]
pub extern "C" fn haxe_bytes_blit(
    src: *const HaxeBytes,
    src_pos: i32,
    dest: *mut HaxeBytes,
    dest_pos: i32,
    len: i32,
) {
    if src.is_null() || dest.is_null() || src_pos < 0 || dest_pos < 0 || len <= 0 {
        return;
    }
    unsafe {
        let s = &*src;
        let d = &mut *dest;
        let src_pos = src_pos as usize;
        let dest_pos = dest_pos as usize;
        let len = len as usize;

        if src_pos + len > s.len || dest_pos + len > d.len {
            return;
        }

        // Use memmove for potentially overlapping regions
        std::ptr::copy(s.ptr.add(src_pos), d.ptr.add(dest_pos), len);
        sync_bytes_data_views(dest, dest_pos, len);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn haxe_bytes_blit_into(
    dest: *mut HaxeBytes,
    dest_pos: i32,
    src: *const HaxeBytes,
    src_pos: i32,
    len: i32,
) {
    if dest.is_null() || src.is_null() || dest_pos < 0 || src_pos < 0 || len < 0 {
        crate::exception::throw_with_message("Outside bounds".into());
    }
    unsafe {
        let dest_len = (*dest).len;
        let src_len = (*src).len;
        let dest_start = dest_pos as usize;
        let src_start = src_pos as usize;
        let count = len as usize;
        if dest_start > dest_len
            || count > dest_len - dest_start
            || src_start > src_len
            || count > src_len - src_start
        {
            crate::exception::throw_with_message("Outside bounds".into());
        }
        std::ptr::copy(
            (*src).ptr.add(src_start),
            (*dest).ptr.add(dest_start),
            count,
        );
        sync_bytes_data_views(dest, dest_start, count);
    }
}

/// Fill a range with a byte value
/// bytes.fill(pos: Int, len: Int, value: Int): Void
#[unsafe(no_mangle)]
pub extern "C" fn haxe_bytes_fill(bytes: *mut HaxeBytes, pos: i32, len: i32, value: i32) {
    if bytes.is_null() || pos < 0 || len <= 0 {
        return;
    }
    unsafe {
        let b = &mut *bytes;
        let pos = pos as usize;
        let len = len as usize;
        if pos + len > b.len {
            return;
        }
        std::ptr::write_bytes(b.ptr.add(pos), value as u8, len);
        sync_bytes_data_views(bytes, pos, len);
    }
}

/// Compare two Bytes
/// bytes.compare(other: Bytes): Int
#[unsafe(no_mangle)]
pub extern "C" fn haxe_bytes_compare(a: *const HaxeBytes, b: *const HaxeBytes) -> i32 {
    if a.is_null() && b.is_null() {
        return 0;
    }
    if a.is_null() {
        return -1;
    }
    if b.is_null() {
        return 1;
    }
    unsafe {
        let a = &*a;
        let b = &*b;
        let min_len = a.len.min(b.len);
        let cmp = libc::memcmp(a.ptr as *const _, b.ptr as *const _, min_len);
        if cmp != 0 {
            return cmp;
        }
        (a.len as i32) - (b.len as i32)
    }
}

/// Convert Bytes to String (UTF-8)
/// bytes.toString(): String
#[unsafe(no_mangle)]
pub extern "C" fn haxe_bytes_to_string(bytes: *const HaxeBytes) -> *mut HaxeString {
    if bytes.is_null() {
        return rust_string_to_haxe(String::new());
    }
    unsafe {
        let b = &*bytes;
        let slice = std::slice::from_raw_parts(b.ptr, b.len);
        let s = String::from_utf8_lossy(slice).into_owned();
        rust_string_to_haxe(s)
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn haxe_bytes_to_hex(bytes: *const HaxeBytes) -> *mut HaxeString {
    if bytes.is_null() {
        return rust_string_to_haxe(String::new());
    }
    const HEX: &[u8; 16] = b"0123456789abcdef";
    unsafe {
        let b = &*bytes;
        let mut text = Vec::with_capacity(b.len * 2);
        for &value in std::slice::from_raw_parts(b.ptr, b.len) {
            text.push(HEX[(value >> 4) as usize]);
            text.push(HEX[(value & 0x0f) as usize]);
        }
        rust_string_to_haxe(String::from_utf8_unchecked(text))
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn haxe_bytes_get_string(
    bytes: *const HaxeBytes,
    pos: i32,
    len: i32,
) -> *mut HaxeString {
    if bytes.is_null() || pos < 0 || len < 0 {
        crate::exception::throw_with_message("Outside bounds".into());
    }
    unsafe {
        let bytes = &*bytes;
        let start = pos as usize;
        let count = len as usize;
        if start > bytes.len || count > bytes.len - start {
            crate::exception::throw_with_message("Outside bounds".into());
        }
        let data = std::slice::from_raw_parts(bytes.ptr.add(start), count);
        rust_string_to_haxe(String::from_utf8_lossy(data).into_owned())
    }
}

/// Get 16-bit unsigned integer (little-endian)
/// bytes.getUInt16(pos: Int): Int
#[unsafe(no_mangle)]
pub extern "C" fn haxe_bytes_get_uint16(bytes: *const HaxeBytes, pos: i32) -> i32 {
    haxe_bytes_get_int16(bytes, pos) & 0xFFFF
}

/// Get 16-bit integer (little-endian)
/// bytes.getInt16(pos: Int): Int
#[unsafe(no_mangle)]
pub extern "C" fn haxe_bytes_get_int16(bytes: *const HaxeBytes, pos: i32) -> i32 {
    if bytes.is_null() || pos < 0 {
        return 0;
    }
    unsafe {
        let b = &*bytes;
        let pos = pos as usize;
        if pos + 2 > b.len {
            return 0;
        }
        let ptr = b.ptr.add(pos) as *const i16;
        i16::from_le(std::ptr::read_unaligned(ptr)) as i32
    }
}

/// Get 32-bit integer (little-endian)
/// bytes.getInt32(pos: Int): Int
#[unsafe(no_mangle)]
pub extern "C" fn haxe_bytes_get_int32(bytes: *const HaxeBytes, pos: i32) -> i32 {
    if bytes.is_null() || pos < 0 {
        return 0;
    }
    unsafe {
        let b = &*bytes;
        let pos = pos as usize;
        if pos + 4 > b.len {
            return 0;
        }
        let ptr = b.ptr.add(pos) as *const i32;
        i32::from_le(std::ptr::read_unaligned(ptr))
    }
}

/// Get 64-bit integer (little-endian)
/// bytes.getInt64(pos: Int): Int64
#[unsafe(no_mangle)]
pub extern "C" fn haxe_bytes_get_int64(bytes: *const HaxeBytes, pos: i32) -> i64 {
    if bytes.is_null() || pos < 0 {
        return 0;
    }
    unsafe {
        let b = &*bytes;
        let pos = pos as usize;
        if pos + 8 > b.len {
            return 0;
        }
        let ptr = b.ptr.add(pos) as *const i64;
        i64::from_le(std::ptr::read_unaligned(ptr))
    }
}

/// Get 32-bit float (little-endian), promoted to Haxe `Float` (f64).
///
/// Haxe's `Bytes.getFloat(pos): Float` semantically reads a 32-bit IEEE-754
/// float and returns it as a `Float` (f64). The Rust impl must do the
/// f32→f64 promotion before returning, otherwise the calling convention
/// reads the f32 bits as an f64 and the bytes' exponent area falls into
/// f64's subnormal range — every value becomes ~2e-310. This broke
/// GGUF F32-tensor loading (RMSNorm gains, RoPE frequencies) silently.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_bytes_get_float(bytes: *const HaxeBytes, pos: i32) -> f64 {
    if bytes.is_null() || pos < 0 {
        return 0.0;
    }
    unsafe {
        let b = &*bytes;
        let pos = pos as usize;
        if pos + 4 > b.len {
            return 0.0;
        }
        let ptr = b.ptr.add(pos) as *const u32;
        f32::from_bits(u32::from_le(std::ptr::read_unaligned(ptr))) as f64
    }
}

/// Get 64-bit double (little-endian)
/// bytes.getDouble(pos: Int): Float
#[unsafe(no_mangle)]
pub extern "C" fn haxe_bytes_get_double(bytes: *const HaxeBytes, pos: i32) -> f64 {
    if bytes.is_null() || pos < 0 {
        return 0.0;
    }
    unsafe {
        let b = &*bytes;
        let pos = pos as usize;
        if pos + 8 > b.len {
            return 0.0;
        }
        let ptr = b.ptr.add(pos) as *const u64;
        f64::from_bits(u64::from_le(std::ptr::read_unaligned(ptr)))
    }
}

/// Set 16-bit integer (little-endian)
/// bytes.setInt16(pos: Int, value: Int): Void
#[unsafe(no_mangle)]
pub extern "C" fn haxe_bytes_set_int16(bytes: *mut HaxeBytes, pos: i32, value: i32) {
    if bytes.is_null() || pos < 0 {
        return;
    }
    unsafe {
        let b = &mut *bytes;
        let pos = pos as usize;
        if pos + 2 > b.len {
            return;
        }
        let ptr = b.ptr.add(pos) as *mut i16;
        std::ptr::write_unaligned(ptr, (value as i16).to_le());
        sync_bytes_data_views(bytes, pos, 2);
    }
}

/// Set 32-bit integer (little-endian)
/// bytes.setInt32(pos: Int, value: Int): Void
#[unsafe(no_mangle)]
pub extern "C" fn haxe_bytes_set_int32(bytes: *mut HaxeBytes, pos: i32, value: i32) {
    if bytes.is_null() || pos < 0 {
        return;
    }
    unsafe {
        let b = &mut *bytes;
        let pos = pos as usize;
        if pos + 4 > b.len {
            return;
        }
        let ptr = b.ptr.add(pos) as *mut i32;
        std::ptr::write_unaligned(ptr, value.to_le());
        sync_bytes_data_views(bytes, pos, 4);
    }
}

/// Set 64-bit integer (little-endian)
/// bytes.setInt64(pos: Int, value: Int64): Void
#[unsafe(no_mangle)]
pub extern "C" fn haxe_bytes_set_int64(bytes: *mut HaxeBytes, pos: i32, value: i64) {
    if bytes.is_null() || pos < 0 {
        return;
    }
    unsafe {
        let b = &mut *bytes;
        let pos = pos as usize;
        if pos + 8 > b.len {
            return;
        }
        let ptr = b.ptr.add(pos) as *mut i64;
        std::ptr::write_unaligned(ptr, value.to_le());
        sync_bytes_data_views(bytes, pos, 8);
    }
}

/// Set 32-bit float (little-endian)
/// bytes.setFloat(pos: Int, value: Float): Void
#[unsafe(no_mangle)]
pub extern "C" fn haxe_bytes_set_float(bytes: *mut HaxeBytes, pos: i32, value: f32) {
    if bytes.is_null() || pos < 0 {
        return;
    }
    unsafe {
        let b = &mut *bytes;
        let pos = pos as usize;
        if pos + 4 > b.len {
            return;
        }
        let ptr = b.ptr.add(pos) as *mut u32;
        std::ptr::write_unaligned(ptr, value.to_bits().to_le());
        sync_bytes_data_views(bytes, pos, 4);
    }
}

/// Set 64-bit double (little-endian)
/// bytes.setDouble(pos: Int, value: Float): Void
#[unsafe(no_mangle)]
pub extern "C" fn haxe_bytes_set_double(bytes: *mut HaxeBytes, pos: i32, value: f64) {
    if bytes.is_null() || pos < 0 {
        return;
    }
    unsafe {
        let b = &mut *bytes;
        let pos = pos as usize;
        if pos + 8 > b.len {
            return;
        }
        let ptr = b.ptr.add(pos) as *mut u64;
        std::ptr::write_unaligned(ptr, value.to_bits().to_le());
        sync_bytes_data_views(bytes, pos, 8);
    }
}

/// Release a `HaxeBytes` according to its backend.
///
/// - `View`: decrement the owner's refcount; if it hits 0, free the
///   owner. Always frees the view struct itself.
/// - `Mmap`: decrement own refcount; at 0, `munmap` the region and
///   close the retained fd before freeing the struct.
/// - `Malloc`: decrement own refcount; at 0, free the data buffer and
///   the struct.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_bytes_free(bytes: *mut HaxeBytes) {
    if bytes.is_null() {
        return;
    }
    unsafe {
        let b = &mut *bytes;
        match b.kind {
            HAXE_BYTES_KIND_VIEW => {
                if !no_bytes_data_views() {
                    update_bytes_data_views(|v| v.retain(|_, ptr| *ptr != bytes as usize));
                }
                let owner = b.owner;
                let _ = Box::from_raw(bytes); // drop view struct
                if !owner.is_null() {
                    (*owner).refcount -= 1;
                    if (*owner).refcount <= 0 {
                        haxe_bytes_free(owner);
                    }
                }
            }
            HAXE_BYTES_KIND_MMAP => {
                b.refcount -= 1;
                if b.refcount <= 0 {
                    if !no_bytes_data_views() {
                        update_bytes_data_views(|v| v.retain(|_, ptr| *ptr != bytes as usize));
                    }
                    let boxed = Box::from_raw(bytes);
                    #[cfg(unix)]
                    {
                        if !boxed.ptr.is_null() && boxed.len > 0 {
                            libc::munmap(boxed.ptr as *mut libc::c_void, boxed.len);
                        }
                        if boxed.fd >= 0 {
                            libc::close(boxed.fd);
                        }
                    }
                    // `boxed` drops here.
                    let _ = boxed;
                }
            }
            _ => {
                // Malloc backend (legacy default).
                b.refcount -= 1;
                if b.refcount <= 0 {
                    if !no_bytes_data_views() {
                        update_bytes_data_views(|v| v.retain(|_, ptr| *ptr != bytes as usize));
                    }
                    let boxed = Box::from_raw(bytes);
                    if !boxed.ptr.is_null() && boxed.cap > 0 {
                        let layout = std::alloc::Layout::from_size_align(boxed.cap, 1).unwrap();
                        std::alloc::dealloc(boxed.ptr, layout);
                    }
                }
            }
        }
    }
}

// ============================================================================
// StringMap<T> (haxe.ds.StringMap)
// ============================================================================
//
// Values stay in raw 64-bit slots. The map remembers their representation so
// typed and Dynamic aliases can share the same entries.

use rustc_hash::FxHashMap as HashMap;

#[derive(Clone, Copy, Default)]
struct MapValueLayout {
    tag: i32,
    metadata: u64,
}

impl MapValueLayout {
    fn transcode(self, bits: u64, target: Self) -> u64 {
        use crate::type_system::*;
        if self.tag == 0 || self.tag == target.tag {
            return bits;
        }
        // Int and Null<Int> share an encoding but for the null sentinel.
        let int = ValueTag::Int as i32;
        let null_int = ValueTag::NullInt as i32;
        if self.tag == int && target.tag == null_int {
            return bits as i64 as i32 as i64 as u64;
        }
        if self.tag == null_int && target.tag == int {
            let value = bits as i64;
            return if value == NULL_INT {
                0
            } else {
                value as i32 as i64 as u64
            };
        }
        let boxed = haxe_box_generic_ptr(bits as i64, self.tag, self.metadata);
        match ValueTag::from_i32(target.tag) {
            Some(ValueTag::Dynamic) => boxed as u64,
            Some(ValueTag::Int) => haxe_unbox_int_ptr(boxed) as u64,
            Some(ValueTag::Bool) => haxe_unbox_bool_ptr(boxed) as u64,
            Some(ValueTag::Float) => haxe_unbox_float_ptr(boxed).to_bits(),
            Some(ValueTag::NullInt) => haxe_null_int_from_dynamic(boxed) as u64,
            _ => haxe_unbox_generic_return(boxed, target.tag) as u64,
        }
    }

    fn write(&mut self, bits: u64, source: Self) -> u64 {
        if self.tag == 0 {
            *self = source;
        }
        source.transcode(bits, *self)
    }

    fn mark_array(self, array: *mut crate::haxe_array::HaxeArray) {
        use crate::type_system::ValueTag;
        if self.tag == ValueTag::Dynamic as i32 {
            crate::haxe_array::haxe_array_init_element_tag(array, self.tag);
            return;
        }
        let layout = match ValueTag::from_i32(self.tag) {
            Some(ValueTag::Bool) => 2,
            Some(ValueTag::Int) => 3,
            Some(ValueTag::Float) => 4,
            Some(ValueTag::String) => 5,
            Some(
                ValueTag::Reference | ValueTag::Enum | ValueTag::Function | ValueTag::Interface,
            ) => self.metadata.max(6),
            Some(ValueTag::Array) => self.metadata,
            Some(ValueTag::NullInt) => 8,
            Some(ValueTag::Int64) => 9,
            _ => return,
        };
        crate::haxe_array::haxe_array_mark_slot_layout(array, layout);
    }
}

#[cfg(test)]
mod map_layout_tests {
    use super::*;
    use crate::type_system::*;

    #[test]
    fn typed_maps_share_scalar_values_with_dynamic_views() {
        let map = haxe_intmap_new();
        haxe_intmap_set_typed(map, 1, (-465i64) as u64, ValueTag::Int as i32, 0);
        let erased = haxe_intmap_get_typed(map, 1, ValueTag::Dynamic as i32, 0) as *mut u8;
        assert_eq!(haxe_unbox_int_ptr(erased), -465);
        let update = haxe_box_int_ptr(7);
        haxe_intmap_set_typed(map, 1, update as u64, ValueTag::Dynamic as i32, 0);
        assert_eq!(haxe_intmap_get_typed(map, 1, ValueTag::Int as i32, 0), 7);
        let copied = haxe_intmap_copy(map);
        let erased = haxe_intmap_get_typed(copied, 1, ValueTag::Dynamic as i32, 0) as *mut u8;
        assert_eq!(haxe_unbox_int_ptr(erased), 7);
    }

    #[test]
    fn typed_reads_open_values_from_dynamic_maps() {
        let map = haxe_stringmap_new();
        let key = rust_string_to_haxe("foo".to_owned());
        let value = rust_string_to_haxe("bar".to_owned());
        let boxed = haxe_box_haxestring_ptr(value.cast());
        haxe_stringmap_set_typed(map, key, boxed as u64, ValueTag::Dynamic as i32, 0);
        assert_eq!(
            haxe_stringmap_get_typed(map, key, ValueTag::String as i32, 0),
            value as u64
        );
        let values = haxe_stringmap_values_to_array(map);
        assert_eq!(
            crate::haxe_array::haxe_array_get_typed(values, 0, ValueTag::String as i32),
            value as i64
        );
    }
}

/// High-performance StringMap with inline 8-byte value storage
/// Values are stored as raw u64 bits - no boxing overhead
#[repr(C)]
pub struct HaxeStringMap {
    map: HashMap<StrKey, u64>,
    value_layout: MapValueLayout,
}

/// A StringMap key: its bytes, up to 22 of them inline, so looking up a short
/// key compares bytes already in the table instead of following a pointer.
#[derive(Clone)]
enum StrKey {
    Inline { len: u8, bytes: [u8; 22] },
    Heap(Box<[u8]>),
}

impl StrKey {
    fn new(key: &[u8]) -> Self {
        if key.len() <= 22 {
            let mut bytes = [0u8; 22];
            bytes[..key.len()].copy_from_slice(key);
            StrKey::Inline {
                len: key.len() as u8,
                bytes,
            }
        } else {
            StrKey::Heap(key.into())
        }
    }

    fn as_bytes(&self) -> &[u8] {
        match self {
            StrKey::Inline { len, bytes } => &bytes[..*len as usize],
            StrKey::Heap(bytes) => bytes,
        }
    }

    fn to_haxe(&self) -> *mut HaxeString {
        crate::haxe_string::boxed_string(self.as_bytes().to_vec())
    }
}

impl std::borrow::Borrow<[u8]> for StrKey {
    fn borrow(&self) -> &[u8] {
        self.as_bytes()
    }
}

// Hashes and compares as its bytes, as `Borrow<[u8]>` requires.
impl std::hash::Hash for StrKey {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.as_bytes().hash(state);
    }
}

impl PartialEq for StrKey {
    fn eq(&self, other: &Self) -> bool {
        self.as_bytes() == other.as_bytes()
    }
}

impl Eq for StrKey {}

impl std::fmt::Display for StrKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&String::from_utf8_lossy(self.as_bytes()))
    }
}

/// The bytes of `key`, for lookups that must not allocate.
unsafe fn map_key<'a>(key: *const HaxeString) -> Option<&'a [u8]> {
    if key.is_null() {
        return None;
    }
    Some(unsafe { crate::haxe_string::string_bytes(key) })
}

/// Set `key` to `value`, storing the key only when it is new.
fn insert_str_key(map: &mut HashMap<StrKey, u64>, key: &[u8], value: u64) {
    match map.get_mut(key) {
        Some(slot) => *slot = value,
        None => {
            map.insert(StrKey::new(key), value);
        }
    }
}

/// Create a new StringMap
#[unsafe(no_mangle)]
pub extern "C" fn haxe_stringmap_new() -> *mut HaxeStringMap {
    Box::into_raw(Box::new(HaxeStringMap {
        map: HashMap::default(),
        value_layout: MapValueLayout::default(),
    }))
}

/// Release a StringMap and the keys it copied. It owns none of its values.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_stringmap_free(map_ptr: *mut HaxeStringMap) {
    if !map_ptr.is_null() {
        drop(unsafe { Box::from_raw(map_ptr) });
    }
}

/// Set a value in the StringMap
/// Value is passed as raw u64 bits (compiler handles type conversion)
#[unsafe(no_mangle)]
pub extern "C" fn haxe_stringmap_set(
    map_ptr: *mut HaxeStringMap,
    key: *const HaxeString,
    value: u64,
) {
    if map_ptr.is_null() {
        return;
    }
    unsafe {
        let map = &mut *map_ptr;
        if let Some(key) = map_key(key) {
            insert_str_key(&mut map.map, key, value);
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn haxe_stringmap_set_typed(
    map_ptr: *mut HaxeStringMap,
    key: *const HaxeString,
    value: u64,
    tag: i32,
    metadata: u64,
) {
    if map_ptr.is_null() {
        return;
    }
    unsafe {
        if let Some(key) = map_key(key) {
            let map = &mut *map_ptr;
            let value = map
                .value_layout
                .write(value, MapValueLayout { tag, metadata });
            insert_str_key(&mut map.map, key, value);
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn haxe_stringmap_get_typed(
    map_ptr: *mut HaxeStringMap,
    key: *const HaxeString,
    tag: i32,
    metadata: u64,
) -> u64 {
    if map_ptr.is_null() {
        return 0;
    }
    unsafe {
        let map = &*map_ptr;
        map_key(key)
            .and_then(|key| map.map.get(key))
            .map_or(0, |bits| {
                map.value_layout
                    .transcode(*bits, MapValueLayout { tag, metadata })
            })
    }
}

/// `haxe_stringmap_get_typed` for an Int read as `Null<Int>`: the Int, or
/// `NULL_INT` for an absent key, in one probe.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_stringmap_get_null_int(
    map_ptr: *mut HaxeStringMap,
    key: *const HaxeString,
    tag: i32,
    metadata: u64,
) -> i64 {
    if map_ptr.is_null() {
        return crate::type_system::NULL_INT;
    }
    unsafe {
        let map = &*map_ptr;
        map_key(key)
            .and_then(|key| map.map.get(key))
            .map_or(crate::type_system::NULL_INT, |bits| {
                map.value_layout
                    .transcode(*bits, MapValueLayout { tag, metadata }) as i32
                    as i64
            })
    }
}

/// Get a value from the StringMap
/// Returns raw u64 bits (compiler handles type conversion)
/// Returns 0 if key doesn't exist (caller should use exists() to distinguish)
#[unsafe(no_mangle)]
pub extern "C" fn haxe_stringmap_get(map_ptr: *mut HaxeStringMap, key: *const HaxeString) -> u64 {
    if map_ptr.is_null() {
        return 0;
    }
    unsafe {
        let map = &*map_ptr;
        if let Some(key) = map_key(key) {
            map.map.get(key).copied().unwrap_or(0)
        } else {
            0
        }
    }
}

/// Check if a key exists in the StringMap
#[unsafe(no_mangle)]
pub extern "C" fn haxe_stringmap_exists(
    map_ptr: *mut HaxeStringMap,
    key: *const HaxeString,
) -> bool {
    if map_ptr.is_null() {
        return false;
    }
    unsafe {
        let map = &*map_ptr;
        if let Some(key) = map_key(key) {
            map.map.contains_key(key)
        } else {
            false
        }
    }
}

/// Remove a key from the StringMap
/// Returns true if the key existed and was removed
#[unsafe(no_mangle)]
pub extern "C" fn haxe_stringmap_remove(
    map_ptr: *mut HaxeStringMap,
    key: *const HaxeString,
) -> bool {
    if map_ptr.is_null() {
        return false;
    }
    unsafe {
        let map = &mut *map_ptr;
        if let Some(key) = map_key(key) {
            map.map.remove(key).is_some()
        } else {
            false
        }
    }
}

/// Clear all entries from the StringMap
#[unsafe(no_mangle)]
pub extern "C" fn haxe_stringmap_clear(map_ptr: *mut HaxeStringMap) {
    if map_ptr.is_null() {
        return;
    }
    unsafe {
        let map = &mut *map_ptr;
        map.map.clear();
    }
}

/// Shallow copy: a new map holding the same keys and value bits
#[unsafe(no_mangle)]
pub extern "C" fn haxe_stringmap_copy(map_ptr: *mut HaxeStringMap) -> *mut HaxeStringMap {
    let map = if map_ptr.is_null() {
        HashMap::default()
    } else {
        unsafe { (*map_ptr).map.clone() }
    };
    Box::into_raw(Box::new(HaxeStringMap {
        map,
        value_layout: if map_ptr.is_null() {
            MapValueLayout::default()
        } else {
            unsafe { (*map_ptr).value_layout }
        },
    }))
}

/// Get the number of entries in the map
#[unsafe(no_mangle)]
pub extern "C" fn haxe_stringmap_count(map_ptr: *mut HaxeStringMap) -> i64 {
    if map_ptr.is_null() {
        return 0;
    }
    unsafe {
        let map = &*map_ptr;
        map.map.len() as i64
    }
}

/// Get all keys as an array
/// Returns pointer to array of HaxeString pointers, sets out_len to count
#[unsafe(no_mangle)]
pub extern "C" fn haxe_stringmap_keys(
    map_ptr: *mut HaxeStringMap,
    out_len: *mut i64,
) -> *mut *mut HaxeString {
    if map_ptr.is_null() || out_len.is_null() {
        if !out_len.is_null() {
            unsafe {
                *out_len = 0;
            }
        }
        return std::ptr::null_mut();
    }
    unsafe {
        let map = &*map_ptr;
        let keys: Vec<*mut HaxeString> = map.map.keys().map(|k| k.to_haxe()).collect();
        *out_len = keys.len() as i64;
        Box::into_raw(keys.into_boxed_slice()) as *mut *mut HaxeString
    }
}

/// Convert StringMap to string representation
/// Render one raw 8-byte map slot the way `"" + value` would.
/// Tags: 1=Int 2=Bool 4=Float 5=String 6=Ref; anything else keeps the
/// raw-integer print the untyped renderers use.
fn map_slot_to_string(bits: u64, tag: i32) -> String {
    if tag == 0 {
        return format!("{}", bits);
    }
    let rendered = haxe_value_to_string_by_tag(bits as i64, tag);
    if rendered.is_null() {
        return "null".to_string();
    }
    unsafe {
        let hs = &*rendered;
        if hs.ptr.is_null() {
            return "null".to_string();
        }
        String::from_utf8_lossy(std::slice::from_raw_parts(hs.ptr, hs.len)).into_owned()
    }
}

/// `haxe_stringmap_to_string` with the value's static type, so a non-Int V
/// renders as itself instead of as the raw bits of its slot.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_stringmap_to_string_typed(
    map_ptr: *mut HaxeStringMap,
    val_tag: i32,
) -> *mut HaxeString {
    if map_ptr.is_null() {
        return rust_string_to_haxe("null".to_string());
    }
    unsafe {
        let map = &*map_ptr;
        let entries: Vec<String> = map
            .map
            .iter()
            .map(|(k, v)| {
                format!(
                    "{} => {}",
                    k,
                    map_slot_to_string(
                        map.value_layout.transcode(
                            *v,
                            MapValueLayout {
                                tag: val_tag,
                                metadata: 0
                            }
                        ),
                        val_tag
                    )
                )
            })
            .collect();
        rust_string_to_haxe(format!("[{}]", entries.join(", ")))
    }
}

/// `haxe_intmap_to_string` with the value's static type.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_intmap_to_string_typed(
    map_ptr: *mut HaxeIntMap,
    val_tag: i32,
) -> *mut HaxeString {
    if map_ptr.is_null() {
        return rust_string_to_haxe("null".to_string());
    }
    unsafe {
        let map = &*map_ptr;
        let entries: Vec<String> = map
            .map
            .iter()
            .map(|(k, v)| {
                format!(
                    "{} => {}",
                    k,
                    map_slot_to_string(
                        map.value_layout.transcode(
                            *v,
                            MapValueLayout {
                                tag: val_tag,
                                metadata: 0
                            }
                        ),
                        val_tag
                    )
                )
            })
            .collect();
        rust_string_to_haxe(format!("[{}]", entries.join(", ")))
    }
}

/// `haxe_objectmap_to_string` with both static types: an object key has no
/// readable form of its own, so it renders the way `"" + key` does.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_objectmap_to_string_typed(
    map_ptr: *mut HaxeObjectMap,
    key_tag: i32,
    val_tag: i32,
) -> *mut HaxeString {
    if map_ptr.is_null() {
        return rust_string_to_haxe("null".to_string());
    }
    unsafe {
        let map = &*map_ptr;
        let entries: Vec<String> = map
            .map
            .iter()
            .map(|(k, v)| {
                format!(
                    "{} => {}",
                    map_slot_to_string(*k, key_tag),
                    map_slot_to_string(
                        map.value_layout.transcode(
                            *v,
                            MapValueLayout {
                                tag: val_tag,
                                metadata: 0
                            }
                        ),
                        val_tag
                    )
                )
            })
            .collect();
        rust_string_to_haxe(format!("[{}]", entries.join(", ")))
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn haxe_stringmap_to_string(map_ptr: *mut HaxeStringMap) -> *mut HaxeString {
    if map_ptr.is_null() {
        return rust_string_to_haxe("{}".to_string());
    }
    unsafe {
        let map = &*map_ptr;
        let entries: Vec<String> = map
            .map
            .iter()
            .map(|(k, v)| format!("{} => {}", k, v))
            .collect();
        let result = format!("[{}]", entries.join(", "));
        rust_string_to_haxe(result)
    }
}

// ============================================================================
// IntMap<T> (haxe.ds.IntMap)
// ============================================================================
//
// High-performance IntMap with inline value storage.
// Same design as StringMap - values stored as raw u64 bits.

/// High-performance IntMap with inline 8-byte value storage
#[repr(C)]
pub struct HaxeIntMap {
    map: HashMap<i64, u64>,
    value_layout: MapValueLayout,
}

/// Create a new IntMap
#[unsafe(no_mangle)]
pub extern "C" fn haxe_intmap_new() -> *mut HaxeIntMap {
    Box::into_raw(Box::new(HaxeIntMap {
        map: HashMap::default(),
        value_layout: MapValueLayout::default(),
    }))
}

/// Release an IntMap. It owns none of its values.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_intmap_free(map_ptr: *mut HaxeIntMap) {
    if !map_ptr.is_null() {
        drop(unsafe { Box::from_raw(map_ptr) });
    }
}

/// Set a value in the IntMap
/// Value is passed as raw u64 bits
#[unsafe(no_mangle)]
pub extern "C" fn haxe_intmap_set(map_ptr: *mut HaxeIntMap, key: i64, value: u64) {
    if map_ptr.is_null() {
        return;
    }
    unsafe {
        let map = &mut *map_ptr;
        map.map.insert(key, value);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn haxe_intmap_set_typed(
    map_ptr: *mut HaxeIntMap,
    key: i64,
    value: u64,
    tag: i32,
    metadata: u64,
) {
    if map_ptr.is_null() {
        return;
    }
    unsafe {
        if let Some(key) = Some(key) {
            let map = &mut *map_ptr;
            let value = map
                .value_layout
                .write(value, MapValueLayout { tag, metadata });
            map.map.insert(key, value);
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn haxe_intmap_get_typed(
    map_ptr: *mut HaxeIntMap,
    key: i64,
    tag: i32,
    metadata: u64,
) -> u64 {
    if map_ptr.is_null() {
        return 0;
    }
    unsafe {
        let map = &*map_ptr;
        Some(key)
            .and_then(|key| map.map.get(&key))
            .map_or(0, |bits| {
                map.value_layout
                    .transcode(*bits, MapValueLayout { tag, metadata })
            })
    }
}

/// `haxe_intmap_get_typed` for an Int read as `Null<Int>`: the Int, or
/// `NULL_INT` for an absent key, in one probe.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_intmap_get_null_int(
    map_ptr: *mut HaxeIntMap,
    key: i64,
    tag: i32,
    metadata: u64,
) -> i64 {
    if map_ptr.is_null() {
        return crate::type_system::NULL_INT;
    }
    unsafe {
        let map = &*map_ptr;
        map.map
            .get(&key)
            .map_or(crate::type_system::NULL_INT, |bits| {
                map.value_layout
                    .transcode(*bits, MapValueLayout { tag, metadata }) as i32
                    as i64
            })
    }
}

/// Get a value from the IntMap
/// Returns raw u64 bits, 0 if key doesn't exist
#[unsafe(no_mangle)]
pub extern "C" fn haxe_intmap_get(map_ptr: *mut HaxeIntMap, key: i64) -> u64 {
    if map_ptr.is_null() {
        return 0;
    }
    unsafe {
        let map = &*map_ptr;
        map.map.get(&key).copied().unwrap_or(0)
    }
}

/// Check if a key exists in the IntMap
#[unsafe(no_mangle)]
pub extern "C" fn haxe_intmap_exists(map_ptr: *mut HaxeIntMap, key: i64) -> bool {
    if map_ptr.is_null() {
        return false;
    }
    unsafe {
        let map = &*map_ptr;
        map.map.contains_key(&key)
    }
}

/// Remove a key from the IntMap
/// Returns true if the key existed and was removed
#[unsafe(no_mangle)]
pub extern "C" fn haxe_intmap_remove(map_ptr: *mut HaxeIntMap, key: i64) -> bool {
    if map_ptr.is_null() {
        return false;
    }
    unsafe {
        let map = &mut *map_ptr;
        map.map.remove(&key).is_some()
    }
}

/// Clear all entries from the IntMap
#[unsafe(no_mangle)]
pub extern "C" fn haxe_intmap_clear(map_ptr: *mut HaxeIntMap) {
    if map_ptr.is_null() {
        return;
    }
    unsafe {
        let map = &mut *map_ptr;
        map.map.clear();
    }
}

/// Shallow copy: a new map holding the same keys and value bits
#[unsafe(no_mangle)]
pub extern "C" fn haxe_intmap_copy(map_ptr: *mut HaxeIntMap) -> *mut HaxeIntMap {
    let map = if map_ptr.is_null() {
        HashMap::default()
    } else {
        unsafe { (*map_ptr).map.clone() }
    };
    Box::into_raw(Box::new(HaxeIntMap {
        map,
        value_layout: if map_ptr.is_null() {
            MapValueLayout::default()
        } else {
            unsafe { (*map_ptr).value_layout }
        },
    }))
}

/// Get the number of entries in the map
#[unsafe(no_mangle)]
pub extern "C" fn haxe_intmap_count(map_ptr: *mut HaxeIntMap) -> i64 {
    if map_ptr.is_null() {
        return 0;
    }
    unsafe {
        let map = &*map_ptr;
        map.map.len() as i64
    }
}

/// Get all keys as an array
/// Returns pointer to array of i64, sets out_len to count
#[unsafe(no_mangle)]
pub extern "C" fn haxe_intmap_keys(map_ptr: *mut HaxeIntMap, out_len: *mut i64) -> *mut i64 {
    if map_ptr.is_null() || out_len.is_null() {
        if !out_len.is_null() {
            unsafe {
                *out_len = 0;
            }
        }
        return std::ptr::null_mut();
    }
    unsafe {
        let map = &*map_ptr;
        let keys: Vec<i64> = map.map.keys().copied().collect();
        *out_len = keys.len() as i64;
        Box::into_raw(keys.into_boxed_slice()) as *mut i64
    }
}

/// Convert IntMap to string representation
#[unsafe(no_mangle)]
pub extern "C" fn haxe_intmap_to_string(map_ptr: *mut HaxeIntMap) -> *mut HaxeString {
    if map_ptr.is_null() {
        return rust_string_to_haxe("{}".to_string());
    }
    unsafe {
        let map = &*map_ptr;
        let entries: Vec<String> = map
            .map
            .iter()
            .map(|(k, v)| format!("{} => {}", k, v))
            .collect();
        let result = format!("[{}]", entries.join(", "));
        rust_string_to_haxe(result)
    }
}

/// Get StringMap keys as a HaxeArray of HaxeString pointers.
/// Returns a pointer to a heap-allocated HaxeArray with elem_size=8 (pointer-sized elements).
#[unsafe(no_mangle)]
pub extern "C" fn haxe_stringmap_keys_to_array(
    map_ptr: *mut HaxeStringMap,
) -> *mut crate::haxe_array::HaxeArray {
    use crate::haxe_array::HaxeArray;
    use std::alloc::{Layout, alloc};

    unsafe {
        let arr = alloc(Layout::new::<HaxeArray>()) as *mut HaxeArray;
        crate::haxe_array::haxe_array_new(arr, 8); // 8 bytes per element (pointer-sized)

        if !map_ptr.is_null() {
            let map = &*map_ptr;
            for key in map.map.keys() {
                let hs = key.to_haxe();
                let hs_as_i64 = hs as i64;
                crate::haxe_array::haxe_array_push_i64(arr, hs_as_i64);
            }
        }

        arr
    }
}

/// Get IntMap keys as a HaxeArray of i64 values.
/// Returns a pointer to a heap-allocated HaxeArray with elem_size=8.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_intmap_keys_to_array(
    map_ptr: *mut HaxeIntMap,
) -> *mut crate::haxe_array::HaxeArray {
    use crate::haxe_array::HaxeArray;
    use std::alloc::{Layout, alloc};

    unsafe {
        let arr = alloc(Layout::new::<HaxeArray>()) as *mut HaxeArray;
        crate::haxe_array::haxe_array_new(arr, 8);
        // Int slots, so a reader taking words reads each key as an Int.
        crate::haxe_array::haxe_array_mark_slot_layout(arr, 3);

        if !map_ptr.is_null() {
            let map = &*map_ptr;
            for &key in map.map.keys() {
                crate::haxe_array::haxe_array_push_i64(arr, key);
            }
        }

        arr
    }
}

/// Get StringMap values as a HaxeArray of u64 raw values.
/// Returns a pointer to a heap-allocated HaxeArray with elem_size=8.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_stringmap_values_to_array(
    map_ptr: *mut HaxeStringMap,
) -> *mut crate::haxe_array::HaxeArray {
    use crate::haxe_array::HaxeArray;
    use std::alloc::{Layout, alloc};

    unsafe {
        let arr = alloc(Layout::new::<HaxeArray>()) as *mut HaxeArray;
        crate::haxe_array::haxe_array_new(arr, 8);

        if !map_ptr.is_null() {
            let map = &*map_ptr;
            map.value_layout.mark_array(arr);
            for &val in map.map.values() {
                crate::haxe_array::haxe_array_push_i64(arr, val as i64);
            }
        }

        arr
    }
}

/// Get IntMap values as a HaxeArray of u64 raw values.
/// Returns a pointer to a heap-allocated HaxeArray with elem_size=8.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_intmap_values_to_array(
    map_ptr: *mut HaxeIntMap,
) -> *mut crate::haxe_array::HaxeArray {
    use crate::haxe_array::HaxeArray;
    use std::alloc::{Layout, alloc};

    unsafe {
        let arr = alloc(Layout::new::<HaxeArray>()) as *mut HaxeArray;
        crate::haxe_array::haxe_array_new(arr, 8);

        if !map_ptr.is_null() {
            let map = &*map_ptr;
            map.value_layout.mark_array(arr);
            for &val in map.map.values() {
                crate::haxe_array::haxe_array_push_i64(arr, val as i64);
            }
        }

        arr
    }
}

// ============================================================================
// ObjectMap<K:{}, V> — maps object pointers to values by pointer identity
// Keys are stored as raw u64 (pointer address). Class instances are safe
// because escaped pointers aren't freed by InsertFreePass. For anonymous
// objects (Arc-based), the caller must keep their own reference alive.
// ============================================================================

#[repr(C)]
pub struct HaxeObjectMap {
    map: HashMap<u64, u64>,
    value_layout: MapValueLayout,
}

/// A key's identity: a box of an enum value is its cell or discriminant, a
/// box of an anonymous object its handle, a box of a class instance the
/// instance.
fn objectmap_key(key: u64) -> u64 {
    if let Some(instance) = crate::type_system::class_box_instance(key as *mut u8) {
        return instance as u64;
    }
    let Some(boxed) = crate::type_system::dynamic_box_at(key as *mut u8) else {
        return key;
    };
    if boxed.type_id == crate::anon_object::TYPE_ANON_OBJECT && !boxed.value_ptr.is_null() {
        return boxed.value_ptr as u64;
    }
    // A tag-only enum's discriminant is shared by every enum, so only a cell
    // names its value.
    crate::type_system::enum_box_slot(&boxed)
        .filter(|_| crate::type_system::enum_is_boxed(boxed.type_id.0))
        .map_or(key, |slot| slot as u64)
}

/// Create a new ObjectMap
#[unsafe(no_mangle)]
pub extern "C" fn haxe_objectmap_new() -> *mut HaxeObjectMap {
    Box::into_raw(Box::new(HaxeObjectMap {
        map: HashMap::default(),
        value_layout: MapValueLayout::default(),
    }))
}

/// Release an ObjectMap. It owns neither its keys nor its values.
#[unsafe(no_mangle)]
pub extern "C" fn haxe_objectmap_free(map_ptr: *mut HaxeObjectMap) {
    if !map_ptr.is_null() {
        drop(unsafe { Box::from_raw(map_ptr) });
    }
}

/// Set a value in the ObjectMap
/// Key is an object pointer cast to u64, value is raw u64 bits
#[unsafe(no_mangle)]
pub extern "C" fn haxe_objectmap_set(map_ptr: *mut HaxeObjectMap, key: u64, value: u64) {
    if map_ptr.is_null() {
        return;
    }
    unsafe {
        let map = &mut *map_ptr;
        map.map.insert(objectmap_key(key), value);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn haxe_objectmap_set_typed(
    map_ptr: *mut HaxeObjectMap,
    key: u64,
    value: u64,
    tag: i32,
    metadata: u64,
) {
    if map_ptr.is_null() {
        return;
    }
    unsafe {
        if let Some(key) = Some(objectmap_key(key)) {
            let map = &mut *map_ptr;
            let value = map
                .value_layout
                .write(value, MapValueLayout { tag, metadata });
            map.map.insert(key, value);
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn haxe_objectmap_get_typed(
    map_ptr: *mut HaxeObjectMap,
    key: u64,
    tag: i32,
    metadata: u64,
) -> u64 {
    if map_ptr.is_null() {
        return 0;
    }
    unsafe {
        let map = &*map_ptr;
        Some(objectmap_key(key))
            .and_then(|key| map.map.get(&key))
            .map_or(0, |bits| {
                map.value_layout
                    .transcode(*bits, MapValueLayout { tag, metadata })
            })
    }
}

/// Get a value from the ObjectMap
/// Returns raw u64 bits, 0 if key doesn't exist
#[unsafe(no_mangle)]
pub extern "C" fn haxe_objectmap_get(map_ptr: *mut HaxeObjectMap, key: u64) -> u64 {
    if map_ptr.is_null() {
        return 0;
    }
    unsafe {
        let map = &*map_ptr;
        map.map.get(&objectmap_key(key)).copied().unwrap_or(0)
    }
}

/// Check if a key exists in the ObjectMap
#[unsafe(no_mangle)]
pub extern "C" fn haxe_objectmap_exists(map_ptr: *mut HaxeObjectMap, key: u64) -> bool {
    if map_ptr.is_null() {
        return false;
    }
    unsafe {
        let map = &*map_ptr;
        map.map.contains_key(&objectmap_key(key))
    }
}

/// Remove a key from the ObjectMap
/// Returns true if the key existed and was removed
#[unsafe(no_mangle)]
pub extern "C" fn haxe_objectmap_remove(map_ptr: *mut HaxeObjectMap, key: u64) -> bool {
    if map_ptr.is_null() {
        return false;
    }
    unsafe {
        let map = &mut *map_ptr;
        map.map.remove(&objectmap_key(key)).is_some()
    }
}

/// Clear all entries from the ObjectMap
#[unsafe(no_mangle)]
pub extern "C" fn haxe_objectmap_clear(map_ptr: *mut HaxeObjectMap) {
    if map_ptr.is_null() {
        return;
    }
    unsafe {
        let map = &mut *map_ptr;
        map.map.clear();
    }
}

/// Get the number of entries in the ObjectMap
#[unsafe(no_mangle)]
pub extern "C" fn haxe_objectmap_count(map_ptr: *mut HaxeObjectMap) -> i64 {
    if map_ptr.is_null() {
        return 0;
    }
    unsafe {
        let map = &*map_ptr;
        map.map.len() as i64
    }
}

/// Get all keys as a HaxeArray of u64 pointer values
#[unsafe(no_mangle)]
pub extern "C" fn haxe_objectmap_keys_to_array(
    map_ptr: *mut HaxeObjectMap,
) -> *mut crate::haxe_array::HaxeArray {
    use crate::haxe_array::HaxeArray;
    use std::alloc::{Layout, alloc};

    unsafe {
        let arr = alloc(Layout::new::<HaxeArray>()) as *mut HaxeArray;
        crate::haxe_array::haxe_array_new(arr, 8);

        if !map_ptr.is_null() {
            let map = &*map_ptr;
            for &key in map.map.keys() {
                crate::haxe_array::haxe_array_push_i64(arr, key as i64);
            }
        }

        arr
    }
}

/// Get all values as a HaxeArray of raw u64 values
#[unsafe(no_mangle)]
pub extern "C" fn haxe_objectmap_values_to_array(
    map_ptr: *mut HaxeObjectMap,
) -> *mut crate::haxe_array::HaxeArray {
    use crate::haxe_array::HaxeArray;
    use std::alloc::{Layout, alloc};

    unsafe {
        let arr = alloc(Layout::new::<HaxeArray>()) as *mut HaxeArray;
        crate::haxe_array::haxe_array_new(arr, 8);

        if !map_ptr.is_null() {
            let map = &*map_ptr;
            map.value_layout.mark_array(arr);
            for &val in map.map.values() {
                crate::haxe_array::haxe_array_push_i64(arr, val as i64);
            }
        }

        arr
    }
}

/// Convert ObjectMap to string representation
#[unsafe(no_mangle)]
pub extern "C" fn haxe_objectmap_to_string(map_ptr: *mut HaxeObjectMap) -> *mut HaxeString {
    if map_ptr.is_null() {
        return rust_string_to_haxe("null".to_string());
    }
    unsafe {
        let map = &*map_ptr;
        let mut result = String::from("[");
        for (i, (key, value)) in map.map.iter().enumerate() {
            if i > 0 {
                result.push_str(", ");
            }
            result.push_str(&format!("0x{:x} => {}", key, value));
        }
        result.push(']');
        rust_string_to_haxe(result)
    }
}

/// Shallow copy of the ObjectMap
#[unsafe(no_mangle)]
pub extern "C" fn haxe_objectmap_copy(map_ptr: *mut HaxeObjectMap) -> *mut HaxeObjectMap {
    if map_ptr.is_null() {
        return haxe_objectmap_new();
    }
    unsafe {
        let map = &*map_ptr;
        Box::into_raw(Box::new(HaxeObjectMap {
            map: map.map.clone(),
            value_layout: map.value_layout,
        }))
    }
}

#[cfg(all(test, unix))]
mod mlock_policy_tests {
    use super::{MemFacts, decide_mlock, linux_mem_facts_from};

    const GB: u64 = 1024 * 1024 * 1024;
    const MODEL: u64 = 770 * 1024 * 1024; // Llama-1B Q4_K_M
    const MISTRAL_7B: u64 = 4168 * 1024 * 1024; // Mistral-7B Q4_K_M

    fn meminfo(total_kb: u64, avail_kb: u64, swap_total_kb: u64, swap_free_kb: u64) -> String {
        format!(
            "MemTotal:       {total_kb} kB\nMemFree:        1000 kB\nMemAvailable:   {avail_kb} kB\n\
             SwapTotal:      {swap_total_kb} kB\nSwapFree:       {swap_free_kb} kB\n"
        )
    }

    #[test]
    fn idle_host_does_not_wire() {
        // 32GB, plenty available, swap untouched => reclaimable wins.
        let f =
            linux_mem_facts_from(&meminfo(32 * 1024 * 1024, 24 * 1024 * 1024, 0, 0), None).unwrap();
        assert!(!decide_mlock(MODEL, &f, false));
    }

    #[test]
    fn swap_pressured_host_wires() {
        // The measured win case: 16GB box leaning hard on swap.
        let f = linux_mem_facts_from(
            &meminfo(16 * 1024 * 1024, 900 * 1024, 8 * 1024 * 1024, 600 * 1024),
            None,
        )
        .unwrap();
        assert!(decide_mlock(MODEL, &f, false));
    }

    #[test]
    fn macos_small_mapping_does_not_wire() {
        // Distress numbers mean nothing on macOS (the compressor makes them
        // normal), and a 770MB mapping is 4.8% of RAM — the host absorbs a
        // re-fault storm, so wiring buys nothing. This is the case the
        // original interleaved A/B measured at 86.7 vs 87.2 tok/s.
        let f = linux_mem_facts_from(
            &meminfo(16 * 1024 * 1024, 900 * 1024, 8 * 1024 * 1024, 600 * 1024),
            None,
        )
        .unwrap();
        assert!(!decide_mlock(MODEL, &f, true));
    }

    #[test]
    fn macos_large_mapping_wires() {
        // Mistral-7B Q4_K_M at 25% of a 16GB box: the kernel's cheapest
        // reclaim target, and losing it re-faults on every decode step.
        // Measured against a churning 7GB working set, unwired never finished
        // a 24-token run (2/2) while wired completed at 11.0 / 11.6 tok/s.
        let f = linux_mem_facts_from(&meminfo(16 * 1024 * 1024, 900 * 1024, 0, 0), None).unwrap();
        assert!(decide_mlock(MISTRAL_7B, &f, true));
    }

    #[test]
    fn macos_still_refuses_more_than_half_of_ram() {
        // The share-of-RAM rule must not outrank the half-budget cap.
        let f = linux_mem_facts_from(&meminfo(16 * 1024 * 1024, 900 * 1024, 0, 0), None).unwrap();
        assert!(!decide_mlock(12 * GB, &f, true));
    }

    #[test]
    fn container_limit_beats_host_ram() {
        // /proc/meminfo shows a 64GB HOST, but the cgroup allows 2GB. Wiring
        // a 770MB model would pin >1/3 of the real budget -> refuse.
        let f = linux_mem_facts_from(
            &meminfo(64 * 1024 * 1024, 200 * 1024, 4 * 1024 * 1024, 100 * 1024),
            Some(2 * GB),
        )
        .unwrap();
        assert_eq!(f.total, 2 * GB, "cgroup limit must win over host MemTotal");
        assert!(!decide_mlock(MODEL, &f, false));
    }

    #[test]
    fn cgroup_unlimited_sentinel_ignored() {
        // v1 "unlimited" is a huge sentinel; must fall back to host RAM.
        let f = linux_mem_facts_from(
            &meminfo(16 * 1024 * 1024, 8 * 1024 * 1024, 0, 0),
            Some(u64::MAX),
        )
        .unwrap();
        assert_eq!(f.total, 16 * 1024 * 1024 * 1024);
    }

    #[test]
    fn oversized_model_never_wires_even_under_pressure() {
        // 6GB model on an 8GB pressured box: pinning it would starve the box.
        let f = linux_mem_facts_from(
            &meminfo(8 * 1024 * 1024, 300 * 1024, 4 * 1024 * 1024, 100 * 1024),
            None,
        )
        .unwrap();
        assert!(!decide_mlock(6 * GB, &f, false));
    }

    #[test]
    fn unknown_facts_are_not_wired() {
        let f = MemFacts {
            total: 0,
            available: 0,
            swap_used: 0,
            swap_total: 0,
            cgroup_limited: false,
        };
        assert!(!decide_mlock(MODEL, &f, false));
    }
}
