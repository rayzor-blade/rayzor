// Doc comments throughout describe Haxe-side types using shorthand like
// `Vec<u8>`, `Array<T>`, `Map<String, Dynamic>` — rustdoc parses these as
// HTML / intra-doc-links and complains. They're descriptive prose, not
// rustdoc references; silencing the lints rather than rewriting every
// type mention to backtick escaping or `[Type]` linkable form.
#![allow(rustdoc::invalid_html_tags)]
#![allow(rustdoc::broken_intra_doc_links)]
//! Rayzor Runtime Library
//!
//! Provides memory management and runtime support for compiled Haxe code.
//! Works with both JIT and AOT compilation.
//!
//! # Architecture
//!
//! - **JIT Mode**: Runtime is linked into the JIT process, functions are called directly
//! - **AOT Mode**: Runtime is statically linked or compiled alongside the output binary
//!
//! # Memory Management
//!
//! Uses Rust's global allocator (`std::alloc::Global`) which is:
//! - Fast and efficient
//! - Memory-safe
//! - Platform-independent
//! - No external C dependencies

// Runtime FFI functions take raw pointers from JIT-compiled code.
// The safety contract is between the compiler (which generates valid pointer arguments)
// and the runtime. Marking every extern "C" function as `unsafe` would be meaningless
// since callers are machine code, not Rust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]
#![allow(clippy::missing_safety_doc)]

use std::alloc::{Layout, alloc, dealloc, realloc};
use std::ptr;

// Export Vec module (old API - keeping for backward compat)
pub mod vec;
// String module with return-value style concat
pub mod string;

// Generic Vec<T> runtime - type-specialized vectors for monomorphization
pub mod generic_vec;

// Export Haxe core type runtime modules
pub mod anon_object; // Anonymous object runtime (Arc-based, COW)
pub mod compress; // DEFLATE compression/decompression (haxe.zip.Compress/Uncompress)
pub mod concurrency; // Concurrency primitives (Thread, Arc, Mutex, Channel)
pub mod erased_word; // The self-describing word an erased generic slot holds
pub mod ereg; // EReg regular expressions (regex crate)
pub mod exception;
pub mod fiber; // Stackful fibers for Haxe coroutines
pub mod future; // Future<T> — lazy async futures
pub mod gc; // eval.vm.Gc finalisation over reference counts
pub mod iter_handle; // Structural iterables and iterators read at run time
pub mod socket; // Networking (Socket, Host — TCP/DNS)
pub mod ssl; // SSL/TLS (sys.ssl.Socket, Certificate, Key, Digest)
// Note: ArrayIterator/ArrayKeyValueIterator are compiled as regular Haxe classes.
// The array_iterator module is kept for potential future use but not registered.
pub mod closure_entries; // Slot- and box-shaped entry points for closures
pub mod crash_diagnostics;
pub mod haxe_array; // Dynamic Array API
pub mod haxe_math; // Math functions
pub mod haxe_string; // Comprehensive String API
pub mod haxe_sys; // System/IO functions
pub mod json; // Native JSON parse/stringify
pub mod native_stack_trace; // NativeStackTrace (Rust backtrace capture + source-mapped traces)
pub mod object_pool;
pub mod panic_guard; // Panic guard for safe FFI (catch_unwind → Haxe exception)
pub mod plugin_carriers; // Stable strings, bytes and errors for native adapters
pub mod reflect; // Reflect + Type API for anonymous objects
pub mod safety; // Safety validation and error reporting
pub mod topology; // CPU topology + thread affinity (rayzor.concurrent.CpuTopology / WorkerPool)
pub mod tree_region;
pub mod type_system; // Runtime type information for Dynamic values
pub mod vec_plugin;

pub mod plugin_impl; // Plugin registration

// Box<T> runtime — single-owner heap allocation
pub mod box_runtime;

// CString runtime — null-terminated C string interop (rayzor.CString)
pub mod cstring_runtime;

// Tensor runtime — N-dimensional array (rayzor.ds.Tensor)
pub mod heap_check;

// Quantised tensor runtime — INT8 / Q4_K_M storage + dequant-fused matmul
// (rayzor.ds.QTensor)

// TinyCC runtime API (rayzor.runtime.CC)
#[cfg(feature = "tcc-runtime")]
pub mod tinycc_runtime;

// Re-export main types
pub use haxe_array::HaxeArray;
pub use haxe_string::HaxeString;
pub use vec::HaxeVec;

// Re-export generic Vec types
pub use generic_vec::{VecBool, VecF64, VecI32, VecI64, VecPtr};

// Re-export plugin
pub use plugin_impl::get_plugin;

// Feature flags for safety levels
#[cfg(feature = "runtime-safety-checks")]
pub const SAFETY_CHECKS_ENABLED: bool = true;
#[cfg(not(feature = "runtime-safety-checks"))]
pub const SAFETY_CHECKS_ENABLED: bool = false;

// Debug mode always has checks
#[cfg(debug_assertions)]
pub const DEBUG_MODE: bool = true;
#[cfg(not(debug_assertions))]
pub const DEBUG_MODE: bool = false;

/// Allocate memory on the heap
///
/// # Safety
/// The returned pointer must be freed with `rayzor_free` when no longer needed.
///
/// # Arguments
/// * `size` - Number of bytes to allocate
///
/// # Returns
/// Pointer to allocated memory, or null on failure
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rayzor_malloc(size: u64) -> *mut u8 {
    unsafe {
        if size == 0 {
            return ptr::null_mut();
        }

        // Create layout for allocation
        let layout = match Layout::from_size_align(size as usize, 1) {
            Ok(layout) => layout,
            Err(_) => return ptr::null_mut(),
        };

        // Allocate memory
        let ptr = alloc(layout);

        if ptr.is_null() {
            return ptr::null_mut();
        }

        ptr
    }
}

/// Reallocate memory to a new size
///
/// # Safety
/// - `ptr` must have been allocated by `rayzor_malloc` or `rayzor_realloc`
/// - If reallocation fails, the original pointer remains valid
///
/// # Arguments
/// * `ptr` - Pointer to existing allocation
/// * `old_size` - Original size in bytes
/// * `new_size` - New size in bytes
///
/// # Returns
/// Pointer to reallocated memory, or null on failure
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rayzor_realloc(ptr: *mut u8, old_size: u64, new_size: u64) -> *mut u8 {
    unsafe {
        if ptr.is_null() {
            return rayzor_malloc(new_size);
        }

        if new_size == 0 {
            rayzor_free(ptr, old_size);
            return ptr::null_mut();
        }

        // Create layouts
        let old_layout = match Layout::from_size_align(old_size as usize, 1) {
            Ok(layout) => layout,
            Err(_) => return ptr::null_mut(),
        };

        // Reallocate
        let new_ptr = realloc(ptr, old_layout, new_size as usize);

        if new_ptr.is_null() {
            return ptr::null_mut();
        }

        new_ptr
    }
}

/// Free allocated memory
///
/// # Safety
/// - `ptr` must have been allocated by `rayzor_malloc` or `rayzor_realloc`
/// - `size` must match the size used when allocating
/// - After calling this function, `ptr` is invalid and must not be used
///
/// # Arguments
/// * `ptr` - Pointer to memory to free
/// * `size` - Size of the allocation in bytes
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rayzor_free(ptr: *mut u8, size: u64) {
    unsafe {
        if ptr.is_null() || size == 0 {
            return;
        }

        // Create layout
        let layout = match Layout::from_size_align(size as usize, 1) {
            Ok(layout) => layout,
            Err(_) => return, // Invalid layout, can't free
        };

        // Deallocate
        dealloc(ptr, layout);
    }
}

// ============================================================================
// Runtime Panic Helpers
// ============================================================================

/// Trap used by the move-checker when a moved variable is read again.
///
/// Prints a diagnostic to stderr and aborts the process. Marked `-> !` so
/// callers can rely on it never returning.
///
/// # Safety
/// - `var_name` must be a valid pointer to `var_len` bytes of UTF-8, or null
/// - `var_len` must be the byte length of `var_name`
/// - `line` is the source line of the offending read (best-effort)
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rayzor_panic_use_after_move(
    var_name: *const u8,
    var_len: i64,
    line: i64,
) -> ! {
    unsafe {
        let name = if var_name.is_null() || var_len <= 0 {
            "<unknown>"
        } else {
            let bytes = std::slice::from_raw_parts(var_name, var_len as usize);
            std::str::from_utf8(bytes).unwrap_or("<invalid utf-8>")
        };
        eprintln!(
            "[RAYZOR] use-after-move trap: {} was already moved (line {})",
            name, line
        );
        std::process::abort();
    }
}

// ============================================================================
// Tracked Heap Allocator
// ============================================================================
// Inline-header allocator for JIT-compiled code.
// Uses Rust's global allocator with an 8-byte size header prepended to each
// allocation. This avoids the overhead of a HashMap while still providing
// the Layout info needed by Rust's dealloc.
//
// Memory layout: [size: u64][user data (aligned_size bytes)]
//                           ^-- returned pointer
//
// Double-free protection: after dealloc we can't reliably read the header,
// but we check for obviously invalid sizes (0 or > 1TB) as a safety net.
// The MIR drop-tracking system is the primary double-free prevention mechanism.

/// Header size prepended to each tracked allocation (16 bytes for alignment).
/// Uses 16-byte header to ensure user pointer is 16-byte aligned (required for SIMD).
const TRACKED_HEADER_SIZE: usize = 16;

/// Alignment for tracked allocations (16 bytes for SIMD compatibility).
const TRACKED_ALIGNMENT: usize = 16;

/// Maximum sane allocation size (1 TB) — anything larger is treated as corrupt.
const TRACKED_MAX_SIZE: usize = 1 << 40;

#[cfg(feature = "profile")]
pub mod profile;
#[cfg(feature = "profile")]
pub use profile::{TrackingAllocator, ensure_alloc_dump_hooks, live_bytes, take_window_peak};

/// Allocate tracked heap memory using Rust's global allocator.
///
/// Compatible with libc malloc signature: fn(size) -> *mut u8
/// Prepends a 16-byte header (size in first 8 bytes, padding in next 8).
/// Returns 16-byte aligned pointer for SIMD compatibility.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rayzor_tracked_alloc(size: u64) -> *mut u8 {
    unsafe {
        if size == 0 {
            return ptr::null_mut();
        }

        // Round up to 16-byte alignment
        let aligned_size = ((size as usize) + (TRACKED_ALIGNMENT - 1)) & !(TRACKED_ALIGNMENT - 1);
        let total = aligned_size + TRACKED_HEADER_SIZE;
        let layout = match Layout::from_size_align(total, TRACKED_ALIGNMENT) {
            Ok(layout) => layout,
            Err(_) => return ptr::null_mut(),
        };

        let base = alloc(layout);
        if base.is_null() {
            return ptr::null_mut();
        }

        // Write size header at base (first 8 bytes of the 16-byte header)
        *(base as *mut u64) = aligned_size as u64;

        base.add(TRACKED_HEADER_SIZE)
    }
}

/// Free tracked heap memory using Rust's global allocator.
///
/// Compatible with libc free signature: fn(*mut u8)
/// Reads the size from the 16-byte header prepended by `rayzor_tracked_alloc`.
/// Rejects obviously invalid sizes as a safety net against double-free.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rayzor_tracked_free(ptr: *mut u8) {
    unsafe {
        if ptr.is_null() {
            return;
        }

        // Read the size header (first 8 bytes of 16-byte header before the user pointer)
        let base = ptr.sub(TRACKED_HEADER_SIZE);
        let aligned_size = *(base as *const u64) as usize;

        // Sanity check: reject zero or impossibly large sizes
        // Zero size indicates this was already freed or never a valid tracked allocation.
        // Sizes > 1TB are clearly corrupt metadata.
        if aligned_size == 0 || aligned_size > TRACKED_MAX_SIZE {
            return;
        }

        // Clear the size header to help catch double-frees
        // (subsequent free of this address will see size=0 and return early)
        *(base as *mut u64) = 0;

        let total = aligned_size + TRACKED_HEADER_SIZE;
        let layout = Layout::from_size_align_unchecked(total, TRACKED_ALIGNMENT);
        dealloc(base, layout);
    }
}

/// Reallocate tracked heap memory using Rust's global allocator.
///
/// Compatible with libc realloc signature: fn(*mut u8, u64) -> *mut u8
/// Handles the 16-byte size header correctly by allocating a new block,
/// copying data, and freeing the old block.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rayzor_tracked_realloc(ptr: *mut u8, new_size: u64) -> *mut u8 {
    unsafe {
        if ptr.is_null() {
            return rayzor_tracked_alloc(new_size);
        }
        if new_size == 0 {
            rayzor_tracked_free(ptr);
            return ptr::null_mut();
        }

        // Read old size from header
        let old_base = ptr.sub(TRACKED_HEADER_SIZE);
        let old_aligned_size = *(old_base as *const u64) as usize;

        // Sanity check old size
        if old_aligned_size == 0 || old_aligned_size > TRACKED_MAX_SIZE {
            // Corrupt or already freed — just do a fresh alloc
            return rayzor_tracked_alloc(new_size);
        }

        let new_aligned_size =
            ((new_size as usize) + (TRACKED_ALIGNMENT - 1)) & !(TRACKED_ALIGNMENT - 1);

        // If same size, nothing to do
        if new_aligned_size == old_aligned_size {
            return ptr;
        }

        // Allocate new block with header
        let new_ptr = rayzor_tracked_alloc(new_size);
        if new_ptr.is_null() {
            return ptr::null_mut();
        }

        // Copy old data (up to the smaller of old and new sizes)
        let copy_size = old_aligned_size.min(new_aligned_size);
        ptr::copy_nonoverlapping(ptr, new_ptr, copy_size);

        // Free old block
        rayzor_tracked_free(ptr);

        new_ptr
    }
}

/// Initialize RTTI (Runtime Type Information) for user-defined types.
///
/// Note: Primitive types (Int, Float, Bool, String, etc.) are automatically
/// registered on first access via lazy initialization. This function is only
/// needed if you want to register custom user-defined types before they're
/// accessed, or to force early initialization.
pub fn init_rtti() {
    type_system::init_type_system();
}

use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering};

// ============================================================================
// Global Variable Storage
// ============================================================================
// Storage for Haxe static variables, shared by every backend.
//
// Two properties this has to have. It is process-wide, because a static a
// Haxe program writes on one thread is the same variable another thread
// reads. And a slot's address never moves, because the LLVM backend binds a
// module global straight to one rather than calling in for each access -- a
// slot that moved would leave compiled code pointing at freed memory.
//
// Chunks are allocated on demand and leaked. The read path takes no lock:
// the chunk table is a fixed array of pointers and a miss is resolved once, by
// whichever thread gets there first.

/// Slots per chunk.
const GLOBAL_CHUNK_SLOTS: usize = 1024;
/// Chunks addressable. Ids are sparse -- each linked module numbers its globals
/// from its own base -- so the table is sized by the id space, not by how many
/// statics exist; an untouched chunk costs only its table entry.
const GLOBAL_MAX_CHUNKS: usize = 1 << 16;

static GLOBAL_CHUNKS: [AtomicPtr<AtomicU64>; GLOBAL_MAX_CHUNKS] =
    [const { AtomicPtr::new(std::ptr::null_mut()) }; GLOBAL_MAX_CHUNKS];

/// The slot a global id names, allocating its chunk if this is the first use.
fn global_slot(global_id: usize) -> &'static AtomicU64 {
    let chunk_index = global_id / GLOBAL_CHUNK_SLOTS;
    assert!(
        chunk_index < GLOBAL_MAX_CHUNKS,
        "global id {global_id} is past the {} the store addresses",
        GLOBAL_CHUNK_SLOTS * GLOBAL_MAX_CHUNKS
    );
    let cell = &GLOBAL_CHUNKS[chunk_index];

    let mut chunk = cell.load(Ordering::Acquire);
    if chunk.is_null() {
        let fresh: Box<[AtomicU64]> = (0..GLOBAL_CHUNK_SLOTS).map(|_| AtomicU64::new(0)).collect();
        let fresh = Box::into_raw(fresh) as *mut AtomicU64;
        match cell.compare_exchange(
            std::ptr::null_mut(),
            fresh,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => chunk = fresh,
            Err(won) => {
                // Another thread got there first; its chunk is the one every
                // reader will see, so this one is dropped rather than leaked.
                drop(unsafe {
                    Box::from_raw(std::ptr::slice_from_raw_parts_mut(
                        fresh,
                        GLOBAL_CHUNK_SLOTS,
                    ))
                });
                chunk = won;
            }
        }
    }

    unsafe { &*chunk.add(global_id % GLOBAL_CHUNK_SLOTS) }
}

/// Store a value to a global variable
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rayzor_global_store(global_id: i64, value: i64) {
    global_slot(global_id as usize).store(value as u64, Ordering::Relaxed);
}

/// Load a value from a global variable
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rayzor_global_load(global_id: i64) -> i64 {
    global_slot(global_id as usize).load(Ordering::Relaxed) as i64
}

/// Report a function the compiler could not build, then stop.
///
/// A function that failed to compile is given a stub so the rest of the
/// program still links. Left as a bare trap, calling one kills the process
/// with SIGTRAP and says nothing -- indistinguishable from a miscompile, from
/// a module that was never compiled, and from an unsupported construct. The
/// name is what tells those apart, so the stub carries it.
///
/// # Safety
/// `name` must point to `len` bytes of UTF-8 for the duration of the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rayzor_uncompiled_function(name: *const u8, len: usize) -> ! {
    unsafe {
        let what = if name.is_null() {
            "<unnamed>".to_string()
        } else {
            String::from_utf8_lossy(std::slice::from_raw_parts(name, len)).into_owned()
        };
        eprintln!("rayzor: `{what}` was never compiled, and something called it.");
        eprintln!("        The compiler could not build this function and installed a stub in its");
        eprintln!("        place. Whatever it uses is unsupported, or failed to compile earlier.");
        std::process::abort()
    }
}

/// The address of a global's storage.
///
/// For a backend that compiles a static access to a direct load instead of a
/// call. Binding to this is what lets code from two backends see one variable:
/// without it each keeps its own copy, and a static written by one reads as
/// zero in the other.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn rayzor_global_slot(global_id: i64) -> *mut u64 {
    global_slot(global_id as usize).as_ptr()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn global_slot_addresses_a_sparse_module_id() {
        unsafe {
            rayzor_global_store(4_210_000, 7);
            assert_eq!(rayzor_global_load(4_210_000), 7);
        }
    }

    #[test]
    fn test_malloc_free() {
        unsafe {
            let ptr = rayzor_malloc(100);
            assert!(!ptr.is_null());

            // Write some data
            *ptr = 42;
            assert_eq!(*ptr, 42);

            rayzor_free(ptr, 100);
        }
    }

    #[test]
    fn test_realloc() {
        unsafe {
            // Allocate 10 bytes
            let ptr = rayzor_malloc(10);
            assert!(!ptr.is_null());

            // Write data
            for i in 0..10 {
                *ptr.add(i) = i as u8;
            }

            // Reallocate to 20 bytes
            let new_ptr = rayzor_realloc(ptr, 10, 20);
            assert!(!new_ptr.is_null());

            // Check that old data is preserved
            for i in 0..10 {
                assert_eq!(*new_ptr.add(i), i as u8);
            }

            rayzor_free(new_ptr, 20);
        }
    }

    #[test]
    fn test_zero_size() {
        unsafe {
            let ptr = rayzor_malloc(0);
            assert!(ptr.is_null());
        }
    }

    #[test]
    fn test_realloc_null() {
        unsafe {
            // Realloc with null ptr should act like malloc
            let ptr = rayzor_realloc(ptr::null_mut(), 0, 100);
            assert!(!ptr.is_null());
            rayzor_free(ptr, 100);
        }
    }
}
