//! State of a thread that runs macro code on behalf of another thread.
//!
//! A speculation never changes anything another thread can see. Containers it
//! did not create are read-only to it, effects are refused, and the first time
//! it tries either the speculation is marked aborted. The caller then runs the
//! work itself, so the result is always the one a sequential run gives.

use std::cell::Cell;
use std::sync::atomic::{AtomicU32, Ordering};

static NEXT: AtomicU32 = AtomicU32::new(1);

thread_local! {
    /// The speculation this thread runs; 0 on a thread running macros directly.
    static OWNER: Cell<u32> = const { Cell::new(0) };
    static ABORTED: Cell<bool> = const { Cell::new(false) };
}

/// The speculation running on this thread, or 0.
pub(crate) fn owner() -> u32 {
    OWNER.get()
}

pub(crate) fn in_speculation() -> bool {
    OWNER.get() != 0
}

/// Whether the running speculation has tried something it may not do.
pub(crate) fn aborted() -> bool {
    ABORTED.get()
}

/// Marks the running speculation as unable to continue; nothing on a thread
/// running macros directly.
pub(crate) fn abort() {
    if in_speculation() {
        ABORTED.set(true);
    }
}

/// Refuses an effect to a speculation, returning whether it was refused.
pub(crate) fn refuse() -> bool {
    let refused = in_speculation();
    abort();
    refused
}

/// Whether a speculation may not call the host class `class`'s `method`: it
/// reads or changes something outside its arguments.
pub(crate) fn forbids(class: &str, method: &str) -> bool {
    match class {
        "Sys"
        | "sys.Sys"
        | "sys.FileSystem"
        | "FileSystem"
        | "sys.io.File"
        | "File"
        | "Date"
        | "sys.io.Process"
        | "haxe.macro.Context"
        | "Context"
        | "haxe.macro.Compiler"
        | "Compiler"
        | "haxe.macro.TypeTools"
        | "TypeTools"
        | "haxe.macro.ComplexTypeTools"
        | "ComplexTypeTools" => true,
        "Std" | "Math" => method == "random",
        _ => false,
    }
}

/// Held while a thread runs one speculation.
pub(crate) struct Speculation {
    previous: u32,
}

/// Starts a speculation on this thread.
pub(crate) fn begin() -> Speculation {
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    ABORTED.set(false);
    Speculation {
        previous: OWNER.replace(id),
    }
}

impl Speculation {
    /// Whether the speculation may still be taken as the sequential result.
    pub(crate) fn aborted(&self) -> bool {
        aborted()
    }
}

impl Drop for Speculation {
    fn drop(&mut self) {
        OWNER.set(self.previous);
        ABORTED.set(false);
    }
}
