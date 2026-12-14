//! State of a thread that runs macro code on behalf of another thread.
//!
//! A speculation never changes anything another thread can see. Containers it
//! did not create are read-only to it, effects are refused, and the first time
//! it tries either the speculation is marked aborted. The caller then runs the
//! work itself, so the result is always the one a sequential run gives.

use rustc_hash::FxHashSet;
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::time::Duration;

static NEXT: AtomicU32 = AtomicU32::new(1);

static REGIONS: AtomicUsize = AtomicUsize::new(0);
static TAKEN: AtomicUsize = AtomicUsize::new(0);
static DECLINED: AtomicUsize = AtomicUsize::new(0);

/// Notes a map that gave `items` to workers, of which `taken` were used.
pub(crate) fn record(items: usize, taken: usize) {
    REGIONS.fetch_add(1, Ordering::Relaxed);
    TAKEN.fetch_add(taken, Ordering::Relaxed);
    DECLINED.fetch_add(items - taken, Ordering::Relaxed);
}

static REASONS: std::sync::Mutex<std::collections::BTreeMap<String, usize>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Whether `RAYZOR_MACRO_PARALLEL_TRACE` asks for the reasons iterations were declined.
pub(crate) fn tracing() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("RAYZOR_MACRO_PARALLEL_TRACE").is_some())
}

/// Counts a reason an iteration was declined.
pub(crate) fn note_reason(reason: String) {
    if let Ok(mut reasons) = REASONS.lock() {
        *reasons.entry(reason).or_default() += 1;
    }
}

/// The reasons noted, most frequent first.
pub(crate) fn reasons() -> Vec<(String, usize)> {
    let mut all: Vec<_> = REASONS
        .lock()
        .map(|reasons| reasons.iter().map(|(k, v)| (k.clone(), *v)).collect())
        .unwrap_or_default();
    all.sort_by_key(|(_, count)| std::cmp::Reverse(*count));
    all
}

/// The macro-system frames the calling code is in, innermost first.
fn site() -> String {
    let trace = std::backtrace::Backtrace::force_capture().to_string();
    trace
        .lines()
        .filter_map(|line| {
            let name = line.trim().split_once(": ")?.1;
            (name.contains("macro_system") && !name.contains("parallel::")).then(|| {
                name.rsplit("::")
                    .find(|part| !part.starts_with('h') || part.len() != 17)
                    .unwrap_or(name)
                    .to_string()
            })
        })
        .take(6)
        .collect::<Vec<_>>()
        .join(" < ")
}

/// Maps given to workers, and the items of them that were used and declined.
pub(crate) fn counts() -> (usize, usize, usize) {
    (
        REGIONS.load(Ordering::Relaxed),
        TAKEN.load(Ordering::Relaxed),
        DECLINED.load(Ordering::Relaxed),
    )
}

thread_local! {
    /// The speculation this thread runs; 0 on a thread running macros directly.
    static OWNER: Cell<u32> = const { Cell::new(0) };
    static ABORTED: Cell<bool> = const { Cell::new(false) };
    /// Variable cells this speculation holds copies of, by address.
    static FOREIGN: RefCell<FxHashSet<usize>> = RefCell::new(FxHashSet::default());
}

/// How much of a macro's work may run on worker threads.
#[derive(Clone, Copy)]
pub(crate) struct Policy {
    /// Threads to run on; 1 runs everything on the calling thread.
    pub(crate) threads: usize,
    /// The fewest items a map has to have before it is worth a try.
    pub(crate) minimum: usize,
    /// How long the rest of a map has to take, judged from its first items.
    pub(crate) worth: Duration,
}

/// The most worker threads used when `RAYZOR_MACRO_THREADS` is not set.
const MOST_DEFAULT_THREADS: usize = 4;

/// The threads to use by default on a machine the process may use `cores` of.
fn default_threads(cores: usize) -> usize {
    cores.clamp(1, MOST_DEFAULT_THREADS)
}

impl Default for Policy {
    /// `RAYZOR_MACRO_THREADS` (default: the cores the process may use, at most 4),
    /// `RAYZOR_MACRO_PARALLEL_MIN` (32) and `RAYZOR_MACRO_PARALLEL_WORTH_US` (5000).
    /// The output does not depend on any of them.
    fn default() -> Self {
        let read = |name: &str, default: usize| {
            std::env::var(name)
                .ok()
                .and_then(|value| value.parse().ok())
                .unwrap_or(default)
        };
        Self {
            threads: read(
                "RAYZOR_MACRO_THREADS",
                default_threads(
                    std::thread::available_parallelism().map_or(1, |cores| cores.get()),
                ),
            )
            .max(1),
            minimum: read("RAYZOR_MACRO_PARALLEL_MIN", 32),
            worth: Duration::from_micros(read("RAYZOR_MACRO_PARALLEL_WORTH_US", 5000) as u64),
        }
    }
}

/// Notes that this speculation holds a copy of the variable cell at `address`.
pub(crate) fn mark_foreign(address: usize) {
    FOREIGN.with_borrow_mut(|cells| {
        cells.insert(address);
    });
}

/// Whether the variable cell at `address` is a copy this speculation holds of
/// another thread's variable, which it may read and not assign.
pub(crate) fn is_foreign(address: usize) -> bool {
    in_speculation() && FOREIGN.with_borrow(|cells| cells.contains(&address))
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
        if tracing() && !ABORTED.get() {
            note_reason(format!("abort in {}", site()));
        }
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

/// Starts a speculation that records what it reads and the writes it leaves
/// to its committer.
pub(crate) fn begin_recording(
    registry: Option<std::sync::Arc<super::class_registry::ClassRegistry>>,
    files_before: usize,
) -> Speculation {
    let speculation = begin();
    super::transaction::install(registry, files_before);
    speculation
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
        FOREIGN.with_borrow_mut(FxHashSet::clear);
        super::transaction::clear();
    }
}

#[cfg(test)]
mod tests {
    use super::default_threads;

    #[test]
    fn the_default_threads_follow_the_cores_up_to_four() {
        assert_eq!([0, 1, 2, 3, 4, 12].map(default_threads), [1, 1, 2, 3, 4, 4]);
    }
}
