//! What a loop iteration run on a worker thread read, and what it meant to
//! write.
//!
//! A speculative iteration changes nothing another thread can see. Whatever it
//! read of a value it did not create is recorded, and so is each write it
//! would make. The calling thread commits iterations in order: it checks that
//! every recorded read still gives the answer it gave, which is what the
//! sequential run would have read, and then applies the writes. When a read
//! has changed, or the iteration did something it may not, the calling thread
//! runs the iteration itself. The result is the sequential one whatever the
//! timing.

use super::class_registry::ClassRegistry;
use super::environment::VariableBinding;
use super::map_entries::MapEntries;
use super::value::{MacroValue, ObjectFields, Shared};
use rustc_hash::{FxHashMap, FxHashSet};
use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Threads running loop iterations; the read paths skip all bookkeeping at zero.
static RUNNING: AtomicUsize = AtomicUsize::new(0);

/// File writes the calling thread has made, so a recorded file read can tell
/// whether the file may have changed.
static FILE_WRITES: AtomicUsize = AtomicUsize::new(0);

/// The most point reads of one map recorded one by one; past that the whole
/// map is recorded, which is one check instead of many.
const MAP_PROBES: usize = 8;

/// Whether any thread is running loop iterations speculatively.
#[inline]
pub(crate) fn running() -> bool {
    RUNNING.load(Ordering::Relaxed) != 0
}

/// Held while a loop's iterations run on worker threads.
pub(crate) struct Region;

impl Region {
    pub(crate) fn enter() -> Self {
        RUNNING.fetch_add(1, Ordering::Relaxed);
        Self
    }
}

impl Drop for Region {
    fn drop(&mut self) {
        RUNNING.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Notes that the calling thread is about to change a file.
pub(crate) fn note_file_write() {
    FILE_WRITES.fetch_add(1, Ordering::Relaxed);
}

/// Whether the host class `class`'s `method` changes a file.
pub(crate) fn writes_files(class: &str, method: &str) -> bool {
    matches!(
        class,
        "sys.io.File" | "File" | "sys.FileSystem" | "FileSystem"
    ) && !matches!(
        method,
        "getContent"
            | "getBytes"
            | "exists"
            | "isDirectory"
            | "readDirectory"
            | "fullPath"
            | "absolutePath"
            | "stat"
    )
}

/// The host calls a speculation may leave to the committer: each only adds to
/// what the committer holds and gives nothing back.
pub(crate) fn deferrable(class: &str, method: &str) -> bool {
    matches!(
        (class, method),
        ("haxe.macro.Context", "registerModuleDependency")
    )
}

/// The host file reads a speculation may do.
pub(crate) fn reads_files(class: &str, method: &str) -> bool {
    matches!(class, "sys.io.File" | "File") && matches!(method, "getContent" | "getBytes")
}

/// How a map was asked about a key.
#[derive(Clone, Copy)]
pub(crate) enum Probe {
    Exists,
    Get,
}

impl Probe {
    fn answer(self, entries: &MapEntries, key: &MacroValue) -> MacroValue {
        match self {
            Self::Exists => MacroValue::Bool(entries.contains(key)),
            Self::Get => MacroValue::map_get(entries, key),
        }
    }
}

/// A write the committer applies.
pub(crate) enum Op {
    Push {
        array: Shared<Vec<MacroValue>>,
        values: Vec<MacroValue>,
    },
    MapSet {
        map: Shared<MapEntries>,
        key: MacroValue,
        value: MacroValue,
    },
    SetField {
        object: Shared<ObjectFields>,
        field: String,
        value: MacroValue,
    },
    Host {
        class: String,
        method: String,
        args: Vec<MacroValue>,
    },
    /// A file given a position id, with the text positions in it were read from.
    Register {
        name: String,
        contents: Option<Arc<str>>,
    },
}

/// The contents of a container as an iteration read them.
trait Contents: Send + Sync {
    fn unchanged(&self) -> bool;
}

struct Snapshot<T> {
    cell: Shared<T>,
    seen: Arc<T>,
}

impl<T: Send + Sync + 'static> Contents for Snapshot<T> {
    /// A write while a snapshot is held copies the contents, so the container
    /// holding the very contents that were read means nothing wrote to it.
    fn unchanged(&self) -> bool {
        Arc::ptr_eq(&self.cell.peek(), &self.seen)
    }
}

enum Read {
    Contents(Box<dyn Contents>),
    Variable {
        binding: VariableBinding,
        seen: MacroValue,
    },
    Static {
        key: String,
        seen: Option<MacroValue>,
    },
    MapKey {
        map: Shared<MapEntries>,
        probe: Probe,
        key: MacroValue,
        answer: MacroValue,
    },
}

/// One iteration's reads and writes.
pub(crate) struct Tx {
    reads: Vec<Read>,
    ops: Vec<Op>,
    /// Containers and variables already recorded, by address.
    seen: FxHashSet<usize>,
    /// Containers with writes waiting, by address, and for a map the keys set.
    pending: FxHashMap<usize, Vec<(MacroValue, MacroValue)>>,
    /// Point reads of each map recorded so far.
    probes: FxHashMap<usize, usize>,
    /// Static variables already recorded.
    statics: FxHashSet<String>,
    registry: Option<Arc<ClassRegistry>>,
    /// The file writes made when the first file was read.
    files: Option<usize>,
    /// How many files the sequential run would have given a position id before
    /// this iteration.
    files_before: usize,
    /// The files this iteration gave a position id, with the ids it guessed.
    new_files: Vec<(String, u32)>,
}

impl Tx {
    fn new(registry: Option<Arc<ClassRegistry>>, files_before: usize) -> Self {
        Self {
            reads: Vec::new(),
            ops: Vec::new(),
            seen: FxHashSet::default(),
            pending: FxHashMap::default(),
            probes: FxHashMap::default(),
            statics: FxHashSet::default(),
            registry,
            files: None,
            files_before,
            new_files: Vec::new(),
        }
    }

    /// Whether everything the iteration read still reads the same.
    pub(crate) fn valid(&self) -> bool {
        self.stale().is_none()
    }

    /// What the first read that no longer holds was of, if one does not.
    pub(crate) fn stale(&self) -> Option<&'static str> {
        if let Some(writes) = self.files
            && FILE_WRITES.load(Ordering::Relaxed) != writes
        {
            return Some("a file was written");
        }
        // The ids guessed for new files are the ones the sequential run hands
        // out: the files are still new and the table is as long as guessed.
        let first = super::context_api::named_files_len();
        for (next, (name, id)) in (first..).zip(&self.new_files) {
            if super::context_api::known_file_id(name).is_some()
                || super::errors::NAMED_FILE_ID + next as u32 != *id
            {
                return Some("a guessed file id");
            }
        }
        self.reads.iter().find_map(|read| match read {
            Read::Contents(contents) => (!contents.unchanged()).then_some("a container"),
            Read::Variable { binding, seen } => {
                let now = binding.lock().expect("macro variable lock poisoned");
                (!seen.same_observation(&now)).then_some("a variable")
            }
            Read::Static { key, seen } => {
                let now = self
                    .registry
                    .as_ref()
                    .and_then(|registry| registry.static_value(key));
                let same = match (seen, &now) {
                    (None, None) => true,
                    (Some(seen), Some(now)) => seen.same_observation(now),
                    _ => false,
                };
                (!same).then_some("a static")
            }
            Read::MapKey {
                map,
                probe,
                key,
                answer,
            } => (!answer.same_observation(&probe.answer(&map.peek(), key))).then_some("a map key"),
        })
    }

    /// The writes, in the order the iteration made them.
    pub(crate) fn into_ops(self) -> Vec<Op> {
        self.ops
    }
}

thread_local! {
    static TX: RefCell<Option<Tx>> = const { RefCell::new(None) };
}

/// Starts recording on this thread, in an iteration the sequential run
/// reaches with `files_before` files having position ids.
pub(crate) fn install(registry: Option<Arc<ClassRegistry>>, files_before: usize) {
    TX.set(Some(Tx::new(registry, files_before)));
}

/// The recording of the iteration that just ran.
pub(crate) fn take() -> Option<Tx> {
    TX.take()
}

/// Whether this thread is recording an iteration.
pub(crate) fn recording() -> bool {
    TX.with_borrow(Option::is_some)
}

/// Stops recording on this thread.
pub(crate) fn clear() {
    TX.set(None);
}

fn with_tx<R>(record: impl FnOnce(&mut Tx) -> R) -> Option<R> {
    TX.with_borrow_mut(|tx| tx.as_mut().map(record))
}

/// Records that the iteration read the container `cell`, which held `seen`.
pub(crate) fn note_contents<T: Send + Sync + 'static>(cell: &Shared<T>, seen: &Arc<T>) {
    with_tx(|tx| {
        let address = cell.address();
        if tx.pending.contains_key(&address) {
            // It would read its own writes, which are not applied yet.
            super::parallel::abort();
            return;
        }
        if tx.seen.insert(address) {
            tx.reads.push(Read::Contents(Box::new(Snapshot {
                cell: cell.clone(),
                seen: Arc::clone(seen),
            })));
        }
    });
}

/// Records that the iteration read the variable `binding`, which held `seen`.
pub(crate) fn note_variable(binding: &VariableBinding, seen: &MacroValue) {
    with_tx(|tx| {
        if tx.seen.insert(Arc::as_ptr(binding) as usize) {
            tx.reads.push(Read::Variable {
                binding: Arc::clone(binding),
                seen: seen.clone(),
            });
        }
    });
}

/// Records that the iteration read the static variable `key`.
pub(crate) fn note_static(key: &str, seen: &Option<MacroValue>) {
    with_tx(|tx| {
        if !tx.statics.contains(key) {
            tx.statics.insert(key.to_string());
            tx.reads.push(Read::Static {
                key: key.to_string(),
                seen: seen.clone(),
            });
        }
    });
}

/// Records that the iteration read a file.
pub(crate) fn note_file_read() {
    with_tx(|tx| {
        if tx.files.is_none() {
            tx.files = Some(FILE_WRITES.load(Ordering::Relaxed));
        }
    });
}

/// The answer to asking the map `map` about `key`, when the iteration may
/// answer it itself: it is a map the iteration did not create.
pub(crate) fn map_probe(
    map: &Shared<MapEntries>,
    probe: Probe,
    key: &MacroValue,
) -> Option<MacroValue> {
    if !running() || !map.foreign() {
        return None;
    }
    with_tx(|tx| {
        let address = map.address();
        if let Some(sets) = tx.pending.get(&address)
            && let Some((_, value)) = sets.iter().rev().find(|(set, _)| set.map_key_eq(key))
        {
            return match probe {
                Probe::Exists => MacroValue::Bool(true),
                Probe::Get => value.clone(),
            };
        }
        let contents = map.peek();
        let answer = probe.answer(&contents, key);
        let covered = tx.seen.contains(&address);
        if !covered {
            let count = tx.probes.entry(address).or_default();
            *count += 1;
            if *count > MAP_PROBES {
                tx.seen.insert(address);
                tx.reads.push(Read::Contents(Box::new(Snapshot {
                    cell: map.clone(),
                    seen: contents,
                })));
            } else {
                tx.reads.push(Read::MapKey {
                    map: map.clone(),
                    probe,
                    key: key.clone(),
                    answer: answer.clone(),
                });
            }
        }
        answer
    })
}

/// Leaves `values` to be pushed onto `array` at commit, when the iteration
/// did not create it. The caller must not need the new length.
pub(crate) fn defer_push(array: &Shared<Vec<MacroValue>>, values: Vec<MacroValue>) -> bool {
    if !running() || !array.foreign() {
        return false;
    }
    with_tx(|tx| {
        tx.pending.entry(array.address()).or_default();
        tx.ops.push(Op::Push {
            array: array.clone(),
            values,
        });
    })
    .is_some()
}

/// Leaves a `set` on `map` to commit, when the iteration did not create it.
pub(crate) fn defer_map_set(
    map: &Shared<MapEntries>,
    key: &MacroValue,
    value: &MacroValue,
) -> bool {
    if !running() || !map.foreign() {
        return false;
    }
    with_tx(|tx| {
        tx.pending
            .entry(map.address())
            .or_default()
            .push((key.clone(), value.clone()));
        tx.ops.push(Op::MapSet {
            map: map.clone(),
            key: key.clone(),
            value: value.clone(),
        });
    })
    .is_some()
}

/// Leaves setting `field` of `object` to commit, when the iteration did not
/// create the object.
pub(crate) fn defer_field_set(
    object: &Shared<ObjectFields>,
    field: &str,
    value: &MacroValue,
) -> bool {
    if !running() || !object.foreign() {
        return false;
    }
    with_tx(|tx| {
        tx.pending.entry(object.address()).or_default();
        tx.ops.push(Op::SetField {
            object: object.clone(),
            field: field.to_string(),
            value: value.clone(),
        });
    })
    .is_some()
}

/// Leaves a host call to commit.
pub(crate) fn defer_host(class: &str, method: &str, args: &[MacroValue]) -> bool {
    if !running() || !deferrable(class, method) {
        return false;
    }
    with_tx(|tx| {
        tx.ops.push(Op::Host {
            class: class.to_string(),
            method: method.to_string(),
            args: args.to_vec(),
        });
    })
    .is_some()
}

/// The file a speculation made up for the position id `file_id`, if it did.
pub(crate) fn tentative_file(file_id: u32) -> Option<(String, Option<Arc<str>>)> {
    TX.with_borrow(|tx| {
        tx.as_ref()?
            .new_files
            .iter()
            .find(|(_, id)| *id == file_id)
            .map(|(name, _)| (name.clone(), None))
    })
}

/// `Context.makePosition` for an iteration: the position the sequential run
/// would make, with the file's id guessed from how many files it will have
/// named by then. None when the iteration cannot make it.
pub(crate) fn make_position(info: &MacroValue) -> Option<MacroValue> {
    if !recording() {
        return None;
    }
    let MacroValue::Object(object) = info else {
        return None;
    };
    let field = |name: &str| object.read().get(name).cloned();
    let character = |name: &str| field(name).and_then(|value| value.as_int()).unwrap_or(0) as u32;
    let (min, max) = (character("min"), character("max"));
    let MacroValue::String(name) = super::ast_bridge::unwrap_expr_value(&field("file")?) else {
        return None;
    };
    let id = with_tx(|tx| {
        if let Some(id) = super::context_api::known_file_id(&name) {
            return id;
        }
        if let Some((_, id)) = tx.new_files.iter().find(|(known, _)| **known == *name) {
            return *id;
        }
        let id = super::errors::NAMED_FILE_ID + (tx.files_before + tx.new_files.len()) as u32;
        tx.new_files.push((name.to_string(), id));
        let contents = std::fs::read_to_string(&*name).ok().map(Arc::from);
        tx.ops.push(Op::Register {
            name: name.to_string(),
            contents,
        });
        id
    })?;
    note_file_read();
    let text = super::context_api::named_file(id)
        .and_then(|(_, contents)| contents)
        .or_else(|| tentative_text(&name))
        .or_else(|| std::fs::read_to_string(&*name).ok().map(Arc::from));
    let offset = |character| {
        text.as_deref().map_or(character, |text| {
            super::context_api::text_byte_offset(text, character)
        })
    };
    Some(MacroValue::Position(crate::tast::SourceLocation::new(
        id,
        0,
        offset(max),
        offset(min),
    )))
}

/// The text read for a file this iteration gave a position id.
fn tentative_text(name: &str) -> Option<Arc<str>> {
    TX.with_borrow(|tx| {
        tx.as_ref()?.ops.iter().find_map(|op| match op {
            Op::Register {
                name: registered,
                contents,
            } if registered == name => contents.clone(),
            _ => None,
        })
    })
}
