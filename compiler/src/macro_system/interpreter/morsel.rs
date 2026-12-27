//! A `for` loop whose iterations run on worker threads.
//!
//! The calling thread runs the first few iterations itself and times them. If
//! the rest is worth distributing, workers take the iterations in order, up to
//! a window ahead of the commit point, and run each as a recording speculation
//! (see `transaction.rs`). The calling thread commits them strictly in order:
//! an iteration whose reads still hold has its writes applied, and any other
//! is run by the calling thread, which is what the sequential run does.

use super::*;
use crate::macro_system::environment::VariableBinding;
use crate::macro_system::transaction::{self, Op, Tx};
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::Duration;

/// Iterations run on the calling thread before the rest are judged worth sharing.
const PROBE: usize = 4;

/// Failed commits tolerated before a loop is left to the calling thread.
const GIVE_UP: usize = 16;

/// What a worker made of one iteration.
enum Outcome {
    /// It ran to its end, or to a `break` when `breaks`.
    Done { breaks: bool, tx: Tx },
    /// It tried something it may not do.
    Declined,
}

/// What the committer found for an iteration.
enum Found {
    Outcome(Outcome),
    /// No worker has started it; the committer runs it.
    Unstarted,
}

struct Iteration {
    claimed: AtomicBool,
    result: Mutex<Option<Outcome>>,
}

/// The iterations of one loop from `first` on, shared by the workers and the
/// calling thread.
struct Loop {
    first: usize,
    total: usize,
    window: usize,
    next: AtomicUsize,
    committed: AtomicUsize,
    /// How far the files given position ids are from what the first
    /// iterations suggested, as of the last iteration committed.
    drift: AtomicIsize,
    stop: AtomicBool,
    iterations: Vec<Iteration>,
    signal: (Mutex<()>, Condvar),
}

struct Finishing<'a>(&'a Loop);

impl Drop for Finishing<'_> {
    fn drop(&mut self) {
        self.0.finish();
    }
}

impl Loop {
    fn new(first: usize, total: usize, window: usize) -> Self {
        Self {
            first,
            total,
            window,
            next: AtomicUsize::new(first),
            committed: AtomicUsize::new(first),
            drift: AtomicIsize::new(0),
            stop: AtomicBool::new(false),
            iterations: (first..total)
                .map(|_| Iteration {
                    claimed: AtomicBool::new(false),
                    result: Mutex::new(None),
                })
                .collect(),
            signal: (Mutex::new(()), Condvar::new()),
        }
    }

    fn iteration(&self, index: usize) -> &Iteration {
        &self.iterations[index - self.first]
    }

    fn stopped(&self) -> bool {
        self.stop.load(Ordering::Acquire)
    }

    fn finish(&self) {
        self.stop.store(true, Ordering::Release);
        self.signal.1.notify_all();
    }

    /// Stops the workers when dropped, on an unwind out of the committer too.
    fn finishing(&self) -> Finishing<'_> {
        Finishing(self)
    }

    /// Waits until a worker may start `index`: the commit point is close
    /// enough. False once the loop has ended.
    fn admitted(&self, index: usize) -> bool {
        let (lock, wake) = &self.signal;
        let mut guard = lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        while !self.stopped() && index >= self.committed.load(Ordering::Acquire) + self.window {
            guard = wake
                .wait_timeout(guard, Duration::from_millis(1))
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .0;
        }
        !self.stopped()
    }

    /// Takes the right to run `index`; false when someone else has it.
    fn claim(&self, index: usize) -> bool {
        self.iteration(index)
            .claimed
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }

    fn publish(&self, index: usize, outcome: Outcome) {
        *self
            .iteration(index)
            .result
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(outcome);
        let _guard = self
            .signal
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.signal.1.notify_all();
    }

    /// The outcome of `index` once a worker has one, or the right to run it.
    fn find(&self, index: usize) -> Found {
        let iteration = self.iteration(index);
        loop {
            let ready = iteration
                .result
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take();
            if let Some(outcome) = ready {
                return Found::Outcome(outcome);
            }
            if self.claim(index) {
                return Found::Unstarted;
            }
            let (lock, wake) = &self.signal;
            let guard = lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let _ = wake.wait_timeout(guard, Duration::from_millis(1));
        }
    }

    fn committed(&self, next: usize) {
        self.committed.store(next, Ordering::Release);
        let _guard = self
            .signal
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.signal.1.notify_all();
    }
}

impl MacroInterpreter {
    /// Evaluates `expr` where its value is discarded, which lets a worker
    /// leave an `array.push(..)` there to its committer.
    pub(super) fn eval_stmt(&mut self, expr: &Expr) -> Result<MacroValue, MacroError> {
        if !self.speculating_loop {
            return self.eval_expr(expr);
        }
        match &expr.kind {
            ExprKind::Block(elements) => self.eval_block_with(elements, true),
            ExprKind::If {
                cond,
                then_branch,
                else_branch,
            } => {
                if self.eval_expr(cond)?.is_truthy() {
                    self.eval_stmt(then_branch)
                } else if let Some(else_branch) = else_branch {
                    self.eval_stmt(else_branch)
                } else {
                    Ok(MacroValue::Null)
                }
            }
            ExprKind::Call { expr: callee, .. } => {
                self.statement_callee = callee.as_ref() as *const Expr as usize;
                self.eval_expr(expr)
            }
            _ => self.eval_expr(expr),
        }
    }

    /// One iteration, run here: whether it ended the loop.
    fn run_iteration(
        &mut self,
        var: &str,
        item: MacroValue,
        body: &Expr,
    ) -> Result<bool, MacroError> {
        self.env.define(var, item);
        match self.eval_stmt(body) {
            Ok(_) | Err(MacroError::Continue) => Ok(false),
            Err(MacroError::Break) => Ok(true),
            Err(error) => Err(error),
        }
    }

    /// The iterations of a loop over `array` from `start` on, run here with
    /// the array read as the loop advances.
    pub(super) fn run_array_loop(
        &mut self,
        array: &Shared<Vec<MacroValue>>,
        start: usize,
        var: &str,
        body: &Expr,
        location: SourceLocation,
    ) -> Result<(), MacroError> {
        let mut index = start;
        loop {
            if super::super::budget::exhausted() {
                return Err(MacroError::TimeBudgetExceeded { location });
            }
            let Some(item) = array.read().get(index).cloned() else {
                return Ok(());
            };
            index += 1;
            if self.run_iteration(var, item, body)? {
                return Ok(());
            }
        }
    }

    /// Runs the iterations of a loop over `array` on worker threads where that
    /// pays. `Ok(Some(index))` leaves the loop from `index` on to the caller.
    pub(super) fn parallel_array_loop(
        &mut self,
        array: &Shared<Vec<MacroValue>>,
        var: &str,
        body: &Expr,
        location: SourceLocation,
    ) -> Result<Option<usize>, MacroError> {
        let policy = self.parallel;
        if array.read().len() < policy.minimum.max(PROBE + 1) {
            return Ok(Some(0));
        }
        let started = std::time::Instant::now();
        // How many files an iteration gives position ids, judged from the last
        // of the iterations run here.
        let mut files_before_last = 0;
        for index in 0..PROBE {
            let Some(item) = array.read().get(index).cloned() else {
                return Ok(Some(index));
            };
            files_before_last = super::super::context_api::named_files_len();
            if self.run_iteration(var, item, body)? {
                return Ok(None);
            }
        }
        let files_after_probe = super::super::context_api::named_files_len();
        let files_per_iteration = files_after_probe - files_before_last;
        let snapshot = array.read();
        let total = snapshot.len();
        let per_iteration = started.elapsed() / PROBE as u32;
        if total <= PROBE || per_iteration.saturating_mul((total - PROBE) as u32) < policy.worth {
            return Ok(Some(PROBE));
        }
        let outer: Vec<(String, VariableBinding)> = self
            .env
            .visible_bindings()
            .into_iter()
            .filter(|(name, _)| name != var)
            .collect();
        let seed = self.seed();
        let registry = self.class_registry.clone();
        let region = Loop::new(PROBE, total, policy.threads * 4);
        let _running = transaction::Region::enter();
        let items = snapshot.as_slice();
        let mut result: Result<Option<usize>, MacroError> = Ok(None);
        let mut valid = 0usize;
        let mut invalid = 0usize;
        let mut tally = [0usize; 3];
        std::thread::scope(|scope| {
            // The scope waits for the workers, which wait for the loop to end.
            let _finishing = region.finishing();
            for _ in 0..policy.threads {
                let _ = std::thread::Builder::new()
                    .stack_size(WORKER_STACK)
                    .spawn_scoped(scope, || {
                        let mut worker = seed.interpreter();
                        worker.speculating_loop = true;
                        loop {
                            if region.stopped() {
                                break;
                            }
                            let index = region.next.fetch_add(1, Ordering::Relaxed);
                            if index >= total || !region.admitted(index) {
                                break;
                            }
                            if !region.claim(index) {
                                continue;
                            }
                            let files_before = (files_after_probe
                                + (index - PROBE) * files_per_iteration)
                                .saturating_add_signed(region.drift.load(Ordering::Relaxed));
                            let outcome = worker.speculate_iteration(
                                var,
                                &outer,
                                &items[index],
                                body,
                                &registry,
                                files_before,
                            );
                            if matches!(outcome, Outcome::Declined) {
                                worker = seed.interpreter();
                                worker.speculating_loop = true;
                            }
                            region.publish(index, outcome);
                        }
                    });
            }
            let mut index = PROBE;
            result = loop {
                if index >= total {
                    break Ok(None);
                }
                if super::super::budget::exhausted() {
                    break Err(MacroError::TimeBudgetExceeded { location });
                }
                // The array must still be as the workers took it, or they
                // were not given the iterations the loop would have run.
                if !Arc::ptr_eq(&array.peek(), &snapshot) {
                    break Ok(Some(index));
                }
                let found = region.find(index);
                let committed = match found {
                    Found::Outcome(Outcome::Done { breaks, tx }) if tx.valid() => {
                        match self.apply(tx.into_ops(), location) {
                            Ok(()) => {
                                valid += 1;
                                Ok(breaks)
                            }
                            Err(error) => Err(error),
                        }
                    }
                    other => {
                        match &other {
                            Found::Outcome(Outcome::Done { tx, .. }) => {
                                invalid += 1;
                                tally[0] += 1;
                                if super::super::parallel::tracing() {
                                    super::super::parallel::note_reason(format!(
                                        "stale: {}",
                                        tx.stale().unwrap_or("nothing")
                                    ));
                                }
                            }
                            Found::Outcome(Outcome::Declined) => {
                                invalid += 1;
                                tally[1] += 1;
                            }
                            Found::Unstarted => tally[2] += 1,
                        }
                        self.run_iteration(var, items[index].clone(), body)
                    }
                };
                match committed {
                    Ok(true) => break Ok(None),
                    Ok(false) => {}
                    Err(error) => break Err(error),
                }
                index += 1;
                // The next iteration is reached with as many files named as are now.
                region.drift.store(
                    super::super::context_api::named_files_len() as isize
                        - (files_after_probe + (index - PROBE) * files_per_iteration) as isize,
                    Ordering::Relaxed,
                );
                region.committed(index);
                if invalid >= GIVE_UP && invalid > valid {
                    break Ok(Some(index));
                }
            };
        });
        super::super::parallel::record(total - PROBE, valid);
        if super::super::parallel::tracing() {
            let file = super::super::context_api::named_file(location.file_id)
                .map_or_else(|| format!("file {}", location.file_id), |(name, _)| name);
            super::super::parallel::note_reason(format!(
                "loop at {file} offset {}: {} iterations; {} committed, {} stale, {} declined, {} run here without a worker",
                location.byte_offset,
                total - PROBE,
                valid,
                tally[0],
                tally[1],
                tally[2]
            ));
        }
        result
    }

    /// Runs one iteration as a speculation that records what it reads and the
    /// writes it leaves to the committer.
    fn speculate_iteration(
        &mut self,
        var: &str,
        outer: &[(String, VariableBinding)],
        item: &MacroValue,
        body: &Expr,
        registry: &Option<Arc<ClassRegistry>>,
        files_before: usize,
    ) -> Outcome {
        let speculation = super::super::parallel::begin_recording(registry.clone(), files_before);
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            self.env = Environment::new();
            self.call_frames.clear();
            for (name, binding) in outer {
                let seen = binding
                    .lock()
                    .expect("macro variable lock poisoned")
                    .clone();
                transaction::note_variable(binding, &seen);
                self.env.define_foreign(name, seen);
            }
            self.env.push_scope();
            self.env.define(var, item.clone());
            self.eval_stmt(body)
        }));
        let completed = match ran {
            Ok(Ok(_) | Err(MacroError::Continue)) => Some(false),
            Ok(Err(MacroError::Break)) => Some(true),
            _ => None,
        };
        let tx = transaction::take();
        let aborted = speculation.aborted();
        drop(speculation);
        match (completed, tx) {
            (Some(breaks), Some(tx)) if !aborted => Outcome::Done { breaks, tx },
            _ => Outcome::Declined,
        }
    }

    /// Applies the writes an iteration left to its committer.
    fn apply(&mut self, ops: Vec<Op>, location: SourceLocation) -> Result<(), MacroError> {
        for op in ops {
            match op {
                Op::Push { array, values } => array.write(|held| held.extend(values)),
                Op::MapSet { map, key, value } => {
                    map.write(|entries| MacroValue::insert_map_entry(entries, key, value));
                }
                Op::SetField {
                    object,
                    field,
                    value,
                } => {
                    object.write(|fields| {
                        fields.set(&field, value);
                    });
                }
                Op::Host {
                    class,
                    method,
                    args,
                } => {
                    self.try_intrinsic_static_call(&class, &method, &args, location)?;
                }
                Op::Register { name, contents } => {
                    super::super::context_api::register_named_file(&name, contents);
                }
            }
        }
        Ok(())
    }
}
