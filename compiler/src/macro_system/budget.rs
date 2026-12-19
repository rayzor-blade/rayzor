//! A time budget for macro evaluation on the current thread, so a macro that
//! never finishes fails with an error instead of stalling its compile.

use std::cell::Cell;
use std::time::{Duration, Instant};

thread_local! {
    static DEADLINE: Cell<Option<Instant>> = const { Cell::new(None) };
    static TICKS: Cell<u32> = const { Cell::new(0) };
    static ALLOWANCE: Cell<Option<Duration>> = const { Cell::new(None) };
    static IN_MACRO: Cell<bool> = const { Cell::new(false) };
    static PREVIEW: Cell<bool> = const { Cell::new(false) };
    static ABANDON_AT: Cell<Option<Instant>> = const { Cell::new(None) };
}

/// A suspended compiler task's macro allowance; paused time is not execution.
#[derive(Default)]
pub struct State {
    remaining: Option<Duration>,
    allowance: Option<Duration>,
    active: bool,
    ticks: u32,
    preview: bool,
    abandon_at: Option<Instant>,
}

/// When this thread's budget runs out, if it has one.
pub fn deadline() -> Option<Instant> {
    DEADLINE.with(Cell::get)
}

/// Gives this thread the budget `deadline` ends.
pub fn adopt(deadline: Option<Instant>) {
    DEADLINE.set(deadline);
}

/// Exchanges the current thread's budget with a task's saved state.
pub fn replace_state(state: State) -> State {
    let now = Instant::now();
    State {
        remaining: DEADLINE
            .replace(state.remaining.map(|remaining| now + remaining))
            .map(|deadline| deadline.saturating_duration_since(now)),
        allowance: ALLOWANCE.replace(state.allowance),
        active: IN_MACRO.replace(state.active),
        ticks: TICKS.replace(state.ticks),
        preview: PREVIEW.replace(state.preview),
        abandon_at: ABANDON_AT.replace(state.abandon_at),
    }
}

/// The unwind payload that ends a pass which ran past its limit.
pub struct Abandoned;

/// Restores the previous limit when dropped.
pub struct Abandon(Option<Instant>);

impl Drop for Abandon {
    fn drop(&mut self) {
        ABANDON_AT.set(self.0);
    }
}

/// Ends this thread's pass with an `Abandoned` unwind at the first check after
/// `limit`, for a provisional pass whose result is worth little once it is late.
pub fn abandon_after(limit: Duration) -> Abandon {
    Abandon(ABANDON_AT.replace(Some(Instant::now() + limit)))
}

/// Unwinds with `Abandoned` when the pass has run past its limit.
pub fn abandon_if_late() {
    if let Some(at) = ABANDON_AT.get()
        && Instant::now() >= at
    {
        std::panic::resume_unwind(Box::new(Abandoned));
    }
}

pub struct Preview {
    _budget: Budget,
    previous: bool,
}

impl Drop for Preview {
    fn drop(&mut self) {
        PREVIEW.set(self.previous);
    }
}

/// Provisional inference defers long macros and external effects to full typing.
pub fn preview() -> Preview {
    Preview {
        _budget: limit(Some(Duration::from_millis(100))),
        previous: PREVIEW.replace(true),
    }
}

pub fn previewing() -> bool {
    PREVIEW.get()
}

pub fn require_effects(location: crate::tast::SourceLocation) -> Result<(), super::MacroError> {
    if previewing() {
        Err(super::MacroError::PreviewPending { location })
    } else {
        EFFECTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }
}

static EFFECTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How many external effects macros have been allowed to have, which a
/// lookup of the file system outlasts only while it is unchanged.
pub fn effects_allowed() -> u64 {
    EFFECTS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Restores the previous budget when dropped.
pub struct Budget(Option<Instant>, Option<Duration>);

impl Drop for Budget {
    fn drop(&mut self) {
        DEADLINE.with(|d| d.set(self.0));
        ALLOWANCE.with(|allowance| allowance.set(self.1));
    }
}

/// Configure the evaluation allowance on this thread; `None` lifts the limit.
pub fn limit(budget: Option<Duration>) -> Budget {
    let previous = DEADLINE.with(|d| d.replace(budget.map(|b| Instant::now() + b)));
    let allowance = ALLOWANCE.with(|allowance| allowance.replace(budget));
    Budget(previous, allowance)
}

pub struct Invocation(Option<Option<Instant>>);

impl Drop for Invocation {
    fn drop(&mut self) {
        if let Some(previous) = self.0 {
            DEADLINE.with(|deadline| deadline.set(previous));
            IN_MACRO.with(|active| active.set(false));
        }
    }
}

/// Each top-level macro gets the configured allowance; nested work shares it.
/// Every entry that starts macro evaluation takes one, so earlier work in the
/// same pass does not count against the macro.
pub fn invocation() -> Invocation {
    if IN_MACRO.with(|active| active.replace(true)) {
        return Invocation(None);
    }
    let deadline =
        ALLOWANCE.with(|allowance| allowance.get().map(|duration| Instant::now() + duration));
    Invocation(Some(DEADLINE.with(|current| current.replace(deadline))))
}

/// Whether the budget has run out. Cheap enough for every loop iteration and
/// call: the clock is read once per 1024 checks.
pub fn exhausted() -> bool {
    if super::parallel::aborted() {
        return true;
    }
    crate::cooperative::checkpoint();
    let tick = TICKS.with(|t| {
        let n = t.get().wrapping_add(1);
        t.set(n);
        n
    });
    if tick % 1024 != 0 {
        return false;
    }
    abandon_if_late();
    DEADLINE
        .with(Cell::get)
        .is_some_and(|deadline| Instant::now() >= deadline)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preview_policy_is_scoped_and_follows_its_suspended_task() {
        assert!(!previewing());
        {
            let _preview = preview();
            assert!(previewing());
            let suspended = replace_state(State::default());
            assert!(!previewing());
            let _ = replace_state(suspended);
            assert!(previewing());
        }
        assert!(!previewing());
        assert!(ALLOWANCE.get().is_none());
    }

    #[test]
    fn a_late_pass_unwinds_and_the_limit_follows_its_suspended_task() {
        let late = abandon_after(Duration::ZERO);
        let caught = std::panic::catch_unwind(abandon_if_late).expect_err("late");
        assert!(caught.is::<Abandoned>());
        let suspended = replace_state(State::default());
        abandon_if_late();
        let _ = replace_state(suspended);
        assert!(std::panic::catch_unwind(abandon_if_late).is_err());
        drop(late);
        abandon_if_late();
    }

    #[test]
    fn suspended_tasks_keep_separate_allowances_and_invocation_state() {
        let _budget = limit(Some(Duration::from_secs(30)));
        let _call = invocation();
        TICKS.set(17);
        let suspended = replace_state(State::default());
        assert!(!IN_MACRO.get());
        assert_eq!(ALLOWANCE.get(), None);
        {
            let _other = limit(Some(Duration::from_secs(2)));
            let _other_call = invocation();
            assert_eq!(ALLOWANCE.get(), Some(Duration::from_secs(2)));
        }
        let empty = replace_state(suspended);
        assert!(!empty.active);
        assert!(IN_MACRO.get());
        assert_eq!(ALLOWANCE.get(), Some(Duration::from_secs(30)));
        assert_eq!(TICKS.get(), 17);
        assert!(DEADLINE.get().unwrap() > Instant::now() + Duration::from_secs(29));
    }

    #[test]
    fn a_spent_budget_is_reported_and_lifted_by_the_guard() {
        assert!(!(0..5000).any(|_| exhausted()));
        {
            let _b = limit(Some(Duration::ZERO));
            assert!((0..5000).any(|_| exhausted()));
        }
        assert!(!(0..5000).any(|_| exhausted()));
    }

    #[test]
    fn invocation_excludes_prior_indexing_and_keeps_the_nested_deadline() {
        let _budget = limit(Some(Duration::from_secs(30)));
        let spent = Instant::now() - Duration::from_secs(1);
        DEADLINE.with(|deadline| deadline.set(Some(spent)));
        {
            let _call = invocation();
            assert!(!(0..5000).any(|_| exhausted()));
            DEADLINE.with(|deadline| deadline.set(Some(spent)));
            let _nested = invocation();
            assert!((0..5000).any(|_| exhausted()));
        }
        assert!((0..5000).any(|_| exhausted()));
    }
}
