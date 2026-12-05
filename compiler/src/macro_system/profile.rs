//! Own time of each Haxe function the macro interpreter runs.
//! Set `RAYZOR_MACRO_PROFILE` to collect it; it costs nothing otherwise.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::OnceLock;
use std::time::Instant;

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("RAYZOR_MACRO_PROFILE").is_some())
}

struct Frame {
    name: String,
    start: Instant,
    children: f64,
}

thread_local! {
    static STACK: RefCell<Vec<Frame>> = const { RefCell::new(Vec::new()) };
    static TOTALS: RefCell<HashMap<String, (f64, u64)>> = RefCell::new(HashMap::new());
}

/// Held for the length of one call.
pub struct Scope;

pub fn enter(name: &str) -> Option<Scope> {
    if !enabled() {
        return None;
    }
    STACK.with(|stack| {
        stack.borrow_mut().push(Frame {
            name: name.to_string(),
            start: Instant::now(),
            children: 0.0,
        })
    });
    Some(Scope)
}

impl Drop for Scope {
    fn drop(&mut self) {
        STACK.with(|stack| {
            let mut stack = stack.borrow_mut();
            let Some(frame) = stack.pop() else { return };
            let total = frame.start.elapsed().as_secs_f64();
            if let Some(parent) = stack.last_mut() {
                parent.children += total;
            }
            TOTALS.with(|totals| {
                let mut totals = totals.borrow_mut();
                let entry = totals.entry(frame.name).or_default();
                entry.0 += total - frame.children;
                entry.1 += 1;
            });
        });
    }
}

/// The `limit` functions with the most own time since the last report, as lines.
pub fn take_report(limit: usize) -> Option<String> {
    if !enabled() {
        return None;
    }
    let mut rows: Vec<(String, f64, u64)> = TOTALS.with(|totals| {
        totals
            .borrow_mut()
            .drain()
            .map(|(name, (seconds, calls))| (name, seconds, calls))
            .collect()
    });
    rows.sort_by(|a, b| b.1.total_cmp(&a.1));
    let all: f64 = rows.iter().map(|row| row.1).sum();
    let mut out = format!("macro-profile: {all:.3} s in {} functions\n", rows.len());
    for (name, seconds, calls) in rows.into_iter().take(limit) {
        out.push_str(&format!(
            "macro-profile: {seconds:8.3} s {calls:9} calls {name}\n"
        ));
    }
    Some(out)
}
