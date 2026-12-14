//! Stack machine that runs compiled macro function bodies.
//!
//! Locals are the first stack slots and operands grow above them. Whatever
//! is not control flow, locals or number arithmetic is the interpreter's: the
//! VM calls its functions on values, so both engines share one set of rules.

use super::chunk::Chunk;
use super::insn::{CELL_PLACE, Fast, Insn, MathFn, NO_PLACE, WRITE_BACK};
use crate::macro_system::environment::VariableBinding;
use crate::macro_system::errors::MacroError;
use crate::macro_system::interpreter::MacroInterpreter;
use crate::macro_system::object_fields::FieldCache;
use crate::macro_system::value::{MacroValue, ObjectFields, Shared};
use parser::BinaryOp;
use std::cmp::Ordering;
use std::sync::Arc;

/// An iteration in progress.
pub(crate) enum Iter {
    /// `a...b`, which nothing else references.
    Range {
        next: i64,
        end: i64,
    },
    /// An array, read as the loop advances so elements pushed meanwhile are visited.
    Array {
        array: Shared<Vec<MacroValue>>,
        index: usize,
    },
    /// An object with `hasNext` and `next`.
    Protocol(MacroValue),
    Items(std::vec::IntoIter<MacroValue>),
}

#[derive(Default)]
struct Profile {
    /// Calls and own time per kind of site.
    sites: std::collections::HashMap<String, (u64, std::time::Duration)>,
    /// Sites being timed: when each began, and the time of the sites inside it.
    open: Vec<(std::time::Instant, std::time::Duration)>,
}

thread_local! {
    static PROFILE: std::cell::RefCell<Profile> = std::cell::RefCell::new(Profile::default());
}

fn profiling() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("RAYZOR_MACRO_VM_PROFILE").is_some())
}

pub struct MacroVm {
    stack: Vec<MacroValue>,
    /// The cell of each local that function literals share, by slot.
    cells: Vec<Option<VariableBinding>>,
    iters: Vec<Iter>,
    /// Whether `Math` is the standard class where this run is, once asked.
    math_standard: Option<bool>,
    /// The receiver a method returned, for the `WriteBack` that follows it.
    pending: Option<MacroValue>,
    /// The `this` of the running method.
    this: Option<MacroValue>,
}

impl Default for MacroVm {
    fn default() -> Self {
        Self::new()
    }
}

impl MacroVm {
    pub fn new() -> Self {
        Self {
            stack: Vec::with_capacity(256),
            cells: Vec::new(),
            iters: Vec::new(),
            math_standard: None,
            pending: None,
            this: None,
        }
    }

    /// Starts timing a site when profiling is on.
    #[inline]
    fn started(&self) -> bool {
        profiling() && {
            PROFILE.with(|profile| {
                profile
                    .borrow_mut()
                    .open
                    .push((std::time::Instant::now(), std::time::Duration::ZERO))
            });
            true
        }
    }

    /// Adds the time since `started` to the site `name()` names, less the
    /// time of the sites that ran inside it.
    #[inline]
    fn note(&mut self, started: bool, name: impl FnOnce() -> String) {
        if !started {
            return;
        }
        PROFILE.with(|profile| {
            let mut profile = profile.borrow_mut();
            let Some((begin, inner)) = profile.open.pop() else {
                return;
            };
            let total = begin.elapsed();
            if let Some(outer) = profile.open.last_mut() {
                outer.1 += total;
            }
            let site = profile.sites.entry(name()).or_default();
            site.0 += 1;
            site.1 += total.saturating_sub(inner);
        });
    }

    /// Prints and clears the per-site time, when `RAYZOR_MACRO_VM_PROFILE` is set.
    pub fn profile_report() {
        if !profiling() {
            return;
        }
        PROFILE.with(|profile| {
            let mut profile = profile.borrow_mut();
            let mut sites: Vec<_> = profile.sites.drain().collect();
            sites.sort_by_key(|(_, (_, time))| std::cmp::Reverse(*time));
            for (site, (count, time)) in sites.into_iter().take(30) {
                eprintln!(
                    "macro-vm profile {:>10.2}ms {count:>9} {:>7}ns {site}",
                    time.as_secs_f64() * 1e3,
                    time.as_nanos() / u128::from(count.max(1)),
                );
            }
        });
        let (maps, taken, declined) = crate::macro_system::parallel::counts();
        if maps > 0 {
            eprintln!("macro-vm parallel maps={maps} taken={taken} declined={declined}");
        }
        for (reason, count) in crate::macro_system::parallel::reasons()
            .into_iter()
            .take(20)
        {
            eprintln!("macro-vm parallel reason {count:>7} {reason}");
        }
    }

    #[inline]
    fn pop(&mut self) -> MacroValue {
        self.stack.pop().expect("VM stack underflow")
    }

    /// The cell of the shared local in `slot`.
    fn cell(&self, slot: u16) -> &VariableBinding {
        self.cells[slot as usize]
            .as_ref()
            .expect("a shared local is boxed where it is declared")
    }

    /// Run `chunk` with `args` as its parameters.
    pub(crate) fn execute(
        &mut self,
        host: &mut MacroInterpreter,
        chunk: &Chunk,
        args: Vec<MacroValue>,
        this: Option<MacroValue>,
    ) -> Result<MacroValue, MacroError> {
        self.this = this;
        self.stack.clear();
        self.iters.clear();
        self.math_standard = None;
        self.stack.extend(args);
        self.stack
            .resize(chunk.local_count as usize, MacroValue::Null);
        self.cells.clear();
        if chunk.has_cells {
            self.cells.resize(chunk.local_count as usize, None);
        }
        let result = self.run(host, chunk);
        self.this = None;
        self.cells.clear();
        self.stack.clear();
        self.iters.clear();
        result
    }

    fn run(
        &mut self,
        host: &mut MacroInterpreter,
        chunk: &Chunk,
    ) -> Result<MacroValue, MacroError> {
        let code = &chunk.code[..];
        let mut ip = 0usize;
        let known = chunk.locations.get_or_init(|| {
            (
                host.source_file_name().map(str::to_string),
                chunk
                    .spans
                    .iter()
                    .map(|span| host.location_of(*span))
                    .collect(),
            )
        });
        let same_file = known.0.as_deref() == host.source_file_name();
        macro_rules! location {
            () => {
                if same_file {
                    known.1[ip - 1]
                } else {
                    host.location_of(chunk.spans[ip - 1])
                }
            };
        }
        macro_rules! tick {
            () => {{
                crate::cooperative::checkpoint();
                if crate::macro_system::budget::exhausted() {
                    return Err(MacroError::TimeBudgetExceeded {
                        location: location!(),
                    });
                }
            }};
        }
        // Push the value of `exprs[$index]`, which the interpreter evaluates.
        macro_rules! eval_host {
            ($index:expr) => {{
                tick!();
                let started = self.started();
                let result = host.eval_expr(&chunk.exprs[$index as usize]);
                self.note(started, || {
                    format!(
                        "evalhost.{}",
                        super::chunk::site_name(&chunk.exprs[$index as usize])
                    )
                });
                match result {
                    Ok(value) => self.stack.push(value),
                    Err(MacroError::Return { value }) => {
                        return Ok(value.map(|value| *value).unwrap_or(MacroValue::Null));
                    }
                    Err(error) => return Err(error),
                }
            }};
        }
        // `base.name` on a value that stays where it is.
        macro_rules! field {
            ($base:expr, $name:expr, $length:expr, $cache:expr) => {
                match ($base, $length) {
                    (MacroValue::String(text), true) => {
                        MacroValue::Int(host.vm_string_length(text))
                    }
                    (MacroValue::Array(array), true) => {
                        MacroValue::Int(array.with(Vec::len) as i64)
                    }
                    (base, _) => {
                        let MacroValue::String(field) = &chunk.constants[$name as usize] else {
                            unreachable!("a field name is a string constant")
                        };
                        host.field_of_cached(
                            base,
                            field,
                            &chunk.field_caches[$cache as usize],
                            location!(),
                        )?
                    }
                }
            };
        }
        loop {
            let insn = code[ip];
            ip += 1;
            match insn {
                Insn::Const(index) => self.stack.push(chunk.constants[index as usize].clone()),
                Insn::Null => self.stack.push(MacroValue::Null),
                Insn::True => self.stack.push(MacroValue::Bool(true)),
                Insn::False => self.stack.push(MacroValue::Bool(false)),
                Insn::Int(value) => self.stack.push(MacroValue::Int(value)),
                Insn::Pop => {
                    let value = self.pop();
                    discard(value);
                }
                Insn::Dup => {
                    let top = self.stack.last().expect("VM stack underflow").clone();
                    self.stack.push(top);
                }
                Insn::Load(slot) => {
                    let value = copy_of(&self.stack[slot as usize]);
                    self.stack.push(value);
                }
                Insn::Store(slot) => {
                    let value = self.pop();
                    let old = std::mem::replace(&mut self.stack[slot as usize], value);
                    discard(old);
                }
                Insn::BoxLocal(slot) => {
                    let value = std::mem::replace(&mut self.stack[slot as usize], MacroValue::Null);
                    self.cells[slot as usize] = Some(Arc::new(std::sync::Mutex::new(value)));
                }
                Insn::LoadCell(slot) => {
                    let value = self.cell(slot).lock().expect("variable lock").clone();
                    self.stack.push(value);
                }
                Insn::StoreCell(slot) => {
                    let value = self.pop();
                    let old = std::mem::replace(
                        &mut *self.cell(slot).lock().expect("variable lock"),
                        value,
                    );
                    discard(old);
                }
                Insn::Binary(op) => {
                    let at = self.stack.len() - 2;
                    if let [MacroValue::Int(a), MacroValue::Int(b)] = self.stack[at..] {
                        if let Some(value) = int_binary(op, a, b) {
                            self.stack.pop();
                            self.stack[at] = value;
                            continue;
                        }
                    }
                    let right = self.pop();
                    let left = self.pop();
                    let value = match fast_binary(op, &left, &right) {
                        Some(value) => value,
                        None => host.binary_values(&op, left, right, location!())?,
                    };
                    self.stack.push(value);
                }
                Insn::Compound(op) => {
                    let current = self.pop();
                    let right = self.pop();
                    let value = match fast_binary(op, &current, &right) {
                        Some(value) if !matches!(op, BinaryOp::Eq | BinaryOp::NotEq) => value,
                        _ => host.vm_compound(op, current, right, location!())?,
                    };
                    self.stack.push(value);
                }
                Insn::Unary(op) => {
                    let value = self.pop();
                    let result = match (op, &value) {
                        (parser::UnaryOp::Not, MacroValue::Bool(flag)) => MacroValue::Bool(!flag),
                        (parser::UnaryOp::Neg, MacroValue::Int(number)) => MacroValue::Int(-number),
                        (parser::UnaryOp::Neg, MacroValue::Float(number)) => {
                            MacroValue::Float(-number)
                        }
                        _ => host.vm_unary(&op, &value, location!())?,
                    };
                    self.stack.push(result);
                }
                Insn::LocalInt { op, slot, value } => {
                    let right = i64::from(value);
                    if let MacroValue::Int(left) = self.stack[slot as usize]
                        && let Some(result) = int_binary(op, left, right)
                    {
                        self.stack.push(result);
                        continue;
                    }
                    let left = copy_of(&self.stack[slot as usize]);
                    let right = MacroValue::Int(right);
                    let result = match fast_binary(op, &left, &right) {
                        Some(result) => result,
                        None => host.binary_values(&op, left, right, location!())?,
                    };
                    self.stack.push(result);
                }
                Insn::IncDec {
                    slot,
                    incr,
                    pre,
                    wanted,
                } => {
                    let old = &self.stack[slot as usize];
                    let new = match old {
                        MacroValue::Int(number) => {
                            MacroValue::Int(if incr { number + 1 } else { number - 1 })
                        }
                        MacroValue::Float(number) => {
                            MacroValue::Float(if incr { number + 1.0 } else { number - 1.0 })
                        }
                        other => {
                            return Err(MacroError::TypeError {
                                message: format!(
                                    "cannot {} {}",
                                    if incr { "increment" } else { "decrement" },
                                    other.type_name()
                                ),
                                location: location!(),
                            });
                        }
                    };
                    let result = wanted.then(|| if pre { copy_of(&new) } else { copy_of(old) });
                    let old = std::mem::replace(&mut self.stack[slot as usize], new);
                    discard(old);
                    if let Some(result) = result {
                        self.stack.push(result);
                    }
                }
                Insn::Jump(target) => {
                    if (target as usize) < ip {
                        tick!();
                    }
                    ip = target as usize;
                }
                Insn::JumpIfFalse(target) => {
                    let value = self.pop();
                    let truthy = match value {
                        MacroValue::Bool(flag) => flag,
                        _ => value.is_truthy(),
                    };
                    discard(value);
                    if !truthy {
                        ip = target as usize;
                    }
                }
                Insn::JumpIfTrue(target) => {
                    let value = self.pop();
                    let truthy = match value {
                        MacroValue::Bool(flag) => flag,
                        _ => value.is_truthy(),
                    };
                    discard(value);
                    if truthy {
                        ip = target as usize;
                    }
                }
                Insn::LocalIntJump {
                    op,
                    slot,
                    value,
                    when,
                    target,
                } => {
                    let right = i64::from(value);
                    let truthy = if let MacroValue::Int(left) = self.stack[slot as usize] {
                        int_test(op, left, right)
                    } else {
                        let left = copy_of(&self.stack[slot as usize]);
                        let right = MacroValue::Int(right);
                        let result = match fast_binary(op, &left, &right) {
                            Some(result) => result,
                            None => host.binary_values(&op, left, right, location!())?,
                        };
                        let truthy = match result {
                            MacroValue::Bool(flag) => flag,
                            _ => result.is_truthy(),
                        };
                        discard(result);
                        truthy
                    };
                    if truthy == when {
                        ip = target as usize;
                    }
                }
                Insn::AndShort(target) => {
                    let top = self.stack.last_mut().expect("VM stack underflow");
                    if matches!(top, MacroValue::Bool(_) | MacroValue::Null) && !top.is_truthy() {
                        *top = MacroValue::Bool(false);
                        ip = target as usize;
                    }
                }
                Insn::OrShort(target) => {
                    let top = self.stack.last_mut().expect("VM stack underflow");
                    if matches!(top, MacroValue::Bool(_) | MacroValue::Null) && top.is_truthy() {
                        *top = MacroValue::Bool(true);
                        ip = target as usize;
                    }
                }
                Insn::Return => return Ok(self.pop()),
                Insn::CallValue(nargs) => {
                    tick!();
                    let at = self.stack.len() - nargs as usize;
                    let args = self.stack.split_off(at);
                    let callee = self.pop();
                    let started = self.started();
                    let value = host.call_value(callee, args, location!())?;
                    self.note(started, || "callvalue".to_string());
                    self.stack.push(value);
                }
                Insn::CallMethod {
                    name,
                    nargs,
                    place,
                    fast,
                } => {
                    if fast != Fast::None {
                        let top = self.stack.len();
                        let value = match (fast, &self.stack[top - 2], &self.stack[top - 1]) {
                            (Fast::ArrayPush, MacroValue::Array(array), item) => {
                                let item = item.clone();
                                Some(MacroValue::Int(array.write(|values| {
                                    values.push(item);
                                    values.len() as i64
                                })))
                            }
                            (Fast::CharAt, MacroValue::String(text), index) => {
                                Some(host.vm_char_at(text, index))
                            }
                            (Fast::CharCodeAt, MacroValue::String(text), index) => {
                                Some(host.vm_char_code_at(text, index))
                            }
                            _ => None,
                        };
                        if let Some(value) = value {
                            self.stack.truncate(top - 2);
                            self.stack.push(value);
                            if place == WRITE_BACK {
                                // The receiver is unchanged, so the `WriteBack` has nothing to store.
                                ip += 1;
                            }
                            continue;
                        }
                    }
                    tick!();
                    let at = self.stack.len() - nargs as usize;
                    let args = self.stack.split_off(at);
                    let receiver = self.pop();
                    let MacroValue::String(method) = &chunk.constants[name as usize] else {
                        unreachable!("a method name is a string constant")
                    };
                    let started = self.started();
                    let site = (std::ptr::from_ref(chunk) as usize, ip as u32);
                    let on_null = match (&receiver, chunk.receiver_at(ip as u32 - 1)) {
                        (MacroValue::Null, Some(base)) => {
                            host.vm_inline_on_null(base, method, args.clone(), location!())?
                        }
                        _ => None,
                    };
                    let (value, updated) = match on_null {
                        Some(value) => (value, None),
                        None => host.vm_method(&receiver, method, args, site, location!())?,
                    };
                    self.note(started, || format!("method.{method}"));
                    if let Some(updated) = updated {
                        if place == WRITE_BACK {
                            self.pending = Some(updated);
                        } else if place & CELL_PLACE != 0 && place != NO_PLACE {
                            *self
                                .cell(place & !CELL_PLACE)
                                .lock()
                                .expect("variable lock") = updated;
                        } else if place != NO_PLACE {
                            self.stack[place as usize] = updated;
                        }
                    }
                    self.stack.push(value);
                }
                Insn::CallHost { callee, nargs } => {
                    tick!();
                    let at = self.stack.len() - nargs as usize;
                    let args = self.stack.split_off(at);
                    let started = self.started();
                    let value = host.vm_call_host(
                        &chunk.exprs[callee as usize],
                        args,
                        self.this.as_ref(),
                        location!(),
                    )?;
                    self.note(started, || {
                        format!(
                            "host.{}",
                            super::chunk::site_name(&chunk.exprs[callee as usize])
                        )
                    });
                    self.stack.push(value);
                }
                Insn::WriteBack { expr, scope } => {
                    if let Some(updated) = self.pending.take() {
                        tick!();
                        host.vm_write_back(
                            &chunk.exprs[expr as usize],
                            &chunk.scopes[scope as usize],
                            &mut self.stack,
                            &self.cells,
                            updated,
                            location!(),
                        )?;
                    }
                }
                Insn::EvalHost(index) => eval_host!(index),
                Insn::EvalScoped { expr, scope } => {
                    tick!();
                    let scope = &chunk.scopes[scope as usize];
                    let started = self.started();
                    let result = host.vm_eval_scoped(
                        &chunk.exprs[expr as usize],
                        scope,
                        &mut self.stack,
                        &self.cells,
                        location!(),
                    );
                    self.note(started, || {
                        format!(
                            "scoped.{}",
                            super::chunk::site_name(&chunk.exprs[expr as usize])
                        )
                    });
                    match result {
                        Ok(value) => self.stack.push(value),
                        Err(MacroError::Return { value }) => {
                            return Ok(value.map(|value| *value).unwrap_or(MacroValue::Null));
                        }
                        Err(error) => return Err(error),
                    }
                }
                Insn::HintName { name, skip } => {
                    let MacroValue::String(constructor) = &chunk.constants[name as usize] else {
                        unreachable!("a constructor name is a string constant")
                    };
                    let left = self.stack.last().expect("VM stack underflow");
                    if let Some(value) = host.vm_hinted_constructor(left, constructor) {
                        self.stack.push(value);
                        ip = skip as usize;
                    }
                }
                Insn::GetField {
                    name,
                    length,
                    cache,
                } => {
                    let base = self.pop();
                    let value = field!(&base, name, length, cache);
                    self.stack.push(value);
                }
                Insn::GetLocalField {
                    slot,
                    name,
                    length,
                    cache,
                } => {
                    let value = field!(&self.stack[slot as usize], name, length, cache);
                    self.stack.push(value);
                }
                Insn::SetLocalField { slot, name, cache } => {
                    let value = self.pop();
                    let MacroValue::String(field) = &chunk.constants[name as usize] else {
                        unreachable!("a field name is a string constant")
                    };
                    let cache = &chunk.field_caches[cache as usize];
                    if let Some(value) =
                        write_object_field(&self.stack[slot as usize], field, value, cache)
                    {
                        host.vm_set_field(
                            &mut self.stack[slot as usize],
                            field,
                            value,
                            location!(),
                        )?;
                    }
                }
                Insn::This => {
                    let Some(this) = &self.this else {
                        return Err(MacroError::UndefinedVariable {
                            name: "this".to_string(),
                            location: location!(),
                        });
                    };
                    let this = this.clone();
                    self.stack.push(this);
                }
                Insn::ThisName { name, cache, expr } => {
                    let MacroValue::String(field) = &chunk.constants[name as usize] else {
                        unreachable!("a field name is a string constant")
                    };
                    let found = match &self.this {
                        Some(MacroValue::Object(object)) => object.with(|fields| {
                            fields
                                .get_cached(field, &chunk.field_caches[cache as usize])
                                .map(copy_of)
                        }),
                        _ => None,
                    };
                    match found {
                        Some(value) => self.stack.push(value),
                        None => eval_host!(expr),
                    }
                }
                Insn::SetThisName { name, cache, expr } => {
                    let value = self.pop();
                    let MacroValue::String(field) = &chunk.constants[name as usize] else {
                        unreachable!("a field name is a string constant")
                    };
                    let cache = &chunk.field_caches[cache as usize];
                    let left = match &self.this {
                        Some(MacroValue::Object(object)) => {
                            replace_field(object, field, value, cache)
                        }
                        _ => Some(value),
                    };
                    if let Some(value) = left {
                        host.vm_assign_name(&chunk.exprs[expr as usize], value, location!())?;
                    }
                }
                Insn::IncDecThis {
                    name,
                    cache,
                    expr,
                    incr,
                    pre,
                    wanted,
                } => {
                    let MacroValue::String(field) = &chunk.constants[name as usize] else {
                        unreachable!("a field name is a string constant")
                    };
                    let done = match &self.this {
                        Some(MacroValue::Object(object)) => step_field(
                            object,
                            field,
                            &chunk.field_caches[cache as usize],
                            incr,
                            pre,
                        ),
                        _ => None,
                    };
                    match done {
                        Some(value) if wanted => self.stack.push(value),
                        Some(value) => discard(value),
                        None => {
                            eval_host!(expr);
                            if !wanted {
                                let value = self.pop();
                                discard(value);
                            }
                        }
                    }
                }
                Insn::ThisLength {
                    op,
                    index,
                    text,
                    index_cache,
                    text_cache,
                    skip,
                } => {
                    let (MacroValue::String(index_name), MacroValue::String(text_name)) = (
                        &chunk.constants[index as usize],
                        &chunk.constants[text as usize],
                    ) else {
                        unreachable!("a field name is a string constant")
                    };
                    let decided = match &self.this {
                        Some(MacroValue::Object(object)) => object.with(|fields| {
                            match (
                                fields.get_cached(
                                    index_name,
                                    &chunk.field_caches[index_cache as usize],
                                ),
                                fields.get_cached(
                                    text_name,
                                    &chunk.field_caches[text_cache as usize],
                                ),
                            ) {
                                (Some(MacroValue::Int(at)), Some(MacroValue::String(text))) => {
                                    int_binary(op, *at, host.vm_string_length(text))
                                }
                                _ => None,
                            }
                        }),
                        _ => None,
                    };
                    if let Some(value) = decided {
                        self.stack.push(value);
                        ip = skip as usize;
                    }
                }
                Insn::ThisChar {
                    code,
                    text,
                    index,
                    text_cache,
                    index_cache,
                    skip,
                } => {
                    let (MacroValue::String(text_name), MacroValue::String(index_name)) = (
                        &chunk.constants[text as usize],
                        &chunk.constants[index as usize],
                    ) else {
                        unreachable!("a field name is a string constant")
                    };
                    let found = match &self.this {
                        Some(MacroValue::Object(object)) => object.with(|fields| {
                            match (
                                fields.get_cached(
                                    text_name,
                                    &chunk.field_caches[text_cache as usize],
                                ),
                                fields.get_cached(
                                    index_name,
                                    &chunk.field_caches[index_cache as usize],
                                ),
                            ) {
                                (Some(MacroValue::String(text)), Some(at @ MacroValue::Int(_))) => {
                                    Some(if code {
                                        host.vm_char_code_at(text, at)
                                    } else {
                                        host.vm_char_at(text, at)
                                    })
                                }
                                _ => None,
                            }
                        }),
                        _ => None,
                    };
                    if let Some(value) = found {
                        self.stack.push(value);
                        ip = skip as usize;
                    }
                }
                Insn::SetThisField { name, cache } => {
                    let value = self.pop();
                    let MacroValue::String(field) = &chunk.constants[name as usize] else {
                        unreachable!("a field name is a string constant")
                    };
                    let cache = &chunk.field_caches[cache as usize];
                    let Some(this) = &mut self.this else {
                        return Err(MacroError::UndefinedVariable {
                            name: "this".to_string(),
                            location: location!(),
                        });
                    };
                    if let Some(value) = write_object_field(this, field, value, cache) {
                        host.vm_set_field(this, field, value, location!())?;
                    }
                }
                Insn::Math { func, callee } => {
                    let right = self.pop();
                    let left = self.pop();
                    let standard = *self
                        .math_standard
                        .get_or_insert_with(|| host.vm_class_is_itself("Math"));
                    match (number(&left), number(&right), standard) {
                        (Some(a), Some(b), true) => {
                            self.stack.push(MacroValue::Float(match func {
                                MathFn::Min => a.min(b),
                                MathFn::Max => a.max(b),
                            }))
                        }
                        _ => {
                            tick!();
                            let value = host.call_resolved(
                                &chunk.exprs[callee as usize],
                                None,
                                vec![left, right],
                                location!(),
                            )?;
                            self.stack.push(value);
                        }
                    }
                }
                Insn::GetIndex => {
                    let index = self.pop();
                    let base = self.pop();
                    let value = match (&base, &index) {
                        (MacroValue::Array(array), MacroValue::Int(position)) => array
                            .with(|items| items.get(*position as usize).cloned())
                            .unwrap_or(MacroValue::Null),
                        _ => host.vm_index(&base, &index, location!())?,
                    };
                    self.stack.push(value);
                }
                Insn::MakeArray(count) => {
                    let at = self.stack.len() - count as usize;
                    let items = self.stack.split_off(at);
                    self.stack.push(MacroValue::array(items));
                }
                Insn::Match { pattern, miss } => {
                    let (pattern, captures, quick) = &chunk.patterns[pattern as usize];
                    let value = self.stack.last().expect("VM stack underflow");
                    match quick.decide(value) {
                        Some(false) => {
                            ip = miss as usize;
                            continue;
                        }
                        Some(true) if captures.is_empty() => continue,
                        _ => {}
                    }
                    match host.vm_match(value, pattern, captures, location!())? {
                        Some(values) => {
                            for ((_, slot), value) in captures.iter().zip(values) {
                                self.stack[*slot as usize] = value;
                            }
                        }
                        None => ip = miss as usize,
                    }
                }
                Insn::MakeObject { shape, count } => {
                    let at = self.stack.len() - count as usize;
                    let slots = self.stack.drain(at..).collect();
                    let shape = Arc::clone(&chunk.shapes[shape as usize]);
                    self.stack
                        .push(MacroValue::object(ObjectFields::from_shape(shape, slots)));
                }
                Insn::MakeMap(pairs) => {
                    let at = self.stack.len() - 2 * pairs as usize;
                    let mut entries = crate::macro_system::map_entries::MapEntries::new();
                    let mut flat = self.stack.drain(at..);
                    while let (Some(key), Some(value)) = (flat.next(), flat.next()) {
                        MacroValue::insert_map_entry(&mut entries, key, value);
                    }
                    drop(flat);
                    self.stack.push(MacroValue::map(entries));
                }
                Insn::Coerce(index) => {
                    let value = self.pop();
                    let value = match chunk.type_primitives[index as usize] {
                        Some(primitive)
                            if primitive.accepts(&value) && !host.vm_primitives_shadowed() =>
                        {
                            value
                        }
                        _ => host.vm_coerce(value, &chunk.types[index as usize], location!())?,
                    };
                    self.stack.push(value);
                }
                Insn::IterStart => {
                    let iterable = self.pop();
                    let iter = host.vm_iter_start(iterable, location!())?;
                    self.iters.push(iter);
                }
                Insn::IterNext { var, exit } => {
                    tick!();
                    let item = match self.iters.last_mut().expect("an iteration") {
                        Iter::Range { next, end } => (*next < *end).then(|| {
                            let item = MacroValue::Int(*next);
                            *next += 1;
                            item
                        }),
                        Iter::Array { array, index } => {
                            let item = array.with(|items| items.get(*index).cloned());
                            if item.is_some() {
                                *index += 1;
                            }
                            item
                        }
                        Iter::Protocol(receiver) => host.vm_protocol_next(receiver, location!())?,
                        Iter::Items(items) => items.next(),
                    };
                    match item {
                        Some(item) => self.stack[var as usize] = item,
                        None => ip = exit as usize,
                    }
                }
                Insn::IterEnd => {
                    self.iters.pop();
                }
            }
        }
    }
}

/// A value the binary operators treat as itself, not through an abstract or expression.
fn plain(value: &MacroValue) -> bool {
    !matches!(value, MacroValue::Abstract(..) | MacroValue::Expr(_))
}

fn number(value: &MacroValue) -> Option<f64> {
    match value {
        MacroValue::Int(number) => Some(*number as f64),
        MacroValue::Float(number) => Some(*number),
        _ => None,
    }
}

/// Writes `value` to the field `field` of `base`, which is an object, and
/// gives `value` back when it is not.
#[inline(never)]
fn write_object_field(
    base: &MacroValue,
    field: &str,
    value: MacroValue,
    cache: &FieldCache,
) -> Option<MacroValue> {
    let MacroValue::Object(object) = base else {
        return Some(value);
    };
    let old = object.write(|fields| fields.set_cached(field, value, cache));
    if let Some(old) = old {
        discard(old);
    }
    None
}

/// Replaces the field `field` of `object` with `value` when it has one, and
/// gives `value` back when it has none.
#[inline(never)]
fn replace_field(
    object: &Shared<ObjectFields>,
    field: &str,
    value: MacroValue,
    cache: &FieldCache,
) -> Option<MacroValue> {
    object.write(|fields| match fields.get_mut_cached(field, cache) {
        Some(slot) => {
            discard(std::mem::replace(slot, value));
            None
        }
        None => Some(value),
    })
}

/// Adds one to or takes one from the number in the field `field` of `object`,
/// and gives the value of the expression; None when the field holds no number.
#[inline(never)]
fn step_field(
    object: &Shared<ObjectFields>,
    field: &str,
    cache: &FieldCache,
    incr: bool,
    pre: bool,
) -> Option<MacroValue> {
    object.write(|fields| {
        let slot = fields.get_mut_cached(field, cache)?;
        let old = match slot {
            MacroValue::Int(number) => {
                let old = *number;
                *number = if incr { old + 1 } else { old - 1 };
                MacroValue::Int(old)
            }
            MacroValue::Float(number) => {
                let old = *number;
                *number = if incr { old + 1.0 } else { old - 1.0 };
                MacroValue::Float(old)
            }
            _ => return None,
        };
        Some(if pre { copy_of(slot) } else { old })
    })
}

/// Drops `value`, which needs no destructor when it owns nothing.
#[inline(always)]
fn discard(value: MacroValue) {
    match value {
        MacroValue::Null | MacroValue::Bool(_) | MacroValue::Int(_) | MacroValue::Float(_) => {
            std::mem::forget(value)
        }
        other => drop(other),
    }
}

/// A copy of `value`, made without a call when it owns nothing.
#[inline(always)]
fn copy_of(value: &MacroValue) -> MacroValue {
    match value {
        MacroValue::Null => MacroValue::Null,
        MacroValue::Bool(flag) => MacroValue::Bool(*flag),
        MacroValue::Int(number) => MacroValue::Int(*number),
        MacroValue::Float(number) => MacroValue::Float(*number),
        other => other.clone(),
    }
}

/// `a op b` on two integers, for the operators `fast_binary` computes on them.
#[inline(always)]
/// `a op b` for a comparison `op`.
fn int_test(op: BinaryOp, a: i64, b: i64) -> bool {
    match op {
        BinaryOp::Eq => a == b,
        BinaryOp::NotEq => a != b,
        _ => ordered(op, a.cmp(&b)),
    }
}

fn int_binary(op: BinaryOp, a: i64, b: i64) -> Option<MacroValue> {
    use MacroValue::{Bool, Int};
    match op {
        BinaryOp::Add => Some(Int(a + b)),
        BinaryOp::Sub => Some(Int(a - b)),
        BinaryOp::Mul => Some(Int(a * b)),
        BinaryOp::Mod if b != 0 => Some(Int(a % b)),
        BinaryOp::Eq => Some(Bool(a == b)),
        BinaryOp::NotEq => Some(Bool(a != b)),
        BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge => {
            Some(Bool(ordered(op, a.cmp(&b))))
        }
        _ => None,
    }
}

/// `left op right` where the operands are plain numbers or booleans, as
/// `ast_bridge::apply_binary_op` would compute it.
fn fast_binary(op: BinaryOp, left: &MacroValue, right: &MacroValue) -> Option<MacroValue> {
    use MacroValue::{Bool, Float, Int};
    match (op, left, right) {
        (BinaryOp::Add, Int(a), Int(b)) => Some(Int(a + b)),
        (BinaryOp::Sub, Int(a), Int(b)) => Some(Int(a - b)),
        (BinaryOp::Mul, Int(a), Int(b)) => Some(Int(a * b)),
        (BinaryOp::Mod, Int(a), Int(b)) if *b != 0 => Some(Int(a % b)),
        (BinaryOp::Eq, Int(a), Int(b)) => Some(Bool(a == b)),
        (BinaryOp::NotEq, Int(a), Int(b)) => Some(Bool(a != b)),
        (BinaryOp::Eq | BinaryOp::NotEq, a, b) if plain(a) && plain(b) => {
            Some(Bool(a.haxe_equals(b) == (op == BinaryOp::Eq)))
        }
        (BinaryOp::Eq, Bool(a), Bool(b)) => Some(Bool(a == b)),
        (BinaryOp::NotEq, Bool(a), Bool(b)) => Some(Bool(a != b)),
        (BinaryOp::And, Bool(a), Bool(b)) => Some(Bool(*a && *b)),
        (BinaryOp::Or, Bool(a), Bool(b)) => Some(Bool(*a || *b)),
        (BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge, Int(a), Int(b)) => {
            Some(Bool(ordered(op, a.cmp(b))))
        }
        (
            BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div,
            Int(_) | Float(_),
            Int(_) | Float(_),
        ) => {
            let (a, b) = (number(left)?, number(right)?);
            Some(Float(match op {
                BinaryOp::Add => a + b,
                BinaryOp::Sub => a - b,
                BinaryOp::Mul => a * b,
                _ => a / b,
            }))
        }
        (
            BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge,
            Int(_) | Float(_),
            Int(_) | Float(_),
        ) => {
            let (a, b) = (number(left)?, number(right)?);
            Some(Bool(ordered(
                op,
                a.partial_cmp(&b).unwrap_or(Ordering::Equal),
            )))
        }
        _ => None,
    }
}

fn ordered(op: BinaryOp, ordering: Ordering) -> bool {
    match op {
        BinaryOp::Lt => ordering == Ordering::Less,
        BinaryOp::Le => ordering != Ordering::Greater,
        BinaryOp::Gt => ordering == Ordering::Greater,
        _ => ordering != Ordering::Less,
    }
}
