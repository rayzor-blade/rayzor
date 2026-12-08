//! Stack machine that runs compiled macro function bodies.
//!
//! Locals are the first stack slots and operands grow above them. Whatever
//! is not control flow, locals or number arithmetic is the interpreter's: the
//! VM calls its functions on values, so both engines share one set of rules.

use super::chunk::Chunk;
use super::insn::{Fast, Insn, MathFn, NO_PLACE};
use crate::macro_system::errors::MacroError;
use crate::macro_system::interpreter::MacroInterpreter;
use crate::macro_system::value::{MacroValue, Shared};
use parser::BinaryOp;
use std::cmp::Ordering;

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

pub struct MacroVm {
    stack: Vec<MacroValue>,
    iters: Vec<Iter>,
    /// Whether `Math` is the standard class where this run is, once asked.
    math_standard: Option<bool>,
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
            iters: Vec::new(),
            math_standard: None,
        }
    }

    #[inline]
    fn pop(&mut self) -> MacroValue {
        self.stack.pop().expect("VM stack underflow")
    }

    /// Run `chunk` with `args` as its parameters.
    pub(crate) fn execute(
        &mut self,
        host: &mut MacroInterpreter,
        chunk: &Chunk,
        args: Vec<MacroValue>,
    ) -> Result<MacroValue, MacroError> {
        self.stack.clear();
        self.iters.clear();
        self.math_standard = None;
        self.stack.extend(args);
        self.stack
            .resize(chunk.local_count as usize, MacroValue::Null);
        let result = self.run(host, chunk);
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
                    self.pop();
                }
                Insn::Dup => {
                    let top = self.stack.last().expect("VM stack underflow").clone();
                    self.stack.push(top);
                }
                Insn::Load(slot) => {
                    let value = self.stack[slot as usize].clone();
                    self.stack.push(value);
                }
                Insn::Store(slot) => {
                    let value = self.pop();
                    self.stack[slot as usize] = value;
                }
                Insn::Binary(op) => {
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
                Insn::IncDec { slot, incr, pre } => {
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
                    let result = if pre { new.clone() } else { old.clone() };
                    self.stack[slot as usize] = new;
                    self.stack.push(result);
                }
                Insn::Jump(target) => {
                    if (target as usize) < ip {
                        tick!();
                    }
                    ip = target as usize;
                }
                Insn::JumpIfFalse(target) => {
                    if !self.pop().is_truthy() {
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
                    let args: Vec<MacroValue> = self.stack.drain(at..).collect();
                    let callee = self.pop();
                    let value = host.call_value(callee, args, location!())?;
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
                            continue;
                        }
                    }
                    tick!();
                    let at = self.stack.len() - nargs as usize;
                    let args: Vec<MacroValue> = self.stack.drain(at..).collect();
                    let receiver = self.pop();
                    let MacroValue::String(method) = &chunk.constants[name as usize] else {
                        unreachable!("a method name is a string constant")
                    };
                    let (value, updated) = host.vm_method(&receiver, method, args, location!())?;
                    if let Some(updated) = updated
                        && place != NO_PLACE
                    {
                        self.stack[place as usize] = updated;
                    }
                    self.stack.push(value);
                }
                Insn::CallHost { callee, nargs } => {
                    tick!();
                    let at = self.stack.len() - nargs as usize;
                    let args: Vec<MacroValue> = self.stack.drain(at..).collect();
                    let value =
                        host.call_resolved(&chunk.exprs[callee as usize], None, args, location!())?;
                    self.stack.push(value);
                }
                Insn::EvalHost(index) => {
                    tick!();
                    match host.eval_expr(&chunk.exprs[index as usize]) {
                        Ok(value) => self.stack.push(value),
                        Err(MacroError::Return { value }) => {
                            return Ok(value.map(|value| *value).unwrap_or(MacroValue::Null));
                        }
                        Err(error) => return Err(error),
                    }
                }
                Insn::EvalScoped { expr, scope } => {
                    tick!();
                    let scope = &chunk.scopes[scope as usize];
                    match host.vm_eval_scoped(
                        &chunk.exprs[expr as usize],
                        scope,
                        &mut self.stack,
                        location!(),
                    ) {
                        Ok(value) => self.stack.push(value),
                        Err(MacroError::Return { value }) => {
                            return Ok(value.map(|value| *value).unwrap_or(MacroValue::Null));
                        }
                        Err(error) => return Err(error),
                    }
                }
                Insn::GetField { name, length } => {
                    let base = self.pop();
                    let value = match (&base, length) {
                        (MacroValue::String(text), true) => {
                            MacroValue::Int(host.vm_string_length(text))
                        }
                        (MacroValue::Array(array), true) => {
                            MacroValue::Int(array.read().len() as i64)
                        }
                        _ => {
                            let MacroValue::String(field) = &chunk.constants[name as usize] else {
                                unreachable!("a field name is a string constant")
                            };
                            host.field_of_value(base, field, location!())?
                        }
                    };
                    self.stack.push(value);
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
                            .read()
                            .get(*position as usize)
                            .cloned()
                            .unwrap_or(MacroValue::Null),
                        _ => host.vm_index(&base, &index, location!())?,
                    };
                    self.stack.push(value);
                }
                Insn::MakeArray(count) => {
                    let at = self.stack.len() - count as usize;
                    let items: Vec<MacroValue> = self.stack.drain(at..).collect();
                    self.stack.push(MacroValue::array(items));
                }
                Insn::Match { pattern, miss } => {
                    let (pattern, captures) = &chunk.patterns[pattern as usize];
                    let value = self.stack.last().expect("VM stack underflow");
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
                    let mut fields = std::collections::BTreeMap::new();
                    for (name, value) in chunk.shapes[shape as usize]
                        .iter()
                        .zip(self.stack.drain(at..))
                    {
                        fields.insert(name.clone(), value);
                    }
                    self.stack.push(MacroValue::object(fields));
                }
                Insn::MakeMap(pairs) => {
                    let at = self.stack.len() - 2 * pairs as usize;
                    let mut entries = Vec::with_capacity(pairs as usize);
                    let mut flat = self.stack.drain(at..);
                    while let (Some(key), Some(value)) = (flat.next(), flat.next()) {
                        MacroValue::insert_map_entry(&mut entries, key, value);
                    }
                    drop(flat);
                    self.stack.push(MacroValue::map(entries));
                }
                Insn::Coerce(index) => {
                    let value = self.pop();
                    let value = host.vm_coerce(value, &chunk.types[index as usize], location!())?;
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
                            let item = array.read().get(*index).cloned();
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
