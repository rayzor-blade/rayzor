//! Bytecode compiler: a function body to a `Chunk`.
//!
//! The VM runs control flow, locals and number arithmetic itself. Syntax that
//! names no local is evaluated by the interpreter, and everything else the VM
//! runs calls the interpreter's own functions on values. What the compiler
//! cannot express is refused, and the function stays on the interpreter.

use super::chunk::{Chunk, ScopedLocal};
use super::insn::{CELL_PLACE, Fast, Insn, MathFn, NO_PLACE, WRITE_BACK};
use super::walk;
use crate::macro_system::interpreter::{expr_enum_value, pattern_of_expr};
use crate::macro_system::value::{MacroParam, MacroValue};
use parser::{
    AssignOp, BinaryOp, BlockElement, Case, Expr, ExprKind, Pattern, Span, Type, UnaryOp,
};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// Why a function stays on the interpreter.
#[derive(Debug)]
pub struct CompileError {
    pub message: String,
    pub span: Span,
    /// The message already says why the interpreter could not take the syntax either.
    scoped: bool,
}

impl CompileError {
    /// `native` refused the syntax, and so did handing it to the interpreter.
    fn also_scoped(mut self, scoped: CompileError) -> Self {
        if !self.scoped {
            self.message = format!("{} ({})", self.message, scoped.message);
            self.scoped = true;
        }
        self
    }
}

type Compiled<T = ()> = Result<T, CompileError>;

/// The integer `expr` stands for in the source: a literal, or `"x".code`.
fn int_constant(expr: &Expr) -> Option<i32> {
    match &expr.kind {
        ExprKind::Int(value) => i32::try_from(*value).ok(),
        ExprKind::Field {
            expr: base,
            field,
            is_optional: false,
        } if field == "code" => {
            let ExprKind::String(text) = &base.kind else {
                return None;
            };
            i32::try_from(text.chars().next()? as u32).ok()
        }
        _ => None,
    }
}

/// The interpreter-side name a `WriteBack` gives the receiver a method returned.
pub const UPDATED: &str = "__vm_updated";

/// The compiler's position, to return to when syntax is handed to the interpreter.
struct Mark {
    code: usize,
    delegated: usize,
    depth: i32,
    scopes: usize,
    loops: usize,
    span: Span,
}

struct LoopContext {
    /// Operand stack depth outside the loop.
    depth: i32,
    /// Where `continue` jumps, when it is already known.
    continue_to: Option<u32>,
    continues: Vec<usize>,
    breaks: Vec<usize>,
}

/// A static method of the class being compiled, which a call to it names by
/// its bare name and the compiler may expand in place.
pub struct InlineMethod {
    pub params: Vec<(String, Option<Type>)>,
    pub body: Arc<Expr>,
    pub return_type: Option<Type>,
}

/// The expression a method of one expression returns, when it has that shape.
fn returned(body: &Expr) -> Option<&Expr> {
    match &body.kind {
        ExprKind::Return(Some(value)) => Some(value),
        ExprKind::Block(items) => match items.as_slice() {
            [BlockElement::Expr(item)] => match &item.kind {
                ExprKind::Return(Some(value)) => Some(value),
                _ => None,
            },
            _ => None,
        },
        _ => None,
    }
}

/// Larger bodies are called, not expanded.
const INLINE_NODES: usize = 48;
/// How many expansions may nest.
const INLINE_DEPTH: u32 = 3;

pub struct BytecodeCompiler<'s> {
    chunk: Chunk,
    scopes: Vec<BTreeMap<String, u16>>,
    next_slot: u16,
    /// Every name the function binds. Syntax naming none of them reads no local.
    bound: BTreeSet<String>,
    /// Names bound again anywhere in the function, and names changed in place.
    assigned: BTreeSet<String>,
    receivers: BTreeSet<String>,
    /// Names a function literal names and something assigns. Their locals live
    /// in cells the literal shares, not in stack slots.
    boxed: BTreeSet<String>,
    boxed_slots: BTreeSet<u16>,
    /// The instance fields of the class, for the body of one of its methods.
    instance: Option<BTreeSet<String>>,
    /// The static methods of the class that calls may expand.
    statics: &'s dyn Fn(&str) -> Option<InlineMethod>,
    /// How many expansions are being compiled. Inside one, only the method's
    /// own parameters are locals and nothing is left to the interpreter.
    inlining: u32,
    /// The first of `scopes` that names resolve in.
    barrier: usize,
    loops: Vec<LoopContext>,
    depth: i32,
    span: Span,
}

impl<'s> BytecodeCompiler<'s> {
    /// `instance` holds the instance fields of the class when `body` is one of
    /// its methods, which run with `this` bound.
    pub fn compile(
        name: &str,
        params: &[MacroParam],
        body: &Expr,
        instance: Option<BTreeSet<String>>,
        statics: &'s dyn Fn(&str) -> Option<InlineMethod>,
    ) -> Compiled<Chunk> {
        let facts = walk::facts(body);
        if instance.is_some() && facts.this_assigned {
            return Err(CompileError {
                message: "an assignment to `this`".to_string(),
                span: body.span,
                scoped: false,
            });
        }
        let mut bound = facts.declared;
        bound.extend(params.iter().map(|param| param.name.clone()));
        let boxed = bound
            .iter()
            .filter(|name| facts.captured.contains(*name) && facts.assigned.contains(*name))
            .cloned()
            .collect();
        let mut compiler = Self {
            chunk: Chunk::new(name),
            scopes: vec![BTreeMap::new()],
            next_slot: 0,
            bound,
            assigned: facts.assigned,
            receivers: facts.receivers,
            boxed,
            boxed_slots: BTreeSet::new(),
            instance,
            statics,
            inlining: 0,
            barrier: 0,
            loops: Vec::new(),
            depth: 0,
            span: body.span,
        };
        for param in params {
            let slot = compiler.define(&param.name);
            if compiler.is_boxed(slot) {
                compiler.emit(Insn::BoxLocal(slot));
            }
        }
        compiler.chunk.param_count = params.len() as u16;
        // The whole body is never handed to the interpreter: that is the
        // function staying on it.
        compiler.expr_native(body)?;
        compiler.emit(Insn::Return);
        if compiler.next_slot >= CELL_PLACE {
            return compiler.refuse("a function with too many locals");
        }
        compiler.chunk.local_count = compiler.next_slot;
        compiler.chunk.has_cells = !compiler.boxed_slots.is_empty();
        Ok(compiler.chunk)
    }

    fn refuse<T>(&self, message: impl Into<String>) -> Compiled<T> {
        Err(CompileError {
            message: message.into(),
            span: self.span,
            scoped: false,
        })
    }

    fn emit(&mut self, insn: Insn) -> usize {
        self.depth += insn.effect();
        self.chunk.code.push(insn);
        self.chunk.spans.push(self.span);
        self.chunk.code.len() - 1
    }

    fn here(&self) -> u32 {
        self.chunk.code.len() as u32
    }

    /// Point the jump at `at` to the next instruction.
    fn patch(&mut self, at: usize) {
        let target = self.here();
        match &mut self.chunk.code[at] {
            Insn::Jump(to)
            | Insn::JumpIfFalse(to)
            | Insn::JumpIfTrue(to)
            | Insn::LocalIntJump { target: to, .. }
            | Insn::AndShort(to)
            | Insn::OrShort(to)
            | Insn::Match { miss: to, .. }
            | Insn::HintName { skip: to, .. }
            | Insn::ThisLength { skip: to, .. }
            | Insn::ThisChar { skip: to, .. }
            | Insn::IterNext { exit: to, .. } => *to = target,
            other => unreachable!("patching {other:?}"),
        }
    }

    fn is_boxed(&self, slot: u16) -> bool {
        self.boxed_slots.contains(&slot)
    }

    fn define(&mut self, name: &str) -> u16 {
        let slot = self.next_slot;
        self.next_slot += 1;
        if self.inlining == 0 && self.boxed.contains(name) {
            self.boxed_slots.insert(slot);
        }
        self.scopes
            .last_mut()
            .expect("a scope")
            .insert(name.to_string(), slot);
        slot
    }

    fn resolve(&self, name: &str) -> Option<u16> {
        self.scopes[self.barrier..]
            .iter()
            .rev()
            .find_map(|scope| scope.get(name).copied())
    }

    /// Whether the bare name is a field of the running instance, with no local
    /// of that name in scope.
    fn this_field(&self, name: &str) -> bool {
        self.inlining == 0
            && self
                .instance
                .as_ref()
                .is_some_and(|fields| fields.contains(name))
            && self.resolve(name).is_none()
    }

    /// The same, for a name that cannot be an enum constructor.
    fn plain_this_field(&self, name: &str) -> bool {
        self.this_field(name) && !name.starts_with(|first: char| first.is_uppercase())
    }

    /// Whether the interpreter can evaluate `expr` alone: it reads no local.
    fn hosted(&self, expr: &Expr) -> bool {
        if matches!(
            expr.kind,
            ExprKind::Int(_)
                | ExprKind::Float(_)
                | ExprKind::String(_)
                | ExprKind::Bool(_)
                | ExprKind::Null
                | ExprKind::Var { .. }
                | ExprKind::Final { .. }
                | ExprKind::Return(_)
                | ExprKind::Break
                | ExprKind::Continue
                | ExprKind::Block(_)
                | ExprKind::If { .. }
                | ExprKind::While { .. }
                | ExprKind::DoWhile { .. }
                | ExprKind::For { .. }
                | ExprKind::Paren(_)
                | ExprKind::Inline(_)
        ) {
            return false;
        }
        // A call to a bare name is the VM's to make, which remembers where it went.
        if let ExprKind::Call { expr: callee, .. } = &expr.kind
            && matches!(callee.kind, ExprKind::Ident(_))
        {
            return false;
        }
        let facts = walk::facts(expr);
        !facts.this
            && !facts.quoted
            && !facts.loop_flow
            && facts.idents.is_disjoint(&self.bound)
            && self
                .instance
                .as_ref()
                .is_none_or(|fields| facts.idents.is_disjoint(fields))
    }

    /// An expression whose value is used, where `{}` is an empty object.
    fn value(&mut self, expr: &Expr) -> Compiled {
        if matches!(&expr.kind, ExprKind::Block(items) if items.is_empty()) {
            self.span = expr.span;
            let shape = self.chunk.shape(&[]);
            self.emit(Insn::MakeObject { shape, count: 0 });
            return Ok(());
        }
        self.expr(expr)
    }

    /// An expression evaluated for its effect.
    fn effect(&mut self, expr: &Expr) -> Compiled {
        let mark = self.mark();
        match self.effect_native(expr) {
            Err(refusal) if self.inlining == 0 && Self::scopable(expr) => {
                self.rewind(&mark);
                let reason = refusal.message.clone();
                self.scoped(expr).map_err(|why| refusal.also_scoped(why))?;
                self.delegate(expr, reason);
                self.emit(Insn::Pop);
                Ok(())
            }
            result => result,
        }
    }

    fn effect_native(&mut self, expr: &Expr) -> Compiled {
        self.span = expr.span;
        match &expr.kind {
            ExprKind::Var { .. } | ExprKind::Final { .. } => self.declare(expr, false),
            ExprKind::Assign { left, op, right } => self.assign(left, op, right, false),
            ExprKind::Block(items) => self.block(items, false),
            ExprKind::Paren(inner) | ExprKind::Inline(inner) => self.effect(inner),
            ExprKind::If {
                cond,
                then_branch,
                else_branch,
            } => self.branch(cond, then_branch, else_branch.as_deref(), false),
            ExprKind::Unary {
                op:
                    op @ (UnaryOp::PreIncr | UnaryOp::PostIncr | UnaryOp::PreDecr | UnaryOp::PostDecr),
                expr: target,
            } => self.inc_dec(expr, op, target, false),
            _ => {
                self.expr(expr)?;
                self.emit(Insn::Pop);
                Ok(())
            }
        }
    }

    fn eval_host(&mut self, expr: &Expr) -> Compiled {
        let index = self.chunk.expr(expr);
        self.emit(Insn::EvalHost(index));
        Ok(())
    }

    /// An expression, leaving its value on the stack.
    fn expr(&mut self, expr: &Expr) -> Compiled {
        let mark = self.mark();
        match self.expr_native(expr) {
            Err(refusal) if self.inlining == 0 && Self::scopable(expr) => {
                self.rewind(&mark);
                let reason = refusal.message.clone();
                self.scoped(expr).map_err(|why| refusal.also_scoped(why))?;
                self.delegate(expr, reason);
                Ok(())
            }
            result => result,
        }
    }

    /// Records why `expr` is left to the interpreter.
    fn delegate(&mut self, expr: &Expr, reason: String) {
        self.chunk
            .delegated
            .push((super::chunk::site_name(expr), reason));
    }

    fn mark(&self) -> Mark {
        Mark {
            code: self.chunk.code.len(),
            delegated: self.chunk.delegated.len(),
            depth: self.depth,
            scopes: self.scopes.len(),
            loops: self.loops.len(),
            span: self.span,
        }
    }

    fn rewind(&mut self, mark: &Mark) {
        self.chunk.code.truncate(mark.code);
        self.chunk.spans.truncate(mark.code);
        self.chunk.delegated.truncate(mark.delegated);
        self.depth = mark.depth;
        self.scopes.truncate(mark.scopes);
        self.loops.truncate(mark.loops);
        self.span = mark.span;
    }

    /// Syntax that can be handed whole to the interpreter when the VM cannot
    /// compile it: anything that declares no local of the function itself.
    fn scopable(expr: &Expr) -> bool {
        !matches!(
            expr.kind,
            ExprKind::Var { .. }
                | ExprKind::Final { .. }
                | ExprKind::Ident(_)
                | ExprKind::Break
                | ExprKind::Continue
                | ExprKind::Return(_)
        )
    }

    /// Evaluate `expr` in the interpreter with the locals it names copied into
    /// its environment, and copied back out. A function it builds keeps those
    /// copies, so it may only name locals nothing assigns.
    fn scoped(&mut self, expr: &Expr) -> Compiled {
        let (expr, scope) = self.scope_of(expr)?;
        self.emit(Insn::EvalScoped { expr, scope });
        Ok(())
    }

    /// The pool entries an `EvalScoped` or `WriteBack` of `expr` uses.
    fn scope_of(&mut self, expr: &Expr) -> Compiled<(u16, u16)> {
        let facts = walk::facts(expr);
        if facts.this && self.instance.is_none() {
            return self.refuse("syntax that reads `this`");
        }
        if facts.opaque {
            return self.refuse("a type declaration or compiler-specific code");
        }
        if facts.loop_flow {
            return self.refuse("a `break` or `continue` that leaves the expression");
        }
        // A splice can name any local, so reification sees them all.
        let names: BTreeSet<&String> = if facts.quoted {
            facts.idents.iter().chain(&self.bound).collect()
        } else {
            facts.idents.iter().collect()
        };
        let mut locals = Vec::new();
        for name in names {
            let Some(slot) = self
                .bound
                .contains(name)
                .then(|| self.resolve(name))
                .flatten()
            else {
                continue;
            };
            let boxed = self.is_boxed(slot);
            if !boxed && facts.captured.contains(name) && self.assigned.contains(name) {
                return self.refuse(format!("a function that names `{name}`, which is assigned"));
            }
            locals.push(ScopedLocal {
                name: name.clone(),
                slot,
                receiver: self.receivers.contains(name),
                boxed,
            });
        }
        self.span = expr.span;
        let expr = self.chunk.expr(expr);
        let scope = self.chunk.scope(locals, facts.retains);
        Ok((expr, scope))
    }

    fn expr_native(&mut self, expr: &Expr) -> Compiled {
        self.span = expr.span;
        // `"x".code`
        if let ExprKind::Field {
            expr: base,
            field,
            is_optional: false,
        } = &expr.kind
            && field == "code"
            && let ExprKind::String(text) = &base.kind
            && let Some(character) = text.chars().next()
        {
            self.emit(Insn::Int(character as i64));
            return Ok(());
        }
        if self.hosted(expr) {
            return self.eval_host(expr);
        }
        match &expr.kind {
            ExprKind::Int(value) => {
                self.emit(Insn::Int(*value));
            }
            ExprKind::Float(value) => {
                let index = self.chunk.constant(MacroValue::Float(*value));
                self.emit(Insn::Const(index));
            }
            ExprKind::String(text) => {
                let index = self
                    .chunk
                    .constant(MacroValue::String(Arc::from(text.as_str())));
                self.emit(Insn::Const(index));
            }
            ExprKind::Bool(true) => {
                self.emit(Insn::True);
            }
            ExprKind::Bool(false) => {
                self.emit(Insn::False);
            }
            ExprKind::Null => {
                self.emit(Insn::Null);
            }
            ExprKind::Ident(name) => match self.resolve(name) {
                Some(slot) => {
                    let load = if self.is_boxed(slot) {
                        Insn::LoadCell(slot)
                    } else {
                        Insn::Load(slot)
                    };
                    self.emit(load);
                }
                None if self.this_field(name) => {
                    let name = self.chunk.string(name);
                    let cache = self.chunk.field_cache();
                    let expr = self.chunk.expr(expr);
                    self.emit(Insn::ThisName { name, cache, expr });
                }
                None => return self.refuse(format!("`{name}` is not a local here")),
            },
            ExprKind::This if self.instance.is_some() => {
                self.emit(Insn::This);
            }
            ExprKind::Paren(inner) | ExprKind::Inline(inner) => self.expr(inner)?,
            ExprKind::Var { .. } | ExprKind::Final { .. } => self.declare(expr, true)?,
            ExprKind::Assign { left, op, right } => self.assign(left, op, right, true)?,
            ExprKind::Binary { left, op, right } => self.binary(left, *op, right)?,
            ExprKind::Unary { op, expr: inner } => match op {
                UnaryOp::PreIncr | UnaryOp::PostIncr | UnaryOp::PreDecr | UnaryOp::PostDecr => {
                    self.inc_dec(expr, op, inner, true)?
                }
                _ => {
                    self.expr(inner)?;
                    self.span = expr.span;
                    self.emit(Insn::Unary(*op));
                }
            },
            ExprKind::Ternary {
                cond,
                then_expr,
                else_expr,
            } => self.branch(cond, then_expr, Some(else_expr), true)?,
            ExprKind::If {
                cond,
                then_branch,
                else_branch,
            } => self.branch(cond, then_branch, else_branch.as_deref(), true)?,
            ExprKind::Block(items) => self.block(items, true)?,
            ExprKind::While { cond, body } => self.while_loop(cond, body)?,
            ExprKind::DoWhile { body, cond } => self.do_while(body, cond)?,
            ExprKind::For {
                var,
                key_var,
                iter,
                body,
            } => self.for_loop(var, key_var.as_deref(), iter, body)?,
            ExprKind::Return(value) => {
                match value {
                    Some(value) => self.expr(value)?,
                    None => {
                        self.emit(Insn::Null);
                    }
                }
                self.span = expr.span;
                self.emit(Insn::Return);
                self.emit_dead_value();
            }
            ExprKind::Break => {
                self.jump_out(true)?;
            }
            ExprKind::Continue => {
                self.jump_out(false)?;
            }
            ExprKind::Array(items) => {
                for item in items {
                    self.value(item)?;
                }
                self.span = expr.span;
                self.emit(Insn::MakeArray(items.len() as u16));
            }
            ExprKind::Switch {
                expr: scrutinee,
                cases,
                default,
            } => self.switch(scrutinee, cases, default.as_deref())?,
            ExprKind::Object(fields) => {
                let names: Vec<String> = fields.iter().map(|field| field.name.clone()).collect();
                if names
                    .iter()
                    .enumerate()
                    .any(|(at, name)| names[..at].contains(name))
                {
                    return self.refuse("a field named twice");
                }
                for field in fields {
                    self.value(&field.expr)?;
                }
                self.span = expr.span;
                let shape = self.chunk.shape(&names);
                self.emit(Insn::MakeObject {
                    shape,
                    count: fields.len() as u16,
                });
            }
            ExprKind::Map(entries) => {
                for (key, value) in entries {
                    self.expr(key)?;
                    self.expr(value)?;
                }
                self.span = expr.span;
                self.emit(Insn::MakeMap(entries.len() as u16));
            }
            ExprKind::Field {
                expr: base,
                field,
                is_optional,
            } => {
                if *is_optional {
                    return self.refuse("optional chaining");
                }
                let local = match &base.kind {
                    ExprKind::Ident(name) => {
                        self.resolve(name).filter(|slot| !self.is_boxed(*slot))
                    }
                    _ => None,
                };
                if local.is_none() {
                    self.expr(base)?;
                }
                self.span = expr.span;
                let name = self.chunk.string(field);
                let cache = self.chunk.field_cache();
                let length = field == "length";
                self.emit(match local {
                    Some(slot) => Insn::GetLocalField {
                        slot,
                        name,
                        length,
                        cache,
                    },
                    None => Insn::GetField {
                        name,
                        length,
                        cache,
                    },
                });
            }
            ExprKind::Index { expr: base, index } => {
                self.expr(base)?;
                self.expr(index)?;
                self.span = expr.span;
                self.emit(Insn::GetIndex);
            }
            ExprKind::Call { expr: callee, args } => self.call(expr, callee, args)?,
            other => {
                let debug = format!("{other:?}");
                let kind = debug.split([' ', '(', '{']).next().unwrap_or_default();
                return self.refuse(format!("unsupported expression {kind}"));
            }
        }
        Ok(())
    }

    /// Nothing runs after a `return` or `break`, but the code around it counts
    /// on this expression having produced a value.
    fn emit_dead_value(&mut self) {
        self.emit(Insn::Null);
    }

    fn jump_out(&mut self, is_break: bool) -> Compiled {
        let Some(context) = self.loops.last() else {
            return self.refuse("break or continue outside a loop");
        };
        let pops = self.depth - context.depth;
        for _ in 0..pops {
            self.emit(Insn::Pop);
        }
        let at = self.emit(Insn::Jump(0));
        let context = self.loops.last_mut().expect("a loop");
        if is_break {
            context.breaks.push(at);
        } else {
            match context.continue_to {
                Some(target) => {
                    self.chunk.code[at] = Insn::Jump(target);
                }
                None => context.continues.push(at),
            }
        }
        self.depth += pops;
        self.emit_dead_value();
        Ok(())
    }

    fn declare(&mut self, expr: &Expr, wanted: bool) -> Compiled {
        let (name, type_hint, init) = match &expr.kind {
            ExprKind::Var {
                name,
                type_hint,
                expr,
                ..
            }
            | ExprKind::Final {
                name,
                type_hint,
                expr,
                ..
            } => (name, type_hint, expr),
            _ => unreachable!(),
        };
        match init {
            Some(init) => {
                if type_hint.is_some() && self.may_be_bare_constructor(init) {
                    return self.refuse("a typed variable initialised by a bare constructor");
                }
                self.value(init)?;
            }
            None => {
                self.emit(Insn::Null);
            }
        }
        self.span = expr.span;
        if let Some(ty) = type_hint {
            let index = self.chunk.ty(ty);
            self.emit(Insn::Coerce(index));
        }
        let slot = self.define(name);
        if wanted {
            self.emit(Insn::Dup);
        }
        self.emit(Insn::Store(slot));
        if self.is_boxed(slot) {
            self.emit(Insn::BoxLocal(slot));
        }
        Ok(())
    }

    /// Whether `init` may be a constructor named without its enum, which the
    /// interpreter resolves against the declared type of a variable.
    fn may_be_bare_constructor(&self, init: &Expr) -> bool {
        match &init.kind {
            ExprKind::Ident(name) => self.resolve(name).is_none() && !self.plain_this_field(name),
            ExprKind::Call { expr: callee, .. } => {
                matches!(&callee.kind, ExprKind::Ident(name) if self.resolve(name).is_none())
            }
            ExprKind::Paren(inner) => self.may_be_bare_constructor(inner),
            ExprKind::Ternary { .. }
            | ExprKind::If { .. }
            | ExprKind::Block(_)
            | ExprKind::Switch { .. } => true,
            _ => false,
        }
    }

    fn assign(&mut self, left: &Expr, op: &AssignOp, right: &Expr, wanted: bool) -> Compiled {
        if let ExprKind::Field {
            expr: base,
            field,
            is_optional: false,
        } = &left.kind
            && let ExprKind::Ident(local) = &base.kind
            && let Some(slot) = self.resolve(local)
        {
            if self.is_boxed(slot) {
                return self.refuse("a field of a local that a function literal shares");
            }
            return self.assign_field(slot, left, field, op, right, wanted);
        }
        if self.instance.is_some() {
            if let ExprKind::Field {
                expr: base,
                field,
                is_optional: false,
            } = &left.kind
                && matches!(base.kind, ExprKind::This)
            {
                return self.assign_this_field(left, field, op, right, wanted);
            }
            if let ExprKind::Ident(name) = &left.kind
                && self.this_field(name)
            {
                return self.assign_this_name(left, name, op, right, wanted);
            }
        }
        let ExprKind::Ident(name) = &left.kind else {
            return self.refuse("assignment to something other than a local or a field of one");
        };
        let Some(slot) = self.resolve(name) else {
            return self.refuse(format!("assignment to `{name}`, which is not a local"));
        };
        self.value(right)?;
        self.span = left.span;
        let boxed = self.is_boxed(slot);
        if *op != AssignOp::Assign {
            self.emit(if boxed {
                Insn::LoadCell(slot)
            } else {
                Insn::Load(slot)
            });
            self.emit(Insn::Compound(compound_operator(op)));
        }
        if wanted {
            self.emit(Insn::Dup);
        }
        self.emit(if boxed {
            Insn::StoreCell(slot)
        } else {
            Insn::Store(slot)
        });
        Ok(())
    }

    /// `name = right`, or `name op= right`, where `name` is a field of the
    /// running instance.
    fn assign_this_name(
        &mut self,
        left: &Expr,
        name: &str,
        op: &AssignOp,
        right: &Expr,
        wanted: bool,
    ) -> Compiled {
        self.value(right)?;
        self.span = left.span;
        let field = self.chunk.string(name);
        let expr = self.chunk.expr(left);
        if *op != AssignOp::Assign {
            let cache = self.chunk.field_cache();
            self.emit(Insn::ThisName {
                name: field,
                cache,
                expr,
            });
            self.emit(Insn::Compound(compound_operator(op)));
        }
        if wanted {
            self.emit(Insn::Dup);
        }
        let cache = self.chunk.field_cache();
        self.emit(Insn::SetThisName {
            name: field,
            cache,
            expr,
        });
        Ok(())
    }

    /// `this.field = right`, or `this.field op= right`.
    fn assign_this_field(
        &mut self,
        left: &Expr,
        field: &str,
        op: &AssignOp,
        right: &Expr,
        wanted: bool,
    ) -> Compiled {
        self.value(right)?;
        self.span = left.span;
        let name = self.chunk.string(field);
        if *op != AssignOp::Assign {
            let cache = self.chunk.field_cache();
            self.emit(Insn::This);
            self.emit(Insn::GetField {
                name,
                length: field == "length",
                cache,
            });
            self.emit(Insn::Compound(compound_operator(op)));
        }
        if wanted {
            self.emit(Insn::Dup);
        }
        let cache = self.chunk.field_cache();
        self.emit(Insn::SetThisField { name, cache });
        Ok(())
    }

    /// `local.field = right`, or `local.field op= right`, where the field is
    /// read and written through the same name.
    fn assign_field(
        &mut self,
        slot: u16,
        left: &Expr,
        field: &str,
        op: &AssignOp,
        right: &Expr,
        wanted: bool,
    ) -> Compiled {
        self.value(right)?;
        self.span = left.span;
        let name = self.chunk.string(field);
        if *op != AssignOp::Assign {
            let cache = self.chunk.field_cache();
            self.emit(Insn::GetLocalField {
                slot,
                name,
                length: field == "length",
                cache,
            });
            self.emit(Insn::Compound(compound_operator(op)));
        }
        if wanted {
            self.emit(Insn::Dup);
        }
        let cache = self.chunk.field_cache();
        self.emit(Insn::SetLocalField { slot, name, cache });
        Ok(())
    }

    /// `whole` is the increment or decrement, `target` what it changes; the
    /// value of the expression stays on the stack when `wanted`.
    fn inc_dec(&mut self, whole: &Expr, op: &UnaryOp, target: &Expr, wanted: bool) -> Compiled {
        let ExprKind::Ident(name) = &target.kind else {
            return self.refuse("increment of something other than a local");
        };
        let Some(slot) = self.resolve(name) else {
            if self.this_field(name) {
                self.span = target.span;
                let field = self.chunk.string(name);
                let cache = self.chunk.field_cache();
                let expr = self.chunk.expr(whole);
                self.emit(Insn::IncDecThis {
                    name: field,
                    cache,
                    expr,
                    incr: matches!(op, UnaryOp::PreIncr | UnaryOp::PostIncr),
                    pre: matches!(op, UnaryOp::PreIncr | UnaryOp::PreDecr),
                    wanted,
                });
                return Ok(());
            }
            return self.refuse(format!("increment of `{name}`, which is not a local"));
        };
        if self.is_boxed(slot) {
            return self.refuse(format!(
                "increment of `{name}`, which a function literal shares"
            ));
        }
        self.span = target.span;
        self.emit(Insn::IncDec {
            slot,
            incr: matches!(op, UnaryOp::PreIncr | UnaryOp::PostIncr),
            pre: matches!(op, UnaryOp::PreIncr | UnaryOp::PreDecr),
            wanted,
        });
        Ok(())
    }

    fn binary(&mut self, left: &Expr, op: BinaryOp, right: &Expr) -> Compiled {
        if matches!(op, BinaryOp::Eq | BinaryOp::NotEq)
            && let ExprKind::Ident(name) = &right.kind
            && self.resolve(name).is_none()
            && !self.plain_this_field(name)
        {
            // The name may be a constructor of the enum `left` belongs to.
            self.value(left)?;
            let name_constant = self.chunk.string(name);
            let hint = self.emit(Insn::HintName {
                name: name_constant,
                skip: 0,
            });
            if self.this_field(name) {
                self.value(right)?;
            } else {
                self.eval_host(right)?;
            }
            self.patch(hint);
            self.span = right.span;
            self.emit(Insn::Binary(op));
            return Ok(());
        }
        if matches!(
            op,
            BinaryOp::Add
                | BinaryOp::Sub
                | BinaryOp::Mul
                | BinaryOp::Mod
                | BinaryOp::Eq
                | BinaryOp::NotEq
                | BinaryOp::Lt
                | BinaryOp::Le
                | BinaryOp::Gt
                | BinaryOp::Ge
        ) && let ExprKind::Ident(name) = &left.kind
            && let Some(slot) = self.resolve(name)
            && !self.is_boxed(slot)
            && let Some(value) = int_constant(right)
        {
            self.span = right.span;
            self.emit(Insn::LocalInt { op, slot, value });
            return Ok(());
        }
        if matches!(
            op,
            BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge
        ) && let ExprKind::Ident(index) = &left.kind
            && self.plain_this_field(index)
            && let ExprKind::Field {
                expr: base,
                field,
                is_optional: false,
            } = &right.kind
            && field == "length"
            && let ExprKind::Ident(text) = &base.kind
            && self.plain_this_field(text)
        {
            // The fused form decides the common case; the code after it is the general one.
            self.span = right.span;
            let index = self.chunk.string(index);
            let text = self.chunk.string(text);
            let index_cache = self.chunk.field_cache();
            let text_cache = self.chunk.field_cache();
            let fused = self.emit(Insn::ThisLength {
                op,
                index,
                text,
                index_cache,
                text_cache,
                skip: 0,
            });
            self.value(left)?;
            self.value(right)?;
            self.span = right.span;
            self.emit(Insn::Binary(op));
            self.patch(fused);
            return Ok(());
        }
        self.value(left)?;
        let short = match op {
            BinaryOp::And => Some(self.emit(Insn::AndShort(0))),
            BinaryOp::Or => Some(self.emit(Insn::OrShort(0))),
            _ => None,
        };
        self.value(right)?;
        self.span = right.span;
        self.emit(Insn::Binary(op));
        if let Some(at) = short {
            self.patch(at);
        }
        Ok(())
    }

    fn block(&mut self, items: &[BlockElement], wanted: bool) -> Compiled {
        self.scopes.push(BTreeMap::new());
        let last = items
            .iter()
            .rposition(|item| matches!(item, BlockElement::Expr(_)));
        let mut produced = false;
        for (index, item) in items.iter().enumerate() {
            let BlockElement::Expr(expr) = item else {
                continue;
            };
            if wanted && Some(index) == last {
                self.expr(expr)?;
                produced = true;
            } else {
                self.effect(expr)?;
            }
        }
        if wanted && !produced {
            self.emit(Insn::Null);
        }
        self.scopes.pop();
        Ok(())
    }

    fn patch_all(&mut self, jumps: &[usize]) {
        for &at in jumps {
            self.patch(at);
        }
    }

    /// Code that jumps when `cond` is truthy if `when` and falsy otherwise, and
    /// falls through in the other case, without making a value of `&&`, `||` or
    /// `!`. Returns the jumps for the caller to patch to the target.
    fn jump_when(&mut self, cond: &Expr, when: bool) -> Compiled<Vec<usize>> {
        // A condition that reads no local is the interpreter's to evaluate whole.
        let structural = !self.hosted(cond);
        match &cond.kind {
            ExprKind::Paren(inner) => return self.jump_when(inner, when),
            ExprKind::Unary {
                op: UnaryOp::Not,
                expr: inner,
            } if structural => return self.jump_when(inner, !when),
            ExprKind::Binary {
                left,
                op: op @ (BinaryOp::And | BinaryOp::Or),
                right,
            } if structural => {
                // `a && b` fails when either fails, and `a || b` holds when either does.
                let decides = *op == BinaryOp::Or;
                if when == decides {
                    let mut jumps = self.jump_when(left, when)?;
                    jumps.extend(self.jump_when(right, when)?);
                    return Ok(jumps);
                }
                let past = self.jump_when(left, decides)?;
                let jumps = self.jump_when(right, when)?;
                self.patch_all(&past);
                return Ok(jumps);
            }
            ExprKind::Binary { left, op, right }
                if structural
                    && matches!(
                        op,
                        BinaryOp::Eq
                            | BinaryOp::NotEq
                            | BinaryOp::Lt
                            | BinaryOp::Le
                            | BinaryOp::Gt
                            | BinaryOp::Ge
                    ) =>
            {
                if let ExprKind::Ident(name) = &left.kind
                    && let Some(slot) = self.resolve(name)
                    && !self.is_boxed(slot)
                    && let Some(value) = int_constant(right)
                {
                    self.span = right.span;
                    let at = self.emit(Insn::LocalIntJump {
                        op: *op,
                        slot,
                        value,
                        when,
                        target: 0,
                    });
                    return Ok(vec![at]);
                }
            }
            _ => {}
        }
        self.expr(cond)?;
        let at = self.emit(if when {
            Insn::JumpIfTrue(0)
        } else {
            Insn::JumpIfFalse(0)
        });
        Ok(vec![at])
    }

    fn branch(
        &mut self,
        cond: &Expr,
        then_branch: &Expr,
        else_branch: Option<&Expr>,
        wanted: bool,
    ) -> Compiled {
        let to_else = self.jump_when(cond, false)?;
        let depth = self.depth;
        let run = |this: &mut Self, branch: &Expr| {
            if wanted {
                this.expr(branch)
            } else {
                this.effect(branch)
            }
        };
        run(self, then_branch)?;
        match (else_branch, wanted) {
            (None, false) => self.patch_all(&to_else),
            (else_branch, _) => {
                let to_end = self.emit(Insn::Jump(0));
                self.patch_all(&to_else);
                self.depth = depth;
                match else_branch {
                    Some(branch) => run(self, branch)?,
                    None => {
                        self.emit(Insn::Null);
                    }
                }
                self.patch(to_end);
            }
        }
        Ok(())
    }

    /// `switch`: each case's patterns are matched by the interpreter's matcher,
    /// and what they capture is stored in locals the case's guard and body read.
    fn switch(&mut self, scrutinee: &Expr, cases: &[Case], default: Option<&Expr>) -> Compiled {
        self.expr(scrutinee)?;
        let held = self.depth;
        let mut ends = Vec::new();
        for case in cases {
            self.scopes.push(BTreeMap::new());
            let mut owned: Vec<Vec<String>> = Vec::new();
            let mut all: Vec<String> = Vec::new();
            for pattern in &case.patterns {
                let mut own = Vec::new();
                self.captures(pattern, &mut own)?;
                for name in &own {
                    if !all.contains(name) {
                        all.push(name.clone());
                    }
                }
                owned.push(own);
            }
            if let Some(name) = all.iter().find(|name| self.boxed.contains(*name)) {
                return self.refuse(format!(
                    "a pattern variable `{name}` that a function literal shares"
                ));
            }
            let slots: Vec<(String, u16)> = all
                .iter()
                .map(|name| {
                    self.bound.insert(name.clone());
                    (name.clone(), self.define(name))
                })
                .collect();
            let mut to_body = Vec::new();
            for (pattern, own) in case.patterns.iter().zip(&owned) {
                let captured = slots
                    .iter()
                    .filter(|(name, _)| own.contains(name))
                    .cloned()
                    .collect();
                let index = self.chunk.pattern(pattern, captured);
                self.span = case.span;
                let miss = self.emit(Insn::Match {
                    pattern: index,
                    miss: 0,
                });
                if let Some(guard) = &case.guard {
                    self.expr(guard)?;
                    let failed = self.emit(Insn::JumpIfFalse(0));
                    to_body.push(self.emit(Insn::Jump(0)));
                    self.patch(failed);
                } else {
                    to_body.push(self.emit(Insn::Jump(0)));
                }
                self.patch(miss);
                self.depth = held;
            }
            let next = self.emit(Insn::Jump(0));
            for at in to_body {
                self.patch(at);
            }
            self.emit(Insn::Pop);
            self.expr(&case.body)?;
            ends.push(self.emit(Insn::Jump(0)));
            self.patch(next);
            self.depth = held;
            self.scopes.pop();
        }
        self.emit(Insn::Pop);
        match default {
            Some(default) => self.expr(default)?,
            None => {
                self.emit(Insn::Null);
            }
        }
        for at in ends {
            self.patch(at);
        }
        Ok(())
    }

    /// The names `pattern` captures, as the interpreter's matcher binds them.
    /// A capitalised name is a constructor, so it is not declared; a pattern
    /// that binds one anyway is an error when it runs.
    fn captures(&self, pattern: &Pattern, out: &mut Vec<String>) -> Compiled {
        fn add(out: &mut Vec<String>, name: &str) {
            if !out.iter().any(|known| known == name) {
                out.push(name.to_string());
            }
        }
        match pattern {
            Pattern::Const(expr) => match &expr.kind {
                ExprKind::Macro(_) => return self.refuse("a quoted pattern"),
                ExprKind::Object(fields) => {
                    for field in fields {
                        self.captures(&pattern_of_expr(&field.expr), out)?;
                    }
                }
                ExprKind::Binary {
                    op: BinaryOp::BitOr,
                    ..
                } => self.captures(&pattern_of_expr(expr), out)?,
                _ => {
                    let facts = walk::facts(expr);
                    if facts.this || facts.quoted || !facts.idents.is_disjoint(&self.bound) {
                        return self.refuse("a pattern that reads a local");
                    }
                }
            },
            Pattern::Var(name) => {
                let capturable = name.starts_with(|c: char| c.is_lowercase() || c == '_');
                if capturable && expr_enum_value(name).is_none() {
                    add(out, name);
                }
            }
            Pattern::Underscore | Pattern::Null => {}
            Pattern::Constructor { params, .. } => {
                for param in params {
                    self.captures(param, out)?;
                }
            }
            Pattern::Or(alternatives) => {
                for alternative in alternatives {
                    self.captures(alternative, out)?;
                }
            }
            Pattern::Array(items) => {
                for item in items {
                    self.captures(item, out)?;
                }
            }
            Pattern::ArrayRest { elements, rest } => {
                for element in elements {
                    self.captures(element, out)?;
                }
                if let Some(rest) = rest {
                    add(out, rest);
                }
            }
            Pattern::Object { fields } => {
                for (_, field) in fields {
                    self.captures(field, out)?;
                }
            }
            Pattern::Type { var, .. } => add(out, var),
            Pattern::Bind { name, pattern } => {
                self.captures(pattern, out)?;
                add(out, name);
            }
            Pattern::Extractor { expr, value } => {
                // The interpreter evaluates the extractor, with the value as `_`,
                // where the function's locals are not.
                let facts = walk::facts(expr);
                if facts.this
                    || facts.quoted
                    || facts
                        .idents
                        .iter()
                        .any(|name| name != "_" && self.bound.contains(name))
                {
                    return self.refuse("an extractor pattern that reads a local");
                }
                self.captures(value, out)?;
            }
        }
        Ok(())
    }

    fn loop_start(&mut self, continue_to: Option<u32>) {
        self.loops.push(LoopContext {
            depth: self.depth,
            continue_to,
            continues: Vec::new(),
            breaks: Vec::new(),
        });
    }

    fn loop_end(&mut self, continue_target: u32) {
        let context = self.loops.pop().expect("a loop");
        for at in context.continues {
            self.chunk.code[at] = Insn::Jump(continue_target);
        }
        for at in context.breaks {
            self.patch(at);
        }
    }

    fn while_loop(&mut self, cond: &Expr, body: &Expr) -> Compiled {
        let start = self.here();
        self.loop_start(Some(start));
        let exit = self.jump_when(cond, false)?;
        self.effect(body)?;
        self.emit(Insn::Jump(start));
        self.patch_all(&exit);
        self.loop_end(start);
        self.emit(Insn::Null);
        Ok(())
    }

    fn do_while(&mut self, body: &Expr, cond: &Expr) -> Compiled {
        let start = self.here();
        self.loop_start(None);
        self.effect(body)?;
        let test = self.here();
        let exit = self.jump_when(cond, false)?;
        self.emit(Insn::Jump(start));
        self.patch_all(&exit);
        self.loop_end(test);
        self.emit(Insn::Null);
        Ok(())
    }

    fn for_loop(&mut self, var: &str, key_var: Option<&str>, iter: &Expr, body: &Expr) -> Compiled {
        if key_var.is_some() {
            return self.refuse("a loop over keys and values");
        }
        if self.boxed.contains(var) {
            return self.refuse(format!(
                "a loop variable `{var}` that a function literal shares"
            ));
        }
        self.expr(iter)?;
        self.emit(Insn::IterStart);
        self.scopes.push(BTreeMap::new());
        let slot = self.define(var);
        let next = self.here();
        self.loop_start(Some(next));
        let exit = self.emit(Insn::IterNext { var: slot, exit: 0 });
        self.effect(body)?;
        self.emit(Insn::Jump(next));
        self.patch(exit);
        self.loop_end(next);
        self.scopes.pop();
        self.emit(Insn::IterEnd);
        self.emit(Insn::Null);
        Ok(())
    }

    /// Expands the call `name(args)` to a static method of the class where
    /// its body is one expression that reads nothing but its parameters.
    /// Returns whether it did.
    fn inline_call(&mut self, name: &str, call: &Expr, args: &[Expr]) -> bool {
        if self.inlining >= INLINE_DEPTH || self.this_field(name) {
            return false;
        }
        let Some(method) = (self.statics)(name) else {
            return false;
        };
        if method.params.len() != args.len() {
            return false;
        }
        let mark = self.mark();
        if self.expand(&method, call, args).is_ok() {
            return true;
        }
        self.rewind(&mark);
        false
    }

    fn expand(&mut self, method: &InlineMethod, call: &Expr, args: &[Expr]) -> Compiled {
        let Some(result) = returned(&method.body) else {
            return self.refuse("a method that is not one returned expression");
        };
        let facts = walk::facts(result);
        if facts.nodes > INLINE_NODES
            || facts.this
            || facts.quoted
            || facts.opaque
            || facts.loop_flow
            || facts.retains
            || !facts.assigned.is_empty()
            || !facts.declared.is_empty()
        {
            return self.refuse("a method too large or too involved to expand");
        }
        // The arguments are the caller's, and are all evaluated before any
        // parameter is bound.
        for (arg, (_, ty)) in args.iter().zip(&method.params) {
            self.value(arg)?;
            if let Some(ty) = ty {
                self.span = arg.span;
                let index = self.chunk.ty(ty);
                self.emit(Insn::Coerce(index));
            }
        }
        let outer = self.barrier;
        let added: Vec<String> = method
            .params
            .iter()
            .filter(|(name, _)| !self.bound.contains(name))
            .map(|(name, _)| name.clone())
            .collect();
        self.bound.extend(added.iter().cloned());
        self.scopes.push(BTreeMap::new());
        self.barrier = self.scopes.len() - 1;
        self.inlining += 1;
        let slots: Vec<u16> = method
            .params
            .iter()
            .map(|(name, _)| self.define(name))
            .collect();
        self.span = call.span;
        for slot in slots.iter().rev() {
            self.emit(Insn::Store(*slot));
        }
        let compiled = self.value(result).map(|()| {
            if let Some(ty) = &method.return_type {
                self.span = result.span;
                let index = self.chunk.ty(ty);
                self.emit(Insn::Coerce(index));
            }
        });
        self.inlining -= 1;
        self.barrier = outer;
        self.scopes.pop();
        for name in &added {
            self.bound.remove(name);
        }
        compiled
    }

    fn call(&mut self, call: &Expr, callee: &Expr, args: &[Expr]) -> Compiled {
        if args
            .iter()
            .any(|arg| matches!(arg.kind, ExprKind::Spread(_)))
        {
            return self.refuse("a spread argument");
        }
        if let ExprKind::Field { field, .. } = &callee.kind
            && matches!(field.as_str(), "bind" | "match")
        {
            return self.refuse("a call the interpreter reads as syntax");
        }
        if let ExprKind::Field { expr: base, .. } = &callee.kind
            && matches!(base.kind, ExprKind::Super)
        {
            return self.refuse("a call through super");
        }
        let nargs =
            u8::try_from(args.len()).or_else(|_| self.refuse("a call with many arguments"))?;
        match &callee.kind {
            ExprKind::Ident(name) if self.resolve(name).is_none() => {
                if self.inline_call(name, call, args) {
                    return Ok(());
                }
                if self.inlining > 0 && self.bound.contains(name) {
                    return self.refuse("a call that a name of the caller could shadow");
                }
                for arg in args {
                    self.value(arg)?;
                }
                self.span = call.span;
                let callee = self.chunk.expr(callee);
                self.emit(Insn::CallHost { callee, nargs });
            }
            ExprKind::Ident(name) if name == "trace" => {
                return self.refuse("a local named like a builtin");
            }
            ExprKind::Field {
                expr: base, field, ..
            } => {
                if self.hosted(base) {
                    let math = match (&base.kind, field.as_str(), args.len()) {
                        (ExprKind::Ident(name), "min", 2) if name == "Math" => Some(MathFn::Min),
                        (ExprKind::Ident(name), "max", 2) if name == "Math" => Some(MathFn::Max),
                        _ => None,
                    };
                    for arg in args {
                        self.value(arg)?;
                    }
                    self.span = call.span;
                    let callee = self.chunk.expr(callee);
                    match math {
                        Some(func) => self.emit(Insn::Math { func, callee }),
                        None => self.emit(Insn::CallHost { callee, nargs }),
                    };
                } else {
                    let field_base =
                        matches!(&base.kind, ExprKind::Ident(name) if self.this_field(name));
                    let element = field_base
                        || matches!(base.kind, ExprKind::Field { .. } | ExprKind::Index { .. });
                    let place = match &base.kind {
                        ExprKind::Ident(name) => match self.resolve(name) {
                            Some(slot) if self.is_boxed(slot) => slot | CELL_PLACE,
                            Some(slot) => slot,
                            None if field_base => WRITE_BACK,
                            None => NO_PLACE,
                        },
                        _ if element => WRITE_BACK,
                        _ => NO_PLACE,
                    };
                    // The write-back is `base = <the receiver the method returned>`.
                    let write_back = if element {
                        let updated = Expr {
                            kind: ExprKind::Ident(UPDATED.to_string()),
                            span: call.span,
                        };
                        let assign = Expr {
                            kind: ExprKind::Assign {
                                left: base.clone(),
                                op: AssignOp::Assign,
                                right: Box::new(updated),
                            },
                            span: call.span,
                        };
                        Some(self.scope_of(&assign)?)
                    } else {
                        None
                    };
                    // `text.charAt(index)` on two fields: the fused form decides the
                    // common case, and the code after it is the general one.
                    let fused = match (&base.kind, args) {
                        (ExprKind::Ident(text), [arg])
                            if matches!(field.as_str(), "charAt" | "charCodeAt")
                                && self.plain_this_field(text) =>
                        {
                            match &arg.kind {
                                ExprKind::Ident(index) if self.plain_this_field(index) => {
                                    Some((text.clone(), index.clone()))
                                }
                                _ => None,
                            }
                        }
                        _ => None,
                    };
                    let fused = fused.map(|(text, index)| {
                        self.span = call.span;
                        let text = self.chunk.string(&text);
                        let index = self.chunk.string(&index);
                        let text_cache = self.chunk.field_cache();
                        let index_cache = self.chunk.field_cache();
                        self.emit(Insn::ThisChar {
                            code: field == "charCodeAt",
                            text,
                            index,
                            text_cache,
                            index_cache,
                            skip: 0,
                        })
                    });
                    self.expr(base)?;
                    for arg in args {
                        self.value(arg)?;
                    }
                    self.span = call.span;
                    let name = self.chunk.string(field);
                    let fast = match (field.as_str(), nargs) {
                        ("push", 1) => Fast::ArrayPush,
                        ("charAt", 1) => Fast::CharAt,
                        ("charCodeAt", 1) => Fast::CharCodeAt,
                        _ => Fast::None,
                    };
                    let at = self.emit(Insn::CallMethod {
                        name,
                        nargs,
                        place,
                        fast,
                    });
                    if matches!(
                        base.kind,
                        ExprKind::Ident(_) | ExprKind::This | ExprKind::Field { .. }
                    ) {
                        let receiver = self.chunk.expr(base);
                        self.chunk.receivers.push((at as u32, receiver));
                    }
                    if let Some((expr, scope)) = write_back {
                        self.emit(Insn::WriteBack { expr, scope });
                    }
                    if let Some(at) = fused {
                        self.patch(at);
                    }
                }
            }
            _ => {
                self.expr(callee)?;
                for arg in args {
                    self.value(arg)?;
                }
                self.span = call.span;
                self.emit(Insn::CallValue(nargs));
            }
        }
        Ok(())
    }
}

/// The operator a compound assignment applies.
fn compound_operator(op: &AssignOp) -> BinaryOp {
    match op {
        AssignOp::AddAssign => BinaryOp::Add,
        AssignOp::SubAssign => BinaryOp::Sub,
        AssignOp::MulAssign => BinaryOp::Mul,
        AssignOp::DivAssign => BinaryOp::Div,
        AssignOp::ModAssign => BinaryOp::Mod,
        AssignOp::AndAssign => BinaryOp::BitAnd,
        AssignOp::OrAssign => BinaryOp::BitOr,
        AssignOp::XorAssign => BinaryOp::BitXor,
        AssignOp::ShlAssign => BinaryOp::Shl,
        AssignOp::ShrAssign => BinaryOp::Shr,
        AssignOp::UshrAssign => BinaryOp::Ushr,
        AssignOp::Assign => unreachable!("a plain assignment applies no operator"),
    }
}
