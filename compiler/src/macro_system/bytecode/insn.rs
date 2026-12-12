//! Instructions of the macro bytecode VM.
//!
//! A chunk is a flat `Vec<Insn>`; jump targets are indices into it. Locals are
//! the first `local_count` stack slots and the operand stack grows above them.

use parser::{BinaryOp, UnaryOp};

/// Marks a method call whose receiver is not a local.
pub const NO_PLACE: u16 = u16::MAX;

/// Marks a method call whose receiver is a field or an element: a following
/// `WriteBack` stores the receiver the method returns.
pub const WRITE_BACK: u16 = u16::MAX - 1;

/// Set on the `place` of a method call whose receiver is a shared local: the
/// rest of the value is the local's slot, and the receiver the method returns
/// goes to its cell. Locals are below it.
pub const CELL_PLACE: u16 = 0x4000;

/// A method the VM runs itself when the receiver has the type that has it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fast {
    None,
    /// `array.push(x)`
    ArrayPush,
    /// `string.charAt(i)`
    CharAt,
    /// `string.charCodeAt(i)`
    CharCodeAt,
}

/// A `Math` function the VM runs itself on numbers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MathFn {
    Min,
    Max,
}

#[derive(Debug, Clone, Copy)]
pub enum Insn {
    /// Push `constants[i]`.
    Const(u16),
    Null,
    True,
    False,
    Int(i64),
    Pop,
    Dup,
    /// Push local `slot`.
    Load(u16),
    /// Pop into local `slot`.
    Store(u16),
    /// Move local `slot`, which holds a fresh value, into a new cell that
    /// function literals can share. The slot holds nothing afterwards.
    BoxLocal(u16),
    /// Push the value in the cell of local `slot`.
    LoadCell(u16),
    /// Pop into the cell of local `slot`.
    StoreCell(u16),
    /// Pop right and left, push `left op right`.
    Binary(BinaryOp),
    /// `current op= right` on `[right, current]`.
    Compound(BinaryOp),
    /// Pop one value, push `op value`; never an increment or decrement.
    Unary(UnaryOp),
    /// `local op value`, for an `op` the VM computes on two integers: when the
    /// local holds an Int push the result, and otherwise apply `op` as `Binary` does.
    LocalInt {
        op: BinaryOp,
        slot: u16,
        value: i32,
    },
    /// `++x`, `x--`, ... on a local; pushes the expression's value when `wanted`.
    IncDec {
        slot: u16,
        incr: bool,
        pre: bool,
        wanted: bool,
    },
    Jump(u32),
    /// Pop; jump when the value is falsy.
    JumpIfFalse(u32),
    /// Pop; jump when the value is truthy.
    JumpIfTrue(u32),
    /// `local op value` as `LocalInt` computes it, for a comparison `op`; jump
    /// to `target` when the result is truthy if `when` and falsy otherwise.
    /// Pushes nothing.
    LocalIntJump {
        op: BinaryOp,
        slot: u16,
        value: i32,
        when: bool,
        target: u32,
    },
    /// `&&`: when the left operand is a falsy Bool or Null, replace it with
    /// `false` and jump; otherwise leave it.
    AndShort(u32),
    /// `||`: when the left operand is a truthy Bool or Null, replace it with
    /// `true` and jump; otherwise leave it.
    OrShort(u32),
    /// Pop the result and leave the chunk.
    Return,
    /// Pop `nargs` arguments and the callee, call it.
    CallValue(u8),
    /// Pop `nargs` arguments and the receiver; call a method. `place` is the
    /// receiver's local, which an abstract method may reassign.
    CallMethod {
        name: u16,
        nargs: u8,
        place: u16,
        fast: Fast,
    },
    /// Pop `nargs` arguments, call the callee `exprs[callee]` names.
    CallHost {
        callee: u16,
        nargs: u8,
    },
    /// Push the value of `exprs[i]`, evaluated by the interpreter.
    EvalHost(u16),
    /// `left == Ctor` and `left != Ctor` on `[left]`, for the bare name
    /// `constants[name]`: when `left` is an enum value with a constructor of
    /// that name and no arguments, push it and jump to `skip`; otherwise go on
    /// to the code that evaluates the name.
    HintName {
        name: u16,
        skip: u32,
    },
    /// `base.name`; `length` marks a field named `length`, and `cache` is the
    /// site's entry in the chunk's field caches.
    GetField {
        name: u16,
        length: bool,
        cache: u16,
    },
    /// Pop a value into the field `name` of local `slot`.
    SetLocalField {
        slot: u16,
        name: u16,
        cache: u16,
    },
    /// `local.name` for a local `slot`, read without copying the local.
    GetLocalField {
        slot: u16,
        name: u16,
        length: bool,
        cache: u16,
    },
    /// Push the `this` of the running method.
    This,
    /// The bare name `name`, a field of the method's class: push that field of
    /// `this`, or the value `exprs[expr]` names where `this` has none.
    ThisName {
        name: u16,
        cache: u16,
        expr: u16,
    },
    /// Pop into the field `name` of `this` when it has one, or assign to the
    /// bare name `exprs[expr]` as the interpreter does.
    SetThisName {
        name: u16,
        cache: u16,
        expr: u16,
    },
    /// `++x`, `x--`, ... on a bare name that is a field of the method's class;
    /// where `this` has no number in it, the value of the whole expression
    /// `exprs[expr]`, which the interpreter evaluates. Pushes the value when `wanted`.
    IncDecThis {
        name: u16,
        cache: u16,
        expr: u16,
        incr: bool,
        pre: bool,
        wanted: bool,
    },
    /// `index op text.length` for the bare names `index` and `text` of the
    /// method's class and a comparison `op`: when `this` holds an Int in `index`
    /// and a String in `text`, push the Bool and jump to `skip`; otherwise go on
    /// to the code that evaluates the comparison.
    ThisLength {
        op: BinaryOp,
        index: u16,
        text: u16,
        index_cache: u16,
        text_cache: u16,
        skip: u32,
    },
    /// `text.charAt(index)`, or `text.charCodeAt(index)` when `code`, for the
    /// bare names `text` and `index` of the method's class: when `this` holds a
    /// String in `text` and an Int in `index`, push the result and jump to
    /// `skip`; otherwise go on to the code that evaluates the call.
    ThisChar {
        code: bool,
        text: u16,
        index: u16,
        text_cache: u16,
        index_cache: u16,
        skip: u32,
    },
    /// Pop into the field `name` of `this`, which gains it when it has none.
    SetThisField {
        name: u16,
        cache: u16,
    },
    /// `Math.f(a, b)`, or the call `exprs[callee]` where `Math` is not the standard one.
    Math {
        func: MathFn,
        callee: u16,
    },
    GetIndex,
    /// Pop `n` values into an Array.
    MakeArray(u16),
    /// Pop `count` values into an Object whose field names are `shapes[shape]`.
    MakeObject {
        shape: u16,
        count: u16,
    },
    /// Pop `n` key/value pairs (value on top of its key) into a Map.
    MakeMap(u16),
    /// Match the top value, which stays, against `patterns[i]`: store what the
    /// pattern captures in its locals, or jump to `miss`.
    Match {
        pattern: u16,
        miss: u32,
    },
    /// Push the value of `exprs[expr]`, which the interpreter evaluates with
    /// the locals of `scopes[scope]` copied in, and copies back out.
    EvalScoped {
        expr: u16,
        scope: u16,
    },
    /// After a `CallMethod` marked `WRITE_BACK`: when the method changed an
    /// abstract receiver, the interpreter assigns it to the place
    /// `exprs[expr]` names, with the locals of `scopes[scope]` copied in.
    WriteBack {
        expr: u16,
        scope: u16,
    },
    /// Convert the top value to `types[i]`.
    Coerce(u16),
    /// Pop an iterable and start iterating it.
    IterStart,
    /// Store the next item in `var`, or jump to `exit` when there is none.
    IterNext {
        var: u16,
        exit: u32,
    },
    /// Drop the innermost iteration.
    IterEnd,
}

impl Insn {
    /// How the instruction changes the operand stack depth.
    pub fn effect(self) -> i32 {
        use Insn::*;
        match self {
            Const(_)
            | Null
            | True
            | False
            | Int(_)
            | Dup
            | Load(_)
            | LoadCell(_)
            | GetLocalField { .. }
            | This
            | ThisName { .. }
            | EvalHost(_)
            | EvalScoped { .. } => 1,
            IncDecThis { wanted, .. } | IncDec { wanted, .. } => i32::from(wanted),
            LocalInt { .. } => 1,
            Pop
            | Store(_)
            | StoreCell(_)
            | Binary(_)
            | Compound(_)
            | JumpIfFalse(_)
            | JumpIfTrue(_)
            | SetLocalField { .. }
            | SetThisName { .. }
            | SetThisField { .. }
            | Return
            | GetIndex
            | IterStart
            | Math { .. } => -1,
            Unary(_)
            | BoxLocal(_)
            | Jump(_)
            | AndShort(_)
            | OrShort(_)
            | GetField { .. }
            | Coerce(_)
            | WriteBack { .. }
            | Match { .. }
            | HintName { .. }
            | ThisLength { .. }
            | ThisChar { .. }
            | LocalIntJump { .. }
            | IterNext { .. }
            | IterEnd => 0,
            CallValue(nargs) => -(nargs as i32),
            CallMethod { nargs, .. } => -(nargs as i32),
            CallHost { nargs, .. } => 1 - nargs as i32,
            MakeArray(count) => 1 - count as i32,
            MakeObject { count, .. } => 1 - count as i32,
            MakeMap(pairs) => 1 - 2 * pairs as i32,
        }
    }
}
