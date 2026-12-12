//! Bytecode VM for the macro interpreter.
//!
//! A function body that gets hot is compiled to a flat instruction array and
//! run by a stack machine, with locals in slots. The VM runs control flow,
//! locals and number arithmetic itself; everything else is the interpreter's,
//! called on values, so both engines have one set of rules. A body the
//! compiler cannot express stays on the interpreter, and a run is never
//! repeated on the interpreter after it has started.
//!
//! - `insn`: the instruction set
//! - `chunk`: a compiled body and its pools
//! - `walk`: what syntax names and binds
//! - `compiler`: syntax to `Chunk`
//! - `vm`: the stack machine

pub mod chunk;
pub mod compiler;
pub mod insn;
pub mod vm;
mod walk;

pub use chunk::{Chunk, Scope, ScopedLocal};
pub use compiler::{BytecodeCompiler, CompileError, InlineMethod, UPDATED};
pub(crate) use vm::Iter;
pub use vm::MacroVm;
