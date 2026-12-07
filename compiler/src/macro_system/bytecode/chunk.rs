//! A compiled function body.

use super::insn::Insn;
use crate::macro_system::value::MacroValue;
use crate::tast::SourceLocation;
use parser::{Expr, Span, Type};
use std::sync::{Arc, OnceLock};

#[derive(Debug, Clone)]
pub struct Chunk {
    pub name: String,
    pub code: Vec<Insn>,
    /// The source span of each instruction.
    pub spans: Vec<Span>,
    pub constants: Vec<MacroValue>,
    /// Syntax the interpreter evaluates or resolves a call against.
    pub exprs: Vec<Arc<Expr>>,
    pub types: Vec<Type>,
    /// Parameters occupy the first slots.
    pub param_count: u16,
    pub local_count: u16,
    /// Where each instruction is, for the file the chunk first ran in.
    pub(crate) locations: OnceLock<(Option<String>, Vec<SourceLocation>)>,
}

impl Chunk {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            code: Vec::new(),
            spans: Vec::new(),
            constants: Vec::new(),
            exprs: Vec::new(),
            types: Vec::new(),
            param_count: 0,
            local_count: 0,
            locations: OnceLock::new(),
        }
    }

    pub fn constant(&mut self, value: MacroValue) -> u16 {
        self.constants.push(value);
        u16::try_from(self.constants.len() - 1).expect("constant pool overflow")
    }

    pub fn string(&mut self, text: &str) -> u16 {
        let found = self
            .constants
            .iter()
            .position(|known| matches!(known, MacroValue::String(known) if &**known == text));
        match found {
            Some(index) => index as u16,
            None => self.constant(MacroValue::String(Arc::from(text))),
        }
    }

    pub fn expr(&mut self, expr: &Expr) -> u16 {
        self.exprs.push(Arc::new(expr.clone()));
        u16::try_from(self.exprs.len() - 1).expect("expression pool overflow")
    }

    pub fn ty(&mut self, ty: &Type) -> u16 {
        self.types.push(ty.clone());
        u16::try_from(self.types.len() - 1).expect("type pool overflow")
    }
}
