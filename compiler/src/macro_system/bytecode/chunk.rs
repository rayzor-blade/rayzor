//! A compiled function body.

use super::insn::Insn;
use crate::macro_system::object_fields::{FieldCache, Shape};
use crate::macro_system::value::MacroValue;
use crate::tast::SourceLocation;
use parser::{Expr, ExprKind, Pattern, Span, Type};
use std::sync::{Arc, OnceLock};

/// A local an expression evaluated by the interpreter reads.
#[derive(Debug, Clone)]
pub struct ScopedLocal {
    pub name: String,
    pub slot: u16,
    /// A method is called on it somewhere in the function.
    pub receiver: bool,
    /// Its value is in a cell that function literals share, not in the slot.
    pub boxed: bool,
}

/// The locals one `EvalScoped` copies in and out.
#[derive(Debug, Clone)]
pub struct Scope {
    pub locals: Vec<ScopedLocal>,
    /// The expression builds a function that keeps these locals.
    pub retains: bool,
}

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
    /// The field names of each object literal, in evaluation order.
    pub shapes: Vec<Arc<Shape>>,
    /// One for each `GetField`, where it found its field last.
    pub field_caches: Vec<FieldCache>,
    /// The `switch` patterns, each with the names it captures and their locals.
    pub patterns: Vec<(Pattern, Vec<(String, u16)>)>,
    pub scopes: Vec<Scope>,
    /// Parameters occupy the first slots.
    pub param_count: u16,
    pub local_count: u16,
    /// Some locals are in cells.
    pub has_cells: bool,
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
            shapes: Vec::new(),
            field_caches: Vec::new(),
            patterns: Vec::new(),
            scopes: Vec::new(),
            param_count: 0,
            local_count: 0,
            has_cells: false,
            locations: OnceLock::new(),
        }
    }

    /// A cache for one field read site.
    pub fn field_cache(&mut self) -> u16 {
        self.field_caches.push(FieldCache::default());
        u16::try_from(self.field_caches.len() - 1).expect("field cache overflow")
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

    /// `names` must all differ.
    pub fn shape(&mut self, names: &[String]) -> u16 {
        self.shapes.push(Shape::of(names));
        u16::try_from(self.shapes.len() - 1).expect("shape pool overflow")
    }

    pub fn scope(&mut self, locals: Vec<ScopedLocal>, retains: bool) -> u16 {
        self.scopes.push(Scope { locals, retains });
        u16::try_from(self.scopes.len() - 1).expect("scope pool overflow")
    }

    pub fn pattern(&mut self, pattern: &Pattern, captures: Vec<(String, u16)>) -> u16 {
        self.patterns.push((pattern.clone(), captures));
        u16::try_from(self.patterns.len() - 1).expect("pattern pool overflow")
    }

    /// The syntax the interpreter evaluates for this chunk, one name per site.
    pub fn scoped_kinds(&self) -> Vec<String> {
        self.code
            .iter()
            .filter_map(|insn| match insn {
                Insn::EvalScoped { expr, .. } => Some(site_name(&self.exprs[*expr as usize])),
                _ => None,
            })
            .collect()
    }

    pub fn ty(&mut self, ty: &Type) -> u16 {
        self.types.push(ty.clone());
        u16::try_from(self.types.len() - 1).expect("type pool overflow")
    }
}

fn head(kind: &ExprKind) -> String {
    let debug = format!("{kind:?}");
    debug
        .split([' ', '(', '{'])
        .next()
        .unwrap_or_default()
        .to_string()
}

/// A short name for the syntax of `expr`, for traces and profiles.
pub(super) fn site_name(expr: &Expr) -> String {
    match &expr.kind {
        ExprKind::Call { expr: callee, .. } => match &callee.kind {
            ExprKind::Field { field, .. } => format!("Call.{field}"),
            ExprKind::Ident(name) => format!("Call:{name}"),
            other => format!("Call<{}>", head(other)),
        },
        ExprKind::Assign { left, .. } => format!("Assign.{}", head(&left.kind)),
        ExprKind::Ident(name) => format!("Ident:{name}"),
        ExprKind::Field { field, .. } => format!("Field.{field}"),
        other => head(other),
    }
}
