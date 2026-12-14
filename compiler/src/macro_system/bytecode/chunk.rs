//! A compiled function body.

use super::insn::Insn;
use crate::macro_system::interpreter::{expr_enum_value, pattern_of_expr};
use crate::macro_system::object_fields::{FieldCache, Shape};
use crate::macro_system::value::{MacroValue, Primitive};
use crate::tast::SourceLocation;
use parser::{BinaryOp, Expr, ExprKind, Pattern, Span, Type};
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
    /// The basic type each of `types` names, if it is one.
    pub type_primitives: Vec<Option<Primitive>>,
    /// The field names of each object literal, in evaluation order.
    pub shapes: Vec<Arc<Shape>>,
    /// One for each `GetField`, where it found its field last.
    pub field_caches: Vec<FieldCache>,
    /// The `switch` patterns, each with the names it captures and their locals,
    /// and what the VM can tell of it without the interpreter.
    pub patterns: Vec<(Pattern, Vec<(String, u16)>, Quick)>,
    pub scopes: Vec<Scope>,
    /// Parameters occupy the first slots.
    pub param_count: u16,
    pub local_count: u16,
    /// Some locals are in cells.
    pub has_cells: bool,
    /// The syntax the compiler left to the interpreter, and why.
    pub delegated: Vec<(String, String)>,
    /// For a `CallMethod` at an instruction, the `exprs` index of its receiver's
    /// syntax, when that is a name or a field path.
    pub receivers: Vec<(u32, u16)>,
    /// Where each instruction is, for the file the chunk first ran in.
    pub(crate) locations: OnceLock<(Option<String>, Vec<SourceLocation>)>,
}

impl Chunk {
    /// The syntax of the receiver of the `CallMethod` at `ip`, if recorded.
    pub fn receiver_at(&self, ip: u32) -> Option<&Arc<Expr>> {
        self.receivers
            .iter()
            .find(|(at, _)| *at == ip)
            .map(|(_, expr)| &self.exprs[*expr as usize])
    }

    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            code: Vec::new(),
            spans: Vec::new(),
            constants: Vec::new(),
            exprs: Vec::new(),
            types: Vec::new(),
            type_primitives: Vec::new(),
            shapes: Vec::new(),
            field_caches: Vec::new(),
            patterns: Vec::new(),
            scopes: Vec::new(),
            param_count: 0,
            local_count: 0,
            has_cells: false,
            delegated: Vec::new(),
            receivers: Vec::new(),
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
        self.patterns
            .push((pattern.clone(), captures, Quick::of(pattern)));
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
        self.type_primitives.push(Primitive::of(ty));
        u16::try_from(self.types.len() - 1).expect("type pool overflow")
    }
}

/// What the VM decides about a pattern against a value without the
/// interpreter's matcher, for the patterns that capture nothing.
#[derive(Debug, Clone)]
pub enum Quick {
    /// Nothing: the interpreter's matcher decides.
    No,
    /// `_`.
    Always,
    /// `null`.
    Null,
    /// Literals, alone or alternatives: a value equal to one of them matches.
    Literals(Vec<MacroValue>),
    /// A constructor named without arguments, such as `OpAdd`.
    Nullary(Arc<str>),
    /// A constructor with arguments: an enum value of another name does not
    /// match, and any other value is for the matcher.
    Variant(Arc<str>),
}

impl Quick {
    pub fn of(pattern: &Pattern) -> Self {
        match pattern {
            Pattern::Underscore => Self::Always,
            Pattern::Null => Self::Null,
            Pattern::Var(name) if expr_enum_value(name).is_some() => {
                Self::Nullary(Arc::from(name.as_str()))
            }
            Pattern::Const(expr) => match &expr.kind {
                ExprKind::Int(number) => Self::Literals(vec![MacroValue::Int(*number)]),
                ExprKind::Float(number) => Self::Literals(vec![MacroValue::Float(*number)]),
                ExprKind::String(text) => {
                    Self::Literals(vec![MacroValue::String(Arc::from(text.as_str()))])
                }
                ExprKind::Bool(flag) => Self::Literals(vec![MacroValue::Bool(*flag)]),
                ExprKind::Binary {
                    op: BinaryOp::BitOr,
                    ..
                } => Self::of(&pattern_of_expr(expr)),
                _ => Self::No,
            },
            Pattern::Or(alternatives) => {
                let mut all = Vec::new();
                for alternative in alternatives {
                    match Self::of(alternative) {
                        Self::Literals(items) => all.extend(items),
                        _ => return Self::No,
                    }
                }
                if all.is_empty() {
                    Self::No
                } else {
                    Self::Literals(all)
                }
            }
            Pattern::Constructor { path, .. } => Self::Variant(Arc::from(path.name.as_str())),
            _ => Self::No,
        }
    }

    /// Whether `value` matches, when that is known.
    #[inline]
    pub fn decide(&self, value: &MacroValue) -> Option<bool> {
        match self {
            Self::No => None,
            Self::Always => Some(true),
            Self::Null => Some(matches!(value, MacroValue::Null)),
            Self::Literals(items) => Some(items.iter().any(|item| value == item)),
            Self::Nullary(name) => Some(matches!(
                value,
                MacroValue::Enum(_, variant, args) if **variant == **name && args.is_empty()
            )),
            Self::Variant(name) => match value {
                MacroValue::Enum(_, variant, _) if **variant != **name => Some(false),
                _ => None,
            },
        }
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
