//! AST to TAST Lowering
//!
//! This module converts the parser's AST representation into the compiler's
//! Typed Abstract Syntax Tree (TAST) representation, handling:
//! - Symbol resolution and creation
//! - Type annotation processing
//! - Scope management
//! - Error collection and reporting
//!
//! ## Error Recovery
//!
//! This module implements error recovery to collect all errors within a file
//! before stopping compilation. When lowering encounters errors, it:
//! - Collects errors in `collected_errors` and `context.errors` vectors
//! - Continues processing to find additional errors
//! - Returns all collected errors to the pipeline
//!
//! **Implementation Details**:
//! - Top-level declarations (imports, using, module fields, type declarations) use error collection
//! - Expression-level and function body errors still use early returns (future enhancement)
//! - The pipeline extracts all errors from `context.errors` when lowering fails
//!
//! **Future Enhancement**: Extend error recovery into function bodies and expressions
//! to collect all errors within individual functions. This requires placeholder values
//! for failed expressions to maintain type safety.

use crate::tast::node::HasSourceLocation;
use crate::tast::{core::*, node::MemoryEffects, node::*, type_resolution, *};
use parser::{
    AbstractDecl, BinaryOp, BlockElement, ClassDecl, ClassField, ClassFieldKind, EnumConstructor,
    EnumDecl, Expr, ExprKind, Function, FunctionParam, HaxeFile, Import, InterfaceDecl, Metadata,
    Modifier, ModuleField, Package, StringPart, Type, TypeDeclaration, TypeParam, TypedefDecl,
    UnaryOp, Using,
};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fmt;
use std::rc::Rc;
use tracing::warn;

/// Record every `this.<field> = <param>` (or bare `<field> = <param>`) in an
/// expression tree, marking a parameter ambiguous once it is seen feeding a
/// second field.
fn collect_this_field_stores<'a>(
    expr: &'a Expr,
    params: &std::collections::BTreeSet<&str>,
    out: &mut BTreeMap<&'a str, Option<&'a str>>,
) {
    if let ExprKind::Assign { left, right, .. } = &expr.kind {
        if let ExprKind::Ident(name) = &right.kind {
            let field = match &left.kind {
                ExprKind::Field {
                    expr: recv, field, ..
                } if matches!(recv.kind, ExprKind::This) => Some(field.as_str()),
                ExprKind::Ident(field) if !params.contains(field.as_str()) => Some(field.as_str()),
                _ => None,
            };
            if let Some(field) = field.filter(|_| params.contains(name.as_str())) {
                out.entry(name.as_str())
                    .and_modify(|slot| {
                        if slot.is_some_and(|f| f != field) {
                            *slot = None;
                        }
                    })
                    .or_insert(Some(field));
            }
        }
    }
    // Recursion covers the block-shaped containers a body uses, and `return`,
    // because a brace-less setter puts the store inside one:
    // `function set_high(x) return this.high = x;`. Missing that left the
    // parameter Dynamic, and storing a Dynamic into an Int32 field writes
    // eight bytes into four.
    //
    // Anything else yields no inference, which leaves the parameter Dynamic --
    // the same answer as before, never a wrong one.
    match &expr.kind {
        ExprKind::Return(Some(inner)) => {
            collect_this_field_stores(inner, params, out);
        }
        ExprKind::Block(elements) => {
            for element in elements {
                if let BlockElement::Expr(e) = element {
                    collect_this_field_stores(e, params, out);
                }
            }
        }
        ExprKind::If {
            then_branch,
            else_branch,
            ..
        } => {
            collect_this_field_stores(then_branch, params, out);
            if let Some(e) = else_branch {
                collect_this_field_stores(e, params, out);
            }
        }
        ExprKind::While { body, .. } | ExprKind::For { body, .. } => {
            collect_this_field_stores(body, params, out);
        }
        _ => {}
    }
}

/// Record every call on this class -- `m(..)`, `this.m(..)`, `Cls.m(..)` --
/// that passes a parameter unchanged as `(method, argument index)`, and every
/// declaration that shadows a parameter. Nested functions are not entered:
/// their own parameters can shadow, and their bodies type separately.
fn collect_param_call_uses<'a>(
    expr: &'a Expr,
    params: &std::collections::BTreeSet<&str>,
    class_name: &str,
    uses: &mut BTreeMap<&'a str, Vec<(&'a str, usize)>>,
    shadowed: &mut std::collections::BTreeSet<&'a str>,
) {
    let mut visit = |e: &'a Expr,
                     uses: &mut BTreeMap<&'a str, Vec<(&'a str, usize)>>,
                     shadowed: &mut std::collections::BTreeSet<&'a str>| {
        collect_param_call_uses(e, params, class_name, uses, shadowed)
    };
    match &expr.kind {
        ExprKind::Call { expr: callee, args } => {
            let method = match &callee.kind {
                ExprKind::Ident(name) => Some(name.as_str()),
                ExprKind::Field {
                    expr: recv, field, ..
                } => match &recv.kind {
                    ExprKind::This => Some(field.as_str()),
                    ExprKind::Ident(cls) if cls == class_name => Some(field.as_str()),
                    _ => None,
                },
                _ => None,
            };
            if let Some(method) = method {
                for (i, arg) in args.iter().enumerate() {
                    if let ExprKind::Ident(name) = &arg.kind {
                        if params.contains(name.as_str()) {
                            uses.entry(name.as_str()).or_default().push((method, i));
                        }
                    }
                }
            }
            visit(callee, uses, shadowed);
            for arg in args {
                visit(arg, uses, shadowed);
            }
        }
        ExprKind::Var {
            name, expr: init, ..
        }
        | ExprKind::Final {
            name, expr: init, ..
        } => {
            if params.contains(name.as_str()) {
                shadowed.insert(name.as_str());
            }
            if let Some(init) = init {
                visit(init, uses, shadowed);
            }
        }
        ExprKind::For {
            var,
            key_var,
            iter,
            body,
        } => {
            if params.contains(var.as_str()) {
                shadowed.insert(var.as_str());
            }
            if let Some(k) = key_var {
                if params.contains(k.as_str()) {
                    shadowed.insert(k.as_str());
                }
            }
            visit(iter, uses, shadowed);
            visit(body, uses, shadowed);
        }
        ExprKind::Try {
            expr: body,
            catches,
            finally_block,
        } => {
            visit(body, uses, shadowed);
            for c in catches {
                if params.contains(c.var.as_str()) {
                    shadowed.insert(c.var.as_str());
                }
                if let Some(f) = &c.filter {
                    visit(f, uses, shadowed);
                }
                visit(&c.body, uses, shadowed);
            }
            if let Some(f) = finally_block {
                visit(f, uses, shadowed);
            }
        }
        ExprKind::Switch {
            expr: subject,
            cases,
            default,
        } => {
            visit(subject, uses, shadowed);
            for case in cases {
                if let Some(g) = &case.guard {
                    visit(g, uses, shadowed);
                }
                visit(&case.body, uses, shadowed);
            }
            if let Some(d) = default {
                visit(d, uses, shadowed);
            }
        }
        ExprKind::Block(elements) => {
            for element in elements {
                if let BlockElement::Expr(e) = element {
                    visit(e, uses, shadowed);
                }
            }
        }
        ExprKind::If {
            cond,
            then_branch,
            else_branch,
        } => {
            visit(cond, uses, shadowed);
            visit(then_branch, uses, shadowed);
            if let Some(e) = else_branch {
                visit(e, uses, shadowed);
            }
        }
        ExprKind::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            visit(cond, uses, shadowed);
            visit(then_expr, uses, shadowed);
            visit(else_expr, uses, shadowed);
        }
        ExprKind::While { cond, body } | ExprKind::DoWhile { body, cond } => {
            visit(cond, uses, shadowed);
            visit(body, uses, shadowed);
        }
        ExprKind::Binary { left, right, .. } | ExprKind::Assign { left, right, .. } => {
            visit(left, uses, shadowed);
            visit(right, uses, shadowed);
        }
        ExprKind::Index { expr: base, index } => {
            visit(base, uses, shadowed);
            visit(index, uses, shadowed);
        }
        ExprKind::New { args, .. } | ExprKind::Array(args) | ExprKind::Tuple(args) => {
            for arg in args {
                visit(arg, uses, shadowed);
            }
        }
        ExprKind::Map(pairs) => {
            for (k, v) in pairs {
                visit(k, uses, shadowed);
                visit(v, uses, shadowed);
            }
        }
        ExprKind::Object(fields) => {
            for f in fields {
                visit(&f.expr, uses, shadowed);
            }
        }
        ExprKind::StringInterpolation(parts) => {
            for part in parts {
                if let StringPart::Interpolation(e) = part {
                    visit(e, uses, shadowed);
                }
            }
        }
        ExprKind::Return(Some(inner)) => visit(inner, uses, shadowed),
        ExprKind::Field { expr: inner, .. }
        | ExprKind::Unary { expr: inner, .. }
        | ExprKind::Throw(inner)
        | ExprKind::Cast { expr: inner, .. }
        | ExprKind::TypeCheck { expr: inner, .. }
        | ExprKind::Untyped(inner)
        | ExprKind::Meta { expr: inner, .. }
        | ExprKind::Paren(inner)
        | ExprKind::Inline(inner) => visit(inner, uses, shadowed),
        _ => {}
    }
}

/// What an operator use says about an unannotated parameter, the way Haxe
/// unifies the monomorph: arithmetic, comparison, bit ops, `++`, `-x` and an
/// array index make it Int; `"s" + p` makes it String; a condition or `!p`
/// makes it Bool; `var x:T = p` and `return p` take the declared type.
#[derive(Clone, Copy, Debug)]
enum ParamUse<'a> {
    Int,
    Float,
    Bool,
    String,
    Hint(&'a Type),
    /// Stored into a field or indexed element with a declared type.
    StoredIn(&'a Expr),
    /// Matched against an enum constructor pattern: that constructor's enum,
    /// with the cases whose bindings can bind its type arguments.
    EnumOf(&'a str, &'a [parser::Case]),
}

/// The parameter an expression names: the parameter itself, or a local
/// declared as a plain copy of it (`var i = from`), whose uses are its uses.
fn param_ident<'a>(expr: &'a Expr, params: &BTreeMap<&'a str, &'a str>) -> Option<&'a str> {
    match &expr.kind {
        ExprKind::Ident(name) => params.get(name.as_str()).copied(),
        ExprKind::Paren(inner) => param_ident(inner, params),
        _ => None,
    }
}

/// Extend `names` (name -> parameter) with every `var x = <name>` copy in
/// the tree, to a fixpoint. A hinted or reassigned declaration is not a copy.
fn collect_param_copies<'a>(expr: &'a Expr, names: &mut BTreeMap<&'a str, &'a str>) -> bool {
    let mut changed = false;
    let mut visit =
        |e: &'a Expr, names: &mut BTreeMap<&'a str, &'a str>| collect_param_copies(e, names);
    match &expr.kind {
        ExprKind::Var {
            name,
            type_hint: None,
            expr: Some(init),
            ..
        }
        | ExprKind::Final {
            name,
            type_hint: None,
            expr: Some(init),
            ..
        } => {
            if let Some(p) = param_ident(init, names) {
                if !names.contains_key(name.as_str()) {
                    names.insert(name.as_str(), p);
                    changed = true;
                }
            }
        }
        ExprKind::Var { name, .. } | ExprKind::Final { name, .. } => {
            // A declaration that shadows a tracked name ends its tracking.
            if names
                .get(name.as_str())
                .is_some_and(|p| *p != name.as_str())
            {
                names.remove(name.as_str());
                changed = true;
            }
        }
        ExprKind::Block(elements) => {
            for element in elements {
                if let BlockElement::Expr(e) = element {
                    changed |= visit(e, names);
                }
            }
        }
        ExprKind::If {
            cond,
            then_branch,
            else_branch,
        } => {
            changed |= visit(cond, names);
            changed |= visit(then_branch, names);
            if let Some(e) = else_branch {
                changed |= visit(e, names);
            }
        }
        ExprKind::While { cond, body } | ExprKind::DoWhile { body, cond } => {
            changed |= visit(cond, names);
            changed |= visit(body, names);
        }
        ExprKind::For { body, .. } => changed |= visit(body, names),
        ExprKind::Try {
            expr: body,
            catches,
            finally_block,
        } => {
            changed |= visit(body, names);
            for c in catches {
                changed |= visit(&c.body, names);
            }
            if let Some(f) = finally_block {
                changed |= visit(f, names);
            }
        }
        ExprKind::Switch { cases, default, .. } => {
            for case in cases {
                changed |= visit(&case.body, names);
            }
            if let Some(d) = default {
                changed |= visit(d, names);
            }
        }
        _ => {}
    }
    changed
}

/// What a literal case pattern says about the subject it is matched against.
fn literal_pattern_use(pattern: &parser::Pattern) -> Option<ParamUse<'static>> {
    match pattern {
        parser::Pattern::Const(value) => match &value.kind {
            ExprKind::Int(_) => Some(ParamUse::Int),
            ExprKind::Float(_) => Some(ParamUse::Float),
            ExprKind::String(_) => Some(ParamUse::String),
            ExprKind::Bool(_) => Some(ParamUse::Bool),
            _ => None,
        },
        parser::Pattern::Or(items) => items.iter().find_map(literal_pattern_use),
        parser::Pattern::Bind { pattern, .. } => literal_pattern_use(pattern),
        _ => None,
    }
}

fn operand_use(
    expr: &Expr,
    strings: &std::collections::BTreeSet<String>,
) -> Option<ParamUse<'static>> {
    match &expr.kind {
        ExprKind::Int(_) => Some(ParamUse::Int),
        ExprKind::Float(_) => Some(ParamUse::Float),
        ExprKind::String(_) | ExprKind::StringInterpolation(_) => Some(ParamUse::String),
        ExprKind::Bool(_) => Some(ParamUse::Bool),
        ExprKind::Ident(name) if strings.contains(name.as_str()) => Some(ParamUse::String),
        ExprKind::Paren(inner) => operand_use(inner, strings),
        ExprKind::Binary {
            left,
            op: parser::BinaryOp::Add,
            right,
        } if matches!(operand_use(left, strings), Some(ParamUse::String))
            || matches!(operand_use(right, strings), Some(ParamUse::String)) =>
        {
            Some(ParamUse::String)
        }
        _ => None,
    }
}

/// Record every operator use of a parameter in an expression tree. Nested
/// functions are not entered: their own parameters can shadow.
fn collect_param_operator_uses<'a>(
    expr: &'a Expr,
    params: &BTreeMap<&'a str, &'a str>,
    strings: &std::collections::BTreeSet<String>,
    return_hint: Option<&'a Type>,
    uses: &mut BTreeMap<&'a str, Vec<ParamUse<'a>>>,
) {
    let mut note =
        |e: &'a Expr, use_: ParamUse<'a>, uses: &mut BTreeMap<&'a str, Vec<ParamUse<'a>>>| {
            if let Some(p) = param_ident(e, params) {
                uses.entry(p).or_default().push(use_);
            }
        };
    let mut visit = |e: &'a Expr, uses: &mut BTreeMap<&'a str, Vec<ParamUse<'a>>>| {
        collect_param_operator_uses(e, params, strings, return_hint, uses)
    };
    match &expr.kind {
        ExprKind::Binary { left, op, right } => {
            use parser::BinaryOp as B;
            let side = |e: &'a Expr, other: &'a Expr| -> Option<ParamUse<'a>> {
                match op {
                    B::Add => match operand_use(other, strings) {
                        Some(ParamUse::String) => Some(ParamUse::String),
                        _ => Some(ParamUse::Int),
                    },
                    B::Sub | B::Mul | B::Div | B::Mod => Some(ParamUse::Int),
                    B::Lt | B::Le | B::Gt | B::Ge => Some(ParamUse::Int),
                    B::BitAnd | B::BitOr | B::BitXor | B::Shl | B::Shr | B::Ushr => {
                        Some(ParamUse::Int)
                    }
                    B::And | B::Or => Some(ParamUse::Bool),
                    B::Eq | B::NotEq => operand_use(other, strings),
                    _ => None,
                }
                .filter(|_| param_ident(e, params).is_some())
            };
            if let Some(u) = side(left, right) {
                note(left, u, uses);
            }
            if let Some(u) = side(right, left) {
                note(right, u, uses);
            }
            visit(left, uses);
            visit(right, uses);
        }
        ExprKind::Unary { op, expr: inner } => {
            use parser::UnaryOp as U;
            let u = match op {
                U::Not => Some(ParamUse::Bool),
                U::Neg | U::BitNot | U::PreIncr | U::PreDecr | U::PostIncr | U::PostDecr => {
                    Some(ParamUse::Int)
                }
                // Defined only by an abstract's `@:op(A!)`: says nothing of a param.
                U::PostNot => None,
            };
            if let Some(u) = u {
                note(inner, u, uses);
            }
            visit(inner, uses);
        }
        ExprKind::Assign { left, op, right } => {
            use parser::AssignOp as A;
            match op {
                A::Assign => {
                    if let Some(u) = operand_use(right, strings) {
                        note(left, u, uses);
                    }
                    if matches!(left.kind, ExprKind::Index { .. } | ExprKind::Field { .. }) {
                        note(right, ParamUse::StoredIn(left), uses);
                    }
                }
                A::AddAssign => {
                    let u = match operand_use(right, strings) {
                        Some(ParamUse::String) => ParamUse::String,
                        _ => ParamUse::Int,
                    };
                    note(left, u, uses);
                }
                _ => note(left, ParamUse::Int, uses),
            }
            visit(left, uses);
            visit(right, uses);
        }
        ExprKind::Index { expr: base, index } => {
            note(index, ParamUse::Int, uses);
            visit(base, uses);
            visit(index, uses);
        }
        ExprKind::If {
            cond,
            then_branch,
            else_branch,
        } => {
            note(cond, ParamUse::Bool, uses);
            visit(cond, uses);
            visit(then_branch, uses);
            if let Some(e) = else_branch {
                visit(e, uses);
            }
        }
        ExprKind::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            note(cond, ParamUse::Bool, uses);
            visit(cond, uses);
            visit(then_expr, uses);
            visit(else_expr, uses);
        }
        ExprKind::While { cond, body } | ExprKind::DoWhile { body, cond } => {
            note(cond, ParamUse::Bool, uses);
            visit(cond, uses);
            visit(body, uses);
        }
        ExprKind::Var {
            type_hint,
            expr: init,
            ..
        }
        | ExprKind::Final {
            type_hint,
            expr: init,
            ..
        } => {
            if let (Some(t), Some(init)) = (type_hint, init) {
                note(init, ParamUse::Hint(t), uses);
            }
            if let Some(init) = init {
                visit(init, uses);
            }
        }
        ExprKind::Return(Some(inner)) => {
            if let Some(t) = return_hint {
                note(inner, ParamUse::Hint(t), uses);
            }
            visit(inner, uses);
        }
        ExprKind::Call { expr: callee, args } => {
            visit(callee, uses);
            for arg in args {
                visit(arg, uses);
            }
        }
        ExprKind::For { iter, body, .. } => {
            visit(iter, uses);
            visit(body, uses);
        }
        ExprKind::Try {
            expr: body,
            catches,
            finally_block,
        } => {
            visit(body, uses);
            for c in catches {
                if let Some(f) = &c.filter {
                    visit(f, uses);
                }
                visit(&c.body, uses);
            }
            if let Some(f) = finally_block {
                visit(f, uses);
            }
        }
        ExprKind::Switch {
            expr: subject,
            cases,
            default,
        } => {
            // A subject matched against a constructor pattern is that enum.
            if let Some(ctor) = cases.iter().find_map(|c| {
                c.patterns.iter().find_map(|p| match p {
                    parser::Pattern::Constructor { path, .. } => Some(path.name.as_str()),
                    _ => None,
                })
            }) {
                note(subject, ParamUse::EnumOf(ctor, cases), uses);
            } else if let Some(use_) = cases
                .iter()
                .find_map(|c| c.patterns.iter().find_map(literal_pattern_use))
            {
                // A subject matched against a literal is of that literal's type.
                note(subject, use_, uses);
            }
            visit(subject, uses);
            for case in cases {
                if let Some(g) = &case.guard {
                    visit(g, uses);
                }
                visit(&case.body, uses);
            }
            if let Some(d) = default {
                visit(d, uses);
            }
        }
        ExprKind::Block(elements) => {
            let mut local_strings = strings.clone();
            for element in elements {
                if let BlockElement::Expr(e) = element {
                    collect_param_operator_uses(e, params, &local_strings, return_hint, uses);
                    if let ExprKind::Var { name, expr, .. } | ExprKind::Final { name, expr, .. } =
                        &e.kind
                    {
                        let is_string = expr.as_ref().is_some_and(|initializer| {
                            matches!(
                                operand_use(initializer, &local_strings),
                                Some(ParamUse::String)
                            )
                        });
                        local_strings.remove(name);
                        if is_string {
                            local_strings.insert(name.clone());
                        }
                    }
                }
            }
        }
        ExprKind::New { args, .. } | ExprKind::Array(args) | ExprKind::Tuple(args) => {
            for arg in args {
                visit(arg, uses);
            }
        }
        ExprKind::Map(pairs) => {
            for (k, v) in pairs {
                visit(k, uses);
                visit(v, uses);
            }
        }
        ExprKind::Object(fields) => {
            for f in fields {
                visit(&f.expr, uses);
            }
        }
        ExprKind::StringInterpolation(parts) => {
            for part in parts {
                if let StringPart::Interpolation(e) = part {
                    visit(e, uses);
                }
            }
        }
        // `(p : T)` checks the parameter against `T`.
        ExprKind::TypeCheck {
            expr: inner,
            type_hint,
        } => {
            note(inner, ParamUse::Hint(type_hint), uses);
            visit(inner, uses);
        }
        ExprKind::Field { expr: inner, .. }
        | ExprKind::Throw(inner)
        | ExprKind::Cast { expr: inner, .. }
        | ExprKind::Untyped(inner)
        | ExprKind::Meta { expr: inner, .. }
        | ExprKind::Paren(inner)
        | ExprKind::Inline(inner) => visit(inner, uses),
        _ => {}
    }
}

/// Visit every sub-expression of `expr` in pre-order, entering nested
/// function literals too.
pub(crate) fn walk_expr<'a>(expr: &'a Expr, f: &mut dyn FnMut(&'a Expr)) {
    walk_expr_pruned(expr, &mut |e| {
        f(e);
        true
    });
}

/// Whether a function body has a value-less `return` of its own.
pub(crate) fn has_bare_return(body: &Expr) -> bool {
    let mut found = false;
    walk_expr_pruned(body, &mut |e| {
        found |= matches!(e.kind, ExprKind::Return(None));
        !matches!(e.kind, ExprKind::Function(_) | ExprKind::Arrow { .. })
    });
    found
}

/// The expressions a pattern runs: its extractors' calls.
fn walk_pattern_exprs<'a>(pattern: &'a parser::Pattern, go: &mut dyn FnMut(&'a Expr)) {
    use parser::Pattern;
    match pattern {
        Pattern::Extractor { expr, value } => {
            go(expr);
            walk_pattern_exprs(value, go);
        }
        Pattern::Constructor { params: parts, .. }
        | Pattern::Array(parts)
        | Pattern::Or(parts)
        | Pattern::ArrayRest {
            elements: parts, ..
        } => parts.iter().for_each(|p| walk_pattern_exprs(p, go)),
        Pattern::Object { fields } => fields.iter().for_each(|(_, p)| walk_pattern_exprs(p, go)),
        Pattern::Bind { pattern, .. } => walk_pattern_exprs(pattern, go),
        _ => {}
    }
}

/// `walk_expr`, descending below a node only when `f` returns true for it.
pub(crate) fn walk_expr_pruned<'a>(expr: &'a Expr, f: &mut dyn FnMut(&'a Expr) -> bool) {
    if !f(expr) {
        return;
    }
    let mut go = |e: &'a Expr| walk_expr_pruned(e, f);
    match &expr.kind {
        ExprKind::Field { expr: e, .. }
        | ExprKind::Unary { expr: e, .. }
        | ExprKind::Return(Some(e))
        | ExprKind::Throw(e)
        | ExprKind::Cast { expr: e, .. }
        | ExprKind::TypeCheck { expr: e, .. }
        | ExprKind::Untyped(e)
        | ExprKind::Meta { expr: e, .. }
        | ExprKind::Paren(e)
        | ExprKind::Inline(e)
        | ExprKind::Spread(e)
        | ExprKind::Macro(e)
        | ExprKind::Reify(e)
        | ExprKind::Arrow { expr: e, .. } => go(e),
        ExprKind::Index { expr: a, index: b }
        | ExprKind::Binary {
            left: a, right: b, ..
        }
        | ExprKind::Assign {
            left: a, right: b, ..
        }
        | ExprKind::While { cond: a, body: b }
        | ExprKind::DoWhile { body: a, cond: b } => {
            go(a);
            go(b);
        }
        ExprKind::Call { expr: callee, args } => {
            go(callee);
            args.iter().for_each(go);
        }
        ExprKind::New { args, .. } | ExprKind::Array(args) | ExprKind::Tuple(args) => {
            args.iter().for_each(go)
        }
        ExprKind::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            go(cond);
            go(then_expr);
            go(else_expr);
        }
        ExprKind::If {
            cond,
            then_branch,
            else_branch,
        } => {
            go(cond);
            go(then_branch);
            if let Some(e) = else_branch {
                go(e);
            }
        }
        ExprKind::Map(pairs) => {
            for (k, v) in pairs {
                go(k);
                go(v);
            }
        }
        ExprKind::Object(fields) => fields.iter().for_each(|f| go(&f.expr)),
        ExprKind::StringInterpolation(parts) => {
            for part in parts {
                if let StringPart::Interpolation(e) = part {
                    go(e);
                }
            }
        }
        ExprKind::Block(elements) => {
            for element in elements {
                if let BlockElement::Expr(e) = element {
                    go(e);
                }
            }
        }
        ExprKind::Var { expr: init, .. } | ExprKind::Final { expr: init, .. } => {
            if let Some(e) = init {
                go(e);
            }
        }
        ExprKind::For { iter, body, .. } => {
            go(iter);
            go(body);
        }
        ExprKind::Switch {
            expr: subject,
            cases,
            default,
        } => {
            go(subject);
            for case in cases {
                for pattern in &case.patterns {
                    walk_pattern_exprs(pattern, &mut go);
                }
                if let Some(g) = &case.guard {
                    go(g);
                }
                go(&case.body);
            }
            if let Some(d) = default {
                go(d);
            }
        }
        ExprKind::Try {
            expr: body,
            catches,
            finally_block,
        } => {
            go(body);
            for c in catches {
                if let Some(f) = &c.filter {
                    go(f);
                }
                go(&c.body);
            }
            if let Some(f) = finally_block {
                go(f);
            }
        }
        ExprKind::ArrayComprehension { for_parts, expr: e } => {
            for_parts.iter().for_each(|p| go(&p.iter));
            go(e);
        }
        ExprKind::MapComprehension {
            for_parts,
            key,
            value,
        } => {
            for_parts.iter().for_each(|p| go(&p.iter));
            go(key);
            go(value);
        }
        ExprKind::CompilerSpecific { code, args, .. } => {
            go(code);
            args.iter().for_each(go);
        }
        ExprKind::DollarIdent { arg: Some(e), .. } => go(e),
        ExprKind::Function(func) => {
            if let Some(body) = &func.body {
                go(body);
            }
        }
        _ => {}
    }
}

/// The methods of this class a body calls by bare name, `this.m(..)` or
/// `Cls.m(..)` (any `x.m(..)` with `any_receiver`), including calls made
/// from nested functions.
fn collect_same_class_calls<'a>(
    body: &'a Expr,
    class_name: &str,
    any_receiver: bool,
    out: &mut std::collections::BTreeSet<&'a str>,
) {
    walk_expr(body, &mut |e| {
        if let ExprKind::Call { expr: callee, .. } = &e.kind {
            match &callee.kind {
                ExprKind::Ident(name) => {
                    out.insert(name.as_str());
                }
                ExprKind::Field {
                    expr: recv, field, ..
                } => match &recv.kind {
                    ExprKind::This => {
                        out.insert(field.as_str());
                    }
                    ExprKind::Ident(cls) if cls == class_name => {
                        out.insert(field.as_str());
                    }
                    // An extractor's `_.m()` may be a static extension from this class.
                    ExprKind::Ident(subject) if subject == "_" => {
                        out.insert(field.as_str());
                    }
                    _ if any_receiver => {
                        out.insert(field.as_str());
                    }
                    _ => {}
                },
                _ => {}
            }
        }
    });
}

/// Top-level Haxe standard library classes that are always implicitly
/// available, matching the `.hx` files in the haxe-std root. Registered as
/// resolvable symbols wherever the full declarations have not been loaded;
/// every registration site skips names that already resolve, so a class
/// loaded from its real source is never shadowed by this backstop.
pub(crate) const TOPLEVEL_STDLIB_CLASSES: &[&str] = &[
    // Core types from StdTypes.hx
    "Dynamic",
    "Class",
    "Enum",
    "EnumValue",
    "Type",
    "Any",
    "Unknown",
    // Collections — Array must be here for array literals
    "Array",
    "Map",
    "List",
    // String handling
    "String",
    "StringBuf",
    "StringTools",
    "UnicodeString",
    // Utilities
    "Date",
    "DateTools",
    "Math",
    "Reflect",
    "Std",
    "Sys",
    "Lambda",
    // Iteration
    "IntIterator",
    // Other stdlib
    "EReg",
    "Xml",
    "UInt",
    // System types living in packages but commonly used unqualified
    "File",
    "FileSystem",
    "Json",
    "Timer",
    "Int32",
    "Int64",
];

/// Convert parser Variance to TAST Variance
impl From<parser::Variance> for Variance {
    fn from(variance: parser::Variance) -> Self {
        match variance {
            parser::Variance::Invariant => Variance::Invariant,
            parser::Variance::Covariant => Variance::Covariant,
            parser::Variance::Contravariant => Variance::Contravariant,
        }
    }
}

/// Convert TAST node TypeVariance to core Variance
impl From<TypeVariance> for Variance {
    fn from(variance: TypeVariance) -> Self {
        match variance {
            TypeVariance::Invariant => Variance::Invariant,
            TypeVariance::Covariant => Variance::Covariant,
            TypeVariance::Contravariant => Variance::Contravariant,
        }
    }
}

/// Errors that can occur during AST lowering
#[derive(Debug, Clone)]
pub enum LoweringError {
    /// Symbol resolution failed
    UnresolvedSymbol {
        name: String,
        location: SourceLocation,
    },
    /// Type resolution failed
    UnresolvedType {
        type_name: String,
        location: SourceLocation,
    },
    /// Duplicate symbol definition
    DuplicateSymbol {
        name: String,
        original_location: SourceLocation,
        duplicate_location: SourceLocation,
    },
    /// Invalid modifier combination
    InvalidModifiers {
        modifiers: Vec<String>,
        location: SourceLocation,
    },
    /// A construct the language rejects outright, reported in the language's own
    /// words rather than shoehorned into a nearby variant.
    SemanticError {
        message: String,
        location: SourceLocation,
    },
    /// Generic type parameter error
    GenericParameterError {
        message: String,
        location: SourceLocation,
    },
    /// Internal lowering error
    InternalError {
        message: String,
        location: SourceLocation,
    },
    /// Type inference failed
    TypeInferenceError {
        expression: String,
        location: SourceLocation,
    },
    /// Lifetime analysis failed
    LifetimeError {
        message: String,
        location: SourceLocation,
    },
    /// Ownership analysis failed
    OwnershipError {
        message: String,
        location: SourceLocation,
    },
    /// Incomplete lowering - missing implementation
    IncompleteImplementation {
        feature: String,
        location: SourceLocation,
    },
    /// A bare name matches multiple unrelated declarations and no context
    /// disambiguates — resolving to any one of them would be a guess.
    AmbiguousSymbol {
        message: String,
        location: SourceLocation,
    },
}

impl fmt::Display for LoweringError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LoweringError::UnresolvedSymbol { name, location } => {
                write!(
                    f,
                    "Unresolved symbol '{}' at {}:{}:{}",
                    name, location.file_id, location.line, location.column
                )
            }
            LoweringError::UnresolvedType {
                type_name,
                location,
            } => {
                write!(
                    f,
                    "Unresolved type '{}' at {}:{}:{}",
                    type_name, location.file_id, location.line, location.column
                )
            }
            LoweringError::DuplicateSymbol {
                name,
                original_location,
                duplicate_location,
            } => {
                write!(
                    f,
                    "Duplicate symbol '{}' (originally defined at {}:{}:{}) redefined at {}:{}:{}",
                    name,
                    original_location.file_id,
                    original_location.line,
                    original_location.column,
                    duplicate_location.file_id,
                    duplicate_location.line,
                    duplicate_location.column
                )
            }
            LoweringError::SemanticError { message, location } => {
                write!(
                    f,
                    "{} at {}:{}:{}",
                    message, location.file_id, location.line, location.column
                )
            }
            LoweringError::InvalidModifiers {
                modifiers,
                location,
            } => {
                write!(
                    f,
                    "Invalid modifier combination {:?} at {}:{}:{}",
                    modifiers, location.file_id, location.line, location.column
                )
            }
            LoweringError::GenericParameterError { message, location } => {
                write!(
                    f,
                    "Generic parameter error: {} at {}:{}:{}",
                    message, location.file_id, location.line, location.column
                )
            }
            LoweringError::InternalError { message, location } => {
                write!(
                    f,
                    "Internal error: {} at {}:{}:{}",
                    message, location.file_id, location.line, location.column
                )
            }
            LoweringError::TypeInferenceError {
                expression,
                location,
            } => {
                write!(
                    f,
                    "Type inference failed for '{}' at {}:{}:{}",
                    expression, location.file_id, location.line, location.column
                )
            }
            LoweringError::LifetimeError { message, location } => {
                write!(
                    f,
                    "Lifetime error: {} at {}:{}:{}",
                    message, location.file_id, location.line, location.column
                )
            }
            LoweringError::OwnershipError { message, location } => {
                write!(
                    f,
                    "Ownership error: {} at {}:{}:{}",
                    message, location.file_id, location.line, location.column
                )
            }
            LoweringError::IncompleteImplementation { feature, location } => {
                write!(
                    f,
                    "Incomplete implementation for '{}' at {}:{}:{}",
                    feature, location.file_id, location.line, location.column
                )
            }
            LoweringError::AmbiguousSymbol { message, location } => {
                write!(
                    f,
                    "{} at {}:{}:{}",
                    message, location.file_id, location.line, location.column
                )
            }
        }
    }
}

impl LoweringError {
    /// Convert LoweringError to CompilationError for formatted diagnostic output
    pub fn to_compilation_error(&self) -> crate::pipeline::CompilationError {
        use crate::pipeline::{CompilationError, ErrorCategory};

        match self {
            LoweringError::UnresolvedSymbol { name, location } => CompilationError {
                message: format!("Cannot find name '{}'", name),
                location: location.clone(),
                category: ErrorCategory::SymbolError,
                suggestion: Some(format!("Check if '{}' is imported or defined", name)),
                related_errors: vec![],
            },
            LoweringError::UnresolvedType {
                type_name,
                location,
            } => CompilationError {
                message: format!("Cannot find type '{}'", type_name),
                location: location.clone(),
                category: ErrorCategory::TypeError,
                suggestion: Some(format!(
                    "Check if type '{}' is imported or defined",
                    type_name
                )),
                related_errors: vec![],
            },
            LoweringError::DuplicateSymbol {
                name,
                original_location,
                duplicate_location,
            } => CompilationError {
                message: format!("Duplicate definition of '{}'", name),
                location: duplicate_location.clone(),
                category: ErrorCategory::SymbolError,
                suggestion: Some("Remove or rename one of the conflicting definitions".to_string()),
                related_errors: vec![format!(
                    "First defined at {}:{}",
                    original_location.line, original_location.column
                )],
            },
            LoweringError::SemanticError { message, location } => CompilationError {
                message: message.clone(),
                location: location.clone(),
                category: ErrorCategory::TypeError,
                suggestion: None,
                related_errors: vec![],
            },
            LoweringError::InvalidModifiers {
                modifiers,
                location,
            } => CompilationError {
                message: format!("Invalid modifier combination: {}", modifiers.join(", ")),
                location: location.clone(),
                category: ErrorCategory::TypeError,
                suggestion: Some(
                    "Check Haxe documentation for valid modifier combinations".to_string(),
                ),
                related_errors: vec![],
            },
            LoweringError::GenericParameterError { message, location } => CompilationError {
                message: message.clone(),
                location: location.clone(),
                category: ErrorCategory::TypeError,
                suggestion: None,
                related_errors: vec![],
            },
            LoweringError::InternalError { message, location } => CompilationError {
                message: format!("Internal compiler error: {}", message),
                location: location.clone(),
                category: ErrorCategory::TypeError,
                suggestion: Some("This is a compiler bug - please report it".to_string()),
                related_errors: vec![],
            },
            LoweringError::TypeInferenceError {
                expression,
                location,
            } => CompilationError {
                message: format!("Cannot infer type for expression: {}", expression),
                location: location.clone(),
                category: ErrorCategory::TypeError,
                suggestion: Some("Add an explicit type annotation".to_string()),
                related_errors: vec![],
            },
            LoweringError::LifetimeError { message, location } => {
                // Provide context-sensitive suggestions for lifetime errors
                let suggestion = if message.contains("dangling") || message.contains("outlive") {
                    Some("Consider extending the lifetime of the referenced data or copying the value".to_string())
                } else if message.contains("borrow") {
                    Some("Ensure borrows do not outlive the data they reference".to_string())
                } else {
                    Some(
                        "Review lifetime annotations and ensure data lifetimes are compatible"
                            .to_string(),
                    )
                };

                CompilationError {
                    message: message.clone(),
                    location: location.clone(),
                    category: ErrorCategory::LifetimeError,
                    suggestion,
                    related_errors: vec![],
                }
            }
            LoweringError::OwnershipError { message, location } => {
                // Provide context-sensitive suggestions for ownership errors
                let suggestion = if message.contains("moved") || message.contains("use after move")
                {
                    Some("Value was moved - consider cloning the value or restructuring to avoid the move".to_string())
                } else if message.contains("borrow") && message.contains("mutable") {
                    Some("Cannot have mutable and immutable borrows simultaneously - resolve conflicting borrows".to_string())
                } else if message.contains("borrow") {
                    Some("Borrow checker violation - ensure borrows follow Rust-style ownership rules".to_string())
                } else {
                    Some("Review ownership rules: each value has one owner, moves transfer ownership".to_string())
                };

                CompilationError {
                    message: message.clone(),
                    location: location.clone(),
                    category: ErrorCategory::OwnershipError,
                    suggestion,
                    related_errors: vec![],
                }
            }
            LoweringError::IncompleteImplementation { feature, location } => CompilationError {
                message: format!("Feature not yet implemented: {}", feature),
                location: location.clone(),
                category: ErrorCategory::TypeError,
                suggestion: Some("This feature is planned for a future release".to_string()),
                related_errors: vec![],
            },
            LoweringError::AmbiguousSymbol { message, location } => CompilationError {
                message: message.clone(),
                location: location.clone(),
                category: ErrorCategory::SymbolError,
                suggestion: Some(
                    "Qualify the name (Enum.Variant / annotate the type) so a single declaration matches".to_string(),
                ),
                related_errors: vec![],
            },
        }
    }
}

/// Result type for lowering operations
pub type LoweringResult<T> = Result<T, LoweringError>;

/// Information extracted from modifiers
#[derive(Debug, Clone, Default)]
pub struct ModifierInfo {
    pub visibility: Visibility,
    pub is_static: bool,
    pub is_override: bool,
    pub is_inline: bool,
    pub is_dynamic: bool,
    pub is_macro: bool,
    pub is_final: bool,
    pub is_extern: bool,
    pub is_abstract: bool,
    pub other_modifiers: Vec<String>,
}

/// Deferred type resolution for forward references
#[derive(Debug, Clone)]
pub struct DeferredTypeResolution {
    pub type_name: String,
    pub location: SourceLocation,
    pub type_params: Vec<String>,
    pub target_type_id: TypeId, // The placeholder TypeId that will be replaced
}

/// Simple two-pass type resolution state
#[derive(Debug, Default)]
pub struct TypeResolutionState {
    pub deferred_resolutions: Vec<DeferredTypeResolution>,
    pub placeholder_to_real: BTreeMap<TypeId, TypeId>,
}

impl ModifierInfo {
    pub fn new() -> Self {
        Self {
            visibility: Visibility::Internal, // Default visibility
            is_static: false,
            is_override: false,
            is_inline: false,
            is_dynamic: false,
            is_macro: false,
            is_final: false,
            is_extern: false,
            is_abstract: false,
            other_modifiers: Vec::new(),
        }
    }
}

/// Typed declaration wrapper for lowering
#[derive(Debug, Clone)]
pub enum TypedDeclaration {
    Function(TypedFunction),
    Class(TypedClass),
    Interface(TypedInterface),
    Enum(TypedEnum),
    TypeAlias(TypedTypeAlias),
    Abstract(TypedAbstract),
}

/// Typed typedef declaration for lowering
#[derive(Debug, Clone)]
pub struct TypedTypedef {
    pub symbol_id: SymbolId,
    pub name: String,
    pub target_type: TypeId,
    pub type_parameters: Vec<TypedTypeParameter>,
    pub visibility: Visibility,
    pub source_location: SourceLocation,
}

/// Context for AST lowering operations
pub struct LoweringContext<'a> {
    pub string_interner: &'a mut StringInterner,
    /// Shared reference to the string interner (for TypedFile creation)
    pub string_interner_rc: Rc<RefCell<StringInterner>>,
    pub symbol_table: &'a mut SymbolTable,
    pub type_table: &'a RefCell<TypeTable>,
    pub scope_tree: &'a mut ScopeTree,
    pub current_scope: ScopeId,
    pub errors: Vec<LoweringError>,
    pub type_parameter_stack: Vec<BTreeMap<InternedString, TypeId>>,
    /// Pattern constraints apply only while lowering their case.
    pub case_type_bindings: Vec<(SymbolId, TypeId)>,
    pub span_converter: Option<super::span_conversion::SpanConverter>,
    /// Stack of class symbols we're currently inside (for method resolution)
    pub class_context_stack: Vec<SymbolId>,
    /// Namespace resolver for type path resolution
    pub namespace_resolver: &'a mut super::namespace::NamespaceResolver,
    /// Import resolver for import management
    pub import_resolver: &'a mut super::namespace::ImportResolver,
    /// Current package context
    pub current_package: Option<super::namespace::PackageId>,
    /// Current switch discriminant type (for resolving enum constructors in pattern matching)
    pub switch_discriminant_type: Option<TypeId>,
    /// When set, an `ExprKind::New` with no explicit `<...>` params can borrow
    /// the type arguments from this hint to make `var m:Map<String,Int> = new Map()`
    /// behave the same as `var m = new Map<String,Int>()`. Used only to seed
    /// `@:multiType` abstract resolution (e.g. `Map` → `StringMap`); a wrong
    /// hint is harmless because the New site re-runs through type checking
    /// against the declared variable type either way.
    pub expected_new_type_hint: Option<TypeId>,
    /// The enclosing function/method's declared return type, set before its
    /// body is lowered (mirrors `switch_discriminant_type`). Used to
    /// disambiguate a bare enum-variant identifier (`return F32;`) when
    /// MULTIPLE imported enums declare a variant with the same name —
    /// `resolve_symbol_in_scope_hierarchy` is a plain first-match scope
    /// walk with no type awareness, so e.g. `rayzor.ds.DType.F32` (index 0,
    /// unboxed) and `nue.loader.GGUFReader.MetaValue.F32` (index 8, boxed
    /// with a Float payload) collide and whichever got registered first
    /// wins — silently returning the wrong enum's boxed/garbage value.
    pub expected_return_type: Option<TypeId>,
}

impl<'a> LoweringContext<'a> {
    pub fn new(
        string_interner: &'a mut StringInterner,
        string_interner_rc: Rc<RefCell<StringInterner>>,
        symbol_table: &'a mut SymbolTable,
        type_table: &'a RefCell<TypeTable>,
        scope_tree: &'a mut ScopeTree,
        current_scope: ScopeId,
        namespace_resolver: &'a mut super::namespace::NamespaceResolver,
        import_resolver: &'a mut super::namespace::ImportResolver,
    ) -> Self {
        Self {
            string_interner,
            string_interner_rc,
            symbol_table,
            type_table,
            scope_tree,
            current_scope,
            errors: Vec::with_capacity(16), // Most files have <16 errors
            type_parameter_stack: Vec::with_capacity(4), // Most type nesting is <4 deep
            span_converter: None,
            class_context_stack: Vec::with_capacity(4), // Most class nesting is <4 deep
            namespace_resolver,
            import_resolver,
            current_package: None,
            switch_discriminant_type: None,
            case_type_bindings: Vec::new(),
            expected_new_type_hint: None,
            expected_return_type: None,
        }
    }

    /// Add an error to the context
    pub fn add_error(&mut self, error: LoweringError) {
        self.errors.push(error);
    }

    /// Clear the current package context (used for stdlib loading)
    pub fn clear_package_context(&mut self) {
        self.current_package = None;
    }

    /// Enter a new scope
    pub fn enter_scope(&mut self, _scope_kind: ScopeKind) -> ScopeId {
        let new_scope = self.scope_tree.create_scope(Some(self.current_scope));
        self.current_scope = new_scope;
        new_scope
    }

    /// Enter a new named scope (for classes, interfaces, etc.)
    pub fn enter_named_scope(&mut self, scope_kind: ScopeKind, name: InternedString) -> ScopeId {
        let new_scope = self.scope_tree.create_scope(Some(self.current_scope));
        self.current_scope = new_scope;
        // Set the name and kind on the scope
        if let Some(scope) = self.scope_tree.get_scope_mut(new_scope) {
            scope.name = Some(name);
            scope.kind = scope_kind;
        }
        new_scope
    }

    /// Exit the current scope
    pub fn exit_scope(&mut self) {
        if let Some(scope) = self.scope_tree.get_scope(self.current_scope) {
            if let Some(parent) = scope.parent_id {
                self.current_scope = parent;
            }
        }
    }

    /// Push type parameters onto the stack
    pub fn push_type_parameters(&mut self, type_params: BTreeMap<InternedString, TypeId>) {
        self.type_parameter_stack.push(type_params);
    }

    /// Pop type parameters from the stack
    pub fn pop_type_parameters(&mut self) {
        self.type_parameter_stack.pop();
    }

    /// Resolve a type parameter
    pub fn resolve_type_parameter(&self, name: InternedString) -> Option<TypeId> {
        for scope in self.type_parameter_stack.iter().rev() {
            if let Some(&type_id) = scope.get(&name) {
                return Some(type_id);
            }
        }
        None
    }

    /// Intern a string
    pub fn intern_string(&mut self, s: &str) -> InternedString {
        self.string_interner.intern(s)
    }

    /// Create a source location from parser span
    pub fn create_location_from_span(&self, span: parser::Span) -> SourceLocation {
        if let Some(converter) = &self.span_converter {
            converter.convert_span(span)
        } else {
            // Fallback to basic offset-only location when no converter available
            SourceLocation::new(0, 0, 0, span.start as u32)
        }
    }

    /// Create a source location (fallback when span not available)
    pub fn create_location(&self) -> SourceLocation {
        SourceLocation::unknown()
    }

    /// Generate next scope ID for new scopes
    pub fn next_scope_id(&mut self) -> u32 {
        // Create a new scope and return its raw ID
        let scope = self.scope_tree.create_scope(Some(self.current_scope));
        scope.as_raw()
    }

    /// Convert a span to a source location (alias for create_location_from_span)
    pub fn span_to_location(&self, span: &parser::Span) -> SourceLocation {
        self.create_location_from_span(*span)
    }

    /// Update the qualified name for a symbol based on its scope chain
    pub fn update_symbol_qualified_name(&mut self, symbol_id: SymbolId) {
        self.symbol_table
            .update_qualified_name(symbol_id, self.scope_tree, self.string_interner);
    }

    /// Initialize the span converter with source text
    pub fn initialize_span_converter(&mut self, file_id: u32, source_text: String) {
        self.initialize_span_converter_with_filename(
            file_id,
            source_text,
            format!("file_{}.hx", file_id),
        );
    }

    /// Initialize the span converter with source text and specific filename.
    /// `file_id` is the COMPILATION-PIPELINE-LEVEL identifier (set by the
    /// outer source loader); it is stamped on every SourceLocation the
    /// converter produces so cross-file lowerings can be distinguished
    /// downstream (ownership diagnostics, the RAYZOR_DEBUG_E0382 dump,
    /// renderer attribution). The previous body silently dropped the
    /// file_id, so every TypedExpression span ended up tagged file_id=0
    /// regardless of the actual source file — see
    /// bugs_diagnostic_span_file_id_always_zero.
    pub fn initialize_span_converter_with_filename(
        &mut self,
        file_id: u32,
        source_text: String,
        file_name: String,
    ) {
        self.span_converter = Some(super::span_conversion::SpanConverter::with_file_and_id(
            file_name,
            source_text,
            file_id,
        ));
    }
}

/// Main AST lowering implementation
pub struct AstLowering<'a> {
    context: LoweringContext<'a>,
    resolution_state: TypeResolutionState,
    /// Temporary storage for classes being built (symbol_id -> class methods)
    class_methods: BTreeMap<SymbolId, Vec<(InternedString, SymbolId, bool)>>, // (name, symbol, is_static)
    class_fields: BTreeMap<SymbolId, Vec<(InternedString, SymbolId, bool)>>, // (name, symbol, is_static)
    /// The instance vars of each `@:structInit` class a literal may name:
    /// (name, may be omitted, type).
    struct_init_fields: BTreeMap<SymbolId, Vec<(InternedString, bool, TypeId)>>,
    /// A retry of a file whose last attempt failed: its fields keep the
    /// symbols that attempt declared, which other files already resolved.
    pub(crate) retrying_failed_attempt: bool,
    /// Classes declared by a file whose last attempt failed: their inherited
    /// members are not in place, so a subclass waits for the retry.
    pub(crate) incomplete_classes: std::collections::BTreeSet<SymbolId>,
    /// The qualified name of an incomplete type a placeholder member was made for.
    pub(crate) incomplete_member_owner: Option<String>,
    /// This file is compiled by the import loop, which retries a failed file.
    pub(crate) retryable_import: bool,
    /// Leave the deferred build macros of this file's classes unrun, noting
    /// them in `skipped_builds`.
    pub(crate) lazy_builds: bool,
    pub(crate) skipped_builds: std::collections::BTreeSet<String>,
    /// Qualified names of classes in other modules whose builds were skipped.
    pub(crate) unbuilt_classes: std::collections::BTreeSet<String>,
    /// This file is one the unit compiles for its own sake, not an import:
    /// a qualified type it cannot resolve is reported, so the driver loads
    /// that module and retries.
    pub(crate) user_file: bool,
    /// Bare names of the types the file being lowered declares: they take
    /// precedence over imports, default imports included.
    pub(crate) current_module_types: std::collections::BTreeSet<String>,
    /// The typedef whose target is being lowered: never its own target.
    pub(crate) lowering_typedef: Option<SymbolId>,
    /// The current file's single-type imports: imported name to its path.
    pub(crate) file_imports: BTreeMap<InternedString, Vec<InternedString>>,
    /// The current file's import paths, dotted, each flagged when it ends in `.*`.
    pub(crate) file_import_paths: Vec<(String, bool)>,
    /// `pack._Module` of the user module being registered or lowered, where its
    /// private types live.
    pub(crate) private_scope: Option<Vec<InternedString>>,
    /// The file's module-level fields by bare name: the class holding them,
    /// and whether the field is a function.
    pub(crate) module_statics: BTreeMap<String, (String, bool)>,
    /// Slots of this file's dynamic methods whose return type is unknown.
    pub(crate) unknown_return_slots: std::collections::BTreeSet<String>,
    /// The values of this file's enum abstracts, by bare name. The root scope
    /// keeps whichever namesake registered first, so another module's enum
    /// constructor (`ValueType.TEnum`) can hold the name there.
    pub(crate) module_enum_abstract_values: BTreeMap<InternedString, SymbolId>,
    /// This file's constructors precede constructors registered by other modules.
    pub(crate) module_enum_variants: BTreeMap<InternedString, SymbolId>,
    /// The current file's `overload` groups, keyed by owner and name.
    pub(crate) overload_groups: overloads::OverloadGroups,
    /// Child class symbol -> parent class symbol, for resolving inherited
    /// members. `class_methods`/`class_fields` only ever hold what THIS
    /// compilation context lowered, so a parent from another module contributes
    /// nothing to them; its members are reachable only through its own scope in
    /// the shared symbol table, which is what this map makes walkable.
    class_parents: BTreeMap<SymbolId, SymbolId>,
    /// Skip internal stdlib loading (used when CompilationUnit handles it)
    skip_stdlib_loading: bool,
    /// Program-wide declared static signatures (shared from CompilationUnit).
    /// Lets `ensure_known_static_method_type` type a static whose declaring
    /// file hasn't lowered yet from its parsed declaration.
    static_sig_index: Option<std::rc::Rc<RefCell<crate::tast::sig_index::StaticSigIndex>>>,
    /// Skip pre-registration pass (used when CompilationUnit has already pre-registered all files)
    skip_pre_registration: bool,
    /// Collected errors during lowering (for error recovery)
    pub collected_errors: Vec<LoweringError>,
    /// Symbols declared as an untyped empty array literal (`var x = []`), whose
    /// element type is still the placeholder `Dynamic` and should be bound (the
    /// monomorph rewrite) from the FIRST `x.push(e)` / `x[i] = e` — at which
    /// point `e`'s type is known (earlier statements are already lowered). Maps
    /// the symbol to its declaration location (for the "uncertain element type"
    /// warning). Once bound the symbol is removed. Keeps numeric arrays unboxed
    /// (`Array<Float>` routes through the f64 push/get path, not the truncating
    /// generic one).
    empty_array_inferred: std::collections::BTreeMap<SymbolId, SourceLocation>,
    /// Untyped `var x = null` locals whose first assignment has not typed them yet.
    null_inferred: std::collections::BTreeSet<SymbolId>,
    /// Those a closure read before the first assignment: they stay Dynamic.
    null_read_in_closure: std::collections::BTreeSet<SymbolId>,
    /// The closure depth each of them is declared at.
    null_decl_depth: std::collections::BTreeMap<SymbolId, usize>,
    /// Locals whose source type differs from their runtime representation;
    /// macro typing reports the source type.
    macro_source_types: std::collections::BTreeMap<SymbolId, TypeId>,
    /// Closures whose result is a still-untyped `var x = null` local: the
    /// closure's symbol and that local's.
    null_returning_closures: std::collections::BTreeMap<SymbolId, SymbolId>,
    /// Typedefs declared as a structure extension or intersection, with the
    /// types they are built from (a macro's `AExtend` status).
    alias_extensions: BTreeMap<SymbolId, Vec<TypeId>>,
    /// How many function literals enclose the expression being lowered.
    closure_depth: usize,
    /// One entry per enclosing function literal: true for a coroutine body
    /// (`coroutines::BODY_META`), whose coroutine calls suspend its fiber.
    pub(crate) coroutine_scopes: Vec<bool>,
    /// The next function literal is a coroutine body.
    pub(crate) pending_coroutine_body: bool,
    /// Calls `coroutine_call` already rewrote, by span: their rewritten
    /// form contains a call with the same span that must lower as written.
    pub(crate) coroutine_rewritten: std::collections::BTreeSet<(usize, usize)>,
    /// Callees whose type `coroutine_call` is computing, by span.
    pub(crate) coroutine_probing: std::collections::BTreeSet<(usize, usize)>,
    /// The file lowering declares coroutines (`coroutines::file_uses_coroutines`).
    pub(crate) file_uses_coroutines: bool,
    /// `haxe.Rest`'s abstract symbol once looked up (`None` inside = not found).
    rest_symbol_cache: Option<Option<SymbolId>>,
    /// Subset of `empty_array_inferred` that was USED (pushed/index-assigned)
    /// but whose element type could not be determined at compile time — if a
    /// symbol is still here AND still unbound at end of file, it stayed
    /// `Array<Dynamic>` and earns a `Correctness` warning (a later peekable push
    /// clears it, per "until another push says otherwise").
    empty_array_used_uncertain: std::collections::BTreeSet<SymbolId>,
    /// Per enclosing block: the first `x.set(k, v)` / `x[k] = v` found after an
    /// unannotated `var x = new Map()`, which binds the map's K and V the way
    /// the first push binds an empty array's element.
    map_first_uses: Vec<std::collections::BTreeMap<(String, usize), (parser::Expr, parser::Expr)>>,
    /// Bare map constructors waiting for key/value types from an in-scope write.
    inferred_maps: BTreeMap<SymbolId, parser::Expr>,
    /// Active 'using' modules for static extension resolution
    /// Maps module name (e.g., "StringTools") to class symbol ID
    using_modules: Vec<(InternedString, SymbolId)>,
    /// `using` names whose class was not declared yet when the `using` was
    /// lowered (a class of the same file); resolved when an extension is
    /// looked up.
    unresolved_usings: Vec<InternedString>,
    /// A class's `@:using(X, ..)` extension classes, by class name.
    type_usings: BTreeMap<InternedString, Vec<InternedString>>,
    /// Pending 'using' modules that need to be loaded (not yet compiled)
    /// These are module paths like "StringTools" that were used but only pre-registered
    pub pending_usings: Vec<String>,
    /// Whether we're currently lowering a static method body (no `this` available)
    in_static_method: bool,
    /// The method whose body is lowering, for `haxe.PosInfos.methodName`.
    current_method_name: Option<InternedString>,
    /// The file lowering, as `haxe.PosInfos.fileName` reports it.
    pos_file_name: String,
    /// Set while a call's callee expression lowers: a bare method name there
    /// stays a direct binding rather than a bound closure value.
    lowering_callee: bool,
    /// Ordered type parameter TypeIds for each generic class (class_symbol → [TypeParam TypeIds])
    class_type_params: BTreeMap<SymbolId, Vec<TypeId>>,
    /// Constructor symbol for each class (class_symbol → constructor SymbolId)
    class_constructor_symbols: BTreeMap<SymbolId, SymbolId>,
    /// Types recovered for a method's unannotated parameters, keyed by the
    /// method symbol. Recorded when the class's signatures are registered, so
    /// the signature a caller types against and the parameter the body is
    /// lowered with agree.
    inferred_param_types: BTreeMap<SymbolId, BTreeMap<InternedString, TypeId>>,
    /// Stack of expected lambda parameter types per active call-arg position.
    /// Pushed before lowering an argument expression to a function whose formal
    /// parameter at that position is a function type with concrete parameter
    /// types. Pulled by `ExprKind::Function`/`ExprKind::Arrow` to fill in
    /// untyped parameters (`function(i, n)` getting `(idx:Int, node:Int)`
    /// from the formal `fn:(idx:Int, node:Int)->Void`). Without this, lambda
    /// params default to `Dynamic` → MIR signature `(*void,*void,*void)` →
    /// caller passes i32 reinterpreted as pointers and the lambda
    /// dereferences address 0/1/2 producing garbage / null.
    expected_lambda_params_stack: Vec<Option<Vec<TypeId>>>,
    /// Per-arg expected type for the current call/init context. Lets
    /// `lower_expression(Ident("F32"))` disambiguate between enum variants
    /// with the same simple name (e.g. `DType.F32` vs `MetaValue.F32`) by
    /// preferring the variant whose parent enum matches the expected type.
    /// `None` at the top means no usable hint (untyped lambda call, dynamic
    /// dispatch, …) — the existing scope-walk resolution applies.
    expected_arg_type_stack: Vec<Option<TypeId>>,
    /// Calls at the tail of a value whose type the context fixes, by span. A
    /// call there binds the type parameters only its result mentions from
    /// that type, as Haxe unifies a monomorph the context fixes.
    call_result_hints: Vec<(parser::Span, TypeId)>,
    /// The hint of the call being lowered, read where its type arguments are
    /// inferred. Cleared while any nested expression lowers.
    call_result_hint: Option<TypeId>,
    /// Re-entrancy guard for the best-effort callee-hint resolution.
    /// `resolve_callee_*` lowers a call's RECEIVER (`lower_expression(obj)`)
    /// to find its method; when that receiver is itself a call this re-enters
    /// `lower_call_expression`, which would resolve hints again — and because
    /// each call resolves hints twice (param + formal), a chain of
    /// call-valued receivers blows up to O(2^depth) redundant lowerings
    /// (observed as a multi-second / unbounded compile hang on
    /// `WorkerPool.parallelRows`). The hint is purely best-effort, so while we
    /// are resolving one we suppress nested hint resolution: the receiver is
    /// still lowered (once) for its type, just without recursively re-pricing
    /// the hint at every level. The real per-call hint is still computed when
    /// that nested call is lowered for real, outside this guard.
    suppress_callee_hint: bool,
    /// A call-valued receiver the hint pass lowered with its own hints, keyed
    /// by the receiver's address; the method call reuses it instead of
    /// lowering it again.
    hinted_receiver: Option<(usize, TypedExpression)>,
    /// The expander kept alive from expansion, for re-running the macro calls
    /// it deferred (typer-dependent bodies). See `macro_defer`.
    deferred_macro_expander: Option<&'a std::cell::RefCell<crate::macro_system::MacroExpander>>,
    deferred_macro_template: Option<Rc<crate::macro_system::MacroExpander>>,
    /// Definitions remain available after compile-time methods are stripped from the AST.
    deferred_macro_registry: Option<crate::macro_system::MacroRegistry>,
    generic_build_results: BTreeMap<(SymbolId, Vec<TypeId>), parser::Type>,
    generic_build_active: std::collections::BTreeSet<(SymbolId, Vec<TypeId>)>,
    generic_build_engine: Option<Rc<crate::macro_system::generic_build::GenericBuildEngine>>,
    generic_build_resolving: std::collections::BTreeSet<SymbolId>,
    generic_build_monomorphs: std::collections::BTreeSet<TypeId>,
    const_generic_templates: BTreeMap<String, const_generics::Template>,
    const_generic_instances: BTreeMap<(String, Vec<String>), parser::Type>,
    const_generic_origins: BTreeMap<String, String>,
    generic_class_templates: BTreeMap<String, generic_instances::GenericClass>,
    /// Specialisations by template and argument names; None where the copy
    /// did not lower and uses stay on the template.
    generic_class_instances: BTreeMap<(String, Vec<String>), Option<SymbolId>>,
    generic_class_origins: BTreeMap<SymbolId, String>,
    generic_method_templates: BTreeMap<(String, String), generic_instances::GenericMethod>,
    generic_method_instances: BTreeMap<(SymbolId, String), bool>,
    /// Lowered method copies, added to their classes once the file is lowered.
    generic_method_functions: Vec<(SymbolId, TypedFunction)>,
    generic_overridden_methods: std::collections::BTreeSet<String>,
    /// Type names a copy's type parameters were renamed to, and what they bind.
    generic_placeholders: BTreeMap<String, TypeId>,
    generated_declarations: Vec<TypedDeclaration>,
    generated_type_names: std::collections::BTreeSet<String>,
    pending_defined_types: Vec<crate::macro_system::context_api::DefinedType>,
    macro_probe_depth: usize,
    deferred_expansion_depth: usize,
    macro_probe_write_target: Option<parser::Span>,
    /// Macro type resolution retains multiType abstractions until follow is requested.
    preserve_macro_multitype: bool,
    macro_declared_types: BTreeMap<(String, Vec<TypeId>), Option<TypeId>>,
    macro_private_access: bool,
    class_value_bindings: BTreeMap<SymbolId, SymbolId>,
    /// Keep editor analysis usable after a macro error, retaining its diagnostic.
    pub(crate) recover_macro_errors: bool,
    /// Keep lowering past a module a macro call needs, so one pass names them all.
    pub(crate) collect_missing_modules: bool,
    /// The module errors lowering went on past, so a type taken from the code
    /// around one is refused.
    pub(crate) module_recoveries: Vec<LoweringError>,
    pub(crate) partial_typed_file: Option<TypedFile>,
    pub(crate) editor_macro_diagnostics: Vec<crate::macro_system::MacroDiagnostic>,
    failed_editor_macros: std::collections::BTreeSet<(usize, usize)>,
    /// Deferred call sites by (span.start, span.end), mapped to the registry
    /// name the expander resolved at expansion time.
    deferred_macro_calls: BTreeMap<(usize, usize), String>,
    /// The variable initializer being lowered, by (span.start, span.end), and
    /// the type its declaration expects: the annotation, else a monomorph.
    /// A deferred macro call that IS the initializer reports it as
    /// `Context.getExpectedType()`.
    var_init_expected: Option<((usize, usize), TypeId)>,
    /// Each abstract's declared implicit casts, `(from types, to types)`.
    /// `Context.unify` consults these; nothing else records them anywhere
    /// queryable.
    pub(crate) abstract_casts: BTreeMap<SymbolId, (Vec<TypeId>, Vec<TypeId>)>,
    /// Each abstract's `@:from` METHODS: (method symbol, its parameter type).
    /// The clause form (`from Y`) is representation compatibility and needs no
    /// call; the method form is a real conversion the call site must invoke.
    pub(crate) abstract_from_methods: BTreeMap<SymbolId, Vec<(SymbolId, TypeId)>>,
    /// What each abstract declared in another module converts to through its
    /// `@:to` methods, read once from the symbol table.
    pub(crate) imported_to_types: BTreeMap<SymbolId, Vec<TypeId>>,
    /// Every `enum abstract` declared so far; its values type as the abstract.
    pub(crate) enum_abstracts: std::collections::BTreeSet<SymbolId>,
    /// Each abstract's `@:op(A!)` method: (name, is_static).
    pub(crate) abstract_postfix_not: BTreeMap<SymbolId, (String, bool)>,
    /// Each abstract's `@:op` unary operators: (operator, method name), in
    /// declaration order. `AbstractType.unops` in macros reads these.
    pub(crate) abstract_unops: BTreeMap<SymbolId, Vec<(parser::UnaryOp, String)>>,
    /// Each method's `@:overload(function ..)` signatures, in declaration
    /// order. `ClassField.overloads` in macros reads these.
    pub(crate) method_overloads: BTreeMap<SymbolId, Vec<parser::Function>>,
    /// Parameters the source annotates `Dynamic`. Callers box what they pass,
    /// so these hold boxes; a Dynamic that is merely a decay may not.
    pub(crate) annotated_dynamic_params: std::collections::BTreeSet<SymbolId>,
}

/// Result of type parameter substitution for generic method return types
#[derive(Debug)]
pub(crate) enum TypeSubstitutionResult {
    /// No substitution needed, return this type as-is
    NoChange(TypeId),
    /// Direct substitution to this type (type parameter was replaced)
    DirectSubstitution(TypeId),
    /// Need to create a new GenericInstance with these type arguments
    NeedGenericInstance {
        base_type: TypeId,
        type_args: Vec<TypeId>,
    },
    /// Need to create a concrete generic Class with these type arguments
    /// (e.g. `MutexGuard<State>` substituted from `MutexGuard<T>`).
    /// Used when the return type is a `TypeKind::Class` with non-empty
    /// `type_args`, distinguishing from `GenericInstance`.
    NeedClassInstance {
        symbol_id: SymbolId,
        type_args: Vec<TypeId>,
    },
    /// Need to create an `Optional<T>` (`Null<T>`) with this substituted inner
    /// type — e.g. `Map<K,V>.get` returns `Null<V>`; without this the inner
    /// stays an abstract `V`, and the caller boxes the value with an
    /// unresolved type tag (corrupting enum/reference values).
    NeedOptional { inner_type: TypeId },
    /// Need to create an `Array<T>` with this substituted element
    NeedArray { element_type: TypeId },
    /// Need an alias over substituted arguments — `Iterator<T>` returned off a
    /// `StringMap<Int>` receiver becomes `Iterator<Int>`, keeping the alias's
    /// own declaration as its target.
    NeedTypeAlias {
        symbol_id: SymbolId,
        target_type: TypeId,
        type_args: Vec<TypeId>,
    },
}

mod call_overload;
mod const_generics;
mod context;
pub(crate) mod coroutines;
mod decls;
mod dynamic_methods;
mod expr;
mod fn_variance;
mod generic_instances;
mod imports;
mod infer;
mod interface_stubs;
mod macro_defer;
mod macro_probe;
pub(crate) use expr::NEXT_PATTERN_BINDING;
pub(crate) use macro_defer::NEXT_MONOMORPH;
mod metadata;
pub(crate) mod module_statics;
mod overloads;
mod pattern_diagnostics;
mod resolve;
mod stdlib;
mod stmt;
mod traits;
mod types;
mod validate;

/// Convenience function to lower a Haxe file
pub fn lower_haxe_file(
    file: &HaxeFile,
    string_interner: &mut StringInterner,
    string_interner_rc: Rc<RefCell<StringInterner>>,
    symbol_table: &mut SymbolTable,
    type_table: &RefCell<TypeTable>,
    scope_tree: &mut ScopeTree,
    namespace_resolver: &mut super::namespace::NamespaceResolver,
    import_resolver: &mut super::namespace::ImportResolver,
) -> LoweringResult<TypedFile> {
    let mut lowering = AstLowering::new(
        string_interner,
        string_interner_rc,
        symbol_table,
        type_table,
        scope_tree,
        namespace_resolver,
        import_resolver,
    );
    lowering.lower_file(file)
}
