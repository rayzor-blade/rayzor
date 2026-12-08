//! What a piece of syntax names and binds, for deciding what the VM compiles
//! itself and what the interpreter evaluates.

use parser::{BlockElement, Expr, ExprKind, Pattern, StringPart, UnaryOp};
use std::collections::BTreeSet;

#[derive(Default)]
pub struct Facts {
    /// Every identifier the syntax names.
    pub idents: BTreeSet<String>,
    /// Every name the syntax binds: variables, loop variables, parameters,
    /// catch variables and pattern variables.
    pub declared: BTreeSet<String>,
    pub this: bool,
    /// Reification, which reads the variables its splices name.
    pub quoted: bool,
    /// Type declarations and the like, which read the scope in ways the
    /// syntax does not show.
    pub opaque: bool,
    /// A `break` or `continue`, which belongs to a loop around the syntax.
    pub loop_flow: bool,
    /// Variables assigned, incremented or decremented, or whose fields or
    /// elements are assigned.
    pub assigned: BTreeSet<String>,
    /// Variables a method is called on: `name.method(...)`.
    pub receivers: BTreeSet<String>,
    /// A function literal, which keeps the variables it names after it is built.
    pub retains: bool,
}

/// The variable at the root of `target`: `a` in `a`, `a.b` and `a[i].c`.
fn root(target: &Expr) -> Option<&str> {
    match &target.kind {
        ExprKind::Ident(name) => Some(name),
        ExprKind::Field { expr, .. } | ExprKind::Index { expr, .. } | ExprKind::Paren(expr) => {
            root(expr)
        }
        _ => None,
    }
}

pub fn facts(expr: &Expr) -> Facts {
    let mut facts = Facts::default();
    expr_facts(expr, &mut facts);
    facts
}

fn pattern_facts(pattern: &Pattern, facts: &mut Facts) {
    match pattern {
        Pattern::Const(expr) => expr_facts(expr, facts),
        Pattern::Var(name) => {
            facts.declared.insert(name.clone());
        }
        Pattern::Constructor { params, .. } => {
            for pattern in params {
                pattern_facts(pattern, facts);
            }
        }
        Pattern::Array(patterns) | Pattern::Or(patterns) => {
            for pattern in patterns {
                pattern_facts(pattern, facts);
            }
        }
        Pattern::ArrayRest { elements, rest } => {
            for pattern in elements {
                pattern_facts(pattern, facts);
            }
            facts.declared.extend(rest.iter().cloned());
        }
        Pattern::Object { fields } => {
            for (_, pattern) in fields {
                pattern_facts(pattern, facts);
            }
        }
        Pattern::Type { var, .. } => {
            facts.declared.insert(var.clone());
        }
        Pattern::Null | Pattern::Underscore => {}
        Pattern::Extractor { expr, value } => {
            expr_facts(expr, facts);
            pattern_facts(value, facts);
        }
        Pattern::Bind { name, pattern } => {
            facts.declared.insert(name.clone());
            pattern_facts(pattern, facts);
        }
    }
}

fn block_facts(items: &[BlockElement], facts: &mut Facts) {
    for item in items {
        match item {
            BlockElement::Expr(expr) => expr_facts(expr, facts),
            BlockElement::Conditional(conditional) => {
                block_facts(&conditional.if_branch.content, facts);
                for branch in &conditional.elseif_branches {
                    block_facts(&branch.content, facts);
                }
                if let Some(branch) = &conditional.else_branch {
                    block_facts(branch, facts);
                }
            }
            BlockElement::Import(_) | BlockElement::Using(_) => {}
        }
    }
}

fn expr_facts(expr: &Expr, facts: &mut Facts) {
    use ExprKind::*;
    match &expr.kind {
        Int(_) | Float(_) | String(_) | Bool(_) | Null | Regex { .. } => {}
        This | Super => facts.this = true,
        Break | Continue => facts.loop_flow = true,
        Ident(name) => {
            facts.idents.insert(name.clone());
        }
        MacroType(_) | TypeDecl(_) | CompilerSpecific { .. } => {
            facts.quoted = true;
            facts.opaque = true;
        }
        Macro(inner) | Reify(inner) => {
            facts.quoted = true;
            expr_facts(inner, facts);
        }
        DollarIdent { name, arg } => {
            facts.quoted = true;
            facts.idents.insert(name.clone());
            if let Some(arg) = arg {
                expr_facts(arg, facts);
            }
        }
        Field { expr, field, .. } => {
            if field.starts_with('$') {
                facts.quoted = true;
                facts.idents.insert(field[1..].to_string());
            }
            expr_facts(expr, facts);
        }
        Unary { op, expr } => {
            if matches!(
                op,
                UnaryOp::PreIncr | UnaryOp::PostIncr | UnaryOp::PreDecr | UnaryOp::PostDecr
            ) && let Some(name) = root(expr)
            {
                facts.assigned.insert(name.to_string());
            }
            expr_facts(expr, facts);
        }
        Spread(expr)
        | Throw(expr)
        | Cast { expr, .. }
        | TypeCheck { expr, .. }
        | Untyped(expr)
        | Paren(expr)
        | Inline(expr) => expr_facts(expr, facts),
        Meta { meta, expr } => {
            for param in &meta.params {
                expr_facts(param, facts);
            }
            expr_facts(expr, facts);
        }
        Arrow { params, expr } => {
            facts.retains = true;
            facts
                .declared
                .extend(params.iter().map(|param| param.name.clone()));
            expr_facts(expr, facts);
        }
        Call { expr, args } => {
            if let Field { expr: base, .. } = &expr.kind
                && let Ident(name) = &base.kind
            {
                facts.receivers.insert(name.clone());
            }
            expr_facts(expr, facts);
            for arg in args {
                expr_facts(arg, facts);
            }
        }
        Index { expr, index } => {
            expr_facts(expr, facts);
            expr_facts(index, facts);
        }
        New { args, .. } | Array(args) | Tuple(args) => {
            for arg in args {
                expr_facts(arg, facts);
            }
        }
        Binary { left, right, .. } => {
            expr_facts(left, facts);
            expr_facts(right, facts);
        }
        Assign { left, right, .. } => {
            if let Some(name) = root(left) {
                facts.assigned.insert(name.to_string());
            }
            expr_facts(left, facts);
            expr_facts(right, facts);
        }
        Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            expr_facts(cond, facts);
            expr_facts(then_expr, facts);
            expr_facts(else_expr, facts);
        }
        Map(pairs) => {
            for (key, value) in pairs {
                expr_facts(key, facts);
                expr_facts(value, facts);
            }
        }
        Object(fields) => {
            for field in fields {
                expr_facts(&field.expr, facts);
            }
        }
        StringInterpolation(parts) => {
            for part in parts {
                if let StringPart::Interpolation(expr) = part {
                    expr_facts(expr, facts);
                }
            }
        }
        Block(items) => block_facts(items, facts),
        Var { name, expr, .. } | Final { name, expr, .. } => {
            facts.declared.insert(name.clone());
            if let Some(expr) = expr {
                expr_facts(expr, facts);
            }
        }
        Return(expr) => {
            if let Some(expr) = expr {
                expr_facts(expr, facts);
            }
        }
        Function(function) => {
            facts.retains = true;
            facts
                .declared
                .extend(function.params.iter().map(|param| param.name.clone()));
            for param in &function.params {
                if let Some(default) = &param.default_value {
                    expr_facts(default, facts);
                }
            }
            if let Some(body) = &function.body {
                expr_facts(body, facts);
            }
        }
        If {
            cond,
            then_branch,
            else_branch,
        } => {
            expr_facts(cond, facts);
            expr_facts(then_branch, facts);
            if let Some(branch) = else_branch {
                expr_facts(branch, facts);
            }
        }
        Switch {
            expr,
            cases,
            default,
        } => {
            expr_facts(expr, facts);
            for case in cases {
                for pattern in &case.patterns {
                    pattern_facts(pattern, facts);
                }
                if let Some(guard) = &case.guard {
                    expr_facts(guard, facts);
                }
                expr_facts(&case.body, facts);
            }
            if let Some(branch) = default {
                expr_facts(branch, facts);
            }
        }
        For {
            var,
            key_var,
            iter,
            body,
        } => {
            facts.declared.insert(var.clone());
            facts.declared.extend(key_var.iter().cloned());
            expr_facts(iter, facts);
            expr_facts(body, facts);
        }
        While { cond, body } | DoWhile { body, cond } => {
            expr_facts(cond, facts);
            expr_facts(body, facts);
        }
        Try {
            expr,
            catches,
            finally_block,
        } => {
            expr_facts(expr, facts);
            for catch in catches {
                facts.declared.insert(catch.var.clone());
                if let Some(filter) = &catch.filter {
                    expr_facts(filter, facts);
                }
                expr_facts(&catch.body, facts);
            }
            if let Some(block) = finally_block {
                expr_facts(block, facts);
            }
        }
        ArrayComprehension { for_parts, expr } => {
            for part in for_parts {
                facts.declared.insert(part.var.clone());
                facts.declared.extend(part.key_var.iter().cloned());
                expr_facts(&part.iter, facts);
            }
            expr_facts(expr, facts);
        }
        MapComprehension {
            for_parts,
            key,
            value,
        } => {
            for part in for_parts {
                facts.declared.insert(part.var.clone());
                facts.declared.extend(part.key_var.iter().cloned());
                expr_facts(&part.iter, facts);
            }
            expr_facts(key, facts);
            expr_facts(value, facts);
        }
    }
}
