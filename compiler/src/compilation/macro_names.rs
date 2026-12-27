//! The classes a macro host names where its macros emit code or ask for a type.

use super::*;

/// Calls `visit` with every expression in `expr` and whether it sits inside a
/// quoted `macro` expression.
pub(super) fn each_expr(
    expr: &parser::Expr,
    quoted: bool,
    visit: &mut dyn FnMut(&parser::Expr, bool),
) {
    use parser::ExprKind::*;
    fn elements(
        items: &[parser::BlockElement],
        quoted: bool,
        visit: &mut dyn FnMut(&parser::Expr, bool),
    ) {
        for item in items {
            match item {
                parser::BlockElement::Expr(expr) => each_expr(expr, quoted, visit),
                parser::BlockElement::Conditional(conditional) => {
                    elements(&conditional.if_branch.content, quoted, visit);
                    for branch in &conditional.elseif_branches {
                        elements(&branch.content, quoted, visit);
                    }
                    if let Some(branch) = &conditional.else_branch {
                        elements(branch, quoted, visit);
                    }
                }
                parser::BlockElement::Import(_) | parser::BlockElement::Using(_) => {}
            }
        }
    }
    visit(expr, quoted);
    macro_rules! each {
        ($expr:expr) => {
            each_expr($expr, quoted, visit)
        };
    }
    match &expr.kind {
        Macro(inner) => each_expr(inner, true, visit),
        Int(_)
        | Float(_)
        | String(_)
        | Bool(_)
        | Null
        | This
        | Super
        | Regex { .. }
        | Ident(_)
        | Break
        | Continue
        | MacroType(_)
        | TypeDecl(_) => {}
        Field { expr, .. }
        | Unary { expr, .. }
        | Spread(expr)
        | Arrow { expr, .. }
        | Throw(expr)
        | Cast { expr, .. }
        | TypeCheck { expr, .. }
        | Untyped(expr)
        | Meta { expr, .. }
        | Paren(expr)
        | Inline(expr)
        | Reify(expr) => each!(expr),
        Call { expr, args } => {
            each!(expr);
            for arg in args {
                each!(arg);
            }
        }
        Index { expr, index } => {
            each!(expr);
            each!(index);
        }
        New { args, .. } | Array(args) | Tuple(args) => {
            for arg in args {
                each!(arg);
            }
        }
        Binary { left, right, .. } | Assign { left, right, .. } => {
            each!(left);
            each!(right);
        }
        Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            each!(cond);
            each!(then_expr);
            each!(else_expr);
        }
        Map(pairs) => {
            for (key, value) in pairs {
                each!(key);
                each!(value);
            }
        }
        Object(fields) => {
            for field in fields {
                each!(&field.expr);
            }
        }
        StringInterpolation(parts) => {
            for part in parts {
                if let parser::StringPart::Interpolation(expr) = part {
                    each!(expr);
                }
            }
        }
        Block(items) => elements(items, quoted, visit),
        Var { expr, .. } | Final { expr, .. } | Return(expr) => {
            if let Some(expr) = expr {
                each!(expr);
            }
        }
        Function(function) => {
            if let Some(body) = &function.body {
                each!(body);
            }
        }
        If {
            cond,
            then_branch,
            else_branch,
        } => {
            each!(cond);
            each!(then_branch);
            if let Some(branch) = else_branch {
                each!(branch);
            }
        }
        Switch {
            expr,
            cases,
            default,
        } => {
            each!(expr);
            for case in cases {
                if let Some(guard) = &case.guard {
                    each!(guard);
                }
                each!(&case.body);
            }
            if let Some(branch) = default {
                each!(branch);
            }
        }
        For { iter, body, .. } => {
            each!(iter);
            each!(body);
        }
        While { cond, body } | DoWhile { body, cond } => {
            each!(cond);
            each!(body);
        }
        Try {
            expr,
            catches,
            finally_block,
        } => {
            each!(expr);
            for catch in catches {
                if let Some(filter) = &catch.filter {
                    each!(filter);
                }
                each!(&catch.body);
            }
            if let Some(block) = finally_block {
                each!(block);
            }
        }
        DollarIdent { arg, .. } => {
            if let Some(arg) = arg {
                each!(arg);
            }
        }
        ArrayComprehension { for_parts, expr } => {
            for part in for_parts {
                each!(&part.iter);
            }
            each!(expr);
        }
        MapComprehension {
            for_parts,
            key,
            value,
        } => {
            for part in for_parts {
                each!(&part.iter);
            }
            each!(key);
            each!(value);
        }
        CompilerSpecific { code, args, .. } => {
            each!(code);
            for arg in args {
                each!(arg);
            }
        }
    }
}

/// The path of a name chain: `a.b.C.f` is `[a, b, C, f]`.
pub(super) fn path_of(expr: &parser::Expr) -> Option<Vec<&str>> {
    match &expr.kind {
        parser::ExprKind::Ident(name) => Some(vec![name]),
        parser::ExprKind::Field { expr, field, .. } => {
            let mut path = path_of(expr)?;
            path.push(field);
            Some(path)
        }
        _ => None,
    }
}

/// `a.b.C` from a path that starts with a package: the names up to the first
/// one that starts in uppercase, there being a package before it.
fn class_of(path: &[&str]) -> Option<String> {
    let at = path
        .iter()
        .position(|name| name.starts_with(char::is_uppercase))?;
    (at > 0
        && path[..at]
            .iter()
            .all(|name| name.starts_with(char::is_lowercase)))
    .then(|| path[..=at].join("."))
}

/// Calls `visit` with the body of each function and the initializer of each
/// field in `file`.
pub(super) fn each_body(file: &parser::HaxeFile, visit: &mut dyn FnMut(&parser::Expr)) {
    for declaration in &file.declarations {
        let fields = match declaration {
            parser::TypeDeclaration::Class(class) => &class.fields,
            parser::TypeDeclaration::Abstract(class) => &class.fields,
            _ => continue,
        };
        for field in fields {
            match &field.kind {
                parser::ClassFieldKind::Function(function) => {
                    if let Some(body) = &function.body {
                        visit(body);
                    }
                }
                parser::ClassFieldKind::Var { expr, .. }
                | parser::ClassFieldKind::Final { expr, .. }
                | parser::ClassFieldKind::Property { expr, .. } => {
                    if let Some(expr) = expr {
                        visit(expr);
                    }
                }
            }
        }
    }
    for field in &file.module_fields {
        match &field.kind {
            parser::ModuleFieldKind::Function(function) => {
                if let Some(body) = &function.body {
                    visit(body);
                }
            }
            parser::ModuleFieldKind::Var { expr, .. }
            | parser::ModuleFieldKind::Final { expr, .. }
            | parser::ModuleFieldKind::Property { expr, .. } => {
                if let Some(expr) = expr {
                    visit(expr);
                }
            }
        }
    }
}

/// The classes `file`'s macros name, qualified: in code they quote (what they
/// emit into the file they expand in) and in strings that are a class path
/// whole (a type they ask for).
pub(super) fn named_by_macros(file: &parser::HaxeFile) -> Vec<String> {
    let mut named = BTreeSet::new();
    // The arguments of calls on `Compiler`, which name the classes a macro
    // changes, not the ones it reads.
    let mut targets = BTreeSet::new();
    let mut scan = |expr: &parser::Expr| {
        each_expr(expr, false, &mut |expr, quoted| match &expr.kind {
            parser::ExprKind::Call { expr: callee, args } => {
                let on_compiler = path_of(callee)
                    .is_some_and(|path| path.iter().rev().nth(1).copied() == Some("Compiler"));
                if on_compiler {
                    targets.extend(args.iter().map(|arg| std::ptr::from_ref(arg) as usize));
                }
            }
            parser::ExprKind::String(text)
                if !targets.contains(&(std::ptr::from_ref(expr) as usize)) =>
            {
                let path: Vec<&str> = text.split('.').collect();
                if path.len() > 1 && class_of(&path).is_some_and(|class| class == *text) {
                    named.insert(text.clone());
                }
            }
            parser::ExprKind::New { type_path, .. } if quoted && !type_path.package.is_empty() => {
                let mut path: Vec<&str> = type_path.package.iter().map(String::as_str).collect();
                path.push(&type_path.name);
                named.extend(class_of(&path));
            }
            parser::ExprKind::Field { .. } if quoted => {
                named.extend(path_of(expr).and_then(|path| class_of(&path)));
            }
            _ => {}
        });
    };
    each_body(file, &mut scan);
    named.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn named(source: &str) -> Vec<String> {
        let file = parser::parse_haxe_file("Probe.hx", source, false).expect("parses");
        named_by_macros(&file)
    }

    #[test]
    fn quoted_code_and_whole_class_strings_name_classes() {
        let names = named(
            "package p;\nclass H {\n\
             static function f(out:Array<Dynamic>, each:Dynamic) {\n\
             out.push(macro @:pos(each.pos) new a.b.For(() -> $each));\n\
             var v = macro a.theme.Themed.spacing(a.theme.Space.$token);\n\
             var t = tokens(\"a.theme.ColorToken\");\n\
             Compiler.addGlobalMetadata(\"a.b.Target\", \"@:keep\");\n\
             var local = a.css.Declared.has(\"x y\");\n\
             var s = \"not.a.class.name here\";\n\
             }\n}",
        );
        assert_eq!(
            names,
            [
                "a.b.For",
                "a.theme.ColorToken",
                "a.theme.Space",
                "a.theme.Themed"
            ]
        );
    }
}
