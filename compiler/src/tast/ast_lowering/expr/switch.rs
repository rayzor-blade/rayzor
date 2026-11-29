//! `switch` cases and their extra values.

use super::*;
use crate::tast::node::HasSourceLocation;
use crate::tast::{core::*, node::MemoryEffects, node::*, type_resolution, *};
use parser::{
    AbstractDecl, BinaryOp, BlockElement, ClassDecl, ClassField, ClassFieldKind, EnumConstructor,
    EnumDecl, Expr, ExprKind, Function, FunctionParam, HaxeFile, Import, InterfaceDecl, Metadata,
    Modifier, ModuleField, Package, Type, TypeDeclaration, TypeParam, TypedefDecl, UnaryOp, Using,
};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fmt;
use std::rc::Rc;
use tracing::warn;

/// Numbers the names an expanded constructor pattern binds its arguments to.
pub(crate) static NEXT_PATTERN_BINDING: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

impl<'a> AstLowering<'a> {
    fn collect_case_type_bindings(
        &mut self,
        pattern: &parser::Pattern,
        subject: &parser::Expr,
        bindings: &mut Vec<(SymbolId, TypeId)>,
    ) -> Result<(), LoweringError> {
        use parser::Pattern;
        match pattern {
            Pattern::Const(value) if matches!(value.kind, ExprKind::Object(_)) => {
                if let Some(pattern) = Self::pattern_from_expr(value) {
                    self.collect_case_type_bindings(&pattern, subject, bindings)?;
                }
            }
            Pattern::Array(patterns) => {
                if let ExprKind::Array(items) = &subject.kind {
                    for (pattern, item) in patterns.iter().zip(items) {
                        self.collect_case_type_bindings(pattern, item, bindings)?;
                    }
                }
            }
            Pattern::Object { fields, .. } => {
                for (field, pattern) in fields {
                    let accessor = Expr {
                        kind: ExprKind::Field {
                            expr: Box::new(subject.clone()),
                            field: field.clone(),
                            is_optional: false,
                        },
                        span: subject.span,
                    };
                    self.collect_case_type_bindings(pattern, &accessor, bindings)?;
                }
            }
            Pattern::Var(name)
            | Pattern::Constructor {
                path: parser::TypePath { name, .. },
                ..
            } => {
                let typed = self.lower_expression(subject)?;
                let name = self.context.intern_string(name);
                if let Some(constructor) = self.resolve_enum_constructor_of(typed.expr_type, name) {
                    let declared = self
                        .context
                        .symbol_table
                        .get_symbol(constructor)
                        .unwrap()
                        .type_id;
                    let result = match self
                        .context
                        .type_table
                        .borrow()
                        .get(declared)
                        .map(|t| &t.kind)
                    {
                        Some(TypeKind::Function { return_type, .. }) => *return_type,
                        _ => declared,
                    };
                    let subject_type = self.substitute_alias_args(typed.expr_type, bindings);
                    let mut constraints = Vec::new();
                    self.unify_type_args_inner(subject_type, result, 0, &mut constraints, false);
                    for (parameter, actual) in constraints {
                        if !bindings.iter().any(|(bound, _)| *bound == parameter) {
                            bindings.push((parameter, actual));
                        }
                    }
                }
            }
            Pattern::Or(alternatives) => {
                let mut common = None::<Vec<(SymbolId, TypeId)>>;
                for alternative in alternatives {
                    let mut branch = bindings.clone();
                    self.collect_case_type_bindings(alternative, subject, &mut branch)?;
                    match &mut common {
                        Some(common) => common.retain(|binding| branch.contains(binding)),
                        None => common = Some(branch),
                    }
                }
                if let Some(common) = common {
                    *bindings = common;
                }
            }
            _ => {}
        }
        Ok(())
    }

    pub(crate) fn lower_refined_switch_case(
        &mut self,
        case: &parser::Case,
        subject: &parser::Expr,
        as_expression: bool,
    ) -> Result<TypedSwitchCase, LoweringError> {
        let mut bindings = self.context.case_type_bindings.clone();
        if case.patterns.len() == 1 {
            self.collect_case_type_bindings(&case.patterns[0], subject, &mut bindings)?;
        }
        let saved_bindings = std::mem::replace(&mut self.context.case_type_bindings, bindings);
        let saved_scope = self.context.current_scope;
        let saved_subject = self.context.switch_discriminant_type;
        self.context.switch_discriminant_type = saved_subject
            .map(|ty| self.substitute_alias_args(ty, &self.context.case_type_bindings));
        let result = if as_expression {
            self.lower_switch_case_expression(case, subject)
        } else {
            self.lower_switch_case(case, subject)
        };
        self.context.case_type_bindings = saved_bindings;
        self.context.current_scope = saved_scope;
        self.context.switch_discriminant_type = saved_subject;
        result
    }

    /// The wildcard-plus-guard case an extractor becomes.
    fn build_extractor_case(
        &mut self,
        case: &parser::Case,
        extractor_guard: TypedExpression,
        bindings: Vec<(String, parser::Expr)>,
        as_expression: bool,
    ) -> Result<TypedSwitchCase, LoweringError> {
        let case_scope = self
            .context
            .scope_tree
            .create_scope(Some(self.context.current_scope));
        let prev_scope = self.context.current_scope;
        self.context.current_scope = case_scope;

        // Names the value side binds are declared in the case's own scope,
        // ahead of the body that reads them. Every part is read before any
        // name is bound: `case [a, b]` on a subject named `a` reads both
        // elements of that subject.
        let values = bindings
            .iter()
            .map(|(_, accessor)| self.lower_expression(accessor))
            .collect::<Result<Vec<_>, _>>()?;
        let mut prelude = Vec::with_capacity(bindings.len());
        for ((name, _), value) in bindings.iter().zip(values) {
            let interned = self.context.intern_string(name);
            let symbol_id = self
                .context
                .symbol_table
                .create_variable_in_scope(interned, case_scope);
            if let Some(scope) = self.context.scope_tree.get_scope_mut(case_scope) {
                scope.add_symbol(symbol_id, interned);
            }
            self.context
                .symbol_table
                .update_symbol_type(symbol_id, value.expr_type);
            prelude.push(TypedStatement::VarDeclaration {
                symbol_id,
                var_type: value.expr_type,
                initializer: Some(value),
                mutability: crate::tast::symbols::Mutability::Immutable,
                source_location: self.context.span_to_location(&case.span),
            });
        }

        // A `case` guard of its own still applies, on top of the extraction.
        let guard = match case.guard.as_ref() {
            Some(own) => {
                let own = self.lower_expression(own)?;
                // It reads the names the pattern binds, so they are bound
                // ahead of it as well as ahead of the body.
                let own = if prelude.is_empty() {
                    own
                } else {
                    let mut statements = prelude.clone();
                    let ty = own.expr_type;
                    statements.push(TypedStatement::Expression {
                        expression: own,
                        source_location: self.context.span_to_location(&case.span),
                    });
                    TypedExpression {
                        kind: TypedExpressionKind::Block {
                            statements,
                            scope_id: case_scope,
                        },
                        expr_type: ty,
                        usage: VariableUsage::Borrow,
                        lifetime_id: LifetimeId::from_raw(1),
                        source_location: self.context.span_to_location(&case.span),
                        metadata: ExpressionMetadata::default(),
                    }
                };
                let ty = self.context.type_table.borrow().bool_type();
                Some(TypedExpression {
                    kind: TypedExpressionKind::BinaryOp {
                        left: Box::new(extractor_guard),
                        operator: BinaryOperator::And,
                        right: Box::new(own),
                    },
                    expr_type: ty,
                    usage: VariableUsage::Borrow,
                    lifetime_id: LifetimeId::from_raw(1),
                    source_location: self.context.span_to_location(&case.span),
                    metadata: ExpressionMetadata::default(),
                })
            }
            None => Some(extractor_guard),
        };

        let body_expr = self.lower_expression(&case.body)?;
        self.context.current_scope = prev_scope;
        // The bindings and the body travel as one EXPRESSION: a switch used
        // as an expression requires every case body to be one.
        let body_expr = if prelude.is_empty() {
            body_expr
        } else {
            let body_type = body_expr.expr_type;
            let mut statements = prelude;
            statements.push(TypedStatement::Expression {
                expression: body_expr,
                source_location: self.context.span_to_location(&case.span),
            });
            TypedExpression {
                kind: TypedExpressionKind::Block {
                    statements,
                    scope_id: case_scope,
                },
                expr_type: body_type,
                usage: VariableUsage::Borrow,
                lifetime_id: LifetimeId::from_raw(1),
                source_location: self.context.span_to_location(&case.span),
                metadata: ExpressionMetadata::default(),
            }
        };
        let body = TypedStatement::Expression {
            expression: body_expr,
            source_location: self.context.span_to_location(&case.span),
        };
        let _ = as_expression;
        Ok(TypedSwitchCase {
            case_value: TypedExpression {
                kind: TypedExpressionKind::PatternPlaceholder {
                    pattern: parser::Pattern::Underscore,
                    source_location: self.context.span_to_location(&case.span),
                    variable_bindings: Vec::new(),
                },
                expr_type: self.context.type_table.borrow().dynamic_type(),
                usage: VariableUsage::Borrow,
                lifetime_id: LifetimeId::from_raw(1),
                source_location: self.context.span_to_location(&case.span),
                metadata: ExpressionMetadata::default(),
            },
            extra_case_values: Vec::new(),
            guard,
            body,
            source_location: self.context.span_to_location(&case.span),
        })
    }

    /// The switch with each top-level extractor call evaluated at most once,
    /// when a case first needs it, as haxe's matcher does; `None` when it has
    /// none left to share.
    pub(crate) fn cache_switch_extractors(
        &mut self,
        subject: &parser::Expr,
        cases: &[parser::Case],
        default: &Option<Box<parser::Expr>>,
        span: parser::Span,
    ) -> Option<parser::Expr> {
        use parser::{BlockElement, Expr, ExprKind as K, Pattern};
        fn cached(expr: &Expr) -> bool {
            matches!(&expr.kind, K::Block(items) if matches!(items.last(),
                Some(BlockElement::Expr(Expr { kind: K::Index { expr, .. }, .. }))
                    if matches!(&expr.kind, K::Ident(name) if name.starts_with("__extractor"))))
        }
        // The same call written twice is one extractor, wherever it is written.
        fn shape(expr: &Expr) -> String {
            let text = format!("{:?}", expr.kind);
            let mut out = String::with_capacity(text.len());
            let mut rest = text.as_str();
            while let Some(at) = rest.find("Span {") {
                out.push_str(&rest[..at]);
                rest = rest[at..].find('}').map_or("", |end| &rest[at + end + 1..]);
            }
            out.push_str(rest);
            out
        }
        fn collect<'p>(pattern: &'p Pattern, found: &mut Vec<(&'p Expr, String)>) {
            match pattern {
                Pattern::Extractor { expr, .. } if !cached(expr) => {
                    let key = shape(expr);
                    if !found.iter().any(|(_, k)| *k == key) {
                        found.push((expr, key));
                    }
                }
                Pattern::Or(alternatives) => alternatives.iter().for_each(|p| collect(p, found)),
                _ => {}
            }
        }
        let mut found = Vec::new();
        for case in cases {
            for pattern in &case.patterns {
                collect(pattern, &mut found);
            }
        }
        if found.is_empty() {
            return None;
        }
        let at = |kind: K| Expr { kind, span };
        // The cache is an array: a guard computes it, and a guard's
        // assignments to locals do not reach later cases.
        let mut elements = Vec::new();
        let mut replacements: Vec<(String, Expr)> = Vec::new();
        for (extractor, key) in found {
            let base = format!("__extractor{}", self.context.next_scope_id());
            let applied = Self::substitute_extractor_placeholder(extractor, subject);
            let name = || at(K::Ident(base.clone()));
            elements.push(BlockElement::Expr(at(K::Var {
                name: base.clone(),
                type_hint: None,
                expr: Some(Box::new(at(K::Array(Vec::new())))),
                attrs: Default::default(),
            })));
            // The first case to need the value computes it; the rest reuse it.
            let compute = at(K::If {
                cond: Box::new(at(K::Binary {
                    left: Box::new(at(K::Field {
                        expr: Box::new(name()),
                        field: "length".to_string(),
                        is_optional: false,
                    })),
                    op: parser::BinaryOp::Eq,
                    right: Box::new(at(K::Int(0))),
                })),
                then_branch: Box::new(at(K::Call {
                    expr: Box::new(at(K::Field {
                        expr: Box::new(name()),
                        field: "push".to_string(),
                        is_optional: false,
                    })),
                    args: vec![applied],
                })),
                else_branch: None,
            });
            let reuse = at(K::Block(vec![
                BlockElement::Expr(compute),
                BlockElement::Expr(at(K::Index {
                    expr: Box::new(name()),
                    index: Box::new(at(K::Int(0))),
                })),
            ]));
            replacements.push((key, reuse));
        }
        fn rewrite(pattern: &Pattern, replacements: &[(String, Expr)]) -> Pattern {
            match pattern {
                Pattern::Extractor { expr, value } => Pattern::Extractor {
                    expr: Box::new({
                        let key = shape(expr);
                        replacements
                            .iter()
                            .find(|(from, _)| *from == key)
                            .map_or_else(|| (**expr).clone(), |(_, to)| to.clone())
                    }),
                    value: value.clone(),
                },
                Pattern::Or(alternatives) => Pattern::Or(
                    alternatives
                        .iter()
                        .map(|p| rewrite(p, replacements))
                        .collect(),
                ),
                other => other.clone(),
            }
        }
        let cases = cases
            .iter()
            .map(|case| parser::Case {
                patterns: case
                    .patterns
                    .iter()
                    .map(|p| rewrite(p, &replacements))
                    .collect(),
                ..case.clone()
            })
            .collect();
        elements.push(BlockElement::Expr(at(K::Switch {
            expr: Box::new(subject.clone()),
            cases,
            default: default.clone(),
        })));
        Some(at(K::Block(elements)))
    }

    /// `_` inside an extractor stands for the value being switched on.
    fn substitute_extractor_placeholder(
        expr: &parser::Expr,
        subject: &parser::Expr,
    ) -> parser::Expr {
        use parser::ExprKind as K;
        let sub = |e: &parser::Expr| Box::new(Self::substitute_extractor_placeholder(e, subject));
        let sub_opt = |e: &Option<Box<parser::Expr>>| {
            e.as_ref()
                .map(|e| Box::new(Self::substitute_extractor_placeholder(e, subject)))
        };
        let replaced = match &expr.kind {
            K::Ident(name) if name == "_" => return subject.clone(),
            K::Binary { left, op, right } => K::Binary {
                left: sub(left),
                op: *op,
                right: sub(right),
            },
            K::Unary { op, expr: inner } => K::Unary {
                op: *op,
                expr: sub(inner),
            },
            K::Paren(inner) => K::Paren(sub(inner)),
            K::Field {
                expr: obj,
                field,
                is_optional,
            } => K::Field {
                expr: sub(obj),
                field: field.clone(),
                is_optional: *is_optional,
            },
            K::Index { expr: obj, index } => K::Index {
                expr: sub(obj),
                index: sub(index),
            },
            K::Call { expr: callee, args } => K::Call {
                expr: sub(callee),
                args: args
                    .iter()
                    .map(|a| Self::substitute_extractor_placeholder(a, subject))
                    .collect(),
            },
            K::Assign { left, op, right } => K::Assign {
                left: sub(left),
                op: *op,
                right: sub(right),
            },
            K::Ternary {
                cond,
                then_expr,
                else_expr,
            } => K::Ternary {
                cond: sub(cond),
                then_expr: sub(then_expr),
                else_expr: sub(else_expr),
            },
            K::Array(elements) => K::Array(
                elements
                    .iter()
                    .map(|e| Self::substitute_extractor_placeholder(e, subject))
                    .collect(),
            ),
            K::Block(elements) => K::Block(
                elements
                    .iter()
                    .map(|element| match element {
                        parser::BlockElement::Expr(e) => parser::BlockElement::Expr(
                            Self::substitute_extractor_placeholder(e, subject),
                        ),
                        other => other.clone(),
                    })
                    .collect(),
            ),
            K::Var {
                name,
                type_hint,
                expr: init,
                attrs,
            } => K::Var {
                name: name.clone(),
                type_hint: type_hint.clone(),
                expr: sub_opt(init),
                attrs: attrs.clone(),
            },
            K::Return(value) => K::Return(sub_opt(value)),
            K::Throw(value) => K::Throw(sub(value)),
            K::If {
                cond,
                then_branch,
                else_branch,
            } => K::If {
                cond: sub(cond),
                then_branch: sub(then_branch),
                else_branch: sub_opt(else_branch),
            },
            K::While { cond, body } => K::While {
                cond: sub(cond),
                body: sub(body),
            },
            K::DoWhile { body, cond } => K::DoWhile {
                body: sub(body),
                cond: sub(cond),
            },
            K::Try {
                expr: body,
                catches,
                finally_block,
            } => K::Try {
                expr: sub(body),
                catches: catches
                    .iter()
                    .map(|c| parser::Catch {
                        body: Self::substitute_extractor_placeholder(&c.body, subject),
                        ..c.clone()
                    })
                    .collect(),
                finally_block: sub_opt(finally_block),
            },
            K::Cast {
                expr: inner,
                type_hint,
            } => K::Cast {
                expr: sub(inner),
                type_hint: type_hint.clone(),
            },
            K::TypeCheck {
                expr: inner,
                type_hint,
            } => K::TypeCheck {
                expr: sub(inner),
                type_hint: type_hint.clone(),
            },
            _ => return expr.clone(),
        };
        parser::Expr {
            kind: replaced,
            span: expr.span,
        }
    }

    /// Whether a pattern needs the guard desugaring: it binds with `name =`
    /// or runs an extractor somewhere inside.
    /// A pattern matched structurally against parts of the subject.
    fn pattern_destructures(pattern: &parser::Pattern) -> bool {
        match pattern {
            parser::Pattern::Array(_) | parser::Pattern::Object { .. } => true,
            parser::Pattern::Const(value) => {
                matches!(&value.kind, parser::ExprKind::Object(fields) if !fields.is_empty())
            }
            // `case [1, 1] | [1, 0]:` matches structurally per alternative.
            parser::Pattern::Or(items) => items.iter().any(Self::pattern_destructures),
            _ => false,
        }
    }

    /// A case lowered as a guard and bindings over parts of the subject
    /// expression, which therefore re-reads the subject.
    pub(crate) fn case_reads_subject_parts(&mut self, case: &parser::Case) -> bool {
        case.patterns.first().is_some_and(|p| {
            Self::pattern_destructures(p)
                || Self::pattern_needs_guard(p)
                || matches!(p, parser::Pattern::Null)
                || self.pattern_names_type(p)
        })
    }

    /// A name in a pattern that resolves to a type: `case String:` and
    /// `TClass(haxe.ds.List)` compare against that type's value. Enum
    /// constructors and locals keep their meaning.
    fn names_type(&mut self, name: &str) -> bool {
        self.pattern_type_symbol(name).is_some()
    }

    /// The type a case name resolves to, if it names one.
    fn pattern_type_symbol(&mut self, name: &str) -> Option<crate::tast::SymbolId> {
        let symbol = if let Some((package, last)) = name.rsplit_once('.') {
            let package = package
                .split('.')
                .map(|p| self.context.intern_string(p))
                .collect();
            let last = self.context.intern_string(last);
            let path = crate::tast::namespace::QualifiedPath::new(package, last);
            let full = self.context.intern_string(name);
            self.context
                .namespace_resolver
                .lookup_symbol(&path)
                .or_else(|| self.context.symbol_table.resolve_qualified_name(full))
                .or_else(|| self.resolve_symbol_in_scope_hierarchy(last))
        } else {
            if self.names_enum_variant(name) {
                return None;
            }
            let interned = self.context.intern_string(name);
            self.resolve_symbol_in_scope_hierarchy(interned)
        };
        symbol.filter(|&s| {
            self.context.symbol_table.get_symbol(s).is_some_and(|s| {
                s.kind.is_type() && s.kind != crate::tast::SymbolKind::TypeParameter
            })
        })
    }

    /// `switch (x)` over an untyped `var x = null` local whose cases name
    /// types binds x to `Null<Class<?>>`, or `Null<Enum<?>>` when they name
    /// enums; a probe rejects a mix. Recorded for macro typing only.
    pub(crate) fn type_switch_subject_from_cases(
        &mut self,
        subject: &TypedExpression,
        cases: &[parser::Case],
    ) -> LoweringResult<()> {
        fn names(pattern: &parser::Pattern, out: &mut Vec<String>) {
            fn path(e: &Expr) -> Option<String> {
                match &e.kind {
                    ExprKind::Ident(name) => Some(name.clone()),
                    ExprKind::Field { expr, field, .. } => Some(format!("{}.{field}", path(expr)?)),
                    _ => None,
                }
            }
            match pattern {
                parser::Pattern::Var(name) => out.push(name.clone()),
                parser::Pattern::Const(e) => out.extend(path(e)),
                parser::Pattern::Or(items) => {
                    for item in items {
                        names(item, out);
                    }
                }
                _ => {}
            }
        }
        let TypedExpressionKind::Variable { symbol_id } = subject.kind else {
            return Ok(());
        };
        if !self.null_inferred.contains(&symbol_id) {
            return Ok(());
        }
        let mut named = Vec::new();
        for pattern in cases.iter().flat_map(|case| &case.patterns) {
            names(pattern, &mut named);
        }
        let mut enums = Vec::new();
        for name in named {
            if let Some(symbol) = self.pattern_type_symbol(&name) {
                enums.push(
                    self.context
                        .symbol_table
                        .get_symbol(symbol)
                        .is_some_and(|s| s.kind == crate::tast::SymbolKind::Enum),
                );
            }
        }
        let Some(&first) = enums.first() else {
            return Ok(());
        };
        let wrapped = |this: &mut Self, is_enum: bool| {
            let span = parser::Span::default();
            let ty = Type::Path {
                path: parser::TypePath {
                    package: Vec::new(),
                    name: if is_enum { "Enum" } else { "Class" }.to_string(),
                    sub: None,
                },
                params: vec![Type::Wildcard { span }],
                span,
            };
            let errors = (this.collected_errors.len(), this.context.errors.len());
            let lowered = this.lower_type(&ty);
            this.collected_errors.truncate(errors.0);
            this.context.errors.truncate(errors.1);
            lowered.ok()
        };
        let Some(bound) = wrapped(self, first) else {
            return Ok(());
        };
        let bound = self
            .context
            .type_table
            .borrow_mut()
            .create_optional_type(bound);
        if enums.iter().any(|&is_enum| is_enum != first) {
            if self.macro_probe_depth > 0
                && let Some(other) = wrapped(self, !first)
            {
                let render = |id| {
                    super::super::macro_defer::render_type(
                        id,
                        self.context.type_table,
                        self.context.symbol_table,
                        self.context.string_interner,
                        0,
                    )
                };
                return Err(LoweringError::SemanticError {
                    message: format!("{} should be {}", render(other), render(bound)),
                    location: subject.source_location,
                });
            }
            return Ok(());
        }
        self.macro_source_types.insert(symbol_id, bound);
        Ok(())
    }

    /// Whether a type name appears where the ordinary matcher would capture.
    fn pattern_names_type(&mut self, pattern: &parser::Pattern) -> bool {
        use parser::Pattern as P;
        match pattern {
            P::Var(name) => self.names_type(name),
            P::Or(items) | P::Array(items) => items.iter().any(|p| self.pattern_names_type(p)),
            P::Constructor { params, .. } => params.iter().any(|p| self.pattern_names_type(p)),
            _ => false,
        }
    }

    fn pattern_needs_guard(pattern: &parser::Pattern) -> bool {
        use parser::Pattern as P;
        match pattern {
            P::Extractor { .. } | P::Bind { .. } => true,
            P::Array(items) | P::Or(items) => items.iter().any(Self::pattern_needs_guard),
            P::ArrayRest { elements, .. } => elements.iter().any(Self::pattern_needs_guard),
            P::Object { fields } => fields.iter().any(|(_, p)| Self::pattern_needs_guard(p)),
            // The ordinary matcher compares an object argument as a literal
            // and takes an array or `null` argument for a wildcard.
            P::Constructor { params, .. } => params.iter().any(|p| {
                Self::pattern_needs_guard(p)
                    || matches!(p, P::Object { .. } | P::Array(_) | P::Null)
                    || matches!(p, P::Const(v) if matches!(v.kind, parser::ExprKind::Object(_)))
            }),
            _ => false,
        }
    }

    /// A pattern as a test on `subject` and the names it binds to parts of
    /// `subject`. The test is `None` when the pattern always matches. `None`
    /// overall means the pattern needs the real matcher (an enum
    /// constructor, a type check, a rest element).
    fn pattern_guard_parts(
        &mut self,
        pattern: &parser::Pattern,
        subject: &parser::Expr,
    ) -> Option<(Option<parser::Expr>, Vec<(String, parser::Expr)>)> {
        use parser::Pattern as P;
        let span = subject.span;
        let expr = |kind| parser::Expr { kind, span };
        let eq = |left: &parser::Expr, right: parser::Expr| {
            expr(parser::ExprKind::Binary {
                left: Box::new(left.clone()),
                op: parser::BinaryOp::Eq,
                right: Box::new(right),
            })
        };
        let field = |name: &str| {
            expr(parser::ExprKind::Field {
                expr: Box::new(subject.clone()),
                field: name.to_string(),
                is_optional: false,
            })
        };
        match pattern {
            P::Underscore => Some((None, Vec::new())),
            P::Null => Some((Some(eq(subject, expr(parser::ExprKind::Null))), Vec::new())),
            // A type name compares against the type's value.
            P::Var(name) if self.names_type(name) => {
                let mut parts = name.split('.');
                let mut value = expr(parser::ExprKind::Ident(parts.next()?.to_string()));
                for part in parts {
                    value = expr(parser::ExprKind::Field {
                        expr: Box::new(value),
                        field: part.to_string(),
                        is_optional: false,
                    });
                }
                Some((Some(eq(subject, value)), Vec::new()))
            }
            // `E.A` in a pattern names a value, never a capture.
            P::Var(name) if name.contains('.') => {
                let mut parts: Vec<String> = name.split('.').map(str::to_string).collect();
                let last = parts.pop()?;
                let constructor = P::Constructor {
                    path: parser::TypePath {
                        package: parts,
                        name: last,
                        sub: None,
                    },
                    params: Vec::new(),
                };
                self.pattern_guard_parts(&constructor, subject)
            }
            P::Var(name) => {
                if self.names_enum_variant(name) {
                    let constructor = P::Constructor {
                        path: parser::TypePath {
                            package: Vec::new(),
                            name: name.clone(),
                            sub: None,
                        },
                        params: Vec::new(),
                    };
                    self.pattern_guard_parts(&constructor, subject)
                } else {
                    Some((None, vec![(name.clone(), subject.clone())]))
                }
            }
            P::Const(value) => match &value.kind {
                // An object read as a literal: a name in a field captures,
                // anything else compares. A null never matches it.
                parser::ExprKind::Object(fields) => {
                    let mut tests = vec![Self::not_null(subject)];
                    let mut bindings = Vec::new();
                    for f in fields {
                        let inner = Self::pattern_from_expr(&f.expr)
                            .unwrap_or_else(|| P::Const(f.expr.clone()));
                        let (test, bound) = self.pattern_guard_parts(&inner, &field(&f.name))?;
                        tests.extend(test);
                        bindings.extend(bound);
                    }
                    Some((Self::conjoin(tests, span), bindings))
                }
                _ => Some((Some(eq(subject, value.clone())), Vec::new())),
            },
            P::Object { fields } => {
                let mut tests = vec![Self::not_null(subject)];
                let mut bindings = Vec::new();
                for (name, inner) in fields {
                    let (test, bound) = self.pattern_guard_parts(inner, &field(name))?;
                    tests.extend(test);
                    bindings.extend(bound);
                }
                Some((Self::conjoin(tests, span), bindings))
            }
            // `switch [a, b]` matches each element against its own
            // expression, whatever their types; nothing is indexed.
            P::Array(elements) if matches!(&subject.kind, parser::ExprKind::Array(items) if items.len() == elements.len()) =>
            {
                let parser::ExprKind::Array(items) = &subject.kind else {
                    return None;
                };
                let mut tests = Vec::new();
                let mut bindings = Vec::new();
                for (inner, item) in elements.iter().zip(items) {
                    let (test, bound) = self.pattern_guard_parts(inner, item)?;
                    tests.extend(test);
                    bindings.extend(bound);
                }
                Some((Self::conjoin(tests, span), bindings))
            }
            P::Array(elements) => {
                let length = eq(
                    &field("length"),
                    expr(parser::ExprKind::Int(elements.len() as i64)),
                );
                let mut tests = vec![Self::not_null(subject), length];
                let mut bindings = Vec::new();
                for (index, inner) in elements.iter().enumerate() {
                    let at = expr(parser::ExprKind::Index {
                        expr: Box::new(subject.clone()),
                        index: Box::new(expr(parser::ExprKind::Int(index as i64))),
                    });
                    let (test, bound) = self.pattern_guard_parts(inner, &at)?;
                    tests.extend(test);
                    bindings.extend(bound);
                }
                Some((Self::conjoin(tests, span), bindings))
            }
            // Every alternative binds the same names; each name takes the part
            // of the subject from the first alternative that matches.
            P::Or(alternatives) => {
                let mut parts = Vec::new();
                for alt in alternatives {
                    parts.push(self.pattern_guard_parts(alt, subject)?);
                }
                let mut names: Vec<&String> = parts[0].1.iter().map(|(n, _)| n).collect();
                names.sort();
                for (_, bound) in &parts[1..] {
                    let mut other: Vec<&String> = bound.iter().map(|(n, _)| n).collect();
                    other.sort();
                    if other != names {
                        return None;
                    }
                }
                let bindings = parts[0]
                    .1
                    .iter()
                    .map(|(name, _)| {
                        let value_in = |bound: &Vec<(String, parser::Expr)>| {
                            bound
                                .iter()
                                .find(|(n, _)| n == name)
                                .map(|(_, e)| e.clone())
                        };
                        let mut picked = value_in(&parts[parts.len() - 1].1)?;
                        for (test, bound) in parts[..parts.len() - 1].iter().rev() {
                            let value = value_in(bound)?;
                            picked = match test {
                                Some(test) => expr(parser::ExprKind::Ternary {
                                    cond: Box::new(test.clone()),
                                    then_expr: Box::new(value),
                                    else_expr: Box::new(picked),
                                }),
                                None => value,
                            };
                        }
                        Some((name.clone(), picked))
                    })
                    .collect::<Option<Vec<_>>>()?;
                let any = parts
                    .into_iter()
                    .map(|(test, _)| test)
                    .collect::<Option<Vec<_>>>()
                    .and_then(|tests| {
                        tests.into_iter().reduce(|a, b| {
                            expr(parser::ExprKind::Binary {
                                left: Box::new(a),
                                op: parser::BinaryOp::Or,
                                right: Box::new(b),
                            })
                        })
                    });
                Some((any, bindings))
            }
            P::Bind { name, pattern } => {
                let (test, mut bindings) = self.pattern_guard_parts(pattern, subject)?;
                bindings.insert(0, (name.clone(), subject.clone()));
                Some((test, bindings))
            }
            P::Extractor {
                expr: extractor,
                value,
            } => {
                let extracted = expr(parser::ExprKind::Paren(Box::new(
                    Self::substitute_extractor_placeholder(extractor, subject),
                )));
                self.pattern_guard_parts(value, &extracted)
            }
            // The enum test stays with the real matcher: an inner `switch`
            // binds each argument to a fresh name, and the argument patterns
            // are tested (and their names bound) through those.
            P::Constructor { path, params } => {
                let base = NEXT_PATTERN_BINDING.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let fresh: Vec<String> = (0..params.len())
                    .map(|i| format!("__pattern{base}_{i}"))
                    .collect();
                let mut tests = Vec::new();
                let mut inner_bindings = Vec::new();
                for (param, name) in params.iter().zip(&fresh) {
                    let arg = expr(parser::ExprKind::Ident(name.clone()));
                    let (test, bound) = self.pattern_guard_parts(param, &arg)?;
                    tests.extend(test);
                    inner_bindings.extend(bound);
                }
                // `case N1:` is written, and matched, as a bare name, and
                // `case E.A:` as the qualified constant.
                let shape = if params.is_empty() && path.package.is_empty() {
                    P::Var(path.name.clone())
                } else if params.is_empty() {
                    let mut chain = expr(parser::ExprKind::Ident(path.package[0].clone()));
                    for part in path.package[1..].iter().chain(std::iter::once(&path.name)) {
                        chain = expr(parser::ExprKind::Field {
                            expr: Box::new(chain),
                            field: part.clone(),
                            is_optional: false,
                        });
                    }
                    P::Const(chain)
                } else {
                    P::Constructor {
                        path: path.clone(),
                        params: fresh.iter().cloned().map(P::Var).collect(),
                    }
                };
                let within = |body: parser::Expr, otherwise: parser::Expr| {
                    expr(parser::ExprKind::Switch {
                        expr: Box::new(subject.clone()),
                        cases: vec![parser::Case {
                            patterns: vec![shape.clone()],
                            guard: None,
                            body,
                            span,
                        }],
                        default: Some(Box::new(otherwise)),
                    })
                };
                let matched = Self::conjoin(tests, span)
                    .unwrap_or_else(|| expr(parser::ExprKind::Bool(true)));
                let test = within(matched, expr(parser::ExprKind::Bool(false)));
                let bindings = inner_bindings
                    .into_iter()
                    .map(|(name, accessor)| (name, within(accessor, expr(parser::ExprKind::Null))))
                    .collect();
                Some((Some(test), bindings))
            }
            P::ArrayRest { .. } | P::Type { .. } => None,
        }
    }

    fn not_null(subject: &parser::Expr) -> parser::Expr {
        parser::Expr {
            kind: parser::ExprKind::Binary {
                left: Box::new(subject.clone()),
                op: parser::BinaryOp::NotEq,
                right: Box::new(parser::Expr {
                    kind: parser::ExprKind::Null,
                    span: subject.span,
                }),
            },
            span: subject.span,
        }
    }

    fn conjoin(tests: Vec<parser::Expr>, span: parser::Span) -> Option<parser::Expr> {
        tests.into_iter().reduce(|a, b| parser::Expr {
            kind: parser::ExprKind::Binary {
                left: Box::new(a),
                op: parser::BinaryOp::And,
                right: Box::new(b),
            },
            span,
        })
    }

    fn names_enum_variant(&mut self, name: &str) -> bool {
        let interned = self.context.intern_string(name);
        if self
            .resolve_enum_constructor_from_discriminant(interned)
            .is_some()
        {
            return true;
        }
        self.resolve_symbol_in_scope_hierarchy(interned)
            .and_then(|sym| self.context.symbol_table.get_symbol(sym))
            .is_some_and(|sy| sy.kind == crate::tast::symbols::SymbolKind::EnumVariant)
    }

    /// The abstract a subject naming an `enum abstract` value has: haxe types
    /// the value as its abstract, so a bare case name resolves to one of its
    /// values ahead of a same-named local.
    pub(crate) fn enum_abstract_value_type(&self, subject: &TypedExpression) -> Option<TypeId> {
        // A value reached through its abstract, which another module may declare.
        if let TypedExpressionKind::StaticFieldAccess { class_symbol, .. } = &subject.kind
            && self.context.symbol_table.is_enum_abstract(*class_symbol)
        {
            let ty = self.context.symbol_table.get_symbol(*class_symbol)?.type_id;
            if matches!(
                self.context.type_table.borrow().get(ty).map(|t| &t.kind),
                Some(TypeKind::Abstract { .. })
            ) {
                return Some(ty);
            }
        }
        let field = match &subject.kind {
            TypedExpressionKind::Variable { symbol_id } => *symbol_id,
            TypedExpressionKind::StaticFieldAccess { field_symbol, .. } => *field_symbol,
            _ => return None,
        };
        let owner = self.class_fields.iter().find_map(|(owner, fields)| {
            (self.context.symbol_table.is_enum_abstract(*owner) && {
                fields
                    .iter()
                    .any(|(_, symbol, is_static)| *is_static && *symbol == field)
            })
            .then_some(*owner)
        })?;
        let ty = self.context.symbol_table.get_symbol(owner)?.type_id;
        matches!(
            self.context.type_table.borrow().get(ty).map(|t| &t.kind),
            Some(TypeKind::Abstract { .. })
        )
        .then_some(ty)
    }

    /// An array or object pattern, or any pattern that binds with `name =`
    /// or runs an extractor, becomes a wildcard case guarded by its test,
    /// with its bindings declared ahead of the body.
    fn extractor_case_guard(
        &mut self,
        pattern: &parser::Pattern,
        subject: &parser::Expr,
    ) -> Option<Result<(TypedExpression, Vec<(String, parser::Expr)>), LoweringError>> {
        // `case null` is a test of the subject, never a wildcard.
        if !Self::pattern_destructures(pattern)
            && !Self::pattern_needs_guard(pattern)
            && !matches!(pattern, parser::Pattern::Null)
            && !self.pattern_names_type(pattern)
        {
            return None;
        }
        let (test, bindings) = self.pattern_guard_parts(pattern, subject)?;
        let test = test.unwrap_or(parser::Expr {
            kind: parser::ExprKind::Bool(true),
            span: subject.span,
        });
        Some(self.lower_expression(&test).map(|g| (g, bindings)))
    }

    /// Lower a switch case
    /// Lower a switch case for expression context (where case body is an expression)
    /// `case NAME:` naming a static final or inline var compares against that
    /// value, as `case C.NAME:` does; any other bare name captures.
    fn value_field_pattern(
        &mut self,
        pattern: &parser::Pattern,
        span: parser::Span,
    ) -> Option<parser::Pattern> {
        let parser::Pattern::Var(name) = pattern else {
            return None;
        };
        if name.contains('.') || self.names_enum_variant(name) {
            return None;
        }
        let interned = self.context.intern_string(name);
        let symbol_id = self.resolve_symbol_in_scope_hierarchy(interned)?;
        let symbol = self.context.symbol_table.get_symbol(symbol_id)?;
        // A value of the enum abstract being defined is a constant too.
        let abstract_value = symbol.is_static()
            && symbol.kind == crate::tast::SymbolKind::Field
            && self.class_fields.iter().any(|(owner, fields)| {
                self.context.symbol_table.is_enum_abstract(*owner)
                    && fields
                        .iter()
                        .any(|(_, field, is_static)| *is_static && *field == symbol_id)
            });
        let constant = abstract_value
            || symbol.kind != crate::tast::SymbolKind::Function
                && symbol.is_static()
                && (symbol.is_final()
                    || symbol.is_inline()
                    || symbol.mutability == crate::tast::Mutability::Immutable);
        constant.then(|| {
            parser::Pattern::Const(parser::Expr {
                kind: parser::ExprKind::Ident(name.clone()),
                span,
            })
        })
    }

    /// A bare name the switched enum abstract declares as one of its values.
    fn names_subject_abstract_value(&mut self, pattern: &parser::Pattern) -> bool {
        let parser::Pattern::Var(name) = pattern else {
            return false;
        };
        let interned = self.context.intern_string(name);
        self.resolve_enum_constructor_from_discriminant(interned)
            .and_then(|symbol| self.context.symbol_table.get_symbol(symbol))
            .is_some_and(|symbol| symbol.kind != crate::tast::symbols::SymbolKind::EnumVariant)
    }

    /// An or-pattern of values (`case A | B` over an enum abstract) is a list
    /// of case values, not a binding pattern.
    fn is_value_alternatives(&mut self, pattern: &parser::Pattern) -> bool {
        match pattern {
            parser::Pattern::Or(alternatives) => alternatives.iter().all(|alt| {
                !self.pattern_has_variables(alt) || self.names_subject_abstract_value(alt)
            }),
            _ => false,
        }
    }

    /// The case with its value-naming bare names rewritten as constants.
    fn with_value_field_patterns(&mut self, case: &parser::Case) -> Option<parser::Case> {
        let mut changed = false;
        let mut patterns = Vec::with_capacity(case.patterns.len());
        for pattern in &case.patterns {
            let rewritten = if let parser::Pattern::Or(alternatives) = pattern {
                let mut alts = Vec::with_capacity(alternatives.len());
                for alt in alternatives {
                    match self.value_field_pattern(alt, case.span) {
                        Some(p) => {
                            changed = true;
                            alts.push(p);
                        }
                        None => alts.push(alt.clone()),
                    }
                }
                parser::Pattern::Or(alts)
            } else if let Some(p) = self.value_field_pattern(pattern, case.span) {
                changed = true;
                p
            } else {
                pattern.clone()
            };
            patterns.push(rewritten);
        }
        changed.then(|| parser::Case {
            patterns,
            guard: case.guard.clone(),
            body: case.body.clone(),
            span: case.span,
        })
    }

    pub(crate) fn lower_switch_case_expression(
        &mut self,
        case: &parser::Case,
        subject: &parser::Expr,
    ) -> Result<TypedSwitchCase, LoweringError> {
        if let Some(case) = self.with_value_field_patterns(case) {
            return self.lower_switch_case_expression(&case, subject);
        }
        if let Some(guard) = case
            .patterns
            .first()
            .and_then(|p| self.extractor_case_guard(p, subject))
        {
            let (guard, bindings) = guard?;
            return self.build_extractor_case(case, guard, bindings, true);
        }
        // For switch expressions, the case body should be an expression
        let case_value = if let Some(first_pattern) = case.patterns.first() {
            // Check if this is a complex pattern that requires variable binding
            if self.pattern_has_variables(first_pattern)
                && !self.is_value_alternatives(first_pattern)
            {
                // Create a new scope for this case to bind pattern variables
                let case_scope = self
                    .context
                    .scope_tree
                    .create_scope(Some(self.context.current_scope));
                let prev_scope = self.context.current_scope;
                self.context.current_scope = case_scope;

                // Bind pattern variables in the new scope. For an or-pattern
                // (`case U8(x)|I8(x)|..`), bind from an alternative whose
                // payloads are all concrete rather than the first: a
                // cross-module-imported enum can leave a leading variant's
                // payload Dynamic while later ones are concrete, and binding
                // `x` from the Dynamic one poisons its type → the
                // switch-as-expression result temp becomes `*void` and the
                // raw payload is spuriously `haxe_unbox_int_ptr`'d at return
                // → SIGSEGV. The case VALUE still matches `first_pattern`.
                let bind_pattern = self.pick_concrete_binding_pattern(case, first_pattern);
                let var_bindings = self.bind_case_pattern_variables(bind_pattern)?;

                // For constructor patterns, create the constructor expression
                let mut case_expr =
                    self.create_constructor_expression_with_bindings(first_pattern, var_bindings)?;
                if let TypedExpressionKind::PatternPlaceholder {
                    source_location, ..
                } = &mut case_expr.kind
                {
                    *source_location = self.context.span_to_location(&case.span);
                    case_expr.source_location = *source_location;
                }

                // Lower guard in the new scope (before restoring) so pattern vars are visible
                let guard = case
                    .guard
                    .as_ref()
                    .map(|g| self.lower_expression(g))
                    .transpose()?;

                // Lower case body as expression in the new scope with bound variables
                let body_expr = self.lower_expression(&case.body)?;

                // Restore previous scope
                self.context.current_scope = prev_scope;

                let body = TypedStatement::Expression {
                    expression: body_expr,
                    source_location: self.context.span_to_location(&case.span),
                };

                return Ok(TypedSwitchCase {
                    case_value: case_expr,
                    extra_case_values: Vec::new(),
                    guard,
                    body,
                    source_location: self.context.span_to_location(&case.span),
                });
            } else {
                self.lower_pattern_to_expression(first_pattern)?
            }
        } else {
            return Err(LoweringError::IncompleteImplementation {
                feature: "Empty switch case patterns".to_string(),
                location: self.context.span_to_location(&case.span),
            });
        };

        // Multi-value clause: `case A, B:` — patterns[1..] are
        // alternates that should match the same body. The HIR layer
        // already expresses this via `HirMatchCase.patterns: Vec`;
        // carry them through TAST so we don't drop them.
        let extra_case_values = self.lower_extra_case_values(&case.patterns)?;

        // Lower case body as expression
        let body_expr = self.lower_expression(&case.body)?;

        // Convert to statement for compatibility
        let body = TypedStatement::Expression {
            expression: body_expr,
            source_location: self.context.span_to_location(&case.span),
        };

        Ok(TypedSwitchCase {
            case_value,
            extra_case_values,
            guard: case
                .guard
                .as_ref()
                .map(|g| self.lower_expression(g))
                .transpose()?,
            body,
            source_location: self.context.span_to_location(&case.span),
        })
    }

    pub(crate) fn lower_switch_case(
        &mut self,
        case: &parser::Case,
        subject: &parser::Expr,
    ) -> Result<TypedSwitchCase, LoweringError> {
        if let Some(case) = self.with_value_field_patterns(case) {
            return self.lower_switch_case(&case, subject);
        }
        if let Some(guard) = case
            .patterns
            .first()
            .and_then(|p| self.extractor_case_guard(p, subject))
        {
            let (guard, bindings) = guard?;
            return self.build_extractor_case(case, guard, bindings, false);
        }
        // For now, use the first pattern as the case value
        // TODO: Handle multiple patterns and guards properly
        let case_value = if let Some(first_pattern) = case.patterns.first() {
            // Check if this is a complex pattern that requires variable binding
            if self.pattern_has_variables(first_pattern)
                && !self.is_value_alternatives(first_pattern)
            {
                // Create a new scope for this case to bind pattern variables
                let case_scope = self
                    .context
                    .scope_tree
                    .create_scope(Some(self.context.current_scope));
                let prev_scope = self.context.current_scope;
                self.context.current_scope = case_scope;

                // Bind pattern variables in the new scope. For an or-pattern
                // (`case U8(x)|I8(x)|..`), bind from an alternative whose
                // payloads are all concrete rather than the first: a
                // cross-module-imported enum can leave a leading variant's
                // payload Dynamic while later ones are concrete, and binding
                // `x` from the Dynamic one poisons its type → the
                // switch-as-expression result temp becomes `*void` and the
                // raw payload is spuriously `haxe_unbox_int_ptr`'d at return
                // → SIGSEGV. The case VALUE still matches `first_pattern`.
                let bind_pattern = self.pick_concrete_binding_pattern(case, first_pattern);
                let var_bindings = self.bind_case_pattern_variables(bind_pattern)?;

                // For constructor patterns, create the constructor expression
                let mut case_expr =
                    self.create_constructor_expression_with_bindings(first_pattern, var_bindings)?;
                if let TypedExpressionKind::PatternPlaceholder {
                    source_location, ..
                } = &mut case_expr.kind
                {
                    *source_location = self.context.span_to_location(&case.span);
                    case_expr.source_location = *source_location;
                }

                // Lower guard in the new scope (before restoring) so pattern vars are visible
                let guard = case
                    .guard
                    .as_ref()
                    .map(|g| self.lower_expression(g))
                    .transpose()?;

                // Lower case body in the new scope with bound variables
                let body = self.lower_expression_to_statement(&case.body)?;

                // Restore previous scope
                self.context.current_scope = prev_scope;

                return Ok(TypedSwitchCase {
                    case_value: case_expr,
                    extra_case_values: Vec::new(),
                    guard,
                    body,
                    source_location: self.context.span_to_location(&case.span),
                });
            } else {
                // Simple patterns can be converted to expressions directly
                self.lower_pattern_to_expression(first_pattern)?
            }
        } else {
            return Err(LoweringError::IncompleteImplementation {
                feature: "Empty switch case patterns".to_string(),
                location: self.context.span_to_location(&case.span),
            });
        };

        // Multi-value clause: see `lower_switch_case_expression`.
        let extra_case_values = self.lower_extra_case_values(&case.patterns)?;

        // Lower case body as statement
        let body = self.lower_expression_to_statement(&case.body)?;

        Ok(TypedSwitchCase {
            case_value,
            extra_case_values,
            guard: case
                .guard
                .as_ref()
                .map(|g| self.lower_expression(g))
                .transpose()?,
            body,
            source_location: self.context.span_to_location(&case.span),
        })
    }

    /// Lower the trailing patterns of a `case A, B, C:` multi-value
    /// clause (patterns 1..). The first pattern is handled separately
    /// because it may involve var binding / constructor expression
    /// synthesis; the extras for now are restricted to *simple*
    /// patterns (literals, named consts, idents that aren't binders).
    /// Complex extras silently fall through to a single-pattern
    /// match — flagged via a TODO so the regression test catches it
    /// if it bites in real code.
    #[allow(clippy::wrong_self_convention)]
    fn lower_extra_case_values(
        &mut self,
        patterns: &[parser::Pattern],
    ) -> Result<Vec<TypedExpression>, LoweringError> {
        // Two shapes produce multi-value alternates:
        //
        // 1. `Case.patterns` has length > 1 — older parser path that
        //    kept `case A, B:` as a Vec.
        // 2. `Case.patterns` has length 1 but the single pattern is
        //    `Pattern::Or(alternatives)` — the rd parser collapses
        //    `case A, B:` into one `Pattern::Or` (see
        //    `parser/src/rd/expr.rs` around line 798).
        //
        // Both shapes feed into the same "match any of these" semantic;
        // the TAST layer flattens them into a single
        // `extra_case_values` list so HIR/MIR don't need to know
        // which parser produced the input. The *first* alternate
        // becomes `case_value` (handled by the caller); we return
        // the remaining alternates here.
        if patterns.is_empty() {
            return Ok(Vec::new());
        }
        let mut alternates: Vec<&parser::Pattern> = Vec::new();
        // Skip the first pattern — it's `case_value` already.
        // BUT if that first pattern is a `Pattern::Or`, its first
        // alt was already used as `case_value`; the rest go into
        // alternates. Then any further `patterns[1..]` (older parser
        // shape) get appended too.
        if let parser::Pattern::Or(alts) = &patterns[0] {
            for alt in alts.iter().skip(1) {
                alternates.push(alt);
            }
        }
        for p in &patterns[1..] {
            if let parser::Pattern::Or(alts) = p {
                for alt in alts {
                    alternates.push(alt);
                }
            } else {
                alternates.push(p);
            }
        }
        let mut extras = Vec::with_capacity(alternates.len());
        for p in alternates {
            // Skip extras that would need variable bindings —
            // multi-value-with-bindings is a rare combination and
            // mixing bindings across alternates would require the
            // pattern compiler to merge their scopes.
            if self.pattern_has_variables(p) && !self.names_subject_abstract_value(p) {
                continue;
            }
            match self.lower_pattern_to_expression(p) {
                Ok(expr) => extras.push(expr),
                Err(_) => continue,
            }
        }
        Ok(extras)
    }
}
