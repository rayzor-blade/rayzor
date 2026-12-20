//! Reification Engine for Haxe Macros
//!
//! Handles the conversion between macro-time code and AST construction.
//!
//! In Haxe, `macro { expr }` creates an expression that, when evaluated at
//! compile time, produces an AST representation of `expr`. Dollar identifiers
//! within reification blocks allow splicing runtime values into the constructed AST:
//!
//! - `$v{value}` — splice a value as a constant expression
//! - `$i{ident}` — splice as an identifier
//! - `$e{expr}` — splice an expression directly
//! - `$a{array}` — splice array elements
//! - `$p{path}` — splice as a type path
//! - `$b{block}` — splice as a block of statements

use super::ast_bridge::{self, span_to_location};
use super::environment::Environment;
use super::errors::MacroError;
use super::value::MacroValue;
use parser::{Expr, ExprKind, Span};
use std::sync::Arc;

/// The reification engine processes macro blocks and dollar identifiers.
pub struct ReificationEngine;

/// Whether `elements` are the declarations of one `var a, b` statement.
fn declares_a_group(elements: &[parser::BlockElement]) -> bool {
    let declaration = |element: &parser::BlockElement| match element {
        parser::BlockElement::Expr(Expr {
            kind: ExprKind::Var { attrs, .. } | ExprKind::Final { attrs, .. },
            ..
        }) => Some(attrs.grouped),
        _ => None,
    };
    elements.len() > 1
        && declaration(&elements[0]) == Some(false)
        && elements[1..]
            .iter()
            .all(|element| declaration(element) == Some(true))
}

impl ReificationEngine {
    pub(crate) fn reify_type(
        ty: &parser::Type,
        env: &Environment,
    ) -> Result<MacroValue, MacroError> {
        Ok(super::expr_adt::complex_type_of(&Self::process_type(
            ty, env,
        )?))
    }

    /// A type position that may be empty: a `$t` holding null leaves it so.
    fn process_optional_type(
        ty: &parser::Type,
        env: &Environment,
    ) -> Result<Option<parser::Type>, MacroError> {
        if let parser::Type::Path { path, params, .. } = ty
            && path.package.is_empty()
            && path.sub.is_none()
            && params.is_empty()
            && let Some(name) = path.name.strip_prefix('$')
            && matches!(env.get(name), Some(MacroValue::Null))
        {
            return Ok(None);
        }
        Self::process_type(ty, env).map(Some)
    }

    fn process_type(ty: &parser::Type, env: &Environment) -> Result<parser::Type, MacroError> {
        use parser::Type;
        let mut ty = ty.clone();
        match &mut ty {
            Type::Path { path, params, span } => {
                if path.package.is_empty() && path.sub.is_none() && params.is_empty() {
                    if let Some(name) = path.name.strip_prefix('$') {
                        return env
                            .get(name)
                            .and_then(|v| super::expr_adt::type_of_value(&v, *span))
                            .ok_or_else(|| MacroError::ReificationError {
                                message: format!("type splice '${name}' requires a ComplexType"),
                                location: span_to_location(*span),
                            });
                    }
                }
                *params = params
                    .iter()
                    .map(|p| Self::process_type(p, env))
                    .collect::<Result<_, _>>()?;
            }
            Type::Function { params, ret, .. } => {
                *params = params
                    .iter()
                    .map(|p| Self::process_type(p, env))
                    .collect::<Result<_, _>>()?;
                **ret = Self::process_type(ret, env)?;
            }
            Type::Anonymous { fields, .. } => {
                for field in fields {
                    field.type_hint = Self::process_type(&field.type_hint, env)?;
                }
            }
            Type::Optional { inner, .. }
            | Type::Parenthesis { inner, .. }
            | Type::Named { inner, .. } => {
                **inner = Self::process_type(inner, env)?;
            }
            Type::Intersection { left, right, .. } => {
                **left = Self::process_type(left, env)?;
                **right = Self::process_type(right, env)?;
            }
            Type::Const { .. } | Type::Wildcard { .. } => {}
        }
        Ok(ty)
    }

    pub(crate) fn process_name(
        name: &str,
        env: &Environment,
        span: Span,
    ) -> Result<String, MacroError> {
        let Some(var) = name.strip_prefix('$') else {
            return Ok(name.to_string());
        };
        let var = var
            .strip_prefix("i{")
            .and_then(|var| var.strip_suffix('}'))
            .unwrap_or(var);
        match env.get(var) {
            Some(MacroValue::String(value)) => Ok(value.to_string()),
            _ => Err(MacroError::ReificationError {
                message: format!("name splice '${var}' requires a String"),
                location: span_to_location(span),
            }),
        }
    }

    /// Reify an expression from a `macro { ... }` block.
    ///
    /// This takes the AST inside a macro block and converts it into a
    /// MacroValue::Expr that represents the expression tree. Dollar
    /// identifiers within the expression are evaluated against the
    /// provided environment and spliced into the result.
    pub fn reify_expr(expr: &Expr, env: &Environment) -> Result<MacroValue, MacroError> {
        let reified = Self::process_expr(expr, env)?;
        Ok(MacroValue::expr(reified))
    }

    /// Process an expression, resolving dollar identifiers against the environment.
    ///
    /// Non-dollar expressions are returned as-is (they become literal AST nodes).
    /// Dollar identifiers are evaluated and their results are spliced into the output.
    /// Call or `new` arguments: `$a{exprs}` as the only argument is the
    /// argument list; beside other arguments it is one array literal.
    fn process_args(args: &[Expr], env: &Environment) -> Result<Vec<Expr>, MacroError> {
        if args.len() == 1 {
            return Self::process_list(args, env);
        }
        args.iter().map(|e| Self::process_expr(e, env)).collect()
    }

    /// A list of expressions (array elements, metadata parameters) in which
    /// `$a{exprs}` splices its elements in place.
    fn process_list(elements: &[Expr], env: &Environment) -> Result<Vec<Expr>, MacroError> {
        let mut out: Vec<Expr> = Vec::with_capacity(elements.len());
        for e in elements {
            if let ExprKind::DollarIdent {
                name,
                arg: Some(arg),
            } = &e.kind
            {
                if name == "a" {
                    match Self::eval_simple_expr(arg, env, e.span)? {
                        MacroValue::Array(items) => {
                            for item in items.read().iter() {
                                out.push(match item {
                                    MacroValue::Expr(inner) => (*inner.read()).clone(),
                                    other => ast_bridge::value_to_expr(other),
                                });
                            }
                            continue;
                        }
                        other => {
                            return Err(MacroError::ReificationError {
                                message: format!(
                                    "$a{{}} expects an Array, got {}",
                                    other.type_name()
                                ),
                                location: span_to_location(e.span),
                            });
                        }
                    }
                }
            }
            out.push(Self::process_expr(e, env)?);
        }
        Ok(out)
    }

    fn process_expr(expr: &Expr, env: &Environment) -> Result<Expr, MacroError> {
        if let ExprKind::Meta { meta, expr: inner } = &expr.kind
            && meta.name.trim_start_matches(':') == "pos"
            && let Some(position) = meta.params.first()
        {
            let position = Self::eval_simple_expr(position, env, expr.span)?;
            if super::context_api::position_span(&position).is_some() {
                let mut scoped = env.clone();
                scoped.push_scope();
                scoped.define("\0reify_position", position);
                return Self::process_expr(inner, &scoped);
            }
        }
        let mut result = Self::process_expr_inner(expr, env)?;
        if !matches!(expr.kind, ExprKind::DollarIdent { .. })
            && let Some(span) = env
                .get("\0reify_position")
                .as_ref()
                .and_then(super::context_api::position_span)
        {
            result.span = span;
        }
        Ok(result)
    }

    fn process_expr_inner(expr: &Expr, env: &Environment) -> Result<Expr, MacroError> {
        match &expr.kind {
            // Dollar identifier — splice from environment
            ExprKind::DollarIdent { name, arg } => {
                Self::process_dollar_ident(name, arg.as_deref(), env, expr.span)
            }

            // Recursively process sub-expressions in compound nodes
            ExprKind::Block(elements) => {
                let mut new_elements = Vec::with_capacity(elements.len());
                for elem in elements {
                    match elem {
                        parser::BlockElement::Expr(e) => {
                            let processed = Self::process_expr(e, env)?;
                            match processed.kind {
                                // A spliced declaration of several locals declares them
                                // in this block, not in a block of its own.
                                ExprKind::Block(declarations)
                                    if matches!(e.kind, ExprKind::DollarIdent { .. })
                                        && declares_a_group(&declarations) =>
                                {
                                    new_elements.extend(declarations);
                                }
                                kind => new_elements.push(parser::BlockElement::Expr(Expr {
                                    kind,
                                    span: processed.span,
                                })),
                            }
                        }
                        other => new_elements.push(other.clone()),
                    }
                }
                Ok(Expr {
                    kind: ExprKind::Block(new_elements),
                    span: expr.span,
                })
            }

            ExprKind::Call { expr: callee, args } => {
                let new_callee = Self::process_expr(callee, env)?;
                Ok(Expr {
                    kind: ExprKind::Call {
                        expr: Box::new(new_callee),
                        args: Self::process_args(args, env)?,
                    },
                    span: expr.span,
                })
            }

            ExprKind::Field {
                expr: base,
                field,
                is_optional,
            } => {
                let new_base = Self::process_expr(base, env)?;
                let field = Self::process_name(field, env, expr.span)?;
                Ok(Expr {
                    kind: ExprKind::Field {
                        expr: Box::new(new_base),
                        field,
                        is_optional: *is_optional,
                    },
                    span: expr.span,
                })
            }

            ExprKind::Binary { left, op, right } => {
                let new_left = Self::process_expr(left, env)?;
                let new_right = Self::process_expr(right, env)?;
                Ok(Expr {
                    kind: ExprKind::Binary {
                        left: Box::new(new_left),
                        op: *op,
                        right: Box::new(new_right),
                    },
                    span: expr.span,
                })
            }

            ExprKind::Unary { op, expr: inner } => {
                let new_inner = Self::process_expr(inner, env)?;
                Ok(Expr {
                    kind: ExprKind::Unary {
                        op: *op,
                        expr: Box::new(new_inner),
                    },
                    span: expr.span,
                })
            }

            ExprKind::If {
                cond,
                then_branch,
                else_branch,
            } => {
                let new_cond = Self::process_expr(cond, env)?;
                let new_then = Self::process_expr(then_branch, env)?;
                let new_else = else_branch
                    .as_ref()
                    .map(|e| Self::process_expr(e, env))
                    .transpose()?;
                Ok(Expr {
                    kind: ExprKind::If {
                        cond: Box::new(new_cond),
                        then_branch: Box::new(new_then),
                        else_branch: new_else.map(Box::new),
                    },
                    span: expr.span,
                })
            }

            ExprKind::Return(inner) => {
                let new_inner = inner
                    .as_ref()
                    .map(|e| Self::process_expr(e, env))
                    .transpose()?;
                Ok(Expr {
                    kind: ExprKind::Return(new_inner.map(Box::new)),
                    span: expr.span,
                })
            }

            ExprKind::Var {
                name,
                type_hint,
                expr: init,
                attrs,
            } => {
                let new_init = init
                    .as_ref()
                    .map(|e| Self::process_expr(e, env))
                    .transpose()?;
                Ok(Expr {
                    kind: ExprKind::Var {
                        name: Self::process_name(name, env, expr.span)?,
                        type_hint: type_hint
                            .as_ref()
                            .map(|ty| Self::process_optional_type(ty, env))
                            .transpose()?
                            .flatten(),
                        expr: new_init.map(Box::new),
                        attrs: attrs.clone(),
                    },
                    span: expr.span,
                })
            }

            ExprKind::Array(elements) => Ok(Expr {
                kind: ExprKind::Array(Self::process_list(elements, env)?),
                span: expr.span,
            }),

            ExprKind::Function(func) => {
                let mut func = func.clone();
                func.name = Self::process_name(&func.name, env, expr.span)?;
                func.return_type = func
                    .return_type
                    .as_ref()
                    .map(|ty| Self::process_optional_type(ty, env))
                    .transpose()?
                    .flatten();
                func.body = func
                    .body
                    .as_ref()
                    .map(|body| Self::process_expr(body, env).map(std::sync::Arc::new))
                    .transpose()?;
                for param in &mut func.params {
                    param.name = Self::process_name(&param.name, env, param.span)?;
                    param.type_hint = param
                        .type_hint
                        .as_ref()
                        .map(|ty| Self::process_optional_type(ty, env))
                        .transpose()?
                        .flatten();
                    param.default_value = param
                        .default_value
                        .as_ref()
                        .map(|e| Self::process_expr(e, env).map(Box::new))
                        .transpose()?;
                }
                Ok(Expr {
                    kind: ExprKind::Function(func),
                    span: expr.span,
                })
            }

            ExprKind::Arrow { params, expr: body } => {
                let mut params = params.clone();
                for param in &mut params {
                    param.name = Self::process_name(&param.name, env, expr.span)?;
                    param.type_hint = param
                        .type_hint
                        .as_ref()
                        .map(|ty| Self::process_optional_type(ty, env))
                        .transpose()?
                        .flatten();
                }
                Ok(Expr {
                    kind: ExprKind::Arrow {
                        params,
                        expr: Box::new(Self::process_expr(body, env)?),
                    },
                    span: expr.span,
                })
            }

            ExprKind::Final {
                name,
                type_hint,
                expr: init,
                attrs,
            } => Ok(Expr {
                kind: ExprKind::Final {
                    name: Self::process_name(name, env, expr.span)?,
                    type_hint: type_hint
                        .as_ref()
                        .map(|ty| Self::process_optional_type(ty, env))
                        .transpose()?
                        .flatten(),
                    expr: init
                        .as_ref()
                        .map(|e| Self::process_expr(e, env).map(Box::new))
                        .transpose()?,
                    attrs: attrs.clone(),
                },
                span: expr.span,
            }),

            ExprKind::Assign { left, op, right } => {
                let new_left = Self::process_expr(left, env)?;
                let new_right = Self::process_expr(right, env)?;
                Ok(Expr {
                    kind: ExprKind::Assign {
                        left: Box::new(new_left),
                        op: *op,
                        right: Box::new(new_right),
                    },
                    span: expr.span,
                })
            }

            ExprKind::Index { expr: base, index } => {
                let new_base = Self::process_expr(base, env)?;
                let new_index = Self::process_expr(index, env)?;
                Ok(Expr {
                    kind: ExprKind::Index {
                        expr: Box::new(new_base),
                        index: Box::new(new_index),
                    },
                    span: expr.span,
                })
            }

            ExprKind::Paren(inner) => {
                let new_inner = Self::process_expr(inner, env)?;
                Ok(Expr {
                    kind: ExprKind::Paren(Box::new(new_inner)),
                    span: expr.span,
                })
            }

            ExprKind::Tuple(elements) => {
                let new_elements = elements
                    .iter()
                    .map(|e| Self::process_expr(e, env))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(Expr {
                    kind: ExprKind::Tuple(new_elements),
                    span: expr.span,
                })
            }

            ExprKind::New {
                type_path,
                params,
                args,
            } => {
                let (type_path, params) = if type_path.package.is_empty()
                    && type_path.sub.is_none()
                    && type_path.name.starts_with('$')
                {
                    let name = &type_path.name[1..];
                    env.get(name)
                        .and_then(|value| super::expr_adt::type_path_of(&value, expr.span))
                        .ok_or_else(|| MacroError::ReificationError {
                            message: format!("constructor splice '${name}' requires a TypePath"),
                            location: span_to_location(expr.span),
                        })?
                } else {
                    (type_path.clone(), params.clone())
                };
                Ok(Expr {
                    kind: ExprKind::New {
                        type_path,
                        params: params
                            .iter()
                            .map(|ty| Self::process_type(ty, env))
                            .collect::<Result<_, _>>()?,
                        args: Self::process_args(args, env)?,
                    },
                    span: expr.span,
                })
            }

            ExprKind::Object(fields) => {
                let fields = fields
                    .iter()
                    .map(|f| {
                        Ok(parser::ObjectField {
                            name: Self::process_name(&f.name, env, f.span)?,
                            expr: Self::process_expr(&f.expr, env)?,
                            span: f.span,
                            quoted: f.quoted,
                        })
                    })
                    .collect::<Result<Vec<_>, MacroError>>()?;
                Ok(Expr {
                    kind: ExprKind::Object(fields),
                    span: expr.span,
                })
            }

            ExprKind::Meta { meta, expr: inner } => {
                let mut meta = meta.clone();
                meta.params = Self::process_list(&meta.params, env)?;
                Ok(Expr {
                    kind: ExprKind::Meta {
                        meta,
                        expr: Box::new(Self::process_expr(inner, env)?),
                    },
                    span: expr.span,
                })
            }

            ExprKind::Ternary {
                cond,
                then_expr,
                else_expr,
            } => Ok(Expr {
                kind: ExprKind::Ternary {
                    cond: Box::new(Self::process_expr(cond, env)?),
                    then_expr: Box::new(Self::process_expr(then_expr, env)?),
                    else_expr: Box::new(Self::process_expr(else_expr, env)?),
                },
                span: expr.span,
            }),

            ExprKind::Cast {
                expr: inner,
                type_hint,
            } => Ok(Expr {
                kind: ExprKind::Cast {
                    expr: Box::new(Self::process_expr(inner, env)?),
                    type_hint: type_hint
                        .as_ref()
                        .map(|ty| Self::process_optional_type(ty, env))
                        .transpose()?
                        .flatten(),
                },
                span: expr.span,
            }),

            ExprKind::TypeCheck {
                expr: inner,
                type_hint,
            } => Ok(Expr {
                kind: ExprKind::TypeCheck {
                    expr: Box::new(Self::process_expr(inner, env)?),
                    type_hint: Self::process_type(type_hint, env)?,
                },
                span: expr.span,
            }),

            ExprKind::While { cond, body } => Ok(Expr {
                kind: ExprKind::While {
                    cond: Box::new(Self::process_expr(cond, env)?),
                    body: Box::new(Self::process_expr(body, env)?),
                },
                span: expr.span,
            }),

            ExprKind::For {
                var,
                key_var,
                iter,
                body,
            } => Ok(Expr {
                kind: ExprKind::For {
                    var: Self::process_name(var, env, expr.span)?,
                    key_var: key_var
                        .as_ref()
                        .map(|key| Self::process_name(key, env, expr.span))
                        .transpose()?,
                    iter: Box::new(Self::process_expr(iter, env)?),
                    body: Box::new(Self::process_expr(body, env)?),
                },
                span: expr.span,
            }),

            ExprKind::Throw(inner) => Ok(Expr {
                kind: ExprKind::Throw(Box::new(Self::process_expr(inner, env)?)),
                span: expr.span,
            }),

            ExprKind::Untyped(inner) => Ok(Expr {
                kind: ExprKind::Untyped(Box::new(Self::process_expr(inner, env)?)),
                span: expr.span,
            }),

            ExprKind::Switch {
                expr: scrutinee,
                cases,
                default,
            } => {
                let cases = cases
                    .iter()
                    .map(|case| {
                        Ok(parser::Case {
                            patterns: case
                                .patterns
                                .iter()
                                .map(|pattern| Self::process_pattern(pattern, env))
                                .collect::<Result<_, _>>()?,
                            guard: case
                                .guard
                                .as_ref()
                                .map(|guard| Self::process_expr(guard, env))
                                .transpose()?,
                            body: Self::process_expr(&case.body, env)?,
                            span: case.span,
                        })
                    })
                    .collect::<Result<Vec<_>, MacroError>>()?;
                Ok(Expr {
                    kind: ExprKind::Switch {
                        expr: Box::new(Self::process_expr(scrutinee, env)?),
                        cases,
                        default: default
                            .as_ref()
                            .map(|default| Self::process_expr(default, env).map(Box::new))
                            .transpose()?,
                    },
                    span: expr.span,
                })
            }

            ExprKind::Try {
                expr: body,
                catches,
                finally_block,
            } => {
                let catches = catches
                    .iter()
                    .map(|catch| {
                        Ok(parser::Catch {
                            var: Self::process_name(&catch.var, env, catch.span)?,
                            type_hint: catch
                                .type_hint
                                .as_ref()
                                .map(|ty| Self::process_type(ty, env))
                                .transpose()?,
                            filter: None,
                            body: Self::process_expr(&catch.body, env)?,
                            span: catch.span,
                        })
                    })
                    .collect::<Result<Vec<_>, MacroError>>()?;
                Ok(Expr {
                    kind: ExprKind::Try {
                        expr: Box::new(Self::process_expr(body, env)?),
                        catches,
                        finally_block: finally_block
                            .as_ref()
                            .map(|block| Self::process_expr(block, env).map(Box::new))
                            .transpose()?,
                    },
                    span: expr.span,
                })
            }

            ExprKind::DoWhile { body, cond } => Ok(Expr {
                kind: ExprKind::DoWhile {
                    body: Box::new(Self::process_expr(body, env)?),
                    cond: Box::new(Self::process_expr(cond, env)?),
                },
                span: expr.span,
            }),

            ExprKind::Map(entries) => Ok(Expr {
                kind: ExprKind::Map(
                    entries
                        .iter()
                        .map(|(key, value)| {
                            Ok((
                                Self::process_expr(key, env)?,
                                Self::process_expr(value, env)?,
                            ))
                        })
                        .collect::<Result<_, MacroError>>()?,
                ),
                span: expr.span,
            }),

            ExprKind::Spread(inner) => Ok(Expr {
                kind: ExprKind::Spread(Box::new(Self::process_expr(inner, env)?)),
                span: expr.span,
            }),

            ExprKind::Inline(inner) => Ok(Expr {
                kind: ExprKind::Inline(Box::new(Self::process_expr(inner, env)?)),
                span: expr.span,
            }),

            ExprKind::StringInterpolation(parts) => Ok(Expr {
                kind: ExprKind::StringInterpolation(
                    parts
                        .iter()
                        .map(|part| match part {
                            parser::StringPart::Interpolation(inner) => {
                                Self::process_expr(inner, env)
                                    .map(parser::StringPart::Interpolation)
                            }
                            literal => Ok(literal.clone()),
                        })
                        .collect::<Result<_, MacroError>>()?,
                ),
                span: expr.span,
            }),

            // Leaf nodes — return as-is
            _ => Ok(expr.clone()),
        }
    }

    /// A case pattern with its splices filled in: `case $pat:` takes the
    /// pattern an expression spells, and nested patterns are processed in turn.
    fn process_pattern(
        pattern: &parser::Pattern,
        env: &Environment,
    ) -> Result<parser::Pattern, MacroError> {
        use parser::Pattern as P;
        let each = |patterns: &[P]| -> Result<Vec<P>, MacroError> {
            patterns
                .iter()
                .map(|pattern| Self::process_pattern(pattern, env))
                .collect()
        };
        Ok(match pattern {
            P::Const(expr) if matches!(expr.kind, ExprKind::DollarIdent { .. }) => {
                super::interpreter::pattern_of_expr(&Self::process_expr(expr, env)?)
            }
            P::Const(expr) => P::Const(Self::process_expr(expr, env)?),
            P::Constructor { path, params } => P::Constructor {
                path: path.clone(),
                params: each(params)?,
            },
            P::Array(items) => P::Array(each(items)?),
            P::Or(items) => P::Or(each(items)?),
            P::Object { fields } => P::Object {
                fields: fields
                    .iter()
                    .map(|(name, pattern)| Ok((name.clone(), Self::process_pattern(pattern, env)?)))
                    .collect::<Result<_, MacroError>>()?,
            },
            P::Extractor { expr, value } => P::Extractor {
                expr: Box::new(Self::process_expr(expr, env)?),
                value: Box::new(Self::process_pattern(value, env)?),
            },
            P::Bind { name, pattern } => P::Bind {
                name: name.clone(),
                pattern: Box::new(Self::process_pattern(pattern, env)?),
            },
            other => other.clone(),
        })
    }

    /// Process a dollar identifier, resolving it against the environment.
    ///
    /// Supported forms:
    /// - `$v{expr}` — value splice: evaluate expr, convert to constant AST node
    /// - `$i{expr}` — identifier splice: evaluate expr (must be string), use as identifier
    /// - `$e{expr}` — expression splice: evaluate expr (must be Expr), insert directly
    /// - `$a{expr}` — array splice: evaluate expr (must be Array<Expr>), splice elements
    /// - `$p{expr}` — path splice: evaluate expr (must be string), use as type path
    /// - `$b{expr}` — block splice: evaluate expr (must be Array<Expr>), use as block
    /// - `$name` (no arg) — simple identifier splice from environment
    fn process_dollar_ident(
        name: &str,
        arg: Option<&Expr>,
        env: &Environment,
        span: Span,
    ) -> Result<Expr, MacroError> {
        let location = span_to_location(span);
        // `${expr}` is `$e{expr}`.
        let name = if name.is_empty() { "e" } else { name };

        match (name, arg) {
            // $v{expr}, $i{expr}, $e{expr}, $a{expr}, $p{expr}, $b{expr}
            // Evaluate the arg expression against the environment, then splice.
            (kind @ ("v" | "i" | "e" | "a" | "p" | "b"), Some(arg_expr)) => {
                // Evaluate the argument: for simple Ident, look up in env;
                // for literals, convert directly; otherwise error.
                let val = Self::eval_simple_expr(arg_expr, env, span)?;
                let result = Self::splice_value(kind, val, span)?;
                Ok(result)
            }

            // $name (no argument) — simple variable splice from environment
            (var_name, None) => {
                if let Some(value) = env.get(var_name) {
                    Ok(ast_bridge::value_to_expr(&value))
                } else {
                    Err(MacroError::UndefinedVariable {
                        name: format!("${}", var_name),
                        location,
                    })
                }
            }

            // Unknown dollar identifier with arg
            (unknown, Some(_)) => Err(MacroError::ReificationError {
                message: format!("unknown dollar identifier: ${}{{...}}", unknown),
                location,
            }),
        }
    }

    /// Evaluate a simple expression against the environment.
    ///
    /// Handles common patterns in dollar-brace args:
    /// - `$e{varName}` → look up varName in env
    /// - `$v{literal}` → convert literal to value
    /// - `$v{expr + expr}` → basic binary ops on env values
    fn eval_simple_expr(
        expr: &Expr,
        env: &Environment,
        span: Span,
    ) -> Result<MacroValue, MacroError> {
        let location = span_to_location(span);
        match &expr.kind {
            ExprKind::Ident(name) => env.get(name).ok_or(MacroError::UndefinedVariable {
                name: name.clone(),
                location,
            }),
            ExprKind::Int(i) => Ok(MacroValue::Int(*i)),
            ExprKind::Float(f) => Ok(MacroValue::Float(*f)),
            ExprKind::String(s) => Ok(MacroValue::String(Arc::from(s.as_str()))),
            ExprKind::Bool(b) => Ok(MacroValue::Bool(*b)),
            ExprKind::Null => Ok(MacroValue::Null),
            ExprKind::Binary { left, op, right } => {
                let left_val = Self::eval_simple_expr(left, env, span)?;
                let right_val = Self::eval_simple_expr(right, env, span)?;
                ast_bridge::apply_binary_op(op, &left_val, &right_val, location)
            }
            ExprKind::Call { expr: callee, args } => {
                // Handle Std.string() and similar
                if let ExprKind::Field {
                    expr: base, field, ..
                } = &callee.kind
                {
                    if let ExprKind::Ident(class_name) = &base.kind {
                        if class_name == "Std" && field == "string" {
                            if let Some(arg) = args.first() {
                                let val = Self::eval_simple_expr(arg, env, span)?;
                                return Ok(MacroValue::String(Arc::from(
                                    val.to_display_string().as_str(),
                                )));
                            }
                        }
                    }
                }
                Err(MacroError::ReificationError {
                    message: "complex expression in dollar-brace requires interpreter evaluation"
                        .to_string(),
                    location,
                })
            }
            ExprKind::Field {
                expr: base, field, ..
            } => {
                let base_val = Self::eval_simple_expr(base, env, span)?;
                match &base_val {
                    MacroValue::Object(map) => {
                        Ok(map.read().get(field).cloned().unwrap_or(MacroValue::Null))
                    }
                    MacroValue::String(s) => match field.as_str() {
                        "length" => Ok(MacroValue::Int(s.chars().count() as i64)),
                        _ => Err(MacroError::ReificationError {
                            message: format!("String has no field '{}'", field),
                            location,
                        }),
                    },
                    MacroValue::Array(arr) => match field.as_str() {
                        "length" => Ok(MacroValue::Int(arr.read().len() as i64)),
                        _ => Err(MacroError::ReificationError {
                            message: format!("Array has no field '{}'", field),
                            location,
                        }),
                    },
                    _ => Err(MacroError::ReificationError {
                        message: format!(
                            "cannot access field '{}' on {}",
                            field,
                            base_val.type_name()
                        ),
                        location,
                    }),
                }
            }
            _ => Err(MacroError::ReificationError {
                message: "complex expression in dollar-brace requires interpreter evaluation"
                    .to_string(),
                location,
            }),
        }
    }

    /// Process a dollar identifier with an already-evaluated argument value.
    ///
    /// This is the version called by the interpreter after evaluating the
    /// argument expression.
    pub fn splice_value(kind: &str, value: MacroValue, span: Span) -> Result<Expr, MacroError> {
        let location = span_to_location(span);
        let kind = if kind.is_empty() { "e" } else { kind };

        match kind {
            // $v{value} — convert value to a constant expression
            "v" => {
                // Unwrap Expr-wrapped values to concrete values first
                let concrete = ast_bridge::unwrap_expr_value(&value);
                Ok(ast_bridge::value_to_expr(&concrete))
            }

            // $i{value} — value must be a string, used as identifier
            "i" => {
                // Unwrap Expr-wrapped values to get the string
                let concrete = ast_bridge::unwrap_expr_value(&value);
                match concrete {
                    MacroValue::String(name) => Ok(Expr {
                        kind: ExprKind::Ident(name.to_string()),
                        span,
                    }),
                    _ => Err(MacroError::ReificationError {
                        message: format!(
                            "$i{{}} expects a String value, got {}",
                            concrete.type_name()
                        ),
                        location,
                    }),
                }
            }

            // $e{value} — splice as expression directly
            "e" => match value {
                MacroValue::Expr(expr) => Ok((*expr.read()).clone()),
                // For non-Expr values, convert to expression
                other => Ok(ast_bridge::value_to_expr(&other)),
            },

            // $a{value} — value must be Array<Expr>, splice as array literal
            "a" => match value {
                MacroValue::Array(items) => {
                    let exprs: Result<Vec<Expr>, MacroError> = items
                        .read()
                        .iter()
                        .map(|item| match item {
                            MacroValue::Expr(e) => Ok((*e.read()).clone()),
                            other => Ok(ast_bridge::value_to_expr(other)),
                        })
                        .collect();
                    Ok(Expr {
                        kind: super::expr_adt::array_or_map(exprs?),
                        span,
                    })
                }
                _ => Err(MacroError::ReificationError {
                    message: format!("$a{{}} expects an Array value, got {}", value.type_name()),
                    location,
                }),
            },

            // $p{value} — the names of a path, as an array or as one dotted string
            "p" => {
                let parts: Vec<String> = match &value {
                    MacroValue::String(path_str) => {
                        path_str.split('.').map(str::to_string).collect()
                    }
                    MacroValue::Array(names) => names
                        .read()
                        .iter()
                        .map(|name| match name {
                            MacroValue::String(name) => Ok(name.to_string()),
                            other => Err(MacroError::ReificationError {
                                message: format!(
                                    "$p{{}} expects an Array<String> path, found {} in it",
                                    other.type_name()
                                ),
                                location,
                            }),
                        })
                        .collect::<Result<_, _>>()?,
                    _ => {
                        return Err(MacroError::ReificationError {
                            message: format!(
                                "$p{{}} expects an Array<String> path, got {}",
                                value.type_name()
                            ),
                            location,
                        });
                    }
                };
                let Some((first, rest)) =
                    parts.split_first().filter(|(first, _)| !first.is_empty())
                else {
                    return Err(MacroError::ReificationError {
                        message: "$p{} path is empty".to_string(),
                        location,
                    });
                };
                // Build a chain of Field expressions for the path
                let mut result = Expr {
                    kind: ExprKind::Ident(first.clone()),
                    span,
                };
                for part in rest {
                    result = Expr {
                        kind: ExprKind::Field {
                            expr: Box::new(result),
                            field: part.clone(),
                            is_optional: false,
                        },
                        span,
                    };
                }
                Ok(result)
            }

            // $b{value} — value must be Array<Expr>, splice as block
            "b" => match value {
                MacroValue::Array(items) => {
                    let elements: Result<Vec<parser::BlockElement>, MacroError> = items
                        .read()
                        .iter()
                        .map(|item| match item {
                            MacroValue::Expr(e) => {
                                Ok(parser::BlockElement::Expr((*e.read()).clone()))
                            }
                            other => {
                                Ok(parser::BlockElement::Expr(ast_bridge::value_to_expr(other)))
                            }
                        })
                        .collect();
                    Ok(Expr {
                        kind: ExprKind::Block(elements?),
                        span,
                    })
                }
                _ => Err(MacroError::ReificationError {
                    message: format!("$b{{}} expects an Array value, got {}", value.type_name()),
                    location,
                }),
            },

            unknown => Err(MacroError::ReificationError {
                message: format!("unknown splice kind: ${}", unknown),
                location,
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_reify_simple_literal() {
        let env = Environment::new();
        let expr = Expr {
            kind: ExprKind::Int(42),
            span: Span::default(),
        };
        let result = ReificationEngine::reify_expr(&expr, &env).unwrap();
        match result {
            MacroValue::Expr(e) => {
                assert_eq!(e.read().kind, ExprKind::Int(42));
            }
            _ => panic!("expected Expr"),
        }
    }

    #[test]
    fn test_reify_with_dollar_var() {
        let mut env = Environment::new();
        env.define("x", MacroValue::Int(42));

        let expr = Expr {
            kind: ExprKind::DollarIdent {
                name: "x".to_string(),
                arg: None,
            },
            span: Span::default(),
        };
        let result = ReificationEngine::reify_expr(&expr, &env).unwrap();
        match result {
            MacroValue::Expr(e) => {
                assert_eq!(e.read().kind, ExprKind::Int(42));
            }
            _ => panic!("expected Expr with int value"),
        }
    }

    #[test]
    fn test_reify_undefined_dollar_var() {
        let env = Environment::new();
        let expr = Expr {
            kind: ExprKind::DollarIdent {
                name: "unknown".to_string(),
                arg: None,
            },
            span: Span::default(),
        };
        let result = ReificationEngine::reify_expr(&expr, &env);
        assert!(result.is_err());
    }

    #[test]
    fn test_splice_value_v() {
        let result =
            ReificationEngine::splice_value("v", MacroValue::Int(42), Span::default()).unwrap();
        assert_eq!(result.kind, ExprKind::Int(42));
    }

    #[test]
    fn test_splice_value_i() {
        let result =
            ReificationEngine::splice_value("i", MacroValue::from_str("myVar"), Span::default())
                .unwrap();
        assert_eq!(result.kind, ExprKind::Ident("myVar".to_string()));
    }

    #[test]
    fn test_splice_value_i_type_error() {
        let result = ReificationEngine::splice_value("i", MacroValue::Int(42), Span::default());
        assert!(result.is_err());
    }

    #[test]
    fn test_splice_value_e() {
        let inner_expr = Expr {
            kind: ExprKind::String("hello".to_string()),
            span: Span::default(),
        };
        let result = ReificationEngine::splice_value(
            "e",
            MacroValue::expr(inner_expr.clone()),
            Span::default(),
        )
        .unwrap();
        assert_eq!(result.kind, inner_expr.kind);
    }

    #[test]
    fn test_splice_value_p() {
        let result = ReificationEngine::splice_value(
            "p",
            MacroValue::from_str("com.example.MyClass"),
            Span::default(),
        )
        .unwrap();
        // Should be a chain: Field(Field(Ident("com"), "example"), "MyClass")
        match &result.kind {
            ExprKind::Field {
                expr: mid, field, ..
            } => {
                assert_eq!(field, "MyClass");
                match &mid.kind {
                    ExprKind::Field {
                        expr: base,
                        field: mid_field,
                        ..
                    } => {
                        assert_eq!(mid_field, "example");
                        assert_eq!(base.kind, ExprKind::Ident("com".to_string()));
                    }
                    _ => panic!("expected nested Field"),
                }
            }
            _ => panic!("expected Field expression"),
        }
    }

    /// Regression guard: `macro [$a{exprs}]` must FLATTEN the splice into
    /// the surrounding array literal, not nest it. Before the fix,
    /// `process_expr` recursed into Array elements, so the DollarIdent
    /// returned a single Array Expr and the parent ended up with one
    /// nested element instead of N inline elements.
    ///
    /// This exact pattern is how tink.Json.parse (and any macro that
    /// builds an array from a Vec of Expr) returns its result; without
    /// the flattening, `tink.Json.parse("[1,2,3]")` produced
    /// `[[1,2,3]]` at the AST level, which then traced as
    /// `[<address>]` at runtime.
    #[test]
    fn test_array_literal_splice_flattens_dollar_a() {
        let mut env = Environment::new();
        let items = vec![
            MacroValue::expr(Expr {
                kind: ExprKind::Int(10),
                span: Span::default(),
            }),
            MacroValue::expr(Expr {
                kind: ExprKind::Int(20),
                span: Span::default(),
            }),
            MacroValue::expr(Expr {
                kind: ExprKind::Int(30),
                span: Span::default(),
            }),
        ];
        env.define("xs", MacroValue::array(items));

        // `macro [$a{xs}]` — Array containing one DollarIdent("a", xs).
        let outer = Expr {
            kind: ExprKind::Array(vec![Expr {
                kind: ExprKind::DollarIdent {
                    name: "a".to_string(),
                    arg: Some(Box::new(Expr {
                        kind: ExprKind::Ident("xs".to_string()),
                        span: Span::default(),
                    })),
                },
                span: Span::default(),
            }]),
            span: Span::default(),
        };

        let reified = ReificationEngine::reify_expr(&outer, &env).unwrap();
        match reified {
            MacroValue::Expr(arc_expr) => match &arc_expr.read().kind {
                ExprKind::Array(elems) => {
                    assert_eq!(
                        elems.len(),
                        3,
                        "splice must flatten — got {} elements",
                        elems.len()
                    );
                    assert_eq!(elems[0].kind, ExprKind::Int(10));
                    assert_eq!(elems[1].kind, ExprKind::Int(20));
                    assert_eq!(elems[2].kind, ExprKind::Int(30));
                }
                other => panic!("expected outer Array, got {:?}", other),
            },
            other => panic!("expected MacroValue::Expr, got {:?}", other),
        }
    }

    #[test]
    fn test_splice_value_a() {
        let items = vec![
            MacroValue::expr(Expr {
                kind: ExprKind::Int(1),
                span: Span::default(),
            }),
            MacroValue::expr(Expr {
                kind: ExprKind::Int(2),
                span: Span::default(),
            }),
        ];
        let result =
            ReificationEngine::splice_value("a", MacroValue::array(items), Span::default())
                .unwrap();
        match &result.kind {
            ExprKind::Array(elems) => {
                assert_eq!(elems.len(), 2);
                assert_eq!(elems[0].kind, ExprKind::Int(1));
                assert_eq!(elems[1].kind, ExprKind::Int(2));
            }
            _ => panic!("expected Array"),
        }
    }

    #[test]
    fn test_splice_value_b() {
        let items = vec![MacroValue::expr(Expr {
            kind: ExprKind::Return(Some(Box::new(Expr {
                kind: ExprKind::Int(42),
                span: Span::default(),
            }))),
            span: Span::default(),
        })];
        let result =
            ReificationEngine::splice_value("b", MacroValue::array(items), Span::default())
                .unwrap();
        match &result.kind {
            ExprKind::Block(elements) => {
                assert_eq!(elements.len(), 1);
            }
            _ => panic!("expected Block"),
        }
    }

    #[test]
    fn test_reify_block_with_dollar() {
        let mut env = Environment::new();
        env.define("val", MacroValue::from_str("test"));

        let expr = Expr {
            kind: ExprKind::Block(vec![
                parser::BlockElement::Expr(Expr {
                    kind: ExprKind::DollarIdent {
                        name: "val".to_string(),
                        arg: None,
                    },
                    span: Span::default(),
                }),
                parser::BlockElement::Expr(Expr {
                    kind: ExprKind::Int(42),
                    span: Span::default(),
                }),
            ]),
            span: Span::default(),
        };

        let result = ReificationEngine::reify_expr(&expr, &env).unwrap();
        match result {
            MacroValue::Expr(e) => match &e.read().kind {
                ExprKind::Block(elements) => {
                    assert_eq!(elements.len(), 2);
                    // First element should be the spliced string
                    match &elements[0] {
                        parser::BlockElement::Expr(e) => {
                            assert_eq!(e.kind, ExprKind::String("test".to_string()));
                        }
                        _ => panic!("expected Expr block element"),
                    }
                }
                _ => panic!("expected Block"),
            },
            _ => panic!("expected Expr"),
        }
    }
}
