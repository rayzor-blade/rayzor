//! Expression parser using precedence climbing (Pratt parsing).

use super::RdParser;
use super::error::ParseError;
use crate::haxe_ast::*;
use crate::haxe_parser_expr::{assignment_with_metadata, unescape_string};
use crate::token::TokenKind;

/// A numeric literal's digits, without the group separators and the type
/// suffix the lexer now accepts. `0x12_0` reaches `from_str_radix` as `120`;
/// left as written it fails to parse and the literal silently reads as 0.
fn strip_numeric_noise(text: &str) -> String {
    let body = ["i32", "u32", "i64", "f64"]
        .iter()
        .find_map(|s| text.strip_suffix(s))
        .unwrap_or(text);
    body.replace('_', "")
}

/// A function-static local, marked for the type body to hoist (decls.rs).
fn static_local(local: Expr) -> Expr {
    let span = local.span;
    Expr {
        kind: ExprKind::Meta {
            meta: Metadata {
                name: "staticLocal".to_string(),
                params: Vec::new(),
                span,
                compile_time: true,
            },
            expr: Box::new(local),
        },
        span,
    }
}

/// `(is_final, is_static)` when `expr` is a local declaration, seen through
/// the metadata written before it.
fn declaration_shape(expr: &Expr) -> Option<(bool, bool)> {
    match &expr.kind {
        ExprKind::Var { .. } => Some((false, false)),
        ExprKind::Final { .. } => Some((true, false)),
        ExprKind::Meta { meta, expr } => {
            let (is_final, is_static) = declaration_shape(expr)?;
            Some((is_final, is_static || meta.name == "staticLocal"))
        }
        _ => None,
    }
}

fn map_entry(expression: &Expr) -> Option<(Expr, Expr)> {
    match &expression.kind {
        ExprKind::Binary {
            left,
            op: BinaryOp::Arrow,
            right,
        } => Some(((**left).clone(), (**right).clone())),
        ExprKind::Paren(inner) => map_entry(inner),
        _ => None,
    }
}

fn map_comprehension_entry(expression: &Expr) -> Option<(Expr, Expr)> {
    match &expression.kind {
        ExprKind::Paren(inner) => map_comprehension_entry(inner),
        ExprKind::If {
            cond,
            then_branch,
            else_branch: None,
        } => {
            let (key, value) = map_comprehension_entry(then_branch)?;
            // The key carries the filter so key and value run only when it passes.
            Some((
                Expr {
                    kind: ExprKind::If {
                        cond: cond.clone(),
                        then_branch: Box::new(key),
                        else_branch: None,
                    },
                    span: expression.span,
                },
                value,
            ))
        }
        _ => map_entry(expression),
    }
}

/// An integer literal as Haxe reads it: a hex, binary or octal literal that
/// fits 32 bits is an `Int` with those bits (`0xFFFFFFFF` is -1); a decimal
/// literal past `Int`, or any literal past 32 bits, is a `Float`. An `i32`
/// or `u32` suffix keeps the 32-bit pattern, `f64` makes a `Float`, and
/// `i64` makes the literal a `haxe.Int64.make(high, low)` call.
pub(crate) fn int_literal_kind(text: &str, span: Span) -> ExprKind {
    let suffixed = ["i32", "u32", "i64", "f64"]
        .iter()
        .any(|s| text.ends_with(s));
    let digits = strip_numeric_noise(text);
    let (radix, body) = if let Some(h) = digits.strip_prefix("0x").or(digits.strip_prefix("0X")) {
        (16, h)
    } else if let Some(b) = digits.strip_prefix("0b").or(digits.strip_prefix("0B")) {
        (2, b)
    } else if digits.len() > 1 && digits.starts_with('0') && digits.as_bytes()[1].is_ascii_digit() {
        // Octal: 0755 → 493
        (8, &digits[1..])
    } else {
        (10, digits.as_str())
    };
    match u64::from_str_radix(body, radix) {
        Ok(v) if text.ends_with("i64") => {
            let at = |kind| Expr { kind, span };
            let mut callee = at(ExprKind::Ident("haxe".to_string()));
            for part in ["Int64", "make"] {
                callee = at(ExprKind::Field {
                    expr: Box::new(callee),
                    field: part.to_string(),
                    is_optional: false,
                });
            }
            ExprKind::Call {
                expr: Box::new(callee),
                args: vec![
                    at(ExprKind::Int((v >> 32) as u32 as i32 as i64)),
                    at(ExprKind::Int(v as u32 as i32 as i64)),
                ],
            }
        }
        Ok(v) if text.ends_with("f64") => ExprKind::Float(v as f64),
        // `i32`/`u32` keep the 32-bit pattern: `0xFFFFFFFFi32` is -1.
        Ok(v) if suffixed && v <= u32::MAX as u64 => ExprKind::Int(v as u32 as i32 as i64),
        Ok(v) if suffixed => ExprKind::Int(v as i64),
        Ok(v) if radix != 10 && v <= u32::MAX as u64 => ExprKind::Int(v as u32 as i32 as i64),
        Ok(v) if radix == 10 && v <= i32::MAX as u64 => ExprKind::Int(v as i64),
        Ok(v) => ExprKind::Float(v as f64),
        Err(_) => ExprKind::Float(body.parse::<f64>().unwrap_or(0.0)),
    }
}

impl<'a, 'b> RdParser<'a, 'b> {
    /// Parse an expression.
    pub fn parse_expression(&mut self) -> Result<Expr, ParseError> {
        let expr = self.parse_assignment()?;
        if self.stream.eat(TokenKind::FatArrow).is_some() {
            let right = self.parse_expression()?;
            let span = expr.span.merge(right.span);
            return Ok(Expr {
                kind: ExprKind::Binary {
                    left: Box::new(expr),
                    op: BinaryOp::Arrow,
                    right: Box::new(right),
                },
                span,
            });
        }
        Ok(expr)
    }

    fn parse_assignment(&mut self) -> Result<Expr, ParseError> {
        let left = self.parse_ternary()?;

        // `a ??= b` is `a = a ?? b`. Desugaring here keeps `AssignOp` as it
        // is; the left side is read again, so an index or call on the left
        // evaluates its subexpressions twice.
        if self.stream.at(TokenKind::QuestionQuestionAssign) {
            self.stream.advance();
            let right = self.parse_assignment()?;
            let span = left.span.merge(right.span);
            let coalesced = Expr {
                kind: ExprKind::Binary {
                    left: Box::new(left.clone()),
                    op: BinaryOp::NullCoal,
                    right: Box::new(right),
                },
                span,
            };
            return Ok(assignment_with_metadata(left, AssignOp::Assign, coalesced));
        }

        if self.stream.at_any(&[
            TokenKind::Assign,
            TokenKind::PlusAssign,
            TokenKind::MinusAssign,
            TokenKind::StarAssign,
            TokenKind::SlashAssign,
            TokenKind::PercentAssign,
            TokenKind::AmpAssign,
            TokenKind::PipeAssign,
            TokenKind::CaretAssign,
            TokenKind::ShlAssign,
            TokenKind::ShrAssign,
            TokenKind::UshrAssign,
        ]) {
            let op = match self.stream.advance().kind {
                TokenKind::Assign => AssignOp::Assign,
                TokenKind::PlusAssign => AssignOp::AddAssign,
                TokenKind::MinusAssign => AssignOp::SubAssign,
                TokenKind::StarAssign => AssignOp::MulAssign,
                TokenKind::SlashAssign => AssignOp::DivAssign,
                TokenKind::PercentAssign => AssignOp::ModAssign,
                TokenKind::AmpAssign => AssignOp::AndAssign,
                TokenKind::PipeAssign => AssignOp::OrAssign,
                TokenKind::CaretAssign => AssignOp::XorAssign,
                TokenKind::ShlAssign => AssignOp::ShlAssign,
                TokenKind::ShrAssign => AssignOp::ShrAssign,
                TokenKind::UshrAssign => AssignOp::UshrAssign,
                _ => unreachable!(),
            };
            let right = self.parse_assignment()?;
            return Ok(assignment_with_metadata(left, op, right));
        }

        Ok(left)
    }

    fn parse_ternary(&mut self) -> Result<Expr, ParseError> {
        let cond = self.parse_binary(0)?;

        if self.stream.eat(TokenKind::Question).is_some() {
            let then_expr = self.parse_expression()?;
            self.stream.expect(TokenKind::Colon)?;
            let else_expr = self.parse_expression()?;
            let span = cond.span.merge(else_expr.span);
            return Ok(Expr {
                kind: ExprKind::Ternary {
                    cond: Box::new(cond),
                    then_expr: Box::new(then_expr),
                    else_expr: Box::new(else_expr),
                },
                span,
            });
        }

        Ok(cond)
    }

    /// Precedence-climbing binary expression parser.
    fn parse_binary(&mut self, min_prec: u8) -> Result<Expr, ParseError> {
        let mut left = self.parse_unary()?;

        // Haxe permits the single-parameter shorthand `value -> expr` in
        // addition to the parenthesised `(value) -> expr` form handled below.
        // Parse it at the operand boundary so `fallback ?? value -> expr`
        // becomes `fallback ?? (value -> expr)` rather than treating the
        // already-combined null-coalescing expression as the arrow parameter.
        if self.stream.eat(TokenKind::Arrow).is_some() {
            let name = match left.kind {
                ExprKind::Ident(name) => name,
                ExprKind::DollarIdent { name, arg: None } => format!("${name}"),
                _ => {
                    return Err(ParseError::new(
                        "expected identifier before arrow",
                        self.stream.peek().span,
                    ));
                }
            };
            let body = self.parse_expression()?;
            let span = Span::new(left.span.start, body.span.end);
            return Ok(Expr {
                kind: ExprKind::Arrow {
                    params: vec![ArrowParam {
                        name,
                        type_hint: None,
                    }],
                    expr: Box::new(body),
                },
                span,
            });
        }

        loop {
            // Haxe's ladder, not C's: `%` above `*` `/`; the three bitwise
            // operators share one level ABOVE the comparisons, so
            // `n & 0x8000 != 0` is `(n & 0x8000) != 0`; `??` sits between the
            // two, so `a ?? b || c` is `(a ?? b) || c`; `...` sits below them.
            let (op, prec, right_assoc) = match self.stream.peek().kind {
                TokenKind::PipePipe => (BinaryOp::Or, 3, false),
                TokenKind::AmpAmp => (BinaryOp::And, 4, false),
                TokenKind::DotDotDot => (BinaryOp::Range, 5, false),
                TokenKind::Eq => (BinaryOp::Eq, 6, false),
                TokenKind::NotEq => (BinaryOp::NotEq, 6, false),
                TokenKind::Lt => (BinaryOp::Lt, 6, false),
                TokenKind::Le => (BinaryOp::Le, 6, false),
                TokenKind::Gt => (BinaryOp::Gt, 6, false),
                TokenKind::Ge => (BinaryOp::Ge, 6, false),
                TokenKind::KwIs => (BinaryOp::Is, 6, false),
                TokenKind::QuestionQuestion => (BinaryOp::NullCoal, 7, false),
                TokenKind::Pipe => (BinaryOp::BitOr, 8, false),
                TokenKind::Caret => (BinaryOp::BitXor, 8, false),
                TokenKind::Amp => (BinaryOp::BitAnd, 8, false),
                TokenKind::Shl => (BinaryOp::Shl, 9, false),
                TokenKind::Shr => (BinaryOp::Shr, 9, false),
                TokenKind::Ushr => (BinaryOp::Ushr, 9, false),
                TokenKind::Plus => (BinaryOp::Add, 10, false),
                TokenKind::Minus => (BinaryOp::Sub, 10, false),
                TokenKind::Star => (BinaryOp::Mul, 11, false),
                TokenKind::Slash => (BinaryOp::Div, 11, false),
                TokenKind::Percent => (BinaryOp::Mod, 12, false),
                // Tighter than every other binary operator, right to left.
                TokenKind::KwIn => (BinaryOp::In, 13, true),
                _ => break,
            };

            if prec < min_prec {
                break;
            }

            self.stream.advance();
            let next_prec = if right_assoc { prec } else { prec + 1 };
            let right = self.parse_binary(next_prec)?;
            let span = left.span.merge(right.span);
            left = Expr {
                kind: ExprKind::Binary {
                    left: Box::new(left),
                    op,
                    right: Box::new(right),
                },
                span,
            };
        }

        Ok(left)
    }

    pub(crate) fn parse_unary(&mut self) -> Result<Expr, ParseError> {
        let start = self.stream.current_offset();

        // Metadata binds to a unary operand, outermost-first when nested.
        // Assignment parsing lifts a target's metadata over the assignment.
        if matches!(self.stream.peek().kind, TokenKind::At | TokenKind::AtColon) {
            let metas = self.parse_metadata_list_expr();
            if !metas.is_empty() {
                let inner = self.parse_unary()?;
                let mut expr = inner;
                for meta in metas.into_iter().rev() {
                    expr = Expr {
                        span: Span::new(start, expr.span.end),
                        kind: ExprKind::Meta {
                            meta,
                            expr: Box::new(expr),
                        },
                    };
                }
                return Ok(expr);
            }
        }

        match self.stream.peek().kind {
            TokenKind::Bang => {
                self.stream.advance();
                let expr = self.parse_unary()?;
                Ok(Expr {
                    span: Span::new(start, expr.span.end),
                    kind: ExprKind::Unary {
                        op: UnaryOp::Not,
                        expr: Box::new(expr),
                    },
                })
            }
            TokenKind::Minus => {
                self.stream.advance();
                let operand_is_int_lit = self.stream.at(TokenKind::IntLit);
                let expr = self.parse_unary()?;
                // `-2147483648` is `Int`, as in Haxe, though the digits alone
                // pass `Int` and read as a Float.
                if operand_is_int_lit
                    && matches!(expr.kind, ExprKind::Float(f) if f == -(i32::MIN as f64))
                {
                    return Ok(Expr {
                        span: Span::new(start, expr.span.end),
                        kind: ExprKind::Int(i32::MIN as i64),
                    });
                }
                Ok(Expr {
                    span: Span::new(start, expr.span.end),
                    kind: ExprKind::Unary {
                        op: UnaryOp::Neg,
                        expr: Box::new(expr),
                    },
                })
            }
            TokenKind::Tilde => {
                self.stream.advance();
                let expr = self.parse_unary()?;
                Ok(Expr {
                    span: Span::new(start, expr.span.end),
                    kind: ExprKind::Unary {
                        op: UnaryOp::BitNot,
                        expr: Box::new(expr),
                    },
                })
            }
            TokenKind::PlusPlus => {
                self.stream.advance();
                let expr = self.parse_unary()?;
                Ok(Expr {
                    span: Span::new(start, expr.span.end),
                    kind: ExprKind::Unary {
                        op: UnaryOp::PreIncr,
                        expr: Box::new(expr),
                    },
                })
            }
            TokenKind::MinusMinus => {
                self.stream.advance();
                let expr = self.parse_unary()?;
                Ok(Expr {
                    span: Span::new(start, expr.span.end),
                    kind: ExprKind::Unary {
                        op: UnaryOp::PreDecr,
                        expr: Box::new(expr),
                    },
                })
            }
            _ => self.parse_postfix(),
        }
    }

    fn parse_postfix(&mut self) -> Result<Expr, ParseError> {
        let mut expr = self.parse_primary()?;

        loop {
            match self.stream.peek().kind {
                TokenKind::Dot => {
                    self.stream.advance();
                    let field = self.stream.current_text().to_string();
                    let end = self.stream.peek().span.end;
                    self.stream.advance();
                    expr = Expr {
                        span: Span::new(expr.span.start, end),
                        kind: ExprKind::Field {
                            expr: Box::new(expr),
                            field,
                            is_optional: false,
                        },
                    };
                }
                TokenKind::QuestionDot => {
                    self.stream.advance();
                    let field = self.stream.current_text().to_string();
                    let end = self.stream.peek().span.end;
                    self.stream.advance();
                    expr = Expr {
                        span: Span::new(expr.span.start, end),
                        kind: ExprKind::Field {
                            expr: Box::new(expr),
                            field,
                            is_optional: true,
                        },
                    };
                }
                // After a block or statement-shaped form, `[` and `(` start the
                // next statement, as `++` does.
                TokenKind::LBracket | TokenKind::LParen if !takes_postfix(&expr) => break,
                TokenKind::LBracket => {
                    self.stream.advance();
                    let index = self.parse_expression()?;
                    let end = self.stream.expect(TokenKind::RBracket)?;
                    expr = Expr {
                        span: Span::new(expr.span.start, end.end),
                        kind: ExprKind::Index {
                            expr: Box::new(expr),
                            index: Box::new(index),
                        },
                    };
                }
                TokenKind::LParen => {
                    let args = self.parse_call_args()?;
                    let end = self.stream.span_from(expr.span.start).end;
                    expr = Expr {
                        span: Span::new(expr.span.start, end),
                        kind: ExprKind::Call {
                            expr: Box::new(expr),
                            args,
                        },
                    };
                }
                // After a block or statement-shaped form, `++`/`--` starts the
                // next statement.
                TokenKind::PlusPlus | TokenKind::MinusMinus if !takes_postfix(&expr) => break,
                TokenKind::PlusPlus => {
                    let end = self.stream.peek().span.end;
                    self.stream.advance();
                    expr = Expr {
                        span: Span::new(expr.span.start, end),
                        kind: ExprKind::Unary {
                            op: UnaryOp::PostIncr,
                            expr: Box::new(expr),
                        },
                    };
                }
                TokenKind::MinusMinus => {
                    let end = self.stream.peek().span.end;
                    self.stream.advance();
                    expr = Expr {
                        span: Span::new(expr.span.start, end),
                        kind: ExprKind::Unary {
                            op: UnaryOp::PostDecr,
                            expr: Box::new(expr),
                        },
                    };
                }
                TokenKind::Bang if takes_postfix(&expr) => {
                    let end = self.stream.peek().span.end;
                    self.stream.advance();
                    expr = Expr {
                        span: Span::new(expr.span.start, end),
                        kind: ExprKind::Unary {
                            op: UnaryOp::PostNot,
                            expr: Box::new(expr),
                        },
                    };
                }
                _ => break,
            }
        }

        Ok(expr)
    }

    fn parse_call_args(&mut self) -> Result<Vec<Expr>, ParseError> {
        self.stream.expect(TokenKind::LParen)?;
        let mut args = Vec::new();
        while !self.stream.at(TokenKind::RParen) && !self.stream.is_eof() {
            // `...expr` hands the array to the callee's rest parameter.
            if let Some(dots) = self.stream.eat(TokenKind::DotDotDot).map(|t| t.span.start) {
                let inner = self.parse_expression()?;
                args.push(Expr {
                    span: Span::new(dots, inner.span.end),
                    kind: ExprKind::Spread(Box::new(inner)),
                });
            } else {
                args.push(self.parse_expression()?);
            }
            if !self.stream.at(TokenKind::RParen) {
                self.stream.eat(TokenKind::Comma);
            }
        }
        self.stream.expect(TokenKind::RParen)?;
        Ok(args)
    }

    fn parse_primary(&mut self) -> Result<Expr, ParseError> {
        let start = self.stream.current_offset();
        let token = self.stream.peek().clone();

        match token.kind {
            TokenKind::MarkupLit => {
                self.stream.advance();
                Ok(Expr {
                    kind: ExprKind::Meta {
                        meta: Metadata {
                            name: "markup".into(),
                            params: Vec::new(),
                            span: token.span,
                            compile_time: true,
                        },
                        expr: Box::new(Expr {
                            kind: ExprKind::String(token.text(self.source).into()),
                            span: token.span,
                        }),
                    },
                    span: token.span,
                })
            }
            TokenKind::IntLit => {
                let text = token.text(self.source);
                self.stream.advance();
                Ok(Expr {
                    kind: int_literal_kind(text, token.span),
                    span: token.span,
                })
            }
            TokenKind::FloatLit => {
                let text = token.text(self.source);
                self.stream.advance();
                Ok(Expr {
                    kind: ExprKind::Float(strip_numeric_noise(text).parse().unwrap_or(0.0)),
                    span: token.span,
                })
            }
            TokenKind::StringLit => {
                let text = token.text(self.source);
                self.stream.advance();
                let quote = text.as_bytes()[0];
                let inner = &text[1..text.len() - 1];

                // Single-quoted strings with $ are interpolated in Haxe
                if quote == b'\'' && inner.contains('$') {
                    let parts = self.parse_string_interpolation_parts(inner, token.span.start + 1);
                    Ok(Expr {
                        kind: ExprKind::StringInterpolation(parts),
                        span: token.span,
                    })
                } else {
                    Ok(Expr {
                        kind: ExprKind::String(unescape_string(inner)),
                        span: token.span,
                    })
                }
            }
            TokenKind::KwTrue => {
                self.stream.advance();
                Ok(Expr {
                    kind: ExprKind::Bool(true),
                    span: token.span,
                })
            }
            TokenKind::KwFalse => {
                self.stream.advance();
                Ok(Expr {
                    kind: ExprKind::Bool(false),
                    span: token.span,
                })
            }
            TokenKind::KwNull => {
                self.stream.advance();
                Ok(Expr {
                    kind: ExprKind::Null,
                    span: token.span,
                })
            }
            TokenKind::KwThis => {
                self.stream.advance();
                Ok(Expr {
                    kind: ExprKind::This,
                    span: token.span,
                })
            }
            // `abstract` in an abstract's method is `this` seen as the
            // abstract type (Haxe 4.3): marked for the typer, which types it so.
            TokenKind::KwAbstract => {
                self.stream.advance();
                Ok(Expr {
                    kind: ExprKind::Meta {
                        meta: Metadata {
                            name: "abstractThis".to_string(),
                            params: Vec::new(),
                            span: token.span,
                            compile_time: true,
                        },
                        expr: Box::new(Expr {
                            kind: ExprKind::This,
                            span: token.span,
                        }),
                    },
                    span: token.span,
                })
            }
            TokenKind::KwSuper => {
                self.stream.advance();
                Ok(Expr {
                    kind: ExprKind::Super,
                    span: token.span,
                })
            }
            // `is` is contextual: an operator only after a left operand,
            // so in expression-start position it is an ordinary name.
            TokenKind::Ident | TokenKind::KwIs => {
                let name = token.text(self.source).to_string();
                // Compiler-specific code block: __js__("code"), __cpp__("code", arg0, ...).
                // Some intrinsics take zero args (e.g. `__resources__()` in
                // haxe/Resource.hx) — in that case parse_expression on the
                // empty arg list would error at `)`. Treat zero-arg as a
                // plain Ident + postfix-call so the caller's call handler
                // picks it up uniformly.
                if name.starts_with("__")
                    && name.ends_with("__")
                    && name.len() > 4
                    && self.stream.peek_at(1).kind == TokenKind::LParen
                    && self.stream.peek_at(2).kind != TokenKind::RParen
                {
                    self.stream.advance();
                    self.stream.expect(TokenKind::LParen)?;
                    let code = self.parse_expression()?;
                    let mut args = Vec::new();
                    while self.stream.at(TokenKind::Comma) {
                        self.stream.advance();
                        args.push(self.parse_expression()?);
                    }
                    let end = self.stream.current_offset();
                    self.stream.expect(TokenKind::RParen)?;
                    return Ok(Expr {
                        kind: ExprKind::CompilerSpecific {
                            target: name,
                            code: Box::new(code),
                            args,
                        },
                        span: Span::new(start, end),
                    });
                }
                self.stream.advance();
                Ok(Expr {
                    kind: ExprKind::Ident(name),
                    span: token.span,
                })
            }
            TokenKind::KwNew => {
                self.stream.advance();
                let path = self.parse_type_path()?;
                let params = if self.stream.at(TokenKind::Lt) {
                    self.parse_type_args()?
                } else {
                    Vec::new()
                };
                let args = self.parse_call_args()?;
                Ok(Expr {
                    kind: ExprKind::New {
                        type_path: path,
                        params,
                        args,
                    },
                    span: self.stream.span_from(start),
                })
            }
            TokenKind::KwIf => self.parse_if_expr(),
            TokenKind::KwWhile => self.parse_while_expr(),
            TokenKind::KwFor => self.parse_for_expr(),
            TokenKind::KwReturn => {
                self.stream.advance();
                // `v ?? return`: a bare return ends at whatever closes it.
                let value = if !self.stream.at(TokenKind::Semicolon)
                    && !self.stream.at(TokenKind::RBrace)
                    && !self.stream.at(TokenKind::RParen)
                    && !self.stream.at(TokenKind::RBracket)
                    && !self.stream.at(TokenKind::Comma)
                    && !self.stream.is_eof()
                {
                    Some(Box::new(self.parse_expression()?))
                } else {
                    None
                };
                let end = value.as_ref().map(|v| v.span.end).unwrap_or(token.span.end);
                Ok(Expr {
                    kind: ExprKind::Return(value),
                    span: Span::new(start, end),
                })
            }
            TokenKind::KwBreak => {
                self.stream.advance();
                Ok(Expr {
                    kind: ExprKind::Break,
                    span: token.span,
                })
            }
            TokenKind::KwContinue => {
                self.stream.advance();
                Ok(Expr {
                    kind: ExprKind::Continue,
                    span: token.span,
                })
            }
            TokenKind::KwThrow => {
                self.stream.advance();
                let expr = self.parse_expression()?;
                let end = expr.span.end;
                Ok(Expr {
                    kind: ExprKind::Throw(Box::new(expr)),
                    span: Span::new(start, end),
                })
            }
            TokenKind::KwVar | TokenKind::KwFinal => {
                let is_final = token.kind == TokenKind::KwFinal;
                self.stream.advance();
                self.parse_var_decl(start, is_final, false)
            }
            // `static var` / `static final` / `static function` in statement
            // position declares a function-static local in Haxe. The `static`
            // keyword does not change the declaration's shape, so consume it
            // and parse the declaration that follows as an ordinary local.
            TokenKind::KwStatic => self.parse_static_local(start),
            TokenKind::KwDo => self.parse_do_while_expr(),
            TokenKind::KwSwitch => self.parse_switch_expr(),
            TokenKind::KwTry => self.parse_try_expr(),
            TokenKind::KwCast => self.parse_cast_expr(),
            TokenKind::KwUntyped => {
                self.stream.advance();
                let expr = self.parse_expression()?;
                let end = expr.span.end;
                Ok(Expr {
                    kind: ExprKind::Untyped(Box::new(expr)),
                    span: Span::new(start, end),
                })
            }
            TokenKind::KwMacro => {
                // Reification: `macro expr` produces an AST Expr at compile time.
                // Examples: `macro null`, `macro $v{x}`, `macro return $v{x}`,
                //           `macro [$a{arr}]`, `macro :Int` (type reification).
                self.stream.advance();
                // Type quotes retain their syntax for macro-time splicing.
                if self.stream.at(TokenKind::Colon) {
                    self.stream.advance();
                    let ty = self.parse_type()?;
                    let end = self.stream.current_offset();
                    return Ok(Expr {
                        kind: ExprKind::MacroType(ty),
                        span: Span::new(start, end),
                    });
                }
                // Class reification: `macro class Name<T> { members }` builds a
                // TypeDefinition from ordinary declaration syntax.
                if self.stream.at_any(&[
                    TokenKind::KwClass,
                    TokenKind::KwInterface,
                    TokenKind::KwTypedef,
                ]) {
                    let saved = self.stream.save();
                    if let Ok(decl) = self.parse_type_declaration() {
                        let end = self.stream.current_offset();
                        return Ok(Expr {
                            kind: ExprKind::Macro(Box::new(Expr {
                                kind: ExprKind::TypeDecl(Box::new(decl)),
                                span: Span::new(start, end),
                            })),
                            span: Span::new(start, end),
                        });
                    }
                    self.stream.restore(saved);
                }
                // A body the declaration parser cannot read keeps its span for
                // the reification engine.
                if self.stream.at(TokenKind::KwClass) {
                    self.stream.advance();
                    if self.stream.at(TokenKind::Ident) {
                        self.stream.advance();
                    }
                    if self.stream.at(TokenKind::Lt) {
                        let mut depth = 0usize;
                        loop {
                            let kind = self.stream.peek().kind;
                            if self.stream.is_eof() {
                                break;
                            }
                            if kind == TokenKind::Lt {
                                depth += 1;
                            } else if kind == TokenKind::Gt {
                                depth -= 1;
                                self.stream.advance();
                                if depth == 0 {
                                    break;
                                }
                                continue;
                            }
                            self.stream.advance();
                        }
                    }
                    let mut depth = 0usize;
                    while !self.stream.is_eof() {
                        let kind = self.stream.peek().kind;
                        self.stream.advance();
                        if kind == TokenKind::LBrace {
                            depth += 1;
                        } else if kind == TokenKind::RBrace {
                            depth -= 1;
                            if depth == 0 {
                                break;
                            }
                        }
                    }
                    let end = self.stream.current_offset();
                    return Ok(Expr {
                        kind: ExprKind::Macro(Box::new(Expr {
                            kind: ExprKind::Ident("__macro_class__".to_string()),
                            span: Span::new(start, end),
                        })),
                        span: Span::new(start, end),
                    });
                }
                let inner = self.parse_expression()?;
                let end = inner.span.end;
                Ok(Expr {
                    kind: ExprKind::Macro(Box::new(inner)),
                    span: Span::new(start, end),
                })
            }
            TokenKind::KwFunction => self.parse_function_literal(),
            // `inline` marks a local function or a call site for inlining. It
            // qualifies what follows rather than forming a value of its own, so
            // consume it and parse the expression it qualifies.
            TokenKind::KwInline => {
                self.stream.advance();
                self.parse_unary()
            }
            TokenKind::DollarIdent => {
                let text = token.text(self.source).to_string();
                self.stream.advance();
                // $v{expr} — dollar identifier with braced argument
                let arg = if self.stream.at(TokenKind::LBrace) {
                    self.stream.advance();
                    let arg_expr = self.parse_expression()?;
                    self.stream.expect(TokenKind::RBrace)?;
                    Some(Box::new(arg_expr))
                } else {
                    None
                };
                let end = self.stream.current_offset();
                Ok(Expr {
                    kind: ExprKind::DollarIdent {
                        name: text[1..].to_string(),
                        arg,
                    },
                    span: Span::new(start, end),
                })
            }
            TokenKind::RegexLit => {
                let text = token.text(self.source);
                self.stream.advance();
                // Parse ~/pattern/flags
                let inner = &text[2..]; // skip ~/
                let last_slash = inner.rfind('/').unwrap_or(inner.len());
                let pattern = inner[..last_slash].to_string();
                let flags = inner[last_slash + 1..].to_string();
                Ok(Expr {
                    kind: ExprKind::Regex { pattern, flags },
                    span: token.span,
                })
            }
            TokenKind::LParen => self.parse_paren_or_arrow(start),
            TokenKind::LBracket => self.parse_array_or_map(),
            TokenKind::LBrace => self.parse_block_or_object(),
            _ => Err(ParseError::new(
                &format!("expected expression, found '{}'", token.text(self.source)),
                token.span,
            )),
        }
    }

    fn parse_if_expr(&mut self) -> Result<Expr, ParseError> {
        let start = self.stream.current_offset();
        self.stream.expect(TokenKind::KwIf)?;
        self.stream.expect(TokenKind::LParen)?;
        let cond = self.parse_expression()?;
        self.stream.expect(TokenKind::RParen)?;
        let then_branch = self.parse_expression()?;
        // Keep a terminating semicolon visible to the enclosing expression.
        if self.stream.at(TokenKind::Semicolon) && self.stream.peek_at(1).kind == TokenKind::KwElse
        {
            self.stream.advance();
        }
        let else_branch = if self.stream.eat(TokenKind::KwElse).is_some() {
            Some(Box::new(self.parse_expression()?))
        } else {
            None
        };
        let end = else_branch
            .as_ref()
            .map(|e| e.span.end)
            .unwrap_or(then_branch.span.end);
        Ok(Expr {
            kind: ExprKind::If {
                cond: Box::new(cond),
                then_branch: Box::new(then_branch),
                else_branch,
            },
            span: Span::new(start, end),
        })
    }

    fn parse_while_expr(&mut self) -> Result<Expr, ParseError> {
        let start = self.stream.current_offset();
        self.stream.expect(TokenKind::KwWhile)?;
        self.stream.expect(TokenKind::LParen)?;
        let cond = self.parse_expression()?;
        self.stream.expect(TokenKind::RParen)?;
        let body = self.parse_expression()?;
        let end = body.span.end;
        Ok(Expr {
            kind: ExprKind::While {
                cond: Box::new(cond),
                body: Box::new(body),
            },
            span: Span::new(start, end),
        })
    }

    /// Parse a single `for (...)` clause used inside a comprehension —
    /// no body, no surrounding statement context. Supports both
    /// `for (x in xs)` and `for (k => v in map)`. Returns the
    /// `ComprehensionFor` so the caller can stack multiple clauses
    /// (nested comprehensions: `[for (x in xs) for (y in ys) x + y]`).
    fn parse_comprehension_for(&mut self) -> Result<ComprehensionFor, ParseError> {
        let start = self.stream.current_offset();
        self.stream.expect(TokenKind::KwFor)?;
        self.stream.expect(TokenKind::LParen)?;
        let first_name = self.stream.current_text().to_string();
        self.stream.advance();
        let (var, key_var) = if self.stream.eat(TokenKind::FatArrow).is_some() {
            let value_name = self.stream.current_text().to_string();
            self.stream.advance();
            (value_name, Some(first_name))
        } else {
            (first_name, None)
        };
        self.stream.expect(TokenKind::KwIn)?;
        let iter = self.parse_expression()?;
        let end = self.stream.expect(TokenKind::RParen)?;
        Ok(ComprehensionFor {
            var,
            key_var,
            iter,
            span: Span::new(start, end.end),
        })
    }

    fn parse_loop_binding(&mut self) -> Result<String, ParseError> {
        let name = self.stream.current_text().to_string();
        self.stream.advance();
        if name == "$i" && self.stream.eat(TokenKind::LBrace).is_some() {
            let start = self.stream.current_offset();
            self.parse_expression()?;
            let end = self.stream.expect(TokenKind::RBrace)?;
            return Ok(format!("$i{{{}}}", &self.source[start..end.start]));
        }
        Ok(name)
    }

    fn parse_for_expr(&mut self) -> Result<Expr, ParseError> {
        let start = self.stream.current_offset();
        self.stream.expect(TokenKind::KwFor)?;
        self.stream.expect(TokenKind::LParen)?;
        let var_name = self.parse_loop_binding()?;

        // Check for key => value syntax: `for (key => value in map)`
        let key_var = if self.stream.eat(TokenKind::FatArrow).is_some() {
            let key = var_name.clone();
            let value_name = self.parse_loop_binding()?;
            // var_name becomes value, key_var is the key
            self.stream.expect(TokenKind::KwIn)?;
            let iter = self.parse_expression()?;
            self.stream.expect(TokenKind::RParen)?;
            let body = self.parse_expression()?;
            let end = body.span.end;
            return Ok(Expr {
                kind: ExprKind::For {
                    var: value_name,
                    key_var: Some(key),
                    iter: Box::new(iter),
                    body: Box::new(body),
                },
                span: Span::new(start, end),
            });
        } else {
            None
        };

        self.stream.expect(TokenKind::KwIn)?;
        let iter = self.parse_expression()?;
        self.stream.expect(TokenKind::RParen)?;
        let body = self.parse_expression()?;
        let end = body.span.end;
        Ok(Expr {
            kind: ExprKind::For {
                var: var_name,
                key_var,
                iter: Box::new(iter),
                body: Box::new(body),
            },
            span: Span::new(start, end),
        })
    }

    /// The expression a `switch` looks at, with an inline type check:
    /// `switch (cast this : Int) { ... }`.
    fn parse_switch_subject(&mut self) -> Result<Expr, ParseError> {
        let subject = self.parse_expression()?;
        if self.stream.eat(TokenKind::Colon).is_none() {
            return Ok(subject);
        }
        let ty = self.parse_type()?;
        let span = subject.span.merge(ty.span());
        Ok(Expr {
            kind: ExprKind::TypeCheck {
                expr: Box::new(subject),
                type_hint: ty,
            },
            span,
        })
    }

    /// The subject and the `)` that closes it, after the `(` of `switch (`.
    fn parse_parenthesised_subject(&mut self) -> Result<Expr, ParseError> {
        let subject = self.parse_switch_subject()?;
        self.stream.expect(TokenKind::RParen)?;
        Ok(subject)
    }

    fn parse_switch_expr(&mut self) -> Result<Expr, ParseError> {
        let start = self.stream.current_offset();
        self.stream.expect(TokenKind::KwSwitch)?;
        // The parentheses are optional in Haxe -- `switch x { ... }` is as
        // ordinary as `switch (x) { ... }`. They belong to the switch only
        // when a `{` follows them: in `switch (a).b() { ... }` the subject is
        // the whole expression.
        let saved = self.stream.save();
        let scrutinee = if self.stream.eat(TokenKind::LParen).is_some() {
            match self.parse_parenthesised_subject() {
                Ok(subject) if self.stream.at(TokenKind::LBrace) => subject,
                _ => {
                    self.stream.restore(saved);
                    self.parse_switch_subject()?
                }
            }
        } else {
            self.parse_switch_subject()?
        };
        self.stream.expect(TokenKind::LBrace)?;

        let mut cases = Vec::new();
        let mut default = None;

        while !self.stream.at(TokenKind::RBrace) && !self.stream.is_eof() {
            if self.stream.eat(TokenKind::KwCase).is_some() {
                let case_start = self.stream.current_offset();
                // Haxe lets a single case list multiple values:
                //   case 12, 14:
                // Treat it as the equivalent or-pattern
                //   case 12 | 14:
                // so downstream TAST/MIR (which already handles
                // `Pattern::Or`) sees a single composite pattern.
                let first_pattern = self.parse_case_pattern()?;
                let pattern = if self.stream.at(TokenKind::Comma) {
                    let mut alternatives = vec![first_pattern];
                    while self.stream.eat(TokenKind::Comma).is_some() {
                        alternatives.push(self.parse_case_pattern()?);
                    }
                    Pattern::Or(alternatives)
                } else {
                    first_pattern
                };
                // Guard: `case v if (condition):`
                let guard = if self.stream.eat(TokenKind::KwIf).is_some() {
                    self.stream.expect(TokenKind::LParen)?;
                    let g = self.parse_expression()?;
                    self.stream.expect(TokenKind::RParen)?;
                    Some(g)
                } else {
                    None
                };
                self.stream.expect(TokenKind::Colon)?;
                let mut body_exprs = Vec::new();
                while !self.stream.at(TokenKind::KwCase)
                    && !self.stream.at(TokenKind::KwDefault)
                    && !self.stream.at(TokenKind::RBrace)
                    && !self.stream.is_eof()
                {
                    self.parse_statement_into(&mut body_exprs)?;
                    self.stream.eat(TokenKind::Semicolon);
                }
                // Wrap body in block if multiple statements
                let body = if body_exprs.len() == 1 {
                    body_exprs.pop().unwrap()
                } else {
                    let elements: Vec<BlockElement> =
                        body_exprs.into_iter().map(BlockElement::Expr).collect();
                    let span = self.stream.span_from(case_start);
                    Expr {
                        kind: ExprKind::Block(elements),
                        span,
                    }
                };
                cases.push(Case {
                    patterns: vec![pattern],
                    guard,
                    body,
                    span: self.stream.span_from(case_start),
                });
            } else if self.stream.eat(TokenKind::KwDefault).is_some() {
                self.stream.expect(TokenKind::Colon)?;
                let mut body_exprs = Vec::new();
                while !self.stream.at(TokenKind::KwCase)
                    && !self.stream.at(TokenKind::KwDefault)
                    && !self.stream.at(TokenKind::RBrace)
                    && !self.stream.is_eof()
                {
                    self.parse_statement_into(&mut body_exprs)?;
                    self.stream.eat(TokenKind::Semicolon);
                }
                let def_body = if body_exprs.len() == 1 {
                    body_exprs.pop().unwrap()
                } else {
                    let elements: Vec<BlockElement> =
                        body_exprs.into_iter().map(BlockElement::Expr).collect();
                    Expr {
                        kind: ExprKind::Block(elements),
                        span: self.stream.span_from(start),
                    }
                };
                default = Some(Box::new(def_body));
            } else {
                self.stream.advance();
            }
        }

        let end = self.stream.expect(TokenKind::RBrace)?;
        Ok(Expr {
            kind: ExprKind::Switch {
                expr: Box::new(scrutinee),
                cases,
                default,
            },
            span: Span::new(start, end.end),
        })
    }

    fn parse_try_expr(&mut self) -> Result<Expr, ParseError> {
        let start = self.stream.current_offset();
        self.stream.expect(TokenKind::KwTry)?;
        let body = self.parse_expression()?;

        let mut catches = Vec::new();
        while self.stream.eat(TokenKind::KwCatch).is_some() {
            let catch_start = self.stream.current_offset();
            self.stream.expect(TokenKind::LParen)?;
            let var_name = self.stream.current_text().to_string();
            self.stream.advance();
            let type_hint = if self.stream.eat(TokenKind::Colon).is_some() {
                Some(self.parse_type()?)
            } else {
                None
            };
            self.stream.expect(TokenKind::RParen)?;
            // Haxe has no catch guard: an `if` after the parentheses is the body.
            let catch_body = self.parse_expression()?;
            catches.push(Catch {
                var: var_name,
                type_hint,
                filter: None,
                body: catch_body,
                span: self.stream.span_from(catch_start),
            });
        }

        let end = catches.last().map(|c| c.span.end).unwrap_or(body.span.end);
        Ok(Expr {
            kind: ExprKind::Try {
                expr: Box::new(body),
                catches,
                finally_block: None,
            },
            span: Span::new(start, end),
        })
    }

    fn parse_cast_expr(&mut self) -> Result<Expr, ParseError> {
        let start = self.stream.current_offset();
        self.stream.expect(TokenKind::KwCast)?;
        if self.stream.at(TokenKind::LParen) {
            self.stream.advance();
            let mut expr = self.parse_expression()?;
            if self.stream.eat(TokenKind::Colon).is_some() {
                let type_hint = self.parse_type()?;
                expr = Expr {
                    span: self.stream.span_from(expr.span.start),
                    kind: ExprKind::TypeCheck {
                        expr: Box::new(expr),
                        type_hint,
                    },
                };
            }
            let type_hint = if self.stream.eat(TokenKind::Comma).is_some() {
                Some(self.parse_type()?)
            } else {
                None
            };
            self.stream.expect(TokenKind::RParen)?;
            Ok(Expr {
                kind: ExprKind::Cast {
                    expr: Box::new(expr),
                    type_hint,
                },
                span: self.stream.span_from(start),
            })
        } else {
            let expr = self.parse_unary()?;
            Ok(Expr {
                kind: ExprKind::Cast {
                    expr: Box::new(expr),
                    type_hint: None,
                },
                span: self.stream.span_from(start),
            })
        }
    }

    fn parse_function_literal(&mut self) -> Result<Expr, ParseError> {
        let func = self.parse_function_decl()?;
        Ok(Expr {
            span: func.span,
            kind: ExprKind::Function(func),
        })
    }

    /// Parse `(...)` — paren expr, type check, or arrow function.
    /// Uses save/restore for disambiguation.
    fn parse_paren_or_arrow(&mut self, start: usize) -> Result<Expr, ParseError> {
        self.stream.advance(); // skip (

        // Empty: () -> expr
        if self.stream.at(TokenKind::RParen) {
            self.stream.advance();
            if self.stream.eat(TokenKind::Arrow).is_some() {
                let body = self.parse_expression()?;
                let end = body.span.end;
                return Ok(Expr {
                    kind: ExprKind::Arrow {
                        params: Vec::new(),
                        expr: Box::new(body),
                    },
                    span: Span::new(start, end),
                });
            }
            return Ok(Expr {
                kind: ExprKind::Block(Vec::new()),
                span: self.stream.span_from(start),
            });
        }

        // Try arrow function: save position, attempt to parse params
        let saved = self.stream.save();
        if let Ok(params) = self.try_parse_arrow_params()
            && self.stream.eat(TokenKind::RParen).is_some()
            && self.stream.eat(TokenKind::Arrow).is_some()
        {
            let body = self.parse_expression()?;
            let end = body.span.end;
            let span = Span::new(start, end);
            // An optional or defaulted parameter needs a function literal's
            // parameter handling; `(a = 1) -> e` is `function(a = 1) return e`.
            if params
                .iter()
                .any(|p| p.optional || p.default_value.is_some())
            {
                let body = match body.kind {
                    ExprKind::Block(_) => body,
                    _ => Expr {
                        span: body.span,
                        kind: ExprKind::Return(Some(Box::new(body))),
                    },
                };
                return Ok(Expr {
                    kind: ExprKind::Function(Function {
                        name: String::new(),
                        type_params: Vec::new(),
                        params,
                        return_type: None,
                        body: Some(std::sync::Arc::new(body)),
                        span,
                    }),
                    span,
                });
            }
            let params = params
                .into_iter()
                .map(|p| ArrowParam {
                    name: p.name,
                    type_hint: p.type_hint,
                })
                .collect();
            return Ok(Expr {
                kind: ExprKind::Arrow {
                    params,
                    expr: Box::new(body),
                },
                span,
            });
        }
        // Restore and parse as regular paren expression
        self.stream.restore(saved);

        let inner = self.parse_expression()?;
        // Tuple literal: `(expr, expr, ...)` — e.g. `var a:SIMD4f = (1.0, 2.0, 3.0, 4.0)`.
        // Without this the RD parser hit `expect(RParen)` on the first comma and
        // bailed to the legacy parser. Mirrors haxe_parser_expr3's tuple branch
        // (collect comma-separated exprs, allow a trailing comma).
        if self.stream.at(TokenKind::Comma) {
            let mut elements = vec![inner];
            while self.stream.eat(TokenKind::Comma).is_some() {
                if self.stream.at(TokenKind::RParen) {
                    break; // trailing comma
                }
                elements.push(self.parse_expression()?);
            }
            let end = self.stream.expect(TokenKind::RParen)?;
            return Ok(Expr {
                kind: ExprKind::Tuple(elements),
                span: Span::new(start, end.end),
            });
        }
        // Type check: (expr : Type)
        if self.stream.eat(TokenKind::Colon).is_some() {
            let ty = self.parse_type()?;
            let end = self.stream.expect(TokenKind::RParen)?;
            return Ok(Expr {
                kind: ExprKind::TypeCheck {
                    expr: Box::new(inner),
                    type_hint: ty,
                },
                span: Span::new(start, end.end),
            });
        }
        let end = self.stream.expect(TokenKind::RParen)?;
        // Arrow after close paren: (x) -> expr
        if self.stream.eat(TokenKind::Arrow).is_some() {
            let body = self.parse_expression()?;
            let end = body.span.end;
            let params = match &inner.kind {
                ExprKind::Ident(name) => vec![ArrowParam {
                    name: name.clone(),
                    type_hint: None,
                }],
                _ => vec![],
            };
            return Ok(Expr {
                kind: ExprKind::Arrow {
                    params,
                    expr: Box::new(body),
                },
                span: Span::new(start, end),
            });
        }
        Ok(Expr {
            kind: ExprKind::Paren(Box::new(inner)),
            span: Span::new(start, end.end),
        })
    }

    /// Try to parse arrow function parameters: `(a:Int, ?b:String, c = 1)`
    fn try_parse_arrow_params(&mut self) -> Result<Vec<FunctionParam>, ParseError> {
        let mut params = Vec::new();
        loop {
            if self.stream.at(TokenKind::RParen) {
                break;
            }
            let param_start = self.stream.current_offset();
            let optional = self.stream.eat(TokenKind::Question).is_some();
            let name = self.stream.current_text().to_string();
            if !self
                .stream
                .at_any(&[TokenKind::Ident, TokenKind::DollarIdent])
            {
                return Err(ParseError::new(
                    "expected parameter name",
                    self.stream.peek().span,
                ));
            }
            self.stream.advance();
            let type_hint = if self.stream.eat(TokenKind::Colon).is_some() {
                Some(self.parse_type()?)
            } else {
                None
            };
            let default_value = if self.stream.eat(TokenKind::Assign).is_some() {
                Some(Box::new(self.parse_ternary()?))
            } else {
                None
            };
            params.push(FunctionParam {
                meta: Vec::new(),
                name,
                type_hint,
                optional,
                rest: false,
                default_value,
                span: self.stream.span_from(param_start),
            });
            if !self.stream.at(TokenKind::RParen) && self.stream.eat(TokenKind::Comma).is_none() {
                return Err(ParseError::new("expected , or )", self.stream.peek().span));
            }
        }
        Ok(params)
    }

    /// One declaration of a `var`/`final` statement, after the keyword or
    /// the separating comma: `@:m name:T = e`.
    fn parse_var_decl(
        &mut self,
        start: usize,
        is_final: bool,
        grouped: bool,
    ) -> Result<Expr, ParseError> {
        let meta = self.parse_metadata_list();
        let name = self.stream.current_text().to_string();
        self.stream.advance();
        let type_hint = if self.stream.eat(TokenKind::Colon).is_some() {
            Some(self.parse_type()?)
        } else {
            None
        };
        let expr = if self.stream.eat(TokenKind::Assign).is_some() {
            Some(Box::new(self.parse_expression()?))
        } else {
            None
        };
        let end = expr
            .as_ref()
            .map(|e| e.span.end)
            .unwrap_or(self.stream.current_offset());
        let attrs = VarAttrs { meta, grouped };
        Ok(Expr {
            kind: if is_final {
                ExprKind::Final {
                    name,
                    type_hint,
                    expr,
                    attrs,
                }
            } else {
                ExprKind::Var {
                    name,
                    type_hint,
                    expr,
                    attrs,
                }
            },
            span: Span::new(start, end),
        })
    }

    /// Parse one statement of a block or case body into `out`. A declaration
    /// naming several locals (`var a = 1, b;`) adds one element per name, the
    /// later ones marked `grouped`.
    fn parse_statement_into(&mut self, out: &mut Vec<Expr>) -> Result<(), ParseError> {
        let expr = self.parse_expression()?;
        let shape = declaration_shape(&expr);
        out.push(expr);
        let Some((is_final, is_static)) = shape else {
            return Ok(());
        };
        while self.stream.at(TokenKind::Comma)
            && matches!(
                self.stream.peek_at(1).kind,
                TokenKind::Ident | TokenKind::At | TokenKind::AtColon
            )
        {
            self.stream.advance(); // eat comma
            let decl_start = self.stream.current_offset();
            let decl = self.parse_var_decl(decl_start, is_final, true)?;
            out.push(if is_static { static_local(decl) } else { decl });
        }
        Ok(())
    }

    /// Parse the declaration that follows a function-local `static`.
    fn parse_static_local(&mut self, start: usize) -> Result<Expr, ParseError> {
        self.stream.advance(); // consume `static`
        match self.stream.peek().kind {
            TokenKind::KwVar | TokenKind::KwFinal => {
                let is_final = matches!(self.stream.peek().kind, TokenKind::KwFinal);
                self.stream.advance();
                let local = self.parse_var_decl(start, is_final, false)?;
                Ok(static_local(local))
            }
            TokenKind::KwFunction => self.parse_function_literal(),
            _ => Err(ParseError::new(
                "expected var, final, or function after static",
                self.stream.peek().span,
            )),
        }
    }

    /// Parse string interpolation parts from single-quoted string content.
    /// Handles `$ident` and `${expr}` interpolation.
    fn parse_string_interpolation_parts(
        &mut self,
        inner: &str,
        base_offset: usize,
    ) -> Vec<StringPart> {
        let mut parts = Vec::new();
        let mut current = String::new();
        let bytes = inner.as_bytes();
        let mut i = 0;

        while i < bytes.len() {
            if bytes[i] == b'$' && bytes.get(i + 1) == Some(&b'$') {
                // `$$` is a literal `$`.
                current.push('$');
                i += 2;
            } else if bytes[i] == b'$' && i + 1 < bytes.len() {
                // Flush literal
                if !current.is_empty() {
                    parts.push(StringPart::Literal(unescape_string(&std::mem::take(
                        &mut current,
                    ))));
                }

                if bytes[i + 1] == b'{' {
                    // ${expr} — find matching }
                    i += 2;
                    let expr_start = i;
                    i = interpolation_end(bytes, i);
                    let expr_str = &inner[expr_start..i];
                    if i < bytes.len() {
                        i += 1;
                    } // skip }

                    // Parse the expression inside ${}
                    if let Ok(file) = crate::rd::rd_parse(
                        &format!(
                            "class _ {{ static function _() {{ return {}; }} }}",
                            expr_str
                        ),
                        "<interp>",
                        false,
                        false,
                    ) && let Some(TypeDeclaration::Class(c)) = file.declarations.first()
                        && let Some(ClassFieldKind::Function(f)) = c.fields.first().map(|f| &f.kind)
                        && let Some(body) = &f.body
                        && let ExprKind::Block(elements) = &body.kind
                        && let Some(BlockElement::Expr(Expr {
                            kind: ExprKind::Return(Some(expr)),
                            ..
                        })) = elements.first()
                    {
                        parts.push(StringPart::Interpolation(*expr.clone()));
                        continue;
                    }
                    // Fallback: treat as identifier
                    parts.push(StringPart::Interpolation(Expr {
                        kind: ExprKind::Ident(expr_str.to_string()),
                        span: Span::new(
                            base_offset + expr_start,
                            base_offset + expr_start + expr_str.len(),
                        ),
                    }));
                } else if bytes[i + 1].is_ascii_alphabetic() || bytes[i + 1] == b'_' {
                    // $ident
                    i += 1;
                    let ident_start = i;
                    while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_')
                    {
                        i += 1;
                    }
                    let ident = &inner[ident_start..i];
                    // `$this` is the keyword, not a name to look up: an
                    // abstract's `'A($this)'` interpolates its underlying
                    // value, and a class's interpolates the instance.
                    let kind = if ident == "this" {
                        ExprKind::This
                    } else {
                        ExprKind::Ident(ident.to_string())
                    };
                    parts.push(StringPart::Interpolation(Expr {
                        kind,
                        span: Span::new(base_offset + ident_start, base_offset + i),
                    }));
                } else {
                    // Just a $ followed by non-ident char
                    current.push('$');
                    i += 1;
                }
            } else if bytes[i] == b'\\' && i + 1 < bytes.len() {
                // Escape sequence
                current.push(bytes[i] as char);
                current.push(bytes[i + 1] as char);
                i += 2;
            } else {
                // Copy a whole character, not one byte of it.
                match inner.get(i..).and_then(|rest| rest.chars().next()) {
                    Some(ch) => {
                        current.push(ch);
                        i += ch.len_utf8();
                    }
                    None => {
                        current.push(bytes[i] as char);
                        i += 1;
                    }
                }
            }
        }

        if !current.is_empty() {
            parts.push(StringPart::Literal(unescape_string(&current)));
        }

        parts
    }

    /// Parse a switch case pattern.
    /// Parse a case pattern, including or-patterns (`A(id) | B(id)`).
    /// The parser builds one or more atom patterns separated by `|`; if
    /// there is more than one, they are combined into `Pattern::Or`.
    /// Without this, `| B(id)` was silently dropped (the parser parsed
    /// `A(id)`, saw `|`, errored or recovered, and the second alternative
    /// was lost — the supposed multi-variant `case` only matched the
    /// first variant and the others fell through to `default` / no-match).
    /// Whether the pattern starting here is an extractor, `expr => pattern`.
    ///
    /// Scans for a `=>` at the current nesting depth, stopping at the tokens
    /// that end a pattern: `:` starts the case body, `,` and `)` separate
    /// constructor arguments, `|` starts an or-pattern. A `=>` nested deeper
    /// belongs to something else and does not count.
    fn case_pattern_is_extractor(&self) -> bool {
        let mut depth: i32 = 0;
        for i in 0..256usize {
            match self.stream.peek_at(i).kind {
                TokenKind::LParen | TokenKind::LBracket | TokenKind::LBrace => depth += 1,
                TokenKind::RParen | TokenKind::RBracket | TokenKind::RBrace => {
                    if depth == 0 {
                        return false;
                    }
                    depth -= 1;
                }
                TokenKind::FatArrow if depth == 0 => return true,
                TokenKind::Colon | TokenKind::Comma | TokenKind::Pipe if depth == 0 => {
                    return false;
                }
                TokenKind::Eof => return false,
                _ => {}
            }
        }
        false
    }

    fn parse_case_pattern(&mut self) -> Result<Pattern, ParseError> {
        // Extractor pattern: Haxe runs the subject through an expression before
        // matching -- `twice(_) => 42`, `_.get() => {pack: [], name: "Null"}`.
        // The LEFT side is an EXPRESSION, not a pattern, so it has to be taken
        // before the atom parser reads `_` and then trips over the `.` that
        // follows. That failure is what dropped the corpus's own HelperMacros
        // into the legacy parser, and with it every macro it defines.
        if self.case_pattern_is_extractor() {
            let start = self.stream.save();
            if let Ok(expr) = self.parse_assignment()
                && self.stream.eat(TokenKind::FatArrow).is_some()
            {
                // The right side is itself a pattern, and may be another
                // extractor: `_ * 2 => _ + 1 => 15`.
                let value = self.parse_case_pattern()?;
                return Ok(Pattern::Extractor {
                    expr: Box::new(expr),
                    value: Box::new(value),
                });
            }
            // Not actually an extractor after all -- put the tokens back and
            // let the ordinary pattern parser have them.
            self.stream.restore(start);
        }
        // Predicate pattern: an expression over `_` matches when it is true --
        // `CInt(_ > 0 && _ < 12)` is the extractor `(_ > 0 && _ < 12) => true`.
        if self.stream.peek().kind == TokenKind::Ident
            && self.stream.current_text() == "_"
            && !matches!(
                self.stream.peek_at(1).kind,
                TokenKind::Comma
                    | TokenKind::RParen
                    | TokenKind::RBracket
                    | TokenKind::Colon
                    | TokenKind::Pipe
                    | TokenKind::FatArrow
                    | TokenKind::KwIf
                    | TokenKind::Eof
            )
        {
            let start = self.stream.save();
            if let Ok(expr) = self.parse_assignment() {
                let span = expr.span;
                return Ok(Pattern::Extractor {
                    expr: Box::new(expr),
                    value: Box::new(Pattern::Const(Expr {
                        kind: ExprKind::Bool(true),
                        span,
                    })),
                });
            }
            self.stream.restore(start);
        }
        let first = self.parse_case_pattern_atom()?;
        if !self.stream.at(TokenKind::Pipe) {
            return Ok(first);
        }
        let mut alternatives = vec![first];
        while self.stream.eat(TokenKind::Pipe).is_some() {
            alternatives.push(self.parse_case_pattern_atom()?);
        }
        Ok(Pattern::Or(alternatives))
    }

    /// Parse a single case pattern atom (constructor, variable, literal,
    /// array, etc.) — anything that does NOT contain an or-pattern.
    /// `parse_case_pattern` wraps this with `|`-recognition so the atom
    /// here doesn't need to know about or-patterns.
    fn parse_case_pattern_atom(&mut self) -> Result<Pattern, ParseError> {
        match self.stream.peek().kind {
            TokenKind::LParen => {
                let saved = self.stream.save();
                self.stream.advance();
                if let Ok(pattern) = self.parse_case_pattern()
                    && self.stream.eat(TokenKind::RParen).is_some()
                {
                    return Ok(pattern);
                }
                self.stream.restore(saved);
                let expr = self.parse_expression()?;
                if let ExprKind::TypeCheck {
                    expr: inner,
                    type_hint,
                } = &expr.kind
                    && let ExprKind::Ident(var) = &inner.kind
                {
                    return Ok(Pattern::Type {
                        var: var.clone(),
                        type_hint: type_hint.clone(),
                    });
                }
                Ok(Pattern::Const(expr))
            }
            // Underscore wildcard: `case _:`
            TokenKind::Ident if self.stream.current_text() == "_" => {
                self.stream.advance();
                Ok(Pattern::Underscore)
            }
            // Null pattern
            TokenKind::KwNull => {
                self.stream.advance();
                Ok(Pattern::Null)
            }
            // Literal patterns — use parse_postfix so trailing accessors
            // like `'&'.code` (Haxe char-literal-to-codepoint shorthand)
            // attach to the literal instead of being left on the stream.
            TokenKind::IntLit
            | TokenKind::FloatLit
            | TokenKind::StringLit
            | TokenKind::KwTrue
            | TokenKind::KwFalse => {
                let expr = self.parse_postfix()?;
                Ok(Pattern::Const(expr))
            }
            TokenKind::Minus => {
                // Negative number literal: -42
                let expr = self.parse_unary()?;
                Ok(Pattern::Const(expr))
            }
            // Variable pattern: `case var notNull:` — binds a fresh name
            // without a type annotation.
            TokenKind::KwVar => {
                self.stream.advance();
                let name = self.stream.current_text().to_string();
                self.stream.advance();
                Ok(Pattern::Var(name))
            }
            // Array pattern: [a, b, c]
            TokenKind::LBracket => {
                self.stream.advance();
                let mut elements = Vec::new();
                while !self.stream.at(TokenKind::RBracket) && !self.stream.is_eof() {
                    elements.push(self.parse_case_pattern()?);
                    if !self.stream.at(TokenKind::RBracket) {
                        self.stream.eat(TokenKind::Comma);
                    }
                }
                self.stream.expect(TokenKind::RBracket)?;
                Ok(Pattern::Array(elements))
            }
            // Identifier: variable capture or constructor
            TokenKind::Ident => {
                let name = self.stream.current_text().to_string();
                self.stream.advance();

                // Check for constructor pattern: Name(args) or Name.Variant
                if self.stream.at(TokenKind::LParen) {
                    // Constructor: Some(v) or MkPair(a, b)
                    self.stream.advance();
                    let mut params = Vec::new();
                    while !self.stream.at(TokenKind::RParen) && !self.stream.is_eof() {
                        params.push(self.parse_case_pattern()?);
                        if !self.stream.at(TokenKind::RParen) {
                            self.stream.eat(TokenKind::Comma);
                        }
                    }
                    self.stream.expect(TokenKind::RParen)?;
                    Ok(Pattern::Constructor {
                        path: TypePath {
                            package: Vec::new(),
                            name,
                            sub: None,
                        },
                        params,
                    })
                } else if self.stream.at(TokenKind::Dot) {
                    // Qualified: Enum.Value or Enum.Value(args)
                    let mut parts = vec![name];
                    while self.stream.eat(TokenKind::Dot).is_some() {
                        parts.push(self.stream.current_text().to_string());
                        self.stream.advance();
                    }
                    let final_name = parts.pop().unwrap();
                    if self.stream.at(TokenKind::LParen) {
                        self.stream.advance();
                        let mut params = Vec::new();
                        while !self.stream.at(TokenKind::RParen) && !self.stream.is_eof() {
                            params.push(self.parse_case_pattern()?);
                            if !self.stream.at(TokenKind::RParen) {
                                self.stream.eat(TokenKind::Comma);
                            }
                        }
                        self.stream.expect(TokenKind::RParen)?;
                        Ok(Pattern::Constructor {
                            path: TypePath {
                                package: parts,
                                name: final_name,
                                sub: None,
                            },
                            params,
                        })
                    } else {
                        // Qualified constant: Enum.Value, as the field chain an
                        // expression would parse to.
                        let mut parts = parts.into_iter();
                        let mut owner = Expr {
                            kind: ExprKind::Ident(parts.next().unwrap_or_default()),
                            span: Span::default(),
                        };
                        for part in parts {
                            owner = Expr {
                                kind: ExprKind::Field {
                                    expr: Box::new(owner),
                                    field: part,
                                    is_optional: false,
                                },
                                span: Span::default(),
                            };
                        }
                        Ok(Pattern::Const(Expr {
                            kind: ExprKind::Field {
                                expr: Box::new(owner),
                                field: final_name,
                                is_optional: false,
                            },
                            span: Span::default(),
                        }))
                    }
                } else if self.stream.eat(TokenKind::Assign).is_some() {
                    // Binder: `v = pattern` matches the pattern and names the value.
                    let pattern = self.parse_case_pattern()?;
                    Ok(Pattern::Bind {
                        name,
                        pattern: Box::new(pattern),
                    })
                } else {
                    // Simple identifier — variable capture
                    Ok(Pattern::Var(name))
                }
            }
            // An object read as a literal stays one; only fields that need
            // pattern syntax (an extractor or a binder) make it an object pattern.
            TokenKind::LBrace => {
                let saved = self.stream.save();
                if let Ok(expr) = self.parse_expression()
                    && !object_literal_has_pattern_fields(&expr)
                {
                    return Ok(Pattern::Const(expr));
                }
                self.stream.restore(saved);
                self.parse_object_pattern()
            }
            _ => {
                // Fallback: parse as expression and wrap as Const
                let expr = self.parse_expression()?;
                Ok(Pattern::Const(expr))
            }
        }
    }

    /// `{name: pattern, ...}`
    fn parse_object_pattern(&mut self) -> Result<Pattern, ParseError> {
        self.stream.expect(TokenKind::LBrace)?;
        let mut fields = Vec::new();
        while !self.stream.at(TokenKind::RBrace) && !self.stream.is_eof() {
            let name = match self.stream.peek().kind {
                TokenKind::StringLit => {
                    let text = self.stream.current_text();
                    text[1..text.len() - 1].to_string()
                }
                _ => self.stream.current_text().to_string(),
            };
            self.stream.advance();
            self.stream.expect(TokenKind::Colon)?;
            fields.push((name, self.parse_case_pattern()?));
            if !self.stream.at(TokenKind::RBrace) {
                self.stream.expect(TokenKind::Comma)?;
            }
        }
        self.stream.expect(TokenKind::RBrace)?;
        Ok(Pattern::Object { fields })
    }

    fn parse_do_while_expr(&mut self) -> Result<Expr, ParseError> {
        let start = self.stream.current_offset();
        self.stream.expect(TokenKind::KwDo)?;
        let body = self.parse_expression()?;
        self.stream.expect(TokenKind::KwWhile)?;
        self.stream.expect(TokenKind::LParen)?;
        let cond = self.parse_expression()?;
        self.stream.expect(TokenKind::RParen)?;
        let end = cond.span.end;
        Ok(Expr {
            kind: ExprKind::DoWhile {
                body: Box::new(body),
                cond: Box::new(cond),
            },
            span: Span::new(start, end),
        })
    }

    /// Parse `[...]` — array literal or map literal (if contains `=>`)
    fn parse_array_or_map(&mut self) -> Result<Expr, ParseError> {
        let start = self.stream.current_offset();
        self.stream.expect(TokenKind::LBracket)?;

        if self.stream.at(TokenKind::RBracket) {
            let end = self.stream.expect(TokenKind::RBracket)?;
            return Ok(Expr {
                kind: ExprKind::Array(Vec::new()),
                span: Span::new(start, end.end),
            });
        }

        // Array/map comprehension: `[for (...) expr]` / `[for (...) k => v]`.
        // Without this, a leading `for` was just parsed as a single element of
        // type ExprKind::For, and the resulting AST was `Array([For{...}])` —
        // TAST then lowered as `ArrayLiteral { elements: [for_expr] }`, never
        // hit the `ArrayComprehension` lowering, and the desugaring to
        // `_tmp[idx]=expr; idx+=1` never ran. The visible failure was a
        // zero-length result array.
        if self.stream.at(TokenKind::KwFor) {
            let mut for_parts = Vec::new();
            // Parse one or more `for (...)` clauses (nested comprehensions).
            while self.stream.at(TokenKind::KwFor) {
                for_parts.push(self.parse_comprehension_for()?);
            }
            let body = self.parse_expression()?;
            if let Some((key, value)) = map_comprehension_entry(&body) {
                let end = self.stream.expect(TokenKind::RBracket)?;
                return Ok(Expr {
                    kind: ExprKind::MapComprehension {
                        for_parts,
                        key: Box::new(key),
                        value: Box::new(value),
                    },
                    span: Span::new(start, end.end),
                });
            }
            let end = self.stream.expect(TokenKind::RBracket)?;
            return Ok(Expr {
                kind: ExprKind::ArrayComprehension {
                    for_parts,
                    expr: Box::new(body),
                },
                span: Span::new(start, end.end),
            });
        }

        // Parse first element to check for `=>`
        let first = self.parse_expression()?;

        if let Some(pair) = map_entry(&first) {
            let mut pairs = vec![pair];
            while self.stream.eat(TokenKind::Comma).is_some()
                && !self.stream.at(TokenKind::RBracket)
            {
                let entry = self.parse_expression()?;
                pairs.push(map_entry(&entry).ok_or_else(|| {
                    ParseError::new("expected map entry 'key => value'", entry.span)
                })?);
            }
            let end = self.stream.expect(TokenKind::RBracket)?;
            Ok(Expr {
                kind: ExprKind::Map(pairs),
                span: Span::new(start, end.end),
            })
        } else {
            // Array literal
            let mut items = vec![first];
            while self.stream.eat(TokenKind::Comma).is_some()
                && !self.stream.at(TokenKind::RBracket)
            {
                items.push(self.parse_expression()?);
            }
            let end = self.stream.expect(TokenKind::RBracket)?;
            Ok(Expr {
                kind: ExprKind::Array(items),
                span: Span::new(start, end.end),
            })
        }
    }

    /// Parse `{...}` — block or object literal.
    /// Object if: `{ ident: expr }` or `{ }` (empty)
    fn parse_block_or_object(&mut self) -> Result<Expr, ParseError> {
        let start = self.stream.current_offset();

        // Empty braces = empty block
        if self.stream.peek_at(0).kind == TokenKind::LBrace
            && self.stream.peek_at(1).kind == TokenKind::RBrace
        {
            self.stream.advance(); // {
            let end = self.stream.expect(TokenKind::RBrace)?;
            return Ok(Expr {
                kind: ExprKind::Block(Vec::new()),
                span: Span::new(start, end.end),
            });
        }

        // Check if it's an object literal: { ident: ... } or { "string": ... }
        let is_object = self.stream.peek_at(0).kind == TokenKind::LBrace
            && (self.stream.peek_at(1).kind == TokenKind::Ident
                || self.stream.peek_at(1).kind == TokenKind::StringLit
                || self.stream.peek_at(1).kind == TokenKind::DollarIdent)
            && self.stream.peek_at(2).kind == TokenKind::Colon;

        if is_object {
            self.stream.advance(); // {
            let mut fields = Vec::new();
            while !self.stream.at(TokenKind::RBrace) && !self.stream.is_eof() {
                let field_name = self.stream.current_text().to_string();
                let quoted = self.stream.at(TokenKind::StringLit);
                // A string key is its unescaped contents.
                let field_name = if field_name.starts_with('"') || field_name.starts_with('\'') {
                    unescape_string(&field_name[1..field_name.len() - 1])
                } else {
                    field_name
                };
                self.stream.advance();
                self.stream.expect(TokenKind::Colon)?;
                let value = self.parse_expression()?;
                fields.push(ObjectField {
                    name: field_name,
                    expr: value,
                    span: self.stream.span_from(start),
                    quoted,
                });
                if !self.stream.at(TokenKind::RBrace) {
                    self.stream.eat(TokenKind::Comma);
                }
            }
            let end = self.stream.expect(TokenKind::RBrace)?;
            return Ok(Expr {
                kind: ExprKind::Object(fields),
                span: Span::new(start, end.end),
            });
        }

        self.parse_block_expr()
    }

    fn parse_block_expr(&mut self) -> Result<Expr, ParseError> {
        let start = self.stream.current_offset();
        self.stream.expect(TokenKind::LBrace)?;
        let mut elements = Vec::new();
        while !self.stream.at(TokenKind::RBrace) && !self.stream.is_eof() {
            let mut statement = Vec::new();
            self.parse_statement_into(&mut statement)?;
            elements.extend(statement.into_iter().map(BlockElement::Expr));
            self.stream.eat(TokenKind::Semicolon);
        }
        let end = self.stream.expect(TokenKind::RBrace)?;
        Ok(Expr {
            kind: ExprKind::Block(elements),
            span: Span::new(start, end.end),
        })
    }

    /// Parse a type path for `new` expressions
    fn parse_type_path(&mut self) -> Result<TypePath, ParseError> {
        let mut package = Vec::new();
        let mut name = self.stream.current_text().to_string();
        self.stream.advance();

        while self.stream.at(TokenKind::Dot) {
            if self.stream.peek_at(1).kind == TokenKind::Ident
                || self.stream.peek_at(1).kind.is_keyword()
            {
                self.stream.advance(); // skip dot
                package.push(name);
                name = self.stream.current_text().to_string();
                self.stream.advance();
            } else {
                break;
            }
        }

        Ok(TypePath {
            package,
            name,
            sub: None,
        })
    }

    fn parse_type_args(&mut self) -> Result<Vec<Type>, ParseError> {
        self.stream.expect(TokenKind::Lt)?;
        let mut args = Vec::new();
        while !self.stream.at_closing_gt() && !self.stream.is_eof() {
            // `new X<'foo', 12>()` passes constants where types normally go.
            if let Some(constant) = self.parse_const_type_arg()? {
                args.push(constant);
            } else {
                args.push(self.parse_type()?);
            }
            if !self.stream.at_closing_gt() {
                self.stream.eat(TokenKind::Comma);
            }
        }
        self.stream.expect_closing_gt()?;
        Ok(args)
    }
}

/// Haxe's grammar does not continue an expression after a block or a
/// statement-shaped form, so a `++`/`--` there starts the next statement.
fn takes_postfix(expr: &Expr) -> bool {
    !matches!(
        expr.kind,
        ExprKind::Block(_)
            | ExprKind::If { .. }
            | ExprKind::Switch { .. }
            | ExprKind::For { .. }
            | ExprKind::While { .. }
            | ExprKind::DoWhile { .. }
            | ExprKind::Try { .. }
            | ExprKind::Function(_)
            | ExprKind::Var { .. }
            | ExprKind::Final { .. }
    )
}

/// Binders and extractors in an object field require pattern parsing.
fn object_literal_has_pattern_fields(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Assign { .. }
        | ExprKind::Binary {
            op: BinaryOp::Arrow,
            ..
        } => true,
        ExprKind::Object(fields) => fields
            .iter()
            .any(|field| object_literal_has_pattern_fields(&field.expr)),
        ExprKind::Array(elements) => elements.iter().any(object_literal_has_pattern_fields),
        ExprKind::Paren(inner) => object_literal_has_pattern_fields(inner),
        // An enum constructor's argument: `{expr: EConst(c = CInt(_))}`.
        ExprKind::Call { args, .. } => args.iter().any(object_literal_has_pattern_fields),
        _ => false,
    }
}

/// The index of the `}` closing an interpolation whose code starts at
/// `start`, over nested braces and strings (single-quoted ones with
/// interpolations of their own). `bytes.len()` when unclosed.
fn interpolation_end(bytes: &[u8], start: usize) -> usize {
    let mut i = start;
    let mut depth = 1usize;
    while i < bytes.len() {
        match bytes[i] {
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return i;
                }
            }
            q @ (b'"' | b'\'') => {
                i = string_end(bytes, i + 1, q);
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    bytes.len()
}

/// The index just past the quote closing a string whose body starts at `i`.
fn string_end(bytes: &[u8], mut i: usize, quote: u8) -> usize {
    while i < bytes.len() {
        match bytes[i] {
            b'\\' => i += 2,
            c if c == quote => return i + 1,
            b'$' if quote == b'\'' && bytes.get(i + 1) == Some(&b'{') => {
                i = interpolation_end(bytes, i + 2) + 1;
            }
            _ => i += 1,
        }
    }
    bytes.len()
}
