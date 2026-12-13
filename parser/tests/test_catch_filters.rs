//! Haxe has no catch guard: in `catch (e:T) if (c) body` the `if` is the
//! catch body, so a failing condition swallows the exception.

use parser::haxe_ast::{BlockElement, Catch, ClassFieldKind, ExprKind, TypeDeclaration};
use parser::haxe_parser::parse_haxe_file_with_debug;

fn catches_of(body: &str) -> Vec<Catch> {
    let input = format!("class Test {{ function test() {{ {body} }} }}");
    let file = parse_haxe_file_with_debug("test.hx", &input, true, true).unwrap();
    let Some(TypeDeclaration::Class(class)) = file.declarations.first() else {
        panic!("no class");
    };
    let ClassFieldKind::Function(function) = &class.fields[0].kind else {
        panic!("no method");
    };
    let ExprKind::Block(block) = &function.body.as_ref().unwrap().kind else {
        panic!("no block");
    };
    let Some(BlockElement::Expr(expr)) = block.first() else {
        panic!("no statement");
    };
    let ExprKind::Try { catches, .. } = &expr.kind else {
        panic!("no try");
    };
    catches.clone()
}

#[test]
fn an_if_after_a_catch_is_its_body() {
    let catches = catches_of("try { risky(); } catch (e:String) if (e.length > 0) { trace(e); }");
    assert_eq!(catches.len(), 1);
    assert!(catches[0].filter.is_none());
    assert!(matches!(
        &catches[0].body.kind,
        ExprKind::If {
            else_branch: None,
            ..
        }
    ));
}

#[test]
fn an_if_with_else_after_a_catch_is_its_body() {
    let catches = catches_of(
        "try { risky(); } catch (e:Dynamic) if (Std.string(e) == 'x') trace(1); else trace(2);",
    );
    assert_eq!(catches.len(), 1);
    assert!(catches[0].filter.is_none());
    assert!(matches!(
        &catches[0].body.kind,
        ExprKind::If {
            else_branch: Some(_),
            ..
        }
    ));
}

#[test]
fn every_catch_of_a_try_keeps_its_own_body() {
    let catches = catches_of(
        "try { risky(); } catch (e:String) if (e.length > 0) { trace(e); } catch (e:Int) { trace(e); } catch (e:Float) { trace(e); }",
    );
    assert_eq!(catches.len(), 3);
    assert!(catches.iter().all(|catch| catch.filter.is_none()));
    assert!(matches!(&catches[0].body.kind, ExprKind::If { .. }));
    assert!(matches!(&catches[1].body.kind, ExprKind::Block(_)));
}
