mod common;
use common::error;

fn check_err(src: &str) -> String {
    tern::check_source(src).expect_err("expected a static error")
}

#[test]
fn lex_errors() {
    assert_eq!(
        error("let x = 1 # 2;"),
        "lex error at 1:11: unexpected character '#'"
    );
    assert_eq!(
        error("let s = \"abc;"),
        "lex error at 1:9: unterminated string"
    );
    assert_eq!(
        error("let s = \"a\\qb\";"),
        "lex error at 1:11: invalid escape '\\q'"
    );
    assert_eq!(
        error("let n = 99999999999999999999;"),
        "lex error at 1:9: integer literal too large"
    );
    assert_eq!(
        error("let x = 1 @ 2;"),
        "lex error at 1:11: unexpected character '@'"
    );
}

#[test]
fn parse_errors() {
    assert_eq!(
        error("let x 3;"),
        "parse error at 1:7: expected '=', found integer 3"
    );
    assert_eq!(
        error("print(1)"),
        "parse error at 1:9: expected ';', found end of input"
    );
    assert_eq!(
        error("let x = ();"),
        "parse error at 1:10: expected expression, found ')'"
    );
    assert_eq!(
        error("let x = (1 2);"),
        "parse error at 1:12: expected ')', found integer 2"
    );
    assert_eq!(
        error("let x: num = 1;"),
        "parse error at 1:8: unknown type 'num'"
    );
    assert_eq!(
        error("1 + 2 = 3;"),
        "parse error at 1:1: invalid assignment target"
    );
    assert_eq!(
        error("x[0] = 3;"),
        "parse error at 1:1: invalid assignment target"
    );
    assert_eq!(
        error("{\n    fn inner() {}\n}"),
        "parse error at 2:5: functions may only be declared at top level"
    );
    assert_eq!(
        error("let f = [1](2);"),
        "parse error at 1:12: only named functions can be called"
    );
    assert_eq!(
        error("if true { print(1);"),
        "parse error at 1:20: expected '}', found end of input"
    );
}

#[test]
fn name_errors() {
    assert_eq!(
        error("print(y);"),
        "type error at 1:7: undefined variable 'y'"
    );
    assert_eq!(error("y = 1;"), "type error at 1:1: undefined variable 'y'");
    assert_eq!(
        error("nope(1);"),
        "type error at 1:1: undefined function 'nope'"
    );
    assert_eq!(
        error("let x = 1;\nfn f() -> int {\n    return x;\n}"),
        "type error at 3:12: undefined variable 'x'"
    );
    assert_eq!(
        error("fn f() {}\nfn f() {}"),
        "type error at 2:4: function 'f' is already defined"
    );
    assert_eq!(
        error("fn len(x: int) {}"),
        "type error at 1:4: cannot redefine builtin 'len'"
    );
}

#[test]
fn mutability_errors() {
    assert_eq!(
        error("let x = 1;\nx = 2;"),
        "type error at 2:1: cannot assign to immutable variable 'x'"
    );
    assert_eq!(
        error("fn f(p: int) { p = 2; }"),
        "type error at 1:16: cannot assign to immutable variable 'p'"
    );
    assert_eq!(
        error("var x = 1;\nx = \"s\";"),
        "type error at 2:5: expected int, found str"
    );
}

#[test]
fn operator_errors() {
    assert_eq!(
        error("print(1 + \"a\");"),
        "type error at 1:7: operator + not supported for int and str"
    );
    assert_eq!(
        error("print(1 + 2.0);"),
        "type error at 1:7: operator + not supported for int and float"
    );
    assert_eq!(
        error("print(true < false);"),
        "type error at 1:7: operator < not supported for bool and bool"
    );
    assert_eq!(
        error("print([1] < [2]);"),
        "type error at 1:7: operator < not supported for [int] and [int]"
    );
    assert_eq!(
        error("print(1 && true);"),
        "type error at 1:7: operator && not supported for int and bool"
    );
    assert_eq!(
        error("print(-\"s\");"),
        "type error at 1:7: operator - not supported for str"
    );
    assert_eq!(
        error("print(!1);"),
        "type error at 1:7: operator ! not supported for int"
    );
    assert_eq!(
        error("print(1 == \"1\");"),
        "type error at 1:7: cannot compare int and str"
    );
    assert_eq!(
        error("print(\"a\" - \"b\");"),
        "type error at 1:7: operator - not supported for str and str"
    );
}

#[test]
fn type_mismatch_errors() {
    assert_eq!(
        error("let x: int = \"s\";"),
        "type error at 1:14: expected int, found str"
    );
    assert_eq!(
        error("let a: [str] = [1];"),
        "type error at 1:16: expected [str], found [int]"
    );
    assert_eq!(
        error("let a = [1, \"two\"];"),
        "type error at 1:13: array elements must have the same type: expected int, found str"
    );
    assert_eq!(
        error("let a = [];"),
        "type error at 1:9: cannot infer type of empty array; add a type annotation"
    );
    assert_eq!(
        error("let a = [[], []];"),
        "type error at 1:9: cannot infer type of empty array; add a type annotation"
    );
    assert_eq!(
        error("let a = 5;\nprint(a[0]);"),
        "type error at 2:7: cannot index into int"
    );
    assert_eq!(
        error("let a = [1];\nprint(a[true]);"),
        "type error at 2:9: array index must be int, found bool"
    );
    assert_eq!(
        error("if 1 { }"),
        "type error at 1:4: condition must be bool, found int"
    );
    assert_eq!(
        error("while \"x\" { }"),
        "type error at 1:7: condition must be bool, found str"
    );
}

#[test]
fn function_errors() {
    let f = "fn add(a: int, b: int) -> int {\n    return a + b;\n}\n";
    assert_eq!(
        error(&format!("{}print(add(1));", f)),
        "type error at 4:7: function 'add' expects 2 arguments, found 1"
    );
    assert_eq!(
        error(&format!("{}print(add(1, \"2\"));", f)),
        "type error at 4:14: expected int, found str"
    );
    assert_eq!(
        error("fn f() -> int {\n    return \"s\";\n}"),
        "type error at 2:12: expected int, found str"
    );
    assert_eq!(
        error("fn f() -> int {\n    return;\n}"),
        "type error at 2:5: expected int, found unit"
    );
    assert_eq!(
        error("fn f(b: bool) -> int {\n    if b {\n        return 1;\n    }\n}"),
        "type error at 1:4: function 'f' may not return a value"
    );
    assert_eq!(
        error("return 1;"),
        "type error at 1:1: 'return' outside of function"
    );
    assert_eq!(
        error("break;"),
        "type error at 1:1: 'break' outside of loop"
    );
    assert_eq!(
        error("while true {\n    fn_call();\n}\nfn fn_call() { continue; }"),
        "type error at 4:16: 'continue' outside of loop"
    );
    assert_eq!(
        error("print(1, 2);"),
        "type error at 1:1: function 'print' expects 1 argument, found 2"
    );
    assert_eq!(
        error("print(len(5));"),
        "type error at 1:11: len expects an array or str, found int"
    );
    assert_eq!(
        error("let a = push([1], \"x\");"),
        "type error at 1:19: expected int, found str"
    );
    assert_eq!(
        error("let a = push(1, 2);"),
        "type error at 1:14: push expects an array, found int"
    );
}

#[test]
fn if_else_return_analysis() {
    let ok = "fn f(b: bool) -> int {\n    if b {\n        return 1;\n    } else {\n        return 2;\n    }\n}\nprint(f(true));";
    assert!(tern::check_source(ok).is_ok());
    let chain = "fn f(n: int) -> int { if n < 0 { return 0; } else if n == 0 { return 1; } else { return 2; } }";
    assert!(tern::check_source(chain).is_ok());
    let missing = "fn f(n: int) -> int { if n < 0 { return 0; } else if n == 0 { return 1; } }";
    assert_eq!(
        check_err(missing),
        "type error at 1:4: function 'f' may not return a value"
    );
}

#[test]
fn check_reports_last_expression_type() {
    let info = tern::check_source("let a = [1.5];\na;").unwrap();
    assert_eq!(info.last_expr_type.unwrap().to_string(), "[float]");
    let info = tern::check_source("fn f(x: int) -> [[str]] { return [[str(x)]]; }").unwrap();
    assert_eq!(info.functions["f"].ret.to_string(), "[[str]]");
}
