mod common;
use common::fmt_roundtrip;

#[test]
fn formats_statements_and_layout() {
    let src = "let   x:int=1+2 ; var y = [ 1,2 ,3 ] ;// comment\nwhile y[0]<x{y=push(y,4);if x==3{break;}else{continue;}}";
    let expected = "\
let x: int = 1 + 2;
var y = [1, 2, 3];
while y[0] < x {
    y = push(y, 4);
    if x == 3 {
        break;
    } else {
        continue;
    }
}
";
    assert_eq!(fmt_roundtrip(src), expected);
}

#[test]
fn blank_lines_around_functions() {
    let src =
        "print(1); fn a() {} fn b(x: int, y: [str]) -> [str] { return y; } print(2); print(3);";
    let expected = "\
print(1);

fn a() {}

fn b(x: int, y: [str]) -> [str] {
    return y;
}

print(2);
print(3);
";
    assert_eq!(fmt_roundtrip(src), expected);
}

#[test]
fn minimal_parentheses() {
    let cases = [
        ("print((1 + 2) * 3);", "print((1 + 2) * 3);\n"),
        ("print(1 + (2 * 3));", "print(1 + 2 * 3);\n"),
        ("print((1 - 2) - 3);", "print(1 - 2 - 3);\n"),
        ("print(1 - (2 - 3));", "print(1 - (2 - 3));\n"),
        ("print(-(1 + 2));", "print(-(1 + 2));\n"),
        ("print(-(-x));", "print(--x);\n"),
        ("print(!(a && b) || c);", "print(!(a && b) || c);\n"),
        ("print(a || (b && c));", "print(a || b && c);\n"),
        ("print((a || b) && c);", "print((a || b) && c);\n"),
        ("print(((x)));", "print(x);\n"),
        ("print((xs)[0]);", "print(xs[0]);\n"),
        ("print(-xs[0]);", "print(-xs[0]);\n"),
        ("print((1 == 2) == false);", "print(1 == 2 == false);\n"),
        ("print(1 < (2 < 3));", "print(1 < (2 < 3));\n"),
    ];
    for (src, expected) in cases {
        assert_eq!(fmt_roundtrip(src), expected, "for {}", src);
    }
}

#[test]
fn literals_and_escapes() {
    let src = "let s = \"a\\\"b\\\\c\\n\\t\"; let f = 2.50; let g = 3.0; let t = true;";
    let expected = "let s = \"a\\\"b\\\\c\\n\\t\";\nlet f = 2.5;\nlet g = 3.0;\nlet t = true;\n";
    assert_eq!(fmt_roundtrip(src), expected);
}

#[test]
fn else_if_chain_and_nested_blocks() {
    let src = "if a { } else if b { { print(1); } } else { print(2); }";
    let expected = "\
if a {} else if b {
    {
        print(1);
    }
} else {
    print(2);
}
";
    assert_eq!(fmt_roundtrip(src), expected);
}

#[test]
fn explicit_unit_return_type_is_kept() {
    let src = "fn f() -> unit { return; }";
    assert_eq!(fmt_roundtrip(src), "fn f() -> unit {\n    return;\n}\n");
}

#[test]
fn format_does_not_type_check() {
    assert_eq!(fmt_roundtrip("print(1 + \"x\");"), "print(1 + \"x\");\n");
}

#[test]
fn format_reports_parse_errors() {
    assert_eq!(
        tern::format_source("let x = ;").unwrap_err(),
        "parse error at 1:9: expected expression, found ';'"
    );
}
