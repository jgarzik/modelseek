mod common;
use common::{error, output};

#[test]
fn arithmetic_and_precedence() {
    assert_eq!(output("print(1 + 2 * 3 - 4 / 2);"), "5\n");
    assert_eq!(output("print(-(1 + 2) * 3);"), "-9\n");
    assert_eq!(output("print(7 % 3);"), "1\n");
    assert_eq!(output("print(10 - 3 - 2);"), "5\n");
    assert_eq!(output("print(1.5 * 2.0);"), "3.0\n");
    assert_eq!(output("print(1.0 / 4.0);"), "0.25\n");
}

#[test]
fn booleans_and_comparisons() {
    assert_eq!(output("print(1 < 2 && 2 <= 2);"), "true\n");
    assert_eq!(output("print(!(3 > 4) || false);"), "true\n");
    assert_eq!(output("print(\"abc\" < \"abd\");"), "true\n");
    assert_eq!(output("print(2.5 >= 2.5);"), "true\n");
    assert_eq!(output("print(1 != 1);"), "false\n");
}

#[test]
fn short_circuit_skips_rhs() {
    let src = "
fn boom() -> bool {
    print(\"evaluated\");
    return true;
}
print(false && boom());
print(true || boom());
print(true && boom());
";
    assert_eq!(output(src), "false\ntrue\nevaluated\ntrue\n");
}

#[test]
fn strings() {
    assert_eq!(output("print(\"a\" + \"b\");"), "ab\n");
    assert_eq!(output("print(len(\"h\u{e9}llo\"));"), "5\n");
    assert_eq!(output("print(\"tab\\there\");"), "tab\there\n");
    assert_eq!(output("print(str(12) + str(true));"), "12true\n");
}

#[test]
fn arrays_display_and_push() {
    assert_eq!(output("print([1, 2, 3]);"), "[1, 2, 3]\n");
    assert_eq!(output("print([\"a\", \"b\\n\"]);"), "[\"a\", \"b\\n\"]\n");
    assert_eq!(output("print([[1], []]);"), "[[1], []]\n");
    assert_eq!(
        output("let a = [1, 2]; let b = push(a, 3); print(a); print(b);"),
        "[1, 2]\n[1, 2, 3]\n"
    );
    assert_eq!(
        output("let a = [10, 20, 30]; print(a[1] + len(a));"),
        "23\n"
    );
    assert_eq!(
        output("let a: [[int]] = [[], [4, 5]]; print(a[1][0]);"),
        "4\n"
    );
    assert_eq!(output("print(str([1.0, 2.5]));"), "[1.0, 2.5]\n");
}

#[test]
fn structural_equality() {
    assert_eq!(output("print([1, 2] == [1, 2]);"), "true\n");
    assert_eq!(output("print([[1], [2]] != [[1], [3]]);"), "true\n");
    let empty: &str = "let e: [int] = []; print(e == []);";
    assert_eq!(output(empty), "true\n");
    assert_eq!(output("print(print(1) == print(2));"), "1\n2\ntrue\n");
}

#[test]
fn variables_scopes_and_shadowing() {
    let src = "
let x = 1;
{
    let x = x + 10;
    print(x);
}
print(x);
let x = \"shadow\";
print(x);
var y = 0;
{
    y = 5;
}
print(y);
";
    assert_eq!(output(src), "11\n1\nshadow\n5\n");
}

#[test]
fn while_break_continue() {
    let src = "
var i = 0;
var total = 0;
while true {
    i = i + 1;
    if i > 10 {
        break;
    }
    if i % 2 == 0 {
        continue;
    }
    total = total + i;
}
print(total);
";
    assert_eq!(output(src), "25\n");
}

#[test]
fn if_else_chains() {
    let src = "
fn classify(n: int) -> str {
    if n < 0 {
        return \"neg\";
    } else if n == 0 {
        return \"zero\";
    } else {
        return \"pos\";
    }
}
print(classify(-3));
print(classify(0));
print(classify(9));
";
    assert_eq!(output(src), "neg\nzero\npos\n");
}

#[test]
fn functions_recursion_and_hoisting() {
    let src = "
print(fib(15));
fn fib(n: int) -> int {
    if n < 2 {
        return n;
    }
    return fib(n - 1) + fib(n - 2);
}
fn greet(name: str) {
    print(\"hi \" + name);
}
greet(\"bob\");
";
    assert_eq!(output(src), "610\nhi bob\n");
}

#[test]
fn functions_returning_arrays_and_locals() {
    let src = "
fn range(n: int) -> [int] {
    var out: [int] = [];
    var i = 0;
    while i < n {
        out = push(out, i * i);
        i = i + 1;
    }
    return out;
}
fn sum(xs: [int]) -> int {
    var s = 0;
    var i = 0;
    while i < len(xs) {
        s = s + xs[i];
        i = i + 1;
    }
    return s;
}
let r = range(5);
print(r);
print(sum(r));
";
    assert_eq!(output(src), "[0, 1, 4, 9, 16]\n30\n");
}

#[test]
fn early_return_from_loop() {
    let src = "
fn find(xs: [int], target: int) -> int {
    var i = 0;
    while i < len(xs) {
        if xs[i] == target {
            return i;
        }
        i = i + 1;
    }
    return -1;
}
print(find([5, 6, 7], 7));
print(find([5, 6, 7], 1));
";
    assert_eq!(output(src), "2\n-1\n");
}

#[test]
fn unit_values() {
    assert_eq!(output("fn f() {} let u = f(); print(u);"), "()\n");
    assert_eq!(output("fn f() { return; } print(f());"), "()\n");
}

#[test]
fn runtime_errors_have_positions() {
    assert_eq!(
        error("print(1);\nlet z = 0;\nprint(10 / z);"),
        "runtime error at 3:7: division by zero"
    );
    assert_eq!(
        error("let a = [1, 2];\nprint(a[2]);"),
        "runtime error at 2:7: index 2 out of bounds for array of length 2"
    );
    assert_eq!(
        error("print(9223372036854775807 + 1);"),
        "runtime error at 1:7: integer overflow"
    );
    assert_eq!(
        error("fn f(n: int) -> int {\n    return f(n + 1);\n}\nprint(f(0));"),
        "runtime error at 2:12: maximum call depth exceeded"
    );
}

#[test]
fn output_before_runtime_error_is_kept() {
    let o = common::run_both("print(\"before\");\nprint(1 % 0);\nprint(\"after\");");
    assert_eq!(o.output, "before\n");
    assert_eq!(
        o.error.as_deref(),
        Some("runtime error at 2:7: division by zero")
    );
}

#[test]
fn deep_but_legal_recursion() {
    let src = "fn down(n: int) -> int { if n == 0 { return 0; } return 1 + down(n - 1); } print(down(199));";
    assert_eq!(output(src), "199\n");
}
