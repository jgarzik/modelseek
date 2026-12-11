// Hidden feature tests for tuples (C07). Public API only.
use tern::repl::Repl;
use tern::{run_source, Backend, Outcome};

fn run_both(src: &str) -> Outcome {
    let a = run_source(src, Backend::Interp);
    let b = run_source(src, Backend::Vm);
    // Compare the std-typed fields, never the candidate's `Outcome` PartialEq.
    assert_eq!(
        (&a.output, &a.error),
        (&b.output, &b.error),
        "interpreter and VM disagree for:\n{}",
        src
    );
    a
}

fn out(src: &str) -> String {
    let o = run_both(src);
    if let Some(e) = &o.error {
        panic!("unexpected error: {}\nsource:\n{}", e, src);
    }
    o.output
}

fn err(src: &str) -> String {
    match run_both(src).error {
        Some(e) => e,
        None => panic!("expected an error for:\n{}", src),
    }
}

fn fmt(src: &str) -> String {
    let once = tern::format_source(src).expect("format");
    let twice = tern::format_source(&once).expect("reformat");
    assert_eq!(once, twice, "formatting is not idempotent");
    assert_eq!(
        tern::dump_source(src).unwrap(),
        tern::dump_source(&once).unwrap(),
        "formatting changed the AST"
    );
    once
}

#[test]
fn h01_tuple_literals_and_display() {
    assert_eq!(out("print((1, \"a\"));"), "(1, \"a\")\n");
    assert_eq!(out("print((5,));"), "(5,)\n");
    assert_eq!(out("print((\"x\",));"), "(\"x\",)\n");
    assert_eq!(
        out("print(((1, 2.5), [true], \"q\\n\"));"),
        "((1, 2.5), [true], \"q\\n\")\n"
    );
    assert_eq!(out("print([(1, \"a\"), (2, \"b\")]);"), "[(1, \"a\"), (2, \"b\")]\n");
    assert_eq!(out("print(str((1, (2,))) + \"!\");"), "(1, (2,))!\n");
    assert_eq!(out("fn u() {} print((u(), 1));"), "((), 1)\n");
    assert_eq!(out("print(len(str((\"ab\", 1))));"), "9\n");
}

#[test]
fn h02_trailing_comma_and_grouping() {
    assert_eq!(out("print((1, 2,) == (1, 2));"), "true\n");
    assert_eq!(out("print((7) + 1);"), "8\n");
    assert_eq!(out("let x: (int) = 3; print(x);"), "3\n");
    assert_eq!(out("let (a) = 4; print(a);"), "4\n");
    assert_eq!(out("let t: (int, str,) = (1, \"s\",); print(t);"), "(1, \"s\")\n");
    assert_eq!(out("let t: ((int)) = ((9)); print(t);"), "9\n");
}

#[test]
fn h03_field_access_chains() {
    let src = "
fn pair() -> (int, (str, [int])) {
    return (1, (\"two\", [3, 4]));
}
let t = ((1, 2), (3, (4, 5)));
print(t.0.1);
print(t.1.1.0 + t.1.1.1);
print(pair().1.0);
print(pair().1.1[1]);
let a = [(10, \"a\"), (20, \"b\")];
print(a[1].0 + a[0].0);
print((1, 2).1);
print((1 + 2, 3).0);
print(-t.0.0);
let big = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11);
print(big.10 + big.11);
let w = (0, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10));
print(w.1.10);
";
    assert_eq!(out(src), "2\n9\ntwo\n4\n30\n2\n3\n-1\n21\n10\n");
}

#[test]
fn h04_float_literals_still_work() {
    assert_eq!(out("let t = (1.5, 2.25); print(t.0 + t.1);"), "3.75\n");
    assert_eq!(out("print(0.5 * 4.0);"), "2.0\n");
    assert_eq!(out("let t = ((1.5, 2), 3); print(t.0.0);"), "1.5\n");
}

#[test]
fn h05_destructuring() {
    let src = "
let (a, b) = (1, \"x\");
print(b);
print(a);
let (p, (q, r)) = (1, (2, 3));
print(p + q * r);
let (_, mid, _) = (\"l\", \"m\", \"r\");
print(mid);
let (only,) = (42,);
print(only);
let _ = print(\"side effect\");
var (c, d) = (0, 0);
c = c + 5;
d = c * 2;
print((c, d));
";
    assert_eq!(out(src), "x\n1\n7\nm\n42\nside effect\n(5, 10)\n");
}

#[test]
fn h06_destructuring_scopes_and_shadowing() {
    let src = "
let x = 1;
{
    let (x, y) = (x + 10, x + 20);
    print((x, y));
}
print(x);
var i = 0;
var acc = 0;
while i < 3 {
    let (sq, cube) = (i * i, i * i * i);
    acc = acc + sq + cube;
    i = i + 1;
}
print(acc);
let (x, z) = (x, \"shadow\");
print(z);
";
    assert_eq!(out(src), "(11, 21)\n1\n14\nshadow\n");
}

#[test]
fn h07_functions_with_tuples() {
    let src = "
fn divmod(a: int, b: int) -> (int, int) {
    return (a / b, a % b);
}
fn swap(p: (int, str)) -> (str, int) {
    let (n, s) = p;
    return (s, n);
}
fn fib_pair(n: int) -> (int, int) {
    if n == 0 {
        return (0, 1);
    }
    let (a, b) = fib_pair(n - 1);
    return (b, a + b);
}
fn total(ps: [(str, int)]) -> int {
    var s = 0;
    var i = 0;
    while i < len(ps) {
        let (_, v) = ps[i];
        s = s + v;
        i = i + 1;
    }
    return s;
}
let (q, r) = divmod(17, 5);
print(q * 10 + r);
print(swap((7, \"seven\")));
print(fib_pair(20).0);
print(total([(\"a\", 1), (\"b\", 2), (\"c\", 39)]));
";
    assert_eq!(out(src), "32\n(\"seven\", 7)\n6765\n42\n");
}

#[test]
fn h08_structural_equality() {
    assert_eq!(out("print((1, 2) == (1, 2));"), "true\n");
    assert_eq!(out("print((1, 2) != (1, 2));"), "false\n");
    assert_eq!(out("print((1, (2, \"z\")) == (1, (2, \"y\")));"), "false\n");
    assert_eq!(out("print((1, [2, 3]) == (1, [2, 3]));"), "true\n");
    assert_eq!(out("print([(1, \"a\")] == [(1, \"a\")]);"), "true\n");
    assert_eq!(out("print((1,) == (1,));"), "true\n");
    assert_eq!(out("let e: [int] = []; print((1, e) == (1, []));"), "true\n");
    assert_eq!(out("let t = (1.5, true); print(t == (1.5, true) && t != (1.5, false));"), "true\n");
}

#[test]
fn h09_empty_arrays_inside_tuples() {
    assert_eq!(out("let e: ([int], int) = ([], 1); print(e);"), "([], 1)\n");
    assert_eq!(
        out("let ps = [(1, []), (2, [3])]; print(ps); print(push(ps, (4, [])));"),
        "[(1, []), (2, [3])]\n[(1, []), (2, [3]), (4, [])]\n"
    );
    assert_eq!(
        out("fn f(p: ([str], int)) -> int { return len(p.0) + p.1; } print(f(([], 5)));"),
        "5\n"
    );
    assert_eq!(
        out("var t: ([int], [str]) = ([1], []); t = ([], [\"s\"]); print(t);"),
        "([], [\"s\"])\n"
    );
}

#[test]
fn h10_evaluation_order() {
    let src = "
fn tag(s: str, n: int) -> int {
    print(s);
    return n;
}
let (a, b) = (tag(\"first\", 1), tag(\"second\", 2));
print((tag(\"x\", a), tag(\"y\", b)).1);
";
    assert_eq!(out(src), "first\nsecond\nx\ny\n2\n");
}

#[test]
fn h11_field_type_errors() {
    assert_eq!(
        err("let t = (1, 2);\nprint(t.2);"),
        "type error at 2:9: tuple index 2 out of range for (int, int)"
    );
    assert_eq!(
        err("let n = 5;\nprint(n.0);"),
        "type error at 2:9: type int is not a tuple"
    );
    assert_eq!(
        err("let t = ((1, 2), 3);\nprint(t.0.5);"),
        "type error at 2:11: tuple index 5 out of range for (int, int)"
    );
    assert_eq!(
        err("let t = (1,);\nprint(t.1);"),
        "type error at 2:9: tuple index 1 out of range for (int,)"
    );
    assert_eq!(
        err("let a = [(1, 2)];\nprint(a.0);"),
        "type error at 2:9: type [(int, int)] is not a tuple"
    );
    assert_eq!(
        err("let t = (1, 2);\nprint(t[0]);"),
        "type error at 2:7: cannot index into (int, int)"
    );
}

#[test]
fn h12_pattern_type_errors() {
    assert_eq!(
        err("let (a, b, c) = (1, 2);"),
        "type error at 1:5: pattern expects a tuple of 3 elements, found (int, int)"
    );
    assert_eq!(
        err("let (a, b) = 5;"),
        "type error at 1:5: pattern expects a tuple of 2 elements, found int"
    );
    assert_eq!(
        err("let ((x, y), z) = (1, 2);"),
        "type error at 1:6: pattern expects a tuple of 2 elements, found int"
    );
    assert_eq!(
        err("let (x,) = (1, 2);"),
        "type error at 1:5: pattern expects a tuple of 1 element, found (int, int)"
    );
    assert_eq!(
        err("let (a, (b, a)) = (1, (2, 3));"),
        "type error at 1:13: duplicate binding 'a' in pattern"
    );
    assert_eq!(
        err("let (a, b) = (1, 2);\na = 3;"),
        "type error at 2:1: cannot assign to immutable variable 'a'"
    );
    assert_eq!(
        err("var (a, b) = (1, \"s\");\nb = 2;"),
        "type error at 2:5: expected str, found int"
    );
    assert_eq!(
        err("let (a, b): (int, str) = (1, 2);"),
        "type error at 1:26: expected (int, str), found (int, int)"
    );
    assert_eq!(
        err("let (a, _) = (1, 2);\nprint(_);"),
        "type error at 2:7: undefined variable '_'"
    );
    assert_eq!(
        err("let (a, b) = ([], 1);"),
        "type error at 1:14: cannot infer type of empty array; add a type annotation"
    );
}

#[test]
fn h13_tuple_type_errors() {
    assert_eq!(
        err("let t: (int, str) = (1, 2);"),
        "type error at 1:21: expected (int, str), found (int, int)"
    );
    assert_eq!(
        err("let t: (int,) = 1;"),
        "type error at 1:17: expected (int,), found int"
    );
    assert_eq!(
        err("print((1, 2) == (1, 2, 3));"),
        "type error at 1:7: cannot compare (int, int) and (int, int, int)"
    );
    assert_eq!(
        err("print((1, 2) < (1, 3));"),
        "type error at 1:7: operator < not supported for (int, int) and (int, int)"
    );
    assert_eq!(
        err("print((1, 2) + (3, 4));"),
        "type error at 1:7: operator + not supported for (int, int) and (int, int)"
    );
    assert_eq!(
        err("let t = ([], 1);"),
        "type error at 1:9: cannot infer type of empty array; add a type annotation"
    );
    assert_eq!(
        err("fn f(p: (int, str)) {}\nf((1, 2));"),
        "type error at 2:3: expected (int, str), found (int, int)"
    );
    assert_eq!(
        err("fn f() -> (int, int) {\n    return (1,);\n}"),
        "type error at 2:12: expected (int, int), found (int,)"
    );
    assert_eq!(
        err("let a = [(1, \"a\"), (2, 3)];"),
        "type error at 1:20: array elements must have the same type: expected (int, str), found (int, int)"
    );
    assert_eq!(
        err("let a = push([(1, 2)], (1, 2, 3));"),
        "type error at 1:24: expected (int, int), found (int, int, int)"
    );
}

#[test]
fn h14_parse_errors() {
    assert_eq!(err("let x = ();"), "parse error at 1:10: expected expression, found ')'");
    assert_eq!(
        err("let t = (1, 2); print(t.x);"),
        "parse error at 1:25: expected tuple index, found identifier 'x'"
    );
    assert_eq!(err("let (a, 1) = t;"), "parse error at 1:9: expected pattern, found integer 1");
    assert_eq!(err("let = 3;"), "parse error at 1:5: expected pattern, found '='");
    assert_eq!(err("let () = 1;"), "parse error at 1:6: expected pattern, found ')'");
    assert_eq!(err("let x: () = 1;"), "parse error at 1:9: expected type, found ')'");
    assert_eq!(err("let t = (1, 2);\nt.0 = 5;"), "parse error at 2:1: invalid assignment target");
    assert_eq!(err("let x = 1.;"), "parse error at 1:11: expected tuple index, found ';'");
    assert_eq!(err("let x = (1,,);"), "parse error at 1:12: expected expression, found ','");
}

#[test]
fn h15_format_round_trip() {
    let src = "let t=( 1 ,\"a\" , );let (a,(b,_))=(1,(2,3));var o=( x , ) ;\
let ty:((int,),[(str,bool)])=((1,),[]);print(-t.0+t.1.0);print((1+2,3).0);\
print(((1)).0);print((((5,))));let (g)=1;let _=print(0);\
fn f(p:(int,str))->(str,){return (p.1,);}";
    let expected = "\
let t = (1, \"a\");
let (a, (b, _)) = (1, (2, 3));
var o = (x,);
let ty: ((int,), [(str, bool)]) = ((1,), []);
print(-t.0 + t.1.0);
print((1 + 2, 3).0);
print((1).0);
print((5,));
let g = 1;
let _ = print(0);

fn f(p: (int, str)) -> (str,) {
    return (p.1,);
}
";
    assert_eq!(fmt(src), expected);
}

#[test]
fn h16_format_precedence_with_fields() {
    let cases = [
        ("print((-x).0);", "print((-x).0);\n"),
        ("print(-(x.0));", "print(-x.0);\n"),
        ("print((a.0)[1]);", "print(a.0[1]);\n"),
        ("print((xs[0]).1 .2);", "print(xs[0].1.2);\n"),
        ("print((a + b).1);", "print((a + b).1);\n"),
        ("print((1.5).0);", "print(1.5.0);\n"),
        ("print(f(x).0);", "print(f(x).0);\n"),
        ("print(((1, 2)));", "print((1, 2));\n"),
        ("print(((1,), (2, 3)).0.0);", "print(((1,), (2, 3)).0.0);\n"),
        ("let (x,): (int,) = (1,);", "let (x,): (int,) = (1,);\n"),
        ("let ((x,)) = y;", "let (x,) = y;\n"),
    ];
    for (src, expected) in cases {
        assert_eq!(fmt(src), expected, "for {}", src);
    }
}

#[test]
fn h17_dump_forms() {
    let src = "let t = (1, \"a\");\nprint(t.0.1);\nlet (a, (b, _)) = t;\nvar (x,): (int,) = (1,);\nlet _ = print(1);\nfn f(p: (int, [str])) -> (bool,) { return (true,); }\nprint([(1, 2)][0].1);";
    let expected = "\
(let t (tuple 1 \"a\"))
(expr (call print (field (field t 0) 1)))
(let (ptuple a (ptuple b _)) t)
(var (ptuple x) (int,) (tuple 1))
(let _ (call print 1))
(fn f ((p (int, [str]))) (bool,) (block (return (tuple true))))
(expr (call print (field (index (array (tuple 1 2)) 0) 1)))
";
    assert_eq!(tern::dump_source(src).unwrap(), expected);
}

#[test]
fn h18_disassembly() {
    let src = "\
fn mk(n: int) -> (int, (str,)) {
    return (n, (\"s\",));
}
let (a, (b,)) = mk(1);
let (_, c) = (a, b);
print(mk(2).1.0);
";
    let expected = "\
== main (slots: 3) ==
0000  PUSH_INT 1
0001  CALL mk 1
0002  UNPACK 2
0003  STORE 0 ; a
0004  UNPACK 1
0005  STORE 1 ; b
0006  LOAD 0 ; a
0007  LOAD 1 ; b
0008  TUPLE 2
0009  UNPACK 2
0010  POP
0011  STORE 2 ; c
0012  PUSH_INT 2
0013  CALL mk 1
0014  FIELD 1
0015  FIELD 0
0016  CALL_BUILTIN print 1
0017  POP
0018  PUSH_UNIT
0019  RET

== fn mk/1 (slots: 1) ==
0000  LOAD 0 ; n
0001  PUSH_STR \"s\"
0002  TUPLE 1
0003  TUPLE 2
0004  RET
0005  PUSH_UNIT
0006  RET
";
    assert_eq!(tern::disasm_source(src).unwrap(), expected);
}

#[test]
fn h19_disassembly_wildcard_let_and_nested_unpack() {
    let src = "let _ = 5;\nlet ((p, _), q) = ((1, 2), 3);\nprint(p + q);";
    let expected = "\
== main (slots: 2) ==
0000  PUSH_INT 5
0001  POP
0002  PUSH_INT 1
0003  PUSH_INT 2
0004  TUPLE 2
0005  PUSH_INT 3
0006  TUPLE 2
0007  UNPACK 2
0008  UNPACK 2
0009  STORE 0 ; p
0010  POP
0011  STORE 1 ; q
0012  LOAD 0 ; p
0013  LOAD 1 ; q
0014  ADD
0015  CALL_BUILTIN print 1
0016  POP
0017  PUSH_UNIT
0018  RET
";
    assert_eq!(tern::disasm_source(src).unwrap(), expected);
}

#[test]
fn h20_repl_tuples() {
    let mut r = Repl::new();
    assert_eq!(r.eval_line(":type (1, \"a\")"), "(int, str)\n");
    assert_eq!(r.eval_line(":type ((1,), [(2.0, true)])"), "((int,), [(float, bool)])\n");
    assert_eq!(r.eval_line("(1, \"a\")"), "(1, \"a\")\n");
    assert_eq!(r.eval_line("let (p, q) = (3, 4);"), "");
    assert_eq!(r.eval_line("p * q"), "12\n");
    assert_eq!(r.eval_line(":type (p, q).1"), "int\n");
    assert_eq!(r.eval_line(":fmt"), "let (p, q) = (3, 4);\n");
    assert_eq!(r.eval_line(":dump"), "(let (ptuple p q) (tuple 3 4))\n");
    assert_eq!(
        r.eval_line("let (x, y, z) = (p, q);"),
        "type error: pattern expects a tuple of 3 elements, found (int, int)\n"
    );
}

#[test]
fn h21_check_info_types() {
    let info = tern::check_source("fn f(x: int) -> ((int, str), [(bool,)]) { return ((x, \"\"), []); }\n(1, (2.5,));").unwrap();
    assert_eq!(info.functions["f"].ret.to_string(), "((int, str), [(bool,)])");
    assert_eq!(info.last_expr_type.unwrap().to_string(), "(int, (float,))");
}

#[test]
fn h22_runtime_errors_inside_tuples() {
    assert_eq!(
        err("let t = (1, 0);\nprint((t.0 / t.1, 2));"),
        "runtime error at 2:8: division by zero"
    );
    let o = run_both("let a = [(1, 2)];\nprint(a[0]);\nlet (x, y) = a[3];");
    assert_eq!(o.output, "(1, 2)\n");
    assert_eq!(
        o.error.as_deref(),
        Some("runtime error at 3:14: index 3 out of bounds for array of length 1")
    );
}
