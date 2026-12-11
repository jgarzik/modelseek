fn dump(src: &str) -> String {
    tern::dump_source(src).expect("dump")
}

#[test]
fn dumps_statements() {
    let src = "let x = 1; var y: [int] = []; y = push(y, x); print(y);";
    assert_eq!(
        dump(src),
        "(let x 1)\n(var y [int] (array))\n(assign y (call push y x))\n(expr (call print y))\n"
    );
}

#[test]
fn dumps_expressions() {
    assert_eq!(
        dump("print(-a[0] * (b + 2.5) == !c || \"s\" < \"t\");"),
        "(expr (call print (|| (== (* (neg (index a 0)) (+ b 2.5)) (not c)) (< \"s\" \"t\"))))\n"
    );
    assert_eq!(
        dump("[[1, 2], []];"),
        "(expr (array (array 1 2) (array)))\n"
    );
    assert_eq!(dump("f();"), "(expr (call f))\n");
}

#[test]
fn dumps_control_flow() {
    let src = "while true { if a { break; } else if b { continue; } else { return; } }";
    assert_eq!(
        dump(src),
        "(while true (block (if a (block (break)) (if b (block (continue)) (block (return))))))\n"
    );
}

#[test]
fn dumps_functions() {
    assert_eq!(
        dump("fn f(a: int, b: [[str]]) -> bool { return a > 0; } fn g() {}"),
        "(fn f ((a int) (b [[str]])) bool (block (return (> a 0))))\n(fn g () unit (block))\n"
    );
}

#[test]
fn dump_ignores_layout() {
    assert_eq!(dump("let x=(1+2);"), dump("let x = 1 + 2;  // same"));
}
