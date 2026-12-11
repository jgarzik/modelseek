use tern::repl::Repl;

#[test]
fn statements_persist_and_output_is_incremental() {
    let mut r = Repl::new();
    assert_eq!(r.eval_line("let x = 2;"), "");
    assert_eq!(r.eval_line("print(x * 10);"), "20\n");
    assert_eq!(r.eval_line("print(x + 1);"), "3\n");
    assert_eq!(r.eval_line("fn sq(n: int) -> int { return n * n; }"), "");
    assert_eq!(r.eval_line("sq(x) + 1"), "5\n");
}

#[test]
fn bare_expressions_print_values() {
    let mut r = Repl::new();
    assert_eq!(r.eval_line("[1, 2]"), "[1, 2]\n");
    assert_eq!(r.eval_line("\"hi\""), "hi\n");
    assert_eq!(r.eval_line("print(7)"), "7\n");
    // bare expressions are not kept
    assert_eq!(r.eval_line("print(1);"), "1\n");
}

#[test]
fn errors_do_not_poison_the_session() {
    let mut r = Repl::new();
    assert_eq!(r.eval_line("let a = 1;"), "");
    assert_eq!(
        r.eval_line("let b = a + \"s\";"),
        "type error: operator + not supported for int and str\n"
    );
    assert_eq!(
        r.eval_line("print(b);"),
        "type error: undefined variable 'b'\n"
    );
    assert_eq!(
        r.eval_line("print(a / 0);"),
        "runtime error: division by zero\n"
    );
    assert_eq!(r.eval_line("print(a);"), "1\n");
    assert_eq!(
        r.eval_line("let x 3;"),
        "parse error: expected '=', found integer 3\n"
    );
}

#[test]
fn type_command() {
    let mut r = Repl::new();
    r.eval_line("let xs = [[1.5]];");
    assert_eq!(r.eval_line(":type xs"), "[[float]]\n");
    assert_eq!(r.eval_line(":type xs[0][0] > 1.0"), "bool\n");
    assert_eq!(r.eval_line(":type print(1)"), "unit\n");
    assert_eq!(
        r.eval_line(":type nope"),
        "type error: undefined variable 'nope'\n"
    );
}

#[test]
fn fmt_dump_reset_and_unknown_commands() {
    let mut r = Repl::new();
    r.eval_line("var  n=1 ;");
    r.eval_line("n=n+1;");
    assert_eq!(r.eval_line(":fmt"), "var n = 1;\nn = n + 1;\n");
    assert_eq!(r.eval_line(":dump"), "(var n 1)\n(assign n (+ n 1))\n");
    assert_eq!(r.eval_line(":bogus"), "unknown command :bogus\n");
    assert_eq!(r.eval_line(":reset"), "");
    assert_eq!(r.eval_line(":fmt"), "");
    assert!(r.eval_line(":help").contains(":type EXPR"));
}
