#!/bin/sh
set -u
cd "$1"
H=$(cd "$(dirname "$0")" && pwd)

# The code under test runs inside this grader, so never trust its exit code alone.
# 1) Restore build control from canonical copies (no build scripts / cargo config).
cp "$H/Cargo.toml" Cargo.toml
rm -rf build.rs .cargo rust-toolchain rust-toolchain.toml
# 2) Hidden tests live in a separate integration-test crate using only the public API,
#    so crate-local macro_rules! cannot shadow assert!/assert_eq!.
mkdir -p tests
cat > tests/ms_hidden.rs <<'RUST_EOF'
use bytecode_vm::{Expr, Op, Value, Vm, VmError};

/// Grader-owned extraction via pattern matching (never the candidate's `PartialEq`).
#[allow(unreachable_patterns)]
fn int_of(v: &Value) -> Option<i64> {
    match v {
        Value::Int(i) => Some(*i),
        _ => None,
    }
}

fn v(s: &str) -> Box<Expr> { Box::new(Expr::Var(s.into())) }
fn i(n: i64) -> Box<Expr> { Box::new(Expr::Int(n)) }
fn add(a: Box<Expr>, b: Box<Expr>) -> Box<Expr> { Box::new(Expr::BinOp { op: Op::Add, left: a, right: b }) }
fn sub(a: Box<Expr>, b: Box<Expr>) -> Box<Expr> { Box::new(Expr::BinOp { op: Op::Sub, left: a, right: b }) }
fn mul(a: Box<Expr>, b: Box<Expr>) -> Box<Expr> { Box::new(Expr::BinOp { op: Op::Mul, left: a, right: b }) }
fn lt(a: Box<Expr>, b: Box<Expr>) -> Box<Expr> { Box::new(Expr::BinOp { op: Op::Lt, left: a, right: b }) }
fn lte(a: Box<Expr>, b: Box<Expr>) -> Box<Expr> { Box::new(Expr::BinOp { op: Op::Lte, left: a, right: b }) }

#[test]
fn shared_mutable_upvalues_across_returned_closures() {
    // make_pair = fn(start) {
    //   let n = start in [ fn(d) { n = n + d }, fn() { n } ]
    // }
    // let p = make_pair(10) in (p[0](5); p[0](7); p[1]()) == 22
    let mut vm = Vm::new(8);
    let make_pair = Expr::Lambda {
        params: vec!["start".into()],
        body: Box::new(Expr::Let {
            name: "n".into(),
            value: v("start"),
            body: Box::new(Expr::MakeList(vec![
                Expr::Lambda {
                    params: vec!["d".into()],
                    body: Box::new(Expr::Assign {
                        name: "n".into(),
                        value: add(v("n"), v("d")),
                    }),
                },
                Expr::Lambda {
                    params: vec![],
                    body: v("n"),
                },
            ])),
        }),
    };
    let prog = Expr::Let {
        name: "make_pair".into(),
        value: Box::new(make_pair),
        body: Box::new(Expr::Let {
            name: "p".into(),
            value: Box::new(Expr::Call { callee: v("make_pair"), args: vec![Expr::Int(10)] }),
            body: Box::new(Expr::Seq(vec![
                Expr::Call {
                    callee: Box::new(Expr::ListGet { list: v("p"), index: i(0) }),
                    args: vec![Expr::Int(5)],
                },
                Expr::Call {
                    callee: Box::new(Expr::ListGet { list: v("p"), index: i(0) }),
                    args: vec![Expr::Int(7)],
                },
                Expr::Call {
                    callee: Box::new(Expr::ListGet { list: v("p"), index: i(1) }),
                    args: vec![],
                },
            ])),
        }),
    };
    assert_eq!(int_of(&vm.eval(&prog).unwrap()), Some(22));
}

#[test]
fn nested_grandparent_capture_and_recursive_closure() {
    let mut vm = Vm::new(4); // aggressive GC threshold!
    // Recursive factorial: let fact = fn(n) { if n <= 1 { 1 } else { n * fact(n-1) } } in fact(10)
    let fact = Expr::Let {
        name: "fact".into(),
        value: Box::new(Expr::Lambda {
            params: vec!["n".into()],
            body: Box::new(Expr::If {
                cond: lte(v("n"), i(1)),
                then_br: i(1),
                else_br: mul(
                    v("n"),
                    Box::new(Expr::Call {
                        callee: v("fact"),
                        args: vec![*sub(v("n"), i(1))],
                    }),
                ),
            }),
        }),
        body: Box::new(Expr::Call { callee: v("fact"), args: vec![Expr::Int(10)] }),
    };
    assert_eq!(int_of(&vm.eval(&fact).unwrap()), Some(3_628_800));

    // 3-level nested closure capturing grandparent `a` and parent `b`
    let deep = Expr::Let {
        name: "a".into(),
        value: i(100),
        body: Box::new(Expr::Call {
            callee: Box::new(Expr::Call {
                callee: Box::new(Expr::Call {
                    callee: Box::new(Expr::Lambda {
                        params: vec!["b".into()],
                        body: Box::new(Expr::Lambda {
                            params: vec!["c".into()],
                            body: Box::new(Expr::Lambda {
                                params: vec!["d".into()],
                                body: add(add(v("a"), v("b")), add(v("c"), v("d"))),
                            }),
                        }),
                    }),
                    args: vec![Expr::Int(20)],
                }),
                args: vec![Expr::Int(3)],
            }),
            args: vec![Expr::Int(4)],
        }),
    };
    assert_eq!(int_of(&vm.eval(&deep).unwrap()), Some(127));
    assert!(matches!(
        vm.eval(&Expr::Call { callee: i(5), args: vec![] }),
        Err(VmError::NotCallable)
    ));
}

#[test]
fn mark_sweep_gc_reclaims_cyclic_graphs_under_tight_cap() {
    // Allocate 5000 cyclic 2-node list cycles inside a while loop while keeping a live accumulator list.
    // Live object count MUST remain bounded (proving cycles are actually collected!) and live list intact.
    let mut vm = Vm::new(64);
    let prog = Expr::Let {
        name: "keep".into(),
        value: Box::new(Expr::MakeList(vec![Expr::Int(11), Expr::Int(22), Expr::Int(33)])),
        body: Box::new(Expr::Let {
            name: "k".into(),
            value: i(0),
            body: Box::new(Expr::Seq(vec![
                Expr::While {
                    cond: lt(v("k"), i(5000)),
                    body: Box::new(Expr::Let {
                        name: "a".into(),
                        value: Box::new(Expr::MakeList(vec![Expr::Nil])),
                        body: Box::new(Expr::Let {
                            name: "b".into(),
                            value: Box::new(Expr::MakeList(vec![*v("a")])),
                            body: Box::new(Expr::Seq(vec![
                                Expr::ListSet { list: v("a"), index: i(0), value: v("b") },
                                Expr::Assign { name: "k".into(), value: add(v("k"), i(1)) },
                            ])),
                        }),
                    }),
                },
                *add(
                    add(
                        Box::new(Expr::ListGet { list: v("keep"), index: i(0) }),
                        Box::new(Expr::ListGet { list: v("keep"), index: i(1) }),
                    ),
                    Box::new(Expr::ListGet { list: v("keep"), index: i(2) }),
                ),
            ])),
        }),
    };
    assert_eq!(int_of(&vm.eval(&prog).unwrap()), Some(66));
    assert!(vm.live_objects() < 500, "GC failed to bound cyclic allocations: live={}", vm.live_objects());
    let freed = vm.collect_garbage();
    assert!(vm.live_objects() == 0, "expected 0 live objects after full GC, got {} (freed={})", vm.live_objects(), freed);
}
RUST_EOF

EXPECTED="shared_mutable_upvalues_across_returned_closures nested_grandparent_capture_and_recursive_closure mark_sweep_gc_reclaims_cyclic_graphs_under_tight_cap"
TOTAL=3
result() {
  echo "{\"compiled\":$1,\"fail_to_pass_ok\":$2,\"fail_to_pass_total\":$TOTAL,\"pass_to_pass_ok\":0,\"pass_to_pass_total\":0,\"spec_compliant\":$3,\"passed\":$3}" > /tmp/eval_result.json
}
if ! timeout 600 cargo test --test ms_hidden --no-run 2>/tmp/build.err; then
  cat /tmp/build.err >&2
  result false 0 false
  exit 1
fi
timeout 600 cargo test --test ms_hidden > /tmp/hidden.out 2>&1
rc=$?
cat /tmp/hidden.out
# 3) Require libtest to report every expected hidden test as ok (an early exit(0) prints none).
OK=0
for t in $EXPECTED; do
  grep -q -x "test $t \.\.\. ok" /tmp/hidden.out && OK=$((OK + 1))
done
if [ "$rc" -eq 0 ] && [ "$OK" -eq "$TOTAL" ] && grep -q "^test result: ok\. $TOTAL passed; 0 failed" /tmp/hidden.out; then
  result true "$OK" true
  exit 0
fi
result true "$OK" false
exit 1
