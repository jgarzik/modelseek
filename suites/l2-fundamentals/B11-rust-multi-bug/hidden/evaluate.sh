#!/bin/sh
set -u
WS="$1"
cd "$WS"

cat > src/_ms_hidden_tests.rs <<'RUST_EOF'
use crate::topo_order;

#[test]
fn topo_bugs_fixed() {
    // Duplicate edges + lexicographic tie breaking
    let order = topo_order(
        &["z", "a", "m", "b"],
        &[("b", "z"), ("b", "z"), ("a", "m")],
    ).unwrap();
    assert_eq!(order, vec!["a", "b", "m", "z"]);

    // Cycle detection (disconnected cycle + valid node)
    assert!(topo_order(&["ok", "x", "y"], &[("x", "y"), ("y", "x")]).is_err());
    // Self loop
    assert!(topo_order(&["a"], &[("a", "a")]).is_err());
    // Unknown node
    assert!(topo_order(&["a"], &[("a", "ghost")]).is_err());
}
RUST_EOF
printf '\n#[cfg(test)]\nmod _ms_hidden_tests;\n' >> src/lib.rs
if ! cargo test --no-run --quiet 2>/tmp/build.err; then
  cat /tmp/build.err >&2
  echo '{"compiled":false,"fail_to_pass_ok":0,"fail_to_pass_total":1,"pass_to_pass_ok":0,"pass_to_pass_total":0,"spec_compliant":false,"passed":false}' > /tmp/eval_result.json
  exit 1
fi
if cargo test --quiet; then
  echo '{"compiled":true,"fail_to_pass_ok":1,"fail_to_pass_total":1,"pass_to_pass_ok":0,"pass_to_pass_total":0,"spec_compliant":true,"passed":true}' > /tmp/eval_result.json
  exit 0
else
  echo '{"compiled":true,"fail_to_pass_ok":0,"fail_to_pass_total":1,"pass_to_pass_ok":0,"pass_to_pass_total":0,"spec_compliant":false,"passed":false}' > /tmp/eval_result.json
  exit 1
fi
