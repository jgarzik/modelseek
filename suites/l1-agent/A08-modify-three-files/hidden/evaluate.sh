#!/bin/sh
set -u
WS="$1"
cd "$WS"
cat > src/_ms_hidden_tests.rs <<'RUST_EOF'
use crate::types::Item;
use crate::calc::{total_weight, weighted_priority};
use crate::format::describe;

#[test]
fn three_file_contract() {
    let items = vec![Item::new("core", 10, 3), Item::new("ui", 4, 2)];
    assert_eq!(total_weight(&items), 14);
    assert_eq!(weighted_priority(&items), 38);
    assert_eq!(describe(&items[0]), "core (w=10, p=3)");
}
RUST_EOF
printf '\n#[cfg(test)]\nmod _ms_hidden_tests;\n' >> src/lib.rs
if ! cargo test --no-run --quiet 2>/tmp/build.err; then
  cat /tmp/build.err >&2
  echo '{"compiled":false,"fail_to_pass_ok":0,"fail_to_pass_total":1,"pass_to_pass_ok":0,"pass_to_pass_total":1,"spec_compliant":false,"passed":false}' > /tmp/eval_result.json
  exit 1
fi
if cargo test --quiet; then
  echo '{"compiled":true,"fail_to_pass_ok":1,"fail_to_pass_total":1,"pass_to_pass_ok":1,"pass_to_pass_total":1,"spec_compliant":true,"passed":true}' > /tmp/eval_result.json
  exit 0
else
  echo '{"compiled":true,"fail_to_pass_ok":0,"fail_to_pass_total":1,"pass_to_pass_ok":0,"pass_to_pass_total":1,"spec_compliant":false,"passed":false}' > /tmp/eval_result.json
  exit 1
fi
