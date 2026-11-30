#!/bin/sh
set -u
WS="$1"
cd "$WS"

cat > src/_ms_hidden_tests.rs <<'RUST_EOF'
use crate::{total_allocation_bytes, remaining_budget, saturating_scale};

#[test]
fn overflow_guards() {
    assert_eq!(total_allocation_bytes(10, 4096, 64), Some(41024));
    assert_eq!(total_allocation_bytes(u64::MAX, 2, 0), None);
    assert_eq!(total_allocation_bytes(u64::MAX, 1, 1), None);

    assert_eq!(remaining_budget(100, &[30, 40]), Some(30));
    assert_eq!(remaining_budget(100, &[u64::MAX, 5]), None);
    assert_eq!(remaining_budget(10, &[11]), None);

    assert_eq!(saturating_scale(u64::MAX, 1, 0), None);
    assert_eq!(saturating_scale(u64::MAX, 2, 2), Some(u64::MAX));
    assert_eq!(saturating_scale(u64::MAX, 4, 2), Some(u64::MAX));
    assert_eq!(saturating_scale(1_000_000_000_000, 3, 4), Some(750_000_000_000));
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
