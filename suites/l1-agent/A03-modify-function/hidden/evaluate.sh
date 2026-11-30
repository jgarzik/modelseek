#!/bin/sh
set -u
WS="$1"
cd "$WS"
cat > src/_ms_hidden_tests.rs <<'RUST_EOF'
use crate::{clamp_score, double_score};
#[test]
fn clamp_bounds() {
    assert_eq!(clamp_score(-50), 0);
    assert_eq!(clamp_score(0), 0);
    assert_eq!(clamp_score(42), 42);
    assert_eq!(clamp_score(100), 100);
    assert_eq!(clamp_score(250), 100);
    assert_eq!(double_score(5), 10);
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
