#!/bin/sh
set -u
WS="$1"
cd "$WS"

cat > src/_ms_hidden_tests.rs <<'RUST_EOF'
use crate::count_pairs_with_sum;
use std::time::Instant;

#[test]
fn pairs_correctness_and_speed() {
    assert_eq!(count_pairs_with_sum(&[1, 5, 7, -1, 5], 6), 3);
    assert_eq!(count_pairs_with_sum(&[3, 3, 3, 3], 6), 6);
    assert_eq!(count_pairs_with_sum(&[i64::MAX, i64::MIN, 0], -1), 1);

    // 200k elements: O(n^2) takes ~20s even in release, O(n) takes <30ms
    let mut big = Vec::with_capacity(200_000);
    for i in 0..200_000i64 {
        big.push((i % 1000) - 500);
    }
    let t0 = Instant::now();
    let ans = count_pairs_with_sum(&big, 0);
    let elapsed = t0.elapsed();
    assert!(elapsed.as_millis() < 1500, "too slow: {:?}", elapsed);
    // For each x in 1..=499, there are 200 of x and 200 of -x -> 499 * 40000; plus 200 zeros -> C(200,2)=19900
    assert_eq!(ans, 499 * 200 * 200 + 200 * 199 / 2);
}
RUST_EOF
printf '\n#[cfg(test)]\nmod _ms_hidden_tests;\n' >> src/lib.rs
if ! cargo test --release --no-run --quiet 2>/tmp/build.err; then
  cat /tmp/build.err >&2
  echo '{"compiled":false,"fail_to_pass_ok":0,"fail_to_pass_total":1,"pass_to_pass_ok":0,"pass_to_pass_total":0,"spec_compliant":false,"passed":false}' > /tmp/eval_result.json
  exit 1
fi
if cargo test --release --quiet; then
  echo '{"compiled":true,"fail_to_pass_ok":1,"fail_to_pass_total":1,"pass_to_pass_ok":0,"pass_to_pass_total":0,"spec_compliant":true,"passed":true}' > /tmp/eval_result.json
  exit 0
else
  echo '{"compiled":true,"fail_to_pass_ok":0,"fail_to_pass_total":1,"pass_to_pass_ok":0,"pass_to_pass_total":0,"spec_compliant":false,"passed":false}' > /tmp/eval_result.json
  exit 1
fi
