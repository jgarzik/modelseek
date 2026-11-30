#!/bin/sh
set -u
WS="$1"
cd "$WS"

cat > src/_ms_hidden_tests.rs <<'RUST_EOF'
use crate::Bst;
use std::collections::BTreeSet;

#[test]
fn bst_insert_contains_minmax_dups() {
    let mut t = Bst::new();
    assert!(t.is_empty());
    assert_eq!(t.min(), None);
    assert_eq!(t.max(), None);
    for v in [50, 30, 70, 20, 40, 60, 80] {
        assert!(t.insert(v));
    }
    assert!(!t.insert(30));
    assert_eq!(t.len(), 7);
    assert_eq!(t.min(), Some(&20));
    assert_eq!(t.max(), Some(&80));
    assert!(t.contains(&60));
    assert!(!t.contains(&61));
    assert_eq!(t.in_order(), vec![&20, &30, &40, &50, &60, &70, &80]);
}

#[test]
fn bst_remove_all_cases_and_fuzz() {
    let mut t = Bst::new();
    let mut oracle = BTreeSet::new();
    let mut seed: u64 = 0x1234_5678_9abc_def0;
    for _ in 0..300 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let val = ((seed >> 33) % 60) as i32;
        if (seed & 1) == 0 {
            assert_eq!(t.insert(val), oracle.insert(val));
        } else {
            assert_eq!(t.remove(&val), oracle.remove(&val));
        }
        assert_eq!(t.len(), oracle.len());
        let expected: Vec<i32> = oracle.iter().copied().collect();
        let actual: Vec<i32> = t.in_order().into_iter().copied().collect();
        assert_eq!(actual, expected);
        assert_eq!(t.min(), oracle.first());
        assert_eq!(t.max(), oracle.last());
    }
    for v in oracle.into_iter().collect::<Vec<_>>() {
        assert!(t.remove(&v));
    }
    assert!(t.is_empty());
    assert_eq!(t.len(), 0);
}
RUST_EOF
printf '\n#[cfg(test)]\nmod _ms_hidden_tests;\n' >> src/lib.rs
if ! cargo test --no-run --quiet 2>/tmp/build.err; then
  cat /tmp/build.err >&2
  echo '{"compiled":false,"fail_to_pass_ok":0,"fail_to_pass_total":2,"pass_to_pass_ok":0,"pass_to_pass_total":0,"spec_compliant":false,"passed":false}' > /tmp/eval_result.json
  exit 1
fi
if cargo test --quiet; then
  echo '{"compiled":true,"fail_to_pass_ok":2,"fail_to_pass_total":2,"pass_to_pass_ok":0,"pass_to_pass_total":0,"spec_compliant":true,"passed":true}' > /tmp/eval_result.json
  exit 0
else
  echo '{"compiled":true,"fail_to_pass_ok":0,"fail_to_pass_total":2,"pass_to_pass_ok":0,"pass_to_pass_total":0,"spec_compliant":false,"passed":false}' > /tmp/eval_result.json
  exit 1
fi
