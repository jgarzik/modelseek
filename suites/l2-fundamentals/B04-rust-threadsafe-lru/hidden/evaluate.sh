#!/bin/sh
set -u
WS="$1"
cd "$WS"

cat > src/_ms_hidden_tests.rs <<'RUST_EOF'
use crate::LruCache;
use std::sync::Arc;
use std::thread;

#[test]
fn lru_eviction_order_and_zero_cap() {
    let zero = LruCache::<i32, i32>::new(0);
    assert_eq!(zero.put(1, 10), None);
    assert_eq!(zero.len(), 0);
    assert_eq!(zero.get(&1), None);

    let c = LruCache::new(2);
    assert_eq!(c.put("a", 1), None);
    assert_eq!(c.put("b", 2), None);
    assert_eq!(c.get(&"a"), Some(1)); // "a" is now MRU, "b" is LRU
    assert_eq!(c.put("c", 3), None);  // evicts "b"
    assert_eq!(c.get(&"b"), None);
    assert_eq!(c.get(&"a"), Some(1));
    assert_eq!(c.put("a", 10), Some(1));
    assert_eq!(c.get(&"a"), Some(10));
    assert_eq!(c.remove(&"c"), Some(3));
    assert_eq!(c.len(), 1);
}

#[test]
fn lru_concurrent_safety() {
    let cache = Arc::new(LruCache::<u32, u32>::new(32));
    let mut handles = Vec::new();
    for tid in 0..8u32 {
        let c = cache.clone();
        handles.push(thread::spawn(move || {
            for i in 0..500u32 {
                let k = (tid * 17 + i) % 64;
                c.put(k, k * 2);
                if let Some(v) = c.get(&k) {
                    assert_eq!(v, k * 2);
                }
                if i % 11 == 0 {
                    let _ = c.remove(&((k + 3) % 64));
                }
            }
        }));
    }
    for h in handles { h.join().unwrap(); }
    assert!(cache.len() <= 32);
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
