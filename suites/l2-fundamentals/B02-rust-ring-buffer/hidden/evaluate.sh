#!/bin/sh
set -u
WS="$1"
cd "$WS"

cat > src/_ms_hidden_tests.rs <<'RUST_EOF'
use crate::RingBuffer;
use std::sync::{Arc, atomic::{AtomicUsize, Ordering}};

#[test]
fn ring_invalid_and_wraparound() {
    assert!(RingBuffer::<i32>::with_capacity(0).is_err());
    let mut rb = RingBuffer::with_capacity(3).unwrap();
    assert_eq!(rb.capacity(), 3);
    assert!(rb.is_empty());
    assert_eq!(rb.pop(), None);
    assert_eq!(rb.push(1), Ok(()));
    assert_eq!(rb.push(2), Ok(()));
    assert_eq!(rb.push(3), Ok(()));
    assert!(rb.is_full());
    assert_eq!(rb.push(4), Err(4));
    assert_eq!(rb.peek(), Some(&1));
    assert_eq!(rb.pop(), Some(1));
    assert_eq!(rb.push(4), Ok(()));
    assert_eq!(rb.pop(), Some(2));
    assert_eq!(rb.pop(), Some(3));
    assert_eq!(rb.pop(), Some(4));
    assert!(rb.is_empty());

    // Repeated wraparound stress
    for round in 0..100 {
        assert_eq!(rb.push(round), Ok(()));
        assert_eq!(rb.push(round + 1000), Ok(()));
        assert_eq!(rb.pop(), Some(round));
        assert_eq!(rb.pop(), Some(round + 1000));
    }
    assert!(rb.is_empty());
}

#[test]
fn ring_drops_elements_on_clear_and_drop() {
    struct Track(Arc<AtomicUsize>);
    impl Drop for Track { fn drop(&mut self) { self.0.fetch_add(1, Ordering::SeqCst); } }
    let drops = Arc::new(AtomicUsize::new(0));
    let mut rb = RingBuffer::with_capacity(4).unwrap();
    rb.push(Track(drops.clone())).ok();
    rb.push(Track(drops.clone())).ok();
    rb.clear();
    assert_eq!(drops.load(Ordering::SeqCst), 2);
    assert!(rb.is_empty());
    rb.push(Track(drops.clone())).ok();
    drop(rb);
    assert_eq!(drops.load(Ordering::SeqCst), 3);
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
