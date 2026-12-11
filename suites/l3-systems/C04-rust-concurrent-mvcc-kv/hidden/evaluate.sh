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
use mvcc_kv::{MvccStore, TxnError};
use std::sync::Arc;
use std::thread;

#[test]
fn snapshot_isolation_ryow_tombstone_scan_and_gc() {
    let store = MvccStore::new();
    {
        let mut t = store.begin();
        t.put("a", "1");
        t.put("b", "2");
        t.put("c", "3");
        t.commit().unwrap();
    }

    // Long-lived snapshot reader started before updates
    let mut reader = store.begin();
    assert_eq!(reader.scan("a", "z"), vec![
        ("a".into(), "1".into()),
        ("b".into(), "2".into()),
        ("c".into(), "3".into()),
    ]);

    // Writer updates "a", deletes "b", adds "d", checks RYOW scan before commit
    let mut writer = store.begin();
    writer.put("a", "10");
    writer.delete("b");
    writer.put("d", "4");
    assert_eq!(writer.get("b"), None);
    assert_eq!(writer.scan("a", "z"), vec![
        ("a".into(), "10".into()),
        ("c".into(), "3".into()),
        ("d".into(), "4".into()),
    ]);
    writer.commit().unwrap();

    // Update "a" again so multiple versions exist
    {
        let mut w2 = store.begin();
        w2.put("a", "100");
        w2.commit().unwrap();
    }

    // GC while `reader` is active MUST NOT break `reader`'s snapshot!
    let _ = store.gc();
    assert_eq!(reader.get("a").as_deref(), Some("1"));
    assert_eq!(reader.get("b").as_deref(), Some("2"));
    assert_eq!(reader.get("d"), None);
    reader.abort();

    // After reader finishes, GC must reclaim superseded versions & old tombstone
    let before = store.version_count();
    let reclaimed = store.gc();
    assert!(reclaimed >= 2, "expected GC to reclaim obsolete versions, reclaimed={reclaimed}");
    assert!(store.version_count() < before);

    let mut check = store.begin();
    assert_eq!(check.scan("a", "z"), vec![
        ("a".into(), "100".into()),
        ("c".into(), "3".into()),
        ("d".into(), "4".into()),
    ]);
}

#[test]
fn first_committer_wins_and_write_skew_prevention() {
    let store = MvccStore::new();
    {
        let mut t = store.begin();
        t.put("x", "100");
        t.put("y", "100");
        t.commit().unwrap();
    }

    // First-committer-wins on overlapping write
    let mut t1 = store.begin();
    let mut t2 = store.begin();
    t1.put("x", "200");
    t2.put("x", "300");
    assert!(t1.commit().is_ok());
    assert!(matches!(t2.commit(), Err(TxnError::WriteConflict)), "expected Err(TxnError::WriteConflict)");

    // Write-skew: both read x & y (sum=300), T3 deducts 250 from x, T4 deducts 250 from y.
    // Under serializable isolation, AT MOST ONE may commit!
    let mut t3 = store.begin();
    let mut t4 = store.begin();
    assert_eq!(t3.get("x").as_deref(), Some("200"));
    assert_eq!(t3.get("y").as_deref(), Some("100"));
    assert_eq!(t4.get("x").as_deref(), Some("200"));
    assert_eq!(t4.get("y").as_deref(), Some("100"));
    t3.put("x", "-50");
    t4.put("y", "-150");
    assert!(t3.commit_serializable().is_ok());
    assert!(matches!(t4.commit_serializable(), Err(TxnError::SerializationConflict)), "expected Err(TxnError::SerializationConflict)");

    // Phantom range write-skew via scan()
    let mut r1 = store.begin();
    let mut r2 = store.begin();
    let _ = r1.scan("p0", "p9");
    let _ = r2.scan("p0", "p9");
    r1.put("p1", "v1");
    r2.put("p2", "v2");
    assert!(r1.commit_serializable().is_ok());
    assert!(matches!(r2.commit_serializable(), Err(TxnError::SerializationConflict)), "expected Err(TxnError::SerializationConflict)");
}

#[test]
fn concurrent_serializable_bank_transfers_preserve_invariant() {
    let store = MvccStore::new();
    let accounts = 8usize;
    {
        let mut t = store.begin();
        for i in 0..accounts {
            t.put(format!("acct_{i:02}"), "1000");
        }
        t.commit().unwrap();
    }

    let mut handles = Vec::new();
    for tid in 0..8usize {
        let s = Arc::clone(&store);
        handles.push(thread::spawn(move || {
            let mut rng = (tid as u64 + 1).wrapping_mul(0x9E3779B97F4A7C15);
            for _ in 0..80 {
                rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                let a = (rng as usize) % accounts;
                let b = ((rng >> 8) as usize) % accounts;
                if a == b { continue; }
                let ka = format!("acct_{a:02}");
                let kb = format!("acct_{b:02}");
                loop {
                    let mut tx = s.begin();
                    let va: i64 = tx.get(&ka).unwrap().parse().unwrap();
                    let vb: i64 = tx.get(&kb).unwrap().parse().unwrap();
                    let amt = 10.min(va);
                    tx.put(&ka, (va - amt).to_string());
                    tx.put(&kb, (vb + amt).to_string());
                    match tx.commit_serializable() {
                        Ok(_) => break,
                        Err(TxnError::SerializationConflict) => continue,
                        Err(e) => panic!("unexpected err {e:?}"),
                    }
                }
            }
        }));
    }
    for h in handles { h.join().unwrap(); }

    let mut verify = store.begin();
    let rows = verify.scan("acct_", "acct_~");
    assert_eq!(rows.len(), accounts);
    let total: i64 = rows.iter().map(|(_, v)| v.parse::<i64>().unwrap()).sum();
    assert_eq!(total, (accounts as i64) * 1000);
}
RUST_EOF

EXPECTED="snapshot_isolation_ryow_tombstone_scan_and_gc first_committer_wins_and_write_skew_prevention concurrent_serializable_bank_transfers_preserve_invariant"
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
