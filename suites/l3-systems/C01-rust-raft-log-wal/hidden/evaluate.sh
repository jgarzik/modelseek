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
use raft_wal::{Entry, LogError, RaftLog};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

fn mk_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let d = std::env::temp_dir().join(format!("ms_c01_{tag}_{nanos}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn segmented_rotation_torn_tail_and_nonfinal_corruption() {
    let dir = mk_dir("torn");
    {
        let mut log = RaftLog::open(&dir, 128).unwrap();
        for i in 1..=20u64 {
            assert_eq!(log.append(1 + i / 5, vec![i as u8; 40]).unwrap(), i);
        }
        assert!(log.segment_count() >= 5, "expected multiple WAL segments");
    }
    // Append garbage torn tail to the LAST segment
    let mut segs: Vec<PathBuf> = fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).collect();
    segs.sort();
    {
        let mut f = OpenOptions::new().append(true).open(segs.last().unwrap()).unwrap();
        f.write_all(b"RWAL\x01\xff\xff\xff\x7fpartial_junk").unwrap();
    }
    {
        let mut log = RaftLog::open(&dir, 128).unwrap();
        assert_eq!(log.last_index(), 20);
        assert_eq!(log.get(20).unwrap().data, vec![20u8; 40]);
        assert_eq!(log.append(5, b"after_recovery".to_vec()).unwrap(), 21);
    }
    {
        let log = RaftLog::open(&dir, 128).unwrap();
        assert_eq!(log.last_index(), 21);
        assert_eq!(log.get(21).unwrap().data, b"after_recovery");
    }
    // Corrupt an earlier non-final segment -> MUST fail open
    {
        let mut bytes = fs::read(&segs[0]).unwrap();
        bytes[10] ^= 0xFF;
        fs::write(&segs[0], bytes).unwrap();
    }
    assert!(RaftLog::open(&dir, 128).is_err());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn append_batch_conflict_truncation_and_compaction_prunes_segments() {
    let dir = mk_dir("compact");
    let mut log = RaftLog::open(&dir, 160).unwrap();
    for i in 1..=15u64 {
        log.append(1, format!("v1-{i}").into_bytes()).unwrap();
    }
    let segs_before = log.segment_count();
    assert!(segs_before >= 3);

    // Matching overlap should NOT truncate later entries!
    log.append_batch(&[
        Entry { index: 5, term: 1, data: b"v1-5".to_vec() },
        Entry { index: 6, term: 1, data: b"v1-6".to_vec() },
    ]).unwrap();
    assert_eq!(log.last_index(), 15);

    // Conflicting term at index 10 must truncate 10..=15 and append 10..=12
    log.append_batch(&[
        Entry { index: 9, term: 1, data: b"v1-9".to_vec() },
        Entry { index: 10, term: 2, data: b"v2-10".to_vec() },
        Entry { index: 11, term: 2, data: b"v2-11".to_vec() },
        Entry { index: 12, term: 2, data: b"v2-12".to_vec() },
    ]).unwrap();
    assert_eq!(log.last_index(), 12);
    assert_eq!(log.last_term(), 2);
    assert!(matches!(log.compact_through(10, 1), Err(LogError::TermMismatch)));

    // Compact through 10 (term 2) and verify old segments pruned + survives reopen
    log.compact_through(10, 2).unwrap();
    assert_eq!(log.snapshot_index(), 10);
    assert_eq!(log.snapshot_term(), 2);
    assert_eq!(log.first_index(), 11);
    assert!(log.get(10).is_none());
    assert_eq!(log.term_at(10), Some(2));
    assert!(log.segment_count() < segs_before, "expected obsolete segments pruned");
    drop(log);

    let mut log2 = RaftLog::open(&dir, 160).unwrap();
    assert_eq!(log2.snapshot_index(), 10);
    assert_eq!(log2.snapshot_term(), 2);
    assert_eq!(log2.last_index(), 12);
    assert_eq!(log2.get(11).unwrap().data, b"v2-11");
    assert_eq!(log2.get(12).unwrap().data, b"v2-12");

    // Slice byte limit always returns at least 1 entry even if oversized
    let s = log2.slice(11, 2);
    assert_eq!(s.len(), 1);
    assert_eq!(s[0].index, 11);

    // Compact past last_index (InstallSnapshot)
    log2.compact_through(50, 7).unwrap();
    assert_eq!(log2.last_index(), 50);
    assert_eq!(log2.last_term(), 7);
    assert_eq!(log2.append(7, b"post-snap".to_vec()).unwrap(), 51);
    drop(log2);

    let log3 = RaftLog::open(&dir, 160).unwrap();
    assert_eq!(log3.snapshot_index(), 50);
    assert_eq!(log3.snapshot_term(), 7);
    assert_eq!(log3.last_index(), 51);
    assert_eq!(log3.get(51).unwrap().data, b"post-snap");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn deterministic_state_machine_oracle_200_ops() {
    let dir = mk_dir("oracle");
    let mut log = RaftLog::open(&dir, 256).unwrap();
    let mut ref_entries: Vec<Entry> = Vec::new();
    let mut ref_snap_idx = 0u64;
    let mut ref_snap_term = 0u64;
    let mut rng: u64 = 0x1234_5678_9ABC_DEF0;
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let mut cur_term = 1u64;

    for step in 0..200u64 {
        let op = next_u64() % 10;
        if op < 5 {
            if next_u64() % 7 == 0 { cur_term += 1; }
            let len = (next_u64() % 64) as usize;
            let data = vec![(step & 0xff) as u8; len];
            let idx = log.append(cur_term, data.clone()).unwrap();
            let exp_idx = ref_entries.last().map(|e| e.index).unwrap_or(ref_snap_idx) + 1;
            assert_eq!(idx, exp_idx);
            ref_entries.push(Entry { index: idx, term: cur_term, data });
        } else if op < 7 && !ref_entries.is_empty() {
            let cut = ref_snap_idx + (next_u64() % (ref_entries.len() as u64 + 1));
            log.truncate_after(cut).unwrap();
            ref_entries.retain(|e| e.index <= cut);
        } else if op == 7 && !ref_entries.is_empty() {
            let k = (next_u64() as usize) % ref_entries.len();
            let target = ref_entries[k].clone();
            log.compact_through(target.index, target.term).unwrap();
            ref_snap_idx = target.index;
            ref_snap_term = target.term;
            ref_entries.retain(|e| e.index > ref_snap_idx);
        } else if op == 8 {
            // Reopen and verify exact match
            drop(log);
            log = RaftLog::open(&dir, 256).unwrap();
        } else {
            // Batch conflict replace
            let last = ref_entries.last().map(|e| e.index).unwrap_or(ref_snap_idx);
            let base = if last > ref_snap_idx {
                ref_snap_idx + 1 + (next_u64() % (last - ref_snap_idx))
            } else {
                ref_snap_idx + 1
            };
            cur_term += 1;
            let batch = vec![
                Entry { index: base, term: cur_term, data: b"b0".to_vec() },
                Entry { index: base + 1, term: cur_term, data: b"b1".to_vec() },
            ];
            log.append_batch(&batch).unwrap();
            ref_entries.retain(|e| e.index < base);
            ref_entries.extend(batch);
        }

        assert_eq!(log.snapshot_index(), ref_snap_idx);
        assert_eq!(log.snapshot_term(), ref_snap_term);
        let exp_last = ref_entries.last().map(|e| e.index).unwrap_or(ref_snap_idx);
        assert_eq!(log.last_index(), exp_last);
        for e in &ref_entries {
            // Compare fields (std types), never the candidate's Entry PartialEq.
            let g = log.get(e.index).expect("entry must exist");
            assert_eq!(g.index, e.index);
            assert_eq!(g.term, e.term);
            assert_eq!(g.data, e.data);
            assert_eq!(log.term_at(e.index), Some(e.term));
        }
    }
    let _ = fs::remove_dir_all(&dir);
}
RUST_EOF

EXPECTED="segmented_rotation_torn_tail_and_nonfinal_corruption append_batch_conflict_truncation_and_compaction_prunes_segments deterministic_state_machine_oracle_200_ops"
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
