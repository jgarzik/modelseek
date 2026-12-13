#!/bin/sh
# Grader for C09-rust-perf-budget (loglens performance fix under a budget).
#   /bin/sh /hidden/evaluate.sh /workspace
set -u
H=$(cd "$(dirname "$0")" && pwd)
cd "$1" || exit 2
RES=/tmp/eval_result.json

F2P_NAMES="hidden_perf_large_input_within_budget"
P2P_NAMES="handcrafted_report_is_exact filters_drop_events_before_sessionization empty_input
generated_report_checksum gap_boundary_is_inclusive idle_sessions_close_before_the_peak_is_counted
open_count_tracks_expiry simultaneous_events_share_a_session cli_report_matches_library
cli_usage_error_exit_code cli_gen_is_deterministic hidden_checksum_default
hidden_checksum_short_gap_with_sessions hidden_checksum_level_filter
hidden_checksum_user_and_path_filter hidden_checksum_zero_gap_no_users hidden_checksum_huge_gap
hidden_interner_api hidden_open_count_and_reopen hidden_user_summaries_skip_users_without_sessions"
F2P_TOTAL=$(echo $F2P_NAMES | wc -w)
P2P_TOTAL=$(echo $P2P_NAMES | wc -w)

result() { # compiled f2p_ok p2p_ok passed
  printf '{"compiled":%s,"fail_to_pass_ok":%s,"fail_to_pass_total":%s,"pass_to_pass_ok":%s,"pass_to_pass_total":%s,"spec_compliant":%s,"passed":%s}\n' \
    "$1" "$2" "$F2P_TOTAL" "$3" "$P2P_TOTAL" "$4" "$4" > "$RES"
  cat "$RES"
}

# --- anti-tampering: restore build control and canonical tests ----------------
cp "$H/Cargo.toml" Cargo.toml
rm -rf build.rs .cargo rust-toolchain rust-toolchain.toml Cargo.lock benches examples tests
mkdir -p tests/common tests/ms_hidden_support
cp "$H/visible/report.rs" "$H/visible/sessions.rs" "$H/visible/cli.rs" tests/
cp "$H/visible/common/mod.rs" tests/common/mod.rs
cp "$H/ms_hidden.rs" tests/ms_hidden.rs
cp "$H/ms_hidden_support/synth.rs" tests/ms_hidden_support/synth.rs

LOG=/tmp/ms_eval_debug.log
PLOG=/tmp/ms_eval_perf.log
: > "$LOG"
: > "$PLOG"
rm -f /tmp/ms_perf_elapsed.txt

# --- correctness (debug build) ------------------------------------------------
if ! timeout 240 cargo test --tests --no-run > /tmp/ms_build.log 2>&1; then
  tail -n 60 /tmp/ms_build.log >&2
  result false 0 0 false
  exit 1
fi
timeout 150 cargo test --no-fail-fast --test report --test sessions --test cli --test ms_hidden > "$LOG" 2>&1
DEBUG_RC=$?

# --- performance (release build) ----------------------------------------------
timeout 200 cargo test --release --test ms_hidden hidden_perf_large_input_within_budget \
  -- --exact --test-threads=1 > "$PLOG" 2>&1
PERF_RC=$?

count_ok() { # file names...
  f=$1; shift; n=0
  for t in "$@"; do
    if grep -qx "test $t \.\.\. ok" "$f"; then n=$((n + 1)); else echo "MISSING/FAILED: $t" >&2; fi
  done
  echo $n
}

P2P_OK=$(count_ok "$LOG" $P2P_NAMES)
F2P_OK=$(count_ok "$PLOG" $F2P_NAMES)
cat /tmp/ms_perf_elapsed.txt >&2 2>/dev/null
grep -E 'budget|panicked' "$PLOG" >&2

if [ "$DEBUG_RC" -eq 0 ] && [ "$PERF_RC" -eq 0 ] \
   && [ "$P2P_OK" -eq "$P2P_TOTAL" ] && [ "$F2P_OK" -eq "$F2P_TOTAL" ]; then
  result true "$F2P_OK" "$P2P_OK" true
  exit 0
fi
grep -E '^test .*(FAILED|ignored)|panicked|left:|right:' "$LOG" | head -n 40 >&2
result true "$F2P_OK" "$P2P_OK" false
exit 1
