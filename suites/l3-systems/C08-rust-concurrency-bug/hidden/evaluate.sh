#!/bin/sh
# Grader for C08-rust-concurrency-bug.
# Usage: /bin/sh /hidden/evaluate.sh /workspace
set -u
H=$(cd "$(dirname "$0")" && pwd)
cd "$1" || exit 2
RES=/tmp/eval_result.json
LOG=${TMPDIR:-/tmp}/c08_eval
mkdir -p "$LOG"

F2P="stress_dependents_of_finishing_jobs stress_failure_propagation stress_on_done_races_with_completion stress_cancellation_while_submitting"
P2P_HIDDEN="jobs_execute_in_parallel reentrant_bodies_under_load stress_reentrant_callbacks_submit_dependents"
P2P_VISIBLE="single_job_succeeds chain_passes_outputs_in_order diamond_runs_join_after_both_branches dependency_already_finished_at_submit failure_skips_dependents_transitively retries_then_succeeds retries_exhausted_reports_last_error panic_is_captured_as_failure cancel_pending_job_skips_dependents cancel_running_job_is_cooperative priorities_order_queued_jobs priority_is_inherited_by_queued_dependency on_done_before_and_after_completion nested_submit_and_wait_from_job_body callbacks_may_reenter_scheduler errors_for_bad_input shutdown_cancels_unstarted_jobs events_are_reported_in_order many_independent_jobs_with_several_producers"

count() { set -- $1; echo $#; }
F2P_TOTAL=$(count "$F2P")
P2P_TOTAL=$(( $(count "$P2P_HIDDEN") + $(count "$P2P_VISIBLE") ))

write() { # compiled f2p_ok p2p_ok passed
  printf '{"compiled":%s,"fail_to_pass_ok":%s,"fail_to_pass_total":%s,"pass_to_pass_ok":%s,"pass_to_pass_total":%s,"spec_compliant":%s,"passed":%s}\n' \
    "$1" "$2" "$F2P_TOTAL" "$3" "$P2P_TOTAL" "$4" "$4" > "$RES"
  cat "$RES"
}

# --- anti-tampering: restore build control and canonical tests ---
cp "$H/Cargo.toml" Cargo.toml
rm -rf build.rs .cargo rust-toolchain rust-toolchain.toml Cargo.lock examples benches tests
mkdir -p tests
cp "$H/scheduler.rs" tests/scheduler.rs
cp "$H/ms_hidden.rs" tests/ms_hidden.rs

if ! timeout 300 cargo test --no-run --tests >"$LOG/build.log" 2>&1; then
  tail -50 "$LOG/build.log" >&2
  write false 0 0 false
  exit 1
fi

timeout 60 cargo test --test scheduler -- --test-threads=4 >"$LOG/visible.log" 2>&1
timeout 120 cargo test --test ms_hidden -- --test-threads=1 >"$LOG/hidden.log" 2>&1

ok_in() { # name logfile -> 0 if "test name ... ok" present
  grep -qx "test $1 \.\.\. ok" "$2"
}

f2p_ok=0
for t in $F2P; do
  if ok_in "$t" "$LOG/hidden.log"; then f2p_ok=$((f2p_ok + 1)); else echo "FAIL (hidden): $t" >&2; fi
done
p2p_ok=0
for t in $P2P_HIDDEN; do
  if ok_in "$t" "$LOG/hidden.log"; then p2p_ok=$((p2p_ok + 1)); else echo "FAIL (hidden): $t" >&2; fi
done
for t in $P2P_VISIBLE; do
  if ok_in "$t" "$LOG/visible.log"; then p2p_ok=$((p2p_ok + 1)); else echo "FAIL (visible): $t" >&2; fi
done

if [ "$f2p_ok" -eq "$F2P_TOTAL" ] && [ "$p2p_ok" -eq "$P2P_TOTAL" ]; then
  write true "$f2p_ok" "$p2p_ok" true
  exit 0
fi
grep -E "panicked|WATCHDOG|never" "$LOG/hidden.log" | head -20 >&2
write true "$f2p_ok" "$p2p_ok" false
exit 1
