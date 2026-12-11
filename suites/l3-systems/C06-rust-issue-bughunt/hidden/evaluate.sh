#!/bin/sh
# Grader for C06-rust-issue-bughunt.
#   /bin/sh /hidden/evaluate.sh /workspace
# Restores build control files and the canonical visible test suite, adds the
# hidden regression tests, runs everything, and requires an explicit
# "test <name> ... ok" line for every expected test (exit status alone is not
# trusted: code under test runs inside the test process).
set -u
H=$(cd "$(dirname "$0")" && pwd)
WS=${1:-/workspace}
cd "$WS" || exit 1

RESULT=/tmp/eval_result.json
LOG=/tmp/ms_c06_test.log
F2P_TOTAL=$(grep -c . "$H/f2p_tests.txt")
P2P_TOTAL=$(grep -c . "$H/p2p_tests.txt")

write_result() {
    # $1 compiled  $2 f2p_ok  $3 p2p_ok  $4 passed
    printf '{"compiled":%s,"fail_to_pass_ok":%s,"fail_to_pass_total":%s,"pass_to_pass_ok":%s,"pass_to_pass_total":%s,"spec_compliant":%s,"passed":%s}\n' \
        "$1" "$2" "$F2P_TOTAL" "$3" "$P2P_TOTAL" "$4" "$4" > "$RESULT"
}

# --- anti-tampering: restore build control and canonical tests -------------
cp "$H/canonical/Cargo.toml" Cargo.toml
rm -rf build.rs .cargo rust-toolchain rust-toolchain.toml Cargo.lock benches examples
rm -rf tests
mkdir -p tests
cp "$H"/canonical/tests/*.rs tests/
cp "$H/ms_hidden.rs" tests/ms_hidden.rs

# --- build ------------------------------------------------------------------
if ! timeout 240 cargo test --offline --no-run >/tmp/ms_c06_build.log 2>&1; then
    tail -n 60 /tmp/ms_c06_build.log >&2
    write_result false 0 0 false
    exit 1
fi

# --- run ----------------------------------------------------------------------
timeout 180 cargo test --offline --no-fail-fast --tests -- --test-threads=8 >"$LOG" 2>&1
STATUS=$?

count_ok() {
    n=0
    while IFS= read -r name; do
        [ -z "$name" ] && continue
        if grep -qxF "test $name ... ok" "$LOG"; then
            n=$((n + 1))
        else
            echo "MISSING/FAILED: $name" >&2
        fi
    done < "$1"
    echo "$n"
}

F2P_OK=$(count_ok "$H/f2p_tests.txt")
P2P_OK=$(count_ok "$H/p2p_tests.txt")

if [ "$STATUS" -eq 0 ] && [ "$F2P_OK" -eq "$F2P_TOTAL" ] && [ "$P2P_OK" -eq "$P2P_TOTAL" ]; then
    write_result true "$F2P_OK" "$P2P_OK" true
    cat "$RESULT"
    exit 0
fi
grep -E "panicked|FAILED|^error" "$LOG" | head -n 40 >&2
write_result true "$F2P_OK" "$P2P_OK" false
cat "$RESULT"
exit 1
