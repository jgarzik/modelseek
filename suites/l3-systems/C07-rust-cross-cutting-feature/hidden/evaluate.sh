#!/bin/sh
# Grader for C07-rust-cross-cutting-feature (tuples in the Tern language).
# Usage: /bin/sh evaluate.sh /workspace
set -u
H=$(cd "$(dirname "$0")" && pwd)
cd "$1" || exit 2
RESULT=/tmp/eval_result.json
LOG=/tmp/c07_eval
mkdir -p "$LOG"

F2P_TOTAL=$(grep -c '^ms_hidden ' "$H/expected_tests.txt")
P2P_TOTAL=$(grep -vc '^ms_hidden ' "$H/expected_tests.txt")

write_result() { # compiled f2p_ok p2p_ok passed
    printf '{"compiled":%s,"fail_to_pass_ok":%s,"fail_to_pass_total":%s,"pass_to_pass_ok":%s,"pass_to_pass_total":%s,"spec_compliant":%s,"passed":%s}\n' \
        "$1" "$2" "$F2P_TOTAL" "$3" "$P2P_TOTAL" "$4" "$4" > "$RESULT"
}

# --- anti-tampering: restore build control and canonical visible tests ---
rm -rf build.rs .cargo rust-toolchain rust-toolchain.toml benches examples
cp "$H/canonical/Cargo.toml" Cargo.toml
rm -f Cargo.lock
mkdir -p tests/common
for f in "$H"/canonical/tests/*.rs; do
    cp "$f" "tests/$(basename "$f")"
done
cp "$H/canonical/tests/common/mod.rs" tests/common/mod.rs
cp "$H/ms_hidden.rs" tests/ms_hidden.rs

BINS=$(cut -d' ' -f1 "$H/expected_tests.txt" | sort -u)
TEST_ARGS=""
for b in $BINS; do TEST_ARGS="$TEST_ARGS --test $b"; done

# --- build ---
# shellcheck disable=SC2086
if ! timeout 240 cargo test --no-run $TEST_ARGS > "$LOG/build.log" 2>&1; then
    tail -n 60 "$LOG/build.log" >&2
    write_result false 0 0 false
    exit 1
fi

# --- run each test binary separately and require every expected "ok" line ---
F2P_OK=0
P2P_OK=0
ALL_OK=true
for b in $BINS; do
    out="$LOG/run_$b.log"
    if ! timeout 120 cargo test --test "$b" -- --test-threads=4 > "$out" 2>&1; then
        echo "test binary '$b' failed" >&2
        grep -E '^test .* FAILED|panicked|left:|right:' "$out" | head -n 40 >&2
        ALL_OK=false
    fi
    want=$(grep -c "^$b " "$H/expected_tests.txt")
    if ! grep -q "^test result: ok\. $want passed; 0 failed" "$out"; then
        ALL_OK=false
    fi
    for name in $(grep "^$b " "$H/expected_tests.txt" | cut -d' ' -f2); do
        if grep -q "^test $name \.\.\. ok\$" "$out"; then
            if [ "$b" = ms_hidden ]; then F2P_OK=$((F2P_OK + 1)); else P2P_OK=$((P2P_OK + 1)); fi
        else
            echo "missing ok: $b::$name" >&2
            ALL_OK=false
        fi
    done
done

if [ "$ALL_OK" = true ] && [ "$F2P_OK" -eq "$F2P_TOTAL" ] && [ "$P2P_OK" -eq "$P2P_TOTAL" ]; then
    write_result true "$F2P_OK" "$P2P_OK" true
    exit 0
fi
write_result true "$F2P_OK" "$P2P_OK" false
exit 1
