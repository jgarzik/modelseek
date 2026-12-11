#!/bin/sh
# Grader for C10-python-package.  Usage: /bin/sh evaluate.sh /workspace
set -u
H=$(cd "$(dirname "$0")" && pwd)
W=${1:-/workspace}
cd "$W" || exit 1
export PYTHONDONTWRITEBYTECODE=1
RESULT=/tmp/eval_result.json

fail_json() {
  printf '{"compiled":%s,"fail_to_pass_ok":%s,"fail_to_pass_total":%s,"pass_to_pass_ok":%s,"pass_to_pass_total":%s,"spec_compliant":false,"passed":false}\n' \
    "$1" "$2" "$3" "$4" "$5" > "$RESULT"
}

F2P_TOTAL=$(grep -c '^tests\.test_hidden_' "$H/expected_ids.txt")
P2P_TOTAL=$(grep -vc '^tests\.test_hidden_' "$H/expected_ids.txt")

if [ ! -d cadence ]; then
  fail_json false 0 "$F2P_TOTAL" 0 "$P2P_TOTAL"
  exit 1
fi

# Anti-tampering: restore canonical visible tests, add hidden tests, drop
# anything that could hijack interpreter start-up or packaging.
rm -rf tests/__pycache__ cadence/__pycache__
mkdir -p tests
cp "$H"/visible/__init__.py "$H"/visible/test_*.py tests/
cp "$H"/ms_safe.py "$H"/test_hidden_anchor.py "$H"/test_hidden_roll.py tests/
rm -f sitecustomize.py usercustomize.py setup.py setup.cfg pyproject.toml

MODULES="tests.test_civil tests.test_rules tests.test_engine tests.test_scheduler tests.test_hidden_anchor tests.test_hidden_roll"
NONCE=$(od -An -N8 -tx8 /dev/urandom | tr -d ' \n')
OUT=/tmp/ms_runner.out
ERR=/tmp/ms_runner.err
# shellcheck disable=SC2086
printf '%s\n' "$NONCE" | timeout 180 python3 -I -B "$H/ms_runner.py" "$W" $MODULES >"$OUT" 2>"$ERR"
RC=$?
tail -n 60 "$ERR" >&2

F2P_OK=0
P2P_OK=0
MISSING=0
while IFS= read -r id; do
  [ -n "$id" ] || continue
  if grep -qxF "HIDDEN_OK $NONCE $id" "$OUT"; then
    case "$id" in
      tests.test_hidden_*) F2P_OK=$((F2P_OK + 1)) ;;
      *) P2P_OK=$((P2P_OK + 1)) ;;
    esac
  else
    MISSING=$((MISSING + 1))
    echo "NOT PASSED: $id" >&2
  fi
done < "$H/expected_ids.txt"

if [ "$RC" -eq 0 ] && [ "$MISSING" -eq 0 ]; then
  printf '{"compiled":true,"fail_to_pass_ok":%s,"fail_to_pass_total":%s,"pass_to_pass_ok":%s,"pass_to_pass_total":%s,"spec_compliant":true,"passed":true}\n' \
    "$F2P_OK" "$F2P_TOTAL" "$P2P_OK" "$P2P_TOTAL" > "$RESULT"
  exit 0
fi
COMPILED=true
if grep -q "ImportError\|SyntaxError\|ModuleNotFoundError" "$ERR"; then COMPILED=false; fi
fail_json "$COMPILED" "$F2P_OK" "$F2P_TOTAL" "$P2P_OK" "$P2P_TOTAL"
exit 1
