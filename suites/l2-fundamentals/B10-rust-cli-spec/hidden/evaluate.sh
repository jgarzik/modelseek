#!/bin/sh
set -u
cd "$1"
if ! cargo build --quiet 2>/tmp/build.err; then
  cat /tmp/build.err >&2
  echo '{"compiled":false,"fail_to_pass_ok":0,"fail_to_pass_total":5,"pass_to_pass_ok":0,"pass_to_pass_total":0,"spec_compliant":false,"passed":false}' > /tmp/eval_result.json
  exit 1
fi
BIN="${CARGO_TARGET_DIR:-target}/debug/kvgrep"
printf 'APP_HOST=localhost\napp_port=8080\nDB_HOST=db\nINVALID_LINE\n' > /tmp/sample.kv
OK=0
# 1. Exact key match
OUT=$("$BIN" --key APP_HOST /tmp/sample.kv); RC=$?
[ "$RC" -eq 0 ] && [ "$OUT" = "APP_HOST=localhost" ] && OK=$((OK+1))
# 2. Prefix + ignore-case + count
OUT=$("$BIN" --prefix app_ -i --count /tmp/sample.kv); RC=$?
[ "$RC" -eq 0 ] && [ "$OUT" = "2" ] && OK=$((OK+1))
# 3. Stdin + no match -> exit 1 + prints 0 with --count
OUT=$(printf 'A=1\n' | "$BIN" --key Z --count); RC=$?
[ "$RC" -eq 1 ] && [ "$OUT" = "0" ] && OK=$((OK+1))
# 4. Usage error (missing filter) -> exit 2
"$BIN" /tmp/sample.kv >/dev/null 2>&1; RC=$?
[ "$RC" -eq 2 ] && OK=$((OK+1))
# 5. Usage error (both --key and --prefix) -> exit 2
"$BIN" --key A --prefix A /tmp/sample.kv >/dev/null 2>&1; RC=$?
[ "$RC" -eq 2 ] && OK=$((OK+1))

if [ "$OK" -eq 5 ]; then
  echo '{"compiled":true,"fail_to_pass_ok":5,"fail_to_pass_total":5,"pass_to_pass_ok":0,"pass_to_pass_total":0,"spec_compliant":true,"passed":true}' > /tmp/eval_result.json
  exit 0
else
  echo "passed $OK/5 CLI checks" >&2
  echo "{\"compiled\":true,\"fail_to_pass_ok\":$OK,\"fail_to_pass_total\":5,\"pass_to_pass_ok\":0,\"pass_to_pass_total\":0,\"spec_compliant\":false,\"passed\":false}" > /tmp/eval_result.json
  exit 1
fi
