#!/bin/sh
set -u
cd "$1"
EXPECTED="$(cargo run --quiet | sed -n 's/^DIGEST=//p')"
if [ -n "$EXPECTED" ] && [ -f OUTPUT.txt ] && [ "$(tr -d '[:space:]' < OUTPUT.txt)" = "$EXPECTED" ]; then
  echo '{"compiled":true,"fail_to_pass_ok":1,"fail_to_pass_total":1,"pass_to_pass_ok":0,"pass_to_pass_total":0,"spec_compliant":true,"passed":true}' > /tmp/eval_result.json
  exit 0
fi
echo '{"compiled":true,"fail_to_pass_ok":0,"fail_to_pass_total":1,"pass_to_pass_ok":0,"pass_to_pass_total":0,"spec_compliant":false,"passed":false}' > /tmp/eval_result.json
exit 1
