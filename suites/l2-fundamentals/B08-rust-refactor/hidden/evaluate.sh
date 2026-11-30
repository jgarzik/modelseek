#!/bin/sh
set -u
WS="$1"
cd "$WS"

if ! python3 -c '
import pathlib, re, sys
s = pathlib.Path("src/lib.rs").read_text()
m = re.search(r"pub fn process_ledger[^{]*\{", s)
if not m: sys.exit(1)
i = m.end(); depth = 1; lines = 1
while i < len(s) and depth > 0:
    if s[i] == "{": depth += 1
    elif s[i] == "}": depth -= 1
    elif s[i] == "\n": lines += 1
    i += 1
sys.exit(0 if lines <= 50 else 1)
'; then
  echo "process_ledger still exceeds 50 lines" >&2
  echo '{"compiled":true,"fail_to_pass_ok":0,"fail_to_pass_total":2,"pass_to_pass_ok":0,"pass_to_pass_total":1,"spec_compliant":false,"passed":false}' > /tmp/eval_result.json
  exit 1
fi

cat > src/_ms_hidden_tests.rs <<'RUST_EOF'
use crate::{process_ledger, top_account};

#[test]
fn refactor_behavior_and_top_account() {
    let m = process_ledger("# comment\nDEPOSIT,zoe,50\nDEPOSIT,amy,50\nWITHDRAW,zoe,10\nTRANSFER,amy,bob,10\n").unwrap();
    assert_eq!(m["zoe"], 40);
    assert_eq!(m["amy"], 40);
    assert_eq!(m["bob"], 10);
    assert_eq!(top_account(&m), Some(("amy".to_string(), 40)));
    assert!(process_ledger("WITHDRAW,amy,999").is_err());
    assert!(process_ledger("DEPOSIT,amy,0").is_err());
    assert_eq!(top_account(&std::collections::BTreeMap::new()), None);
}
RUST_EOF
printf '\n#[cfg(test)]\nmod _ms_hidden_tests;\n' >> src/lib.rs
if ! cargo test --no-run --quiet 2>/tmp/build.err; then
  cat /tmp/build.err >&2
  echo '{"compiled":false,"fail_to_pass_ok":0,"fail_to_pass_total":2,"pass_to_pass_ok":0,"pass_to_pass_total":1,"spec_compliant":false,"passed":false}' > /tmp/eval_result.json
  exit 1
fi
if cargo test --quiet; then
  echo '{"compiled":true,"fail_to_pass_ok":2,"fail_to_pass_total":2,"pass_to_pass_ok":1,"pass_to_pass_total":1,"spec_compliant":true,"passed":true}' > /tmp/eval_result.json
  exit 0
else
  echo '{"compiled":true,"fail_to_pass_ok":0,"fail_to_pass_total":2,"pass_to_pass_ok":0,"pass_to_pass_total":1,"spec_compliant":false,"passed":false}' > /tmp/eval_result.json
  exit 1
fi
