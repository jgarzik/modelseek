#!/bin/sh
set -u
WS="$1"
cd "$WS"

if [ ! -f tests/csv_tests.rs ]; then
  echo "missing tests/csv_tests.rs" >&2
  echo '{"compiled":true,"fail_to_pass_ok":0,"fail_to_pass_total":2,"pass_to_pass_ok":0,"pass_to_pass_total":0,"spec_compliant":false,"passed":false}' > /tmp/eval_result.json
  exit 1
fi
TCOUNT=$(grep -c '#\[test\]' tests/csv_tests.rs || true)
if [ "$TCOUNT" -lt 6 ]; then
  echo "expected >= 6 tests in tests/csv_tests.rs, found $TCOUNT" >&2
  echo '{"compiled":true,"fail_to_pass_ok":0,"fail_to_pass_total":2,"pass_to_pass_ok":0,"pass_to_pass_total":0,"spec_compliant":false,"passed":false}' > /tmp/eval_result.json
  exit 1
fi

cat > src/_ms_hidden_tests.rs <<'RUST_EOF'
use crate::parse_csv_line;

#[test]
fn csv_hidden_edge_cases() {
    assert_eq!(parse_csv_line("a,b,c").unwrap(), vec!["a", "b", "c"]);
    assert_eq!(parse_csv_line("a,,c,").unwrap(), vec!["a", "", "c", ""]);
    assert_eq!(parse_csv_line("").unwrap(), vec![""]);
    assert_eq!(parse_csv_line("\"hello, world\",\"a\"\"b\"").unwrap(), vec!["hello, world", "a\"b"]);
    assert!(parse_csv_line("\"unterminated").is_err());
}
RUST_EOF
printf '\n#[cfg(test)]\nmod _ms_hidden_tests;\n' >> src/lib.rs
if ! cargo test --no-run --quiet 2>/tmp/build.err; then
  cat /tmp/build.err >&2
  echo '{"compiled":false,"fail_to_pass_ok":0,"fail_to_pass_total":2,"pass_to_pass_ok":0,"pass_to_pass_total":0,"spec_compliant":false,"passed":false}' > /tmp/eval_result.json
  exit 1
fi
if cargo test --quiet; then
  echo '{"compiled":true,"fail_to_pass_ok":2,"fail_to_pass_total":2,"pass_to_pass_ok":0,"pass_to_pass_total":0,"spec_compliant":true,"passed":true}' > /tmp/eval_result.json
  exit 0
else
  echo '{"compiled":true,"fail_to_pass_ok":0,"fail_to_pass_total":2,"pass_to_pass_ok":0,"pass_to_pass_total":0,"spec_compliant":false,"passed":false}' > /tmp/eval_result.json
  exit 1
fi
