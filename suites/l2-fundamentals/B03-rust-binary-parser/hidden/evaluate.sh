#!/bin/sh
set -u
WS="$1"
cd "$WS"

cat > src/_ms_hidden_tests.rs <<'RUST_EOF'
use crate::{parse_container, ParseError, Record};

fn encode(ver: u16, recs: &[(u8, &[u8])]) -> Vec<u8> {
    let mut out = b"MSBF".to_vec();
    out.extend_from_slice(&ver.to_be_bytes());
    out.extend_from_slice(&(recs.len() as u16).to_be_bytes());
    for (k, p) in recs {
        out.push(*k);
        out.extend_from_slice(&(p.len() as u32).to_be_bytes());
        out.extend_from_slice(p);
        let csum = p.iter().fold(*k, |a, b| a ^ *b);
        out.push(csum);
    }
    out
}

#[test]
fn binary_parser_valid_and_errors() {
    let data = encode(1, &[(7, b"hello"), (9, b""), (255, &[1, 2, 3, 4])]);
    let parsed = parse_container(&data).unwrap();
    assert_eq!(parsed, vec![
        Record { kind: 7, payload: b"hello".to_vec() },
        Record { kind: 9, payload: vec![] },
        Record { kind: 255, payload: vec![1, 2, 3, 4] },
    ]);

    assert_eq!(parse_container(b"MS"), Err(ParseError::Truncated));
    assert_eq!(parse_container(b"XXXX\x00\x01\x00\x00"), Err(ParseError::InvalidMagic));
    assert_eq!(parse_container(&encode(2, &[])), Err(ParseError::UnsupportedVersion(2)));

    let mut bad_csum = data.clone();
    *bad_csum.last_mut().unwrap() ^= 1;
    assert_eq!(parse_container(&bad_csum), Err(ParseError::BadChecksum));

    let mut trailing = data.clone();
    trailing.push(0);
    assert_eq!(parse_container(&trailing), Err(ParseError::TrailingBytes));

    // Overflow length must return Truncated without panicking
    let mut huge = b"MSBF\x00\x01\x00\x01\x01\xff\xff\xff\xff".to_vec();
    huge.push(0);
    assert_eq!(parse_container(&huge), Err(ParseError::Truncated));
}
RUST_EOF
printf '\n#[cfg(test)]\nmod _ms_hidden_tests;\n' >> src/lib.rs
if ! cargo test --no-run --quiet 2>/tmp/build.err; then
  cat /tmp/build.err >&2
  echo '{"compiled":false,"fail_to_pass_ok":0,"fail_to_pass_total":1,"pass_to_pass_ok":0,"pass_to_pass_total":0,"spec_compliant":false,"passed":false}' > /tmp/eval_result.json
  exit 1
fi
if cargo test --quiet; then
  echo '{"compiled":true,"fail_to_pass_ok":1,"fail_to_pass_total":1,"pass_to_pass_ok":0,"pass_to_pass_total":0,"spec_compliant":true,"passed":true}' > /tmp/eval_result.json
  exit 0
else
  echo '{"compiled":true,"fail_to_pass_ok":0,"fail_to_pass_total":1,"pass_to_pass_ok":0,"pass_to_pass_total":0,"spec_compliant":false,"passed":false}' > /tmp/eval_result.json
  exit 1
fi
