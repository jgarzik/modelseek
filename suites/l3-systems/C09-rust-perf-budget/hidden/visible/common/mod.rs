#![allow(dead_code)]

use loglens::parse::{parse_line, Event, LineOutcome, Symbols};

/// FNV-1a 64-bit, used to pin large reports without storing them.
pub fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

pub const A_LOG: &str = r#"# edge log
2024-03-05T10:00:00Z user=ann host=web-1 req=a1 level=INFO method=GET path=/items/1 status=200 dur_ms=10 bytes=100
2024-03-05T10:00:30Z user=bob host=web-1 req=b1 level=INFO method=GET path=/items/2?x=1 status=200 dur_ms=20 bytes=200
2024-03-05T10:01:00Z user=ann host=web-2 req=a2 level=ERROR method=POST path=/cart status=500 dur_ms=300 bytes=50 msg="boom \"x\""
this is not a record
2024-03-05T10:05:00Z user=ann host=web-1 req=a3 level=INFO path=/items/3 status=200 dur_ms=15 bytes=10
"#;

pub const B_LOG: &str = "\
2024-03-05T10:00:30Z user=carol host=edge req=b1 level=INFO path=/edge status=200
2024-03-05T10:02:00+00:00 user=bob host=web-2 req=b2 level=WARN method=GET path=/items/9 status=404 dur_ms=5 bytes=0
2024-03-05T10:03:00.500Z user=carol host=web-2 level=DEBUG path=/ status=200 dur_ms=1 bytes=1
2024-03-05T10:04:00Z user=bob level=info path=/login status=200
";

/// Parses `user@HH:MM:SS` shorthands (all on 2024-03-05) into events.
pub fn events(specs: &[&str], syms: &mut Symbols) -> Vec<Event> {
    specs
        .iter()
        .enumerate()
        .map(|(i, spec)| {
            let (user, hms) = spec.split_once('@').unwrap();
            let line = format!("2024-03-05T{hms}Z user={user} level=INFO path=/p");
            match parse_line(&line, 0, i as u32 + 1, syms) {
                LineOutcome::Event(e) => *e,
                other => panic!("{other:?}"),
            }
        })
        .collect()
}
