mod common;

use common::{fnv1a, A_LOG, B_LOG};
use loglens::filter::Filter;
use loglens::synth::{generate, SynthSpec};
use loglens::{run_report, Config, Input};

const HANDCRAFTED: &str = r#"loglens report
input a.log: lines=6 events=4 malformed=1
  malformed line 5: field without '=': "is"
input b.log: lines=4 events=4 malformed=0
events: total=8 duplicates=1 filtered_out=0 used=7
window: 2024-03-05T10:00:00.000Z .. 2024-03-05T10:05:00.000Z
gap_secs: 120

[levels]
TRACE 0
DEBUG 1
INFO 4
WARN 1
ERROR 1
FATAL 0

[hosts]
- 1
web-1 3
web-2 3

[paths] top 4 of 4
/items/:id count=4 errors=0 bytes=310 dur_p50=10 dur_p99=20 dur_max=20
/ count=1 errors=0 bytes=1 dur_p50=1 dur_p99=1 dur_max=1
/cart count=1 errors=1 bytes=50 dur_p50=300 dur_p99=300 dur_max=300
/login count=1 errors=0 bytes=0 dur_p50=0 dur_p99=0 dur_max=0

[sessions]
total=4 peak_concurrent=3 peak_at=2024-03-05T10:05:00.000Z
duration_ms p50=0 p90=210000 p99=210000 max=210000
events p50=1 p90=3 p99=3 max=3
#1 user=ann start=2024-03-05T10:00:00.000Z end=2024-03-05T10:01:00.000Z events=2 errors=1 bytes=150 entry=/items/:id exit=/cart
#2 user=bob start=2024-03-05T10:00:30.000Z end=2024-03-05T10:04:00.000Z events=3 errors=0 bytes=200 entry=/items/:id exit=/login
#3 user=carol start=2024-03-05T10:03:00.500Z end=2024-03-05T10:03:00.500Z events=1 errors=0 bytes=1 entry=/ exit=/
#4 user=ann start=2024-03-05T10:05:00.000Z end=2024-03-05T10:05:00.000Z events=1 errors=0 bytes=10 entry=/items/:id exit=/items/:id

[users] 3
ann sessions=2 events=3 errors=1 bytes=160 active_ms=60000 longest_ms=60000 first=2024-03-05T10:00:00.000Z last=2024-03-05T10:05:00.000Z
bob sessions=1 events=3 errors=0 bytes=200 active_ms=210000 longest_ms=210000 first=2024-03-05T10:00:30.000Z last=2024-03-05T10:04:00.000Z
carol sessions=1 events=1 errors=0 bytes=1 active_ms=0 longest_ms=0 first=2024-03-05T10:03:00.500Z last=2024-03-05T10:03:00.500Z
"#;

fn small_inputs() -> Vec<Input<'static>> {
    vec![
        Input {
            name: "a.log",
            text: A_LOG,
        },
        Input {
            name: "b.log",
            text: B_LOG,
        },
    ]
}

#[test]
fn handcrafted_report_is_exact() {
    let cfg = Config {
        gap_secs: 120,
        list_sessions: true,
        ..Config::default()
    };
    let out = run_report(&small_inputs(), &cfg).unwrap();
    assert_eq!(out, HANDCRAFTED);
}

#[test]
fn filters_drop_events_before_sessionization() {
    let cfg = Config {
        gap_secs: 120,
        show_users: true,
        filters: vec![
            Filter::parse("user!=ann").unwrap(),
            Filter::parse("level<=info").unwrap(),
        ],
        ..Config::default()
    };
    let out = run_report(&small_inputs(), &cfg).unwrap();
    assert!(
        out.contains("events: total=8 duplicates=1 filtered_out=4 used=3\n"),
        "{out}"
    );
    assert!(
        out.contains("total=3 peak_concurrent=2 peak_at=2024-03-05T10:04:00.000Z\n"),
        "{out}"
    );
    assert!(
        out.contains("\n[users] 2\nbob sessions=2 events=2 "),
        "{out}"
    );
    assert!(!out.contains("\nann "), "{out}");
}

#[test]
fn empty_input() {
    let out = run_report(
        &[Input {
            name: "e.log",
            text: "",
        }],
        &Config::default(),
    )
    .unwrap();
    assert!(out.contains("window: -\n"));
    assert!(out.contains("total=0 peak_concurrent=0 peak_at=-\n"));
    assert!(out.ends_with("[users] 0\n"));
}

/// Pins the full report for a generated data set: any change to the output
/// bytes changes the hash.
#[test]
fn generated_report_checksum() {
    let files = generate(&SynthSpec {
        lines: 6_000,
        users: 900,
        files: 3,
        seed: 3,
    });
    let inputs: Vec<Input<'_>> = files
        .iter()
        .map(|(n, t)| Input { name: n, text: t })
        .collect();
    let out = run_report(&inputs, &Config::default()).unwrap();
    assert_eq!((out.len(), fnv1a(out.as_bytes())), (GEN_LEN, GEN_HASH));
}

const GEN_LEN: usize = 131537;
const GEN_HASH: u64 = 11022984858732904885;
