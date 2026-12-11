// Grader-owned hidden tests for C09 (loglens performance under a budget).
// Uses only the public API of the `loglens` crate and a frozen copy of the
// data generator, so changes to src/synth.rs cannot affect the inputs.

#[path = "ms_hidden_support/synth.rs"]
#[allow(dead_code)]
mod frozen_synth;

use frozen_synth::{generate, SynthSpec};
use loglens::filter::Filter;
use loglens::intern::{Interner, Sym};
use loglens::parse::{parse_line, Event, LineOutcome, Symbols};
use loglens::session::{sessionize, Sessionizer};
use loglens::summary::{summarize_user, user_summaries};
use loglens::{run_report, Config, Input};
use std::sync::mpsc;
use std::time::{Duration, Instant};

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn report_for(spec: SynthSpec, cfg: &Config) -> String {
    let files = generate(&spec);
    let inputs: Vec<Input<'_>> = files.iter().map(|(n, t)| Input { name: n, text: t }).collect();
    run_report(&inputs, cfg).unwrap()
}

fn sig(s: &str) -> (usize, u64) {
    (s.len(), fnv1a(s.as_bytes()))
}

fn filters(exprs: &[&str]) -> Vec<Filter> {
    exprs.iter().map(|e| Filter::parse(e).unwrap()).collect()
}

fn ev_list(specs: &[&str], syms: &mut Symbols) -> Vec<Event> {
    specs
        .iter()
        .enumerate()
        .map(|(i, spec)| {
            let (user, hms) = spec.split_once('@').unwrap();
            let line = format!("2024-03-05T{hms}Z user={user} level=INFO path=/p/{i} bytes={i}");
            match parse_line(&line, 0, i as u32 + 1, syms) {
                LineOutcome::Event(e) => *e,
                other => panic!("{other:?}"),
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Byte-identical output (signatures recorded from the original implementation)

#[test]
fn hidden_checksum_default() {
    let out = report_for(SynthSpec { lines: 20_000, users: 4_000, files: 3, seed: 11 }, &Config::default());
    assert_eq!(sig(&out), (528936, 15890125297061689642));
}

#[test]
fn hidden_checksum_short_gap_with_sessions() {
    let cfg = Config { gap_secs: 240, list_sessions: true, ..Config::default() };
    let out = report_for(SynthSpec { lines: 20_000, users: 2_500, files: 4, seed: 12 }, &cfg);
    assert_eq!(sig(&out), (1541938, 11538287930200721819));
}

#[test]
fn hidden_checksum_level_filter() {
    let cfg = Config {
        gap_secs: 900,
        list_sessions: true,
        filters: filters(&["level>=WARN"]),
        ..Config::default()
    };
    let out = report_for(SynthSpec { lines: 15_000, users: 3_000, files: 2, seed: 13 }, &cfg);
    assert_eq!(sig(&out), (269285, 16658435743907163909));
}

#[test]
fn hidden_checksum_user_and_path_filter() {
    let cfg = Config {
        top_paths: 25,
        filters: filters(&["user~user-0001", "path!~static"]),
        ..Config::default()
    };
    let out = report_for(SynthSpec { lines: 20_000, users: 30_000, files: 3, seed: 14 }, &cfg);
    assert_eq!(sig(&out), (36482, 16968368506236737914));
}

#[test]
fn hidden_checksum_zero_gap_no_users() {
    let cfg = Config { gap_secs: 0, list_sessions: true, show_users: false, ..Config::default() };
    let out = report_for(SynthSpec { lines: 12_000, users: 500, files: 1, seed: 15 }, &cfg);
    assert_eq!(sig(&out), (1778721, 16825516092279427218));
}

#[test]
fn hidden_checksum_huge_gap() {
    let cfg = Config { gap_secs: 100_000, list_sessions: true, ..Config::default() };
    let out = report_for(SynthSpec { lines: 12_000, users: 6_000, files: 5, seed: 16 }, &cfg);
    assert_eq!(sig(&out), (1060136, 12417501098593642833));
}

// ---------------------------------------------------------------------------
// Public API behaviour that must be preserved

#[test]
fn hidden_interner_api() {
    let mut i = Interner::new();
    let names = ["user-0000003", "user-0000001", "user-0000002", "user-0000001", "host"];
    let syms: Vec<Sym> = names.iter().map(|n| i.intern(n)).collect();
    // Compare via the public u32 field, never the candidate's Sym PartialEq.
    let raw: Vec<u32> = syms.iter().map(|s| s.0).collect();
    assert_eq!(raw, [0, 1, 2, 1, 3]);
    assert_eq!(i.len(), 4);
    assert!(!i.is_empty());
    assert_eq!(i.lookup("user-0000002").map(|s| s.0), Some(2));
    assert!(i.lookup("user-0000004").is_none());
    assert_eq!(i.resolve(Sym(0)), "user-0000003");
    let sorted: Vec<&str> = i.sorted_symbols().into_iter().map(|s| i.resolve(s)).collect();
    assert_eq!(sorted, ["host", "user-0000001", "user-0000002", "user-0000003"]);
}

#[test]
fn hidden_open_count_and_reopen() {
    let mut syms = Symbols::default();
    let evs = ev_list(
        &[
            "a@10:00:00", "b@10:00:20", "c@10:00:40", "a@10:01:00", "d@10:01:20.001",
            "b@10:01:20.002", "a@10:02:00", "a@10:03:00.001", "e@10:03:00.001", "c@10:09:00",
        ],
        &mut syms,
    );
    let mut s = Sessionizer::new(60_000);
    let mut counts = Vec::new();
    for e in &evs {
        s.observe(e);
        counts.push(s.open_count());
    }
    assert_eq!(counts, [1, 2, 3, 3, 3, 4, 3, 1, 2, 1]);
    let log = s.finish();
    let shape: Vec<(u32, &str, u32)> = log
        .sessions
        .iter()
        .map(|x| (x.id, syms.users.resolve(x.user), x.events))
        .collect();
    assert_eq!(
        shape,
        [(1, "a", 3), (2, "b", 1), (3, "c", 1), (4, "d", 1), (5, "b", 1), (6, "a", 1), (7, "e", 1), (8, "c", 1)]
    );
    assert_eq!(log.peak_concurrent, 4);
    assert_eq!(log.peak_at, evs.get(5).map(|e| e.ts));
}

#[test]
fn hidden_user_summaries_skip_users_without_sessions() {
    let mut syms = Symbols::default();
    let evs = ev_list(&["zed@10:00:00", "amy@10:00:05", "bo@10:00:07", "zed@10:00:09", "amy@10:30:06"], &mut syms);
    // Sessionize only part of the stream so `bo` is interned but sessionless.
    let kept: Vec<&Event> = evs.iter().filter(|e| syms.users.resolve(e.user) != "bo").collect();
    let log = sessionize(kept, 1_800_000);
    let users = user_summaries(&log, &syms.users);
    let rows: Vec<(&str, usize, u64, i64, i64)> = users
        .iter()
        .map(|u| (u.name.as_str(), u.sessions, u.events, u.active_ms, u.longest_ms))
        .collect();
    assert_eq!(rows, [("amy", 2, 2, 0, 0), ("zed", 1, 2, 9_000, 9_000)]);
    let zed = summarize_user("zed", &log, &syms.users);
    // Field-by-field (std types), never the candidate's UserSummary PartialEq.
    let fields = |u: &loglens::summary::UserSummary| {
        (u.name.clone(), u.sessions, u.events, u.errors, u.bytes, u.active_ms, u.longest_ms, u.first, u.last)
    };
    assert_eq!(fields(&zed), fields(&users[1]));
    let bo = summarize_user("bo", &log, &syms.users);
    assert_eq!((bo.sessions, bo.events, bo.bytes), (0, 0, 0));
    assert_eq!((users[0].bytes, users[1].bytes), (1 + 4, 3));
}

// ---------------------------------------------------------------------------
// Performance budget (release build only)

const PERF_SPEC: SynthSpec = SynthSpec { lines: 400_000, users: 100_000, files: 3, seed: 2024 };
const PERF_BUDGET: Duration = Duration::from_millis(4000);
const PERF_SIG: (usize, u64) = (12145559, 3641757084778919991);

#[test]
#[cfg_attr(debug_assertions, ignore)]
fn hidden_perf_large_input_within_budget() {
    let files = generate(&PERF_SPEC);
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let inputs: Vec<Input<'_>> = files.iter().map(|(n, t)| Input { name: n, text: t }).collect();
        let start = Instant::now();
        let out = run_report(&inputs, &Config::default()).unwrap();
        let elapsed = start.elapsed();
        let _ = tx.send((elapsed, sig(&out)));
    });
    match rx.recv_timeout(PERF_BUDGET) {
        Ok((elapsed, got)) => {
            let note = format!("perf: run_report took {elapsed:?} (budget {PERF_BUDGET:?})\n");
            let _ = std::fs::write(std::env::temp_dir().join("ms_perf_elapsed.txt"), note);
            assert_eq!(got, PERF_SIG, "output changed");
            assert!(elapsed <= PERF_BUDGET, "took {elapsed:?}, budget {PERF_BUDGET:?}");
        }
        Err(_) => panic!("run_report did not finish within the {PERF_BUDGET:?} budget"),
    }
}
