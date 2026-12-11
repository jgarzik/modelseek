mod common;

use common::events;
use loglens::parse::Symbols;
use loglens::session::{sessionize, Sessionizer};

#[test]
fn gap_boundary_is_inclusive() {
    let mut syms = Symbols::default();
    let evs = events(&["u@10:00:00", "u@10:01:00", "u@10:02:00.001"], &mut syms);
    let log = sessionize(&evs, 60_000);
    let spans: Vec<(u32, u32)> = log.sessions.iter().map(|s| (s.id, s.events)).collect();
    assert_eq!(spans, [(1, 2), (2, 1)]);
}

#[test]
fn idle_sessions_close_before_the_peak_is_counted() {
    let mut syms = Symbols::default();
    // a and b overlap; a has expired by the time c arrives, so the peak
    // stays at 2 until d joins b and c.
    let evs = events(
        &["a@10:00:00", "b@10:00:10", "c@10:01:00.001", "d@10:01:05"],
        &mut syms,
    );
    let log = sessionize(&evs, 60_000);
    assert_eq!(log.sessions.len(), 4);
    assert_eq!(log.peak_concurrent, 3);
    assert_eq!(
        log.peak_at.map(loglens::time::format_millis).as_deref(),
        Some("2024-03-05T10:01:05.000Z")
    );
}

#[test]
fn open_count_tracks_expiry() {
    let mut syms = Symbols::default();
    let evs = events(
        &[
            "a@10:00:00",
            "b@10:00:30",
            "a@10:00:40",
            "c@10:01:31",
            "c@10:02:00",
            "b@10:03:00",
        ],
        &mut syms,
    );
    let mut s = Sessionizer::new(60_000);
    let mut counts = Vec::new();
    for e in &evs {
        s.observe(e);
        counts.push(s.open_count());
    }
    assert_eq!(counts, [1, 2, 2, 2, 1, 2]);
    let log = s.finish();
    let ids: Vec<(String, u32)> = log
        .sessions
        .iter()
        .map(|x| (syms.users.resolve(x.user).to_string(), x.events))
        .collect();
    assert_eq!(
        ids,
        [
            ("a".into(), 2),
            ("b".into(), 1),
            ("c".into(), 2),
            ("b".into(), 1)
        ]
    );
}

#[test]
fn simultaneous_events_share_a_session() {
    let mut syms = Symbols::default();
    let evs = events(&["x@09:00:00", "x@09:00:00", "y@09:00:00"], &mut syms);
    let log = sessionize(&evs, 0);
    assert_eq!(log.sessions.len(), 2);
    assert_eq!(log.sessions[0].events, 2);
    assert_eq!(log.peak_concurrent, 2);
}
