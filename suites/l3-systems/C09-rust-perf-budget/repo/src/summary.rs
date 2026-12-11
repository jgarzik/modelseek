//! Aggregations over the filtered event stream and its sessions.

use crate::intern::{Interner, Sym};
use crate::parse::{Event, Level, Symbols};
use crate::session::SessionLog;
use crate::stats::Digest;
use crate::time::Millis;

/// Per-user totals over that user's sessions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UserSummary {
    pub name: String,
    pub sessions: usize,
    pub events: u64,
    pub errors: u64,
    pub bytes: u64,
    /// Sum of session durations.
    pub active_ms: i64,
    pub longest_ms: i64,
    pub first: Millis,
    pub last: Millis,
}

impl UserSummary {
    fn empty(name: &str) -> Self {
        UserSummary {
            name: name.to_string(),
            sessions: 0,
            events: 0,
            errors: 0,
            bytes: 0,
            active_ms: 0,
            longest_ms: 0,
            first: Millis::MAX,
            last: Millis::MIN,
        }
    }
}

/// Totals for the user called `name`, gathered from the session log.
pub fn summarize_user(name: &str, log: &SessionLog, users: &Interner) -> UserSummary {
    let mut u = UserSummary::empty(name);
    for s in &log.sessions {
        if users.resolve(s.user) != name {
            continue;
        }
        u.sessions += 1;
        u.events += s.events as u64;
        u.errors += s.errors as u64;
        u.bytes += s.bytes;
        u.active_ms += s.duration_ms();
        u.longest_ms = u.longest_ms.max(s.duration_ms());
        u.first = u.first.min(s.start);
        u.last = u.last.max(s.last);
    }
    u
}

/// Summaries for every user that has at least one session, ordered by name.
pub fn user_summaries(log: &SessionLog, users: &Interner) -> Vec<UserSummary> {
    users
        .sorted_symbols()
        .into_iter()
        .map(|sym| summarize_user(users.resolve(sym), log, users))
        .filter(|u| u.sessions > 0)
        .collect()
}

/// Per-route request statistics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PathStats {
    pub route: String,
    pub count: usize,
    pub errors: usize,
    pub bytes: u64,
    pub dur: Digest,
}

/// Statistics for every route that occurs in `events`, ordered by request
/// count (descending), then route (ascending).
pub fn path_stats(events: &[Event], paths: &Interner) -> Vec<PathStats> {
    struct Acc {
        count: usize,
        errors: usize,
        bytes: u64,
        durs: Vec<u64>,
    }
    let mut accs: Vec<Option<Acc>> = (0..paths.len()).map(|_| None).collect();
    for e in events {
        let acc = accs[e.path.index()].get_or_insert_with(|| Acc {
            count: 0,
            errors: 0,
            bytes: 0,
            durs: Vec::new(),
        });
        acc.count += 1;
        acc.errors += e.is_error() as usize;
        acc.bytes += e.bytes;
        acc.durs.push(e.dur_ms as u64);
    }
    let mut out: Vec<PathStats> = accs
        .into_iter()
        .enumerate()
        .filter_map(|(i, acc)| {
            let mut acc = acc?;
            Some(PathStats {
                route: paths.resolve(Sym(i as u32)).to_string(),
                count: acc.count,
                errors: acc.errors,
                bytes: acc.bytes,
                dur: Digest::of(&mut acc.durs),
            })
        })
        .collect();
    out.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| a.route.cmp(&b.route)));
    out
}

/// Event count per level, indexed by [`Level::index`].
pub fn level_counts(events: &[Event]) -> [usize; Level::ALL.len()] {
    let mut counts = [0; Level::ALL.len()];
    for e in events {
        counts[e.level.index()] += 1;
    }
    counts
}

/// Per-host event counts, ordered by host name.
pub fn host_counts(events: &[Event], syms: &Symbols) -> Vec<(String, usize)> {
    let mut counts = vec![0usize; syms.hosts.len()];
    for e in events {
        counts[e.host.index()] += 1;
    }
    syms.hosts
        .sorted_symbols()
        .into_iter()
        .filter(|s| counts[s.index()] > 0)
        .map(|s| (syms.hosts.resolve(s).to_string(), counts[s.index()]))
        .collect()
}
