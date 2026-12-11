//! Sessionization.
//!
//! Events are fed in stream order (see [`crate::merge`]). A user's session
//! stays open while the user keeps producing events no more than `gap`
//! apart:
//!
//! * An event at time `t` continues the user's open session if
//!   `t - last <= gap`, where `last` is the time of that session's latest
//!   event; otherwise the old session (if any) is closed and a new one opened.
//! * Session ids are assigned 1, 2, 3, ... in the order sessions are opened.
//! * Before each event at time `t` is applied, every open session (of any
//!   user) with `last + gap < t` is closed. After the event is applied the
//!   number of open sessions is compared with the peak so far; the first
//!   event that pushes the count above the previous peak records
//!   `peak_concurrent` and `peak_at`.

use crate::intern::Sym;
use crate::parse::Event;
use crate::time::Millis;
use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Session {
    pub id: u32,
    pub user: Sym,
    pub start: Millis,
    pub last: Millis,
    pub events: u32,
    pub errors: u32,
    pub bytes: u64,
    /// Route of the first event.
    pub entry: Sym,
    /// Route of the latest event.
    pub exit: Sym,
}

impl Session {
    pub fn duration_ms(&self) -> i64 {
        self.last - self.start
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SessionLog {
    /// All sessions, ordered by id.
    pub sessions: Vec<Session>,
    pub peak_concurrent: usize,
    pub peak_at: Option<Millis>,
}

#[derive(Debug)]
pub struct Sessionizer {
    gap_ms: i64,
    sessions: Vec<Session>,
    /// Open session (index into `sessions`) per user.
    open: HashMap<Sym, usize>,
    peak: usize,
    peak_at: Option<Millis>,
}

impl Sessionizer {
    pub fn new(gap_ms: i64) -> Self {
        Sessionizer {
            gap_ms,
            sessions: Vec::new(),
            open: HashMap::new(),
            peak: 0,
            peak_at: None,
        }
    }

    /// Number of currently open sessions.
    pub fn open_count(&self) -> usize {
        self.open.len()
    }

    /// Feeds the next event of the stream.
    pub fn observe(&mut self, ev: &Event) {
        self.close_idle(ev.ts);

        let continuing = match self.open.get(&ev.user) {
            Some(&idx) => ev.ts - self.sessions[idx].last <= self.gap_ms,
            None => false,
        };
        if continuing {
            let idx = self.open[&ev.user];
            let s = &mut self.sessions[idx];
            s.last = ev.ts;
            s.events += 1;
            s.errors += ev.is_error() as u32;
            s.bytes += ev.bytes;
            s.exit = ev.path;
        } else {
            let idx = self.sessions.len();
            self.sessions.push(Session {
                id: idx as u32 + 1,
                user: ev.user,
                start: ev.ts,
                last: ev.ts,
                events: 1,
                errors: ev.is_error() as u32,
                bytes: ev.bytes,
                entry: ev.path,
                exit: ev.path,
            });
            self.open.insert(ev.user, idx);
        }

        if self.open.len() > self.peak {
            self.peak = self.open.len();
            self.peak_at = Some(ev.ts);
        }
    }

    /// Closes every open session that has been idle for longer than the gap
    /// at time `now`.
    fn close_idle(&mut self, now: Millis) {
        let gap = self.gap_ms;
        let sessions = &self.sessions;
        let idle: Vec<Sym> = self
            .open
            .iter()
            .filter(|(_, &idx)| sessions[idx].last + gap < now)
            .map(|(&user, _)| user)
            .collect();
        for user in idle {
            self.open.remove(&user);
        }
    }

    pub fn finish(self) -> SessionLog {
        SessionLog {
            sessions: self.sessions,
            peak_concurrent: self.peak,
            peak_at: self.peak_at,
        }
    }
}

/// Sessionizes an ordered event stream.
pub fn sessionize<'a, I>(events: I, gap_ms: i64) -> SessionLog
where
    I: IntoIterator<Item = &'a Event>,
{
    let mut s = Sessionizer::new(gap_ms);
    for ev in events {
        s.observe(ev);
    }
    s.finish()
}
