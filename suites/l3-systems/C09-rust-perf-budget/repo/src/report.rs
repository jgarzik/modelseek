//! Plain-text report rendering.
//!
//! The report layout is a stable interface: downstream scripts diff
//! reports, so every section is deterministic and changes to the format are
//! breaking changes.

use crate::config::Config;
use crate::parse::{InputStats, Level, Symbols};
use crate::session::SessionLog;
use crate::stats::Digest;
use crate::summary::{PathStats, UserSummary};
use crate::time::{format_millis, Millis};
use std::fmt::Write;

/// Everything the report shows, already computed.
#[derive(Debug, Clone)]
pub struct Analysis {
    pub inputs: Vec<(String, InputStats)>,
    pub total_events: usize,
    pub duplicates: usize,
    pub filtered_out: usize,
    pub window: Option<(Millis, Millis)>,
    pub levels: [usize; Level::ALL.len()],
    pub hosts: Vec<(String, usize)>,
    pub paths: Vec<PathStats>,
    pub sessions: SessionLog,
    pub users: Vec<UserSummary>,
    pub symbols: Symbols,
}

impl Analysis {
    pub fn used_events(&self) -> usize {
        self.total_events - self.duplicates - self.filtered_out
    }
}

fn digest_line(out: &mut String, label: &str, d: &Digest) {
    let _ = writeln!(
        out,
        "{label} p50={} p90={} p99={} max={}",
        d.p50, d.p90, d.p99, d.max
    );
}

pub fn render(a: &Analysis, cfg: &Config) -> String {
    let mut out = String::new();
    out.push_str("loglens report\n");
    for (name, st) in &a.inputs {
        let _ = writeln!(
            out,
            "input {name}: lines={} events={} malformed={}",
            st.lines, st.events, st.malformed
        );
        for (line, why) in &st.first_malformed {
            let _ = writeln!(out, "  malformed line {line}: {why}");
        }
    }
    let _ = writeln!(
        out,
        "events: total={} duplicates={} filtered_out={} used={}",
        a.total_events,
        a.duplicates,
        a.filtered_out,
        a.used_events()
    );
    match a.window {
        Some((first, last)) => {
            let _ = writeln!(
                out,
                "window: {} .. {}",
                format_millis(first),
                format_millis(last)
            );
        }
        None => out.push_str("window: -\n"),
    }
    let _ = writeln!(out, "gap_secs: {}", cfg.gap_secs);

    out.push_str("\n[levels]\n");
    for lv in Level::ALL {
        let _ = writeln!(out, "{} {}", lv.as_str(), a.levels[lv.index()]);
    }

    out.push_str("\n[hosts]\n");
    for (host, n) in &a.hosts {
        let _ = writeln!(out, "{host} {n}");
    }

    let shown = cfg.top_paths.min(a.paths.len());
    let _ = writeln!(out, "\n[paths] top {} of {}", shown, a.paths.len());
    for p in &a.paths[..shown] {
        let _ = writeln!(
            out,
            "{} count={} errors={} bytes={} dur_p50={} dur_p99={} dur_max={}",
            p.route, p.count, p.errors, p.bytes, p.dur.p50, p.dur.p99, p.dur.max
        );
    }

    let log = &a.sessions;
    out.push_str("\n[sessions]\n");
    let _ = writeln!(
        out,
        "total={} peak_concurrent={} peak_at={}",
        log.sessions.len(),
        log.peak_concurrent,
        log.peak_at
            .map(format_millis)
            .unwrap_or_else(|| "-".to_string())
    );
    let mut durs: Vec<u64> = log
        .sessions
        .iter()
        .map(|s| s.duration_ms() as u64)
        .collect();
    let mut counts: Vec<u64> = log.sessions.iter().map(|s| s.events as u64).collect();
    digest_line(&mut out, "duration_ms", &Digest::of(&mut durs));
    digest_line(&mut out, "events", &Digest::of(&mut counts));
    if cfg.list_sessions {
        let syms = &a.symbols;
        for s in &log.sessions {
            let _ = writeln!(
                out,
                "#{} user={} start={} end={} events={} errors={} bytes={} entry={} exit={}",
                s.id,
                syms.users.resolve(s.user),
                format_millis(s.start),
                format_millis(s.last),
                s.events,
                s.errors,
                s.bytes,
                syms.paths.resolve(s.entry),
                syms.paths.resolve(s.exit)
            );
        }
    }

    if cfg.show_users {
        let _ = writeln!(out, "\n[users] {}", a.users.len());
        for u in &a.users {
            let _ = writeln!(
                out,
                "{} sessions={} events={} errors={} bytes={} active_ms={} longest_ms={} first={} last={}",
                u.name,
                u.sessions,
                u.events,
                u.errors,
                u.bytes,
                u.active_ms,
                u.longest_ms,
                format_millis(u.first),
                format_millis(u.last)
            );
        }
    }
    out
}
