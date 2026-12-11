//! Log line parsing.
//!
//! One record per line:
//!
//! ```text
//! <timestamp> key=value key="quoted value" ...
//! ```
//!
//! * Blank lines and lines whose first non-blank character is `#` are
//!   ignored (they are neither events nor malformed).
//! * Fields are separated by one or more spaces or tabs.
//! * A quoted value may contain spaces and the escapes `\"`, `\\`, `\n`
//!   and `\t`; any other escape makes the line malformed.
//! * Required fields: `user`, `level`. Optional fields and their defaults:
//!   `host` (`-`), `req` (none), `method` (`-`), `path` (`-`), `status` (0),
//!   `dur_ms` (0), `bytes` (0), `msg` (empty). Unknown keys are ignored.
//! * A repeated known key, an empty `user`, an unknown level or an
//!   unparsable number makes the line malformed.

use crate::intern::{Interner, Sym};
use crate::path;
use crate::time::{self, Millis};

/// Severity levels, ordered from least to most severe.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Level {
    Trace,
    Debug,
    Info,
    Warn,
    Error,
    Fatal,
}

impl Level {
    pub const ALL: [Level; 6] = [
        Level::Trace,
        Level::Debug,
        Level::Info,
        Level::Warn,
        Level::Error,
        Level::Fatal,
    ];

    /// Case-insensitive parse; `WARNING` is accepted as an alias of `WARN`.
    pub fn parse(s: &str) -> Option<Level> {
        let up = s.to_ascii_uppercase();
        Some(match up.as_str() {
            "TRACE" => Level::Trace,
            "DEBUG" => Level::Debug,
            "INFO" => Level::Info,
            "WARN" | "WARNING" => Level::Warn,
            "ERROR" => Level::Error,
            "FATAL" => Level::Fatal,
            _ => return None,
        })
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Level::Trace => "TRACE",
            Level::Debug => "DEBUG",
            Level::Info => "INFO",
            Level::Warn => "WARN",
            Level::Error => "ERROR",
            Level::Fatal => "FATAL",
        }
    }

    pub fn index(self) -> usize {
        self as usize
    }
}

/// Interners for the symbolic fields of an event.
#[derive(Debug, Default, Clone)]
pub struct Symbols {
    pub users: Interner,
    pub hosts: Interner,
    pub paths: Interner,
}

/// A parsed log record.
#[derive(Debug, Clone, PartialEq)]
pub struct Event {
    pub ts: Millis,
    /// Index of the input the record came from.
    pub file: u16,
    /// 1-based line number within that input.
    pub line: u32,
    pub user: Sym,
    pub host: Sym,
    /// Normalized route, see [`crate::path::normalize`].
    pub path: Sym,
    pub req: Option<String>,
    pub level: Level,
    pub method: String,
    pub status: u16,
    pub dur_ms: u32,
    pub bytes: u64,
    pub msg: String,
}

impl Event {
    /// An event counts as an error if its level is ERROR or worse, or its
    /// HTTP status is 500 or above.
    pub fn is_error(&self) -> bool {
        self.level >= Level::Error || self.status >= 500
    }
}

/// Result of parsing a single line.
#[derive(Debug, PartialEq)]
pub enum LineOutcome {
    Event(Box<Event>),
    Skip,
    Malformed(String),
}

/// A tokenized line: the timestamp text and the `(key, value)` fields.
pub type Tokens<'a> = (&'a str, Vec<(&'a str, String)>);

/// Splits a line into its timestamp and `(key, value)` fields.
pub fn tokenize(line: &str) -> Result<Tokens<'_>, String> {
    let b = line.as_bytes();
    let mut i = 0;
    let skip_ws = |i: &mut usize| {
        while *i < b.len() && (b[*i] == b' ' || b[*i] == b'\t') {
            *i += 1;
        }
    };
    skip_ws(&mut i);
    let ts_start = i;
    while i < b.len() && b[i] != b' ' && b[i] != b'\t' {
        i += 1;
    }
    let ts = &line[ts_start..i];
    let mut fields = Vec::new();
    loop {
        skip_ws(&mut i);
        if i >= b.len() {
            break;
        }
        let key_start = i;
        while i < b.len() && b[i] != b'=' && b[i] != b' ' && b[i] != b'\t' {
            i += 1;
        }
        if i >= b.len() || b[i] != b'=' {
            return Err(format!("field without '=': {:?}", &line[key_start..i]));
        }
        let key = &line[key_start..i];
        if key.is_empty() {
            return Err("empty field name".to_string());
        }
        i += 1; // '='
        let mut value = String::new();
        if i < b.len() && b[i] == b'"' {
            i += 1;
            let mut closed = false;
            while i < b.len() {
                match b[i] {
                    b'"' => {
                        closed = true;
                        i += 1;
                        break;
                    }
                    b'\\' => {
                        let esc = *b.get(i + 1).ok_or("dangling escape")?;
                        value.push(match esc {
                            b'"' => '"',
                            b'\\' => '\\',
                            b'n' => '\n',
                            b't' => '\t',
                            other => return Err(format!("bad escape \\{}", other as char)),
                        });
                        i += 2;
                    }
                    _ => {
                        // Copy a run of ordinary bytes (keeps UTF-8 intact).
                        let start = i;
                        while i < b.len() && b[i] != b'"' && b[i] != b'\\' {
                            i += 1;
                        }
                        value.push_str(&line[start..i]);
                    }
                }
            }
            if !closed {
                return Err("unterminated quote".to_string());
            }
            if i < b.len() && b[i] != b' ' && b[i] != b'\t' {
                return Err("garbage after closing quote".to_string());
            }
        } else {
            let start = i;
            while i < b.len() && b[i] != b' ' && b[i] != b'\t' {
                i += 1;
            }
            value.push_str(&line[start..i]);
        }
        fields.push((key, value));
    }
    Ok((ts, fields))
}

fn parse_num<T: std::str::FromStr>(key: &str, v: &str) -> Result<T, String> {
    v.parse::<T>()
        .map_err(|_| format!("bad number for {key}: {v:?}"))
}

/// Parses one line of input number `file`.
pub fn parse_line(line: &str, file: u16, line_no: u32, syms: &mut Symbols) -> LineOutcome {
    let trimmed = line.trim_start_matches([' ', '\t']);
    if trimmed.is_empty() || trimmed.starts_with('#') {
        return LineOutcome::Skip;
    }
    match parse_record(line, file, line_no, syms) {
        Ok(ev) => LineOutcome::Event(Box::new(ev)),
        Err(e) => LineOutcome::Malformed(e),
    }
}

fn parse_record(line: &str, file: u16, line_no: u32, syms: &mut Symbols) -> Result<Event, String> {
    let (ts_text, fields) = tokenize(line)?;
    let ts = time::parse_rfc3339(ts_text)?;

    let mut user: Option<String> = None;
    let mut host: Option<String> = None;
    let mut path_raw: Option<String> = None;
    let mut req: Option<String> = None;
    let mut level: Option<Level> = None;
    let mut method: Option<String> = None;
    let mut status: Option<u16> = None;
    let mut dur_ms: Option<u32> = None;
    let mut bytes: Option<u64> = None;
    let mut msg: Option<String> = None;

    fn set<T>(slot: &mut Option<T>, key: &str, v: T) -> Result<(), String> {
        if slot.is_some() {
            return Err(format!("duplicate field {key}"));
        }
        *slot = Some(v);
        Ok(())
    }

    for (key, value) in fields {
        match key {
            "user" => set(&mut user, key, value)?,
            "host" => set(&mut host, key, value)?,
            "path" => set(&mut path_raw, key, value)?,
            "req" => set(&mut req, key, value)?,
            "method" => set(&mut method, key, value)?,
            "msg" => set(&mut msg, key, value)?,
            "level" => {
                let lv = Level::parse(&value).ok_or_else(|| format!("unknown level {value:?}"))?;
                set(&mut level, key, lv)?
            }
            "status" => set(&mut status, key, parse_num(key, &value)?)?,
            "dur_ms" => set(&mut dur_ms, key, parse_num(key, &value)?)?,
            "bytes" => set(&mut bytes, key, parse_num(key, &value)?)?,
            _ => {}
        }
    }

    let user = user.ok_or("missing user")?;
    if user.is_empty() {
        return Err("empty user".to_string());
    }
    let level = level.ok_or("missing level")?;
    let route = path::normalize(path_raw.as_deref().unwrap_or("-"));

    Ok(Event {
        ts,
        file,
        line: line_no,
        user: syms.users.intern(&user),
        host: syms.hosts.intern(host.as_deref().unwrap_or("-")),
        path: syms.paths.intern(&route),
        req: req.filter(|r| !r.is_empty()),
        level,
        method: method.unwrap_or_else(|| "-".to_string()),
        status: status.unwrap_or(0),
        dur_ms: dur_ms.unwrap_or(0),
        bytes: bytes.unwrap_or(0),
        msg: msg.unwrap_or_default(),
    })
}

/// Parse statistics for one input.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct InputStats {
    pub lines: usize,
    pub events: usize,
    pub malformed: usize,
    /// `(line number, reason)` for the first few malformed lines.
    pub first_malformed: Vec<(u32, String)>,
}

/// How many malformed lines are remembered per input.
pub const MALFORMED_SAMPLES: usize = 3;

/// Parses a whole input text.
pub fn parse_input(text: &str, file: u16, syms: &mut Symbols) -> (Vec<Event>, InputStats) {
    let mut events = Vec::new();
    let mut stats = InputStats::default();
    for (idx, line) in text.lines().enumerate() {
        let line_no = idx as u32 + 1;
        stats.lines += 1;
        match parse_line(line, file, line_no, syms) {
            LineOutcome::Event(ev) => {
                stats.events += 1;
                events.push(*ev);
            }
            LineOutcome::Skip => {}
            LineOutcome::Malformed(reason) => {
                stats.malformed += 1;
                if stats.first_malformed.len() < MALFORMED_SAMPLES {
                    stats.first_malformed.push((line_no, reason));
                }
            }
        }
    }
    (events, stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ev(line: &str) -> Event {
        let mut syms = Symbols::default();
        match parse_line(line, 0, 1, &mut syms) {
            LineOutcome::Event(e) => *e,
            other => panic!("expected event, got {other:?}"),
        }
    }

    #[test]
    fn full_record() {
        let e = ev(
            r#"2024-01-02T03:04:05.678Z user=ann host=web-1 req=r1 level=warning method=GET path=/a/7?x=1 status=503 dur_ms=12 bytes=900 msg="slow \"db\"" extra=1"#,
        );
        assert_eq!(e.level, Level::Warn);
        assert_eq!(e.status, 503);
        assert_eq!(e.dur_ms, 12);
        assert_eq!(e.bytes, 900);
        assert_eq!(e.msg, "slow \"db\"");
        assert_eq!(e.req.as_deref(), Some("r1"));
        assert!(e.is_error());
    }

    #[test]
    fn defaults() {
        let e = ev("2024-01-02T03:04:05Z\tuser=ann   level=info");
        assert_eq!(e.method, "-");
        assert_eq!(e.status, 0);
        assert_eq!(e.req, None);
        assert!(!e.is_error());
    }

    #[test]
    fn malformed_lines() {
        let mut syms = Symbols::default();
        for bad in [
            "2024-01-02T03:04:05Z level=info",
            "2024-01-02T03:04:05Z user= level=info",
            "2024-01-02T03:04:05Z user=a level=loud",
            "2024-01-02T03:04:05Z user=a level=info status=abc",
            "2024-01-02T03:04:05Z user=a user=b level=info",
            "2024-01-02T03:04:05Z user=a level=info msg=\"open",
            "2024-01-02T03:04:05Z user=a level=info msg=\"x\"y",
            "2024-01-02T03:04:05Z user=a level=info msg=\"\\q\"",
            "2024-01-02T03:04:05Z user=a level=info junk",
            "yesterday user=a level=info",
        ] {
            assert!(
                matches!(parse_line(bad, 0, 1, &mut syms), LineOutcome::Malformed(_)),
                "accepted {bad:?}"
            );
        }
        assert_eq!(
            parse_line("   # comment", 0, 1, &mut syms),
            LineOutcome::Skip
        );
        assert_eq!(parse_line("", 0, 1, &mut syms), LineOutcome::Skip);
    }
}
