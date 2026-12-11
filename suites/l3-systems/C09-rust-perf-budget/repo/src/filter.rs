//! `--where` filter expressions.
//!
//! Syntax: `<field><op><value>`, no spaces around the operator required
//! (the value is everything after the operator and must not be empty).
//!
//! | field                       | operators                    |
//! |-----------------------------|------------------------------|
//! | `level`                     | `= != < <= > >=` (severity)  |
//! | `status` `dur_ms` `bytes`   | `= != < <= > >=` (numeric)   |
//! | `user` `host` `path`        | `= != ~ !~`                  |
//! | `method` `msg` `req`        | `= != ~ !~`                  |
//!
//! `~` means "contains" and `!~` "does not contain". `path` matches the
//! normalized route. A missing `req` compares as the empty string. Several
//! filters are combined with AND.

use crate::error::Error;
use crate::parse::{Event, Level, Symbols};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Contains,
    NotContains,
}

impl Op {
    fn ordering_holds(self, ord: std::cmp::Ordering) -> bool {
        use std::cmp::Ordering::*;
        match self {
            Op::Eq => ord == Equal,
            Op::Ne => ord != Equal,
            Op::Lt => ord == Less,
            Op::Le => ord != Greater,
            Op::Gt => ord == Greater,
            Op::Ge => ord != Less,
            Op::Contains | Op::NotContains => false,
        }
    }

    fn is_ordering(self) -> bool {
        !matches!(self, Op::Contains | Op::NotContains)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Field {
    Level,
    Status,
    DurMs,
    Bytes,
    User,
    Host,
    Path,
    Method,
    Msg,
    Req,
}

impl Field {
    fn parse(s: &str) -> Option<Field> {
        Some(match s {
            "level" => Field::Level,
            "status" => Field::Status,
            "dur_ms" => Field::DurMs,
            "bytes" => Field::Bytes,
            "user" => Field::User,
            "host" => Field::Host,
            "path" => Field::Path,
            "method" => Field::Method,
            "msg" => Field::Msg,
            "req" => Field::Req,
            _ => return None,
        })
    }

    fn is_text(self) -> bool {
        matches!(
            self,
            Field::User | Field::Host | Field::Path | Field::Method | Field::Msg | Field::Req
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Operand {
    Level(Level),
    Number(u64),
    Text(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Filter {
    field: Field,
    op: Op,
    operand: Operand,
}

const OPS: [(&str, Op); 8] = [
    ("!~", Op::NotContains),
    ("!=", Op::Ne),
    ("<=", Op::Le),
    (">=", Op::Ge),
    ("~", Op::Contains),
    ("=", Op::Eq),
    ("<", Op::Lt),
    (">", Op::Gt),
];

impl Filter {
    pub fn parse(expr: &str) -> Result<Filter, Error> {
        let bad = |why: &str| Error::BadFilter(format!("{expr:?}: {why}"));
        let name_len = expr
            .bytes()
            .take_while(|c| c.is_ascii_lowercase() || *c == b'_')
            .count();
        let (name, rest) = expr.split_at(name_len);
        let field = Field::parse(name).ok_or_else(|| bad("unknown field"))?;
        let (op_text, op) = OPS
            .iter()
            .find(|(t, _)| rest.starts_with(t))
            .copied()
            .ok_or_else(|| bad("missing operator"))?;
        let value = &rest[op_text.len()..];
        if value.is_empty() {
            return Err(bad("missing value"));
        }
        let operand = match field {
            Field::Level => {
                if !op.is_ordering() {
                    return Err(bad("operator not supported for level"));
                }
                Operand::Level(Level::parse(value).ok_or_else(|| bad("unknown level"))?)
            }
            Field::Status | Field::DurMs | Field::Bytes => {
                if !op.is_ordering() {
                    return Err(bad("operator not supported for numbers"));
                }
                Operand::Number(value.parse().map_err(|_| bad("not a number"))?)
            }
            _ => {
                debug_assert!(field.is_text());
                if matches!(op, Op::Lt | Op::Le | Op::Gt | Op::Ge) {
                    return Err(bad("operator not supported for text"));
                }
                Operand::Text(value.to_string())
            }
        };
        Ok(Filter { field, op, operand })
    }

    pub fn matches(&self, ev: &Event, syms: &Symbols) -> bool {
        match (&self.operand, self.field) {
            (Operand::Level(want), _) => self.op.ordering_holds(ev.level.cmp(want)),
            (Operand::Number(want), field) => {
                let have = match field {
                    Field::Status => ev.status as u64,
                    Field::DurMs => ev.dur_ms as u64,
                    _ => ev.bytes,
                };
                self.op.ordering_holds(have.cmp(want))
            }
            (Operand::Text(want), field) => {
                let have: &str = match field {
                    Field::User => syms.users.resolve(ev.user),
                    Field::Host => syms.hosts.resolve(ev.host),
                    Field::Path => syms.paths.resolve(ev.path),
                    Field::Method => &ev.method,
                    Field::Msg => &ev.msg,
                    _ => ev.req.as_deref().unwrap_or(""),
                };
                match self.op {
                    Op::Eq => have == want,
                    Op::Ne => have != want,
                    Op::Contains => have.contains(want.as_str()),
                    Op::NotContains => !have.contains(want.as_str()),
                    _ => false,
                }
            }
        }
    }
}

/// True if `ev` passes every filter.
pub fn matches_all(filters: &[Filter], ev: &Event, syms: &Symbols) -> bool {
    filters.iter().all(|f| f.matches(ev, syms))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse::{parse_line, LineOutcome};

    fn event(line: &str, syms: &mut Symbols) -> Event {
        match parse_line(line, 0, 1, syms) {
            LineOutcome::Event(e) => *e,
            o => panic!("{o:?}"),
        }
    }

    #[test]
    fn parse_errors() {
        for bad in [
            "",
            "level",
            "level=",
            "lvl=INFO",
            "level~INFO",
            "status~5",
            "status>=x",
            "user>=a",
        ] {
            assert!(Filter::parse(bad).is_err(), "accepted {bad:?}");
        }
    }

    #[test]
    fn matching() {
        let mut syms = Symbols::default();
        let e = event(
            "2024-01-01T00:00:00Z user=bob level=WARN path=/x/9 status=404 msg=\"not found\"",
            &mut syms,
        );
        let ok = |expr: &str| Filter::parse(expr).unwrap().matches(&e, &syms);
        assert!(ok("level>=warn"));
        assert!(!ok("level>WARN"));
        assert!(ok("status>=400"));
        assert!(ok("status!=200"));
        assert!(ok("user=bob"));
        assert!(ok("path=/x/:id"));
        assert!(ok("msg~found"));
        assert!(ok("msg!~error"));
        assert!(ok("req!~a"));
        assert!(ok("req!=x"));
        assert!(!ok("user~al"));
    }
}
