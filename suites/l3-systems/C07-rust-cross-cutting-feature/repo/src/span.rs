//! Source spans and diagnostics shared by every phase of the pipeline.

use std::fmt;

/// A half-open byte range `[start, end)` into the source text.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Span {
    pub start: usize,
    pub end: usize,
}

impl Span {
    pub fn new(start: usize, end: usize) -> Span {
        Span { start, end }
    }

    /// The smallest span covering both `self` and `other`.
    pub fn to(self, other: Span) -> Span {
        Span {
            start: self.start.min(other.start),
            end: self.end.max(other.end),
        }
    }
}

/// The pipeline phase that produced a diagnostic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Lex,
    Parse,
    Type,
    Runtime,
}

impl Phase {
    pub fn name(self) -> &'static str {
        match self {
            Phase::Lex => "lex",
            Phase::Parse => "parse",
            Phase::Type => "type",
            Phase::Runtime => "runtime",
        }
    }
}

/// An error with a message and the source location it refers to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Diagnostic {
    pub phase: Phase,
    pub message: String,
    pub span: Span,
}

impl Diagnostic {
    pub fn new(phase: Phase, message: impl Into<String>, span: Span) -> Diagnostic {
        Diagnostic {
            phase,
            message: message.into(),
            span,
        }
    }

    pub fn lex(message: impl Into<String>, span: Span) -> Diagnostic {
        Diagnostic::new(Phase::Lex, message, span)
    }

    pub fn parse(message: impl Into<String>, span: Span) -> Diagnostic {
        Diagnostic::new(Phase::Parse, message, span)
    }

    pub fn ty(message: impl Into<String>, span: Span) -> Diagnostic {
        Diagnostic::new(Phase::Type, message, span)
    }

    pub fn runtime(message: impl Into<String>, span: Span) -> Diagnostic {
        Diagnostic::new(Phase::Runtime, message, span)
    }

    /// Render as `<phase> error at <line>:<col>: <message>` using the start
    /// of the span. Lines and columns are 1-based; columns count characters.
    pub fn render(&self, src: &str) -> String {
        let (line, col) = line_col(src, self.span.start);
        format!(
            "{} error at {}:{}: {}",
            self.phase.name(),
            line,
            col,
            self.message
        )
    }

    /// Render without a location (used by the REPL).
    pub fn render_short(&self) -> String {
        format!("{} error: {}", self.phase.name(), self.message)
    }
}

impl fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.render_short())
    }
}

/// Convert a byte offset into a 1-based (line, column) pair.
pub fn line_col(src: &str, offset: usize) -> (usize, usize) {
    let mut line = 1;
    let mut col = 1;
    for (i, ch) in src.char_indices() {
        if i >= offset {
            break;
        }
        if ch == '\n' {
            line += 1;
            col = 1;
        } else {
            col += 1;
        }
    }
    (line, col)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn line_col_counts_from_one() {
        let src = "ab\ncd\n";
        assert_eq!(line_col(src, 0), (1, 1));
        assert_eq!(line_col(src, 1), (1, 2));
        assert_eq!(line_col(src, 3), (2, 1));
        assert_eq!(line_col(src, 4), (2, 2));
    }

    #[test]
    fn render_format() {
        let d = Diagnostic::ty("boom", Span::new(3, 4));
        assert_eq!(d.render("ab\ncd"), "type error at 2:1: boom");
        assert_eq!(d.render_short(), "type error: boom");
    }
}
