//! Error type shared by every stage of the engine.

use std::fmt;

/// Broad classification of an [`Error`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorKind {
    /// The template source could not be parsed.
    Syntax,
    /// A template referenced by name could not be located.
    NotFound,
    /// A variable was undefined while `strict_undefined` was enabled.
    Undefined,
    /// An operation was applied to a value of the wrong type.
    Type,
    /// A filter rejected its input or arguments, or does not exist.
    Filter,
    /// Includes, inheritance or macro calls nested too deeply / cyclically.
    Recursion,
    /// Context data (JSON) could not be parsed.
    Data,
    /// The filesystem failed while reading a template.
    Io,
}

impl ErrorKind {
    pub fn label(&self) -> &'static str {
        match self {
            ErrorKind::Syntax => "syntax error",
            ErrorKind::NotFound => "template not found",
            ErrorKind::Undefined => "undefined variable",
            ErrorKind::Type => "type error",
            ErrorKind::Filter => "filter error",
            ErrorKind::Recursion => "recursion error",
            ErrorKind::Data => "data error",
            ErrorKind::Io => "io error",
        }
    }
}

/// An error with optional source location and include trace.
#[derive(Debug, Clone, PartialEq)]
pub struct Error {
    pub kind: ErrorKind,
    pub message: String,
    /// Template in which the error was raised, if known.
    pub template: Option<String>,
    /// 1-based line number within `template`.
    pub line: Option<usize>,
    /// 1-based column (in characters) within `line`.
    pub col: Option<usize>,
    /// Outer templates, innermost first, as `name:line` strings.
    pub trace: Vec<String>,
}

pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    pub fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        Error { kind, message: message.into(), template: None, line: None, col: None, trace: Vec::new() }
    }

    pub fn syntax(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Syntax, message)
    }

    pub fn not_found(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::NotFound, message)
    }

    pub fn undefined(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Undefined, message)
    }

    pub fn type_error(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Type, message)
    }

    pub fn filter(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Filter, message)
    }

    pub fn recursion(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Recursion, message)
    }

    pub fn data(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Data, message)
    }

    /// Whether a template location has been attached.
    pub fn is_located(&self) -> bool {
        self.template.is_some()
    }

    /// Attach a location unless one is already present.
    ///
    /// Errors are located at the innermost point where they are raised; an
    /// outer frame must not overwrite that.
    pub fn locate(mut self, template: &str, line: usize, col: usize) -> Self {
        if self.template.is_none() {
            self.template = Some(template.to_string());
            self.line = Some(line);
            self.col = Some(col);
        }
        self
    }

    /// Record an outer frame (`name:line`) in the include trace.
    pub fn push_trace(mut self, frame: impl Into<String>) -> Self {
        self.trace.push(frame.into());
        self
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.kind.label(), self.message)?;
        if let Some(t) = &self.template {
            write!(f, " ({}", t)?;
            if let (Some(l), Some(c)) = (self.line, self.col) {
                write!(f, ":{}:{}", l, c)?;
            }
            write!(f, ")")?;
        }
        for frame in &self.trace {
            write!(f, "\n  included from {}", frame)?;
        }
        Ok(())
    }
}

impl std::error::Error for Error {}
