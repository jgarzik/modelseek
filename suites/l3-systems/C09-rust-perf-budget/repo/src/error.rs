//! Error type shared by the library and the CLI.

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// Bad command-line usage.
    Usage(String),
    /// A `--where` expression could not be parsed.
    BadFilter(String),
    /// An input file could not be read.
    Io(String),
    /// More than 65535 input files were given.
    TooManyInputs,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Usage(m) => write!(f, "usage error: {m}"),
            Error::BadFilter(m) => write!(f, "bad filter: {m}"),
            Error::Io(m) => write!(f, "i/o error: {m}"),
            Error::TooManyInputs => write!(f, "too many input files"),
        }
    }
}

impl std::error::Error for Error {}
