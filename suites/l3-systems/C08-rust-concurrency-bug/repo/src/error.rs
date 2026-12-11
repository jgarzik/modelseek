//! Error types returned by the public API.

use crate::id::JobId;
use std::fmt;

/// Why a [`crate::JobSpec`] could not be submitted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SubmitError {
    /// The scheduler is shutting down or has shut down.
    ShutDown,
    /// A dependency id does not name a job of this scheduler.
    UnknownDependency(JobId),
    /// The requested priority is above [`crate::MAX_PRIORITY`].
    InvalidPriority(u8),
}

impl fmt::Display for SubmitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SubmitError::ShutDown => write!(f, "scheduler is shut down"),
            SubmitError::UnknownDependency(id) => write!(f, "unknown dependency {id}"),
            SubmitError::InvalidPriority(p) => write!(f, "invalid priority {p}"),
        }
    }
}

impl std::error::Error for SubmitError {}

/// Why a wait did not produce a result.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WaitError {
    /// The id does not name a job of this scheduler.
    UnknownJob(JobId),
    /// The deadline passed before the condition was met.
    Timeout,
}

impl fmt::Display for WaitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            WaitError::UnknownJob(id) => write!(f, "unknown job {id}"),
            WaitError::Timeout => write!(f, "timed out"),
        }
    }
}

impl std::error::Error for WaitError {}
