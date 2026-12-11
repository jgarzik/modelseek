//! Job status and final outcome.

use crate::id::JobId;

/// Where a job currently is in its life cycle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum JobStatus {
    /// Waiting for dependencies.
    Pending,
    /// All dependencies succeeded; waiting for a worker.
    Queued,
    /// A worker is executing the body.
    Running,
    /// Finished: the body returned `Ok`.
    Succeeded,
    /// Finished: the body returned `Err` (or panicked) on its last attempt.
    Failed,
    /// Finished: cancelled before or while running.
    Cancelled,
    /// Finished: never ran because a dependency did not succeed.
    Skipped,
}

impl JobStatus {
    /// `true` for the four final states.
    pub fn is_terminal(self) -> bool {
        matches!(
            self,
            JobStatus::Succeeded | JobStatus::Failed | JobStatus::Cancelled | JobStatus::Skipped
        )
    }

    /// `true` for the final states other than `Succeeded`.
    pub fn is_unsuccessful_end(self) -> bool {
        self.is_terminal() && self != JobStatus::Succeeded
    }
}

/// Final result of a job.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// The body's output.
    Succeeded(String),
    /// The error of the last attempt.
    Failed(String),
    /// Cancelled via [`crate::Handle::cancel`] or by shutdown.
    Cancelled,
    /// A dependency (`cause`) did not succeed, so this job never ran.
    Skipped {
        /// The dependency that did not succeed.
        cause: JobId,
    },
}

impl Outcome {
    /// The terminal status corresponding to this outcome.
    pub fn status(&self) -> JobStatus {
        match self {
            Outcome::Succeeded(_) => JobStatus::Succeeded,
            Outcome::Failed(_) => JobStatus::Failed,
            Outcome::Cancelled => JobStatus::Cancelled,
            Outcome::Skipped { .. } => JobStatus::Skipped,
        }
    }

    /// `true` only for `Succeeded`.
    pub fn is_success(&self) -> bool {
        matches!(self, Outcome::Succeeded(_))
    }

    /// The output of a successful job.
    pub fn output(&self) -> Option<&str> {
        match self {
            Outcome::Succeeded(s) => Some(s),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terminal_states() {
        assert!(!JobStatus::Pending.is_terminal());
        assert!(!JobStatus::Queued.is_terminal());
        assert!(!JobStatus::Running.is_terminal());
        assert!(JobStatus::Succeeded.is_terminal());
        assert!(JobStatus::Skipped.is_unsuccessful_end());
        assert!(!JobStatus::Succeeded.is_unsuccessful_end());
    }

    #[test]
    fn outcome_status_mapping() {
        assert_eq!(Outcome::Succeeded("x".into()).status(), JobStatus::Succeeded);
        assert_eq!(Outcome::Failed("e".into()).status(), JobStatus::Failed);
        assert_eq!(Outcome::Cancelled.status(), JobStatus::Cancelled);
        let s = Outcome::Skipped {
            cause: JobId::from_raw(3),
        };
        assert_eq!(s.status(), JobStatus::Skipped);
        assert_eq!(s.output(), None);
        assert_eq!(Outcome::Succeeded("x".into()).output(), Some("x"));
    }
}
