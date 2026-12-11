//! The context handed to a running job body.

use crate::cancel::CancelToken;
use crate::id::JobId;
use crate::scheduler::Handle;

/// Information and services available to a job body while it runs.
pub struct JobContext {
    id: JobId,
    name: String,
    attempt: u32,
    deps: Vec<JobId>,
    token: CancelToken,
    handle: Handle,
}

impl JobContext {
    pub(crate) fn new(
        id: JobId,
        name: String,
        attempt: u32,
        deps: Vec<JobId>,
        token: CancelToken,
        handle: Handle,
    ) -> Self {
        JobContext {
            id,
            name,
            attempt,
            deps,
            token,
            handle,
        }
    }

    /// This job's id.
    pub fn id(&self) -> JobId {
        self.id
    }

    /// This job's name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// 1 for the first attempt, 2 for the first retry, ...
    pub fn attempt(&self) -> u32 {
        self.attempt
    }

    /// The (de-duplicated) dependencies of this job.
    pub fn deps(&self) -> &[JobId] {
        &self.deps
    }

    /// Has cancellation of this job been requested?
    pub fn is_cancelled(&self) -> bool {
        self.token.is_cancelled()
    }

    /// `Err("cancelled")` once cancellation was requested.
    pub fn check_cancelled(&self) -> Result<(), String> {
        self.token.check()
    }

    /// A clone of this job's cancel token.
    pub fn cancel_token(&self) -> CancelToken {
        self.token.clone()
    }

    /// Output of a job that already succeeded (normally a dependency).
    pub fn dep_output(&self, id: JobId) -> Option<String> {
        self.handle.outcome(id).and_then(|o| o.output().map(str::to_string))
    }

    /// A handle to the scheduler running this job, for nested submissions.
    pub fn scheduler(&self) -> &Handle {
        &self.handle
    }
}
