//! Job specifications.

use crate::context::JobContext;
use crate::id::JobId;
use std::fmt;

/// What a job body returns: `Ok(output)` or `Err(message)`.
pub type JobResult = Result<String, String>;

/// The boxed job body. `FnMut` because a job may be retried.
pub(crate) type JobBody = Box<dyn FnMut(&JobContext) -> JobResult + Send + 'static>;

/// Highest priority lane. Valid priorities are `0..=MAX_PRIORITY`.
pub const MAX_PRIORITY: u8 = 3;

/// Description of a job to submit.
pub struct JobSpec {
    pub(crate) name: String,
    pub(crate) priority: u8,
    pub(crate) deps: Vec<JobId>,
    pub(crate) retries: Option<u32>,
    pub(crate) body: JobBody,
}

impl JobSpec {
    /// A job named `name` running `body`, priority 0, no dependencies.
    pub fn new<F>(name: impl Into<String>, body: F) -> Self
    where
        F: FnMut(&JobContext) -> JobResult + Send + 'static,
    {
        JobSpec {
            name: name.into(),
            priority: 0,
            deps: Vec::new(),
            retries: None,
            body: Box::new(body),
        }
    }

    /// Set the priority lane (`0..=MAX_PRIORITY`, higher runs first).
    pub fn priority(mut self, priority: u8) -> Self {
        self.priority = priority;
        self
    }

    /// Add one dependency.
    pub fn after(mut self, dep: JobId) -> Self {
        self.deps.push(dep);
        self
    }

    /// Add several dependencies.
    pub fn after_all<I: IntoIterator<Item = JobId>>(mut self, deps: I) -> Self {
        self.deps.extend(deps);
        self
    }

    /// Allow `n` additional attempts after a failed one.
    pub fn retries(mut self, n: u32) -> Self {
        self.retries = Some(n);
        self
    }

    /// The job's name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The dependencies added so far (may contain duplicates).
    pub fn deps(&self) -> &[JobId] {
        &self.deps
    }

    /// Dependencies in first-seen order with duplicates removed.
    pub(crate) fn unique_deps(&self) -> Vec<JobId> {
        let mut out: Vec<JobId> = Vec::with_capacity(self.deps.len());
        for d in &self.deps {
            if !out.contains(d) {
                out.push(*d);
            }
        }
        out
    }
}

impl fmt::Debug for JobSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("JobSpec")
            .field("name", &self.name)
            .field("priority", &self.priority)
            .field("deps", &self.deps)
            .field("retries", &self.retries)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unique_deps_keeps_first_seen_order() {
        let a = JobId::from_raw(5);
        let b = JobId::from_raw(2);
        let spec = JobSpec::new("x", |_| Ok(String::new()))
            .after(a)
            .after_all([b, a, b]);
        assert_eq!(spec.deps().len(), 4);
        assert_eq!(spec.unique_deps(), vec![a, b]);
        assert!(format!("{spec:?}").contains("\"x\""));
    }
}
