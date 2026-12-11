//! Scheduler configuration.

use std::thread;

/// Construction-time settings for a [`crate::Scheduler`].
#[derive(Clone, Debug)]
pub struct Config {
    pub(crate) workers: usize,
    pub(crate) thread_name: String,
    pub(crate) default_retries: u32,
}

impl Default for Config {
    fn default() -> Self {
        let workers = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        Config {
            workers,
            thread_name: "jobgraph-worker".to_string(),
            default_retries: 0,
        }
    }
}

impl Config {
    /// Number of worker threads (at least 1).
    pub fn workers(mut self, n: usize) -> Self {
        self.workers = n.max(1);
        self
    }

    /// Prefix used to name worker threads (`<prefix>-<index>`).
    pub fn thread_name(mut self, prefix: impl Into<String>) -> Self {
        self.thread_name = prefix.into();
        self
    }

    /// Retry budget applied to specs that do not call `JobSpec::retries`.
    pub fn default_retries(mut self, n: u32) -> Self {
        self.default_retries = n;
        self
    }

    /// Configured worker count.
    pub fn worker_count(&self) -> usize {
        self.workers
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workers_is_at_least_one() {
        assert_eq!(Config::default().workers(0).worker_count(), 1);
        assert_eq!(Config::default().workers(7).worker_count(), 7);
    }
}
