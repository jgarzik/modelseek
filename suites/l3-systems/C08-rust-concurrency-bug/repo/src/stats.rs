//! Lock-free counters.

use crate::status::Outcome;
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Default)]
pub(crate) struct Stats {
    submitted: AtomicU64,
    started: AtomicU64,
    succeeded: AtomicU64,
    failed: AtomicU64,
    cancelled: AtomicU64,
    skipped: AtomicU64,
    retries: AtomicU64,
    panics: AtomicU64,
    boosts: AtomicU64,
}

/// Point-in-time copy of the scheduler's counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StatsSnapshot {
    /// Jobs accepted by `submit`.
    pub submitted: u64,
    /// Attempts started by workers (retries count again).
    pub started: u64,
    /// Jobs that ended `Succeeded`.
    pub succeeded: u64,
    /// Jobs that ended `Failed`.
    pub failed: u64,
    /// Jobs that ended `Cancelled`.
    pub cancelled: u64,
    /// Jobs that ended `Skipped`.
    pub skipped: u64,
    /// Attempts that were retried.
    pub retries: u64,
    /// Attempts that panicked.
    pub panics: u64,
    /// Queued jobs whose priority was raised by inheritance.
    pub boosts: u64,
}

impl StatsSnapshot {
    /// Jobs that reached a final state.
    pub fn finished(&self) -> u64 {
        self.succeeded + self.failed + self.cancelled + self.skipped
    }
}

impl Stats {
    pub(crate) fn on_submit(&self) {
        self.submitted.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn on_start(&self) {
        self.started.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn on_retry(&self) {
        self.retries.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn on_panic(&self) {
        self.panics.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn on_boost(&self) {
        self.boosts.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn on_finish(&self, outcome: &Outcome) {
        let c = match outcome {
            Outcome::Succeeded(_) => &self.succeeded,
            Outcome::Failed(_) => &self.failed,
            Outcome::Cancelled => &self.cancelled,
            Outcome::Skipped { .. } => &self.skipped,
        };
        c.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn snapshot(&self) -> StatsSnapshot {
        StatsSnapshot {
            submitted: self.submitted.load(Ordering::Relaxed),
            started: self.started.load(Ordering::Relaxed),
            succeeded: self.succeeded.load(Ordering::Relaxed),
            failed: self.failed.load(Ordering::Relaxed),
            cancelled: self.cancelled.load(Ordering::Relaxed),
            skipped: self.skipped.load(Ordering::Relaxed),
            retries: self.retries.load(Ordering::Relaxed),
            panics: self.panics.load(Ordering::Relaxed),
            boosts: self.boosts.load(Ordering::Relaxed),
        }
    }
}
