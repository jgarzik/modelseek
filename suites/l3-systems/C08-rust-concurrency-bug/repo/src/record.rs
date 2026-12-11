//! Per-job bookkeeping shared between the scheduler front end and workers.

use crate::cancel::CancelToken;
use crate::id::JobId;
use crate::spec::{JobBody, JobSpec};
use crate::status::{JobStatus, Outcome};
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::Instant;

/// Mutable life-cycle state of a job, guarded by `JobRecord::slot`.
#[derive(Debug)]
pub(crate) struct Slot {
    pub(crate) status: JobStatus,
    pub(crate) outcome: Option<Outcome>,
    pub(crate) attempts: u32,
}

/// Everything the scheduler knows about one job.
pub(crate) struct JobRecord {
    pub(crate) id: JobId,
    pub(crate) name: String,
    pub(crate) deps: Vec<JobId>,
    pub(crate) max_retries: u32,
    /// Effective priority; only ever raised (priority inheritance).
    pub(crate) priority: AtomicU8,
    /// Unfinished dependencies + 1 submission guard. The job becomes ready
    /// when this drops to zero.
    pub(crate) pending: AtomicUsize,
    pub(crate) token: CancelToken,
    pub(crate) submitted_at: Instant,
    slot: Mutex<Slot>,
    done: Condvar,
    /// Jobs that must be notified when this job finishes.
    dependents: Mutex<Vec<JobId>>,
    body: Mutex<Option<JobBody>>,
}

impl JobRecord {
    pub(crate) fn new(id: JobId, spec: JobSpec, deps: Vec<JobId>, default_retries: u32) -> Self {
        let pending = deps.len() + 1;
        JobRecord {
            id,
            name: spec.name,
            deps,
            max_retries: spec.retries.unwrap_or(default_retries),
            priority: AtomicU8::new(spec.priority),
            pending: AtomicUsize::new(pending),
            token: CancelToken::new(),
            submitted_at: Instant::now(),
            slot: Mutex::new(Slot {
                status: JobStatus::Pending,
                outcome: None,
                attempts: 0,
            }),
            done: Condvar::new(),
            dependents: Mutex::new(Vec::new()),
            body: Mutex::new(Some(spec.body)),
        }
    }

    pub(crate) fn lock_slot(&self) -> MutexGuard<'_, Slot> {
        self.slot.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Current status (snapshot).
    pub(crate) fn status(&self) -> JobStatus {
        self.lock_slot().status
    }

    /// Final outcome, if finished.
    pub(crate) fn outcome(&self) -> Option<Outcome> {
        self.lock_slot().outcome.clone()
    }

    pub(crate) fn attempts(&self) -> u32 {
        self.lock_slot().attempts
    }

    pub(crate) fn priority(&self) -> u8 {
        self.priority.load(Ordering::Acquire)
    }

    /// Move `Queued -> Running` and count the attempt. Returns the attempt
    /// number, or `None` if the job is no longer queued (stale queue entry).
    pub(crate) fn try_claim(&self) -> Option<u32> {
        let mut slot = self.lock_slot();
        if slot.status != JobStatus::Queued {
            return None;
        }
        slot.status = JobStatus::Running;
        slot.attempts += 1;
        Some(slot.attempts)
    }

    /// Move `from -> to` if the job is currently in `from`.
    pub(crate) fn transition(&self, from: JobStatus, to: JobStatus) -> bool {
        let mut slot = self.lock_slot();
        if slot.status != from {
            return false;
        }
        slot.status = to;
        true
    }

    /// Record the final outcome if `allowed(current status)` holds and the
    /// job is not already finished. Wakes all waiters. Returns whether this
    /// call performed the transition.
    pub(crate) fn finish_if<F>(&self, outcome: &Outcome, allowed: F) -> bool
    where
        F: Fn(JobStatus) -> bool,
    {
        let mut slot = self.lock_slot();
        if slot.status.is_terminal() || !allowed(slot.status) {
            return false;
        }
        slot.status = outcome.status();
        slot.outcome = Some(outcome.clone());
        drop(slot);
        self.done.notify_all();
        true
    }

    /// Block until finished, or until `deadline` passes.
    pub(crate) fn wait_done(&self, deadline: Option<Instant>) -> Option<Outcome> {
        let mut slot = self.lock_slot();
        loop {
            if let Some(o) = &slot.outcome {
                return Some(o.clone());
            }
            match deadline {
                None => {
                    slot = self.done.wait(slot).unwrap_or_else(|p| p.into_inner());
                }
                Some(d) => {
                    let now = Instant::now();
                    if now >= d {
                        return None;
                    }
                    slot = self
                        .done
                        .wait_timeout(slot, d - now)
                        .unwrap_or_else(|p| p.into_inner())
                        .0;
                }
            }
        }
    }

    /// Remember that `dependent` waits for this job.
    pub(crate) fn add_dependent(&self, dependent: JobId) {
        self.dependents
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(dependent);
    }

    /// Remove and return all registered dependents.
    pub(crate) fn take_dependents(&self) -> Vec<JobId> {
        std::mem::take(&mut *self.dependents.lock().unwrap_or_else(|p| p.into_inner()))
    }

    /// Number of dependents currently registered (diagnostics).
    pub(crate) fn dependent_count(&self) -> usize {
        self.dependents
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .len()
    }

    /// Take the body out for execution.
    pub(crate) fn take_body(&self) -> Option<JobBody> {
        self.body.lock().unwrap_or_else(|p| p.into_inner()).take()
    }

    /// Put the body back after a failed attempt so it can be retried.
    pub(crate) fn restore_body(&self, body: JobBody) {
        *self.body.lock().unwrap_or_else(|p| p.into_inner()) = Some(body);
    }

    /// Drop the body (job finished without needing it again).
    pub(crate) fn discard_body(&self) {
        let body = self.take_body();
        drop(body);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec() -> JobRecord {
        let spec = JobSpec::new("t", |_| Ok("done".into()));
        JobRecord::new(JobId::from_raw(1), spec, vec![], 0)
    }

    #[test]
    fn claim_only_from_queued() {
        let r = rec();
        assert_eq!(r.try_claim(), None);
        assert!(r.transition(JobStatus::Pending, JobStatus::Queued));
        assert_eq!(r.try_claim(), Some(1));
        assert_eq!(r.status(), JobStatus::Running);
        assert_eq!(r.try_claim(), None);
    }

    #[test]
    fn finish_is_first_wins() {
        let r = rec();
        assert!(r.finish_if(&Outcome::Cancelled, |_| true));
        assert!(!r.finish_if(&Outcome::Succeeded("x".into()), |_| true));
        assert_eq!(r.outcome(), Some(Outcome::Cancelled));
        assert_eq!(r.wait_done(None), Some(Outcome::Cancelled));
    }

    #[test]
    fn wait_done_times_out() {
        let r = rec();
        let d = Instant::now() + std::time::Duration::from_millis(10);
        assert_eq!(r.wait_done(Some(d)), None);
    }
}
