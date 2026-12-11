//! Public front end.

use crate::callbacks::Callback;
use crate::config::Config;
use crate::deps;
use crate::error::{SubmitError, WaitError};
use crate::events::Event;
use crate::id::JobId;
use crate::inner::Inner;
use crate::record::JobRecord;
use crate::spec::{JobSpec, MAX_PRIORITY};
use crate::stats::StatsSnapshot;
use crate::status::{JobStatus, Outcome};
use crate::worker::spawn_workers;
use std::collections::HashSet;
use std::ops::Deref;
use std::sync::atomic::Ordering;
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// A cloneable handle to a scheduler. Handles do not keep the worker pool
/// alive: once the owning [`Scheduler`] shuts down, submissions through any
/// handle fail with [`SubmitError::ShutDown`].
#[derive(Clone)]
pub struct Handle {
    inner: Arc<Inner>,
}

/// Owns the worker pool. Dereferences to [`Handle`] for the job API.
pub struct Scheduler {
    handle: Handle,
    workers: Mutex<Vec<JoinHandle<()>>>,
}

impl Scheduler {
    /// Start a scheduler with `config.workers` worker threads.
    pub fn new(config: Config) -> Self {
        let inner = Arc::new(Inner::new(config));
        let workers = spawn_workers(&inner);
        Scheduler {
            handle: Handle { inner },
            workers: Mutex::new(workers),
        }
    }

    /// A cloneable handle (e.g. to move into other threads).
    pub fn handle(&self) -> Handle {
        self.handle.clone()
    }

    /// Cancel every job that has not started, let running jobs finish, and
    /// join the workers. Idempotent.
    pub fn shutdown(&self) {
        let inner = &self.handle.inner;
        inner.shutting_down.store(true, Ordering::SeqCst);
        // A submit that passed its shutdown check before the flag was set
        // must be fully registered before we look for jobs to cancel.
        while inner.submits_in_progress.load(Ordering::SeqCst) != 0 {
            std::thread::yield_now();
        }
        let mut records = inner.table.snapshot();
        records.sort_by_key(|r| r.id);
        for rec in records {
            if !rec.status().is_terminal() {
                self.handle.cancel_record(&rec);
            }
        }
        let workers = std::mem::take(&mut *self.workers.lock().unwrap_or_else(|p| p.into_inner()));
        if workers.is_empty() {
            return;
        }
        // Running jobs may still finish (and release nothing, since every
        // dependent was cancelled above); wait for them before closing.
        let _ = inner.outstanding.wait_zero(None);
        inner.queue.close();
        for w in workers {
            let _ = w.join();
        }
    }
}

impl Drop for Scheduler {
    fn drop(&mut self) {
        self.shutdown();
    }
}

impl Deref for Scheduler {
    type Target = Handle;

    fn deref(&self) -> &Handle {
        &self.handle
    }
}

/// Decrements `submits_in_progress` when a `submit` call returns.
struct SubmitGuard<'a>(&'a Inner);

impl Drop for SubmitGuard<'_> {
    fn drop(&mut self) {
        self.0.submits_in_progress.fetch_sub(1, Ordering::SeqCst);
    }
}

impl Handle {
    pub(crate) fn from_inner(inner: Arc<Inner>) -> Self {
        Handle { inner }
    }

    /// Submit a job. Its dependencies must already have been submitted to
    /// this scheduler. Returns the new job's id.
    pub fn submit(&self, spec: JobSpec) -> Result<JobId, SubmitError> {
        let inner = &self.inner;
        inner.submits_in_progress.fetch_add(1, Ordering::SeqCst);
        let _in_progress = SubmitGuard(inner);
        if inner.shutting_down.load(Ordering::SeqCst) {
            return Err(SubmitError::ShutDown);
        }
        if spec.priority > MAX_PRIORITY {
            return Err(SubmitError::InvalidPriority(spec.priority));
        }
        let dep_ids = spec.unique_deps();
        let mut dep_recs = Vec::with_capacity(dep_ids.len());
        for d in &dep_ids {
            match inner.table.get(*d) {
                Some(r) => dep_recs.push(r),
                None => return Err(SubmitError::UnknownDependency(*d)),
            }
        }

        let id = inner.ids.next_id();
        let priority = spec.priority;
        let rec = Arc::new(JobRecord::new(id, spec, dep_ids, inner.config.default_retries));
        inner.outstanding.inc();
        inner.stats.on_submit();
        inner.table.insert(rec.clone());
        inner.events.emit(|| Event::Submitted { id });

        for dep in &dep_recs {
            match dep.status() {
                JobStatus::Succeeded => {
                    deps::release_one(inner, &rec);
                }
                s if s.is_unsuccessful_end() => {
                    let skipped = Outcome::Skipped { cause: dep.id };
                    deps::finish(inner, &rec, skipped, |s| s == JobStatus::Pending);
                    return Ok(id);
                }
                _ => {
                    // Still in flight: make sure it is not starved by
                    // lower-priority work, then ask to be told when it ends.
                    self.inherit_priority(dep, priority);
                    dep.add_dependent(id);
                }
            }
        }

        // Drop the submission guard; queues the job if nothing is pending.
        deps::release_one(inner, &rec);
        Ok(id)
    }

    /// Raise `start` (and, transitively, its unfinished dependencies) to at
    /// least `priority`. Queued jobs get a fresh entry in the higher lane;
    /// the old entry becomes stale and is skipped by the queue.
    fn inherit_priority(&self, start: &Arc<JobRecord>, priority: u8) {
        if start.priority() >= priority {
            return;
        }
        let inner = &self.inner;
        let mut stack = vec![start.clone()];
        let mut seen = HashSet::new();
        while let Some(rec) = stack.pop() {
            if !seen.insert(rec.id) {
                continue;
            }
            let old = rec.priority.fetch_max(priority, Ordering::AcqRel);
            if old >= priority {
                // Its own dependencies were raised when it got `old`.
                continue;
            }
            match rec.status() {
                JobStatus::Queued => {
                    if inner.queue.push(priority, rec.clone()) {
                        inner.stats.on_boost();
                    }
                }
                JobStatus::Pending => {
                    for d in &rec.deps {
                        if let Some(r) = inner.table.get(*d) {
                            stack.push(r);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    /// Request cancellation. Returns `false` if the job is unknown or has
    /// already finished; `true` otherwise (the job is now `Cancelled`, or it
    /// is running and its cancel token has been set).
    pub fn cancel(&self, id: JobId) -> bool {
        match self.inner.table.get(id) {
            Some(rec) => self.cancel_record(&rec),
            None => false,
        }
    }

    pub(crate) fn cancel_record(&self, rec: &Arc<JobRecord>) -> bool {
        rec.token.cancel();
        if deps::finish(&self.inner, rec, Outcome::Cancelled, |s| {
            matches!(s, JobStatus::Pending | JobStatus::Queued)
        }) {
            return true;
        }
        rec.status() == JobStatus::Running
    }

    /// Run `callback` exactly once with the job's final outcome: right now
    /// on this thread if the job already finished, otherwise on the thread
    /// that finishes it.
    pub fn on_done<F>(&self, id: JobId, callback: F) -> Result<(), WaitError>
    where
        F: FnOnce(JobId, &Outcome) + Send + 'static,
    {
        let rec = self.inner.table.get(id).ok_or(WaitError::UnknownJob(id))?;
        match rec.outcome() {
            Some(outcome) => callback(id, &outcome),
            None => {
                let cb: Callback = Box::new(callback);
                self.inner.callbacks.add(id, cb);
            }
        }
        Ok(())
    }

    /// Block until the job finishes and return its outcome.
    pub fn wait(&self, id: JobId) -> Result<Outcome, WaitError> {
        let rec = self.inner.table.get(id).ok_or(WaitError::UnknownJob(id))?;
        rec.wait_done(None).ok_or(WaitError::Timeout)
    }

    /// Like [`Handle::wait`] but gives up after `timeout`.
    pub fn wait_timeout(&self, id: JobId, timeout: Duration) -> Result<Outcome, WaitError> {
        let rec = self.inner.table.get(id).ok_or(WaitError::UnknownJob(id))?;
        rec.wait_done(Some(Instant::now() + timeout))
            .ok_or(WaitError::Timeout)
    }

    /// Block until every submitted job has finished.
    pub fn wait_all(&self) {
        self.inner.outstanding.wait_zero(None);
    }

    /// Like [`Handle::wait_all`] but gives up after `timeout`.
    pub fn wait_all_timeout(&self, timeout: Duration) -> Result<(), WaitError> {
        if self
            .inner
            .outstanding
            .wait_zero(Some(Instant::now() + timeout))
        {
            Ok(())
        } else {
            Err(WaitError::Timeout)
        }
    }

    /// Current status, or `None` for an unknown id.
    pub fn status(&self, id: JobId) -> Option<JobStatus> {
        self.inner.table.get(id).map(|r| r.status())
    }

    /// Final outcome, or `None` if unknown or unfinished.
    pub fn outcome(&self, id: JobId) -> Option<Outcome> {
        self.inner.table.get(id).and_then(|r| r.outcome())
    }

    /// Attempts started so far.
    pub fn attempts(&self, id: JobId) -> Option<u32> {
        self.inner.table.get(id).map(|r| r.attempts())
    }

    /// Effective (possibly inherited) priority.
    pub fn priority(&self, id: JobId) -> Option<u8> {
        self.inner.table.get(id).map(|r| r.priority())
    }

    /// Ids of all jobs that have not finished, ascending.
    pub fn unfinished(&self) -> Vec<JobId> {
        let mut v: Vec<JobId> = self
            .inner
            .table
            .snapshot()
            .into_iter()
            .filter(|r| !r.status().is_terminal())
            .map(|r| r.id)
            .collect();
        v.sort();
        v
    }

    /// Human-readable dump of unfinished jobs (for debugging hangs).
    pub fn debug_unfinished(&self) -> String {
        let mut out = String::new();
        for id in self.unfinished().into_iter().take(32) {
            if let Some(r) = self.inner.table.get(id) {
                out.push_str(&format!(
                    "{} {:?} name={} pending={} deps={:?} dependents={} age={:?}\n",
                    id,
                    r.status(),
                    r.name,
                    r.pending.load(Ordering::Acquire),
                    r.deps,
                    r.dependent_count(),
                    r.submitted_at.elapsed(),
                ));
            }
        }
        out
    }

    /// Number of unfinished jobs.
    pub fn in_flight(&self) -> usize {
        self.inner.outstanding.get()
    }

    /// Number of jobs ever submitted.
    pub fn job_count(&self) -> usize {
        self.inner.table.len()
    }

    /// Entries in the ready queue (stale entries included).
    pub fn queue_len(&self) -> usize {
        self.inner.queue.len()
    }

    /// Callbacks registered and not yet run.
    pub fn pending_callbacks(&self) -> usize {
        self.inner.callbacks.pending()
    }

    /// Counter snapshot.
    pub fn stats(&self) -> StatsSnapshot {
        self.inner.stats.snapshot()
    }

    /// Subscribe to the event stream. Events are delivered in the order
    /// they happen per job; dropping the receiver unsubscribes.
    pub fn subscribe(&self) -> Receiver<Event> {
        self.inner.events.subscribe()
    }

    /// Ids issued so far.
    pub fn ids_issued(&self) -> u64 {
        self.inner.ids.issued()
    }
}
