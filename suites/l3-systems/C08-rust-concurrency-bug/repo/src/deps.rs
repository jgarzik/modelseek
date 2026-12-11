//! Completion handling: recording final outcomes and releasing (or
//! skipping) the jobs that depend on them.

use crate::callbacks::run_callbacks;
use crate::events::Event;
use crate::inner::Inner;
use crate::record::JobRecord;
use crate::status::{JobStatus, Outcome};
use std::sync::atomic::Ordering;
use std::sync::Arc;

/// Finish `rec` with `outcome` if its current status satisfies `allowed`
/// (and it is not finished already). Then, for every job that reached a
/// final state as a consequence (transitive skips included):
///
/// 1. wake `wait`ers (done inside `JobRecord::finish_if`),
/// 2. run its completion callbacks,
/// 3. release its dependents (on success) or skip them (otherwise),
/// 4. decrement the outstanding-job count.
///
/// Returns whether `rec` itself was finished by this call. No lock is held
/// while callbacks run.
pub(crate) fn finish<F>(inner: &Arc<Inner>, rec: &Arc<JobRecord>, outcome: Outcome, allowed: F) -> bool
where
    F: Fn(JobStatus) -> bool,
{
    if !rec.finish_if(&outcome, allowed) {
        return false;
    }
    let mut work: Vec<(Arc<JobRecord>, Outcome)> = vec![(rec.clone(), outcome)];
    while let Some((job, out)) = work.pop() {
        after_finish(inner, &job, &out, &mut work);
    }
    true
}

/// Bookkeeping for a job that has just been moved to a final state.
fn after_finish(
    inner: &Arc<Inner>,
    job: &Arc<JobRecord>,
    out: &Outcome,
    work: &mut Vec<(Arc<JobRecord>, Outcome)>,
) {
    let dependents = job.take_dependents();
    let cbs = inner.callbacks.take(job.id);
    job.discard_body();
    inner.stats.on_finish(out);
    run_callbacks(job.id, out, cbs);

    for dep_id in dependents {
        let Some(child) = inner.table.get(dep_id) else {
            continue;
        };
        if out.is_success() {
            release_one(inner, &child);
        } else {
            let skipped = Outcome::Skipped { cause: job.id };
            if child.finish_if(&skipped, |s| !s.is_terminal()) {
                work.push((child, skipped));
            }
        }
    }

    inner.events.emit(|| Event::Finished {
        id: job.id,
        outcome: out.clone(),
    });
    inner.outstanding.dec();
}

/// One prerequisite of `rec` is satisfied (a dependency succeeded, or the
/// submission guard was dropped). Queue the job when none remain.
pub(crate) fn release_one(inner: &Arc<Inner>, rec: &Arc<JobRecord>) {
    let prev = rec.pending.fetch_sub(1, Ordering::AcqRel);
    debug_assert!(prev > 0, "pending underflow on {}", rec.id);
    if prev == 1 {
        make_ready(inner, rec);
    }
}

/// `Pending -> Queued` and push onto the ready queue.
fn make_ready(inner: &Arc<Inner>, rec: &Arc<JobRecord>) {
    if !rec.transition(JobStatus::Pending, JobStatus::Queued) {
        // Cancelled or skipped while waiting.
        return;
    }
    if !inner.queue.push(rec.priority(), rec.clone()) {
        // Shutting down: the queue no longer accepts work.
        finish(inner, rec, Outcome::Cancelled, |s| s == JobStatus::Queued);
    }
}
