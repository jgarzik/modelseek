//! Worker threads: claim queued jobs, run them, report the result.

use crate::context::JobContext;
use crate::deps;
use crate::events::Event;
use crate::inner::Inner;
use crate::record::JobRecord;
use crate::scheduler::Handle;
use crate::spec::JobResult;
use crate::status::{JobStatus, Outcome};
use std::any::Any;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

pub(crate) fn spawn_workers(inner: &Arc<Inner>) -> Vec<JoinHandle<()>> {
    (0..inner.config.workers)
        .map(|idx| {
            let inner = inner.clone();
            thread::Builder::new()
                .name(format!("{}-{}", inner.config.thread_name, idx))
                .spawn(move || worker_loop(inner))
                .expect("failed to spawn worker thread")
        })
        .collect()
}

fn worker_loop(inner: Arc<Inner>) {
    while let Some((rec, attempt)) = inner.queue.pop_claim() {
        run_attempt(&inner, &rec, attempt);
    }
}

fn panic_message(payload: &(dyn Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "non-string panic payload".to_string()
    }
}

fn is_running(s: JobStatus) -> bool {
    s == JobStatus::Running
}

/// Execute one attempt of a claimed (`Running`) job.
fn run_attempt(inner: &Arc<Inner>, rec: &Arc<JobRecord>, attempt: u32) {
    inner.stats.on_start();
    inner.events.emit(|| Event::Started { id: rec.id, attempt });

    if rec.token.is_cancelled() {
        deps::finish(inner, rec, Outcome::Cancelled, is_running);
        return;
    }
    let Some(mut body) = rec.take_body() else {
        // Only possible if the job was finished concurrently.
        return;
    };

    let ctx = JobContext::new(
        rec.id,
        rec.name.clone(),
        attempt,
        rec.deps.clone(),
        rec.token.clone(),
        Handle::from_inner(inner.clone()),
    );
    let result: JobResult = match catch_unwind(AssertUnwindSafe(|| body(&ctx))) {
        Ok(r) => r,
        Err(payload) => {
            inner.stats.on_panic();
            Err(format!("panicked: {}", panic_message(payload.as_ref())))
        }
    };
    drop(ctx);

    match result {
        Ok(output) => {
            drop(body);
            deps::finish(inner, rec, Outcome::Succeeded(output), is_running);
        }
        Err(_) if rec.token.is_cancelled() => {
            drop(body);
            deps::finish(inner, rec, Outcome::Cancelled, is_running);
        }
        Err(error) if attempt <= rec.max_retries => {
            rec.restore_body(body);
            inner.stats.on_retry();
            inner.events.emit(|| Event::Retrying {
                id: rec.id,
                attempt,
                error: error.clone(),
            });
            requeue(inner, rec, error);
        }
        Err(error) => {
            drop(body);
            deps::finish(inner, rec, Outcome::Failed(error), is_running);
        }
    }
}

/// Put a failed job back into the queue for another attempt.
fn requeue(inner: &Arc<Inner>, rec: &Arc<JobRecord>, error: String) {
    if !rec.transition(JobStatus::Running, JobStatus::Queued) {
        return;
    }
    if !inner.queue.push(rec.priority(), rec.clone()) {
        // Shutting down: report the last error instead of retrying.
        deps::finish(inner, rec, Outcome::Failed(error), |s| s == JobStatus::Queued);
    }
}
