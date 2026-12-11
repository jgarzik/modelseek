//! `jobgraph` — an in-process job scheduler with a worker pool, job
//! dependencies, priorities, retries, cooperative cancellation and
//! completion callbacks.
//!
//! # Overview
//!
//! A [`Scheduler`] owns a fixed pool of worker threads. Work is submitted as
//! a [`JobSpec`]: a named closure plus optional dependencies (ids of jobs that
//! were submitted earlier), a priority and a retry budget. Submitting returns
//! a [`JobId`] immediately; the job runs once all of its dependencies have
//! succeeded.
//!
//! ```
//! use jobgraph::{Config, JobSpec, Outcome, Scheduler};
//!
//! let sched = Scheduler::new(Config::default().workers(2));
//! let a = sched.submit(JobSpec::new("fetch", |_| Ok("42".to_string()))).unwrap();
//! let b = sched
//!     .submit(JobSpec::new("parse", move |ctx| {
//!         let raw = ctx.dep_output(a).unwrap();
//!         Ok(format!("parsed:{raw}"))
//!     }).after(a))
//!     .unwrap();
//! assert_eq!(sched.wait(b).unwrap(), Outcome::Succeeded("parsed:42".into()));
//! ```
//!
//! # Job life cycle
//!
//! ```text
//!  Pending ──(all deps succeeded)──> Queued ──(claimed by worker)──> Running
//!     │                                │                               │
//!     │ cancel / dep failed            │ cancel                        ├─> Succeeded
//!     v                                v                               ├─> Failed
//!  Cancelled / Skipped             Cancelled                           ├─> Cancelled
//!                                                                      └─> Queued (retry)
//! ```
//!
//! Semantics (all of these are relied upon by users):
//!
//! * **Dependencies.** A job may only depend on jobs that were already
//!   submitted (so the graph is always acyclic). Duplicate dependency ids
//!   are ignored. A dependency that has already finished when the dependent
//!   is submitted is handled exactly like one that finishes later.
//! * **Ordering.** A job starts only after *every* dependency reached
//!   `Succeeded`. Each attempt of a job runs at most once, on exactly one
//!   worker.
//! * **Failure propagation.** If any dependency ends `Failed`, `Cancelled`
//!   or `Skipped`, the dependent never runs and ends
//!   `Skipped { cause }`, where `cause` is the id of a dependency that did
//!   not succeed. Skipping propagates transitively.
//! * **Retries.** A job whose body returns `Err` (or panics) is re-queued
//!   while it has retry budget left (`retries(n)` allows `n` extra attempts),
//!   then ends `Failed(last_error)`. A panic is reported as an error whose
//!   message starts with `"panicked: "`.
//! * **Cancellation.** [`Handle::cancel`] on a `Pending` or `Queued` job ends
//!   it `Cancelled` immediately (its body never runs). On a `Running` job it
//!   sets the job's cancel token; if the body then returns `Err` the job ends
//!   `Cancelled` (no retry), if it returns `Ok` it ends `Succeeded`.
//!   Cancelling a finished job is a no-op that returns `false`.
//! * **Priorities.** Lanes `0..=MAX_PRIORITY`; higher runs first among
//!   queued jobs. A job inherits (raises) the priority of unfinished
//!   dependencies, transitively, so a high-priority job is not stuck behind
//!   a low-priority prerequisite.
//! * **Callbacks.** [`Handle::on_done`] runs a callback exactly once with the
//!   job's final [`Outcome`]: immediately on the calling thread if the job
//!   already finished, otherwise on the thread that finishes the job.
//! * **Waiting.** [`Handle::wait`] blocks until a job is finished.
//!   [`Handle::wait_all_timeout`] returns once every submitted job is
//!   finished *and* the callbacks registered before it finished have run.
//! * **Re-entrancy.** Job bodies and callbacks may freely call back into the
//!   scheduler (submit, cancel, wait on other jobs, register callbacks): no
//!   internal lock is held while user code runs, and jobs execute in
//!   parallel on all workers.
//! * **Shutdown.** [`Scheduler::shutdown`] (also run on drop) cancels every
//!   job that has not started, lets running jobs finish, and joins the
//!   workers. Submitting afterwards returns [`SubmitError::ShutDown`].

mod callbacks;
mod cancel;
mod config;
mod context;
mod deps;
mod error;
mod events;
mod id;
mod idle;
mod inner;
mod queue;
mod record;
mod scheduler;
mod spec;
mod stats;
mod status;
mod table;
mod worker;

pub use cancel::CancelToken;
pub use config::Config;
pub use context::JobContext;
pub use error::{SubmitError, WaitError};
pub use events::Event;
pub use id::JobId;
pub use scheduler::{Handle, Scheduler};
pub use spec::{JobResult, JobSpec, MAX_PRIORITY};
pub use stats::StatsSnapshot;
pub use status::{JobStatus, Outcome};
