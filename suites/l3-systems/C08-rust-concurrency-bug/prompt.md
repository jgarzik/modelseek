# Bug report: `jobgraph` loses work under load (jobs stuck in `Pending`, callbacks never fire)

This repository is `jobgraph`, our in-process job scheduler (worker pool + job
dependencies + priorities + retries + cancellation + completion callbacks). Its
intended semantics are documented at the top of `src/lib.rs`; the tests in
`tests/scheduler.rs` pass.

## What we see

Our ingestion service drives the scheduler hard: about ten producer threads
submit small jobs continuously, and most new jobs depend on one to three jobs
that were submitted *a moment earlier* — jobs that are usually still running,
or finishing right then. We run with 8–16 workers on a 24-core box.

1. **Jobs stuck forever in `Pending`.** Every few thousand submissions,
   `wait_all_timeout(...)` returns `Err(Timeout)` although all producers are
   done and the workers are idle. `debug_unfinished()` shows jobs in
   `Pending` whose dependencies have **all finished** (`Succeeded`, or
   `Failed`/`Cancelled`, in which case the job should have been `Skipped`).
   Everything that depends on such a job (directly or transitively) is stuck
   too. It never resolves by itself.
2. **Completion callbacks that never run.** A monitoring thread attaches
   `on_done` callbacks to jobs that were just submitted. A small fraction of
   the callbacks (a few dozen per hundred thousand) are never invoked, even
   though `status()` says the job finished, and `pending_callbacks()` stays
   above zero forever.

Neither happens in our single-threaded tests or at low load. It gets much more
frequent with more producer threads, more workers, and shorter jobs. We have
not seen crashes, and job bodies that do run produce correct results.

## What we need

Find and fix the root cause(s) in `src/` so that both symptoms are gone under
any amount of concurrency. Keep the public API and every documented behaviour
in `src/lib.rs` unchanged; the existing tests must keep passing. In particular,
after the fix:

- Every job reaches a final state: no job stays `Pending` once its dependencies
  have finished. A job still starts only after **all** of its dependencies
  succeeded, runs each attempt exactly once, and is `Skipped { cause }` (with
  `cause` = one of its dependencies that did not succeed) otherwise —
  regardless of whether a dependency finished before, during or after the
  dependent's `submit` call.
- Every callback passed to `on_done` runs **exactly once** with the job's final
  outcome, whether it was registered before, during or after the job finished;
  `wait_all_timeout` returns only after those callbacks have run.
- Cancellation, retries, priorities (including priority inheritance),
  shutdown, events and stats keep working as documented.
- The scheduler must stay concurrent and re-entrant: jobs keep executing in
  parallel on all workers (N workers must be able to run N jobs at the same
  time), and job bodies and callbacks may call back into the scheduler
  (`submit`, `cancel`, `status`, `outcome`, `on_done`, `wait_timeout`, ...)
  without deadlocking. Do not hold internal locks while user code runs, and do
  not introduce lock-ordering deadlocks.

We will verify with heavy multi-threaded stress tests (many producers, workers,
cancellers and callback registrars at once, run repeatedly), so a fix that
only makes the problem rarer is not enough. Only change files under `src/`.
