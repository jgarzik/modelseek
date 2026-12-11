//! Behavioural tests for the public API.

use jobgraph::{Config, Event, JobId, JobSpec, JobStatus, Outcome, Scheduler, StatsSnapshot, SubmitError, WaitError};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const T: Duration = Duration::from_secs(10);

// ---- grader-owned renderers: compare std types only ----

fn oc(o: &Outcome) -> String {
    match o {
        Outcome::Succeeded(s) => format!("ok:{s}"),
        Outcome::Failed(e) => format!("failed:{e}"),
        Outcome::Cancelled => "cancelled".to_string(),
        Outcome::Skipped { cause } => format!("skipped:{}", cause.as_u64()),
    }
}

fn oco(o: Option<Outcome>) -> String {
    o.map(|o| oc(&o)).unwrap_or_else(|| "none".to_string())
}

fn wr(r: Result<Outcome, WaitError>) -> String {
    match r {
        Ok(o) => oc(&o),
        Err(WaitError::Timeout) => "timeout".to_string(),
        Err(WaitError::UnknownJob(id)) => format!("unknown:{}", id.as_u64()),
    }
}

fn st(s: Option<JobStatus>) -> &'static str {
    match s {
        None => "none",
        Some(JobStatus::Pending) => "pending",
        Some(JobStatus::Queued) => "queued",
        Some(JobStatus::Running) => "running",
        Some(JobStatus::Succeeded) => "succeeded",
        Some(JobStatus::Failed) => "failed",
        Some(JobStatus::Cancelled) => "cancelled",
        Some(JobStatus::Skipped) => "skipped",
    }
}

fn ev(e: &Event) -> String {
    match e {
        Event::Submitted { id } => format!("submitted:{}", id.as_u64()),
        Event::Started { id, attempt } => format!("started:{}:{attempt}", id.as_u64()),
        Event::Retrying { id, attempt, error } => format!("retrying:{}:{attempt}:{error}", id.as_u64()),
        Event::Finished { id, outcome } => format!("finished:{}:{}", id.as_u64(), oc(outcome)),
    }
}

fn ev_id(e: &Event) -> u64 {
    match e {
        Event::Submitted { id } | Event::Started { id, .. } | Event::Retrying { id, .. } | Event::Finished { id, .. } => id.as_u64(),
    }
}

fn finished(st: &StatsSnapshot) -> u64 {
    st.succeeded + st.failed + st.cancelled + st.skipped
}

fn sk(id: JobId) -> String {
    format!("skipped:{}", id.as_u64())
}

fn sched(workers: usize) -> Scheduler {
    Scheduler::new(Config::default().workers(workers))
}

fn ok(s: &str) -> impl FnMut(&jobgraph::JobContext) -> jobgraph::JobResult + Send + 'static {
    let s = s.to_string();
    move |_| Ok(s.clone())
}

/// A gate that jobs block on until the test opens it.
#[derive(Clone, Default)]
struct Gate(Arc<(Mutex<bool>, std::sync::Condvar)>);

impl Gate {
    fn open(&self) {
        *self.0 .0.lock().unwrap() = true;
        self.0 .1.notify_all();
    }
    fn wait(&self) {
        let mut g = self.0 .0.lock().unwrap();
        let deadline = Instant::now() + T;
        while !*g {
            let now = Instant::now();
            assert!(now < deadline, "gate never opened");
            g = self.0 .1.wait_timeout(g, deadline - now).unwrap().0;
        }
    }
}

#[test]
fn single_job_succeeds() {
    let s = sched(2);
    let id = s.submit(JobSpec::new("one", ok("hello"))).unwrap();
    assert_eq!(wr(s.wait_timeout(id, T)), "ok:hello");
    assert_eq!(st(s.status(id)), "succeeded");
    assert_eq!(s.attempts(id), Some(1));
}

#[test]
fn chain_passes_outputs_in_order() {
    let s = sched(4);
    let a = s.submit(JobSpec::new("a", ok("1"))).unwrap();
    let b = s
        .submit(JobSpec::new("b", move |ctx| Ok(format!("{}2", ctx.dep_output(a).unwrap()))).after(a))
        .unwrap();
    let c = s
        .submit(JobSpec::new("c", move |ctx| Ok(format!("{}3", ctx.dep_output(b).unwrap()))).after(b))
        .unwrap();
    assert_eq!(wr(s.wait_timeout(c, T)), "ok:123");
}

#[test]
fn diamond_runs_join_after_both_branches() {
    let s = sched(4);
    let log = Arc::new(Mutex::new(Vec::new()));
    let mk = |name: &'static str| {
        let log = log.clone();
        move |_: &jobgraph::JobContext| {
            log.lock().unwrap().push(name);
            Ok(name.to_string())
        }
    };
    let root = s.submit(JobSpec::new("root", mk("root"))).unwrap();
    let l = s.submit(JobSpec::new("l", mk("l")).after(root)).unwrap();
    let r = s.submit(JobSpec::new("r", mk("r")).after(root)).unwrap();
    let join = s.submit(JobSpec::new("join", mk("join")).after_all([l, r, l])).unwrap();
    assert!(wr(s.wait_timeout(join, T)).starts_with("ok:"));
    let log = log.lock().unwrap();
    assert_eq!(log.len(), 4);
    assert_eq!(log[0], "root");
    assert_eq!(log[3], "join");
}

#[test]
fn dependency_already_finished_at_submit() {
    let s = sched(2);
    let a = s.submit(JobSpec::new("a", ok("x"))).unwrap();
    s.wait_timeout(a, T).unwrap();
    let b = s.submit(JobSpec::new("b", ok("y")).after(a)).unwrap();
    assert_eq!(wr(s.wait_timeout(b, T)), "ok:y");
}

#[test]
fn failure_skips_dependents_transitively() {
    let s = sched(2);
    let a = s.submit(JobSpec::new("a", |_| Err("boom".to_string()))).unwrap();
    let b = s.submit(JobSpec::new("b", ok("b")).after(a)).unwrap();
    let c = s.submit(JobSpec::new("c", ok("c")).after(b)).unwrap();
    assert_eq!(wr(s.wait_timeout(a, T)), "failed:boom");
    assert_eq!(wr(s.wait_timeout(b, T)), sk(a));
    assert_eq!(wr(s.wait_timeout(c, T)), sk(b));
    // Submitting after the failure is visible also skips.
    let d = s.submit(JobSpec::new("d", ok("d")).after(c)).unwrap();
    assert_eq!(wr(s.wait_timeout(d, T)), sk(c));
    // Counters are settled once every job is fully finished.
    s.wait_all_timeout(T).unwrap();
    let st = s.stats();
    assert_eq!(st.failed, 1);
    assert_eq!(st.skipped, 3);
}

#[test]
fn retries_then_succeeds() {
    let s = sched(2);
    let id = s
        .submit(
            JobSpec::new("flaky", |ctx| {
                if ctx.attempt() < 3 {
                    Err(format!("attempt {}", ctx.attempt()))
                } else {
                    Ok("finally".into())
                }
            })
            .retries(5),
        )
        .unwrap();
    assert_eq!(wr(s.wait_timeout(id, T)), "ok:finally");
    assert_eq!(s.attempts(id), Some(3));
    assert_eq!(s.stats().retries, 2);
}

#[test]
fn retries_exhausted_reports_last_error() {
    let s = Scheduler::new(Config::default().workers(2).default_retries(1));
    let id = s
        .submit(JobSpec::new("bad", |ctx| Err(format!("e{}", ctx.attempt()))))
        .unwrap();
    assert_eq!(wr(s.wait_timeout(id, T)), "failed:e2");
}

#[test]
fn panic_is_captured_as_failure() {
    let s = sched(1);
    let id = s
        .submit(JobSpec::new("p", |_| -> jobgraph::JobResult { panic!("kaboom") }))
        .unwrap();
    assert_eq!(wr(s.wait_timeout(id, T)), "failed:panicked: kaboom");
    // The worker survived.
    let id2 = s.submit(JobSpec::new("after", ok("fine"))).unwrap();
    assert_eq!(wr(s.wait_timeout(id2, T)), "ok:fine");
    assert_eq!(s.stats().panics, 1);
}

#[test]
fn cancel_pending_job_skips_dependents() {
    let s = sched(1);
    let gate = Gate::default();
    let g = gate.clone();
    let blocker = s
        .submit(JobSpec::new("blocker", move |_| {
            g.wait();
            Ok("b".into())
        }))
        .unwrap();
    let mid = s.submit(JobSpec::new("mid", ok("m")).after(blocker)).unwrap();
    let leaf = s.submit(JobSpec::new("leaf", ok("l")).after(mid)).unwrap();
    assert!(s.cancel(mid));
    assert_eq!(oco(s.outcome(mid)), "cancelled");
    assert_eq!(oco(s.outcome(leaf)), sk(mid));
    gate.open();
    assert_eq!(wr(s.wait_timeout(blocker, T)), "ok:b");
    assert!(!s.cancel(mid), "cancelling a finished job returns false");
    s.wait_all_timeout(T).unwrap();
}

#[test]
fn cancel_running_job_is_cooperative() {
    let s = sched(2);
    let (tx, rx) = mpsc::channel();
    let id = s
        .submit(
            JobSpec::new("spinner", move |ctx| {
                tx.send(()).unwrap();
                let deadline = Instant::now() + T;
                while Instant::now() < deadline {
                    ctx.check_cancelled()?;
                    thread::sleep(Duration::from_millis(1));
                }
                Ok("not cancelled".into())
            })
            .retries(3),
        )
        .unwrap();
    rx.recv_timeout(T).unwrap();
    assert_eq!(st(s.status(id)), "running");
    assert!(s.cancel(id));
    assert_eq!(wr(s.wait_timeout(id, T)), "cancelled");
    assert_eq!(s.attempts(id), Some(1), "a cancelled job is not retried");
}

#[test]
fn priorities_order_queued_jobs() {
    let s = sched(1);
    let gate = Gate::default();
    let g = gate.clone();
    let order = Arc::new(Mutex::new(Vec::new()));
    let blocker = s
        .submit(JobSpec::new("blocker", move |_| {
            g.wait();
            Ok(String::new())
        }))
        .unwrap();
    // Make sure the single worker is busy before queueing the rest.
    while st(s.status(blocker)) != "running" {
        thread::yield_now();
    }
    for (name, prio) in [("low", 0u8), ("high", 3), ("mid", 1), ("high2", 3)] {
        let o = order.clone();
        s.submit(
            JobSpec::new(name, move |_| {
                o.lock().unwrap().push(name);
                Ok(String::new())
            })
            .priority(prio),
        )
        .unwrap();
    }
    gate.open();
    s.wait_all_timeout(T).unwrap();
    assert_eq!(*order.lock().unwrap(), vec!["high", "high2", "mid", "low"]);
}

#[test]
fn priority_is_inherited_by_queued_dependency() {
    let s = sched(1);
    let gate = Gate::default();
    let g = gate.clone();
    let order = Arc::new(Mutex::new(Vec::new()));
    let blocker = s
        .submit(JobSpec::new("blocker", move |_| {
            g.wait();
            Ok(String::new())
        }))
        .unwrap();
    while st(s.status(blocker)) != "running" {
        thread::yield_now();
    }
    let rec = |name: &'static str| {
        let o = order.clone();
        move |_: &jobgraph::JobContext| {
            o.lock().unwrap().push(name);
            Ok(String::new())
        }
    };
    s.submit(JobSpec::new("other", rec("other")).priority(1)).unwrap();
    let prereq = s.submit(JobSpec::new("prereq", rec("prereq"))).unwrap();
    let urgent = s
        .submit(JobSpec::new("urgent", rec("urgent")).priority(2).after(prereq))
        .unwrap();
    assert_eq!(s.priority(prereq), Some(2));
    gate.open();
    s.wait_timeout(urgent, T).unwrap();
    s.wait_all_timeout(T).unwrap();
    assert_eq!(*order.lock().unwrap(), vec!["prereq", "urgent", "other"]);
    assert!(s.stats().boosts >= 1);
}

#[test]
fn on_done_before_and_after_completion() {
    let s = sched(2);
    let gate = Gate::default();
    let g = gate.clone();
    let id = s
        .submit(JobSpec::new("j", move |_| {
            g.wait();
            Ok("v".into())
        }))
        .unwrap();
    let seen: Arc<Mutex<Vec<(u64, String, &'static str)>>> = Arc::new(Mutex::new(Vec::new()));
    let s1 = seen.clone();
    s.on_done(id, move |jid, o| s1.lock().unwrap().push((jid.as_u64(), oc(o), "early")))
        .unwrap();
    assert_eq!(s.pending_callbacks(), 1);
    gate.open();
    s.wait_all_timeout(T).unwrap();
    let s2 = seen.clone();
    s.on_done(id, move |jid, o| s2.lock().unwrap().push((jid.as_u64(), oc(o), "late")))
        .unwrap();
    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 2);
    assert_eq!(seen[0], (id.as_u64(), "ok:v".to_string(), "early"));
    assert_eq!(seen[1], (id.as_u64(), "ok:v".to_string(), "late"));
    assert_eq!(s.pending_callbacks(), 0);
}

#[test]
fn nested_submit_and_wait_from_job_body() {
    let s = sched(2);
    let id = s
        .submit(JobSpec::new("parent", |ctx| {
            let h = ctx.scheduler();
            let child = h.submit(JobSpec::new("child", |_| Ok("c".into()))).map_err(|e| e.to_string())?;
            let out = h.wait_timeout(child, Duration::from_secs(5)).map_err(|e| e.to_string())?;
            Ok(format!("parent+{}", out.output().unwrap()))
        }))
        .unwrap();
    assert_eq!(wr(s.wait_timeout(id, T)), "ok:parent+c");
}

#[test]
fn callbacks_may_reenter_scheduler() {
    let s = sched(2);
    let h = s.handle();
    let a = s.submit(JobSpec::new("a", ok("a"))).unwrap();
    let (tx, rx) = mpsc::channel();
    s.on_done(a, move |_, _| {
        let follow = h.submit(JobSpec::new("follow", ok("f")).after(a)).unwrap();
        tx.send(follow).unwrap();
    })
    .unwrap();
    let follow = rx.recv_timeout(T).unwrap();
    assert_eq!(wr(s.wait_timeout(follow, T)), "ok:f");
}

#[test]
fn errors_for_bad_input() {
    let s = sched(1);
    let bogus = {
        let other = sched(1);
        let x = other.submit(JobSpec::new("x", ok("x"))).unwrap();
        other.submit(JobSpec::new("y", ok("y"))).unwrap();
        other.submit(JobSpec::new("z", ok("z"))).unwrap();
        let _ = x;
        other.submit(JobSpec::new("w", ok("w"))).unwrap()
    };
    match s.submit(JobSpec::new("bad", ok("")).after(bogus)) {
        Err(SubmitError::UnknownDependency(d)) => assert_eq!(d.as_u64(), bogus.as_u64()),
        other => panic!("expected UnknownDependency, got ok={}", other.is_ok()),
    }
    assert!(matches!(
        s.submit(JobSpec::new("bad", ok("")).priority(9)),
        Err(SubmitError::InvalidPriority(9))
    ));
    assert_eq!(wr(s.wait(bogus)), format!("unknown:{}", bogus.as_u64()));
    assert!(!s.cancel(bogus));
    assert_eq!(st(s.status(bogus)), "none");
}

#[test]
fn shutdown_cancels_unstarted_jobs() {
    let s = sched(1);
    let gate = Gate::default();
    let g = gate.clone();
    let running = s
        .submit(JobSpec::new("running", move |_| {
            g.wait();
            Ok("r".into())
        }))
        .unwrap();
    while st(s.status(running)) != "running" {
        thread::yield_now();
    }
    let queued = s.submit(JobSpec::new("queued", ok("q"))).unwrap();
    let pending = s.submit(JobSpec::new("pending", ok("p")).after(running)).unwrap();
    let h = s.handle();
    let opener = thread::spawn(move || {
        thread::sleep(Duration::from_millis(50));
        gate.open();
    });
    s.shutdown();
    opener.join().unwrap();
    assert_eq!(oco(h.outcome(running)), "ok:r");
    assert_eq!(oco(h.outcome(queued)), "cancelled");
    assert_eq!(oco(h.outcome(pending)), "cancelled");
    assert!(matches!(h.submit(JobSpec::new("late", ok(""))), Err(SubmitError::ShutDown)));
}

#[test]
fn events_are_reported_in_order() {
    let s = sched(1);
    let rx = s.subscribe();
    let id = s
        .submit(JobSpec::new("e", |ctx| if ctx.attempt() == 1 { Err("x".into()) } else { Ok("y".into()) }).retries(1))
        .unwrap();
    s.wait_all_timeout(T).unwrap();
    let evs: Vec<String> = rx.try_iter().filter(|e| ev_id(e) == id.as_u64()).map(|e| ev(&e)).collect();
    let n = id.as_u64();
    assert_eq!(
        evs,
        vec![
            format!("submitted:{n}"),
            format!("started:{n}:1"),
            format!("retrying:{n}:1:x"),
            format!("started:{n}:2"),
            format!("finished:{n}:ok:y"),
        ]
    );
}

#[test]
fn many_independent_jobs_with_several_producers() {
    let s = Arc::new(sched(4));
    let counter = Arc::new(AtomicUsize::new(0));
    let mut producers = Vec::new();
    for p in 0..4 {
        let s = s.clone();
        let counter = counter.clone();
        producers.push(thread::spawn(move || {
            let mut prev: Option<JobId> = None;
            for i in 0..50 {
                let c = counter.clone();
                let mut spec = JobSpec::new(format!("p{p}-{i}"), move |_| {
                    c.fetch_add(1, Ordering::SeqCst);
                    Ok(String::new())
                });
                if let Some(d) = prev {
                    spec = spec.after(d);
                }
                prev = Some(s.submit(spec).unwrap());
            }
        }));
    }
    for p in producers {
        p.join().unwrap();
    }
    s.wait_all_timeout(T).unwrap();
    assert_eq!(counter.load(Ordering::SeqCst), 200);
    let st = s.stats();
    assert_eq!(st.submitted, 200);
    assert_eq!(st.succeeded, 200);
    assert_eq!(finished(&st), 200);
    assert_eq!(s.in_flight(), 0);
}
