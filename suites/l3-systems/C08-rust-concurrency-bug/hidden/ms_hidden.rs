//! Hidden stress tests for jobgraph (C08). Public API only.
//!
//! Every test body runs on a guarded thread: if it does not finish within
//! its budget the test fails (it never hangs the harness).

use jobgraph::{Config, Handle, JobId, JobSpec, JobStatus, Outcome, Scheduler};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const MAX_IDS: usize = 1 << 17;

// ---- grader-owned renderers: never rely on the candidate's PartialEq ----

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

fn ok_out(o: &Option<Outcome>) -> bool {
    matches!(o, Some(Outcome::Succeeded(_)))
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

/// Status name implied by an outcome (grader-owned mapping).
fn out_status(o: &Outcome) -> &'static str {
    match o {
        Outcome::Succeeded(_) => "succeeded",
        Outcome::Failed(_) => "failed",
        Outcome::Cancelled => "cancelled",
        Outcome::Skipped { .. } => "skipped",
    }
}

fn finished(st: &jobgraph::StatsSnapshot) -> u64 {
    st.succeeded + st.failed + st.cancelled + st.skipped
}

fn guarded<F: FnOnce() + Send + 'static>(name: &str, budget: Duration, f: F) {
    let (tx, rx) = mpsc::channel();
    let name_owned = name.to_string();
    thread::Builder::new()
        .name(format!("guarded-{name_owned}"))
        .spawn(move || {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
            let _ = tx.send(r.map_err(|p| {
                if let Some(s) = p.downcast_ref::<String>() {
                    s.clone()
                } else if let Some(s) = p.downcast_ref::<&str>() {
                    s.to_string()
                } else {
                    "panic".to_string()
                }
            }));
        })
        .unwrap();
    match rx.recv_timeout(budget) {
        Ok(Ok(())) => {}
        Ok(Err(msg)) => panic!("{name}: {msg}"),
        Err(_) => panic!("{name}: WATCHDOG: test did not finish within {budget:?} (deadlock/hang)"),
    }
}

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

fn spin(iters: u64) {
    let mut x = 0u64;
    for i in 0..iters {
        x = std::hint::black_box(x.wrapping_add(i));
    }
    std::hint::black_box(x);
}

/// Shared per-id bookkeeping written by job bodies.
struct Book {
    runs: Vec<AtomicU32>,
    done: Vec<AtomicBool>,
    order_violation: AtomicU64,
}

impl Book {
    fn new() -> Arc<Self> {
        Arc::new(Book {
            runs: (0..MAX_IDS).map(|_| AtomicU32::new(0)).collect(),
            done: (0..MAX_IDS).map(|_| AtomicBool::new(false)).collect(),
            order_violation: AtomicU64::new(0),
        })
    }
}

#[derive(Clone, Copy)]
struct DagCfg {
    workers: usize,
    producers: usize,
    per_producer: usize,
    window: usize,
    fail_per_mille: u64,
    cancellers: usize,
    max_spin: u64,
    seed: u64,
}

struct JobInfo {
    deps: Vec<JobId>,
    fails: bool,
}

#[derive(Clone, Copy)]
enum Pool {
    Good,
    Bad,
    Victims,
}

#[derive(Default)]
struct Pools {
    good: VecDeque<JobId>,
    bad: VecDeque<JobId>,
    victims: VecDeque<JobId>,
}

impl Pools {
    fn q(&self, p: Pool) -> &VecDeque<JobId> {
        match p {
            Pool::Good => &self.good,
            Pool::Bad => &self.bad,
            Pool::Victims => &self.victims,
        }
    }
    fn pick(&self, p: Pool, rng: &mut Rng) -> Option<JobId> {
        let q = self.q(p);
        if q.is_empty() {
            None
        } else {
            Some(q[rng.below(q.len() as u64) as usize])
        }
    }
    fn push(&mut self, p: Pool, id: JobId, window: usize) {
        let q = match p {
            Pool::Good => &mut self.good,
            Pool::Bad => &mut self.bad,
            Pool::Victims => &mut self.victims,
        };
        q.push_back(id);
        if q.len() > window {
            q.pop_front();
        }
    }
}

/// Producers submit jobs that depend on very recently submitted jobs
/// (which are typically finishing right now). Returns the scheduler's
/// handle, the per-job info and the book for verification.
fn run_dag(cfg: DagCfg) -> (Scheduler, HashMap<u64, (JobId, JobInfo)>, Arc<Book>) {
    let sched = Scheduler::new(Config::default().workers(cfg.workers));
    let book = Book::new();
    // Three windows of recently submitted jobs:
    // * good:    expected to succeed; most dependencies come from here, so
    //            dependents are submitted while their deps are finishing;
    // * bad:     planned failures and jobs depending on a bad job (expected
    //            to fail / be skipped), kept out of `good` so a failure does
    //            not poison the whole graph;
    // * victims: jobs the cancellers target (and nobody else).
    let pools: Arc<Mutex<Pools>> = Arc::new(Mutex::new(Pools::default()));
    let stop = Arc::new(AtomicBool::new(false));

    let mut cancellers = Vec::new();
    for c in 0..cfg.cancellers {
        let h = sched.handle();
        let pools = pools.clone();
        let stop = stop.clone();
        cancellers.push(thread::spawn(move || {
            let mut rng = Rng::new(cfg.seed ^ (0xC0FFEE + c as u64));
            while !stop.load(Ordering::Relaxed) {
                let pick = pools.lock().unwrap().pick(Pool::Victims, &mut rng);
                if let Some(id) = pick {
                    h.cancel(id);
                }
                spin(100 + rng.below(400));
            }
        }));
    }

    let mut producers = Vec::new();
    for p in 0..cfg.producers {
        let h = sched.handle();
        let pools = pools.clone();
        let book = book.clone();
        producers.push(thread::spawn(move || {
            let mut rng = Rng::new(cfg.seed + p as u64 * 7919);
            let mut infos = Vec::with_capacity(cfg.per_producer);
            for i in 0..cfg.per_producer {
                let fails = rng.below(1000) < cfg.fail_per_mille;
                let victim = cfg.cancellers > 0 && rng.below(10) == 0;
                let (deps, tainted) = {
                    let pl = pools.lock().unwrap();
                    let n = 1 + rng.below(3) as usize;
                    let mut deps: Vec<JobId> = (0..n).filter_map(|_| pl.pick(Pool::Good, &mut rng)).collect();
                    let mut tainted = false;
                    if rng.below(100) < 15 {
                        if let Some(b) = pl.pick(Pool::Bad, &mut rng) {
                            deps.push(b);
                            tainted = true;
                        }
                    }
                    if rng.below(100) < 15 {
                        if let Some(v) = pl.pick(Pool::Victims, &mut rng) {
                            deps.push(v);
                            tainted = true;
                        }
                    }
                    (deps, tainted)
                };
                let spin_for = rng.below(cfg.max_spin + 1) + if victim { cfg.max_spin * 4 } else { 0 };
                let prio = rng.below(4) as u8;
                let book2 = book.clone();
                let deps2 = deps.clone();
                let spec = JobSpec::new(format!("p{p}-{i}"), move |ctx| {
                    let me = ctx.id().as_u64() as usize;
                    book2.runs[me].fetch_add(1, Ordering::SeqCst);
                    for d in &deps2 {
                        if !book2.done[d.as_u64() as usize].load(Ordering::SeqCst) {
                            book2.order_violation.fetch_add(1, Ordering::SeqCst);
                        }
                    }
                    spin(spin_for);
                    if ctx.is_cancelled() {
                        return Err("cancelled".into());
                    }
                    if fails {
                        return Err(format!("planned failure of {}", ctx.id()));
                    }
                    book2.done[me].store(true, Ordering::SeqCst);
                    Ok(format!("{me}"))
                })
                .after_all(deps.iter().copied())
                .priority(prio);
                let id = h.submit(spec).expect("submit failed");
                assert!((id.as_u64() as usize) < MAX_IDS);
                infos.push((id, JobInfo { deps, fails }));
                let pool = if victim {
                    Pool::Victims
                } else if fails || tainted {
                    Pool::Bad
                } else {
                    Pool::Good
                };
                pools.lock().unwrap().push(pool, id, cfg.window);
            }
            infos
        }));
    }
    let mut all = HashMap::new();
    for p in producers {
        for (id, info) in p.join().unwrap() {
            all.insert(id.as_u64(), (id, info));
        }
    }
    stop.store(true, Ordering::Relaxed);
    for c in cancellers {
        c.join().unwrap();
    }
    if let Err(e) = sched.wait_all_timeout(Duration::from_secs(6)) {
        panic!(
            "wait_all_timeout: {e}: {} job(s) never finished although producers are done.\n{}",
            sched.in_flight(),
            sched.debug_unfinished()
        );
    }
    (sched, all, book)
}

/// Checks that hold for every run_dag result.
fn verify_common(sched: &Scheduler, all: &HashMap<u64, (JobId, JobInfo)>, book: &Book) {
    assert_eq!(book.order_violation.load(Ordering::SeqCst), 0, "a job started before a dependency succeeded");
    let mut keys: Vec<u64> = all.keys().copied().collect();
    keys.sort_unstable();
    for k in keys {
        let (id, info) = &all[&k];
        let id = *id;
        assert_eq!(id.as_u64(), k);
        let out = sched.outcome(id).unwrap_or_else(|| panic!("{k} has no outcome"));
        let runs = book.runs[k as usize].load(Ordering::SeqCst);
        match &out {
            Outcome::Succeeded(v) => {
                assert_eq!(runs, 1, "{k} ran {runs} times");
                assert_eq!(v.as_str(), k.to_string().as_str());
                for d in &info.deps {
                    assert!(ok_out(&sched.outcome(*d)), "{k} succeeded but dep {} did not", d.as_u64());
                }
            }
            Outcome::Failed(_) => {
                assert!(info.fails, "{k} failed unexpectedly: {}", oc(&out));
                assert_eq!(runs, 1);
            }
            Outcome::Skipped { cause } => {
                let c = cause.as_u64();
                assert_eq!(runs, 0, "skipped job {k} ran");
                assert!(info.deps.iter().any(|d| d.as_u64() == c), "{k} skipped by non-dependency {c}");
                let co = sched.outcome(*cause);
                assert!(co.is_some() && !ok_out(&co), "{k} skipped by {c} which is {}", oco(co.clone()));
            }
            Outcome::Cancelled => {
                assert!(runs <= 1);
            }
        }
    }
    let st = sched.stats();
    assert_eq!(st.submitted as usize, all.len());
    assert_eq!(finished(&st) as usize, all.len());
    assert_eq!(sched.in_flight(), 0);
    assert!(sched.unfinished().is_empty());
}

#[test]
fn stress_dependents_of_finishing_jobs() {
    guarded("stress_dependents_of_finishing_jobs", Duration::from_secs(15), || {
        for round in 0..3u64 {
            let cfg = DagCfg {
                workers: 12,
                producers: 10,
                per_producer: 2500,
                window: 48,
                fail_per_mille: 0,
                cancellers: 0,
                max_spin: 300,
                seed: 11 + round,
            };
            let (sched, all, book) = run_dag(cfg);
            verify_common(&sched, &all, &book);
            let st = sched.stats();
            eprintln!("round {round}: ok={} failed={} cancelled={} skipped={} boosts={}", st.succeeded, st.failed, st.cancelled, st.skipped, st.boosts);
            for (k, (id, _)) in &all {
                let o = sched.outcome(*id);
                assert!(ok_out(&o), "{k} did not succeed: {}", oco(o.clone()));
            }
        }
    });
}

#[test]
fn stress_failure_propagation() {
    guarded("stress_failure_propagation", Duration::from_secs(15), || {
        for round in 0..3u64 {
            let cfg = DagCfg {
                workers: 12,
                producers: 10,
                per_producer: 2500,
                window: 48,
                fail_per_mille: 60,
                cancellers: 0,
                max_spin: 300,
                seed: 1000 + round,
            };
            let (sched, all, book) = run_dag(cfg);
            verify_common(&sched, &all, &book);
            let st = sched.stats();
            eprintln!("round {round}: ok={} failed={} cancelled={} skipped={} boosts={}", st.succeeded, st.failed, st.cancelled, st.skipped, st.boosts);
            // Exact expected outcome, computed in id (= topological) order.
            let mut keys: Vec<u64> = all.keys().copied().collect();
            keys.sort_unstable();
            let mut ok: HashMap<u64, bool> = HashMap::new();
            for k in keys {
                let (id, info) = &all[&k];
                let deps_ok = info.deps.iter().all(|d| ok[&d.as_u64()]);
                let out = sched.outcome(*id).unwrap();
                let expect = if !deps_ok {
                    "skipped"
                } else if info.fails {
                    "failed"
                } else {
                    "succeeded"
                };
                assert_eq!(out_status(&out), expect, "{k}: {}", oc(&out));
                ok.insert(k, expect == "succeeded");
            }
        }
    });
}

#[test]
fn stress_cancellation_while_submitting() {
    guarded("stress_cancellation_while_submitting", Duration::from_secs(15), || {
        let mut cancelled = 0;
        for round in 0..3u64 {
            let cfg = DagCfg {
                workers: 12,
                producers: 8,
                per_producer: 2500,
                window: 48,
                fail_per_mille: 10,
                cancellers: 3,
                max_spin: 400,
                seed: 5000 + round,
            };
            let (sched, all, book) = run_dag(cfg);
            verify_common(&sched, &all, &book);
            let st = sched.stats();
            eprintln!("round {round}: ok={} failed={} cancelled={} skipped={} boosts={}", st.succeeded, st.failed, st.cancelled, st.skipped, st.boosts);
            cancelled += sched.stats().cancelled;
        }
        assert!(cancelled >= 30, "cancellers had almost no effect ({cancelled})");
    });
}

/// Registrars attach callbacks to jobs that are finishing right now.
#[test]
fn stress_on_done_races_with_completion() {
    guarded("stress_on_done_races_with_completion", Duration::from_secs(15), || {
        for round in 0..3u64 {
            let sched = Scheduler::new(Config::default().workers(12));
            let registered: Arc<Vec<AtomicU32>> = Arc::new((0..MAX_IDS).map(|_| AtomicU32::new(0)).collect());
            let fired: Arc<Vec<AtomicU32>> = Arc::new((0..MAX_IDS).map(|_| AtomicU32::new(0)).collect());
            let bad = Arc::new(AtomicUsize::new(0));
            let recent: Arc<Mutex<VecDeque<JobId>>> = Arc::new(Mutex::new(VecDeque::new()));
            let stop = Arc::new(AtomicBool::new(false));

            let mut registrars = Vec::new();
            for r in 0..8u64 {
                let h = sched.handle();
                let recent = recent.clone();
                let stop = stop.clone();
                let registered = registered.clone();
                let fired = fired.clone();
                let bad = bad.clone();
                registrars.push(thread::spawn(move || {
                    let mut rng = Rng::new(round * 100 + r + 77);
                    while !stop.load(Ordering::Relaxed) {
                        let pick = {
                            let q = recent.lock().unwrap();
                            if q.is_empty() {
                                None
                            } else {
                                Some(q[q.len() - 1 - rng.below(q.len().min(8) as u64) as usize])
                            }
                        };
                        let Some(id) = pick else {
                            thread::yield_now();
                            continue;
                        };
                        registered[id.as_u64() as usize].fetch_add(1, Ordering::SeqCst);
                        let fired = fired.clone();
                        let bad = bad.clone();
                        let h2 = h.clone();
                        h.on_done(id, move |jid, out| {
                            // Callbacks may re-enter the scheduler.
                            if jid.as_u64() != id.as_u64() || st(h2.status(jid)) != out_status(out) {
                                bad.fetch_add(1, Ordering::SeqCst);
                            }
                            fired[jid.as_u64() as usize].fetch_add(1, Ordering::SeqCst);
                        })
                        .unwrap();
                    }
                }));
            }

            let mut producers = Vec::new();
            for p in 0..6u64 {
                let h = sched.handle();
                let recent = recent.clone();
                producers.push(thread::spawn(move || {
                    let mut rng = Rng::new(round * 31 + p + 1);
                    let mut ids = Vec::new();
                    for i in 0..4000 {
                        let s = rng.below(400);
                        let fail = rng.below(20) == 0;
                        let id = h
                            .submit(
                                JobSpec::new(format!("cb{p}-{i}"), move |_| {
                                    spin(s);
                                    if fail {
                                        Err("x".into())
                                    } else {
                                        Ok("y".into())
                                    }
                                })
                                .priority((i % 4) as u8),
                            )
                            .unwrap();
                        ids.push(id);
                        let mut q = recent.lock().unwrap();
                        q.push_back(id);
                        if q.len() > 32 {
                            q.pop_front();
                        }
                    }
                    ids
                }));
            }
            let mut ids = Vec::new();
            for p in producers {
                ids.extend(p.join().unwrap());
            }
            stop.store(true, Ordering::Relaxed);
            for r in registrars {
                r.join().unwrap();
            }
            sched
                .wait_all_timeout(Duration::from_secs(6))
                .unwrap_or_else(|e| panic!("wait_all_timeout: {e}\n{}", sched.debug_unfinished()));
            let mut lost = 0u32;
            let mut total = 0u32;
            for id in &ids {
                let i = id.as_u64() as usize;
                let r = registered[i].load(Ordering::SeqCst);
                let f = fired[i].load(Ordering::SeqCst);
                total += r;
                assert!(f <= r, "{id}: callback fired {f} times for {r} registrations");
                lost += r - f;
            }
            assert!(total > 1000, "too few registrations ({total})");
            assert_eq!(lost, 0, "{lost} of {total} on_done callbacks never ran (round {round})");
            assert_eq!(bad.load(Ordering::SeqCst), 0, "callback saw inconsistent state");
            assert_eq!(sched.pending_callbacks(), 0);
        }
    });
}

/// Callbacks registered on jobs that wait for dependencies, and dependents
/// registered from inside callbacks, all under load.
#[test]
fn stress_reentrant_callbacks_submit_dependents() {
    guarded("stress_reentrant_callbacks_submit_dependents", Duration::from_secs(15), || {
        let sched = Scheduler::new(Config::default().workers(8));
        let followups = Arc::new(AtomicUsize::new(0));
        let ran = Arc::new(AtomicUsize::new(0));
        let mut producers = Vec::new();
        for p in 0..6u64 {
            let h = sched.handle();
            let followups = followups.clone();
            let ran = ran.clone();
            producers.push(thread::spawn(move || {
                let mut rng = Rng::new(p + 4242);
                for i in 0..1500 {
                    let s = rng.below(300);
                    let id = h
                        .submit(JobSpec::new(format!("r{p}-{i}"), move |_| {
                            spin(s);
                            Ok(String::new())
                        }))
                        .unwrap();
                    let h2 = h.clone();
                    let followups = followups.clone();
                    let ran = ran.clone();
                    h.on_done(id, move |jid, _| {
                        let ran = ran.clone();
                        let f = h2
                            .submit(
                                JobSpec::new("follow", move |_| {
                                    ran.fetch_add(1, Ordering::SeqCst);
                                    Ok(String::new())
                                })
                                .after(jid),
                            )
                            .unwrap();
                        let followups = followups.clone();
                        h2.on_done(f, move |_, _| {
                            followups.fetch_add(1, Ordering::SeqCst);
                        })
                        .unwrap();
                    })
                    .unwrap();
                }
            }));
        }
        for p in producers {
            p.join().unwrap();
        }
        sched
            .wait_all_timeout(Duration::from_secs(8))
            .unwrap_or_else(|e| panic!("wait_all_timeout: {e}\n{}", sched.debug_unfinished()));
        assert_eq!(ran.load(Ordering::SeqCst), 9000);
        assert_eq!(followups.load(Ordering::SeqCst), 9000);
    });
}

/// N workers must be able to run N jobs at the same time.
#[test]
fn jobs_execute_in_parallel() {
    guarded("jobs_execute_in_parallel", Duration::from_secs(15), || {
        const N: usize = 8;
        let sched = Scheduler::new(Config::default().workers(N));
        for round in 0..20 {
            let arrived = Arc::new((Mutex::new(0usize), Condvar::new()));
            let mut ids = Vec::new();
            for i in 0..N {
                let arrived = arrived.clone();
                ids.push(
                    sched
                        .submit(JobSpec::new(format!("par{round}-{i}"), move |_| {
                            let (m, cv) = &*arrived;
                            let mut g = m.lock().unwrap();
                            *g += 1;
                            cv.notify_all();
                            let deadline = Instant::now() + Duration::from_secs(3);
                            while *g < N {
                                let now = Instant::now();
                                if now >= deadline {
                                    return Err(format!("only {} of {N} jobs ran concurrently", *g));
                                }
                                g = cv.wait_timeout(g, deadline - now).unwrap().0;
                            }
                            Ok(String::new())
                        }))
                        .unwrap(),
                );
            }
            for id in ids {
                let out = sched.wait_timeout(id, Duration::from_secs(10)).unwrap();
                assert!(matches!(out, Outcome::Succeeded(_)), "{}", oc(&out));
            }
        }
    });
}

/// Bodies submit, wait on, cancel and query other jobs while many run.
#[test]
fn reentrant_bodies_under_load() {
    guarded("reentrant_bodies_under_load", Duration::from_secs(15), || {
        let sched = Scheduler::new(Config::default().workers(8));
        let handle: Handle = sched.handle();
        let mut parents = Vec::new();
        for i in 0..400u64 {
            parents.push(
                handle
                    .submit(JobSpec::new(format!("parent{i}"), move |ctx| {
                        let h = ctx.scheduler();
                        let child = h
                            .submit(JobSpec::new("child", move |_| Ok(format!("c{i}"))).after(ctx.id()).priority(3))
                            .map_err(|e| e.to_string())?;
                        // The child depends on us, so it must still be pending.
                        if st(h.status(child)) != "pending" {
                            return Err("child not pending".into());
                        }
                        let victim = h.submit(JobSpec::new("victim", |_| Ok(String::new())).after(child)).map_err(|e| e.to_string())?;
                        if !h.cancel(victim) {
                            return Err("cancel failed".into());
                        }
                        if oco(h.outcome(victim)) != "cancelled" {
                            return Err("victim not cancelled".into());
                        }
                        Ok("i".into())
                    }))
                    .unwrap(),
            );
        }
        sched.wait_all_timeout(Duration::from_secs(10)).unwrap_or_else(|e| panic!("{e}\n{}", sched.debug_unfinished()));
        for p in parents {
            assert_eq!(oco(sched.outcome(p)), "ok:i");
        }
        let st = sched.stats();
        assert_eq!(st.cancelled, 400);
        assert_eq!(st.succeeded, 800);
    });
}
