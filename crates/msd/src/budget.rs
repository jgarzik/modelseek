//! Run time budget on a normalized clock.
//!
//! A task's `timeout_secs` is a budget of "seconds at reference speed". Time spent outside the
//! LLM (tool calls, compiles, tests) counts as real time. Time spent inside an LLM call is
//! charged as if the model ran at the reference prefill/decode speed, or its real time if that
//! is shorter. So a slower model gets the same amount of work as a fast one, and no model gets
//! less time than the plain wall clock would give it. A hard real-time cap (a multiple of the
//! real time the model needs for the budget at its own speed) still stops hangs and runaway
//! loops, without cutting a slow model short: speed never decides a result.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Recorded on each run (`runs.budget_policy`) so results measured under a different rule can
/// be told apart. v1: time to first token as prompt time (overcharged calls queued behind a
/// concurrent request). v2: llama.cpp service times; open calls estimated once. v3: the hard
/// real-time cap scales with the model's speed (v2's fixed 4x cap cut slow models short).
pub const POLICY: &str = "normalized-v3";

/// Share of real time charged for work done at `measured` tok/s: `min(1, measured /
/// reference)`, or 1 (real time) if either speed is unknown.
fn speed_factor(measured: Option<f64>, reference: f64) -> f64 {
    match measured {
        Some(m) if m.is_finite() && m > 0.0 && reference > 0.0 => (m / reference).min(1.0),
        _ => 1.0,
    }
}

/// Time to charge for one LLM call: its prefill part (time to first token) at
/// `min(1, measured prefill / reference prefill)` of real time and its generation part at
/// `min(1, measured decode / reference decode)`. Unknown speeds are charged at real time. With
/// no prefill time known, the whole call gets the larger (less discounted) of the two factors,
/// so prompt processing is never charged at the decode discount.
pub fn charge_ms(
    total_ms: f64,
    ttft_ms: Option<f64>,
    prefill_tok_s: Option<f64>,
    decode_tok_s: Option<f64>,
    ref_prefill_tok_s: f64,
    ref_decode_tok_s: f64,
) -> f64 {
    let total = total_ms.max(0.0);
    let f_prefill = speed_factor(prefill_tok_s, ref_prefill_tok_s);
    let f_decode = speed_factor(decode_tok_s, ref_decode_tok_s);
    match ttft_ms {
        Some(t) => {
            let prefill = t.clamp(0.0, total);
            prefill * f_prefill + (total - prefill) * f_decode
        }
        None => total * f_prefill.max(f_decode),
    }
}

/// Time llama.cpp spent serving a request, from its `timings`: prompt processing and
/// generation in ms (the final chunk of a stream, or the whole non-streaming response).
pub fn llama_service_ms(val: &serde_json::Value) -> (Option<f64>, Option<f64>) {
    let get = |k: &str| {
        val.get("timings")
            .and_then(|t| t.get(k))
            .and_then(|v| v.as_f64())
            .filter(|v| v.is_finite() && *v >= 0.0)
    };
    (get("prompt_ms"), get("predicted_ms"))
}

/// What the proxy measured for one LLM call.
#[derive(Debug, Clone, Default)]
pub struct CallTiming {
    pub total_ms: f64,
    pub ttft_ms: Option<f64>,
    /// llama.cpp's own prompt-processing and generation times, when it reports them.
    pub prompt_ms: Option<f64>,
    pub predicted_ms: Option<f64>,
    pub prefill_tok_s: Option<f64>,
    pub decode_tok_s: Option<f64>,
}

/// Time to charge for one LLM call. With llama.cpp's service times, only those are charged
/// (each at its reference factor): time the request waited in the server's queue behind the
/// agent's other, concurrent request is that request's service time, charged there. Never more
/// than the call's real time. Without them, [`charge_ms`] with the time to first token.
pub fn charge_call_ms(t: &CallTiming, ref_prefill_tok_s: f64, ref_decode_tok_s: f64) -> f64 {
    match (t.prompt_ms, t.predicted_ms) {
        (Some(p), Some(g)) => {
            let total = t.total_ms.max(0.0);
            (p * speed_factor(t.prefill_tok_s, ref_prefill_tok_s)
                + g * speed_factor(t.decode_tok_s, ref_decode_tok_s))
            .min(total)
        }
        _ => charge_ms(
            t.total_ms,
            t.ttft_ms,
            t.prefill_tok_s,
            t.decode_tok_s,
            ref_prefill_tok_s,
            ref_decode_tok_s,
        ),
    }
}

/// Floor of a run's speed factor for the real-time cap: a model at 1/20 of the reference speed
/// (or a stalled server) gets at most 20x more real time, not unbounded time.
pub const MIN_SPEED_FACTOR: f64 = 0.05;

/// Why a run must stop, if it must: budget used up on the normalized clock, or the hard
/// real-time cap reached. The cap is `wall_cap_factor` times the real time the budget takes at
/// the model's own speed (`speed_factor`: charged over served LLM time, see
/// [`RunClock::speed_factor`]), so a slow model always gets its full budget.
pub fn clock_verdict(
    charged_secs: f64,
    wall_secs: f64,
    budget_secs: f64,
    wall_cap_factor: f64,
    speed_factor: f64,
) -> Option<&'static str> {
    let speed = speed_factor.clamp(MIN_SPEED_FACTOR, 1.0);
    if charged_secs >= budget_secs {
        Some("time budget used up (normalized clock)")
    } else if wall_secs >= budget_secs * wall_cap_factor.max(1.0) / speed {
        Some("hard real-time cap reached")
    } else {
        None
    }
}

/// Per-run clock shared by the LLM proxy (which reports calls) and the sandbox (which enforces
/// the budget).
///
/// Charged time = real time with no LLM call open + LLM time, where LLM time is the normalized
/// charge of finished calls plus calls in flight at the last finished call's factor, capped at
/// the real time some call was open. Overlapping calls therefore never give back tool time,
/// and the charge never exceeds real time.
pub struct RunClock {
    started: Instant,
    ref_prefill_tok_s: f64,
    ref_decode_tok_s: f64,
    inner: Mutex<ClockInner>,
}

struct ClockInner {
    /// Real seconds with at least one call open, over closed busy periods.
    busy_closed: f64,
    /// Start of the current busy period, while any call is open.
    busy_since: Option<Instant>,
    in_flight: HashMap<u32, Instant>,
    /// Normalized seconds charged for finished calls.
    llm_charged: f64,
    /// Server seconds spent on finished calls (their service time).
    llm_served: f64,
    /// Charge factor of the last finished call (charged / service time), applied to calls
    /// still in flight so a long slow generation is not counted at full real time meanwhile.
    last_factor: f64,
    /// When the last call finished: the server (one request at a time) starts serving a
    /// queued call no earlier than this.
    last_end: Option<Instant>,
}

impl RunClock {
    pub fn new(ref_prefill_tok_s: f64, ref_decode_tok_s: f64) -> Arc<Self> {
        Arc::new(Self {
            started: Instant::now(),
            ref_prefill_tok_s,
            ref_decode_tok_s,
            inner: Mutex::new(ClockInner {
                busy_closed: 0.0,
                busy_since: None,
                in_flight: HashMap::new(),
                llm_charged: 0.0,
                llm_served: 0.0,
                last_factor: 1.0,
                last_end: None,
            }),
        })
    }

    /// Start timing an LLM call; finish it with [`LlmCall::finish`] (or drop it, which charges
    /// real time, e.g. for a failed or cancelled call).
    pub fn begin(self: &Arc<Self>, seq_idx: u32) -> LlmCall {
        let at = Instant::now();
        self.begin_at(seq_idx, at);
        LlmCall {
            clock: self.clone(),
            seq_idx,
            at,
            done: false,
        }
    }

    fn begin_at(&self, seq_idx: u32, now: Instant) {
        let mut g = self.inner.lock().unwrap();
        if g.in_flight.is_empty() {
            g.busy_since = Some(now);
        }
        g.in_flight.insert(seq_idx, now);
    }

    /// Close a call charged `charged_ms`. `service_ms` is the server's own time on it (without
    /// queue wait), for the charge factor; None means its real time.
    fn end_at(&self, seq_idx: u32, now: Instant, charged_ms: f64, service_ms: Option<f64>) {
        let mut g = self.inner.lock().unwrap();
        let Some(start) = g.in_flight.remove(&seq_idx) else {
            return;
        };
        if g.in_flight.is_empty()
            && let Some(since) = g.busy_since.take()
        {
            g.busy_closed += now.saturating_duration_since(since).as_secs_f64();
        }
        g.last_end = Some(now);
        let served = service_ms
            .map(|ms| ms / 1000.0)
            .unwrap_or_else(|| now.saturating_duration_since(start).as_secs_f64());
        let charged = (charged_ms / 1000.0).max(0.0);
        g.llm_charged += charged;
        g.llm_served += served;
        if served > 0.0 {
            g.last_factor = (charged / served).clamp(0.0, 1.0);
        }
    }

    /// The model's speed against the reference over the run's finished calls: charged over
    /// served LLM time, at least [`MIN_SPEED_FACTOR`]; 1 before any call finished.
    pub fn speed_factor(&self) -> f64 {
        let g = self.inner.lock().unwrap();
        if g.llm_served > 0.0 {
            (g.llm_charged / g.llm_served).clamp(MIN_SPEED_FACTOR, 1.0)
        } else {
            1.0
        }
    }

    /// Seconds charged so far.
    pub fn charged_secs(&self) -> f64 {
        self.charged_secs_at(Instant::now())
    }

    fn charged_secs_at(&self, now: Instant) -> f64 {
        let g = self.inner.lock().unwrap();
        let wall = now.saturating_duration_since(self.started).as_secs_f64();
        let busy = g.busy_closed
            + g.busy_since
                .map(|t| now.saturating_duration_since(t).as_secs_f64())
                .unwrap_or(0.0);
        // Open calls are served one at a time: the one being served started no earlier than its
        // send and no earlier than the end of the last finished call (time before that was the
        // finished call's service, already charged).
        // Before any call has finished, the factor is unknown: the first call is charged when
        // it ends (a slow config's first prefill would otherwise count at real time), and the
        // real-time cap bounds a hang meanwhile.
        let in_flight = g
            .in_flight
            .values()
            .min()
            .filter(|_| g.last_end.is_some())
            .map(|oldest| {
                let from = g.last_end.map_or(*oldest, |e| e.max(*oldest));
                now.saturating_duration_since(from).as_secs_f64()
            })
            .unwrap_or(0.0);
        let llm = (g.llm_charged + in_flight * g.last_factor).min(busy);
        (wall - busy).max(0.0) + llm
    }
}

/// One LLM call being timed; see [`RunClock::begin`].
pub struct LlmCall {
    clock: Arc<RunClock>,
    seq_idx: u32,
    at: Instant,
    done: bool,
}

impl LlmCall {
    pub fn finish(mut self, timing: &CallTiming) {
        let charged = charge_call_ms(
            timing,
            self.clock.ref_prefill_tok_s,
            self.clock.ref_decode_tok_s,
        );
        let service = match (timing.prompt_ms, timing.predicted_ms) {
            (Some(p), Some(g)) => Some(p + g),
            _ => None,
        };
        self.clock
            .end_at(self.seq_idx, Instant::now(), charged, service);
        self.done = true;
    }
}

impl Drop for LlmCall {
    fn drop(&mut self) {
        if !self.done {
            let real = self.at.elapsed().as_secs_f64() * 1000.0;
            self.clock.end_at(self.seq_idx, Instant::now(), real, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn slow_calls_are_charged_at_reference_speed_fast_ones_at_real_time() {
        // 10 s call: 2 s prefill at 500 tok/s, 8 s generating at 50 tok/s; references
        // 2000 / 250 tok/s -> 2*0.25 + 8*0.2 = 2.1 s.
        let c = charge_ms(
            10_000.0,
            Some(2_000.0),
            Some(500.0),
            Some(50.0),
            2000.0,
            250.0,
        );
        assert!((c - 2_100.0).abs() < 1e-6, "{c}");
        // Faster than the references: real time, never more.
        let c = charge_ms(
            10_000.0,
            Some(2_000.0),
            Some(5000.0),
            Some(400.0),
            2000.0,
            250.0,
        );
        assert!((c - 10_000.0).abs() < 1e-6, "{c}");
        // Unknown speeds: real time.
        assert_eq!(charge_ms(3_000.0, None, None, None, 2000.0, 250.0), 3_000.0);
        // A time to first token longer than the call is clamped.
        assert_eq!(
            charge_ms(1_000.0, Some(5_000.0), None, Some(10.0), 2000.0, 250.0),
            1_000.0
        );
    }

    #[test]
    fn verdicts() {
        assert_eq!(clock_verdict(100.0, 100.0, 1200.0, 4.0, 1.0), None);
        assert!(
            clock_verdict(1200.0, 1300.0, 1200.0, 4.0, 1.0)
                .unwrap()
                .contains("budget")
        );
        assert!(
            clock_verdict(900.0, 4800.0, 1200.0, 4.0, 1.0)
                .unwrap()
                .contains("cap")
        );
        // A cap factor below 1 never cuts the budget short.
        assert_eq!(clock_verdict(1000.0, 1100.0, 1200.0, 0.5, 1.0), None);
    }

    #[test]
    fn a_slow_model_gets_its_full_budget_before_the_real_time_cap() {
        // User: don't filter out potential winners for being slow. A model at 48 t/s against
        // the 250 t/s reference (speed factor ~0.19) needs ~5x real time to spend its budget;
        // a fixed 4x cap stopped it at ~77% of it. The cap scales with the model's speed.
        let speed = 48.0 / 250.0;
        assert_eq!(clock_verdict(1000.0, 4800.0, 1200.0, 4.0, speed), None);
        assert!(
            clock_verdict(1000.0, 1200.0 * 4.0 / speed + 1.0, 1200.0, 4.0, speed)
                .unwrap()
                .contains("cap")
        );
        // The budget itself still ends the run on time.
        assert!(
            clock_verdict(1200.0, 5000.0, 1200.0, 4.0, speed)
                .unwrap()
                .contains("budget")
        );
    }

    #[test]
    fn a_slow_first_call_does_not_use_up_the_budget_before_it_is_charged() {
        // Review finding: with no call finished yet, the first call in flight was charged at
        // real time (factor 1), so a slow config's long first prefill could end a 300 s run
        // before its normalized charge (maybe 30 s) was known. It is charged when it ends;
        // the real-time cap still bounds a hang.
        let clock = RunClock::new(2000.0, 250.0);
        clock.begin_at(0, at(&clock, 10));
        let charged = clock.charged_secs_at(at(&clock, 400));
        assert!((charged - 10.0).abs() < 1e-3, "{charged}");
        clock.end_at(0, at(&clock, 400), 30_000.0, None);
        let charged = clock.charged_secs_at(at(&clock, 400));
        assert!((charged - 40.0).abs() < 1e-3, "{charged}");
    }

    #[test]
    fn the_runs_speed_factor_is_charged_over_served_llm_time() {
        let clock = RunClock::new(2000.0, 250.0);
        // No call finished yet: reference speed assumed.
        assert_eq!(clock.speed_factor(), 1.0);
        // 10 s served, charged 2 s; then 10 s served charged 3 s: 5 / 20.
        clock.begin_at(0, at(&clock, 0));
        clock.end_at(0, at(&clock, 10), 2_000.0, Some(10_000.0));
        clock.begin_at(1, at(&clock, 12));
        clock.end_at(1, at(&clock, 22), 3_000.0, None);
        assert!((clock.speed_factor() - 0.25).abs() < 1e-9);
        // Never below the floor (a stalled server must not lift the cap without bound).
        let slow = RunClock::new(2000.0, 250.0);
        slow.begin_at(0, at(&slow, 0));
        slow.end_at(0, at(&slow, 100), 1.0, None);
        assert_eq!(slow.speed_factor(), MIN_SPEED_FACTOR);
    }

    #[test]
    fn unknown_prompt_time_is_not_charged_at_the_decode_discount() {
        // No time to first token (non-streaming without timings): the whole call gets the
        // smaller discount of the two (here prefill at full speed -> real time).
        let c = charge_ms(60_000.0, None, Some(4000.0), Some(50.0), 2000.0, 250.0);
        assert!((c - 60_000.0).abs() < 1e-6, "{c}");
        let c = charge_ms(10_000.0, None, Some(500.0), Some(50.0), 2000.0, 250.0);
        assert!((c - 2_500.0).abs() < 1e-6, "{c}");
    }

    #[test]
    fn service_times_come_from_llama_timings() {
        let v = serde_json::json!({"timings": {"prompt_ms": 50000.0, "predicted_ms": 10000.0}});
        assert_eq!(llama_service_ms(&v), (Some(50_000.0), Some(10_000.0)));
        assert_eq!(llama_service_ms(&serde_json::json!({})), (None, None));
    }

    #[test]
    fn queued_call_is_charged_for_its_service_time_only() {
        // Live run C04 repeat 1, turn 50: sent together with turn 49, it waited 272 s in
        // llama.cpp's queue (one slot). Its time to first token was 272 107 ms, but llama.cpp
        // spent 202 ms on the prompt and 246 287 ms generating at 133 tok/s. Only that service
        // time is charged: the queue wait is turn 49's service time, charged to turn 49.
        let t = CallTiming {
            total_ms: 518_396.0,
            ttft_ms: Some(272_107.0),
            prompt_ms: Some(202.07),
            predicted_ms: Some(246_286.65),
            prefill_tok_s: Some(2914.9),
            decode_tok_s: Some(133.044),
        };
        let want = 202.07 + 246_286.65 * (133.044 / 250.0);
        let got = charge_call_ms(&t, 2000.0, 250.0);
        assert!((got - want).abs() < 1e-6, "{got} vs {want}");
        // Never more than the call's real time.
        let fast = CallTiming {
            total_ms: 1_000.0,
            ttft_ms: None,
            prompt_ms: Some(900.0),
            predicted_ms: Some(900.0),
            prefill_tok_s: None,
            decode_tok_s: None,
        };
        assert_eq!(charge_call_ms(&fast, 2000.0, 250.0), 1_000.0);
        // Without llama.cpp timings: as before (time to first token as the prompt part).
        let plain = CallTiming {
            total_ms: 10_000.0,
            ttft_ms: Some(2_000.0),
            prompt_ms: None,
            predicted_ms: None,
            prefill_tok_s: Some(500.0),
            decode_tok_s: Some(50.0),
        };
        assert!((charge_call_ms(&plain, 2000.0, 250.0) - 2_100.0).abs() < 1e-6);
    }

    fn at(clock: &RunClock, secs: u64) -> Instant {
        clock.started + Duration::from_secs(secs)
    }

    #[test]
    fn clock_charges_tool_time_in_full_and_llm_time_normalized() {
        let clock = RunClock::new(2000.0, 250.0);
        // 1 s of tool time, then an 8 s call charged 2 s: 3 s.
        clock.begin_at(0, at(&clock, 1));
        clock.end_at(0, at(&clock, 9), 2_000.0, None);
        let charged = clock.charged_secs_at(at(&clock, 9));
        assert!((charged - 3.0).abs() < 1e-3, "{charged}");
        // A call in flight for 4 s is charged at the last factor (0.25): 3 + 1 = 4 s.
        clock.begin_at(1, at(&clock, 9));
        let charged = clock.charged_secs_at(at(&clock, 13));
        assert!((charged - 4.0).abs() < 1e-3, "{charged}");
    }

    #[test]
    fn concurrent_calls_in_flight_are_estimated_once() {
        // The server serves one request at a time: two calls open for 100 s at the last
        // factor 0.25 are estimated at 25 s, not 50 s, so a queued call can't end the run early.
        let clock = RunClock::new(2000.0, 250.0);
        clock.begin_at(0, at(&clock, 0));
        clock.end_at(0, at(&clock, 4), 1_000.0, None); // factor 0.25
        clock.begin_at(1, at(&clock, 10));
        clock.begin_at(2, at(&clock, 10));
        let charged = clock.charged_secs_at(at(&clock, 110));
        // 6 s tool time + 1 s for call 0 + 25 s estimated for the open pair.
        assert!((charged - 32.0).abs() < 1e-3, "{charged}");
    }

    #[test]
    fn queued_call_estimate_starts_when_the_call_ahead_finishes() {
        // A and B sent together; the server serves A for 300 s (charged 150 s), then B. Ten
        // seconds later B has been served ~10 s: estimated 5 s, not 155 s.
        let clock = RunClock::new(2000.0, 250.0);
        clock.begin_at(0, at(&clock, 0));
        clock.begin_at(1, at(&clock, 0));
        clock.end_at(0, at(&clock, 300), 150_000.0, Some(300_000.0));
        let charged = clock.charged_secs_at(at(&clock, 310));
        assert!((charged - 155.0).abs() < 1e-3, "{charged}");
    }

    #[test]
    fn charge_factor_ignores_queue_wait() {
        // A 1 s call that waited 300 s behind another is served at full speed (factor 1), not
        // 1/301: the next call's estimate must not collapse.
        let clock = RunClock::new(2000.0, 250.0);
        clock.begin_at(0, at(&clock, 0));
        clock.begin_at(1, at(&clock, 0));
        clock.end_at(0, at(&clock, 300), 150_000.0, Some(300_000.0));
        clock.end_at(1, at(&clock, 301), 1_000.0, Some(1_000.0));
        clock.begin_at(2, at(&clock, 301));
        let charged = clock.charged_secs_at(at(&clock, 401));
        // 151 s charged for the pair + 100 s estimated at factor 1.
        assert!((charged - 251.0).abs() < 1e-3, "{charged}");
    }

    #[test]
    fn overlapping_calls_never_give_back_tool_time() {
        let clock = RunClock::new(2000.0, 250.0);
        // 300 s of tool time, then two concurrent 100 s calls charged 20 s each.
        clock.begin_at(0, at(&clock, 300));
        clock.begin_at(1, at(&clock, 300));
        let mid = clock.charged_secs_at(at(&clock, 350));
        assert!(mid >= 300.0, "{mid}");
        clock.end_at(0, at(&clock, 400), 20_000.0, None);
        clock.end_at(1, at(&clock, 400), 20_000.0, None);
        let charged = clock.charged_secs_at(at(&clock, 400));
        assert!((charged - 340.0).abs() < 1e-3, "{charged}");
        // Charged time never exceeds real time.
        let c2 = RunClock::new(2000.0, 250.0);
        c2.begin_at(0, at(&c2, 0));
        c2.begin_at(1, at(&c2, 0));
        c2.end_at(0, at(&c2, 10), 10_000.0, None);
        c2.end_at(1, at(&c2, 10), 10_000.0, None);
        let charged = c2.charged_secs_at(at(&c2, 10));
        assert!((charged - 10.0).abs() < 1e-3, "{charged}");
    }

    #[test]
    fn a_dropped_call_counts_real_time() {
        let clock = RunClock::new(2000.0, 250.0);
        {
            let _call = clock.begin(0);
            std::thread::sleep(Duration::from_millis(20));
        }
        let charged = clock.charged_secs();
        let wall = clock.started.elapsed().as_secs_f64();
        assert!(clock.inner.lock().unwrap().in_flight.is_empty());
        assert!((wall - charged).abs() < 0.005, "{wall} {charged}");
    }
}
