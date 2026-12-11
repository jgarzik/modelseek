//! Run time budget on a normalized clock.
//!
//! A task's `timeout_secs` is a budget of "seconds at reference speed". Time spent outside the
//! LLM (tool calls, compiles, tests) counts as real time. Time spent inside an LLM call is
//! charged as if the model ran at the reference prefill/decode speed, or its real time if that
//! is shorter. So a slower model gets the same amount of work as a fast one, and no model gets
//! less time than the plain wall clock would give it. A hard real-time cap (a multiple of the
//! budget) still stops hangs and runaway loops.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Recorded on each run (`runs.budget_policy`) so results measured under a different rule can
/// be told apart.
pub const POLICY: &str = "normalized-v1";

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
    let factor = |measured: Option<f64>, reference: f64| match measured {
        Some(m) if m.is_finite() && m > 0.0 && reference > 0.0 => (m / reference).min(1.0),
        _ => 1.0,
    };
    let f_prefill = factor(prefill_tok_s, ref_prefill_tok_s);
    let f_decode = factor(decode_tok_s, ref_decode_tok_s);
    match ttft_ms {
        Some(t) => {
            let prefill = t.clamp(0.0, total);
            prefill * f_prefill + (total - prefill) * f_decode
        }
        None => total * f_prefill.max(f_decode),
    }
}

/// Prompt-processing time of a non-streaming llama.cpp response (`timings.prompt_ms`), used as
/// its time to first token.
pub fn prompt_ms_from_timings(val: &serde_json::Value) -> Option<f64> {
    val.get("timings")?
        .get("prompt_ms")?
        .as_f64()
        .filter(|v| v.is_finite() && *v >= 0.0)
}

/// Why a run must stop, if it must: budget used up on the normalized clock, or the hard
/// real-time cap reached.
pub fn clock_verdict(
    charged_secs: f64,
    wall_secs: f64,
    budget_secs: f64,
    wall_cap_factor: f64,
) -> Option<&'static str> {
    if charged_secs >= budget_secs {
        Some("time budget used up (normalized clock)")
    } else if wall_secs >= budget_secs * wall_cap_factor.max(1.0) {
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
    /// Charge factor of the last finished call, applied to calls still in flight so a long
    /// slow generation is not counted at full real time meanwhile.
    last_factor: f64,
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
                last_factor: 1.0,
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

    fn end_at(&self, seq_idx: u32, now: Instant, charged_ms: f64) {
        let mut g = self.inner.lock().unwrap();
        let Some(start) = g.in_flight.remove(&seq_idx) else {
            return;
        };
        if g.in_flight.is_empty()
            && let Some(since) = g.busy_since.take()
        {
            g.busy_closed += now.saturating_duration_since(since).as_secs_f64();
        }
        let real = now.saturating_duration_since(start).as_secs_f64();
        let charged = (charged_ms / 1000.0).max(0.0);
        g.llm_charged += charged;
        if real > 0.0 {
            g.last_factor = (charged / real).clamp(0.0, 1.0);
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
        let in_flight: f64 = g
            .in_flight
            .values()
            .map(|t| now.saturating_duration_since(*t).as_secs_f64())
            .sum();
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
    pub fn finish(
        mut self,
        total_ms: f64,
        ttft_ms: Option<f64>,
        prefill_tok_s: Option<f64>,
        decode_tok_s: Option<f64>,
    ) {
        let charged = charge_ms(
            total_ms,
            ttft_ms,
            prefill_tok_s,
            decode_tok_s,
            self.clock.ref_prefill_tok_s,
            self.clock.ref_decode_tok_s,
        );
        self.clock.end_at(self.seq_idx, Instant::now(), charged);
        self.done = true;
    }
}

impl Drop for LlmCall {
    fn drop(&mut self) {
        if !self.done {
            let real = self.at.elapsed().as_secs_f64() * 1000.0;
            self.clock.end_at(self.seq_idx, Instant::now(), real);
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
        assert_eq!(clock_verdict(100.0, 100.0, 1200.0, 4.0), None);
        assert!(
            clock_verdict(1200.0, 1300.0, 1200.0, 4.0)
                .unwrap()
                .contains("budget")
        );
        assert!(
            clock_verdict(900.0, 4800.0, 1200.0, 4.0)
                .unwrap()
                .contains("cap")
        );
        // A cap factor below 1 never cuts the budget short.
        assert_eq!(clock_verdict(1000.0, 1100.0, 1200.0, 0.5), None);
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
    fn non_streaming_prompt_time_comes_from_llama_timings() {
        let v = serde_json::json!({"timings": {"prompt_ms": 50000.0, "predicted_ms": 10000.0}});
        assert_eq!(prompt_ms_from_timings(&v), Some(50_000.0));
        assert_eq!(prompt_ms_from_timings(&serde_json::json!({})), None);
    }

    fn at(clock: &RunClock, secs: u64) -> Instant {
        clock.started + Duration::from_secs(secs)
    }

    #[test]
    fn clock_charges_tool_time_in_full_and_llm_time_normalized() {
        let clock = RunClock::new(2000.0, 250.0);
        // 1 s of tool time, then an 8 s call charged 2 s: 3 s.
        clock.begin_at(0, at(&clock, 1));
        clock.end_at(0, at(&clock, 9), 2_000.0);
        let charged = clock.charged_secs_at(at(&clock, 9));
        assert!((charged - 3.0).abs() < 1e-3, "{charged}");
        // A call in flight for 4 s is charged at the last factor (0.25): 3 + 1 = 4 s.
        clock.begin_at(1, at(&clock, 9));
        let charged = clock.charged_secs_at(at(&clock, 13));
        assert!((charged - 4.0).abs() < 1e-3, "{charged}");
    }

    #[test]
    fn overlapping_calls_never_give_back_tool_time() {
        let clock = RunClock::new(2000.0, 250.0);
        // 300 s of tool time, then two concurrent 100 s calls charged 20 s each.
        clock.begin_at(0, at(&clock, 300));
        clock.begin_at(1, at(&clock, 300));
        let mid = clock.charged_secs_at(at(&clock, 350));
        assert!(mid >= 300.0, "{mid}");
        clock.end_at(0, at(&clock, 400), 20_000.0);
        clock.end_at(1, at(&clock, 400), 20_000.0);
        let charged = clock.charged_secs_at(at(&clock, 400));
        assert!((charged - 340.0).abs() < 1e-3, "{charged}");
        // Charged time never exceeds real time.
        let c2 = RunClock::new(2000.0, 250.0);
        c2.begin_at(0, at(&c2, 0));
        c2.begin_at(1, at(&c2, 0));
        c2.end_at(0, at(&c2, 10), 10_000.0);
        c2.end_at(1, at(&c2, 10), 10_000.0);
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
