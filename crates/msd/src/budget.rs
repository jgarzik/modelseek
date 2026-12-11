//! Run time budget on a normalized clock.
//!
//! A task's `timeout_secs` is a budget of "seconds at reference speed". Time spent outside the
//! LLM (tool calls, compiles, tests) counts as real time. Time spent inside an LLM call is
//! charged as if the model ran at the reference prefill/decode speed, or its real time if that
//! is shorter. So a slower model gets the same amount of work as a fast one, and no model gets
//! less time than the plain wall clock would give it. A hard real-time cap (a multiple of the
//! budget) still stops hangs and runaway loops.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Recorded on each run (`runs.budget_policy`) so results measured under a different rule can
/// be told apart.
pub const POLICY: &str = "normalized-v1";

/// Time to charge for one LLM call: its prefill part (time to first token) at
/// `min(1, measured prefill / reference prefill)` of real time and its generation part at
/// `min(1, measured decode / reference decode)`. Unknown speeds are charged at real time.
pub fn charge_ms(
    total_ms: f64,
    ttft_ms: Option<f64>,
    prefill_tok_s: Option<f64>,
    decode_tok_s: Option<f64>,
    ref_prefill_tok_s: f64,
    ref_decode_tok_s: f64,
) -> f64 {
    let total = total_ms.max(0.0);
    let prefill = ttft_ms.unwrap_or(0.0).clamp(0.0, total);
    let generate = total - prefill;
    let factor = |measured: Option<f64>, reference: f64| match measured {
        Some(m) if m.is_finite() && m > 0.0 && reference > 0.0 => (m / reference).min(1.0),
        _ => 1.0,
    };
    prefill * factor(prefill_tok_s, ref_prefill_tok_s)
        + generate * factor(decode_tok_s, ref_decode_tok_s)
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
pub struct RunClock {
    started: Instant,
    ref_prefill_tok_s: f64,
    ref_decode_tok_s: f64,
    llm_real_us: AtomicU64,
    llm_charged_us: AtomicU64,
    /// Charge factor of the last finished call (parts per million), applied to calls still in
    /// flight so a long slow generation is not counted at full real time meanwhile.
    last_factor_ppm: AtomicU64,
    in_flight: Mutex<HashMap<u32, Instant>>,
}

impl RunClock {
    pub fn new(ref_prefill_tok_s: f64, ref_decode_tok_s: f64) -> Arc<Self> {
        Arc::new(Self {
            started: Instant::now(),
            ref_prefill_tok_s,
            ref_decode_tok_s,
            llm_real_us: AtomicU64::new(0),
            llm_charged_us: AtomicU64::new(0),
            last_factor_ppm: AtomicU64::new(1_000_000),
            in_flight: Mutex::new(HashMap::new()),
        })
    }

    /// Start timing an LLM call; finish it with [`LlmCall::finish`] (or drop it, which charges
    /// real time, e.g. for a failed or cancelled call).
    pub fn begin(self: &Arc<Self>, seq_idx: u32) -> LlmCall {
        let at = Instant::now();
        self.in_flight.lock().unwrap().insert(seq_idx, at);
        LlmCall {
            clock: self.clone(),
            seq_idx,
            at,
            done: false,
        }
    }

    fn end(&self, seq_idx: u32, real_ms: f64, charged_ms: f64) {
        self.in_flight.lock().unwrap().remove(&seq_idx);
        self.llm_real_us
            .fetch_add((real_ms.max(0.0) * 1000.0) as u64, Ordering::Relaxed);
        self.llm_charged_us
            .fetch_add((charged_ms.max(0.0) * 1000.0) as u64, Ordering::Relaxed);
        if real_ms > 0.0 {
            let ppm = ((charged_ms / real_ms).clamp(0.0, 1.0) * 1_000_000.0) as u64;
            self.last_factor_ppm.store(ppm, Ordering::Relaxed);
        }
    }

    /// Seconds charged so far: real time outside LLM calls plus the normalized time of finished
    /// calls and of calls in flight.
    pub fn charged_secs(&self) -> f64 {
        self.charged_secs_at(Instant::now())
    }

    fn charged_secs_at(&self, now: Instant) -> f64 {
        let wall = now.duration_since(self.started).as_secs_f64();
        let real = self.llm_real_us.load(Ordering::Relaxed) as f64 / 1e6;
        let charged = self.llm_charged_us.load(Ordering::Relaxed) as f64 / 1e6;
        let factor = self.last_factor_ppm.load(Ordering::Relaxed) as f64 / 1e6;
        let in_flight: f64 = self
            .in_flight
            .lock()
            .unwrap()
            .values()
            .map(|t| now.saturating_duration_since(*t).as_secs_f64())
            .sum();
        // Overlapping calls (rare) can make this smaller than it should be; never negative.
        (wall - real - in_flight + charged + in_flight * factor).max(0.0)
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
        self.clock.end(self.seq_idx, total_ms, charged);
        self.done = true;
    }
}

impl Drop for LlmCall {
    fn drop(&mut self) {
        if !self.done {
            let real = self.at.elapsed().as_secs_f64() * 1000.0;
            self.clock.end(self.seq_idx, real, real);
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
    fn clock_charges_tool_time_in_full_and_llm_time_normalized() {
        let clock = RunClock::new(2000.0, 250.0);
        let t0 = clock.started;
        // Simulate: a finished 8 s call charged 2 s; 1 s of tool time around it.
        clock.end(0, 8_000.0, 2_000.0);
        let charged = clock.charged_secs_at(t0 + Duration::from_secs(9));
        assert!((charged - 3.0).abs() < 1e-3, "{charged}");
        // A call in flight for 4 s is charged at the last factor (0.25): 3 + 1 = 4 s.
        clock
            .in_flight
            .lock()
            .unwrap()
            .insert(1, t0 + Duration::from_secs(9));
        let charged = clock.charged_secs_at(t0 + Duration::from_secs(13));
        assert!((charged - 4.0).abs() < 1e-3, "{charged}");
    }

    #[test]
    fn a_dropped_call_counts_real_time() {
        let clock = RunClock::new(2000.0, 250.0);
        {
            let _call = clock.begin(0);
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(clock.in_flight.lock().unwrap().is_empty());
        let real = clock.llm_real_us.load(Ordering::Relaxed);
        assert_eq!(real, clock.llm_charged_us.load(Ordering::Relaxed));
        assert!(real >= 20_000);
    }
}
