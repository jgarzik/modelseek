//! Registry of completion callbacks, keyed by job id.
//!
//! Kept outside `JobRecord` so that records stay small for the (common)
//! jobs nobody registers a callback for.

use crate::id::JobId;
use crate::status::Outcome;
use std::collections::HashMap;
use std::sync::Mutex;

pub(crate) type Callback = Box<dyn FnOnce(JobId, &Outcome) + Send + 'static>;

const SHARDS: usize = 16;

pub(crate) struct CallbackRegistry {
    shards: Vec<Mutex<HashMap<JobId, Vec<Callback>>>>,
}

impl CallbackRegistry {
    pub(crate) fn new() -> Self {
        CallbackRegistry {
            shards: (0..SHARDS).map(|_| Mutex::new(HashMap::new())).collect(),
        }
    }

    fn shard(&self, id: JobId) -> &Mutex<HashMap<JobId, Vec<Callback>>> {
        &self.shards[(id.as_u64() as usize) % SHARDS]
    }

    /// Queue `cb` to be run when `id` finishes.
    pub(crate) fn add(&self, id: JobId, cb: Callback) {
        self.shard(id)
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .entry(id)
            .or_default()
            .push(cb);
    }

    /// Remove and return every callback registered for `id`.
    pub(crate) fn take(&self, id: JobId) -> Vec<Callback> {
        self.shard(id)
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(&id)
            .unwrap_or_default()
    }

    /// Callbacks registered but not yet run (diagnostics).
    pub(crate) fn pending(&self) -> usize {
        self.shards
            .iter()
            .map(|s| {
                s.lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .values()
                    .map(Vec::len)
                    .sum::<usize>()
            })
            .sum()
    }
}

/// Run callbacks for a finished job. A panicking callback does not prevent
/// the others from running.
pub(crate) fn run_callbacks(id: JobId, outcome: &Outcome, cbs: Vec<Callback>) {
    for cb in cbs {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cb(id, outcome)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    #[test]
    fn add_take_run() {
        let reg = CallbackRegistry::new();
        let hits = Arc::new(AtomicUsize::new(0));
        let id = JobId::from_raw(9);
        for _ in 0..3 {
            let h = hits.clone();
            reg.add(id, Box::new(move |_, _| {
                h.fetch_add(1, Ordering::SeqCst);
            }));
        }
        assert_eq!(reg.pending(), 3);
        let cbs = reg.take(id);
        assert_eq!(reg.pending(), 0);
        run_callbacks(id, &Outcome::Cancelled, cbs);
        assert_eq!(hits.load(Ordering::SeqCst), 3);
        assert!(reg.take(id).is_empty());
    }
}
