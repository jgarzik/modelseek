//! Tracks the number of unfinished jobs so callers can wait for quiescence.

use std::sync::{Condvar, Mutex};
use std::time::Instant;

pub(crate) struct Outstanding {
    count: Mutex<usize>,
    zero: Condvar,
}

impl Outstanding {
    pub(crate) fn new() -> Self {
        Outstanding {
            count: Mutex::new(0),
            zero: Condvar::new(),
        }
    }

    pub(crate) fn inc(&self) {
        *self.count.lock().unwrap_or_else(|p| p.into_inner()) += 1;
    }

    pub(crate) fn dec(&self) {
        let mut c = self.count.lock().unwrap_or_else(|p| p.into_inner());
        debug_assert!(*c > 0, "outstanding underflow");
        *c = c.saturating_sub(1);
        if *c == 0 {
            self.zero.notify_all();
        }
    }

    pub(crate) fn get(&self) -> usize {
        *self.count.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Wait until the count is zero. Returns `false` on timeout.
    pub(crate) fn wait_zero(&self, deadline: Option<Instant>) -> bool {
        let mut c = self.count.lock().unwrap_or_else(|p| p.into_inner());
        while *c != 0 {
            match deadline {
                None => c = self.zero.wait(c).unwrap_or_else(|p| p.into_inner()),
                Some(d) => {
                    let now = Instant::now();
                    if now >= d {
                        return false;
                    }
                    c = self
                        .zero
                        .wait_timeout(c, d - now)
                        .unwrap_or_else(|p| p.into_inner())
                        .0;
                }
            }
        }
        true
    }
}
