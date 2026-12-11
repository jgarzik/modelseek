//! Event stream for observers (metrics exporters, tracing, tests).

use crate::id::JobId;
use crate::status::Outcome;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Mutex;

/// Something that happened to a job.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Event {
    /// The job was accepted.
    Submitted {
        /// Job id.
        id: JobId,
    },
    /// A worker started an attempt.
    Started {
        /// Job id.
        id: JobId,
        /// Attempt number, starting at 1.
        attempt: u32,
    },
    /// An attempt failed and the job was re-queued.
    Retrying {
        /// Job id.
        id: JobId,
        /// The attempt that failed.
        attempt: u32,
        /// Its error.
        error: String,
    },
    /// The job reached a final state.
    Finished {
        /// Job id.
        id: JobId,
        /// Its outcome.
        outcome: Outcome,
    },
}

pub(crate) struct EventBus {
    subscribers: Mutex<Vec<Sender<Event>>>,
    /// Fast path: skip locking when nobody listens.
    count: AtomicUsize,
}

impl EventBus {
    pub(crate) fn new() -> Self {
        EventBus {
            subscribers: Mutex::new(Vec::new()),
            count: AtomicUsize::new(0),
        }
    }

    pub(crate) fn subscribe(&self) -> Receiver<Event> {
        let (tx, rx) = channel();
        let mut subs = self.subscribers.lock().unwrap_or_else(|p| p.into_inner());
        subs.push(tx);
        self.count.store(subs.len(), Ordering::Release);
        rx
    }

    /// Deliver `make()` to every live subscriber; drop disconnected ones.
    pub(crate) fn emit<F: FnOnce() -> Event>(&self, make: F) {
        if self.count.load(Ordering::Acquire) == 0 {
            return;
        }
        let ev = make();
        let mut subs = self.subscribers.lock().unwrap_or_else(|p| p.into_inner());
        subs.retain(|s| s.send(ev.clone()).is_ok());
        self.count.store(subs.len(), Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dropped_receivers_are_pruned() {
        let bus = EventBus::new();
        let rx1 = bus.subscribe();
        let rx2 = bus.subscribe();
        drop(rx2);
        let id = JobId::from_raw(1);
        bus.emit(|| Event::Submitted { id });
        assert_eq!(rx1.try_recv().unwrap(), Event::Submitted { id });
        assert_eq!(bus.count.load(Ordering::Acquire), 1);
    }
}
