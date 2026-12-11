//! The ready queue: one FIFO lane per priority, shared by all workers.
//!
//! Entries are never removed eagerly. Cancelling a queued job, or raising
//! its priority (which pushes a second entry into a higher lane), leaves a
//! stale entry behind; `pop_claim` discards entries whose job is no longer
//! `Queued`. Claiming happens under the queue lock so that two workers can
//! never both start the same entry.

use crate::record::JobRecord;
use crate::spec::MAX_PRIORITY;
use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::Duration;

const LANES: usize = MAX_PRIORITY as usize + 1;

struct Lanes {
    lanes: [VecDeque<Arc<JobRecord>>; LANES],
    closed: bool,
}

impl Lanes {
    fn pop_highest(&mut self) -> Option<Arc<JobRecord>> {
        self.lanes.iter_mut().rev().find_map(|l| l.pop_front())
    }

    fn len(&self) -> usize {
        self.lanes.iter().map(VecDeque::len).sum()
    }
}

pub(crate) struct ReadyQueue {
    inner: Mutex<Lanes>,
    available: Condvar,
}

impl ReadyQueue {
    pub(crate) fn new() -> Self {
        ReadyQueue {
            inner: Mutex::new(Lanes {
                lanes: Default::default(),
                closed: false,
            }),
            available: Condvar::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, Lanes> {
        self.inner.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Append `rec` to lane `priority`. Returns `false` if the queue is
    /// closed (the entry is dropped).
    pub(crate) fn push(&self, priority: u8, rec: Arc<JobRecord>) -> bool {
        let lane = (priority as usize).min(LANES - 1);
        let mut q = self.lock();
        if q.closed {
            return false;
        }
        q.lanes[lane].push_back(rec);
        drop(q);
        self.available.notify_one();
        true
    }

    /// Block until a job can be claimed (`Queued -> Running`) and return it
    /// with its attempt number. Returns `None` once the queue is closed and
    /// drained of claimable entries.
    pub(crate) fn pop_claim(&self) -> Option<(Arc<JobRecord>, u32)> {
        let mut q = self.lock();
        loop {
            while let Some(rec) = q.pop_highest() {
                if let Some(attempt) = rec.try_claim() {
                    return Some((rec, attempt));
                }
                // Stale entry (cancelled, or a lower-priority duplicate of
                // a boosted job that already ran): drop it.
            }
            if q.closed {
                return None;
            }
            q = self
                .available
                .wait_timeout(q, Duration::from_millis(250))
                .unwrap_or_else(|p| p.into_inner())
                .0;
        }
    }

    /// Stop accepting entries and wake every idle worker.
    pub(crate) fn close(&self) {
        let mut q = self.lock();
        q.closed = true;
        for lane in q.lanes.iter_mut() {
            lane.clear();
        }
        drop(q);
        self.available.notify_all();
    }

    /// Entries currently in the lanes, stale ones included.
    pub(crate) fn len(&self) -> usize {
        self.lock().len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::id::JobId;
    use crate::spec::JobSpec;
    use crate::status::JobStatus;

    fn queued(id: u64) -> Arc<JobRecord> {
        let r = JobRecord::new(
            JobId::from_raw(id),
            JobSpec::new("q", |_| Ok(String::new())),
            vec![],
            0,
        );
        assert!(r.transition(JobStatus::Pending, JobStatus::Queued));
        Arc::new(r)
    }

    #[test]
    fn higher_lane_first_then_fifo() {
        let q = ReadyQueue::new();
        q.push(0, queued(1));
        q.push(2, queued(2));
        q.push(0, queued(3));
        let order: Vec<u64> = (0..3).map(|_| q.pop_claim().unwrap().0.id.as_u64()).collect();
        assert_eq!(order, vec![2, 1, 3]);
    }

    #[test]
    fn stale_entries_are_skipped() {
        let q = ReadyQueue::new();
        let a = queued(1);
        q.push(1, a.clone());
        q.push(0, a.clone());
        q.push(0, queued(2));
        assert_eq!(q.pop_claim().unwrap().0.id.as_u64(), 1);
        assert_eq!(q.pop_claim().unwrap().0.id.as_u64(), 2);
        q.close();
        assert!(q.pop_claim().is_none());
        assert!(!q.push(0, queued(3)));
    }
}
