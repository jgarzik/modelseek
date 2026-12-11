//! Job identifiers.

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

/// Opaque identifier of a submitted job. Ids are unique per scheduler and
/// strictly increasing in submission order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct JobId(u64);

impl JobId {
    /// Raw numeric value (useful for logging and as a map key).
    pub fn as_u64(self) -> u64 {
        self.0
    }

    #[allow(dead_code)]
    pub(crate) fn from_raw(raw: u64) -> Self {
        JobId(raw)
    }
}

impl fmt::Display for JobId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "job#{}", self.0)
    }
}

/// Hands out fresh ids. Ids start at 1 so that 0 never names a job.
#[derive(Debug)]
pub(crate) struct IdAllocator {
    next: AtomicU64,
}

impl IdAllocator {
    pub(crate) fn new() -> Self {
        IdAllocator {
            next: AtomicU64::new(1),
        }
    }

    pub(crate) fn next_id(&self) -> JobId {
        JobId(self.next.fetch_add(1, Ordering::Relaxed))
    }

    /// Number of ids handed out so far.
    pub(crate) fn issued(&self) -> u64 {
        self.next.load(Ordering::Relaxed) - 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_are_increasing_and_start_at_one() {
        let alloc = IdAllocator::new();
        let a = alloc.next_id();
        let b = alloc.next_id();
        assert_eq!(a.as_u64(), 1);
        assert!(b > a);
        assert_eq!(alloc.issued(), 2);
        assert_eq!(format!("{a}"), "job#1");
    }
}
