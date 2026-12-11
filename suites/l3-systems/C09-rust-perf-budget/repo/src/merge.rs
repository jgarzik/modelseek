//! Combining several inputs into one ordered event stream.
//!
//! Events are ordered by `(timestamp, input index, line number)`, so the
//! order is total and independent of how the inputs were interleaved.
//!
//! The same request is often logged by more than one tier (say, the edge
//! proxy and the application). After ordering, an event whose `req` id was
//! already seen earlier in the stream is dropped as a duplicate; events
//! without a `req` are never duplicates.

use crate::parse::Event;
use std::collections::HashSet;

/// Merges per-input event lists into a single ordered list.
pub fn merge(inputs: Vec<Vec<Event>>) -> Vec<Event> {
    let total = inputs.iter().map(Vec::len).sum();
    let mut all = Vec::with_capacity(total);
    for evs in inputs {
        all.extend(evs);
    }
    all.sort_by_key(|e| (e.ts, e.file, e.line));
    all
}

/// Removes events whose request id was seen earlier. Returns the number of
/// events dropped.
pub fn dedupe(events: &mut Vec<Event>) -> usize {
    let mut seen: HashSet<String> = HashSet::new();
    let before = events.len();
    events.retain(|e| match &e.req {
        Some(r) => seen.insert(r.clone()),
        None => true,
    });
    before - events.len()
}
