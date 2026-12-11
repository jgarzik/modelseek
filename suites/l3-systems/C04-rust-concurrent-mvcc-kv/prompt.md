Implement a thread-safe Multi-Version Concurrency Control (MVCC) transactional key-value store with Snapshot Isolation and Serializable conflict detection across `src/store.rs`, `src/txn.rs`, and `src/lib.rs`.

### Specification
Keep the public types and method signatures in `src/lib.rs`:
- `MvccStore::new() -> Arc<Self>` (or `Self` wrapped in `Arc` — preserve exact signatures in `src/lib.rs`!)
- `MvccStore::begin(self: &Arc<Self>) -> Txn` — starts a transaction with a snapshot read timestamp `read_ts` and registers it in the active transaction table (so GC cannot discard versions visible to it). Dropping a `Txn` without committing automatically aborts it and deregisters it from active transactions!
- `Txn` operations:
  - `get(&mut self, key: &str) -> Option<String>`:
    - Read-your-own-writes: if this `Txn` previously `put(k, v)`, return `Some(v)`; if it `delete(k)`, return `None`.
    - Otherwise return the latest committed version of `key` with `commit_ts <= read_ts` (or `None` if never written or latest visible version is a tombstone).
    - Records `key` in the transaction's read set (for serializable conflict checking).
  - `put(&mut self, key: impl Into<String>, val: impl Into<String>)` — buffers write locally (not visible to other transactions until commit).
  - `delete(&mut self, key: impl Into<String>)` — buffers a tombstone locally.
  - `scan(&mut self, start: &str, end: &str) -> Vec<(String, String)>`:
    - Returns all visible `(key, value)` pairs with `start <= key < end` in lexicographical key order, merging the snapshot at `read_ts` with this transaction's buffered writes AND tombstones (deleted keys MUST NOT appear in `scan`!).
    - Records the scanned range `[start, end)` in the transaction's range-read set (so serializable commits detect phantom/range write conflicts too!).
  - `commit(mut self) -> Result<u64, TxnError>` (Snapshot Isolation — First-Committer-Wins):
    - Read-only transactions always succeed immediately and return `read_ts`.
    - For read-write transactions: atomically verify that NO key in `write_set` has a committed version with `commit_ts > read_ts`. If any does, abort and return `Err(TxnError::WriteConflict)`.
    - Otherwise assign a new strictly increasing `commit_ts`, publish all buffered writes/tombstones atomically at `commit_ts`, deregister from active transactions, and return `Ok(commit_ts)`.
  - `commit_serializable(mut self) -> Result<u64, TxnError>` (Serializable / Write-Skew Prevention):
    - Read-only transactions succeed immediately.
    - Atomically verify BOTH:
      1. First-Committer-Wins on `write_set` (no committed version with `commit_ts > read_ts` for any key in `write_set`).
      2. Read-set & range-read validation: NO key read via `get(k)` AND NO key falling inside any scanned range `[start, end)` has a committed version with `commit_ts > read_ts`!
      - If either check fails, abort and return `Err(TxnError::SerializationConflict)`.
      - This must guarantee that concurrent transactions reading overlapping keys/ranges and writing disjoint keys (e.g., bank account invariant / write skew) NEVER both commit!
  - `abort(mut self)` — discards buffered writes and deregisters from active transactions.
- `MvccStore::version_count(&self) -> usize` — total number of stored version entries (including tombstones) across all keys.
- `MvccStore::gc(&self) -> usize`:
  - Computes `safe_ts` = minimum `read_ts` across all currently active transactions (or current latest `commit_ts` if no transactions are active).
  - For each key, keeps the latest version with `commit_ts <= safe_ts` (plus all versions with `commit_ts > safe_ts`) and removes all strictly older obsolete versions (and removes a single tombstoned key chain if its latest version <= `safe_ts` is a tombstone and no newer versions exist).
  - Returns the number of version entries reclaimed.

Verify with `cargo test` (std-only Rust).
