Implement a crash-safe, segmented Raft write-ahead log (WAL) with log truncation and snapshot compaction across `src/codec.rs`, `src/wal.rs`, `src/log.rs`, and `src/lib.rs`.

### Specification
1. **Binary framing (`src/codec.rs`)**:
   - Every WAL record on disk is framed as:
     - `magic: [u8; 4]` = `b"RWAL"`
     - `kind: u8` (`1` = AppendEntry, `2` = TruncateAfter, `3` = CompactSnapshot)
     - Payload layouts (all integers little-endian): AppendEntry = `index: u64 || term: u64 || data`; TruncateAfter = `index: u64`; CompactSnapshot = `index: u64 || term: u64`.
     - `payload_len: u32` (little-endian)
     - `payload: [u8; payload_len]`
     - `crc32: u32` (little-endian IEEE 802.3 CRC32 over `kind || payload_len_le || payload`)
   - Decoding from a byte stream must return `(Record, bytes_consumed)` and stop cleanly at EOF, torn tail, bad magic, or bad CRC32 without panicking on arbitrarily large `payload_len`.
2. **Segmented WAL (`src/wal.rs`)**:
   - Segments live in `dir` named `seg-00000001.wal`, `seg-00000002.wal`, ... (8-digit 1-based monotonic segment IDs). The WAL directory must contain only these segment files (no lock, metadata, or snapshot files).
   - Rotate to a new segment whenever appending a record would cause the active segment size to exceed `max_segment_bytes` (unless the active segment is currently empty, in which case write the single oversized record to it).
   - On `open(dir, max_segment_bytes)`: replay all segments in ascending numeric ID order. If the **last** segment has a torn/corrupted tail, truncate that segment back to the last valid record boundary (preserving all valid preceding records) and continue. If any earlier non-final segment contains any corrupted or torn record (anywhere in the file, including at its end), return an `io::Error` (`InvalidData`).
   - Support `prune_obsolete_segments(min_keep_seg_id)` to delete older segment files safely.
3. **Raft Log (`src/log.rs` & `src/lib.rs`)**:
   - Public types in `src/lib.rs`:
     - `pub struct Entry { pub index: u64, pub term: u64, pub data: Vec<u8> }`
     - `pub struct LogError` (or `std::io::Error` — keep exact existing signatures in `src/lib.rs`!)
     - `RaftLog::open(dir: impl AsRef<Path>, max_segment_bytes: u64) -> Result<Self, LogError>`
     - `append(&mut self, term: u64, data: Vec<u8>) -> Result<u64, LogError>` — assigns next monotonic index (`last_index() + 1`), persists to WAL, returns index.
     - `append_batch(&mut self, entries: &[Entry]) -> Result<(), LogError>` — Raft AppendEntries conflict resolution:
       - Entries must have strictly contiguous ascending indices.
       - Ignore entries with `index <= snapshot_index` ONLY if they match (or skip already-compacted prefix if `index <= snapshot_index` and `index == snapshot_index` implies `term == snapshot_term`, else return `Err(LogError::InvalidIndex)`).
       - If the first non-compacted entry has `index > last_index() + 1`, return `Err(LogError::Gap)`.
       - If an incoming entry overlaps an existing index with the **same** term, keep it (do not truncate!).
       - If an incoming entry overlaps an existing index with a **different** term, truncate the log after `entry.index - 1` (persisting a `TruncateAfter` WAL record!) and append the conflicting entry and all subsequent entries.
     - `get(&self, index: u64) -> Option<&Entry>` — returns `None` if `index <= snapshot_index` or `index > last_index()`.
     - `term_at(&self, index: u64) -> Option<u64>` — returns `Some(0)` for `index == 0` when `snapshot_index == 0`, `Some(snapshot_term)` when `index == snapshot_index`, entry's term if in log, `None` otherwise.
     - `slice(&self, start_index: u64, max_bytes: usize) -> Vec<Entry>` — returns entries starting at `start_index` (empty if `start_index <= snapshot_index` or `start_index > last_index()`), always returning at least 1 entry if available even if its `data.len() > max_bytes`, stopping before exceeding `max_bytes` total payload bytes.
     - `truncate_after(&mut self, index: u64) -> Result<(), LogError>` — removes all entries with `e.index > index`. Fails with `LogError::Compacted` if `index < snapshot_index`. Persists `TruncateAfter` record so reopen preserves truncation.
     - `compact_through(&mut self, index: u64, term: u64) -> Result<(), LogError>` — advances snapshot watermark to `(index, term)`. Must validate `index >= snapshot_index` (if `index == snapshot_index`, require `term == snapshot_term`), and if `index <= last_index()`, verify `term_at(index) == Some(term)` (else `LogError::TermMismatch`). Allows compacting *past* `last_index()` (e.g., InstallSnapshot from leader), clearing all older entries and setting `last_index() == index`. Persists `CompactSnapshot` and deletes any older WAL segments whose records are no longer needed for recovery!
     - `snapshot_index(&self) -> u64`, `snapshot_term(&self) -> u64`, `first_index(&self) -> u64` (`snapshot_index + 1`), `last_index(&self) -> u64`, `last_term(&self) -> u64`, `segment_count(&self) -> usize`.

Verify with `cargo test`. Do not add external crate dependencies (std only).
