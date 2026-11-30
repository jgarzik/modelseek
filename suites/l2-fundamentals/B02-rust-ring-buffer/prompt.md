Implement a fixed-capacity generic circular ring buffer `RingBuffer<T>` in `src/lib.rs`:
- `pub fn with_capacity(capacity: usize) -> Result<Self, &'static str>` (returns `Err` when `capacity == 0`)
- `pub fn capacity(&self) -> usize`
- `pub fn len(&self) -> usize`
- `pub fn is_empty(&self) -> bool`
- `pub fn is_full(&self) -> bool`
- `pub fn push(&mut self, item: T) -> Result<(), T>` (returns `Err(item)` without overwriting if full)
- `pub fn pop(&mut self) -> Option<T>` (FIFO)
- `pub fn peek(&self) -> Option<&T>`
- `pub fn clear(&mut self)` (must drop all stored elements)
Verify with `cargo test`.
