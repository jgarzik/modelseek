Implement a thread-safe `LruCache<K, V>` in `src/lib.rs` (where `K: Eq + Hash + Clone`, `V: Clone`, `LruCache` is `Send + Sync`):
- `pub fn new(capacity: usize) -> Self` (if `capacity == 0`, `put` is a no-op and `len` stays 0)
- `pub fn capacity(&self) -> usize`
- `pub fn len(&self) -> usize`
- `pub fn is_empty(&self) -> bool`
- `pub fn get(&self, key: &K) -> Option<V>` (marks key as most-recently-used)
- `pub fn put(&self, key: K, value: V) -> Option<V>` (inserts or updates value, marking key as MRU, evicting LRU if over capacity; returns previous value for `key` if updated)
- `pub fn remove(&self, key: &K) -> Option<V>`
Use interior synchronization (`std::sync::Mutex`) so methods take `&self`. Verify with `cargo test`.
