Implement a generic binary search tree `Bst<T: Ord>` in `src/lib.rs` with these exact public methods:
- `pub fn new() -> Self`
- `pub fn len(&self) -> usize` and `pub fn is_empty(&self) -> bool`
- `pub fn insert(&mut self, value: T) -> bool` (returns `true` if inserted, `false` if already present; no duplicates)
- `pub fn contains(&self, value: &T) -> bool`
- `pub fn remove(&mut self, value: &T) -> bool` (returns `true` if removed, `false` if absent; handles 0, 1, and 2 children including root removal)
- `pub fn min(&self) -> Option<&T>` and `pub fn max(&self) -> Option<&T>`
- `pub fn in_order(&self) -> Vec<&T>` (returns elements in strictly ascending order)
Use only Rust `std`. Verify with `cargo test`.
