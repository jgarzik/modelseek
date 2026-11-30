Add a `pub priority: u8` field to `Item` across the three modules:
1. `src/types.rs`: add `pub priority: u8` to `struct Item` and update `Item::new(name: &str, weight: u32, priority: u8) -> Self`.
2. `src/calc.rs`: add `pub fn weighted_priority(items: &[Item]) -> u64` returning the sum of `(item.weight as u64) * (item.priority as u64)`.
3. `src/format.rs`: update `describe(item: &Item) -> String` to format as `"{name} (w={weight}, p={priority})"`.
Update any existing tests in `src/lib.rs` and verify with `cargo test`.
