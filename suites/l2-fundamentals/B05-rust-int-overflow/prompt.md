Fix the integer overflow vulnerabilities in `src/lib.rs`:
1. `pub fn total_allocation_bytes(blocks: u64, block_size: u64, header_bytes: u64) -> Option<u64>` must return `None` on overflow instead of wrapping or panicking.
2. `pub fn remaining_budget(budget: u64, spent: &[u64]) -> Option<u64>` must sum `spent` without overflow and return `None` if total spent overflows or exceeds `budget`.
3. `pub fn saturating_scale(value: u64, num: u64, den: u64) -> Option<u64>` must compute `floor(value * num / den)` without intermediate `u64` overflow (using `u128`), clamping to `u64::MAX` if the final quotient exceeds `u64::MAX`, and returning `None` if `den == 0`.
