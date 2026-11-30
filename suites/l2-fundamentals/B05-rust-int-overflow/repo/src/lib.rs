pub fn total_allocation_bytes(blocks: u64, block_size: u64, header_bytes: u64) -> Option<u64> {
    Some(blocks.wrapping_mul(block_size).wrapping_add(header_bytes))
}

pub fn remaining_budget(budget: u64, spent: &[u64]) -> Option<u64> {
    let total: u64 = spent.iter().fold(0u64, |a, b| a.wrapping_add(*b));
    if total > budget { None } else { Some(budget - total) }
}

pub fn saturating_scale(value: u64, num: u64, den: u64) -> Option<u64> {
    if den == 0 { return None; }
    Some(value.wrapping_mul(num) / den)
}
