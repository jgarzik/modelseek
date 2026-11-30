use crate::types::Item;

pub fn total_weight(items: &[Item]) -> u64 {
    items.iter().map(|i| i.weight as u64).sum()
}
