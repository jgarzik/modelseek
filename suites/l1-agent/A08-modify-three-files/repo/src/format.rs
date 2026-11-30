use crate::types::Item;

pub fn describe(item: &Item) -> String {
    format!("{} (w={})", item.name, item.weight)
}
