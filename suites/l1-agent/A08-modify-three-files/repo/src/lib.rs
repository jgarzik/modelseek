pub mod types;
pub mod calc;
pub mod format;

#[cfg(test)]
mod tests {
    use crate::types::Item;
    use crate::calc::total_weight;
    #[test]
    fn base_weight() {
        let items = vec![Item::new("a", 10)];
        assert_eq!(total_weight(&items), 10);
    }
}
