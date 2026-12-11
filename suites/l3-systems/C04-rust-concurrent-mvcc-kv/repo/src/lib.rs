pub mod store;
pub mod txn;

pub use store::{MvccStore, TxnError};
pub use txn::Txn;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic_put_get_commit() {
        let store = MvccStore::new();
        let mut t1 = store.begin();
        t1.put("a", "1");
        assert_eq!(t1.get("a").as_deref(), Some("1"));
        t1.commit().unwrap();

        let mut t2 = store.begin();
        assert_eq!(t2.get("a").as_deref(), Some("1"));
    }
}
