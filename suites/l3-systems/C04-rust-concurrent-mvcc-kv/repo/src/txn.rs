use crate::store::{MvccStore, TxnError};
use std::collections::BTreeMap;
use std::sync::Arc;

pub struct Txn {
    store: Arc<MvccStore>,
    read_ts: u64,
    writes: BTreeMap<String, Option<String>>,
}

impl Txn {
    pub(crate) fn new(store: Arc<MvccStore>, read_ts: u64) -> Self {
        Self {
            store,
            read_ts,
            writes: BTreeMap::new(),
        }
    }

    pub fn read_ts(&self) -> u64 {
        self.read_ts
    }

    pub fn get(&mut self, key: &str) -> Option<String> {
        if let Some(v) = self.writes.get(key) {
            return v.clone();
        }
        self.store.inner.lock().unwrap().data.get(key).cloned()
    }

    pub fn put(&mut self, key: impl Into<String>, val: impl Into<String>) {
        self.writes.insert(key.into(), Some(val.into()));
    }

    pub fn delete(&mut self, key: impl Into<String>) {
        self.writes.insert(key.into(), None);
    }

    pub fn scan(&mut self, _start: &str, _end: &str) -> Vec<(String, String)> {
        Vec::new()
    }

    pub fn commit(self) -> Result<u64, TxnError> {
        let mut g = self.store.inner.lock().unwrap();
        for (k, v) in self.writes {
            match v {
                Some(s) => { g.data.insert(k, s); }
                None => { g.data.remove(&k); }
            }
        }
        Ok(1)
    }

    pub fn commit_serializable(self) -> Result<u64, TxnError> {
        self.commit()
    }

    pub fn abort(self) {}
}
