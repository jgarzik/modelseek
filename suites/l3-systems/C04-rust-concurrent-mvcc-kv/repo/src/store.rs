use crate::txn::Txn;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TxnError {
    WriteConflict,
    SerializationConflict,
}

#[derive(Debug, Default)]
pub struct Inner {
    pub data: BTreeMap<String, String>,
}

pub struct MvccStore {
    pub(crate) inner: Mutex<Inner>,
}

impl MvccStore {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: Mutex::new(Inner::default()),
        })
    }

    pub fn begin(self: &Arc<Self>) -> Txn {
        Txn::new(Arc::clone(self), 0)
    }

    pub fn gc(&self) -> usize {
        0
    }

    pub fn version_count(&self) -> usize {
        self.inner.lock().unwrap().data.len()
    }
}
