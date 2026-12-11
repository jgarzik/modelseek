//! Sharded id -> record map.
//!
//! Lookups vastly outnumber inserts, so each shard is an `RwLock`. Sharding
//! keeps submitters on different shards from contending with each other.

use crate::id::JobId;
use crate::record::JobRecord;
use std::collections::HashMap;
use std::sync::{Arc, RwLock};

const SHARDS: usize = 32;

pub(crate) struct JobTable {
    shards: Vec<RwLock<HashMap<JobId, Arc<JobRecord>>>>,
}

impl JobTable {
    pub(crate) fn new() -> Self {
        JobTable {
            shards: (0..SHARDS).map(|_| RwLock::new(HashMap::new())).collect(),
        }
    }

    fn shard(&self, id: JobId) -> &RwLock<HashMap<JobId, Arc<JobRecord>>> {
        // Ids are sequential, so the low bits spread well.
        &self.shards[(id.as_u64() as usize) % SHARDS]
    }

    pub(crate) fn insert(&self, rec: Arc<JobRecord>) {
        self.shard(rec.id)
            .write()
            .unwrap_or_else(|p| p.into_inner())
            .insert(rec.id, rec);
    }

    pub(crate) fn get(&self, id: JobId) -> Option<Arc<JobRecord>> {
        self.shard(id)
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(&id)
            .cloned()
    }

    /// All records, in no particular order (snapshot).
    pub(crate) fn snapshot(&self) -> Vec<Arc<JobRecord>> {
        let mut out = Vec::new();
        for shard in &self.shards {
            out.extend(
                shard
                    .read()
                    .unwrap_or_else(|p| p.into_inner())
                    .values()
                    .cloned(),
            );
        }
        out
    }

    pub(crate) fn len(&self) -> usize {
        self.shards
            .iter()
            .map(|s| s.read().unwrap_or_else(|p| p.into_inner()).len())
            .sum()
    }
}
