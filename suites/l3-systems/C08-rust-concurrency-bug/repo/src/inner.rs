//! State shared by the scheduler front end and the workers.

use crate::callbacks::CallbackRegistry;
use crate::config::Config;
use crate::events::EventBus;
use crate::id::IdAllocator;
use crate::idle::Outstanding;
use crate::queue::ReadyQueue;
use crate::stats::Stats;
use crate::table::JobTable;
use std::sync::atomic::{AtomicBool, AtomicUsize};

pub(crate) struct Inner {
    pub(crate) config: Config,
    pub(crate) ids: IdAllocator,
    pub(crate) table: JobTable,
    pub(crate) queue: ReadyQueue,
    pub(crate) callbacks: CallbackRegistry,
    pub(crate) stats: Stats,
    pub(crate) events: EventBus,
    pub(crate) outstanding: Outstanding,
    pub(crate) shutting_down: AtomicBool,
    /// `submit` calls currently between their shutdown check and return.
    pub(crate) submits_in_progress: AtomicUsize,
}

impl Inner {
    pub(crate) fn new(config: Config) -> Self {
        Inner {
            config,
            ids: IdAllocator::new(),
            table: JobTable::new(),
            queue: ReadyQueue::new(),
            callbacks: CallbackRegistry::new(),
            stats: Stats::default(),
            events: EventBus::new(),
            outstanding: Outstanding::new(),
            shutting_down: AtomicBool::new(false),
            submits_in_progress: AtomicUsize::new(0),
        }
    }
}
