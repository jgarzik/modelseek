use crate::db::Db;
use crate::logs::RunLogHub;
use chrono::Utc;
use ms_core::config::MsConfig;
use ms_core::types::{ActivePhase, DaemonEvent, HardwareProfile, LiveSnapshot, PrefetchStatus};
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicUsize, Ordering};
use tokio::sync::{Mutex, Notify, RwLock, broadcast, watch};

pub struct DaemonState {
    pub cfg: MsConfig,
    pub boot_id: String,
    pub db: Db,
    pub log_hub: Arc<RunLogHub>,
    pub hw_profile: RwLock<HardwareProfile>,
    pub hw_warnings: RwLock<Vec<String>>,
    pub snapshot_tx: watch::Sender<LiveSnapshot>,
    pub snapshot_rx: watch::Receiver<LiveSnapshot>,
    pub events_tx: broadcast::Sender<DaemonEvent>,
    pub active_sse_clients: AtomicUsize,
    pub last_activity_ms: AtomicI64,
    pub paused: AtomicBool,
    pub shutting_down: AtomicBool,
    pub shutdown_notify: Notify,
    pub schedule_notify: Notify,
    pub active_cancel: Arc<Notify>,
    pub prefetch_cancel: Arc<Notify>,
    /// Tracks active foreground or background downloads by `artifact_id` so the serial
    /// worker and background prefetcher never race on the same `.part` file.
    pub in_flight_downloads: Mutex<HashMap<String, Arc<Notify>>>,
    /// Currently active/warm inference artifact ID (protected from prefetch eviction).
    pub active_artifact_id: RwLock<Option<String>>,
}

impl DaemonState {
    pub fn new(
        cfg: MsConfig,
        db: Db,
        hw_profile: HardwareProfile,
        hw_warnings: Vec<String>,
    ) -> Arc<Self> {
        let now = Utc::now().timestamp_millis();
        let initial = LiveSnapshot {
            daemon_pid: std::process::id(),
            started_at_ms: now,
            last_activity_ms: now,
            idle_timeout_secs: cfg.idle_timeout_secs,
            paused: false,
            phase: ActivePhase::Idle { idle_since_ms: now },
            prefetch: None,
        };
        let (snapshot_tx, snapshot_rx) = watch::channel(initial);
        let (events_tx, _) = broadcast::channel(512);
        Arc::new(Self {
            cfg,
            boot_id: uuid::Uuid::new_v4().to_string(),
            db,
            log_hub: Arc::new(RunLogHub::default()),
            hw_profile: RwLock::new(hw_profile),
            hw_warnings: RwLock::new(hw_warnings),
            snapshot_tx,
            snapshot_rx,
            events_tx,
            active_sse_clients: AtomicUsize::new(0),
            last_activity_ms: AtomicI64::new(now),
            paused: AtomicBool::new(false),
            shutting_down: AtomicBool::new(false),
            shutdown_notify: Notify::new(),
            schedule_notify: Notify::new(),
            active_cancel: Arc::new(Notify::new()),
            prefetch_cancel: Arc::new(Notify::new()),
            in_flight_downloads: Mutex::new(HashMap::new()),
            active_artifact_id: RwLock::new(None),
        })
    }

    pub fn set_prefetch(&self, prefetch: Option<PrefetchStatus>) {
        self.snapshot_tx.send_modify(|s| {
            s.prefetch = prefetch;
        });
    }

    pub fn touch_activity(&self) {
        let now = Utc::now().timestamp_millis();
        self.last_activity_ms.store(now, Ordering::Relaxed);
        self.snapshot_tx.send_modify(|s| {
            s.last_activity_ms = now;
        });
    }

    /// Update the lock-free LiveSnapshot without broadcasting a PhaseChanged SSE event.
    pub fn update_live_phase(&self, phase: ActivePhase) {
        let now = Utc::now().timestamp_millis();
        self.last_activity_ms.store(now, Ordering::Relaxed);
        let paused = self.paused.load(Ordering::Relaxed);
        self.snapshot_tx.send_modify(|s| {
            s.last_activity_ms = now;
            s.paused = paused;
            s.phase = phase;
        });
    }

    pub fn set_phase(&self, phase: ActivePhase) {
        let now = Utc::now().timestamp_millis();
        self.update_live_phase(phase.clone());
        let _ = self
            .events_tx
            .send(DaemonEvent::PhaseChanged { ts_ms: now, phase });
    }

    pub fn current_snapshot(&self) -> LiveSnapshot {
        self.snapshot_rx.borrow().clone()
    }

    pub fn active_run_id(&self) -> Option<String> {
        match &self.snapshot_rx.borrow().phase {
            ActivePhase::RunningSandbox { run_id, .. } | ActivePhase::Evaluating { run_id, .. } => {
                Some(run_id.clone())
            }
            _ => None,
        }
    }

    pub fn emit_event(&self, ev: DaemonEvent) {
        let _ = self.events_tx.send(ev);
    }
}
