use crate::db::Db;
use crate::logs::RunLogHub;
use chrono::Utc;
use ms_core::config::MsConfig;
use ms_core::types::{ActivePhase, DaemonEvent, HardwareProfile, LiveSnapshot, PrefetchStatus};
use std::collections::HashMap;
use std::os::unix::fs::MetadataExt;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicUsize, Ordering};
use tokio::sync::{Mutex, Notify, RwLock, broadcast, watch};

/// A deferred upstream artifact upgrade queued by `msc update` while the old artifact was
/// actively running, applied cleanly by the serial worker between runs.
#[derive(Debug, Clone)]
pub struct PendingUpgrade {
    pub old_artifact_id: String,
    pub new_artifact: ms_core::types::ArtifactRecord,
    pub reason: String,
}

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
    /// Tasks taken out of scheduling because their fixture failed its check at run time
    /// (cleared by a restart, which re-activates fixtures).
    pub quarantined_tasks: std::sync::Mutex<std::collections::HashSet<String>>,
    pub shutting_down: AtomicBool,
    pub shutdown_notify: Notify,
    /// Level-triggered shutdown signal: unlike `shutdown_notify`, tasks that start waiting
    /// after shutdown was requested still observe it (see `shutdown_signaled`).
    pub shutdown_tx: watch::Sender<bool>,
    pub schedule_notify: Notify,
    /// `msc rerun` requests waiting for the scheduler worker, which applies them between runs
    /// so that it stays the only writer of config status while a run is in flight.
    /// `msc rerun` requests, resolved, waiting for the scheduler worker.
    pub pending_reruns: std::sync::Mutex<Vec<crate::hopper::RerunFilter>>,
    /// Deferred `msc update` artifact upgrades for artifacts that were active when requested.
    pub pending_updates: std::sync::Mutex<Vec<PendingUpgrade>>,
    pub active_cancel: Arc<Notify>,
    pub prefetch_cancel: Arc<Notify>,
    /// Tracks active foreground or background downloads by `artifact_id` so the serial
    /// worker and background prefetcher never race on the same `.part` file.
    pub in_flight_downloads: Mutex<HashMap<String, Arc<Notify>>>,
    /// Currently active/warm inference artifact ID (protected from prefetch eviction).
    pub active_artifact_id: RwLock<Option<String>>,
    /// On-disk identity of the msd binary at startup, used to detect a rebuilt binary.
    pub exe_identity: Option<ExeIdentity>,
    /// Set by a drain request: finish the in-flight run, then shut down.
    pub drain_requested: AtomicBool,
    /// True while a single (config, task, repeat) run is executing.
    pub run_in_progress: AtomicBool,
}

/// Identity of an executable file on disk (path + inode + mtime).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExeIdentity {
    pub path: PathBuf,
    pub ino: u64,
    pub mtime_ns: i128,
}

impl ExeIdentity {
    pub fn of(path: PathBuf) -> Option<Self> {
        let md = std::fs::metadata(&path).ok()?;
        Some(Self {
            ino: md.ino(),
            mtime_ns: i128::from(md.mtime()) * 1_000_000_000 + i128::from(md.mtime_nsec()),
            path,
        })
    }

    pub fn current() -> Option<Self> {
        Self::of(std::env::current_exe().ok()?)
    }

    /// True when the file at `path` was replaced or removed since this identity was taken
    /// (e.g. `cargo build --release` while msd is running).
    pub fn is_stale(&self) -> bool {
        Self::of(self.path.clone()).as_ref() != Some(self)
    }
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
            quarantined_tasks: std::sync::Mutex::new(std::collections::HashSet::new()),
            shutting_down: AtomicBool::new(false),
            shutdown_notify: Notify::new(),
            shutdown_tx: watch::Sender::new(false),
            schedule_notify: Notify::new(),
            pending_reruns: std::sync::Mutex::new(Vec::new()),
            pending_updates: std::sync::Mutex::new(Vec::new()),
            active_cancel: Arc::new(Notify::new()),
            prefetch_cancel: Arc::new(Notify::new()),
            in_flight_downloads: Mutex::new(HashMap::new()),
            active_artifact_id: RwLock::new(None),
            exe_identity: ExeIdentity::current(),
            drain_requested: AtomicBool::new(false),
            run_in_progress: AtomicBool::new(false),
        })
    }

    /// Begin graceful shutdown: cancel the active run and downloads and stop serving IPC.
    pub fn request_shutdown(&self) {
        self.shutting_down.store(true, Ordering::Relaxed);
        self.active_cancel.notify_waiters();
        self.prefetch_cancel.notify_waiters();
        self.schedule_notify.notify_waiters();
        self.shutdown_notify.notify_waiters();
        self.shutdown_tx.send_replace(true);
    }

    /// Resolves once shutdown has been requested, including when that happened before
    /// this was called.
    pub async fn shutdown_signaled(&self) {
        let mut rx = self.shutdown_tx.subscribe();
        // The sender lives in `self`, so the channel cannot close while we wait.
        let _ = rx.wait_for(|stopping| *stopping).await;
    }

    /// Request a drained shutdown. If no run is executing, shut down now (model loads and
    /// downloads are cheap to redo or resume); otherwise the serial worker shuts down after
    /// the in-flight run is recorded. Returns true when shutdown began immediately.
    pub fn request_drain(&self) -> bool {
        self.drain_requested.store(true, Ordering::SeqCst);
        if self.run_in_progress.load(Ordering::SeqCst) {
            self.touch_activity();
            false
        } else {
            self.request_shutdown();
            true
        }
    }

    pub fn binary_stale(&self) -> bool {
        self.exe_identity
            .as_ref()
            .is_some_and(ExeIdentity::is_stale)
    }

    pub fn set_prefetch(&self, prefetch: Option<PrefetchStatus>) {
        self.snapshot_tx.send_modify(|s| {
            s.prefetch = prefetch;
        });
    }

    /// Queue a re-run for the scheduler worker and wake it if it is idle.
    pub fn queue_rerun(&self, filter: crate::hopper::RerunFilter) {
        if let Ok(mut q) = self.pending_reruns.lock() {
            q.push(filter);
        }
        self.schedule_notify.notify_waiters();
    }

    /// Queue a deferred artifact upgrade for the scheduler worker to apply between runs.
    /// Replaces any prior queued upgrade for the same `old_artifact_id`.
    #[allow(dead_code)]
    pub fn queue_update(&self, upgrade: PendingUpgrade) {
        if let Ok(mut q) = self.pending_updates.lock() {
            q.retain(|u| u.old_artifact_id != upgrade.old_artifact_id);
            q.push(upgrade);
        }
        self.schedule_notify.notify_waiters();
    }

    /// Drain all deferred upstream artifact upgrades queued for between-runs application.
    pub fn take_pending_updates(&self) -> Vec<PendingUpgrade> {
        self.pending_updates
            .lock()
            .map(|mut q| std::mem::take(&mut *q))
            .unwrap_or_default()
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

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn test_state(dir: &std::path::Path) -> Arc<DaemonState> {
        let cfg = MsConfig {
            data_root: dir.to_path_buf(),
            runtime_dir: dir.join("run"),
            ..Default::default()
        };
        let db = Db::open(cfg.db_path()).unwrap();
        let hw = HardwareProfile {
            id: "hw-test".into(),
            hostname: "localhost".into(),
            detected_at: "2026-01-01T00:00:00Z".into(),
            cpu_model: "test".into(),
            cpu_cores: 8,
            ram_bytes: 1 << 34,
            rapl_readable: false,
            docker_root_dir: None,
            docker_root_free_bytes: None,
            docker_root_on_root_fs: false,
            data_root_free_bytes: None,
            devices: vec![],
        };
        DaemonState::new(cfg, db, hw, vec![])
    }

    #[test]
    fn exe_identity_detects_replaced_binary() {
        let dir = tempfile::tempdir().unwrap();
        let bin = dir.path().join("msd");
        std::fs::write(&bin, b"old").unwrap();
        let id = ExeIdentity::of(bin.clone()).unwrap();
        assert!(!id.is_stale(), "untouched binary must not be stale");

        // Replace the way cargo/install do: write a new file, rename over the old path.
        let tmp = dir.path().join("msd.new");
        std::fs::write(&tmp, b"new build").unwrap();
        std::fs::rename(&tmp, &bin).unwrap();
        assert!(id.is_stale(), "replaced binary must be stale");

        std::fs::remove_file(&bin).unwrap();
        assert!(id.is_stale(), "removed binary must be stale");
    }

    #[tokio::test]
    async fn shutdown_signal_reaches_late_waiters() {
        // A waiter that subscribes after request_shutdown() must still see it (Notify's
        // notify_waiters() only wakes tasks that were already waiting).
        let dir = tempfile::tempdir().unwrap();
        let st = test_state(dir.path());
        st.request_shutdown();
        tokio::time::timeout(std::time::Duration::from_secs(2), st.shutdown_signaled())
            .await
            .expect("late waiter must observe the shutdown signal");
    }

    #[tokio::test]
    async fn drain_while_idle_shuts_down_immediately() {
        let dir = tempfile::tempdir().unwrap();
        let st = test_state(dir.path());
        assert!(st.request_drain());
        assert!(st.shutting_down.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn drain_during_run_defers_shutdown() {
        let dir = tempfile::tempdir().unwrap();
        let st = test_state(dir.path());
        st.run_in_progress.store(true, Ordering::SeqCst);
        assert!(!st.request_drain());
        assert!(st.drain_requested.load(Ordering::SeqCst));
        assert!(
            !st.shutting_down.load(Ordering::SeqCst),
            "in-flight run must not be cancelled by a drain"
        );
    }
}
