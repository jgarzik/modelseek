mod artifacts;
mod backend;
mod budget;
mod db;
mod docker;
mod evaluator;
mod hopper;
mod hw;
mod ipc;
mod load_check;
mod logs;
mod proxy;
mod sandbox;
mod settings_sources;
mod state;
mod suites;
mod telemetry;
mod upstream;

use anyhow::{Context, Result};
use chrono::Utc;
use clap::Parser;
use ms_core::config::MsConfig;
use ms_core::db_ro;
use nix::fcntl::{Flock, FlockArg};
use std::fs::{self, OpenOptions};
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::sync::atomic::Ordering;
use std::time::Duration;
use tokio::net::UnixListener;
use tokio::signal::unix::{SignalKind, signal};
use tracing::{error, info, warn};

#[derive(Debug, Parser)]
#[command(
    name = "msd",
    version,
    about = "ModelSeek background qualification daemon"
)]
struct Args {
    /// Run detached in the background (setsid + log to data_root/logs/msd.log)
    #[arg(long)]
    daemon: bool,

    /// Run in foreground with logs to stderr (default unless --daemon is passed)
    #[arg(long)]
    foreground: bool,

    /// Override the hard safety check preventing data_root on '/'
    #[arg(long)]
    allow_root_fs: bool,

    /// Override idle shutdown timeout in seconds
    #[arg(long)]
    idle_timeout_secs: Option<u64>,

    /// Start with the campaign paused (no run starts until `msc control resume`). msc uses
    /// this to carry a pause across a restart onto an updated msd binary.
    #[arg(long)]
    start_paused: bool,
}

fn init_logging(daemon_mode: bool, log_file_path: &Path) -> Result<()> {
    let filter = tracing_subscriber::EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("msd=info,warn"));

    if daemon_mode {
        if let Some(p) = log_file_path.parent() {
            fs::create_dir_all(p)?;
        }
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(log_file_path)
            .with_context(|| format!("opening daemon log {}", log_file_path.display()))?;
        tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_ansi(false)
            .with_writer(std::sync::Mutex::new(file))
            .init();
    } else {
        tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_writer(std::io::stderr)
            .init();
    }
    Ok(())
}

fn acquire_instance_lock(lock_path: &Path) -> Result<Flock<fs::File>> {
    if let Some(p) = lock_path.parent() {
        fs::create_dir_all(p)?;
        let _ = fs::set_permissions(p, fs::Permissions::from_mode(0o700));
    }
    let file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(lock_path)
        .with_context(|| format!("opening lock file {}", lock_path.display()))?;
    Flock::lock(file, FlockArg::LockExclusiveNonblock)
        .map_err(|(_, e)| anyhow::anyhow!("another msd instance is already running ({e})"))
}

fn main() -> Result<()> {
    let args = Args::parse();
    let mut cfg = MsConfig::load()?;
    if args.allow_root_fs {
        cfg.allow_root_fs = true;
    }
    if let Some(secs) = args.idle_timeout_secs {
        cfg.idle_timeout_secs = secs;
    }

    hw::enforce_non_root_data_root(&cfg)?;

    fs::create_dir_all(&cfg.data_root)?;
    fs::create_dir_all(cfg.logs_dir())?;
    fs::create_dir_all(cfg.runs_dir())?;
    fs::create_dir_all(cfg.work_dir())?;
    fs::create_dir_all(cfg.configs_dir())?;
    fs::create_dir_all(cfg.models_cache_dir())?;
    fs::create_dir_all(&cfg.runtime_dir)?;
    let _ = fs::set_permissions(&cfg.runtime_dir, fs::Permissions::from_mode(0o700));

    if args.daemon && !args.foreground {
        let _ = nix::unistd::setsid();
    }

    init_logging(
        args.daemon && !args.foreground,
        &cfg.logs_dir().join("msd.log"),
    )?;

    let _lock = acquire_instance_lock(&cfg.lock_path())?;
    fs::write(cfg.pid_path(), format!("{}\n", std::process::id()))?;

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    let res = rt.block_on(run_daemon(cfg.clone(), args.start_paused));

    let _ = fs::remove_file(cfg.socket_path());
    let _ = fs::remove_file(cfg.pid_path());
    res
}

async fn run_daemon(cfg: MsConfig, start_paused: bool) -> Result<()> {
    info!(
        pid = std::process::id(),
        data_root = %cfg.data_root.display(),
        socket = %cfg.socket_path().display(),
        "starting msd"
    );

    let db = db::Db::open(cfg.db_path())?;
    let (rec_runs, rec_cfgs) = db.recover_crashed_state().await?;
    if rec_runs > 0 || rec_cfgs > 0 {
        warn!(
            rec_runs,
            rec_cfgs, "recovered interrupted state from prior crash"
        );
    }

    // Sweep orphaned ephemeral work directories and partial downloads from prior crash
    let devices = cfg.enabled_devices.clone();
    let needed: Result<std::collections::HashSet<String>> = db
        .read(move |conn| {
            let mut ids = std::collections::HashSet::new();
            for a in db_ro::list_artifacts(conn)? {
                if db_ro::artifact_active_refcount(conn, &a.id, &devices)? > 0 {
                    ids.insert(a.id);
                }
            }
            Ok(ids)
        })
        .await;
    match needed {
        Ok(needed) => artifacts::sweep_partial_downloads(&cfg, &needed),
        // Without the list nothing can be judged an orphan: keep every partial this time.
        Err(e) => warn!(error = %e, "skipping partial-download sweep: cannot read artifacts"),
    }
    if let Ok(entries) = fs::read_dir(cfg.work_dir()) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                let _ = fs::remove_dir_all(&p);
            } else {
                let _ = fs::remove_file(&p);
            }
        }
    }

    let (hw_profile, hw_warnings) = hw::probe_host(&cfg).await?;
    db.upsert_hw_profile(hw_profile.clone()).await?;
    for w in &hw_warnings {
        warn!("{w}");
    }

    if let Err(e) = suites::sync_all_suites(&cfg, &db).await {
        warn!(error = %e, "failed to sync task suites on startup");
    }
    match hopper::upgrade_capped_contexts(&db, &cfg, &hw_profile).await {
        Ok(0) => {}
        Ok(n) => info!(
            configs = n,
            "upgraded 256K-capped configs to their full fitting native context"
        ),
        Err(e) => warn!(error = %e, "failed to upgrade capped-context configs on startup"),
    }
    match hopper::retro_promote_into_stage3(&db, &cfg).await {
        Ok(0) => {}
        Ok(n) => info!(
            configs = n,
            "re-opened Stage-2 finishers for newly registered L3 tasks"
        ),
        Err(e) => warn!(error = %e, "failed to evaluate Stage-3 retro-promotion"),
    }
    match hopper::rerun_stale_settings(&db, &cfg).await {
        Ok(0) => {}
        Ok(n) => info!(
            runs = n,
            "queued runs measured under other inference settings to run again"
        ),
        Err(e) => warn!(error = %e, "failed to queue runs under other settings for re-running"),
    }
    match hopper::rerun_old_clock_timeouts(&db, &cfg).await {
        Ok(0) => {}
        Ok(n) => info!(
            runs = n,
            "queued timeouts from an older time rule to run again"
        ),
        Err(e) => {
            warn!(error = %e, "failed to queue timeouts from an older time rule for re-running")
        }
    }
    match hopper::rerun_turn_limited(&db, &cfg).await {
        Ok(0) => {}
        Ok(n) => info!(
            runs = n,
            "queued runs stopped by a turn cap that no longer applies to run again"
        ),
        Err(e) => warn!(error = %e, "failed to queue turn-capped runs for re-running"),
    }

    let st = state::DaemonState::new(cfg.clone(), db, hw_profile, hw_warnings);
    if start_paused {
        // Set before the worker starts, so not even the first scheduling pass runs work.
        st.paused.store(true, Ordering::Relaxed);
        st.set_phase(ms_core::types::ActivePhase::Paused {
            since_ms: Utc::now().timestamp_millis(),
        });
    }

    // Models tested on a less precise quant than the most precise one that fits get a config
    // on it (one Hugging Face listing per model, so in the background).
    let st_precise = st.clone();
    tokio::spawn(async move {
        match hopper::add_precise_configs(&st_precise).await {
            Ok(0) => {}
            Ok(n) => info!(
                configs = n,
                "added configs on the most precise quant that fits"
            ),
            Err(e) => warn!(error = %e, "failed to add configs on the most precise quants"),
        }
    });

    // Reap any orphaned Docker containers/networks from prior crashed instances
    if let Ok(docker_ctl) = docker::DockerCtl::connect(st.boot_id.clone(), &st.cfg.data_root)
        && let Ok((rc, rn)) = docker_ctl.reap_orphans().await
        && (rc > 0 || rn > 0)
    {
        warn!(
            containers = rc,
            networks = rn,
            "reaped orphaned modelseek docker resources"
        );
    }

    // Bind Unix domain socket (chmod 0600)
    let sock_path = cfg.socket_path();
    if sock_path.exists() {
        let _ = fs::remove_file(&sock_path);
    }
    let listener = UnixListener::bind(&sock_path)
        .with_context(|| format!("binding unix socket {}", sock_path.display()))?;
    fs::set_permissions(&sock_path, fs::Permissions::from_mode(0o600))?;

    // Idle auto-shutdown watcher
    let idle_state = st.clone();
    tokio::spawn(async move {
        let mut tick = tokio::time::interval(Duration::from_secs(15));
        loop {
            tick.tick().await;
            let timeout_ms = (idle_state.cfg.idle_timeout_secs as i64) * 1000;
            if timeout_ms <= 0 {
                continue;
            }
            let sse = idle_state.active_sse_clients.load(Ordering::Relaxed);
            if sse > 0 {
                continue;
            }
            let now = Utc::now().timestamp_millis();
            let last = idle_state.last_activity_ms.load(Ordering::Relaxed);
            if now - last < timeout_ms {
                continue;
            }
            let devices = idle_state.cfg.enabled_devices.clone();
            let has_work = idle_state
                .db
                .read(move |conn| {
                    let q = db_ro::queue_counts(conn, &devices)?;
                    Ok(q.resolving_models + q.queued_configs + q.active_configs > 0)
                })
                .await
                .unwrap_or(true);
            if !has_work {
                info!(
                    idle_secs = (now - last) / 1000,
                    "idle timeout reached with no queued work or SSE watchers; shutting down"
                );
                idle_state.request_shutdown();
                break;
            }
        }
    });

    // Spawn the strict serial qualification worker and background X+1/X+2 prefetcher
    let worker_st = st.clone();
    let worker_handle = tokio::spawn(async move {
        hopper::run_serial_worker(worker_st).await;
    });
    let prefetch_st = st.clone();
    let prefetch_handle = tokio::spawn(async move {
        hopper::run_prefetch_worker(prefetch_st).await;
    });

    // Signal handler (SIGTERM / SIGINT)
    let sig_state = st.clone();
    tokio::spawn(async move {
        let mut sigterm = signal(SignalKind::terminate()).ok();
        let mut sigint = signal(SignalKind::interrupt()).ok();
        tokio::select! {
            _ = async {
                if let Some(ref mut s) = sigterm { s.recv().await; } else { std::future::pending::<()>().await; }
            } => {
                info!("received SIGTERM; initiating graceful shutdown");
            }
            _ = async {
                if let Some(ref mut s) = sigint { s.recv().await; } else { std::future::pending::<()>().await; }
            } => {
                info!("received SIGINT; initiating graceful shutdown");
            }
        }
        sig_state.request_shutdown();
    });

    let app = ipc::build_router(st.clone());
    let shutdown_st = st.clone();
    axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            shutdown_st.shutdown_signaled().await;
        })
        .await
        .map_err(|e| {
            error!("ipc server error: {e}");
            anyhow::anyhow!("ipc server error: {e}")
        })?;

    st.shutting_down.store(true, Ordering::Relaxed);
    st.active_cancel.notify_waiters();
    st.prefetch_cancel.notify_waiters();
    st.schedule_notify.notify_waiters();
    let _ = tokio::time::timeout(Duration::from_secs(20), worker_handle).await;
    let _ = tokio::time::timeout(Duration::from_secs(5), prefetch_handle).await;

    info!("checkpointing SQLite WAL before exit");
    let _ = st.db.checkpoint_truncate().await;
    Ok(())
}
