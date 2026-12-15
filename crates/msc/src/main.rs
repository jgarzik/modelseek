mod client;
mod export;
mod render;

use anyhow::{Result, bail};
use clap::{Parser, Subcommand};
use client::MscClient;
use comfy_table::{Table, presets::UTF8_FULL_CONDENSED};
use ms_core::config::MsConfig;
use ms_core::db_ro;
use ms_core::ipc::{
    AddModelsRequest, AddModelsResponse, AddSuiteRequest, GcRequest, GcResponse, HealthResponse,
    HwResponse, InspectRunResponse, LeaderboardResponse, PatchModelRequest, QuantCliffResponse,
    QueueResponse, RunControlRequest, RunsQuery, StatusResponse, SuitesResponse,
    ValidateSuitesRequest, ValidateSuitesResponse,
};
use ms_core::log_io::{read_run_log_events, read_text_plain_or_zst};
use ms_core::scoring::{SortMode, build_quant_cliff_reports, score_configs};
use ms_core::types::{
    DaemonEvent, ExecMode, HardwareTarget, LiveSnapshot, LogEvent, LogStream, TaskLevel,
};
use std::str::FromStr;

/// Write a status line to `w`, ignoring write errors. msc's lifecycle notes go through this:
/// `eprintln!` panics when stderr is a pipe whose reader has gone (`msc status 2>&1 | head
/// -1`), and a panic between stopping the old daemon and starting the new one leaves no daemon.
fn note_to(w: &mut dyn std::io::Write, args: std::fmt::Arguments) {
    let _ = w.write_fmt(args).and_then(|()| w.write_all(b"\n"));
}

/// `eprintln!` that never panics (see [`note_to`]).
macro_rules! note {
    ($($arg:tt)*) => {
        note_to(&mut std::io::stderr(), format_args!($($arg)*))
    };
}

#[derive(Debug, Parser)]
#[command(name = "msc", version, about = "ModelSeek CLI client")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Debug, Subcommand)]
enum Cmd {
    /// Show detected host hardware, storage headroom, and enabled backends
    Hw {
        /// Force fresh hardware probe (auto-spawns msd if stopped)
        #[arg(long)]
        refresh: bool,
    },
    /// Add one or more candidate models into msd's live qualification hopper
    Add {
        /// Model specs (HF repo ID, repo:quant, HF URL, or file:///path.gguf)
        #[arg(required = true)]
        specs: Vec<String>,
        /// Comma-separated quantizations (e.g. Q4_K_M,Q6_K,Q8_0, or `best` for highest-fit)
        #[arg(long, value_delimiter = ',')]
        quant: Option<Vec<String>>,
        /// Comma-separated hardware targets (gpu:nvidia,gpu:intel,cpu)
        #[arg(long, value_delimiter = ',')]
        hw: Option<Vec<HardwareTarget>>,
        /// Fixed context window size (omit to auto-fit maximum context for each device)
        #[arg(long)]
        ctx: Option<u32>,
        /// KV cache quantization type (default: q8_0; e.g. f16, q8_0, q4_0)
        #[arg(long)]
        kv: Option<String>,
        /// Priority (number or low|normal|high)
        #[arg(long)]
        priority: Option<String>,
        /// Exhaustive sweep (disable Stage 1 early-abort & Stage 2 pruning)
        #[arg(long)]
        brute_force: bool,
        /// Queue in paused state without starting immediately
        #[arg(long)]
        no_start: bool,
    },
    /// Instant non-blocking snapshot of daemon state, queue, and champion
    Status,
    /// Live streaming terminal view (via SSE) of active qualification progress
    Watch {
        /// Minimum seconds between repeated progress updates (e.g. downloads)
        #[arg(long, default_value_t = 5)]
        interval: u64,
        /// Stay attached after all queued work finishes instead of exiting with the winner summary
        #[arg(long)]
        stay: bool,
        /// Start/attach to msd even if it is currently stopped and idle
        #[arg(long)]
        wait: bool,
    },
    /// Show the winning (#1 ★) model, Pareto frontier, and next-step serving command (works offline)
    Winner {
        #[arg(long, default_value = "accuracy")]
        sort: SortMode,
        #[arg(long)]
        hw: Option<HardwareTarget>,
        #[arg(long, default_value = "text")]
        format: String,
    },
    /// Output a standalone, portable Dockerfile to serve the winning (or specified) model (works offline)
    Export {
        /// Optional config ID (omit to export the #1 ★ winning configuration)
        config_id: Option<String>,
        /// Ranking mode used when selecting the default winner (accuracy|productivity|speed)
        #[arg(long, default_value = "accuracy")]
        sort: SortMode,
        /// Optional hardware target filter when selecting the default winner
        #[arg(long)]
        hw: Option<HardwareTarget>,
        /// HTTP port exposed by llama-server inside the container
        #[arg(long, default_value_t = 8080)]
        port: u16,
        /// Concurrent inference slots (--parallel; default 1 matches qualified VRAM budget)
        #[arg(long, default_value_t = 1)]
        parallel: u32,
        /// Custom OpenAI API model alias (defaults to the qualified model ID)
        #[arg(long)]
        alias: Option<String>,
        /// Image tag used in header `docker build` / `docker run` comments
        #[arg(long, default_value = "modelseek-serve")]
        tag: String,
    },
    /// Inspect or manipulate the qualification queue
    Queue {
        #[command(subcommand)]
        action: Option<QueueCmd>,
    },
    /// Control active qualification execution (pause, resume, cancel)
    Control {
        #[command(subcommand)]
        action: ControlCmd,
    },
    /// Ranked configuration leaderboard (works mid-qual and offline)
    Leaderboard {
        #[arg(long, default_value = "accuracy")]
        sort: SortMode,
        #[arg(long)]
        hw: Option<HardwareTarget>,
        #[arg(long)]
        level: Option<TaskLevel>,
        #[arg(long, default_value_t = true)]
        show_disqualified: bool,
        /// Include the CONFIG ID column (useful for `msc export <config_id>`)
        #[arg(long)]
        ids: bool,
        #[arg(long, default_value = "table")]
        format: String,
    },
    /// Query individual qualification runs (works mid-qual and offline)
    Runs {
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        config: Option<String>,
        #[arg(long)]
        status: Option<String>,
        #[arg(long)]
        level: Option<TaskLevel>,
        #[arg(long, default_value_t = 30)]
        limit: usize,
    },
    /// Detailed breakdown of any completed or in-progress run
    Inspect { run_id: String },
    /// View or follow logs for any live or historical run (or inference config)
    Logs {
        /// Run ID to inspect (optional if --active or --config is set)
        run_id: Option<String>,
        /// Target the currently active run
        #[arg(long)]
        active: bool,
        /// View inference server logs for a specific config ID
        #[arg(long)]
        config: Option<String>,
        /// Follow live log stream via SSE
        #[arg(short = 'f', long)]
        follow: bool,
        /// Filter stream: all|agent|stderr|proxy|eval|inference|msd
        #[arg(long, default_value = "all")]
        stream: String,
        /// Show only the last N lines/events
        #[arg(long)]
        tail: Option<usize>,
        /// Output raw JSONL events
        #[arg(long)]
        raw: bool,
    },
    /// Analytical reports (e.g. quant-cliff)
    Report {
        #[command(subcommand)]
        kind: ReportCmd,
    },
    /// Manage built-in L1/L2 and external L3 task suites
    Suite {
        #[command(subcommand)]
        action: SuiteCmd,
    },
    /// Re-run a task of a model (`msc rerun Uncensored C05`), or the runs that did not pass
    /// (fails, timeouts, loop aborts, errors, cancels) at a level (`--level L3`). The old runs
    /// are archived and the work is queued like any other
    Rerun {
        /// Model: its id, a config id (one quant), or any unique part of the id (e.g. Uncensored)
        target: Option<String>,
        /// Task: its id or a unique prefix (e.g. C05); re-run whatever its outcome. A task is
        /// re-run for one model at a time
        task: Option<String>,
        /// Task level whose runs that did not pass are re-run (L1, L2 or L3); needed without a task
        #[arg(long)]
        level: Option<TaskLevel>,
        /// The model, as an option (then the one positional argument is the task)
        #[arg(long)]
        model: Option<String>,
        /// Show what would be re-run without changing anything
        #[arg(long)]
        dry_run: bool,
    },
    /// Check Hugging Face for newer model weights and invalidate stale runs (like `cargo update`)
    Update {
        /// Optional model id or unique case-insensitive substring (includes paused models)
        model: Option<String>,
        /// Check paused models too when no model is named
        #[arg(long)]
        all: bool,
        /// Also discover and queue newly published qualifying quants in each checked repo
        #[arg(long)]
        new_quants: bool,
        /// Show what would change without modifying the database or cached weights
        #[arg(long)]
        dry_run: bool,
    },
    /// Reclaim cached model weights and old raw run traces
    Gc {
        /// Reclaim unreferenced non-pinned cached model weights (keeps top-N, finalists, and Pareto)
        #[arg(long)]
        models: bool,
        /// Also delete pinned (top-N, finalist, Pareto) cached model weights if unreferenced
        #[arg(long)]
        force_all_models: bool,
        /// Prune raw trace logs older than N days
        #[arg(long)]
        runs_older_than_days: Option<u64>,
    },
    /// Manage the msd background daemon
    Daemon {
        #[command(subcommand)]
        action: DaemonCmd,
    },
}

#[derive(Debug, Subcommand)]
enum QueueCmd {
    /// List queued models and configs
    List {
        #[arg(long)]
        all: bool,
    },
    /// Pause a model in the hopper
    Pause { model_id: String },
    /// Resume a paused model
    Resume { model_id: String },
    /// Change model priority
    Prioritize { model_id: String, priority: i32 },
    /// Drop a model from the hopper and reap its unreferenced weights
    Drop { model_id: String },
}

#[derive(Debug, Subcommand)]
enum ControlCmd {
    Pause,
    Resume,
    Cancel,
}

#[derive(Debug, Subcommand)]
enum ReportCmd {
    /// Quantization degradation report across Q2..Q8 on identical hardware
    QuantCliff { model: String },
}

#[derive(Debug, Subcommand)]
enum SuiteCmd {
    /// List registered tasks across all suites
    List,
    /// Register an external suite directory (e.g. L3 repo tasks)
    Add { path: String },
    /// Validate fixtures offline (unpatched base must fail, reference.patch must pass)
    Validate {
        #[arg(long)]
        level: Option<TaskLevel>,
        #[arg(long)]
        task: Option<String>,
    },
}

#[derive(Debug, Subcommand)]
enum DaemonCmd {
    /// Show whether msd is running (and whether its binary is stale)
    Status,
    /// Stop msd (cancels the in-flight run unless --drain)
    Stop {
        /// Let the in-flight run finish and be recorded before stopping
        #[arg(long)]
        drain: bool,
    },
    /// Restart msd to pick up an updated msd binary or suite changes; drains the in-flight run
    Restart {
        /// Cancel the in-flight run instead of waiting for it to finish
        #[arg(long)]
        now: bool,
    },
    Logs {
        #[arg(long, default_value_t = 80)]
        tail: usize,
    },
}

/// How long `msc watch` waits for msd to come back when no msc is switching it.
const WATCH_REATTACH_GRACE_SECS: u64 = 15;
/// Upper bound while another msc is restarting the daemon (old daemon teardown can take up
/// to 90s, new daemon startup up to 60s).
const WATCH_REATTACH_MAX_SECS: u64 = 300;

/// Poll until msd answers /v1/health again. Keeps waiting while another msc holds the
/// switch lock (a restart onto an updated binary is in progress), otherwise gives up after
/// a short grace period.
async fn wait_for_daemon(client: &MscClient) -> bool {
    let start = std::time::Instant::now();
    loop {
        if client.is_daemon_running().await {
            return true;
        }
        let waited = start.elapsed().as_secs();
        if waited >= WATCH_REATTACH_MAX_SECS {
            return false;
        }
        if waited >= WATCH_REATTACH_GRACE_SECS {
            let switching = matches!(client.switch_lock(false), Ok(None));
            if !switching {
                return client.is_daemon_running().await;
            }
        }
        tokio::time::sleep(std::time::Duration::from_millis(250)).await;
    }
}

/// Environment variable that turns the automatic switch to an updated msd binary into a warning.
const NO_AUTO_RESTART_ENV: &str = "MODELSEEK_NO_AUTO_RESTART";

/// One line describing what the daemon is doing right now, for restart notices.
fn describe_activity(st: &StatusResponse) -> Option<String> {
    use ms_core::types::ActivePhase;
    match &st.snapshot.as_ref()?.phase {
        ActivePhase::RunningSandbox {
            task_id,
            model_id,
            repeat_idx,
            elapsed_s,
            ..
        } => Some(format!(
            "run {task_id} (repeat {repeat_idx}) on {model_id}, {:.0} min in",
            elapsed_s / 60.0
        )),
        ActivePhase::Evaluating { task_id, .. } => Some(format!("evaluation of {task_id}")),
        ActivePhase::LoadingModel { model_id, .. } => Some(format!("model load of {model_id}")),
        ActivePhase::Downloading { filename, .. } => {
            Some(format!("download of {filename} (resumes after restart)"))
        }
        _ => None,
    }
}

/// What to do about the running daemon before a command, given its health and binary check.
#[derive(Debug, PartialEq, Eq)]
enum SwitchDecision {
    Nothing,
    /// Daemon runs from a different install: mention it, leave it alone.
    NoteOtherInstall(std::path::PathBuf),
    /// Outdated binary but the user opted out (MODELSEEK_NO_AUTO_RESTART).
    WarnOptedOut,
    Restart,
}

fn switch_decision(
    h: &HealthResponse,
    check: client::BinaryCheck,
    opted_out: bool,
) -> SwitchDecision {
    match check {
        client::BinaryCheck::Same | client::BinaryCheck::Unknown => SwitchDecision::Nothing,
        client::BinaryCheck::OtherInstall(p) => SwitchDecision::NoteOtherInstall(p),
        // A drain is the user's explicit request to let the in-flight run finish (e.g.
        // `msc daemon restart`); the daemon restarts on its own once it has.
        client::BinaryCheck::Replaced if h.draining => SwitchDecision::Nothing,
        client::BinaryCheck::Replaced if opted_out => SwitchDecision::WarnOptedOut,
        client::BinaryCheck::Replaced => SwitchDecision::Restart,
    }
}

/// If the msd binary was replaced on disk after the running daemon started, restart the
/// daemon with the updated binary before running the command. The in-flight run is
/// cancelled; it was not recorded, so the scheduler runs it again. A paused campaign stays
/// paused. Works with daemons of any version (see `compare_daemon_binary`). Concurrent msc
/// processes serialize on a lock, so only one of them restarts the daemon.
async fn switch_if_binary_replaced(client: &MscClient) -> Result<()> {
    let _lock = acquire_switch_lock(client).await;
    let Ok(h) = client.get_json::<HealthResponse>("/v1/health").await else {
        return Ok(()); // not running: the command starts the msd on disk if it needs one
    };
    let Ok(sibling) = client::locate_msd_binary() else {
        return Ok(());
    };
    let check = client::compare_daemon_binary(h.pid, &sibling);
    let opted_out = std::env::var_os(NO_AUTO_RESTART_ENV).is_some();
    match switch_decision(&h, check, opted_out) {
        SwitchDecision::Nothing => Ok(()),
        SwitchDecision::NoteOtherInstall(daemon_exe) => {
            note!(
                "note: msd (pid={}) runs {}, not this msc's {}; leaving it alone.",
                h.pid,
                daemon_exe.display(),
                sibling.display()
            );
            Ok(())
        }
        SwitchDecision::WarnOptedOut => {
            note!(
                "warning: msd (pid={}) is running an outdated binary ({NO_AUTO_RESTART_ENV} is set, \
                 not restarting). `msc daemon restart` switches to the updated binary.",
                h.pid
            );
            Ok(())
        }
        SwitchDecision::Restart => {
            let status = client.get_json::<StatusResponse>("/v1/status").await.ok();
            let activity = status.as_ref().and_then(describe_activity);
            let was_paused = status
                .as_ref()
                .and_then(|s| s.snapshot.as_ref())
                .is_some_and(|snap| snap.paused);
            note!(
                "msd (pid={}) is running an outdated binary; restarting it with the updated msd binary.",
                h.pid
            );
            if let Some(a) = activity {
                note!("  cancelling the in-flight {a}; it will be run again.");
            }
            stop_daemon(client, false, false).await?;
            // Start the new daemon already paused: pausing it afterwards would leave a window
            // in which its worker could start a run.
            client.ensure_daemon_with(was_paused).await?;
            let h2: HealthResponse = client.get_json("/v1/health").await?;
            note!(
                "msd restarted with the updated binary (pid={}){}.",
                h2.pid,
                if was_paused { ", still paused" } else { "" }
            );
            Ok(())
        }
    }
}

/// Build a `msc rerun` request: `msc rerun MODEL [TASK]`, or with `--model M` the one
/// positional argument is the task. Without a task a level is required.
fn rerun_request(
    target: Option<String>,
    task: Option<String>,
    level: Option<TaskLevel>,
    model: Option<String>,
    dry_run: bool,
) -> Result<ms_core::RerunRequest> {
    let (model_id, task) = match (target, task, model) {
        (Some(_), Some(_), Some(_)) => {
            bail!("name the model once: as the first argument or with --model")
        }
        (Some(t), None, Some(m)) => (Some(m), Some(t)),
        (t, k, m) => (t.or(m), k),
    };
    if task.is_none() && level.is_none() {
        bail!("name a task (msc rerun MODEL TASK) or a level (--level L1, L2 or L3)");
    }
    Ok(ms_core::RerunRequest {
        level,
        model_id,
        task,
        dry_run,
    })
}

/// One line per config to re-run, then a summary.
fn render_rerun(resp: &ms_core::RerunResponse) -> String {
    let mut out = String::new();
    for c in &resp.configs {
        out.push_str(&format!(
            "{} ({}): {} run(s) -> {} at stage {}\n",
            c.model_id,
            c.config_id,
            c.run_ids.len(),
            c.reopen_status.as_str(),
            c.reopen_stage
        ));
    }
    let planned: usize = resp.configs.iter().map(|c| c.run_ids.len()).sum();
    out.push_str(&if resp.configs.is_empty() {
        "Nothing to re-run.\n".to_string()
    } else if resp.dry_run {
        format!(
            "Dry run: {planned} run(s) on {} config(s) would be re-run.\n",
            resp.configs.len()
        )
    } else {
        format!(
            "Queued {planned} run(s) on {} config(s) to run again; the scheduler applies this \
             before its next run.\n",
            resp.configs.len()
        )
    });
    out
}

/// Print warnings about daemon lifecycle state that the user should act on.
async fn warn_daemon_health(client: &MscClient) {
    let Ok(h) = client.get_json::<HealthResponse>("/v1/health").await else {
        return;
    };
    if h.draining {
        println!("note: msd is draining: it stops after the in-flight run finishes.");
        return;
    }
    let check = client::locate_msd_binary()
        .map(|sib| client::compare_daemon_binary(h.pid, &sib))
        .unwrap_or(client::BinaryCheck::Unknown);
    let older = match check {
        client::BinaryCheck::Replaced => true,
        client::BinaryCheck::Unknown => h.binary_stale,
        client::BinaryCheck::Same | client::BinaryCheck::OtherInstall(_) => false,
    };
    if older {
        println!(
            "warning: msd is running an outdated binary (the msd file was replaced after it started). \
             The next msc command restarts it with the updated binary (cancelling the in-flight run); \
             `msc daemon restart` waits for the run instead."
        );
    }
}

/// A daemon built before drained restarts existed answers the drain route with 404. Turn
/// that into instructions for restarting it between runs without losing the in-flight one.
fn drain_unsupported_hint(e: anyhow::Error) -> anyhow::Error {
    if e.to_string().starts_with("msd error (404)") {
        anyhow::anyhow!(
            "the running msd predates drained restarts (no /v1/daemon/drain). To restart it \
             between runs: `msc control pause`, wait until the in-flight run has been recorded \
             (`msc runs`), then `msc daemon restart --now` (the new daemon starts unpaused)"
        )
    } else {
        e
    }
}

/// A daemon built before named-task re-runs answers /v1/runs/reruns with 404 (sent to its old
/// route it would ignore the task and re-run every failed run of the model). Say how to fix it.
fn rerun_unsupported_hint(e: anyhow::Error) -> anyhow::Error {
    if e.to_string().starts_with("msd error (404)") {
        anyhow::anyhow!(
            "the running msd predates `msc rerun MODEL TASK` (no /v1/runs/reruns); restart it \
             with `msc daemon restart`, then run this again"
        )
    } else {
        e
    }
}

/// A daemon built before `msc update` answers /v1/models/update with 404. Say how to fix it.
fn update_unsupported_hint(e: anyhow::Error) -> anyhow::Error {
    if e.to_string().starts_with("msd error (404)") {
        anyhow::anyhow!(
            "the running msd predates `msc update` (no /v1/models/update); restart it with \
             `msc daemon restart`, then run this again"
        )
    } else {
        e
    }
}

/// Format a concise Cargo-style report for `msc update` (kept compact for 80-col terminals).
fn render_update(resp: &ms_core::UpdateModelsResponse) -> String {
    use ms_core::UpdateItemKind;
    use std::fmt::Write;

    if resp.models_checked == 0 {
        return "No models to check.\n".to_string();
    }

    let mut out = String::new();
    let mut n_updated = 0usize;
    let mut n_added = 0usize;
    let mut n_current = 0usize;
    let mut n_gone = 0usize;
    let mut n_err = 0usize;

    for item in &resp.items {
        let short_model = item.model_id.rsplit('/').next().unwrap_or(&item.model_id);
        match item.kind {
            UpdateItemKind::Updated => {
                n_updated += 1;
                let commits = match (&item.old_commit, &item.new_commit) {
                    (Some(a), Some(b)) => format!(" {a}->{b}"),
                    (None, Some(b)) => format!(" ->{b}"),
                    _ => String::new(),
                };
                let deferred = if item.deferred {
                    ", after active run"
                } else {
                    ""
                };
                let verb = if resp.dry_run { "Would upd" } else { "Updated" };
                let _ = writeln!(
                    out,
                    "  {verb:<9} {short_model} {} ({} cfg, {} run(s){deferred}){commits}",
                    item.quant, item.configs_affected, item.runs_archived
                );
            }
            UpdateItemKind::Added => {
                n_added += 1;
                let verb = if resp.dry_run { "Would add" } else { "Added" };
                let info = item
                    .detail
                    .as_deref()
                    .map(|d| format!(" ({d})"))
                    .unwrap_or_default();
                let _ = writeln!(out, "  {verb:<9} {short_model} {}{info}", item.quant);
            }
            UpdateItemKind::Gone => {
                n_gone += 1;
                let info = item
                    .detail
                    .as_deref()
                    .map(|d| format!(" ({d})"))
                    .unwrap_or_default();
                let _ = writeln!(out, "  {:<9} {short_model} {}{info}", "Gone", item.quant);
            }
            UpdateItemKind::Error => {
                n_err += 1;
                let info = item
                    .detail
                    .as_deref()
                    .map(|d| format!(": {d}"))
                    .unwrap_or_default();
                let _ = writeln!(out, "  {:<9} {short_model} {}{info}", "Error", item.quant);
            }
            UpdateItemKind::Current => {
                n_current += 1;
            }
        }
    }

    let mut parts: Vec<String> = Vec::new();
    if n_updated > 0 {
        parts.push(if resp.dry_run {
            format!("{n_updated} would update")
        } else {
            format!("{n_updated} updated")
        });
    }
    if n_added > 0 {
        parts.push(if resp.dry_run {
            format!("{n_added} would add")
        } else {
            format!("{n_added} added")
        });
    }
    if n_gone > 0 {
        parts.push(format!("{n_gone} gone"));
    }
    if n_err > 0 {
        parts.push(format!("{n_err} error(s)"));
    }
    if n_current > 0 || parts.is_empty() {
        parts.push(format!("{n_current} current"));
    }
    let prefix = if resp.dry_run {
        "Dry run — checked"
    } else {
        "Checked"
    };
    let _ = writeln!(
        out,
        "{prefix} {} model(s): {}.",
        resp.models_checked,
        parts.join(", ")
    );
    out
}

/// Stop msd and wait until its process has exited (so a restart can take the instance lock).
/// With `drain`, the in-flight run finishes and is recorded first; this can take as long as
/// one task timeout.
/// Stop msd (draining first if `drain`) and wait for the process to exit. With
/// `take_switch_lock`, the switch lock is taken as soon as the daemon stops serving and
/// returned, so the caller can hold it until the new daemon is up: an attached `msc watch`
/// then knows a restart is in progress (see `wait_for_daemon`), and the drain itself, which
/// can take as long as a run, never blocks other msc commands.
async fn stop_daemon(
    client: &MscClient,
    drain: bool,
    take_switch_lock: bool,
) -> Result<Option<SwitchLock>> {
    let h: HealthResponse = client.get_json("/v1/health").await?;
    let pid = h.pid;
    let resp: serde_json::Value = if drain {
        client
            .post_empty("/v1/daemon/drain")
            .await
            .map_err(drain_unsupported_hint)?
    } else {
        client.post_empty("/v1/daemon/stop").await?
    };
    if resp.get("draining").and_then(serde_json::Value::as_bool) == Some(true) {
        note_to(
            &mut std::io::stdout(),
            format_args!(
                "Draining: waiting for the in-flight run to finish (Ctrl-C leaves the drain pending)..."
            ),
        );
    }
    let started = std::time::Instant::now();
    let mut last_note = started;
    while client.is_daemon_running().await {
        if last_note.elapsed() >= std::time::Duration::from_secs(60) {
            last_note = std::time::Instant::now();
            note_to(
                &mut std::io::stdout(),
                format_args!(
                    "  still draining ({}s elapsed)...",
                    started.elapsed().as_secs()
                ),
            );
        }
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    }
    let lock = if take_switch_lock {
        acquire_switch_lock(client).await
    } else {
        None
    };
    // IPC is down; wait for container teardown and process exit (releases the instance lock).
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(90);
    let target = nix::unistd::Pid::from_raw(i32::try_from(pid).unwrap_or(i32::MAX));
    while nix::sys::signal::kill(target, None).is_ok() {
        if std::time::Instant::now() >= deadline {
            bail!(
                "msd (pid={pid}) stopped serving but has not exited after 90s; inspect `msc daemon logs`"
            );
        }
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    }
    note!("msd stopped cleanly.");
    Ok(lock)
}

type SwitchLock = nix::fcntl::Flock<std::fs::File>;

/// Take the switch lock, waiting for another msc that holds it. Fails open: if the lock
/// file can't be created or locked (e.g. an unwritable runtime dir), warn and go on without
/// it, since the lock only coordinates restarts and must never block ordinary commands.
async fn acquire_switch_lock(client: &MscClient) -> Option<SwitchLock> {
    let c = client.clone();
    match tokio::task::spawn_blocking(move || c.switch_lock(true)).await {
        Ok(Ok(lock)) => lock,
        Ok(Err(e)) => {
            note!("note: continuing without the msd switch lock: {e:#}");
            None
        }
        Err(e) => {
            note!("note: continuing without the msd switch lock: {e}");
            None
        }
    }
}

fn url_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn parse_priority(s: Option<String>) -> Result<Option<i32>> {
    let Some(raw) = s else { return Ok(None) };
    match raw.trim().to_ascii_lowercase().as_str() {
        "low" => Ok(Some(50)),
        "normal" => Ok(Some(100)),
        "high" => Ok(Some(200)),
        other => Ok(Some(other.parse::<i32>()?)),
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();
    let cfg = MsConfig::load()?;
    let client = MscClient::new(cfg.clone());

    // `msc daemon ...` manages the daemon explicitly; everything else first makes sure the
    // running daemon uses the msd binary that sits next to this msc.
    if !matches!(cli.cmd, Cmd::Daemon { .. }) {
        switch_if_binary_replaced(&client).await?;
    }

    match cli.cmd {
        Cmd::Hw { refresh } => {
            if refresh || !cfg.db_path().exists() {
                client.ensure_daemon().await?;
                let resp: HwResponse = if refresh {
                    client.post_empty("/v1/hw/refresh").await?
                } else {
                    client.get_json("/v1/hw").await?
                };
                render::print_hw(&resp);
            } else if client.is_daemon_running().await {
                let resp: HwResponse = client.get_json("/v1/hw").await?;
                render::print_hw(&resp);
            } else {
                let conn = db_ro::open_readonly(&cfg.db_path())?;
                if let Some(profile) = db_ro::get_latest_hw_profile(&conn)? {
                    render::print_hw(&HwResponse {
                        profile,
                        warnings: vec![
                            "daemon: stopped (showing last persisted probe; run `msc hw --refresh` to re-probe)".into(),
                        ],
                    });
                } else {
                    client.ensure_daemon().await?;
                    let resp: HwResponse = client.get_json("/v1/hw").await?;
                    render::print_hw(&resp);
                }
            }
        }
        Cmd::Add {
            specs,
            quant,
            hw,
            ctx,
            kv,
            priority,
            brute_force,
            no_start,
        } => {
            client.ensure_daemon().await?;
            let prio = parse_priority(priority)?;
            let req = AddModelsRequest {
                specs,
                quants: quant,
                hardware: hw,
                context_size: ctx,
                kv_cache_type: kv,
                priority: prio,
                exec_mode: Some(if brute_force {
                    ExecMode::BruteForce
                } else {
                    ExecMode::Staged
                }),
                no_start,
            };
            let resp: AddModelsResponse = client.post_json("/v1/hopper/models", &req).await?;
            println!("{}", resp.message);
            for item in &resp.added {
                println!("  + {} ({})", item.model_id, item.status);
            }
            println!("Run `msc watch` or `msc status` to follow progress.");
        }
        Cmd::Status => {
            let winner = load_winner_summary(&cfg, SortMode::Accuracy, None)
                .ok()
                .flatten();
            if client.is_daemon_running().await {
                let st: StatusResponse = client.get_json("/v1/status").await?;
                render::print_status(&st, winner.as_ref());
                warn_daemon_health(&client).await;
            } else {
                let st = offline_status(&cfg)?;
                render::print_status(&st, winner.as_ref());
            }
        }
        Cmd::Winner { sort, hw, format } => {
            let Some(winner) = load_winner_summary(&cfg, sort, hw)? else {
                println!("No qualified winner yet. Run `msc leaderboard` to inspect runs.");
                return Ok(());
            };
            render::print_winner(&winner, &format);
        }
        Cmd::Export {
            config_id,
            sort,
            hw,
            port,
            parallel,
            alias,
            tag,
        } => {
            if !cfg.db_path().exists() {
                bail!(
                    "no modelseek database found at {}; qualify at least one model first",
                    cfg.db_path().display()
                );
            }
            let conn = db_ro::open_readonly(&cfg.db_path())?;
            let all_cfgs = db_ro::list_configs(&conn)?;
            let tasks = db_ro::list_tasks(&conn)?;
            let runs = db_ro::list_runs(
                &conn,
                &RunsQuery {
                    model_id: None,
                    config_id: None,
                    status: None,
                    level: None,
                    limit: None,
                },
            )?;
            let mut filtered_cfgs = all_cfgs.clone();
            if let Some(h) = hw {
                filtered_cfgs.retain(|c| c.device == h);
            }
            let (_, qualified, disqualified) =
                score_configs(&filtered_cfgs, &tasks, &runs, cfg.l1_min_pass_rate, sort);

            let (target_cfg, scored_opt) = if let Some(ref cid) = config_id {
                let found = all_cfgs
                    .iter()
                    .find(|c| c.id == *cid || c.id.starts_with(cid.as_str()))
                    .cloned()
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "config '{cid}' not found (run `msc leaderboard --ids` to list IDs)"
                        )
                    })?;
                let sc = qualified
                    .iter()
                    .chain(disqualified.iter())
                    .find(|s| s.config_id == found.id)
                    .cloned();
                (found, sc)
            } else {
                let champ = qualified.first().cloned().ok_or_else(|| {
                    anyhow::anyhow!(
                        "no qualified winning configuration found (pass an explicit config_id from `msc leaderboard --ids` to export anyway)"
                    )
                })?;
                let found = all_cfgs
                    .into_iter()
                    .find(|c| c.id == champ.config_id)
                    .ok_or_else(|| {
                        anyhow::anyhow!("winning config {} missing from DB", champ.config_id)
                    })?;
                (found, Some(champ))
            };

            let artifact =
                db_ro::get_artifact(&conn, &target_cfg.artifact_id)?.ok_or_else(|| {
                    anyhow::anyhow!("artifact {} missing from DB", target_cfg.artifact_id)
                })?;
            let hw_profile = db_ro::get_latest_hw_profile(&conn)?;
            let opts = export::ExportOptions {
                port,
                parallel,
                alias,
                image_tag: tag,
            };
            let dockerfile = export::render_dockerfile(
                &cfg,
                &target_cfg,
                &artifact,
                scored_opt.as_ref(),
                hw_profile.as_ref(),
                &opts,
            )?;
            print!("{dockerfile}");
        }
        Cmd::Watch {
            interval,
            stay,
            wait,
        } => {
            if !client.is_daemon_running().await {
                if !wait {
                    let st = offline_status(&cfg)?;
                    let winner = load_winner_summary(&cfg, SortMode::Accuracy, None)
                        .ok()
                        .flatten();
                    render::print_status(&st, winner.as_ref());
                    if winner.is_some() {
                        render::print_completion_banner(winner.as_ref());
                    }
                    return Ok(());
                }
                client.ensure_daemon().await?;
            }

            let stay_attached = stay || wait;
            let mut fmt = render::WatchFormatter::new(interval);

            loop {
                let mut saw_idle_transition = false;
                let mut saw_snapshot_idle = false;
                if stay_attached {
                    println!("Watching msd live events (Ctrl+C to detach)...");
                } else {
                    println!(
                        "Watching msd live events (Ctrl+C to detach; exits automatically when queue drains)..."
                    );
                }

                let sse_res = client
                    .stream_sse("/v1/events", |ev_name, data| {
                        if ev_name == "snapshot" {
                            if let Ok(snap) = serde_json::from_str::<LiveSnapshot>(data) {
                                fmt.record_snapshot(snap.last_activity_ms, &snap.phase);
                                println!(
                                    "[snapshot] pid={} phase={}",
                                    snap.daemon_pid,
                                    render::format_phase(&snap.phase)
                                );
                                if let Some(ref pf) = snap.prefetch {
                                    let pct = if pf.bytes_total > 0 {
                                        (pf.bytes_done as f64 / pf.bytes_total as f64) * 100.0
                                    } else {
                                        0.0
                                    };
                                    println!(
                                        "[prefetch] {} {:.1}% ({:.2}/{:.2} GiB @ {:.1} MiB/s)",
                                        pf.filename,
                                        pct,
                                        pf.bytes_done as f64 / (1024.0 * 1024.0 * 1024.0),
                                        pf.bytes_total as f64 / (1024.0 * 1024.0 * 1024.0),
                                        pf.bytes_per_sec / (1024.0 * 1024.0)
                                    );
                                }
                                if matches!(snap.phase, ms_core::ActivePhase::Idle { .. })
                                    && !stay_attached
                                {
                                    saw_snapshot_idle = true;
                                    return false;
                                }
                            }
                        } else if let Ok(dev) = serde_json::from_str::<DaemonEvent>(data) {
                            if let Some(line) = fmt.format_event(&dev) {
                                println!("{line}");
                            }
                            if matches!(
                                dev,
                                DaemonEvent::PhaseChanged {
                                    phase: ms_core::ActivePhase::Idle { .. },
                                    ..
                                }
                            ) {
                                saw_idle_transition = true;
                                if !stay_attached {
                                    return false;
                                }
                                if let Ok(st_ro) = offline_status(&cfg)
                                    && st_ro.queue.resolving_models == 0
                                    && st_ro.queue.queued_configs == 0
                                    && st_ro.queue.active_configs == 0
                                {
                                    let w = load_winner_summary(&cfg, SortMode::Accuracy, None)
                                        .ok()
                                        .flatten();
                                    render::print_completion_banner(w.as_ref());
                                }
                            }
                        }
                        true
                    })
                    .await;

                // Check whether the queue is actually drained
                let st_now = if client.is_daemon_running().await {
                    client.get_json::<StatusResponse>("/v1/status").await.ok()
                } else {
                    offline_status(&cfg).ok()
                };
                let drained = st_now
                    .as_ref()
                    .map(|s| {
                        s.queue.resolving_models == 0
                            && s.queue.queued_configs == 0
                            && s.queue.active_configs == 0
                    })
                    .unwrap_or(true);

                if (saw_idle_transition || saw_snapshot_idle) && drained {
                    let winner = load_winner_summary(&cfg, SortMode::Accuracy, None)
                        .ok()
                        .flatten();
                    render::print_completion_banner(winner.as_ref());
                    if !stay_attached {
                        return Ok(());
                    }
                } else if !client.is_daemon_running().await {
                    // Work is still queued (or the user asked to stay), so this is most likely
                    // a restart, e.g. another msc switching the daemon to an updated msd binary:
                    // reattach if it comes back.
                    if (!drained || stay_attached) && wait_for_daemon(&client).await {
                        let pid = client
                            .get_json::<HealthResponse>("/v1/health")
                            .await
                            .map(|h| h.pid.to_string())
                            .unwrap_or_else(|_| "?".into());
                        println!("[msd restarted, pid={pid}] reattaching...");
                        continue;
                    }
                    // Clean SSE EOF because daemon idled out and shut down
                    let winner = load_winner_summary(&cfg, SortMode::Accuracy, None)
                        .ok()
                        .flatten();
                    render::print_completion_banner(winner.as_ref());
                    return Ok(());
                } else if !stay_attached && (saw_idle_transition || saw_snapshot_idle) && !drained {
                    // Transient idle while a model is still resolving; re-attach briefly
                    tokio::time::sleep(std::time::Duration::from_millis(500)).await;
                    continue;
                }

                sse_res?;
                if !stay_attached {
                    return Ok(());
                }
            }
        }
        Cmd::Queue { action } => match action {
            None | Some(QueueCmd::List { .. }) => {
                let show_all = matches!(action, Some(QueueCmd::List { all: true }));
                let q: QueueResponse = if client.is_daemon_running().await {
                    client.get_json("/v1/hopper/queue").await?
                } else if cfg.db_path().exists() {
                    let conn = db_ro::open_readonly(&cfg.db_path())?;
                    QueueResponse {
                        models: db_ro::list_models(&conn)?,
                        configs: db_ro::list_configs(&conn)?,
                    }
                } else {
                    QueueResponse {
                        models: vec![],
                        configs: vec![],
                    }
                };
                render::print_queue(&q, show_all);
            }
            Some(QueueCmd::Pause { model_id }) => {
                client.ensure_daemon().await?;
                let _: serde_json::Value = client
                    .patch_json(
                        &format!("/v1/hopper/models/{model_id}"),
                        &PatchModelRequest {
                            action: "pause".into(),
                            priority: None,
                        },
                    )
                    .await?;
                println!("Paused {model_id}.");
            }
            Some(QueueCmd::Resume { model_id }) => {
                client.ensure_daemon().await?;
                let _: serde_json::Value = client
                    .patch_json(
                        &format!("/v1/hopper/models/{model_id}"),
                        &PatchModelRequest {
                            action: "resume".into(),
                            priority: None,
                        },
                    )
                    .await?;
                println!("Resumed {model_id}.");
            }
            Some(QueueCmd::Prioritize { model_id, priority }) => {
                client.ensure_daemon().await?;
                let _: serde_json::Value = client
                    .patch_json(
                        &format!("/v1/hopper/models/{model_id}"),
                        &PatchModelRequest {
                            action: "prioritize".into(),
                            priority: Some(priority),
                        },
                    )
                    .await?;
                println!("Set priority of {model_id} to {priority}.");
            }
            Some(QueueCmd::Drop { model_id }) => {
                client.ensure_daemon().await?;
                let _: serde_json::Value = client
                    .patch_json(
                        &format!("/v1/hopper/models/{model_id}"),
                        &PatchModelRequest {
                            action: "drop".into(),
                            priority: None,
                        },
                    )
                    .await?;
                println!("Dropped {model_id}.");
            }
        },
        Cmd::Control { action } => {
            client.ensure_daemon().await?;
            let act = match action {
                ControlCmd::Pause => "pause",
                ControlCmd::Resume => "resume",
                ControlCmd::Cancel => "cancel",
            };
            let _: serde_json::Value = client
                .post_json(
                    "/v1/runs/control",
                    &RunControlRequest {
                        action: act.to_string(),
                    },
                )
                .await?;
            println!("Sent control action: {act}");
        }
        Cmd::Leaderboard {
            sort,
            hw,
            level,
            show_disqualified,
            ids,
            format,
        } => {
            let lb: LeaderboardResponse = if client.is_daemon_running().await {
                let mut uri = format!(
                    "/v1/leaderboard?sort={}&show_disqualified={show_disqualified}",
                    match sort {
                        SortMode::Accuracy => "accuracy",
                        SortMode::Productivity => "productivity",
                        SortMode::Speed => "speed",
                    }
                );
                if let Some(h) = hw {
                    uri.push_str(&format!("&hw={}", h.as_str()));
                }
                if let Some(l) = level {
                    uri.push_str(&format!("&level={}", l.as_str()));
                }
                client.get_json(&uri).await?
            } else if cfg.db_path().exists() {
                let conn = db_ro::open_readonly(&cfg.db_path())?;
                let mut cfgs = db_ro::list_configs(&conn)?;
                if let Some(h) = hw {
                    cfgs.retain(|c| c.device == h);
                }
                let mut tasks = db_ro::list_tasks(&conn)?;
                if let Some(l) = level {
                    tasks.retain(|t| t.level == l);
                }
                let runs = db_ro::list_runs(
                    &conn,
                    &RunsQuery {
                        model_id: None,
                        config_id: None,
                        status: None,
                        level,
                        limit: None,
                    },
                )?;
                let (total_suite_weight, qualified, disqualified) =
                    score_configs(&cfgs, &tasks, &runs, cfg.l1_min_pass_rate, sort);
                LeaderboardResponse {
                    total_suite_weight,
                    qualified,
                    disqualified: if show_disqualified {
                        disqualified
                    } else {
                        vec![]
                    },
                }
            } else {
                LeaderboardResponse {
                    total_suite_weight: 0,
                    qualified: vec![],
                    disqualified: vec![],
                }
            };
            render::print_leaderboard(&lb, &format, ids);
        }
        Cmd::Runs {
            model,
            config,
            status,
            level,
            limit,
        } => {
            let runs = if client.is_daemon_running().await {
                let mut uri = format!("/v1/runs?limit={limit}");
                if let Some(ref m) = model {
                    uri.push_str(&format!("&model_id={}", url_encode(m)));
                }
                if let Some(ref c) = config {
                    uri.push_str(&format!("&config_id={}", url_encode(c)));
                }
                if let Some(ref s) = status {
                    uri.push_str(&format!("&status={}", url_encode(s)));
                }
                if let Some(l) = level {
                    uri.push_str(&format!("&level={}", l.as_str()));
                }
                client.get_json(&uri).await?
            } else if cfg.db_path().exists() {
                let conn = db_ro::open_readonly(&cfg.db_path())?;
                db_ro::list_runs(
                    &conn,
                    &RunsQuery {
                        model_id: model,
                        config_id: config,
                        status,
                        level,
                        limit: Some(limit),
                    },
                )?
            } else {
                vec![]
            };
            render::print_runs(&runs);
        }
        Cmd::Inspect { run_id } => {
            let resp: InspectRunResponse = if client.is_daemon_running().await {
                let mut resp: InspectRunResponse =
                    client.get_json(&format!("/v1/runs/{run_id}")).await?;
                // Backfill from local proxy_trace when talking to an older daemon that omits the field.
                if resp.ended_in_reasoning_turns.is_empty()
                    && let Some(ref d) = resp.run.artifact_dir
                {
                    resp.ended_in_reasoning_turns =
                        ms_core::log_io::read_ended_in_reasoning_turns(std::path::Path::new(d))
                            .unwrap_or_default();
                }
                resp
            } else {
                let conn = db_ro::open_readonly(&cfg.db_path())?;
                let Some(run) = db_ro::get_run(&conn, &run_id)? else {
                    bail!("run '{run_id}' not found");
                };
                let config = db_ro::get_config(&conn, &run.config_id)?;
                let task = db_ro::get_task(&conn, &run.task_id)?;
                let requests = db_ro::list_llm_requests(&conn, &run.id)?;
                let patch_diff = run.artifact_dir.as_deref().and_then(|d| {
                    std::fs::read_to_string(std::path::Path::new(d).join("patch.diff")).ok()
                });
                let eval_log_tail = run
                    .artifact_dir
                    .as_deref()
                    .and_then(|d| {
                        read_text_plain_or_zst(&std::path::Path::new(d).join("eval.log"), Some(80))
                            .ok()
                    })
                    .flatten();
                let ended_in_reasoning_turns = run
                    .artifact_dir
                    .as_deref()
                    .and_then(|d| {
                        ms_core::log_io::read_ended_in_reasoning_turns(std::path::Path::new(d)).ok()
                    })
                    .unwrap_or_default();
                InspectRunResponse {
                    run,
                    config,
                    task,
                    requests,
                    patch_diff,
                    eval_log_tail,
                    ended_in_reasoning_turns,
                }
            };
            render::print_inspect(&resp);
        }
        Cmd::Logs {
            run_id,
            active,
            config,
            follow,
            stream,
            tail,
            raw,
        } => {
            if let Some(cid) = config {
                if client.is_daemon_running().await {
                    let mut uri = format!("/v1/configs/{cid}/logs");
                    if let Some(n) = tail {
                        uri.push_str(&format!("?tail={n}"));
                    }
                    let val: serde_json::Value = client.get_json(&uri).await?;
                    render::writeln_stdout(val["log"].as_str().unwrap_or(""));
                } else {
                    let log_path = cfg.configs_dir().join(&cid).join("inference.log");
                    let text = read_text_plain_or_zst(&log_path, tail)?.unwrap_or_default();
                    render::writeln_stdout(&text);
                }
                return Ok(());
            }

            let target_run = if active {
                if !client.is_daemon_running().await {
                    bail!("daemon is stopped; no active run");
                }
                let st: StatusResponse = client.get_json("/v1/status").await?;
                st.active_run_id
                    .ok_or_else(|| anyhow::anyhow!("no run currently active"))?
            } else if let Some(id) = run_id {
                id
            } else {
                bail!("specify <run_id>, --active, or --config <config_id>");
            };

            if follow && client.is_daemon_running().await {
                let mut uri = format!("/v1/runs/{target_run}/logs?follow=true&stream={stream}");
                if let Some(n) = tail {
                    uri.push_str(&format!("&tail={n}"));
                }
                client
                    .stream_sse(&uri, |ev_name, data| {
                        if let Ok(ev) = serde_json::from_str::<LogEvent>(data)
                            && !render::print_log_event(&ev, raw)
                        {
                            return false;
                        }
                        ev_name != "eof"
                    })
                    .await?;
            } else if client.is_daemon_running().await {
                let mut uri = format!("/v1/runs/{target_run}/logs?follow=false&stream={stream}");
                if let Some(n) = tail {
                    uri.push_str(&format!("&tail={n}"));
                }
                let events: Vec<LogEvent> = client.get_json(&uri).await?;
                for ev in &events {
                    if !render::print_log_event(ev, raw) {
                        break;
                    }
                }
            } else {
                let sf = if stream == "all" {
                    None
                } else {
                    Some(LogStream::from_str(&stream).map_err(|e| anyhow::anyhow!(e))?)
                };
                let events =
                    read_run_log_events(&cfg.runs_dir().join(&target_run), sf, None, tail)?;
                for ev in &events {
                    if !render::print_log_event(ev, raw) {
                        break;
                    }
                }
            }
        }
        Cmd::Report { kind } => match kind {
            ReportCmd::QuantCliff { model } => {
                let resp: QuantCliffResponse = if client.is_daemon_running().await {
                    client
                        .get_json(&format!("/v1/reports/quant-cliff/{model}"))
                        .await?
                } else if cfg.db_path().exists() {
                    let conn = db_ro::open_readonly(&cfg.db_path())?;
                    let cfgs = db_ro::list_configs(&conn)?;
                    let tasks = db_ro::list_tasks(&conn)?;
                    let runs = db_ro::list_runs(
                        &conn,
                        &RunsQuery {
                            model_id: None,
                            config_id: None,
                            status: None,
                            level: None,
                            limit: None,
                        },
                    )?;
                    let (_, mut qual, disq) = score_configs(
                        &cfgs,
                        &tasks,
                        &runs,
                        cfg.l1_min_pass_rate,
                        SortMode::Accuracy,
                    );
                    qual.extend(disq);
                    QuantCliffResponse {
                        reports: build_quant_cliff_reports(&model, &qual),
                    }
                } else {
                    QuantCliffResponse { reports: vec![] }
                };
                render::print_quant_cliff(&resp);
            }
        },
        Cmd::Suite { action } => match action {
            SuiteCmd::List => {
                let resp: SuitesResponse = if client.is_daemon_running().await {
                    client.get_json("/v1/suites").await?
                } else if cfg.db_path().exists() {
                    let conn = db_ro::open_readonly(&cfg.db_path())?;
                    SuitesResponse {
                        tasks: db_ro::list_tasks(&conn)?,
                        pending: Vec::new(),
                    }
                } else {
                    client.ensure_daemon().await?;
                    client.get_json("/v1/suites").await?
                };
                if resp.tasks.is_empty() {
                    println!("No tasks registered.");
                } else {
                    let mut t = Table::new();
                    t.load_preset(UTF8_FULL_CONDENSED);
                    t.set_header(vec!["ID", "LEVEL", "SUITE", "CAT", "WT", "TIMEOUT", "HASH"]);
                    for task in &resp.tasks {
                        t.add_row(vec![
                            task.id.clone(),
                            task.level.to_string(),
                            task.suite_name.clone(),
                            task.category.clone(),
                            task.weight.to_string(),
                            format!("{}s", task.timeout_secs),
                            task.fixture_hash.clone(),
                        ]);
                    }
                    println!("{t}");
                }
                if !resp.pending.is_empty() {
                    println!(
                        "\n{} fixture(s) on disk are not active yet (new or changed); they take effect at the next daemon restart (`msc daemon restart`):",
                        resp.pending.len()
                    );
                    for task in &resp.pending {
                        let state = if resp.tasks.iter().any(|t| t.id == task.id) {
                            "changed"
                        } else {
                            "new"
                        };
                        println!(
                            "  {} {} [{}] ({state})",
                            task.id, task.level, task.suite_name
                        );
                    }
                }
            }
            SuiteCmd::Add { path } => {
                client.ensure_daemon().await?;
                let abs = std::fs::canonicalize(&path)
                    .map(|p| p.to_string_lossy().to_string())
                    .unwrap_or(path);
                let resp: SuitesResponse = client
                    .post_json("/v1/suites", &AddSuiteRequest { path: abs })
                    .await?;
                println!("Registered {} task(s).", resp.tasks.len());
            }
            SuiteCmd::Validate { level, task } => {
                client.ensure_daemon().await?;
                let resp: ValidateSuitesResponse = client
                    .post_json(
                        "/v1/suites/validate",
                        &ValidateSuitesRequest {
                            level,
                            task_id: task,
                        },
                    )
                    .await?;
                for r in &resp.results {
                    let badge = if r.ok { "OK" } else { "FAIL" };
                    println!("[{badge:<4}] {:<28} {}", r.task_id, r.message);
                }
                if !resp.all_ok {
                    bail!("one or more suite fixtures failed validation");
                }
            }
        },
        Cmd::Rerun {
            target,
            task,
            level,
            model,
            dry_run,
        } => {
            let req = rerun_request(target, task, level, model, dry_run)?;
            client.ensure_daemon().await?;
            // An msd that predates named tasks has no /v1/runs/reruns (404); sent to its old
            // route it would ignore the task and re-run every failed run of the model.
            let resp: ms_core::RerunResponse = client
                .post_json("/v1/runs/reruns", &req)
                .await
                .map_err(rerun_unsupported_hint)?;
            print!("{}", render_rerun(&resp));
        }
        Cmd::Update {
            model,
            all,
            new_quants,
            dry_run,
        } => {
            client.ensure_daemon().await?;
            let req = ms_core::UpdateModelsRequest {
                model,
                all,
                new_quants,
                dry_run,
            };
            let resp: ms_core::UpdateModelsResponse = client
                .post_json("/v1/models/update", &req)
                .await
                .map_err(update_unsupported_hint)?;
            print!("{}", render_update(&resp));
        }
        Cmd::Gc {
            models,
            force_all_models,
            runs_older_than_days,
        } => {
            client.ensure_daemon().await?;
            let resp: GcResponse = client
                .post_json(
                    "/v1/gc",
                    &GcRequest {
                        models: models || force_all_models || runs_older_than_days.is_none(),
                        runs_older_than_days,
                        force_all_models,
                    },
                )
                .await?;
            println!(
                "GC complete: deleted_models={} pruned_traces={} freed={:.2} MiB",
                resp.deleted_models,
                resp.pruned_traces,
                resp.bytes_freed as f64 / (1024.0 * 1024.0)
            );
        }
        Cmd::Daemon { action } => match action {
            DaemonCmd::Status => {
                if client.is_daemon_running().await {
                    let st: StatusResponse = client.get_json("/v1/status").await?;
                    if let Some(snap) = st.snapshot {
                        println!(
                            "daemon: running (pid={}, idle_timeout={}s, paused={})",
                            snap.daemon_pid, snap.idle_timeout_secs, snap.paused
                        );
                    }
                    warn_daemon_health(&client).await;
                } else {
                    println!("daemon: stopped (idle)");
                }
            }
            DaemonCmd::Stop { drain } => {
                if client.is_daemon_running().await {
                    stop_daemon(&client, drain, false).await?;
                } else {
                    println!("msd is not running.");
                }
            }
            DaemonCmd::Restart { now } => {
                let _lock = if client.is_daemon_running().await {
                    stop_daemon(&client, !now, true).await?
                } else {
                    None
                };
                client.ensure_daemon().await?;
                let h: HealthResponse = client.get_json("/v1/health").await?;
                println!("msd restarted (pid={}, version={}).", h.pid, h.version);
            }
            DaemonCmd::Logs { tail } => {
                let log_path = cfg.logs_dir().join("msd.log");
                if !log_path.exists() {
                    println!("No daemon log at {}", log_path.display());
                } else {
                    let content = std::fs::read_to_string(&log_path)?;
                    let lines: Vec<&str> = content.lines().collect();
                    let start = lines.len().saturating_sub(tail);
                    for l in &lines[start..] {
                        println!("{l}");
                    }
                }
            }
        },
    }

    Ok(())
}

fn offline_status(cfg: &MsConfig) -> Result<StatusResponse> {
    if !cfg.db_path().exists() {
        return Ok(StatusResponse {
            daemon_running: false,
            snapshot: None,
            queue: ms_core::ipc::QueueCounts {
                resolving_models: 0,
                queued_configs: 0,
                active_configs: 0,
                completed_configs: 0,
                disqualified_configs: 0,
                pruned_configs: 0,
                skipped_configs: 0,
                total_runs_completed: 0,
                disabled_device_configs: 0,
            },
            champion: None,
            active_run_id: None,
        });
    }
    let conn = db_ro::open_readonly(&cfg.db_path())?;
    let queue = db_ro::queue_counts(&conn, &cfg.enabled_devices)?;
    let cfgs = db_ro::list_configs(&conn)?;
    let tasks = db_ro::list_tasks(&conn)?;
    let runs = db_ro::list_runs(
        &conn,
        &RunsQuery {
            model_id: None,
            config_id: None,
            status: None,
            level: None,
            limit: None,
        },
    )?;
    let (_, qualified, _) = score_configs(
        &cfgs,
        &tasks,
        &runs,
        cfg.l1_min_pass_rate,
        SortMode::Accuracy,
    );
    Ok(StatusResponse {
        daemon_running: false,
        snapshot: None,
        queue,
        champion: qualified.into_iter().next(),
        active_run_id: None,
    })
}

fn load_winner_summary(
    cfg: &MsConfig,
    sort: SortMode,
    hw: Option<HardwareTarget>,
) -> Result<Option<render::WinnerSummary>> {
    if !cfg.db_path().exists() {
        return Ok(None);
    }
    let conn = db_ro::open_readonly(&cfg.db_path())?;
    let mut cfgs = db_ro::list_configs(&conn)?;
    if let Some(h) = hw {
        cfgs.retain(|c| c.device == h);
    }
    let tasks = db_ro::list_tasks(&conn)?;
    let runs = db_ro::list_runs(
        &conn,
        &RunsQuery {
            model_id: None,
            config_id: None,
            status: None,
            level: None,
            limit: None,
        },
    )?;
    let (_, qualified, _) = score_configs(&cfgs, &tasks, &runs, cfg.l1_min_pass_rate, sort);
    let mut iter = qualified.into_iter();
    let Some(champion) = iter.next() else {
        return Ok(None);
    };
    let pareto_other: Vec<_> = iter.filter(|s| s.is_pareto).collect();
    let mut hf_repo = None;
    let mut filename = None;
    let mut cached_path = None;
    if let Some(cfg_rec) = cfgs.iter().find(|c| c.id == champion.config_id)
        && let Ok(Some(art)) = db_ro::get_artifact(&conn, &cfg_rec.artifact_id)
    {
        hf_repo = Some(art.hf_repo);
        filename = Some(art.filename);
        if let Some(lp) = art.local_path
            && std::path::Path::new(&lp).exists()
        {
            cached_path = Some(lp);
        }
    }
    Ok(Some(render::WinnerSummary {
        champion,
        pareto_other,
        hf_repo,
        filename,
        cached_path,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A writer whose reader has gone away, like stderr piped into `head -1` after its line.
    struct ClosedPipe;
    impl std::io::Write for ClosedPipe {
        fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
            Err(std::io::ErrorKind::BrokenPipe.into())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Err(std::io::ErrorKind::BrokenPipe.into())
        }
    }

    /// `msc rerun <model> <task>` queues one task; a level is needed only without a task.
    #[test]
    fn rerun_takes_a_model_and_a_task() {
        use clap::Parser;
        let rerun = |args: &[&str]| {
            Cli::try_parse_from(["msc", "rerun"].iter().chain(args)).map(|c| match c.cmd {
                Cmd::Rerun {
                    target,
                    task,
                    level,
                    model,
                    ..
                } => (target, task, level, model),
                _ => panic!("not rerun"),
            })
        };
        assert_eq!(
            rerun(&["Uncensored", "C05"]).unwrap(),
            (Some("Uncensored".into()), Some("C05".into()), None, None)
        );
        assert_eq!(
            rerun(&["--level", "L3", "--model", "m"]).unwrap(),
            (None, None, Some(TaskLevel::L3), Some("m".into()))
        );
        // With --model, the one positional is the task.
        let (t, k, l, m) = rerun(&["--model", "X", "C05"]).unwrap();
        let req = rerun_request(t, k, l, m, false).unwrap();
        assert_eq!(
            (req.model_id.as_deref(), req.task.as_deref()),
            (Some("X"), Some("C05"))
        );
        let (t, k, l, m) = rerun(&["Uncensored"]).unwrap();
        assert!(
            rerun_request(t, k, l, m, false).is_err(),
            "no task and no level"
        );
        let (t, k, l, m) = rerun(&["a", "C05", "--model", "b"]).unwrap();
        assert!(rerun_request(t, k, l, m, false).is_err(), "two models");
    }

    #[test]
    fn rerun_report_lists_configs_and_totals() {
        let plan = ms_core::RerunConfigPlan {
            config_id: "c1".into(),
            model_id: "Qwen/Qwen3.6".into(),
            run_ids: vec!["r1".into(), "r2".into()],
            reopen_status: ms_core::types::ConfigStatus::PassedL2,
            reopen_stage: 3,
        };
        let dry = ms_core::RerunResponse {
            dry_run: true,
            configs: vec![plan.clone()],
        };
        assert_eq!(
            render_rerun(&dry),
            "Qwen/Qwen3.6 (c1): 2 run(s) -> passed_l2 at stage 3\n\
             Dry run: 2 run(s) on 1 config(s) would be re-run.\n"
        );
        let done = ms_core::RerunResponse {
            dry_run: false,
            configs: vec![plan],
        };
        assert!(render_rerun(&done).contains("Queued 2 run(s) on 1 config(s) to run again;"));
        let none = ms_core::RerunResponse {
            dry_run: false,
            configs: vec![],
        };
        assert_eq!(render_rerun(&none), "Nothing to re-run.\n");
    }

    #[test]
    fn notes_to_a_closed_pipe_do_not_stop_msc() {
        // eprintln! panics here, which killed msc between stopping the old daemon and
        // starting the new one (live 2026-12-11 20:06): no daemon was left running.
        note_to(&mut ClosedPipe, format_args!("msd stopped cleanly."));
        let mut buf = Vec::new();
        note_to(&mut buf, format_args!("pid={}", 7));
        assert_eq!(buf, b"pid=7\n");
    }

    fn status_with(phase: ms_core::types::ActivePhase) -> StatusResponse {
        serde_json::from_value(serde_json::json!({
            "daemon_running": true,
            "snapshot": {
                "daemon_pid": 1, "started_at_ms": 0, "last_activity_ms": 0,
                "idle_timeout_secs": 0, "paused": false,
                "phase": serde_json::to_value(phase).unwrap(),
            },
            "queue": {
                "resolving_models": 0, "queued_configs": 0, "active_configs": 1,
                "completed_configs": 0, "disqualified_configs": 0, "pruned_configs": 0,
                "skipped_configs": 0, "total_runs_completed": 0,
            },
            "champion": null,
            "active_run_id": null,
        }))
        .unwrap()
    }

    #[test]
    fn switch_notice_names_the_cancelled_run() {
        use ms_core::types::{ActivePhase, HardwareTarget};
        let st = status_with(ActivePhase::RunningSandbox {
            run_id: "r1".into(),
            config_id: "c1".into(),
            model_id: "Qwen3.6-35B-A3B".into(),
            device: HardwareTarget::GpuNvidia,
            task_id: "C04-rust-concurrent-mvcc-kv".into(),
            repeat_idx: 1,
            turn_idx: 40,
            live_decode_tok_s: None,
            elapsed_s: 720.0,
            timeout_s: 1200,
            charged_s: None,
            in_flight_tokens: None,
            in_flight_secs: None,
        });
        assert_eq!(
            describe_activity(&st).as_deref(),
            Some("run C04-rust-concurrent-mvcc-kv (repeat 1) on Qwen3.6-35B-A3B, 12 min in")
        );
        let idle = status_with(ActivePhase::Idle { idle_since_ms: 0 });
        assert_eq!(describe_activity(&idle), None);
    }

    fn health(draining: bool) -> HealthResponse {
        HealthResponse {
            ok: true,
            version: "x".into(),
            pid: 1,
            binary_stale: true,
            draining,
        }
    }

    #[test]
    fn switch_never_cancels_a_requested_drain() {
        use client::BinaryCheck;
        assert_eq!(
            switch_decision(&health(true), BinaryCheck::Replaced, false),
            SwitchDecision::Nothing
        );
        assert_eq!(
            switch_decision(&health(false), BinaryCheck::Replaced, false),
            SwitchDecision::Restart
        );
        assert_eq!(
            switch_decision(&health(false), BinaryCheck::Replaced, true),
            SwitchDecision::WarnOptedOut
        );
        assert_eq!(
            switch_decision(&health(false), BinaryCheck::Same, false),
            SwitchDecision::Nothing
        );
    }

    #[test]
    fn rerun_404_from_old_daemon_says_restart_it() {
        let msg = rerun_unsupported_hint(anyhow::anyhow!("msd error (404): ")).to_string();
        assert!(msg.contains("msc daemon restart"), "{msg}");
        let other = rerun_unsupported_hint(anyhow::anyhow!("msd error (400): no task matches"));
        assert!(other.to_string().contains("no task matches"));
    }

    #[test]
    fn drain_404_from_old_daemon_gets_actionable_hint() {
        let e = drain_unsupported_hint(anyhow::anyhow!("msd error (404): "));
        let msg = e.to_string();
        assert!(msg.contains("predates drained restarts"), "{msg}");
        assert!(msg.contains("msc control pause"), "{msg}");
        assert!(msg.contains("msc daemon restart --now"), "{msg}");
    }

    #[test]
    fn update_cli_parses_model_and_flags() {
        let parsed = Cli::try_parse_from([
            "msc",
            "update",
            "Uncensored",
            "--all",
            "--new-quants",
            "--dry-run",
        ])
        .unwrap();
        match parsed.cmd {
            Cmd::Update {
                model,
                all,
                new_quants,
                dry_run,
            } => {
                assert_eq!(model.as_deref(), Some("Uncensored"));
                assert!(all);
                assert!(new_quants);
                assert!(dry_run);
            }
            _ => panic!("expected Cmd::Update"),
        }
        let minimal = Cli::try_parse_from(["msc", "update"]).unwrap();
        match minimal.cmd {
            Cmd::Update {
                model,
                all,
                new_quants,
                dry_run,
            } => {
                assert!(model.is_none());
                assert!(!all);
                assert!(!new_quants);
                assert!(!dry_run);
            }
            _ => panic!("expected Cmd::Update"),
        }
    }

    #[test]
    fn update_report_renders_outcomes_and_dry_run() {
        let empty = ms_core::UpdateModelsResponse {
            dry_run: false,
            models_checked: 0,
            items: vec![],
        };
        assert_eq!(render_update(&empty), "No models to check.\n");

        let resp = ms_core::UpdateModelsResponse {
            dry_run: true,
            models_checked: 2,
            items: vec![
                ms_core::UpdateItem {
                    model_id: "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF".into(),
                    hf_repo: "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF".into(),
                    quant: "Q8_0".into(),
                    kind: ms_core::UpdateItemKind::Updated,
                    old_commit: Some("220263cd".into()),
                    new_commit: Some("dbc6fe05".into()),
                    configs_affected: 2,
                    runs_archived: 30,
                    deferred: true,
                    detail: None,
                },
                ms_core::UpdateItem {
                    model_id: "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF".into(),
                    hf_repo: "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF".into(),
                    quant: "AD-IQ3_S".into(),
                    kind: ms_core::UpdateItemKind::Added,
                    old_commit: None,
                    new_commit: Some("dbc6fe05".into()),
                    configs_affected: 1,
                    runs_archived: 0,
                    deferred: false,
                    detail: Some("gpu:nvidia @ 256K full-GPU".into()),
                },
                ms_core::UpdateItem {
                    model_id: "unsloth/Qwen4-35B-A3B-GGUF".into(),
                    hf_repo: "unsloth/Qwen4-35B-A3B-GGUF".into(),
                    quant: "UD-Q4_K_M".into(),
                    kind: ms_core::UpdateItemKind::Current,
                    old_commit: Some("3260a77d".into()),
                    new_commit: None,
                    configs_affected: 0,
                    runs_archived: 0,
                    deferred: false,
                    detail: None,
                },
            ],
        };
        let rendered = render_update(&resp);
        assert!(rendered.contains("Would upd"), "{rendered}");
        assert!(rendered.contains("220263cd->dbc6fe05"), "{rendered}");
        assert!(rendered.contains("after active run"), "{rendered}");
        assert!(rendered.contains("Would add"), "{rendered}");
        assert!(rendered.contains("AD-IQ3_S"), "{rendered}");
        assert!(
            rendered
                .contains("Dry run — checked 2 model(s): 1 would update, 1 would add, 1 current."),
            "{rendered}"
        );
    }

    #[test]
    fn update_404_from_old_daemon_says_restart_it() {
        let msg = update_unsupported_hint(anyhow::anyhow!("msd error (404): ")).to_string();
        assert!(msg.contains("msc daemon restart"), "{msg}");
        let other = update_unsupported_hint(anyhow::anyhow!("msd error (400): no model matches"));
        assert!(other.to_string().contains("no model matches"));
    }

    #[test]
    fn other_drain_errors_pass_through() {
        let e = drain_unsupported_hint(anyhow::anyhow!("msd error (500): boom"));
        assert_eq!(e.to_string(), "msd error (500): boom");
    }
}
