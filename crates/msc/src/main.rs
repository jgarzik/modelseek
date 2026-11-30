mod client;
mod render;

use anyhow::{Result, bail};
use clap::{Parser, Subcommand};
use client::MscClient;
use comfy_table::{Table, presets::UTF8_FULL_CONDENSED};
use ms_core::config::MsConfig;
use ms_core::db_ro;
use ms_core::ipc::{
    AddModelsRequest, AddModelsResponse, AddSuiteRequest, GcRequest, GcResponse, HwResponse,
    InspectRunResponse, LeaderboardResponse, PatchModelRequest, QuantCliffResponse, QueueResponse,
    RunControlRequest, RunsQuery, StatusResponse, SuitesResponse, ValidateSuitesRequest,
    ValidateSuitesResponse,
};
use ms_core::log_io::{read_run_log_events, read_text_plain_or_zst};
use ms_core::scoring::{SortMode, build_quant_cliff_reports, score_configs};
use ms_core::types::{
    DaemonEvent, ExecMode, HardwareTarget, LiveSnapshot, LogEvent, LogStream, TaskLevel,
};
use std::str::FromStr;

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
    /// Reclaim cached model weights and old raw run traces
    Gc {
        /// Reclaim unreferenced cached model weights
        #[arg(long)]
        models: bool,
        /// Also delete pinned champion model weights if unreferenced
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
    Status,
    Stop,
    Logs {
        #[arg(long, default_value_t = 80)]
        tail: usize,
    },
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
            if client.is_daemon_running().await {
                let st: StatusResponse = client.get_json("/v1/status").await?;
                render::print_status(&st);
            } else {
                let st = offline_status(&cfg)?;
                render::print_status(&st);
            }
        }
        Cmd::Watch { interval } => {
            client.ensure_daemon().await?;
            println!("Watching msd live events (Ctrl+C to detach)...");
            let mut fmt = render::WatchFormatter::new(interval);
            client
                .stream_sse("/v1/events", |ev_name, data| {
                    if ev_name == "snapshot" {
                        if let Ok(snap) = serde_json::from_str::<LiveSnapshot>(data) {
                            fmt.record_snapshot(snap.last_activity_ms, &snap.phase);
                            println!(
                                "[snapshot] pid={} phase={}",
                                snap.daemon_pid,
                                render::format_phase(&snap.phase)
                            );
                        }
                    } else if let Ok(dev) = serde_json::from_str::<DaemonEvent>(data)
                        && let Some(line) = fmt.format_event(&dev) {
                            println!("{line}");
                        }
                    true
                })
                .await?;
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
                    disqualified: if show_disqualified { disqualified } else { vec![] },
                }
            } else {
                LeaderboardResponse {
                    total_suite_weight: 0,
                    qualified: vec![],
                    disqualified: vec![],
                }
            };
            render::print_leaderboard(&lb, &format);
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
                client.get_json(&format!("/v1/runs/{run_id}")).await?
            } else {
                let conn = db_ro::open_readonly(&cfg.db_path())?;
                let Some(run) = db_ro::get_run(&conn, &run_id)? else {
                    bail!("run '{run_id}' not found");
                };
                let config = db_ro::get_config(&conn, &run.config_id)?;
                let task = db_ro::get_task(&conn, &run.task_id)?;
                let requests = db_ro::list_llm_requests(&conn, &run.id)?;
                let patch_diff = run
                    .artifact_dir
                    .as_deref()
                    .and_then(|d| std::fs::read_to_string(std::path::Path::new(d).join("patch.diff")).ok());
                let eval_log_tail = run
                    .artifact_dir
                    .as_deref()
                    .and_then(|d| {
                        read_text_plain_or_zst(&std::path::Path::new(d).join("eval.log"), Some(80))
                            .ok()
                    })
                    .flatten();
                InspectRunResponse {
                    run,
                    config,
                    task,
                    requests,
                    patch_diff,
                    eval_log_tail,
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
                    println!("{}", val["log"].as_str().unwrap_or(""));
                } else {
                    let log_path = cfg.configs_dir().join(&cid).join("inference.log");
                    let text = read_text_plain_or_zst(&log_path, tail)?.unwrap_or_default();
                    println!("{text}");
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
                        if let Ok(ev) = serde_json::from_str::<LogEvent>(data) {
                            render::print_log_event(&ev, raw);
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
                    render::print_log_event(ev, raw);
                }
            } else {
                let sf = if stream == "all" {
                    None
                } else {
                    Some(LogStream::from_str(&stream).map_err(|e| anyhow::anyhow!(e))?)
                };
                let events = read_run_log_events(&cfg.runs_dir().join(&target_run), sf, None, tail)?;
                for ev in &events {
                    render::print_log_event(ev, raw);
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
                    let (_, mut qual, disq) =
                        score_configs(&cfgs, &tasks, &runs, cfg.l1_min_pass_rate, SortMode::Accuracy);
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
                } else {
                    println!("daemon: stopped (idle)");
                }
            }
            DaemonCmd::Stop => {
                if client.is_daemon_running().await {
                    let _: serde_json::Value = client.post_empty("/v1/daemon/stop").await?;
                    // Wait until msd cleanly tears down containers and removes its socket
                    for _ in 0..150 {
                        if !client.is_daemon_running().await {
                            println!("msd stopped cleanly.");
                            return Ok(());
                        }
                        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
                    }
                    println!("msd shutdown requested (still tearing down in background).");
                } else {
                    println!("daemon: already stopped.");
                }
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
            },
            champion: None,
            active_run_id: None,
        });
    }
    let conn = db_ro::open_readonly(&cfg.db_path())?;
    let queue = db_ro::queue_counts(&conn)?;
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
    let (_, qualified, _) = score_configs(&cfgs, &tasks, &runs, cfg.l1_min_pass_rate, SortMode::Accuracy);
    Ok(StatusResponse {
        daemon_running: false,
        snapshot: None,
        queue,
        champion: qualified.into_iter().next(),
        active_run_id: None,
    })
}
