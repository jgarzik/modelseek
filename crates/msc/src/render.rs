use comfy_table::{Table, presets::UTF8_FULL_CONDENSED};
use ms_core::ipc::{
    HwResponse, InspectRunResponse, LeaderboardResponse, QuantCliffResponse, QueueResponse,
    StatusResponse,
};
use ms_core::scoring::ConfigScore;
use ms_core::types::{ActivePhase, DaemonEvent, LogEvent, RunRecord};
use serde::Serialize;

const GIB: f64 = (1024 * 1024 * 1024) as f64;

/// Format a context window size compactly (`1M`, `2M`, `384K`, `256K`, etc.).
pub fn format_ctx(tokens: u32) -> String {
    const MIB: u32 = 1024 * 1024;
    if tokens >= MIB && tokens.is_multiple_of(MIB) {
        format!("{}M", tokens / MIB)
    } else if tokens >= 1024 {
        format!("{}K", tokens / 1024)
    } else {
        tokens.to_string()
    }
}

/// Write `s` to `w`, returning `false` if the write fails (e.g. `BrokenPipe` when a
/// downstream reader like `head` closes stdout).
fn write_text_to(w: &mut impl std::io::Write, s: &str) -> bool {
    w.write_all(s.as_bytes()).is_ok()
}

/// Write `s` to stdout without panicking if stdout is a closed pipe (e.g. `msc inspect ... | head`).
/// Keeps Rust's `SIGPIPE = SIG_IGN` intact so a closed stderr pipe cannot kill daemon restarts.
pub fn write_stdout(s: &str) -> bool {
    let mut out = std::io::stdout().lock();
    write_text_to(&mut out, s)
}

/// Write `s` followed by a newline to stdout, returning `false` on a closed pipe.
pub fn writeln_stdout(s: &str) -> bool {
    let mut out = std::io::stdout().lock();
    write_text_to(&mut out, s) && write_text_to(&mut out, "\n")
}

macro_rules! outln {
    () => {{
        if !$crate::render::writeln_stdout("") {
            return;
        }
    }};
    ($($arg:tt)*) => {{
        if !$crate::render::writeln_stdout(&format!($($arg)*)) {
            return;
        }
    }};
}

#[derive(Debug, Clone, Serialize)]
pub struct WinnerSummary {
    pub champion: ConfigScore,
    pub pareto_other: Vec<ConfigScore>,
    pub hf_repo: Option<String>,
    pub filename: Option<String>,
    pub cached_path: Option<String>,
}

pub fn print_hw(resp: &HwResponse) {
    let p = &resp.profile;
    let ram_gib = p.ram_bytes as f64 / GIB;
    let data_free = p
        .data_root_free_bytes
        .map(|b| format!("{:.0} GiB free", b as f64 / GIB))
        .unwrap_or_else(|| "unknown".into());
    outln!(
        "Host: {} | CPU: {} ({}c) | RAM: {:.0} GiB | Data: {}",
        p.hostname,
        p.cpu_model,
        p.cpu_cores,
        ram_gib,
        data_free
    );
    if let Some(ref droot) = p.docker_root_dir {
        let dfree = p
            .docker_root_free_bytes
            .map(|b| format!("{:.1} GiB free", b as f64 / GIB))
            .unwrap_or_else(|| "unknown".into());
        outln!("DockerRootDir: {droot} ({dfree})");
    }
    for w in &resp.warnings {
        outln!("WARNING: {w}");
    }
    outln!("Targets:");
    for d in &p.devices {
        let status = if d.available {
            format!("ready: {}", d.backends.join(", "))
        } else {
            d.note.clone().unwrap_or_else(|| "unavailable".into())
        };
        let mem_gib = d.memory_bytes as f64 / GIB;
        outln!(
            "  {:<12} {:<42} ({:>5.1} GiB) [{}]",
            d.target.as_str(),
            d.name,
            mem_gib,
            status
        );
    }
}

pub fn format_phase(phase: &ActivePhase) -> String {
    match phase {
        ActivePhase::Idle { .. } => "idle".to_string(),
        ActivePhase::Paused { .. } => "paused".to_string(),
        ActivePhase::Downloading {
            filename,
            bytes_done,
            bytes_total,
            bytes_per_sec,
            ..
        } => {
            let pct = if *bytes_total > 0 {
                (*bytes_done as f64 / *bytes_total as f64) * 100.0
            } else {
                0.0
            };
            format!(
                "downloading {} {:.1}% ({:.2}/{:.2} GiB @ {:.1} MiB/s)",
                filename,
                pct,
                *bytes_done as f64 / GIB,
                *bytes_total as f64 / GIB,
                bytes_per_sec / (1024.0 * 1024.0)
            )
        }
        ActivePhase::VerifyingSha256 { filename, .. } => {
            format!("verifying sha256 ({filename})")
        }
        ActivePhase::LoadingModel {
            model_id,
            device,
            elapsed_s,
            ..
        } => format!("loading {model_id} on {device} ({elapsed_s:.0}s)"),
        ActivePhase::RunningSandbox {
            run_id,
            model_id,
            device,
            task_id,
            turn_idx,
            live_decode_tok_s,
            elapsed_s,
            timeout_s,
            charged_s,
            in_flight_tokens,
            in_flight_secs,
            ..
        } => {
            let tps = live_decode_tok_s
                .map(|v| format!("{v:.1} tok/s"))
                .unwrap_or_else(|| "-".into());
            let in_flight = match (in_flight_tokens, in_flight_secs) {
                (Some(toks), _) if *toks > 0 => {
                    let tok_label = if *toks >= 1_000 {
                        format!("{:.1}K", *toks as f64 / 1_000.0)
                    } else {
                        format!("{toks}")
                    };
                    format!(" (streaming {tok_label} tok)")
                }
                (Some(0), Some(secs)) if *secs >= 5.0 => format!(" (prefilling {secs:.0}s)"),
                _ => String::new(),
            };
            // Time against the limit is charged time; real time too when they differ.
            let clock = match charged_s {
                Some(c) if elapsed_s - c >= 10.0 => {
                    format!("[{c:.0}s/{timeout_s}s, {elapsed_s:.0}s real]")
                }
                Some(c) => format!("[{c:.0}s/{timeout_s}s]"),
                None => format!("[{elapsed_s:.0}s/{timeout_s}s]"),
            };
            format!(
                "running {task_id} ({model_id} @ {device}) run={run_id} turn={turn_idx}{in_flight} {tps} {clock}"
            )
        }
        ActivePhase::Evaluating {
            run_id,
            task_id,
            elapsed_s,
            ..
        } => format!("evaluating {task_id} (run={run_id}, {elapsed_s:.0}s)"),
        ActivePhase::TearingDown { config_id, device } => {
            format!("tearing down {config_id} on {device}")
        }
    }
}

pub fn print_status(st: &StatusResponse, winner: Option<&WinnerSummary>) {
    if st.daemon_running {
        if let Some(ref snap) = st.snapshot {
            outln!(
                "daemon: running (pid={}) | phase: {}",
                snap.daemon_pid,
                format_phase(&snap.phase)
            );
            let active_downloading_id = match &snap.phase {
                ActivePhase::Downloading { artifact_id, .. } => Some(artifact_id.as_str()),
                _ => None,
            };
            if let Some(ref pf) = snap.prefetch
                && active_downloading_id != Some(pf.artifact_id.as_str())
            {
                let pct = if pf.bytes_total > 0 {
                    (pf.bytes_done as f64 / pf.bytes_total as f64) * 100.0
                } else {
                    0.0
                };
                outln!(
                    "prefetch: {} {:.1}% ({:.2}/{:.2} GiB @ {:.1} MiB/s)",
                    pf.filename,
                    pct,
                    pf.bytes_done as f64 / GIB,
                    pf.bytes_total as f64 / GIB,
                    pf.bytes_per_sec / (1024.0 * 1024.0)
                );
            }
        }
    } else {
        outln!("daemon: stopped (idle)");
    }
    let q = &st.queue;
    outln!(
        "queue: resolving={} queued={} active={} completed={} disqualified={} pruned={} skipped={} | runs_done={}",
        q.resolving_models,
        q.queued_configs,
        q.active_configs,
        q.completed_configs,
        q.disqualified_configs,
        q.pruned_configs,
        q.skipped_configs,
        q.total_runs_completed
    );
    if q.disabled_device_configs > 0 {
        outln!(
            "       {} more on disabled devices (enabled_devices; not run or downloaded)",
            q.disabled_device_configs
        );
    }
    if let Some(ref c) = st.champion {
        outln!(
            "champion: {} {} {} | id={} | ctx={} | w-score={:.1}% | dec={:.1} t/s | pts/hr={:.1}",
            c.display_name,
            c.quantization,
            c.device,
            c.config_id,
            format_ctx(c.context_size),
            c.weighted_score_norm * 100.0,
            c.decode_tok_s,
            c.weighted_pts_per_hr
        );
        if let Some(w) = winner {
            if !w.pareto_other.is_empty() {
                let others: Vec<String> = w
                    .pareto_other
                    .iter()
                    .map(|p| {
                        format!(
                            "{} {} ({:.1}%, {:.1} t/s, id={})",
                            p.display_name,
                            p.quantization,
                            p.weighted_score_norm * 100.0,
                            p.decode_tok_s,
                            p.config_id
                        )
                    })
                    .collect();
                outln!("pareto: {}", others.join(" | "));
            }
            let queue_drained =
                q.resolving_models == 0 && q.queued_configs == 0 && q.active_configs == 0;
            if queue_drained {
                if let Some(ref p) = w.cached_path {
                    outln!("cached: {p}");
                }
                outln!("next: run `msc export > Dockerfile` to serve the winning model");
            }
        }
    }
}

pub fn print_winner(w: &WinnerSummary, format: &str) {
    if format == "json" {
        outln!("{}", serde_json::to_string_pretty(w).unwrap_or_default());
        return;
    }
    let c = &w.champion;
    let mem = c
        .peak_vram_gib
        .map(|v| format!("{v:.1} GiB VRAM"))
        .or_else(|| c.peak_ram_gib.map(|v| format!("{v:.1} GiB RAM")))
        .unwrap_or_else(|| "-".into());
    let mut stages = vec![format!("L1 {}/{}", c.l1_passed, c.l1_total)];
    if c.l2_attempted > 0 {
        stages.push(format!("L2 {}/{}", c.l2_passed, c.l2_total));
    }
    if c.l3_attempted > 0 {
        stages.push(format!("L3 {}/{}", c.l3_passed, c.l3_total));
    }
    outln!(
        "Winner (#1 ★): {} {} @ {} ({} ctx)",
        c.display_name,
        c.quantization,
        c.device,
        format_ctx(c.context_size)
    );
    outln!("  config: {}", c.config_id);
    outln!(
        "  score:  {:.1}%{} W-Score ({}) | dec {:.1} t/s | pre {:.0} t/s | {:.1} pts/hr | {}",
        c.weighted_score_norm * 100.0,
        if c.in_progress { "*" } else { "" },
        stages.join(", "),
        c.decode_tok_s,
        c.prefill_tok_s,
        c.weighted_pts_per_hr,
        mem
    );
    if let (Some(repo), Some(file)) = (&w.hf_repo, &w.filename) {
        if repo == "local" {
            outln!("  source: local ({file})");
        } else {
            outln!("  source: {repo} ({file})");
        }
    }
    if let Some(ref path) = w.cached_path {
        outln!("  cached: {path}");
    }
    if !w.pareto_other.is_empty() {
        outln!("Pareto frontier (also optimal):");
        for p in &w.pareto_other {
            outln!(
                "  ★ {} {} @ {} ({} ctx) | {:.1}% | {:.1} t/s | id={}",
                p.display_name,
                p.quantization,
                p.device,
                format_ctx(p.context_size),
                p.weighted_score_norm * 100.0,
                p.decode_tok_s,
                p.config_id
            );
        }
    }
    outln!("Next:");
    outln!("  msc export > Dockerfile                  # export #1 winner");
    if let Some(alt) = w.pareto_other.first() {
        outln!(
            "  msc export {} > Dockerfile   # export Pareto alt ({})",
            alt.config_id,
            alt.display_name
        );
    }
}

pub fn print_completion_banner(winner: Option<&WinnerSummary>) {
    outln!();
    outln!("=== Qualification Complete ===");
    match winner {
        Some(w) => print_winner(w, "text"),
        None => outln!(
            "All queued work finished, but no configurations passed the L1 gate. Run `msc leaderboard` to inspect results."
        ),
    }
}

pub fn print_queue(q: &QueueResponse, show_all: bool) {
    if q.models.is_empty() && q.configs.is_empty() {
        outln!("Queue is empty.");
        return;
    }
    if !q.models.is_empty() {
        outln!("Models:");
        for m in &q.models {
            if !show_all && matches!(m.status, ms_core::ModelStatus::Dropped) {
                continue;
            }
            let err = m
                .error_message
                .as_deref()
                .map(|e| format!(" | err={e}"))
                .unwrap_or_default();
            outln!(
                "  {:<42} prio={:<4} status={}{}",
                m.id,
                m.priority,
                m.status.as_str(),
                err
            );
        }
    }
    let mut t = Table::new();
    t.load_preset(UTF8_FULL_CONDENSED);
    t.set_header(vec![
        "CONFIG", "MODEL", "QUANT", "DEVICE", "CTX", "MODE", "STAGE", "STATUS", "REASON",
    ]);
    let mut rows = 0;
    for c in &q.configs {
        if !show_all && c.status.is_terminal() {
            continue;
        }
        rows += 1;
        t.add_row(vec![
            c.id.clone(),
            c.model_display_name
                .clone()
                .unwrap_or_else(|| c.model_id.clone()),
            c.quantization.clone().unwrap_or_else(|| "-".into()),
            c.device.to_string(),
            format_ctx(c.context_size),
            c.exec_mode.as_str().to_string(),
            c.stage.to_string(),
            c.status.as_str().to_string(),
            c.skip_or_fail_reason.clone().unwrap_or_default(),
        ]);
    }
    if rows > 0 {
        outln!("{t}");
    } else {
        outln!("No active/queued configs (pass --all to see completed/skipped/disqualified).");
    }
}

pub fn print_leaderboard(lb: &LeaderboardResponse, format: &str, show_ids: bool) {
    match format {
        "json" => {
            outln!("{}", serde_json::to_string_pretty(lb).unwrap_or_default());
            return;
        }
        "csv" => {
            outln!(
                "rank,pareto,config_id,model,quant,device,ctx,l1,l2,l3,w_score_pct,decode_tok_s,prefill_tok_s,pts_per_hr,mem_gib,qualified"
            );
            for (idx, s) in lb.qualified.iter().enumerate() {
                let mem = s.peak_vram_gib.or(s.peak_ram_gib).unwrap_or(0.0);
                outln!(
                    "{},{},{},{},{},{},{},{}/{},{}/{},{}/{},{:.2},{:.2},{:.1},{:.2},{:.2},true",
                    idx + 1,
                    s.is_pareto,
                    s.config_id,
                    s.display_name,
                    s.quantization,
                    s.device,
                    s.context_size,
                    s.l1_passed,
                    s.l1_total,
                    s.l2_passed,
                    s.l2_total,
                    s.l3_passed,
                    s.l3_total,
                    s.weighted_score_norm * 100.0,
                    s.decode_tok_s,
                    s.prefill_tok_s,
                    s.weighted_pts_per_hr,
                    mem
                );
            }
            for s in &lb.disqualified {
                let mem = s.peak_vram_gib.or(s.peak_ram_gib).unwrap_or(0.0);
                outln!(
                    "-,false,{},{},{},{},{},{}/{},{}/{},{}/{},{:.2},{:.2},{:.1},{:.2},{:.2},false",
                    s.config_id,
                    s.display_name,
                    s.quantization,
                    s.device,
                    s.context_size,
                    s.l1_passed,
                    s.l1_total,
                    s.l2_passed,
                    s.l2_total,
                    s.l3_passed,
                    s.l3_total,
                    s.weighted_score_norm * 100.0,
                    s.decode_tok_s,
                    s.prefill_tok_s,
                    s.weighted_pts_per_hr,
                    mem
                );
            }
            return;
        }
        "md" | "markdown" => {
            outln!(
                "| RANK | PARETO | CONFIG | CTX | L1 | L2 | L3 | W-SCORE | DEC t/s | PRE t/s | PTS/HR | MEM |"
            );
            outln!(
                "| ---: | :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
            );
            for (idx, s) in lb.qualified.iter().enumerate() {
                let star = if s.is_pareto { "★" } else { "" };
                let mem = s
                    .peak_vram_gib
                    .or(s.peak_ram_gib)
                    .map(|v| format!("{v:.1} GiB"))
                    .unwrap_or_else(|| "-".into());
                outln!(
                    "| {} | {} | {} {} {} | {} | {}/{} | {} | {} | {:.1}%{} | {:.1} | {:.0} | {:.1} | {} |",
                    idx + 1,
                    star,
                    s.display_name,
                    s.quantization,
                    s.device,
                    format_ctx(s.context_size),
                    s.l1_passed,
                    s.l1_total,
                    if s.l2_attempted > 0 {
                        format!("{}/{}", s.l2_passed, s.l2_total)
                    } else {
                        "---".into()
                    },
                    if s.l3_attempted > 0 {
                        format!("{}/{}", s.l3_passed, s.l3_total)
                    } else {
                        "---".into()
                    },
                    s.weighted_score_norm * 100.0,
                    if s.in_progress { "*" } else { "" },
                    s.decode_tok_s,
                    s.prefill_tok_s,
                    s.weighted_pts_per_hr,
                    mem
                );
            }
            return;
        }
        _ => {}
    }

    if lb.qualified.is_empty() && lb.disqualified.is_empty() {
        outln!("No scored runs yet.");
        return;
    }
    let mut t = Table::new();
    t.load_preset(UTF8_FULL_CONDENSED);
    let mut header = vec!["RANK", "PARETO"];
    if show_ids {
        header.push("ID");
    }
    header.extend([
        "CONFIG", "CTX", "L1", "L2", "L3", "W-SCORE", "DEC t/s", "PRE t/s", "PTS/HR", "MEM",
    ]);
    t.set_header(header);
    for (idx, s) in lb.qualified.iter().enumerate() {
        let star = if s.is_pareto { "★" } else { "" };
        let mem = s
            .peak_vram_gib
            .or(s.peak_ram_gib)
            .map(|v| format!("{v:.1}G"))
            .unwrap_or_else(|| "-".into());
        let w = format!(
            "{:.1}%{}",
            s.weighted_score_norm * 100.0,
            if s.in_progress { "*" } else { "" }
        );
        let mut row = vec![(idx + 1).to_string(), star.to_string()];
        if show_ids {
            row.push(s.config_id.clone());
        }
        row.extend([
            format!("{} {} {}", s.display_name, s.quantization, s.device),
            format_ctx(s.context_size),
            format!("{}/{}", s.l1_passed, s.l1_total),
            if s.l2_attempted > 0 {
                format!("{}/{}", s.l2_passed, s.l2_total)
            } else {
                "---".into()
            },
            if s.l3_attempted > 0 {
                format!("{}/{}", s.l3_passed, s.l3_total)
            } else {
                "---".into()
            },
            w,
            format!("{:.1}", s.decode_tok_s),
            format!("{:.0}", s.prefill_tok_s),
            format!("{:.1}", s.weighted_pts_per_hr),
            mem,
        ]);
        t.add_row(row);
    }
    outln!("{t}");
    if !lb.disqualified.is_empty() {
        outln!("--- DISQUALIFIED (Failed L1 Gate) ---");
        for s in &lb.disqualified {
            outln!(
                "  - {} {} {} | L1 {}/{} | dec {:.1} t/s | {}",
                s.display_name,
                s.quantization,
                s.device,
                s.l1_passed,
                s.l1_total,
                s.decode_tok_s,
                s.status.as_str()
            );
        }
    }
}

pub fn print_runs(runs: &[RunRecord]) {
    if runs.is_empty() {
        outln!("No runs found.");
        return;
    }
    let mut t = Table::new();
    t.load_preset(UTF8_FULL_CONDENSED);
    t.set_header(vec![
        "RUN_ID", "CONFIG", "TASK", "REP", "STATUS", "PASS", "WALL(s)", "DEC t/s", "TOOLS",
    ]);
    for r in runs {
        let tools = match (r.valid_tool_calls, r.malformed_tool_calls) {
            (Some(v), Some(m)) if m > 0 => format!("{v}/{m}bad"),
            (Some(v), _) => format!("{v}"),
            _ => "-".into(),
        };
        t.add_row(vec![
            r.id.clone(),
            r.config_id.clone(),
            r.task_id.clone(),
            r.repeat_idx.to_string(),
            r.status.as_str().to_string(),
            match r.passed {
                Some(true) => "PASS".into(),
                Some(false) => "FAIL".into(),
                None => "-".into(),
            },
            r.wall_secs
                .map(|v| format!("{v:.1}"))
                .unwrap_or_else(|| "-".into()),
            r.decode_tok_s
                .map(|v| format!("{v:.1}"))
                .unwrap_or_else(|| "-".into()),
            tools,
        ]);
    }
    outln!("{t}");
}

pub fn print_inspect(resp: &InspectRunResponse) {
    let _ = write_stdout(&format_inspect(resp));
}

pub fn format_inspect(resp: &InspectRunResponse) -> String {
    use std::collections::HashSet;
    use std::fmt::Write as _;

    let mut out = String::new();
    let r = &resp.run;
    let _ = writeln!(
        out,
        "Run: {} | Status: {} | Passed: {:?}",
        r.id,
        r.status.as_str(),
        r.passed
    );
    if let Some(ref c) = resp.config {
        let _ = writeln!(
            out,
            "Config: {} | {} {} @ {} | ctx={} | kv={} | backend={}",
            c.id,
            c.model_id,
            c.quantization.as_deref().unwrap_or("-"),
            c.device,
            c.context_size,
            c.runtime_params.kv_cache_type,
            c.backend
        );
    }
    if let Some(ref t) = resp.task {
        let _ = writeln!(
            out,
            "Task: {} ({}, weight={}, timeout={}s)",
            t.id, t.level, t.weight, t.timeout_secs
        );
    }
    let _ = writeln!(
        out,
        "Timing: wall={:.1}s | load={:.1}s | ttft_p50={:.0}ms | prefill={:.1} t/s | decode={:.1} t/s",
        r.wall_secs.unwrap_or(0.0),
        r.model_load_secs.unwrap_or(0.0),
        r.ttft_p50_ms.unwrap_or(0.0),
        r.prefill_tok_s.unwrap_or(0.0),
        r.decode_tok_s.unwrap_or(0.0)
    );
    let _ = writeln!(
        out,
        "Tokens: in={} out={} reason={} reqs={} | Tools: total={} valid={} malformed={} failed_edits={} loops={}",
        r.total_input_tokens.unwrap_or(0),
        r.total_output_tokens.unwrap_or(0),
        r.total_reason_tokens.unwrap_or(0),
        r.total_requests.unwrap_or(0),
        r.total_tool_calls.unwrap_or(0),
        r.valid_tool_calls.unwrap_or(0),
        r.malformed_tool_calls.unwrap_or(0),
        r.failed_edits.unwrap_or(0),
        r.repeated_cmd_loops.unwrap_or(0)
    );
    let _ = writeln!(
        out,
        "Eval: patch_apply={:?} compiled={:?} F2P={:?}/{:?} P2P={:?}/{:?} unrelated={:?}",
        r.patch_apply_ok,
        r.compiled,
        r.fail_to_pass_ok,
        r.fail_to_pass_total,
        r.pass_to_pass_ok,
        r.pass_to_pass_total,
        r.unrelated_files
    );

    let reasoning_only: HashSet<u32> = resp.ended_in_reasoning_turns.iter().copied().collect();
    if !resp.ended_in_reasoning_turns.is_empty() {
        let turn_list = resp
            .ended_in_reasoning_turns
            .iter()
            .map(|t| t.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        let _ = writeln!(
            out,
            "Warning: ended_in_reasoning on turn(s) {turn_list} (reasoning-only output; no text or tool calls)"
        );
    }

    if !resp.requests.is_empty() {
        let _ = writeln!(out, "\nLLM Turns:");
        let mut t = Table::new();
        t.load_preset(UTF8_FULL_CONDENSED);
        let show_note = !reasoning_only.is_empty();
        let mut hdr = vec![
            "#", "HTTP", "TTFT(ms)", "DUR(ms)", "IN", "OUT", "PRE t/s", "DEC t/s", "TOOLS", "BAD",
        ];
        if show_note {
            hdr.push("NOTE");
        }
        t.set_header(hdr);
        for q in &resp.requests {
            let mut row = vec![
                q.seq_idx.to_string(),
                q.http_status
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "-".into()),
                q.ttft_ms
                    .map(|v| format!("{v:.0}"))
                    .unwrap_or_else(|| "-".into()),
                q.duration_ms
                    .map(|v| format!("{v:.0}"))
                    .unwrap_or_else(|| "-".into()),
                q.prompt_tokens
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "-".into()),
                q.completion_tokens
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "-".into()),
                q.prefill_tok_s
                    .map(|v| format!("{v:.1}"))
                    .unwrap_or_else(|| "-".into()),
                q.decode_tok_s
                    .map(|v| format!("{v:.1}"))
                    .unwrap_or_else(|| "-".into()),
                q.tool_calls_count
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "0".into()),
                if q.malformed_tool_call {
                    "YES".into()
                } else {
                    "".into()
                },
            ];
            if show_note {
                row.push(if reasoning_only.contains(&q.seq_idx) {
                    "ended_in_reasoning".into()
                } else {
                    "".into()
                });
            }
            t.add_row(row);
        }
        let _ = writeln!(out, "{t}");
    }

    if let Some(ref diff) = resp.patch_diff
        && !diff.trim().is_empty()
    {
        let _ = writeln!(out, "\nPatch Diff ({} bytes):", diff.len());
        for line in diff.lines().take(60) {
            let _ = writeln!(out, "  {line}");
        }
    }
    if let Some(ref eval_log) = resp.eval_log_tail
        && !eval_log.trim().is_empty()
    {
        let _ = writeln!(out, "\nEvaluator Output (tail):");
        for line in eval_log.lines().take(40) {
            let _ = writeln!(out, "  {line}");
        }
    }
    out
}

pub fn print_quant_cliff(resp: &QuantCliffResponse) {
    if resp.reports.is_empty() {
        outln!("No matching quantization runs found.");
        return;
    }
    for rep in &resp.reports {
        outln!(
            "\n=== Quantization Cliff: {} @ {} ===",
            rep.model_id,
            rep.device
        );
        let mut t = Table::new();
        t.load_preset(UTF8_FULL_CONDENSED);
        t.set_header(vec![
            "QUANT",
            "L1",
            "W-SCORE",
            "ATTEMPTED",
            "TOOL_OK",
            "DEC t/s",
            "TOK/SUCC",
            "PTS/HR",
            "CLIFF",
        ]);
        for r in &rep.rows {
            t.add_row(vec![
                r.quantization.clone(),
                if r.l1_gate_passed {
                    "PASS".into()
                } else {
                    "FAIL".into()
                },
                format!("{:.1}%", r.weighted_score_norm * 100.0),
                format!("{:.1}%", r.attempted_weighted_pass_rate * 100.0),
                r.tool_call_validity_rate
                    .map(|v| format!("{:.1}%", v * 100.0))
                    .unwrap_or_else(|| "-".into()),
                format!("{:.1}", r.decode_tok_s),
                r.tokens_per_success
                    .map(|v| format!("{v:.0}"))
                    .unwrap_or_else(|| "-".into()),
                format!("{:.1}", r.weighted_pts_per_hr),
                r.cliff_flag.clone().unwrap_or_default(),
            ]);
        }
        outln!("{t}");
    }
}

pub fn print_log_event(ev: &LogEvent, raw: bool) -> bool {
    if raw {
        writeln_stdout(&serde_json::to_string(ev).unwrap_or_default())
    } else {
        writeln_stdout(&format!(
            "[{:>5} {:<9}] {}",
            ev.seq,
            ev.stream.as_str(),
            ev.text
        ))
    }
}

pub fn format_daemon_event(ev: &DaemonEvent) -> String {
    match ev {
        DaemonEvent::PhaseChanged { phase, .. } => {
            format!("[phase] {}", format_phase(phase))
        }
        DaemonEvent::ModelAdded {
            model_id,
            source_spec,
            ..
        } => {
            format!("[hopper] added {model_id} (spec={source_spec})")
        }
        DaemonEvent::ModelResolved {
            model_id,
            feasible_configs,
            skipped_configs,
            ..
        } => {
            format!(
                "[hopper] resolved {model_id}: {feasible_configs} feasible, {skipped_configs} skipped"
            )
        }
        DaemonEvent::RunStarted {
            run_id,
            config_id,
            task_id,
            repeat_idx,
            ..
        } => {
            format!("[run] START {run_id} config={config_id} task={task_id} rep={repeat_idx}")
        }
        DaemonEvent::TurnCompleted {
            run_id,
            turn_idx,
            ttft_ms,
            decode_tok_s,
            tool_calls,
            malformed,
            ..
        } => {
            format!(
                "[turn] {run_id} #{turn_idx} ttft={:.0}ms dec={:.1}t/s tools={tool_calls}{}",
                ttft_ms.unwrap_or(0.0),
                decode_tok_s.unwrap_or(0.0),
                if *malformed { " [MALFORMED]" } else { "" }
            )
        }
        DaemonEvent::RunFinished {
            run_id,
            config_id,
            task_id,
            status,
            passed,
            wall_secs,
            ..
        } => {
            let tag = if *passed { "PASS" } else { "FAIL" };
            format!(
                "[run] {tag:<4} {run_id} config={config_id} task={task_id} status={} wall={wall_secs:.1}s",
                status.as_str()
            )
        }
        DaemonEvent::ConfigTransition {
            config_id,
            status,
            reason,
            ..
        } => {
            let r = reason
                .as_deref()
                .map(|s| format!(" ({s})"))
                .unwrap_or_default();
            format!("[cfg] {config_id} -> {}{}", status.as_str(), r)
        }
    }
}

pub struct WatchFormatter {
    min_progress_interval_ms: i64,
    last_phase_key: Option<String>,
    last_emit_ts_ms: Option<i64>,
    last_progress_pct: Option<f64>,
}

impl WatchFormatter {
    pub fn new(min_progress_interval_secs: u64) -> Self {
        Self {
            min_progress_interval_ms: (min_progress_interval_secs as i64) * 1000,
            last_phase_key: None,
            last_emit_ts_ms: None,
            last_progress_pct: None,
        }
    }

    /// Seed dedup state from the initial SSE `snapshot` frame so the next progress tick
    /// does not immediately repeat the exact same phase line.
    pub fn record_snapshot(&mut self, ts_ms: i64, phase: &ActivePhase) {
        self.last_phase_key = Some(phase_key(phase));
        self.last_emit_ts_ms = Some(ts_ms);
        self.last_progress_pct = phase_progress_pct(phase);
    }

    pub fn format_event(&mut self, ev: &DaemonEvent) -> Option<String> {
        match ev {
            DaemonEvent::PhaseChanged { ts_ms, phase } => {
                let key = phase_key(phase);
                let pct = phase_progress_pct(phase);
                let same_key = self.last_phase_key.as_deref() == Some(key.as_str());

                if !same_key {
                    self.last_phase_key = Some(key);
                    self.last_emit_ts_ms = Some(*ts_ms);
                    self.last_progress_pct = pct;
                    return Some(format_daemon_event(ev));
                }

                // Suppress repeated identical-run sandbox phase updates (TurnCompleted covers turns)
                // and static phases (Idle/Paused/TearingDown).
                match phase {
                    ActivePhase::RunningSandbox { .. }
                    | ActivePhase::Idle { .. }
                    | ActivePhase::Paused { .. }
                    | ActivePhase::TearingDown { .. } => return None,
                    ActivePhase::Downloading {
                        bytes_done,
                        bytes_total,
                        ..
                    }
                    | ActivePhase::VerifyingSha256 {
                        bytes_done,
                        bytes_total,
                        ..
                    } => {
                        let elapsed = self.last_emit_ts_ms.map(|t| *ts_ms - t).unwrap_or(i64::MAX);
                        let pct_delta = match (pct, self.last_progress_pct) {
                            (Some(cur), Some(prev)) => (cur - prev).abs(),
                            _ => 100.0,
                        };
                        let finished = *bytes_total > 0 && *bytes_done >= *bytes_total;
                        let heartbeat_ms = (self.min_progress_interval_ms * 3).max(15_000);
                        let should_emit = finished
                            || (elapsed >= self.min_progress_interval_ms && pct_delta >= 1.0)
                            || elapsed >= heartbeat_ms;
                        if !should_emit {
                            return None;
                        }
                    }
                    ActivePhase::LoadingModel { .. } | ActivePhase::Evaluating { .. } => {
                        let elapsed = self.last_emit_ts_ms.map(|t| *ts_ms - t).unwrap_or(i64::MAX);
                        if elapsed < self.min_progress_interval_ms.max(10_000) {
                            return None;
                        }
                    }
                }

                self.last_emit_ts_ms = Some(*ts_ms);
                self.last_progress_pct = pct;
                Some(format_daemon_event(ev))
            }
            _ => Some(format_daemon_event(ev)),
        }
    }
}

fn phase_key(phase: &ActivePhase) -> String {
    match phase {
        ActivePhase::Idle { .. } => "idle".to_string(),
        ActivePhase::Paused { .. } => "paused".to_string(),
        ActivePhase::Downloading {
            artifact_id,
            filename,
            ..
        } => format!("dl:{artifact_id}:{filename}"),
        ActivePhase::VerifyingSha256 {
            artifact_id,
            filename,
            ..
        } => format!("sha:{artifact_id}:{filename}"),
        ActivePhase::LoadingModel { config_id, .. } => format!("load:{config_id}"),
        ActivePhase::RunningSandbox { run_id, .. } => format!("sand:{run_id}"),
        ActivePhase::Evaluating { run_id, .. } => format!("eval:{run_id}"),
        ActivePhase::TearingDown { config_id, .. } => format!("down:{config_id}"),
    }
}

fn phase_progress_pct(phase: &ActivePhase) -> Option<f64> {
    match phase {
        ActivePhase::Downloading {
            bytes_done,
            bytes_total,
            ..
        }
        | ActivePhase::VerifyingSha256 {
            bytes_done,
            bytes_total,
            ..
        } if *bytes_total > 0 => Some((*bytes_done as f64 / *bytes_total as f64) * 100.0),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ms_core::types::HardwareTarget;

    #[test]
    fn running_phase_shows_charged_time_against_the_limit() {
        let mut phase = ActivePhase::RunningSandbox {
            run_id: "r1".into(),
            config_id: "c1".into(),
            model_id: "m1".into(),
            device: HardwareTarget::GpuNvidia,
            task_id: "C01".into(),
            repeat_idx: 0,
            turn_idx: 9,
            live_decode_tok_s: Some(60.0),
            elapsed_s: 300.0,
            timeout_s: 1200,
            charged_s: Some(120.0),
            in_flight_tokens: None,
            in_flight_secs: None,
        };
        assert!(
            format_phase(&phase).ends_with("[120s/1200s, 300s real]"),
            "{}",
            format_phase(&phase)
        );
        // Charged close to real time: no second number.
        if let ActivePhase::RunningSandbox { charged_s, .. } = &mut phase {
            *charged_s = Some(297.0);
        }
        assert!(format_phase(&phase).ends_with("[297s/1200s]"));
        // A daemon without the normalized clock: real time, as before.
        if let ActivePhase::RunningSandbox { charged_s, .. } = &mut phase {
            *charged_s = None;
        }
        assert!(format_phase(&phase).ends_with("[300s/1200s]"));
    }

    #[test]
    fn running_phase_surfaces_in_flight_streaming_and_prefill_progress() {
        let mut phase = ActivePhase::RunningSandbox {
            run_id: "r1".into(),
            config_id: "c1".into(),
            model_id: "m1".into(),
            device: HardwareTarget::GpuNvidia,
            task_id: "C03".into(),
            repeat_idx: 0,
            turn_idx: 2,
            live_decode_tok_s: Some(69.0),
            elapsed_s: 2000.0,
            timeout_s: 1200,
            charged_s: Some(610.0),
            in_flight_tokens: Some(140_305),
            in_flight_secs: Some(1980.0),
        };
        let rendered = format_phase(&phase);
        assert!(
            rendered.contains("turn=2 (streaming 140.3K tok) 69.0 tok/s [610s/1200s, 2000s real]"),
            "{rendered}"
        );

        // Long prefill before first token arrives:
        if let ActivePhase::RunningSandbox {
            in_flight_tokens,
            in_flight_secs,
            ..
        } = &mut phase
        {
            *in_flight_tokens = Some(0);
            *in_flight_secs = Some(14.2);
        }
        let prefilling = format_phase(&phase);
        assert!(
            prefilling.contains("turn=2 (prefilling 14s)"),
            "{prefilling}"
        );

        // Backwards compatibility: older daemon JSON without in_flight_* fields deserializes cleanly.
        let legacy_json = serde_json::json!({
            "phase": "running_sandbox",
            "run_id": "r1",
            "config_id": "c1",
            "model_id": "m1",
            "device": "gpu:nvidia",
            "task_id": "C03",
            "repeat_idx": 0,
            "turn_idx": 2,
            "live_decode_tok_s": 70.0,
            "elapsed_s": 12.0,
            "timeout_s": 1200,
            "charged_s": 10.0
        });
        let decoded: ActivePhase = serde_json::from_value(legacy_json).unwrap();
        let legacy_rendered = format_phase(&decoded);
        assert!(
            legacy_rendered.contains("turn=2 70.0 tok/s [10s/1200s]"),
            "{legacy_rendered}"
        );
    }

    #[test]
    fn watch_throttles_redundant_progress_updates() {
        let mut wf = WatchFormatter::new(5);
        let total = 18_000_000_000_u64;

        // Reproduce 20 rapid download progress events (every 250ms over 5s, moving <0.2% total)
        let mut emitted = Vec::new();
        for i in 0..20 {
            let ev = DaemonEvent::PhaseChanged {
                ts_ms: 1_000 + i * 250,
                phase: ActivePhase::Downloading {
                    model_id: "Qwen/Qwen3-Coder-30B-A3B-Instruct".into(),
                    artifact_id: "art1".into(),
                    filename: "model.gguf".into(),
                    bytes_done: (i as u64) * 1_500_000,
                    bytes_total: total,
                    bytes_per_sec: 6_000_000.0,
                },
            };
            if let Some(line) = wf.format_event(&ev) {
                emitted.push(line);
            }
        }
        // Should emit the initial download line and suppress the 19 noisy 250ms ticks
        assert!(
            emitted.len() <= 2,
            "expected <= 2 lines for 5s of 0.2% download ticks, got {}",
            emitted.len()
        );

        // Once download advances >= 1% after >= 5s, it MUST emit an update
        let milestone = DaemonEvent::PhaseChanged {
            ts_ms: 10_000,
            phase: ActivePhase::Downloading {
                model_id: "Qwen/Qwen3-Coder-30B-A3B-Instruct".into(),
                artifact_id: "art1".into(),
                filename: "model.gguf".into(),
                bytes_done: 360_000_000, // 2.0%
                bytes_total: total,
                bytes_per_sec: 6_000_000.0,
            },
        };
        assert!(wf.format_event(&milestone).is_some());

        // Phase change into LoadingModel emits immediately
        let load = DaemonEvent::PhaseChanged {
            ts_ms: 10_500,
            phase: ActivePhase::LoadingModel {
                config_id: "c1".into(),
                model_id: "m1".into(),
                device: HardwareTarget::GpuNvidia,
                elapsed_s: 0.0,
            },
        };
        assert!(wf.format_event(&load).is_some());

        // Repeated RunningSandbox phase updates for the same run_id must not double-print alongside TurnCompleted
        let sand1 = DaemonEvent::PhaseChanged {
            ts_ms: 11_000,
            phase: ActivePhase::RunningSandbox {
                run_id: "run-1".into(),
                config_id: "c1".into(),
                model_id: "m1".into(),
                device: HardwareTarget::GpuNvidia,
                task_id: "A01".into(),
                repeat_idx: 0,
                turn_idx: 0,
                live_decode_tok_s: None,
                elapsed_s: 0.0,
                timeout_s: 300,
                charged_s: None,
                in_flight_tokens: None,
                in_flight_secs: None,
            },
        };
        let sand2 = DaemonEvent::PhaseChanged {
            ts_ms: 12_000,
            phase: ActivePhase::RunningSandbox {
                run_id: "run-1".into(),
                config_id: "c1".into(),
                model_id: "m1".into(),
                device: HardwareTarget::GpuNvidia,
                task_id: "A01".into(),
                repeat_idx: 0,
                turn_idx: 1,
                live_decode_tok_s: Some(95.0),
                elapsed_s: 1.0,
                timeout_s: 300,
                charged_s: None,
                in_flight_tokens: None,
                in_flight_secs: None,
            },
        };
        assert!(wf.format_event(&sand1).is_some());
        assert!(
            wf.format_event(&sand2).is_none(),
            "duplicate RunningSandbox phase update for same run should be suppressed"
        );
    }

    #[test]
    fn inspect_surfaces_ended_in_reasoning_warning_and_turn_note() {
        use ms_core::types::{LlmRequestRecord, RunRecord, RunStatus};
        let resp = InspectRunResponse {
            run: RunRecord {
                id: "run-c05".into(),
                config_id: "cfg1".into(),
                task_id: "C05-rust-bytecode-vm-gc".into(),
                repeat_idx: 0,
                opencode_version: "1".into(),
                opencode_sha256: "sha".into(),
                status: RunStatus::Completed,
                started_at: None,
                finished_at: None,
                wall_secs: Some(102.0),
                budget_policy: None,
                charged_secs: None,
                settings_stamp: None,
                settings_json: None,
                model_load_secs: Some(10.0),
                npu_compile_secs: None,
                ttft_p50_ms: Some(200.0),
                prefill_tok_s: Some(4000.0),
                decode_tok_s: Some(180.0),
                total_input_tokens: Some(25000),
                total_output_tokens: Some(14700),
                total_reason_tokens: Some(14200),
                total_requests: Some(3),
                total_tool_calls: Some(6),
                valid_tool_calls: Some(6),
                malformed_tool_calls: Some(0),
                failed_edits: Some(0),
                repeated_cmd_loops: Some(0),
                context_compactions: Some(0),
                peak_ram_gib: None,
                peak_vram_gib: None,
                peak_inf_rss_gib: None,
                swap_delta_bytes: None,
                energy_wh: None,
                patch_apply_ok: Some(false),
                compiled: None,
                fail_to_pass_ok: None,
                fail_to_pass_total: None,
                pass_to_pass_ok: None,
                pass_to_pass_total: None,
                unrelated_files: Some(0),
                passed: Some(false),
                inf_log_start_offset: None,
                inf_log_end_offset: None,
                logs_compressed: false,
                artifact_bytes: None,
                artifact_dir: None,
            },
            config: None,
            task: None,
            requests: vec![
                LlmRequestRecord {
                    id: 1,
                    run_id: "run-c05".into(),
                    seq_idx: 0,
                    started_at_ms: 0,
                    ttft_ms: Some(200.0),
                    duration_ms: Some(500.0),
                    http_status: Some(200),
                    prompt_tokens: Some(7000),
                    completion_tokens: Some(60),
                    reasoning_tokens: None,
                    prefill_tok_s: Some(4000.0),
                    decode_tok_s: Some(180.0),
                    tool_calls_count: Some(1),
                    malformed_tool_call: false,
                },
                LlmRequestRecord {
                    id: 2,
                    run_id: "run-c05".into(),
                    seq_idx: 2,
                    started_at_ms: 1000,
                    ttft_ms: Some(250.0),
                    duration_ms: Some(97000.0),
                    http_status: Some(200),
                    prompt_tokens: Some(9500),
                    completion_tokens: Some(14500),
                    reasoning_tokens: Some(14200),
                    prefill_tok_s: Some(6000.0),
                    decode_tok_s: Some(150.0),
                    tool_calls_count: Some(0),
                    malformed_tool_call: false,
                },
            ],
            patch_diff: None,
            eval_log_tail: None,
            ended_in_reasoning_turns: vec![2],
        };
        let rendered = format_inspect(&resp);
        assert!(
            rendered.contains("Warning: ended_in_reasoning on turn(s) 2"),
            "{rendered}"
        );
        assert!(rendered.contains("NOTE"), "{rendered}");
        assert!(rendered.contains("ended_in_reasoning"), "{rendered}");

        // Without reasoning-only turns, no warning or extra NOTE column is added.
        let mut clean = resp;
        clean.ended_in_reasoning_turns.clear();
        let clean_rendered = format_inspect(&clean);
        assert!(
            !clean_rendered.contains("ended_in_reasoning"),
            "{clean_rendered}"
        );
        assert!(!clean_rendered.contains("NOTE"), "{clean_rendered}");
    }

    #[test]
    fn stdout_helpers_stop_cleanly_on_broken_pipe() {
        struct ClosedPipe;
        impl std::io::Write for ClosedPipe {
            fn write(&mut self, _buf: &[u8]) -> std::io::Result<usize> {
                Err(std::io::Error::new(
                    std::io::ErrorKind::BrokenPipe,
                    "broken pipe",
                ))
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        assert!(!write_text_to(&mut ClosedPipe, "hello\n"));
        let mut buf = Vec::new();
        assert!(write_text_to(&mut buf, "hello\n"));
        assert_eq!(buf, b"hello\n");
    }

    #[test]
    fn format_ctx_renders_k_and_m_cleanly() {
        assert_eq!(format_ctx(262_144), "256K");
        assert_eq!(format_ctx(393_216), "384K");
        assert_eq!(format_ctx(1_048_576), "1M");
        assert_eq!(format_ctx(2_097_152), "2M");
        assert_eq!(format_ctx(1_572_864), "1536K");
    }
}
