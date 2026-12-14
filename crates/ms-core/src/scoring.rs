use crate::types::{ConfigRecord, ConfigStatus, HardwareTarget, RunRecord, TaskLevel, TaskRecord};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::HashMap;
use std::str::FromStr;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SortMode {
    Accuracy,
    Productivity,
    Speed,
}

impl FromStr for SortMode {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "accuracy" => Ok(Self::Accuracy),
            "productivity" => Ok(Self::Productivity),
            "speed" => Ok(Self::Speed),
            other => Err(format!("unknown sort mode '{other}'")),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConfigScore {
    pub config_id: String,
    pub model_id: String,
    pub display_name: String,
    pub quantization: String,
    pub device: HardwareTarget,
    pub backend: String,
    pub context_size: u32,
    pub status: ConfigStatus,
    pub in_progress: bool,

    pub l1_gate_passed: bool,
    pub l1_passed: u32,
    pub l1_attempted: u32,
    pub l1_total: u32,
    pub l2_passed: u32,
    pub l2_attempted: u32,
    pub l2_total: u32,
    pub l3_passed: u32,
    pub l3_attempted: u32,
    pub l3_total: u32,
    pub l3_pass_rate: f64,

    pub weighted_score_norm: f64,
    pub attempted_weighted_pass_rate: f64,
    pub weighted_pts_per_hr: f64,
    pub decode_tok_s: f64,
    pub prefill_tok_s: f64,
    pub ttft_p50_ms: Option<f64>,
    pub tool_call_validity_rate: Option<f64>,
    pub tokens_per_success: Option<f64>,
    pub wh_per_success: Option<f64>,
    pub peak_vram_gib: Option<f64>,
    pub peak_ram_gib: Option<f64>,
    pub total_wall_secs: f64,

    pub is_pareto: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantCliffRow {
    pub quantization: String,
    pub config_id: String,
    pub weighted_score_norm: f64,
    pub attempted_weighted_pass_rate: f64,
    pub l1_gate_passed: bool,
    pub tool_call_validity_rate: Option<f64>,
    pub decode_tok_s: f64,
    pub tokens_per_success: Option<f64>,
    pub weighted_pts_per_hr: f64,
    pub cliff_flag: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantCliffReport {
    pub model_id: String,
    pub device: HardwareTarget,
    pub rows: Vec<QuantCliffRow>,
}

pub fn median(mut vals: Vec<f64>) -> Option<f64> {
    vals.retain(|v| v.is_finite());
    if vals.is_empty() {
        return None;
    }
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(Ordering::Equal));
    let mid = vals.len() / 2;
    if vals.len() % 2 == 1 {
        Some(vals[mid])
    } else {
        Some((vals[mid - 1] + vals[mid]) / 2.0)
    }
}

pub fn score_configs(
    configs: &[ConfigRecord],
    tasks: &[TaskRecord],
    runs: &[RunRecord],
    l1_min_pass_rate: f64,
    sort_mode: SortMode,
) -> (u32, Vec<ConfigScore>, Vec<ConfigScore>) {
    let task_map: HashMap<&str, &TaskRecord> = tasks.iter().map(|t| (t.id.as_str(), t)).collect();
    let total_suite_weight: u32 = tasks.iter().map(|t| t.weight).sum();
    let l1_total = tasks.iter().filter(|t| t.level == TaskLevel::L1).count() as u32;
    let l2_total = tasks.iter().filter(|t| t.level == TaskLevel::L2).count() as u32;
    let l3_total = tasks.iter().filter(|t| t.level == TaskLevel::L3).count() as u32;

    let mut runs_by_cfg: HashMap<&str, Vec<&RunRecord>> = HashMap::new();
    for r in runs {
        if r.status.is_scored() {
            runs_by_cfg.entry(r.config_id.as_str()).or_default().push(r);
        }
    }

    let mut qualified = Vec::new();
    let mut disqualified = Vec::new();

    for cfg in configs {
        let cfg_runs = runs_by_cfg
            .get(cfg.id.as_str())
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        if cfg_runs.is_empty() && cfg.status != ConfigStatus::Disqualified {
            continue;
        }

        // Group finished runs by task_id for mean pass rate per task
        let mut by_task: HashMap<&str, Vec<&RunRecord>> = HashMap::new();
        for r in cfg_runs {
            by_task.entry(r.task_id.as_str()).or_default().push(r);
        }

        let mut weighted_passed_sum = 0.0_f64;
        let mut attempted_weight_sum = 0_u32;
        let mut l1_attempted = 0_u32;
        let mut l1_passed_tasks = 0_u32;
        let mut l1_pass_fraction_sum = 0.0_f64;
        let mut l1_failed_runs = 0_u32;
        let mut l2_attempted = 0_u32;
        let mut l2_passed_tasks = 0_u32;
        let mut l3_attempted = 0_u32;
        let mut l3_passed_tasks = 0_u32;
        let mut l3_pass_fraction_sum = 0.0_f64;

        for (task_id, truns) in &by_task {
            let Some(task) = task_map.get(task_id) else {
                continue;
            };
            let n = truns.len() as f64;
            let passed_n = truns.iter().filter(|r| r.passed == Some(true)).count() as f64;
            let mean_pass = if n > 0.0 { passed_n / n } else { 0.0 };

            weighted_passed_sum += (task.weight as f64) * mean_pass;
            attempted_weight_sum += task.weight;

            match task.level {
                TaskLevel::L1 => {
                    l1_attempted += 1;
                    l1_pass_fraction_sum += mean_pass;
                    if mean_pass >= 0.5 {
                        l1_passed_tasks += 1;
                    }
                    l1_failed_runs +=
                        truns.iter().filter(|r| r.passed != Some(true)).count() as u32;
                }
                TaskLevel::L2 => {
                    l2_attempted += 1;
                    if mean_pass >= 0.5 {
                        l2_passed_tasks += 1;
                    }
                }
                TaskLevel::L3 => {
                    l3_attempted += 1;
                    l3_pass_fraction_sum += mean_pass;
                    if mean_pass >= 0.5 {
                        l3_passed_tasks += 1;
                    }
                }
            }
        }

        // Raw run-level denominators (include failed & timed-out runs)
        let mut total_wall_secs = 0.0_f64;
        let mut weighted_run_successes = 0.0_f64;
        let mut total_success_runs = 0_u64;
        let mut total_output_tokens = 0_u64;
        let mut total_energy_wh = 0.0_f64;
        let mut has_energy = false;
        let mut total_tools = 0_u64;
        let mut valid_tools = 0_u64;
        let mut decode_samples = Vec::new();
        let mut prefill_samples = Vec::new();
        let mut ttft_samples = Vec::new();
        let mut peak_vram: Option<f64> = None;
        let mut peak_ram: Option<f64> = None;

        for r in cfg_runs {
            if let Some(w) = r.wall_secs
                && w > 0.0
            {
                total_wall_secs += w;
            }
            if r.passed == Some(true) {
                total_success_runs += 1;
                if let Some(task) = task_map.get(r.task_id.as_str()) {
                    weighted_run_successes += task.weight as f64;
                }
            }
            if let Some(toks) = r.total_output_tokens {
                total_output_tokens += toks;
            }
            if let Some(e) = r.energy_wh {
                total_energy_wh += e;
                has_energy = true;
            }
            if let Some(tt) = r.total_tool_calls {
                total_tools += tt;
            }
            if let Some(vt) = r.valid_tool_calls {
                valid_tools += vt;
            }
            if let Some(d) = r.decode_tok_s {
                decode_samples.push(d);
            }
            if let Some(p) = r.prefill_tok_s {
                prefill_samples.push(p);
            }
            if let Some(t) = r.ttft_p50_ms {
                ttft_samples.push(t);
            }
            if let Some(v) = r.peak_vram_gib {
                peak_vram = Some(peak_vram.map_or(v, |cur| cur.max(v)));
            }
            if let Some(m) = r.peak_ram_gib {
                peak_ram = Some(peak_ram.map_or(m, |cur| cur.max(m)));
            }
        }

        let weighted_score_norm = if total_suite_weight > 0 {
            weighted_passed_sum / (total_suite_weight as f64)
        } else {
            0.0
        };
        let attempted_weighted_pass_rate = if attempted_weight_sum > 0 {
            weighted_passed_sum / (attempted_weight_sum as f64)
        } else {
            0.0
        };
        let weighted_pts_per_hr = if total_wall_secs > 0.0 {
            3600.0 * weighted_run_successes / total_wall_secs
        } else {
            0.0
        };
        let l3_pass_rate = if l3_total > 0 {
            l3_pass_fraction_sum / (l3_total as f64)
        } else {
            0.0
        };

        let l1_pass_rate = if l1_attempted > 0 {
            l1_pass_fraction_sum / (l1_attempted as f64)
        } else {
            0.0
        };
        let l1_gate_passed = cfg.status != ConfigStatus::Disqualified
            && l1_failed_runs < 2
            && (l1_attempted < l1_total || l1_pass_rate >= l1_min_pass_rate);

        let in_progress = !cfg.status.is_terminal();

        let score = ConfigScore {
            config_id: cfg.id.clone(),
            model_id: cfg.model_id.clone(),
            display_name: cfg
                .model_display_name
                .clone()
                .unwrap_or_else(|| cfg.model_id.clone()),
            quantization: cfg
                .quantization
                .clone()
                .unwrap_or_else(|| "unknown".to_string()),
            device: cfg.device,
            backend: cfg.backend.clone(),
            context_size: cfg.context_size,
            status: cfg.status,
            in_progress,

            l1_gate_passed,
            l1_passed: l1_passed_tasks,
            l1_attempted,
            l1_total,
            l2_passed: l2_passed_tasks,
            l2_attempted,
            l2_total,
            l3_passed: l3_passed_tasks,
            l3_attempted,
            l3_total,
            l3_pass_rate,

            weighted_score_norm,
            attempted_weighted_pass_rate,
            weighted_pts_per_hr,
            decode_tok_s: median(decode_samples).unwrap_or(0.0),
            prefill_tok_s: median(prefill_samples).unwrap_or(0.0),
            ttft_p50_ms: median(ttft_samples),
            tool_call_validity_rate: if total_tools > 0 {
                Some(valid_tools as f64 / total_tools as f64)
            } else {
                None
            },
            tokens_per_success: if total_success_runs > 0 {
                Some(total_output_tokens as f64 / total_success_runs as f64)
            } else {
                None
            },
            wh_per_success: if has_energy && total_success_runs > 0 {
                Some(total_energy_wh / total_success_runs as f64)
            } else {
                None
            },
            peak_vram_gib: peak_vram,
            peak_ram_gib: peak_ram,
            total_wall_secs,
            is_pareto: false,
        };

        if l1_gate_passed {
            qualified.push(score);
        } else {
            disqualified.push(score);
        }
    }

    // Mark Pareto frontier among qualified configs on (weighted_score_norm, decode_tok_s)
    for i in 0..qualified.len() {
        let a = &qualified[i];
        let dominated = qualified.iter().enumerate().any(|(j, b)| {
            if i == j {
                return false;
            }
            let ge_acc = b.weighted_score_norm >= a.weighted_score_norm - 1e-9;
            let ge_spd = b.decode_tok_s >= a.decode_tok_s - 1e-9;
            let strict = b.weighted_score_norm > a.weighted_score_norm + 1e-9
                || b.decode_tok_s > a.decode_tok_s + 1e-9;
            ge_acc && ge_spd && strict
        });
        qualified[i].is_pareto = !dominated;
    }

    let cmp_desc = |a: f64, b: f64| b.partial_cmp(&a).unwrap_or(Ordering::Equal);
    let sorter = |a: &ConfigScore, b: &ConfigScore| match sort_mode {
        SortMode::Accuracy => cmp_desc(a.weighted_score_norm, b.weighted_score_norm)
            .then_with(|| cmp_desc(a.l3_pass_rate, b.l3_pass_rate))
            .then_with(|| cmp_desc(a.decode_tok_s, b.decode_tok_s))
            .then_with(|| a.config_id.cmp(&b.config_id)),
        SortMode::Productivity => cmp_desc(a.weighted_pts_per_hr, b.weighted_pts_per_hr)
            .then_with(|| cmp_desc(a.weighted_score_norm, b.weighted_score_norm))
            .then_with(|| cmp_desc(a.decode_tok_s, b.decode_tok_s))
            .then_with(|| a.config_id.cmp(&b.config_id)),
        SortMode::Speed => cmp_desc(a.decode_tok_s, b.decode_tok_s)
            .then_with(|| cmp_desc(a.weighted_score_norm, b.weighted_score_norm))
            .then_with(|| a.config_id.cmp(&b.config_id)),
    };

    qualified.sort_by(sorter);
    disqualified.sort_by(sorter);

    (total_suite_weight, qualified, disqualified)
}

pub fn quant_rank(q: &str) -> u32 {
    let u = q.to_ascii_uppercase();
    match u.as_str() {
        "F32" => 320,
        "BF16" | "F16" => 160,
        "FP8" => 88,
        "UD-Q8_K_XL" => 84,
        "Q8_0" => 82,
        "UD-Q8_K_L" => 80,
        "UD-Q6_K_XL" => 68,
        "Q6_K_L" => 67,
        "Q6_K" | "UD-Q6_K" => 66,
        "UD-Q6_K_L" => 65,
        "UD-Q6_K_M" => 64,
        "UD-Q5_K_XL" => 58,
        "Q5_K_L" => 57,
        "Q5_K_M" | "UD-Q5_K_M" => 56,
        "Q5_K_S" | "UD-Q5_K_S" => 54,
        "Q5_1" | "Q5_0" => 52,
        "UD-Q4_K_XL" => 48,
        "Q4_K_L" => 47,
        "Q4_K_M" | "UD-Q4_K_M" | "Q4_K" => 46,
        "Q4_1" => 45,
        "Q4_K_S" | "UD-Q4_K_S" | "NVFP4" => 44,
        "Q4_0" => 43,
        "MXFP4_MOE" | "MXFP4" => 42,
        "UD-IQ4_NL" | "IQ4_NL" => 41,
        "UD-IQ4_XS" | "IQ4_XS" => 40,
        "UD-Q3_K_XL" | "Q3_K_XL" => 36,
        "Q3_K_L" => 35,
        "Q3_K_M" | "UD-Q3_K_M" => 34,
        "Q3_K_S" | "UD-Q3_K_S" => 32,
        "UD-IQ3_S" | "IQ3_S" => 31,
        "UD-IQ3_M" | "IQ3_M" => 30,
        "UD-IQ3_XS" | "IQ3_XS" => 29,
        "UD-IQ3_XXS" | "IQ3_XXS" => 28,
        "UD-Q2_K_XL" => 24,
        "Q2_K_L" => 23,
        "Q2_K" => 22,
        "Q2_K_S" | "UD-Q2_0" | "Q2_0" => 21,
        "UD-IQ2_M" | "IQ2_M" | "UD-IQ2_S" | "IQ2_S" => 20,
        "UD-IQ2_XS" | "IQ2_XS" => 19,
        "UD-IQ2_XXS" | "IQ2_XXS" => 18,
        "UD-IQ1_M" | "IQ1_M" => 14,
        "UD-IQ1_S" | "IQ1_S" => 12,
        "Q1_0" => 10,
        _ => {
            if u.contains("F16") || u.contains("BF16") {
                160
            } else if u.contains("FP8") {
                88
            } else if u.contains("Q8") {
                80
            } else if u.contains("Q6") {
                64
            } else if u.contains("Q5") {
                54
            } else if u.contains("Q4") {
                44
            } else if u.contains("IQ4") {
                40
            } else if u.contains("Q3") || u.contains("IQ3") {
                30
            } else if u.contains("Q2") || u.contains("IQ2") {
                20
            } else if u.contains("Q1") || u.contains("IQ1") {
                10
            } else {
                0
            }
        }
    }
}

pub fn build_quant_cliff_reports(
    model_query: &str,
    all_scores: &[ConfigScore],
) -> Vec<QuantCliffReport> {
    let q_lower = model_query.to_ascii_lowercase();
    let mut by_group: HashMap<(String, HardwareTarget), Vec<&ConfigScore>> = HashMap::new();
    for s in all_scores {
        if s.model_id.to_ascii_lowercase().contains(&q_lower)
            || s.display_name.to_ascii_lowercase().contains(&q_lower)
        {
            by_group
                .entry((s.model_id.clone(), s.device))
                .or_default()
                .push(s);
        }
    }

    let mut reports = Vec::new();
    for ((model_id, device), mut group) in by_group {
        // Order from highest precision down to lowest precision so cliff detection walks downward
        group.sort_by_key(|a| std::cmp::Reverse(quant_rank(&a.quantization)));
        let mut rows = Vec::new();
        let mut prev_best_acc: Option<f64> = None;
        let mut prev_best_tps: Option<f64> = None;
        let mut prev_best_tool: Option<f64> = None;

        for s in group {
            let mut flags = Vec::new();
            if !s.l1_gate_passed {
                flags.push("L1_FAIL");
            }
            if let Some(best_acc) = prev_best_acc
                && best_acc - s.weighted_score_norm >= 0.15
            {
                flags.push("ACC_CLIFF");
            }
            if let (Some(best_tool), Some(cur_tool)) = (prev_best_tool, s.tool_call_validity_rate)
                && best_tool - cur_tool >= 0.10
            {
                flags.push("TOOL_CLIFF");
            }
            if let (Some(best_tps), Some(cur_tps)) = (prev_best_tps, s.tokens_per_success)
                && cur_tps >= best_tps * 1.35
            {
                flags.push("TOKEN_BLOAT");
            }

            prev_best_acc =
                Some(prev_best_acc.map_or(s.weighted_score_norm, |v| v.max(s.weighted_score_norm)));
            if let Some(cur_tool) = s.tool_call_validity_rate {
                prev_best_tool = Some(prev_best_tool.map_or(cur_tool, |v| v.max(cur_tool)));
            }
            if let Some(cur_tps) = s.tokens_per_success {
                prev_best_tps = Some(prev_best_tps.map_or(cur_tps, |v| v.min(cur_tps)));
            }

            rows.push(QuantCliffRow {
                quantization: s.quantization.clone(),
                config_id: s.config_id.clone(),
                weighted_score_norm: s.weighted_score_norm,
                attempted_weighted_pass_rate: s.attempted_weighted_pass_rate,
                l1_gate_passed: s.l1_gate_passed,
                tool_call_validity_rate: s.tool_call_validity_rate,
                decode_tok_s: s.decode_tok_s,
                tokens_per_success: s.tokens_per_success,
                weighted_pts_per_hr: s.weighted_pts_per_hr,
                cliff_flag: if flags.is_empty() {
                    None
                } else {
                    Some(flags.join(","))
                },
            });
        }
        reports.push(QuantCliffReport {
            model_id,
            device,
            rows,
        });
    }
    reports.sort_by(|a, b| {
        a.model_id
            .cmp(&b.model_id)
            .then_with(|| a.device.cmp(&b.device))
    });
    reports
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{ExecMode, RunStatus, RuntimeParams};

    fn mk_cfg(id: &str, quant: &str, status: ConfigStatus) -> ConfigRecord {
        ConfigRecord {
            id: id.into(),
            hardware_profile_id: "hw1".into(),
            model_id: "Qwen/Qwen3-Coder-30B-A3B-Instruct".into(),
            artifact_id: format!("art-{quant}"),
            device: HardwareTarget::GpuNvidia,
            backend: "llama.cpp".into(),
            backend_image_digest: "img".into(),
            context_size: 131072,
            runtime_params: RuntimeParams {
                kv_cache_type: "q8_0".into(),
                flash_attn: true,
                threads: None,
                ngl: 999,
                hybrid_offload: false,
                temperature: 0.2,
                top_p: 0.95,
                seed: 42,
            },
            chat_template_hash: None,
            exec_mode: ExecMode::Staged,
            stage: 2,
            status,
            skip_or_fail_reason: None,
            priority: 100,
            created_at: "2026-01-01T00:00:00Z".into(),
            updated_at: "2026-01-01T00:00:00Z".into(),
            model_display_name: Some("Qwen3-Coder-30B".into()),
            quantization: Some(quant.into()),
        }
    }

    fn mk_task(id: &str, level: TaskLevel) -> TaskRecord {
        TaskRecord {
            id: id.into(),
            suite_name: "builtin".into(),
            level,
            category: "rust".into(),
            weight: level.default_weight(),
            timeout_secs: 300,
            fixture_hash: "h".into(),
            fixture_path: "/tmp".into(),
        }
    }

    fn mk_run(
        cfg: &str,
        task: &str,
        passed: bool,
        decode: f64,
        wall: f64,
        out_toks: u64,
    ) -> RunRecord {
        RunRecord {
            id: format!("{cfg}-{task}"),
            config_id: cfg.into(),
            task_id: task.into(),
            repeat_idx: 0,
            opencode_version: "2.4.3".into(),
            opencode_sha256: "sha".into(),
            status: RunStatus::Completed,
            started_at: None,
            finished_at: None,
            wall_secs: Some(wall),
            model_load_secs: None,
            npu_compile_secs: None,
            ttft_p50_ms: Some(120.0),
            prefill_tok_s: Some(1000.0),
            decode_tok_s: Some(decode),
            total_input_tokens: Some(1000),
            total_output_tokens: Some(out_toks),
            total_reason_tokens: None,
            total_requests: Some(2),
            total_tool_calls: Some(4),
            valid_tool_calls: Some(4),
            malformed_tool_calls: Some(0),
            failed_edits: Some(0),
            repeated_cmd_loops: Some(0),
            context_compactions: Some(0),
            peak_ram_gib: Some(12.0),
            peak_vram_gib: Some(20.0),
            peak_inf_rss_gib: Some(2.0),
            swap_delta_bytes: Some(0),
            energy_wh: Some(1.0),
            patch_apply_ok: Some(true),
            compiled: Some(true),
            fail_to_pass_ok: Some(if passed { 1 } else { 0 }),
            fail_to_pass_total: Some(1),
            pass_to_pass_ok: Some(1),
            pass_to_pass_total: Some(1),
            unrelated_files: Some(0),
            passed: Some(passed),
            inf_log_start_offset: None,
            inf_log_end_offset: None,
            logs_compressed: false,
            artifact_bytes: None,
            artifact_dir: None,
            budget_policy: None,
            charged_secs: None,
            settings_stamp: None,
            settings_json: None,
        }
    }

    #[test]
    fn pareto_and_disqualification_work() {
        let tasks = vec![
            mk_task("A01", TaskLevel::L1),
            mk_task("A02", TaskLevel::L1),
            mk_task("B01", TaskLevel::L2),
        ];
        // total weight = 1 + 1 + 3 = 5
        let configs = vec![
            mk_cfg("c_acc", "Q6_K", ConfigStatus::Completed),
            mk_cfg("c_fast", "Q4_K_M", ConfigStatus::Completed),
            mk_cfg("c_dom", "Q5_K_M", ConfigStatus::Completed),
            mk_cfg("c_bad", "Q2_K", ConfigStatus::Disqualified),
        ];
        let runs = vec![
            // c_acc: 100% acc (5/5), 80 tok/s -> Pareto
            mk_run("c_acc", "A01", true, 80.0, 20.0, 400),
            mk_run("c_acc", "A02", true, 80.0, 20.0, 400),
            mk_run("c_acc", "B01", true, 80.0, 60.0, 1200),
            // c_fast: 40% acc (2/5), 140 tok/s -> Pareto (faster than c_acc)
            mk_run("c_fast", "A01", true, 140.0, 10.0, 400),
            mk_run("c_fast", "A02", true, 140.0, 10.0, 400),
            mk_run("c_fast", "B01", false, 140.0, 40.0, 1500),
            // c_dom: 40% acc (2/5), 90 tok/s -> dominated by c_fast
            mk_run("c_dom", "A01", true, 90.0, 15.0, 400),
            mk_run("c_dom", "A02", true, 90.0, 15.0, 400),
            mk_run("c_dom", "B01", false, 90.0, 50.0, 1500),
            // c_bad: failed both L1 -> disqualified even at 200 tok/s
            mk_run("c_bad", "A01", false, 200.0, 5.0, 500),
            mk_run("c_bad", "A02", false, 200.0, 5.0, 500),
        ];

        let (tot_w, qual, disq) = score_configs(&configs, &tasks, &runs, 0.95, SortMode::Accuracy);
        assert_eq!(tot_w, 5);
        assert_eq!(qual.len(), 3);
        assert_eq!(disq.len(), 1);
        assert_eq!(disq[0].config_id, "c_bad");
        assert!(!disq[0].l1_gate_passed);

        assert_eq!(qual[0].config_id, "c_acc");
        assert!(qual[0].is_pareto);
        assert!((qual[0].weighted_score_norm - 1.0).abs() < 1e-6);

        let fast = qual.iter().find(|s| s.config_id == "c_fast").unwrap();
        let dom = qual.iter().find(|s| s.config_id == "c_dom").unwrap();
        assert!(fast.is_pareto);
        assert!(!dom.is_pareto);

        // Quant cliff flags Q4_K_M accuracy cliff relative to Q6_K
        let mut all = qual.clone();
        all.extend(disq.clone());
        let reports = build_quant_cliff_reports("Qwen3-Coder", &all);
        assert_eq!(reports.len(), 1);
        let q4 = reports[0]
            .rows
            .iter()
            .find(|r| r.quantization == "Q4_K_M")
            .unwrap();
        assert!(q4.cliff_flag.as_deref().unwrap_or("").contains("ACC_CLIFF"));
    }

    #[test]
    fn interrupted_and_cancelled_runs_do_not_affect_scores() {
        let tasks = vec![
            mk_task("A01", TaskLevel::L1),
            mk_task("B01", TaskLevel::L2),
            mk_task("B02", TaskLevel::L2),
        ];
        let configs = vec![mk_cfg("c1", "Q8_0", ConfigStatus::Completed)];
        let mut cancelled_b01 = mk_run("c1", "B01", false, 0.0, 50.0, 0);
        cancelled_b01.id = "c1-B01-cancelled".into();
        cancelled_b01.status = RunStatus::Cancelled;
        let mut interrupted_b02 = mk_run("c1", "B02", false, 0.0, 10.0, 0);
        interrupted_b02.id = "c1-B02-interrupted".into();
        interrupted_b02.status = RunStatus::Interrupted;
        let runs = vec![
            mk_run("c1", "A01", true, 50.0, 10.0, 400),
            cancelled_b01,
            mk_run("c1", "B01", true, 50.0, 20.0, 800),
            interrupted_b02,
        ];

        let (_, qual, disq) = score_configs(&configs, &tasks, &runs, 0.95, SortMode::Accuracy);
        assert!(disq.is_empty());
        assert_eq!(qual.len(), 1);
        let s = &qual[0];
        // Cancelled B01 must not drag B01's retry down to 50%; Interrupted B02 is not attempted.
        assert_eq!(s.l2_attempted, 1);
        assert_eq!(s.l2_passed, 1);
        assert!((s.attempted_weighted_pass_rate - 1.0).abs() < 1e-6);
    }
}
