use crate::scoring::{ConfigScore, QuantCliffReport, SortMode};
use crate::types::{
    ConfigRecord, ConfigStatus, ExecMode, HardwareProfile, HardwareTarget, LiveSnapshot,
    LlmRequestRecord, ModelRecord, RunRecord, TaskLevel, TaskRecord,
};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthResponse {
    pub ok: bool,
    pub version: String,
    pub pid: u32,
    /// The msd binary on disk was rebuilt/replaced after this daemon started.
    #[serde(default)]
    pub binary_stale: bool,
    /// A drained shutdown is pending (waiting for the in-flight run to finish).
    #[serde(default)]
    pub draining: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueueCounts {
    pub resolving_models: usize,
    pub queued_configs: usize,
    pub active_configs: usize,
    pub completed_configs: usize,
    pub disqualified_configs: usize,
    pub pruned_configs: usize,
    pub skipped_configs: usize,
    pub total_runs_completed: usize,
    /// Not-yet-finished configs on devices excluded by `enabled_devices` (not counted above).
    #[serde(default)]
    pub disabled_device_configs: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StatusResponse {
    pub daemon_running: bool,
    pub snapshot: Option<LiveSnapshot>,
    pub queue: QueueCounts,
    pub champion: Option<ConfigScore>,
    pub active_run_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AddModelsRequest {
    pub specs: Vec<String>,
    pub quants: Option<Vec<String>>,
    pub hardware: Option<Vec<HardwareTarget>>,
    pub context_size: Option<u32>,
    pub kv_cache_type: Option<String>,
    pub priority: Option<i32>,
    pub exec_mode: Option<ExecMode>,
    pub no_start: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AddModelItemResult {
    pub model_id: String,
    pub source_spec: String,
    pub status: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AddModelsResponse {
    pub added: Vec<AddModelItemResult>,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueueResponse {
    pub models: Vec<ModelRecord>,
    pub configs: Vec<ConfigRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PatchModelRequest {
    pub action: String, // pause | resume | drop | prioritize
    pub priority: Option<i32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunControlRequest {
    pub action: String, // start | pause | resume | cancel
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LeaderboardQuery {
    pub sort: Option<SortMode>,
    pub hw: Option<HardwareTarget>,
    pub level: Option<TaskLevel>,
    pub show_disqualified: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LeaderboardResponse {
    pub total_suite_weight: u32,
    pub qualified: Vec<ConfigScore>,
    pub disqualified: Vec<ConfigScore>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunsQuery {
    pub model_id: Option<String>,
    pub config_id: Option<String>,
    pub status: Option<String>,
    pub level: Option<TaskLevel>,
    pub limit: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InspectRunResponse {
    pub run: RunRecord,
    pub config: Option<ConfigRecord>,
    pub task: Option<TaskRecord>,
    pub requests: Vec<LlmRequestRecord>,
    pub patch_diff: Option<String>,
    pub eval_log_tail: Option<String>,
    /// Turn indices (`seq_idx`) that ended inside reasoning with no text or tool calls.
    #[serde(default)]
    pub ended_in_reasoning_turns: Vec<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SuitesResponse {
    pub tasks: Vec<TaskRecord>,
    /// On-disk fixtures not yet active (new or changed); they activate at the next daemon start.
    #[serde(default)]
    pub pending: Vec<TaskRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AddSuiteRequest {
    pub path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValidateSuitesRequest {
    pub level: Option<TaskLevel>,
    pub task_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FixtureValidationResult {
    pub task_id: String,
    pub base_failed_as_expected: bool,
    pub ref_patch_passed: bool,
    pub ok: bool,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValidateSuitesResponse {
    pub results: Vec<FixtureValidationResult>,
    pub all_ok: bool,
}

/// Re-run finished runs (`msc rerun`): those that did not pass, or one named task's.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RerunRequest {
    /// Only runs of this task level (None: every level).
    pub level: Option<TaskLevel>,
    /// Only runs of this model (None: every model), named by its id, a config id, or any
    /// unique case-insensitive part of the model id (e.g. "Uncensored").
    pub model_id: Option<String>,
    /// Only this task, by id or unique case-insensitive prefix (e.g. "C05"), re-run whatever
    /// its outcome: it was asked for by name. None: the runs that did not pass.
    #[serde(default)]
    pub task: Option<String>,
    /// Report what would be re-run without changing anything.
    #[serde(default)]
    pub dry_run: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RerunConfigPlan {
    pub config_id: String,
    pub model_id: String,
    pub run_ids: Vec<String>,
    pub reopen_status: ConfigStatus,
    pub reopen_stage: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RerunResponse {
    pub dry_run: bool,
    /// The plan as of the request. Unless a dry run, the scheduler applies the request between
    /// runs (re-planned then, so it reflects any run that finished in between).
    pub configs: Vec<RerunConfigPlan>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GcRequest {
    pub models: bool,
    pub runs_older_than_days: Option<u64>,
    pub force_all_models: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GcResponse {
    pub deleted_models: usize,
    pub pruned_traces: usize,
    pub bytes_freed: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HwResponse {
    pub profile: HardwareProfile,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantCliffResponse {
    pub reports: Vec<QuantCliffReport>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ErrorResponse {
    pub error: String,
}

/// Explicitly check Hugging Face for newer model weights (`msc update`), like `cargo update`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct UpdateModelsRequest {
    /// Optional model selector (exact id or unique case-insensitive substring).
    /// When `None`, checks active and completed models (plus paused models when `all` is true).
    #[serde(default)]
    pub model: Option<String>,
    /// Include paused models when `model` is omitted.
    #[serde(default)]
    pub all: bool,
    /// Also discover newly published qualifying quants in each checked repo.
    #[serde(default)]
    pub new_quants: bool,
    /// Report what would change without modifying the database or cached weights.
    #[serde(default)]
    pub dry_run: bool,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum UpdateItemKind {
    /// Existing tracked artifact's upstream weights changed (runs archived, re-queued from L1).
    Updated,
    /// Newly published qualifying quant discovered under `--new-quants`.
    Added,
    /// Upstream weights match the pinned artifact byte-for-byte.
    Current,
    /// Tracked file(s) no longer exist on the repo's `main` branch.
    Gone,
    /// Failed to query Hugging Face for this repo/model.
    Error,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct UpdateItem {
    pub model_id: String,
    pub hf_repo: String,
    pub quant: String,
    pub kind: UpdateItemKind,
    #[serde(default)]
    pub old_commit: Option<String>,
    #[serde(default)]
    pub new_commit: Option<String>,
    #[serde(default)]
    pub configs_affected: usize,
    #[serde(default)]
    pub runs_archived: usize,
    /// True when the upgraded artifact is currently in use by an active run and queued to apply
    /// right after that run finishes.
    #[serde(default)]
    pub deferred: bool,
    #[serde(default)]
    pub detail: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct UpdateModelsResponse {
    pub dry_run: bool,
    pub models_checked: usize,
    pub items: Vec<UpdateItem>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn update_models_ipc_types_roundtrip_with_defaults() {
        let minimal: UpdateModelsRequest = serde_json::from_str("{}").unwrap();
        assert_eq!(minimal, UpdateModelsRequest::default());

        let resp = UpdateModelsResponse {
            dry_run: true,
            models_checked: 2,
            items: vec![UpdateItem {
                model_id: "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF".into(),
                hf_repo: "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF".into(),
                quant: "Q8_0".into(),
                kind: UpdateItemKind::Updated,
                old_commit: Some("220263cd".into()),
                new_commit: Some("dbc6fe05".into()),
                configs_affected: 2,
                runs_archived: 60,
                deferred: true,
                detail: None,
            }],
        };
        let encoded = serde_json::to_string(&resp).unwrap();
        let decoded: UpdateModelsResponse = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, resp);
    }
}
