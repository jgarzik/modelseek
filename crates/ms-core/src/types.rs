use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fmt;
use std::str::FromStr;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum HardwareTarget {
    #[serde(rename = "gpu:nvidia")]
    GpuNvidia,
    #[serde(rename = "gpu:intel")]
    GpuIntel,
    #[serde(rename = "cpu")]
    Cpu,
    #[serde(rename = "npu:intel")]
    NpuIntel,
}

impl HardwareTarget {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::GpuNvidia => "gpu:nvidia",
            Self::GpuIntel => "gpu:intel",
            Self::Cpu => "cpu",
            Self::NpuIntel => "npu:intel",
        }
    }

    pub fn mvp_targets() -> &'static [HardwareTarget] {
        &[Self::GpuNvidia, Self::GpuIntel, Self::Cpu]
    }
}

impl fmt::Display for HardwareTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for HardwareTarget {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "cpu" => Ok(Self::Cpu),
            "gpu:nvidia" | "nvidia" | "cuda" => Ok(Self::GpuNvidia),
            "gpu:intel" | "intel" | "vulkan" => Ok(Self::GpuIntel),
            "npu:intel" | "npu" => Ok(Self::NpuIntel),
            other => Err(format!("unknown hardware target '{other}'")),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeviceInfo {
    pub target: HardwareTarget,
    pub name: String,
    pub memory_bytes: u64,
    pub available: bool,
    pub backends: Vec<String>,
    pub device_path: Option<String>,
    pub render_gid: Option<u32>,
    pub driver_version: Option<String>,
    pub note: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareProfile {
    pub id: String,
    pub hostname: String,
    pub detected_at: String,
    pub cpu_model: String,
    pub cpu_cores: u32,
    pub ram_bytes: u64,
    pub rapl_readable: bool,
    pub docker_root_dir: Option<String>,
    pub docker_root_free_bytes: Option<u64>,
    pub docker_root_on_root_fs: bool,
    pub data_root_free_bytes: Option<u64>,
    pub devices: Vec<DeviceInfo>,
}

impl HardwareProfile {
    pub fn device(&self, target: HardwareTarget) -> Option<&DeviceInfo> {
        self.devices.iter().find(|d| d.target == target)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactFormat {
    Gguf,
    OpenvinoIr,
    Safetensors,
    Ollama,
}

impl ArtifactFormat {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Gguf => "gguf",
            Self::OpenvinoIr => "openvino_ir",
            Self::Safetensors => "safetensors",
            Self::Ollama => "ollama",
        }
    }
}

impl FromStr for ArtifactFormat {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "gguf" => Ok(Self::Gguf),
            "openvino_ir" => Ok(Self::OpenvinoIr),
            "safetensors" => Ok(Self::Safetensors),
            "ollama" => Ok(Self::Ollama),
            other => Err(format!("unknown artifact format '{other}'")),
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GgufMeta {
    pub architecture: Option<String>,
    pub n_layers: Option<u32>,
    /// Number of full-attention layers that maintain an O(ctx) KV cache (for hybrid
    /// linear/sliding-window architectures). Defaults to `n_layers` when None.
    #[serde(default)]
    pub kv_layers: Option<u32>,
    pub n_kv_heads: Option<u32>,
    pub head_dim: Option<u32>,
    /// Combined latent KV dimension per layer for MLA architectures
    /// (e.g. `kv_lora_rank + qk_rope_head_dim`). When set, KV bytes per token per layer
    /// is `kv_latent_dim * bytes_per_elem` instead of `2 * n_kv_heads * head_dim * bytes_per_elem`.
    #[serde(default)]
    pub kv_latent_dim: Option<u32>,
    pub context_length: Option<u32>,
    pub chat_template_hash: Option<String>,
    /// The maker's sampling defaults (`general.sampling.*`). None: not read yet (metadata
    /// stored before this was parsed); Some with nothing set: the GGUF sets none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampling: Option<crate::model_settings::Sampling>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelStatus {
    Resolving,
    Active,
    Paused,
    Completed,
    Dropped,
    Error,
}

impl ModelStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Resolving => "resolving",
            Self::Active => "active",
            Self::Paused => "paused",
            Self::Completed => "completed",
            Self::Dropped => "dropped",
            Self::Error => "error",
        }
    }
}

impl FromStr for ModelStatus {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "resolving" => Ok(Self::Resolving),
            "active" => Ok(Self::Active),
            "paused" => Ok(Self::Paused),
            "completed" => Ok(Self::Completed),
            "dropped" => Ok(Self::Dropped),
            "error" => Ok(Self::Error),
            other => Err(format!("unknown model status '{other}'")),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelRecord {
    pub id: String,
    pub display_name: String,
    pub source_spec: String,
    pub priority: i32,
    pub status: ModelStatus,
    pub error_message: Option<String>,
    pub added_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtifactRecord {
    pub id: String,
    pub model_id: String,
    pub hf_repo: String,
    pub hf_commit_sha: String,
    pub filename: String,
    pub shard_files: Vec<String>,
    pub format: ArtifactFormat,
    pub quantization: String,
    pub size_bytes: u64,
    pub gguf_meta: Option<GgufMeta>,
    pub local_path: Option<String>,
    pub sha256: Option<String>,
    pub fetched_at: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecMode {
    Staged,
    BruteForce,
}

impl ExecMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Staged => "staged",
            Self::BruteForce => "brute_force",
        }
    }
}

impl FromStr for ExecMode {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "staged" => Ok(Self::Staged),
            "brute_force" => Ok(Self::BruteForce),
            other => Err(format!("unknown exec mode '{other}'")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConfigStatus {
    Queued,
    Fetching,
    Running,
    PassedL1,
    PassedL2,
    Completed,
    Disqualified,
    Pruned,
    Skipped,
    Paused,
    Dropped,
    Error,
}

impl ConfigStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Fetching => "fetching",
            Self::Running => "running",
            Self::PassedL1 => "passed_l1",
            Self::PassedL2 => "passed_l2",
            Self::Completed => "completed",
            Self::Disqualified => "disqualified",
            Self::Pruned => "pruned",
            Self::Skipped => "skipped",
            Self::Paused => "paused",
            Self::Dropped => "dropped",
            Self::Error => "error",
        }
    }

    pub fn is_terminal(&self) -> bool {
        matches!(
            self,
            Self::Completed
                | Self::Disqualified
                | Self::Pruned
                | Self::Skipped
                | Self::Dropped
                | Self::Error
        )
    }

    pub fn is_runnable(&self) -> bool {
        matches!(self, Self::Queued | Self::PassedL1 | Self::PassedL2)
    }
}

impl FromStr for ConfigStatus {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "queued" => Ok(Self::Queued),
            "fetching" => Ok(Self::Fetching),
            "running" => Ok(Self::Running),
            "passed_l1" => Ok(Self::PassedL1),
            "passed_l2" => Ok(Self::PassedL2),
            "completed" => Ok(Self::Completed),
            "disqualified" => Ok(Self::Disqualified),
            "pruned" => Ok(Self::Pruned),
            "skipped" => Ok(Self::Skipped),
            "paused" => Ok(Self::Paused),
            "dropped" => Ok(Self::Dropped),
            "error" => Ok(Self::Error),
            other => Err(format!("unknown config status '{other}'")),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeParams {
    pub kv_cache_type: String,
    pub flash_attn: bool,
    pub threads: Option<u32>,
    pub ngl: u32,
    #[serde(default)]
    pub hybrid_offload: bool,
    /// Legacy: part of the config id only. Sampling comes from the model card
    /// (`model_settings`), with a per-run seed; see `RunRecord::settings_json`.
    pub temperature: f32,
    /// Legacy, see `temperature`.
    pub top_p: f32,
    /// Legacy, see `temperature`.
    pub seed: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConfigRecord {
    pub id: String,
    pub hardware_profile_id: String,
    pub model_id: String,
    pub artifact_id: String,
    pub device: HardwareTarget,
    pub backend: String,
    pub backend_image_digest: String,
    pub context_size: u32,
    pub runtime_params: RuntimeParams,
    pub chat_template_hash: Option<String>,
    pub exec_mode: ExecMode,
    pub stage: u32,
    pub status: ConfigStatus,
    pub skip_or_fail_reason: Option<String>,
    pub priority: i32,
    pub created_at: String,
    pub updated_at: String,
    // Joined convenience fields
    pub model_display_name: Option<String>,
    pub quantization: Option<String>,
}

pub fn compute_config_id(
    hw_id: &str,
    artifact_id: &str,
    device: HardwareTarget,
    backend: &str,
    image_digest: &str,
    context_size: u32,
    params: &RuntimeParams,
) -> String {
    let mut canonical = serde_json::json!({
        "hw": hw_id,
        "artifact": artifact_id,
        "device": device.as_str(),
        "backend": backend,
        "image": image_digest,
        "ctx": context_size,
        "kv": params.kv_cache_type,
        "fa": params.flash_attn,
        "threads": params.threads,
        "ngl": params.ngl,
        "temp": format!("{:.4}", params.temperature),
        "top_p": format!("{:.4}", params.top_p),
        "seed": params.seed,
    });
    if params.hybrid_offload
        && let Some(obj) = canonical.as_object_mut()
    {
        obj.insert("hybrid".to_string(), serde_json::Value::Bool(true));
    }
    let mut h = Sha256::new();
    h.update(canonical.to_string().as_bytes());
    hex::encode(h.finalize())[..16].to_string()
}

pub fn compute_artifact_id(hf_repo: &str, commit_sha: &str, filename: &str) -> String {
    let mut h = Sha256::new();
    h.update(hf_repo.as_bytes());
    h.update(b":");
    h.update(commit_sha.as_bytes());
    h.update(b":");
    h.update(filename.as_bytes());
    hex::encode(h.finalize())[..16].to_string()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum TaskLevel {
    L1,
    L2,
    L3,
}

impl TaskLevel {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::L1 => "L1",
            Self::L2 => "L2",
            Self::L3 => "L3",
        }
    }

    pub fn default_weight(&self) -> u32 {
        match self {
            Self::L1 => 1,
            Self::L2 => 3,
            Self::L3 => 5,
        }
    }

    pub fn stage_number(&self) -> u32 {
        match self {
            Self::L1 => 1,
            Self::L2 => 2,
            Self::L3 => 3,
        }
    }
}

impl fmt::Display for TaskLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for TaskLevel {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_uppercase().as_str() {
            "L1" => Ok(Self::L1),
            "L2" => Ok(Self::L2),
            "L3" => Ok(Self::L3),
            other => Err(format!("unknown task level '{other}'")),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskRecord {
    pub id: String,
    pub suite_name: String,
    pub level: TaskLevel,
    pub category: String,
    pub weight: u32,
    pub timeout_secs: u64,
    pub fixture_hash: String,
    pub fixture_path: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunStatus {
    Queued,
    Running,
    Completed,
    Timeout,
    LoopAbort,
    /// Stopped at the agent's turn cap (`max_turns_l1/l2/l3`): out of turns, not looping.
    TurnLimit,
    Error,
    Interrupted,
    Cancelled,
}

impl RunStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Running => "running",
            Self::Completed => "completed",
            Self::Timeout => "timeout",
            Self::LoopAbort => "loop_abort",
            Self::TurnLimit => "turn_limit",
            Self::Error => "error",
            Self::Interrupted => "interrupted",
            Self::Cancelled => "cancelled",
        }
    }

    pub fn is_finished(&self) -> bool {
        matches!(
            self,
            Self::Completed
                | Self::Timeout
                | Self::LoopAbort
                | Self::TurnLimit
                | Self::Error
                | Self::Interrupted
                | Self::Cancelled
        )
    }

    /// Whether this run represents a real model attempt that counts toward scores, stage
    /// gates, and task completion (excludes in-flight, `Interrupted`, and `Cancelled` runs).
    pub fn is_scored(&self) -> bool {
        self.is_finished() && !matches!(self, Self::Interrupted | Self::Cancelled)
    }
}

impl FromStr for RunStatus {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "queued" => Ok(Self::Queued),
            "running" => Ok(Self::Running),
            "completed" => Ok(Self::Completed),
            "timeout" => Ok(Self::Timeout),
            "loop_abort" => Ok(Self::LoopAbort),
            "turn_limit" => Ok(Self::TurnLimit),
            "error" => Ok(Self::Error),
            "interrupted" => Ok(Self::Interrupted),
            "cancelled" => Ok(Self::Cancelled),
            other => Err(format!("unknown run status '{other}'")),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunRecord {
    pub id: String,
    pub config_id: String,
    pub task_id: String,
    pub repeat_idx: u32,
    pub opencode_version: String,
    pub opencode_sha256: String,
    pub status: RunStatus,
    pub started_at: Option<String>,
    pub finished_at: Option<String>,
    pub wall_secs: Option<f64>,
    pub model_load_secs: Option<f64>,
    pub npu_compile_secs: Option<f64>,

    pub ttft_p50_ms: Option<f64>,
    pub prefill_tok_s: Option<f64>,
    pub decode_tok_s: Option<f64>,
    pub total_input_tokens: Option<u64>,
    pub total_output_tokens: Option<u64>,
    pub total_reason_tokens: Option<u64>,
    pub total_requests: Option<u64>,

    pub total_tool_calls: Option<u64>,
    pub valid_tool_calls: Option<u64>,
    pub malformed_tool_calls: Option<u64>,
    pub failed_edits: Option<u64>,
    pub repeated_cmd_loops: Option<u64>,
    pub context_compactions: Option<u64>,

    pub peak_ram_gib: Option<f64>,
    pub peak_vram_gib: Option<f64>,
    pub peak_inf_rss_gib: Option<f64>,
    pub swap_delta_bytes: Option<i64>,
    pub energy_wh: Option<f64>,

    pub patch_apply_ok: Option<bool>,
    pub compiled: Option<bool>,
    pub fail_to_pass_ok: Option<u32>,
    pub fail_to_pass_total: Option<u32>,
    pub pass_to_pass_ok: Option<u32>,
    pub pass_to_pass_total: Option<u32>,
    pub unrelated_files: Option<u32>,
    pub passed: Option<bool>,

    pub inf_log_start_offset: Option<u64>,
    pub inf_log_end_offset: Option<u64>,
    pub logs_compressed: bool,
    pub artifact_bytes: Option<u64>,
    pub artifact_dir: Option<String>,
    /// How the run's time limit was measured (e.g. "normalized-v3"); None = the old plain wall
    /// clock (runs from before schema version 2).
    #[serde(default)]
    pub budget_policy: Option<String>,
    /// Time charged against the task's limit under `budget_policy`.
    #[serde(default)]
    pub charged_secs: Option<f64>,
    /// Identifies the inference settings the run was measured under
    /// (`model_settings::RunSettings::stamp`); None = before model-card settings (schema 3).
    #[serde(default)]
    pub settings_stamp: Option<String>,
    /// The settings themselves (`RunSettings` as JSON, including the run's seed).
    #[serde(default)]
    pub settings_json: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmRequestRecord {
    pub id: i64,
    pub run_id: String,
    pub seq_idx: u32,
    pub started_at_ms: i64,
    pub ttft_ms: Option<f64>,
    pub duration_ms: Option<f64>,
    pub http_status: Option<u16>,
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub reasoning_tokens: Option<u64>,
    pub prefill_tok_s: Option<f64>,
    pub decode_tok_s: Option<f64>,
    pub tool_calls_count: Option<u32>,
    pub malformed_tool_call: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalResult {
    pub compiled: bool,
    pub fail_to_pass_ok: u32,
    pub fail_to_pass_total: u32,
    pub pass_to_pass_ok: u32,
    pub pass_to_pass_total: u32,
    pub spec_compliant: bool,
    pub passed: bool,
    #[serde(default)]
    pub summary: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "phase", rename_all = "snake_case")]
pub enum ActivePhase {
    Idle {
        idle_since_ms: i64,
    },
    Paused {
        since_ms: i64,
    },
    Downloading {
        model_id: String,
        artifact_id: String,
        filename: String,
        bytes_done: u64,
        bytes_total: u64,
        bytes_per_sec: f64,
    },
    VerifyingSha256 {
        artifact_id: String,
        filename: String,
        bytes_done: u64,
        bytes_total: u64,
    },
    LoadingModel {
        config_id: String,
        model_id: String,
        device: HardwareTarget,
        elapsed_s: f64,
    },
    RunningSandbox {
        run_id: String,
        config_id: String,
        model_id: String,
        device: HardwareTarget,
        task_id: String,
        repeat_idx: u32,
        turn_idx: u32,
        live_decode_tok_s: Option<f64>,
        elapsed_s: f64,
        timeout_s: u64,
        /// Seconds charged against `timeout_s` on the normalized clock (None from a daemon
        /// without it).
        #[serde(default)]
        charged_s: Option<f64>,
        /// Streamed tokens generated so far in the active in-flight turn (`None` between turns
        /// or from an older daemon).
        #[serde(default)]
        in_flight_tokens: Option<u64>,
        /// Elapsed wall seconds of the active in-flight turn (`None` between turns).
        #[serde(default)]
        in_flight_secs: Option<f64>,
    },
    Evaluating {
        run_id: String,
        config_id: String,
        task_id: String,
        elapsed_s: f64,
    },
    TearingDown {
        config_id: String,
        device: HardwareTarget,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrefetchStatus {
    pub model_id: String,
    pub artifact_id: String,
    pub filename: String,
    pub bytes_done: u64,
    pub bytes_total: u64,
    pub bytes_per_sec: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LiveSnapshot {
    pub daemon_pid: u32,
    pub started_at_ms: i64,
    pub last_activity_ms: i64,
    pub idle_timeout_secs: u64,
    pub paused: bool,
    pub phase: ActivePhase,
    #[serde(default)]
    pub prefetch: Option<PrefetchStatus>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LogStream {
    Msd,
    Inference,
    Agent,
    Stderr,
    Proxy,
    Eval,
}

impl LogStream {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Msd => "msd",
            Self::Inference => "inference",
            Self::Agent => "agent",
            Self::Stderr => "stderr",
            Self::Proxy => "proxy",
            Self::Eval => "eval",
        }
    }
}

impl FromStr for LogStream {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "msd" => Ok(Self::Msd),
            "inference" => Ok(Self::Inference),
            "agent" => Ok(Self::Agent),
            "stderr" => Ok(Self::Stderr),
            "proxy" => Ok(Self::Proxy),
            "eval" => Ok(Self::Eval),
            other => Err(format!("unknown log stream '{other}'")),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LogEvent {
    pub seq: u64,
    pub ts_ms: i64,
    pub stream: LogStream,
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eof_status: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DaemonEvent {
    PhaseChanged {
        ts_ms: i64,
        phase: ActivePhase,
    },
    ModelAdded {
        ts_ms: i64,
        model_id: String,
        source_spec: String,
    },
    ModelResolved {
        ts_ms: i64,
        model_id: String,
        feasible_configs: usize,
        skipped_configs: usize,
    },
    RunStarted {
        ts_ms: i64,
        run_id: String,
        config_id: String,
        task_id: String,
        repeat_idx: u32,
    },
    TurnCompleted {
        ts_ms: i64,
        run_id: String,
        turn_idx: u32,
        ttft_ms: Option<f64>,
        decode_tok_s: Option<f64>,
        tool_calls: u32,
        malformed: bool,
    },
    RunFinished {
        ts_ms: i64,
        run_id: String,
        config_id: String,
        task_id: String,
        status: RunStatus,
        passed: bool,
        wall_secs: f64,
    },
    ConfigTransition {
        ts_ms: i64,
        config_id: String,
        status: ConfigStatus,
        reason: Option<String>,
    },
}
