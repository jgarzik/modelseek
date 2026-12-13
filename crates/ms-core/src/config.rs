use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

pub const DEFAULT_OPENCODE_IMAGE: &str = "ghcr.io/anomalyco/opencode:2.4.3@sha256:e16d98088cf804b7a8f363458b668e9a2c9b9f2a5916750e92fe597b5fda8c01";
pub const DEFAULT_OPENCODE_VERSION: &str = "2.4.3";
pub const DEFAULT_SANDBOX_IMAGE: &str = "modelseek/sandbox-dev:v1";
pub const DEFAULT_LLAMA_CPU_IMAGE: &str = "ghcr.io/ggml-org/llama.cpp:server";
pub const DEFAULT_LLAMA_CUDA_IMAGE: &str = "ghcr.io/ggml-org/llama.cpp:server-cuda";
pub const DEFAULT_LLAMA_VULKAN_IMAGE: &str = "ghcr.io/ggml-org/llama.cpp:server-vulkan";

/// Fallback target context when a model's metadata (GGUF / config.json) reports no
/// `context_length` and `default_ctx` is uncapped (`0`).
pub const FALLBACK_CTX: u32 = 262_144;

/// Resolve the upper bound on context size for auto-fitting:
/// - `default_ctx == 0` (the default) means no artificial ceiling: use the model's full native
///   `context_length` (falling back to [`FALLBACK_CTX`] only when metadata omits it).
/// - A non-zero `default_ctx` acts as an explicit cap, clamped to `model_max_ctx` when known.
pub fn target_context_cap(default_ctx: u32, model_max_ctx: Option<u32>) -> u32 {
    if default_ctx == 0 {
        model_max_ctx.unwrap_or(FALLBACK_CTX)
    } else {
        model_max_ctx.map_or(default_ctx, |m| default_ctx.min(m))
    }
}

/// Generate descending context-window candidates from `top` down to `floor` with no hardcoded
/// upper bound: starts at `top`, then walks descending powers of two and their 1.5x midpoints
/// (`..., 2M, 1.5M, 1M, 768K, 512K, 384K, 256K, 192K, 128K, 96K, 64K, 48K, 32K, 16K, ...`)
/// until `floor`.
pub fn context_rungs(top: u32, floor: u32) -> Vec<u32> {
    let floor = floor.max(1);
    if top < floor {
        return Vec::new();
    }
    let mut out = vec![top];
    let mut pow2 = 1_u32 << (31 - top.leading_zeros());
    loop {
        if let Some(mid) = pow2.checked_add(pow2 / 2)
            && mid < top
            && mid >= floor
            && out.last().copied() != Some(mid)
        {
            out.push(mid);
        }
        if pow2 < top && pow2 >= floor && out.last().copied() != Some(pow2) {
            out.push(pow2);
        }
        if pow2 <= floor || pow2 <= 1 {
            break;
        }
        pow2 /= 2;
    }
    if out.last().copied() != Some(floor) {
        out.push(floor);
    }
    out
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct MsConfig {
    pub data_root: PathBuf,
    pub runtime_dir: PathBuf,
    pub idle_timeout_secs: u64,
    pub allow_root_fs: bool,

    // Storage caps & automatic disk hygiene
    /// Maximum model cache size in GiB (`0` = adaptive: 50% of headroom above the free-disk reserve).
    pub max_model_cache_gb: u64,
    /// Minimum free disk reserve in GiB (combined with `min_free_disk_pct` via max(), floor 15 GiB).
    pub min_free_disk_gb: u64,
    /// Minimum free disk reserve as a percentage of total filesystem size (default: 10%).
    pub min_free_disk_pct: u8,
    /// Maximum number of upcoming models to prefetch in background while the current model qualifies.
    pub max_prefetch_models: usize,
    /// Whether background prefetch is allowed while a pure-CPU or iGPU run is active.
    pub prefetch_during_cpu_runs: bool,
    /// Devices msd may run and prefetch work for; empty = every detected device. Configs on
    /// other devices stay in the queue (re-enabling a device resumes them) but are never run
    /// or downloaded for, e.g. `enabled_devices = ["gpu:nvidia"]`. Env override:
    /// `MODELSEEK_ENABLED_DEVICES=gpu:nvidia,cpu`.
    pub enabled_devices: Vec<crate::types::HardwareTarget>,
    /// Parallel HTTP Range chunk streams per large (>= 64 MiB) model download.
    pub download_concurrency: usize,
    pub max_runs_storage_gb: u64,
    pub min_docker_free_gb: u64,
    pub max_log_bytes: u64,
    /// Eagerly delete unreferenced non-pinned weights immediately when a model completes
    /// (`false` by default: keep completed weights cached up to the storage budget and evict
    /// incrementally by priority/LRU only when space is needed).
    pub delete_models_on_complete: bool,
    /// Number of top-ranked qualified models to pin in cache (alongside Pareto-frontier models
    /// and Stage-3 waiting finalists when `> 0`; `0` disables pinning).
    pub keep_top_n_models: usize,

    // Qualification defaults
    pub default_quants: Vec<String>,
    /// Optional upper bound for context window; `0` (the default) means no artificial ceiling
    /// (target the model's full native `context_length`, auto-fitting to VRAM/RAM >= `min_ctx`).
    pub default_ctx: u32,
    pub min_ctx: u32,
    pub ctx_auto_fit: bool,
    pub default_kv_cache_type: String,
    pub default_flash_attn: bool,
    /// Legacy: recorded in new configs' runtime params (and so their config ids) only. Runs are
    /// sampled with each model's card settings (`model_settings`) and a per-run seed.
    pub default_temperature: f32,
    /// Legacy, see `default_temperature`.
    pub default_top_p: f32,
    /// Legacy, see `default_temperature`.
    pub default_seed: i64,

    // Staged progressive elimination knobs
    pub l1_fail_fast_failures: u32,
    pub l1_min_pass_rate: f64,
    /// L3 finals: configs ranked in the top K by L3 screen score run the remaining repeats.
    /// (The name predates the L3 screen; Stage 2 is now a margin gate only.)
    pub stage2_top_k: usize,
    /// Margin to the leader: the Stage-2 gate (L1+L2 score) and the finals cut (L3 screen).
    pub stage2_leader_margin: f64,
    /// L3 repeats per task for finalists (the screen is repeat 0).
    pub stage3_repeats: u32,
    pub max_loop_repeats: u32,
    pub max_same_tool_repeats: u32,
    /// Agent turn caps per task level; 0 (the default) = no cap. The run's time budget is
    /// what bounds a run: a cap stopped slow, careful models making progress (live, C07 at
    /// 150 turns with most of the budget left) and favors fewer, longer turns. A run stopped
    /// by a cap is `turn_limit`; raising or removing a cap re-runs those it would no longer
    /// stop (at msd start).
    pub max_turns_l1: u32,
    pub max_turns_l2: u32,
    pub max_turns_l3: u32,
    /// Normalized run clock (see msd budget.rs): LLM time is charged as if the model ran at
    /// these speeds (or real time, if shorter), so a task's timeout_secs gives slower models
    /// the same amount of work.
    pub llm_ref_prefill_tok_s: f64,
    pub llm_ref_decode_tok_s: f64,
    /// Hard real-time cap on a run, as a multiple of the real time its timeout_secs takes at
    /// the model's own speed (see `budget::clock_verdict`).
    pub run_wall_cap_factor: f64,

    // Artifact discovery & auth
    pub trusted_quantizers: Vec<String>,
    pub hf_token: Option<String>,
    pub hf_token_path: Option<PathBuf>,

    // Pinned images & suites
    pub sandbox_image: String,
    pub opencode_version: String,
    pub llama_cpu_image: String,
    pub llama_cuda_image: String,
    pub llama_vulkan_image: String,
    pub extra_suite_dirs: Vec<PathBuf>,
}

impl Default for MsConfig {
    fn default() -> Self {
        Self {
            data_root: default_data_root(),
            runtime_dir: default_runtime_dir(),
            idle_timeout_secs: 4 * 3600,
            allow_root_fs: false,

            max_model_cache_gb: 0,
            min_free_disk_gb: 20,
            min_free_disk_pct: 10,
            max_prefetch_models: 2,
            enabled_devices: Vec::new(),
            prefetch_during_cpu_runs: false,
            download_concurrency: 4,
            max_runs_storage_gb: 10,
            min_docker_free_gb: 3,
            max_log_bytes: 64 * 1024 * 1024,
            delete_models_on_complete: false,
            keep_top_n_models: 3,

            default_quants: vec!["Q4_K_M".to_string(), "Q8_0".to_string()],
            // Always maximize coding context window: 0 = uncapped (target full native context
            // clamped only by VRAM/RAM fit >= min_ctx) with q8_0 KV cache.
            default_ctx: 0,
            min_ctx: 16_384,
            ctx_auto_fit: true,
            default_kv_cache_type: "q8_0".to_string(),
            default_flash_attn: true,
            default_temperature: 0.2,
            default_top_p: 0.95,
            default_seed: 42,

            l1_fail_fast_failures: 2,
            l1_min_pass_rate: 0.95,
            stage2_top_k: 3,
            stage2_leader_margin: 0.15,
            stage3_repeats: 3,
            max_loop_repeats: 4,
            max_same_tool_repeats: 8,
            max_turns_l1: 0,
            max_turns_l2: 0,
            max_turns_l3: 0,
            llm_ref_prefill_tok_s: 2000.0,
            llm_ref_decode_tok_s: 250.0,
            run_wall_cap_factor: 4.0,

            trusted_quantizers: vec![
                "ggml-org".to_string(),
                "unsloth".to_string(),
                "bartowski".to_string(),
                "lmstudio-community".to_string(),
                "Qwen".to_string(),
                "mistralai".to_string(),
            ],
            hf_token: None,
            hf_token_path: None,

            sandbox_image: DEFAULT_SANDBOX_IMAGE.to_string(),
            opencode_version: DEFAULT_OPENCODE_VERSION.to_string(),
            llama_cpu_image: DEFAULT_LLAMA_CPU_IMAGE.to_string(),
            llama_cuda_image: DEFAULT_LLAMA_CUDA_IMAGE.to_string(),
            llama_vulkan_image: DEFAULT_LLAMA_VULKAN_IMAGE.to_string(),
            extra_suite_dirs: Vec::new(),
        }
    }
}

impl MsConfig {
    pub fn load() -> Result<Self> {
        let cfg_path = default_config_path();
        Self::load_from(&cfg_path)
    }

    pub fn load_from(path: &Path) -> Result<Self> {
        let mut cfg = if path.exists() {
            let raw = std::fs::read_to_string(path)
                .with_context(|| format!("reading config {}", path.display()))?;
            toml::from_str::<MsConfig>(&raw)
                .with_context(|| format!("parsing config {}", path.display()))?
        } else {
            MsConfig::default()
        };

        if let Ok(env_root) = std::env::var("MODELSEEK_DATA_ROOT")
            && !env_root.is_empty()
        {
            cfg.data_root = PathBuf::from(env_root);
        }
        if let Ok(env_rt) = std::env::var("MODELSEEK_RUNTIME_DIR")
            && !env_rt.is_empty()
        {
            cfg.runtime_dir = PathBuf::from(env_rt);
        }
        if let Ok(env_allow) = std::env::var("MODELSEEK_ALLOW_ROOT_FS")
            && (env_allow == "1" || env_allow.eq_ignore_ascii_case("true"))
        {
            cfg.allow_root_fs = true;
        }
        apply_enabled_devices_override(
            &mut cfg,
            std::env::var("MODELSEEK_ENABLED_DEVICES").ok().as_deref(),
        )?;
        Ok(cfg)
    }

    /// Whether msd may run (and download for) work on `device`.
    pub fn device_enabled(&self, device: crate::types::HardwareTarget) -> bool {
        self.enabled_devices.is_empty() || self.enabled_devices.contains(&device)
    }

    pub fn db_path(&self) -> PathBuf {
        self.data_root.join("modelseek.db")
    }

    pub fn models_cache_dir(&self) -> PathBuf {
        self.data_root.join("cache").join("models")
    }

    pub fn toolchains_cache_dir(&self) -> PathBuf {
        self.data_root.join("cache").join("toolchains")
    }

    pub fn configs_dir(&self) -> PathBuf {
        self.data_root.join("configs")
    }

    pub fn runs_dir(&self) -> PathBuf {
        self.data_root.join("runs")
    }

    pub fn work_dir(&self) -> PathBuf {
        self.data_root.join("work")
    }

    pub fn logs_dir(&self) -> PathBuf {
        self.data_root.join("logs")
    }

    pub fn external_suites_dir(&self) -> PathBuf {
        self.data_root.join("suites")
    }

    pub fn socket_path(&self) -> PathBuf {
        self.runtime_dir.join("msd.sock")
    }

    pub fn lock_path(&self) -> PathBuf {
        self.runtime_dir.join("msd.lock")
    }

    pub fn pid_path(&self) -> PathBuf {
        self.runtime_dir.join("msd.pid")
    }

    pub fn resolve_hf_token(&self) -> Option<String> {
        if let Some(ref t) = self.hf_token {
            let trimmed = t.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
        if let Ok(t) = std::env::var("HF_TOKEN") {
            let trimmed = t.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
        let path = self
            .hf_token_path
            .clone()
            .unwrap_or_else(|| home_dir().join(".cache").join("huggingface").join("token"));
        std::fs::read_to_string(path)
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    }
}

pub fn home_dir() -> PathBuf {
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp"))
}

/// Apply a MODELSEEK_ENABLED_DEVICES value. Unset or blank means no override (like the other
/// env overrides), so a wrapper exporting an empty variable cannot re-enable devices the
/// config file disabled.
fn apply_enabled_devices_override(cfg: &mut MsConfig, env: Option<&str>) -> Result<()> {
    if let Some(v) = env.map(str::trim).filter(|v| !v.is_empty()) {
        cfg.enabled_devices = parse_device_list(v).context("parsing MODELSEEK_ENABLED_DEVICES")?;
    }
    Ok(())
}

/// Parse a comma-separated device list (`gpu:nvidia, cpu`); empty string = all devices.
pub fn parse_device_list(s: &str) -> Result<Vec<crate::types::HardwareTarget>> {
    s.split(',')
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .map(|p| p.parse().map_err(|e: String| anyhow::anyhow!(e)))
        .collect()
}

pub fn default_config_path() -> PathBuf {
    std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| home_dir().join(".config"))
        .join("modelseek")
        .join("config.toml")
}

pub fn default_data_root() -> PathBuf {
    std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| home_dir().join(".local").join("share"))
        .join("modelseek")
}

pub fn default_runtime_dir() -> PathBuf {
    std::env::var_os("XDG_RUNTIME_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/tmp"))
        .join("modelseek")
}

#[cfg(test)]
mod enabled_devices_tests {
    use super::*;
    use crate::types::HardwareTarget;

    #[test]
    fn empty_means_all_devices() {
        let cfg = MsConfig::default();
        assert!(cfg.enabled_devices.is_empty());
        for d in HardwareTarget::mvp_targets() {
            assert!(cfg.device_enabled(*d));
        }
    }

    #[test]
    fn toml_list_limits_devices() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("config.toml");
        std::fs::write(&p, "enabled_devices = [\"gpu:nvidia\"]\n").unwrap();
        let cfg = MsConfig::load_from(&p).unwrap();
        assert!(cfg.device_enabled(HardwareTarget::GpuNvidia));
        assert!(!cfg.device_enabled(HardwareTarget::GpuIntel));
        assert!(!cfg.device_enabled(HardwareTarget::Cpu));
    }

    #[test]
    fn env_list_parses_and_rejects_unknown() {
        assert_eq!(
            parse_device_list("gpu:nvidia, cpu").unwrap(),
            vec![HardwareTarget::GpuNvidia, HardwareTarget::Cpu]
        );
        assert!(parse_device_list("gpu:nvidia,tpu").is_err());
        assert!(parse_device_list("").unwrap().is_empty());
    }

    #[test]
    fn blank_env_override_keeps_the_config_file_list() {
        // A wrapper exporting MODELSEEK_ENABLED_DEVICES="${UNSET}" must not re-enable devices
        // the config file disabled (blank = no override, like the other env overrides).
        let mut cfg = MsConfig {
            enabled_devices: vec![HardwareTarget::GpuNvidia],
            ..MsConfig::default()
        };
        apply_enabled_devices_override(&mut cfg, Some("  ")).unwrap();
        assert_eq!(cfg.enabled_devices, vec![HardwareTarget::GpuNvidia]);
        apply_enabled_devices_override(&mut cfg, Some("cpu")).unwrap();
        assert_eq!(cfg.enabled_devices, vec![HardwareTarget::Cpu]);
        apply_enabled_devices_override(&mut cfg, None).unwrap();
        assert_eq!(cfg.enabled_devices, vec![HardwareTarget::Cpu]);
    }

    #[test]
    fn context_rungs_scale_without_hardcoded_ceiling() {
        assert_eq!(
            context_rungs(262_144, 16_384),
            vec![
                262_144, 196_608, 131_072, 98_304, 65_536, 49_152, 32_768, 24_576, 16_384
            ]
        );
        assert_eq!(
            context_rungs(1_048_576, 262_144),
            vec![1_048_576, 786_432, 524_288, 393_216, 262_144]
        );
        // Arbitrary multi-million context works with no upper bound
        let r4m = context_rungs(4_194_304, 524_288);
        assert_eq!(r4m.first(), Some(&4_194_304));
        assert!(r4m.contains(&2_097_152));
        assert!(r4m.contains(&1_048_576));
        assert_eq!(r4m.last(), Some(&524_288));
        assert!(r4m.windows(2).all(|w| w[0] > w[1]));

        // target_context_cap: 0 = uncapped native context, non-zero = explicit cap
        assert_eq!(target_context_cap(0, Some(1_048_576)), 1_048_576);
        assert_eq!(target_context_cap(0, Some(4_194_304)), 4_194_304);
        assert_eq!(target_context_cap(0, None), FALLBACK_CTX);
        assert_eq!(target_context_cap(262_144, Some(1_048_576)), 262_144);
        assert_eq!(target_context_cap(262_144, Some(131_072)), 131_072);
    }
}
