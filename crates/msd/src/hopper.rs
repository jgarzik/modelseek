use crate::artifacts;
use crate::backend::RunningInference;
use crate::docker::{DockerCtl, WorkDirGuard};
use crate::evaluator::run_evaluator;
use crate::hw::{
    Feasibility, evaluate_feasibility, evaluate_hybrid_feasibility, recommended_cpu_threads,
};
use crate::logs::{RunLogWriter, compress_run_dir};
use crate::proxy::{LoopLimits, RunProxyHandle, RunSettings};
use crate::sandbox::run_sandbox;
use crate::settings_sources::CurrentSettings;
use crate::state::DaemonState;
use crate::suites::load_active_fixture;
use crate::telemetry::TelemetrySamplerHandle;
use anyhow::Result;
use chrono::Utc;
use ms_core::db_ro;
use ms_core::ipc::{
    AddModelItemResult, AddModelsRequest, AddModelsResponse, PatchModelRequest, RunControlRequest,
    RunsQuery,
};
use ms_core::types::{
    ActivePhase, ArtifactRecord, ConfigRecord, ConfigStatus, DaemonEvent, ExecMode, HardwareTarget,
    LogStream, ModelRecord, ModelStatus, RunRecord, RunStatus, RuntimeParams, TaskLevel,
    TaskRecord, compute_config_id,
};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};
use tracing::{error, info, warn};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkUnit {
    pub config_id: String,
    pub task_id: String,
    pub repeat_idx: u32,
    pub stage: u32,
}

/// Non-blocking mid-run hopper ingestion (`POST /v1/hopper/models`).
/// Inserts `models` rows immediately (`status = 'resolving'`) and spawns an async
/// metadata-only resolver task that expands feasible `configs` rows without touching weights.
pub async fn enqueue_models(
    st: Arc<DaemonState>,
    req: AddModelsRequest,
) -> Result<AddModelsResponse> {
    let now = Utc::now().to_rfc3339();
    let priority = req.priority.unwrap_or(100);
    let exec_mode = req.exec_mode.unwrap_or(ExecMode::Staged);
    let mut added = Vec::new();

    for spec in req.specs {
        let model_id = canonical_model_id(&spec);
        let display_name = short_display_name(&model_id);
        let model = ModelRecord {
            id: model_id.clone(),
            display_name,
            source_spec: spec.clone(),
            priority,
            status: ModelStatus::Resolving,
            error_message: None,
            added_at: now.clone(),
        };
        st.db.upsert_model(model).await?;
        st.emit_event(DaemonEvent::ModelAdded {
            ts_ms: Utc::now().timestamp_millis(),
            model_id: model_id.clone(),
            source_spec: spec.clone(),
        });

        added.push(AddModelItemResult {
            model_id: model_id.clone(),
            source_spec: spec.clone(),
            status: "resolving".to_string(),
        });

        // Spawn lightweight async metadata-only resolver
        let st_bg = st.clone();
        let quants_req = req.quants.clone().unwrap_or_default();
        let hw_req = req.hardware.clone();
        let ctx_req = req.context_size;
        let kv_req = req.kv_cache_type.clone();
        let no_start = req.no_start;

        tokio::spawn(async move {
            resolve_and_expand_model(
                st_bg, model_id, spec, quants_req, hw_req, ctx_req, kv_req, priority, exec_mode,
                no_start,
            )
            .await;
        });
    }

    Ok(AddModelsResponse {
        message: format!(
            "Queued {} model(s) for metadata resolution ({} mode).",
            added.len(),
            exec_mode.as_str()
        ),
        added,
    })
}

#[allow(clippy::too_many_arguments)]
async fn resolve_and_expand_model(
    st: Arc<DaemonState>,
    model_id: String,
    source_spec: String,
    quants_req: Vec<String>,
    hw_req: Option<Vec<HardwareTarget>>,
    explicit_ctx: Option<u32>,
    explicit_kv: Option<String>,
    priority: i32,
    exec_mode: ExecMode,
    no_start: bool,
) {
    let artifacts =
        match artifacts::resolve_model_artifacts(&st.cfg, &model_id, &source_spec, &quants_req)
            .await
        {
            Ok(a) => a,
            Err(e) => {
                error!(model_id = %model_id, error = %e, "artifact resolution failed");
                let _ = st
                    .db
                    .update_model_status(model_id, ModelStatus::Error, Some(e.to_string()))
                    .await;
                return;
            }
        };

    let hw_profile = st.hw_profile.read().await.clone();
    let targets: Vec<HardwareTarget> = hw_req.unwrap_or_else(|| {
        HardwareTarget::mvp_targets()
            .iter()
            .copied()
            .filter(|t| hw_profile.device(*t).map(|d| d.available).unwrap_or(false))
            .collect()
    });

    let mut feasible_count = 0usize;
    let mut skipped_count = 0usize;
    let now = Utc::now().to_rfc3339();
    let best_mode = quants_req.len() == 1 && quants_req[0].eq_ignore_ascii_case("best");

    if best_mode {
        for &target in &targets {
            let status = if no_start {
                ConfigStatus::Paused
            } else {
                ConfigStatus::Queued
            };
            let spec = ConfigSpec {
                model_id: &model_id,
                explicit_ctx,
                explicit_kv: explicit_kv.as_deref(),
                priority,
                exec_mode,
                status,
                now: &now,
            };
            if let Some((art, cfg_rec)) =
                best_config_for(&artifacts, &hw_profile, target, &st.cfg, &spec)
            {
                if let Err(e) = st.db.upsert_artifact(art.clone()).await {
                    error!(artifact_id = %art.id, error = %e, "failed to persist artifact");
                    continue;
                }
                feasible_count += 1;
                info!(
                    model_id = %model_id,
                    target = %target,
                    quant = %art.quantization,
                    size_gib = format!("{:.1}", art.size_bytes as f64 / (1024.0 * 1024.0 * 1024.0)),
                    ctx = cfg_rec.context_size,
                    hybrid = cfg_rec.runtime_params.hybrid_offload,
                    "selected the most precise fitting artifact"
                );
                let _ = st.db.upsert_config(cfg_rec).await;
            } else {
                skipped_count += 1;
                warn!(model_id = %model_id, target = %target, "no GGUF quantization fits target hardware");
            }
        }
    } else {
        for art in artifacts {
            if let Err(e) = st.db.upsert_artifact(art.clone()).await {
                error!(artifact_id = %art.id, error = %e, "failed to persist artifact");
                continue;
            }

            for &target in &targets {
                let image_name = match target {
                    HardwareTarget::Cpu => st.cfg.llama_cpu_image.clone(),
                    HardwareTarget::GpuNvidia => st.cfg.llama_cuda_image.clone(),
                    HardwareTarget::GpuIntel => st.cfg.llama_vulkan_image.clone(),
                    HardwareTarget::NpuIntel => "openvino".to_string(),
                };

                // Default Vulkan (gpu:intel) to f16 KV + flash_attn=off to avoid Intel ANV
                // quantized-KV logit corruption / premature EOS, unless user overrides --kv.
                let kv_cache_type = explicit_kv.clone().unwrap_or_else(|| {
                    if target == HardwareTarget::GpuIntel {
                        "f16".to_string()
                    } else {
                        st.cfg.default_kv_cache_type.clone()
                    }
                });
                let flash_attn = if target == HardwareTarget::GpuIntel {
                    false
                } else {
                    st.cfg.default_flash_attn
                };

                let feas = evaluate_feasibility(
                    &hw_profile,
                    target,
                    art.size_bytes,
                    art.gguf_meta.as_ref(),
                    explicit_ctx,
                    &st.cfg,
                    &kv_cache_type,
                );

                let (context_size, status, reason, hybrid) = match feas {
                    Feasibility::Feasible { context_size, .. } => {
                        feasible_count += 1;
                        let init_status = if no_start {
                            ConfigStatus::Paused
                        } else {
                            ConfigStatus::Queued
                        };
                        (context_size, init_status, None, false)
                    }
                    Feasibility::Skipped { reason } => {
                        // On NVIDIA dGPU, fall back to hybrid GPU+CPU offload (`--fit on`)
                        // when an explicit quant exceeds VRAM alone (e.g. large MoE or PLE models).
                        let hyb = if target == HardwareTarget::GpuNvidia {
                            Some(evaluate_hybrid_feasibility(
                                &hw_profile,
                                target,
                                art.size_bytes,
                                art.gguf_meta.as_ref(),
                                explicit_ctx,
                                &st.cfg,
                                &kv_cache_type,
                            ))
                        } else {
                            None
                        };
                        match hyb {
                            Some(Feasibility::Feasible { context_size, .. }) => {
                                feasible_count += 1;
                                let init_status = if no_start {
                                    ConfigStatus::Paused
                                } else {
                                    ConfigStatus::Queued
                                };
                                info!(
                                    model_id = %model_id,
                                    target = %target,
                                    quant = %art.quantization,
                                    ctx = context_size,
                                    "explicit quant exceeds VRAM; enabling hybrid GPU+CPU --fit on"
                                );
                                (context_size, init_status, None, true)
                            }
                            _ => {
                                skipped_count += 1;
                                (
                                    explicit_ctx.unwrap_or_else(|| {
                                        ms_core::config::target_context_cap(
                                            st.cfg.default_ctx,
                                            art.gguf_meta.as_ref().and_then(|m| m.context_length),
                                        )
                                    }),
                                    ConfigStatus::Skipped,
                                    Some(reason),
                                    false,
                                )
                            }
                        }
                    }
                };

                let runtime_params = RuntimeParams {
                    kv_cache_type: kv_cache_type.clone(),
                    flash_attn,
                    threads: if target == HardwareTarget::Cpu || hybrid {
                        Some(recommended_cpu_threads(hw_profile.cpu_cores))
                    } else {
                        None
                    },
                    ngl: if target == HardwareTarget::Cpu || hybrid {
                        0
                    } else {
                        999
                    },
                    hybrid_offload: hybrid,
                    temperature: st.cfg.default_temperature,
                    top_p: st.cfg.default_top_p,
                    seed: st.cfg.default_seed,
                };

                let cfg_id = compute_config_id(
                    &hw_profile.id,
                    &art.id,
                    target,
                    "llama.cpp",
                    &image_name,
                    context_size,
                    &runtime_params,
                );

                let cfg_rec = ConfigRecord {
                    id: cfg_id,
                    hardware_profile_id: hw_profile.id.clone(),
                    model_id: model_id.clone(),
                    artifact_id: art.id.clone(),
                    device: target,
                    backend: "llama.cpp".to_string(),
                    backend_image_digest: image_name,
                    context_size,
                    runtime_params,
                    chat_template_hash: art
                        .gguf_meta
                        .as_ref()
                        .and_then(|m| m.chat_template_hash.clone()),
                    exec_mode,
                    stage: 1,
                    status,
                    skip_or_fail_reason: reason,
                    priority,
                    created_at: now.clone(),
                    updated_at: now.clone(),
                    model_display_name: None,
                    quantization: Some(art.quantization.clone()),
                };
                let _ = st.db.upsert_config(cfg_rec).await;
            }
        }
    }

    let final_model_status = if feasible_count == 0 {
        ModelStatus::Completed
    } else if no_start {
        ModelStatus::Paused
    } else {
        ModelStatus::Active
    };
    let _ = st
        .db
        .update_model_status(model_id.clone(), final_model_status, None)
        .await;

    info!(
        model_id = %model_id,
        feasible = feasible_count,
        skipped = skipped_count,
        "resolved model into hopper configs"
    );
    st.emit_event(DaemonEvent::ModelResolved {
        ts_ms: Utc::now().timestamp_millis(),
        model_id,
        feasible_configs: feasible_count,
        skipped_configs: skipped_count,
    });
    st.schedule_notify.notify_waiters();
}

/// What a `--quant best` config is created with (besides the artifact and device).
pub struct ConfigSpec<'a> {
    pub model_id: &'a str,
    pub explicit_ctx: Option<u32>,
    pub explicit_kv: Option<&'a str>,
    pub priority: i32,
    pub exec_mode: ExecMode,
    pub status: ConfigStatus,
    pub now: &'a str,
}

/// The `--quant best` config of a model on `target`: its most precise fitting artifact (see
/// [`select_best_artifact_for_device`]) with the device's default runtime settings. None if no
/// artifact fits.
pub fn best_config_for<'a>(
    artifacts: &'a [ArtifactRecord],
    hw_profile: &ms_core::types::HardwareProfile,
    target: HardwareTarget,
    cfg: &ms_core::config::MsConfig,
    spec: &ConfigSpec,
) -> Option<(&'a ArtifactRecord, ConfigRecord)> {
    let image_name = match target {
        HardwareTarget::Cpu => cfg.llama_cpu_image.clone(),
        HardwareTarget::GpuNvidia => cfg.llama_cuda_image.clone(),
        HardwareTarget::GpuIntel => cfg.llama_vulkan_image.clone(),
        HardwareTarget::NpuIntel => "openvino".to_string(),
    };
    // Vulkan (gpu:intel): f16 KV and no flash attention (Intel ANV quantized-KV corruption).
    let kv_cache_type = spec.explicit_kv.map(str::to_string).unwrap_or_else(|| {
        if target == HardwareTarget::GpuIntel {
            "f16".to_string()
        } else {
            cfg.default_kv_cache_type.clone()
        }
    });
    let flash_attn = target != HardwareTarget::GpuIntel && cfg.default_flash_attn;
    let (art, context_size, hybrid) = select_best_artifact_for_device(
        artifacts,
        hw_profile,
        target,
        spec.explicit_ctx,
        cfg,
        &kv_cache_type,
    )?;
    let (ngl, threads) = if target == HardwareTarget::Cpu || hybrid {
        (0, Some(recommended_cpu_threads(hw_profile.cpu_cores)))
    } else {
        (999, None)
    };
    let runtime_params = RuntimeParams {
        kv_cache_type,
        flash_attn,
        threads,
        ngl,
        hybrid_offload: hybrid,
        temperature: cfg.default_temperature,
        top_p: cfg.default_top_p,
        seed: cfg.default_seed,
    };
    let id = compute_config_id(
        &hw_profile.id,
        &art.id,
        target,
        "llama.cpp",
        &image_name,
        context_size,
        &runtime_params,
    );
    Some((
        art,
        ConfigRecord {
            id,
            hardware_profile_id: hw_profile.id.clone(),
            model_id: spec.model_id.to_string(),
            artifact_id: art.id.clone(),
            device: target,
            backend: "llama.cpp".to_string(),
            backend_image_digest: image_name,
            context_size,
            runtime_params,
            chat_template_hash: art
                .gguf_meta
                .as_ref()
                .and_then(|m| m.chat_template_hash.clone()),
            exec_mode: spec.exec_mode,
            stage: 1,
            status: spec.status,
            skip_or_fail_reason: None,
            priority: spec.priority,
            created_at: spec.now.to_string(),
            updated_at: spec.now.to_string(),
            model_display_name: None,
            quantization: Some(art.quantization.clone()),
        },
    ))
}

/// The 8-bit quants span ranks 80 (UD-Q8_K_L) to 88 (FP8). Above that (16/32-bit) a file is no
/// more accurate than 8-bit for inference, at twice the size: such files rank just below
/// 8-bit, and above everything smaller.
const MIN_8BIT_RANK: u32 = 80;
const MAX_8BIT_RANK: u32 = 88;

/// Precision order for `--quant best`: 8-bit first, then 16-bit (then 32-bit), then 6-bit and
/// below, larger files first within a quant.
fn precision_key(a: &ArtifactRecord) -> (std::cmp::Reverse<u32>, u32, std::cmp::Reverse<u64>) {
    let (key, rank) = quant_precision(&a.quantization);
    (key, rank, std::cmp::Reverse(a.size_bytes))
}

/// A quant's place in the precision order (smaller is more precise; see [`precision_key`]).
fn quant_precision(quant: &str) -> (std::cmp::Reverse<u32>, u32) {
    let rank = ms_core::scoring::quant_rank(quant);
    let key = if rank > MAX_8BIT_RANK {
        MIN_8BIT_RANK - 1
    } else {
        rank
    };
    (std::cmp::Reverse(key), rank)
}

/// Whether a model whose configs on one device are `existing` should get a config on `best`,
/// its most precise fitting artifact there: only if it has a config there still taking part
/// (not dropped, errored or skipped), `best` is more precise than every such config, and no
/// config there is on `best`'s quant already (so one the user
/// dropped is not added back).
pub fn needs_precise_config(existing: &[&ConfigRecord], best: &ArtifactRecord) -> bool {
    // 8-bit and above are one class: as precise as each other for inference.
    let class = |q: &str| ms_core::scoring::quant_rank(q).min(MIN_8BIT_RANK);
    let best_class = class(&best.quantization);
    let same_quant = |c: &ConfigRecord| {
        c.artifact_id == best.id
            || c.quantization
                .as_deref()
                .is_some_and(|q| q.eq_ignore_ascii_case(&best.quantization))
    };
    let live: Vec<&ConfigRecord> = existing
        .iter()
        .copied()
        .filter(|c| {
            !matches!(
                c.status,
                ConfigStatus::Dropped | ConfigStatus::Error | ConfigStatus::Skipped
            )
        })
        .collect();
    !live.is_empty()
        && !existing.iter().any(|c| same_quant(c))
        && live.iter().all(|c| {
            c.quantization
                .as_deref()
                .is_none_or(|q| best_class > class(q))
        })
}

/// Give every model tested on a less precise quant than the most precise one that fits a
/// config on that quant (see [`needs_precise_config`]), queued at stage 1 alongside its
/// existing configs, whose results stand. A one-time pass (the user's decision for the models
/// already added): only models awaiting it (schema migration 5) are looked at, and each is
/// marked done once its quants were listed. Models added later chose their quants and are
/// left alone. Run in the background after startup (one Hugging Face listing per model).
/// Held models (paused, dropped, ...) wait for a later start; disabled devices are skipped.
pub async fn add_precise_configs(st: &Arc<DaemonState>) -> Result<usize> {
    let (models, all_cfgs) = st
        .db
        .read(|conn| Ok((db_ro::list_models(conn)?, db_ro::list_configs(conn)?)))
        .await?;
    let awaiting = st.db.models_awaiting_precise_check().await?;
    let hw_profile = st.hw_profile.read().await.clone();
    let enabled = &st.cfg.enabled_devices;
    let mut added = 0;
    for m in models.iter().filter(|m| {
        awaiting.contains(&m.id) && matches!(m.status, ModelStatus::Active | ModelStatus::Completed)
    }) {
        let mine: Vec<&ConfigRecord> = all_cfgs.iter().filter(|c| c.model_id == m.id).collect();
        let mut devices: Vec<HardwareTarget> = mine
            .iter()
            .filter(|c| c.status != ConfigStatus::Skipped)
            .map(|c| c.device)
            .filter(|d| enabled.is_empty() || enabled.contains(d))
            .collect();
        devices.sort_by_key(|d| d.as_str());
        devices.dedup();
        if devices.is_empty() {
            st.db.set_model_precise_checked(m.id.clone()).await?;
            continue;
        }
        let artifacts = match artifacts::resolve_model_artifacts(
            &st.cfg,
            &m.id,
            &m.source_spec,
            &["best".to_string()],
        )
        .await
        {
            Ok(a) => a,
            Err(e) => {
                warn!(model_id = %m.id, error = %e, "could not list quants; precise config not checked");
                continue;
            }
        };
        let now = Utc::now().to_rfc3339();
        for device in devices {
            let existing: Vec<&ConfigRecord> = mine
                .iter()
                .copied()
                .filter(|c| c.device == device)
                .collect();
            let spec = ConfigSpec {
                model_id: &m.id,
                explicit_ctx: None,
                explicit_kv: None,
                priority: m.priority,
                exec_mode: existing[0].exec_mode,
                status: ConfigStatus::Queued,
                now: &now,
            };
            let Some((art, rec)) = best_config_for(&artifacts, &hw_profile, device, &st.cfg, &spec)
            else {
                continue;
            };
            if !needs_precise_config(&existing, art) {
                continue;
            }
            // Config ids name the file, not the model: two models resolving to one file (e.g.
            // Inkling via its maker's repo and via ggml-org) share one, tested once. The add
            // re-checks the model (not paused or dropped since the snapshot) and the id.
            let (quant, ctx, hybrid) = (
                art.quantization.clone(),
                rec.context_size,
                rec.runtime_params.hybrid_offload,
            );
            if st.db.add_precise_config(art.clone(), rec).await? {
                info!(
                    model_id = %m.id,
                    device = %device,
                    quant = %quant,
                    ctx,
                    hybrid,
                    "added a config on the most precise quant that fits"
                );
                added += 1;
            }
        }
        st.db.set_model_precise_checked(m.id.clone()).await?;
    }
    if added > 0 {
        st.schedule_notify.notify_waiters();
    }
    Ok(added)
}

/// Upgrade existing configs that were artificially capped at the old 256K ceiling (`FALLBACK_CTX`)
/// when their model's native `context_length` is larger and fits in memory under the current
/// `cfg.default_ctx` (0 = uncapped).
///
/// - Unrun `queued` configs (0 rows in `runs`) are replaced in-place with the larger fitting
///   context and its canonical `config_id`.
/// - Configs that already have runs (e.g. `passed_l2`, `completed`) stay intact on the
///   leaderboard, and a full-context config is queued alongside them at Stage 1.
/// - Configs below 256K (memory-limited or explicit `--ctx`), paused/dropped models, disabled
///   devices, and configs that already have a larger-context sibling (including user-dropped) are
///   left untouched. Idempotent across restarts.
pub async fn upgrade_capped_contexts(
    db: &crate::db::Db,
    cfg: &ms_core::config::MsConfig,
    hw_profile: &ms_core::types::HardwareProfile,
) -> Result<usize> {
    let (models, all_cfgs, all_arts) = db
        .read(|conn| {
            Ok((
                db_ro::list_models(conn)?,
                db_ro::list_configs(conn)?,
                db_ro::list_artifacts(conn)?,
            ))
        })
        .await?;
    let active_models: std::collections::HashSet<&str> = models
        .iter()
        .filter(|m| matches!(m.status, ModelStatus::Active | ModelStatus::Completed))
        .map(|m| m.id.as_str())
        .collect();
    let art_map: std::collections::HashMap<&str, &ArtifactRecord> =
        all_arts.iter().map(|a| (a.id.as_str(), a)).collect();

    let now = Utc::now().to_rfc3339();
    let mut upgraded = 0;

    for c in &all_cfgs {
        if !active_models.contains(c.model_id.as_str()) {
            continue;
        }
        if !cfg.device_enabled(c.device) {
            continue;
        }
        if matches!(
            c.status,
            ConfigStatus::Dropped
                | ConfigStatus::Error
                | ConfigStatus::Skipped
                | ConfigStatus::Paused
        ) {
            continue;
        }
        // Only upgrade configs that hit the old hardcoded 256K cap, never explicit smaller --ctx.
        if c.context_size != ms_core::config::FALLBACK_CTX {
            continue;
        }
        let Some(art) = art_map.get(c.artifact_id.as_str()) else {
            continue;
        };
        let Some(native_ctx) = art.gguf_meta.as_ref().and_then(|m| m.context_length) else {
            continue;
        };
        if native_ctx <= c.context_size {
            continue;
        }

        // Re-evaluate in the config's own memory mode (full-device vs hybrid) so fast full-GPU
        // configs stay full-GPU while hybrid configs expand to their hybrid-fitting native context.
        let feas = if c.runtime_params.hybrid_offload {
            evaluate_hybrid_feasibility(
                hw_profile,
                c.device,
                art.size_bytes,
                art.gguf_meta.as_ref(),
                None,
                cfg,
                &c.runtime_params.kv_cache_type,
            )
        } else {
            evaluate_feasibility(
                hw_profile,
                c.device,
                art.size_bytes,
                art.gguf_meta.as_ref(),
                None,
                cfg,
                &c.runtime_params.kv_cache_type,
            )
        };
        let Feasibility::Feasible {
            context_size: new_ctx,
            ..
        } = feas
        else {
            continue;
        };
        if new_ctx <= c.context_size {
            continue;
        }

        // Skip if a config for this (model, artifact, device) already exists at >= new_ctx
        // (including Dropped, so a user-dropped full-context config is not added back).
        if all_cfgs.iter().any(|other| {
            other.model_id == c.model_id
                && other.artifact_id == c.artifact_id
                && other.device == c.device
                && other.context_size >= new_ctx
        }) {
            continue;
        }

        let new_id = compute_config_id(
            &c.hardware_profile_id,
            &c.artifact_id,
            c.device,
            &c.backend,
            &c.backend_image_digest,
            new_ctx,
            &c.runtime_params,
        );
        let new_cfg = ConfigRecord {
            id: new_id.clone(),
            hardware_profile_id: c.hardware_profile_id.clone(),
            model_id: c.model_id.clone(),
            artifact_id: c.artifact_id.clone(),
            device: c.device,
            backend: c.backend.clone(),
            backend_image_digest: c.backend_image_digest.clone(),
            context_size: new_ctx,
            runtime_params: c.runtime_params.clone(),
            chat_template_hash: c.chat_template_hash.clone(),
            exec_mode: c.exec_mode,
            stage: 1,
            status: ConfigStatus::Queued,
            skip_or_fail_reason: if c.status == ConfigStatus::Queued {
                c.skip_or_fail_reason.clone()
            } else {
                None
            },
            priority: c.priority,
            created_at: now.clone(),
            updated_at: now.clone(),
            model_display_name: None,
            quantization: c.quantization.clone(),
        };
        if let Some(replaced) = db
            .upgrade_config_context(c.id.clone(), new_cfg, c.status == ConfigStatus::Queued)
            .await?
        {
            info!(
                model_id = %c.model_id,
                old_config_id = %c.id,
                new_config_id = %new_id,
                old_ctx = c.context_size,
                new_ctx,
                replaced,
                "upgraded capped config to full fitting context"
            );
            upgraded += 1;
        }
    }
    Ok(upgraded)
}

/// Select the artifact to test on `target` (for `--quant best`): the most precise quant (see
/// [`precision_key`]) that fits, whether on the device alone or, on `gpu:nvidia`, split across
/// VRAM and system RAM (`--fit on`). Accuracy decides, not speed: a slower Q8_0 split across
/// GPU and CPU beats a Q4 that fits the GPU alone, since the run clock gives slow models the
/// same budget of work.
///
/// Context first: the full native context (or `cfg.default_ctx` when non-zero), else the
/// largest descending rung down to 64K at which a >= Q4 quant fits; within a context, the most
/// precise quant. Last resort: any recognized quant at `cfg.min_ctx`.
pub fn select_best_artifact_for_device<'a>(
    artifacts: &'a [ArtifactRecord],
    hw_profile: &ms_core::types::HardwareProfile,
    target: HardwareTarget,
    explicit_ctx: Option<u32>,
    cfg: &ms_core::config::MsConfig,
    kv_cache_type: &str,
) -> Option<(&'a ArtifactRecord, u32, bool)> {
    const MIN_Q4_RANK: u32 = 40;
    const STEP_DOWN_FLOOR: u32 = 65_536;

    let mut ranked: Vec<&ArtifactRecord> = artifacts.iter().collect();
    ranked.sort_by_key(|a| precision_key(a));

    let target_cap_for = |art: &ArtifactRecord| -> u32 {
        let model_max = art.gguf_meta.as_ref().and_then(|m| m.context_length);
        match explicit_ctx {
            Some(c) => model_max.map_or(c, |m| c.min(m)),
            None => ms_core::config::target_context_cap(cfg.default_ctx, model_max),
        }
    };

    // The most precise quant of at least `min_rank` that fits at `min_ctx_fn` or more: on the
    // device alone if it fits there, else split across GPU and RAM (gpu:nvidia only).
    let try_fit = |min_rank: u32,
                   min_ctx_fn: &dyn Fn(&ArtifactRecord) -> u32|
     -> Option<(&'a ArtifactRecord, u32, bool)> {
        for art in &ranked {
            if ms_core::scoring::quant_rank(&art.quantization) < min_rank {
                continue;
            }
            let min_req = min_ctx_fn(art);
            let meta = art.gguf_meta.as_ref();
            if let Feasibility::Feasible { context_size, .. } = evaluate_feasibility(
                hw_profile,
                target,
                art.size_bytes,
                meta,
                explicit_ctx,
                cfg,
                kv_cache_type,
            ) && context_size >= min_req
            {
                return Some((art, context_size, false));
            }
            if target == HardwareTarget::GpuNvidia
                && let Feasibility::Feasible { context_size, .. } = evaluate_hybrid_feasibility(
                    hw_profile,
                    target,
                    art.size_bytes,
                    meta,
                    explicit_ctx,
                    cfg,
                    kv_cache_type,
                )
                && context_size >= min_req
            {
                return Some((art, context_size, true));
            }
        }
        None
    };

    if let Some(hit) = try_fit(MIN_Q4_RANK, &|a| target_cap_for(a)) {
        return Some(hit);
    }
    let max_cap = ranked
        .iter()
        .map(|a| target_cap_for(a))
        .max()
        .unwrap_or(ms_core::config::FALLBACK_CTX);
    for floor in ms_core::config::context_rungs(max_cap, STEP_DOWN_FLOOR)
        .into_iter()
        .skip(1)
    {
        if let Some(hit) = try_fit(MIN_Q4_RANK, &|a| target_cap_for(a).min(floor)) {
            return Some(hit);
        }
    }
    try_fit(0, &|_| cfg.min_ctx)
}

/// Resume a paused model. Its configs that finished Stage 2 while it was paused (or before)
/// were skipped by startup retro-promotion, so re-run it now that the model takes part again:
/// otherwise they would miss L3 tasks added since and be ranked on fewer tasks.
async fn resume_model(
    db: &crate::db::Db,
    cfg: &ms_core::config::MsConfig,
    model_id: &str,
) -> Result<()> {
    db.update_model_status(model_id.to_string(), ModelStatus::Active, None)
        .await?;
    db.set_model_configs_status(
        model_id.to_string(),
        vec![ConfigStatus::Paused],
        ConfigStatus::Queued,
    )
    .await?;
    retro_promote_into_stage3(db, cfg).await?;
    Ok(())
}

/// Whether the worker's current download, load or run belongs to `model_id`.
async fn active_work_is_model(st: &Arc<DaemonState>, model_id: &str) -> bool {
    let Some(aid) = st.active_artifact_id.read().await.clone() else {
        return false;
    };
    st.db
        .read(move |conn| db_ro::get_artifact(conn, &aid))
        .await
        .ok()
        .flatten()
        .is_some_and(|a| a.model_id == model_id)
}

/// Mark a config `error` for a load-check fault, only if it is still Running: a pause or drop
/// made while the check ran stands. Returns whether it was marked.
async fn mark_load_fault(st: &Arc<DaemonState>, config_id: &str, fault: String) -> bool {
    st.db
        .fail_config_if_running(config_id.to_string(), fault)
        .await
        .unwrap_or(false)
}

/// Check a freshly loaded server before scoring with it (see [`crate::load_check`]). Returns
/// why the config must not be scored on it: a context smaller than the config's, or tool calls
/// the server leaves unparsed (a harness fault that would score as the model failing). A probe
/// that cannot run, or a model that just does not call the tool, is logged and not held
/// against the config.
async fn check_loaded_inference(
    st: &Arc<DaemonState>,
    inf: &RunningInference,
    cfg_rec: &ConfigRecord,
) -> Option<String> {
    let aid = cfg_rec.artifact_id.clone();
    let art = st
        .db
        .read(move |conn| db_ro::get_artifact(conn, &aid))
        .await
        .ok()
        .flatten()?;
    let settings =
        match crate::settings_sources::current_settings(&st.cfg, &st.db, cfg_rec, &art, 0).await {
            Some(cur) => cur.settings,
            None => RunSettings {
                model: config_model_settings(&cfg_rec.model_id, &art.hf_repo),
                seed: 0,
                sampling: None,
            },
        };
    let (served, smoke) = match crate::load_check::probe(&inf.endpoint, &settings).await {
        Ok(r) => r,
        Err(e) => {
            warn!(config_id = %cfg_rec.id, error = %e, "load check could not run; continuing");
            return None;
        }
    };
    if let Some(why) = crate::load_check::context_shortfall(cfg_rec.context_size, served) {
        return Some(why);
    }
    use crate::load_check::ToolSmoke;
    match smoke {
        ToolSmoke::Parsed { reasoning } => {
            info!(config_id = %cfg_rec.id, reasoning, served_ctx = ?served, "load check passed: tool call parsed");
            None
        }
        ToolSmoke::NoCall { reasoning } => {
            warn!(config_id = %cfg_rec.id, reasoning, "load check: the model did not call the tool (its choice); continuing");
            None
        }
        ToolSmoke::Inconclusive => {
            warn!(config_id = %cfg_rec.id, "load check: reply cut off at the token cap; continuing");
            None
        }
        ToolSmoke::Rejected { status, excerpt } => Some(format!(
            "llama-server rejected a request with tools (HTTP {status}; chat template or tool \
             parser error): {excerpt}"
        )),
        ToolSmoke::Leaked { place, excerpt } => Some(format!(
            "tool call left unparsed in the reply's {place} (chat template or llama.cpp tool \
             parser does not handle this model's format): {excerpt}"
        )),
    }
}

/// Whether a config is still Running (not paused or dropped since the worker took it).
async fn config_still_running(st: &Arc<DaemonState>, config_id: &str) -> bool {
    let id = config_id.to_string();
    st.db
        .read(move |conn| db_ro::get_config(conn, &id))
        .await
        .ok()
        .flatten()
        .is_some_and(|c| c.status == ConfigStatus::Running)
}

/// After a run: set a config that is still Running back to its stage's runnable status, so
/// stage evaluation sees clean state. Returns false, changing nothing, if it was paused or
/// dropped meanwhile.
async fn restore_after_run(st: &Arc<DaemonState>, config_id: &str, stage: u32) -> Result<bool> {
    let restore_status = match stage {
        1 => ConfigStatus::Queued,
        2 => ConfigStatus::PassedL1,
        _ => ConfigStatus::PassedL2,
    };
    st.db
        .set_config_status_if(
            config_id.to_string(),
            vec![ConfigStatus::Running],
            restore_status,
            Some(stage),
        )
        .await
}

pub async fn patch_model(
    st: &Arc<DaemonState>,
    model_id: &str,
    req: PatchModelRequest,
) -> Result<()> {
    match req.action.as_str() {
        "pause" => {
            st.db
                .update_model_status(model_id.to_string(), ModelStatus::Paused, None)
                .await?;
            // The config mid-run (or mid-download) too: the worker's status reset after the
            // run only applies to a config still Running, so the pause sticks.
            st.db
                .set_model_configs_status(
                    model_id.to_string(),
                    vec![
                        ConfigStatus::Queued,
                        ConfigStatus::Fetching,
                        ConfigStatus::Running,
                        ConfigStatus::PassedL1,
                        ConfigStatus::PassedL2,
                    ],
                    ConfigStatus::Paused,
                )
                .await?;
            // Stop its in-flight run (re-run on resume), not anyone else's.
            if active_work_is_model(st, model_id).await {
                st.active_cancel.notify_waiters();
            }
        }
        "resume" => {
            resume_model(&st.db, &st.cfg, model_id).await?;
            st.schedule_notify.notify_waiters();
        }
        "drop" => {
            st.db
                .update_model_status(model_id.to_string(), ModelStatus::Dropped, None)
                .await?;
            st.db
                .set_model_configs_status(
                    model_id.to_string(),
                    vec![
                        ConfigStatus::Queued,
                        ConfigStatus::Fetching,
                        ConfigStatus::Running,
                        ConfigStatus::Paused,
                        ConfigStatus::PassedL1,
                        ConfigStatus::PassedL2,
                    ],
                    ConfigStatus::Dropped,
                )
                .await?;
            if active_work_is_model(st, model_id).await {
                st.active_cancel.notify_waiters();
            }
            if st
                .current_snapshot()
                .prefetch
                .as_ref()
                .map(|p| p.model_id.as_str())
                == Some(model_id)
            {
                st.prefetch_cancel.notify_waiters();
            }
            let _ = artifacts::reap_unreferenced_models(st, None).await;
        }
        "prioritize" => {
            let p = req.priority.unwrap_or(200);
            st.db.update_model_priority(model_id.to_string(), p).await?;
            st.schedule_notify.notify_waiters();
        }
        other => anyhow::bail!("unknown model action '{other}'"),
    }
    Ok(())
}

pub async fn handle_run_control(st: &Arc<DaemonState>, req: RunControlRequest) -> Result<()> {
    match req.action.as_str() {
        "pause" => {
            st.paused.store(true, Ordering::Relaxed);
            st.set_phase(ActivePhase::Paused {
                since_ms: Utc::now().timestamp_millis(),
            });
        }
        "start" | "resume" => {
            st.paused.store(false, Ordering::Relaxed);
            st.schedule_notify.notify_waiters();
        }
        "cancel" => {
            st.active_cancel.notify_waiters();
        }
        other => anyhow::bail!("unknown control action '{other}'"),
    }
    Ok(())
}

/// Active warm inference container context for config-locality scheduling.
#[derive(Debug, Clone, Copy)]
pub struct WarmContext<'a> {
    pub config_id: &'a str,
    pub stage: u32,
}

/// Configs on devices msd may use (`enabled_devices`; empty = all). Others stay queued but
/// are neither scheduled nor prefetched for.
fn on_enabled_devices(configs: Vec<ConfigRecord>, enabled: &[HardwareTarget]) -> Vec<ConfigRecord> {
    configs
        .into_iter()
        .filter(|c| enabled.is_empty() || enabled.contains(&c.device))
        .collect()
}

/// The active tasks the scheduler may pick from (all but quarantined ones).
fn schedulable_tasks(tasks: Vec<TaskRecord>, quarantined: &HashSet<String>) -> Vec<TaskRecord> {
    tasks
        .into_iter()
        .filter(|t| !quarantined.contains(&t.id))
        .collect()
}

/// Deterministic serial priority selector (design.md §4.3 & §4.13):
/// 1. Config locality first within active stage (avoid tearing down a warm container).
/// 2. Stage-1-First newcomer preemption (Stage 1 before Stage 2 before Stage 3).
/// 3. Priority DESC, then artifact-grouped locality (prefer cached/same artifact so a
///    downloaded GGUF finishes all its devices before moving on and auto-deleting),
///    then device order (gpu:nvidia -> gpu:intel -> cpu), then created_at ASC.
pub fn select_next_work_unit(
    configs: &[ConfigRecord],
    tasks: &[TaskRecord],
    runs: &[RunRecord],
    cached_artifact_ids: &HashSet<String>,
    warm: Option<WarmContext<'_>>,
    last_artifact_id: Option<&str>,
    stage3_repeats: u32,
) -> Option<WorkUnit> {
    // Configs with work now; finals wait for every screen (see schedulable_configs).
    let runnable = schedulable_configs(configs, tasks, runs, stage3_repeats);
    if runnable.is_empty() || tasks.is_empty() {
        return None;
    }

    // 1. Locality: the warm config keeps going on its loaded weights. Within a stage always;
    //    across a stage boundary (L1 -> L2 -> L3) unless strictly higher-priority work waits,
    //    so a model is never downloaded, run through L1/L2 and then left before its L3.
    if let Some(w) = warm
        && let Some(wcfg) = runnable.iter().find(|c| c.id == w.config_id)
        && let Some(wu) = next_task_for_config(wcfg, tasks, runs, stage3_repeats)
    {
        let same_stage = active_stage(wcfg) == w.stage;
        let outranked = runnable.iter().any(|c| {
            c.priority > wcfg.priority
                && next_task_for_config(c, tasks, runs, stage3_repeats).is_some()
        });
        if same_stage || !outranked {
            return Some(wu);
        }
    }
    // 2. Ranking: see work_order.
    let started: HashSet<&str> = runs
        .iter()
        .filter(|r| r.status.is_finished())
        .map(|r| r.config_id.as_str())
        .collect();
    let mut sorted = runnable;
    sorted.sort_by(|a, b| work_order(a, b, cached_artifact_ids, &started, last_artifact_id));
    for cfg in sorted {
        if let Some(wu) = next_task_for_config(cfg, tasks, runs, stage3_repeats) {
            return Some(wu);
        }
    }
    None
}

/// Scheduling order shared by the serial worker and the prefetcher (so the prefetcher downloads
/// what will actually run next):
/// priority DESC (an explicit higher priority preempts at stage boundaries),
/// then the artifact just used (its other configs run while its weights are hot),
/// then a started model whose weights are on disk (finish its L1 -> L2 -> L3 before the next
/// model, also after a restart when nothing is warm),
/// then any cached artifact (e.g. the prefetched next model) before downloading,
/// then Stage ASC (Stage-1-First among uncached peers), created_at ASC, device order
/// (gpu:nvidia -> gpu:intel -> cpu), artifact id.
fn work_order(
    a: &ConfigRecord,
    b: &ConfigRecord,
    cached: &HashSet<String>,
    started: &HashSet<&str>,
    last_artifact_id: Option<&str>,
) -> std::cmp::Ordering {
    let key = |c: &ConfigRecord| {
        let is_cached = cached.contains(&c.artifact_id);
        (
            last_artifact_id == Some(c.artifact_id.as_str()),
            is_cached && started.contains(c.id.as_str()),
            is_cached,
        )
    };
    let (a_same, a_resume, a_cached) = key(a);
    let (b_same, b_resume, b_cached) = key(b);
    b.priority
        .cmp(&a.priority)
        .then_with(|| b_same.cmp(&a_same))
        .then_with(|| b_resume.cmp(&a_resume))
        .then_with(|| b_cached.cmp(&a_cached))
        .then_with(|| active_stage(a).cmp(&active_stage(b)))
        .then_with(|| a.created_at.cmp(&b.created_at))
        .then_with(|| a.device.cmp(&b.device))
        .then_with(|| a.artifact_id.cmp(&b.artifact_id))
}

/// Wait after `consecutive` failed run attempts in a row before the next: 5 s doubling to 5
/// min. A run that fails before it starts (e.g. a DB error) is picked again at once otherwise,
/// and the worker spins.
fn run_error_backoff(consecutive: u32) -> Duration {
    if consecutive == 0 {
        return Duration::ZERO;
    }
    let secs = 5u64.saturating_mul(1u64 << (consecutive - 1).min(10));
    Duration::from_secs(secs.min(300))
}

fn active_stage(c: &ConfigRecord) -> u32 {
    match c.status {
        ConfigStatus::PassedL1 => 2,
        // PassedL2 at stage 3 is the L3 screen; at stage 4, the L3 repeats (finals).
        ConfigStatus::PassedL2 => c.stage.max(3),
        _ => c.stage.max(1),
    }
}

fn next_task_for_config(
    cfg: &ConfigRecord,
    tasks: &[TaskRecord],
    runs: &[RunRecord],
    stage3_repeats: u32,
) -> Option<WorkUnit> {
    let stage = active_stage(cfg);
    let level = match stage {
        1 => TaskLevel::L1,
        2 => TaskLevel::L2,
        _ => TaskLevel::L3,
    };
    // Stage 3 screens each L3 task once; Stage 4 (finalists) adds the remaining repeats.
    let repeats = if stage >= 4 { stage3_repeats.max(1) } else { 1 };

    let mut stage_tasks: Vec<&TaskRecord> = tasks.iter().filter(|t| t.level == level).collect();
    stage_tasks.sort_by(|a, b| a.id.cmp(&b.id));

    for rep in 0..repeats {
        for t in &stage_tasks {
            let done = runs.iter().any(|r| {
                r.config_id == cfg.id
                    && r.task_id == t.id
                    && r.repeat_idx == rep
                    && r.status.is_scored()
            });
            if !done {
                return Some(WorkUnit {
                    config_id: cfg.id.clone(),
                    task_id: t.id.clone(),
                    repeat_idx: rep,
                    stage,
                });
            }
        }
    }
    None
}

/// L1+L2 weighted pass rate (over attempted runs) of every non-disqualified config that has
/// finished all L2 tasks, best first.
fn stage2_scores(
    all_cfgs: &[ConfigRecord],
    tasks: &[TaskRecord],
    runs: &[RunRecord],
) -> Vec<(String, f64)> {
    let l2_ids: HashSet<&str> = tasks
        .iter()
        .filter(|t| t.level == TaskLevel::L2)
        .map(|t| t.id.as_str())
        .collect();
    // Only L1 and L2 runs: a config that already ran L3 tasks is ranked like its peers.
    let task_w: HashMap<&str, u32> = tasks
        .iter()
        .filter(|t| t.level != TaskLevel::L3)
        .map(|t| (t.id.as_str(), t.weight))
        .collect();
    let mut scores: Vec<(String, f64)> = Vec::new();
    for c in all_cfgs {
        let cr: Vec<&RunRecord> = runs
            .iter()
            .filter(|r| {
                r.config_id == c.id
                    && r.status.is_scored()
                    && task_w.contains_key(r.task_id.as_str())
            })
            .collect();
        let c_l2_done = cr
            .iter()
            .filter(|r| l2_ids.contains(r.task_id.as_str()))
            .count();
        if c_l2_done >= l2_ids.len() && c.status != ConfigStatus::Disqualified {
            let mut w_pass = 0.0;
            let mut w_tot = 0.0;
            for r in cr {
                let w = f64::from(*task_w.get(r.task_id.as_str()).unwrap_or(&1));
                w_tot += w;
                if r.passed == Some(true) {
                    w_pass += w;
                }
            }
            scores.push((c.id.clone(), if w_tot > 0.0 { w_pass / w_tot } else { 0.0 }));
        }
    }
    scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    scores
}

/// `(rank, score, leader_score)` of `config_id` within `scores` (rank is 0-based;
/// `usize::MAX` if absent).
fn stage2_standing(config_id: &str, scores: &[(String, f64)]) -> (usize, f64, f64) {
    let leader = scores.first().map(|x| x.1).unwrap_or(0.0);
    match scores.iter().position(|(id, _)| id == config_id) {
        Some(rank) => (rank, scores[rank].1, leader),
        None => (usize::MAX, 0.0, leader),
    }
}

/// Stage 2 -> Stage 3 gate: within `margin` of the L1+L2 leader. L1+L2 are a gate, not a
/// ranking (the top models all score 100% there); every config near the top is screened on L3.
fn stage2_gate(score: f64, leader: f64, margin: f64) -> bool {
    (leader - score) <= margin
}

/// L3 screen score (pass fraction of the repeat-0 run of every L3 task) of every config that
/// has finished its screen, best first.
fn l3_screen_scores(
    all_cfgs: &[ConfigRecord],
    tasks: &[TaskRecord],
    runs: &[RunRecord],
) -> Vec<(String, f64)> {
    let l3: HashSet<&str> = tasks
        .iter()
        .filter(|t| t.level == TaskLevel::L3)
        .map(|t| t.id.as_str())
        .collect();
    let mut scores: Vec<(String, f64)> = Vec::new();
    for c in all_cfgs {
        let screen: Vec<&RunRecord> = runs
            .iter()
            .filter(|r| {
                r.config_id == c.id
                    && r.repeat_idx == 0
                    && r.status.is_scored()
                    && l3.contains(r.task_id.as_str())
            })
            .collect();
        if l3.is_empty() || screen.len() < l3.len() {
            continue;
        }
        let passed = screen.iter().filter(|r| r.passed == Some(true)).count();
        scores.push((c.id.clone(), passed as f64 / l3.len() as f64));
    }
    scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    scores
}

/// Runnable configs with work to run now, as the scheduler sees them: finals (Stage 4) are held
/// back while any config still has L1, L2 or L3-screen work, so models are compared side by
/// side first. Shared by the serial worker and the prefetcher.
pub fn schedulable_configs<'a>(
    configs: &'a [ConfigRecord],
    tasks: &[TaskRecord],
    runs: &[RunRecord],
    stage3_repeats: u32,
) -> Vec<&'a ConfigRecord> {
    let mut with_work: Vec<&ConfigRecord> = configs
        .iter()
        .filter(|c| {
            c.status.is_runnable() && next_task_for_config(c, tasks, runs, stage3_repeats).is_some()
        })
        .collect();
    if with_work.iter().any(|c| active_stage(c) <= 3) {
        with_work.retain(|c| active_stage(c) <= 3);
    }
    with_work
}

/// The finals decision for configs that finished their L3 screen.
#[derive(Debug, Default, PartialEq)]
pub struct FinalsPlan {
    /// Go to Stage 4 for the remaining repeats.
    pub finalists: Vec<String>,
    /// Complete at Stage 3 with their screen result.
    pub screened_only: Vec<String>,
}

/// Decide finals for every config waiting at Stage 3 with its screen done, in one pass once no
/// config has L1, L2 or screen work left (None before that), so the outcome does not depend on
/// who finished first. A waiting config is a finalist if it is in the top `top_k` by L3 screen
/// score, or within `margin` of the best (brute-force configs always), among configs that can
/// still take part: not dropped, errored, skipped, disqualified or pruned, and not of a held
/// model. Configs already in or through finals count in the ranking.
#[allow(clippy::too_many_arguments)]
pub fn plan_finals(
    all_cfgs: &[ConfigRecord],
    tasks: &[TaskRecord],
    sched_tasks: &[TaskRecord],
    runs: &[RunRecord],
    held_models: &HashSet<String>,
    top_k: usize,
    margin: f64,
    stage3_repeats: u32,
) -> Option<FinalsPlan> {
    // Earlier work as the scheduler sees it (runnable configs of any model status, tasks
    // not quarantined), so no config is screened after the decision.
    let earlier_work = all_cfgs.iter().any(|c| {
        c.status.is_runnable()
            && active_stage(c) <= 3
            && next_task_for_config(c, sched_tasks, runs, stage3_repeats).is_some()
    });
    if earlier_work {
        return None;
    }
    Some(classify_stage3_finalists(
        all_cfgs,
        tasks,
        runs,
        held_models,
        top_k,
        margin,
        stage3_repeats,
    ))
}

/// Partition Stage-3 waiting configs into finalists and screened-only according to `top_k`,
/// `margin`, `stage3_repeats`, and `ExecMode::BruteForce`. Used both by [`plan_finals`] once
/// all screening is finished and by cache retention to pin in-contention finalists beforehand.
fn classify_stage3_finalists(
    all_cfgs: &[ConfigRecord],
    tasks: &[TaskRecord],
    runs: &[RunRecord],
    held_models: &HashSet<String>,
    top_k: usize,
    margin: f64,
    stage3_repeats: u32,
) -> FinalsPlan {
    let eligible: Vec<ConfigRecord> = all_cfgs
        .iter()
        .filter(|c| {
            !held_models.contains(&c.model_id)
                && !matches!(
                    c.status,
                    ConfigStatus::Dropped
                        | ConfigStatus::Error
                        | ConfigStatus::Skipped
                        | ConfigStatus::Disqualified
                        | ConfigStatus::Pruned
                        | ConfigStatus::Paused
                )
        })
        .cloned()
        .collect();
    let scores = l3_screen_scores(&eligible, tasks, runs);
    let leader = scores.first().map(|s| s.1).unwrap_or(0.0);
    let mut plan = FinalsPlan::default();
    for c in &eligible {
        // Waiting at Stage 3 (PassedL2, or Queued after its model was paused and resumed).
        if !(c.status.is_runnable() && active_stage(c) == 3) {
            continue;
        }
        let Some(rank) = scores.iter().position(|(id, _)| *id == c.id) else {
            continue; // screen not complete
        };
        let qualifies = stage3_repeats > 1
            && (c.exec_mode == ExecMode::BruteForce
                || rank < top_k
                || (leader - scores[rank].1) <= margin);
        if qualifies {
            plan.finalists.push(c.id.clone());
        } else {
            plan.screened_only.push(c.id.clone());
        }
    }
    plan
}

/// Config IDs currently waiting at Stage 3 that would qualify for Stage-4 finals under the
/// current L3 screen standings. Used by cache retention so finalists do not have their weights
/// evicted before finals run.
pub(crate) fn finalist_candidate_config_ids(
    all_cfgs: &[ConfigRecord],
    tasks: &[TaskRecord],
    runs: &[RunRecord],
    held_models: &HashSet<String>,
    top_k: usize,
    margin: f64,
    stage3_repeats: u32,
) -> HashSet<String> {
    classify_stage3_finalists(
        all_cfgs,
        tasks,
        runs,
        held_models,
        top_k,
        margin,
        stage3_repeats,
    )
    .finalists
    .into_iter()
    .collect()
}

/// Apply [`plan_finals`] (called by the serial worker between runs). Returns how many configs
/// moved.
async fn decide_finals(st: &Arc<DaemonState>) -> Result<usize> {
    let quarantined = st
        .quarantined_tasks
        .lock()
        .map(|q| q.clone())
        .unwrap_or_default();
    let devices = st.cfg.enabled_devices.clone();
    let (models, cfgs, tasks, runs) = st
        .db
        .read(move |conn| {
            Ok((
                db_ro::list_models(conn)?,
                on_enabled_devices(db_ro::list_configs(conn)?, &devices),
                db_ro::list_tasks(conn)?,
                db_ro::list_runs(
                    conn,
                    &RunsQuery {
                        model_id: None,
                        config_id: None,
                        status: None,
                        level: None,
                        limit: None,
                    },
                )?,
            ))
        })
        .await?;
    let held: HashSet<String> = models
        .iter()
        .filter(|m| !matches!(m.status, ModelStatus::Completed | ModelStatus::Active))
        .map(|m| m.id.clone())
        .collect();
    let sched_tasks = schedulable_tasks(tasks.clone(), &quarantined);
    let Some(plan) = plan_finals(
        &cfgs,
        &tasks,
        &sched_tasks,
        &runs,
        &held,
        st.cfg.stage2_top_k,
        st.cfg.stage2_leader_margin,
        st.cfg.stage3_repeats,
    ) else {
        return Ok(0);
    };
    // Writes are compare-and-set against the snapshot: a pause or drop landing meanwhile wins.
    let mut moved = 0;
    let mut completed = Vec::new();
    for id in &plan.finalists {
        let Some(c) = cfgs.iter().find(|c| c.id == *id) else {
            continue;
        };
        if !st
            .db
            .move_config_if(id.clone(), (c.status, c.stage), (ConfigStatus::PassedL2, 4))
            .await?
        {
            continue;
        }
        moved += 1;
        info!(config_id = %id, "L3 screen done: finalist, running the remaining repeats");
        // Repeats already on record (an upgrade from the one-stage L3, or a re-run of only a
        // screen run): nothing left to run, so finish now.
        let mut fin = c.clone();
        fin.status = ConfigStatus::PassedL2;
        fin.stage = 4;
        if next_task_for_config(&fin, &sched_tasks, &runs, st.cfg.stage3_repeats).is_none()
            && st
                .db
                .move_config_if(
                    id.clone(),
                    (ConfigStatus::PassedL2, 4),
                    (ConfigStatus::Completed, 4),
                )
                .await?
        {
            completed.push((c, "L3 finals done"));
        }
    }
    for id in &plan.screened_only {
        let Some(c) = cfgs.iter().find(|c| c.id == *id) else {
            continue;
        };
        if st
            .db
            .move_config_if(
                id.clone(),
                (c.status, c.stage),
                (ConfigStatus::Completed, 3),
            )
            .await?
        {
            moved += 1;
            completed.push((c, "L3 screen done; not a finalist"));
        }
    }
    for (c, reason) in completed {
        st.emit_event(DaemonEvent::ConfigTransition {
            ts_ms: Utc::now().timestamp_millis(),
            config_id: c.id.clone(),
            status: ConfigStatus::Completed,
            reason: Some(reason.into()),
        });
        update_parent_model_completion(st, &c.model_id).await;
    }
    Ok(moved)
}

/// Configs to (re-)open for Stage 3 after the L3 task set changed:
/// - `Completed` at Stage 2 because no L3 tasks existed then, and passing the normal
///   Stage-2 gate now (brute-force configs always qualify);
/// - `Completed` at Stage 3 but missing runs for L3 tasks registered since (the L3 suite
///   grew), so they finish the new tasks instead of being ranked with gaps.
///
/// Configs of models in `held_models` (dropped, paused, errored, resolving) are never
/// re-opened: the user took those models out of the campaign.
pub fn stage3_retro_promotions(
    all_cfgs: &[ConfigRecord],
    tasks: &[TaskRecord],
    runs: &[RunRecord],
    held_models: &std::collections::HashSet<String>,
    margin: f64,
    stage3_repeats: u32,
) -> Vec<String> {
    if !tasks.iter().any(|t| t.level == TaskLevel::L3) {
        return Vec::new();
    }
    let scores = stage2_scores(all_cfgs, tasks, runs);
    all_cfgs
        .iter()
        .filter(|c| c.status == ConfigStatus::Completed)
        .filter(|c| !held_models.contains(&c.model_id))
        .filter(|c| match c.stage {
            2 => {
                c.exec_mode == ExecMode::BruteForce || {
                    let (_, score, leader) = stage2_standing(&c.id, &scores);
                    stage2_gate(score, leader, margin)
                }
            }
            3 | 4 => next_task_for_config(c, tasks, runs, stage3_repeats).is_some(),
            _ => false,
        })
        .map(|c| c.id.clone())
        .collect()
}

/// Gates the re-run decision needs (from MsConfig).
pub struct RerunRules {
    pub l1_fail_fast: u32,
    pub l1_min_pass_rate: f64,
    pub margin: f64,
}

/// Runs of one config to re-run, and where the config goes back to.
#[derive(Debug, Clone, PartialEq)]
pub struct RerunPlan {
    pub config_id: String,
    pub model_id: String,
    pub run_ids: Vec<String>,
    pub reopen_status: ConfigStatus,
    pub reopen_stage: u32,
}

/// Failed runs that timed out under an older time rule (`budget_policy` unset = the plain wall
/// clock, or an earlier normalized-clock version than [`crate::budget::POLICY`]), per config,
/// where re-running them on the normalized clock could change the outcome:
/// - configs still in progress, or Completed at Stage 3: their score can change;
/// - Pruned, or Completed at Stage 2: only if counting those timeouts as passes would clear
///   the Stage-2 gate (within the margin of the leader);
/// - Disqualified at L1: only if, with those timeouts and the L1 tasks never run counted as
///   passes, it would clear both the fail-fast limit and the L1 pass-rate floor.
///
/// Skipped: held models (paused, dropped, ...), configs on devices outside `enabled` (empty =
/// all; they are looked at again once re-enabled), and configs that errored, were skipped or
/// dropped. The config re-opens at the lowest level among the runs to repeat, so the normal
/// stage machine re-runs them and re-applies its gates.
pub fn timed_out_reruns(
    all_cfgs: &[ConfigRecord],
    tasks: &[TaskRecord],
    runs: &[RunRecord],
    held_models: &std::collections::HashSet<String>,
    enabled: &[HardwareTarget],
    rules: &RerunRules,
) -> Vec<RerunPlan> {
    stale_limit_reruns(
        all_cfgs,
        tasks,
        runs,
        held_models,
        enabled,
        rules,
        |r, _| {
            r.status == RunStatus::Timeout
                && r.budget_policy.as_deref() != Some(crate::budget::POLICY)
        },
    )
}

/// Failed runs stopped by the agent's turn cap where the current cap (`caps`, per level L1,
/// L2, L3; 0 = no cap) would not have stopped them, per config, planned for re-running under
/// the same rule as [`timed_out_reruns`] (only where the outcome could change). A run stopped
/// at a cap that still applies stands.
pub fn turn_limited_reruns(
    all_cfgs: &[ConfigRecord],
    tasks: &[TaskRecord],
    runs: &[RunRecord],
    held_models: &std::collections::HashSet<String>,
    enabled: &[HardwareTarget],
    rules: &RerunRules,
    caps: [u32; 3],
) -> Vec<RerunPlan> {
    stale_limit_reruns(
        all_cfgs,
        tasks,
        runs,
        held_models,
        enabled,
        rules,
        |r, lvl| {
            let cap = match lvl {
                TaskLevel::L1 => caps[0],
                TaskLevel::L2 => caps[1],
                TaskLevel::L3 => caps[2],
            };
            r.status == RunStatus::TurnLimit
                && (cap == 0 || r.total_requests.unwrap_or(0) < u64::from(cap))
        },
    )
}

/// Failed runs that `is_stale` says ended on a limit that no longer applies, per config, where
/// re-running them could change the outcome (see [`timed_out_reruns`] for the rule).
fn stale_limit_reruns(
    all_cfgs: &[ConfigRecord],
    tasks: &[TaskRecord],
    runs: &[RunRecord],
    held_models: &std::collections::HashSet<String>,
    enabled: &[HardwareTarget],
    rules: &RerunRules,
    is_stale: impl Fn(&RunRecord, TaskLevel) -> bool,
) -> Vec<RerunPlan> {
    let level: HashMap<&str, TaskLevel> = tasks.iter().map(|t| (t.id.as_str(), t.level)).collect();
    let mut out = Vec::new();
    for c in all_cfgs {
        if held_models.contains(&c.model_id)
            || !(enabled.is_empty() || enabled.contains(&c.device))
            || matches!(
                c.status,
                ConfigStatus::Error | ConfigStatus::Skipped | ConfigStatus::Dropped
            )
        {
            continue;
        }
        let stale: Vec<&RunRecord> = runs
            .iter()
            .filter(|r| {
                r.config_id == c.id
                    && r.passed != Some(true)
                    && level
                        .get(r.task_id.as_str())
                        .is_some_and(|lvl| is_stale(r, *lvl))
            })
            .collect();
        if stale.is_empty() {
            continue;
        }
        let stale_ids: HashSet<&str> = stale.iter().map(|r| r.id.as_str()).collect();
        // Finished Stage 2 without reaching Stage 3: pruned, or completed at Stage 2 (below
        // the gate, or no L3 tasks).
        let below_gate = c.status == ConfigStatus::Pruned
            || (c.status == ConfigStatus::Completed && c.stage <= 2);
        let can_flip = match c.status {
            _ if below_gate => {
                let best: Vec<RunRecord> = runs
                    .iter()
                    .map(|r| {
                        let mut r = r.clone();
                        if stale_ids.contains(r.id.as_str()) {
                            r.passed = Some(true);
                        }
                        r
                    })
                    .collect();
                let scores = stage2_scores(all_cfgs, tasks, &best);
                let (_, score, leader) = stage2_standing(&c.id, &scores);
                stage2_gate(score, leader, rules.margin)
            }
            ConfigStatus::Disqualified => {
                let l1: Vec<&TaskRecord> =
                    tasks.iter().filter(|t| t.level == TaskLevel::L1).collect();
                let mine: Vec<&RunRecord> = runs
                    .iter()
                    .filter(|r| r.config_id == c.id && r.status.is_scored())
                    .filter(|r| level.get(r.task_id.as_str()) == Some(&TaskLevel::L1))
                    .collect();
                let real_fails = mine
                    .iter()
                    .filter(|r| r.passed != Some(true) && !stale_ids.contains(r.id.as_str()))
                    .count() as u32;
                let possible_passes = l1.len() as u32 - real_fails;
                real_fails < rules.l1_fail_fast
                    && (l1.is_empty()
                        || f64::from(possible_passes) / l1.len() as f64 >= rules.l1_min_pass_rate)
            }
            _ => true,
        };
        if !can_flip {
            continue;
        }
        out.push(plan_reopen(c, &stale, &level));
    }
    out
}

/// Plan re-running `runs` of config `c`: the config re-opens at the lowest level among them
/// (L1: Queued@1, L2: PassedL1@2, L3: PassedL2@3), so the normal stage machine re-runs them
/// and re-applies its gates. A config that reached the finals (Stage 4) re-opens there for L3,
/// so every archived repeat runs again; at the Stage-3 screen it would re-run only repeat 0
/// and could complete as screened-only with the other repeats lost. A config still in progress
/// at that stage or further back keeps its status.
fn plan_reopen(
    c: &ConfigRecord,
    runs: &[&RunRecord],
    level: &HashMap<&str, TaskLevel>,
) -> RerunPlan {
    let lowest = runs
        .iter()
        .filter_map(|r| level.get(r.task_id.as_str()).copied())
        .min_by_key(|l| match l {
            TaskLevel::L1 => 1,
            TaskLevel::L2 => 2,
            TaskLevel::L3 => 3,
        })
        .unwrap_or(TaskLevel::L3);
    let (reopen_status, reopen_stage) = match lowest {
        TaskLevel::L1 => (ConfigStatus::Queued, 1),
        TaskLevel::L2 => (ConfigStatus::PassedL1, 2),
        TaskLevel::L3 => (ConfigStatus::PassedL2, c.stage.clamp(3, 4)),
    };
    let in_progress = c.status.is_runnable()
        || matches!(c.status, ConfigStatus::Running | ConfigStatus::Fetching);
    let (reopen_status, reopen_stage) = if in_progress && active_stage(c) <= reopen_stage {
        (c.status, c.stage)
    } else {
        (reopen_status, reopen_stage)
    };
    RerunPlan {
        config_id: c.id.clone(),
        model_id: c.model_id.clone(),
        run_ids: runs.iter().map(|r| r.id.clone()).collect(),
        reopen_status,
        reopen_stage,
    }
}

/// What a `msc rerun` request selects, resolved against the configs and tasks.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RerunFilter {
    /// Only runs of this task level (None: every level).
    pub level: Option<TaskLevel>,
    /// Only these configs (None: every config).
    pub configs: Option<HashSet<String>>,
    /// Only this task's runs, whatever their outcome (None: the runs that did not pass).
    pub task: Option<String>,
}

/// A `msc rerun` request naming something that does not exist, or more than one thing.
#[derive(Debug)]
pub struct RerunTargetError(pub String);

impl std::fmt::Display for RerunTargetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for RerunTargetError {}

/// Resolve what `msc rerun` names. The model: its id, else a config id (both any case), else
/// any case-insensitive part of a model id that only one model has (every config of a model is
/// meant; a config id picks one). The task: its id, else a case-insensitive prefix only one
/// task has. Without a task a level is required, so a bare model name never re-runs every
/// failed run at every level by accident. Refused, with the reason, rather than planned as
/// nothing: a model that is paused or held, a quarantined task (its runs would be archived and
/// never run again), and a task of another level than the one given.
pub fn resolve_rerun(
    req: &ms_core::RerunRequest,
    cfgs: &[ConfigRecord],
    tasks: &[TaskRecord],
    quarantined: &HashSet<String>,
    held_models: &HashSet<String>,
) -> std::result::Result<RerunFilter, String> {
    let configs_of = |model: &str| -> HashSet<String> {
        cfgs.iter()
            .filter(|c| c.model_id == model)
            .map(|c| c.id.clone())
            .collect()
    };
    let exact_model = |sel: &str| {
        cfgs.iter()
            .find(|c| c.model_id.eq_ignore_ascii_case(sel))
            .map(|c| c.model_id.clone())
    };
    let exact_cfg = |sel: &str| {
        cfgs.iter()
            .find(|c| c.id.eq_ignore_ascii_case(sel))
            .map(|c| c.id.clone())
    };
    let configs = match req.model_id.as_deref() {
        None => None,
        Some(sel) if exact_model(sel).is_some() => exact_model(sel).map(|m| configs_of(&m)),
        Some(sel) if exact_cfg(sel).is_some() => exact_cfg(sel).map(|id| [id].into()),
        Some(sel) => {
            let low = sel.to_lowercase();
            let mut models: Vec<&str> = cfgs
                .iter()
                .map(|c| c.model_id.as_str())
                .filter(|m| m.to_lowercase().contains(&low))
                .collect();
            models.sort_unstable();
            models.dedup();
            match models.as_slice() {
                [] => return Err(format!("no model or config matches \"{sel}\"")),
                [one] => Some(configs_of(one)),
                many => {
                    return Err(format!(
                        "\"{sel}\" matches several models: {}; name one",
                        many.join(", ")
                    ));
                }
            }
        }
    };
    if let Some(ids) = &configs {
        let mut models: Vec<&str> = cfgs
            .iter()
            .filter(|c| ids.contains(&c.id))
            .map(|c| c.model_id.as_str())
            .collect();
        models.sort_unstable();
        models.dedup();
        if !models.is_empty() && models.iter().all(|m| held_models.contains(*m)) {
            return Err(format!(
                "{} is paused or held; resume it first (msc queue resume)",
                models.join(", ")
            ));
        }
    }
    let task = match req.task.as_deref() {
        None => None,
        Some(sel) if tasks.iter().any(|t| t.id == sel) => Some(sel.to_string()),
        Some(sel) => {
            let low = sel.to_lowercase();
            let mut ids: Vec<&str> = tasks
                .iter()
                .map(|t| t.id.as_str())
                .filter(|id| id.to_lowercase().starts_with(&low))
                .collect();
            ids.sort_unstable();
            match ids.as_slice() {
                [] => return Err(format!("no task matches \"{sel}\"")),
                [one] => Some(one.to_string()),
                many => {
                    return Err(format!(
                        "\"{sel}\" matches several tasks: {}; name one",
                        many.join(", ")
                    ));
                }
            }
        }
    };
    if let Some(t) = task
        .as_deref()
        .and_then(|id| tasks.iter().find(|t| t.id == id))
    {
        if quarantined.contains(&t.id) {
            return Err(format!(
                "{} is quarantined (its fixture failed its check); it cannot run",
                t.id
            ));
        }
        if let Some(l) = req.level.filter(|l| *l != t.level) {
            return Err(format!(
                "{} is an {} task, not {}",
                t.id,
                t.level.as_str(),
                l.as_str()
            ));
        }
    }
    if task.is_none() && req.level.is_none() {
        return Err("name a task or a level (--level L1, L2 or L3)".into());
    }
    Ok(RerunFilter {
        level: req.level,
        configs,
        task,
    })
}

/// Finished runs selected by `filter`, planned for re-running (`msc rerun`): a named task's
/// runs whatever their outcome, else those that did not pass (fails, timeouts, loop aborts,
/// errors, cancels), at the filter's level and configs. Skipped like the timeout re-runs: held
/// models, configs on devices outside `enabled` (empty = all), and errored, skipped or dropped
/// configs.
pub fn failed_run_reruns(
    all_cfgs: &[ConfigRecord],
    tasks: &[TaskRecord],
    runs: &[RunRecord],
    filter: &RerunFilter,
    held_models: &std::collections::HashSet<String>,
    enabled: &[HardwareTarget],
) -> Vec<RerunPlan> {
    let level: HashMap<&str, TaskLevel> = tasks.iter().map(|t| (t.id.as_str(), t.level)).collect();
    let mut out = Vec::new();
    for c in all_cfgs {
        if filter.configs.as_ref().is_some_and(|s| !s.contains(&c.id))
            || held_models.contains(&c.model_id)
            || !(enabled.is_empty() || enabled.contains(&c.device))
            || matches!(
                c.status,
                ConfigStatus::Error | ConfigStatus::Skipped | ConfigStatus::Dropped
            )
        {
            continue;
        }
        let picked: Vec<&RunRecord> = runs
            .iter()
            .filter(|r| {
                r.config_id == c.id
                    && r.status.is_finished()
                    && match &filter.task {
                        Some(t) => r.task_id == *t,
                        None => r.passed != Some(true),
                    }
                    && level
                        .get(r.task_id.as_str())
                        .is_some_and(|l| filter.level.is_none_or(|f| f == *l))
            })
            .collect();
        if !picked.is_empty() {
            out.push(plan_reopen(c, &picked, &level));
        }
    }
    out
}

/// The database state a re-run is planned against: configs, tasks, runs, and the models
/// that are paused or held.
async fn rerun_inputs_now(
    st: &Arc<DaemonState>,
) -> Result<(
    Vec<ConfigRecord>,
    Vec<TaskRecord>,
    Vec<RunRecord>,
    HashSet<String>,
)> {
    let (models, cfgs, tasks, runs) = st
        .db
        .read(|conn| {
            Ok((
                db_ro::list_models(conn)?,
                db_ro::list_configs(conn)?,
                db_ro::list_tasks(conn)?,
                db_ro::list_runs(
                    conn,
                    &RunsQuery {
                        model_id: None,
                        config_id: None,
                        status: None,
                        level: None,
                        limit: None,
                    },
                )?,
            ))
        })
        .await?;
    let held: HashSet<String> = models
        .iter()
        .filter(|m| !matches!(m.status, ModelStatus::Completed | ModelStatus::Active))
        .map(|m| m.id.clone())
        .collect();
    Ok((cfgs, tasks, runs, held))
}

/// Resolve a `msc rerun` request (a [`RerunTargetError`] if it names nothing, several things,
/// or something that cannot run) and plan it against the current database.
pub async fn plan_rerun_request(
    st: &Arc<DaemonState>,
    req: &ms_core::RerunRequest,
) -> Result<(RerunFilter, Vec<RerunPlan>)> {
    let (cfgs, tasks, runs, held) = rerun_inputs_now(st).await?;
    let quarantined = st
        .quarantined_tasks
        .lock()
        .map(|q| q.clone())
        .unwrap_or_default();
    let filter =
        resolve_rerun(req, &cfgs, &tasks, &quarantined, &held).map_err(RerunTargetError)?;
    let plan = failed_run_reruns(
        &cfgs,
        &tasks,
        &runs,
        &filter,
        &held,
        &st.cfg.enabled_devices,
    );
    Ok((filter, plan))
}

/// Apply deferred `msc update` artifact upgrades that were queued while the old artifact was
/// actively running. Called by the scheduler worker between runs so no active container loses its
/// weights mid-run. Returns how many artifacts were upgraded.
pub async fn apply_pending_updates(
    st: &Arc<DaemonState>,
    docker: Option<&DockerCtl>,
    warm_inf: &mut Option<RunningInference>,
    warm_stage: &mut Option<u32>,
    last_artifact_id: &mut Option<String>,
) -> usize {
    let pending = st.take_pending_updates();
    if pending.is_empty() {
        return 0;
    }
    let mut applied = 0usize;
    for u in pending {
        let new_id = u.new_artifact.id.clone();
        let outcome = match st
            .db
            .upgrade_artifact(u.old_artifact_id.clone(), u.new_artifact, u.reason.clone())
            .await
        {
            Ok(o) => o,
            Err(e) => {
                warn!(
                    artifact_id = %u.old_artifact_id,
                    error = %e,
                    "failed to apply deferred upstream weight upgrade"
                );
                continue;
            }
        };
        if warm_inf
            .as_ref()
            .is_some_and(|inf| outcome.config_ids.contains(&inf.config_id))
            && let Some(inf) = warm_inf.take()
        {
            st.set_phase(ActivePhase::TearingDown {
                config_id: inf.config_id.clone(),
                device: inf.device,
            });
            if let Some(d) = docker {
                inf.stop(d, true).await;
            }
            *warm_stage = None;
        }
        if last_artifact_id.as_deref() == Some(u.old_artifact_id.as_str()) {
            *last_artifact_id = None;
        }
        {
            let mut active = st.active_artifact_id.write().await;
            if active.as_deref() == Some(u.old_artifact_id.as_str()) {
                *active = None;
            }
        }
        if st
            .current_snapshot()
            .prefetch
            .is_some_and(|p| p.artifact_id == u.old_artifact_id)
        {
            st.prefetch_cancel.notify_waiters();
        }
        if !st
            .in_flight_downloads
            .lock()
            .await
            .contains_key(&u.old_artifact_id)
        {
            match artifacts::delete_cached_artifact(&st.cfg, &st.db, &u.old_artifact_id).await {
                Ok(freed) if freed > 0 => info!(
                    artifact_id = %u.old_artifact_id,
                    freed_mb = freed / (1024 * 1024),
                    "deleted superseded model weights"
                ),
                Ok(_) => {}
                Err(e) => warn!(error = %e, "failed to delete superseded weights"),
            }
        }
        info!(
            old_artifact = %u.old_artifact_id,
            new_artifact = %new_id,
            configs = outcome.config_ids.len(),
            runs_archived = outcome.runs_archived,
            "{}",
            u.reason
        );
        applied += 1;
    }
    if applied > 0 {
        st.schedule_notify.notify_waiters();
    }
    applied
}

/// Apply queued `msc rerun` requests, each already resolved to exact configs and task, so
/// names that change meaning before the worker gets here cannot drop or widen it. Called by
/// the scheduler worker between runs, so no run of an affected config is in flight and
/// nothing else rewrites its status meanwhile. Returns how many runs were archived and queued
/// again.
pub async fn apply_pending_reruns(st: &Arc<DaemonState>) -> usize {
    let filters: Vec<RerunFilter> = st
        .pending_reruns
        .lock()
        .map(|mut q| std::mem::take(&mut *q))
        .unwrap_or_default();
    let mut total = 0;
    for filter in filters {
        let applied = match rerun_inputs_now(st).await {
            Ok((cfgs, tasks, runs, held)) => {
                let plan = failed_run_reruns(
                    &cfgs,
                    &tasks,
                    &runs,
                    &filter,
                    &held,
                    &st.cfg.enabled_devices,
                );
                apply_reruns(&st.db, &plan, "re-run requested (msc rerun)").await
            }
            Err(e) => Err(e),
        };
        match applied {
            Ok(n) => total += n,
            Err(e) => warn!(error = %e, "msc rerun request failed"),
        }
    }
    total
}

/// Archive each plan's runs as superseded (with `reason`) and re-open its config, one
/// transaction per config. Returns how many runs were archived.
pub async fn apply_reruns(db: &crate::db::Db, plan: &[RerunPlan], reason: &str) -> Result<usize> {
    let mut total = 0;
    for r in plan {
        let n = db
            .supersede_runs(
                r.run_ids.clone(),
                reason.to_string(),
                Some(crate::db::Reopen {
                    config_id: r.config_id.clone(),
                    model_id: r.model_id.clone(),
                    status: r.reopen_status,
                    stage: r.reopen_stage,
                }),
            )
            .await?;
        info!(
            config_id = %r.config_id,
            runs = n,
            stage = r.reopen_stage,
            reason,
            "re-running runs"
        );
        total += n;
    }
    Ok(total)
}

/// Finished runs not measured under their model's current settings (stamp differs, or None:
/// before model-card settings existed), planned for re-running. A card-v1 run that sent
/// exactly today's values (see `RunSettings::same_as_card_v1`) stands. Unlike the timeout
/// re-runs this ignores outcomes: a different temperature can change any result, so passes,
/// fails and disqualified or completed configs are all re-measured. `current` holds each
/// config's current settings; a config missing from it (a source unreachable) is left for a
/// later start. Skipped like other re-runs: held models, disabled devices, and errored,
/// skipped or dropped configs.
pub fn stale_settings_reruns(
    all_cfgs: &[ConfigRecord],
    current: &HashMap<String, CurrentSettings>,
    tasks: &[TaskRecord],
    runs: &[RunRecord],
    held_models: &HashSet<String>,
    enabled: &[HardwareTarget],
) -> Vec<RerunPlan> {
    let level: HashMap<&str, TaskLevel> = tasks.iter().map(|t| (t.id.as_str(), t.level)).collect();
    let mut out = Vec::new();
    for c in all_cfgs {
        if held_models.contains(&c.model_id)
            || !(enabled.is_empty() || enabled.contains(&c.device))
            || matches!(
                c.status,
                ConfigStatus::Error | ConfigStatus::Skipped | ConfigStatus::Dropped
            )
        {
            continue;
        }
        // Settings not known now (a source unreachable): decide on a later start.
        let Some(cur) = current.get(&c.id) else {
            continue;
        };
        let stamp = cur.settings.stamp();
        let stale: Vec<&RunRecord> = runs
            .iter()
            .filter(|r| {
                r.config_id == c.id
                    && r.status.is_scored()
                    && r.settings_stamp.as_deref() != Some(stamp.as_str())
                    && !r.settings_stamp.as_deref().is_some_and(|s| {
                        s.starts_with(ms_core::model_settings::CARD_V1)
                            && cur.settings.same_as_card_v1(s, &cur.gguf)
                    })
            })
            .collect();
        if !stale.is_empty() {
            out.push(plan_reopen(c, &stale, &level));
        }
    }
    out
}

/// Re-run every finished run that was not measured under its model's current recommended
/// settings (see [`stale_settings_reruns`]). Run at startup, before the timeout re-runs.
/// Idempotent: re-runs record the current stamp.
pub async fn rerun_stale_settings(
    db: &crate::db::Db,
    cfg: &ms_core::config::MsConfig,
) -> Result<usize> {
    let (models, all_cfgs, arts, tasks, runs) = db
        .read(|conn| {
            Ok((
                db_ro::list_models(conn)?,
                db_ro::list_configs(conn)?,
                db_ro::list_artifacts(conn)?,
                db_ro::list_tasks(conn)?,
                db_ro::list_runs(
                    conn,
                    &RunsQuery {
                        model_id: None,
                        config_id: None,
                        status: None,
                        level: None,
                        limit: None,
                    },
                )?,
            ))
        })
        .await?;
    let held_models: HashSet<String> = models
        .iter()
        .filter(|m| !matches!(m.status, ModelStatus::Completed | ModelStatus::Active))
        .map(|m| m.id.clone())
        .collect();
    // Current settings of each config with finished runs (sources read once and stored).
    let with_runs: HashSet<&str> = runs
        .iter()
        .filter(|r| r.status.is_finished())
        .map(|r| r.config_id.as_str())
        .collect();
    let arts: HashMap<String, ArtifactRecord> =
        arts.into_iter().map(|a| (a.id.clone(), a)).collect();
    // Only configs the pass can act on; the GGUF's defaults are read from stored metadata or
    // a local file, so the network is used only for generation_config.json (cached; a model
    // whose sources fail is not tried again in this pass), keeping startup quick offline.
    let enabled = &cfg.enabled_devices;
    let mut current = HashMap::new();
    let mut unknown_models: HashSet<String> = HashSet::new();
    for c in &all_cfgs {
        if !with_runs.contains(c.id.as_str())
            || held_models.contains(&c.model_id)
            || unknown_models.contains(&c.model_id)
            || !(enabled.is_empty() || enabled.contains(&c.device))
            || matches!(
                c.status,
                ConfigStatus::Error | ConfigStatus::Skipped | ConfigStatus::Dropped
            )
        {
            continue;
        }
        let Some(art) = arts.get(&c.artifact_id) else {
            continue;
        };
        match crate::settings_sources::current_settings(cfg, db, c, art, 0).await {
            Some(cur) => {
                current.insert(c.id.clone(), cur);
            }
            None => {
                unknown_models.insert(c.model_id.clone());
            }
        }
    }
    let plan = stale_settings_reruns(
        &all_cfgs,
        &current,
        &tasks,
        &runs,
        &held_models,
        &cfg.enabled_devices,
    );
    apply_reruns(
        db,
        &plan,
        &format!(
            "measured under other inference settings; re-run under the model card's ({})",
            ms_core::model_settings::SETTINGS_POLICY
        ),
    )
    .await
}

/// Re-run failed runs that timed out under an older time rule where the outcome could change
/// (see [`timed_out_reruns`]): archive them as superseded and re-open their configs. Run at
/// startup after suite sync and retro-promotion. Idempotent: re-runs record the new policy.
pub async fn rerun_old_clock_timeouts(
    db: &crate::db::Db,
    cfg: &ms_core::config::MsConfig,
) -> Result<usize> {
    let (held_models, all_cfgs, tasks, runs) = rerun_inputs(db).await?;
    let plan = timed_out_reruns(
        &all_cfgs,
        &tasks,
        &runs,
        &held_models,
        &cfg.enabled_devices,
        &rerun_rules_from(cfg),
    );
    apply_reruns(
        db,
        &plan,
        &format!(
            "timed out under an older time rule; re-run under {}",
            crate::budget::POLICY
        ),
    )
    .await
}

/// Re-run failed runs the agent's turn cap stopped where the current caps would not have (see
/// [`turn_limited_reruns`]): archive them as superseded and re-open their configs. Run at
/// startup next to [`rerun_old_clock_timeouts`]. Idempotent: under the same caps nothing new
/// qualifies.
pub async fn rerun_turn_limited(
    db: &crate::db::Db,
    cfg: &ms_core::config::MsConfig,
) -> Result<usize> {
    let (held_models, all_cfgs, tasks, runs) = rerun_inputs(db).await?;
    let plan = turn_limited_reruns(
        &all_cfgs,
        &tasks,
        &runs,
        &held_models,
        &cfg.enabled_devices,
        &rerun_rules_from(cfg),
        [cfg.max_turns_l1, cfg.max_turns_l2, cfg.max_turns_l3],
    );
    apply_reruns(
        db,
        &plan,
        "stopped by a turn cap that no longer applies; re-run",
    )
    .await
}

fn rerun_rules_from(cfg: &ms_core::config::MsConfig) -> RerunRules {
    RerunRules {
        l1_fail_fast: cfg.l1_fail_fast_failures,
        l1_min_pass_rate: cfg.l1_min_pass_rate,
        margin: cfg.stage2_leader_margin,
    }
}

/// What the startup re-run passes plan from: held models (not active or completed), configs,
/// tasks and every run.
async fn rerun_inputs(
    db: &crate::db::Db,
) -> Result<(
    std::collections::HashSet<String>,
    Vec<ConfigRecord>,
    Vec<TaskRecord>,
    Vec<RunRecord>,
)> {
    let (models, all_cfgs, tasks, runs) = db
        .read(|conn| {
            Ok((
                db_ro::list_models(conn)?,
                db_ro::list_configs(conn)?,
                db_ro::list_tasks(conn)?,
                db_ro::list_runs(
                    conn,
                    &RunsQuery {
                        model_id: None,
                        config_id: None,
                        status: None,
                        level: None,
                        limit: None,
                    },
                )?,
            ))
        })
        .await?;
    let held_models = models
        .iter()
        .filter(|m| !matches!(m.status, ModelStatus::Completed | ModelStatus::Active))
        .map(|m| m.id.clone())
        .collect();
    Ok((held_models, all_cfgs, tasks, runs))
}

/// Re-open Stage-2 finishers for Stage 3 after L3 tasks appear (run once at startup, after
/// suite sync). Returns the number of configs promoted.
pub async fn retro_promote_into_stage3(
    db: &crate::db::Db,
    cfg: &ms_core::config::MsConfig,
) -> Result<usize> {
    let (models, all_cfgs, tasks, runs) = db
        .read(|conn| {
            Ok((
                db_ro::list_models(conn)?,
                db_ro::list_configs(conn)?,
                db_ro::list_tasks(conn)?,
                db_ro::list_runs(
                    conn,
                    &RunsQuery {
                        model_id: None,
                        config_id: None,
                        status: None,
                        level: None,
                        limit: None,
                    },
                )?,
            ))
        })
        .await?;
    // Only models still taking part (finished or running) can have configs re-opened.
    let held_models: std::collections::HashSet<String> = models
        .iter()
        .filter(|m| !matches!(m.status, ModelStatus::Completed | ModelStatus::Active))
        .map(|m| m.id.clone())
        .collect();
    let ids = stage3_retro_promotions(
        &all_cfgs,
        &tasks,
        &runs,
        &held_models,
        cfg.stage2_leader_margin,
        cfg.stage3_repeats,
    );
    for id in &ids {
        db.update_config_status(id.clone(), ConfigStatus::PassedL2, Some(3), None)
            .await?;
        if let Some(c) = all_cfgs.iter().find(|c| &c.id == id) {
            db.update_model_status(c.model_id.clone(), ModelStatus::Active, None)
                .await?;
        }
        info!(config_id = %id, "re-opened config for Stage 3 (L3 task set changed)");
    }
    Ok(ids.len())
}

/// Evaluate stage completion, L1 fail-fast early-abort, Stage 2 pruning, and terminal transitions.
/// Evaluate a config's stage transitions, and keep evaluating while the stage it lands in has no
/// task left to run (e.g. a config re-opened below stages it had already finished: those runs
/// still exist, so nothing would ever run there to trigger the next evaluation). Returns whether
/// the config became terminal.
async fn settle_stage_transitions(st: &Arc<DaemonState>, config_id: &str) -> Result<bool> {
    let s3_reps = st.cfg.stage3_repeats;
    // Each pass either advances the stage (at most three) or stops.
    for _ in 0..4 {
        if evaluate_stage_transitions(st, config_id).await? {
            return Ok(true);
        }
        let cid = config_id.to_string();
        let quarantined = st
            .quarantined_tasks
            .lock()
            .map(|q| q.clone())
            .unwrap_or_default();
        let stalled = st
            .db
            .read(move |conn| {
                let Some(c) = db_ro::get_config(conn, &cid)? else {
                    return Ok(false);
                };
                if !c.status.is_runnable() {
                    return Ok(false);
                }
                let tasks = schedulable_tasks(db_ro::list_tasks(conn)?, &quarantined);
                let runs = db_ro::list_runs(
                    conn,
                    &RunsQuery {
                        model_id: None,
                        config_id: Some(cid.clone()),
                        status: None,
                        level: None,
                        limit: None,
                    },
                )?;
                Ok(next_task_for_config(&c, &tasks, &runs, s3_reps).is_none())
            })
            .await?;
        if !stalled {
            break;
        }
    }
    Ok(false)
}

async fn evaluate_stage_transitions(st: &Arc<DaemonState>, config_id: &str) -> Result<bool> {
    let cfg_l1_fail_fast = st.cfg.l1_fail_fast_failures;
    let cfg_l1_min_rate = st.cfg.l1_min_pass_rate;
    let cfg_margin = st.cfg.stage2_leader_margin;
    let cfg_s3_reps = st.cfg.stage3_repeats;

    let cid = config_id.to_string();
    let (cfg_opt, all_cfgs, tasks, runs) = st
        .db
        .read(move |conn| {
            Ok((
                db_ro::get_config(conn, &cid)?,
                db_ro::list_configs(conn)?,
                db_ro::list_tasks(conn)?,
                db_ro::list_runs(
                    conn,
                    &RunsQuery {
                        model_id: None,
                        config_id: None,
                        status: None,
                        level: None,
                        limit: None,
                    },
                )?,
            ))
        })
        .await?;

    let Some(cfg_rec) = cfg_opt else {
        return Ok(false);
    };
    if cfg_rec.status.is_terminal() {
        return Ok(true);
    }

    let l1_tasks: Vec<&TaskRecord> = tasks.iter().filter(|t| t.level == TaskLevel::L1).collect();
    let l2_tasks: Vec<&TaskRecord> = tasks.iter().filter(|t| t.level == TaskLevel::L2).collect();
    let l3_tasks: Vec<&TaskRecord> = tasks.iter().filter(|t| t.level == TaskLevel::L3).collect();

    let cfg_runs: Vec<&RunRecord> = runs
        .iter()
        .filter(|r| r.config_id == cfg_rec.id && r.status.is_scored())
        .collect();

    let stage = active_stage(&cfg_rec);

    if stage == 1 {
        let l1_ids: HashSet<&str> = l1_tasks.iter().map(|t| t.id.as_str()).collect();
        let l1_runs: Vec<&&RunRecord> = cfg_runs
            .iter()
            .filter(|r| l1_ids.contains(r.task_id.as_str()))
            .collect();
        let l1_fails = l1_runs.iter().filter(|r| r.passed != Some(true)).count() as u32;
        let l1_passes = l1_runs.iter().filter(|r| r.passed == Some(true)).count() as u32;

        // Fail-fast early abort in Staged mode
        if cfg_rec.exec_mode == ExecMode::Staged && l1_fails >= cfg_l1_fail_fast {
            let reason = format!("disqualified: L1 fail-fast ({l1_fails} failures)");
            st.db
                .update_config_status(
                    cfg_rec.id.clone(),
                    ConfigStatus::Disqualified,
                    Some(1),
                    Some(reason.clone()),
                )
                .await?;
            st.emit_event(DaemonEvent::ConfigTransition {
                ts_ms: Utc::now().timestamp_millis(),
                config_id: cfg_rec.id.clone(),
                status: ConfigStatus::Disqualified,
                reason: Some(reason),
            });
            return Ok(true);
        }

        // Did all L1 tasks finish?
        if l1_runs.len() >= l1_tasks.len() {
            let rate = if l1_tasks.is_empty() {
                1.0
            } else {
                l1_passes as f64 / l1_tasks.len() as f64
            };
            if cfg_rec.exec_mode == ExecMode::Staged && rate < cfg_l1_min_rate {
                let reason = format!(
                    "disqualified: L1 pass rate {:.1}% < {:.1}%",
                    rate * 100.0,
                    cfg_l1_min_rate * 100.0
                );
                st.db
                    .update_config_status(
                        cfg_rec.id.clone(),
                        ConfigStatus::Disqualified,
                        Some(1),
                        Some(reason.clone()),
                    )
                    .await?;
                st.emit_event(DaemonEvent::ConfigTransition {
                    ts_ms: Utc::now().timestamp_millis(),
                    config_id: cfg_rec.id.clone(),
                    status: ConfigStatus::Disqualified,
                    reason: Some(reason),
                });
                return Ok(true);
            }

            if l2_tasks.is_empty() && l3_tasks.is_empty() {
                st.db
                    .update_config_status(
                        cfg_rec.id.clone(),
                        ConfigStatus::Completed,
                        Some(1),
                        None,
                    )
                    .await?;
                return Ok(true);
            } else if !l2_tasks.is_empty() {
                st.db
                    .update_config_status(cfg_rec.id.clone(), ConfigStatus::PassedL1, Some(2), None)
                    .await?;
                st.emit_event(DaemonEvent::ConfigTransition {
                    ts_ms: Utc::now().timestamp_millis(),
                    config_id: cfg_rec.id.clone(),
                    status: ConfigStatus::PassedL1,
                    reason: None,
                });
                return Ok(false);
            } else {
                st.db
                    .update_config_status(cfg_rec.id.clone(), ConfigStatus::PassedL2, Some(3), None)
                    .await?;
                return Ok(false);
            }
        }
        return Ok(false);
    }

    if stage == 2 {
        let l2_ids: HashSet<&str> = l2_tasks.iter().map(|t| t.id.as_str()).collect();
        let l2_done = cfg_runs
            .iter()
            .filter(|r| l2_ids.contains(r.task_id.as_str()))
            .count();
        if l2_done >= l2_tasks.len() {
            if l3_tasks.is_empty() {
                st.db
                    .update_config_status(
                        cfg_rec.id.clone(),
                        ConfigStatus::Completed,
                        Some(2),
                        None,
                    )
                    .await?;
                st.emit_event(DaemonEvent::ConfigTransition {
                    ts_ms: Utc::now().timestamp_millis(),
                    config_id: cfg_rec.id.clone(),
                    status: ConfigStatus::Completed,
                    reason: None,
                });
                return Ok(true);
            }

            // Stage 2 -> Stage 3 promotion/pruning (when L3 tasks exist)
            if cfg_rec.exec_mode == ExecMode::BruteForce {
                st.db
                    .update_config_status(cfg_rec.id.clone(), ConfigStatus::PassedL2, Some(3), None)
                    .await?;
                return Ok(false);
            }

            let scores = stage2_scores(&all_cfgs, &tasks, &runs);
            let (rank, my_score, leader) = stage2_standing(&cfg_rec.id, &scores);

            if stage2_gate(my_score, leader, cfg_margin) {
                st.db
                    .update_config_status(cfg_rec.id.clone(), ConfigStatus::PassedL2, Some(3), None)
                    .await?;
                return Ok(false);
            } else {
                let reason = format!(
                    "pruned after Stage 2 (rank={}, score={:.1}%, leader={:.1}%)",
                    rank + 1,
                    my_score * 100.0,
                    leader * 100.0
                );
                st.db
                    .update_config_status(
                        cfg_rec.id.clone(),
                        ConfigStatus::Pruned,
                        Some(2),
                        Some(reason.clone()),
                    )
                    .await?;
                st.emit_event(DaemonEvent::ConfigTransition {
                    ts_ms: Utc::now().timestamp_millis(),
                    config_id: cfg_rec.id.clone(),
                    status: ConfigStatus::Pruned,
                    reason: Some(reason),
                });
                return Ok(true);
            }
        }
        return Ok(false);
    }

    // Stage 3: the L3 screen (each task once). Stage 4: finalists' remaining repeats.
    let l3_ids: HashSet<&str> = l3_tasks.iter().map(|t| t.id.as_str()).collect();
    let l3_runs = cfg_runs
        .iter()
        .filter(|r| l3_ids.contains(r.task_id.as_str()));
    if stage == 3 {
        // Screen done or not, the config waits here: finals are decided for everyone at once
        // when no config has earlier work left (decide_finals).
        return Ok(false);
    } else if l3_runs.count() < l3_tasks.len() * (cfg_s3_reps.max(1) as usize) {
        return Ok(false);
    }
    st.db
        .update_config_status(
            cfg_rec.id.clone(),
            ConfigStatus::Completed,
            Some(stage),
            None,
        )
        .await?;
    st.emit_event(DaemonEvent::ConfigTransition {
        ts_ms: Utc::now().timestamp_millis(),
        config_id: cfg_rec.id.clone(),
        status: ConfigStatus::Completed,
        reason: None,
    });
    Ok(true)
}

async fn update_parent_model_completion(st: &Arc<DaemonState>, model_id: &str) {
    let mid = model_id.to_string();
    let all_done = st
        .db
        .read(move |conn| {
            let cfgs = db_ro::list_configs(conn)?;
            let mine: Vec<_> = cfgs.into_iter().filter(|c| c.model_id == mid).collect();
            Ok(!mine.is_empty() && mine.iter().all(|c| c.status.is_terminal()))
        })
        .await
        .unwrap_or(false);
    if all_done {
        let _ = st
            .db
            .update_model_status(model_id.to_string(), ModelStatus::Completed, None)
            .await;
    }
}

/// Main strict serial qualification worker loop (1 inference container + 1 run at a time).
pub async fn run_serial_worker(st: Arc<DaemonState>) {
    let docker = match DockerCtl::connect(st.boot_id.clone(), &st.cfg.data_root) {
        Ok(d) => d,
        Err(e) => {
            error!(error = %e, "docker connection failed; serial qualification worker disabled");
            return;
        }
    };

    let mut warm_inf: Option<RunningInference> = None;
    let mut warm_stage: Option<u32> = None;
    let mut last_artifact_id: Option<String> = None;
    let mut consecutive_run_errors: u32 = 0;
    let mut consecutive_upstream_crashes: HashMap<String, u32> = HashMap::new();

    loop {
        if st.shutting_down.load(Ordering::Relaxed) {
            break;
        }

        // Between runs: apply queued `msc rerun` and deferred `msc update` requests.
        // Model weights stay frozen (like Cargo.lock) until the user explicitly runs `msc update`.
        apply_pending_reruns(&st).await;
        apply_pending_updates(
            &st,
            Some(&docker),
            &mut warm_inf,
            &mut warm_stage,
            &mut last_artifact_id,
        )
        .await;
        if let Err(e) = decide_finals(&st).await {
            warn!(error = %e, "failed to decide L3 finals");
        }

        if st.paused.load(Ordering::Relaxed) {
            if let Some(inf) = warm_inf.take() {
                st.set_phase(ActivePhase::TearingDown {
                    config_id: inf.config_id.clone(),
                    device: inf.device,
                });
                inf.stop(&docker, false).await;
            }
            st.set_phase(ActivePhase::Paused {
                since_ms: Utc::now().timestamp_millis(),
            });
            tokio::select! {
                _ = st.schedule_notify.notified() => {},
                _ = st.shutdown_notify.notified() => break,
                _ = tokio::time::sleep(Duration::from_secs(2)) => {},
            }
            continue;
        }

        // Query DB snapshot to pick the next serial work unit
        let warm_cid = warm_inf.as_ref().map(|i| i.config_id.clone());
        let wstage_copy = warm_stage;
        let last_aid = last_artifact_id.clone();
        let s3_reps = st.cfg.stage3_repeats;
        let quarantined = st
            .quarantined_tasks
            .lock()
            .map(|q| q.clone())
            .unwrap_or_default();
        let devices = st.cfg.enabled_devices.clone();
        let next_res = st
            .db
            .read(move |conn| {
                let configs = on_enabled_devices(db_ro::list_configs(conn)?, &devices);
                let tasks = schedulable_tasks(db_ro::list_tasks(conn)?, &quarantined);
                let runs = db_ro::list_runs(
                    conn,
                    &RunsQuery {
                        model_id: None,
                        config_id: None,
                        status: None,
                        level: None,
                        limit: None,
                    },
                )?;
                let arts = db_ro::list_artifacts(conn)?;
                let cached: HashSet<String> = arts
                    .into_iter()
                    .filter(|a| {
                        a.local_path
                            .as_deref()
                            .map(|p| std::path::Path::new(p).exists())
                            .unwrap_or(false)
                    })
                    .map(|a| a.id)
                    .collect();
                let warm = warm_cid
                    .as_deref()
                    .zip(wstage_copy)
                    .map(|(config_id, stage)| WarmContext { config_id, stage });
                let wu = select_next_work_unit(
                    &configs,
                    &tasks,
                    &runs,
                    &cached,
                    warm,
                    last_aid.as_deref(),
                    s3_reps,
                );
                Ok(wu)
            })
            .await;

        let next_wu = match next_res {
            Ok(Some(wu)) => wu,
            Ok(None) => {
                // No pending work: tear down warm container cleanly so VRAM/RAM is released
                *st.active_artifact_id.write().await = None;
                if let Some(inf) = warm_inf.take() {
                    st.set_phase(ActivePhase::TearingDown {
                        config_id: inf.config_id.clone(),
                        device: inf.device,
                    });
                    inf.stop(&docker, true).await;
                    let _ = artifacts::reap_unreferenced_models(&st, None).await;
                }
                if !matches!(st.current_snapshot().phase, ActivePhase::Idle { .. }) {
                    st.set_phase(ActivePhase::Idle {
                        idle_since_ms: Utc::now().timestamp_millis(),
                    });
                }
                tokio::select! {
                    _ = st.schedule_notify.notified() => {},
                    _ = st.shutdown_notify.notified() => break,
                    _ = tokio::time::sleep(Duration::from_secs(2)) => {},
                }
                continue;
            }
            Err(e) => {
                warn!(error = %e, "scheduler DB query failed");
                tokio::time::sleep(Duration::from_secs(2)).await;
                continue;
            }
        };

        // Load full ConfigRecord, ArtifactRecord, TaskRecord
        let (cfg_rec, art_rec, task_rec) = match load_work_records(&st, &next_wu).await {
            Ok(Some(triple)) => triple,
            Ok(None) => continue,
            Err(e) => {
                warn!(error = %e, "failed loading work unit records");
                continue;
            }
        };
        // Never start (or load a model for) a run whose fixture differs from what was
        // activated: retrying would only fail the same way. Take just this task out of
        // scheduling; configs that still need it wait (stage completion still counts it, so
        // nobody is ranked on fewer tasks) while all other work continues.
        if let Err(e) = load_active_fixture(&task_rec) {
            error!(
                task_id = %task_rec.id,
                error = %e,
                "task fixture failed its check; not scheduling this task until msd restarts \
                 (restart re-snapshots built-in and discovered suites; re-run `msc suite add` \
                 for a suite added from another directory)"
            );
            if let Ok(mut q) = st.quarantined_tasks.lock() {
                q.insert(task_rec.id.clone());
            }
            continue;
        }

        // Record active artifact so background prefetcher protects it and wakes for X+1
        *st.active_artifact_id.write().await = Some(cfg_rec.artifact_id.clone());
        if !st.cfg.prefetch_during_cpu_runs
            && matches!(
                cfg_rec.device,
                HardwareTarget::Cpu | HardwareTarget::GpuIntel
            )
        {
            st.prefetch_cancel.notify_waiters();
        }
        st.schedule_notify.notify_waiters();

        // Switch inference container if needed, or restart if the warm container died/hung.
        let mut need_start = warm_inf
            .as_ref()
            .map(|i| i.config_id != cfg_rec.id)
            .unwrap_or(true);
        if !need_start
            && let Some(ref inf) = warm_inf
            && let Err(why) = inf.check_health(&docker).await
        {
            warn!(
                config_id = %inf.config_id,
                reason = %why,
                "warm inference container is unhealthy; restarting before next run"
            );
            need_start = true;
        }
        if need_start {
            if let Some(prev) = warm_inf.take() {
                st.set_phase(ActivePhase::TearingDown {
                    config_id: prev.config_id.clone(),
                    device: prev.device,
                });
                let prev_terminal = st
                    .db
                    .read({
                        let pid = prev.config_id.clone();
                        move |conn| {
                            Ok(db_ro::get_config(conn, &pid)?
                                .map(|c| c.status.is_terminal())
                                .unwrap_or(true))
                        }
                    })
                    .await
                    .unwrap_or(true);
                prev.stop(&docker, prev_terminal).await;
                let _ = artifacts::reap_unreferenced_models(&st, Some(&cfg_rec.artifact_id)).await;
            }

            // Dedicated non-timed between-run download window. Only from the status it was
            // selected in: a pause or drop since then wins.
            if !st
                .db
                .set_config_status_if(
                    cfg_rec.id.clone(),
                    vec![cfg_rec.status],
                    ConfigStatus::Fetching,
                    None,
                )
                .await
                .unwrap_or(false)
            {
                continue;
            }
            let model_path = match artifacts::ensure_artifact_cached(&st, &art_rec, None).await {
                Ok(p) => p,
                Err(e) => {
                    let msg = e.to_string();
                    if msg.starts_with("download cancelled") {
                        if st.shutting_down.load(Ordering::Relaxed) {
                            break;
                        }
                        continue;
                    }
                    let status = if msg.starts_with("skipped:") {
                        ConfigStatus::Skipped
                    } else {
                        ConfigStatus::Error
                    };
                    error!(config_id = %cfg_rec.id, error = %msg, "artifact download failed");
                    let _ = st
                        .db
                        .update_config_status(cfg_rec.id.clone(), status, None, Some(msg))
                        .await;
                    update_parent_model_completion(&st, &cfg_rec.model_id).await;
                    continue;
                }
            };

            if !st
                .db
                .set_config_status_if(
                    cfg_rec.id.clone(),
                    vec![ConfigStatus::Fetching],
                    ConfigStatus::Running,
                    None,
                )
                .await
                .unwrap_or(false)
            {
                continue; // paused or dropped during the download
            }
            st.set_phase(ActivePhase::LoadingModel {
                config_id: cfg_rec.id.clone(),
                model_id: cfg_rec.model_id.clone(),
                device: cfg_rec.device,
                elapsed_s: 0.0,
            });
            // Wake background prefetcher immediately once foreground download finishes
            st.schedule_notify.notify_waiters();

            let hw_profile = st.hw_profile.read().await.clone();
            match RunningInference::start(&docker, &st.cfg, &hw_profile, &cfg_rec, &model_path)
                .await
            {
                Ok(inf) => {
                    info!(
                        config_id = %cfg_rec.id,
                        device = %cfg_rec.device,
                        load_secs = format!("{:.1}", inf.load_telemetry.model_load_secs),
                        "inference container ready"
                    );
                    // Raced with shutdown: the probe may take minutes, and the server must be
                    // stopped before the worker exits.
                    let fault = tokio::select! {
                        f = check_loaded_inference(&st, &inf, &cfg_rec) => f,
                        _ = st.shutdown_signaled() => {
                            inf.stop(&docker, true).await;
                            *st.active_artifact_id.write().await = None;
                            break;
                        }
                    };
                    if let Some(fault) = fault {
                        error!(config_id = %cfg_rec.id, fault = %fault, "loaded model failed its checks; not scored");
                        inf.stop(&docker, true).await;
                        *st.active_artifact_id.write().await = None;
                        if mark_load_fault(&st, &cfg_rec.id, fault).await {
                            update_parent_model_completion(&st, &cfg_rec.model_id).await;
                        }
                        continue;
                    }
                    last_artifact_id = Some(cfg_rec.artifact_id.clone());
                    warm_stage = Some(next_wu.stage);
                    warm_inf = Some(inf);
                }
                Err(e) => {
                    let msg = format!("inference start failed: {e}");
                    error!(config_id = %cfg_rec.id, error = %msg);
                    let _ = st
                        .db
                        .update_config_status(
                            cfg_rec.id.clone(),
                            ConfigStatus::Error,
                            None,
                            Some(msg),
                        )
                        .await;
                    update_parent_model_completion(&st, &cfg_rec.model_id).await;
                    let _ = artifacts::reap_unreferenced_models(&st, None).await;
                    continue;
                }
            }
        } else {
            warm_stage = Some(next_wu.stage);
            if !st
                .db
                .set_config_status_if(
                    cfg_rec.id.clone(),
                    vec![cfg_rec.status],
                    ConfigStatus::Running,
                    None,
                )
                .await
                .unwrap_or(false)
            {
                continue; // paused or dropped since it was selected
            }
        }

        // Paused or dropped while its model loaded (no cancel waiter was listening then).
        if !config_still_running(&st, &cfg_rec.id).await {
            continue;
        }

        // Execute the single atomic (config, task, repeat) run
        st.run_in_progress.store(true, Ordering::SeqCst);
        if st.drain_requested.load(Ordering::SeqCst) {
            // A drain raced in after the last boundary check: don't start new work.
            st.run_in_progress.store(false, Ordering::SeqCst);
            st.request_shutdown();
            break;
        }
        let mut backoff = Duration::ZERO;
        let mut upstream_died_reason: Option<String> = None;
        if let Some(ref inf) = warm_inf {
            match execute_single_run(&st, &docker, inf, &cfg_rec, &task_rec, next_wu.repeat_idx)
                .await
            {
                Ok(RunExecutionOutcome::Finished) => {
                    consecutive_run_errors = 0;
                    consecutive_upstream_crashes.remove(&cfg_rec.id);
                }
                Ok(RunExecutionOutcome::UpstreamDied(reason)) => {
                    consecutive_run_errors = 0;
                    upstream_died_reason = Some(reason);
                }
                Err(e) => {
                    consecutive_run_errors = consecutive_run_errors.saturating_add(1);
                    backoff = run_error_backoff(consecutive_run_errors);
                    error!(
                        config_id = %cfg_rec.id,
                        task_id = %task_rec.id,
                        error = %e,
                        consecutive = consecutive_run_errors,
                        retry_in_secs = backoff.as_secs(),
                        "run execution error"
                    );
                }
            }
        }

        if let Some(reason) = upstream_died_reason {
            // The inference container died mid-run: tear it down immediately so it is never
            // reused, and either retry on a fresh container or fail the config after repeated
            // crashes (e.g. deterministic OOM).
            let action = record_upstream_crash(&mut consecutive_upstream_crashes, &cfg_rec.id);
            let compress_log = matches!(action, UpstreamCrashAction::MarkError { .. });
            warm_stage = None;
            if let Some(inf) = warm_inf.take() {
                st.set_phase(ActivePhase::TearingDown {
                    config_id: inf.config_id.clone(),
                    device: inf.device,
                });
                inf.stop(&docker, compress_log).await;
            }
            match action {
                UpstreamCrashAction::Retry {
                    attempt,
                    backoff: b,
                } => {
                    backoff = b;
                    warn!(
                        config_id = %cfg_rec.id,
                        task_id = %task_rec.id,
                        attempt,
                        max_attempts = MAX_CONSECUTIVE_UPSTREAM_CRASHES,
                        retry_in_secs = backoff.as_secs(),
                        reason = %reason,
                        "inference crashed mid-run; restarting container to retry task"
                    );
                }
                UpstreamCrashAction::MarkError { attempts } => {
                    let msg =
                        format!("inference server crashed {attempts} times in a row ({reason})");
                    error!(
                        config_id = %cfg_rec.id,
                        task_id = %task_rec.id,
                        attempts,
                        reason = %reason,
                        "marking config Error after repeated mid-run inference crashes"
                    );
                    let marked = st
                        .db
                        .fail_config_if_running(cfg_rec.id.clone(), msg.clone())
                        .await
                        .unwrap_or(false);
                    if marked {
                        st.emit_event(DaemonEvent::ConfigTransition {
                            ts_ms: Utc::now().timestamp_millis(),
                            config_id: cfg_rec.id.clone(),
                            status: ConfigStatus::Error,
                            reason: Some(msg),
                        });
                        update_parent_model_completion(&st, &cfg_rec.model_id).await;
                        *st.active_artifact_id.write().await = None;
                        let _ = artifacts::reap_unreferenced_models(&st, None).await;
                    }
                }
            }
        }

        st.run_in_progress.store(false, Ordering::SeqCst);

        // Restore runnable status before stage evaluation so evaluate_stage_transitions sees
        // clean state; a config paused or dropped during the run stays so and is not evaluated.
        let still_ours = restore_after_run(&st, &cfg_rec.id, next_wu.stage)
            .await
            .unwrap_or(false);
        let became_terminal = still_ours
            && settle_stage_transitions(&st, &cfg_rec.id)
                .await
                .unwrap_or(false);
        // Finished, or taken out of the campaign mid-run (paused or dropped): unload it.
        if became_terminal || !still_ours {
            warm_stage = None;
            *st.active_artifact_id.write().await = None;
            if let Some(inf) = warm_inf.take() {
                st.set_phase(ActivePhase::TearingDown {
                    config_id: inf.config_id.clone(),
                    device: inf.device,
                });
                inf.stop(&docker, true).await;
            }
            if became_terminal {
                update_parent_model_completion(&st, &cfg_rec.model_id).await;
            }
            let _ = artifacts::reap_unreferenced_models(&st, None).await;
        }

        // Drained shutdown: the in-flight run is recorded and stage state is consistent.
        if st.drain_requested.load(Ordering::SeqCst) {
            info!("drain requested; in-flight run finished, shutting down");
            st.request_shutdown();
            break;
        }

        // After a failed run attempt, wait before trying again (shutdown still wakes it).
        if !backoff.is_zero() {
            tokio::select! {
                _ = st.shutdown_notify.notified() => break,
                _ = tokio::time::sleep(backoff) => {},
            }
        }
    }

    // Final cleanup on daemon shutdown
    *st.active_artifact_id.write().await = None;
    if let Some(inf) = warm_inf.take() {
        inf.stop(&docker, false).await;
    }
}

/// Select the next upcoming uncached `artifact_id` to prefetch in background while the
/// active model is qualifying, honoring `max_prefetch_models` lookahead cap.
pub fn select_next_prefetch_artifact(
    configs: &[ConfigRecord],
    cached_artifact_ids: &HashSet<String>,
    started_config_ids: &HashSet<String>,
    active_artifact_id: Option<&str>,
    max_prefetch_models: usize,
) -> Option<String> {
    if max_prefetch_models == 0 {
        return None;
    }
    let mut runnable: Vec<&ConfigRecord> =
        configs.iter().filter(|c| c.status.is_runnable()).collect();
    let started: HashSet<&str> = started_config_ids.iter().map(String::as_str).collect();
    runnable.sort_by(|a, b| work_order(a, b, cached_artifact_ids, &started, active_artifact_id));

    let mut seen_upcoming = HashSet::new();
    let mut already_prefetched = 0usize;
    for cfg in runnable {
        if active_artifact_id == Some(cfg.artifact_id.as_str()) {
            continue;
        }
        if !seen_upcoming.insert(cfg.artifact_id.clone()) {
            continue;
        }
        if cached_artifact_ids.contains(&cfg.artifact_id) {
            already_prefetched += 1;
            if already_prefetched >= max_prefetch_models {
                return None;
            }
        } else {
            return Some(cfg.artifact_id.clone());
        }
    }
    None
}

/// Background prefetch worker: downloads upcoming `X+1` (and up to `max_prefetch_models`)
/// in scheduled order while `X` is qualifying, strictly respecting adaptive disk reserves
/// and never evicting active or champion weights.
pub async fn run_prefetch_worker(st: Arc<DaemonState>) {
    let mut deferred_backoff_until: Option<Instant> = None;

    loop {
        if st.shutting_down.load(Ordering::Relaxed) {
            break;
        }
        if st.cfg.max_prefetch_models == 0 || st.paused.load(Ordering::Relaxed) {
            tokio::select! {
                _ = st.schedule_notify.notified() => {},
                _ = st.shutdown_notify.notified() => break,
                _ = tokio::time::sleep(Duration::from_secs(5)) => {},
            }
            continue;
        }

        // Respect CPU/iGPU RAM-bandwidth isolation unless explicitly enabled
        let active_phase = st.current_snapshot().phase;
        let pause_for_cpu = !st.cfg.prefetch_during_cpu_runs
            && matches!(
                active_phase,
                ActivePhase::RunningSandbox {
                    device: HardwareTarget::Cpu | HardwareTarget::GpuIntel,
                    ..
                } | ActivePhase::LoadingModel {
                    device: HardwareTarget::Cpu | HardwareTarget::GpuIntel,
                    ..
                }
            );
        // Only prefetch once an active model is loaded/running/evaluating (don't compete with
        // foreground download of the current model X on the same network link!)
        let foreground_downloading = matches!(active_phase, ActivePhase::Downloading { .. });
        let idle = matches!(
            active_phase,
            ActivePhase::Idle { .. } | ActivePhase::Paused { .. }
        );

        if pause_for_cpu || foreground_downloading || idle {
            tokio::select! {
                _ = st.schedule_notify.notified() => {},
                _ = st.shutdown_notify.notified() => break,
                _ = tokio::time::sleep(Duration::from_secs(5)) => {},
            }
            continue;
        }

        if let Some(until) = deferred_backoff_until
            && Instant::now() < until
        {
            tokio::select! {
                _ = st.schedule_notify.notified() => { deferred_backoff_until = None; },
                _ = st.shutdown_notify.notified() => break,
                _ = tokio::time::sleep(Duration::from_secs(5)) => {},
            }
            continue;
        }

        let active_aid = st.active_artifact_id.read().await.clone();
        let max_pf = st.cfg.max_prefetch_models;
        let devices = st.cfg.enabled_devices.clone();
        let s3_reps = st.cfg.stage3_repeats;
        let quarantined = st
            .quarantined_tasks
            .lock()
            .map(|q| q.clone())
            .unwrap_or_default();
        let next_art_res = st
            .db
            .read(move |conn| {
                let all_configs = on_enabled_devices(db_ro::list_configs(conn)?, &devices);
                let tasks = schedulable_tasks(db_ro::list_tasks(conn)?, &quarantined);
                let arts = db_ro::list_artifacts(conn)?;
                let cached: HashSet<String> = arts
                    .iter()
                    .filter(|a| {
                        a.local_path
                            .as_deref()
                            .map(|p| std::path::Path::new(p).exists())
                            .unwrap_or(false)
                    })
                    .map(|a| a.id.clone())
                    .collect();
                let runs = db_ro::list_runs(
                    conn,
                    &RunsQuery {
                        model_id: None,
                        config_id: None,
                        status: None,
                        level: None,
                        limit: None,
                    },
                )?;
                // Only what the worker would actually run next: not configs waiting for the
                // finals decision, nor finals held back while screening goes on.
                let configs: Vec<ConfigRecord> =
                    schedulable_configs(&all_configs, &tasks, &runs, s3_reps)
                        .into_iter()
                        .cloned()
                        .collect();
                let started: HashSet<String> = runs
                    .into_iter()
                    .filter(|r| r.status.is_finished())
                    .map(|r| r.config_id)
                    .collect();
                let Some(next_id) = select_next_prefetch_artifact(
                    &configs,
                    &cached,
                    &started,
                    active_aid.as_deref(),
                    max_pf,
                ) else {
                    return Ok(None);
                };
                Ok(arts.into_iter().find(|a| a.id == next_id))
            })
            .await;

        let next_art = match next_art_res {
            Ok(Some(a)) => a,
            _ => {
                tokio::select! {
                    _ = st.schedule_notify.notified() => {},
                    _ = st.shutdown_notify.notified() => break,
                    _ = tokio::time::sleep(Duration::from_secs(5)) => {},
                }
                continue;
            }
        };

        let active_aid_now = st.active_artifact_id.read().await.clone();
        info!(
            model_id = %next_art.model_id,
            artifact_id = %next_art.id,
            quant = %next_art.quantization,
            size_gib = format!("{:.1}", next_art.size_bytes as f64 / (1024.0 * 1024.0 * 1024.0)),
            "starting background prefetch for upcoming model"
        );
        match artifacts::ensure_artifact_cached_with_mode(
            &st,
            &next_art,
            active_aid_now.as_deref(),
            artifacts::DownloadMode::Prefetch,
        )
        .await
        {
            Ok(path) => {
                info!(
                    model_id = %next_art.model_id,
                    artifact_id = %next_art.id,
                    path = %path.display(),
                    "completed background prefetch"
                );
                deferred_backoff_until = None;
                st.schedule_notify.notify_waiters();
            }
            Err(e) => {
                let msg = e.to_string();
                if msg.starts_with("download cancelled") {
                    if st.shutting_down.load(Ordering::Relaxed) {
                        break;
                    }
                } else if msg.starts_with("prefetch deferred")
                    || msg.starts_with("prefetch skipped")
                    || msg.starts_with("skipped:insufficient_disk")
                {
                    info!(artifact_id = %next_art.id, reason = %msg, "background prefetch deferred");
                    deferred_backoff_until = Some(Instant::now() + Duration::from_secs(30));
                } else {
                    warn!(artifact_id = %next_art.id, error = %msg, "background prefetch failed; will retry later");
                    deferred_backoff_until = Some(Instant::now() + Duration::from_secs(60));
                }
            }
        }
    }
}

async fn load_work_records(
    st: &Arc<DaemonState>,
    wu: &WorkUnit,
) -> Result<Option<(ConfigRecord, ArtifactRecord, TaskRecord)>> {
    let cid = wu.config_id.clone();
    let tid = wu.task_id.clone();
    st.db
        .read(move |conn| {
            let Some(cfg) = db_ro::get_config(conn, &cid)? else {
                return Ok(None);
            };
            let Some(art) = db_ro::get_artifact(conn, &cfg.artifact_id)? else {
                return Ok(None);
            };
            let Some(task) = db_ro::get_task(conn, &tid)? else {
                return Ok(None);
            };
            Ok(Some((cfg, art, task)))
        })
        .await
}

/// The model-card settings for a config's model (by model id or the artifact's repo).
pub fn config_model_settings(
    model_id: &str,
    artifact_repo: &str,
) -> Option<ms_core::model_settings::ModelSettings> {
    ms_core::model_settings::for_model([model_id, artifact_repo]).cloned()
}

/// Consecutive mid-run inference crashes on the same config before marking it `Error`
/// instead of restarting indefinitely (e.g. a config that deterministically OOMs).
const MAX_CONSECUTIVE_UPSTREAM_CRASHES: u32 = 3;

#[derive(Debug, Clone, PartialEq, Eq)]
enum RunExecutionOutcome {
    /// Run finished normally (scored model attempt, or cancelled/shutting down).
    Finished,
    /// Inference server died/became unreachable mid-run; run was recorded as
    /// `RunStatus::Interrupted` (not scored) and `warm_inf` must be torn down.
    UpstreamDied(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UpstreamCrashAction {
    /// Tear down the dead container, back off, and retry on a fresh container.
    Retry { attempt: u32, backoff: Duration },
    /// Too many consecutive crashes on this config: mark it `ConfigStatus::Error`.
    MarkError { attempts: u32 },
}

fn record_upstream_crash(
    crashes: &mut HashMap<String, u32>,
    config_id: &str,
) -> UpstreamCrashAction {
    let count = crashes.entry(config_id.to_string()).or_insert(0);
    *count = count.saturating_add(1);
    let attempts = *count;
    if attempts >= MAX_CONSECUTIVE_UPSTREAM_CRASHES {
        crashes.remove(config_id);
        UpstreamCrashAction::MarkError { attempts }
    } else {
        UpstreamCrashAction::Retry {
            attempt: attempts,
            backoff: run_error_backoff(attempts),
        }
    }
}

/// Decide whether a run must be treated as a dead-upstream harness interruption rather
/// than a scored model attempt.
fn is_upstream_failure(
    sand_status: RunStatus,
    proxy_sum: &crate::proxy::ProxySummary,
    upstream_healthy: bool,
) -> bool {
    if sand_status == RunStatus::Cancelled {
        return false;
    }
    proxy_sum.upstream_aborted
        || (proxy_sum.upstream_errors > 0 && !upstream_healthy)
        || (!upstream_healthy && proxy_sum.total_requests == 0)
}

/// Build the `ActivePhase::RunningSandbox` snapshot from the run's clock, last completed
/// turn, and any currently streaming in-flight turn from the proxy.
#[allow(clippy::too_many_arguments)]
fn build_running_phase(
    run_id: &str,
    config_id: &str,
    model_id: &str,
    device: HardwareTarget,
    task_id: &str,
    repeat_idx: u32,
    timeout_s: u64,
    elapsed_s: f64,
    charged_s: f64,
    last_completed_next_turn: u32,
    last_completed_decode_tok_s: Option<f64>,
    in_flight: Option<crate::proxy::InFlightSnapshot>,
) -> ActivePhase {
    let turn_idx = in_flight
        .map(|f| f.turn_idx.max(last_completed_next_turn))
        .unwrap_or(last_completed_next_turn);
    let live_decode_tok_s = in_flight
        .and_then(|f| f.live_decode_tok_s)
        .or(last_completed_decode_tok_s);
    ActivePhase::RunningSandbox {
        run_id: run_id.to_string(),
        config_id: config_id.to_string(),
        model_id: model_id.to_string(),
        device,
        task_id: task_id.to_string(),
        repeat_idx,
        turn_idx,
        live_decode_tok_s,
        elapsed_s,
        timeout_s,
        charged_s: Some(charged_s),
        in_flight_tokens: in_flight.map(|f| f.streamed_tokens),
        in_flight_secs: in_flight.map(|f| f.elapsed_secs),
    }
}

struct AbortOnDrop(tokio::task::JoinHandle<()>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

async fn execute_single_run(
    st: &Arc<DaemonState>,
    docker: &DockerCtl,
    inf: &RunningInference,
    cfg_rec: &ConfigRecord,
    task_rec: &TaskRecord,
    repeat_idx: u32,
) -> Result<RunExecutionOutcome> {
    // Checked before a run record exists, so a bad fixture never leaves a `running` row behind.
    let loaded = load_active_fixture(task_rec)?;
    let run_id = format!(
        "run-{}-{}",
        &uuid::Uuid::new_v4().to_string()[..8],
        task_rec.id.chars().take(12).collect::<String>()
    );
    let run_dir = st.cfg.runs_dir().join(&run_id);
    let log_writer = RunLogWriter::create(
        run_id.clone(),
        run_dir.clone(),
        st.cfg.max_log_bytes,
        st.log_hub.clone(),
    )?;

    let aid = cfg_rec.artifact_id.clone();
    let art = st
        .db
        .read(move |conn| db_ro::get_artifact(conn, &aid))
        .await?
        .ok_or_else(|| anyhow::anyhow!("artifact {} not found", cfg_rec.artifact_id))?;
    let seed = ms_core::model_settings::run_seed(&cfg_rec.id, &task_rec.id, repeat_idx);
    let settings = match crate::settings_sources::current_settings(
        &st.cfg, &st.db, cfg_rec, &art, seed,
    )
    .await
    {
        Some(cur) => cur.settings,
        // A source unreadable right now. GGUF defaults known (only generation_config.json
        // missing): resolve without it. GGUF defaults unknown: send only the card's
        // overrides and leave the rest to the GGUF via the backend, never neutral values in
        // place of the GGUF's. Either way the run records it and is re-run at a later start
        // if the full settings turn out different.
        None => {
            warn!(config_id = %cfg_rec.id, "sampling sources incomplete; resolving from what is known");
            let model = config_model_settings(&cfg_rec.model_id, &art.hf_repo);
            match crate::settings_sources::gguf_sampling(&st.db, &art).await {
                Some(gguf) => RunSettings::resolved(model.as_ref(), &gguf, None, seed),
                None => RunSettings {
                    model,
                    seed,
                    sampling: None,
                },
            }
        }
    };
    if settings.model.is_none() {
        warn!(
            model_id = %cfg_rec.model_id,
            "no model-settings.toml entry for this model (review its card and add one); \
             running with its GGUF defaults"
        );
    }

    let inf_log_start = inf.current_log_offset();
    inf.attach_run_log(Some(log_writer.clone()));

    let started_at = Utc::now().to_rfc3339();
    let wall_t0 = Instant::now();

    let sandbox_img_digest = docker
        .raw()
        .inspect_image(&st.cfg.sandbox_image)
        .await
        .ok()
        .and_then(|i| i.id)
        .unwrap_or_else(|| st.cfg.sandbox_image.clone());

    let mut run_rec = RunRecord {
        id: run_id.clone(),
        config_id: cfg_rec.id.clone(),
        task_id: task_rec.id.clone(),
        repeat_idx,
        opencode_version: st.cfg.opencode_version.clone(),
        opencode_sha256: sandbox_img_digest,
        status: RunStatus::Running,
        started_at: Some(started_at),
        finished_at: None,
        wall_secs: None,
        model_load_secs: Some(inf.load_telemetry.model_load_secs),
        npu_compile_secs: inf.load_telemetry.npu_compile_secs,
        ttft_p50_ms: None,
        prefill_tok_s: None,
        decode_tok_s: None,
        total_input_tokens: None,
        total_output_tokens: None,
        total_reason_tokens: None,
        total_requests: None,
        total_tool_calls: None,
        valid_tool_calls: None,
        malformed_tool_calls: None,
        failed_edits: None,
        repeated_cmd_loops: None,
        context_compactions: None,
        peak_ram_gib: None,
        peak_vram_gib: None,
        peak_inf_rss_gib: None,
        swap_delta_bytes: None,
        energy_wh: None,
        patch_apply_ok: None,
        compiled: None,
        fail_to_pass_ok: None,
        fail_to_pass_total: None,
        pass_to_pass_ok: None,
        pass_to_pass_total: None,
        unrelated_files: None,
        passed: None,
        inf_log_start_offset: Some(inf_log_start),
        inf_log_end_offset: None,
        logs_compressed: false,
        artifact_bytes: None,
        artifact_dir: Some(run_dir.to_string_lossy().to_string()),
        budget_policy: None,
        charged_secs: None,
        settings_stamp: Some(settings.stamp()),
        settings_json: serde_json::to_string(&settings).ok(),
    };
    st.db.upsert_run(run_rec.clone()).await?;
    st.emit_event(DaemonEvent::RunStarted {
        ts_ms: Utc::now().timestamp_millis(),
        run_id: run_id.clone(),
        config_id: cfg_rec.id.clone(),
        task_id: task_rec.id.clone(),
        repeat_idx,
    });

    // Per-run proxy UDS directory (RAII cleaned after run)
    let sock_guard = WorkDirGuard::create(st.cfg.work_dir().join(format!("sock_{run_id}")))?;
    let proxy_sock = sock_guard.path().join("proxy.sock");

    let st_cb = st.clone();
    let lw_cb = log_writer.clone();
    let rid_cb = run_id.clone();
    let cid_cb = cfg_rec.id.clone();
    let mid_cb = cfg_rec.model_id.clone();
    let dev_cb = cfg_rec.device;
    let tid_cb = task_rec.id.clone();
    let timeout_cb = task_rec.timeout_secs;
    let clock =
        crate::budget::RunClock::new(st.cfg.llm_ref_prefill_tok_s, st.cfg.llm_ref_decode_tok_s);
    let clock_cb = clock.clone();
    // Shared between `turn_cb` and the 2s live ticker so live snapshots never regress turn_idx
    // or lose the last completed turn's decode tok/s between turns.
    let last_turn_state: Arc<std::sync::Mutex<(u32, Option<f64>)>> =
        Arc::new(std::sync::Mutex::new((0, None)));
    let last_turn_cb = last_turn_state.clone();
    let turn_cb = Arc::new(move |tn: crate::proxy::TurnNotification| {
        let msg = format!(
            "[proxy] turn={} status={} ttft={:.0}ms pre={:.1}t/s dec={:.1}t/s in={} out={} tools={} malformed={}{}{}{}",
            tn.seq_idx,
            tn.http_status,
            tn.ttft_ms.unwrap_or(0.0),
            tn.prefill_tok_s.unwrap_or(0.0),
            tn.decode_tok_s.unwrap_or(0.0),
            tn.prompt_tokens.unwrap_or(0),
            tn.completion_tokens.unwrap_or(0),
            tn.tool_calls,
            tn.malformed,
            if tn.loop_triggered {
                " loop_guard=ABORT"
            } else {
                ""
            },
            if tn.turn_limit_reached {
                " turn_limit=STOP"
            } else {
                ""
            },
            if tn.ended_in_reasoning {
                " ended_in_reasoning=YES"
            } else {
                ""
            },
        );
        lw_cb.append(LogStream::Proxy, msg);
        let next_turn = tn.seq_idx + 1;
        let (eff_turn, eff_tps) = if let Ok(mut g) = last_turn_cb.lock() {
            g.0 = g.0.max(next_turn);
            if tn.decode_tok_s.is_some() {
                g.1 = tn.decode_tok_s;
            }
            *g
        } else {
            (next_turn, tn.decode_tok_s)
        };
        st_cb.update_live_phase(build_running_phase(
            &rid_cb,
            &cid_cb,
            &mid_cb,
            dev_cb,
            &tid_cb,
            repeat_idx,
            timeout_cb,
            wall_t0.elapsed().as_secs_f64(),
            clock_cb.charged_secs(),
            eff_turn,
            eff_tps,
            None,
        ));
        st_cb.emit_event(DaemonEvent::TurnCompleted {
            ts_ms: Utc::now().timestamp_millis(),
            run_id: rid_cb.clone(),
            turn_idx: tn.seq_idx,
            ttft_ms: tn.ttft_ms,
            decode_tok_s: tn.decode_tok_s,
            tool_calls: tn.tool_calls,
            malformed: tn.malformed,
        });
    });

    let max_turns = match task_rec.level {
        TaskLevel::L1 => st.cfg.max_turns_l1,
        TaskLevel::L2 => st.cfg.max_turns_l2,
        TaskLevel::L3 => st.cfg.max_turns_l3,
    };
    let proxy = RunProxyHandle::start(
        run_id.clone(),
        proxy_sock,
        inf.endpoint.clone(),
        run_dir.join("proxy_trace.jsonl"),
        settings.clone(),
        LoopLimits {
            max_identical_repeats: st.cfg.max_loop_repeats,
            max_same_tool_repeats: st.cfg.max_same_tool_repeats,
            max_turns,
        },
        Some(st.db.clone()),
        Some(turn_cb),
        Some(clock.clone()),
    )
    .await?;

    st.set_phase(build_running_phase(
        &run_id,
        &cfg_rec.id,
        &cfg_rec.model_id,
        cfg_rec.device,
        &task_rec.id,
        repeat_idx,
        task_rec.timeout_secs,
        0.0,
        0.0,
        0,
        None,
        None,
    ));

    // Keep ActivePhase::RunningSandbox fresh every 2s so `msc status` shows live elapsed,
    // charged time, and streaming token progress during multi-minute reasoning turns.
    let live_ticker = {
        let st_t = st.clone();
        let clock_t = clock.clone();
        let proxy_live = proxy.live_handle();
        let last_turn_t = last_turn_state.clone();
        let rid_t = run_id.clone();
        let cid_t = cfg_rec.id.clone();
        let mid_t = cfg_rec.model_id.clone();
        let dev_t = cfg_rec.device;
        let tid_t = task_rec.id.clone();
        let timeout_t = task_rec.timeout_secs;
        AbortOnDrop(tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_secs(2));
            interval.tick().await; // skip immediate tick; initial phase was just set
            loop {
                interval.tick().await;
                let (next_turn, last_tps) = last_turn_t.lock().map(|g| *g).unwrap_or((0, None));
                let in_flight = proxy_live.in_flight_snapshot();
                st_t.update_live_phase(build_running_phase(
                    &rid_t,
                    &cid_t,
                    &mid_t,
                    dev_t,
                    &tid_t,
                    repeat_idx,
                    timeout_t,
                    wall_t0.elapsed().as_secs_f64(),
                    clock_t.charged_secs(),
                    next_turn,
                    last_tps,
                    in_flight,
                ));
            }
        }))
    };

    let sampler =
        TelemetrySamplerHandle::start(Some(docker.raw().clone()), Some(inf.container_id.clone()));

    let sand_res = run_sandbox(
        docker,
        &st.cfg,
        &run_id,
        &cfg_rec.id,
        cfg_rec.context_size,
        &loaded.dir,
        &loaded.prompt,
        &st.cfg.work_dir(),
        sock_guard.path(),
        &run_dir,
        loaded.meta.sandbox_image.as_deref(),
        &loaded.meta.allowed_paths,
        task_rec.timeout_secs,
        Some(clock.clone()),
        st.cfg.run_wall_cap_factor,
        proxy.stop.clone(),
        Some(st.active_cancel.clone()),
        Some(log_writer.clone()),
    )
    .await;

    drop(live_ticker);

    let proxy_sum = proxy.stop_and_summarize().await;
    if let Some(line) = proxy_sum.prompt_cache_line() {
        log_writer.append(LogStream::Proxy, line);
    }
    let telem = sampler.stop().await;
    drop(sock_guard);

    let charged_secs = sand_res.as_ref().ok().and_then(|s| s.charged_secs);
    let (sand_status, patch_diff, unrelated_files, failed_edits, compactions) = match sand_res {
        Ok(s) => {
            log_writer.append(
                LogStream::Msd,
                format!(
                    "[msd] sandbox finished status={} exit={} files_changed={} loop_aborted={} turn_limited={} upstream_errors={} upstream_aborted={}",
                    s.status.as_str(),
                    s.exit_code,
                    s.files_changed.len(),
                    proxy_sum.loop_aborted,
                    proxy_sum.turn_limited,
                    proxy_sum.upstream_errors,
                    proxy_sum.upstream_aborted
                ),
            );
            (
                s.status,
                s.patch_diff,
                s.unrelated_files,
                s.failed_edits,
                s.context_compactions,
            )
        }
        Err(e) => {
            log_writer.append(LogStream::Msd, format!("[msd] sandbox error: {e}"));
            (RunStatus::Error, String::new(), 0, 0, 0)
        }
    };

    // If the proxy saw HTTP 502s (or zero requests reached the model), check whether the
    // inference container died so we never score a dead-server failure against the model.
    let should_probe_health = sand_status != RunStatus::Cancelled
        && (proxy_sum.upstream_aborted
            || proxy_sum.upstream_errors > 0
            || proxy_sum.total_requests == 0);
    let health_res = if should_probe_health {
        inf.check_health(docker).await
    } else {
        Ok(())
    };
    let upstream_failed = is_upstream_failure(sand_status, &proxy_sum, health_res.is_ok());
    let sand_status = if upstream_failed {
        RunStatus::Interrupted
    } else {
        sand_status
    };

    // Independent Evaluation (skip if daemon is shutting down, cancelled, or upstream died)
    let eval_outcome = if matches!(sand_status, RunStatus::Cancelled | RunStatus::Interrupted)
        || st.shutting_down.load(Ordering::Relaxed)
    {
        None
    } else {
        st.set_phase(ActivePhase::Evaluating {
            run_id: run_id.clone(),
            config_id: cfg_rec.id.clone(),
            task_id: task_rec.id.clone(),
            elapsed_s: 0.0,
        });
        run_evaluator(
            docker,
            &st.cfg,
            &run_id,
            &loaded.dir,
            &st.cfg.work_dir(),
            Some(&patch_diff),
            loaded.meta.sandbox_image.as_deref(),
            Some(&run_dir.join("eval.log")),
            Some(log_writer.clone()),
            300,
        )
        .await
        .ok()
    };

    inf.attach_run_log(None);
    let inf_log_end = inf.current_log_offset();
    let wall_secs = wall_t0.elapsed().as_secs_f64();

    let passed = eval_outcome.as_ref().map(|o| o.passed()).unwrap_or(false);
    run_rec.status = sand_status;
    run_rec.budget_policy = Some(crate::budget::POLICY.to_string());
    run_rec.charged_secs = charged_secs;
    run_rec.finished_at = Some(Utc::now().to_rfc3339());
    run_rec.wall_secs = Some(wall_secs);
    run_rec.ttft_p50_ms = proxy_sum.ttft_p50_ms;
    run_rec.prefill_tok_s = proxy_sum.prefill_tok_s;
    run_rec.decode_tok_s = proxy_sum.decode_tok_s;
    run_rec.total_input_tokens = Some(proxy_sum.total_input_tokens);
    run_rec.total_output_tokens = Some(proxy_sum.total_output_tokens);
    run_rec.total_reason_tokens = Some(proxy_sum.total_reason_tokens);
    run_rec.total_requests = Some(proxy_sum.total_requests);
    run_rec.total_tool_calls = Some(proxy_sum.total_tool_calls);
    run_rec.valid_tool_calls = Some(proxy_sum.valid_tool_calls);
    run_rec.malformed_tool_calls = Some(proxy_sum.malformed_tool_calls);
    run_rec.failed_edits = Some(failed_edits);
    run_rec.repeated_cmd_loops = Some(proxy_sum.repeated_cmd_loops);
    run_rec.context_compactions = Some(compactions);
    run_rec.peak_ram_gib = telem.peak_ram_gib;
    run_rec.peak_vram_gib = telem.peak_vram_gib;
    run_rec.peak_inf_rss_gib = telem.peak_inf_rss_gib;
    run_rec.swap_delta_bytes = Some(telem.swap_delta_bytes);
    run_rec.energy_wh = telem.energy_wh;
    run_rec.unrelated_files = Some(unrelated_files);
    run_rec.inf_log_end_offset = Some(inf_log_end);
    run_rec.passed = if sand_status.is_scored() {
        Some(passed)
    } else {
        None
    };

    if let Some(ref ev) = eval_outcome {
        log_writer.append(
            LogStream::Msd,
            format!(
                "[msd] eval finished exit={} patch_apply={} timed_out={}",
                ev.exit_code, ev.patch_apply_ok, ev.timed_out
            ),
        );
        run_rec.patch_apply_ok = Some(ev.patch_apply_ok);
        if let Some(ref e) = ev.eval {
            run_rec.compiled = Some(e.compiled);
            run_rec.fail_to_pass_ok = Some(e.fail_to_pass_ok);
            run_rec.fail_to_pass_total = Some(e.fail_to_pass_total);
            run_rec.pass_to_pass_ok = Some(e.pass_to_pass_ok);
            run_rec.pass_to_pass_total = Some(e.pass_to_pass_total);
        }
    }

    let upstream_died_reason = if upstream_failed {
        let reason = health_res.err().unwrap_or_else(|| {
            format!(
                "upstream aborted after {} HTTP 502 errors",
                proxy_sum.upstream_errors
            )
        });
        log_writer.append(
            LogStream::Msd,
            format!(
                "[msd] inference server died mid-run ({reason}, upstream_errors={}); \
                 marking run interrupted for retry (not scored)",
                proxy_sum.upstream_errors
            ),
        );
        Some(reason)
    } else {
        None
    };

    st.db.upsert_run(run_rec).await?;
    let outcome_label = if upstream_died_reason.is_some() {
        "INTERRUPTED: upstream died"
    } else if sand_status == RunStatus::Cancelled {
        "CANCELLED"
    } else if passed {
        "PASS"
    } else {
        "FAIL"
    };
    log_writer.finish(&format!("{} ({outcome_label})", sand_status.as_str()));

    st.emit_event(DaemonEvent::RunFinished {
        ts_ms: Utc::now().timestamp_millis(),
        run_id: run_id.clone(),
        config_id: cfg_rec.id.clone(),
        task_id: task_rec.id.clone(),
        status: sand_status,
        passed,
        wall_secs,
    });
    if let Some(ref reason) = upstream_died_reason {
        warn!(
            run_id = %run_id,
            config_id = %cfg_rec.id,
            task_id = %task_rec.id,
            upstream_errors = proxy_sum.upstream_errors,
            wall_secs = format!("{wall_secs:.1}"),
            reason = %reason,
            "inference server died mid-run; run marked interrupted (not scored)"
        );
    } else {
        info!(
            run_id = %run_id,
            config_id = %cfg_rec.id,
            task_id = %task_rec.id,
            passed,
            wall_secs = format!("{wall_secs:.1}"),
            decode_tok_s = format!("{:.1}", proxy_sum.decode_tok_s.unwrap_or(0.0)),
            "completed qualification run"
        );
    }

    // Background zstd compression of finished run logs
    let db_zst = st.db.clone();
    let rid_zst = run_id.clone();
    let dir_zst = run_dir.clone();
    tokio::spawn(async move {
        if let Ok(bytes) = compress_run_dir(dir_zst).await {
            let _ = db_zst.mark_run_compressed(rid_zst, bytes).await;
        }
    });

    match upstream_died_reason {
        Some(reason) => Ok(RunExecutionOutcome::UpstreamDied(reason)),
        None => Ok(RunExecutionOutcome::Finished),
    }
}

fn canonical_model_id(spec: &str) -> String {
    let s = spec.trim();
    if let Some(rest) = s
        .strip_prefix("https://huggingface.co/")
        .or_else(|| s.strip_prefix("http://huggingface.co/"))
    {
        let parts: Vec<&str> = rest.trim_end_matches('/').split('/').collect();
        if parts.len() >= 2 {
            return format!("{}/{}", parts[0], parts[1]);
        }
    }
    if let Some((repo, _)) = s.split_once(':')
        && repo.contains('/')
    {
        return repo.to_string();
    }
    s.to_string()
}

fn short_display_name(model_id: &str) -> String {
    model_id
        .rsplit('/')
        .next()
        .unwrap_or(model_id)
        .trim_end_matches("-GGUF")
        .trim_end_matches("-Instruct")
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_cfg(
        id: &str,
        art: &str,
        dev: HardwareTarget,
        stage: u32,
        status: ConfigStatus,
        prio: i32,
    ) -> ConfigRecord {
        ConfigRecord {
            id: id.into(),
            hardware_profile_id: "hw".into(),
            model_id: "m".into(),
            artifact_id: art.into(),
            device: dev,
            backend: "llama.cpp".into(),
            backend_image_digest: "img".into(),
            context_size: 131_072,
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
            stage,
            status,
            skip_or_fail_reason: None,
            priority: prio,
            created_at: "2026-01-01T00:00:00Z".into(),
            updated_at: "2026-01-01T00:00:00Z".into(),
            model_display_name: None,
            quantization: None,
        }
    }

    fn mk_task(id: &str, level: TaskLevel) -> TaskRecord {
        TaskRecord {
            id: id.into(),
            suite_name: "s".into(),
            level,
            category: "rust".into(),
            weight: level.default_weight(),
            timeout_secs: 300,
            fixture_hash: "h".into(),
            fixture_path: "/tmp".into(),
        }
    }

    #[test]
    fn scheduler_enforces_stage1_first_and_locality() {
        let tasks = vec![mk_task("A01", TaskLevel::L1), mk_task("B01", TaskLevel::L2)];
        let cfgs = vec![
            mk_cfg(
                "old_s2",
                "art1",
                HardwareTarget::GpuNvidia,
                2,
                ConfigStatus::PassedL1,
                100,
            ),
            mk_cfg(
                "new_s1",
                "art2",
                HardwareTarget::GpuNvidia,
                1,
                ConfigStatus::Queued,
                100,
            ),
        ];

        // When warm container is old_s2 at stage 2, locality finishes old_s2's current stage first
        let wu_warm = select_next_work_unit(
            &cfgs,
            &tasks,
            &[],
            &HashSet::new(),
            Some(WarmContext {
                config_id: "old_s2",
                stage: 2,
            }),
            None,
            3,
        )
        .unwrap();
        assert_eq!(wu_warm.config_id, "old_s2");

        // The warm container just finished stage 1 (warm_stage=1, now stage 2): it continues into
        // Stage 2 on its loaded weights; an equal-priority newcomer waits (no cache thrash).
        let wu_boundary = select_next_work_unit(
            &cfgs,
            &tasks,
            &[],
            &HashSet::new(),
            Some(WarmContext {
                config_id: "old_s2",
                stage: 1,
            }),
            None,
            3,
        )
        .unwrap();
        assert_eq!(
            wu_boundary.config_id, "old_s2",
            "a started model continues across the stage boundary"
        );

        // When no warm container (stage boundary), Stage-1 newcomer preempts Stage-2 work!
        let wu_cold =
            select_next_work_unit(&cfgs, &tasks, &[], &HashSet::new(), None, None, 3).unwrap();
        assert_eq!(wu_cold.config_id, "new_s1");
        assert_eq!(wu_cold.stage, 1);

        // Artifact grouping: after finishing art1 on gpu:nvidia, prefer art1 on gpu:intel before art2 on gpu:nvidia
        let cfgs2 = vec![
            mk_cfg(
                "c_art1_intel",
                "art1",
                HardwareTarget::GpuIntel,
                1,
                ConfigStatus::Queued,
                100,
            ),
            mk_cfg(
                "c_art2_nv",
                "art2",
                HardwareTarget::GpuNvidia,
                1,
                ConfigStatus::Queued,
                100,
            ),
        ];
        let wu_art =
            select_next_work_unit(&cfgs2, &tasks, &[], &HashSet::new(), None, Some("art1"), 3)
                .unwrap();
        assert_eq!(wu_art.config_id, "c_art1_intel");

        // Cache-aware scheduling: when old_s2's artifact IS already cached on disk and new_s1 is NOT,
        // finish old_s2 Stage 2 before evicting/downloading new_s1 (at equal priority)
        let mut cached = HashSet::new();
        cached.insert("art1".to_string());
        let wu_cached = select_next_work_unit(&cfgs, &tasks, &[], &cached, None, None, 3).unwrap();
        assert_eq!(
            wu_cached.config_id, "old_s2",
            "cached Stage-2 config should finish before uncached equal-prio peer"
        );

        // Explicit high priority (--priority high) still preempts cached Stage-2 work!
        let cfgs_prio = vec![
            mk_cfg(
                "old_s2",
                "art1",
                HardwareTarget::GpuNvidia,
                2,
                ConfigStatus::PassedL1,
                100,
            ),
            mk_cfg(
                "urgent_s1",
                "art2",
                HardwareTarget::GpuNvidia,
                1,
                ConfigStatus::Queued,
                200,
            ),
        ];
        let wu_urgent =
            select_next_work_unit(&cfgs_prio, &tasks, &[], &cached, None, None, 3).unwrap();
        assert_eq!(
            wu_urgent.config_id, "urgent_s1",
            "explicit high priority must preempt cached Stage-2"
        );
    }

    #[test]
    fn started_model_runs_l1_l2_l3_before_the_next_model() {
        let tasks = vec![
            mk_task("A01", TaskLevel::L1),
            mk_task("B01", TaskLevel::L2),
            mk_task("C01", TaskLevel::L3),
        ];
        // "fin" just passed L2 and was promoted to Stage 3; "next" was prefetched (weights on
        // disk) and has not started. Equal priority.
        let cfgs = vec![
            mk_cfg(
                "fin",
                "art_fin",
                HardwareTarget::GpuNvidia,
                3,
                ConfigStatus::PassedL2,
                100,
            ),
            mk_cfg(
                "next",
                "art_next",
                HardwareTarget::GpuNvidia,
                1,
                ConfigStatus::Queued,
                100,
            ),
        ];
        let runs = vec![mk_run("fin", "A01", true), mk_run("fin", "B01", true)];
        let cached: HashSet<String> = ["art_fin".to_string(), "art_next".to_string()].into();

        // L2 -> L3 boundary with the finalist warm: it goes on to L3.
        let warm = Some(WarmContext {
            config_id: "fin",
            stage: 2,
        });
        let wu =
            select_next_work_unit(&cfgs, &tasks, &runs, &cached, warm, Some("art_fin"), 3).unwrap();
        assert_eq!((wu.config_id.as_str(), wu.stage), ("fin", 3));

        // Same after a daemon restart (no warm container, no last artifact).
        let wu = select_next_work_unit(&cfgs, &tasks, &runs, &cached, None, None, 3).unwrap();
        assert_eq!(
            wu.config_id, "fin",
            "a started, cached model finishes first"
        );

        // Strictly higher priority still preempts at the boundary (user's choice).
        let mut urgent = cfgs.clone();
        urgent[1].priority = 200;
        let warm = Some(WarmContext {
            config_id: "fin",
            stage: 2,
        });
        let wu = select_next_work_unit(&urgent, &tasks, &runs, &cached, warm, Some("art_fin"), 3)
            .unwrap();
        assert_eq!(wu.config_id, "next");

        // ...but never in the middle of a stage.
        let mid_runs = vec![mk_run("fin", "A01", true), mk_run("fin", "B01", true)];
        let two_l3 = vec![
            tasks[0].clone(),
            tasks[1].clone(),
            tasks[2].clone(),
            mk_task("C02", TaskLevel::L3),
        ];
        let mut mid = mid_runs.clone();
        let mut r = mk_run("fin", "C01", true);
        r.repeat_idx = 0;
        mid.push(r);
        let warm = Some(WarmContext {
            config_id: "fin",
            stage: 3,
        });
        let wu = select_next_work_unit(&urgent, &two_l3, &mid, &cached, warm, Some("art_fin"), 3)
            .unwrap();
        assert_eq!(wu.config_id, "fin");
    }

    #[test]
    fn prefetch_follows_the_scheduler_order_for_started_models() {
        // After a restart: finalists F1 (running) and F2 are cached and started, with L3
        // pending; N1 is a new, uncached model. The scheduler runs F2 after F1, so with a
        // one-model lookahead nothing should be downloaded yet.
        let cfgs = vec![
            mk_cfg(
                "f1",
                "art_f1",
                HardwareTarget::GpuNvidia,
                3,
                ConfigStatus::PassedL2,
                100,
            ),
            mk_cfg(
                "f2",
                "art_f2",
                HardwareTarget::GpuNvidia,
                3,
                ConfigStatus::PassedL2,
                100,
            ),
            mk_cfg(
                "n1",
                "art_n1",
                HardwareTarget::GpuNvidia,
                1,
                ConfigStatus::Queued,
                100,
            ),
        ];
        let cached: HashSet<String> = ["art_f1".to_string(), "art_f2".to_string()].into();
        let started: HashSet<String> = ["f1".to_string(), "f2".to_string()].into();
        assert_eq!(
            select_next_prefetch_artifact(&cfgs, &cached, &started, Some("art_f1"), 1),
            None
        );
        assert_eq!(
            select_next_prefetch_artifact(&cfgs, &cached, &started, Some("art_f1"), 2).as_deref(),
            Some("art_n1")
        );
    }

    #[test]
    fn other_configs_of_the_loaded_artifact_go_before_a_resumed_model() {
        let tasks = vec![mk_task("A01", TaskLevel::L1), mk_task("C01", TaskLevel::L3)];
        // A's GPU config just finished; A's CPU config has not started. B is a started,
        // cached finalist. Finish artifact A first while its weights are hot.
        let cfgs = vec![
            mk_cfg(
                "a_gpu",
                "art_a",
                HardwareTarget::GpuNvidia,
                3,
                ConfigStatus::Completed,
                100,
            ),
            mk_cfg(
                "a_cpu",
                "art_a",
                HardwareTarget::Cpu,
                1,
                ConfigStatus::Queued,
                100,
            ),
            mk_cfg(
                "b_gpu",
                "art_b",
                HardwareTarget::GpuNvidia,
                3,
                ConfigStatus::PassedL2,
                100,
            ),
        ];
        let runs = vec![mk_run("a_gpu", "A01", true), mk_run("b_gpu", "A01", true)];
        let cached: HashSet<String> = ["art_a".to_string(), "art_b".to_string()].into();
        let wu =
            select_next_work_unit(&cfgs, &tasks, &runs, &cached, None, Some("art_a"), 3).unwrap();
        assert_eq!(wu.config_id, "a_cpu");
    }

    #[test]
    fn prefetch_selector_respects_order_and_lookahead_cap() {
        let cfgs = vec![
            mk_cfg(
                "c1",
                "art1",
                HardwareTarget::GpuNvidia,
                1,
                ConfigStatus::Queued,
                100,
            ),
            mk_cfg(
                "c2",
                "art2",
                HardwareTarget::GpuNvidia,
                1,
                ConfigStatus::Queued,
                100,
            ),
            mk_cfg(
                "c3",
                "art3",
                HardwareTarget::GpuNvidia,
                1,
                ConfigStatus::Queued,
                100,
            ),
            mk_cfg(
                "c4",
                "art4",
                HardwareTarget::GpuNvidia,
                1,
                ConfigStatus::Queued,
                100,
            ),
        ];
        let mut cached = HashSet::new();
        cached.insert("art1".to_string());

        // While art1 is active, prefetch art2 (X+1)
        assert_eq!(
            select_next_prefetch_artifact(&cfgs, &cached, &HashSet::new(), Some("art1"), 2)
                .as_deref(),
            Some("art2")
        );

        // Once art2 is cached, prefetch art3 (X+2)
        cached.insert("art2".to_string());
        assert_eq!(
            select_next_prefetch_artifact(&cfgs, &cached, &HashSet::new(), Some("art1"), 2)
                .as_deref(),
            Some("art3")
        );

        // Once art2 and art3 are both cached, hit max_prefetch_models=2 cap -> None!
        cached.insert("art3".to_string());
        assert_eq!(
            select_next_prefetch_artifact(&cfgs, &cached, &HashSet::new(), Some("art1"), 2),
            None
        );

        // Verify execution order and prefetch order agree on FIFO created_at even when artifact_id hashes sort oppositely
        let mut c_early = mk_cfg(
            "c_early",
            "zzz-early",
            HardwareTarget::GpuNvidia,
            1,
            ConfigStatus::Queued,
            100,
        );
        c_early.created_at = "2026-01-01T00:00:01Z".into();
        let mut c_late = mk_cfg(
            "c_late",
            "aaa-late",
            HardwareTarget::GpuNvidia,
            1,
            ConfigStatus::Queued,
            100,
        );
        c_late.created_at = "2026-01-01T00:00:02Z".into();
        let tasks = vec![mk_task("A01", TaskLevel::L1)];
        let fifo_cfgs = vec![c_late, c_early];
        let wu =
            select_next_work_unit(&fifo_cfgs, &tasks, &[], &HashSet::new(), None, None, 3).unwrap();
        assert_eq!(wu.config_id, "c_early");
        assert_eq!(
            select_next_prefetch_artifact(&fifo_cfgs, &HashSet::new(), &HashSet::new(), None, 2)
                .as_deref(),
            Some("zzz-early")
        );
    }

    fn mk_run(cfg: &str, task: &str, passed: bool) -> RunRecord {
        serde_json::from_value(serde_json::json!({
            "id": format!("run-{cfg}-{task}"),
            "config_id": cfg,
            "task_id": task,
            "repeat_idx": 0,
            "opencode_version": "test",
            "opencode_sha256": "test",
            "status": RunStatus::Completed,
            "passed": passed,
            "logs_compressed": false,
        }))
        .unwrap()
    }

    /// L1 + L2 suite where config `id` passes `l2_pass` of 4 L2 tasks (and all L1).
    fn runs_for(id: &str, l2_pass: usize) -> Vec<RunRecord> {
        let mut v = vec![mk_run(id, "A01", true)];
        for i in 0..4 {
            v.push(mk_run(id, &format!("B0{i}"), i < l2_pass));
        }
        v
    }

    fn suite(with_l3: bool) -> Vec<TaskRecord> {
        let mut t = vec![mk_task("A01", TaskLevel::L1)];
        for i in 0..4 {
            t.push(mk_task(&format!("B0{i}"), TaskLevel::L2));
        }
        if with_l3 {
            t.push(mk_task("C01", TaskLevel::L3));
        }
        t
    }

    fn no_holds() -> std::collections::HashSet<String> {
        std::collections::HashSet::new()
    }

    fn old_timeout(cfg: &str, task: &str) -> RunRecord {
        let mut r = mk_run(cfg, task, false);
        r.status = RunStatus::Timeout;
        r
    }

    fn rerun_rules() -> RerunRules {
        RerunRules {
            l1_fail_fast: 2,
            l1_min_pass_rate: 0.95,
            margin: 0.15,
        }
    }

    #[test]
    fn repeated_run_errors_back_off() {
        assert_eq!(run_error_backoff(0), Duration::ZERO);
        assert_eq!(run_error_backoff(1), Duration::from_secs(5));
        assert_eq!(run_error_backoff(2), Duration::from_secs(10));
        assert_eq!(run_error_backoff(4), Duration::from_secs(40));
        assert_eq!(run_error_backoff(10), Duration::from_secs(300));
        assert_eq!(run_error_backoff(u32::MAX), Duration::from_secs(300));
    }

    #[test]
    fn old_timeouts_rerun_where_the_outcome_can_change() {
        let tasks = suite(true);
        // "act": in progress at Stage 3 with an L2 timeout -> back to Stage 2.
        // "best": leader, all passed. "close": pruned at 3/4 L2 with its only failure a
        // timeout -> would tie the leader, so re-run. "far": finished Stage 2 below the gate
        // (Completed@2) at 0/4 with one timeout -> 1/4 at best, can't reach L3, left alone.
        // "run3": running at Stage 3 with an L3 timeout -> stays Running at Stage 3.
        let mut cfgs = vec![
            mk_cfg(
                "act",
                "a1",
                HardwareTarget::GpuNvidia,
                3,
                ConfigStatus::PassedL2,
                100,
            ),
            mk_cfg(
                "best",
                "a2",
                HardwareTarget::GpuNvidia,
                3,
                ConfigStatus::PassedL2,
                100,
            ),
            mk_cfg(
                "close",
                "a3",
                HardwareTarget::GpuNvidia,
                2,
                ConfigStatus::Pruned,
                100,
            ),
            mk_cfg(
                "far",
                "a4",
                HardwareTarget::GpuNvidia,
                2,
                ConfigStatus::Completed,
                100,
            ),
            mk_cfg(
                "run3",
                "a5",
                HardwareTarget::GpuNvidia,
                3,
                ConfigStatus::Running,
                100,
            ),
        ];
        let mut runs = runs_for("best", 4);
        runs.extend(runs_for("act", 3));
        runs.retain(|r| !(r.config_id == "act" && r.task_id == "B03"));
        runs.push(old_timeout("act", "B03"));
        runs.extend(runs_for("close", 3));
        runs.retain(|r| !(r.config_id == "close" && r.task_id == "B03"));
        runs.push(old_timeout("close", "B03"));
        runs.extend(runs_for("far", 0));
        runs.retain(|r| !(r.config_id == "far" && r.task_id == "B03"));
        runs.push(old_timeout("far", "B03"));
        runs.extend(runs_for("run3", 4));
        runs.push(old_timeout("run3", "C01"));
        // A timeout under the new clock, and an old timeout that still passed: not re-run.
        let mut new_clock = old_timeout("best", "C01");
        new_clock.budget_policy = Some(crate::budget::POLICY.into());
        runs.push(new_clock);
        let mut passed_anyway = old_timeout("best", "B03");
        passed_anyway.passed = Some(true);
        runs.retain(|r| !(r.config_id == "best" && r.task_id == "B03"));
        runs.push(passed_anyway);

        let mut got = timed_out_reruns(&cfgs, &tasks, &runs, &no_holds(), &[], &rerun_rules());
        got.sort_by(|a, b| a.config_id.cmp(&b.config_id));
        let summary: Vec<(&str, usize, ConfigStatus, u32)> = got
            .iter()
            .map(|r| {
                (
                    r.config_id.as_str(),
                    r.run_ids.len(),
                    r.reopen_status,
                    r.reopen_stage,
                )
            })
            .collect();
        assert_eq!(
            summary,
            vec![
                ("act", 1, ConfigStatus::PassedL1, 2),
                ("close", 1, ConfigStatus::PassedL1, 2),
                ("run3", 1, ConfigStatus::Running, 3),
            ]
        );

        // Held models and disabled devices are left for later.
        let held: std::collections::HashSet<String> = ["m".to_string()].into();
        assert!(timed_out_reruns(&cfgs, &tasks, &runs, &held, &[], &rerun_rules()).is_empty());
        cfgs.iter_mut().for_each(|c| c.device = HardwareTarget::Cpu);
        assert!(
            timed_out_reruns(
                &cfgs,
                &tasks,
                &runs,
                &no_holds(),
                &[HardwareTarget::GpuNvidia],
                &rerun_rules()
            )
            .is_empty()
        );
    }

    #[test]
    fn stage2_is_a_gate_not_a_ranking() {
        // L1+L2 no longer separate the top models (five configs at 100%), so Stage 2 passes
        // every config within the margin of the leader to the L3 screen; top-K by L1+L2 no
        // longer decides who gets to L3.
        assert!(stage2_gate(0.9, 1.0, 0.15));
        assert!(stage2_gate(1.0, 1.0, 0.15));
        assert!(
            !stage2_gate(0.5, 1.0, 0.15),
            "second place far behind no longer qualifies by rank"
        );
    }

    #[test]
    fn stage3_screens_each_l3_task_once_and_stage4_runs_the_repeats() {
        let tasks = suite(true);
        let mut runs = runs_for("s", 4);
        let screen = mk_cfg(
            "s",
            "art",
            HardwareTarget::GpuNvidia,
            3,
            ConfigStatus::PassedL2,
            100,
        );
        assert_eq!(
            next_task_for_config(&screen, &tasks, &runs, 3).map(|w| (w.task_id, w.repeat_idx)),
            Some(("C01".to_string(), 0))
        );
        runs.push(mk_run("s", "C01", true));
        assert!(
            next_task_for_config(&screen, &tasks, &runs, 3).is_none(),
            "the screen is one repeat"
        );
        let finals = mk_cfg(
            "s",
            "art",
            HardwareTarget::GpuNvidia,
            4,
            ConfigStatus::PassedL2,
            100,
        );
        assert_eq!(active_stage(&finals), 4);
        assert_eq!(
            next_task_for_config(&finals, &tasks, &runs, 3).map(|w| (w.task_id, w.repeat_idx)),
            Some(("C01".to_string(), 1))
        );
    }

    #[test]
    fn finals_wait_until_no_config_has_earlier_work() {
        // Screen broadly first: a config's L3 repeats (Stage 4) run only once no other config
        // has L1, L2 or L3-screen work, even when the finalist is warm and higher priority.
        let tasks = suite(true);
        let mut runs = runs_for("fin", 4);
        runs.push(mk_run("fin", "C01", true));
        let cfgs = vec![
            mk_cfg(
                "fin",
                "a1",
                HardwareTarget::GpuNvidia,
                4,
                ConfigStatus::PassedL2,
                300,
            ),
            mk_cfg(
                "scr",
                "a2",
                HardwareTarget::GpuNvidia,
                1,
                ConfigStatus::Queued,
                100,
            ),
        ];
        let warm = WarmContext {
            config_id: "fin",
            stage: 4,
        };
        let cached: HashSet<String> = ["a1".to_string(), "a2".to_string()].into();
        let wu = select_next_work_unit(&cfgs, &tasks, &runs, &cached, Some(warm), Some("a1"), 3)
            .unwrap();
        assert_eq!(wu.config_id, "scr");
        // Nothing earlier left: the finals run.
        let wu = select_next_work_unit(&cfgs[..1], &tasks, &runs, &cached, None, None, 3).unwrap();
        assert_eq!((wu.config_id.as_str(), wu.repeat_idx), ("fin", 1));
    }

    /// A config that finished its L3 screen (C01, the only L3 task in `suite(true)`).
    fn screened(id: &str, pass: bool) -> (ConfigRecord, Vec<RunRecord>) {
        let mut runs = runs_for(id, 4);
        runs.push(mk_run(id, "C01", pass));
        (
            mk_cfg(
                id,
                id,
                HardwareTarget::GpuNvidia,
                3,
                ConfigStatus::PassedL2,
                100,
            ),
            runs,
        )
    }

    #[test]
    fn finals_are_decided_once_for_everyone_after_screening() {
        // Review findings: deciding each config's finals when its own screen finished made the
        // first config to finish a finalist whatever its score; reopened or upgraded configs
        // could sit at Stage 3 with no work forever. Finals are decided in one pass, once no
        // config has L1/L2/screen work left, over all screened configs.
        let tasks = suite(true);
        let (low, mut runs) = screened("low", false);
        let (high, r) = screened("high", true);
        runs.extend(r);
        let queued = mk_cfg(
            "new",
            "new",
            HardwareTarget::GpuNvidia,
            1,
            ConfigStatus::Queued,
            1,
        );
        let mut cfgs = vec![low.clone(), high.clone(), queued];
        let held = no_holds();
        // Someone still has earlier work: no decision yet, whoever finished first.
        assert_eq!(
            plan_finals(&cfgs, &tasks, &tasks, &runs, &held, 1, 0.15, 3),
            None
        );
        cfgs.pop();
        let plan = plan_finals(&cfgs, &tasks, &tasks, &runs, &held, 1, 0.15, 3).unwrap();
        assert_eq!(plan.finalists, vec!["high".to_string()]);
        assert_eq!(plan.screened_only, vec!["low".to_string()]);
        // Top-K admits second place.
        let plan = plan_finals(&cfgs, &tasks, &tasks, &runs, &held, 2, 0.15, 3).unwrap();
        assert_eq!(plan.finalists.len(), 2);
        // One repeat only: nobody needs finals.
        let plan = plan_finals(&cfgs, &tasks, &tasks, &runs, &held, 2, 0.15, 1).unwrap();
        assert!(plan.finalists.is_empty() && plan.screened_only.len() == 2);
    }

    #[test]
    fn finals_edge_cases_from_review() {
        let tasks = suite(true);
        // A paused-then-resumed model leaves its waiting config at Queued@3: still decided.
        let (mut resumed, runs) = screened("resumed", true);
        resumed.status = ConfigStatus::Queued;
        let plan = plan_finals(
            std::slice::from_ref(&resumed),
            &tasks,
            &tasks,
            &runs,
            &no_holds(),
            1,
            0.15,
            3,
        )
        .unwrap();
        assert_eq!(plan.finalists, vec!["resumed".to_string()]);

        // A quarantined L3 task: the screen is not complete without it, so nobody is ranked
        // on fewer tasks (it is not runnable work either, so the decision just waits).
        let mut full = tasks.clone();
        full.push(mk_task("C02", TaskLevel::L3));
        let (w, runs) = screened("w", true);
        assert_eq!(
            plan_finals(
                std::slice::from_ref(&w),
                &full,
                &tasks,
                &runs,
                &no_holds(),
                1,
                0.15,
                3
            ),
            Some(FinalsPlan::default())
        );

        // A runnable config of a held (e.g. still resolving) model is still work the scheduler
        // will run, so finals wait for it.
        let (w, mut runs) = screened("w", true);
        let resolving = mk_cfg(
            "r",
            "r",
            HardwareTarget::GpuNvidia,
            1,
            ConfigStatus::Queued,
            100,
        );
        runs.extend(runs_for("other", 0));
        let held: HashSet<String> = ["m".to_string()].into();
        assert_eq!(
            plan_finals(&[w, resolving], &tasks, &tasks, &runs, &held, 1, 0.15, 3),
            None
        );
    }

    #[tokio::test]
    async fn a_finalist_with_its_repeats_already_run_completes() {
        // Review finding: a config promoted to finals whose repeats already exist (an upgrade
        // from the one-stage L3, or a re-run of only its repeat-0 run) had no work at Stage 4
        // and never completed.
        let dir = tempfile::tempdir().unwrap();
        let st = crate::state::tests::test_state(dir.path());
        let (c, mut runs) = screened("done", true);
        for rep in 1..3 {
            let mut r = mk_run("done", "C01", true);
            r.repeat_idx = rep;
            r.id = format!("run-done-C01-{rep}");
            runs.push(r);
        }
        seed(&st.db, ModelStatus::Active, vec![c], runs).await;
        assert_eq!(decide_finals(&st).await.unwrap(), 1);
        let c = config(&st, "done").await;
        assert_eq!((c.status, c.stage), (ConfigStatus::Completed, 4));
    }

    #[tokio::test]
    async fn finals_do_not_overwrite_a_concurrent_drop() {
        // Review finding: decide_finals plans from a snapshot; a pause or drop landing before
        // its write must win.
        let dir = tempfile::tempdir().unwrap();
        let st = crate::state::tests::test_state(dir.path());
        let (c, runs) = screened("x", true);
        seed(&st.db, ModelStatus::Active, vec![c], runs).await;
        let moved = st
            .db
            .move_config_if(
                "x".into(),
                (ConfigStatus::PassedL2, 3),
                (ConfigStatus::PassedL2, 4),
            )
            .await
            .unwrap();
        assert!(moved);
        st.db
            .update_config_status("x".into(), ConfigStatus::Dropped, None, None)
            .await
            .unwrap();
        let moved = st
            .db
            .move_config_if(
                "x".into(),
                (ConfigStatus::PassedL2, 4),
                (ConfigStatus::Completed, 4),
            )
            .await
            .unwrap();
        assert!(!moved);
        assert_eq!(config(&st, "x").await.status, ConfigStatus::Dropped);
    }

    #[test]
    fn finals_ranking_ignores_configs_that_cannot_run() {
        // A dropped leader, or a held model's config, neither sets the bar nor takes a slot.
        let tasks = suite(true);
        let (mut dropped, mut runs) = screened("dropped", true);
        dropped.status = ConfigStatus::Dropped;
        let (live, r) = screened("live", false);
        runs.extend(r);
        let plan = plan_finals(
            &[dropped, live],
            &tasks,
            &tasks,
            &runs,
            &no_holds(),
            1,
            0.15,
            3,
        )
        .unwrap();
        assert_eq!(plan.finalists, vec!["live".to_string()]);
        let (a, runs) = screened("a", true);
        let held: HashSet<String> = ["m".to_string()].into();
        assert_eq!(
            plan_finals(&[a], &tasks, &tasks, &runs, &held, 1, 0.15, 3),
            Some(FinalsPlan::default())
        );
    }

    #[test]
    fn an_interrupted_screen_run_is_not_a_result() {
        let tasks = suite(true);
        let (c, mut runs) = screened("c", true);
        runs.last_mut().unwrap().status = RunStatus::Interrupted;
        assert!(l3_screen_scores(std::slice::from_ref(&c), &tasks, &runs).is_empty());
        // ... and it is work still to do, so finals wait.
        assert_eq!(
            plan_finals(&[c], &tasks, &tasks, &runs, &no_holds(), 1, 0.15, 3),
            None
        );
    }

    #[tokio::test]
    async fn weights_of_configs_waiting_for_the_finals_decision_can_be_reclaimed() {
        // Review finding: finals wait for every screen, so screened configs stay non-terminal
        // for a long time; counting them as active pinned their weights and starved the disk.
        let dir = tempfile::tempdir().unwrap();
        let st = crate::state::tests::test_state(dir.path());
        let (waiting, mut runs) = screened("waiting", true);
        let screening = mk_cfg(
            "screening",
            "screening",
            HardwareTarget::GpuNvidia,
            3,
            ConfigStatus::PassedL2,
            100,
        );
        runs.extend(runs_for("screening", 4));
        seed(&st.db, ModelStatus::Active, vec![waiting, screening], runs).await;
        let (w, s) = st
            .db
            .read(|conn| {
                Ok((
                    db_ro::artifact_active_refcount(conn, "waiting", &[])?,
                    db_ro::artifact_active_refcount(conn, "screening", &[])?,
                ))
            })
            .await
            .unwrap();
        assert_eq!((w, s), (0, 1));
    }

    fn quant_art(quant: &str, gib: f64) -> ArtifactRecord {
        ArtifactRecord {
            id: quant.into(),
            quantization: quant.into(),
            size_bytes: (gib * (1u64 << 30) as f64) as u64,
            // Qwen3.5/4-style hybrid attention: 40 layers, 10 with a KV cache, 256K context.
            gguf_meta: Some(ms_core::types::GgufMeta {
                architecture: Some("qwen3_5_moe".into()),
                n_layers: Some(40),
                kv_layers: Some(10),
                n_kv_heads: Some(2),
                head_dim: Some(256),
                context_length: Some(262_144),
                ..Default::default()
            }),
            ..upgraded("x")
        }
    }

    fn pick(arts: &[ArtifactRecord]) -> (String, u32, bool) {
        let cfg = ms_core::config::MsConfig::default();
        let (a, ctx, hybrid) = select_best_artifact_for_device(
            arts,
            &crate::hw::tests::reference_profile(),
            HardwareTarget::GpuNvidia,
            None,
            &cfg,
            "q8_0",
        )
        .unwrap();
        (a.quantization.clone(), ctx, hybrid)
    }

    #[tokio::test]
    async fn a_precise_config_is_not_added_to_a_model_paused_or_dropped_meanwhile() {
        // Review finding: the pass decides from a snapshot taken minutes earlier (one HF
        // listing per model); the add re-checks the model in the same transaction.
        let dir = tempfile::tempdir().unwrap();
        let st = crate::state::tests::test_state(dir.path());
        let model = |id: &str, status| ModelRecord {
            id: id.into(),
            display_name: id.into(),
            source_spec: id.into(),
            priority: 100,
            status,
            error_message: None,
            added_at: "now".into(),
        };
        let cfg_for = |m: &str| ConfigRecord {
            id: format!("{m}-q8"),
            model_id: m.into(),
            artifact_id: format!("{m}-art"),
            ..mk_cfg(
                "x",
                "x",
                HardwareTarget::GpuNvidia,
                1,
                ConfigStatus::Queued,
                100,
            )
        };
        let art_for = |m: &str| ArtifactRecord {
            id: format!("{m}-art"),
            model_id: m.into(),
            ..quant_art("Q8_0", 30.0)
        };
        // The "hw" profile the configs point at ("m" is an unrelated model).
        seed_model_and_artifact(&st.db, ModelStatus::Active).await;
        for (m, status) in [
            ("done", ModelStatus::Completed),
            ("paused", ModelStatus::Paused),
            ("dropped", ModelStatus::Dropped),
        ] {
            st.db.upsert_model(model(m, status)).await.unwrap();
        }
        for m in ["done", "paused", "dropped"] {
            let added = st
                .db
                .add_precise_config(art_for(m), cfg_for(m))
                .await
                .unwrap();
            assert_eq!(added, m == "done", "{m}");
        }
        let (models, cfgs) = st
            .db
            .read(|c| Ok((db_ro::list_models(c)?, db_ro::list_configs(c)?)))
            .await
            .unwrap();
        let status = |id: &str| models.iter().find(|m| m.id == id).unwrap().status;
        assert_eq!(status("done"), ModelStatus::Active);
        assert_eq!(status("paused"), ModelStatus::Paused);
        assert!(cfgs.iter().any(|c| c.id == "done-q8"));
        assert!(
            !cfgs
                .iter()
                .any(|c| c.id == "paused-q8" || c.id == "dropped-q8")
        );
        // Adding it again (another model resolving to the same file) changes nothing.
        assert!(
            !st.db
                .add_precise_config(art_for("done"), cfg_for("done"))
                .await
                .unwrap()
        );
    }

    #[tokio::test]
    async fn a_load_fault_does_not_override_a_pause_made_during_the_check() {
        // Review finding: the load check can take minutes; a pause or drop made meanwhile
        // must stand, not be overwritten with `error`.
        let dir = tempfile::tempdir().unwrap();
        let st = crate::state::tests::test_state(dir.path());
        seed_model_and_artifact(&st.db, ModelStatus::Active).await;
        for (id, status) in [
            ("run", ConfigStatus::Running),
            ("held", ConfigStatus::Paused),
        ] {
            st.db
                .upsert_config(mk_cfg(id, "art", HardwareTarget::GpuNvidia, 1, status, 100))
                .await
                .unwrap();
        }
        assert!(mark_load_fault(&st, "run", "ctx".into()).await);
        assert!(!mark_load_fault(&st, "held", "ctx".into()).await);
        let cfgs = st.db.read(db_ro::list_configs).await.unwrap();
        let status = |id: &str| cfgs.iter().find(|c| c.id == id).unwrap().status;
        assert_eq!(status("run"), ConfigStatus::Error);
        assert_eq!(status("held"), ConfigStatus::Paused);
    }

    #[test]
    fn a_model_tested_on_a_less_precise_quant_gets_a_precise_config() {
        // User: models already tested on a fast lower-precision quant (e.g. Qwen3.6 on
        // Q4_K_M) keep their results and get a config on the most precise quant that fits.
        let with_quant = |id: &str, q: &str, status| ConfigRecord {
            quantization: Some(q.into()),
            ..mk_cfg(id, q, HardwareTarget::GpuNvidia, 2, status, 100)
        };
        let q4 = with_quant("a", "Q4_K_M", ConfigStatus::Completed);
        let q8 = quant_art("Q8_0", 34.5);
        assert!(needs_precise_config(&[&q4], &q8));
        // Already tested on 8-bit, or on 16-bit (as precise): nothing added.
        let has_q8 = with_quant("b", "UD-Q8_K_XL", ConfigStatus::Queued);
        assert!(!needs_precise_config(&[&q4, &has_q8], &q8));
        let bf16 = with_quant("c", "BF16", ConfigStatus::Completed);
        assert!(!needs_precise_config(&[&bf16], &q8));
        // A precise config the user dropped is not added back.
        let dropped = with_quant("d", "Q8_0", ConfigStatus::Dropped);
        assert!(!needs_precise_config(&[&q4, &dropped], &q8));
        // But a dropped or errored BF16 (too big, failed to load) does not stand in for a Q8_0
        // that was never tested (live copy: Qwen3.8-27B, gemma-4-26B got nothing).
        let bf16_dropped = with_quant("e", "BF16", ConfigStatus::Dropped);
        let bf16_error = with_quant("f", "BF16", ConfigStatus::Error);
        assert!(needs_precise_config(&[&q4, &bf16_dropped], &q8));
        assert!(needs_precise_config(&[&q4, &bf16_error], &q8));
        // A device where every config was dropped or errored: no live testing to extend.
        assert!(!needs_precise_config(&[&bf16_dropped, &bf16_error], &q8));
        // The model was never on this device: no config is added there.
        assert!(!needs_precise_config(&[], &q8));
        // Nothing more precise fits: nothing added.
        assert!(!needs_precise_config(&[&q4], &quant_art("Q4_K_M", 19.7)));
    }

    #[test]
    fn the_most_precise_quant_that_fits_vram_plus_ram_is_tested() {
        // User: stop pre-optimizing for speed before the best model is found. A Q8_0 that
        // only fits split across GPU and CPU beats a Q6_K or Q4_K_M that fits the GPU alone.
        let menu = [
            quant_art("BF16", 65.0),
            quant_art("Q8_0", 34.5),
            quant_art("Q6_K", 26.6),
            quant_art("Q4_K_M", 19.7),
            quant_art("UD-IQ3_XXS", 13.0),
        ];
        assert_eq!(pick(&menu), ("Q8_0".into(), 262_144, true));
        // 8-bit is preferred to 16-bit (as good, half the size) ...
        let small = [quant_art("BF16", 8.0), quant_art("Q8_0", 4.3)];
        assert_eq!(pick(&small), ("Q8_0".into(), 262_144, false));
        // ... but 16-bit to anything below 8-bit.
        let no_q8 = [quant_art("BF16", 60.0), quant_art("Q4_K_M", 19.7)];
        assert_eq!(pick(&no_q8), ("BF16".into(), 262_144, true));
        // Too big at 8-bit even across GPU and RAM: the most precise that does fit.
        let huge = [
            quant_art("Q8_0", 120.0),
            quant_art("Q5_K_M", 68.0),
            quant_art("Q4_K_M", 62.0),
        ];
        assert_eq!(pick(&huge).0, "Q5_K_M");
    }

    fn upgraded(old: &str) -> ArtifactRecord {
        ArtifactRecord {
            id: format!("{old}-v2"),
            model_id: "m".into(),
            hf_repo: "org/m".into(),
            hf_commit_sha: "def".into(),
            filename: "m.gguf".into(),
            shard_files: vec![],
            format: ms_core::types::ArtifactFormat::Gguf,
            quantization: "Q4_K_M".into(),
            size_bytes: 2,
            gguf_meta: None,
            local_path: None,
            sha256: Some("c".repeat(64)),
            fetched_at: None,
        }
    }

    #[tokio::test]
    async fn new_upstream_weights_retest_the_model_from_l1() {
        // Finished and disqualified configs are re-tested too (results describe old files);
        // dropped, errored and skipped ones are left alone.
        let dir = tempfile::tempdir().unwrap();
        let st = crate::state::tests::test_state(dir.path());
        let done = mk_cfg(
            "done",
            "art",
            HardwareTarget::GpuNvidia,
            3,
            ConfigStatus::Completed,
            100,
        );
        let dq = mk_cfg(
            "dq",
            "art",
            HardwareTarget::GpuNvidia,
            1,
            ConfigStatus::Disqualified,
            100,
        );
        let gone = mk_cfg(
            "gone",
            "art",
            HardwareTarget::GpuNvidia,
            1,
            ConfigStatus::Dropped,
            100,
        );
        let err_cfg = mk_cfg(
            "err",
            "art",
            HardwareTarget::GpuNvidia,
            1,
            ConfigStatus::Error,
            100,
        );
        let skip_cfg = mk_cfg(
            "skip",
            "art",
            HardwareTarget::GpuNvidia,
            1,
            ConfigStatus::Skipped,
            100,
        );
        let other = mk_cfg(
            "other",
            "art9",
            HardwareTarget::GpuNvidia,
            3,
            ConfigStatus::Completed,
            100,
        );
        let mut runs = runs_for("done", 4);
        let done_run_count = runs.len();
        runs.extend(runs_for("other", 4));
        seed(
            &st.db,
            ModelStatus::Completed,
            vec![done, dq, err_cfg, skip_cfg, gone, other],
            runs,
        )
        .await;
        let outcome = st
            .db
            .upgrade_artifact(
                "art".into(),
                upgraded("art"),
                "weights changed upstream".into(),
            )
            .await
            .unwrap();
        let mut got = outcome.config_ids;
        got.sort();
        assert_eq!(
            got,
            vec!["done".to_string(), "dq".to_string(), "err".to_string()]
        );
        assert_eq!(outcome.runs_archived, done_run_count);
        for id in ["done", "dq", "err"] {
            let c = config(&st, id).await;
            assert_eq!(
                (c.status, c.stage, c.artifact_id.as_str()),
                (ConfigStatus::Queued, 1, "art-v2"),
                "{id}"
            );
            assert!(
                c.skip_or_fail_reason
                    .unwrap()
                    .contains("weights changed upstream")
            );
        }
        let skip_after = config(&st, "skip").await;
        assert_eq!(
            (skip_after.status, skip_after.artifact_id.as_str()),
            (ConfigStatus::Skipped, "art")
        );
        let gone = config(&st, "gone").await;
        assert_eq!(
            (gone.status, gone.artifact_id.as_str()),
            (ConfigStatus::Dropped, "art")
        );
        let (runs, model, new_art, checked) = st
            .db
            .read(|conn| {
                Ok((
                    db_ro::list_runs(
                        conn,
                        &RunsQuery {
                            model_id: None,
                            config_id: None,
                            status: None,
                            level: None,
                            limit: None,
                        },
                    )?,
                    db_ro::list_models(conn)?
                        .into_iter()
                        .find(|m| m.id == "m")
                        .unwrap(),
                    db_ro::get_artifact(conn, "art-v2")?,
                    db_ro::artifacts_upstream_checked(conn)?,
                ))
            })
            .await
            .unwrap();
        // done's runs archived; the other artifact's config untouched.
        assert!(runs.iter().all(|r| r.config_id == "other"));
        assert!(!runs.is_empty());
        assert_eq!(model.status, ModelStatus::Active);
        assert_eq!(new_art.unwrap().hf_commit_sha, "def");
        assert!(checked.get("art-v2").cloned().flatten().is_some());
    }

    #[tokio::test]
    async fn new_upstream_weights_keep_a_paused_model_paused() {
        // The user resumes it when they choose; then it runs the new files from L1. Review
        // finding: pause leaves finished configs as they are, so a Completed config of a
        // paused model must also come back paused, not queued.
        let dir = tempfile::tempdir().unwrap();
        let st = crate::state::tests::test_state(dir.path());
        let c = mk_cfg(
            "p",
            "art",
            HardwareTarget::GpuNvidia,
            2,
            ConfigStatus::Paused,
            100,
        );
        let done = mk_cfg(
            "done",
            "art",
            HardwareTarget::GpuNvidia,
            3,
            ConfigStatus::Completed,
            100,
        );
        let paused_runs = runs_for("p", 4);
        let paused_run_count = paused_runs.len();
        seed(&st.db, ModelStatus::Paused, vec![c, done], paused_runs).await;
        let outcome = st
            .db
            .upgrade_artifact(
                "art".into(),
                upgraded("art"),
                "weights changed upstream".into(),
            )
            .await
            .unwrap();
        let mut got = outcome.config_ids;
        got.sort();
        assert_eq!(got, vec!["done".to_string(), "p".to_string()]);
        assert_eq!(outcome.runs_archived, paused_run_count);
        for id in ["p", "done"] {
            let c = config(&st, id).await;
            assert_eq!(
                (c.status, c.stage, c.artifact_id.as_str()),
                (ConfigStatus::Paused, 1, "art-v2"),
                "{id}"
            );
        }
        let m = st
            .db
            .read(|conn| {
                Ok(db_ro::list_models(conn)?
                    .into_iter()
                    .find(|m| m.id == "m")
                    .unwrap())
            })
            .await
            .unwrap();
        assert_eq!(m.status, ModelStatus::Paused);
    }

    #[tokio::test]
    async fn deferred_pending_updates_deduplicate_and_apply_between_runs() {
        let dir = tempfile::tempdir().unwrap();
        let st = crate::state::tests::test_state(dir.path());
        let done = mk_cfg(
            "done",
            "art",
            HardwareTarget::GpuNvidia,
            3,
            ConfigStatus::Completed,
            100,
        );
        seed(
            &st.db,
            ModelStatus::Completed,
            vec![done],
            runs_for("done", 3),
        )
        .await;

        let mut v2 = upgraded("art");
        v2.hf_commit_sha = "mid".into();
        let mut v3 = upgraded("art");
        v3.id = "art-v3".into();
        v3.hf_commit_sha = "final".into();

        // Queuing twice for the same old_artifact_id keeps only the latest upgrade.
        st.queue_update(crate::state::PendingUpgrade {
            old_artifact_id: "art".into(),
            new_artifact: v2,
            reason: "weights changed upstream (abc -> mid)".into(),
        });
        st.queue_update(crate::state::PendingUpgrade {
            old_artifact_id: "art".into(),
            new_artifact: v3,
            reason: "weights changed upstream (abc -> final)".into(),
        });

        let mut warm_inf = None;
        let mut warm_stage = Some(3);
        let mut last_art = Some("art".to_string());
        *st.active_artifact_id.write().await = Some("art".to_string());

        let applied =
            apply_pending_updates(&st, None, &mut warm_inf, &mut warm_stage, &mut last_art).await;
        assert_eq!(applied, 1);
        assert!(last_art.is_none());
        assert!(st.active_artifact_id.read().await.is_none());
        let c = config(&st, "done").await;
        assert_eq!(
            (c.status, c.stage, c.artifact_id.as_str()),
            (ConfigStatus::Queued, 1, "art-v3")
        );
    }

    #[tokio::test]
    async fn pausing_or_dropping_a_model_stops_its_running_config() {
        // Bug (seen live): pause and drop skipped the config that was mid-run, and the worker
        // set it back to runnable after the run, so the model kept running.
        for (action, want) in [
            ("pause", ConfigStatus::Paused),
            ("drop", ConfigStatus::Dropped),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let st = crate::state::tests::test_state(dir.path());
            let c = mk_cfg(
                "c",
                "art",
                HardwareTarget::GpuNvidia,
                2,
                ConfigStatus::Running,
                100,
            );
            seed(&st.db, ModelStatus::Active, vec![c], vec![]).await;
            patch_model(
                &st,
                "m",
                PatchModelRequest {
                    action: action.into(),
                    priority: None,
                },
            )
            .await
            .unwrap();
            assert_eq!(config(&st, "c").await.status, want, "{action}");
            // The worker's status reset after the run must not undo it.
            assert!(!restore_after_run(&st, "c", 2).await.unwrap(), "{action}");
            assert_eq!(config(&st, "c").await.status, want, "{action}");
        }
    }

    #[tokio::test]
    async fn a_run_that_was_not_interrupted_restores_its_runnable_status() {
        let dir = tempfile::tempdir().unwrap();
        let st = crate::state::tests::test_state(dir.path());
        let c = mk_cfg(
            "c",
            "art",
            HardwareTarget::GpuNvidia,
            2,
            ConfigStatus::Running,
            100,
        );
        seed(&st.db, ModelStatus::Active, vec![c], vec![]).await;
        assert!(restore_after_run(&st, "c", 2).await.unwrap());
        let c = config(&st, "c").await;
        assert_eq!((c.status, c.stage), (ConfigStatus::PassedL1, 2));
    }

    #[tokio::test]
    async fn a_config_paused_while_its_model_loads_does_not_run() {
        // Review finding: a pause while the model loads wakes no cancel waiter, so the worker
        // checks the config is still Running right before the run starts.
        let dir = tempfile::tempdir().unwrap();
        let st = crate::state::tests::test_state(dir.path());
        let c = mk_cfg(
            "c",
            "art",
            HardwareTarget::GpuNvidia,
            2,
            ConfigStatus::Running,
            100,
        );
        seed(&st.db, ModelStatus::Active, vec![c], vec![]).await;
        assert!(config_still_running(&st, "c").await);
        st.db
            .update_config_status("c".into(), ConfigStatus::Paused, None, None)
            .await
            .unwrap();
        assert!(!config_still_running(&st, "c").await);
    }

    #[tokio::test]
    async fn pausing_one_model_does_not_cancel_another_models_run() {
        // drop used to cancel whatever run was in flight, whoever's it was.
        let dir = tempfile::tempdir().unwrap();
        let st = crate::state::tests::test_state(dir.path());
        let c = mk_cfg(
            "c",
            "art",
            HardwareTarget::GpuNvidia,
            2,
            ConfigStatus::Running,
            100,
        );
        seed(&st.db, ModelStatus::Active, vec![c], vec![]).await;
        *st.active_artifact_id.write().await = Some("art".into());
        assert!(active_work_is_model(&st, "m").await);
        assert!(!active_work_is_model(&st, "other").await);
        *st.active_artifact_id.write().await = None;
        assert!(!active_work_is_model(&st, "m").await);
    }

    #[test]
    fn waiting_and_deferred_configs_are_not_next_in_line() {
        // Review finding: the prefetcher ranked configs with no work now (screened and waiting
        // for the finals decision, or finalists while screening goes on) as upcoming, so it
        // counted their weights as the prefetch and never fetched the next model to screen.
        let tasks = suite(true);
        let (waiting, mut runs) = screened("waiting", true);
        let mut fin = mk_cfg(
            "fin",
            "fin",
            HardwareTarget::GpuNvidia,
            4,
            ConfigStatus::PassedL2,
            100,
        );
        fin.priority = 300;
        runs.extend(runs_for("fin", 4));
        runs.push(mk_run("fin", "C01", true));
        let next = mk_cfg(
            "next",
            "next",
            HardwareTarget::GpuNvidia,
            1,
            ConfigStatus::Queued,
            100,
        );
        let cfgs = vec![waiting, fin, next];
        let ids: Vec<&str> = schedulable_configs(&cfgs, &tasks, &runs, 3)
            .iter()
            .map(|c| c.id.as_str())
            .collect();
        assert_eq!(ids, vec!["next"]);
    }

    #[test]
    fn runs_measured_under_other_settings_are_rerun() {
        // Bug: models were tested at a harness-wide temperature 0.2 instead of their
        // manufacturer-recommended settings. Every run not measured under its model's current
        // settings (old runs have no stamp) is re-run, at every stage and whatever the
        // config's outcome, so each model gets a fair measurement.
        use ms_core::model_settings::{RunSettings, Sampling, stamp_of};
        let q = config_model_settings("Qwen/Qwen3.6-35B-A3B", "ggml-org/Qwen3.6-35B-A3B-GGUF");
        // Qwen3.6's GGUF sets temperature, top_p and top_k; the card adds min_p 0.
        let gguf = Sampling {
            temperature: Some(1.0),
            top_p: Some(0.95),
            top_k: Some(20),
            ..Sampling::default()
        };
        let settings = RunSettings::resolved(q.as_ref(), &gguf, None, 0);
        let current = |_: &str, _: &str| settings.stamp();
        let card_v1 = stamp_of(q.as_ref());
        let stamped = |cfg: &str, task: &str, stamp: Option<String>| {
            let mut r = mk_run(cfg, task, true);
            r.settings_stamp = stamp;
            r
        };
        let mut cfgs = vec![
            mk_cfg(
                "done",
                "art",
                HardwareTarget::GpuNvidia,
                3,
                ConfigStatus::Completed,
                100,
            ),
            mk_cfg(
                "dq",
                "art",
                HardwareTarget::GpuNvidia,
                1,
                ConfigStatus::Disqualified,
                100,
            ),
            mk_cfg(
                "fresh",
                "art",
                HardwareTarget::GpuNvidia,
                3,
                ConfigStatus::Completed,
                100,
            ),
            mk_cfg(
                "err",
                "art",
                HardwareTarget::GpuNvidia,
                1,
                ConfigStatus::Error,
                100,
            ),
        ];
        for c in &mut cfgs {
            c.model_id = "Qwen/Qwen3.6-35B-A3B".into();
        }
        let now = current("Qwen/Qwen3.6-35B-A3B", "ggml-org/Qwen3.6-35B-A3B-GGUF");
        let runs = vec![
            // Unstamped (before model-card settings) at L1 and L3; one already current.
            stamped("done", "A01", None),
            stamped("done", "C01", None),
            stamped("done", "B00", Some(now.clone())),
            // A different, older stamp.
            stamped("dq", "A01", Some("card-v0:abc".into())),
            stamped("fresh", "A01", Some(now.clone())),
            // card-v1 sent exactly today's values (card + GGUF set them all): stands.
            stamped("fresh", "A02", Some(card_v1.clone())),
            stamped("err", "A01", None),
        ];
        let repos: HashMap<String, CurrentSettings> = cfgs
            .iter()
            .map(|c| {
                (
                    c.id.clone(),
                    CurrentSettings {
                        settings: settings.clone(),
                        gguf,
                    },
                )
            })
            .collect();
        let mut plan = stale_settings_reruns(&cfgs, &repos, &suite(true), &runs, &no_holds(), &[]);
        plan.sort_by(|a, b| a.config_id.cmp(&b.config_id));
        for p in &mut plan {
            p.run_ids.sort();
        }
        assert_eq!(
            plan.iter()
                .map(|p| (
                    p.config_id.as_str(),
                    p.run_ids.clone(),
                    p.reopen_status,
                    p.reopen_stage
                ))
                .collect::<Vec<_>>(),
            vec![
                (
                    "done",
                    vec!["run-done-A01".to_string(), "run-done-C01".to_string()],
                    ConfigStatus::Queued,
                    1
                ),
                (
                    "dq",
                    vec!["run-dq-A01".to_string()],
                    ConfigStatus::Queued,
                    1
                ),
            ]
        );
        // Held models and disabled devices wait, as with other re-runs.
        let held: std::collections::HashSet<String> = ["Qwen/Qwen3.6-35B-A3B".to_string()].into();
        assert!(stale_settings_reruns(&cfgs, &repos, &suite(true), &runs, &held, &[]).is_empty());
        // A config whose current settings are not known (sources unreachable) is left alone.
        assert!(
            stale_settings_reruns(
                &cfgs,
                &HashMap::new(),
                &suite(true),
                &runs,
                &no_holds(),
                &[]
            )
            .is_empty()
        );
        // Without the GGUF's top_k, card-v1 left top_k to llama.cpp (40) where now it is
        // neutral (0): that card-v1 run is re-run.
        let no_topk = Sampling {
            top_k: None,
            ..gguf
        };
        let fresh_only: HashMap<String, CurrentSettings> = [(
            "fresh".to_string(),
            CurrentSettings {
                settings: RunSettings::resolved(q.as_ref(), &no_topk, None, 0),
                gguf: no_topk,
            },
        )]
        .into();
        let v1_runs = vec![stamped("fresh", "A02", Some(card_v1))];
        let plan =
            stale_settings_reruns(&cfgs, &fresh_only, &suite(true), &v1_runs, &no_holds(), &[]);
        assert_eq!(plan.len(), 1);
        assert!(
            stale_settings_reruns(
                &cfgs,
                &repos,
                &suite(true),
                &runs,
                &no_holds(),
                &[HardwareTarget::Cpu]
            )
            .is_empty()
        );
    }

    #[test]
    fn stale_settings_reruns_invalidates_pre_fix_qwen4_only() {
        use ms_core::model_settings::{RunSettings, Sampling};

        let gguf = Sampling {
            temperature: Some(1.0),
            top_p: Some(0.95),
            top_k: Some(20),
            ..Sampling::default()
        };
        let q4 = config_model_settings("unsloth/Qwen4-35B-A3B-GGUF", "unsloth/Qwen4-35B-A3B-GGUF");
        let q36 = config_model_settings("Qwen/Qwen3.6-35B-A3B", "ggml-org/Qwen3.6-35B-A3B-GGUF");

        let mut cfg_q4 = mk_cfg(
            "q4-cfg",
            "art-q4",
            HardwareTarget::GpuNvidia,
            3,
            ConfigStatus::Completed,
            100,
        );
        cfg_q4.model_id = "unsloth/Qwen4-35B-A3B-GGUF".into();
        let mut cfg_q36 = mk_cfg(
            "q36-cfg",
            "art-q36",
            HardwareTarget::GpuNvidia,
            3,
            ConfigStatus::Completed,
            100,
        );
        cfg_q36.model_id = "Qwen/Qwen3.6-35B-A3B".into();

        let mk_stamped = |cfg_id: &str, task: &str, stamp: &str| {
            let mut r = mk_run(cfg_id, task, true);
            r.settings_stamp = Some(stamp.to_string());
            r
        };
        let runs = vec![
            // Pre-fix Qwen4 runs (both card-v1 and card-v2 before ban_tokens): must rerun.
            mk_stamped("q4-cfg", "A01", "card-v1:bd0a9a63d551"),
            mk_stamped("q4-cfg", "C01", "card-v2:44a0eb8f7124"),
            // Existing Qwen3.6 runs (both card-v1 and card-v2): must stay valid.
            mk_stamped("q36-cfg", "A01", "card-v1:5f8d86a4dd31"),
            mk_stamped("q36-cfg", "C01", "card-v2:da471bcc1d55"),
        ];
        let current: HashMap<String, CurrentSettings> = [
            (
                "q4-cfg".to_string(),
                CurrentSettings {
                    settings: RunSettings::resolved(q4.as_ref(), &gguf, None, 0),
                    gguf,
                },
            ),
            (
                "q36-cfg".to_string(),
                CurrentSettings {
                    settings: RunSettings::resolved(q36.as_ref(), &gguf, None, 0),
                    gguf,
                },
            ),
        ]
        .into();

        let mut plan = stale_settings_reruns(
            &[cfg_q4, cfg_q36],
            &current,
            &suite(true),
            &runs,
            &no_holds(),
            &[],
        );
        assert_eq!(plan.len(), 1, "only Qwen4 should be invalidated: {plan:?}");
        plan[0].run_ids.sort();
        assert_eq!(plan[0].config_id, "q4-cfg");
        assert_eq!(plan[0].run_ids, vec!["run-q4-cfg-A01", "run-q4-cfg-C01"]);
        assert_eq!(plan[0].reopen_status, ConfigStatus::Queued);
        assert_eq!(plan[0].reopen_stage, 1);
    }

    #[test]
    fn rerun_failed_runs_of_a_level() {
        // "re-run all failed L3 tests for all models": every finished, not-passed run of the
        // level is planned (fails, timeouts, loop aborts, cancels), passes and other levels are
        // not; finished configs re-open at that stage, one still running keeps its status.
        let mut tasks = suite(true);
        tasks.push(mk_task("C02", TaskLevel::L3));
        let cfgs = vec![
            mk_cfg(
                "done",
                "a1",
                HardwareTarget::GpuNvidia,
                3,
                ConfigStatus::Completed,
                100,
            ),
            mk_cfg(
                "live",
                "a2",
                HardwareTarget::GpuNvidia,
                3,
                ConfigStatus::Running,
                100,
            ),
            mk_cfg(
                "clean",
                "a3",
                HardwareTarget::GpuNvidia,
                3,
                ConfigStatus::Completed,
                100,
            ),
        ];
        let mut runs = runs_for("done", 3); // one failed L2 run: not L3, not planned
        runs.push(mk_run("done", "C01", false));
        let mut cancelled = mk_run("done", "C02", false);
        cancelled.status = RunStatus::Cancelled;
        runs.push(cancelled);
        runs.extend(runs_for("live", 4));
        runs.push(mk_run("live", "C01", true));
        let mut aborted = mk_run("live", "C02", false);
        aborted.status = RunStatus::LoopAbort;
        runs.push(aborted);
        let mut in_flight = mk_run("live", "C03x", false);
        in_flight.status = RunStatus::Running;
        runs.push(in_flight);
        runs.extend(runs_for("clean", 4));
        runs.push(mk_run("clean", "C01", true));

        let l3 = |configs: Option<&[&str]>| RerunFilter {
            level: Some(TaskLevel::L3),
            configs: configs.map(|ids| ids.iter().map(|s| s.to_string()).collect()),
            task: None,
        };
        let mut got = failed_run_reruns(&cfgs, &tasks, &runs, &l3(None), &no_holds(), &[]);
        got.sort_by(|a, b| a.config_id.cmp(&b.config_id));
        let mut ids: Vec<Vec<String>> = got.iter().map(|r| r.run_ids.clone()).collect();
        ids.iter_mut().for_each(|v| v.sort());
        assert_eq!(
            ids,
            vec![
                vec!["run-done-C01".to_string(), "run-done-C02".to_string()],
                vec!["run-live-C02".to_string()],
            ]
        );
        assert_eq!(
            (got[0].reopen_status, got[0].reopen_stage),
            (ConfigStatus::PassedL2, 3)
        );
        assert_eq!(
            (got[1].reopen_status, got[1].reopen_stage),
            (ConfigStatus::Running, 3)
        );

        // Model filter, held models, disabled devices.
        let same_model = failed_run_reruns(
            &cfgs,
            &tasks,
            &runs,
            &l3(Some(&["done", "live", "clean"])),
            &no_holds(),
            &[],
        );
        assert_eq!(same_model.len(), 2, "mk_cfg models are all \"m\"");
        assert!(
            failed_run_reruns(&cfgs, &tasks, &runs, &l3(Some(&[])), &no_holds(), &[]).is_empty()
        );
        let held: std::collections::HashSet<String> = ["m".to_string()].into();
        assert!(failed_run_reruns(&cfgs, &tasks, &runs, &l3(None), &held, &[]).is_empty());
        assert!(
            failed_run_reruns(
                &cfgs,
                &tasks,
                &runs,
                &l3(None),
                &no_holds(),
                &[HardwareTarget::Cpu]
            )
            .is_empty()
        );
    }

    fn rerun_req(
        model: Option<&str>,
        task: Option<&str>,
        level: Option<TaskLevel>,
    ) -> ms_core::RerunRequest {
        ms_core::RerunRequest {
            level,
            model_id: model.map(Into::into),
            task: task.map(Into::into),
            dry_run: false,
        }
    }

    /// `resolve_rerun` with nothing quarantined or held.
    fn resolve(
        req: &ms_core::RerunRequest,
        cfgs: &[ConfigRecord],
        tasks: &[TaskRecord],
    ) -> std::result::Result<RerunFilter, String> {
        resolve_rerun(req, cfgs, tasks, &HashSet::new(), &HashSet::new())
    }

    fn named_cfgs() -> Vec<ConfigRecord> {
        let mk = |id: &str, model: &str| {
            let mut c = mk_cfg(
                id,
                id,
                HardwareTarget::GpuNvidia,
                3,
                ConfigStatus::Completed,
                100,
            );
            c.model_id = model.into();
            c
        };
        vec![
            mk("cfgA1", "unsloth/Qwen4-35B-A3B-GGUF"),
            mk("cfgB1", "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF"),
            mk("cfgB2", "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF"),
        ]
    }

    fn named_tasks() -> Vec<TaskRecord> {
        vec![
            mk_task("C03-c-arena", TaskLevel::L3),
            mk_task("C05-rust-vm", TaskLevel::L3),
            mk_task("C10-python", TaskLevel::L3),
        ]
    }

    /// `msc rerun <model> <task>`: the model is named the way a person would (exact id, config
    /// id, or any unique part of the id, any case) and the task by id or unique prefix.
    #[test]
    fn rerun_resolves_a_model_and_task_named_like_a_person_would() {
        let (cfgs, tasks) = (named_cfgs(), named_tasks());
        let set = |ids: &[&str]| Some(ids.iter().map(|s| s.to_string()).collect::<HashSet<_>>());
        let f = resolve(
            &rerun_req(Some("uncensored"), Some("c05"), None),
            &cfgs,
            &tasks,
        )
        .unwrap();
        assert_eq!(
            f.configs,
            set(&["cfgB1", "cfgB2"]),
            "every config of the model"
        );
        assert_eq!(f.task.as_deref(), Some("C05-rust-vm"));
        let f = resolve(&rerun_req(Some("cfgB2"), Some("C05"), None), &cfgs, &tasks).unwrap();
        assert_eq!(f.configs, set(&["cfgB2"]), "a config id picks one quant");
        let f = resolve(
            &rerun_req(
                Some("unsloth/Qwen4-35B-A3B-GGUF"),
                None,
                Some(TaskLevel::L3),
            ),
            &cfgs,
            &tasks,
        )
        .unwrap();
        assert_eq!(f.configs, set(&["cfgA1"]));
        assert_eq!(f.task, None);
        // A part of an id that two models share is ambiguous.
        let e = resolve(&rerun_req(Some("Qwen4"), Some("C05"), None), &cfgs, &tasks).unwrap_err();
        assert!(
            e.contains("unsloth/Qwen4-35B-A3B-GGUF")
                && e.contains("AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF"),
            "{e}"
        );
        let e = resolve(&rerun_req(Some("llama"), Some("C05"), None), &cfgs, &tasks).unwrap_err();
        assert!(e.contains("no model or config"), "{e}");
        let e = resolve(
            &rerun_req(Some("uncensored"), Some("C"), None),
            &cfgs,
            &tasks,
        )
        .unwrap_err();
        assert!(e.contains("C03-c-arena") && e.contains("C10-python"), "{e}");
        let e = resolve(
            &rerun_req(Some("uncensored"), Some("Z9"), None),
            &cfgs,
            &tasks,
        )
        .unwrap_err();
        assert!(e.contains("no task"), "{e}");
        let e = resolve(&rerun_req(Some("uncensored"), None, None), &cfgs, &tasks).unwrap_err();
        assert!(e.contains("task or a level"), "{e}");
        // An exact id (any case) wins over being part of another model's id.
        let mut cfgs2 = cfgs.clone();
        cfgs2[0].model_id = "org/M".into();
        cfgs2[1].model_id = "org/M-v2".into();
        cfgs2[2].model_id = "org/M-v2".into();
        let f = resolve(&rerun_req(Some("org/m"), Some("C05"), None), &cfgs2, &tasks).unwrap();
        assert_eq!(f.configs, set(&["cfgA1"]));
        // No model: every model, as before.
        let f = resolve(&rerun_req(None, None, Some(TaskLevel::L3)), &cfgs, &tasks).unwrap();
        assert_eq!(f.configs, None);
    }

    /// A rerun that could not happen is refused with the reason, not planned as nothing (or,
    /// for a quarantined task, archived and never run again).
    #[test]
    fn rerun_refuses_what_cannot_run() {
        let (cfgs, tasks) = (named_cfgs(), named_tasks());
        let q: HashSet<String> = ["C05-rust-vm".to_string()].into();
        let e = resolve_rerun(
            &rerun_req(Some("Uncensored"), Some("C05"), None),
            &cfgs,
            &tasks,
            &q,
            &HashSet::new(),
        )
        .unwrap_err();
        assert!(e.contains("quarantined"), "{e}");
        let held: HashSet<String> = ["AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF".to_string()].into();
        let e = resolve_rerun(
            &rerun_req(Some("Uncensored"), Some("C05"), None),
            &cfgs,
            &tasks,
            &HashSet::new(),
            &held,
        )
        .unwrap_err();
        assert!(e.contains("paused or held"), "{e}");
        let e = resolve(
            &rerun_req(Some("Uncensored"), Some("C05"), Some(TaskLevel::L1)),
            &cfgs,
            &tasks,
        )
        .unwrap_err();
        assert!(e.contains("is an L3 task"), "{e}");
    }

    /// Re-running an L3 task of a config that reached the finals (Stage 4) keeps it there, so
    /// every archived repeat runs again; sent back to the Stage-3 screen it would re-run only
    /// repeat 0 and could complete as screened-only with its repeats lost.
    #[test]
    fn rerun_keeps_a_finalist_in_the_finals() {
        let (mut cfgs, tasks) = (named_cfgs(), named_tasks());
        cfgs[1].stage = 4; // cfgB1 finished its finals
        let mut runs = Vec::new();
        for (cfg, reps) in [("cfgB1", 3), ("cfgB2", 1)] {
            for rep in 0..reps {
                let mut r = mk_run(cfg, "C05-rust-vm", false);
                r.repeat_idx = rep;
                r.id = format!("run-{cfg}-{rep}");
                runs.push(r);
            }
        }
        let f = resolve(
            &rerun_req(Some("Uncensored"), Some("C05"), None),
            &cfgs,
            &tasks,
        )
        .unwrap();
        let mut plan = failed_run_reruns(&cfgs, &tasks, &runs, &f, &no_holds(), &[]);
        plan.sort_by(|a, b| a.config_id.cmp(&b.config_id));
        assert_eq!(plan[0].run_ids.len(), 3, "every repeat");
        assert_eq!(
            (plan[0].reopen_status, plan[0].reopen_stage),
            (ConfigStatus::PassedL2, 4)
        );
        assert_eq!(
            (plan[1].reopen_status, plan[1].reopen_stage),
            (ConfigStatus::PassedL2, 3)
        );
    }

    /// A named task is re-run whatever its outcome (the user asked for it by name), only for
    /// the named model's configs; without a task only failed runs at the level are.
    #[test]
    fn rerun_of_a_named_task_queues_just_that_task() {
        let (cfgs, tasks) = (named_cfgs(), named_tasks());
        let runs = vec![
            mk_run("cfgB1", "C03-c-arena", false),
            mk_run("cfgB1", "C05-rust-vm", false),
            mk_run("cfgB2", "C05-rust-vm", true),
            mk_run("cfgA1", "C05-rust-vm", false),
        ];
        let ids = |plan: Vec<RerunPlan>| {
            let mut v: Vec<String> = plan.into_iter().flat_map(|p| p.run_ids).collect();
            v.sort();
            v
        };
        let f = resolve(
            &rerun_req(Some("Uncensored"), Some("C05"), None),
            &cfgs,
            &tasks,
        )
        .unwrap();
        assert_eq!(
            ids(failed_run_reruns(
                &cfgs,
                &tasks,
                &runs,
                &f,
                &no_holds(),
                &[]
            )),
            vec!["run-cfgB1-C05-rust-vm", "run-cfgB2-C05-rust-vm"]
        );
        let f = resolve(
            &rerun_req(Some("Uncensored"), None, Some(TaskLevel::L3)),
            &cfgs,
            &tasks,
        )
        .unwrap();
        assert_eq!(
            ids(failed_run_reruns(
                &cfgs,
                &tasks,
                &runs,
                &f,
                &no_holds(),
                &[]
            )),
            vec!["run-cfgB1-C03-c-arena", "run-cfgB1-C05-rust-vm"]
        );
    }

    fn turn_limited(cfg: &str, task: &str, turns: u64) -> RunRecord {
        let mut r = mk_run(cfg, task, false);
        r.status = RunStatus::TurnLimit;
        r.total_requests = Some(turns);
        r
    }

    #[test]
    fn turn_limited_runs_rerun_once_the_cap_would_not_stop_them() {
        // Live: Qwen3.6 Q4_K_M and Q8_0 failed C07 at the old 150-turn L3 cap with most of
        // their time budget left. With the cap off (or raised past where they stopped) the run
        // is re-done; under the same cap it would stop the same way, so it stands.
        let tasks = suite(true);
        let cfgs = vec![
            // Finished its L3: score can change.
            mk_cfg(
                "fin",
                "a1",
                HardwareTarget::GpuNvidia,
                3,
                ConfigStatus::Completed,
                100,
            ),
            // Pruned at 3/4 L2, its one failure turn-limited: could reach the gate.
            mk_cfg(
                "close",
                "a2",
                HardwareTarget::GpuNvidia,
                2,
                ConfigStatus::Pruned,
                100,
            ),
            mk_cfg(
                "best",
                "a3",
                HardwareTarget::GpuNvidia,
                3,
                ConfigStatus::Completed,
                100,
            ),
        ];
        let mut runs = runs_for("best", 4);
        runs.push(mk_run("best", "C01", true));
        runs.extend(runs_for("fin", 4));
        runs.push(turn_limited("fin", "C01", 150));
        runs.extend(runs_for("close", 3));
        runs.retain(|r| !(r.config_id == "close" && r.task_id == "B03"));
        runs.push(turn_limited("close", "B03", 80));
        // A loop abort is a real verdict, never re-run here.
        let mut looped = mk_run("close", "C01", false);
        looped.status = RunStatus::LoopAbort;
        runs.push(looped);

        let plan = |caps: [u32; 3]| -> Vec<(String, usize, ConfigStatus, u32)> {
            let mut got =
                turn_limited_reruns(&cfgs, &tasks, &runs, &no_holds(), &[], &rerun_rules(), caps);
            got.sort_by(|a, b| a.config_id.cmp(&b.config_id));
            got.into_iter()
                .map(|r| {
                    (
                        r.config_id,
                        r.run_ids.len(),
                        r.reopen_status,
                        r.reopen_stage,
                    )
                })
                .collect()
        };
        // Caps off: both re-run, each from the level of its turn-limited run.
        assert_eq!(
            plan([0, 0, 0]),
            vec![
                ("close".to_string(), 1, ConfigStatus::PassedL1, 2),
                ("fin".to_string(), 1, ConfigStatus::PassedL2, 3),
            ]
        );
        // The same caps: nothing would change.
        assert!(plan([40, 80, 150]).is_empty());
        // L3 cap raised past 150, L2 cap unchanged: only the L3 run.
        assert_eq!(
            plan([40, 80, 300]),
            vec![("fin".to_string(), 1, ConfigStatus::PassedL2, 3)]
        );
    }

    #[test]
    fn timeouts_under_an_older_clock_policy_rerun_too() {
        // normalized-v1 overcharged queued calls: its timeouts are stale like the old clock's.
        let tasks = suite(true);
        let cfgs = vec![mk_cfg(
            "v1",
            "a1",
            HardwareTarget::GpuNvidia,
            3,
            ConfigStatus::PassedL2,
            100,
        )];
        let mut runs = runs_for("v1", 4);
        let mut t = old_timeout("v1", "C01");
        t.budget_policy = Some("normalized-v1".into());
        runs.push(t);
        let got = timed_out_reruns(&cfgs, &tasks, &runs, &no_holds(), &[], &rerun_rules());
        assert_eq!(got.len(), 1, "{got:?}");
        assert_eq!(got[0].run_ids, vec!["run-v1-C01".to_string()]);
    }

    #[test]
    fn disqualified_at_l1_reruns_only_if_it_could_clear_the_gate() {
        let tasks: Vec<TaskRecord> = (0..4)
            .map(|i| mk_task(&format!("A0{i}"), TaskLevel::L1))
            .collect();
        let cfgs = vec![
            mk_cfg(
                "dq_timeout",
                "a1",
                HardwareTarget::GpuNvidia,
                1,
                ConfigStatus::Disqualified,
                100,
            ),
            mk_cfg(
                "dq_real",
                "a2",
                HardwareTarget::GpuNvidia,
                1,
                ConfigStatus::Disqualified,
                100,
            ),
        ];
        // dq_timeout: fail-fast after one real fail and one timeout; best case 1 fail -> under
        // the fail-fast limit, and 3/4 still below 95%... so it can't clear the gate either.
        // dq_real2 below has both failures as timeouts -> 4/4 possible -> re-run from L1.
        let runs = vec![
            mk_run("dq_timeout", "A00", true),
            mk_run("dq_timeout", "A01", false),
            old_timeout("dq_timeout", "A02"),
            mk_run("dq_real", "A00", false),
            mk_run("dq_real", "A01", false),
        ];
        assert!(
            timed_out_reruns(&cfgs, &tasks, &runs, &no_holds(), &[], &rerun_rules()).is_empty()
        );

        let cfgs2 = vec![mk_cfg(
            "dq2",
            "a3",
            HardwareTarget::GpuNvidia,
            1,
            ConfigStatus::Disqualified,
            100,
        )];
        let runs2 = vec![
            mk_run("dq2", "A00", true),
            old_timeout("dq2", "A01"),
            old_timeout("dq2", "A02"),
        ];
        let got = timed_out_reruns(&cfgs2, &tasks, &runs2, &no_holds(), &[], &rerun_rules());
        assert_eq!(got.len(), 1);
        assert_eq!(
            (
                got[0].run_ids.len(),
                got[0].reopen_status,
                got[0].reopen_stage
            ),
            (2, ConfigStatus::Queued, 1)
        );

        // Interrupted and cancelled runs are not failures (the L1 gate ignores them too): one
        // real fail, one interrupted, one old timeout -> 1 < fail-fast 2, re-run.
        let cfgs3 = vec![mk_cfg(
            "dq3",
            "a4",
            HardwareTarget::GpuNvidia,
            1,
            ConfigStatus::Disqualified,
            100,
        )];
        let mut interrupted = mk_run("dq3", "A01", false);
        interrupted.status = RunStatus::Interrupted;
        let mut cancelled = mk_run("dq3", "A03", false);
        cancelled.status = RunStatus::Cancelled;
        let runs3 = vec![
            mk_run("dq3", "A00", false),
            interrupted,
            old_timeout("dq3", "A02"),
            cancelled,
        ];
        let lenient = RerunRules {
            l1_min_pass_rate: 0.5,
            ..rerun_rules()
        };
        let got = timed_out_reruns(&cfgs3, &tasks, &runs3, &no_holds(), &[], &lenient);
        assert_eq!(got.len(), 1, "{got:?}");
    }

    #[test]
    fn stage2_gate_scores_only_l1_and_l2_runs() {
        // A config that already ran (and failed) L3 tasks must score on L1+L2 like its peers,
        // or re-opening it at Stage 2 would prune it for its L3 results.
        let tasks = suite(true);
        let cfgs = vec![
            mk_cfg(
                "a",
                "a1",
                HardwareTarget::GpuNvidia,
                3,
                ConfigStatus::Completed,
                100,
            ),
            mk_cfg(
                "b",
                "a2",
                HardwareTarget::GpuNvidia,
                2,
                ConfigStatus::Completed,
                100,
            ),
        ];
        let mut runs = runs_for("a", 4);
        runs.push(mk_run("a", "C01", false));
        runs.extend(runs_for("b", 4));
        let scores = stage2_scores(&cfgs, &tasks, &runs);
        assert_eq!(scores.len(), 2);
        assert!(
            scores.iter().all(|(_, s)| (*s - 1.0).abs() < 1e-9),
            "{scores:?}"
        );
    }

    #[test]
    fn stage2_scores_ignores_interrupted_and_cancelled_runs() {
        let tasks = suite(true);
        let cfgs = vec![mk_cfg(
            "a",
            "a1",
            HardwareTarget::GpuNvidia,
            2,
            ConfigStatus::PassedL1,
            100,
        )];
        // A01 + B00..B02 passed; B03 interrupted (server died) -> not done with L2 yet.
        let mut b03_int = mk_run("a", "B03", false);
        b03_int.id = "a-B03-int".into();
        b03_int.status = RunStatus::Interrupted;
        let mut b02_can = mk_run("a", "B02", false);
        b02_can.id = "a-B02-can".into();
        b02_can.status = RunStatus::Cancelled;
        let mut runs = vec![
            mk_run("a", "A01", true),
            mk_run("a", "B00", true),
            mk_run("a", "B01", true),
            b02_can,
            mk_run("a", "B02", true),
            b03_int,
        ];
        assert!(
            stage2_scores(&cfgs, &tasks, &runs).is_empty(),
            "interrupted L2 run must not count as completing Stage 2"
        );

        // Once B03 is retried and passes, earlier Interrupted/Cancelled runs must not lower score.
        runs.push(mk_run("a", "B03", true));
        let scores = stage2_scores(&cfgs, &tasks, &runs);
        assert_eq!(scores.len(), 1);
        assert!(
            (scores[0].1 - 1.0).abs() < 1e-9,
            "interrupted/cancelled run lowered stage-2 score: {scores:?}"
        );
    }

    #[test]
    fn upstream_failure_classification_covers_aborted_unhealthy_and_cancelled() {
        use crate::proxy::ProxySummary;

        // 1. Proxy aborted due to consecutive 502s -> always upstream failure.
        let aborted = ProxySummary {
            total_requests: 5,
            upstream_errors: 3,
            upstream_aborted: true,
            ..Default::default()
        };
        assert!(is_upstream_failure(RunStatus::Interrupted, &aborted, false));
        assert!(is_upstream_failure(RunStatus::Completed, &aborted, true));

        // 2. Agent gave up after 1-2 502s (below fast-abort cap) and container is dead -> failure.
        let partial_502 = ProxySummary {
            total_requests: 4,
            upstream_errors: 1,
            upstream_aborted: false,
            ..Default::default()
        };
        assert!(is_upstream_failure(
            RunStatus::Completed,
            &partial_502,
            false
        ));
        // Same 1 transient 502, but container is healthy -> real scored run.
        assert!(!is_upstream_failure(
            RunStatus::Completed,
            &partial_502,
            true
        ));

        // 3. Zero LLM requests reached the server and container is dead -> failure.
        let zero_req = ProxySummary::default();
        assert!(is_upstream_failure(RunStatus::Completed, &zero_req, false));
        assert!(!is_upstream_failure(RunStatus::Completed, &zero_req, true));

        // 4. Normal healthy run -> never flagged.
        let normal = ProxySummary {
            total_requests: 10,
            ..Default::default()
        };
        assert!(!is_upstream_failure(RunStatus::Completed, &normal, true));
        // Even if server died later during eval after 0 upstream errors, run stays scored.
        assert!(!is_upstream_failure(RunStatus::Completed, &normal, false));

        // 5. Explicit user cancellation always stays Cancelled.
        assert!(!is_upstream_failure(RunStatus::Cancelled, &aborted, false));
    }

    #[test]
    fn upstream_crash_counter_retries_then_marks_error() {
        let mut crashes = HashMap::new();
        assert!(matches!(
            record_upstream_crash(&mut crashes, "cfg-a"),
            UpstreamCrashAction::Retry { attempt: 1, .. }
        ));
        assert!(matches!(
            record_upstream_crash(&mut crashes, "cfg-a"),
            UpstreamCrashAction::Retry { attempt: 2, .. }
        ));
        assert_eq!(
            record_upstream_crash(&mut crashes, "cfg-a"),
            UpstreamCrashAction::MarkError { attempts: 3 }
        );
        // Counter cleared after marking Error so a later manual reopen gets a fresh budget.
        assert!(!crashes.contains_key("cfg-a"));
    }

    #[test]
    fn interrupted_dead_upstream_run_retries_same_task_without_pruning() {
        let tasks = suite(true);
        let cfg = mk_cfg(
            "cfg-q4",
            "art-q4",
            HardwareTarget::GpuNvidia,
            2,
            ConfigStatus::PassedL1,
            100,
        );
        let mut b02_dead = mk_run("cfg-q4", "B02", false);
        b02_dead.id = "cfg-q4-B02-dead".into();
        b02_dead.status = RunStatus::Interrupted;
        b02_dead.passed = None;
        let runs = vec![
            mk_run("cfg-q4", "A01", true),
            mk_run("cfg-q4", "B00", true),
            mk_run("cfg-q4", "B01", true),
            b02_dead,
        ];

        // Scheduler must pick B02 again to retry it on a fresh container.
        let next = next_task_for_config(&cfg, &tasks, &runs, 1).unwrap();
        assert_eq!(next.task_id, "B02");
        assert_eq!(next.repeat_idx, 0);
        // Stage-2 gate must not treat the config as having finished Stage 2.
        assert!(stage2_scores(&[cfg], &tasks, &runs).is_empty());
    }

    #[test]
    fn build_running_phase_surfaces_live_in_flight_progress_and_falls_back_cleanly() {
        // 1. Mid-stream on turn 2: prefers live streaming tok/s and surfaces streamed tokens.
        let streaming = build_running_phase(
            "run-1",
            "cfg-1",
            "model-1",
            HardwareTarget::GpuNvidia,
            "C03",
            0,
            1200,
            2000.0,
            610.0,
            2,
            Some(79.7),
            Some(crate::proxy::InFlightSnapshot {
                turn_idx: 2,
                elapsed_secs: 1980.0,
                streamed_tokens: 140_305,
                live_decode_tok_s: Some(69.0),
            }),
        );
        match streaming {
            ActivePhase::RunningSandbox {
                turn_idx,
                live_decode_tok_s,
                elapsed_s,
                charged_s,
                in_flight_tokens,
                in_flight_secs,
                ..
            } => {
                assert_eq!(turn_idx, 2);
                assert_eq!(live_decode_tok_s, Some(69.0));
                assert!((elapsed_s - 2000.0).abs() < 1e-6);
                assert_eq!(charged_s, Some(610.0));
                assert_eq!(in_flight_tokens, Some(140_305));
                assert_eq!(in_flight_secs, Some(1980.0));
            }
            other => panic!("expected RunningSandbox, got {other:?}"),
        }

        // 2. Prefilling (0 tokens yet, live_decode_tok_s = None): falls back to last turn tok/s.
        let prefilling = build_running_phase(
            "run-1",
            "cfg-1",
            "model-1",
            HardwareTarget::GpuNvidia,
            "C03",
            0,
            1200,
            20.0,
            12.0,
            2,
            Some(79.7),
            Some(crate::proxy::InFlightSnapshot {
                turn_idx: 2,
                elapsed_secs: 15.0,
                streamed_tokens: 0,
                live_decode_tok_s: None,
            }),
        );
        match prefilling {
            ActivePhase::RunningSandbox {
                live_decode_tok_s,
                in_flight_tokens,
                in_flight_secs,
                ..
            } => {
                assert_eq!(live_decode_tok_s, Some(79.7));
                assert_eq!(in_flight_tokens, Some(0));
                assert_eq!(in_flight_secs, Some(15.0));
            }
            other => panic!("expected RunningSandbox, got {other:?}"),
        }

        // 3. Between turns (in_flight = None): clears in_flight_* while advancing elapsed/charged.
        let idle_turn = build_running_phase(
            "run-1",
            "cfg-1",
            "model-1",
            HardwareTarget::GpuNvidia,
            "C03",
            0,
            1200,
            35.0,
            28.0,
            3,
            Some(72.0),
            None,
        );
        match idle_turn {
            ActivePhase::RunningSandbox {
                turn_idx,
                live_decode_tok_s,
                in_flight_tokens,
                in_flight_secs,
                ..
            } => {
                assert_eq!(turn_idx, 3);
                assert_eq!(live_decode_tok_s, Some(72.0));
                assert_eq!(in_flight_tokens, None);
                assert_eq!(in_flight_secs, None);
            }
            other => panic!("expected RunningSandbox, got {other:?}"),
        }
    }

    #[test]
    fn retro_promotion_never_reopens_dropped_or_paused_models() {
        // A model the user dropped (or paused) after its configs finished Stage 2 must not
        // come back when L3 tasks appear: its configs stay Completed, its status untouched.
        let cfgs = vec![mk_cfg(
            "a",
            "art",
            HardwareTarget::Cpu,
            2,
            ConfigStatus::Completed,
            100,
        )];
        let runs = runs_for("a", 4);
        let held: std::collections::HashSet<String> = ["m".to_string()].into();
        assert!(stage3_retro_promotions(&cfgs, &suite(true), &runs, &held, 0.15, 3).is_empty());
        assert_eq!(
            stage3_retro_promotions(&cfgs, &suite(true), &runs, &no_holds(), 0.15, 3),
            vec!["a".to_string()]
        );
    }

    async fn seed_model_and_artifact(db: &crate::db::Db, status: ModelStatus) {
        db.upsert_hw_profile(ms_core::types::HardwareProfile {
            id: "hw".into(),
            hostname: "h".into(),
            detected_at: Utc::now().to_rfc3339(),
            cpu_model: "cpu".into(),
            cpu_cores: 1,
            ram_bytes: 1,
            rapl_readable: false,
            docker_root_dir: None,
            docker_root_free_bytes: None,
            docker_root_on_root_fs: false,
            data_root_free_bytes: None,
            devices: vec![],
        })
        .await
        .unwrap();
        db.upsert_model(ModelRecord {
            id: "m".into(),
            display_name: "m".into(),
            source_spec: "org/m".into(),
            priority: 100,
            status,
            error_message: None,
            added_at: Utc::now().to_rfc3339(),
        })
        .await
        .unwrap();
        db.upsert_artifact(ArtifactRecord {
            id: "art".into(),
            model_id: "m".into(),
            hf_repo: "org/m".into(),
            hf_commit_sha: "abc".into(),
            filename: "m.gguf".into(),
            shard_files: vec![],
            format: ms_core::types::ArtifactFormat::Gguf,
            quantization: "Q4_K_M".into(),
            size_bytes: 1,
            gguf_meta: None,
            local_path: None,
            sha256: None,
            fetched_at: None,
        })
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn disabled_device_configs_do_not_count_as_pending_work_or_references() {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::db::Db::open(dir.path().join("modelseek.db")).unwrap();
        seed_model_and_artifact(&db, ModelStatus::Active).await;
        // Same artifact: CUDA config finished, CPU config still queued (device disabled).
        db.upsert_config(mk_cfg(
            "cuda",
            "art",
            HardwareTarget::GpuNvidia,
            2,
            ConfigStatus::Completed,
            100,
        ))
        .await
        .unwrap();
        db.upsert_config(mk_cfg(
            "cpu",
            "art",
            HardwareTarget::Cpu,
            1,
            ConfigStatus::Queued,
            100,
        ))
        .await
        .unwrap();
        let only_cuda = [HardwareTarget::GpuNvidia];
        let (q, rc, q_all, rc_all) = db
            .read(move |conn| {
                Ok((
                    db_ro::queue_counts(conn, &only_cuda)?,
                    db_ro::artifact_active_refcount(conn, "art", &only_cuda)?,
                    db_ro::queue_counts(conn, &[])?,
                    db_ro::artifact_active_refcount(conn, "art", &[])?,
                ))
            })
            .await
            .unwrap();
        assert_eq!(
            q.queued_configs, 0,
            "nothing left to run on enabled devices"
        );
        assert_eq!(q.disabled_device_configs, 1);
        assert_eq!(
            rc, 0,
            "weights only a disabled device needs are not referenced"
        );
        assert_eq!(
            (q_all.queued_configs, q_all.disabled_device_configs, rc_all),
            (1, 0, 1)
        );
    }

    /// DB with hardware, model "m" (`status`), one artifact per config, `cfgs`, the L1+L2+L3
    /// suite and `runs`.
    async fn seed(
        db: &crate::db::Db,
        status: ModelStatus,
        cfgs: Vec<ConfigRecord>,
        runs: Vec<RunRecord>,
    ) {
        db.upsert_hw_profile(ms_core::types::HardwareProfile {
            id: "hw".into(),
            hostname: "h".into(),
            detected_at: Utc::now().to_rfc3339(),
            cpu_model: "cpu".into(),
            cpu_cores: 1,
            ram_bytes: 1,
            rapl_readable: false,
            docker_root_dir: None,
            docker_root_free_bytes: None,
            docker_root_on_root_fs: false,
            data_root_free_bytes: None,
            devices: vec![],
        })
        .await
        .unwrap();
        db.upsert_model(ModelRecord {
            id: "m".into(),
            display_name: "m".into(),
            source_spec: "org/m".into(),
            priority: 100,
            status,
            error_message: None,
            added_at: Utc::now().to_rfc3339(),
        })
        .await
        .unwrap();
        for c in cfgs {
            db.upsert_artifact(ArtifactRecord {
                id: c.artifact_id.clone(),
                model_id: "m".into(),
                hf_repo: "org/m".into(),
                hf_commit_sha: "abc".into(),
                filename: "m.gguf".into(),
                shard_files: vec![],
                format: ms_core::types::ArtifactFormat::Gguf,
                quantization: "Q4_K_M".into(),
                size_bytes: 1,
                gguf_meta: None,
                local_path: None,
                sha256: None,
                fetched_at: None,
            })
            .await
            .unwrap();
            db.upsert_config(c).await.unwrap();
        }
        for t in suite(true) {
            db.upsert_task(t).await.unwrap();
        }
        for r in runs {
            db.upsert_run(r).await.unwrap();
        }
    }

    async fn config(st: &Arc<DaemonState>, id: &str) -> ConfigRecord {
        let id = id.to_string();
        st.db
            .read(move |c| Ok(db_ro::get_config(c, &id)?.unwrap()))
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn settle_finishes_stages_that_have_no_work_left() {
        // Review finding: a config re-opened below stages it had finished (e.g. `msc rerun
        // --level L1` on a Stage-3 config) moved one stage per run and then sat at a stage with
        // no task left, never evaluated again. Settling keeps evaluating until there is work.
        let dir = tempfile::tempdir().unwrap();
        let st = crate::state::tests::test_state(dir.path());
        seed(
            &st.db,
            ModelStatus::Active,
            vec![mk_cfg(
                "a",
                "art",
                HardwareTarget::GpuNvidia,
                1,
                ConfigStatus::Queued,
                100,
            )],
            runs_for("a", 4),
        )
        .await;
        settle_stage_transitions(&st, "a").await.unwrap();
        let c = config(&st, "a").await;
        assert_eq!((c.status, c.stage), (ConfigStatus::PassedL2, 3));
    }

    #[tokio::test]
    async fn rerun_requests_are_applied_by_the_worker_between_runs() {
        // Review finding: a re-run applied from the IPC handler raced the worker (its restore
        // of the config status after a run overwrote the re-open). The worker now applies
        // queued re-runs itself, between runs.
        let dir = tempfile::tempdir().unwrap();
        let st = crate::state::tests::test_state(dir.path());
        let mut runs = runs_for("a", 4);
        runs.push(mk_run("a", "C01", false));
        seed(
            &st.db,
            ModelStatus::Completed,
            vec![mk_cfg(
                "a",
                "art",
                HardwareTarget::GpuNvidia,
                3,
                ConfigStatus::Completed,
                100,
            )],
            runs,
        )
        .await;
        // The request is queued resolved (exact configs and task), so names that change
        // meaning before the worker gets to it cannot drop or widen it.
        st.queue_rerun(RerunFilter {
            level: Some(TaskLevel::L3),
            configs: Some(["a".to_string()].into()),
            task: None,
        });
        // Nothing changes until the worker gets to it.
        assert_eq!(config(&st, "a").await.status, ConfigStatus::Completed);
        assert_eq!(apply_pending_reruns(&st).await, 1);
        assert_eq!(apply_pending_reruns(&st).await, 0, "the queue is drained");
        let c = config(&st, "a").await;
        assert_eq!((c.status, c.stage), (ConfigStatus::PassedL2, 3));
        let models = st.db.read(db_ro::list_models).await.unwrap();
        assert_eq!(models[0].status, ModelStatus::Active);
    }

    #[tokio::test]
    async fn resuming_a_paused_model_promotes_its_finished_configs_into_stage3() {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::db::Db::open(dir.path().join("modelseek.db")).unwrap();
        let cfg = ms_core::config::MsConfig {
            data_root: dir.path().to_path_buf(),
            ..Default::default()
        };
        db.upsert_hw_profile(ms_core::types::HardwareProfile {
            id: "hw".into(),
            hostname: "h".into(),
            detected_at: Utc::now().to_rfc3339(),
            cpu_model: "cpu".into(),
            cpu_cores: 1,
            ram_bytes: 1,
            rapl_readable: false,
            docker_root_dir: None,
            docker_root_free_bytes: None,
            docker_root_on_root_fs: false,
            data_root_free_bytes: None,
            devices: vec![],
        })
        .await
        .unwrap();
        db.upsert_model(ModelRecord {
            id: "m".into(),
            display_name: "m".into(),
            source_spec: "org/m".into(),
            priority: 100,
            status: ModelStatus::Paused,
            error_message: None,
            added_at: Utc::now().to_rfc3339(),
        })
        .await
        .unwrap();
        db.upsert_artifact(ArtifactRecord {
            id: "art".into(),
            model_id: "m".into(),
            hf_repo: "org/m".into(),
            hf_commit_sha: "abc".into(),
            filename: "m.gguf".into(),
            shard_files: vec![],
            format: ms_core::types::ArtifactFormat::Gguf,
            quantization: "Q4_K_M".into(),
            size_bytes: 1,
            gguf_meta: None,
            local_path: None,
            sha256: None,
            fetched_at: None,
        })
        .await
        .unwrap();
        db.upsert_config(mk_cfg(
            "a",
            "art",
            HardwareTarget::Cpu,
            2,
            ConfigStatus::Completed,
            100,
        ))
        .await
        .unwrap();
        for t in suite(true) {
            db.upsert_task(t).await.unwrap();
        }
        for r in runs_for("a", 4) {
            db.upsert_run(r).await.unwrap();
        }
        // Startup retro-promotion skipped it because the model was paused.
        assert_eq!(retro_promote_into_stage3(&db, &cfg).await.unwrap(), 0);

        resume_model(&db, &cfg, "m").await.unwrap();
        let c = db
            .read(db_ro::list_configs)
            .await
            .unwrap()
            .into_iter()
            .find(|c| c.id == "a")
            .unwrap();
        assert_eq!((c.status, c.stage), (ConfigStatus::PassedL2, 3));
    }

    #[test]
    fn quarantined_task_is_never_selected_other_work_continues() {
        let cfgs = vec![mk_cfg(
            "a",
            "art",
            HardwareTarget::Cpu,
            1,
            ConfigStatus::Queued,
            100,
        )];
        let tasks = vec![mk_task("A01", TaskLevel::L1), mk_task("A02", TaskLevel::L1)];
        let q: HashSet<String> = ["A01".to_string()].into();
        let usable = schedulable_tasks(tasks, &q);
        let wu = select_next_work_unit(&cfgs, &usable, &[], &HashSet::new(), None, None, 3)
            .expect("other task still runs");
        assert_eq!(wu.task_id, "A02");
        let runs = vec![mk_run("a", "A02", true)];
        assert!(
            select_next_work_unit(&cfgs, &usable, &runs, &HashSet::new(), None, None, 3).is_none(),
            "the quarantined task is never picked"
        );
    }

    #[test]
    fn disabled_devices_are_never_scheduled_or_prefetched() {
        // Same artifact on iGPU and CPU only (like the Uncensored Q5_K_M), plus a CUDA config
        // of another artifact at lower priority.
        let mut cfgs = vec![
            mk_cfg(
                "igpu",
                "shared",
                HardwareTarget::GpuIntel,
                1,
                ConfigStatus::Queued,
                200,
            ),
            mk_cfg(
                "cpu",
                "shared",
                HardwareTarget::Cpu,
                1,
                ConfigStatus::Queued,
                200,
            ),
            mk_cfg(
                "cuda",
                "other",
                HardwareTarget::GpuNvidia,
                1,
                ConfigStatus::Queued,
                100,
            ),
        ];
        let enabled = [HardwareTarget::GpuNvidia];
        cfgs = on_enabled_devices(cfgs, &enabled);
        let tasks = vec![mk_task("A01", TaskLevel::L1)];
        let wu = select_next_work_unit(&cfgs, &tasks, &[], &HashSet::new(), None, None, 3).unwrap();
        assert_eq!(wu.config_id, "cuda");
        assert_eq!(
            select_next_prefetch_artifact(
                &cfgs,
                &HashSet::new(),
                &HashSet::new(),
                Some("other"),
                2
            ),
            None,
            "the iGPU/CPU-only artifact must not be downloaded"
        );
        // empty list = all devices
        let all = on_enabled_devices(
            vec![mk_cfg(
                "cpu",
                "shared",
                HardwareTarget::Cpu,
                1,
                ConfigStatus::Queued,
                200,
            )],
            &[],
        );
        assert_eq!(all.len(), 1);
    }

    #[test]
    fn retro_promotion_requires_l3_tasks() {
        let cfgs = vec![mk_cfg(
            "a",
            "art",
            HardwareTarget::Cpu,
            2,
            ConfigStatus::Completed,
            100,
        )];
        let runs = runs_for("a", 4);
        assert!(
            stage3_retro_promotions(&cfgs, &suite(false), &runs, &no_holds(), 0.15, 3).is_empty()
        );
        assert_eq!(
            stage3_retro_promotions(&cfgs, &suite(true), &runs, &no_holds(), 0.15, 3),
            vec!["a".to_string()]
        );
    }

    #[test]
    fn retro_promotion_applies_the_margin_gate() {
        let mut cfgs = Vec::new();
        let mut runs = Vec::new();
        // Leader 100%; "close" within the margin; "far" outside it.
        for (id, l2) in [("lead", 4), ("close", 4), ("far", 0)] {
            cfgs.push(mk_cfg(
                id,
                "art",
                HardwareTarget::Cpu,
                2,
                ConfigStatus::Completed,
                100,
            ));
            runs.extend(runs_for(id, l2));
        }
        let mut got = stage3_retro_promotions(&cfgs, &suite(true), &runs, &no_holds(), 0.15, 3);
        got.sort();
        assert_eq!(got, vec!["close".to_string(), "lead".to_string()]);
    }

    #[test]
    fn retro_promotion_skips_non_completed_and_brute_force_always_qualifies() {
        let mut cfgs = vec![
            mk_cfg(
                "lead",
                "art",
                HardwareTarget::Cpu,
                2,
                ConfigStatus::Completed,
                100,
            ),
            mk_cfg(
                "dq",
                "art",
                HardwareTarget::Cpu,
                1,
                ConfigStatus::Disqualified,
                100,
            ),
            mk_cfg(
                "pruned",
                "art",
                HardwareTarget::Cpu,
                2,
                ConfigStatus::Pruned,
                100,
            ),
            mk_cfg(
                "s3done",
                "art",
                HardwareTarget::Cpu,
                3,
                ConfigStatus::Completed,
                100,
            ),
            mk_cfg(
                "bf",
                "art",
                HardwareTarget::Cpu,
                2,
                ConfigStatus::Completed,
                100,
            ),
        ];
        cfgs[4].exec_mode = ExecMode::BruteForce;
        let mut runs = runs_for("lead", 4);
        runs.extend(runs_for("bf", 0));
        runs.extend(runs_for("pruned", 0));
        runs.extend(runs_for("s3done", 4));
        for rep in 0..3 {
            let mut r = mk_run("s3done", "C01", true);
            r.repeat_idx = rep;
            r.id = format!("run-s3done-C01-{rep}");
            runs.push(r);
        }
        let mut got = stage3_retro_promotions(&cfgs, &suite(true), &runs, &no_holds(), 0.0, 3);
        got.sort();
        assert_eq!(got, vec!["bf".to_string(), "lead".to_string()]);
    }

    #[test]
    fn retro_promotion_reopens_stage3_finishers_when_l3_suite_grows() {
        let cfgs = vec![mk_cfg(
            "s3",
            "art",
            HardwareTarget::Cpu,
            3,
            ConfigStatus::Completed,
            100,
        )];
        let mut runs = runs_for("s3", 4);
        for rep in 0..3 {
            let mut r = mk_run("s3", "C01", true);
            r.repeat_idx = rep;
            r.id = format!("run-s3-C01-{rep}");
            runs.push(r);
        }
        let mut tasks = suite(true);
        // All registered L3 work done: stays completed.
        assert!(stage3_retro_promotions(&cfgs, &tasks, &runs, &no_holds(), 0.0, 3).is_empty());
        // A new L3 task appears: re-open to finish it.
        tasks.push(mk_task("C02", TaskLevel::L3));
        assert_eq!(
            stage3_retro_promotions(&cfgs, &tasks, &runs, &no_holds(), 0.0, 3),
            vec!["s3".to_string()]
        );
    }

    #[tokio::test]
    async fn startup_upgrades_256k_capped_configs_to_full_native_context() {
        use ms_core::types::{
            ArtifactFormat, ArtifactRecord, DeviceInfo, GgufMeta, HardwareProfile, ModelRecord,
        };
        let dir = tempfile::tempdir().unwrap();
        let db = crate::db::Db::open(dir.path().join("modelseek.db")).unwrap();

        let hw = HardwareProfile {
            id: "hw-rum".into(),
            hostname: "rum".into(),
            detected_at: "2026-12-13T00:00:00Z".into(),
            cpu_model: "Ultra 9".into(),
            cpu_cores: 24,
            ram_bytes: (62.2 * (1024_u64.pow(3)) as f64) as u64,
            rapl_readable: false,
            docker_root_dir: None,
            docker_root_free_bytes: None,
            docker_root_on_root_fs: false,
            data_root_free_bytes: None,
            devices: vec![DeviceInfo {
                target: HardwareTarget::GpuNvidia,
                name: "RTX 5090".into(),
                memory_bytes: (31.8 * (1024_u64.pow(3)) as f64) as u64,
                driver_version: Some("570".into()),
                device_path: None,
                render_gid: None,
                available: true,
                backends: vec!["llama.cpp".into()],
                note: None,
            }],
        };
        db.upsert_hw_profile(hw.clone()).await.unwrap();

        let qwen4_meta = GgufMeta {
            architecture: Some("qwen4exp".into()),
            n_layers: Some(41),
            kv_layers: Some(11),
            n_kv_heads: Some(2),
            head_dim: Some(256),
            kv_latent_dim: None,
            context_length: Some(1_048_576),
            chat_template_hash: None,
            sampling: None,
        };
        let now = "2026-12-13T00:00:00Z".to_string();

        // Model A: already-run 256K hybrid config (like Qwen4-Uncensored Q8_0)
        db.upsert_model(ModelRecord {
            id: "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF".into(),
            display_name: "Qwen4-35B-A3B-Uncensored".into(),
            source_spec: "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF".into(),
            priority: 400,
            status: ModelStatus::Completed,
            error_message: None,
            added_at: now.clone(),
        })
        .await
        .unwrap();
        let art_a = ArtifactRecord {
            id: "art-uncensored-q8".into(),
            model_id: "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF".into(),
            hf_repo: "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF".into(),
            hf_commit_sha: "abc".into(),
            filename: "Qwen4-Q8_0.gguf".into(),
            shard_files: vec![],
            format: ArtifactFormat::Gguf,
            quantization: "Q8_0".into(),
            size_bytes: 59_993_231_840,
            gguf_meta: Some(qwen4_meta.clone()),
            local_path: None,
            sha256: None,
            fetched_at: None,
        };
        db.upsert_artifact(art_a.clone()).await.unwrap();

        let rp_hyb = RuntimeParams {
            kv_cache_type: "q8_0".into(),
            flash_attn: true,
            threads: Some(16),
            ngl: 0,
            hybrid_offload: true,
            temperature: 0.2,
            top_p: 0.95,
            seed: 42,
        };

        let tested_256k = ConfigRecord {
            id: "cfg-tested-256k".into(),
            hardware_profile_id: hw.id.clone(),
            model_id: art_a.model_id.clone(),
            artifact_id: art_a.id.clone(),
            device: HardwareTarget::GpuNvidia,
            backend: "llama.cpp".into(),
            backend_image_digest: "img".into(),
            context_size: 262_144,
            runtime_params: rp_hyb.clone(),
            chat_template_hash: None,
            exec_mode: ExecMode::Staged,
            stage: 3,
            status: ConfigStatus::PassedL2,
            skip_or_fail_reason: None,
            priority: 400,
            created_at: now.clone(),
            updated_at: now.clone(),
            model_display_name: None,
            quantization: Some("Q8_0".into()),
        };
        db.upsert_config(tested_256k).await.unwrap();
        db.upsert_task(mk_task("A01", TaskLevel::L1)).await.unwrap();
        db.upsert_run(mk_run("cfg-tested-256k", "A01", true))
            .await
            .unwrap();

        // Model B: unrun queued 256K config + an explicit 64K config (must NOT be touched)
        db.upsert_model(ModelRecord {
            id: "unsloth/Qwen4-35B-A3B-GGUF".into(),
            display_name: "Qwen4-35B-A3B".into(),
            source_spec: "unsloth/Qwen4-35B-A3B-GGUF".into(),
            priority: 200,
            status: ModelStatus::Active,
            error_message: None,
            added_at: now.clone(),
        })
        .await
        .unwrap();
        let art_b = ArtifactRecord {
            id: "art-qwen4-q8".into(),
            model_id: "unsloth/Qwen4-35B-A3B-GGUF".into(),
            hf_repo: "unsloth/Qwen4-35B-A3B-GGUF".into(),
            hf_commit_sha: "def".into(),
            filename: "Qwen4-UD-Q8_K_XL.gguf".into(),
            shard_files: vec![],
            format: ArtifactFormat::Gguf,
            quantization: "UD-Q8_K_XL".into(),
            size_bytes: 62_290_657_568,
            gguf_meta: Some(qwen4_meta),
            local_path: None,
            sha256: None,
            fetched_at: None,
        };
        db.upsert_artifact(art_b.clone()).await.unwrap();
        let queued_256k = ConfigRecord {
            id: "cfg-queued-256k".into(),
            hardware_profile_id: hw.id.clone(),
            model_id: art_b.model_id.clone(),
            artifact_id: art_b.id.clone(),
            device: HardwareTarget::GpuNvidia,
            backend: "llama.cpp".into(),
            backend_image_digest: "img".into(),
            context_size: 262_144,
            runtime_params: rp_hyb.clone(),
            chat_template_hash: None,
            exec_mode: ExecMode::Staged,
            stage: 1,
            status: ConfigStatus::Queued,
            skip_or_fail_reason: None,
            priority: 200,
            created_at: now.clone(),
            updated_at: now.clone(),
            model_display_name: None,
            quantization: Some("UD-Q8_K_XL".into()),
        };
        let explicit_64k = ConfigRecord {
            id: "cfg-explicit-64k".into(),
            context_size: 65_536,
            ..queued_256k.clone()
        };
        db.upsert_config(queued_256k).await.unwrap();
        db.upsert_config(explicit_64k).await.unwrap();

        let cfg = ms_core::config::MsConfig::default();
        let n = upgrade_capped_contexts(&db, &cfg, &hw).await.unwrap();
        assert_eq!(n, 2);

        let cfgs = db.read(db_ro::list_configs).await.unwrap();
        // Unrun queued 256K config was replaced in-place by 1M config
        assert!(cfgs.iter().all(|c| c.id != "cfg-queued-256k"));
        assert!(
            cfgs.iter()
                .any(|c| c.artifact_id == "art-qwen4-q8" && c.context_size == 1_048_576)
        );
        // Explicit 64K config was preserved untouched
        assert!(
            cfgs.iter()
                .any(|c| c.id == "cfg-explicit-64k" && c.context_size == 65_536)
        );
        // Already-tested 256K config stayed intact AND a 1M config was added alongside it
        assert!(
            cfgs.iter()
                .any(|c| c.id == "cfg-tested-256k" && c.context_size == 262_144)
        );
        let unc_1m = cfgs
            .iter()
            .find(|c| c.artifact_id == "art-uncensored-q8" && c.context_size == 1_048_576)
            .expect("expected new 1M config alongside tested 256K config");
        assert_eq!(unc_1m.status, ConfigStatus::Queued);
        assert_eq!(unc_1m.stage, 1);
        // Completed parent model was re-activated for the new 1M config
        let models = db.read(db_ro::list_models).await.unwrap();
        let m_a = models.iter().find(|m| m.id == art_a.model_id).unwrap();
        assert_eq!(m_a.status, ModelStatus::Active);

        // Idempotent on second startup
        assert_eq!(upgrade_capped_contexts(&db, &cfg, &hw).await.unwrap(), 0);

        // If user drops the new 1M config, a later startup must not add it back
        db.update_config_status(unc_1m.id.clone(), ConfigStatus::Dropped, None, None)
            .await
            .unwrap();
        assert_eq!(upgrade_capped_contexts(&db, &cfg, &hw).await.unwrap(), 0);
    }
}
