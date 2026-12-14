//! Explicit upstream freshness checks and upgrades (`msc update`).
//!
//! Model weights stay frozen (like `Cargo.lock`) until the user explicitly runs `msc update`.
//! Each checked artifact's files are compared by LFS SHA-256 against the repo's `main` branch
//! on Hugging Face. When any shard changed:
//! - idle artifacts are upgraded immediately (runs archived into `superseded_runs`, configs —
//!   including previously errored ones whose weights changed — reset to Stage 1, old weights
//!   deleted from cache);
//! - an artifact currently active on an inference container is queued as a `PendingUpgrade` so
//!   the scheduler worker applies it cleanly right after the in-flight run finishes.
//!
//! With `--new-quants`, `msc update` also checks each repo for newly published fitting quants
//! (both the highest-precision fitting quant and the highest-precision full-VRAM quant on GPU)
//! and queues any quant not yet tracked on enabled devices.

use crate::artifacts;
use crate::hopper::{ConfigSpec, best_config_for};
use crate::hw::{Feasibility, evaluate_feasibility};
use crate::state::{DaemonState, PendingUpgrade};
use anyhow::{Result, bail};
use chrono::Utc;
use ms_core::config::MsConfig;
use ms_core::db_ro;
use ms_core::ipc::{UpdateItem, UpdateItemKind, UpdateModelsRequest, UpdateModelsResponse};
use ms_core::types::{
    ArtifactRecord, ConfigRecord, ConfigStatus, ExecMode, HardwareProfile, HardwareTarget,
    ModelRecord, ModelStatus,
};
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;
use tracing::{info, warn};

/// User-facing selector error for `msc update <MODEL>` (mapped to HTTP 400 by IPC).
#[derive(Debug)]
pub struct UpdateTargetError(pub String);

impl std::fmt::Display for UpdateTargetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for UpdateTargetError {}

/// A repo's `main` as Hugging Face reports it, with every file's LFS SHA-256
/// (`/api/models/{repo}/revision/main?blobs=true`, one request per repo).
#[derive(Debug, Deserialize)]
pub struct HfRevision {
    pub sha: String,
    #[serde(default)]
    siblings: Vec<HfSibling>,
}

#[derive(Debug, Deserialize)]
struct HfSibling {
    rfilename: String,
    #[serde(default)]
    lfs: Option<HfSiblingLfs>,
}

#[derive(Debug, Deserialize)]
struct HfSiblingLfs {
    sha256: String,
    size: u64,
}

#[derive(Debug)]
pub enum Freshness {
    /// Every file is byte-identical upstream (the commit may have moved for other files).
    Current,
    /// At least one file changed: the artifact to test instead, pinned to the new commit.
    Changed(Box<ArtifactRecord>),
    /// These files are no longer in the repo: nothing to upgrade to.
    Gone(Vec<String>),
}

/// Compare `art`'s files, as pinned (`pinned`: file -> SHA-256), with the repo's `main`.
pub fn compare(
    art: &ArtifactRecord,
    pinned: &HashMap<String, String>,
    up: &HfRevision,
) -> Freshness {
    let files = artifacts::artifact_files(art);
    let by_path: HashMap<&str, &HfSiblingLfs> = up
        .siblings
        .iter()
        .filter_map(|s| s.lfs.as_ref().map(|l| (s.rfilename.as_str(), l)))
        .collect();
    let gone: Vec<String> = files
        .iter()
        .filter(|f| !by_path.contains_key(f.as_str()))
        .cloned()
        .collect();
    if !gone.is_empty() {
        return Freshness::Gone(gone);
    }
    // Compare the files whose pinned hash we know (all of them, normally; only the primary
    // file's when the pinned commit is gone upstream). Knowing none: re-test on what is
    // published now.
    let known: Vec<&String> = files.iter().filter(|f| pinned.contains_key(*f)).collect();
    let changed = known.is_empty()
        || known
            .iter()
            .any(|f| !pinned[*f].eq_ignore_ascii_case(&by_path[f.as_str()].sha256));
    if !changed {
        return Freshness::Current;
    }
    Freshness::Changed(Box::new(ArtifactRecord {
        id: ms_core::types::compute_artifact_id(&art.hf_repo, &up.sha, &art.filename),
        hf_commit_sha: up.sha.clone(),
        size_bytes: files.iter().map(|f| by_path[f.as_str()].size).sum(),
        sha256: Some(by_path[art.filename.as_str()].sha256.to_ascii_lowercase()),
        local_path: None,
        fetched_at: None,
        // Sampling defaults are read from the new file, never inherited from the old one.
        gguf_meta: art.gguf_meta.clone().map(|m| ms_core::types::GgufMeta {
            sampling: None,
            ..m
        }),
        ..art.clone()
    }))
}

/// Choose which models `msc update` inspects:
/// - Named `model`: exact case-insensitive id match, else unique substring match on id or
///   display name among all non-dropped/non-resolving/non-errored models (including Paused).
/// - No `model`: `Active | Completed` by default, or `Active | Completed | Paused` with `--all`.
pub fn select_target_models(
    models: &[ModelRecord],
    req: &UpdateModelsRequest,
) -> Result<Vec<ModelRecord>> {
    let eligible: Vec<&ModelRecord> = models
        .iter()
        .filter(|m| {
            matches!(
                m.status,
                ModelStatus::Active | ModelStatus::Completed | ModelStatus::Paused
            )
        })
        .collect();

    if let Some(raw) = req
        .model
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let needle = raw.to_ascii_lowercase();
        let exact: Vec<&ModelRecord> = eligible
            .iter()
            .copied()
            .filter(|m| m.id.to_ascii_lowercase() == needle)
            .collect();
        if exact.len() == 1 {
            return Ok(vec![exact[0].clone()]);
        }
        let partial: Vec<&ModelRecord> = eligible
            .iter()
            .copied()
            .filter(|m| {
                m.id.to_ascii_lowercase().contains(&needle)
                    || m.display_name.to_ascii_lowercase().contains(&needle)
            })
            .collect();
        match partial.len() {
            0 => Err(UpdateTargetError(format!("no model matches '{raw}'")).into()),
            1 => Ok(vec![partial[0].clone()]),
            _ => {
                let names: Vec<&str> = partial.iter().map(|m| m.id.as_str()).collect();
                Err(UpdateTargetError(format!(
                    "'{raw}' matches multiple models: {}",
                    names.join(", ")
                ))
                .into())
            }
        }
    } else {
        Ok(eligible
            .into_iter()
            .filter(|m| req.all || m.status != ModelStatus::Paused)
            .cloned()
            .collect())
    }
}

async fn fetch_main_revision(st: &Arc<DaemonState>, repo: &str) -> Result<HfRevision> {
    let (client, token) = artifacts::build_hf_client(&st.cfg)?;
    let url = format!("https://huggingface.co/api/models/{repo}/revision/main?blobs=true");
    let resp = artifacts::apply_auth(client.get(&url).timeout(Duration::from_secs(60)), &token)
        .send()
        .await?;
    if !resp.status().is_success() {
        bail!("HF revision lookup for {repo} returned {}", resp.status());
    }
    Ok(resp.json().await?)
}

/// Apply (or dry-run plan) one artifact's freshness result against `DaemonState`.
pub async fn apply_artifact_freshness(
    st: &Arc<DaemonState>,
    art: &ArtifactRecord,
    freshness: Freshness,
    affected_configs: usize,
    existing_runs: usize,
    dry_run: bool,
) -> Result<UpdateItem> {
    match freshness {
        Freshness::Current => {
            if !dry_run && let Err(e) = st.db.set_artifact_upstream_checked(art.id.clone()).await {
                warn!(artifact_id = %art.id, error = %e, "failed to record upstream check");
            }
            Ok(UpdateItem {
                model_id: art.model_id.clone(),
                hf_repo: art.hf_repo.clone(),
                quant: art.quantization.clone(),
                kind: UpdateItemKind::Current,
                old_commit: Some(short(&art.hf_commit_sha).to_string()),
                new_commit: None,
                configs_affected: 0,
                runs_archived: 0,
                deferred: false,
                detail: None,
            })
        }
        Freshness::Gone(files) => {
            warn!(
                repo = %art.hf_repo,
                artifact_id = %art.id,
                ?files,
                "model files no longer on Hugging Face; keeping the tested copy"
            );
            if !dry_run && let Err(e) = st.db.set_artifact_upstream_checked(art.id.clone()).await {
                warn!(artifact_id = %art.id, error = %e, "failed to record upstream check");
            }
            Ok(UpdateItem {
                model_id: art.model_id.clone(),
                hf_repo: art.hf_repo.clone(),
                quant: art.quantization.clone(),
                kind: UpdateItemKind::Gone,
                old_commit: Some(short(&art.hf_commit_sha).to_string()),
                new_commit: None,
                configs_affected: affected_configs,
                runs_archived: 0,
                deferred: false,
                detail: Some(format!("missing upstream: {}", files.join(", "))),
            })
        }
        Freshness::Changed(new) => {
            let old_short = short(&art.hf_commit_sha).to_string();
            let new_short = short(&new.hf_commit_sha).to_string();
            let reason = format!(
                "weights changed upstream ({old_short} -> {new_short}); re-testing from L1"
            );
            let is_active = st
                .active_artifact_id
                .read()
                .await
                .as_deref()
                .is_some_and(|id| id == art.id);

            if dry_run {
                return Ok(UpdateItem {
                    model_id: art.model_id.clone(),
                    hf_repo: art.hf_repo.clone(),
                    quant: art.quantization.clone(),
                    kind: UpdateItemKind::Updated,
                    old_commit: Some(old_short),
                    new_commit: Some(new_short),
                    configs_affected: affected_configs,
                    runs_archived: existing_runs,
                    deferred: is_active,
                    detail: if is_active {
                        Some("would queue until active run finishes".into())
                    } else {
                        None
                    },
                });
            }

            if is_active {
                st.queue_update(PendingUpgrade {
                    old_artifact_id: art.id.clone(),
                    new_artifact: *new,
                    reason,
                });
                return Ok(UpdateItem {
                    model_id: art.model_id.clone(),
                    hf_repo: art.hf_repo.clone(),
                    quant: art.quantization.clone(),
                    kind: UpdateItemKind::Updated,
                    old_commit: Some(old_short),
                    new_commit: Some(new_short),
                    configs_affected: affected_configs,
                    runs_archived: existing_runs,
                    deferred: true,
                    detail: Some("queued; applies after active run finishes".into()),
                });
            }

            let new_id = new.id.clone();
            let outcome = st
                .db
                .upgrade_artifact(art.id.clone(), *new, reason.clone())
                .await?;
            if st
                .current_snapshot()
                .prefetch
                .is_some_and(|p| p.artifact_id == art.id)
            {
                st.prefetch_cancel.notify_waiters();
            }
            if !st.in_flight_downloads.lock().await.contains_key(&art.id) {
                match artifacts::delete_cached_artifact(&st.cfg, &st.db, &art.id).await {
                    Ok(freed) if freed > 0 => info!(
                        artifact_id = %art.id,
                        freed_mb = freed / (1024 * 1024),
                        "deleted superseded model weights"
                    ),
                    Ok(_) => {}
                    Err(e) => warn!(error = %e, "failed to delete superseded weights"),
                }
            }
            info!(
                repo = %art.hf_repo,
                quant = %art.quantization,
                old_artifact = %art.id,
                new_artifact = %new_id,
                configs = outcome.config_ids.len(),
                runs_archived = outcome.runs_archived,
                "{reason}"
            );
            st.schedule_notify.notify_waiters();
            Ok(UpdateItem {
                model_id: art.model_id.clone(),
                hf_repo: art.hf_repo.clone(),
                quant: art.quantization.clone(),
                kind: UpdateItemKind::Updated,
                old_commit: Some(old_short),
                new_commit: Some(new_short),
                configs_affected: outcome.config_ids.len(),
                runs_archived: outcome.runs_archived,
                deferred: false,
                detail: None,
            })
        }
    }
}

/// Plan newly published qualifying quant configs for one model under `--new-quants`.
///
/// For each enabled device the model already targets, checks both:
/// 1. the highest-precision overall fitting quant (full-VRAM or hybrid), and
/// 2. on GPU devices, the highest-precision full-VRAM (`!hybrid`) fitting quant (so a model
///    that only had a slow hybrid quant like `Q8_0` picks up newly published fast VRAM-fitting
///    quants like `AD-IQ3_S` or `Q4_K_M`).
///
/// Skips any quant already present on that device (case-insensitive) or any config id already
/// present in `existing_cfgs`.
pub fn plan_new_quant_configs(
    model: &ModelRecord,
    existing_cfgs: &[ConfigRecord],
    candidates: &[ArtifactRecord],
    hw_profile: &HardwareProfile,
    cfg: &MsConfig,
    now: &str,
) -> Vec<(ArtifactRecord, ConfigRecord)> {
    let enabled = &cfg.enabled_devices;
    let mine: Vec<&ConfigRecord> = existing_cfgs
        .iter()
        .filter(|c| c.model_id == model.id)
        .collect();
    let mut devices: Vec<HardwareTarget> = mine
        .iter()
        .filter(|c| !matches!(c.status, ConfigStatus::Dropped | ConfigStatus::Skipped))
        .map(|c| c.device)
        .filter(|d| enabled.is_empty() || enabled.contains(d))
        .collect();
    devices.sort_by_key(|d| d.as_str());
    devices.dedup();
    if devices.is_empty() {
        devices = HardwareTarget::mvp_targets()
            .iter()
            .copied()
            .filter(|d| {
                (enabled.is_empty() || enabled.contains(d))
                    && hw_profile.device(*d).is_some_and(|info| info.available)
            })
            .collect();
    }

    let existing_ids: HashSet<&str> = existing_cfgs.iter().map(|c| c.id.as_str()).collect();
    let status = if model.status == ModelStatus::Paused {
        ConfigStatus::Paused
    } else {
        ConfigStatus::Queued
    };
    let exec_mode = mine
        .first()
        .map(|c| c.exec_mode)
        .unwrap_or(ExecMode::Staged);

    let mut planned: Vec<(ArtifactRecord, ConfigRecord)> = Vec::new();
    let mut added_ids: HashSet<String> = HashSet::new();

    for device in devices {
        let mut seen_quants: HashSet<String> = mine
            .iter()
            .filter(|c| {
                c.device == device
                    && !matches!(c.status, ConfigStatus::Dropped | ConfigStatus::Skipped)
            })
            .filter_map(|c| c.quantization.as_deref().map(str::to_ascii_lowercase))
            .collect();

        let spec = ConfigSpec {
            model_id: &model.id,
            explicit_ctx: None,
            explicit_kv: None,
            priority: model.priority,
            exec_mode,
            status,
            now,
        };

        let mut picks: Vec<(ArtifactRecord, ConfigRecord)> = Vec::new();
        if let Some((art, rec)) = best_config_for(candidates, hw_profile, device, cfg, &spec) {
            picks.push((art.clone(), rec));
        }

        // On GPU devices, also offer the best full-VRAM (!hybrid) quant if available.
        if matches!(device, HardwareTarget::GpuNvidia | HardwareTarget::GpuIntel) {
            let kv = if device == HardwareTarget::GpuIntel {
                "f16"
            } else {
                cfg.default_kv_cache_type.as_str()
            };
            let vram_only: Vec<ArtifactRecord> = candidates
                .iter()
                .filter(|a| {
                    matches!(
                        evaluate_feasibility(
                            hw_profile,
                            device,
                            a.size_bytes,
                            a.gguf_meta.as_ref(),
                            None,
                            cfg,
                            kv,
                        ),
                        Feasibility::Feasible { .. }
                    )
                })
                .cloned()
                .collect();
            if let Some((art, rec)) = best_config_for(&vram_only, hw_profile, device, cfg, &spec) {
                picks.push((art.clone(), rec));
            }
        }

        for (art, rec) in picks {
            let qkey = art.quantization.to_ascii_lowercase();
            if existing_ids.contains(rec.id.as_str())
                || added_ids.contains(&rec.id)
                || seen_quants.contains(&qkey)
            {
                continue;
            }
            seen_quants.insert(qkey);
            added_ids.insert(rec.id.clone());
            planned.push((art, rec));
        }
    }

    planned
}

/// Explicitly check selected models against Hugging Face (`msc update`).
pub async fn run_update(
    st: &Arc<DaemonState>,
    req: &UpdateModelsRequest,
) -> Result<UpdateModelsResponse> {
    let (models, cfgs, arts, runs) = st
        .db
        .read(|conn| {
            Ok((
                db_ro::list_models(conn)?,
                db_ro::list_configs(conn)?,
                db_ro::list_artifacts(conn)?,
                db_ro::list_runs(
                    conn,
                    &ms_core::ipc::RunsQuery {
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

    let target_models = select_target_models(&models, req)?;
    let target_ids: HashSet<&str> = target_models.iter().map(|m| m.id.as_str()).collect();

    // Count configs and runs per artifact among eligible configs (including Error, excluding
    // Dropped and Skipped) belonging to the selected models.
    let mut cfgs_by_art: HashMap<&str, Vec<&ConfigRecord>> = HashMap::new();
    for c in &cfgs {
        if target_ids.contains(c.model_id.as_str())
            && !matches!(c.status, ConfigStatus::Dropped | ConfigStatus::Skipped)
        {
            cfgs_by_art
                .entry(c.artifact_id.as_str())
                .or_default()
                .push(c);
        }
    }
    let mut runs_by_cfg: HashMap<&str, usize> = HashMap::new();
    for r in &runs {
        *runs_by_cfg.entry(r.config_id.as_str()).or_default() += 1;
    }

    let mut by_repo: HashMap<&str, Vec<&ArtifactRecord>> = HashMap::new();
    for a in &arts {
        if a.hf_repo != "local" && cfgs_by_art.contains_key(a.id.as_str()) {
            by_repo.entry(a.hf_repo.as_str()).or_default().push(a);
        }
    }
    let mut repos: Vec<&str> = by_repo.keys().copied().collect();
    repos.sort_unstable();

    let mut items: Vec<UpdateItem> = Vec::new();
    for repo in repos {
        let Some(repo_arts) = by_repo.get(repo) else {
            continue;
        };
        let up = match fetch_main_revision(st, repo).await {
            Ok(up) => up,
            Err(e) => {
                warn!(repo, error = %e, "upstream check failed");
                let first = repo_arts[0];
                items.push(UpdateItem {
                    model_id: first.model_id.clone(),
                    hf_repo: repo.to_string(),
                    quant: "*".to_string(),
                    kind: UpdateItemKind::Error,
                    old_commit: Some(short(&first.hf_commit_sha).to_string()),
                    new_commit: None,
                    configs_affected: 0,
                    runs_archived: 0,
                    deferred: false,
                    detail: Some(e.to_string()),
                });
                continue;
            }
        };

        for art in repo_arts {
            let affected = cfgs_by_art
                .get(art.id.as_str())
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let existing_runs: usize = affected
                .iter()
                .map(|c| runs_by_cfg.get(c.id.as_str()).copied().unwrap_or(0))
                .sum();

            let mut freshness = if art.hf_commit_sha == up.sha {
                Freshness::Current
            } else {
                match artifacts::pinned_manifest(&st.cfg, art).await {
                    Ok(Some(pinned)) => compare(art, &pinned, &up),
                    Ok(None) => {
                        let pinned: HashMap<String, String> = art
                            .sha256
                            .iter()
                            .map(|h| (art.filename.clone(), h.clone()))
                            .collect();
                        compare(art, &pinned, &up)
                    }
                    Err(e) => {
                        warn!(repo, artifact_id = %art.id, error = %e, "upstream check failed");
                        items.push(UpdateItem {
                            model_id: art.model_id.clone(),
                            hf_repo: art.hf_repo.clone(),
                            quant: art.quantization.clone(),
                            kind: UpdateItemKind::Error,
                            old_commit: Some(short(&art.hf_commit_sha).to_string()),
                            new_commit: None,
                            configs_affected: 0,
                            runs_archived: 0,
                            deferred: false,
                            detail: Some(e.to_string()),
                        });
                        continue;
                    }
                }
            };

            if !req.dry_run
                && let Freshness::Changed(ref mut new) = freshness
                && let Some(meta) =
                    artifacts::remote_gguf_meta(&st.cfg, repo, &new.hf_commit_sha, &new.filename)
                        .await
            {
                new.gguf_meta = Some(meta);
            }

            let item = apply_artifact_freshness(
                st,
                art,
                freshness,
                affected.len(),
                existing_runs,
                req.dry_run,
            )
            .await?;
            items.push(item);
        }
    }

    if req.new_quants {
        let hw_profile = st.hw_profile.read().await.clone();
        let now = Utc::now().to_rfc3339();
        let mut any_added = false;
        // Re-read configs after any weight upgrades above, and append newly planned configs as
        // we go so two models sharing one GGUF repo never emit duplicate `Added` items.
        let mut latest_cfgs = st.db.read(db_ro::list_configs).await?;
        for m in &target_models {
            if m.source_spec.starts_with("file://") {
                continue;
            }
            let candidates = match artifacts::resolve_model_artifacts(
                &st.cfg,
                &m.id,
                &m.source_spec,
                &["best".to_string()],
            )
            .await
            {
                Ok(c) => c,
                Err(e) => {
                    warn!(model_id = %m.id, error = %e, "failed to list new quants");
                    items.push(UpdateItem {
                        model_id: m.id.clone(),
                        hf_repo: m.source_spec.clone(),
                        quant: "*".to_string(),
                        kind: UpdateItemKind::Error,
                        old_commit: None,
                        new_commit: None,
                        configs_affected: 0,
                        runs_archived: 0,
                        deferred: false,
                        detail: Some(format!("new-quants lookup failed: {e}")),
                    });
                    continue;
                }
            };

            let planned =
                plan_new_quant_configs(m, &latest_cfgs, &candidates, &hw_profile, &st.cfg, &now);
            for (art, rec) in planned {
                let mode = if rec.runtime_params.hybrid_offload {
                    "hybrid"
                } else {
                    "full-GPU"
                };
                let ctx_k = rec.context_size / 1024;
                let detail = format!("{} @ {}K {mode}", rec.device.as_str(), ctx_k);
                let new_commit = Some(short(&art.hf_commit_sha).to_string());
                let hf_repo = art.hf_repo.clone();
                let quant = art.quantization.clone();
                latest_cfgs.push(rec.clone());
                if !req.dry_run {
                    st.db.upsert_artifact(art).await?;
                    st.db.upsert_config(rec).await?;
                    if m.status == ModelStatus::Completed {
                        let _ = st
                            .db
                            .update_model_status(m.id.clone(), ModelStatus::Active, None)
                            .await;
                    }
                    any_added = true;
                }
                items.push(UpdateItem {
                    model_id: m.id.clone(),
                    hf_repo,
                    quant,
                    kind: UpdateItemKind::Added,
                    old_commit: None,
                    new_commit,
                    configs_affected: 1,
                    runs_archived: 0,
                    deferred: false,
                    detail: Some(detail),
                });
            }
        }
        if any_added {
            st.schedule_notify.notify_waiters();
        }
    }

    Ok(UpdateModelsResponse {
        dry_run: req.dry_run,
        models_checked: target_models.len(),
        items,
    })
}

fn short(sha: &str) -> &str {
    &sha[..sha.len().min(8)]
}

#[cfg(test)]
mod tests {
    use super::*;
    use ms_core::types::{ArtifactFormat, ArtifactRecord, DeviceInfo, GgufMeta, RuntimeParams};
    use std::collections::HashMap;

    fn art(commit: &str, files: &[&str]) -> ArtifactRecord {
        ArtifactRecord {
            id: ms_core::types::compute_artifact_id("org/m-GGUF", commit, files[0]),
            model_id: "org/m-GGUF".into(),
            hf_repo: "org/m-GGUF".into(),
            hf_commit_sha: commit.into(),
            filename: files[0].into(),
            shard_files: if files.len() > 1 {
                files.iter().map(|f| f.to_string()).collect()
            } else {
                vec![]
            },
            format: ArtifactFormat::Gguf,
            quantization: "Q8_0".into(),
            size_bytes: 30,
            gguf_meta: Some(GgufMeta {
                sampling: Some(ms_core::model_settings::Sampling {
                    temperature: Some(1.0),
                    ..Default::default()
                }),
                ..Default::default()
            }),
            local_path: Some("/cache/x/m-00001-of-00002.gguf".into()),
            sha256: Some("a".repeat(64)),
            fetched_at: Some("2026-12-11T14:19:30Z".into()),
        }
    }

    fn revision(commit: &str, files: &[(&str, char, u64)]) -> HfRevision {
        let siblings: Vec<serde_json::Value> = files
            .iter()
            .map(|(f, c, size)| {
                serde_json::json!({
                    "rfilename": f,
                    "size": size,
                    "lfs": {"sha256": c.to_string().repeat(64), "size": size, "pointerSize": 136}
                })
            })
            .chain([serde_json::json!({"rfilename": "README.md", "size": 100})])
            .collect();
        serde_json::from_value(serde_json::json!({"sha": commit, "siblings": siblings})).unwrap()
    }

    fn pinned(files: &[(&str, char)]) -> HashMap<String, String> {
        files
            .iter()
            .map(|(f, c)| (f.to_string(), c.to_string().repeat(64)))
            .collect()
    }

    fn mk_runtime(hybrid: bool) -> RuntimeParams {
        RuntimeParams {
            ngl: if hybrid { 0 } else { 999 },
            kv_cache_type: "q8_0".into(),
            flash_attn: true,
            threads: Some(8),
            temperature: 1.0,
            top_p: 0.95,
            seed: 42,
            hybrid_offload: hybrid,
        }
    }

    fn mk_model(id: &str, status: ModelStatus) -> ModelRecord {
        ModelRecord {
            id: id.into(),
            display_name: id.rsplit('/').next().unwrap_or(id).into(),
            source_spec: id.into(),
            priority: 100,
            status,
            error_message: None,
            added_at: "2026-12-10T00:00:00Z".into(),
        }
    }

    const S1: &str = "m-Q8_0-00001-of-00002.gguf";
    const S2: &str = "m-Q8_0-00002-of-00002.gguf";

    #[test]
    fn same_files_at_a_newer_commit_are_current() {
        let a = art("old", &[S1, S2]);
        let up = revision("new", &[(S1, 'a', 10), (S2, 'b', 20)]);
        assert!(matches!(
            compare(&a, &pinned(&[(S1, 'a'), (S2, 'b')]), &up),
            Freshness::Current
        ));
    }

    #[test]
    fn a_changed_shard_means_a_new_artifact_at_the_new_commit() {
        let a = art("old", &[S1, S2]);
        let up = revision("new", &[(S1, 'c', 12), (S2, 'b', 20)]);
        let Freshness::Changed(new) = compare(&a, &pinned(&[(S1, 'a'), (S2, 'b')]), &up) else {
            panic!("expected Changed");
        };
        assert_eq!(
            new.id,
            ms_core::types::compute_artifact_id("org/m-GGUF", "new", S1)
        );
        assert_ne!(new.id, a.id);
        assert_eq!(new.hf_commit_sha, "new");
        assert_eq!(new.sha256, Some("c".repeat(64)));
        assert_eq!(new.size_bytes, 32);
        assert_eq!((new.local_path, new.fetched_at), (None, None));
        assert!(new.gguf_meta.as_ref().is_none_or(|m| m.sampling.is_none()));
        assert_eq!(
            (new.model_id, new.quantization, new.shard_files),
            (a.model_id, a.quantization, a.shard_files)
        );
    }

    #[test]
    fn a_file_gone_upstream_is_reported_not_upgraded() {
        let a = art("old", &[S1, S2]);
        let up = revision("new", &[(S1, 'a', 10)]);
        assert!(
            matches!(compare(&a, &pinned(&[(S1, 'a'), (S2, 'b')]), &up), Freshness::Gone(f) if f == vec![S2.to_string()])
        );
    }

    #[test]
    fn single_file_artifacts_compare_their_one_file() {
        let a = art("old", &["m-Q4_K_M.gguf"]);
        let up = revision("new", &[("m-Q4_K_M.gguf", 'd', 7)]);
        assert!(matches!(
            compare(&a, &pinned(&[("m-Q4_K_M.gguf", 'a')]), &up),
            Freshness::Changed(_)
        ));
    }

    #[test]
    fn only_the_known_pinned_hashes_are_compared() {
        let a = art("old", &[S1, S2]);
        let up = revision("new", &[(S1, 'a', 10), (S2, 'z', 20)]);
        assert!(matches!(
            compare(&a, &pinned(&[(S1, 'a')]), &up),
            Freshness::Current
        ));
        let up = revision("new", &[(S1, 'c', 10), (S2, 'b', 20)]);
        assert!(matches!(
            compare(&a, &pinned(&[(S1, 'a')]), &up),
            Freshness::Changed(_)
        ));
        assert!(matches!(
            compare(&a, &HashMap::new(), &up),
            Freshness::Changed(_)
        ));
    }

    #[test]
    fn select_target_models_respects_default_all_named_and_ambiguity() {
        let models = vec![
            mk_model(
                "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF",
                ModelStatus::Active,
            ),
            mk_model("unsloth/Qwen4-35B-A3B-GGUF", ModelStatus::Completed),
            mk_model("google/gemma-4-26B-A4B-it", ModelStatus::Paused),
            mk_model("dropped/model", ModelStatus::Dropped),
        ];

        // Default: active + completed only (paused skipped).
        let got = select_target_models(&models, &UpdateModelsRequest::default()).unwrap();
        assert_eq!(got.len(), 2);
        assert!(got.iter().all(|m| m.status != ModelStatus::Paused));

        // --all: includes paused, excludes dropped.
        let got = select_target_models(
            &models,
            &UpdateModelsRequest {
                all: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(got.len(), 3);

        // Named paused model is matched explicitly.
        let got = select_target_models(
            &models,
            &UpdateModelsRequest {
                model: Some("gemma".into()),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].id, "google/gemma-4-26B-A4B-it");

        // Ambiguous substring returns UpdateTargetError.
        let err = select_target_models(
            &models,
            &UpdateModelsRequest {
                model: Some("qwen4".into()),
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(err.is::<UpdateTargetError>());

        // Unknown model returns UpdateTargetError.
        let err = select_target_models(
            &models,
            &UpdateModelsRequest {
                model: Some("nonexistent".into()),
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(err.is::<UpdateTargetError>());
    }

    #[tokio::test]
    async fn apply_artifact_freshness_handles_dry_run_immediate_and_deferred_active() {
        let dir = tempfile::tempdir().unwrap();
        let st = crate::state::tests::test_state(dir.path());
        let old = art("220263cd0000", &["m-Q8_0.gguf"]);
        let mut new = old.clone();
        new.id = "art-new".into();
        new.hf_commit_sha = "dbc6fe050000".into();
        new.local_path = None;
        new.fetched_at = None;

        let hw = st.hw_profile.read().await.clone();
        st.db.upsert_hw_profile(hw.clone()).await.unwrap();
        st.db
            .upsert_model(mk_model(&old.model_id, ModelStatus::Completed))
            .await
            .unwrap();
        st.db.upsert_artifact(old.clone()).await.unwrap();
        let cfg_rec = ConfigRecord {
            id: "cfg-1".into(),
            hardware_profile_id: hw.id,
            model_id: old.model_id.clone(),
            artifact_id: old.id.clone(),
            device: HardwareTarget::GpuNvidia,
            backend: "llama.cpp".into(),
            backend_image_digest: "img".into(),
            context_size: 262_144,
            runtime_params: mk_runtime(false),
            chat_template_hash: None,
            exec_mode: ExecMode::Staged,
            stage: 3,
            status: ConfigStatus::Completed,
            skip_or_fail_reason: None,
            priority: 100,
            created_at: "2026-12-10T00:00:00Z".into(),
            updated_at: "2026-12-10T00:00:00Z".into(),
            model_display_name: None,
            quantization: Some("Q8_0".into()),
        };
        st.db.upsert_config(cfg_rec).await.unwrap();

        // 1. Dry-run reports the planned change without modifying DB or queuing.
        let dry = apply_artifact_freshness(
            &st,
            &old,
            Freshness::Changed(Box::new(new.clone())),
            1,
            5,
            true,
        )
        .await
        .unwrap();
        assert_eq!(dry.kind, UpdateItemKind::Updated);
        assert_eq!(dry.configs_affected, 1);
        assert_eq!(dry.runs_archived, 5);
        assert!(!dry.deferred);
        assert!(st.take_pending_updates().is_empty());
        let unchanged = st
            .db
            .read(db_ro::list_configs)
            .await
            .unwrap()
            .pop()
            .unwrap();
        assert_eq!(unchanged.artifact_id, old.id);

        // 2. When the artifact is currently active on GPU, upgrade is deferred to pending_updates.
        *st.active_artifact_id.write().await = Some(old.id.clone());
        let def = apply_artifact_freshness(
            &st,
            &old,
            Freshness::Changed(Box::new(new.clone())),
            1,
            5,
            false,
        )
        .await
        .unwrap();
        assert_eq!(def.kind, UpdateItemKind::Updated);
        assert!(def.deferred);
        let pending = st.take_pending_updates();
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].new_artifact.id, "art-new");

        // 3. When idle, upgrade applies immediately in DB.
        *st.active_artifact_id.write().await = None;
        let now_item = apply_artifact_freshness(
            &st,
            &old,
            Freshness::Changed(Box::new(new.clone())),
            1,
            0,
            false,
        )
        .await
        .unwrap();
        assert_eq!(now_item.kind, UpdateItemKind::Updated);
        assert!(!now_item.deferred);
        assert_eq!(now_item.configs_affected, 1);
        let updated = st
            .db
            .read(db_ro::list_configs)
            .await
            .unwrap()
            .pop()
            .unwrap();
        assert_eq!(updated.artifact_id, "art-new");
        assert_eq!(updated.status, ConfigStatus::Queued);
        assert_eq!(updated.stage, 1);
    }

    #[test]
    fn plan_new_quant_configs_discovers_full_vram_quant_alongside_hybrid_q8() {
        let gib = 1024_u64 * 1024 * 1024;
        let hw = HardwareProfile {
            id: "hw-1".into(),
            hostname: "host".into(),
            detected_at: "2026-12-10T00:00:00Z".into(),
            cpu_model: "CPU".into(),
            cpu_cores: 16,
            ram_bytes: 64 * gib,
            rapl_readable: false,
            docker_root_dir: None,
            docker_root_free_bytes: None,
            docker_root_on_root_fs: false,
            data_root_free_bytes: None,
            devices: vec![DeviceInfo {
                target: HardwareTarget::GpuNvidia,
                name: "RTX 5090".into(),
                memory_bytes: 32 * gib,
                available: true,
                backends: vec!["llama.cpp".into()],
                device_path: None,
                render_gid: None,
                driver_version: None,
                note: None,
            }],
        };
        let cfg = MsConfig::default();
        let model = mk_model(
            "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF",
            ModelStatus::Active,
        );
        let existing = vec![ConfigRecord {
            id: "existing-q8".into(),
            hardware_profile_id: "hw-1".into(),
            model_id: model.id.clone(),
            artifact_id: "art-q8".into(),
            device: HardwareTarget::GpuNvidia,
            backend: "llama.cpp".into(),
            backend_image_digest: cfg.llama_cuda_image.clone(),
            context_size: 262_144,
            runtime_params: mk_runtime(true),
            chat_template_hash: None,
            exec_mode: ExecMode::Staged,
            stage: 1,
            status: ConfigStatus::Queued,
            skip_or_fail_reason: None,
            priority: 500,
            created_at: "2026-12-10T00:00:00Z".into(),
            updated_at: "2026-12-10T00:00:00Z".into(),
            model_display_name: None,
            quantization: Some("Q8_0".into()),
        }];

        let mk_cand = |q: &str, size_gib: u64| ArtifactRecord {
            id: format!("art-{q}"),
            model_id: model.id.clone(),
            hf_repo: model.id.clone(),
            hf_commit_sha: "dbc6fe05".into(),
            filename: format!("Qwen4-{q}.gguf"),
            shard_files: vec![],
            format: ArtifactFormat::Gguf,
            quantization: q.into(),
            size_bytes: size_gib * gib,
            gguf_meta: Some(GgufMeta {
                n_layers: Some(40),
                kv_layers: Some(10),
                n_kv_heads: Some(4),
                head_dim: Some(256),
                context_length: Some(262_144),
                ..Default::default()
            }),
            local_path: None,
            sha256: None,
            fetched_at: None,
        };
        let candidates = vec![
            mk_cand("Q8_0", 56),      // hybrid (already present)
            mk_cand("AD-Q4_K_M", 36), // hybrid (too large for 32G VRAM)
            mk_cand("AD-IQ3_S", 25),  // full-GPU VRAM fit!
            mk_cand("AD-IQ2_XS", 21), // smaller full-GPU fit (lower precision)
        ];

        let planned = plan_new_quant_configs(
            &model,
            &existing,
            &candidates,
            &hw,
            &cfg,
            "2026-12-14T00:00:00Z",
        );
        assert_eq!(planned.len(), 1);
        assert_eq!(planned[0].0.quantization, "AD-IQ3_S");
        assert!(!planned[0].1.runtime_params.hybrid_offload);
        assert_eq!(planned[0].1.status, ConfigStatus::Queued);

        // Idempotent once the newly planned config is present (and prevents duplicates across
        // sibling models sharing one GGUF repo).
        let mut after = existing;
        after.push(planned[0].1.clone());
        let again = plan_new_quant_configs(
            &model,
            &after,
            &candidates,
            &hw,
            &cfg,
            "2026-12-14T00:00:00Z",
        );
        assert!(again.is_empty());
    }
}
