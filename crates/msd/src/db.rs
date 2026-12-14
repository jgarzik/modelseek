use anyhow::{Context, Result};
use chrono::Utc;
use ms_core::db_ro;
use ms_core::types::{
    ArtifactRecord, ConfigRecord, ConfigStatus, HardwareProfile, LlmRequestRecord, ModelRecord,
    ModelStatus, RunRecord, TaskRecord,
};
use rusqlite::{Connection, OptionalExtension, params};
use std::path::{Path, PathBuf};
use tokio::sync::{mpsc, oneshot};

/// Where a config goes back to when its runs are superseded (see [`Db::supersede_runs`]).
#[derive(Debug, Clone, PartialEq)]
pub struct Reopen {
    pub config_id: String,
    pub model_id: String,
    pub status: ConfigStatus,
    pub stage: u32,
}

type WriteJob = Box<dyn FnOnce(&mut Connection) -> Result<()> + Send + 'static>;

/// Result of [`Db::upgrade_artifact`]: which configs switched to the new artifact and how many
/// run rows were archived into `superseded_runs`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct UpgradeOutcome {
    pub config_ids: Vec<String>,
    pub runs_archived: usize,
}

#[derive(Clone)]
pub struct Db {
    path: PathBuf,
    writer_tx: mpsc::Sender<WriteJob>,
}

/// Move one run and its LLM request records into `superseded_runs` (as JSON) and delete them.
/// Returns false if there is no such run.
fn upsert_artifact_conn(conn: &Connection, art: &ArtifactRecord) -> Result<()> {
    let shards = serde_json::to_string(&art.shard_files)?;
    let meta = art
        .gguf_meta
        .as_ref()
        .map(serde_json::to_string)
        .transpose()?;
    conn.execute(
        "INSERT INTO model_artifacts (
            id, model_id, hf_repo, hf_commit_sha, filename, shard_files_json,
            format, quantization, size_bytes, gguf_meta_json, local_path, sha256, fetched_at
         ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)
         ON CONFLICT(id) DO UPDATE SET
            gguf_meta_json = COALESCE(excluded.gguf_meta_json, model_artifacts.gguf_meta_json),
            local_path = COALESCE(excluded.local_path, model_artifacts.local_path),
            sha256 = COALESCE(excluded.sha256, model_artifacts.sha256),
            fetched_at = COALESCE(excluded.fetched_at, model_artifacts.fetched_at)",
        params![
            art.id,
            art.model_id,
            art.hf_repo,
            art.hf_commit_sha,
            art.filename,
            shards,
            art.format.as_str(),
            art.quantization,
            art.size_bytes as i64,
            meta,
            art.local_path,
            art.sha256,
            art.fetched_at,
        ],
    )?;
    Ok(())
}

fn upsert_config_conn(conn: &Connection, cfg: &ConfigRecord) -> Result<()> {
    let rp_json = serde_json::to_string(&cfg.runtime_params)?;
    conn.execute(
        "INSERT INTO configs (
            id, hardware_profile_id, model_id, artifact_id, device, backend,
            backend_image_digest, context_size, runtime_params_json, chat_template_hash,
            exec_mode, stage, status, skip_or_fail_reason, priority, created_at, updated_at
         ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17)
         ON CONFLICT(id) DO UPDATE SET
            status = CASE
                WHEN configs.status IN ('dropped', 'error') THEN excluded.status
                ELSE configs.status
            END,
            skip_or_fail_reason = CASE
                WHEN configs.status IN ('dropped', 'error') THEN excluded.skip_or_fail_reason
                ELSE configs.skip_or_fail_reason
            END,
            priority = MAX(configs.priority, excluded.priority),
            updated_at = excluded.updated_at",
        params![
            &cfg.id,
            &cfg.hardware_profile_id,
            &cfg.model_id,
            &cfg.artifact_id,
            cfg.device.as_str(),
            &cfg.backend,
            &cfg.backend_image_digest,
            cfg.context_size as i64,
            rp_json,
            &cfg.chat_template_hash,
            cfg.exec_mode.as_str(),
            cfg.stage as i64,
            cfg.status.as_str(),
            &cfg.skip_or_fail_reason,
            cfg.priority,
            &cfg.created_at,
            &cfg.updated_at,
        ],
    )?;
    Ok(())
}

fn archive_run(conn: &Connection, id: &str, reason: &str, now: &str) -> Result<bool> {
    let Some(run) = db_ro::get_run(conn, id)? else {
        return Ok(false);
    };
    let reqs = db_ro::list_llm_requests(conn, id)?;
    conn.execute(
        "INSERT INTO superseded_runs (run_id, config_id, task_id, repeat_idx,
             superseded_at, reason, run_json, llm_requests_json)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
        params![
            run.id,
            run.config_id,
            run.task_id,
            run.repeat_idx as i64,
            now,
            reason,
            serde_json::to_string(&run)?,
            serde_json::to_string(&reqs)?,
        ],
    )?;
    conn.execute("DELETE FROM llm_requests WHERE run_id = ?1", params![id])?;
    conn.execute("DELETE FROM runs WHERE id = ?1", params![id])?;
    Ok(true)
}

impl Db {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("creating db parent dir {}", parent.display()))?;
        }

        let mut conn = Connection::open(&path)
            .with_context(|| format!("opening sqlite db {}", path.display()))?;
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;
             PRAGMA foreign_keys = ON;
             PRAGMA busy_timeout = 5000;",
        )?;
        let report = ms_core::schema::migrate(&mut conn, Some(&path))
            .context("upgrading the modelseek database schema")?;
        if report.from != report.to {
            tracing::info!(
                from = report.from,
                to = report.to,
                backup = ?report.backup,
                "upgraded database schema"
            );
        }

        let (tx, mut rx) = mpsc::channel::<WriteJob>(256);
        std::thread::Builder::new()
            .name("msd-db-writer".into())
            .spawn(move || {
                while let Some(job) = rx.blocking_recv() {
                    let _ = job(&mut conn);
                }
                let _ = conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);");
            })
            .context("spawning msd-db-writer thread")?;

        Ok(Self {
            path,
            writer_tx: tx,
        })
    }

    pub async fn write<T, F>(&self, f: F) -> Result<T>
    where
        T: Send + 'static,
        F: FnOnce(&mut Connection) -> Result<T> + Send + 'static,
    {
        let (resp_tx, resp_rx) = oneshot::channel();
        let job: WriteJob = Box::new(move |conn| {
            let res = f(conn);
            let _ = resp_tx.send(res);
            Ok(())
        });
        self.writer_tx
            .send(job)
            .await
            .map_err(|_| anyhow::anyhow!("db writer channel closed"))?;
        resp_rx
            .await
            .map_err(|_| anyhow::anyhow!("db writer dropped response"))?
    }

    pub async fn read<T, F>(&self, f: F) -> Result<T>
    where
        T: Send + 'static,
        F: FnOnce(&Connection) -> Result<T> + Send + 'static,
    {
        let path = self.path.clone();
        tokio::task::spawn_blocking(move || {
            let conn = db_ro::open_readonly(&path)?;
            f(&conn)
        })
        .await
        .context("joining db read blocking task")?
    }

    pub async fn checkpoint_truncate(&self) -> Result<()> {
        self.write(|conn| {
            conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);")?;
            Ok(())
        })
        .await
    }

    /// Transition any runs left `running` and configs left `running`/`fetching` from a
    /// prior crashed daemon back to cleanly resumable state.
    pub async fn recover_crashed_state(&self) -> Result<(usize, usize)> {
        self.write(|conn| {
            let now = Utc::now().to_rfc3339();
            let runs_recovered = conn.execute(
                "UPDATE runs
                 SET status = 'interrupted', finished_at = COALESCE(finished_at, ?1)
                 WHERE status = 'running'",
                params![now],
            )?;
            let cfgs_recovered = conn.execute(
                "UPDATE configs
                 SET status = CASE
                        WHEN (SELECT status FROM models WHERE models.id = configs.model_id) = 'dropped' THEN 'dropped'
                        WHEN stage >= 3 THEN 'passed_l2'
                        WHEN stage = 2 THEN 'passed_l1'
                        ELSE 'queued'
                     END,
                     updated_at = ?1
                 WHERE status IN ('running', 'fetching')",
                params![now],
            )?;
            // Clean any stale failure/pruning reasons left behind on active, advanced, or
            // reopened configs (while keeping valid queued notices like upstream retests).
            conn.execute(
                "UPDATE configs
                 SET skip_or_fail_reason = NULL, updated_at = ?1
                 WHERE skip_or_fail_reason IS NOT NULL
                   AND (
                       status IN ('passed_l1', 'passed_l2', 'completed')
                       OR (status = 'queued' AND skip_or_fail_reason NOT LIKE 'weights changed upstream%')
                   )",
                params![now],
            )?;
            Ok((runs_recovered, cfgs_recovered))
        })
        .await
    }

    pub async fn upsert_hw_profile(&self, profile: HardwareProfile) -> Result<()> {
        self.write(move |conn| {
            let devices_json = serde_json::to_string(&profile.devices)?;
            conn.execute(
                "INSERT INTO hardware_profiles (
                    id, hostname, detected_at, cpu_model, cpu_cores, ram_bytes,
                    rapl_readable, docker_root_dir, docker_root_free_bytes,
                    docker_root_on_root_fs, data_root_free_bytes, devices_json
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)
                 ON CONFLICT(id) DO UPDATE SET
                    detected_at = excluded.detected_at,
                    rapl_readable = excluded.rapl_readable,
                    docker_root_dir = excluded.docker_root_dir,
                    docker_root_free_bytes = excluded.docker_root_free_bytes,
                    docker_root_on_root_fs = excluded.docker_root_on_root_fs,
                    data_root_free_bytes = excluded.data_root_free_bytes,
                    devices_json = excluded.devices_json",
                params![
                    profile.id,
                    profile.hostname,
                    profile.detected_at,
                    profile.cpu_model,
                    profile.cpu_cores as i64,
                    profile.ram_bytes as i64,
                    profile.rapl_readable as i64,
                    profile.docker_root_dir,
                    profile.docker_root_free_bytes.map(|v| v as i64),
                    profile.docker_root_on_root_fs as i64,
                    profile.data_root_free_bytes.map(|v| v as i64),
                    devices_json,
                ],
            )?;
            Ok(())
        })
        .await
    }

    pub async fn upsert_model(&self, model: ModelRecord) -> Result<()> {
        self.write(move |conn| {
            conn.execute(
                "INSERT INTO models (id, display_name, source_spec, priority, status, error_message, added_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
                 ON CONFLICT(id) DO UPDATE SET
                    source_spec = excluded.source_spec,
                    priority = MAX(models.priority, excluded.priority),
                    status = CASE
                        WHEN models.status IN ('dropped','error','completed') THEN excluded.status
                        ELSE models.status
                    END,
                    error_message = NULL",
                params![
                    model.id,
                    model.display_name,
                    model.source_spec,
                    model.priority,
                    model.status.as_str(),
                    model.error_message,
                    model.added_at,
                ],
            )?;
            Ok(())
        })
        .await
    }

    pub async fn update_model_status(
        &self,
        model_id: String,
        status: ModelStatus,
        error_message: Option<String>,
    ) -> Result<()> {
        self.write(move |conn| {
            conn.execute(
                "UPDATE models SET status = ?1, error_message = ?2 WHERE id = ?3",
                params![status.as_str(), error_message, model_id],
            )?;
            Ok(())
        })
        .await
    }

    pub async fn update_model_priority(&self, model_id: String, priority: i32) -> Result<()> {
        self.write(move |conn| {
            conn.execute(
                "UPDATE models SET priority = ?1 WHERE id = ?2",
                params![priority, model_id],
            )?;
            conn.execute(
                "UPDATE configs SET priority = ?1 WHERE model_id = ?2 AND status NOT IN ('completed','disqualified','pruned','skipped','dropped','error')",
                params![priority, model_id],
            )?;
            Ok(())
        })
        .await
    }

    pub async fn upsert_artifact(&self, art: ArtifactRecord) -> Result<()> {
        self.write(move |conn| upsert_artifact_conn(conn, &art))
            .await
    }

    /// Store an artifact's GGUF sampling defaults (only that: other columns may have changed
    /// since the record was read).
    pub async fn set_artifact_gguf_sampling(
        &self,
        artifact_id: String,
        sampling: ms_core::model_settings::Sampling,
    ) -> Result<()> {
        self.write(move |conn| {
            let tx = conn.transaction()?;
            let raw: Option<String> = tx
                .query_row(
                    "SELECT gguf_meta_json FROM model_artifacts WHERE id = ?1",
                    params![artifact_id],
                    |r| r.get(0),
                )
                .optional()?
                .flatten();
            let mut meta: ms_core::types::GgufMeta = raw
                .as_deref()
                .and_then(|j| serde_json::from_str(j).ok())
                .unwrap_or_default();
            meta.sampling = Some(sampling);
            tx.execute(
                "UPDATE model_artifacts SET gguf_meta_json = ?1 WHERE id = ?2",
                params![serde_json::to_string(&meta)?, artifact_id],
            )?;
            tx.commit()?;
            Ok(())
        })
        .await
    }

    /// Record that an artifact's files were just compared with Hugging Face.
    pub async fn set_artifact_upstream_checked(&self, artifact_id: String) -> Result<()> {
        self.write(move |conn| {
            conn.execute(
                "UPDATE model_artifacts SET upstream_checked_at = ?1 WHERE id = ?2",
                params![Utc::now().to_rfc3339(), artifact_id],
            )?;
            Ok(())
        })
        .await
    }

    /// Result of [`Db::upgrade_artifact`]: which configs switched to the new artifact and how many
    /// finished/in-flight run rows were archived into `superseded_runs`.
    /// The files of artifact `old_id` changed upstream: add `new` (pinned to the new commit,
    /// marked checked) and re-test every config that used the old files on the new ones. In
    /// one transaction, each such config (all but dropped and skipped ones — including errored
    /// configs whose upstream weights were replaced) has its runs archived with `reason`,
    /// switches to `new` and starts again at Stage 1: Queued, or still Paused if paused
    /// (resumed by the user). A Completed model becomes Active again.
    pub async fn upgrade_artifact(
        &self,
        old_id: String,
        new: ArtifactRecord,
        reason: String,
    ) -> Result<UpgradeOutcome> {
        self.write(move |conn| {
            let tx = conn.transaction()?;
            let now = Utc::now().to_rfc3339();
            upsert_artifact_conn(&tx, &new)?;
            tx.execute(
                "UPDATE model_artifacts SET upstream_checked_at = ?1 WHERE id = ?2",
                params![now, new.id],
            )?;
            let cfgs: Vec<ConfigRecord> = db_ro::list_configs(&tx)?
                .into_iter()
                .filter(|c| {
                    c.artifact_id == old_id
                        && !matches!(c.status, ConfigStatus::Dropped | ConfigStatus::Skipped)
                })
                .collect();
            let mut retested = Vec::new();
            let mut runs_archived = 0usize;
            for c in &cfgs {
                let run_ids: Vec<String> = tx
                    .prepare("SELECT id FROM runs WHERE config_id = ?1")?
                    .query_map(params![c.id], |r| r.get(0))?
                    .collect::<std::result::Result<_, _>>()?;
                for id in &run_ids {
                    archive_run(&tx, id, &reason, &now)?;
                    runs_archived += 1;
                }
                // A paused model's configs all come back paused (pause leaves finished
                // configs as they were), so they run only once the user resumes it.
                let model_paused = tx
                    .query_row(
                        "SELECT status FROM models WHERE id = ?1",
                        params![c.model_id],
                        |r| r.get::<_, String>(0),
                    )
                    .optional()?
                    .is_some_and(|s| s == ModelStatus::Paused.as_str());
                let status = if c.status == ConfigStatus::Paused || model_paused {
                    ConfigStatus::Paused
                } else {
                    ConfigStatus::Queued
                };
                // The template comes from the new file (a common reason for re-uploads).
                let template_hash = new
                    .gguf_meta
                    .as_ref()
                    .and_then(|m| m.chat_template_hash.clone())
                    .or_else(|| c.chat_template_hash.clone());
                tx.execute(
                    "UPDATE configs SET artifact_id = ?1, status = ?2, stage = 1,
                         skip_or_fail_reason = ?3, updated_at = ?4, chat_template_hash = ?5
                     WHERE id = ?6",
                    params![new.id, status.as_str(), reason, now, template_hash, c.id],
                )?;
                tx.execute(
                    "UPDATE models SET status = ?1, error_message = NULL
                     WHERE id = ?2 AND status = ?3",
                    params![
                        ModelStatus::Active.as_str(),
                        c.model_id,
                        ModelStatus::Completed.as_str()
                    ],
                )?;
                retested.push(c.id.clone());
            }
            tx.commit()?;
            Ok(UpgradeOutcome {
                config_ids: retested,
                runs_archived,
            })
        })
        .await
    }

    pub async fn set_artifact_local_path(
        &self,
        artifact_id: String,
        local_path: Option<String>,
        sha256: Option<String>,
        fetched_at: Option<String>,
    ) -> Result<()> {
        self.write(move |conn| {
            conn.execute(
                "UPDATE model_artifacts
                 SET local_path = ?1,
                     sha256 = COALESCE(?2, sha256),
                     fetched_at = COALESCE(?3, fetched_at)
                 WHERE id = ?4",
                params![local_path, sha256, fetched_at, artifact_id],
            )?;
            Ok(())
        })
        .await
    }

    pub async fn upsert_config(&self, cfg: ConfigRecord) -> Result<()> {
        self.write(move |conn| upsert_config_conn(conn, &cfg)).await
    }

    /// Add a config on a model's most precise quant (and its artifact) in one transaction,
    /// only if the model is still Active or Completed (not paused or dropped since the caller
    /// read it) and no config with that id exists. A Completed model becomes Active. Returns
    /// whether it was added.
    pub async fn add_precise_config(&self, art: ArtifactRecord, cfg: ConfigRecord) -> Result<bool> {
        self.write(move |conn| {
            let tx = conn.transaction()?;
            let status: Option<String> = tx
                .query_row(
                    "SELECT status FROM models WHERE id = ?1",
                    params![cfg.model_id],
                    |r| r.get(0),
                )
                .optional()?;
            let exists = tx
                .query_row(
                    "SELECT 1 FROM configs WHERE id = ?1",
                    params![cfg.id],
                    |_| Ok(()),
                )
                .optional()?
                .is_some();
            if exists || !matches!(status.as_deref(), Some("active" | "completed")) {
                return Ok(false);
            }
            upsert_artifact_conn(&tx, &art)?;
            upsert_config_conn(&tx, &cfg)?;
            tx.execute(
                "UPDATE models SET status = 'active' WHERE id = ?1 AND status = 'completed'",
                params![cfg.model_id],
            )?;
            tx.commit()?;
            Ok(true)
        })
        .await
    }

    /// Upgrade a config whose context was previously capped at 256K:
    /// - If `replace_if_unrun` is true and `old_id` is still `queued` with zero rows in `runs`,
    ///   replaces `old_id` with `new_cfg` (using the canonical config id for the new context).
    /// - Otherwise keeps `old_id` and its runs intact and queues `new_cfg` alongside it.
    ///
    /// Returns `Ok(Some(replaced))` if `new_cfg` was inserted (`replaced == true` when `old_id`
    /// was removed), or `Ok(None)` if skipped (already present, even dropped, or model held).
    pub async fn upgrade_config_context(
        &self,
        old_id: String,
        new_cfg: ConfigRecord,
        replace_if_unrun: bool,
    ) -> Result<Option<bool>> {
        self.write(move |conn| {
            let tx = conn.transaction()?;
            let model_status: Option<String> = tx
                .query_row(
                    "SELECT status FROM models WHERE id = ?1",
                    params![new_cfg.model_id],
                    |r| r.get(0),
                )
                .optional()?;
            if !matches!(model_status.as_deref(), Some("active" | "completed")) {
                return Ok(None);
            }
            let new_exists = tx
                .query_row(
                    "SELECT 1 FROM configs WHERE id = ?1",
                    params![new_cfg.id],
                    |_| Ok(()),
                )
                .optional()?
                .is_some();
            if new_exists {
                return Ok(None);
            }
            let old_status: Option<String> = tx
                .query_row(
                    "SELECT status FROM configs WHERE id = ?1",
                    params![old_id],
                    |r| r.get(0),
                )
                .optional()?;
            if !matches!(
                old_status.as_deref(),
                Some("queued" | "fetching" | "running" | "passed_l1" | "passed_l2" | "completed")
            ) {
                return Ok(None);
            }
            let run_count: i64 = tx.query_row(
                "SELECT COUNT(*) FROM runs WHERE config_id = ?1",
                params![old_id],
                |r| r.get(0),
            )?;
            let replaced =
                if replace_if_unrun && old_status.as_deref() == Some("queued") && run_count == 0 {
                    tx.execute(
                        "DELETE FROM configs WHERE id = ?1 AND status = 'queued'",
                        params![old_id],
                    )? > 0
                } else {
                    false
                };
            upsert_config_conn(&tx, &new_cfg)?;
            tx.execute(
                "UPDATE models SET status = 'active' WHERE id = ?1 AND status = 'completed'",
                params![new_cfg.model_id],
            )?;
            tx.commit()?;
            Ok(Some(replaced))
        })
        .await
    }

    /// Models still awaiting the one-time precise-quant check (see schema migration 5).
    pub async fn models_awaiting_precise_check(&self) -> Result<std::collections::HashSet<String>> {
        self.read(|conn| {
            let mut st = conn.prepare("SELECT id FROM models WHERE precise_checked = 0")?;
            let ids = st
                .query_map([], |r| r.get(0))?
                .collect::<rusqlite::Result<std::collections::HashSet<String>>>()?;
            Ok(ids)
        })
        .await
    }

    pub async fn set_model_precise_checked(&self, model_id: String) -> Result<()> {
        self.write(move |conn| {
            conn.execute(
                "UPDATE models SET precise_checked = 1 WHERE id = ?1",
                params![model_id],
            )?;
            Ok(())
        })
        .await
    }

    /// Mark a config `error` with `reason`, only if it is still Running (one statement: a pause
    /// or drop made meanwhile stands). Returns whether it was marked.
    pub async fn fail_config_if_running(&self, config_id: String, reason: String) -> Result<bool> {
        self.write(move |conn| {
            let n = conn.execute(
                "UPDATE configs SET status = 'error', skip_or_fail_reason = ?1, updated_at = ?2
                 WHERE id = ?3 AND status = 'running'",
                params![reason, Utc::now().to_rfc3339(), config_id],
            )?;
            Ok(n > 0)
        })
        .await
    }

    pub async fn update_config_status(
        &self,
        config_id: String,
        status: ConfigStatus,
        stage: Option<u32>,
        reason: Option<String>,
    ) -> Result<()> {
        self.write(move |conn| {
            let now = Utc::now().to_rfc3339();
            // Active, advancing, and completed statuses replace skip_or_fail_reason directly so
            // passing `None` clears any prior disqualification/pruning/error reason. Terminal or
            // paused statuses keep COALESCE so pausing/dropping without a reason preserves notes.
            let replace_reason = matches!(
                status,
                ConfigStatus::Queued
                    | ConfigStatus::Fetching
                    | ConfigStatus::Running
                    | ConfigStatus::PassedL1
                    | ConfigStatus::PassedL2
                    | ConfigStatus::Completed
            );
            match (stage, replace_reason) {
                (Some(st), true) => {
                    conn.execute(
                        "UPDATE configs
                         SET status = ?1, stage = ?2, skip_or_fail_reason = ?3, updated_at = ?4
                         WHERE id = ?5",
                        params![status.as_str(), st as i64, reason, now, config_id],
                    )?;
                }
                (Some(st), false) => {
                    conn.execute(
                        "UPDATE configs
                         SET status = ?1, stage = ?2, skip_or_fail_reason = COALESCE(?3, skip_or_fail_reason), updated_at = ?4
                         WHERE id = ?5",
                        params![status.as_str(), st as i64, reason, now, config_id],
                    )?;
                }
                (None, true) => {
                    conn.execute(
                        "UPDATE configs
                         SET status = ?1, skip_or_fail_reason = ?2, updated_at = ?3
                         WHERE id = ?4",
                        params![status.as_str(), reason, now, config_id],
                    )?;
                }
                (None, false) => {
                    conn.execute(
                        "UPDATE configs
                         SET status = ?1, skip_or_fail_reason = COALESCE(?2, skip_or_fail_reason), updated_at = ?3
                         WHERE id = ?4",
                        params![status.as_str(), reason, now, config_id],
                    )?;
                }
            }
            Ok(())
        })
        .await
    }

    /// Set a config's status (and stage, if given) only if its status is one of `from`.
    /// Returns whether it changed; a concurrent change (pause, drop) wins.
    pub async fn set_config_status_if(
        &self,
        config_id: String,
        from: Vec<ConfigStatus>,
        to: ConfigStatus,
        stage: Option<u32>,
    ) -> Result<bool> {
        self.write(move |conn| {
            let now = Utc::now().to_rfc3339();
            let clear_reason = matches!(
                to,
                ConfigStatus::Fetching
                    | ConfigStatus::Running
                    | ConfigStatus::PassedL1
                    | ConfigStatus::PassedL2
                    | ConfigStatus::Completed
            );
            let sql = if clear_reason {
                "UPDATE configs SET status = ?1, stage = COALESCE(?2, stage),
                     skip_or_fail_reason = NULL, updated_at = ?3
                 WHERE id = ?4 AND status = ?5"
            } else {
                "UPDATE configs SET status = ?1, stage = COALESCE(?2, stage), updated_at = ?3
                 WHERE id = ?4 AND status = ?5"
            };
            let mut n = 0;
            for f in from {
                n += conn.execute(
                    sql,
                    params![
                        to.as_str(),
                        stage.map(i64::from),
                        now,
                        config_id,
                        f.as_str()
                    ],
                )?;
                if n > 0 {
                    break;
                }
            }
            Ok(n > 0)
        })
        .await
    }

    /// Move a config from `from` (status, stage) to `to`, only if it is still at `from`.
    /// Returns whether it moved; a concurrent change (pause, drop) wins.
    pub async fn move_config_if(
        &self,
        config_id: String,
        from: (ConfigStatus, u32),
        to: (ConfigStatus, u32),
    ) -> Result<bool> {
        self.write(move |conn| {
            let clear_reason = matches!(
                to.0,
                ConfigStatus::Fetching
                    | ConfigStatus::Running
                    | ConfigStatus::PassedL1
                    | ConfigStatus::PassedL2
                    | ConfigStatus::Completed
            );
            let sql = if clear_reason {
                "UPDATE configs SET status = ?1, stage = ?2, skip_or_fail_reason = NULL, updated_at = ?3
                 WHERE id = ?4 AND status = ?5 AND stage = ?6"
            } else {
                "UPDATE configs SET status = ?1, stage = ?2, updated_at = ?3
                 WHERE id = ?4 AND status = ?5 AND stage = ?6"
            };
            let n = conn.execute(
                sql,
                params![
                    to.0.as_str(),
                    to.1 as i64,
                    Utc::now().to_rfc3339(),
                    config_id,
                    from.0.as_str(),
                    from.1 as i64
                ],
            )?;
            Ok(n > 0)
        })
        .await
    }

    pub async fn set_model_configs_status(
        &self,
        model_id: String,
        from_statuses: Vec<ConfigStatus>,
        to_status: ConfigStatus,
    ) -> Result<usize> {
        self.write(move |conn| {
            let now = Utc::now().to_rfc3339();
            let mut changed = 0;
            for fs in from_statuses {
                changed += conn.execute(
                    "UPDATE configs SET status = ?1, updated_at = ?2 WHERE model_id = ?3 AND status = ?4",
                    params![to_status.as_str(), now, model_id, fs.as_str()],
                )?;
            }
            Ok(changed)
        })
        .await
    }

    pub async fn upsert_task(&self, task: TaskRecord) -> Result<()> {
        self.write(move |conn| {
            conn.execute(
                "INSERT INTO tasks (id, suite_name, level, category, weight, timeout_secs, fixture_hash, fixture_path)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
                 ON CONFLICT(id) DO UPDATE SET
                    suite_name = excluded.suite_name,
                    level = excluded.level,
                    category = excluded.category,
                    weight = excluded.weight,
                    timeout_secs = excluded.timeout_secs,
                    fixture_hash = excluded.fixture_hash,
                    fixture_path = excluded.fixture_path",
                params![
                    task.id,
                    task.suite_name,
                    task.level.as_str(),
                    task.category,
                    task.weight as i64,
                    task.timeout_secs as i64,
                    task.fixture_hash,
                    task.fixture_path,
                ],
            )?;
            Ok(())
        })
        .await
    }

    /// Insert or update a run. A different run already in its (config, task, repeat) slot (a
    /// re-run after a cancel, interrupt or error) is archived in `superseded_runs` first, with
    /// its LLM request records: changing the slot's run id in place would orphan those rows
    /// (FOREIGN KEY constraint failed).
    pub async fn upsert_run(&self, run: RunRecord) -> Result<()> {
        self.write(move |conn| {
            let tx = conn.transaction()?;
            let previous: Option<String> = tx
                .query_row(
                    "SELECT id FROM runs WHERE config_id = ?1 AND task_id = ?2 AND repeat_idx = ?3",
                    params![run.config_id, run.task_id, run.repeat_idx as i64],
                    |r| r.get(0),
                )
                .optional()?;
            if let Some(prev) = previous.filter(|p| *p != run.id) {
                archive_run(
                    &tx,
                    &prev,
                    &format!("replaced by re-run {}", run.id),
                    &Utc::now().to_rfc3339(),
                )?;
            }
            tx.execute(
                "INSERT INTO runs (
                    id, config_id, task_id, repeat_idx, opencode_version, opencode_sha256,
                    status, started_at, finished_at, wall_secs, model_load_secs, npu_compile_secs,
                    ttft_p50_ms, prefill_tok_s, decode_tok_s, total_input_tokens, total_output_tokens,
                    total_reason_tokens, total_requests, total_tool_calls, valid_tool_calls,
                    malformed_tool_calls, failed_edits, repeated_cmd_loops, context_compactions,
                    peak_ram_gib, peak_vram_gib, peak_inf_rss_gib, swap_delta_bytes, energy_wh,
                    patch_apply_ok, compiled, fail_to_pass_ok, fail_to_pass_total,
                    pass_to_pass_ok, pass_to_pass_total, unrelated_files, passed,
                    inf_log_start_offset, inf_log_end_offset, logs_compressed,
                    artifact_bytes, artifact_dir, budget_policy, charged_secs,
                    settings_stamp, settings_json
                 ) VALUES (
                    ?1, ?2, ?3, ?4, ?5, ?6,
                    ?7, ?8, ?9, ?10, ?11, ?12,
                    ?13, ?14, ?15, ?16, ?17,
                    ?18, ?19, ?20, ?21,
                    ?22, ?23, ?24, ?25,
                    ?26, ?27, ?28, ?29, ?30,
                    ?31, ?32, ?33, ?34,
                    ?35, ?36, ?37, ?38,
                    ?39, ?40, ?41,
                    ?42, ?43, ?44, ?45, ?46, ?47
                 )
                 ON CONFLICT(config_id, task_id, repeat_idx) DO UPDATE SET
                    id = excluded.id,
                    status = excluded.status,
                    started_at = excluded.started_at,
                    finished_at = excluded.finished_at,
                    wall_secs = excluded.wall_secs,
                    model_load_secs = excluded.model_load_secs,
                    npu_compile_secs = excluded.npu_compile_secs,
                    ttft_p50_ms = excluded.ttft_p50_ms,
                    prefill_tok_s = excluded.prefill_tok_s,
                    decode_tok_s = excluded.decode_tok_s,
                    total_input_tokens = excluded.total_input_tokens,
                    total_output_tokens = excluded.total_output_tokens,
                    total_reason_tokens = excluded.total_reason_tokens,
                    total_requests = excluded.total_requests,
                    total_tool_calls = excluded.total_tool_calls,
                    valid_tool_calls = excluded.valid_tool_calls,
                    malformed_tool_calls = excluded.malformed_tool_calls,
                    failed_edits = excluded.failed_edits,
                    repeated_cmd_loops = excluded.repeated_cmd_loops,
                    context_compactions = excluded.context_compactions,
                    peak_ram_gib = excluded.peak_ram_gib,
                    peak_vram_gib = excluded.peak_vram_gib,
                    peak_inf_rss_gib = excluded.peak_inf_rss_gib,
                    swap_delta_bytes = excluded.swap_delta_bytes,
                    energy_wh = excluded.energy_wh,
                    patch_apply_ok = excluded.patch_apply_ok,
                    compiled = excluded.compiled,
                    fail_to_pass_ok = excluded.fail_to_pass_ok,
                    fail_to_pass_total = excluded.fail_to_pass_total,
                    pass_to_pass_ok = excluded.pass_to_pass_ok,
                    pass_to_pass_total = excluded.pass_to_pass_total,
                    unrelated_files = excluded.unrelated_files,
                    passed = excluded.passed,
                    inf_log_start_offset = excluded.inf_log_start_offset,
                    inf_log_end_offset = excluded.inf_log_end_offset,
                    logs_compressed = excluded.logs_compressed,
                    artifact_bytes = excluded.artifact_bytes,
                    artifact_dir = excluded.artifact_dir,
                    budget_policy = excluded.budget_policy,
                    charged_secs = excluded.charged_secs,
                    settings_stamp = excluded.settings_stamp,
                    settings_json = excluded.settings_json",
                params![
                    run.id,
                    run.config_id,
                    run.task_id,
                    run.repeat_idx as i64,
                    run.opencode_version,
                    run.opencode_sha256,
                    run.status.as_str(),
                    run.started_at,
                    run.finished_at,
                    run.wall_secs,
                    run.model_load_secs,
                    run.npu_compile_secs,
                    run.ttft_p50_ms,
                    run.prefill_tok_s,
                    run.decode_tok_s,
                    run.total_input_tokens.map(|v| v as i64),
                    run.total_output_tokens.map(|v| v as i64),
                    run.total_reason_tokens.map(|v| v as i64),
                    run.total_requests.map(|v| v as i64),
                    run.total_tool_calls.map(|v| v as i64),
                    run.valid_tool_calls.map(|v| v as i64),
                    run.malformed_tool_calls.map(|v| v as i64),
                    run.failed_edits.map(|v| v as i64),
                    run.repeated_cmd_loops.map(|v| v as i64),
                    run.context_compactions.map(|v| v as i64),
                    run.peak_ram_gib,
                    run.peak_vram_gib,
                    run.peak_inf_rss_gib,
                    run.swap_delta_bytes,
                    run.energy_wh,
                    run.patch_apply_ok.map(|b| b as i64),
                    run.compiled.map(|b| b as i64),
                    run.fail_to_pass_ok.map(|v| v as i64),
                    run.fail_to_pass_total.map(|v| v as i64),
                    run.pass_to_pass_ok.map(|v| v as i64),
                    run.pass_to_pass_total.map(|v| v as i64),
                    run.unrelated_files.map(|v| v as i64),
                    run.passed.map(|b| b as i64),
                    run.inf_log_start_offset.map(|v| v as i64),
                    run.inf_log_end_offset.map(|v| v as i64),
                    run.logs_compressed as i64,
                    run.artifact_bytes.map(|v| v as i64),
                    run.artifact_dir,
                    run.budget_policy,
                    run.charged_secs,
                    run.settings_stamp,
                    run.settings_json,
                ],
            )?;
            tx.commit()?;
            Ok(())
        })
        .await
    }

    pub async fn mark_run_compressed(&self, run_id: String, artifact_bytes: u64) -> Result<()> {
        self.write(move |conn| {
            conn.execute(
                "UPDATE runs SET logs_compressed = 1, artifact_bytes = ?1 WHERE id = ?2",
                params![artifact_bytes as i64, run_id],
            )?;
            Ok(())
        })
        .await
    }

    /// Move runs into `superseded_runs` (with their LLM request records, as JSON) so their
    /// tasks count as not run and are scheduled again, and re-open the config (`reopen`, if
    /// any run moved) with its model set Active. One transaction, so a crash can't leave runs
    /// archived but their config closed; unknown ids are skipped. Returns how many runs moved.
    pub async fn supersede_runs(
        &self,
        run_ids: Vec<String>,
        reason: String,
        reopen: Option<Reopen>,
    ) -> Result<usize> {
        self.write(move |conn| {
            let tx = conn.transaction()?;
            let now = Utc::now().to_rfc3339();
            let mut moved = 0;
            for id in &run_ids {
                if archive_run(&tx, id, &reason, &now)? {
                    moved += 1;
                }
            }
            if moved > 0
                && let Some(ro) = &reopen
            {
                tx.execute(
                    "UPDATE configs
                     SET status = ?1, stage = ?2, skip_or_fail_reason = NULL, updated_at = ?3
                     WHERE id = ?4",
                    params![ro.status.as_str(), ro.stage as i64, now, ro.config_id],
                )?;
                tx.execute(
                    "UPDATE models SET status = ?1, error_message = NULL WHERE id = ?2",
                    params![ModelStatus::Active.as_str(), ro.model_id],
                )?;
            }
            tx.commit()?;
            Ok(moved)
        })
        .await
    }

    pub async fn insert_llm_request(&self, req: LlmRequestRecord) -> Result<()> {
        self.write(move |conn| {
            conn.execute(
                "INSERT INTO llm_requests (
                    run_id, seq_idx, started_at_ms, ttft_ms, duration_ms, http_status,
                    prompt_tokens, completion_tokens, reasoning_tokens, prefill_tok_s,
                    decode_tok_s, tool_calls_count, malformed_tool_call
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)",
                params![
                    req.run_id,
                    req.seq_idx as i64,
                    req.started_at_ms,
                    req.ttft_ms,
                    req.duration_ms,
                    req.http_status.map(|v| v as i64),
                    req.prompt_tokens.map(|v| v as i64),
                    req.completion_tokens.map(|v| v as i64),
                    req.reasoning_tokens.map(|v| v as i64),
                    req.prefill_tok_s,
                    req.decode_tok_s,
                    req.tool_calls_count.map(|v| v as i64),
                    req.malformed_tool_call as i64,
                ],
            )?;
            Ok(())
        })
        .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ms_core::ipc::RunsQuery;
    use ms_core::types::{
        ArtifactFormat, ExecMode, HardwareTarget, RunStatus, RuntimeParams, TaskLevel,
    };

    /// Hardware profile, model m1, artifact a1, config c1 (running) and task A01.
    async fn seed_c1(db: &Db) {
        let hw = HardwareProfile {
            id: "hw-test".into(),
            hostname: "workstation".into(),
            detected_at: Utc::now().to_rfc3339(),
            cpu_model: "Generic 24-Core x86_64 CPU".into(),
            cpu_cores: 24,
            ram_bytes: 64 * 1024 * 1024 * 1024,
            rapl_readable: false,
            docker_root_dir: Some("/var/lib/docker".into()),
            docker_root_free_bytes: Some(800 * 1024 * 1024 * 1024),
            docker_root_on_root_fs: false,
            data_root_free_bytes: Some(800 * 1024 * 1024 * 1024),
            devices: vec![],
        };
        db.upsert_hw_profile(hw).await.unwrap();

        db.upsert_model(ModelRecord {
            id: "m1".into(),
            display_name: "Qwen3".into(),
            source_spec: "Qwen/Qwen3".into(),
            priority: 100,
            status: ModelStatus::Active,
            error_message: None,
            added_at: Utc::now().to_rfc3339(),
        })
        .await
        .unwrap();

        db.upsert_artifact(ArtifactRecord {
            id: "a1".into(),
            model_id: "m1".into(),
            hf_repo: "unsloth/Qwen3".into(),
            hf_commit_sha: "abc".into(),
            filename: "qwen.gguf".into(),
            shard_files: vec![],
            format: ArtifactFormat::Gguf,
            quantization: "Q4_K_M".into(),
            size_bytes: 18_000_000_000,
            gguf_meta: None,
            local_path: None,
            sha256: None,
            fetched_at: None,
        })
        .await
        .unwrap();

        db.upsert_config(ConfigRecord {
            id: "c1".into(),
            hardware_profile_id: "hw-test".into(),
            model_id: "m1".into(),
            artifact_id: "a1".into(),
            device: HardwareTarget::GpuNvidia,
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
            stage: 1,
            status: ConfigStatus::Running,
            skip_or_fail_reason: None,
            priority: 100,
            created_at: Utc::now().to_rfc3339(),
            updated_at: Utc::now().to_rfc3339(),
            model_display_name: None,
            quantization: None,
        })
        .await
        .unwrap();

        db.upsert_task(TaskRecord {
            id: "A01".into(),
            suite_name: "l1-agent".into(),
            level: TaskLevel::L1,
            category: "agent".into(),
            weight: 1,
            timeout_secs: 300,
            fixture_hash: "h".into(),
            fixture_path: "/tmp/a01".into(),
        })
        .await
        .unwrap();
    }

    fn test_run(id: &str, status: RunStatus) -> RunRecord {
        RunRecord {
            id: id.into(),
            config_id: "c1".into(),
            task_id: "A01".into(),
            repeat_idx: 0,
            opencode_version: "2.4.3".into(),
            opencode_sha256: "sha".into(),
            status,
            started_at: Some(Utc::now().to_rfc3339()),
            finished_at: None,
            wall_secs: None,
            model_load_secs: None,
            npu_compile_secs: None,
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

    #[tokio::test]
    async fn superseded_runs_are_archived_and_can_run_again() {
        let dir = tempfile::tempdir().unwrap();
        let db = Db::open(dir.path().join("modelseek.db")).unwrap();
        seed_c1(&db).await;
        let mut old = test_run("r-old", RunStatus::Timeout);
        old.passed = Some(false);
        db.upsert_run(old).await.unwrap();
        db.insert_llm_request(LlmRequestRecord {
            id: 0,
            run_id: "r-old".into(),
            seq_idx: 0,
            started_at_ms: 0,
            ttft_ms: None,
            duration_ms: Some(1.0),
            http_status: Some(200),
            prompt_tokens: Some(10),
            completion_tokens: Some(5),
            reasoning_tokens: None,
            prefill_tok_s: None,
            decode_tok_s: None,
            tool_calls_count: None,
            malformed_tool_call: false,
        })
        .await
        .unwrap();

        let n = db
            .supersede_runs(
                vec!["r-old".into()],
                "timeout under the old wall clock".into(),
                Some(Reopen {
                    config_id: "c1".into(),
                    model_id: "m1".into(),
                    status: ConfigStatus::PassedL1,
                    stage: 2,
                }),
            )
            .await
            .unwrap();
        assert_eq!(n, 1);
        // The config is re-opened in the same transaction as the archive.
        let (c1, m1) = db
            .read(|conn| {
                Ok((
                    db_ro::get_config(conn, "c1")?.unwrap(),
                    db_ro::list_models(conn)?
                        .into_iter()
                        .find(|m| m.id == "m1")
                        .unwrap(),
                ))
            })
            .await
            .unwrap();
        assert_eq!((c1.status, c1.stage), (ConfigStatus::PassedL1, 2));
        assert_eq!(m1.status, ModelStatus::Active);
        let (runs, reqs, archived): (Vec<RunRecord>, Vec<LlmRequestRecord>, (String, String, String)) = db
            .read(|conn| {
                Ok((
                    db_ro::list_runs(conn, &RunsQuery { model_id: None, config_id: None, status: None, level: None, limit: None })?,
                    db_ro::list_llm_requests(conn, "r-old")?,
                    conn.query_row(
                        "SELECT reason, run_json, llm_requests_json FROM superseded_runs WHERE run_id = 'r-old'",
                        [],
                        |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
                    )?,
                ))
            })
            .await
            .unwrap();
        assert!(runs.is_empty(), "the task counts as not run again");
        assert!(reqs.is_empty());
        assert_eq!(archived.0, "timeout under the old wall clock");
        let kept: RunRecord = serde_json::from_str(&archived.1).unwrap();
        assert_eq!(kept.status, RunStatus::Timeout);
        assert!(
            archived.2.contains("\"completion_tokens\":5"),
            "{}",
            archived.2
        );

        // The re-run takes the same (config, task, repeat) slot.
        let mut rerun = test_run("r-new", RunStatus::Completed);
        rerun.budget_policy = Some("normalized-v1".into());
        rerun.charged_secs = Some(12.5);
        db.upsert_run(rerun).await.unwrap();
        let runs = db
            .read(|conn| {
                db_ro::list_runs(
                    conn,
                    &RunsQuery {
                        model_id: None,
                        config_id: None,
                        status: None,
                        level: None,
                        limit: None,
                    },
                )
            })
            .await
            .unwrap();
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].budget_policy.as_deref(), Some("normalized-v1"));
        assert_eq!(runs[0].charged_secs, Some(12.5));
        // Unknown ids are ignored, and with nothing moved the config is left as it is.
        assert_eq!(
            db.supersede_runs(
                vec!["nope".into()],
                "x".into(),
                Some(Reopen {
                    config_id: "c1".into(),
                    model_id: "m1".into(),
                    status: ConfigStatus::Queued,
                    stage: 1,
                }),
            )
            .await
            .unwrap(),
            0
        );
        let c1 = db
            .read(|conn| Ok(db_ro::get_config(conn, "c1")?.unwrap()))
            .await
            .unwrap();
        assert_eq!((c1.status, c1.stage), (ConfigStatus::PassedL1, 2));
    }

    #[tokio::test]
    async fn rerun_of_a_slot_with_llm_requests_keeps_the_old_run() {
        // A run cancelled mid-task (daemon restart) leaves LLM request rows; the re-run of
        // the same (config, task, repeat) slot gets a new run id. That upsert used to change
        // the row's id under those rows: FOREIGN KEY constraint failed, in a loop.
        let dir = tempfile::tempdir().unwrap();
        let db = Db::open(dir.path().join("modelseek.db")).unwrap();
        seed_c1(&db).await;
        db.upsert_run(test_run("r-cancelled", RunStatus::Cancelled))
            .await
            .unwrap();
        db.insert_llm_request(LlmRequestRecord {
            id: 0,
            run_id: "r-cancelled".into(),
            seq_idx: 0,
            started_at_ms: 0,
            ttft_ms: None,
            duration_ms: Some(10.0),
            http_status: Some(200),
            prompt_tokens: None,
            completion_tokens: Some(7),
            reasoning_tokens: None,
            prefill_tok_s: None,
            decode_tok_s: None,
            tool_calls_count: None,
            malformed_tool_call: false,
        })
        .await
        .unwrap();

        db.upsert_run(test_run("r-again", RunStatus::Running))
            .await
            .unwrap();
        // Later updates of the same run don't archive anything.
        db.upsert_run(test_run("r-again", RunStatus::Completed))
            .await
            .unwrap();

        let (runs, archived): (Vec<RunRecord>, Vec<(String, String)>) = db
            .read(|conn| {
                let mut st = conn.prepare(
                    "SELECT run_id, llm_requests_json FROM superseded_runs ORDER BY run_id",
                )?;
                let archived = st
                    .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
                    .collect::<rusqlite::Result<Vec<_>>>()?;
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
                    archived,
                ))
            })
            .await
            .unwrap();
        assert_eq!(runs.len(), 1);
        assert_eq!(
            (runs[0].id.as_str(), runs[0].status),
            ("r-again", RunStatus::Completed)
        );
        assert_eq!(archived.len(), 1, "{archived:?}");
        assert_eq!(archived[0].0, "r-cancelled");
        assert!(archived[0].1.contains("\"completion_tokens\":7"));
    }

    #[tokio::test]
    async fn wal_read_write_and_crash_recovery() {
        let dir = tempfile::tempdir().unwrap();
        let db = Db::open(dir.path().join("modelseek.db")).unwrap();

        seed_c1(&db).await;

        db.upsert_run(test_run("r1", RunStatus::Running))
            .await
            .unwrap();

        // Simulate daemon restart recovery
        let (rec_runs, rec_cfgs) = db.recover_crashed_state().await.unwrap();
        assert_eq!(rec_runs, 1);
        assert_eq!(rec_cfgs, 1);

        let runs = db
            .read(|conn| {
                db_ro::list_runs(
                    conn,
                    &RunsQuery {
                        model_id: None,
                        config_id: None,
                        status: None,
                        level: None,
                        limit: None,
                    },
                )
            })
            .await
            .unwrap();
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].status, RunStatus::Interrupted);

        let cfgs = db.read(db_ro::list_configs).await.unwrap();
        assert_eq!(cfgs[0].status, ConfigStatus::Queued);
        assert_eq!(cfgs[0].quantization.as_deref(), Some("Q4_K_M"));

        // Bug #3 repro: re-enqueuing a previously dropped/error config must transition it back to Queued
        db.update_config_status(
            "c1".into(),
            ConfigStatus::Dropped,
            None,
            Some("user dropped".into()),
        )
        .await
        .unwrap();
        let mut requeued = cfgs[0].clone();
        requeued.status = ConfigStatus::Queued;
        requeued.skip_or_fail_reason = None;
        db.upsert_config(requeued).await.unwrap();
        let after = db
            .read(|c| db_ro::get_config(c, "c1"))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            after.status,
            ConfigStatus::Queued,
            "re-added dropped config must re-queue"
        );
    }

    #[tokio::test]
    async fn stale_failure_reasons_are_cleared_on_reopen_advance_and_startup() {
        let dir = tempfile::tempdir().unwrap();
        let db = Db::open(dir.path().join("modelseek.db")).unwrap();
        seed_c1(&db).await;

        // 1. Disqualified config reopened by supersede_runs must lose its old L1 failure reason.
        db.upsert_run(test_run("r1", RunStatus::Completed))
            .await
            .unwrap();
        db.update_config_status(
            "c1".into(),
            ConfigStatus::Disqualified,
            Some(1),
            Some("disqualified: L1 pass rate 87.5% < 95.0%".into()),
        )
        .await
        .unwrap();
        db.supersede_runs(
            vec!["r1".into()],
            "settings changed".into(),
            Some(Reopen {
                config_id: "c1".into(),
                model_id: "m1".into(),
                status: ConfigStatus::Queued,
                stage: 1,
            }),
        )
        .await
        .unwrap();
        let c1 = db
            .read(|c| db_ro::get_config(c, "c1"))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(c1.status, ConfigStatus::Queued);
        assert_eq!(
            c1.skip_or_fail_reason, None,
            "supersede_runs must clear stale failure reason"
        );

        // 2. Advancing via update_config_status(..., None) must clear any stale reason.
        db.update_config_status(
            "c1".into(),
            ConfigStatus::Disqualified,
            Some(1),
            Some("disqualified: L1 fail-fast (2 failures)".into()),
        )
        .await
        .unwrap();
        db.update_config_status("c1".into(), ConfigStatus::PassedL1, Some(2), None)
            .await
            .unwrap();
        let c1 = db
            .read(|c| db_ro::get_config(c, "c1"))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(c1.status, ConfigStatus::PassedL1);
        assert_eq!(
            c1.skip_or_fail_reason, None,
            "advancing to PassedL1 must clear stale failure reason"
        );

        // 3. Starting work via set_config_status_if clears an upstream-retest notice once Running.
        db.update_config_status(
            "c1".into(),
            ConfigStatus::Queued,
            Some(1),
            Some("weights changed upstream (aaa -> bbb); re-testing from L1".into()),
        )
        .await
        .unwrap();
        // Startup recovery keeps a valid queued upstream-retest notice intact...
        db.recover_crashed_state().await.unwrap();
        let c1 = db
            .read(|c| db_ro::get_config(c, "c1"))
            .await
            .unwrap()
            .unwrap();
        assert!(
            c1.skip_or_fail_reason
                .as_deref()
                .is_some_and(|r| r.contains("weights changed upstream")),
            "valid queued retest notice must survive startup: {:?}",
            c1.skip_or_fail_reason
        );
        // ...and clears it once the config starts fetching/running.
        let moved = db
            .set_config_status_if(
                "c1".into(),
                vec![ConfigStatus::Queued],
                ConfigStatus::Running,
                None,
            )
            .await
            .unwrap();
        assert!(moved);
        let c1 = db
            .read(|c| db_ro::get_config(c, "c1"))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(c1.skip_or_fail_reason, None);

        // 4. Startup recovery cleans already-stale rows left by earlier versions of msd.
        db.write(|conn| {
            conn.execute(
                "UPDATE configs SET status = 'passed_l2', stage = 3,
                 skip_or_fail_reason = 'disqualified: L1 pass rate 87.5% < 95.0%'
                 WHERE id = 'c1'",
                [],
            )?;
            Ok(())
        })
        .await
        .unwrap();
        db.recover_crashed_state().await.unwrap();
        let c1 = db
            .read(|c| db_ro::get_config(c, "c1"))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(c1.skip_or_fail_reason, None);

        db.write(|conn| {
            conn.execute(
                "UPDATE configs SET status = 'queued', stage = 1,
                 skip_or_fail_reason = 'disqualified: L1 pass rate 87.5% < 95.0%'
                 WHERE id = 'c1'",
                [],
            )?;
            Ok(())
        })
        .await
        .unwrap();
        db.recover_crashed_state().await.unwrap();
        let c1 = db
            .read(|c| db_ro::get_config(c, "c1"))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(c1.skip_or_fail_reason, None);
    }
}
