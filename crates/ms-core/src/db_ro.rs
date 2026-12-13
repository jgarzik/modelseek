use crate::ipc::{QueueCounts, RunsQuery};
use crate::types::{
    ArtifactFormat, ArtifactRecord, ConfigRecord, ConfigStatus, ExecMode, GgufMeta,
    HardwareProfile, HardwareTarget, LlmRequestRecord, ModelRecord, ModelStatus, RunRecord,
    RunStatus, RuntimeParams, TaskLevel, TaskRecord,
};
use anyhow::{Context, Result};
use rusqlite::{Connection, OpenFlags, OptionalExtension, params};
use std::collections::HashMap;
use std::path::Path;
use std::str::FromStr;

pub const SCHEMA_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS hardware_profiles (
    id                      TEXT PRIMARY KEY,
    hostname                TEXT NOT NULL,
    detected_at             TEXT NOT NULL,
    cpu_model               TEXT NOT NULL,
    cpu_cores               INTEGER NOT NULL,
    ram_bytes               INTEGER NOT NULL,
    rapl_readable           INTEGER NOT NULL DEFAULT 0,
    docker_root_dir         TEXT,
    docker_root_free_bytes  INTEGER,
    docker_root_on_root_fs  INTEGER NOT NULL DEFAULT 0,
    data_root_free_bytes    INTEGER,
    devices_json            TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS models (
    id              TEXT PRIMARY KEY,
    display_name    TEXT NOT NULL,
    source_spec     TEXT NOT NULL,
    priority        INTEGER NOT NULL DEFAULT 100,
    status          TEXT NOT NULL,
    error_message   TEXT,
    added_at        TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS model_artifacts (
    id               TEXT PRIMARY KEY,
    model_id         TEXT NOT NULL REFERENCES models(id),
    hf_repo          TEXT NOT NULL,
    hf_commit_sha    TEXT NOT NULL,
    filename         TEXT NOT NULL,
    shard_files_json TEXT,
    format           TEXT NOT NULL,
    quantization     TEXT NOT NULL,
    size_bytes       INTEGER NOT NULL,
    gguf_meta_json   TEXT,
    local_path       TEXT,
    sha256           TEXT,
    fetched_at       TEXT
);

CREATE TABLE IF NOT EXISTS configs (
    id                   TEXT PRIMARY KEY,
    hardware_profile_id  TEXT NOT NULL REFERENCES hardware_profiles(id),
    model_id             TEXT NOT NULL REFERENCES models(id),
    artifact_id          TEXT NOT NULL REFERENCES model_artifacts(id),
    device               TEXT NOT NULL,
    backend              TEXT NOT NULL,
    backend_image_digest TEXT NOT NULL,
    context_size         INTEGER NOT NULL,
    runtime_params_json  TEXT NOT NULL,
    chat_template_hash   TEXT,
    exec_mode            TEXT NOT NULL DEFAULT 'staged',
    stage                INTEGER NOT NULL DEFAULT 0,
    status               TEXT NOT NULL,
    skip_or_fail_reason  TEXT,
    priority             INTEGER NOT NULL DEFAULT 100,
    created_at           TEXT NOT NULL,
    updated_at           TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tasks (
    id              TEXT PRIMARY KEY,
    suite_name      TEXT NOT NULL,
    level           TEXT NOT NULL,
    category        TEXT NOT NULL,
    weight          INTEGER NOT NULL,
    timeout_secs    INTEGER NOT NULL,
    fixture_hash    TEXT NOT NULL,
    fixture_path    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    id                   TEXT PRIMARY KEY,
    config_id            TEXT NOT NULL REFERENCES configs(id),
    task_id              TEXT NOT NULL REFERENCES tasks(id),
    repeat_idx           INTEGER NOT NULL,
    opencode_version     TEXT NOT NULL,
    opencode_sha256      TEXT NOT NULL,
    status               TEXT NOT NULL,
    started_at           TEXT,
    finished_at          TEXT,
    wall_secs            REAL,
    model_load_secs      REAL,
    npu_compile_secs     REAL,
    ttft_p50_ms          REAL,
    prefill_tok_s        REAL,
    decode_tok_s         REAL,
    total_input_tokens   INTEGER,
    total_output_tokens  INTEGER,
    total_reason_tokens  INTEGER,
    total_requests       INTEGER,
    total_tool_calls     INTEGER,
    valid_tool_calls     INTEGER,
    malformed_tool_calls INTEGER,
    failed_edits         INTEGER,
    repeated_cmd_loops   INTEGER,
    context_compactions  INTEGER,
    peak_ram_gib         REAL,
    peak_vram_gib        REAL,
    peak_inf_rss_gib     REAL,
    swap_delta_bytes     INTEGER,
    energy_wh            REAL,
    patch_apply_ok       INTEGER,
    compiled             INTEGER,
    fail_to_pass_ok      INTEGER,
    fail_to_pass_total   INTEGER,
    pass_to_pass_ok      INTEGER,
    pass_to_pass_total   INTEGER,
    unrelated_files      INTEGER,
    passed               INTEGER,
    inf_log_start_offset INTEGER,
    inf_log_end_offset   INTEGER,
    logs_compressed      INTEGER NOT NULL DEFAULT 0,
    artifact_bytes       INTEGER,
    artifact_dir         TEXT,
    UNIQUE(config_id, task_id, repeat_idx)
);

CREATE TABLE IF NOT EXISTS llm_requests (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id              TEXT NOT NULL REFERENCES runs(id),
    seq_idx             INTEGER NOT NULL,
    started_at_ms       INTEGER NOT NULL,
    ttft_ms             REAL,
    duration_ms         REAL,
    http_status         INTEGER,
    prompt_tokens       INTEGER,
    completion_tokens   INTEGER,
    reasoning_tokens    INTEGER,
    prefill_tok_s       REAL,
    decode_tok_s        REAL,
    tool_calls_count    INTEGER,
    malformed_tool_call INTEGER NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_configs_sched ON configs(status, stage, priority DESC, created_at);
CREATE INDEX IF NOT EXISTS idx_runs_config_status ON runs(config_id, status);
CREATE INDEX IF NOT EXISTS idx_llm_requests_run ON llm_requests(run_id, seq_idx);
"#;

pub fn open_readonly(db_path: &Path) -> Result<Connection> {
    let conn = Connection::open_with_flags(
        db_path,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )
    .with_context(|| format!("opening sqlite readonly {}", db_path.display()))?;
    conn.execute_batch("PRAGMA query_only = ON; PRAGMA busy_timeout = 5000;")?;
    crate::schema::check_readable(&conn)?;
    Ok(conn)
}

pub fn get_latest_hw_profile(conn: &Connection) -> Result<Option<HardwareProfile>> {
    conn.query_row(
        "SELECT id, hostname, detected_at, cpu_model, cpu_cores, ram_bytes, rapl_readable,
                docker_root_dir, docker_root_free_bytes, docker_root_on_root_fs,
                data_root_free_bytes, devices_json
         FROM hardware_profiles
         ORDER BY detected_at DESC
         LIMIT 1",
        [],
        |row| {
            let devices_json: String = row.get(11)?;
            let devices = serde_json::from_str(&devices_json).unwrap_or_default();
            Ok(HardwareProfile {
                id: row.get(0)?,
                hostname: row.get(1)?,
                detected_at: row.get(2)?,
                cpu_model: row.get(3)?,
                cpu_cores: row.get::<_, i64>(4)? as u32,
                ram_bytes: row.get::<_, i64>(5)? as u64,
                rapl_readable: row.get::<_, i64>(6)? != 0,
                docker_root_dir: row.get(7)?,
                docker_root_free_bytes: row.get::<_, Option<i64>>(8)?.map(|v| v as u64),
                docker_root_on_root_fs: row.get::<_, i64>(9)? != 0,
                data_root_free_bytes: row.get::<_, Option<i64>>(10)?.map(|v| v as u64),
                devices,
            })
        },
    )
    .optional()
    .map_err(Into::into)
}

pub fn list_models(conn: &Connection) -> Result<Vec<ModelRecord>> {
    let mut stmt = conn.prepare(
        "SELECT id, display_name, source_spec, priority, status, error_message, added_at
         FROM models
         ORDER BY priority DESC, added_at ASC",
    )?;
    let rows = stmt.query_map([], |row| {
        let status_s: String = row.get(4)?;
        let status = ModelStatus::from_str(&status_s).unwrap_or(ModelStatus::Error);
        Ok(ModelRecord {
            id: row.get(0)?,
            display_name: row.get(1)?,
            source_spec: row.get(2)?,
            priority: row.get(3)?,
            status,
            error_message: row.get(5)?,
            added_at: row.get(6)?,
        })
    })?;
    let mut out = Vec::new();
    for r in rows {
        out.push(r?);
    }
    Ok(out)
}

pub fn list_artifacts(conn: &Connection) -> Result<Vec<ArtifactRecord>> {
    let mut stmt = conn.prepare(
        "SELECT id, model_id, hf_repo, hf_commit_sha, filename, shard_files_json,
                format, quantization, size_bytes, gguf_meta_json, local_path, sha256, fetched_at
         FROM model_artifacts",
    )?;
    let rows = stmt.query_map([], map_artifact_row)?;
    let mut out = Vec::new();
    for r in rows {
        out.push(r?);
    }
    Ok(out)
}

/// When each artifact's files were last compared with Hugging Face (None: never).
pub fn artifacts_upstream_checked(conn: &Connection) -> Result<HashMap<String, Option<String>>> {
    let mut stmt = conn.prepare("SELECT id, upstream_checked_at FROM model_artifacts")?;
    let rows = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get(1)?)))?;
    Ok(rows.collect::<std::result::Result<_, _>>()?)
}

pub fn get_artifact(conn: &Connection, artifact_id: &str) -> Result<Option<ArtifactRecord>> {
    conn.query_row(
        "SELECT id, model_id, hf_repo, hf_commit_sha, filename, shard_files_json,
                format, quantization, size_bytes, gguf_meta_json, local_path, sha256, fetched_at
         FROM model_artifacts WHERE id = ?1",
        params![artifact_id],
        map_artifact_row,
    )
    .optional()
    .map_err(Into::into)
}

fn map_artifact_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<ArtifactRecord> {
    let shards_s: Option<String> = row.get(5)?;
    let shard_files: Vec<String> = shards_s
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default();
    let fmt_s: String = row.get(6)?;
    let format = ArtifactFormat::from_str(&fmt_s).unwrap_or(ArtifactFormat::Gguf);
    let meta_s: Option<String> = row.get(9)?;
    let gguf_meta: Option<GgufMeta> = meta_s.and_then(|s| serde_json::from_str(&s).ok());
    Ok(ArtifactRecord {
        id: row.get(0)?,
        model_id: row.get(1)?,
        hf_repo: row.get(2)?,
        hf_commit_sha: row.get(3)?,
        filename: row.get(4)?,
        shard_files,
        format,
        quantization: row.get(7)?,
        size_bytes: row.get::<_, i64>(8)? as u64,
        gguf_meta,
        local_path: row.get(10)?,
        sha256: row.get(11)?,
        fetched_at: row.get(12)?,
    })
}

pub fn list_configs(conn: &Connection) -> Result<Vec<ConfigRecord>> {
    let mut stmt = conn.prepare(
        "SELECT c.id, c.hardware_profile_id, c.model_id, c.artifact_id, c.device,
                c.backend, c.backend_image_digest, c.context_size, c.runtime_params_json,
                c.chat_template_hash, c.exec_mode, c.stage, c.status, c.skip_or_fail_reason,
                c.priority, c.created_at, c.updated_at, m.display_name, a.quantization
         FROM configs c
         LEFT JOIN models m ON m.id = c.model_id
         LEFT JOIN model_artifacts a ON a.id = c.artifact_id
         ORDER BY c.priority DESC, c.stage ASC, c.created_at ASC",
    )?;
    let rows = stmt.query_map([], map_config_row)?;
    let mut out = Vec::new();
    for r in rows {
        out.push(r?);
    }
    Ok(out)
}

pub fn get_config(conn: &Connection, config_id: &str) -> Result<Option<ConfigRecord>> {
    conn.query_row(
        "SELECT c.id, c.hardware_profile_id, c.model_id, c.artifact_id, c.device,
                c.backend, c.backend_image_digest, c.context_size, c.runtime_params_json,
                c.chat_template_hash, c.exec_mode, c.stage, c.status, c.skip_or_fail_reason,
                c.priority, c.created_at, c.updated_at, m.display_name, a.quantization
         FROM configs c
         LEFT JOIN models m ON m.id = c.model_id
         LEFT JOIN model_artifacts a ON a.id = c.artifact_id
         WHERE c.id = ?1",
        params![config_id],
        map_config_row,
    )
    .optional()
    .map_err(Into::into)
}

fn map_config_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<ConfigRecord> {
    let dev_s: String = row.get(4)?;
    let device = HardwareTarget::from_str(&dev_s).unwrap_or(HardwareTarget::Cpu);
    let rp_s: String = row.get(8)?;
    let runtime_params: RuntimeParams = serde_json::from_str(&rp_s).unwrap_or(RuntimeParams {
        kv_cache_type: "q8_0".into(),
        flash_attn: true,
        threads: None,
        ngl: 0,
        hybrid_offload: false,
        temperature: 0.2,
        top_p: 0.95,
        seed: 42,
    });
    let em_s: String = row.get(10)?;
    let exec_mode = ExecMode::from_str(&em_s).unwrap_or(ExecMode::Staged);
    let st_s: String = row.get(12)?;
    let status = ConfigStatus::from_str(&st_s).unwrap_or(ConfigStatus::Error);
    Ok(ConfigRecord {
        id: row.get(0)?,
        hardware_profile_id: row.get(1)?,
        model_id: row.get(2)?,
        artifact_id: row.get(3)?,
        device,
        backend: row.get(5)?,
        backend_image_digest: row.get(6)?,
        context_size: row.get::<_, i64>(7)? as u32,
        runtime_params,
        chat_template_hash: row.get(9)?,
        exec_mode,
        stage: row.get::<_, i64>(11)? as u32,
        status,
        skip_or_fail_reason: row.get(13)?,
        priority: row.get(14)?,
        created_at: row.get(15)?,
        updated_at: row.get(16)?,
        model_display_name: row.get(17)?,
        quantization: row.get(18)?,
    })
}

pub fn list_tasks(conn: &Connection) -> Result<Vec<TaskRecord>> {
    let mut stmt = conn.prepare(
        "SELECT id, suite_name, level, category, weight, timeout_secs, fixture_hash, fixture_path
         FROM tasks
         ORDER BY level ASC, id ASC",
    )?;
    let rows = stmt.query_map([], |row| {
        let lvl_s: String = row.get(2)?;
        let level = TaskLevel::from_str(&lvl_s).unwrap_or(TaskLevel::L1);
        Ok(TaskRecord {
            id: row.get(0)?,
            suite_name: row.get(1)?,
            level,
            category: row.get(3)?,
            weight: row.get::<_, i64>(4)? as u32,
            timeout_secs: row.get::<_, i64>(5)? as u64,
            fixture_hash: row.get(6)?,
            fixture_path: row.get(7)?,
        })
    })?;
    let mut out = Vec::new();
    for r in rows {
        out.push(r?);
    }
    Ok(out)
}

pub fn get_task(conn: &Connection, task_id: &str) -> Result<Option<TaskRecord>> {
    conn.query_row(
        "SELECT id, suite_name, level, category, weight, timeout_secs, fixture_hash, fixture_path
         FROM tasks WHERE id = ?1",
        params![task_id],
        |row| {
            let lvl_s: String = row.get(2)?;
            let level = TaskLevel::from_str(&lvl_s).unwrap_or(TaskLevel::L1);
            Ok(TaskRecord {
                id: row.get(0)?,
                suite_name: row.get(1)?,
                level,
                category: row.get(3)?,
                weight: row.get::<_, i64>(4)? as u32,
                timeout_secs: row.get::<_, i64>(5)? as u64,
                fixture_hash: row.get(6)?,
                fixture_path: row.get(7)?,
            })
        },
    )
    .optional()
    .map_err(Into::into)
}

pub fn list_runs(conn: &Connection, q: &RunsQuery) -> Result<Vec<RunRecord>> {
    let mut sql = String::from(
        "SELECT r.id, r.config_id, r.task_id, r.repeat_idx, r.opencode_version, r.opencode_sha256,
                r.status, r.started_at, r.finished_at, r.wall_secs, r.model_load_secs, r.npu_compile_secs,
                r.ttft_p50_ms, r.prefill_tok_s, r.decode_tok_s, r.total_input_tokens, r.total_output_tokens,
                r.total_reason_tokens, r.total_requests, r.total_tool_calls, r.valid_tool_calls,
                r.malformed_tool_calls, r.failed_edits, r.repeated_cmd_loops, r.context_compactions,
                r.peak_ram_gib, r.peak_vram_gib, r.peak_inf_rss_gib, r.swap_delta_bytes, r.energy_wh,
                r.patch_apply_ok, r.compiled, r.fail_to_pass_ok, r.fail_to_pass_total,
                r.pass_to_pass_ok, r.pass_to_pass_total, r.unrelated_files, r.passed,
                r.inf_log_start_offset, r.inf_log_end_offset, r.logs_compressed,
                r.artifact_bytes, r.artifact_dir, r.budget_policy, r.charged_secs,
                r.settings_stamp, r.settings_json
         FROM runs r
         LEFT JOIN configs c ON c.id = r.config_id
         LEFT JOIN tasks t ON t.id = r.task_id
         WHERE 1=1",
    );
    let mut binds: Vec<rusqlite::types::Value> = Vec::new();

    if let Some(ref cid) = q.config_id {
        sql.push_str(" AND r.config_id = ?");
        binds.push(cid.clone().into());
    }
    if let Some(ref mid) = q.model_id {
        sql.push_str(" AND c.model_id LIKE ?");
        binds.push(format!("%{mid}%").into());
    }
    if let Some(ref st) = q.status {
        if st == "failed" {
            sql.push_str(
                " AND (r.passed = 0 OR (r.passed IS NULL AND r.status IN ('timeout','loop_abort','turn_limit','error')))",
            );
        } else {
            sql.push_str(" AND r.status = ?");
            binds.push(st.clone().into());
        }
    }
    if let Some(lvl) = q.level {
        sql.push_str(" AND t.level = ?");
        binds.push(lvl.as_str().to_string().into());
    }
    sql.push_str(" ORDER BY COALESCE(r.started_at, '') DESC, r.id DESC");
    if let Some(limit) = q.limit {
        sql.push_str(&format!(" LIMIT {limit}"));
    }

    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt.query_map(rusqlite::params_from_iter(binds), map_run_row)?;
    let mut out = Vec::new();
    for r in rows {
        out.push(r?);
    }
    Ok(out)
}

pub fn get_run(conn: &Connection, run_id: &str) -> Result<Option<RunRecord>> {
    conn.query_row(
        "SELECT id, config_id, task_id, repeat_idx, opencode_version, opencode_sha256,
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
         FROM runs WHERE id = ?1",
        params![run_id],
        map_run_row,
    )
    .optional()
    .map_err(Into::into)
}

fn map_run_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<RunRecord> {
    let status_s: String = row.get(6)?;
    let status = RunStatus::from_str(&status_s).unwrap_or(RunStatus::Error);
    let opt_u64 = |i: usize| -> rusqlite::Result<Option<u64>> {
        Ok(row.get::<_, Option<i64>>(i)?.map(|v| v.max(0) as u64))
    };
    let opt_u32 = |i: usize| -> rusqlite::Result<Option<u32>> {
        Ok(row.get::<_, Option<i64>>(i)?.map(|v| v.max(0) as u32))
    };
    let opt_bool = |i: usize| -> rusqlite::Result<Option<bool>> {
        Ok(row.get::<_, Option<i64>>(i)?.map(|v| v != 0))
    };
    Ok(RunRecord {
        id: row.get(0)?,
        config_id: row.get(1)?,
        task_id: row.get(2)?,
        repeat_idx: row.get::<_, i64>(3)? as u32,
        opencode_version: row.get(4)?,
        opencode_sha256: row.get(5)?,
        status,
        started_at: row.get(7)?,
        finished_at: row.get(8)?,
        wall_secs: row.get(9)?,
        model_load_secs: row.get(10)?,
        npu_compile_secs: row.get(11)?,
        ttft_p50_ms: row.get(12)?,
        prefill_tok_s: row.get(13)?,
        decode_tok_s: row.get(14)?,
        total_input_tokens: opt_u64(15)?,
        total_output_tokens: opt_u64(16)?,
        total_reason_tokens: opt_u64(17)?,
        total_requests: opt_u64(18)?,
        total_tool_calls: opt_u64(19)?,
        valid_tool_calls: opt_u64(20)?,
        malformed_tool_calls: opt_u64(21)?,
        failed_edits: opt_u64(22)?,
        repeated_cmd_loops: opt_u64(23)?,
        context_compactions: opt_u64(24)?,
        peak_ram_gib: row.get(25)?,
        peak_vram_gib: row.get(26)?,
        peak_inf_rss_gib: row.get(27)?,
        swap_delta_bytes: row.get(28)?,
        energy_wh: row.get(29)?,
        patch_apply_ok: opt_bool(30)?,
        compiled: opt_bool(31)?,
        fail_to_pass_ok: opt_u32(32)?,
        fail_to_pass_total: opt_u32(33)?,
        pass_to_pass_ok: opt_u32(34)?,
        pass_to_pass_total: opt_u32(35)?,
        unrelated_files: opt_u32(36)?,
        passed: opt_bool(37)?,
        inf_log_start_offset: opt_u64(38)?,
        inf_log_end_offset: opt_u64(39)?,
        logs_compressed: row.get::<_, i64>(40)? != 0,
        artifact_bytes: opt_u64(41)?,
        artifact_dir: row.get(42)?,
        budget_policy: row.get(43)?,
        charged_secs: row.get(44)?,
        settings_stamp: row.get(45)?,
        settings_json: row.get(46)?,
    })
}

pub fn list_llm_requests(conn: &Connection, run_id: &str) -> Result<Vec<LlmRequestRecord>> {
    let mut stmt = conn.prepare(
        "SELECT id, run_id, seq_idx, started_at_ms, ttft_ms, duration_ms, http_status,
                prompt_tokens, completion_tokens, reasoning_tokens, prefill_tok_s, decode_tok_s,
                tool_calls_count, malformed_tool_call
         FROM llm_requests
         WHERE run_id = ?1
         ORDER BY seq_idx ASC",
    )?;
    let rows = stmt.query_map(params![run_id], |row| {
        Ok(LlmRequestRecord {
            id: row.get(0)?,
            run_id: row.get(1)?,
            seq_idx: row.get::<_, i64>(2)? as u32,
            started_at_ms: row.get(3)?,
            ttft_ms: row.get(4)?,
            duration_ms: row.get(5)?,
            http_status: row.get::<_, Option<i64>>(6)?.map(|v| v as u16),
            prompt_tokens: row.get::<_, Option<i64>>(7)?.map(|v| v.max(0) as u64),
            completion_tokens: row.get::<_, Option<i64>>(8)?.map(|v| v.max(0) as u64),
            reasoning_tokens: row.get::<_, Option<i64>>(9)?.map(|v| v.max(0) as u64),
            prefill_tok_s: row.get(10)?,
            decode_tok_s: row.get(11)?,
            tool_calls_count: row.get::<_, Option<i64>>(12)?.map(|v| v.max(0) as u32),
            malformed_tool_call: row.get::<_, i64>(13)? != 0,
        })
    })?;
    let mut out = Vec::new();
    for r in rows {
        out.push(r?);
    }
    Ok(out)
}

/// SQL condition limiting configs to `enabled` devices (empty = all). Device names come from
/// `HardwareTarget::as_str` (fixed identifiers), never from user text.
fn device_filter(enabled: &[HardwareTarget], negate: bool) -> String {
    if enabled.is_empty() {
        return if negate {
            " AND 0".into()
        } else {
            String::new()
        };
    }
    let list = enabled
        .iter()
        .map(|d| format!("'{}'", d.as_str()))
        .collect::<Vec<_>>()
        .join(",");
    format!(
        " AND device {}IN ({list})",
        if negate { "NOT " } else { "" }
    )
}

/// Queue counts for the devices msd may use (`enabled`, empty = all). Unfinished configs on
/// other devices are reported separately, so "nothing queued" means nothing runnable here.
pub fn queue_counts(conn: &Connection, enabled: &[HardwareTarget]) -> Result<QueueCounts> {
    let count_sql = |sql: &str| -> Result<usize> {
        let c: i64 = conn.query_row(sql, [], |r| r.get(0))?;
        Ok(c.max(0) as usize)
    };
    let on = device_filter(enabled, false);
    let off = device_filter(enabled, true);
    Ok(QueueCounts {
        resolving_models: count_sql("SELECT COUNT(*) FROM models WHERE status = 'resolving'")?,
        queued_configs: count_sql(&format!(
            "SELECT COUNT(*) FROM configs WHERE status IN ('queued','passed_l1','passed_l2'){on}"
        ))?,
        active_configs: count_sql(&format!(
            "SELECT COUNT(*) FROM configs WHERE status IN ('fetching','running'){on}"
        ))?,
        completed_configs: count_sql("SELECT COUNT(*) FROM configs WHERE status = 'completed'")?,
        disqualified_configs: count_sql(
            "SELECT COUNT(*) FROM configs WHERE status = 'disqualified'",
        )?,
        pruned_configs: count_sql("SELECT COUNT(*) FROM configs WHERE status = 'pruned'")?,
        skipped_configs: count_sql("SELECT COUNT(*) FROM configs WHERE status = 'skipped'")?,
        total_runs_completed: count_sql(
            "SELECT COUNT(*) FROM runs WHERE status IN ('completed','timeout','loop_abort','turn_limit','error')",
        )?,
        disabled_device_configs: count_sql(&format!(
            "SELECT COUNT(*) FROM configs WHERE status IN \
             ('queued','passed_l1','passed_l2','fetching','running','paused'){off}"
        ))?,
    })
}

/// Unfinished configs on enabled devices (`enabled`, empty = all) that still need this
/// artifact. Configs on disabled devices never run, so they do not keep weights alive.
/// A config that finished its L3 screen (repeat 0 of every L3 task) and waits at Stage 3 for
/// the finals decision, which comes only after every other config's screen. It holds no claim
/// on its weights meanwhile: they may be reclaimed and are fetched again if it makes the finals.
const SCREENED_WAITING: &str = "status IN ('passed_l2', 'queued') AND stage = 3
    AND (SELECT COUNT(*) FROM tasks WHERE level = 'L3') > 0
    AND (SELECT COUNT(DISTINCT r.task_id) FROM runs r JOIN tasks t ON t.id = r.task_id
         WHERE r.config_id = configs.id AND r.repeat_idx = 0 AND t.level = 'L3'
           AND r.status NOT IN ('queued', 'running', 'interrupted', 'cancelled'))
        >= (SELECT COUNT(*) FROM tasks WHERE level = 'L3')";

pub fn artifact_active_refcount(
    conn: &Connection,
    artifact_id: &str,
    enabled: &[HardwareTarget],
) -> Result<usize> {
    let c: i64 = conn.query_row(
        &format!(
            "SELECT COUNT(*) FROM configs
             WHERE artifact_id = ?1
               AND status NOT IN ('completed','disqualified','pruned','skipped','dropped','error')
               AND NOT ({SCREENED_WAITING}){}",
            device_filter(enabled, false)
        ),
        params![artifact_id],
        |r| r.get(0),
    )?;
    Ok(c.max(0) as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn turn_limited_runs_count_as_finished_and_failed() {
        // Review finding: these two status lists were written before `turn_limit` existed.
        // A turn-limited run is a finished, failed run like a loop abort or timeout.
        let mut conn = Connection::open_in_memory().unwrap();
        crate::schema::migrate(&mut conn, None).unwrap();
        conn.execute_batch("PRAGMA foreign_keys = OFF;").unwrap();
        for (i, (status, passed)) in [
            ("completed", Some(true)),
            ("loop_abort", None),
            ("turn_limit", None),
        ]
        .into_iter()
        .enumerate()
        {
            conn.execute(
                "INSERT INTO runs (id, config_id, task_id, repeat_idx, opencode_version,
                                   opencode_sha256, status, passed)
                 VALUES (?1, 'cfg', 't', ?2, 'v', 'sha', ?3, ?4)",
                rusqlite::params![status, i as i64, status, passed],
            )
            .unwrap();
        }
        assert_eq!(queue_counts(&conn, &[]).unwrap().total_runs_completed, 3);
        let failed: Vec<String> = list_runs(
            &conn,
            &RunsQuery {
                model_id: None,
                config_id: None,
                status: Some("failed".into()),
                level: None,
                limit: None,
            },
        )
        .unwrap()
        .into_iter()
        .map(|r| r.id)
        .collect();
        assert_eq!(failed.len(), 2, "{failed:?}");
        assert!(failed.contains(&"turn_limit".to_string()), "{failed:?}");
    }

    #[test]
    fn cutoff_runs_that_passed_eval_are_not_listed_as_failed() {
        // Cutoff runs (timeout / loop_abort / turn_limit) are graded on their on-disk diff
        // and scored as full passes when `passed = 1`. `--status failed` must match that
        // verdict rather than treating every non-completed status as a failure.
        let mut conn = Connection::open_in_memory().unwrap();
        crate::schema::migrate(&mut conn, None).unwrap();
        conn.execute_batch("PRAGMA foreign_keys = OFF;").unwrap();
        for (i, (id, status, passed)) in [
            ("timeout-pass", "timeout", Some(true)),
            ("loop-pass", "loop_abort", Some(true)),
            ("turn-pass", "turn_limit", Some(true)),
            ("timeout-fail", "timeout", Some(false)),
            ("loop-fail", "loop_abort", Some(false)),
            ("completed-fail", "completed", Some(false)),
            ("error-none", "error", None),
            ("running-none", "running", None),
        ]
        .into_iter()
        .enumerate()
        {
            conn.execute(
                "INSERT INTO runs (id, config_id, task_id, repeat_idx, opencode_version,
                                   opencode_sha256, status, passed)
                 VALUES (?1, 'cfg', 't', ?2, 'v', 'sha', ?3, ?4)",
                rusqlite::params![id, i as i64, status, passed],
            )
            .unwrap();
        }
        let failed: Vec<String> = list_runs(
            &conn,
            &RunsQuery {
                model_id: None,
                config_id: None,
                status: Some("failed".into()),
                level: None,
                limit: None,
            },
        )
        .unwrap()
        .into_iter()
        .map(|r| r.id)
        .collect();
        assert_eq!(
            failed.len(),
            4,
            "expected only failed runs, got: {failed:?}"
        );
        for want in ["timeout-fail", "loop-fail", "completed-fail", "error-none"] {
            assert!(
                failed.contains(&want.to_string()),
                "missing {want}: {failed:?}"
            );
        }
        for not_want in ["timeout-pass", "loop-pass", "turn-pass", "running-none"] {
            assert!(
                !failed.contains(&not_want.to_string()),
                "unexpected {not_want}: {failed:?}"
            );
        }
    }
}
