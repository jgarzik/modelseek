use crate::db::Db;
use crate::docker::DockerCtl;
use crate::evaluator::run_evaluator;
use anyhow::{Context, Result};
use ms_core::config::MsConfig;
use ms_core::ipc::{FixtureValidationResult, ValidateSuitesResponse};
use ms_core::types::{TaskLevel, TaskRecord};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};
use tracing::{info, warn};

#[derive(Debug, Clone, Deserialize)]
pub struct TaskToml {
    pub id: String,
    pub level: TaskLevel,
    pub category: String,
    pub weight: Option<u32>,
    pub timeout_secs: Option<u64>,
    pub sandbox_image: Option<String>,
    #[serde(default)]
    pub allowed_paths: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct LoadedFixture {
    pub record: TaskRecord,
    pub meta: TaskToml,
    pub dir: PathBuf,
    pub prompt: String,
}

pub fn default_builtin_suites_dir() -> Option<PathBuf> {
    if let Ok(env_dir) = std::env::var("MODELSEEK_SUITES_DIR") {
        let p = PathBuf::from(env_dir);
        if p.exists() {
            return Some(p);
        }
    }
    // Prefer the suites shipped next to the running binary over the caller's cwd: msd is
    // auto-spawned by msc and inherits whatever directory the user happened to be in, so a
    // cwd-first lookup made the qualification task set depend on where `msc` was invoked.
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors().skip(1).take(4) {
            let p = ancestor.join("suites");
            if p.exists() {
                return Some(p);
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        let p = cwd.join("suites");
        if p.exists() {
            return Some(p);
        }
    }
    None
}

pub fn discover_suite_roots(cfg: &MsConfig) -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Some(builtin) = default_builtin_suites_dir() {
        roots.push(builtin);
    }
    let ext = cfg.external_suites_dir();
    if ext.exists() {
        roots.push(ext);
    }
    for extra in &cfg.extra_suite_dirs {
        if extra.exists() && !roots.contains(extra) {
            roots.push(extra.clone());
        }
    }
    roots
}

pub fn load_fixture(dir: &Path, suite_name: &str) -> Result<LoadedFixture> {
    let toml_path = dir.join("task.toml");
    let raw = fs::read_to_string(&toml_path)
        .with_context(|| format!("reading {}", toml_path.display()))?;
    let meta: TaskToml =
        toml::from_str(&raw).with_context(|| format!("parsing {}", toml_path.display()))?;
    let prompt_path = dir.join("prompt.md");
    let prompt = fs::read_to_string(&prompt_path)
        .with_context(|| format!("reading {}", prompt_path.display()))?;

    let weight = meta.weight.unwrap_or_else(|| meta.level.default_weight());
    let timeout_secs = meta.timeout_secs.unwrap_or(match meta.level {
        TaskLevel::L1 => 300,
        TaskLevel::L2 => 900,
        TaskLevel::L3 => 1800,
    });
    let fixture_hash = compute_fixture_hash(dir)?;
    let abs_dir = fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());

    let record = TaskRecord {
        id: meta.id.clone(),
        suite_name: suite_name.to_string(),
        level: meta.level,
        category: meta.category.clone(),
        weight,
        timeout_secs,
        fixture_hash,
        fixture_path: abs_dir.to_string_lossy().to_string(),
    };

    Ok(LoadedFixture {
        record,
        meta,
        dir: abs_dir,
        prompt,
    })
}

pub fn discover_fixtures_in_dir(root: &Path) -> Result<Vec<LoadedFixture>> {
    let mut out = Vec::new();
    if !root.exists() {
        return Ok(out);
    }
    walk_for_fixtures(root, root, &mut out)?;
    out.sort_by(|a, b| {
        a.record
            .level
            .cmp(&b.record.level)
            .then_with(|| a.record.id.cmp(&b.record.id))
    });
    Ok(out)
}

fn walk_for_fixtures(base: &Path, cur: &Path, out: &mut Vec<LoadedFixture>) -> Result<()> {
    if cur.join("task.toml").is_file() {
        let suite_name = cur
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .unwrap_or("custom");
        match load_fixture(cur, suite_name) {
            Ok(f) => out.push(f),
            Err(e) => warn!(path = %cur.display(), error = %e, "skipping invalid task fixture"),
        }
        return Ok(());
    }
    if cur != base && cur.file_name().and_then(|n| n.to_str()) == Some("repo") {
        return Ok(());
    }
    let mut entries: Vec<PathBuf> = fs::read_dir(cur)?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    entries.sort();
    for entry in entries {
        let name = entry.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if name.starts_with('.') || name == "hidden" || name == "target" {
            continue;
        }
        walk_for_fixtures(base, &entry, out)?;
    }
    Ok(())
}

/// Load every fixture currently on disk under all discovered suite roots, without touching
/// the database.
pub fn discover_disk_fixtures(cfg: &MsConfig) -> Result<Vec<LoadedFixture>> {
    let mut out = Vec::new();
    for root in discover_suite_roots(cfg) {
        out.extend(discover_fixtures_in_dir(&root)?);
    }
    Ok(out)
}

/// Synchronize on-disk fixtures into the task table.
///
/// Only called at daemon startup: changing the task set under a live campaign would let
/// half-written fixtures leak into qualification and shift stage gates mid-run. Fixture
/// edits made while msd is running take effect at the next (drained) restart; they show
/// up as pending in `msc suite list` until then.
pub async fn sync_all_suites(cfg: &MsConfig, db: &Db) -> Result<usize> {
    let fixtures = discover_disk_fixtures(cfg)?;
    let count = fixtures.len();
    for f in fixtures {
        db.upsert_task(f.record).await?;
    }
    info!(tasks = count, "synchronized task suites into SQLite");
    Ok(count)
}

/// On-disk fixtures that are not yet active in the task table: new task IDs, or existing
/// IDs whose fixture content hash changed since the daemon last synchronized.
pub fn pending_fixture_changes(disk: &[LoadedFixture], active: &[TaskRecord]) -> Vec<TaskRecord> {
    disk.iter()
        .filter(|f| {
            !active
                .iter()
                .any(|t| t.id == f.record.id && t.fixture_hash == f.record.fixture_hash)
        })
        .map(|f| f.record.clone())
        .collect()
}

/// Task records to validate: the active task table overlaid with the current on-disk
/// fixtures (disk wins by ID), so authors can validate edited or brand-new fixtures
/// without activating them in a running campaign.
pub fn tasks_for_validation(disk: &[LoadedFixture], active: &[TaskRecord]) -> Vec<TaskRecord> {
    let mut out: Vec<TaskRecord> = active
        .iter()
        .filter(|t| !disk.iter().any(|f| f.record.id == t.id))
        .cloned()
        .collect();
    out.extend(disk.iter().map(|f| f.record.clone()));
    out.sort_by(|a, b| a.level.cmp(&b.level).then_with(|| a.id.cmp(&b.id)));
    out
}

pub async fn add_external_suite(path: &Path, db: &Db) -> Result<Vec<TaskRecord>> {
    let fixtures = discover_fixtures_in_dir(path)?;
    if fixtures.is_empty() {
        anyhow::bail!("no task.toml fixtures found under '{}'", path.display());
    }
    let mut added = Vec::new();
    for f in fixtures {
        db.upsert_task(f.record.clone()).await?;
        added.push(f.record);
    }
    Ok(added)
}

pub async fn validate_suites(
    docker: &DockerCtl,
    cfg: &MsConfig,
    tasks: &[TaskRecord],
    level_filter: Option<TaskLevel>,
    task_id_filter: Option<&str>,
) -> Result<ValidateSuitesResponse> {
    let mut results = Vec::new();
    let mut all_ok = true;

    for t in tasks {
        if let Some(lvl) = level_filter
            && t.level != lvl
        {
            continue;
        }
        if let Some(tid) = task_id_filter
            && t.id != tid
        {
            continue;
        }

        let dir = PathBuf::from(&t.fixture_path);
        let loaded = match load_fixture(&dir, &t.suite_name) {
            Ok(l) => l,
            Err(e) => {
                all_ok = false;
                results.push(FixtureValidationResult {
                    task_id: t.id.clone(),
                    base_failed_as_expected: false,
                    ref_patch_passed: false,
                    ok: false,
                    message: format!("failed to load fixture: {e}"),
                });
                continue;
            }
        };

        // 1. Base repo (unpatched) MUST fail evaluation
        let base_id = format!("val-base-{}", t.id);
        let base_eval = run_evaluator(
            docker,
            cfg,
            &base_id,
            &dir,
            &cfg.work_dir(),
            None,
            loaded.meta.sandbox_image.as_deref(),
            None,
            None,
            180,
        )
        .await;

        let base_failed = match base_eval {
            Ok(ref o) => !o.passed(),
            Err(_) => false,
        };

        // 2. Reference patch (if present) MUST apply cleanly and pass 100%
        let ref_patch_path = dir.join("reference.patch");
        let (ref_passed, ref_msg) = if ref_patch_path.exists() {
            let patch_str = fs::read_to_string(&ref_patch_path)?;
            let ref_id = format!("val-ref-{}", t.id);
            match run_evaluator(
                docker,
                cfg,
                &ref_id,
                &dir,
                &cfg.work_dir(),
                Some(&patch_str),
                loaded.meta.sandbox_image.as_deref(),
                None,
                None,
                180,
            )
            .await
            {
                Ok(o) => {
                    let ok = o.passed();
                    let msg = if ok {
                        "base failed, reference patch passed".to_string()
                    } else {
                        format!(
                            "reference patch failed (apply_ok={}, eval={:?})",
                            o.patch_apply_ok, o.eval
                        )
                    };
                    (ok, msg)
                }
                Err(e) => (false, format!("reference eval error: {e}")),
            }
        } else {
            (true, "base failed (no reference.patch present)".to_string())
        };

        let ok = base_failed && ref_passed;
        if !ok {
            all_ok = false;
        }
        let message = if !base_failed {
            format!("UNEXPECTED: unpatched base passed! ({ref_msg})")
        } else {
            ref_msg
        };

        results.push(FixtureValidationResult {
            task_id: t.id.clone(),
            base_failed_as_expected: base_failed,
            ref_patch_passed: ref_passed,
            ok,
            message,
        });
    }

    Ok(ValidateSuitesResponse { results, all_ok })
}

fn compute_fixture_hash(dir: &Path) -> Result<String> {
    let mut h = Sha256::new();
    let mut files = Vec::new();
    collect_files_sorted(dir, &mut files)?;
    files.sort();
    for f in files {
        let rel = f.strip_prefix(dir).unwrap_or(&f);
        h.update(rel.to_string_lossy().as_bytes());
        h.update(b"\0");
        if let Ok(bytes) = fs::read(&f) {
            h.update(&bytes);
        }
        h.update(b"\0");
    }
    Ok(hex::encode(h.finalize())[..16].to_string())
}

fn collect_files_sorted(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name();
        if name == ".git" || name == "target" || name == "reference.patch" {
            continue;
        }
        let p = entry.path();
        if p.is_dir() {
            collect_files_sorted(&p, out)?;
        } else if p.is_file() {
            out.push(p);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(id: &str, hash: &str) -> LoadedFixture {
        LoadedFixture {
            record: task(id, hash),
            meta: TaskToml {
                id: id.to_string(),
                level: TaskLevel::L3,
                category: "rust".to_string(),
                weight: None,
                timeout_secs: None,
                sandbox_image: None,
                allowed_paths: Vec::new(),
            },
            dir: PathBuf::from(format!("/disk/{id}")),
            prompt: String::new(),
        }
    }

    fn task(id: &str, hash: &str) -> TaskRecord {
        TaskRecord {
            id: id.to_string(),
            suite_name: "s".to_string(),
            level: TaskLevel::L3,
            category: "rust".to_string(),
            weight: 5,
            timeout_secs: 1200,
            fixture_hash: hash.to_string(),
            fixture_path: format!("/db/{id}"),
        }
    }

    #[test]
    fn pending_reports_new_and_changed_fixtures_only() {
        let disk = vec![
            fixture("same", "h1"),
            fixture("changed", "h2-new"),
            fixture("new", "h3"),
        ];
        let active = vec![
            task("same", "h1"),
            task("changed", "h2-old"),
            task("gone", "h4"),
        ];
        let ids: Vec<String> = pending_fixture_changes(&disk, &active)
            .into_iter()
            .map(|t| t.id)
            .collect();
        assert_eq!(ids, vec!["changed".to_string(), "new".to_string()]);
    }

    #[test]
    fn validation_overlays_disk_on_active_without_dropping_external_tasks() {
        let disk = vec![fixture("a", "disk")];
        let active = vec![task("a", "db"), task("ext", "db")];
        let tasks = tasks_for_validation(&disk, &active);
        assert_eq!(tasks.len(), 2);
        let a = tasks.iter().find(|t| t.id == "a").unwrap();
        assert_eq!(
            a.fixture_hash, "disk",
            "on-disk fixture must win over stale DB record"
        );
        assert!(
            tasks.iter().any(|t| t.id == "ext"),
            "externally registered tasks stay validatable"
        );
    }
}
