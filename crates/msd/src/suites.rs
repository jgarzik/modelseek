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
    let count = activate_fixtures(cfg, db, fixtures).await?;
    info!(tasks = count, "synchronized task suites into SQLite");
    Ok(count)
}

/// Activate fixtures: snapshot each into the data root and point its task record at the
/// snapshot, then remove snapshots no task references any more. Runs read prompt, repo
/// and grader from the snapshot, so edits to the source tree never reach a running
/// campaign. Only call this while no run executes (daemon startup).
pub(crate) async fn activate_fixtures(
    cfg: &MsConfig,
    db: &Db,
    fixtures: Vec<LoadedFixture>,
) -> Result<usize> {
    let mut count = 0;
    for f in fixtures {
        match snapshot_fixture(cfg, &f) {
            Ok(rec) => {
                db.upsert_task(rec).await?;
                count += 1;
            }
            // The previously activated version (if any) stays in effect.
            Err(e) => warn!(task = %f.record.id, error = %e, "not activating fixture"),
        }
    }
    let active = db.read(ms_core::db_ro::list_tasks).await?;
    prune_snapshots(cfg, &active);
    Ok(count)
}

/// Directory holding immutable copies of activated fixtures.
pub fn fixture_snapshot_root(cfg: &MsConfig) -> PathBuf {
    cfg.data_root.join("fixture-snapshots")
}

/// Copy a fixture to `<snapshots>/<suite>/<id>-<hash>` (once per content hash) and return
/// its task record pointing there.
fn snapshot_fixture(cfg: &MsConfig, f: &LoadedFixture) -> Result<TaskRecord> {
    // id and suite name become path components: never let them leave the snapshot root.
    for part in [&f.record.suite_name, &f.record.id] {
        anyhow::ensure!(
            is_plain_path_component(part),
            "'{part}' is not a valid task id / suite name (allowed: A-Z a-z 0-9 . _ -)"
        );
    }
    let dest = fixture_snapshot_root(cfg)
        .join(&f.record.suite_name)
        .join(format!("{}-{}", f.record.id, f.record.fixture_hash));
    if !dest.join("task.toml").is_file() {
        let parent = dest.parent().context("snapshot path has a parent")?;
        fs::create_dir_all(parent)?;
        let tmp = parent.join(format!(
            ".{}-{}.tmp{}",
            f.record.id,
            f.record.fixture_hash,
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);
        // Symlinks stay symlinks (never dereferenced into the snapshot or the sandbox).
        crate::evaluator::copy_dir_recursive(&f.dir, &tmp)?;
        // An edit landing while we copied would make the snapshot differ from what was hashed.
        if compute_fixture_hash(&tmp)? != f.record.fixture_hash {
            let _ = fs::remove_dir_all(&tmp);
            anyhow::bail!(
                "fixture changed while it was being activated; restart msd once edits are done"
            );
        }
        let _ = fs::remove_dir_all(&dest);
        fs::rename(&tmp, &dest)
            .with_context(|| format!("activating snapshot {}", dest.display()))?;
    }
    let mut rec = f.record.clone();
    rec.fixture_path = dest.to_string_lossy().to_string();
    Ok(rec)
}

/// A single, non-special path component made of `[A-Za-z0-9._-]`.
fn is_plain_path_component(s: &str) -> bool {
    !s.is_empty()
        && s != "."
        && s != ".."
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
}

/// Remove snapshot directories that no active task references.
fn prune_snapshots(cfg: &MsConfig, active: &[TaskRecord]) {
    let root = fixture_snapshot_root(cfg);
    let keep: std::collections::HashSet<PathBuf> = active
        .iter()
        .map(|t| PathBuf::from(&t.fixture_path))
        .collect();
    let Ok(suites) = fs::read_dir(&root) else {
        return;
    };
    for suite in suites.flatten() {
        let Ok(snaps) = fs::read_dir(suite.path()) else {
            continue;
        };
        for snap in snaps.flatten() {
            let p = snap.path();
            if p.is_dir()
                && !keep.contains(&p)
                && let Err(e) = fs::remove_dir_all(&p)
            {
                warn!(path = %p.display(), error = %e, "removing stale fixture snapshot");
            }
        }
    }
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

pub async fn add_external_suite(cfg: &MsConfig, path: &Path, db: &Db) -> Result<Vec<TaskRecord>> {
    let fixtures = discover_fixtures_in_dir(path)?;
    if fixtures.is_empty() {
        anyhow::bail!("no task.toml fixtures found under '{}'", path.display());
    }
    let mut added = Vec::new();
    for f in fixtures {
        let rec = snapshot_fixture(cfg, &f)?;
        db.upsert_task(rec.clone()).await?;
        added.push(rec);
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
        if fs::symlink_metadata(&f).is_ok_and(|m| m.file_type().is_symlink()) {
            // A link is fixture content by its target text; never follow it.
            if let Ok(target) = fs::read_link(&f) {
                h.update(b"symlink:");
                h.update(target.to_string_lossy().as_bytes());
            }
        } else if let Ok(bytes) = fs::read(&f) {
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
        let ty = entry.file_type()?; // does not follow symlinks
        if ty.is_dir() {
            collect_files_sorted(&p, out)?;
        } else if ty.is_file() || ty.is_symlink() {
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

    fn write_fixture(root: &Path, id: &str, prompt: &str) -> PathBuf {
        let dir = root.join("s1").join(id);
        fs::create_dir_all(dir.join("repo")).unwrap();
        fs::create_dir_all(dir.join("hidden")).unwrap();
        fs::write(
            dir.join("task.toml"),
            format!("id = \"{id}\"\nlevel = \"L3\"\ncategory = \"rust\"\n"),
        )
        .unwrap();
        fs::write(dir.join("prompt.md"), prompt).unwrap();
        fs::write(dir.join("repo/lib.rs"), "fn main() {}\n").unwrap();
        fs::write(dir.join("hidden/evaluate.sh"), "exit 0\n").unwrap();
        dir
    }

    fn test_cfg(data_root: &Path) -> MsConfig {
        MsConfig {
            data_root: data_root.to_path_buf(),
            runtime_dir: data_root.join("run"),
            ..Default::default()
        }
    }

    async fn active_task(db: &Db, id: &str) -> TaskRecord {
        let id = id.to_string();
        db.read(move |conn| {
            Ok(ms_core::db_ro::list_tasks(conn)?
                .into_iter()
                .find(|t| t.id == id)
                .expect("task is active"))
        })
        .await
        .unwrap()
    }

    #[tokio::test]
    async fn runs_use_the_fixture_activated_at_sync_not_later_edits() {
        let tmp = tempfile::tempdir().unwrap();
        let src = tmp.path().join("suites");
        let fx = write_fixture(&src, "T1", "original prompt");
        let cfg = test_cfg(&tmp.path().join("data"));
        let db = Db::open(cfg.db_path()).unwrap();

        activate_fixtures(&cfg, &db, discover_fixtures_in_dir(&src).unwrap())
            .await
            .unwrap();
        let rec = active_task(&db, "T1").await;

        // The author edits the fixture (prompt and grader) while the campaign runs.
        fs::write(fx.join("prompt.md"), "half-written new prompt").unwrap();
        fs::write(fx.join("hidden/evaluate.sh"), "exit 1\n").unwrap();

        let loaded = load_fixture(Path::new(&rec.fixture_path), &rec.suite_name).unwrap();
        assert_eq!(loaded.prompt, "original prompt");
        assert_eq!(
            fs::read_to_string(loaded.dir.join("hidden/evaluate.sh")).unwrap(),
            "exit 0\n"
        );
        assert_eq!(loaded.record.fixture_hash, rec.fixture_hash);

        // The next startup sync activates the edit and drops the unreferenced snapshot.
        activate_fixtures(&cfg, &db, discover_fixtures_in_dir(&src).unwrap())
            .await
            .unwrap();
        let rec2 = active_task(&db, "T1").await;
        assert_ne!(rec2.fixture_hash, rec.fixture_hash);
        let loaded2 = load_fixture(Path::new(&rec2.fixture_path), &rec2.suite_name).unwrap();
        assert_eq!(loaded2.prompt, "half-written new prompt");
        assert!(
            !Path::new(&rec.fixture_path).exists(),
            "stale snapshot removed"
        );
    }

    #[tokio::test]
    async fn snapshot_refuses_ids_that_escape_the_snapshot_root() {
        let tmp = tempfile::tempdir().unwrap();
        let src = tmp.path().join("suites");
        let fx = write_fixture(&src, "T1", "p");
        // task.toml id decides the snapshot path; a crafted one must not escape the root
        fs::write(
            fx.join("task.toml"),
            "id = \"../../../victim\"\nlevel = \"L3\"\ncategory = \"rust\"\n",
        )
        .unwrap();
        let victim = tmp.path().join("victim-precious");
        fs::create_dir_all(&victim).unwrap();
        let cfg = test_cfg(&tmp.path().join("data"));
        let db = Db::open(cfg.db_path()).unwrap();
        let n = activate_fixtures(&cfg, &db, discover_fixtures_in_dir(&src).unwrap())
            .await
            .unwrap();
        assert_eq!(n, 0, "fixture with a path-like id must not be activated");
        assert!(victim.exists());
        let tasks = db.read(ms_core::db_ro::list_tasks).await.unwrap();
        assert!(tasks.is_empty());
    }

    #[tokio::test]
    async fn snapshot_keeps_symlinks_as_links() {
        let tmp = tempfile::tempdir().unwrap();
        let secret = tmp.path().join("host-secret.txt");
        fs::write(&secret, "TOP SECRET").unwrap();
        let src = tmp.path().join("suites");
        let fx = write_fixture(&src, "T1", "p");
        std::os::unix::fs::symlink(&secret, fx.join("repo/leak")).unwrap();
        let cfg = test_cfg(&tmp.path().join("data"));
        let db = Db::open(cfg.db_path()).unwrap();
        activate_fixtures(&cfg, &db, discover_fixtures_in_dir(&src).unwrap())
            .await
            .unwrap();
        let rec = active_task(&db, "T1").await;
        let snap_link = Path::new(&rec.fixture_path).join("repo/leak");
        let meta = fs::symlink_metadata(&snap_link).unwrap();
        assert!(
            meta.file_type().is_symlink(),
            "symlink must not be dereferenced into the snapshot"
        );
        // the hash covers the link itself, not the file it points to
        fs::write(&secret, "CHANGED").unwrap();
        assert_eq!(compute_fixture_hash(&fx).unwrap(), rec.fixture_hash);
    }
}
