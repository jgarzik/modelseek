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
    // Tasks activated before snapshots existed (e.g. an earlier `msc suite add <dir>`) still
    // point at their source directory, which no suite root covers: snapshot them in place.
    let root = fixture_snapshot_root(cfg);
    let active = db.read(ms_core::db_ro::list_tasks).await?;
    for t in active
        .iter()
        .filter(|t| !Path::new(&t.fixture_path).starts_with(&root))
    {
        let res = load_fixture(Path::new(&t.fixture_path), &t.suite_name)
            .and_then(|f| snapshot_fixture(cfg, &f));
        match res {
            Ok(rec) => db.upsert_task(rec).await?,
            Err(e) => {
                warn!(task = %t.id, error = %e, "could not snapshot previously activated task")
            }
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

/// Copy a fixture to `<snapshots>/<suite>/<id>-<hash>` (once per content hash; suite and id
/// sanitized for the path) and return its task record pointing there.
fn snapshot_fixture(cfg: &MsConfig, f: &LoadedFixture) -> Result<TaskRecord> {
    reject_escaping_symlinks(&f.dir)?;
    let parent = fixture_snapshot_root(cfg).join(path_component(&f.record.suite_name));
    let leaf = format!("{}-{}", path_component(&f.record.id), f.record.fixture_hash);
    let dest = parent.join(&leaf);
    // Re-use an existing snapshot only if it is intact (it could have been edited or damaged).
    let intact = dest.join("task.toml").is_file()
        && compute_fixture_hash(&dest).is_ok_and(|h| h == f.record.fixture_hash);
    if !intact {
        fs::create_dir_all(&parent)?;
        let tmp = parent.join(format!(".{leaf}.tmp{}", std::process::id()));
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

/// Load an active task's fixture for a run, refusing content that differs from what was
/// activated (a damaged or edited snapshot).
pub fn load_active_fixture(task: &TaskRecord) -> Result<LoadedFixture> {
    let loaded = load_fixture(Path::new(&task.fixture_path), &task.suite_name)?;
    // Also re-checked here: snapshots taken before links were checked keep their hash.
    reject_escaping_symlinks(&loaded.dir).with_context(|| format!("fixture for {}", task.id))?;
    anyhow::ensure!(
        loaded.record.fixture_hash == task.fixture_hash,
        "fixture snapshot for {} no longer matches what was activated (hash {} != {}); \
         restart msd to restore it",
        task.id,
        loaded.record.fixture_hash,
        task.fixture_hash
    );
    Ok(loaded)
}

/// A single path component derived from a task id or suite name: characters outside
/// `[A-Za-z0-9._-]` become `_`, and `.`/`..`/empty become `_`, so the result can never
/// leave the directory it is joined to. The record keeps the original name.
fn path_component(s: &str) -> String {
    let out: String = s
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect();
    if out.is_empty() || out.chars().all(|c| c == '.') {
        "_".to_string()
    } else {
        out
    }
}

/// Fixtures are copied (snapshots, sandbox workspaces) with symlinks preserved, so every
/// link must resolve inside the part of the fixture that is copied with it (repo/ alone
/// becomes the sandbox workspace), the same way in the source and in every copy.
/// Each link is resolved one component at a time from its directory: going above the
/// fixture root, absolute targets, passing through another symlink (whose own target
/// would change the meaning of later `..`), and dangling targets are all rejected, so the
/// lexical walk is exactly the real resolution. `.git` and `target` are skipped, as the
/// copy skips them.
fn reject_escaping_symlinks(root: &Path) -> Result<()> {
    fn check_link(root: &Path, link: &Path) -> Result<()> {
        let target = fs::read_link(link)?;
        let show = || {
            format!(
                "symlink {} -> {}",
                link.strip_prefix(root).unwrap_or(link).display(),
                target.display()
            )
        };
        anyhow::ensure!(!target.is_absolute(), "{} is absolute", show());
        let mut cur = link.parent().context("link has a parent")?.to_path_buf();
        let comps: Vec<_> = target.components().collect();
        for (i, c) in comps.iter().enumerate() {
            match c {
                std::path::Component::CurDir => {}
                std::path::Component::ParentDir => {
                    anyhow::ensure!(cur != root, "{} points outside the fixture", show());
                    cur.pop();
                }
                std::path::Component::Normal(n) => {
                    cur.push(n);
                    let meta = fs::symlink_metadata(&cur)
                        .map_err(|_| anyhow::anyhow!("{} is dangling", show()))?;
                    anyhow::ensure!(
                        i + 1 == comps.len() || !meta.file_type().is_symlink(),
                        "{} passes through another symlink",
                        show()
                    );
                }
                _ => anyhow::bail!("{} has an unsupported target", show()),
            }
        }
        Ok(())
    }
    fn walk(root: &Path, dir: &Path) -> Result<()> {
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let ty = entry.file_type()?;
            let p = entry.path();
            if ty.is_dir() {
                if entry.file_name() != ".git" && entry.file_name() != "target" {
                    walk(root, &p)?;
                }
            } else if ty.is_symlink() {
                check_link(root, &p)?;
            }
        }
        Ok(())
    }
    // Each top-level directory (repo/, hidden/, ...) is copied or mounted on its own, so
    // links inside it must resolve inside it; top-level links resolve within the fixture.
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        let ty = entry.file_type()?;
        let p = entry.path();
        if ty.is_dir() {
            if entry.file_name() != ".git" && entry.file_name() != "target" {
                walk(&p, &p)?;
            }
        } else if ty.is_symlink() {
            check_link(root, &p)?;
        }
    }
    Ok(())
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
    // Snapshot everything first: activate the suite only if every fixture is valid.
    let added = fixtures
        .iter()
        .map(|f| snapshot_fixture(cfg, f).with_context(|| format!("fixture {}", f.record.id)))
        .collect::<Result<Vec<_>>>()?;
    for rec in &added {
        db.upsert_task(rec.clone()).await?;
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

    /// Files a grader script captures a program's output into (`> /tmp/x 2>&1`), other than
    /// the verdict JSON.
    fn captured_outputs(script: &str) -> Vec<String> {
        let mut out = Vec::new();
        for line in script.lines().filter(|l| l.contains("2>&1")) {
            for (i, _) in line.match_indices("> /tmp/") {
                let path: String = line[i + 2..]
                    .chars()
                    .take_while(|c| !c.is_whitespace() && *c != ';')
                    .collect();
                if !path.ends_with(".json") && !out.contains(&path) {
                    out.push(path);
                }
            }
        }
        out
    }

    /// Whether the script prints `path` somewhere (cat, tail or head of it), so the eval log
    /// shows why a run failed.
    fn prints_file(script: &str, path: &str) -> bool {
        script.lines().any(|l| {
            l.contains(path)
                && ["cat ", "tail ", "head "].iter().any(|cmd| l.contains(cmd))
                && !l.contains(&format!("> {path}"))
        })
    }

    #[test]
    fn graders_print_the_output_they_capture() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../suites");
        let mut checked = 0;
        let mut hidden = Vec::new();
        for suite in fs::read_dir(&root).unwrap().flatten() {
            for task in fs::read_dir(suite.path()).unwrap().flatten() {
                let Ok(script) = fs::read_to_string(task.path().join("hidden/evaluate.sh")) else {
                    continue;
                };
                checked += 1;
                for path in captured_outputs(&script) {
                    if !prints_file(&script, &path) {
                        hidden.push(format!("{}: {path}", task.path().display()));
                    }
                }
            }
        }
        assert!(
            checked > 20,
            "found only {checked} graders under {}",
            root.display()
        );
        assert!(
            hidden.is_empty(),
            "graders capture test output they never print, so a failure leaves no reason in the eval log: {hidden:?}"
        );
    }

    #[test]
    fn captured_output_detection() {
        let s = "if timeout 9 /tmp/t > /tmp/t.out 2>&1; then\n  echo '{}' > /tmp/eval_result.json\nfi\n";
        assert_eq!(captured_outputs(s), vec!["/tmp/t.out".to_string()]);
        assert!(!prints_file(s, "/tmp/t.out"));
        assert!(!prints_file("grep -q x /tmp/t.out", "/tmp/t.out"));
        assert!(prints_file("tail -n 50 /tmp/t.out >&2", "/tmp/t.out"));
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

    fn under(root: &Path, p: &str) -> bool {
        Path::new(p).starts_with(root) && !p.contains("/../")
    }

    #[tokio::test]
    async fn snapshot_paths_stay_under_the_root_for_any_id_or_suite_name() {
        let tmp = tempfile::tempdir().unwrap();
        let src = tmp.path().join("suites");
        // suite dir name with a space and '+', and a path-like id in task.toml
        let fx = write_fixture(&src.join("c++ tasks"), "T1", "p");
        fs::write(
            fx.join("task.toml"),
            "id = \"../../../victim\"\nlevel = \"L3\"\ncategory = \"rust\"\n",
        )
        .unwrap();
        let victim = tmp.path().join("victim");
        fs::create_dir_all(&victim).unwrap();
        fs::write(victim.join("keep"), "x").unwrap();
        let cfg = test_cfg(&tmp.path().join("data"));
        let db = Db::open(cfg.db_path()).unwrap();
        let n = activate_fixtures(&cfg, &db, discover_fixtures_in_dir(&src).unwrap())
            .await
            .unwrap();
        assert_eq!(n, 1, "odd names are sanitized for the path, not rejected");
        assert!(victim.join("keep").exists());
        let rec = active_task(&db, "../../../victim").await;
        assert_eq!(rec.suite_name, "s1", "suite_name keeps its original value");
        assert!(
            under(&fixture_snapshot_root(&cfg), &rec.fixture_path),
            "{}",
            rec.fixture_path
        );
    }

    #[tokio::test]
    async fn suite_names_with_spaces_and_plus_are_activated() {
        let tmp = tempfile::tempdir().unwrap();
        let src = tmp.path().join("c++ tasks");
        write_fixture(&src, "T1", "p"); // suite name = "s1" under src; use src as root
        let odd = tmp.path().join("root");
        let fx = odd.join("my suite+").join("T2");
        fs::create_dir_all(fx.join("repo")).unwrap();
        fs::write(
            fx.join("task.toml"),
            "id = \"T2\"\nlevel = \"L3\"\ncategory = \"rust\"\n",
        )
        .unwrap();
        fs::write(fx.join("prompt.md"), "p").unwrap();
        let cfg = test_cfg(&tmp.path().join("data"));
        let db = Db::open(cfg.db_path()).unwrap();
        let n = activate_fixtures(&cfg, &db, discover_fixtures_in_dir(&odd).unwrap())
            .await
            .unwrap();
        assert_eq!(n, 1);
        let rec = active_task(&db, "T2").await;
        assert_eq!(rec.suite_name, "my suite+");
        assert!(under(&fixture_snapshot_root(&cfg), &rec.fixture_path));
    }

    #[tokio::test]
    async fn symlinks_leaving_the_fixture_are_rejected_inside_ones_kept() {
        let tmp = tempfile::tempdir().unwrap();
        let src = tmp.path().join("suites");
        let ok = write_fixture(&src, "OK", "p");
        std::os::unix::fs::symlink("lib.rs", ok.join("repo/alias.rs")).unwrap();
        let bad = write_fixture(&src, "BAD", "p");
        std::os::unix::fs::symlink("../../../_shared/common.rs", bad.join("repo/common.rs"))
            .unwrap();
        let cfg = test_cfg(&tmp.path().join("data"));
        let db = Db::open(cfg.db_path()).unwrap();
        let n = activate_fixtures(&cfg, &db, discover_fixtures_in_dir(&src).unwrap())
            .await
            .unwrap();
        assert_eq!(n, 1);
        let ids: Vec<String> = db
            .read(ms_core::db_ro::list_tasks)
            .await
            .unwrap()
            .into_iter()
            .map(|t| t.id)
            .collect();
        assert_eq!(ids, vec!["OK".to_string()]);
    }

    #[test]
    fn chained_and_dangling_symlinks_are_rejected() {
        let tmp = tempfile::tempdir().unwrap();
        let fx = write_fixture(&tmp.path().join("suites"), "T1", "p");
        // Each link looks fine on its own text, but `dir/up` is the fixture root, so
        // `dir/up/..` is the parent of the fixture.
        fs::create_dir_all(fx.join("repo/dir")).unwrap();
        std::os::unix::fs::symlink("..", fx.join("repo/dir/up")).unwrap();
        assert!(
            reject_escaping_symlinks(&fx).is_ok(),
            "dir/up -> .. stays inside"
        );
        std::os::unix::fs::symlink("dir/up/../..", fx.join("repo/esc")).unwrap();
        assert!(
            reject_escaping_symlinks(&fx).is_err(),
            "chained link escapes"
        );
        fs::remove_file(fx.join("repo/esc")).unwrap();
        std::os::unix::fs::symlink("no-such-file", fx.join("repo/dangling")).unwrap();
        assert!(
            reject_escaping_symlinks(&fx).is_err(),
            "dangling link cannot be checked"
        );
        fs::remove_file(fx.join("repo/dangling")).unwrap();
        std::os::unix::fs::symlink("dir/../lib.rs", fx.join("repo/ok")).unwrap();
        assert!(reject_escaping_symlinks(&fx).is_ok());
    }

    #[test]
    fn links_must_stay_inside_the_subtree_that_is_copied() {
        // Sandboxes and graders get a copy of repo/ only (hidden/ is mounted on its own),
        // so a repo/ link to another part of the fixture would leave the workspace there.
        let tmp = tempfile::tempdir().unwrap();
        let fx = write_fixture(&tmp.path().join("suites"), "T1", "p");
        std::os::unix::fs::symlink("../task.toml", fx.join("repo/t")).unwrap();
        assert!(
            reject_escaping_symlinks(&fx).is_err(),
            "repo/ link out of repo/"
        );
        fs::remove_file(fx.join("repo/t")).unwrap();
        fs::create_dir_all(fx.join("hidden")).unwrap();
        std::os::unix::fs::symlink("../repo/lib.rs", fx.join("hidden/x")).unwrap();
        assert!(
            reject_escaping_symlinks(&fx).is_err(),
            "hidden/ link out of hidden/"
        );
        fs::remove_file(fx.join("hidden/x")).unwrap();
        fs::create_dir_all(fx.join("repo/sub")).unwrap();
        std::os::unix::fs::symlink("../lib.rs", fx.join("repo/sub/l")).unwrap();
        assert!(reject_escaping_symlinks(&fx).is_ok(), "link within repo/");
    }

    #[test]
    fn runs_refuse_active_snapshots_with_escaping_links() {
        // A snapshot taken before links were checked keeps its hash; loading it for a run
        // must still refuse a link out of the fixture.
        let tmp = tempfile::tempdir().unwrap();
        let fx = write_fixture(&tmp.path().join("suites"), "T1", "p");
        std::os::unix::fs::symlink("/etc/passwd", fx.join("repo/leak")).unwrap();
        let mut rec = load_fixture(&fx, "s1").unwrap().record;
        rec.fixture_path = fx.to_string_lossy().to_string();
        assert!(load_active_fixture(&rec).is_err());
    }

    #[tokio::test]
    async fn tasks_activated_before_snapshots_existed_get_snapshotted() {
        // e.g. an earlier `msc suite add ~/my-suite`: the record points at the user's dir and
        // that dir is not under any discovered suite root.
        let tmp = tempfile::tempdir().unwrap();
        let ext = tmp.path().join("my-suite");
        let fx = write_fixture(&ext, "EXT1", "p");
        let cfg = test_cfg(&tmp.path().join("data"));
        let db = Db::open(cfg.db_path()).unwrap();
        let mut legacy = load_fixture(&fx, "s1").unwrap().record;
        legacy.fixture_path = fx.to_string_lossy().to_string();
        db.upsert_task(legacy).await.unwrap();

        activate_fixtures(&cfg, &db, Vec::new()).await.unwrap();
        let rec = active_task(&db, "EXT1").await;
        assert!(
            under(&fixture_snapshot_root(&cfg), &rec.fixture_path),
            "{}",
            rec.fixture_path
        );
        assert!(load_active_fixture(&rec).is_ok());
    }

    #[tokio::test]
    async fn suite_add_is_all_or_nothing() {
        let tmp = tempfile::tempdir().unwrap();
        let src = tmp.path().join("suite");
        write_fixture(&src, "GOOD", "p");
        let bad = write_fixture(&src, "BAD", "p");
        std::os::unix::fs::symlink("/etc/passwd", bad.join("repo/leak")).unwrap();
        let cfg = test_cfg(&tmp.path().join("data"));
        let db = Db::open(cfg.db_path()).unwrap();
        assert!(add_external_suite(&cfg, &src, &db).await.is_err());
        let tasks = db.read(ms_core::db_ro::list_tasks).await.unwrap();
        assert!(
            tasks.is_empty(),
            "nothing may be activated when part of the suite is invalid"
        );
    }

    #[tokio::test]
    async fn damaged_snapshot_is_detected_and_repaired_on_next_activation() {
        let tmp = tempfile::tempdir().unwrap();
        let src = tmp.path().join("suites");
        write_fixture(&src, "T1", "original");
        let cfg = test_cfg(&tmp.path().join("data"));
        let db = Db::open(cfg.db_path()).unwrap();
        activate_fixtures(&cfg, &db, discover_fixtures_in_dir(&src).unwrap())
            .await
            .unwrap();
        let rec = active_task(&db, "T1").await;
        fs::write(Path::new(&rec.fixture_path).join("prompt.md"), "tampered").unwrap();
        assert!(
            load_active_fixture(&rec).is_err(),
            "runs must refuse a damaged snapshot"
        );

        activate_fixtures(&cfg, &db, discover_fixtures_in_dir(&src).unwrap())
            .await
            .unwrap();
        let rec2 = active_task(&db, "T1").await;
        assert_eq!(load_active_fixture(&rec2).unwrap().prompt, "original");
    }

    #[tokio::test]
    async fn snapshot_keeps_symlinks_as_links() {
        let tmp = tempfile::tempdir().unwrap();
        let src = tmp.path().join("suites");
        let fx = write_fixture(&src, "T1", "p");
        std::os::unix::fs::symlink("lib.rs", fx.join("repo/alias.rs")).unwrap();
        let cfg = test_cfg(&tmp.path().join("data"));
        let db = Db::open(cfg.db_path()).unwrap();
        activate_fixtures(&cfg, &db, discover_fixtures_in_dir(&src).unwrap())
            .await
            .unwrap();
        let rec = active_task(&db, "T1").await;
        let snap_link = Path::new(&rec.fixture_path).join("repo/alias.rs");
        let meta = fs::symlink_metadata(&snap_link).unwrap();
        assert!(
            meta.file_type().is_symlink(),
            "symlink must not be dereferenced into the snapshot"
        );
        assert_eq!(fs::read_link(&snap_link).unwrap(), Path::new("lib.rs"));
        // the hash covers the link text: retargeting the link is a fixture change
        fs::remove_file(fx.join("repo/alias.rs")).unwrap();
        std::os::unix::fs::symlink("main.rs", fx.join("repo/alias.rs")).unwrap();
        assert_ne!(compute_fixture_hash(&fx).unwrap(), rec.fixture_hash);
    }
}
