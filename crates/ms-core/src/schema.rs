//! SQLite schema versioning and migrations.
//!
//! The version lives in `PRAGMA user_version`. `db_ro::SCHEMA_SQL` is the version-1 baseline
//! and never changes; every later change is a numbered entry in [`MIGRATIONS`]. A database
//! created before versioning existed (user_version 0, tables present) has the version-1 schema.
//!
//! Only msd migrates (at startup, before anything else touches the database), each migration in
//! its own transaction, after saving a consistent copy of the database next to it. msc opens the
//! database read-only and only checks that it understands the version.

use anyhow::{Context, Result, bail};
use rusqlite::Connection;
use std::path::{Path, PathBuf};

/// Schema changes after the version-1 baseline: (version, SQL). Versions are consecutive,
/// starting at 2. Never edit a released entry; add a new one.
pub const MIGRATIONS: &[(u32, &str)] = &[
    (
        2,
        // Run time budget (normalized clock) and an archive for runs that are re-run.
        "ALTER TABLE runs ADD COLUMN budget_policy TEXT;
     ALTER TABLE runs ADD COLUMN charged_secs REAL;
     CREATE TABLE superseded_runs (
         run_id            TEXT NOT NULL,
         config_id         TEXT NOT NULL,
         task_id           TEXT NOT NULL,
         repeat_idx        INTEGER NOT NULL,
         superseded_at     TEXT NOT NULL,
         reason            TEXT NOT NULL,
         run_json          TEXT NOT NULL,
         llm_requests_json TEXT NOT NULL
     );",
    ),
    (
        3,
        // The inference settings a run was measured under (model-card sampling, seed).
        "ALTER TABLE runs ADD COLUMN settings_stamp TEXT;
         ALTER TABLE runs ADD COLUMN settings_json TEXT;",
    ),
    (
        4,
        // When an artifact's files were last compared with its Hugging Face repo's `main`.
        "ALTER TABLE model_artifacts ADD COLUMN upstream_checked_at TEXT;",
    ),
    (
        5,
        // Whether a model was checked for a config on its most precise fitting quant (the
        // user's one-time decision for models already added; models added later chose their
        // quants themselves, so they start checked).
        "ALTER TABLE models ADD COLUMN precise_checked INTEGER NOT NULL DEFAULT 1;
         UPDATE models SET precise_checked = 0;",
    ),
    (
        6,
        // Runs stopped by the turn cap now have their own status, `turn_limit`; before, the
        // cap reused `loop_abort`. Relabel the past ones: a loop abort at or past its level's
        // cap (L1 40, L2 80, L3 150: the defaults, the only caps ever set). A real loop is
        // caught well before the cap (4 identical or 8 same-tool calls in a row).
        "UPDATE runs SET status = 'turn_limit'
          WHERE status = 'loop_abort'
            AND total_requests >= (SELECT CASE t.level WHEN 'L1' THEN 40 WHEN 'L2' THEN 80
                                                       ELSE 150 END
                                     FROM tasks t WHERE t.id = runs.task_id);",
    ),
];

/// The schema version this build reads and writes.
pub const SCHEMA_VERSION: u32 = latest_version(MIGRATIONS);

const fn latest_version(migrations: &[(u32, &str)]) -> u32 {
    let mut v = 1;
    let mut i = 0;
    while i < migrations.len() {
        v = migrations[i].0;
        i += 1;
    }
    v
}

/// What [`migrate`] did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MigrationReport {
    pub from: u32,
    pub to: u32,
    /// Copy of the database taken before the first migration, if any ran.
    pub backup: Option<PathBuf>,
}

fn user_version(conn: &Connection) -> Result<u32> {
    let v: i64 = conn.query_row("PRAGMA user_version", [], |r| r.get(0))?;
    Ok(u32::try_from(v).unwrap_or(0))
}

/// Bring the database to [`SCHEMA_VERSION`]. `db_path` (the database file) is where the
/// pre-migration copy is written; `None` skips it (tests, in-memory databases).
pub fn migrate(conn: &mut Connection, db_path: Option<&Path>) -> Result<MigrationReport> {
    migrate_with(conn, MIGRATIONS, db_path)
}

/// [`migrate`] with an explicit migration list (for tests).
pub fn migrate_with(
    conn: &mut Connection,
    migrations: &[(u32, &str)],
    db_path: Option<&Path>,
) -> Result<MigrationReport> {
    let latest = latest_version(migrations);
    let from = user_version(conn)?;
    if from > latest {
        bail!(
            "the database schema is version {from}, newer than this msd understands \
             (version {latest}); use an msd built from newer sources"
        );
    }
    // Version 0 is a new file or a database from before versioning: both get the baseline
    // (CREATE TABLE IF NOT EXISTS is a no-op on the latter). Only the latter holds data.
    let has_data = from > 0
        || conn.query_row(
            "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='models'",
            [],
            |r| r.get::<_, i64>(0),
        )? > 0;
    if from == 0 {
        conn.execute_batch(crate::db_ro::SCHEMA_SQL)
            .context("applying the version-1 schema")?;
        conn.pragma_update(None, "user_version", 1)?;
    }
    let base = from.max(1);
    let pending: Vec<&(u32, &str)> = migrations.iter().filter(|(v, _)| *v > base).collect();
    let mut backup = None;
    if !pending.is_empty()
        && has_data
        && let Some(path) = db_path
    {
        let copy = backup_path(path, base);
        let _ = std::fs::remove_file(&copy);
        conn.execute("VACUUM INTO ?1", [copy.to_string_lossy().as_ref()])
            .with_context(|| format!("saving a copy of the database to {}", copy.display()))?;
        backup = Some(copy);
    }
    let mut current = base;
    for (v, sql) in pending {
        if *v != current + 1 {
            bail!("schema migrations are not consecutive: {current} -> {v}");
        }
        let tx = conn.transaction()?;
        tx.execute_batch(sql)
            .with_context(|| format!("applying schema migration {v}"))?;
        tx.pragma_update(None, "user_version", v)?;
        tx.commit()?;
        current = *v;
    }
    Ok(MigrationReport {
        from,
        to: current,
        backup,
    })
}

/// Where the pre-migration copy of `db_path` at schema `version` goes.
pub fn backup_path(db_path: &Path, version: u32) -> PathBuf {
    let name = db_path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "modelseek.db".into());
    db_path.with_file_name(format!("{name}.v{version}.bak"))
}

/// For read-only users (msc): fail clearly if the database is on a schema this build does not
/// know. An older database is fine only while it has the same schema (version 0 = 1).
pub fn check_readable(conn: &Connection) -> Result<()> {
    let v = user_version(conn)?.max(1);
    if v > SCHEMA_VERSION {
        bail!(
            "the database schema is version {v}, newer than this msc understands \
             (version {SCHEMA_VERSION}); use an msc built from the same sources as msd"
        );
    }
    if v < SCHEMA_VERSION {
        bail!(
            "the database schema is version {v} and this msc expects {SCHEMA_VERSION}; \
             start the updated msd once (any msc command that talks to it) to upgrade it"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tables(conn: &Connection) -> Vec<String> {
        let mut st = conn
            .prepare("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
            .unwrap();
        st.query_map([], |r| r.get(0))
            .unwrap()
            .map(|r| r.unwrap())
            .collect()
    }

    #[test]
    fn fresh_database_gets_the_latest_schema() {
        let mut conn = Connection::open_in_memory().unwrap();
        let rep = migrate(&mut conn, None).unwrap();
        assert_eq!((rep.from, rep.to), (0, SCHEMA_VERSION));
        assert_eq!(user_version(&conn).unwrap(), SCHEMA_VERSION);
        assert!(tables(&conn).contains(&"runs".to_string()));
        check_readable(&conn).unwrap();
    }

    #[test]
    fn only_models_present_at_migration_await_the_precise_quant_check() {
        // Review finding: the precise-config pass must touch only the models the user
        // approved it for (those already added), never later ones added with an explicit
        // `--quant`.
        let mut conn = Connection::open_in_memory().unwrap();
        migrate_with(&mut conn, &MIGRATIONS[..3], None).unwrap();
        let add = |c: &Connection, id: &str| {
            c.execute(
                "INSERT INTO models (id, display_name, source_spec, status, added_at)
                 VALUES (?1, ?1, 'org/m', 'active', 'now')",
                [id],
            )
            .unwrap();
        };
        add(&conn, "old");
        migrate(&mut conn, None).unwrap();
        add(&conn, "new");
        let flag = |id: &str| -> i64 {
            conn.query_row(
                "SELECT precise_checked FROM models WHERE id = ?1",
                [id],
                |r| r.get(0),
            )
            .unwrap()
        };
        assert_eq!((flag("old"), flag("new")), (0, 1));
    }

    #[test]
    fn loop_aborts_at_the_turn_cap_are_relabeled_turn_limit() {
        // Live finding: every `loop_abort` in the campaign database was a run that reached its
        // level's turn cap (L1 40, L2 80, L3 150, the only caps ever used) while making
        // progress, not a tool-call loop.
        let mut conn = Connection::open_in_memory().unwrap();
        migrate_with(&mut conn, &MIGRATIONS[..4], None).unwrap();
        // Only run statuses matter here, not the config rows runs point at.
        conn.execute_batch("PRAGMA foreign_keys = OFF;").unwrap();
        for (id, level) in [("a", "L1"), ("b", "L2"), ("c", "L3")] {
            conn.execute(
                "INSERT INTO tasks (id, suite_name, level, category, weight, timeout_secs,
                                    fixture_hash, fixture_path)
                 VALUES (?1, 's', ?2, 'x', 1, 60, 'h', 'p')",
                [id, level],
            )
            .unwrap();
        }
        let run = |c: &Connection, id: &str, task: &str, status: &str, turns: i64| {
            c.execute(
                "INSERT INTO runs (id, config_id, task_id, repeat_idx, opencode_version,
                                   opencode_sha256, status, total_requests)
                 VALUES (?1, 'cfg', ?2, (SELECT COUNT(*) FROM runs), 'v', 'sha', ?3, ?4)",
                rusqlite::params![id, task, status, turns],
            )
            .unwrap();
        };
        run(&conn, "l1-cap", "a", "loop_abort", 40);
        run(&conn, "l2-cap", "b", "loop_abort", 80);
        run(&conn, "l3-cap", "c", "loop_abort", 150);
        run(&conn, "l3-loop", "c", "loop_abort", 64);
        run(&conn, "l2-loop", "b", "loop_abort", 30);
        run(&conn, "l3-done", "c", "completed", 150);
        migrate(&mut conn, None).unwrap();
        let status = |id: &str| -> String {
            conn.query_row("SELECT status FROM runs WHERE id = ?1", [id], |r| r.get(0))
                .unwrap()
        };
        assert_eq!(status("l1-cap"), "turn_limit");
        assert_eq!(status("l2-cap"), "turn_limit");
        assert_eq!(status("l3-cap"), "turn_limit");
        assert_eq!(status("l3-loop"), "loop_abort");
        assert_eq!(status("l2-loop"), "loop_abort");
        assert_eq!(status("l3-done"), "completed");
    }

    #[test]
    fn database_from_before_versioning_is_kept_and_upgraded() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("modelseek.db");
        let mut conn = Connection::open(&path).unwrap();
        conn.execute_batch(crate::db_ro::SCHEMA_SQL).unwrap();
        conn.execute(
            "INSERT INTO models (id, display_name, source_spec, status, added_at)
             VALUES ('m', 'm', 'org/m', 'active', 'now')",
            [],
        )
        .unwrap();
        let migs: &[(u32, &str)] = &[(2, "ALTER TABLE models ADD COLUMN note TEXT;")];
        let rep = migrate_with(&mut conn, migs, Some(&path)).unwrap();
        assert_eq!((rep.from, rep.to), (0, 2));
        let note: Option<String> = conn
            .query_row("SELECT note FROM models WHERE id='m'", [], |r| r.get(0))
            .unwrap();
        assert_eq!(note, None, "existing rows survive and gain the new column");
        let copy = rep
            .backup
            .expect("a copy is saved before migrating real data");
        let saved = Connection::open(&copy).unwrap();
        let n: i64 = saved
            .query_row("SELECT COUNT(*) FROM models", [], |r| r.get(0))
            .unwrap();
        assert_eq!(n, 1);
        assert_eq!(user_version(&saved).unwrap(), 1);

        // Running again changes nothing and takes no new copy.
        let again = migrate_with(&mut conn, migs, Some(&path)).unwrap();
        assert_eq!((again.from, again.to, again.backup), (2, 2, None));
    }

    #[test]
    fn a_failing_migration_leaves_the_database_unchanged() {
        let mut conn = Connection::open_in_memory().unwrap();
        migrate_with(&mut conn, &[], None).unwrap();
        let migs: &[(u32, &str)] = &[
            (2, "ALTER TABLE models ADD COLUMN a TEXT;"),
            (
                3,
                "ALTER TABLE models ADD COLUMN b TEXT; ALTER TABLE nope ADD COLUMN c TEXT;",
            ),
        ];
        assert!(migrate_with(&mut conn, migs, None).is_err());
        assert_eq!(
            user_version(&conn).unwrap(),
            2,
            "migration 2 committed, 3 rolled back"
        );
        assert!(conn.prepare("SELECT b FROM models").is_err());
    }

    #[test]
    fn newer_databases_are_refused() {
        let mut conn = Connection::open_in_memory().unwrap();
        migrate(&mut conn, None).unwrap();
        conn.pragma_update(None, "user_version", SCHEMA_VERSION + 1)
            .unwrap();
        let err = migrate(&mut conn, None).unwrap_err().to_string();
        assert!(err.contains("newer"), "{err}");
        assert!(
            check_readable(&conn)
                .unwrap_err()
                .to_string()
                .contains("newer")
        );
    }

    #[test]
    fn migration_versions_are_consecutive() {
        for (want, (v, _)) in (2..).zip(MIGRATIONS.iter()) {
            assert_eq!(*v, want);
        }
    }
}
