//! Upstream freshness of model weights.
//!
//! A model's results describe the exact files tested. Publishers replace files on Hugging Face
//! (a fixed quantization, an updated fine-tune), so the daemon re-checks each model's files
//! against the repo's `main` once our last check is older than [`RECHECK_AFTER`] (never-checked
//! files right away, so before a model's first run). If any file changed, the model is
//! re-tested on the new files: a new artifact is pinned to the new commit, the configs that
//! used the old one switch to it and start again at L1, and their runs are archived.

use crate::artifacts;
use crate::state::DaemonState;
use anyhow::{Result, bail};
use chrono::{DateTime, Utc};
use ms_core::db_ro;
use ms_core::types::{ArtifactRecord, ConfigStatus, ModelStatus};
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tracing::{info, warn};

/// Re-check an artifact's files once our last check is older than this.
pub const RECHECK_AFTER: chrono::TimeDelta = chrono::TimeDelta::hours(24);
/// After a failed check (network, HF outage), wait this long before trying that repo again.
const RETRY_AFTER_FAILURE: Duration = Duration::from_secs(3600);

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

/// Whether an artifact last checked at `checked_at` (RFC 3339; None: never) is due.
pub fn check_due(checked_at: Option<&str>, now: DateTime<Utc>) -> bool {
    match checked_at.map(DateTime::parse_from_rfc3339) {
        Some(Ok(t)) => now - t.to_utc() >= RECHECK_AFTER,
        _ => true,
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

/// An artifact whose files changed upstream, and the configs now re-testing the new files.
#[derive(Debug)]
#[allow(dead_code)]
pub struct Upgrade {
    pub old_artifact_id: String,
    pub config_ids: Vec<String>,
}

/// Compare every artifact in use (by a config that is not dropped, errored or skipped, of a
/// model that is not dropped) that is due ([`check_due`]) with its repo's `main`, and re-test
/// models whose files changed (`Db::upgrade_artifact`). One request per repo, plus one per
/// changed artifact whose weights are not on disk. A repo whose check fails is tried again
/// after [`RETRY_AFTER_FAILURE`]. Called by the serial worker between runs, so no run is using
/// an artifact while it is replaced; the caller unloads and deletes the old weights.
#[allow(dead_code)]
pub async fn refresh_upstream(
    st: &Arc<DaemonState>,
    retry_after: &mut HashMap<String, Instant>,
) -> Result<Vec<Upgrade>> {
    let (models, cfgs, arts, checked) = st
        .db
        .read(|conn| {
            Ok((
                db_ro::list_models(conn)?,
                db_ro::list_configs(conn)?,
                db_ro::list_artifacts(conn)?,
                db_ro::artifacts_upstream_checked(conn)?,
            ))
        })
        .await?;
    // Models taking part, or paused by the user (re-tested when resumed); not dropped,
    // errored or still resolving.
    let checkable: HashSet<&str> = models
        .iter()
        .filter(|m| {
            matches!(
                m.status,
                ModelStatus::Active | ModelStatus::Completed | ModelStatus::Paused
            )
        })
        .map(|m| m.id.as_str())
        .collect();
    let in_use: HashSet<&str> = cfgs
        .iter()
        .filter(|c| {
            checkable.contains(c.model_id.as_str())
                && !matches!(
                    c.status,
                    ConfigStatus::Dropped | ConfigStatus::Error | ConfigStatus::Skipped
                )
        })
        .map(|c| c.artifact_id.as_str())
        .collect();
    let now = Utc::now();
    let mut due_by_repo: HashMap<&str, Vec<&ArtifactRecord>> = HashMap::new();
    for a in &arts {
        if a.hf_repo == "local"
            || !in_use.contains(a.id.as_str())
            || !check_due(checked.get(&a.id).cloned().flatten().as_deref(), now)
            || retry_after
                .get(&a.hf_repo)
                .is_some_and(|t| Instant::now() < *t)
        {
            continue;
        }
        due_by_repo.entry(a.hf_repo.as_str()).or_default().push(a);
    }

    let mut upgrades = Vec::new();
    for (repo, due) in due_by_repo {
        let up = match fetch_main_revision(st, repo).await {
            Ok(up) => up,
            Err(e) => {
                warn!(repo, error = %e, "upstream check failed; trying again later");
                retry_after.insert(repo.to_string(), Instant::now() + RETRY_AFTER_FAILURE);
                continue;
            }
        };
        for art in due {
            let freshness = if art.hf_commit_sha == up.sha {
                Freshness::Current
            } else {
                match artifacts::pinned_manifest(&st.cfg, art).await {
                    Ok(Some(pinned)) => compare(art, &pinned, &up),
                    // The pinned commit is gone upstream (history rewritten): only the primary
                    // file's hash, recorded at resolve time, is still known.
                    Ok(None) => {
                        let pinned: HashMap<String, String> = art
                            .sha256
                            .iter()
                            .map(|h| (art.filename.clone(), h.clone()))
                            .collect();
                        compare(art, &pinned, &up)
                    }
                    Err(e) => {
                        warn!(repo, artifact_id = %art.id, error = %e, "upstream check failed; trying again later");
                        retry_after.insert(repo.to_string(), Instant::now() + RETRY_AFTER_FAILURE);
                        continue;
                    }
                }
            };
            // A failed write skips this artifact (checked again next pass); upgrades already
            // made are still returned, so the caller unloads and deletes their old weights.
            match freshness {
                Freshness::Current => {
                    if let Err(e) = st.db.set_artifact_upstream_checked(art.id.clone()).await {
                        warn!(artifact_id = %art.id, error = %e, "failed to record upstream check");
                    }
                }
                Freshness::Gone(files) => {
                    warn!(repo, artifact_id = %art.id, ?files, "model files no longer on Hugging Face; keeping the tested copy");
                    if let Err(e) = st.db.set_artifact_upstream_checked(art.id.clone()).await {
                        warn!(artifact_id = %art.id, error = %e, "failed to record upstream check");
                    }
                }
                Freshness::Changed(mut new) => {
                    if let Some(meta) = artifacts::remote_gguf_meta(
                        &st.cfg,
                        repo,
                        &new.hf_commit_sha,
                        &new.filename,
                    )
                    .await
                    {
                        new.gguf_meta = Some(meta);
                    }
                    let reason = format!(
                        "weights changed upstream ({} -> {}); re-testing from L1",
                        short(&art.hf_commit_sha),
                        short(&new.hf_commit_sha)
                    );
                    let new_id = new.id.clone();
                    let outcome = match st
                        .db
                        .upgrade_artifact(art.id.clone(), *new, reason.clone())
                        .await
                    {
                        Ok(o) => o,
                        Err(e) => {
                            warn!(artifact_id = %art.id, error = %e, "failed to switch to new upstream weights");
                            continue;
                        }
                    };
                    let config_ids = outcome.config_ids;
                    info!(
                        repo,
                        quant = %art.quantization,
                        old_artifact = %art.id,
                        new_artifact = %new_id,
                        configs = config_ids.len(),
                        "{reason}"
                    );
                    upgrades.push(Upgrade {
                        old_artifact_id: art.id.clone(),
                        config_ids,
                    });
                }
            }
        }
    }
    Ok(upgrades)
}

fn short(sha: &str) -> &str {
    &sha[..sha.len().min(8)]
}

#[cfg(test)]
mod tests {
    use super::*;
    use ms_core::types::{ArtifactFormat, ArtifactRecord};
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
            gguf_meta: Some(ms_core::types::GgufMeta {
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

    const S1: &str = "m-Q8_0-00001-of-00002.gguf";
    const S2: &str = "m-Q8_0-00002-of-00002.gguf";

    #[test]
    fn same_files_at_a_newer_commit_are_current() {
        // A README edit moves the commit; the weights did not change.
        let a = art("old", &[S1, S2]);
        let up = revision("new", &[(S1, 'a', 10), (S2, 'b', 20)]);
        assert!(matches!(
            compare(&a, &pinned(&[(S1, 'a'), (S2, 'b')]), &up),
            Freshness::Current
        ));
    }

    #[test]
    fn a_changed_shard_means_a_new_artifact_at_the_new_commit() {
        // The live case: AtomicChat replaced shard 1 of its Q8_0 after we downloaded it.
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
        // Review finding: the new file's sampling defaults are read from the new file, not
        // inherited from the old one's metadata.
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
        // Review finding: when the pinned commit is gone upstream (history rewritten) the only
        // pinned hash left is the primary file's (`ArtifactRecord::sha256`).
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
        // Nothing known at all: re-test on what is published now.
        assert!(matches!(
            compare(&a, &HashMap::new(), &up),
            Freshness::Changed(_)
        ));
    }

    #[test]
    fn checks_are_due_when_never_done_or_older_than_a_day() {
        let now = chrono::DateTime::parse_from_rfc3339("2026-12-12T08:00:00Z")
            .unwrap()
            .to_utc();
        assert!(check_due(None, now));
        assert!(check_due(Some("2026-12-11T07:59:00Z"), now));
        assert!(!check_due(Some("2026-12-11T08:01:00Z"), now));
        assert!(check_due(Some("not a time"), now));
    }
}
