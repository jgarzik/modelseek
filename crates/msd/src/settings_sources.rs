//! Where each model's sampling settings come from, brought into our own data: the GGUF's own
//! defaults (stored with the artifact's GGUF metadata) and the base model's
//! `generation_config.json` (cached under `<data_root>/cache/generation-config/`). Combined with
//! the card overrides by [`ms_core::model_settings::resolve`].

use crate::artifacts;
use crate::db::Db;
use anyhow::{Result, bail};
use ms_core::config::MsConfig;
use ms_core::model_settings::{ModelSettings, RunSettings, Sampling};
use ms_core::types::{ArtifactRecord, ConfigRecord};
use std::path::PathBuf;
use std::time::Duration;
use tracing::warn;

/// The sampling values in a `generation_config.json` (`do_sample` is not applied: llama.cpp
/// always samples, and every card in use gives sampling values).
pub fn parse_generation_config(v: &serde_json::Value) -> Sampling {
    let f = |k: &str| {
        v.get(k)
            .and_then(serde_json::Value::as_f64)
            .map(|x| x as f32)
    };
    Sampling {
        temperature: f("temperature"),
        top_p: f("top_p"),
        top_k: v
            .get("top_k")
            .and_then(serde_json::Value::as_i64)
            .map(|k| k.clamp(0, i64::from(i32::MAX)) as i32),
        min_p: f("min_p"),
        presence_penalty: f("presence_penalty"),
        repetition_penalty: f("repetition_penalty"),
    }
}

/// The Hugging Face repo of a card entry's `source` URL.
fn source_repo(m: &ModelSettings) -> Option<String> {
    let path = m.source.strip_prefix("https://huggingface.co/")?;
    let repo: Vec<&str> = path.trim_end_matches('/').split('/').take(2).collect();
    (repo.len() == 2 && repo.iter().all(|p| !p.is_empty())).then(|| repo.join("/"))
}

fn gen_config_cache(cfg: &MsConfig, repo: &str) -> PathBuf {
    cfg.data_root
        .join("cache")
        .join("generation-config")
        .join(format!("{}.json", repo.replace('/', "__")))
}

/// Whether an HTTP status settles that a generation_config.json cannot be had (missing, or a
/// gated repo we have no access to), as opposed to a failure worth retrying.
fn gen_config_absent(s: reqwest::StatusCode) -> bool {
    s.is_client_error() && s != reqwest::StatusCode::TOO_MANY_REQUESTS
}

/// The base model's generation_config.json sampling values: Ok(default) when the model has no
/// card entry, or its repo has no such file or is gated to us; Err when it could not be fetched
/// (not cached, so it is tried again). Fetched once and cached.
pub async fn generation_config(cfg: &MsConfig, model: Option<&ModelSettings>) -> Result<Sampling> {
    let Some(repo) = model.and_then(source_repo) else {
        return Ok(Sampling::default());
    };
    let path = gen_config_cache(cfg, &repo);
    if let Ok(raw) = std::fs::read(&path) {
        return Ok(serde_json::from_slice(&raw)?);
    }
    let (client, token) = artifacts::build_hf_client(cfg)?;
    let url = format!("https://huggingface.co/{repo}/resolve/main/generation_config.json");
    let resp = artifacts::apply_auth(client.get(&url).timeout(Duration::from_secs(30)), &token)
        .send()
        .await?;
    let sampling = match resp.status() {
        s if s.is_success() => parse_generation_config(&resp.json().await?),
        s if gen_config_absent(s) => {
            warn!(repo, status = %s, "no generation_config.json available; using the other sources");
            Sampling::default()
        }
        s => bail!("generation_config.json of {repo}: HTTP {s}"),
    };
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    // A temp name of our own: runs of one model on two devices may fetch at the same time.
    let tmp = path.with_extension(format!("json.{}.tmp", uuid::Uuid::new_v4()));
    std::fs::write(&tmp, serde_json::to_vec_pretty(&sampling)?)?;
    if let Err(e) = std::fs::rename(&tmp, &path) {
        let _ = std::fs::remove_file(&tmp);
        if !path.exists() {
            return Err(e.into());
        }
    }
    Ok(sampling)
}

/// The GGUF's own sampling defaults for `art`: from its stored metadata, or read once from the
/// whole header of the file on disk and stored. None: not known (not read yet and the weights
/// are not on disk; a range read of the header on Hugging Face would usually be cut short).
pub async fn gguf_sampling(db: &Db, art: &ArtifactRecord) -> Option<Sampling> {
    if let Some(s) = art.gguf_meta.as_ref().and_then(|m| m.sampling) {
        return Some(s);
    }
    let path = std::path::PathBuf::from(art.local_path.as_deref()?);
    let sampling = tokio::task::spawn_blocking(move || artifacts::read_local_gguf_header(&path))
        .await
        .ok()?
        .ok()?
        .sampling?;
    if let Err(e) = db
        .set_artifact_gguf_sampling(art.id.clone(), sampling)
        .await
    {
        warn!(artifact_id = %art.id, error = %e, "failed to store GGUF sampling defaults");
    }
    Some(sampling)
}

/// A config's current settings and the GGUF defaults they were resolved from.
#[derive(Debug, Clone)]
pub struct CurrentSettings {
    pub settings: RunSettings,
    pub gguf: Sampling,
}

/// The settings a config's runs use now (seed `seed`). None if a source could not be read
/// (GGUF header or generation_config.json unreachable).
pub async fn current_settings(
    cfg: &MsConfig,
    db: &Db,
    config: &ConfigRecord,
    art: &ArtifactRecord,
    seed: i64,
) -> Option<CurrentSettings> {
    let model = crate::hopper::config_model_settings(&config.model_id, &art.hf_repo);
    let gguf = gguf_sampling(db, art).await?;
    let gen_config = match generation_config(cfg, model.as_ref()).await {
        Ok(g) => g,
        Err(e) => {
            warn!(model_id = %config.model_id, error = %e, "generation_config.json unavailable");
            return None;
        }
    };
    Some(CurrentSettings {
        settings: RunSettings::resolved(model.as_ref(), &gguf, Some(&gen_config), seed),
        gguf,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generation_config_values_are_read_and_do_sample_ignored() {
        let v = serde_json::json!({
            "do_sample": true, "temperature": 0.7, "top_p": 0.8, "top_k": 20,
            "repetition_penalty": 1.05, "eos_token_id": [1, 2]
        });
        let s = parse_generation_config(&v);
        assert_eq!(
            (
                s.temperature,
                s.top_p,
                s.top_k,
                s.repetition_penalty,
                s.min_p
            ),
            (Some(0.7), Some(0.8), Some(20), Some(1.05), None)
        );
        assert_eq!(
            parse_generation_config(&serde_json::json!({"temperature": 1.0})).top_k,
            None
        );
    }

    #[test]
    fn a_gated_or_missing_generation_config_is_settled_not_retried() {
        // Review finding: Gemma's base repo is gated (401/403 without a token); treating that
        // as "try again" left its settings unknown forever and refetched on every run.
        use reqwest::StatusCode;
        for s in [
            StatusCode::NOT_FOUND,
            StatusCode::UNAUTHORIZED,
            StatusCode::FORBIDDEN,
        ] {
            assert!(gen_config_absent(s), "{s}");
        }
        for s in [StatusCode::TOO_MANY_REQUESTS, StatusCode::BAD_GATEWAY] {
            assert!(!gen_config_absent(s), "{s}");
        }
    }

    #[test]
    fn card_source_urls_name_the_base_repo() {
        let m = |src: &str| ModelSettings {
            source: src.into(),
            ..ModelSettings::default()
        };
        assert_eq!(
            source_repo(&m("https://huggingface.co/Qwen/Qwen4-35B-A3B")).as_deref(),
            Some("Qwen/Qwen4-35B-A3B")
        );
        assert_eq!(
            source_repo(&m("https://huggingface.co/google/gemma-4-26B-A4B-it/")).as_deref(),
            Some("google/gemma-4-26B-A4B-it")
        );
        assert_eq!(source_repo(&m("https://example.com/x/y")), None);
        assert_eq!(source_repo(&m("https://huggingface.co/onlyorg")), None);
    }
}
