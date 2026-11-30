use crate::db::Db;
use crate::hw;
use crate::logs::dir_size_bytes;
use crate::state::DaemonState;
use anyhow::{Context, Result, bail};
use chrono::Utc;
use futures_util::StreamExt;
use ms_core::config::MsConfig;
use ms_core::db_ro;
use ms_core::ipc::{GcRequest, GcResponse, RunsQuery};
use ms_core::scoring::{SortMode, score_configs};
use ms_core::types::{
    ActivePhase, ArtifactFormat, ArtifactRecord, GgufMeta, compute_artifact_id,
};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Cursor, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use tracing::{info, warn};

const GIB: u64 = 1024 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParsedModelSpec {
    LocalFile(PathBuf),
    HfRepo {
        repo: String,
        explicit_quant_or_file: Option<String>,
    },
}

pub fn parse_model_spec(raw: &str) -> Result<ParsedModelSpec> {
    let s = raw.trim();
    if let Some(p) = s.strip_prefix("file://") {
        return Ok(ParsedModelSpec::LocalFile(PathBuf::from(p)));
    }
    if s.starts_with('/') || s.starts_with("./") {
        return Ok(ParsedModelSpec::LocalFile(PathBuf::from(s)));
    }
    // Direct HuggingFace URL
    if let Some(rest) = s
        .strip_prefix("https://huggingface.co/")
        .or_else(|| s.strip_prefix("http://huggingface.co/"))
    {
        let parts: Vec<&str> = rest.trim_end_matches('/').split('/').collect();
        if parts.len() >= 2 {
            let repo = format!("{}/{}", parts[0], parts[1]);
            let file = if parts.len() >= 5 && (parts[2] == "blob" || parts[2] == "resolve") {
                Some(parts[4..].join("/"))
            } else {
                None
            };
            return Ok(ParsedModelSpec::HfRepo {
                repo,
                explicit_quant_or_file: file,
            });
        }
        bail!("invalid HuggingFace URL: '{s}'");
    }
    // owner/repo:QUANT_OR_FILE
    if let Some((repo, quant)) = s.split_once(':')
        && repo.contains('/') {
            return Ok(ParsedModelSpec::HfRepo {
                repo: repo.to_string(),
                explicit_quant_or_file: Some(quant.to_string()),
            });
        }
    if s.contains('/') {
        return Ok(ParsedModelSpec::HfRepo {
            repo: s.to_string(),
            explicit_quant_or_file: None,
        });
    }
    bail!("unrecognized model spec '{s}'; expected owner/repo[:QUANT], HF URL, or file:///path.gguf")
}

#[derive(Debug, Deserialize)]
struct HfModelInfo {
    id: String,
    #[serde(default)]
    sha: Option<String>,
}

#[derive(Debug, Deserialize)]
struct HfTreeEntry {
    path: String,
    #[serde(default)]
    size: u64,
    #[serde(default)]
    lfs: Option<HfLfsInfo>,
}

#[derive(Debug, Deserialize)]
struct HfLfsInfo {
    oid: String,
    #[serde(default)]
    size: u64,
}

#[derive(Debug, Clone)]
struct CandidateGguf {
    hf_repo: String,
    commit_sha: String,
    primary_filename: String,
    shard_files: Vec<String>,
    quantization: String,
    total_size_bytes: u64,
    primary_oid: Option<String>,
}

fn build_hf_client(cfg: &MsConfig) -> Result<(reqwest::Client, Option<String>)> {
    let client = reqwest::Client::builder()
        .user_agent("modelseek/0.1")
        .build()?;
    Ok((client, cfg.resolve_hf_token()))
}

fn apply_auth(rb: reqwest::RequestBuilder, token: &Option<String>) -> reqwest::RequestBuilder {
    if let Some(t) = token {
        rb.bearer_auth(t)
    } else {
        rb
    }
}

/// Resolve a user model spec into 1+ concrete ArtifactRecords (metadata only, no weight download).
pub async fn resolve_model_artifacts(
    cfg: &MsConfig,
    model_id: &str,
    source_spec: &str,
    requested_quants: &[String],
) -> Result<Vec<ArtifactRecord>> {
    let parsed = parse_model_spec(source_spec)?;
    match parsed {
        ParsedModelSpec::LocalFile(path) => {
            let abs = fs::canonicalize(&path)
                .with_context(|| format!("local model file not found: {}", path.display()))?;
            let file_size = fs::metadata(&abs)?.len();
            let filename = abs
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("local.gguf")
                .to_string();
            let quant = detect_quant_from_filename(&filename).unwrap_or_else(|| "LOCAL".to_string());
            let abs_clone = abs.clone();
            let (gguf_meta, sha256) = tokio::task::spawn_blocking(move || -> Result<(Option<GgufMeta>, String)> {
                let mut f = File::open(&abs_clone)?;
                let mut head = vec![0u8; 512 * 1024];
                let n = f.read(&mut head)?;
                head.truncate(n);
                let gmeta = parse_gguf_header(&head).ok();
                // Hash first 512 KiB + file size for fast local ID without blocking on 30 GB read
                let mut h = Sha256::new();
                h.update(&head);
                h.update(file_size.to_le_bytes());
                Ok((gmeta, hex::encode(h.finalize())))
            })
            .await??;

            let id = compute_artifact_id("local", &sha256[..16], &filename);
            Ok(vec![ArtifactRecord {
                id,
                model_id: model_id.to_string(),
                hf_repo: "local".to_string(),
                hf_commit_sha: sha256[..16].to_string(),
                filename,
                shard_files: vec![],
                format: ArtifactFormat::Gguf,
                quantization: quant,
                size_bytes: file_size,
                gguf_meta,
                local_path: Some(abs.to_string_lossy().to_string()),
                sha256: Some(sha256),
                fetched_at: Some(Utc::now().to_rfc3339()),
            }])
        }
        ParsedModelSpec::HfRepo {
            repo,
            explicit_quant_or_file,
        } => {
            let (client, token) = build_hf_client(cfg)?;
            let quants: Vec<String> = if let Some(ref eq) = explicit_quant_or_file {
                vec![eq.clone()]
            } else if !requested_quants.is_empty() {
                requested_quants.to_vec()
            } else {
                cfg.default_quants.clone()
            };

            // 1. Check whether `repo` itself contains GGUF files
            let mut target_repos = vec![repo.clone()];
            let mut found_candidates = Vec::new();
            let mut base_config_meta: Option<GgufMeta> = None;

            if let Ok(cands) = fetch_repo_gguf_candidates(&client, &token, &repo).await
                && !cands.is_empty() {
                    found_candidates = cands;
                }

            // 2. If base repo has no GGUFs, fetch base config.json for fallback arch metadata
            //    and search official author + trusted quantizers for `<author>/<model_name>-GGUF`.
            let best_mode = quants.len() == 1 && quants[0].eq_ignore_ascii_case("best");
            if found_candidates.is_empty() {
                base_config_meta = fetch_hf_config_json_meta(&client, &token, &repo).await.ok().flatten();
                let mut repo_parts = repo.split('/');
                let base_org = repo_parts.next().unwrap_or("");
                let short_name = repo_parts.next().unwrap_or(&repo);
                target_repos.clear();
                if !base_org.is_empty() {
                    target_repos.push(format!("{base_org}/{short_name}-GGUF"));
                }
                for author in &cfg.trusted_quantizers {
                    let cand = format!("{author}/{short_name}-GGUF");
                    if !target_repos.iter().any(|r| r.eq_ignore_ascii_case(&cand)) {
                        target_repos.push(cand);
                    }
                }
                for cand_repo in &target_repos {
                    if let Ok(cands) = fetch_repo_gguf_candidates(&client, &token, cand_repo).await
                        && !cands.is_empty() {
                            if best_mode {
                                // Prefer a trusted repo offering a real quant menu (>= 3 quants)
                                // over a single-file repo (e.g., Q8_0-only), keeping the richest
                                // fallback seen so far.
                                if cands.len() >= 3 {
                                    info!(base = %repo, gguf_repo = %cand_repo, count = cands.len(), "resolved trusted GGUF repo");
                                    found_candidates = cands;
                                    break;
                                } else if cands.len() > found_candidates.len() {
                                    found_candidates = cands;
                                }
                            } else {
                                let has_match = quants
                                    .iter()
                                    .any(|q| select_candidate_for_quant(&cands, q).is_some());
                                if has_match {
                                    info!(base = %repo, gguf_repo = %cand_repo, count = cands.len(), "resolved trusted GGUF repo");
                                    found_candidates = cands;
                                    break;
                                } else if found_candidates.is_empty() {
                                    found_candidates = cands;
                                }
                            }
                        }
                }
                // 3. Fallback: general HF Hub search with gguf filter
                if found_candidates.is_empty()
                    && let Ok(search_repos) = search_hf_gguf_repos(&client, &token, short_name, &cfg.trusted_quantizers).await {
                        for cand_repo in search_repos {
                            if let Ok(cands) = fetch_repo_gguf_candidates(&client, &token, &cand_repo).await
                                && !cands.is_empty() {
                                    found_candidates = cands;
                                    break;
                                }
                        }
                    }
            }

            if found_candidates.is_empty() {
                bail!("no GGUF artifacts found for '{repo}' (checked base repo and trusted quantizers)");
            }

            let mut artifacts = Vec::new();
            let mut seen_ids = HashSet::new();
            if best_mode {
                // Return all recognized GGUF quant candidates sorted highest-precision first,
                // reusing one remote GGUF header probe for shared architecture metadata.
                let mut ranked_cands: Vec<&CandidateGguf> = found_candidates
                    .iter()
                    .filter(|c| ms_core::scoring::quant_rank(&c.quantization) > 0)
                    .collect();
                ranked_cands.sort_by_key(|c| {
                    (
                        std::cmp::Reverse(ms_core::scoring::quant_rank(&c.quantization)),
                        std::cmp::Reverse(c.total_size_bytes),
                    )
                });
                let mut shared_gmeta = if let Some(first) = ranked_cands.first() {
                    fetch_remote_gguf_header(
                        &client,
                        &token,
                        &first.hf_repo,
                        &first.commit_sha,
                        &first.primary_filename,
                    )
                    .await
                    .ok()
                } else {
                    None
                };
                if let Some(ref base_m) = base_config_meta {
                    let m = shared_gmeta.get_or_insert_with(GgufMeta::default);
                    if m.n_layers.is_none() { m.n_layers = base_m.n_layers; }
                    if m.kv_layers.is_none() { m.kv_layers = base_m.kv_layers; }
                    if m.n_kv_heads.is_none() { m.n_kv_heads = base_m.n_kv_heads; }
                    if m.head_dim.is_none() { m.head_dim = base_m.head_dim; }
                    if m.kv_latent_dim.is_none() { m.kv_latent_dim = base_m.kv_latent_dim; }
                    if m.context_length.is_none() { m.context_length = base_m.context_length; }
                }
                for cand in ranked_cands {
                    let id = compute_artifact_id(&cand.hf_repo, &cand.commit_sha, &cand.primary_filename);
                    if !seen_ids.insert(id.clone()) {
                        continue;
                    }
                    artifacts.push(ArtifactRecord {
                        id,
                        model_id: model_id.to_string(),
                        hf_repo: cand.hf_repo.clone(),
                        hf_commit_sha: cand.commit_sha.clone(),
                        filename: cand.primary_filename.clone(),
                        shard_files: cand.shard_files.clone(),
                        format: ArtifactFormat::Gguf,
                        quantization: cand.quantization.clone(),
                        size_bytes: cand.total_size_bytes,
                        gguf_meta: shared_gmeta.clone(),
                        local_path: None,
                        sha256: cand.primary_oid.clone(),
                        fetched_at: None,
                    });
                }
            } else {
                for q in &quants {
                    let Some(cand) = select_candidate_for_quant(&found_candidates, q) else {
                        warn!(repo = %repo, quant = %q, "requested quantization not found in resolved GGUF repo");
                        continue;
                    };
                    let id = compute_artifact_id(&cand.hf_repo, &cand.commit_sha, &cand.primary_filename);
                    if !seen_ids.insert(id.clone()) {
                        continue;
                    }

                    // Read GGUF header via HTTP Range request (first 256 KiB) for exact KV cache & template hash
                    let mut gmeta = fetch_remote_gguf_header(&client, &token, &cand.hf_repo, &cand.commit_sha, &cand.primary_filename)
                        .await
                        .ok();
                    if let Some(ref base_m) = base_config_meta {
                        let m = gmeta.get_or_insert_with(GgufMeta::default);
                        if m.n_layers.is_none() { m.n_layers = base_m.n_layers; }
                        if m.kv_layers.is_none() { m.kv_layers = base_m.kv_layers; }
                        if m.n_kv_heads.is_none() { m.n_kv_heads = base_m.n_kv_heads; }
                        if m.head_dim.is_none() { m.head_dim = base_m.head_dim; }
                        if m.kv_latent_dim.is_none() { m.kv_latent_dim = base_m.kv_latent_dim; }
                        if m.context_length.is_none() { m.context_length = base_m.context_length; }
                    }

                    artifacts.push(ArtifactRecord {
                        id,
                        model_id: model_id.to_string(),
                        hf_repo: cand.hf_repo.clone(),
                        hf_commit_sha: cand.commit_sha.clone(),
                        filename: cand.primary_filename.clone(),
                        shard_files: cand.shard_files.clone(),
                        format: ArtifactFormat::Gguf,
                        quantization: cand.quantization.clone(),
                        size_bytes: cand.total_size_bytes,
                        gguf_meta: gmeta,
                        local_path: None,
                        sha256: cand.primary_oid.clone(),
                        fetched_at: None,
                    });
                }
            }

            if artifacts.is_empty() {
                bail!(
                    "none of requested quantizations {:?} matched available files in '{}'",
                    quants,
                    found_candidates[0].hf_repo
                );
            }
            Ok(artifacts)
        }
    }
}

async fn fetch_repo_gguf_candidates(
    client: &reqwest::Client,
    token: &Option<String>,
    repo: &str,
) -> Result<Vec<CandidateGguf>> {
    let info_url = format!("https://huggingface.co/api/models/{repo}");
    let resp = apply_auth(client.get(&info_url), token).send().await?;
    if !resp.status().is_success() {
        bail!("HF model lookup {} returned {}", repo, resp.status());
    }
    let info: HfModelInfo = resp.json().await?;
    let commit_sha = info.sha.unwrap_or_else(|| "main".to_string());

    let tree_url = format!("https://huggingface.co/api/models/{repo}/tree/{commit_sha}?recursive=1");
    let tree_resp = apply_auth(client.get(&tree_url), token).send().await?;
    if !tree_resp.status().is_success() {
        bail!("HF tree lookup {} returned {}", repo, tree_resp.status());
    }
    let entries: Vec<HfTreeEntry> = tree_resp.json().await?;
    Ok(group_gguf_entries(repo, &commit_sha, entries))
}

fn group_gguf_entries(
    repo: &str,
    commit_sha: &str,
    entries: Vec<HfTreeEntry>,
) -> Vec<CandidateGguf> {
    // Group split GGUF shards (`foo-Q4_K_M-00001-of-00002.gguf`) by base stem;
    // keep single-file GGUFs directly. Skip mmproj vision adapters.
    let mut groups: HashMap<String, Vec<HfTreeEntry>> = HashMap::new();
    for e in entries {
        let lower = e.path.to_ascii_lowercase();
        let fname = lower.rsplit('/').next().unwrap_or(&lower);
        if !lower.ends_with(".gguf")
            || lower.contains("mmproj")
            || lower.contains("imatrix")
            || lower.contains("dspark")
            || lower.contains("dflash")
            || lower.contains("eagle")
            || lower.contains("medusa")
            || lower.contains("speculat")
            || lower.contains("draft")
            || fname.starts_with("mtp-")
            || fname.starts_with("mtp_")
            || lower.contains("-mtp-")
            || lower.contains("_mtp_")
        {
            continue;
        }
        let stem = strip_shard_suffix(&e.path);
        groups.entry(stem).or_default().push(e);
    }

    let mut out = Vec::new();
    for (_stem, mut files) in groups {
        files.sort_by(|a, b| a.path.cmp(&b.path));
        let primary = &files[0];
        let quant = detect_quant_from_filename(&primary.path).unwrap_or_else(|| "UNKNOWN".to_string());
        let total_size: u64 = files
            .iter()
            .map(|f| f.lfs.as_ref().map(|l| l.size).filter(|&s| s > 0).unwrap_or(f.size))
            .sum();
        let shard_files = if files.len() > 1 {
            files.iter().map(|f| f.path.clone()).collect()
        } else {
            vec![]
        };
        out.push(CandidateGguf {
            hf_repo: repo.to_string(),
            commit_sha: commit_sha.to_string(),
            primary_filename: primary.path.clone(),
            shard_files,
            quantization: quant,
            total_size_bytes: total_size,
            primary_oid: primary.lfs.as_ref().map(|l| l.oid.clone()),
        });
    }
    // Drop auxiliary tiny outlier GGUFs (< 10% of the largest GGUF in the same repo, e.g.
    // unnamed speculative-decoding draft heads or adapters) when multiple files exist.
    if out.len() > 1 {
        let max_size = out.iter().map(|c| c.total_size_bytes).max().unwrap_or(0);
        if max_size > 0 {
            out.retain(|c| c.total_size_bytes.saturating_mul(10) >= max_size);
        }
    }
    out.sort_by(|a, b| a.primary_filename.cmp(&b.primary_filename));
    out
}

fn strip_shard_suffix(path: &str) -> String {
    // Matches `...-00001-of-00002.gguf`
    if let Some(base) = path.strip_suffix(".gguf")
        && let Some(idx) = base.rfind("-of-") {
            let before_of = &base[..idx];
            if let Some(dash) = before_of.rfind('-') {
                let num1 = &before_of[dash + 1..];
                let num2 = &base[idx + 4..];
                if num1.len() == 5
                    && num2.len() == 5
                    && num1.chars().all(|c| c.is_ascii_digit())
                    && num2.chars().all(|c| c.is_ascii_digit())
                {
                    return format!("{}.gguf", &before_of[..dash]);
                }
            }
        }
    path.to_string()
}

fn select_candidate_for_quant<'a>(
    candidates: &'a [CandidateGguf],
    requested: &str,
) -> Option<&'a CandidateGguf> {
    let req_up = requested.trim().to_ascii_uppercase();
    // 1. Exact filename match
    if let Some(c) = candidates
        .iter()
        .find(|c| c.primary_filename.eq_ignore_ascii_case(requested))
    {
        return Some(c);
    }
    // 2. Exact quantization match (prefer non-UD / standard filename first, then shortest name)
    let mut matches: Vec<&CandidateGguf> = candidates
        .iter()
        .filter(|c| c.quantization.eq_ignore_ascii_case(&req_up))
        .collect();
    matches.sort_by_key(|c| {
        let is_ud = c.primary_filename.to_ascii_uppercase().contains("-UD-");
        (is_ud, c.primary_filename.len())
    });
    if let Some(first) = matches.first() {
        return Some(*first);
    }
    // 3. Substring match on filename (e.g. `UD-Q6_K_XL`)
    candidates
        .iter()
        .find(|c| c.primary_filename.to_ascii_uppercase().contains(&req_up))
}

pub fn detect_quant_from_filename(filename: &str) -> Option<String> {
    let upper = filename.to_ascii_uppercase();
    // Order longest/most-specific patterns first
    const KNOWN: &[&str] = &[
        "UD-Q8_K_XL", "UD-Q8_K_L",
        "UD-Q6_K_XL", "UD-Q6_K_L", "UD-Q6_K_M", "UD-Q6_K",
        "UD-Q5_K_XL", "UD-Q5_K_M", "UD-Q5_K_S",
        "UD-Q4_K_XL", "UD-Q4_K_M", "UD-Q4_K_S",
        "UD-IQ4_NL", "UD-IQ4_XS",
        "UD-Q3_K_XL", "UD-Q3_K_M", "UD-Q3_K_S",
        "UD-IQ3_XXS", "UD-IQ3_XS", "UD-IQ3_M", "UD-IQ3_S",
        "UD-Q2_K_XL", "UD-IQ2_XXS", "UD-IQ2_XS", "UD-IQ2_M",
        "UD-IQ1_M", "UD-IQ1_S",
        "MXFP4_MOE",
        "IQ4_NL", "IQ4_XS", "IQ3_XXS", "IQ3_XS", "IQ3_M", "IQ3_S",
        "IQ2_XXS", "IQ2_XS", "IQ2_M", "IQ1_M", "IQ1_S",
        "Q8_0", "Q6_K", "Q5_K_M", "Q5_K_S", "Q5_K_L", "Q5_0", "Q5_1",
        "Q4_K_M", "Q4_K_S", "Q4_K_L", "Q4_0", "Q4_1",
        "Q3_K_XL", "Q3_K_L", "Q3_K_M", "Q3_K_S",
        "Q2_K_L", "Q2_K", "Q1_0", "FP8", "BF16", "F16", "F32",
    ];
    for &pat in KNOWN {
        if upper.contains(pat) {
            return Some(pat.to_string());
        }
    }
    None
}

async fn search_hf_gguf_repos(
    client: &reqwest::Client,
    token: &Option<String>,
    query: &str,
    trusted: &[String],
) -> Result<Vec<String>> {
    let url = format!(
        "https://huggingface.co/api/models?search={}&filter=gguf&sort=downloads&direction=-1&limit=15",
        query
    );
    let resp = apply_auth(client.get(&url), token).send().await?;
    if !resp.status().is_success() {
        return Ok(vec![]);
    }
    let items: Vec<HfModelInfo> = resp.json().await?;
    let q_low = query.to_ascii_lowercase();
    let mut ranked: Vec<(bool, bool, String)> = items
        .into_iter()
        .map(|m| {
            let author = m.id.split('/').next().unwrap_or("");
            let is_trusted = trusted.iter().any(|t| t.eq_ignore_ascii_case(author));
            let id_low = m.id.to_ascii_lowercase();
            let is_remix = ["abliterated", "uncensored", "heretic", "-mtp-", "-apex-"]
                .iter()
                .any(|kw| id_low.contains(kw) && !q_low.contains(kw));
            (!is_remix, is_trusted, m.id)
        })
        .collect();
    ranked.sort_by_key(|a| (std::cmp::Reverse(a.0), std::cmp::Reverse(a.1)));
    Ok(ranked.into_iter().map(|(_, _, id)| id).collect())
}

async fn fetch_hf_config_json_meta(
    client: &reqwest::Client,
    token: &Option<String>,
    repo: &str,
) -> Result<Option<GgufMeta>> {
    let url = format!("https://huggingface.co/{repo}/resolve/main/config.json");
    let resp = apply_auth(client.get(&url), token).send().await?;
    if !resp.status().is_success() {
        return Ok(None);
    }
    let root: serde_json::Value = resp.json().await?;
    Ok(Some(parse_hf_config_json(&root)))
}

pub fn parse_hf_config_json(root: &serde_json::Value) -> GgufMeta {
    // Multimodal checkpoints (Qwen3.5/3.6/3.8, Gemma-4, Devstral-2, Inkling-2) nest LLM
    // geometry under `text_config`.
    let v = root.get("text_config").filter(|x| x.is_object()).unwrap_or(root);
    let n_layers = v.get("num_hidden_layers").and_then(|x| x.as_u64()).map(|x| x as u32);
    // Hybrid linear/sliding-window models list per-layer types; only `full_attention`
    // layers maintain an O(ctx) KV cache.
    let kv_layers = v
        .get("layer_types")
        .and_then(|x| x.as_array())
        .map(|arr| {
            arr.iter()
                .filter(|item| {
                    item.as_str()
                        .map(|s| s.to_ascii_lowercase().contains("full"))
                        .unwrap_or(false)
                })
                .count() as u32
        })
        .filter(|&c| c > 0);
    let n_kv_heads = v
        .get("num_key_value_heads")
        .or_else(|| v.get("num_attention_heads"))
        .and_then(|x| x.as_u64())
        .map(|x| x as u32);
    let head_dim = v
        .get("head_dim")
        .and_then(|x| x.as_u64())
        .map(|x| x as u32)
        .or_else(|| {
            let hidden = v.get("hidden_size")?.as_u64()?;
            let heads = v.get("num_attention_heads")?.as_u64()?;
            hidden.checked_div(heads).map(|v| v as u32)
        });
    // MLA (DeepSeek / GLM-4.7-Flash) stores compressed latent KV + RoPE key per token per layer.
    let kv_latent_dim = v.get("kv_lora_rank").and_then(|x| x.as_u64()).map(|lora| {
        let rope = v
            .get("qk_rope_head_dim")
            .and_then(|x| x.as_u64())
            .unwrap_or(64);
        (lora + rope) as u32
    });
    let context_length = v
        .get("max_position_embeddings")
        .or_else(|| root.get("max_position_embeddings"))
        .and_then(|x| x.as_u64())
        .map(|x| x as u32);
    let architecture = v
        .get("model_type")
        .or_else(|| root.get("model_type"))
        .and_then(|x| x.as_str())
        .map(str::to_string);
    GgufMeta {
        architecture,
        n_layers,
        kv_layers,
        n_kv_heads,
        head_dim,
        kv_latent_dim,
        context_length,
        chat_template_hash: None,
    }
}

async fn fetch_remote_gguf_header(
    client: &reqwest::Client,
    token: &Option<String>,
    repo: &str,
    commit: &str,
    filename: &str,
) -> Result<GgufMeta> {
    let url = format!("https://huggingface.co/{repo}/resolve/{commit}/{filename}");
    let resp = apply_auth(client.get(&url).header("Range", "bytes=0-262143"), token)
        .send()
        .await?;
    if !resp.status().is_success() {
        bail!("range request failed: {}", resp.status());
    }
    let bytes = resp.bytes().await?;
    parse_gguf_header(&bytes)
}

/// Lightweight GGUF v2/v3 binary header parser extracting KV metadata needed for
/// Stage 0 memory estimation and tool-calling chat template fingerprinting.
pub fn parse_gguf_header(buf: &[u8]) -> Result<GgufMeta> {
    let mut cur = Cursor::new(buf);
    let mut magic = [0u8; 4];
    cur.read_exact(&mut magic)?;
    if &magic != b"GGUF" {
        bail!("not a GGUF file");
    }
    let version = read_u32(&mut cur)?;
    if !(2..=3).contains(&version) {
        bail!("unsupported GGUF version {version}");
    }
    let _tensor_count = read_u64(&mut cur)?;
    let kv_count = read_u64(&mut cur)?;

    let mut meta = GgufMeta::default();
    let mut arch = String::new();
    let mut embedding_len: Option<u32> = None;
    let mut head_count: Option<u32> = None;

    for _ in 0..kv_count.min(4096) {
        let Ok(key) = read_gguf_str(&mut cur) else {
            break;
        };
        let Ok(vtype) = read_u32(&mut cur) else {
            break;
        };
        match vtype {
            // UINT32
            4 => {
                let Ok(v) = read_u32(&mut cur) else { break; };
                if key.ends_with(".block_count") {
                    meta.n_layers = Some(v);
                } else if key.ends_with(".attention.head_count_kv") {
                    meta.n_kv_heads = Some(v);
                } else if key.ends_with(".attention.head_count") {
                    head_count = Some(v);
                } else if key.ends_with(".attention.key_length") {
                    meta.head_dim = Some(v);
                } else if key.ends_with(".embedding_length") {
                    embedding_len = Some(v);
                } else if key.ends_with(".context_length") {
                    meta.context_length = Some(v);
                }
            }
            // STRING
            8 => {
                let Ok(s) = read_gguf_str(&mut cur) else { break; };
                if key == "general.architecture" {
                    arch = s.clone();
                    meta.architecture = Some(s);
                } else if key == "tokenizer.chat_template" {
                    let mut h = Sha256::new();
                    h.update(s.as_bytes());
                    meta.chat_template_hash = Some(hex::encode(h.finalize())[..16].to_string());
                }
            }
            // ARRAY or other scalar types: skip safely
            other => {
                if skip_gguf_value(&mut cur, other).is_err() {
                    break;
                }
            }
        }
    }

    if meta.head_dim.is_none()
        && let (Some(emb), Some(hc)) = (embedding_len, head_count)
            && hc > 0 {
                meta.head_dim = Some(emb / hc);
            }
    if meta.n_kv_heads.is_none() {
        meta.n_kv_heads = head_count;
    }
    let _ = arch;
    Ok(meta)
}

fn read_u32(c: &mut Cursor<&[u8]>) -> Result<u32> {
    let mut b = [0u8; 4];
    c.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64(c: &mut Cursor<&[u8]>) -> Result<u64> {
    let mut b = [0u8; 8];
    c.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_gguf_str(c: &mut Cursor<&[u8]>) -> Result<String> {
    let len = read_u64(c)? as usize;
    if len > 2 * 1024 * 1024 {
        bail!("gguf string too large");
    }
    let mut buf = vec![0u8; len];
    c.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).to_string())
}

fn skip_gguf_value(c: &mut Cursor<&[u8]>, vtype: u32) -> Result<()> {
    let skip_bytes = |cur: &mut Cursor<&[u8]>, n: u64| -> Result<()> {
        let pos = cur.position().checked_add(n).ok_or_else(|| anyhow::anyhow!("overflow"))?;
        if pos as usize > cur.get_ref().len() {
            bail!("eof");
        }
        cur.set_position(pos);
        Ok(())
    };
    match vtype {
        0 | 1 | 7 => skip_bytes(c, 1),       // u8, i8, bool
        2 | 3 => skip_bytes(c, 2),           // u16, i16
        4..=6 => skip_bytes(c, 4),       // u32, i32, f32
        8 => {
            let len = read_u64(c)?;
            skip_bytes(c, len)
        }
        9 => {
            let elem_ty = read_u32(c)?;
            let count = read_u64(c)?;
            if count > 1_000_000 {
                bail!("array too large");
            }
            for _ in 0..count {
                skip_gguf_value(c, elem_ty)?;
            }
            Ok(())
        }
        10..=12 => skip_bytes(c, 8),    // u64, i64, f64
        _ => bail!("unknown gguf type {vtype}"),
    }
}

fn sha256_file(path: &Path) -> Result<String> {
    let mut f = File::open(path).with_context(|| format!("opening {} for sha256", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

/// Ensure an artifact's weight file(s) exist locally under `<data_root>/cache/models/<id>/`.
/// Enforces cache watermark & min free disk eviction before pulling, updates LiveSnapshot,
/// verifies SHA-256, and uses atomic `.part` -> final rename.
pub async fn ensure_artifact_cached(
    st: &Arc<DaemonState>,
    art: &ArtifactRecord,
    protected_artifact_id: Option<&str>,
) -> Result<PathBuf> {
    if let Some(ref lp) = art.local_path {
        let p = PathBuf::from(lp);
        if p.exists() {
            return Ok(p);
        }
    }

    // Pre-download disk watermark check & eviction
    ensure_disk_budget_for_download(st, art.size_bytes, protected_artifact_id).await?;

    let art_dir = st.cfg.models_cache_dir().join(&art.id);
    fs::create_dir_all(&art_dir)?;

    let files_to_fetch: Vec<String> = if art.shard_files.is_empty() {
        vec![art.filename.clone()]
    } else {
        art.shard_files.clone()
    };

    let (client, token) = build_hf_client(&st.cfg)?;
    let mut primary_local: Option<PathBuf> = None;
    let mut primary_sha: Option<String> = None;
    let mut cumulative_done: u64 = 0;

    for rel_file in &files_to_fetch {
        let basename = Path::new(rel_file)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(rel_file);
        let final_path = art_dir.join(basename);
        let part_path = art_dir.join(format!("{basename}.part"));

        if !final_path.exists() {
            let url = format!(
                "https://huggingface.co/{}/resolve/{}/{}",
                art.hf_repo, art.hf_commit_sha, rel_file
            );
            const MAX_ATTEMPTS: u32 = 5;
            let file_base_offset = cumulative_done;
            let started = Instant::now();
            let mut last_snap_update = Instant::now();
            let mut last_sse_emit = Instant::now();
            let mut last_sse_pct = -10.0_f64;
            let mut session_downloaded: u64 = 0;

            let mut attempt = 1u32;
            loop {
                if st.shutting_down.load(std::sync::atomic::Ordering::Relaxed) {
                    let _ = fs::remove_file(&part_path);
                    bail!("download cancelled: daemon shutting down");
                }
                let resume_from = fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0);
                if attempt == 1 {
                    info!(
                        artifact_id = %art.id,
                        file = %rel_file,
                        resume_from,
                        "downloading model artifact"
                    );
                } else {
                    warn!(
                        artifact_id = %art.id,
                        file = %rel_file,
                        attempt,
                        resume_from,
                        "retrying model artifact download with HTTP Range resume"
                    );
                }

                let mut req = apply_auth(client.get(&url), &token);
                if resume_from > 0 {
                    req = req.header("Range", format!("bytes={resume_from}-"));
                }
                let send_res = tokio::select! {
                    biased;
                    _ = st.shutdown_notify.notified() => {
                        let _ = fs::remove_file(&part_path);
                        bail!("download cancelled: daemon shutting down");
                    }
                    _ = st.active_cancel.notified() => {
                        let _ = fs::remove_file(&part_path);
                        bail!("download cancelled by user");
                    }
                    r = req.send() => r,
                };

                let resp = match send_res {
                    Ok(r) => r,
                    Err(e) if attempt < MAX_ATTEMPTS => {
                        warn!(file = %rel_file, attempt, error = %e, "transient HF request error; backing off");
                        let delay = std::time::Duration::from_secs(2u64 << (attempt - 1).min(4));
                        tokio::select! {
                            biased;
                            _ = st.shutdown_notify.notified() => {
                                let _ = fs::remove_file(&part_path);
                                bail!("download cancelled: daemon shutting down");
                            }
                            _ = st.active_cancel.notified() => {
                                let _ = fs::remove_file(&part_path);
                                bail!("download cancelled by user");
                            }
                            _ = tokio::time::sleep(delay) => {}
                        }
                        attempt += 1;
                        continue;
                    }
                    Err(e) => {
                        let _ = fs::remove_file(&part_path);
                        return Err(e).with_context(|| format!("requesting {url}"));
                    }
                };

                // 416 Range Not Satisfiable when resume_from > 0 means .part already reached EOF.
                if resp.status() == reqwest::StatusCode::RANGE_NOT_SATISFIABLE && resume_from > 0 {
                    cumulative_done = file_base_offset + resume_from;
                    break;
                }
                if !resp.status().is_success() {
                    let status = resp.status();
                    if attempt < MAX_ATTEMPTS && (status.is_server_error() || status.as_u16() == 429) {
                        warn!(file = %rel_file, attempt, %status, "retryable HF status; backing off");
                        let delay = std::time::Duration::from_secs(2u64 << (attempt - 1).min(4));
                        tokio::time::sleep(delay).await;
                        attempt += 1;
                        continue;
                    }
                    let _ = fs::remove_file(&part_path);
                    bail!("HF download {} failed with {}", url, status);
                }

                let (mut file, mut file_written) =
                    if resp.status() == reqwest::StatusCode::PARTIAL_CONTENT && resume_from > 0 {
                        let f = OpenOptions::new().append(true).open(&part_path)?;
                        (f, resume_from)
                    } else {
                        let f = File::create(&part_path)?;
                        (f, 0u64)
                    };
                cumulative_done = file_base_offset + file_written;

                let mut stream = resp.bytes_stream();
                let mut stream_err: Option<anyhow::Error> = None;
                loop {
                    if st.shutting_down.load(std::sync::atomic::Ordering::Relaxed) {
                        drop(file);
                        let _ = fs::remove_file(&part_path);
                        bail!("download cancelled: daemon shutting down");
                    }
                    let next_item = tokio::select! {
                        biased;
                        _ = st.shutdown_notify.notified() => {
                            drop(file);
                            let _ = fs::remove_file(&part_path);
                            bail!("download cancelled: daemon shutting down");
                        }
                        _ = st.active_cancel.notified() => {
                            drop(file);
                            let _ = fs::remove_file(&part_path);
                            bail!("download cancelled by user");
                        }
                        item = stream.next() => item,
                    };
                    let Some(chunk) = next_item else {
                        break;
                    };
                    let bytes = match chunk {
                        Ok(b) => b,
                        Err(e) => {
                            stream_err = Some(anyhow::Error::new(e).context(format!("streaming {rel_file}")));
                            break;
                        }
                    };
                    file.write_all(&bytes)?;
                    file_written += bytes.len() as u64;
                    session_downloaded += bytes.len() as u64;
                    cumulative_done = file_base_offset + file_written;

                    if last_snap_update.elapsed().as_millis() >= 500 {
                        let elapsed = started.elapsed().as_secs_f64().max(0.001);
                        let total = art.size_bytes.max(cumulative_done);
                        let pct = if total > 0 {
                            (cumulative_done as f64 / total as f64) * 100.0
                        } else {
                            0.0
                        };
                        let phase = ActivePhase::Downloading {
                            model_id: art.model_id.clone(),
                            artifact_id: art.id.clone(),
                            filename: basename.to_string(),
                            bytes_done: cumulative_done,
                            bytes_total: total,
                            bytes_per_sec: session_downloaded as f64 / elapsed,
                        };
                        let emit_sse = (last_sse_emit.elapsed().as_secs() >= 5 && (pct - last_sse_pct) >= 1.0)
                            || last_sse_emit.elapsed().as_secs() >= 15
                            || last_sse_pct < 0.0;
                        if emit_sse {
                            st.set_phase(phase);
                            last_sse_emit = Instant::now();
                            last_sse_pct = pct;
                        } else {
                            st.update_live_phase(phase);
                        }
                        last_snap_update = Instant::now();
                    }
                }
                file.flush()?;
                file.sync_all()?;
                drop(file);

                if let Some(err) = stream_err {
                    if attempt < MAX_ATTEMPTS {
                        warn!(
                            file = %rel_file,
                            attempt,
                            bytes_saved = file_written,
                            error = %err,
                            "transient stream interruption; will resume from saved .part offset"
                        );
                        let delay = std::time::Duration::from_secs(2u64 << (attempt - 1).min(4));
                        tokio::select! {
                            biased;
                            _ = st.shutdown_notify.notified() => {
                                let _ = fs::remove_file(&part_path);
                                bail!("download cancelled: daemon shutting down");
                            }
                            _ = st.active_cancel.notified() => {
                                let _ = fs::remove_file(&part_path);
                                bail!("download cancelled by user");
                            }
                            _ = tokio::time::sleep(delay) => {}
                        }
                        attempt += 1;
                        continue;
                    }
                    let _ = fs::remove_file(&part_path);
                    return Err(err);
                }
                break;
            }

            // Verify SHA-256 against pinned LFS OID for primary single-file artifact
            if rel_file == &art.filename {
                let p_hash = part_path.clone();
                let computed_sha = tokio::task::spawn_blocking(move || sha256_file(&p_hash)).await??;
                if let Some(ref expected_oid) = art.sha256
                    && expected_oid.len() == 64 && !expected_oid.eq_ignore_ascii_case(&computed_sha) {
                        let _ = fs::remove_file(&part_path);
                        bail!(
                            "SHA-256 mismatch for {}: expected {}, got {}",
                            rel_file,
                            expected_oid,
                            computed_sha
                        );
                    }
                primary_sha = Some(computed_sha);
            }

            fs::rename(&part_path, &final_path)?;
        }

        if primary_local.is_none() {
            primary_local = Some(final_path);
        }
    }

    let local = primary_local.ok_or_else(|| anyhow::anyhow!("no files fetched for artifact"))?;
    st.db
        .set_artifact_local_path(
            art.id.clone(),
            Some(local.to_string_lossy().to_string()),
            primary_sha,
            Some(Utc::now().to_rfc3339()),
        )
        .await?;
    Ok(local)
}

async fn ensure_disk_budget_for_download(
    st: &Arc<DaemonState>,
    next_bytes: u64,
    protected_artifact_id: Option<&str>,
) -> Result<()> {
    let max_cache = st.cfg.max_model_cache_gb * GIB;
    let min_free = st.cfg.min_free_disk_gb * GIB;

    let mut cache_used = dir_size_bytes(&st.cfg.models_cache_dir());
    let mut free_disk = hw::fs_free_bytes(&st.cfg.data_root).unwrap_or(u64::MAX);

    if cache_used + next_bytes <= max_cache && free_disk.saturating_sub(next_bytes) >= min_free {
        return Ok(());
    }

    // Evict inactive cached artifacts (unreferenced first, then lowest priority)
    let candidates = st
        .db
        .read(|conn| {
            let arts = db_ro::list_artifacts(conn)?;
            let mut list = Vec::new();
            for a in arts {
                if let Some(ref lp) = a.local_path
                    && a.hf_repo != "local" && Path::new(lp).exists() {
                        let rc = db_ro::artifact_active_refcount(conn, &a.id)?;
                        list.push((rc, a));
                    }
            }
            Ok(list)
        })
        .await?;

    let mut evictable: Vec<(usize, ArtifactRecord)> = candidates
        .into_iter()
        .filter(|(_, a)| protected_artifact_id != Some(a.id.as_str()))
        .collect();
    evictable.sort_by_key(|(rc, a)| (*rc, a.fetched_at.clone().unwrap_or_default()));

    for (_rc, art) in evictable {
        if cache_used + next_bytes <= max_cache && free_disk.saturating_sub(next_bytes) >= min_free {
            break;
        }
        let freed = delete_cached_artifact(&st.cfg, &st.db, &art.id).await?;
        info!(artifact_id = %art.id, freed_mb = freed / (1024 * 1024), "evicted cached model artifact to satisfy disk budget");
        cache_used = dir_size_bytes(&st.cfg.models_cache_dir());
        free_disk = hw::fs_free_bytes(&st.cfg.data_root).unwrap_or(u64::MAX);
    }

    if free_disk.saturating_sub(next_bytes) < min_free {
        bail!(
            "skipped:insufficient_disk (need {:.1} GiB + {} GiB reserve, have {:.1} GiB free)",
            next_bytes as f64 / GIB as f64,
            st.cfg.min_free_disk_gb,
            free_disk as f64 / GIB as f64
        );
    }
    Ok(())
}

pub async fn delete_cached_artifact(cfg: &MsConfig, db: &Db, artifact_id: &str) -> Result<u64> {
    let dir = cfg.models_cache_dir().join(artifact_id);
    let freed = if dir.exists() {
        let sz = dir_size_bytes(&dir);
        let _ = fs::remove_dir_all(&dir);
        sz
    } else {
        0
    };
    db.set_artifact_local_path(artifact_id.to_string(), None, None, None)
        .await?;
    Ok(freed)
}

/// Reference-counted automatic model deletion respecting `delete_models_on_complete`
/// and `keep_top_n_models`.
pub async fn reap_unreferenced_models(
    st: &Arc<DaemonState>,
    protected_artifact_id: Option<&str>,
) -> Result<(usize, u64)> {
    if !st.cfg.delete_models_on_complete {
        return Ok((0, 0));
    }
    let keep_top = st.cfg.keep_top_n_models;
    let l1_min = st.cfg.l1_min_pass_rate;

    let (unreferenced, pinned) = st
        .db
        .read(move |conn| {
            let arts = db_ro::list_artifacts(conn)?;
            let cfgs = db_ro::list_configs(conn)?;
            let tasks = db_ro::list_tasks(conn)?;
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
            let (_, qualified, _) = score_configs(&cfgs, &tasks, &runs, l1_min, SortMode::Accuracy);
            let cfg_to_art: HashMap<String, String> = cfgs
                .iter()
                .map(|c| (c.id.clone(), c.artifact_id.clone()))
                .collect();
            let mut pinned = HashSet::new();
            for s in qualified.iter().take(keep_top) {
                if let Some(aid) = cfg_to_art.get(&s.config_id) {
                    pinned.insert(aid.clone());
                }
            }

            let mut unref = Vec::new();
            for a in arts {
                if a.hf_repo == "local" || a.local_path.is_none() {
                    continue;
                }
                if db_ro::artifact_active_refcount(conn, &a.id)? == 0 {
                    unref.push(a.id);
                }
            }
            Ok((unref, pinned))
        })
        .await?;

    let mut deleted = 0;
    let mut freed_total = 0;
    for aid in unreferenced {
        if pinned.contains(&aid) || protected_artifact_id == Some(aid.as_str()) {
            continue;
        }
        let freed = delete_cached_artifact(&st.cfg, &st.db, &aid).await?;
        if freed > 0 {
            deleted += 1;
            freed_total += freed;
            info!(artifact_id = %aid, freed_mb = freed / (1024 * 1024), "auto-deleted unreferenced model weights (refcount=0)");
        }
    }
    Ok((deleted, freed_total))
}

/// Sweep any incomplete `*.part` files in `cache/models/` on daemon startup.
pub fn sweep_partial_downloads(cfg: &MsConfig) {
    let root = cfg.models_cache_dir();
    if !root.exists() {
        return;
    }
    if let Ok(entries) = fs::read_dir(&root) {
        for e in entries.flatten() {
            let p = e.path();
            if p.is_dir()
                && let Ok(sub) = fs::read_dir(&p) {
                    for f in sub.flatten() {
                        let fp = f.path();
                        if fp.extension().and_then(|x| x.to_str()) == Some("part") {
                            let _ = fs::remove_file(&fp);
                        }
                    }
                }
        }
    }
}

/// Enforce `max_runs_storage_gb` cap and execute explicit `msc gc` requests.
pub async fn run_gc(st: &Arc<DaemonState>, req: &GcRequest) -> Result<GcResponse> {
    let mut deleted_models = 0;
    let mut pruned_traces = 0;
    let mut bytes_freed = 0;

    if req.models {
        if req.force_all_models {
            let arts = st.db.read(db_ro::list_artifacts).await?;
            for a in arts {
                if a.hf_repo != "local" && a.local_path.is_some() {
                    let rc = st
                        .db
                        .read({
                            let id = a.id.clone();
                            move |conn| db_ro::artifact_active_refcount(conn, &id)
                        })
                        .await?;
                    if rc == 0 {
                        let freed = delete_cached_artifact(&st.cfg, &st.db, &a.id).await?;
                        if freed > 0 {
                            deleted_models += 1;
                            bytes_freed += freed;
                        }
                    }
                }
            }
        } else {
            let (d, f) = reap_unreferenced_models(st, None).await?;
            deleted_models += d;
            bytes_freed += f;
        }
    }

    // Prune raw proxy_trace/events logs when older than cutoff or over max_runs_storage_gb
    let runs_root = st.cfg.runs_dir();
    if runs_root.exists() {
        let cutoff_secs = req.runs_older_than_days.map(|d| d * 86400);
        let max_runs_bytes = st.cfg.max_runs_storage_gb * GIB;
        let mut run_dirs: Vec<(std::time::SystemTime, PathBuf)> = fs::read_dir(&runs_root)?
            .flatten()
            .filter_map(|e| {
                let p = e.path();
                if p.is_dir() {
                    let mtime = e.metadata().ok()?.modified().ok()?;
                    Some((mtime, p))
                } else {
                    None
                }
            })
            .collect();
        run_dirs.sort_by_key(|(t, _)| *t); // oldest first

        let mut total_runs_bytes = dir_size_bytes(&runs_root);
        let now = std::time::SystemTime::now();

        for (mtime, dir) in run_dirs {
            let too_old = cutoff_secs
                .and_then(|c| now.duration_since(mtime).ok().map(|age| age.as_secs() >= c))
                .unwrap_or(false);
            let over_cap = total_runs_bytes > max_runs_bytes;
            if !too_old && !over_cap {
                continue;
            }
            for raw_name in [
                "proxy_trace.jsonl",
                "proxy_trace.jsonl.zst",
                "events.jsonl",
                "events.jsonl.zst",
            ] {
                let f = dir.join(raw_name);
                if f.exists() {
                    let sz = f.metadata().map(|m| m.len()).unwrap_or(0);
                    if fs::remove_file(&f).is_ok() {
                        pruned_traces += 1;
                        bytes_freed += sz;
                        total_runs_bytes = total_runs_bytes.saturating_sub(sz);
                    }
                }
            }
        }
    }

    Ok(GcResponse {
        deleted_models,
        pruned_traces,
        bytes_freed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_all_four_model_spec_forms() {
        assert_eq!(
            parse_model_spec("Qwen/Qwen3-Coder-30B-A3B-Instruct").unwrap(),
            ParsedModelSpec::HfRepo {
                repo: "Qwen/Qwen3-Coder-30B-A3B-Instruct".into(),
                explicit_quant_or_file: None
            }
        );
        assert_eq!(
            parse_model_spec("unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:Q4_K_M").unwrap(),
            ParsedModelSpec::HfRepo {
                repo: "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF".into(),
                explicit_quant_or_file: Some("Q4_K_M".into())
            }
        );
        assert_eq!(
            parse_model_spec("https://huggingface.co/ggml-org/Qwen3-Coder-30B-A3B-Instruct-GGUF/blob/main/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf").unwrap(),
            ParsedModelSpec::HfRepo {
                repo: "ggml-org/Qwen3-Coder-30B-A3B-Instruct-GGUF".into(),
                explicit_quant_or_file: Some("Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf".into())
            }
        );
        assert_eq!(
            parse_model_spec("file:///home/user/test.gguf").unwrap(),
            ParsedModelSpec::LocalFile(PathBuf::from("/home/user/test.gguf"))
        );
    }

    #[test]
    fn groups_split_gguf_shards_and_detects_quants() {
        let entries = vec![
            HfTreeEntry {
                path: "Model-Q8_0-00001-of-00002.gguf".into(),
                size: 16_000,
                lfs: None,
            },
            HfTreeEntry {
                path: "Model-Q8_0-00002-of-00002.gguf".into(),
                size: 16_000,
                lfs: None,
            },
            HfTreeEntry {
                path: "Model-Q4_K_M.gguf".into(),
                size: 18_000,
                lfs: None,
            },
        ];
        let cands = group_gguf_entries("org/repo", "sha1", entries);
        assert_eq!(cands.len(), 2);
        let q8 = select_candidate_for_quant(&cands, "Q8_0").unwrap();
        assert_eq!(q8.total_size_bytes, 32_000);
        assert_eq!(q8.shard_files.len(), 2);
        let q4 = select_candidate_for_quant(&cands, "Q4_K_M").unwrap();
        assert_eq!(q4.total_size_bytes, 18_000);
        assert!(q4.shard_files.is_empty());

        // Speculative draft GGUFs (named dflash/dspark or < 10% size outlier) must be excluded
        let with_drafts = vec![
            HfTreeEntry {
                path: "dflash-gemma-4-26B-A4B-it-BF16.gguf".into(),
                size: 800_000_000,
                lfs: None,
            },
            HfTreeEntry {
                path: "mtp-Qwen3.8-27B-BF16.gguf".into(),
                size: 5_540_000_000,
                lfs: None,
            },
            HfTreeEntry {
                path: "aux-head-BF16.gguf".into(),
                size: 500_000_000,
                lfs: None,
            },
            HfTreeEntry {
                path: "gemma-4-26B-A4B-it-Q6_K.gguf".into(),
                size: 21_600_000_000,
                lfs: None,
            },
        ];
        let filtered = group_gguf_entries("org/gemma", "sha2", with_drafts);
        assert_eq!(filtered.len(), 1);
        assert_eq!(filtered[0].quantization, "Q6_K");
    }

    #[test]
    fn parses_synthetic_gguf_v3_header() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version
        buf.extend_from_slice(&0u64.to_le_bytes()); // tensors
        buf.extend_from_slice(&5u64.to_le_bytes()); // 5 kv pairs

        let write_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };

        // 1. general.architecture = "qwen3moe"
        write_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        write_str(&mut buf, "qwen3moe");
        // 2. block_count = 48
        write_str(&mut buf, "qwen3moe.block_count");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&48u32.to_le_bytes());
        // 3. head_count_kv = 4
        write_str(&mut buf, "qwen3moe.attention.head_count_kv");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&4u32.to_le_bytes());
        // 4. context_length = 262144
        write_str(&mut buf, "qwen3moe.context_length");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&262144u32.to_le_bytes());
        // 5. tokenizer.chat_template
        write_str(&mut buf, "tokenizer.chat_template");
        buf.extend_from_slice(&8u32.to_le_bytes());
        write_str(&mut buf, "{% for m in messages %}{% endfor %}");

        let meta = parse_gguf_header(&buf).unwrap();
        assert_eq!(meta.architecture.as_deref(), Some("qwen3moe"));
        assert_eq!(meta.n_layers, Some(48));
        assert_eq!(meta.n_kv_heads, Some(4));
        assert_eq!(meta.context_length, Some(262144));
        assert!(meta.chat_template_hash.is_some());
    }

    #[test]
    fn parses_nested_text_config_hybrid_layers_and_mla() {
        let hybrid_cfg = serde_json::json!({
            "model_type": "qwen3_5_moe",
            "text_config": {
                "model_type": "qwen3_5_moe_text",
                "num_hidden_layers": 4,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "max_position_embeddings": 262144,
                "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
            }
        });
        let m = parse_hf_config_json(&hybrid_cfg);
        assert_eq!(m.n_layers, Some(4));
        assert_eq!(m.kv_layers, Some(1));
        assert_eq!(m.n_kv_heads, Some(2));
        assert_eq!(m.head_dim, Some(256));
        assert_eq!(m.kv_latent_dim, None);
        assert_eq!(m.context_length, Some(262_144));

        let mla_cfg = serde_json::json!({
            "model_type": "glm4_moe_lite",
            "num_hidden_layers": 47,
            "num_key_value_heads": 20,
            "kv_lora_rank": 512,
            "qk_rope_head_dim": 64,
            "max_position_embeddings": 202752
        });
        let m2 = parse_hf_config_json(&mla_cfg);
        assert_eq!(m2.n_layers, Some(47));
        assert_eq!(m2.kv_latent_dim, Some(576));
        assert_eq!(m2.context_length, Some(202_752));
    }
}
