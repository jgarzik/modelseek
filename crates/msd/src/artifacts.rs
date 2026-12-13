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
    ActivePhase, ArtifactFormat, ArtifactRecord, GgufMeta, ModelStatus, PrefetchStatus,
    compute_artifact_id,
};
use nix::fcntl::{PosixFadviseAdvice, posix_fadvise};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Cursor, Read, Write};
use std::os::unix::fs::FileExt;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};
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
        && repo.contains('/')
    {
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
    bail!(
        "unrecognized model spec '{s}'; expected owner/repo[:QUANT], HF URL, or file:///path.gguf"
    )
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

pub(crate) fn build_hf_client(cfg: &MsConfig) -> Result<(reqwest::Client, Option<String>)> {
    let client = reqwest::Client::builder()
        .user_agent("modelseek/0.1")
        .build()?;
    Ok((client, cfg.resolve_hf_token()))
}

pub(crate) fn apply_auth(
    rb: reqwest::RequestBuilder,
    token: &Option<String>,
) -> reqwest::RequestBuilder {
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
            let quant =
                detect_quant_from_filename(&filename).unwrap_or_else(|| "LOCAL".to_string());
            let abs_clone = abs.clone();
            let (gguf_meta, sha256) =
                tokio::task::spawn_blocking(move || -> Result<(Option<GgufMeta>, String)> {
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
                && !cands.is_empty()
            {
                found_candidates = cands;
            }

            // 2. If base repo has no GGUFs, fetch base config.json for fallback arch metadata
            //    and search official author + trusted quantizers for `<author>/<model_name>-GGUF`.
            let best_mode = quants.len() == 1 && quants[0].eq_ignore_ascii_case("best");
            if found_candidates.is_empty() {
                base_config_meta = fetch_hf_config_json_meta(&client, &token, &repo)
                    .await
                    .ok()
                    .flatten();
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
                        && !cands.is_empty()
                    {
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
                    && let Ok(search_repos) =
                        search_hf_gguf_repos(&client, &token, short_name, &cfg.trusted_quantizers)
                            .await
                {
                    for cand_repo in search_repos {
                        if let Ok(cands) =
                            fetch_repo_gguf_candidates(&client, &token, &cand_repo).await
                            && !cands.is_empty()
                        {
                            found_candidates = cands;
                            break;
                        }
                    }
                }
            }

            if found_candidates.is_empty() {
                bail!(
                    "no GGUF artifacts found for '{repo}' (checked base repo and trusted quantizers)"
                );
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
                    if m.n_layers.is_none() {
                        m.n_layers = base_m.n_layers;
                    }
                    if m.kv_layers.is_none() {
                        m.kv_layers = base_m.kv_layers;
                    }
                    if m.n_kv_heads.is_none() {
                        m.n_kv_heads = base_m.n_kv_heads;
                    }
                    if m.head_dim.is_none() {
                        m.head_dim = base_m.head_dim;
                    }
                    if m.kv_latent_dim.is_none() {
                        m.kv_latent_dim = base_m.kv_latent_dim;
                    }
                    if m.context_length.is_none() {
                        m.context_length = base_m.context_length;
                    }
                }
                for cand in ranked_cands {
                    let id = compute_artifact_id(
                        &cand.hf_repo,
                        &cand.commit_sha,
                        &cand.primary_filename,
                    );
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
                    let id = compute_artifact_id(
                        &cand.hf_repo,
                        &cand.commit_sha,
                        &cand.primary_filename,
                    );
                    if !seen_ids.insert(id.clone()) {
                        continue;
                    }

                    // Read GGUF header via HTTP Range request (first 256 KiB) for exact KV cache & template hash
                    let mut gmeta = fetch_remote_gguf_header(
                        &client,
                        &token,
                        &cand.hf_repo,
                        &cand.commit_sha,
                        &cand.primary_filename,
                    )
                    .await
                    .ok();
                    if let Some(ref base_m) = base_config_meta {
                        let m = gmeta.get_or_insert_with(GgufMeta::default);
                        if m.n_layers.is_none() {
                            m.n_layers = base_m.n_layers;
                        }
                        if m.kv_layers.is_none() {
                            m.kv_layers = base_m.kv_layers;
                        }
                        if m.n_kv_heads.is_none() {
                            m.n_kv_heads = base_m.n_kv_heads;
                        }
                        if m.head_dim.is_none() {
                            m.head_dim = base_m.head_dim;
                        }
                        if m.kv_latent_dim.is_none() {
                            m.kv_latent_dim = base_m.kv_latent_dim;
                        }
                        if m.context_length.is_none() {
                            m.context_length = base_m.context_length;
                        }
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

    let tree_url =
        format!("https://huggingface.co/api/models/{repo}/tree/{commit_sha}?recursive=1");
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
        let quant =
            detect_quant_from_filename(&primary.path).unwrap_or_else(|| "UNKNOWN".to_string());
        let total_size: u64 = files
            .iter()
            .map(|f| {
                f.lfs
                    .as_ref()
                    .map(|l| l.size)
                    .filter(|&s| s > 0)
                    .unwrap_or(f.size)
            })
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
        && let Some(idx) = base.rfind("-of-")
    {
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
        "UD-Q8_K_XL",
        "UD-Q8_K_L",
        "UD-Q6_K_XL",
        "UD-Q6_K_L",
        "UD-Q6_K_M",
        "UD-Q6_K",
        "UD-Q5_K_XL",
        "UD-Q5_K_M",
        "UD-Q5_K_S",
        "UD-Q4_K_XL",
        "UD-Q4_K_M",
        "UD-Q4_K_S",
        "UD-IQ4_NL",
        "UD-IQ4_XS",
        "UD-Q3_K_XL",
        "UD-Q3_K_M",
        "UD-Q3_K_S",
        "UD-IQ3_XXS",
        "UD-IQ3_XS",
        "UD-IQ3_M",
        "UD-IQ3_S",
        "UD-Q2_K_XL",
        "UD-Q2_0",
        "UD-IQ2_XXS",
        "UD-IQ2_XS",
        "UD-IQ2_S",
        "UD-IQ2_M",
        "UD-IQ1_M",
        "UD-IQ1_S",
        "MXFP4_MOE",
        "MXFP4",
        "NVFP4",
        "IQ4_NL",
        "IQ4_XS",
        "IQ3_XXS",
        "IQ3_XS",
        "IQ3_M",
        "IQ3_S",
        "IQ2_XXS",
        "IQ2_XS",
        "IQ2_S",
        "IQ2_M",
        "IQ1_M",
        "IQ1_S",
        "Q8_0",
        "Q6_K_L",
        "Q6_K",
        "Q5_K_M",
        "Q5_K_S",
        "Q5_K_L",
        "Q5_0",
        "Q5_1",
        "Q4_K_M",
        "Q4_K_S",
        "Q4_K_L",
        "Q4_K",
        "Q4_0",
        "Q4_1",
        "Q3_K_XL",
        "Q3_K_L",
        "Q3_K_M",
        "Q3_K_S",
        "Q2_K_L",
        "Q2_K_S",
        "Q2_K",
        "Q2_0",
        "Q1_0",
        "FP8",
        "BF16",
        "F16",
        "F32",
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
    let v = root
        .get("text_config")
        .filter(|x| x.is_object())
        .unwrap_or(root);
    let n_layers = v
        .get("num_hidden_layers")
        .and_then(|x| x.as_u64())
        .map(|x| x as u32);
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
        sampling: None,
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
    let mut sampling = ms_core::model_settings::Sampling::default();
    let mut arch = String::new();
    let mut embedding_len: Option<u32> = None;
    let mut head_count: Option<u32> = None;
    let mut full_attention_interval: Option<u32> = None;
    let mut swa_full_layers: Option<u32> = None;

    let mut parsed = 0u64;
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
                let Ok(v) = read_u32(&mut cur) else {
                    break;
                };
                if key == "general.sampling.top_k" {
                    sampling.top_k = Some(v.min(i32::MAX as u32) as i32);
                } else if key.ends_with(".block_count") {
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
                } else if key.ends_with(".full_attention_interval") {
                    full_attention_interval = Some(v);
                } else if key.ends_with(".attention.kv_lora_rank") && v > 0 {
                    meta.kv_latent_dim = Some(v.saturating_add(64));
                }
            }
            // STRING
            8 => {
                let Ok(s) = read_gguf_str(&mut cur) else {
                    break;
                };
                if key == "general.architecture" {
                    arch = s.clone();
                    meta.architecture = Some(s);
                } else if key == "tokenizer.chat_template" {
                    let mut h = Sha256::new();
                    h.update(s.as_bytes());
                    meta.chat_template_hash = Some(hex::encode(h.finalize())[..16].to_string());
                }
            }
            // ARRAY: parse per-layer KV head arrays (hybrid Mamba/MoE/looped) and SWA patterns
            9 => {
                let Ok(elem_ty) = read_u32(&mut cur) else {
                    break;
                };
                let Ok(count) = read_u64(&mut cur) else {
                    break;
                };
                if count <= 512
                    && (elem_ty == 4 || elem_ty == 5)
                    && (key.ends_with(".attention.head_count_kv")
                        || key.ends_with(".attention.head_count"))
                {
                    let mut vals = Vec::with_capacity(count as usize);
                    let mut ok = true;
                    for _ in 0..count {
                        let Ok(raw) = read_u32(&mut cur) else {
                            ok = false;
                            break;
                        };
                        let v = if elem_ty == 5 {
                            (raw as i32).max(0) as u32
                        } else {
                            raw
                        };
                        vals.push(v);
                    }
                    if !ok {
                        break;
                    }
                    let max_v = vals.iter().copied().max().unwrap_or(0);
                    let nonzero = vals.iter().filter(|&&v| v > 0).count() as u32;
                    if key.ends_with(".attention.head_count_kv") {
                        if nonzero > 0 {
                            meta.kv_layers = Some(nonzero);
                            meta.n_kv_heads = Some(max_v);
                        }
                    } else if max_v > 0 {
                        head_count = Some(max_v);
                    }
                } else if count <= 512
                    && elem_ty == 7
                    && key.ends_with(".attention.sliding_window_pattern")
                {
                    let mut buf = vec![0u8; count as usize];
                    if cur.read_exact(&mut buf).is_err() {
                        break;
                    }
                    let full_layers = buf.iter().filter(|&&b| b == 0).count() as u32;
                    if full_layers > 0 {
                        swa_full_layers = Some(full_layers);
                    }
                } else {
                    if count > 1_000_000 {
                        break;
                    }
                    let mut ok = true;
                    for _ in 0..count {
                        if skip_gguf_value(&mut cur, elem_ty).is_err() {
                            ok = false;
                            break;
                        }
                    }
                    if !ok {
                        break;
                    }
                }
            }
            // INT32
            5 => {
                let Ok(v) = read_u32(&mut cur) else {
                    break;
                };
                if key == "general.sampling.top_k" {
                    sampling.top_k = Some(v as i32);
                }
            }
            // FLOAT32
            6 => {
                let Ok(v) = read_u32(&mut cur).map(f32::from_bits) else {
                    break;
                };
                match key.as_str() {
                    "general.sampling.temp" => sampling.temperature = Some(v),
                    "general.sampling.top_p" => sampling.top_p = Some(v),
                    "general.sampling.min_p" => sampling.min_p = Some(v),
                    "general.sampling.penalty_repeat" => sampling.repetition_penalty = Some(v),
                    _ => {}
                }
            }
            // Other scalar types: skip safely
            other => {
                if skip_gguf_value(&mut cur, other).is_err() {
                    break;
                }
            }
        }
        parsed += 1;
    }

    if meta.kv_layers.is_none()
        && let (Some(n), Some(iv)) = (meta.n_layers, full_attention_interval)
        && iv > 1
    {
        meta.kv_layers = Some(n.div_ceil(iv));
    }
    if let Some(full) = swa_full_layers {
        meta.kv_layers = Some(meta.kv_layers.map_or(full, |existing| existing.min(full)));
    }
    if meta.head_dim.is_none()
        && let (Some(emb), Some(hc)) = (embedding_len, head_count)
        && hc > 0
    {
        meta.head_dim = Some(emb / hc);
    }
    if meta.n_kv_heads.is_none() {
        meta.n_kv_heads = head_count;
    }
    let _ = arch;
    // Only a fully read header says which sampling keys the GGUF sets; one cut short (a
    // range read) leaves it unknown.
    meta.sampling = (parsed == kv_count).then_some(sampling);
    Ok(meta)
}

/// Parse the header of a GGUF file on disk (reads at most its first 64 MiB, which holds the
/// metadata of any model including large tokenizer vocabularies).
pub fn read_local_gguf_header(path: &Path) -> Result<GgufMeta> {
    let mut buf = Vec::new();
    File::open(path)?
        .take(64 * 1024 * 1024)
        .read_to_end(&mut buf)?;
    parse_gguf_header(&buf)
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
        let pos = cur
            .position()
            .checked_add(n)
            .ok_or_else(|| anyhow::anyhow!("overflow"))?;
        if pos as usize > cur.get_ref().len() {
            bail!("eof");
        }
        cur.set_position(pos);
        Ok(())
    };
    match vtype {
        0 | 1 | 7 => skip_bytes(c, 1), // u8, i8, bool
        2 | 3 => skip_bytes(c, 2),     // u16, i16
        4..=6 => skip_bytes(c, 4),     // u32, i32, f32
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
        10..=12 => skip_bytes(c, 8), // u64, i64, f64
        _ => bail!("unknown gguf type {vtype}"),
    }
}

fn fadvise_dontneed(file: &File, offset: u64, len: u64) {
    if len == 0 {
        return;
    }
    let _ = posix_fadvise(
        file.as_raw_fd(),
        offset as i64,
        len as i64,
        PosixFadviseAdvice::POSIX_FADV_DONTNEED,
    );
}

/// SHA-256 of a file; gives up with a "download cancelled" error as soon as `stop` is set, so a
/// multi-GB hash never holds up a shutdown or msd switch.
fn sha256_file_stoppable(path: &Path, stop: &AtomicBool) -> Result<String> {
    let mut f = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        if stop.load(Ordering::Relaxed) {
            bail!("download cancelled: daemon shutting down");
        }
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

/// Expected SHA-256 per file of an artifact (repo path -> lower-case hex), from Hugging Face's
/// file list at the pinned commit. Saved next to the weights so later checks (and a future
/// non-HF source) need no network.
const MANIFEST_FILE: &str = ".sha256-manifest.json";
/// Written only after every file of the artifact matched its manifest hash.
const VERIFIED_MARKER: &str = ".verified";

pub(crate) fn artifact_files(art: &ArtifactRecord) -> Vec<String> {
    if art.shard_files.is_empty() {
        vec![art.filename.clone()]
    } else {
        art.shard_files.clone()
    }
}

fn file_basename(rel_file: &str) -> &str {
    Path::new(rel_file)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(rel_file)
}

/// A `.part` with a `.part.done` chunk list was written by the parallel downloader: full
/// length, with holes. A single stream resumes by appending after the file's length, so it would
/// take such a file as finished. Start it over instead (a plain single-stream `.part` is a true
/// prefix and is kept).
fn drop_parallel_partial_for_single_stream(part: &Path, done: &Path) {
    if done.exists() {
        let _ = fs::remove_file(part);
        let _ = fs::remove_file(done);
    }
}

/// The expected SHA-256 of every file in `files`, from an HF tree listing. Fails closed: a file
/// that is missing from the listing or has no 64-hex LFS SHA-256 is an error, never "skip".
fn expected_sha256_manifest(
    tree: Vec<HfTreeEntry>,
    files: &[String],
) -> Result<HashMap<String, String>> {
    let by_path: HashMap<String, Option<String>> = tree
        .into_iter()
        .map(|e| (e.path, e.lfs.map(|l| l.oid)))
        .collect();
    let mut out = HashMap::new();
    for f in files {
        match by_path.get(f) {
            Some(Some(oid)) if oid.len() == 64 && oid.bytes().all(|b| b.is_ascii_hexdigit()) => {
                out.insert(f.clone(), oid.to_ascii_lowercase());
            }
            _ => bail!(
                "no SHA-256 for {f} in the Hugging Face file list; refusing to use it unverified"
            ),
        }
    }
    Ok(out)
}

/// The SHA-256 of each file of `art` as pinned when it was resolved: its saved manifest if the
/// weights are on disk, else Hugging Face's file list at the pinned commit (not saved, so no
/// cache directory appears for weights that are not there). For the upstream check.
pub(crate) async fn pinned_manifest(
    cfg: &MsConfig,
    art: &ArtifactRecord,
) -> Result<Option<HashMap<String, String>>> {
    let files = artifact_files(art);
    if let Ok(raw) = fs::read(cfg.models_cache_dir().join(&art.id).join(MANIFEST_FILE))
        && let Ok(saved) = serde_json::from_slice::<HashMap<String, String>>(&raw)
        && files.iter().all(|f| saved.contains_key(f))
    {
        return Ok(Some(saved));
    }
    let (client, token) = build_hf_client(cfg)?;
    let url = format!(
        "https://huggingface.co/api/models/{}/tree/{}?recursive=1",
        art.hf_repo, art.hf_commit_sha
    );
    let resp = apply_auth(client.get(&url).timeout(Duration::from_secs(60)), &token)
        .send()
        .await?;
    // The pinned commit no longer exists upstream (history rewritten): None.
    if resp.status() == reqwest::StatusCode::NOT_FOUND {
        return Ok(None);
    }
    if !resp.status().is_success() {
        bail!(
            "HF file list for {} returned {}",
            art.hf_repo,
            resp.status()
        );
    }
    expected_sha256_manifest(resp.json().await?, &files).map(Some)
}

/// GGUF metadata from the header of `filename` at `commit` (one small range request).
pub(crate) async fn remote_gguf_meta(
    cfg: &MsConfig,
    repo: &str,
    commit: &str,
    filename: &str,
) -> Option<GgufMeta> {
    let (client, token) = build_hf_client(cfg).ok()?;
    tokio::time::timeout(
        Duration::from_secs(60),
        fetch_remote_gguf_header(&client, &token, repo, commit, filename),
    )
    .await
    .ok()?
    .ok()
}

/// The artifact's saved manifest, or a fresh one from Hugging Face (saved for next time).
async fn load_or_fetch_manifest(
    st: &Arc<DaemonState>,
    art: &ArtifactRecord,
    files: &[String],
) -> Result<HashMap<String, String>> {
    let art_dir = st.cfg.models_cache_dir().join(&art.id);
    let path = art_dir.join(MANIFEST_FILE);
    if let Ok(raw) = fs::read(&path)
        && let Ok(saved) = serde_json::from_slice::<HashMap<String, String>>(&raw)
        && files.iter().all(|f| saved.contains_key(f))
    {
        return Ok(saved);
    }
    let (client, token) = build_hf_client(&st.cfg)?;
    let url = format!(
        "https://huggingface.co/api/models/{}/tree/{}?recursive=1",
        art.hf_repo, art.hf_commit_sha
    );
    // Same patience as file downloads: back off on network errors, 5xx and 429.
    const MAX_ATTEMPTS: u32 = 5;
    let mut attempt = 1u32;
    let tree: Vec<HfTreeEntry> = loop {
        let retry_reason = match apply_auth(client.get(&url), &token).send().await {
            Ok(r) if r.status().is_success() => break r.json().await?,
            Ok(r) if r.status().is_server_error() || r.status().as_u16() == 429 => {
                format!("HTTP {}", r.status())
            }
            Ok(r) => bail!("HF file list for {} returned {}", art.hf_repo, r.status()),
            Err(e) => e.to_string(),
        };
        if attempt >= MAX_ATTEMPTS {
            bail!("HF file list for {} failed: {retry_reason}", art.hf_repo);
        }
        warn!(repo = %art.hf_repo, attempt, reason = %retry_reason, "retrying HF file list");
        tokio::select! {
            _ = st.shutdown_notify.notified() => bail!("download cancelled: daemon shutting down"),
            _ = tokio::time::sleep(Duration::from_secs(2u64 << (attempt - 1).min(4))) => {}
        }
        if st.shutting_down.load(Ordering::Relaxed) {
            bail!("download cancelled: daemon shutting down");
        }
        attempt += 1;
    };
    let manifest = expected_sha256_manifest(tree, files)?;
    fs::create_dir_all(&art_dir)?;
    let tmp = art_dir.join(format!("{MANIFEST_FILE}.tmp"));
    fs::write(&tmp, serde_json::to_vec_pretty(&manifest)?)?;
    fs::rename(&tmp, &path)?;
    Ok(manifest)
}

/// Whole-artifact check after download: hash every file (all shards, not just the first) and
/// compare with `expected`. Any mismatch or missing file rejects the artifact; mismatched files
/// are deleted so the next attempt fetches them again. On success writes [`VERIFIED_MARKER`]
/// and returns the primary (first) file's SHA-256.
fn verify_artifact_envelope(
    dir: &Path,
    files: &[String],
    expected: &HashMap<String, String>,
    stop: &AtomicBool,
) -> Result<String> {
    let _ = fs::remove_file(dir.join(VERIFIED_MARKER));
    let mut bad = Vec::new();
    let mut primary = None;
    for f in files {
        if stop.load(Ordering::Relaxed) {
            bail!("download cancelled: daemon shutting down");
        }
        let path = dir.join(file_basename(f));
        let want = expected
            .get(f)
            .ok_or_else(|| anyhow::anyhow!("no expected SHA-256 for {f}"))?;
        if !path.exists() {
            bad.push(format!("{f}: missing"));
            continue;
        }
        let got = match sha256_file_stoppable(&path, stop) {
            Ok(h) => h,
            // Deleted under us (another caller rejected it): same as missing.
            Err(e)
                if e.downcast_ref::<std::io::Error>().map(|io| io.kind())
                    == Some(std::io::ErrorKind::NotFound) =>
            {
                bad.push(format!("{f}: missing"));
                continue;
            }
            Err(e) => return Err(e),
        };
        if !got.eq_ignore_ascii_case(want) {
            let _ = fs::remove_file(&path);
            bad.push(format!("{f}: expected {want}, got {got}"));
            continue;
        }
        primary.get_or_insert(got);
    }
    if !bad.is_empty() {
        bail!("SHA-256 verification failed: {}", bad.join("; "));
    }
    fs::write(
        dir.join(VERIFIED_MARKER),
        b"all files match the SHA-256 manifest\n",
    )?;
    primary.ok_or_else(|| anyhow::anyhow!("artifact has no files"))
}

/// For an artifact already on disk: true if it is verified (or verifies now). A cached copy
/// from before whole-artifact checks has no marker and is checked before first use. On
/// failure the bad files are deleted and `local_path` cleared, so it is downloaded again.
async fn cached_envelope_ok(st: &Arc<DaemonState>, art: &ArtifactRecord) -> Result<bool> {
    if art.hf_repo == "local" {
        return Ok(true); // imported by hand: hashed at import, no upstream manifest
    }
    let dir = st.cfg.models_cache_dir().join(&art.id);
    if dir.join(VERIFIED_MARKER).exists() {
        return Ok(true);
    }
    let files = artifact_files(art);
    let expected = load_or_fetch_manifest(st, art, &files).await?;
    info!(artifact_id = %art.id, files = files.len(), "verifying SHA-256 of every cached file");
    let st2 = st.clone();
    let res = tokio::task::spawn_blocking(move || {
        verify_artifact_envelope(&dir, &files, &expected, &st2.shutting_down)
    })
    .await?;
    match res {
        Ok(_) => Ok(true),
        Err(e) if e.to_string().starts_with("download cancelled") => Err(e),
        Err(e) => {
            warn!(artifact_id = %art.id, error = %e, "cached model failed verification; re-downloading");
            st.db
                .set_artifact_local_path(art.id.clone(), None, None, None)
                .await?;
            Ok(false)
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DownloadMode {
    /// Active foreground download required by the serial worker right now.
    Foreground,
    /// Non-evicting background prefetch of upcoming `X+1`/`X+2` models while `X` qualifies.
    Prefetch,
}

/// Parse total file size from an HTTP `Content-Range: bytes 0-0/<total>` header.
fn parse_content_range_total(header_val: &str) -> Option<u64> {
    let (_, total_s) = header_val.rsplit_once('/')?;
    total_s.trim().parse::<u64>().ok()
}

/// Probe remote URL with `Range: bytes=0-0` to check HTTP Range support and exact total size.
async fn probe_range_support(
    client: &reqwest::Client,
    token: &Option<String>,
    url: &str,
) -> Option<u64> {
    let resp = apply_auth(client.get(url).header("Range", "bytes=0-0"), token)
        .send()
        .await
        .ok()?;
    if resp.status() != reqwest::StatusCode::PARTIAL_CONTENT {
        return None;
    }
    let cr = resp.headers().get("content-range")?.to_str().ok()?;
    parse_content_range_total(cr)
}

/// Ensure an artifact's weight file(s) exist locally under `<data_root>/cache/models/<id>/`.
/// Convenience wrapper for foreground downloads by the serial execution worker.
pub async fn ensure_artifact_cached(
    st: &Arc<DaemonState>,
    art: &ArtifactRecord,
    protected_artifact_id: Option<&str>,
) -> Result<PathBuf> {
    ensure_artifact_cached_with_mode(st, art, protected_artifact_id, DownloadMode::Foreground).await
}

/// Ensure an artifact's weight file(s) exist locally in either `Foreground` or `Prefetch` mode.
/// Coordinates with `st.in_flight_downloads` so foreground and background workers never race on
/// the same `.part` file, enforces adaptive disk safety reserves, uses multi-chunk parallel
/// HTTP Range streams for large files with `POSIX_FADV_DONTNEED`, and runs a live free-space
/// watchdog during downloads.
pub async fn ensure_artifact_cached_with_mode(
    st: &Arc<DaemonState>,
    art: &ArtifactRecord,
    protected_artifact_id: Option<&str>,
    mode: DownloadMode,
) -> Result<PathBuf> {
    // 1. Fast path: already cached on disk (check DB too in case prefetch just finished)
    if let Some(ref lp) = art.local_path {
        let p = PathBuf::from(lp);
        if p.exists() && cached_envelope_ok(st, art).await? {
            return Ok(p);
        }
    }
    let aid_check = art.id.clone();
    if let Ok(Some(fresh)) = st
        .db
        .read(move |conn| db_ro::get_artifact(conn, &aid_check))
        .await
        && let Some(ref lp) = fresh.local_path
    {
        let p = PathBuf::from(lp);
        if p.exists() && cached_envelope_ok(st, &fresh).await? {
            return Ok(p);
        }
    }

    // 2. Deduplicate against any in-flight foreground/prefetch download of the same artifact
    let my_notify = loop {
        let existing = {
            let mut guard = st.in_flight_downloads.lock().await;
            if let Some(n) = guard.get(&art.id) {
                Some(n.clone())
            } else {
                let n = Arc::new(tokio::sync::Notify::new());
                guard.insert(art.id.clone(), n.clone());
                break n;
            }
        };
        if let Some(wait_notify) = existing {
            if mode == DownloadMode::Prefetch {
                bail!("prefetch skipped: artifact {} already downloading", art.id);
            }
            // Foreground waits for the already-running background prefetch to finish,
            // mirroring its live progress into ActivePhase::Downloading!
            info!(artifact_id = %art.id, "promoting active background prefetch to foreground");
            loop {
                if let Some(pf) = st.current_snapshot().prefetch
                    && pf.artifact_id == art.id
                {
                    st.update_live_phase(ActivePhase::Downloading {
                        model_id: pf.model_id,
                        artifact_id: pf.artifact_id,
                        filename: pf.filename,
                        bytes_done: pf.bytes_done,
                        bytes_total: pf.bytes_total,
                        bytes_per_sec: pf.bytes_per_sec,
                    });
                }
                tokio::select! {
                    biased;
                    _ = st.shutdown_notify.notified() => bail!("download cancelled: daemon shutting down"),
                    _ = st.active_cancel.notified() => {
                        st.prefetch_cancel.notify_waiters();
                        bail!("download cancelled by user");
                    }
                    _ = wait_notify.notified() => break,
                    _ = tokio::time::sleep(Duration::from_millis(500)) => {
                        let still_in_flight = st.in_flight_downloads.lock().await.contains_key(&art.id);
                        if !still_in_flight {
                            break;
                        }
                    }
                }
            }
            // Check if the awaited download succeeded
            let aid_recheck = art.id.clone();
            if let Ok(Some(fresh)) = st
                .db
                .read(move |conn| db_ro::get_artifact(conn, &aid_recheck))
                .await
                && let Some(ref lp) = fresh.local_path
            {
                let p = PathBuf::from(lp);
                if p.exists() && cached_envelope_ok(st, &fresh).await? {
                    return Ok(p);
                }
            }
            // Otherwise loop and acquire the in-flight slot ourselves
        }
    };

    let res = run_artifact_download(st, art, protected_artifact_id, mode).await;

    // Release in-flight slot and wake any waiter
    {
        let mut guard = st.in_flight_downloads.lock().await;
        guard.remove(&art.id);
    }
    my_notify.notify_waiters();
    if mode == DownloadMode::Prefetch {
        st.set_prefetch(None);
    }
    res
}

async fn run_artifact_download(
    st: &Arc<DaemonState>,
    art: &ArtifactRecord,
    protected_artifact_id: Option<&str>,
    mode: DownloadMode,
) -> Result<PathBuf> {
    // A file that fails the whole-artifact check is deleted; fetch it once more before giving
    // up (a corrupted transfer), but not forever (a bad upstream file or manifest).
    match run_artifact_download_once(st, art, protected_artifact_id, mode).await {
        Err(e) if e.to_string().starts_with("SHA-256 verification failed") => {
            warn!(artifact_id = %art.id, error = %e, "re-downloading files that failed verification");
            run_artifact_download_once(st, art, protected_artifact_id, mode).await
        }
        other => other,
    }
}

async fn run_artifact_download_once(
    st: &Arc<DaemonState>,
    art: &ArtifactRecord,
    protected_artifact_id: Option<&str>,
    mode: DownloadMode,
) -> Result<PathBuf> {
    // Pre-download adaptive disk budget check (evicting inactive models only in Foreground mode).
    // Subtract any already-present partial bytes under this artifact's own directory so resumes
    // don't double-count sparse/partial `.part` files against the storage cap.
    let existing_art_bytes = dir_size_bytes(&st.cfg.models_cache_dir().join(&art.id));
    let remaining_bytes = art.size_bytes.saturating_sub(existing_art_bytes);
    let budget =
        ensure_disk_budget_for_download(st, remaining_bytes, protected_artifact_id, mode).await?;

    let art_dir = st.cfg.models_cache_dir().join(&art.id);
    fs::create_dir_all(&art_dir)?;

    let files_to_fetch = artifact_files(art);
    // Expected hashes first: an artifact we could not verify is never downloaded.
    let expected = load_or_fetch_manifest(st, art, &files_to_fetch).await?;

    let (client, token) = build_hf_client(&st.cfg)?;
    let mut primary_local: Option<PathBuf> = None;
    let mut cumulative_done: u64 = 0;

    for rel_file in &files_to_fetch {
        let basename = Path::new(rel_file)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(rel_file);
        let final_path = art_dir.join(basename);
        let part_path = art_dir.join(format!("{basename}.part"));
        let done_path = art_dir.join(format!("{basename}.part.done"));

        if !final_path.exists() {
            let url = format!(
                "https://huggingface.co/{}/resolve/{}/{}",
                art.hf_repo, art.hf_commit_sha, rel_file
            );
            let concurrency = st.cfg.download_concurrency.clamp(1, 8);
            let remote_total = if concurrency > 1 {
                probe_range_support(&client, &token, &url).await
            } else {
                None
            };

            const PARALLEL_MIN_BYTES: u64 = 64 * 1024 * 1024; // 64 MiB
            const PARALLEL_CHUNK_SIZE: u64 = 16 * 1024 * 1024; // 16 MiB per Range chunk
            if let Some(total_len) = remote_total
                && concurrency > 1
                && total_len >= PARALLEL_MIN_BYTES
            {
                let fetched = download_file_parallel_chunks(
                    st,
                    &client,
                    &token,
                    &url,
                    art,
                    basename,
                    &part_path,
                    &done_path,
                    total_len,
                    PARALLEL_CHUNK_SIZE,
                    cumulative_done,
                    concurrency,
                    budget.min_free_bytes,
                    mode,
                )
                .await?;
                cumulative_done += fetched;
            } else {
                drop_parallel_partial_for_single_stream(&part_path, &done_path);
                let fetched = download_file_single_stream(
                    st,
                    &client,
                    &token,
                    &url,
                    art,
                    rel_file,
                    basename,
                    &part_path,
                    cumulative_done,
                    budget.min_free_bytes,
                    mode,
                )
                .await?;
                cumulative_done += fetched;
            }

            let _ = fs::remove_file(&done_path);
            fs::rename(&part_path, &final_path)?;
        } else if let Ok(m) = fs::metadata(&final_path) {
            cumulative_done += m.len();
        }

        if primary_local.is_none() {
            primary_local = Some(final_path);
        }
    }

    let local = primary_local.ok_or_else(|| anyhow::anyhow!("no files fetched for artifact"))?;
    info!(artifact_id = %art.id, files = files_to_fetch.len(), "verifying SHA-256 of every downloaded file");
    let primary_sha = {
        let dir = art_dir.clone();
        let files = files_to_fetch.clone();
        let st2 = st.clone();
        Some(
            tokio::task::spawn_blocking(move || {
                verify_artifact_envelope(&dir, &files, &expected, &st2.shutting_down)
            })
            .await??,
        )
    };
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

#[allow(clippy::too_many_arguments)]
fn emit_download_progress(
    st: &Arc<DaemonState>,
    art: &ArtifactRecord,
    basename: &str,
    bytes_done: u64,
    bytes_per_sec: f64,
    mode: DownloadMode,
    last_sse_emit: &mut Instant,
    last_sse_pct: &mut f64,
) {
    let total = art.size_bytes.max(bytes_done);
    let pct = if total > 0 {
        (bytes_done as f64 / total as f64) * 100.0
    } else {
        0.0
    };
    match mode {
        DownloadMode::Foreground => {
            let phase = ActivePhase::Downloading {
                model_id: art.model_id.clone(),
                artifact_id: art.id.clone(),
                filename: basename.to_string(),
                bytes_done,
                bytes_total: total,
                bytes_per_sec,
            };
            let emit_sse = (last_sse_emit.elapsed().as_secs() >= 5 && (pct - *last_sse_pct) >= 1.0)
                || last_sse_emit.elapsed().as_secs() >= 15
                || *last_sse_pct < 0.0;
            if emit_sse {
                st.set_phase(phase);
                *last_sse_emit = Instant::now();
                *last_sse_pct = pct;
            } else {
                st.update_live_phase(phase);
            }
        }
        DownloadMode::Prefetch => {
            st.set_prefetch(Some(PrefetchStatus {
                model_id: art.model_id.clone(),
                artifact_id: art.id.clone(),
                filename: basename.to_string(),
                bytes_done,
                bytes_total: total,
                bytes_per_sec,
            }));
        }
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
struct ChunkDoneState {
    total_len: u64,
    chunk_size: u64,
    completed: Vec<usize>,
}

/// Multi-chunk parallel HTTP `Range` downloader with resumable chunk bitmap,
/// `POSIX_FADV_DONTNEED` page-cache eviction, and live free-space watchdog.
#[allow(clippy::too_many_arguments)]
async fn download_file_parallel_chunks(
    st: &Arc<DaemonState>,
    client: &reqwest::Client,
    token: &Option<String>,
    url: &str,
    art: &ArtifactRecord,
    basename: &str,
    part_path: &Path,
    done_path: &Path,
    total_len: u64,
    chunk_size: u64,
    file_base_offset: u64,
    concurrency: usize,
    min_free_bytes: u64,
    mode: DownloadMode,
) -> Result<u64> {
    let chunk_size = chunk_size.max(4096);
    let num_chunks = total_len.div_ceil(chunk_size) as usize;

    let mut completed_set: HashSet<usize> = HashSet::new();
    let existing_part_len = fs::metadata(part_path).map(|m| m.len()).unwrap_or(0);
    if existing_part_len == total_len
        && let Ok(raw) = fs::read_to_string(done_path)
        && let Ok(saved) = serde_json::from_str::<ChunkDoneState>(&raw)
        && saved.total_len == total_len
        && saved.chunk_size == chunk_size
    {
        for idx in saved.completed {
            if idx < num_chunks {
                completed_set.insert(idx);
            }
        }
    }

    let file = OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .truncate(false)
        .open(part_path)?;
    if existing_part_len != total_len {
        file.set_len(total_len)?;
        completed_set.clear();
    }
    let file = Arc::new(file);

    let pending_chunks: Vec<usize> = (0..num_chunks)
        .filter(|i| !completed_set.contains(i))
        .collect();
    let already_done_bytes: u64 = completed_set
        .iter()
        .map(|&i| {
            let start = (i as u64) * chunk_size;
            let end = (start + chunk_size).min(total_len);
            end - start
        })
        .sum();

    info!(
        artifact_id = %art.id,
        file = %basename,
        total_mb = total_len / (1024 * 1024),
        concurrency,
        resumed_chunks = completed_set.len(),
        pending_chunks = pending_chunks.len(),
        ?mode,
        "downloading model artifact with parallel HTTP Range chunks"
    );

    let pending = Arc::new(pending_chunks);
    let next_idx = Arc::new(AtomicUsize::new(0));
    let file_done_bytes = Arc::new(AtomicU64::new(already_done_bytes));
    let session_bytes = Arc::new(AtomicU64::new(0));
    let abort_flag = Arc::new(AtomicBool::new(false));
    let abort_reason: Arc<std::sync::Mutex<Option<String>>> = Arc::new(std::sync::Mutex::new(None));
    // Set only by the low-disk watchdog: then the partial file is deleted to free space.
    let discard_partial = AtomicBool::new(false);
    let completed_lock = Arc::new(std::sync::Mutex::new(completed_set));
    let done_path_arc = Arc::new(done_path.to_path_buf());
    let started = Instant::now();

    let cancel_notify = match mode {
        DownloadMode::Foreground => st.active_cancel.clone(),
        DownloadMode::Prefetch => st.prefetch_cancel.clone(),
    };

    // Spawn worker tasks
    let mut handles = Vec::with_capacity(concurrency);
    for _ in 0..concurrency {
        let st_w = st.clone();
        let client_w = client.clone();
        let token_w = token.clone();
        let url_w = url.to_string();
        let file_w = file.clone();
        let pending_w = pending.clone();
        let next_w = next_idx.clone();
        let file_done_w = file_done_bytes.clone();
        let sess_w = session_bytes.clone();
        let abort_w = abort_flag.clone();
        let reason_w = abort_reason.clone();
        let comp_w = completed_lock.clone();
        let done_p_w = done_path_arc.clone();
        let cancel_w = cancel_notify.clone();

        handles.push(tokio::spawn(async move {
            const MAX_CHUNK_ATTEMPTS: u32 = 5;
            loop {
                if abort_w.load(Ordering::Relaxed)
                    || st_w.shutting_down.load(Ordering::Relaxed)
                {
                    return;
                }
                let pos = next_w.fetch_add(1, Ordering::Relaxed);
                let Some(&chunk_idx) = pending_w.get(pos) else {
                    return;
                };
                let start = (chunk_idx as u64) * chunk_size;
                let end_excl = (start + chunk_size).min(total_len);
                let expected_len = (end_excl - start) as usize;
                let range_hdr = format!("bytes={}-{}", start, end_excl - 1);

                let mut attempt = 1u32;
                let mut ok = false;
                while attempt <= MAX_CHUNK_ATTEMPTS && !abort_w.load(Ordering::Relaxed) {
                    let req = apply_auth(client_w.get(&url_w).header("Range", &range_hdr), &token_w);
                    let resp_res = tokio::select! {
                        biased;
                        _ = st_w.shutdown_notify.notified() => {
                            abort_w.store(true, Ordering::Relaxed);
                            *reason_w.lock().unwrap() = Some("download cancelled: daemon shutting down".into());
                            return;
                        }
                        _ = cancel_w.notified() => {
                            abort_w.store(true, Ordering::Relaxed);
                            *reason_w.lock().unwrap() = Some("download cancelled by user".into());
                            return;
                        }
                        r = req.send() => r,
                    };

                    let resp = match resp_res {
                        Ok(r) if r.status() == reqwest::StatusCode::PARTIAL_CONTENT => r,
                        Ok(r) => {
                            let status = r.status();
                            if attempt == MAX_CHUNK_ATTEMPTS {
                                abort_w.store(true, Ordering::Relaxed);
                                *reason_w.lock().unwrap() = Some(format!("HF chunk {chunk_idx} failed with {status}"));
                                return;
                            }
                            let delay = Duration::from_secs(2u64 << (attempt - 1).min(4));
                            tokio::select! {
                                biased;
                                _ = st_w.shutdown_notify.notified() => {
                                    abort_w.store(true, Ordering::Relaxed);
                                    *reason_w.lock().unwrap() = Some("download cancelled: daemon shutting down".into());
                                    return;
                                }
                                _ = cancel_w.notified() => {
                                    abort_w.store(true, Ordering::Relaxed);
                                    *reason_w.lock().unwrap() = Some("download cancelled by user".into());
                                    return;
                                }
                                _ = tokio::time::sleep(delay) => {}
                            }
                            attempt += 1;
                            continue;
                        }
                        Err(e) => {
                            if attempt == MAX_CHUNK_ATTEMPTS {
                                abort_w.store(true, Ordering::Relaxed);
                                *reason_w.lock().unwrap() = Some(format!("HF chunk {chunk_idx} request error: {e}"));
                                return;
                            }
                            let delay = Duration::from_secs(2u64 << (attempt - 1).min(4));
                            tokio::select! {
                                biased;
                                _ = st_w.shutdown_notify.notified() => {
                                    abort_w.store(true, Ordering::Relaxed);
                                    *reason_w.lock().unwrap() = Some("download cancelled: daemon shutting down".into());
                                    return;
                                }
                                _ = cancel_w.notified() => {
                                    abort_w.store(true, Ordering::Relaxed);
                                    *reason_w.lock().unwrap() = Some("download cancelled by user".into());
                                    return;
                                }
                                _ = tokio::time::sleep(delay) => {}
                            }
                            attempt += 1;
                            continue;
                        }
                    };

                    let mut stream = resp.bytes_stream();
                    let mut buf = Vec::with_capacity(expected_len);
                    let mut chunk_added = 0u64;
                    let mut chunk_err = false;
                    loop {
                        if abort_w.load(Ordering::Relaxed) {
                            return;
                        }
                        let next_item = tokio::select! {
                            biased;
                            _ = st_w.shutdown_notify.notified() => {
                                abort_w.store(true, Ordering::Relaxed);
                                *reason_w.lock().unwrap() = Some("download cancelled: daemon shutting down".into());
                                return;
                            }
                            _ = cancel_w.notified() => {
                                abort_w.store(true, Ordering::Relaxed);
                                *reason_w.lock().unwrap() = Some("download cancelled by user".into());
                                return;
                            }
                            item = stream.next() => item,
                        };
                        let Some(item) = next_item else {
                            break;
                        };
                        match item {
                            Ok(b) => {
                                if buf.len() + b.len() > expected_len {
                                    chunk_err = true;
                                    break;
                                }
                                let n = b.len() as u64;
                                buf.extend_from_slice(&b);
                                chunk_added += n;
                                file_done_w.fetch_add(n, Ordering::Relaxed);
                                sess_w.fetch_add(n, Ordering::Relaxed);
                            }
                            Err(_) => {
                                chunk_err = true;
                                break;
                            }
                        }
                    }

                    if !chunk_err && buf.len() == expected_len {
                        let f_write = file_w.clone();
                        let write_res = tokio::task::spawn_blocking(move || -> Result<()> {
                            f_write.write_all_at(&buf, start)?;
                            // On disk before the chunk is recorded as done: a kept .part.done
                            // must never list chunks a crash or power loss lost.
                            f_write.sync_data()?;
                            fadvise_dontneed(&f_write, start, buf.len() as u64);
                            Ok(())
                        })
                        .await;
                        match write_res {
                            Ok(Ok(())) => {
                                {
                                    let mut guard = comp_w.lock().unwrap();
                                    guard.insert(chunk_idx);
                                    let snap_state = ChunkDoneState {
                                        total_len,
                                        chunk_size,
                                        completed: guard.iter().copied().collect(),
                                    };
                                    if let Ok(json) = serde_json::to_string(&snap_state) {
                                        let tmp_done = done_p_w.with_extension("done.tmp");
                                        if fs::write(&tmp_done, json).is_ok() {
                                            let _ = fs::rename(&tmp_done, &*done_p_w);
                                        }
                                    }
                                }
                                ok = true;
                                break;
                            }
                            _ => {
                                abort_w.store(true, Ordering::Relaxed);
                                *reason_w.lock().unwrap() = Some(format!("disk write failed at offset {start}"));
                                return;
                            }
                        }
                    } else {
                        // Roll back partial progress counter for this failed attempt before retry
                        file_done_w.fetch_sub(chunk_added, Ordering::Relaxed);
                        sess_w.fetch_sub(chunk_added, Ordering::Relaxed);
                        if attempt == MAX_CHUNK_ATTEMPTS {
                            abort_w.store(true, Ordering::Relaxed);
                            *reason_w.lock().unwrap() = Some(format!(
                                "HF chunk {chunk_idx} incomplete ({}/{} bytes)",
                                buf.len(),
                                expected_len
                            ));
                            return;
                        }
                        let delay = Duration::from_secs(2u64 << (attempt - 1).min(4));
                        tokio::select! {
                            biased;
                            _ = st_w.shutdown_notify.notified() => {
                                abort_w.store(true, Ordering::Relaxed);
                                *reason_w.lock().unwrap() = Some("download cancelled: daemon shutting down".into());
                                return;
                            }
                            _ = cancel_w.notified() => {
                                abort_w.store(true, Ordering::Relaxed);
                                *reason_w.lock().unwrap() = Some("download cancelled by user".into());
                                return;
                            }
                            _ = tokio::time::sleep(delay) => {}
                        }
                        attempt += 1;
                    }
                }
                if !ok {
                    return;
                }
            }
        }));
    }

    // Monitor progress + live free-space watchdog every 500ms / 5s until all workers complete
    let mut last_sse_emit = Instant::now();
    let mut last_sse_pct = -10.0_f64;
    let mut last_disk_check = Instant::now();
    loop {
        if handles.iter().all(|h| h.is_finished()) {
            break;
        }
        let done_now = file_base_offset + file_done_bytes.load(Ordering::Relaxed);
        let elapsed = started.elapsed().as_secs_f64().max(0.001);
        let bps = session_bytes.load(Ordering::Relaxed) as f64 / elapsed;
        emit_download_progress(
            st,
            art,
            basename,
            done_now,
            bps,
            mode,
            &mut last_sse_emit,
            &mut last_sse_pct,
        );

        // Live free-space watchdog: protect unrelated apps if disk drops below reserve mid-download!
        if last_disk_check.elapsed().as_secs() >= 5 {
            if let Some(free_now) = hw::fs_free_bytes(&st.cfg.data_root)
                && free_now < min_free_bytes
            {
                warn!(
                    free_gib = format!("{:.1}", free_now as f64 / GIB as f64),
                    reserve_gib = format!("{:.1}", min_free_bytes as f64 / GIB as f64),
                    ?mode,
                    "free disk space dropped below safety reserve mid-download; aborting and cleaning .part"
                );
                discard_partial.store(true, Ordering::Relaxed);
                abort_flag.store(true, Ordering::Relaxed);
                *abort_reason.lock().unwrap() = Some(format!(
                    "skipped:insufficient_disk (live free {:.1} GiB < reserve {:.1} GiB)",
                    free_now as f64 / GIB as f64,
                    min_free_bytes as f64 / GIB as f64
                ));
                break;
            }
            last_disk_check = Instant::now();
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }

    for h in handles {
        let _ = h.await;
    }

    if abort_flag.load(Ordering::Relaxed) {
        drop(file);
        let msg = abort_reason
            .lock()
            .unwrap()
            .clone()
            .unwrap_or_else(|| "parallel download aborted".to_string());
        // Keep .part and .part.done on shutdown or cancel, so the next attempt (e.g. after an
        // msd switch) resumes from the finished chunks instead of starting over. Only the
        // low-disk watchdog deletes them, because there the space itself is the problem.
        // A partial whose artifact is no longer needed is removed by reap_unreferenced_models.
        if discard_partial.load(Ordering::Relaxed) {
            let _ = fs::remove_file(part_path);
            let _ = fs::remove_file(done_path);
        }
        bail!("{msg}");
    }

    file.sync_all()?;
    drop(file);

    Ok(total_len)
}

#[allow(clippy::too_many_arguments)]
async fn download_file_single_stream(
    st: &Arc<DaemonState>,
    client: &reqwest::Client,
    token: &Option<String>,
    url: &str,
    art: &ArtifactRecord,
    rel_file: &str,
    basename: &str,
    part_path: &Path,
    file_base_offset: u64,
    min_free_bytes: u64,
    mode: DownloadMode,
) -> Result<u64> {
    const MAX_ATTEMPTS: u32 = 5;
    const FADVISE_STRIDE: u64 = 64 * 1024 * 1024;
    let started = Instant::now();
    let mut last_snap_update = Instant::now();
    let mut last_sse_emit = Instant::now();
    let mut last_sse_pct = -10.0_f64;
    let mut last_disk_check = Instant::now();
    let mut session_downloaded: u64 = 0;
    let cancel_notify = match mode {
        DownloadMode::Foreground => st.active_cancel.clone(),
        DownloadMode::Prefetch => st.prefetch_cancel.clone(),
    };

    let mut attempt = 1u32;
    let final_file_len: u64;
    loop {
        if st.shutting_down.load(Ordering::Relaxed) {
            bail!("download cancelled: daemon shutting down");
        }
        let resume_from = fs::metadata(part_path).map(|m| m.len()).unwrap_or(0);
        if attempt == 1 {
            info!(
                artifact_id = %art.id,
                file = %rel_file,
                resume_from,
                ?mode,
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

        let mut req = apply_auth(client.get(url), token);
        if resume_from > 0 {
            req = req.header("Range", format!("bytes={resume_from}-"));
        }
        let send_res = tokio::select! {
            biased;
            _ = st.shutdown_notify.notified() => {
                bail!("download cancelled: daemon shutting down");
            }
            _ = cancel_notify.notified() => {
                bail!("download cancelled by user");
            }
            r = req.send() => r,
        };

        let resp = match send_res {
            Ok(r) => r,
            Err(e) if attempt < MAX_ATTEMPTS => {
                warn!(file = %rel_file, attempt, error = %e, "transient HF request error; backing off");
                let delay = Duration::from_secs(2u64 << (attempt - 1).min(4));
                tokio::select! {
                    biased;
                    _ = st.shutdown_notify.notified() => {
                        bail!("download cancelled: daemon shutting down");
                    }
                    _ = cancel_notify.notified() => {
                        bail!("download cancelled by user");
                    }
                    _ = tokio::time::sleep(delay) => {}
                }
                attempt += 1;
                continue;
            }
            Err(e) => {
                let _ = fs::remove_file(part_path);
                return Err(e).with_context(|| format!("requesting {url}"));
            }
        };

        if resp.status() == reqwest::StatusCode::RANGE_NOT_SATISFIABLE && resume_from > 0 {
            final_file_len = resume_from;
            break;
        }
        if !resp.status().is_success() {
            let status = resp.status();
            if attempt < MAX_ATTEMPTS && (status.is_server_error() || status.as_u16() == 429) {
                warn!(file = %rel_file, attempt, %status, "retryable HF status; backing off");
                let delay = Duration::from_secs(2u64 << (attempt - 1).min(4));
                tokio::select! {
                    biased;
                    _ = st.shutdown_notify.notified() => {
                        bail!("download cancelled: daemon shutting down");
                    }
                    _ = cancel_notify.notified() => {
                        bail!("download cancelled by user");
                    }
                    _ = tokio::time::sleep(delay) => {}
                }
                attempt += 1;
                continue;
            }
            let _ = fs::remove_file(part_path);
            bail!("HF download {} failed with {}", url, status);
        }

        let (mut file, mut file_written) =
            if resp.status() == reqwest::StatusCode::PARTIAL_CONTENT && resume_from > 0 {
                let f = OpenOptions::new().append(true).open(part_path)?;
                (f, resume_from)
            } else {
                let f = File::create(part_path)?;
                (f, 0u64)
            };
        let mut last_fadvise_offset = file_written;

        let mut stream = resp.bytes_stream();
        let mut stream_err: Option<anyhow::Error> = None;
        loop {
            if st.shutting_down.load(Ordering::Relaxed) {
                drop(file);
                bail!("download cancelled: daemon shutting down");
            }
            let next_item = tokio::select! {
                biased;
                _ = st.shutdown_notify.notified() => {
                    drop(file);
                    bail!("download cancelled: daemon shutting down");
                }
                _ = cancel_notify.notified() => {
                    drop(file);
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
                    stream_err =
                        Some(anyhow::Error::new(e).context(format!("streaming {rel_file}")));
                    break;
                }
            };
            file.write_all(&bytes)?;
            file_written += bytes.len() as u64;
            session_downloaded += bytes.len() as u64;

            if file_written.saturating_sub(last_fadvise_offset) >= FADVISE_STRIDE {
                let _ = file.flush();
                fadvise_dontneed(
                    &file,
                    last_fadvise_offset,
                    file_written - last_fadvise_offset,
                );
                last_fadvise_offset = file_written;
            }

            if last_disk_check.elapsed().as_secs() >= 5 {
                if let Some(free_now) = hw::fs_free_bytes(&st.cfg.data_root)
                    && free_now < min_free_bytes
                {
                    drop(file);
                    let _ = fs::remove_file(part_path);
                    bail!(
                        "skipped:insufficient_disk (live free {:.1} GiB < reserve {:.1} GiB)",
                        free_now as f64 / GIB as f64,
                        min_free_bytes as f64 / GIB as f64
                    );
                }
                last_disk_check = Instant::now();
            }

            if last_snap_update.elapsed().as_millis() >= 500 {
                let elapsed = started.elapsed().as_secs_f64().max(0.001);
                emit_download_progress(
                    st,
                    art,
                    basename,
                    file_base_offset + file_written,
                    session_downloaded as f64 / elapsed,
                    mode,
                    &mut last_sse_emit,
                    &mut last_sse_pct,
                );
                last_snap_update = Instant::now();
            }
        }
        file.flush()?;
        file.sync_all()?;
        fadvise_dontneed(
            &file,
            last_fadvise_offset,
            file_written.saturating_sub(last_fadvise_offset),
        );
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
                let delay = Duration::from_secs(2u64 << (attempt - 1).min(4));
                tokio::select! {
                    biased;
                    _ = st.shutdown_notify.notified() => {
                        bail!("download cancelled: daemon shutting down");
                    }
                    _ = cancel_notify.notified() => {
                        bail!("download cancelled by user");
                    }
                    _ = tokio::time::sleep(delay) => {}
                }
                attempt += 1;
                continue;
            }
            let _ = fs::remove_file(part_path);
            return Err(err);
        }
        final_file_len = file_written;
        break;
    }
    Ok(final_file_len)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum EvictTier {
    /// Incomplete `.part` directory on disk with refcount == 0.
    OrphanPartial = 0,
    /// Unreferenced (`refcount == 0`) completed model that is disqualified, pruned, dropped,
    /// errored, skipped, or unranked.
    UnreferencedLowValue = 1,
    /// Unreferenced (`refcount == 0`) qualified completed model, not pinned.
    UnreferencedQualified = 2,
    /// Unreferenced (`refcount == 0`) pinned model (top-N, finalist-eligible, or Pareto).
    /// Protected from prefetch eviction and normal `msc gc --models`; foreground downloads only
    /// evict it when disk/cache budget strictly requires space.
    PinnedUnreferenced = 3,
    /// Referenced (`refcount > 0`, inactive) queued model.
    /// Evicted only in Foreground mode when disk/cache budget strictly requires space.
    InactiveReferenced = 4,
}

#[derive(Debug, Clone)]
struct CacheCandidate {
    artifact_id: String,
    tier: EvictTier,
    on_disk_bytes: u64,
    best_rank: usize,
    score_millipoints: i64,
    max_priority: i32,
    last_used_at: String,
}

fn cmp_eviction_order(a: &CacheCandidate, b: &CacheCandidate) -> std::cmp::Ordering {
    a.tier.cmp(&b.tier).then_with(|| match a.tier {
        EvictTier::OrphanPartial | EvictTier::UnreferencedLowValue => a
            .last_used_at
            .cmp(&b.last_used_at)
            .then_with(|| a.artifact_id.cmp(&b.artifact_id)),
        EvictTier::UnreferencedQualified => a
            .score_millipoints
            .cmp(&b.score_millipoints)
            .then_with(|| a.last_used_at.cmp(&b.last_used_at))
            .then_with(|| a.artifact_id.cmp(&b.artifact_id)),
        EvictTier::PinnedUnreferenced => b
            .best_rank
            .cmp(&a.best_rank)
            .then_with(|| a.score_millipoints.cmp(&b.score_millipoints))
            .then_with(|| a.last_used_at.cmp(&b.last_used_at))
            .then_with(|| a.artifact_id.cmp(&b.artifact_id)),
        EvictTier::InactiveReferenced => a
            .max_priority
            .cmp(&b.max_priority)
            .then_with(|| a.last_used_at.cmp(&b.last_used_at))
            .then_with(|| a.artifact_id.cmp(&b.artifact_id)),
    })
}

/// Collect all evictable cached artifacts on disk in priority/LRU eviction order.
/// Always excludes `hf_repo == "local"`, `active_artifact_id`, `protected_artifact_id`,
/// and any currently `in_flight_downloads`.
async fn collect_cache_candidates(
    st: &Arc<DaemonState>,
    protected_artifact_id: Option<&str>,
) -> Result<Vec<CacheCandidate>> {
    let keep_top = st.cfg.keep_top_n_models;
    let l1_min = st.cfg.l1_min_pass_rate;
    let top_k = st.cfg.stage2_top_k;
    let margin = st.cfg.stage2_leader_margin;
    let s3_repeats = st.cfg.stage3_repeats;
    let devices = st.cfg.enabled_devices.clone();
    let cache_dir = st.cfg.models_cache_dir();

    let mut candidates = st
        .db
        .read(move |conn| {
            let models = db_ro::list_models(conn)?;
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

            let model_priority: HashMap<String, i32> =
                models.iter().map(|m| (m.id.clone(), m.priority)).collect();
            let held_models: HashSet<String> = models
                .iter()
                .filter(|m| !matches!(m.status, ModelStatus::Completed | ModelStatus::Active))
                .map(|m| m.id.clone())
                .collect();

            let (_, qualified, _) = score_configs(&cfgs, &tasks, &runs, l1_min, SortMode::Accuracy);
            let cfg_to_art: HashMap<String, String> = cfgs
                .iter()
                .map(|c| (c.id.clone(), c.artifact_id.clone()))
                .collect();

            let mut pinned = HashSet::new();
            let mut best_rank_by_art: HashMap<String, usize> = HashMap::new();
            let mut best_score_by_art: HashMap<String, i64> = HashMap::new();
            let mut qualified_arts: HashSet<String> = HashSet::new();

            for (rank, s) in qualified.iter().enumerate() {
                if let Some(aid) = cfg_to_art.get(&s.config_id) {
                    qualified_arts.insert(aid.clone());
                    best_rank_by_art
                        .entry(aid.clone())
                        .and_modify(|r| *r = (*r).min(rank))
                        .or_insert(rank);
                    let score_mp = (s.weighted_score_norm * 1_000_000.0).round() as i64;
                    best_score_by_art
                        .entry(aid.clone())
                        .and_modify(|sc| *sc = (*sc).max(score_mp))
                        .or_insert(score_mp);
                    if keep_top > 0 && (rank < keep_top || s.is_pareto) {
                        pinned.insert(aid.clone());
                    }
                }
            }

            if keep_top > 0 {
                let enabled_cfgs: Vec<_> = cfgs
                    .iter()
                    .filter(|c| devices.is_empty() || devices.contains(&c.device))
                    .cloned()
                    .collect();
                let finalists = crate::hopper::finalist_candidate_config_ids(
                    &enabled_cfgs,
                    &tasks,
                    &runs,
                    &held_models,
                    top_k,
                    margin,
                    s3_repeats,
                );
                for cid in finalists {
                    if let Some(aid) = cfg_to_art.get(&cid) {
                        pinned.insert(aid.clone());
                    }
                }
            }

            // Most recent run timestamp per artifact (for true LRU eviction).
            let mut last_used_by_art: HashMap<String, String> = HashMap::new();
            for r in &runs {
                if let Some(aid) = cfg_to_art.get(&r.config_id)
                    && let Some(ts) = r.finished_at.as_deref().or(r.started_at.as_deref())
                {
                    last_used_by_art
                        .entry(aid.clone())
                        .and_modify(|cur| {
                            if ts > cur.as_str() {
                                *cur = ts.to_string();
                            }
                        })
                        .or_insert_with(|| ts.to_string());
                }
            }

            // Highest model/config priority among non-terminal configs on enabled devices.
            let mut max_prio_by_art: HashMap<String, i32> = HashMap::new();
            for c in &cfgs {
                if c.status.is_terminal() {
                    continue;
                }
                if !devices.is_empty() && !devices.contains(&c.device) {
                    continue;
                }
                let p = model_priority
                    .get(&c.model_id)
                    .copied()
                    .unwrap_or(c.priority)
                    .max(c.priority);
                max_prio_by_art
                    .entry(c.artifact_id.clone())
                    .and_modify(|cur| *cur = (*cur).max(p))
                    .or_insert(p);
            }

            let mut list = Vec::new();
            for a in arts {
                if a.hf_repo == "local" {
                    continue;
                }
                let dir = cache_dir.join(&a.id);
                let on_disk = a
                    .local_path
                    .as_deref()
                    .is_some_and(|lp| Path::new(lp).exists())
                    || dir.exists();
                if !on_disk {
                    continue;
                }
                let rc = db_ro::artifact_active_refcount(conn, &a.id, &devices)?;
                let is_partial = a.local_path.is_none();
                let tier = if rc > 0 {
                    EvictTier::InactiveReferenced
                } else if is_partial {
                    EvictTier::OrphanPartial
                } else if pinned.contains(&a.id) {
                    EvictTier::PinnedUnreferenced
                } else if qualified_arts.contains(&a.id) {
                    EvictTier::UnreferencedQualified
                } else {
                    EvictTier::UnreferencedLowValue
                };

                let fetched = a.fetched_at.unwrap_or_default();
                let last_used_at = match last_used_by_art.get(&a.id) {
                    Some(ts) if ts.as_str() > fetched.as_str() => ts.clone(),
                    _ => fetched,
                };

                let on_disk_bytes = if dir.exists() {
                    dir_size_bytes(&dir)
                } else {
                    0
                };

                list.push(CacheCandidate {
                    artifact_id: a.id.clone(),
                    tier,
                    on_disk_bytes,
                    best_rank: best_rank_by_art.get(&a.id).copied().unwrap_or(usize::MAX),
                    score_millipoints: best_score_by_art.get(&a.id).copied().unwrap_or(-1),
                    max_priority: max_prio_by_art.get(&a.id).copied().unwrap_or(i32::MIN),
                    last_used_at,
                });
            }
            Ok(list)
        })
        .await?;

    let active_art = st.active_artifact_id.read().await.clone();
    let in_flight: HashSet<String> = st
        .in_flight_downloads
        .lock()
        .await
        .keys()
        .cloned()
        .collect();

    candidates.retain(|c| {
        !in_flight.contains(&c.artifact_id)
            && protected_artifact_id != Some(c.artifact_id.as_str())
            && active_art.as_deref() != Some(c.artifact_id.as_str())
    });
    candidates.sort_by(cmp_eviction_order);
    Ok(candidates)
}

async fn ensure_disk_budget_for_download(
    st: &Arc<DaemonState>,
    next_bytes: u64,
    protected_artifact_id: Option<&str>,
    mode: DownloadMode,
) -> Result<hw::StorageBudget> {
    let (fs_total, free_disk) =
        hw::fs_space_bytes(&st.cfg.data_root).unwrap_or((u64::MAX, u64::MAX));
    evict_for_download_with_budget(
        st,
        next_bytes,
        protected_artifact_id,
        mode,
        free_disk,
        true,
        |cache_used, free| hw::compute_storage_budget(fs_total, free, cache_used, &st.cfg),
    )
    .await
}

async fn evict_for_download_with_budget<F>(
    st: &Arc<DaemonState>,
    next_bytes: u64,
    protected_artifact_id: Option<&str>,
    mode: DownloadMode,
    initial_free_disk: u64,
    refresh_free_from_fs: bool,
    mut compute_budget: F,
) -> Result<hw::StorageBudget>
where
    F: FnMut(u64, u64) -> hw::StorageBudget,
{
    let mut cache_used = dir_size_bytes(&st.cfg.models_cache_dir());
    let mut free_disk = initial_free_disk;
    let mut budget = compute_budget(cache_used, free_disk);

    if cache_used.saturating_add(next_bytes) <= budget.max_cache_bytes
        && free_disk.saturating_sub(next_bytes) >= budget.min_free_bytes
    {
        return Ok(budget);
    }

    let candidates = collect_cache_candidates(st, protected_artifact_id).await?;

    // 1. Always clean up orphaned incomplete partial downloads first (safe in both modes).
    for cand in candidates
        .iter()
        .filter(|c| c.tier == EvictTier::OrphanPartial)
    {
        if cache_used.saturating_add(next_bytes) <= budget.max_cache_bytes
            && free_disk.saturating_sub(next_bytes) >= budget.min_free_bytes
        {
            return Ok(budget);
        }
        let freed = delete_cached_artifact(&st.cfg, &st.db, &cand.artifact_id).await?;
        info!(
            artifact_id = %cand.artifact_id,
            tier = ?cand.tier,
            freed_mb = freed / (1024 * 1024),
            "evicted orphaned partial download to satisfy disk budget"
        );
        cache_used = dir_size_bytes(&st.cfg.models_cache_dir());
        free_disk = if refresh_free_from_fs {
            hw::fs_free_bytes(&st.cfg.data_root).unwrap_or(u64::MAX)
        } else {
            free_disk.saturating_add(freed)
        };
        budget = compute_budget(cache_used, free_disk);
    }

    if cache_used.saturating_add(next_bytes) <= budget.max_cache_bytes
        && free_disk.saturating_sub(next_bytes) >= budget.min_free_bytes
    {
        return Ok(budget);
    }

    // 2. Feasibility pre-check: never evict useful completed cached models if evicting every
    //    eligible candidate still would not let this download proceed.
    let completed_candidates: Vec<&CacheCandidate> = candidates
        .iter()
        .filter(|c| c.tier > EvictTier::OrphanPartial)
        .collect();
    if mode == DownloadMode::Prefetch {
        let reclaimable: u64 = completed_candidates
            .iter()
            .filter(|c| c.tier < EvictTier::PinnedUnreferenced)
            .map(|c| c.on_disk_bytes)
            .sum();
        let proj_cache = cache_used.saturating_sub(reclaimable);
        let proj_free = free_disk.saturating_add(reclaimable);
        let proj_budget = compute_budget(proj_cache, proj_free);
        if proj_cache.saturating_add(next_bytes) > proj_budget.max_cache_bytes
            || proj_free.saturating_sub(next_bytes) < proj_budget.min_free_bytes
        {
            bail!(
                "prefetch deferred: storage budget full (cache {:.1} + {:.1} > {:.1} GiB, or free {:.1} - {:.1} < {:.1} GiB reserve)",
                cache_used as f64 / GIB as f64,
                next_bytes as f64 / GIB as f64,
                budget.max_cache_bytes as f64 / GIB as f64,
                free_disk as f64 / GIB as f64,
                next_bytes as f64 / GIB as f64,
                budget.min_free_bytes as f64 / GIB as f64,
            );
        }
    } else {
        let max_reclaimable: u64 = completed_candidates.iter().map(|c| c.on_disk_bytes).sum();
        let proj_cache = cache_used.saturating_sub(max_reclaimable);
        let proj_free = free_disk.saturating_add(max_reclaimable);
        let proj_budget = compute_budget(proj_cache, proj_free);
        if proj_free.saturating_sub(next_bytes) < proj_budget.min_free_bytes {
            bail!(
                "skipped:insufficient_disk (need {:.1} GiB + {:.1} GiB reserve, have {:.1} GiB free even after cache eviction)",
                next_bytes as f64 / GIB as f64,
                proj_budget.min_free_bytes as f64 / GIB as f64,
                proj_free as f64 / GIB as f64
            );
        }
    }

    // 3. Incrementally evict completed models in strict tier/priority/LRU order until satisfied.
    for cand in completed_candidates {
        if cache_used.saturating_add(next_bytes) <= budget.max_cache_bytes
            && free_disk.saturating_sub(next_bytes) >= budget.min_free_bytes
        {
            break;
        }
        // In Prefetch mode, NEVER evict pinned finalists/Pareto/top-N or referenced queued models.
        if mode == DownloadMode::Prefetch && cand.tier >= EvictTier::PinnedUnreferenced {
            break;
        }
        let freed = delete_cached_artifact(&st.cfg, &st.db, &cand.artifact_id).await?;
        info!(
            artifact_id = %cand.artifact_id,
            tier = ?cand.tier,
            freed_mb = freed / (1024 * 1024),
            "evicted cached model artifact to satisfy disk budget"
        );
        cache_used = dir_size_bytes(&st.cfg.models_cache_dir());
        free_disk = if refresh_free_from_fs {
            hw::fs_free_bytes(&st.cfg.data_root).unwrap_or(u64::MAX)
        } else {
            free_disk.saturating_add(freed)
        };
        budget = compute_budget(cache_used, free_disk);
    }

    if mode == DownloadMode::Prefetch
        && (cache_used.saturating_add(next_bytes) > budget.max_cache_bytes
            || free_disk.saturating_sub(next_bytes) < budget.min_free_bytes)
    {
        bail!(
            "prefetch deferred: storage budget full (cache {:.1} + {:.1} > {:.1} GiB, or free {:.1} - {:.1} < {:.1} GiB reserve)",
            cache_used as f64 / GIB as f64,
            next_bytes as f64 / GIB as f64,
            budget.max_cache_bytes as f64 / GIB as f64,
            free_disk as f64 / GIB as f64,
            next_bytes as f64 / GIB as f64,
            budget.min_free_bytes as f64 / GIB as f64,
        );
    }

    if free_disk.saturating_sub(next_bytes) < budget.min_free_bytes {
        bail!(
            "skipped:insufficient_disk (need {:.1} GiB + {:.1} GiB reserve, have {:.1} GiB free)",
            next_bytes as f64 / GIB as f64,
            budget.min_free_bytes as f64 / GIB as f64,
            free_disk as f64 / GIB as f64
        );
    }
    Ok(budget)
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

/// Maintain model cache hygiene after run/teardown transitions:
/// - Always removes orphaned `.part` downloads with `refcount == 0`.
/// - When `delete_models_on_complete = true`, eagerly deletes unreferenced non-pinned weights
///   (preserving top-N, Pareto frontier, and Stage-3 waiting finalists when `keep_top_n_models > 0`).
/// - When `delete_models_on_complete = false` (default), retains completed weights up to the
///   storage budget and trims incrementally only if the cache already exceeds budget or free
///   space has dipped below `min_free_bytes`.
pub async fn reap_unreferenced_models(
    st: &Arc<DaemonState>,
    protected_artifact_id: Option<&str>,
) -> Result<(usize, u64)> {
    let (fs_total, free_disk) =
        hw::fs_space_bytes(&st.cfg.data_root).unwrap_or((u64::MAX, u64::MAX));
    reap_unreferenced_models_with_budget(
        st,
        protected_artifact_id,
        free_disk,
        true,
        |cache_used, free| hw::compute_storage_budget(fs_total, free, cache_used, &st.cfg),
    )
    .await
}

async fn reap_unreferenced_models_with_budget<F>(
    st: &Arc<DaemonState>,
    protected_artifact_id: Option<&str>,
    initial_free_disk: u64,
    refresh_free_from_fs: bool,
    mut compute_budget: F,
) -> Result<(usize, u64)>
where
    F: FnMut(u64, u64) -> hw::StorageBudget,
{
    let candidates = collect_cache_candidates(st, protected_artifact_id).await?;
    let mut deleted = 0;
    let mut freed_total = 0;
    let mut free_disk = initial_free_disk;

    // 1. Always clean up orphaned incomplete partial downloads nothing references anymore.
    for cand in candidates
        .iter()
        .filter(|c| c.tier == EvictTier::OrphanPartial)
    {
        let freed = delete_cached_artifact(&st.cfg, &st.db, &cand.artifact_id).await?;
        if freed > 0 {
            deleted += 1;
            freed_total += freed;
            free_disk = if refresh_free_from_fs {
                hw::fs_free_bytes(&st.cfg.data_root).unwrap_or(u64::MAX)
            } else {
                free_disk.saturating_add(freed)
            };
            info!(
                artifact_id = %cand.artifact_id,
                freed_mb = freed / (1024 * 1024),
                "auto-deleted orphaned partial download (refcount=0)"
            );
        }
    }

    if st.cfg.delete_models_on_complete {
        for cand in candidates.iter().filter(|c| {
            matches!(
                c.tier,
                EvictTier::UnreferencedLowValue | EvictTier::UnreferencedQualified
            )
        }) {
            let freed = delete_cached_artifact(&st.cfg, &st.db, &cand.artifact_id).await?;
            if freed > 0 {
                deleted += 1;
                freed_total += freed;
                info!(
                    artifact_id = %cand.artifact_id,
                    freed_mb = freed / (1024 * 1024),
                    "auto-deleted unreferenced model weights (delete_models_on_complete=true)"
                );
            }
        }
        return Ok((deleted, freed_total));
    }

    // Default budget-bounded cache mode: keep completed weights while within storage budget
    // and free-disk headroom; trim incrementally only if already over budget or below reserve.
    let mut cache_used = dir_size_bytes(&st.cfg.models_cache_dir());
    let mut budget = compute_budget(cache_used, free_disk);

    if cache_used <= budget.max_cache_bytes && free_disk >= budget.min_free_bytes {
        return Ok((deleted, freed_total));
    }

    for cand in candidates {
        if cache_used <= budget.max_cache_bytes && free_disk >= budget.min_free_bytes {
            break;
        }
        match cand.tier {
            EvictTier::UnreferencedLowValue | EvictTier::UnreferencedQualified => {}
            // Only trim pinned unreferenced weights in background reap if free disk itself is
            // below the reserve floor (not merely over max_cache_bytes).
            EvictTier::PinnedUnreferenced if free_disk < budget.min_free_bytes => {}
            _ => continue,
        }
        let freed = delete_cached_artifact(&st.cfg, &st.db, &cand.artifact_id).await?;
        if freed > 0 {
            deleted += 1;
            freed_total += freed;
            info!(
                artifact_id = %cand.artifact_id,
                tier = ?cand.tier,
                freed_mb = freed / (1024 * 1024),
                "trimmed cached model weights to stay within storage budget"
            );
        }
        cache_used = dir_size_bytes(&st.cfg.models_cache_dir());
        free_disk = if refresh_free_from_fs {
            hw::fs_free_bytes(&st.cfg.data_root).unwrap_or(u64::MAX)
        } else {
            free_disk.saturating_add(freed)
        };
        budget = compute_budget(cache_used, free_disk);
    }

    Ok((deleted, freed_total))
}

/// Startup sweep of `cache/models/`: keep resumable progress (`.part` + `.part.done`) for
/// artifacts in `needed` (an unfinished config still uses them) so a restart does not throw
/// away a half-finished download; delete partials nothing needs, and half-written chunk lists
/// (`.done.tmp`) always.
pub fn sweep_partial_downloads(cfg: &MsConfig, needed: &HashSet<String>) {
    let root = cfg.models_cache_dir();
    if !root.exists() {
        return;
    }
    if let Ok(entries) = fs::read_dir(&root) {
        for e in entries.flatten() {
            let p = e.path();
            if p.is_dir()
                && let Ok(sub) = fs::read_dir(&p)
            {
                for f in sub.flatten() {
                    let fp = f.path();
                    let fname = fp.file_name().and_then(|x| x.to_str()).unwrap_or("");
                    let needed_here = p
                        .file_name()
                        .and_then(|x| x.to_str())
                        .is_some_and(|id| needed.contains(id));
                    let partial = fname.ends_with(".part") || fname.ends_with(".part.done");
                    if fname.ends_with(".done.tmp") || (partial && !needed_here) {
                        let _ = fs::remove_file(&fp);
                    }
                }
            }
        }
    }
}

/// The raw logs GC may delete from a run dir (the run record, patch and run log stay): the
/// proxy trace, agent events, and a lost turn's saved request and generated text.
fn prunable_trace_files(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = [
        "proxy_trace.jsonl",
        "proxy_trace.jsonl.zst",
        "events.jsonl",
        "events.jsonl.zst",
    ]
    .iter()
    .map(|n| dir.join(n))
    .filter(|p| p.exists())
    .collect();
    if let Ok(entries) = fs::read_dir(dir) {
        files.extend(
            entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| is_lost_turn_file(p)),
        );
    }
    files
}

/// A file the proxy saves for a turn that ended in its reasoning (`lost_turn_<seq>.*`).
pub fn is_lost_turn_file(p: &Path) -> bool {
    p.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.starts_with("lost_turn_"))
}

/// Enforce `max_runs_storage_gb` cap and execute explicit `msc gc` requests.
pub async fn run_gc(st: &Arc<DaemonState>, req: &GcRequest) -> Result<GcResponse> {
    let mut deleted_models = 0;
    let mut pruned_traces = 0;
    let mut bytes_freed = 0;

    if req.models {
        let candidates = collect_cache_candidates(st, None).await?;
        let max_tier = if req.force_all_models {
            EvictTier::PinnedUnreferenced
        } else {
            EvictTier::UnreferencedQualified
        };
        for cand in candidates.into_iter().filter(|c| c.tier <= max_tier) {
            let freed = delete_cached_artifact(&st.cfg, &st.db, &cand.artifact_id).await?;
            if freed > 0 {
                deleted_models += 1;
                bytes_freed += freed;
            }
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
            for f in prunable_trace_files(&dir) {
                {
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

    /// GC prunes a lost turn's saved request and raw text with the traces: each request is a
    /// whole conversation, so they must not keep the runs dir over its cap.
    #[test]
    fn gc_prunes_lost_turn_files_with_the_traces() {
        let dir = tempfile::tempdir().unwrap();
        for f in [
            "proxy_trace.jsonl.zst",
            "lost_turn_3.request.json.zst",
            "lost_turn_3.generated.txt",
            "patch.diff",
            "stream.jsonl.zst",
        ] {
            fs::write(dir.path().join(f), "x").unwrap();
        }
        let mut names: Vec<String> = prunable_trace_files(dir.path())
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        names.sort();
        assert_eq!(
            names,
            [
                "lost_turn_3.generated.txt",
                "lost_turn_3.request.json.zst",
                "proxy_trace.jsonl.zst"
            ]
        );
    }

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
    fn reads_the_makers_sampling_defaults_from_the_gguf_header() {
        // general.sampling.*: f32 temp/top_p/min_p/penalty_repeat, int32 or uint32 top_k.
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&5u64.to_le_bytes());
        let write_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        for (k, v) in [
            ("general.sampling.temp", 0.7f32),
            ("general.sampling.top_p", 0.8),
        ] {
            write_str(&mut buf, k);
            buf.extend_from_slice(&6u32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        }
        write_str(&mut buf, "general.sampling.top_k");
        buf.extend_from_slice(&5u32.to_le_bytes());
        buf.extend_from_slice(&20i32.to_le_bytes());
        write_str(&mut buf, "general.sampling.penalty_repeat");
        buf.extend_from_slice(&6u32.to_le_bytes());
        buf.extend_from_slice(&1.05f32.to_le_bytes());
        write_str(&mut buf, "general.name");
        buf.extend_from_slice(&8u32.to_le_bytes());
        write_str(&mut buf, "m");
        let s = parse_gguf_header(&buf).unwrap().sampling.unwrap();
        assert_eq!(s.temperature, Some(0.7));
        assert_eq!(s.top_p, Some(0.8));
        assert_eq!(s.top_k, Some(20));
        assert_eq!(s.repetition_penalty, Some(1.05));
        assert_eq!(s.min_p, None);
        // Review finding: a header cut short (a 256 KiB range read stopping inside the
        // tokenizer arrays) must leave sampling unknown, not "sets none": keys may follow.
        let cut = &buf[..buf.len() - 3];
        assert_eq!(parse_gguf_header(cut).unwrap().sampling, None);
        // A header without sampling keys: read, none set (not "unknown").
        let mut bare = Vec::new();
        bare.extend_from_slice(b"GGUF");
        bare.extend_from_slice(&3u32.to_le_bytes());
        bare.extend_from_slice(&0u64.to_le_bytes());
        bare.extend_from_slice(&0u64.to_le_bytes());
        assert_eq!(
            parse_gguf_header(&bare).unwrap().sampling,
            Some(ms_core::model_settings::Sampling::default())
        );
    }

    #[test]
    fn detects_late_2026_quants_and_parses_hybrid_gguf_headers() {
        assert_eq!(
            detect_quant_from_filename("Flint-v1.1-NVFP4.gguf").as_deref(),
            Some("NVFP4")
        );
        assert_eq!(
            detect_quant_from_filename("Ergo-MXFP4-00001-of-00007.gguf").as_deref(),
            Some("MXFP4")
        );
        assert_eq!(
            detect_quant_from_filename("Qwen4-35B-A3B-Q4_K-00001-of-00003.gguf").as_deref(),
            Some("Q4_K")
        );
        assert_eq!(
            detect_quant_from_filename("Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf").as_deref(),
            Some("Q4_K_M")
        );
        assert_eq!(
            detect_quant_from_filename("Qwen4-35B-A3B-UD-Q4_K_XL.gguf").as_deref(),
            Some("UD-Q4_K_XL")
        );
        assert_eq!(
            detect_quant_from_filename("Qwen3.8-Flash-Next-UD-Q2_0.gguf").as_deref(),
            Some("UD-Q2_0")
        );
        assert_eq!(
            detect_quant_from_filename("Qwen4-35B-A3B-UD-IQ2_S.gguf").as_deref(),
            Some("UD-IQ2_S")
        );
        assert_eq!(
            detect_quant_from_filename("Qwen4-35B-A3B-Q6_K_L.gguf").as_deref(),
            Some("Q6_K_L")
        );
        assert!(ms_core::scoring::quant_rank("NVFP4") >= 40);
        assert!(ms_core::scoring::quant_rank("Q4_K") >= 40);

        let write_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };

        // 1. Qwen4 full_attention_interval=4 over 40 blocks -> kv_layers=10
        let mut q4 = Vec::new();
        q4.extend_from_slice(b"GGUF");
        q4.extend_from_slice(&3u32.to_le_bytes());
        q4.extend_from_slice(&0u64.to_le_bytes());
        q4.extend_from_slice(&4u64.to_le_bytes());
        write_str(&mut q4, "general.architecture");
        q4.extend_from_slice(&8u32.to_le_bytes());
        write_str(&mut q4, "qwen4exp");
        write_str(&mut q4, "qwen4exp.block_count");
        q4.extend_from_slice(&4u32.to_le_bytes());
        q4.extend_from_slice(&40u32.to_le_bytes());
        write_str(&mut q4, "qwen4exp.attention.head_count_kv");
        q4.extend_from_slice(&4u32.to_le_bytes());
        q4.extend_from_slice(&2u32.to_le_bytes());
        write_str(&mut q4, "qwen4exp.full_attention_interval");
        q4.extend_from_slice(&4u32.to_le_bytes());
        q4.extend_from_slice(&4u32.to_le_bytes());
        let m_q4 = parse_gguf_header(&q4).unwrap();
        assert_eq!(m_q4.kv_layers, Some(10));
        assert_eq!(m_q4.n_kv_heads, Some(2));

        // 2. Nemotron-H INT32 array head_count_kv + Ling MLA kv_lora_rank
        let mut nem = Vec::new();
        nem.extend_from_slice(b"GGUF");
        nem.extend_from_slice(&3u32.to_le_bytes());
        nem.extend_from_slice(&0u64.to_le_bytes());
        nem.extend_from_slice(&4u64.to_le_bytes());
        write_str(&mut nem, "nemotron_h_moe.block_count");
        nem.extend_from_slice(&4u32.to_le_bytes());
        nem.extend_from_slice(&8u32.to_le_bytes());
        write_str(&mut nem, "nemotron_h_moe.attention.head_count_kv");
        nem.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
        nem.extend_from_slice(&5u32.to_le_bytes()); // INT32
        nem.extend_from_slice(&8u64.to_le_bytes());
        for v in [0i32, 0, 2, 0, 0, 2, 0, 2] {
            nem.extend_from_slice(&v.to_le_bytes());
        }
        write_str(&mut nem, "nemotron_h_moe.attention.sliding_window_pattern");
        nem.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
        nem.extend_from_slice(&7u32.to_le_bytes()); // BOOL
        nem.extend_from_slice(&8u64.to_le_bytes());
        nem.extend_from_slice(&[1u8, 1, 0, 1, 1, 0, 1, 1]); // 2 full-attention layers
        write_str(&mut nem, "bailingmoe3.attention.kv_lora_rank");
        nem.extend_from_slice(&4u32.to_le_bytes());
        nem.extend_from_slice(&512u32.to_le_bytes());
        let m_nem = parse_gguf_header(&nem).unwrap();
        assert_eq!(m_nem.kv_layers, Some(2));
        assert_eq!(m_nem.n_kv_heads, Some(2));
        assert_eq!(m_nem.kv_latent_dim, Some(576));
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

    #[test]
    fn parses_content_range_total_length() {
        assert_eq!(
            parse_content_range_total("bytes 0-0/18070000000"),
            Some(18_070_000_000)
        );
        assert_eq!(parse_content_range_total("bytes 0-1023/1024"), Some(1024));
        assert_eq!(parse_content_range_total("bytes 0-0/*"), None);
        assert_eq!(parse_content_range_total("invalid"), None);
    }

    #[test]
    fn fadvise_dontneed_handles_zero_and_normal_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("sample.bin");
        let mut f = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(true)
            .open(&path)
            .unwrap();
        f.write_all(&[42u8; 4096]).unwrap();
        fadvise_dontneed(&f, 0, 0);
        fadvise_dontneed(&f, 0, 4096);
    }

    #[tokio::test]
    async fn parallel_range_download_and_resume_end_to_end() {
        use axum::{Router, http::HeaderMap, http::StatusCode, routing::get};

        // 300 KiB deterministic payload split across 5 x 64 KiB Range chunks
        let payload: Arc<Vec<u8>> = Arc::new(
            (0..(300 * 1024))
                .map(|i| ((i * 31 + 17) & 0xff) as u8)
                .collect(),
        );
        let req_count = Arc::new(AtomicUsize::new(0));

        let p_clone = payload.clone();
        let rc_clone = req_count.clone();
        let app = Router::new().route(
            "/model.gguf",
            get(move |headers: HeaderMap| {
                let data = p_clone.clone();
                let rc = rc_clone.clone();
                async move {
                    rc.fetch_add(1, Ordering::Relaxed);
                    let total = data.len();
                    if let Some(range) = headers.get("range").and_then(|v| v.to_str().ok())
                        && let Some(spec) = range.strip_prefix("bytes=")
                        && let Some((s, e)) = spec.split_once('-')
                        && let (Ok(start), Ok(end)) = (s.parse::<usize>(), e.parse::<usize>())
                        && start <= end
                        && end < total
                    {
                        let slice = data[start..=end].to_vec();
                        let mut resp_headers = HeaderMap::new();
                        resp_headers.insert(
                            "content-range",
                            format!("bytes {start}-{end}/{total}").parse().unwrap(),
                        );
                        return (StatusCode::PARTIAL_CONTENT, resp_headers, slice);
                    }
                    (StatusCode::OK, HeaderMap::new(), (*data).clone())
                }
            }),
        );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server_handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let url = format!("http://{addr}/model.gguf");
        let client = reqwest::Client::new();
        assert_eq!(
            probe_range_support(&client, &None, &url).await,
            Some(payload.len() as u64)
        );

        let dir = tempfile::tempdir().unwrap();
        let cfg = MsConfig {
            data_root: dir.path().to_path_buf(),
            runtime_dir: dir.path().join("run"),
            ..Default::default()
        };
        let db = Db::open(cfg.db_path()).unwrap();
        let hw = ms_core::types::HardwareProfile {
            id: "hw-test".into(),
            hostname: "localhost".into(),
            detected_at: "2026-01-01T00:00:00Z".into(),
            cpu_model: "test".into(),
            cpu_cores: 8,
            ram_bytes: 64 * GIB,
            rapl_readable: false,
            docker_root_dir: None,
            docker_root_free_bytes: None,
            docker_root_on_root_fs: false,
            data_root_free_bytes: Some(500 * GIB),
            devices: vec![],
        };
        let st = Arc::new(DaemonState::new(cfg, db, hw, vec![]));
        let art = ArtifactRecord {
            id: "art-range-test".into(),
            model_id: "org/test".into(),
            hf_repo: "org/test".into(),
            hf_commit_sha: "deadbeef".into(),
            filename: "model.gguf".into(),
            shard_files: vec![],
            quantization: "Q4_K_M".into(),
            format: ArtifactFormat::Gguf,
            size_bytes: payload.len() as u64,
            sha256: None,
            local_path: None,
            gguf_meta: None,
            fetched_at: None,
        };

        // 1. Fresh 4-way parallel download of all 5 chunks
        let part_path = dir.path().join("model.gguf.part");
        let done_path = dir.path().join("model.gguf.part.done");
        let fetched = download_file_parallel_chunks(
            &st,
            &client,
            &None,
            &url,
            &art,
            "model.gguf",
            &part_path,
            &done_path,
            payload.len() as u64,
            64 * 1024,
            0,
            4,
            0,
            DownloadMode::Prefetch,
        )
        .await
        .unwrap();
        assert_eq!(fetched, payload.len() as u64);
        let got = fs::read(&part_path).unwrap();
        assert_eq!(got, *payload);

        // 2. Resume test: corrupt chunk 2 in .part and mark chunks {0,1,3,4} done in .part.done;
        //    only 1 HTTP Range request should be made to repair chunk 2!
        let f = OpenOptions::new().write(true).open(&part_path).unwrap();
        f.write_all_at(&vec![0u8; 64 * 1024], 2 * 64 * 1024)
            .unwrap();
        drop(f);
        let partial_state = ChunkDoneState {
            total_len: payload.len() as u64,
            chunk_size: 64 * 1024,
            completed: vec![0, 1, 3, 4],
        };
        fs::write(&done_path, serde_json::to_string(&partial_state).unwrap()).unwrap();
        let before_reqs = req_count.load(Ordering::Relaxed);

        download_file_parallel_chunks(
            &st,
            &client,
            &None,
            &url,
            &art,
            "model.gguf",
            &part_path,
            &done_path,
            payload.len() as u64,
            64 * 1024,
            0,
            4,
            0,
            DownloadMode::Foreground,
        )
        .await
        .unwrap();
        assert_eq!(req_count.load(Ordering::Relaxed) - before_reqs, 1);
        assert_eq!(fs::read(&part_path).unwrap(), *payload);

        server_handle.abort();
    }

    /// Serves `payload` with Range support. While `hang` is set, only the first 64 KiB chunk is
    /// answered; every other request stalls (so a download can be interrupted part-way).
    async fn hanging_range_server(
        payload: Arc<Vec<u8>>,
        hang: Arc<AtomicBool>,
        req_count: Arc<AtomicUsize>,
    ) -> (String, tokio::task::JoinHandle<()>) {
        use axum::{Router, http::HeaderMap, http::StatusCode, routing::get};
        let app = Router::new().route(
            "/model.gguf",
            get(move |headers: HeaderMap| {
                let data = payload.clone();
                let hang = hang.clone();
                let rc = req_count.clone();
                async move {
                    rc.fetch_add(1, Ordering::Relaxed);
                    let total = data.len();
                    let (start, end) = headers
                        .get("range")
                        .and_then(|v| v.to_str().ok())
                        .and_then(|r| r.strip_prefix("bytes="))
                        .and_then(|r| r.split_once('-'))
                        .map(|(s, e)| {
                            let s = s.parse::<usize>().unwrap_or(0);
                            (s, e.parse::<usize>().unwrap_or(total - 1).min(total - 1))
                        })
                        .unwrap_or((0, total - 1));
                    if start > 0 && hang.load(Ordering::Relaxed) {
                        tokio::time::sleep(Duration::from_secs(60)).await;
                    }
                    let mut h = HeaderMap::new();
                    h.insert(
                        "content-range",
                        format!("bytes {start}-{end}/{total}").parse().unwrap(),
                    );
                    (StatusCode::PARTIAL_CONTENT, h, data[start..=end].to_vec())
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (format!("http://{addr}/model.gguf"), handle)
    }

    fn download_test_state(dir: &Path) -> Arc<DaemonState> {
        download_test_state_with(dir, false)
    }

    fn download_test_state_with(dir: &Path, delete_models_on_complete: bool) -> Arc<DaemonState> {
        let cfg = MsConfig {
            data_root: dir.to_path_buf(),
            runtime_dir: dir.join("run"),
            delete_models_on_complete,
            ..Default::default()
        };
        let db = Db::open(cfg.db_path()).unwrap();
        let hw = ms_core::types::HardwareProfile {
            id: "hw-test".into(),
            hostname: "localhost".into(),
            detected_at: "2026-01-01T00:00:00Z".into(),
            cpu_model: "test".into(),
            cpu_cores: 8,
            ram_bytes: 64 * GIB,
            rapl_readable: false,
            docker_root_dir: None,
            docker_root_free_bytes: None,
            docker_root_on_root_fs: false,
            data_root_free_bytes: Some(500 * GIB),
            devices: vec![],
        };
        DaemonState::new(cfg, db, hw, vec![])
    }

    fn download_test_artifact(len: usize) -> ArtifactRecord {
        ArtifactRecord {
            id: "art-keep-part".into(),
            model_id: "org/test".into(),
            hf_repo: "org/test".into(),
            hf_commit_sha: "deadbeef".into(),
            filename: "model.gguf".into(),
            shard_files: vec![],
            quantization: "Q4_K_M".into(),
            format: ArtifactFormat::Gguf,
            size_bytes: len as u64,
            sha256: None,
            local_path: None,
            gguf_meta: None,
            fetched_at: None,
        }
    }

    #[tokio::test]
    async fn shutdown_mid_download_keeps_progress_for_resume() {
        let payload: Arc<Vec<u8>> = Arc::new(
            (0..(300 * 1024))
                .map(|i| ((i * 7 + 3) & 0xff) as u8)
                .collect(),
        );
        let hang = Arc::new(AtomicBool::new(true));
        let reqs = Arc::new(AtomicUsize::new(0));
        let (url, server) = hanging_range_server(payload.clone(), hang.clone(), reqs.clone()).await;
        let dir = tempfile::tempdir().unwrap();
        let part = dir.path().join("model.gguf.part");
        let done = dir.path().join("model.gguf.part.done");
        let art = download_test_artifact(payload.len());
        let client = reqwest::Client::new();

        // 1. Chunk 0 lands, chunk 1 stalls, then the daemon shuts down (e.g. an msd switch).
        let st = download_test_state(dir.path());
        let task = {
            let (st, client, url, art, part, done, len) = (
                st.clone(),
                client.clone(),
                url.clone(),
                art.clone(),
                part.clone(),
                done.clone(),
                payload.len() as u64,
            );
            tokio::spawn(async move {
                download_file_parallel_chunks(
                    &st,
                    &client,
                    &None,
                    &url,
                    &art,
                    "model.gguf",
                    &part,
                    &done,
                    len,
                    64 * 1024,
                    0,
                    1,
                    0,
                    DownloadMode::Prefetch,
                )
                .await
            })
        };
        let t0 = Instant::now();
        while !fs::read_to_string(&done).is_ok_and(|s| s.contains("[0]")) {
            assert!(
                t0.elapsed() < Duration::from_secs(10),
                "chunk 0 never completed"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        st.request_shutdown();
        assert!(
            task.await.unwrap().is_err(),
            "an interrupted download reports an error"
        );
        assert!(part.exists(), ".part must survive a shutdown");
        assert!(done.exists(), ".part.done must survive a shutdown");

        // 2. The next daemon resumes: only chunks 1..=4 are fetched.
        hang.store(false, Ordering::Relaxed);
        let before = reqs.load(Ordering::Relaxed);
        let st2 = download_test_state(dir.path());
        download_file_parallel_chunks(
            &st2,
            &client,
            &None,
            &url,
            &art,
            "model.gguf",
            &part,
            &done,
            payload.len() as u64,
            64 * 1024,
            0,
            2,
            0,
            DownloadMode::Foreground,
        )
        .await
        .unwrap();
        assert_eq!(
            reqs.load(Ordering::Relaxed) - before,
            4,
            "chunk 0 must not be re-fetched"
        );
        assert_eq!(fs::read(&part).unwrap(), *payload);
        server.abort();
    }

    #[tokio::test]
    async fn single_stream_shutdown_keeps_partial_file() {
        let payload: Arc<Vec<u8>> = Arc::new(
            (0..(300 * 1024))
                .map(|i| ((i * 5 + 1) & 0xff) as u8)
                .collect(),
        );
        let hang = Arc::new(AtomicBool::new(true));
        let reqs = Arc::new(AtomicUsize::new(0));
        let (url, server) = hanging_range_server(payload.clone(), hang.clone(), reqs.clone()).await;
        let dir = tempfile::tempdir().unwrap();
        let part = dir.path().join("model.gguf.part");
        // A previous session left the first 64 KiB; the resume request (start > 0) stalls.
        fs::write(&part, &payload[..64 * 1024]).unwrap();
        let art = download_test_artifact(payload.len());
        let st = download_test_state(dir.path());
        let task = {
            let (st, url, art, part) = (st.clone(), url.clone(), art.clone(), part.clone());
            tokio::spawn(async move {
                download_file_single_stream(
                    &st,
                    &reqwest::Client::new(),
                    &None,
                    &url,
                    &art,
                    "model.gguf",
                    "model.gguf",
                    &part,
                    0,
                    0,
                    DownloadMode::Prefetch,
                )
                .await
            })
        };
        let t0 = Instant::now();
        while reqs.load(Ordering::Relaxed) == 0 {
            assert!(
                t0.elapsed() < Duration::from_secs(10),
                "no request was made"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        st.request_shutdown();
        assert!(task.await.unwrap().is_err());
        assert_eq!(fs::metadata(&part).map(|m| m.len()).ok(), Some(64 * 1024));
        server.abort();
    }

    #[test]
    fn startup_sweep_keeps_partials_that_are_still_needed() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = MsConfig {
            data_root: dir.path().to_path_buf(),
            ..Default::default()
        };
        let mk = |art: &str, name: &str| {
            let d = cfg.models_cache_dir().join(art);
            fs::create_dir_all(&d).unwrap();
            fs::write(d.join(name), b"x").unwrap();
            d.join(name)
        };
        let needed_part = mk("needed", "m.gguf.part");
        let needed_done = mk("needed", "m.gguf.part.done");
        let needed_tmp = mk("needed", "m.gguf.part.done.tmp");
        let orphan_part = mk("orphan", "m.gguf.part");
        let finished = mk("orphan", "done.gguf");
        sweep_partial_downloads(&cfg, &HashSet::from(["needed".to_string()]));
        assert!(
            needed_part.exists() && needed_done.exists(),
            "resumable progress is kept"
        );
        assert!(
            !needed_tmp.exists(),
            "half-written chunk lists are always removed"
        );
        assert!(!orphan_part.exists(), "partials nothing needs are removed");
        assert!(
            finished.exists(),
            "finished weights are the reaper's business"
        );
    }

    fn sha_hex(data: &[u8]) -> String {
        hex::encode(Sha256::digest(data))
    }

    #[test]
    fn manifest_requires_a_sha256_for_every_file() {
        let good = "a".repeat(64);
        let tree = |second_lfs: Option<&str>| {
            vec![
                HfTreeEntry {
                    path: "Q8/m-00001-of-00002.gguf".into(),
                    size: 1,
                    lfs: Some(HfLfsInfo {
                        oid: good.clone(),
                        size: 1,
                    }),
                },
                HfTreeEntry {
                    path: "Q8/m-00002-of-00002.gguf".into(),
                    size: 1,
                    lfs: second_lfs.map(|o| HfLfsInfo {
                        oid: o.into(),
                        size: 1,
                    }),
                },
                HfTreeEntry {
                    path: "README.md".into(),
                    size: 1,
                    lfs: None,
                },
            ]
        };
        let files = vec![
            "Q8/m-00001-of-00002.gguf".to_string(),
            "Q8/m-00002-of-00002.gguf".to_string(),
        ];
        // No hash, a short hash, or a file absent from the tree: refuse (fail closed).
        assert!(expected_sha256_manifest(tree(None), &files).is_err());
        assert!(expected_sha256_manifest(tree(Some("abc")), &files).is_err());
        let mut missing = files.clone();
        missing.push("Q8/extra.gguf".into());
        assert!(expected_sha256_manifest(tree(Some(&good)), &missing).is_err());
        let m = expected_sha256_manifest(tree(Some(&good.to_uppercase())), &files).unwrap();
        assert_eq!(m.len(), 2);
        assert_eq!(m["Q8/m-00002-of-00002.gguf"], good, "stored lower-case");
    }

    #[test]
    fn envelope_check_covers_every_shard_and_deletes_bad_ones() {
        let dir = tempfile::tempdir().unwrap();
        let files = vec![
            "Q8/m-00001-of-00002.gguf".to_string(),
            "Q8/m-00002-of-00002.gguf".to_string(),
        ];
        fs::write(dir.path().join("m-00001-of-00002.gguf"), b"shard one").unwrap();
        fs::write(
            dir.path().join("m-00002-of-00002.gguf"),
            b"shard two, tampered",
        )
        .unwrap();
        let mut expected = HashMap::new();
        expected.insert(files[0].clone(), sha_hex(b"shard one"));
        expected.insert(files[1].clone(), sha_hex(b"shard two"));

        // The second (non-primary) shard is wrong: the whole artifact is rejected.
        let err = verify_artifact_envelope(dir.path(), &files, &expected, &AtomicBool::new(false))
            .unwrap_err();
        assert!(err.to_string().contains("m-00002-of-00002.gguf"), "{err}");
        assert!(
            !dir.path().join("m-00002-of-00002.gguf").exists(),
            "bad shard deleted"
        );
        assert!(
            dir.path().join("m-00001-of-00002.gguf").exists(),
            "good shard kept"
        );
        assert!(!dir.path().join(VERIFIED_MARKER).exists());

        // Re-fetched correctly: accepted, marker written, primary hash returned.
        fs::write(dir.path().join("m-00002-of-00002.gguf"), b"shard two").unwrap();
        let primary =
            verify_artifact_envelope(dir.path(), &files, &expected, &AtomicBool::new(false))
                .unwrap();
        assert_eq!(primary, sha_hex(b"shard one"));
        assert!(dir.path().join(VERIFIED_MARKER).exists());

        // A missing file fails too.
        fs::remove_file(dir.path().join("m-00001-of-00002.gguf")).unwrap();
        assert!(
            verify_artifact_envelope(dir.path(), &files, &expected, &AtomicBool::new(false))
                .is_err()
        );
    }

    #[tokio::test]
    async fn cached_artifact_without_marker_is_verified_before_use() {
        let dir = tempfile::tempdir().unwrap();
        let st = download_test_state(dir.path());
        let mut art = download_test_artifact(4);
        let art_dir = st.cfg.models_cache_dir().join(&art.id);
        fs::create_dir_all(&art_dir).unwrap();
        let weights = art_dir.join("model.gguf");
        fs::write(&weights, b"evil").unwrap();
        art.local_path = Some(weights.to_string_lossy().into_owned());
        st.db
            .upsert_model(ms_core::types::ModelRecord {
                id: "org/test".into(),
                display_name: "t".into(),
                source_spec: "org/test".into(),
                priority: 100,
                status: ms_core::types::ModelStatus::Active,
                error_message: None,
                added_at: "2026-01-01T00:00:00Z".into(),
            })
            .await
            .unwrap();
        st.db.upsert_artifact(art.clone()).await.unwrap();
        // Manifest saved at an earlier download says the file should be "good".
        let manifest = HashMap::from([("model.gguf".to_string(), sha_hex(b"good"))]);
        fs::write(
            art_dir.join(MANIFEST_FILE),
            serde_json::to_vec(&manifest).unwrap(),
        )
        .unwrap();

        assert!(
            !cached_envelope_ok(&st, &art).await.unwrap(),
            "tampered cache rejected"
        );
        assert!(!weights.exists());
        let fresh = st
            .db
            .read({
                let id = art.id.clone();
                move |c| db_ro::get_artifact(c, &id)
            })
            .await
            .unwrap()
            .unwrap();
        assert_eq!(fresh.local_path, None, "artifact must be re-downloaded");

        fs::write(&weights, b"good").unwrap();
        assert!(cached_envelope_ok(&st, &art).await.unwrap());
        assert!(art_dir.join(VERIFIED_MARKER).exists());
    }

    #[test]
    fn envelope_check_stops_at_shutdown_without_judging() {
        let dir = tempfile::tempdir().unwrap();
        let files = vec!["m.gguf".to_string()];
        fs::write(dir.path().join("m.gguf"), b"tampered").unwrap();
        let expected = HashMap::from([(files[0].clone(), sha_hex(b"good"))]);
        let err = verify_artifact_envelope(dir.path(), &files, &expected, &AtomicBool::new(true))
            .unwrap_err();
        assert!(err.to_string().starts_with("download cancelled"), "{err}");
        assert!(
            dir.path().join("m.gguf").exists(),
            "nothing deleted when interrupted"
        );
        assert!(!dir.path().join(VERIFIED_MARKER).exists());
    }

    #[test]
    fn single_stream_never_resumes_a_parallel_partial() {
        // A kept parallel .part is full-length and sparse; a single stream would treat its
        // length as "already downloaded" (416 -> complete). It must start over instead.
        let dir = tempfile::tempdir().unwrap();
        let part = dir.path().join("m.gguf.part");
        let done = dir.path().join("m.gguf.part.done");
        let f = File::create(&part).unwrap();
        f.set_len(1 << 20).unwrap();
        fs::write(&done, b"{}").unwrap();
        drop_parallel_partial_for_single_stream(&part, &done);
        assert!(!part.exists() && !done.exists());
        // A single-stream partial (no chunk list) is kept: it is a true prefix.
        fs::write(&part, b"prefix").unwrap();
        drop_parallel_partial_for_single_stream(&part, &done);
        assert!(part.exists());
    }

    #[test]
    fn cache_size_counts_allocated_bytes_not_sparse_length() {
        let dir = tempfile::tempdir().unwrap();
        let f = File::create(dir.path().join("big.gguf.part")).unwrap();
        f.set_len(1 << 30).unwrap(); // 1 GiB apparent
        f.write_all_at(&[1u8; 4096], 0).unwrap();
        drop(f);
        let used = crate::logs::dir_size_bytes(dir.path());
        assert!(
            used < 1 << 20,
            "a 1 GiB sparse partial with 4 KiB written counts {used} bytes"
        );
    }

    #[tokio::test]
    async fn reap_leaves_in_flight_downloads_alone() {
        let dir = tempfile::tempdir().unwrap();
        let st = download_test_state_with(dir.path(), true);
        let art = download_test_artifact(4);
        let art_dir = st.cfg.models_cache_dir().join(&art.id);
        fs::create_dir_all(&art_dir).unwrap();
        fs::write(art_dir.join("model.gguf.part"), b"xx").unwrap();
        st.db
            .upsert_model(ms_core::types::ModelRecord {
                id: "org/test".into(),
                display_name: "t".into(),
                source_spec: "org/test".into(),
                priority: 100,
                status: ms_core::types::ModelStatus::Completed,
                error_message: None,
                added_at: "2026-01-01T00:00:00Z".into(),
            })
            .await
            .unwrap();
        st.db.upsert_artifact(art.clone()).await.unwrap();
        st.in_flight_downloads
            .lock()
            .await
            .insert(art.id.clone(), Arc::new(tokio::sync::Notify::new()));
        let (deleted, _) = reap_unreferenced_models(&st, None).await.unwrap();
        assert_eq!(deleted, 0, "a running download's directory is not reaped");
        assert!(art_dir.join("model.gguf.part").exists());
        st.in_flight_downloads.lock().await.clear();
        let (deleted, _) = reap_unreferenced_models(&st, None).await.unwrap();
        assert_eq!(deleted, 1);
    }

    #[tokio::test]
    async fn reap_skips_active_artifact_until_cleared() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = MsConfig {
            data_root: dir.path().to_path_buf(),
            runtime_dir: dir.path().join("run"),
            delete_models_on_complete: true,
            keep_top_n_models: 1,
            ..Default::default()
        };
        let db = Db::open(cfg.db_path()).unwrap();
        let hw = ms_core::types::HardwareProfile {
            id: "hw-test".into(),
            hostname: "localhost".into(),
            detected_at: "2026-01-01T00:00:00Z".into(),
            cpu_model: "test".into(),
            cpu_cores: 8,
            ram_bytes: 64 * GIB,
            rapl_readable: false,
            docker_root_dir: None,
            docker_root_free_bytes: None,
            docker_root_on_root_fs: false,
            data_root_free_bytes: Some(500 * GIB),
            devices: vec![],
        };
        let st = Arc::new(DaemonState::new(cfg.clone(), db, hw, vec![]));

        let art_id = "art-terminal-reap";
        let art_dir = cfg.models_cache_dir().join(art_id);
        fs::create_dir_all(&art_dir).unwrap();
        let weight_path = art_dir.join("model.gguf");
        fs::write(&weight_path, vec![1u8; 4096]).unwrap();

        st.db
            .upsert_model(ms_core::types::ModelRecord {
                id: "org/m1".into(),
                display_name: "m1".into(),
                source_spec: "org/m1".into(),
                priority: 100,
                status: ms_core::types::ModelStatus::Completed,
                error_message: None,
                added_at: "2026-01-01T00:00:00Z".into(),
            })
            .await
            .unwrap();
        st.db
            .upsert_artifact(ArtifactRecord {
                id: art_id.into(),
                model_id: "org/m1".into(),
                hf_repo: "org/m1".into(),
                hf_commit_sha: "abc".into(),
                filename: "model.gguf".into(),
                shard_files: vec![],
                quantization: "Q4_K_M".into(),
                format: ArtifactFormat::Gguf,
                size_bytes: 4096,
                sha256: None,
                local_path: Some(weight_path.to_string_lossy().into_owned()),
                gguf_meta: None,
                fetched_at: Some("2026-01-01T00:00:00Z".into()),
            })
            .await
            .unwrap();

        // While active_artifact_id still points at the finished artifact, reap protects it
        *st.active_artifact_id.write().await = Some(art_id.into());
        let (deleted_while_active, _) = reap_unreferenced_models(&st, None).await.unwrap();
        assert_eq!(deleted_while_active, 0);
        assert!(weight_path.exists());

        // Once active_artifact_id is cleared on terminal transition, reap deletes it immediately
        *st.active_artifact_id.write().await = None;
        let (deleted_after_clear, freed) = reap_unreferenced_models(&st, None).await.unwrap();
        assert_eq!(deleted_after_clear, 1);
        assert_eq!(freed, 4096);
        assert!(!weight_path.exists());
    }

    #[tokio::test]
    async fn reap_removes_partial_downloads_nothing_needs() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = MsConfig {
            data_root: dir.path().to_path_buf(),
            runtime_dir: dir.path().join("run"),
            delete_models_on_complete: true,
            keep_top_n_models: 1,
            ..Default::default()
        };
        let db = Db::open(cfg.db_path()).unwrap();
        let hw = ms_core::types::HardwareProfile {
            id: "hw-test".into(),
            hostname: "localhost".into(),
            detected_at: "2026-01-01T00:00:00Z".into(),
            cpu_model: "test".into(),
            cpu_cores: 8,
            ram_bytes: 64 * GIB,
            rapl_readable: false,
            docker_root_dir: None,
            docker_root_free_bytes: None,
            docker_root_on_root_fs: false,
            data_root_free_bytes: Some(500 * GIB),
            devices: vec![],
        };
        let st = Arc::new(DaemonState::new(cfg.clone(), db, hw, vec![]));

        let art_id = "art-partial-reap";
        let art_dir = cfg.models_cache_dir().join(art_id);
        fs::create_dir_all(&art_dir).unwrap();
        let weight_path = art_dir.join("model.gguf.part");
        fs::write(&weight_path, vec![1u8; 4096]).unwrap();

        st.db
            .upsert_model(ms_core::types::ModelRecord {
                id: "org/m1".into(),
                display_name: "m1".into(),
                source_spec: "org/m1".into(),
                priority: 100,
                status: ms_core::types::ModelStatus::Completed,
                error_message: None,
                added_at: "2026-01-01T00:00:00Z".into(),
            })
            .await
            .unwrap();
        st.db
            .upsert_artifact(ArtifactRecord {
                id: art_id.into(),
                model_id: "org/m1".into(),
                hf_repo: "org/m1".into(),
                hf_commit_sha: "abc".into(),
                filename: "model.gguf".into(),
                shard_files: vec![],
                quantization: "Q4_K_M".into(),
                format: ArtifactFormat::Gguf,
                size_bytes: 4096,
                sha256: None,
                local_path: None, // a download that never finished
                gguf_meta: None,
                fetched_at: None,
            })
            .await
            .unwrap();

        // A partial kept across a restart: protected while it is the active artifact,
        *st.active_artifact_id.write().await = Some(art_id.into());
        let (deleted_while_active, _) = reap_unreferenced_models(&st, None).await.unwrap();
        assert_eq!(deleted_while_active, 0);
        assert!(weight_path.exists());

        // and deleted once nothing needs it (no unfinished config references it).
        *st.active_artifact_id.write().await = None;
        let (deleted_after_clear, freed) = reap_unreferenced_models(&st, None).await.unwrap();
        assert_eq!(deleted_after_clear, 1);
        assert_eq!(freed, 4096);
        assert!(!weight_path.exists());
    }

    #[allow(clippy::too_many_arguments)]
    async fn seed_scored_artifact(
        st: &Arc<DaemonState>,
        tag: &str,
        status: ms_core::types::ConfigStatus,
        stage: u32,
        l3_passed: &[bool],
        decode_tok_s: f64,
        fetched_at: &str,
        finished_at: &str,
        size_bytes: usize,
        priority: i32,
    ) -> PathBuf {
        let model_id = format!("org/{tag}");
        let art_id = format!("art-{tag}");
        let cfg_id = format!("cfg-{tag}");
        let art_dir = st.cfg.models_cache_dir().join(&art_id);
        fs::create_dir_all(&art_dir).unwrap();
        let weight_path = art_dir.join("model.gguf");
        fs::write(&weight_path, vec![7u8; size_bytes]).unwrap();

        let model_status = if status.is_terminal() {
            ms_core::types::ModelStatus::Completed
        } else {
            ms_core::types::ModelStatus::Active
        };
        st.db
            .upsert_model(ms_core::types::ModelRecord {
                id: model_id.clone(),
                display_name: tag.into(),
                source_spec: model_id.clone(),
                priority,
                status: model_status,
                error_message: None,
                added_at: fetched_at.into(),
            })
            .await
            .unwrap();
        st.db
            .upsert_artifact(ArtifactRecord {
                id: art_id.clone(),
                model_id: model_id.clone(),
                hf_repo: model_id.clone(),
                hf_commit_sha: "abc".into(),
                filename: "model.gguf".into(),
                shard_files: vec![],
                quantization: "Q8_0".into(),
                format: ArtifactFormat::Gguf,
                size_bytes: size_bytes as u64,
                sha256: None,
                local_path: Some(weight_path.to_string_lossy().into_owned()),
                gguf_meta: None,
                fetched_at: Some(fetched_at.into()),
            })
            .await
            .unwrap();
        st.db
            .upsert_config(ms_core::types::ConfigRecord {
                id: cfg_id.clone(),
                hardware_profile_id: "hw-test".into(),
                model_id: model_id.clone(),
                model_display_name: Some(tag.into()),
                artifact_id: art_id.clone(),
                quantization: Some("Q8_0".into()),
                device: ms_core::types::HardwareTarget::GpuNvidia,
                backend: "llama.cpp".into(),
                backend_image_digest: "img-test".into(),
                context_size: 262_144,
                runtime_params: ms_core::types::RuntimeParams {
                    kv_cache_type: "q8_0".into(),
                    flash_attn: true,
                    threads: None,
                    ngl: 99,
                    hybrid_offload: false,
                    temperature: 0.2,
                    top_p: 0.95,
                    seed: 42,
                },
                chat_template_hash: None,
                exec_mode: ms_core::types::ExecMode::Staged,
                status,
                stage,
                skip_or_fail_reason: None,
                priority,
                created_at: fetched_at.into(),
                updated_at: finished_at.into(),
            })
            .await
            .unwrap();
        // Seed an L1 run so `score_configs` evaluates the L1 gate realistically.
        let l1_pass = status != ms_core::types::ConfigStatus::Disqualified;
        st.db
            .upsert_run(ms_core::types::RunRecord {
                id: format!("run-{tag}-l1"),
                config_id: cfg_id.clone(),
                task_id: "A01-task".into(),
                repeat_idx: 0,
                opencode_version: "test".into(),
                opencode_sha256: "test".into(),
                status: ms_core::types::RunStatus::Completed,
                started_at: Some(finished_at.into()),
                finished_at: Some(finished_at.into()),
                wall_secs: Some(5.0),
                model_load_secs: None,
                npu_compile_secs: None,
                ttft_p50_ms: None,
                prefill_tok_s: Some(500.0),
                decode_tok_s: Some(decode_tok_s),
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
                passed: Some(l1_pass),
                inf_log_start_offset: None,
                inf_log_end_offset: None,
                logs_compressed: false,
                artifact_bytes: None,
                artifact_dir: Some(
                    st.cfg
                        .runs_dir()
                        .join(format!("run-{tag}-l1"))
                        .to_string_lossy()
                        .into_owned(),
                ),
                budget_policy: None,
                charged_secs: None,
                settings_stamp: None,
                settings_json: None,
            })
            .await
            .unwrap();
        for (idx, &passed) in l3_passed.iter().enumerate() {
            let task_id = format!("C0{}-task", idx + 1);
            st.db
                .upsert_run(ms_core::types::RunRecord {
                    id: format!("run-{tag}-{idx}"),
                    config_id: cfg_id.clone(),
                    task_id,
                    repeat_idx: 0,
                    opencode_version: "test".into(),
                    opencode_sha256: "test".into(),
                    status: ms_core::types::RunStatus::Completed,
                    started_at: Some(finished_at.into()),
                    finished_at: Some(finished_at.into()),
                    wall_secs: Some(10.0),
                    model_load_secs: None,
                    npu_compile_secs: None,
                    ttft_p50_ms: None,
                    prefill_tok_s: Some(500.0),
                    decode_tok_s: Some(decode_tok_s),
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
                    passed: Some(passed),
                    inf_log_start_offset: None,
                    inf_log_end_offset: None,
                    logs_compressed: false,
                    artifact_bytes: None,
                    artifact_dir: Some(
                        st.cfg
                            .runs_dir()
                            .join(format!("run-{tag}-{idx}"))
                            .to_string_lossy()
                            .into_owned(),
                    ),
                    budget_policy: None,
                    charged_secs: None,
                    settings_stamp: None,
                    settings_json: None,
                })
                .await
                .unwrap();
        }
        weight_path
    }

    async fn seed_l3_tasks(st: &Arc<DaemonState>, count: usize) {
        let hw = st.hw_profile.read().await.clone();
        st.db.upsert_hw_profile(hw).await.unwrap();
        st.db
            .upsert_task(ms_core::types::TaskRecord {
                id: "A01-task".into(),
                suite_name: "l1-core".into(),
                level: ms_core::types::TaskLevel::L1,
                category: "core".into(),
                weight: 1,
                timeout_secs: 300,
                fixture_hash: "deadbeef".into(),
                fixture_path: "/tmp".into(),
            })
            .await
            .unwrap();
        for idx in 0..count {
            st.db
                .upsert_task(ms_core::types::TaskRecord {
                    id: format!("C0{}-task", idx + 1),
                    suite_name: "l3-systems".into(),
                    level: ms_core::types::TaskLevel::L3,
                    category: "systems".into(),
                    weight: 5,
                    timeout_secs: 600,
                    fixture_hash: "deadbeef".into(),
                    fixture_path: "/tmp".into(),
                })
                .await
                .unwrap();
        }
    }

    #[tokio::test]
    async fn reap_keeps_completed_models_within_budget_by_default() {
        // Repro: a tied-#1 / rank-#2 L3-screened finalist (SCREENED_WAITING, refcount=0)
        // must NOT be eagerly deleted after teardown when disk/cache has headroom,
        // while orphaned .part files are still cleaned up.
        let dir = tempfile::tempdir().unwrap();
        let cfg = MsConfig {
            data_root: dir.path().to_path_buf(),
            runtime_dir: dir.path().join("run"),
            ..Default::default()
        };
        let db = Db::open(cfg.db_path()).unwrap();
        let hw = ms_core::types::HardwareProfile {
            id: "hw-test".into(),
            hostname: "localhost".into(),
            detected_at: "2026-01-01T00:00:00Z".into(),
            cpu_model: "test".into(),
            cpu_cores: 8,
            ram_bytes: 64 * GIB,
            rapl_readable: false,
            docker_root_dir: None,
            docker_root_free_bytes: None,
            docker_root_on_root_fs: false,
            data_root_free_bytes: Some(500 * GIB),
            devices: vec![],
        };
        let st = DaemonState::new(cfg, db, hw, vec![]);
        seed_l3_tasks(&st, 2).await;

        let champ = seed_scored_artifact(
            &st,
            "champ",
            ms_core::types::ConfigStatus::PassedL2,
            3,
            &[true, true],
            180.0,
            "2026-01-01T00:00:00Z",
            "2026-01-01T01:00:00Z",
            4096,
            100,
        )
        .await;
        let runner_up = seed_scored_artifact(
            &st,
            "uncensored-q8",
            ms_core::types::ConfigStatus::PassedL2,
            3,
            &[true, true],
            52.5,
            "2026-01-01T02:00:00Z",
            "2026-01-01T03:00:00Z",
            4096,
            100,
        )
        .await;

        // Also seed an orphaned partial download nothing needs anymore.
        let orphan_dir = st.cfg.models_cache_dir().join("art-orphan");
        fs::create_dir_all(&orphan_dir).unwrap();
        let orphan_part = orphan_dir.join("model.gguf.part");
        fs::write(&orphan_part, vec![3u8; 4096]).unwrap();
        st.db
            .upsert_model(ms_core::types::ModelRecord {
                id: "org/orphan".into(),
                display_name: "orphan".into(),
                source_spec: "org/orphan".into(),
                priority: 50,
                status: ms_core::types::ModelStatus::Dropped,
                error_message: None,
                added_at: "2026-01-01T00:00:00Z".into(),
            })
            .await
            .unwrap();
        st.db
            .upsert_artifact(ArtifactRecord {
                id: "art-orphan".into(),
                model_id: "org/orphan".into(),
                hf_repo: "org/orphan".into(),
                hf_commit_sha: "abc".into(),
                filename: "model.gguf".into(),
                shard_files: vec![],
                quantization: "Q4_K_M".into(),
                format: ArtifactFormat::Gguf,
                size_bytes: 4096,
                sha256: None,
                local_path: None,
                gguf_meta: None,
                fetched_at: None,
            })
            .await
            .unwrap();

        let (deleted, _) = reap_unreferenced_models_with_budget(
            &st,
            None,
            500 * GIB,
            false,
            |cache_used, free| hw::compute_storage_budget(1024 * GIB, free, cache_used, &st.cfg),
        )
        .await
        .unwrap();
        assert_eq!(
            deleted, 1,
            "only the orphaned .part download should be reaped"
        );
        assert!(!orphan_part.exists(), "orphan partial should be removed");
        assert!(champ.exists(), "champion weights must stay cached");
        assert!(
            runner_up.exists(),
            "tied-#1 / rank-#2 runner-up weights must stay cached within budget"
        );
    }

    #[tokio::test]
    async fn reap_trims_over_budget_incrementally_preserving_pinned() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = MsConfig {
            data_root: dir.path().to_path_buf(),
            runtime_dir: dir.path().join("run"),
            keep_top_n_models: 1,
            stage2_top_k: 1,
            stage2_leader_margin: 0.05,
            stage3_repeats: 3,
            ..Default::default()
        };
        let db = Db::open(cfg.db_path()).unwrap();
        let hw = ms_core::types::HardwareProfile {
            id: "hw-test".into(),
            hostname: "localhost".into(),
            detected_at: "2026-01-01T00:00:00Z".into(),
            cpu_model: "test".into(),
            cpu_cores: 8,
            ram_bytes: 64 * GIB,
            rapl_readable: false,
            docker_root_dir: None,
            docker_root_free_bytes: None,
            docker_root_on_root_fs: false,
            data_root_free_bytes: Some(500 * GIB),
            devices: vec![],
        };
        let st = DaemonState::new(cfg, db, hw, vec![]);
        seed_l3_tasks(&st, 2).await;

        let sz = 16_384;
        let champ = seed_scored_artifact(
            &st,
            "champ",
            ms_core::types::ConfigStatus::Completed,
            4,
            &[true, true],
            200.0,
            "2026-01-01T00:00:00Z",
            "2026-01-01T01:00:00Z",
            sz,
            100,
        )
        .await;
        let mid = seed_scored_artifact(
            &st,
            "mid-qual",
            ms_core::types::ConfigStatus::Completed,
            3,
            &[true, false],
            100.0,
            "2026-01-01T02:00:00Z",
            "2026-01-01T03:00:00Z",
            sz,
            100,
        )
        .await;
        let disq_old = seed_scored_artifact(
            &st,
            "disq-old",
            ms_core::types::ConfigStatus::Disqualified,
            1,
            &[false, false],
            80.0,
            "2026-01-01T00:00:00Z",
            "2026-01-01T00:30:00Z",
            sz,
            100,
        )
        .await;
        let disq_new = seed_scored_artifact(
            &st,
            "disq-new",
            ms_core::types::ConfigStatus::Disqualified,
            1,
            &[false, false],
            80.0,
            "2026-01-01T04:00:00Z",
            "2026-01-01T04:30:00Z",
            sz,
            100,
        )
        .await;

        // Total on disk = 4 * sz (4 * 16 KiB = 64 KiB, allocated blocks on disk <= 4 * block_size).
        // Set max_cache_bytes to exactly 3 * one_dir_size so ONLY the single oldest disqualified
        // model needs to be trimmed, leaving disq_new, mid_qual, and champ intact!
        let one_size = dir_size_bytes(&st.cfg.models_cache_dir().join("art-champ"));
        let (deleted, _) =
            reap_unreferenced_models_with_budget(&st, None, 100 * one_size, false, |_, _| {
                hw::StorageBudget {
                    min_free_bytes: 10 * one_size,
                    max_cache_bytes: 3 * one_size,
                }
            })
            .await
            .unwrap();
        assert_eq!(
            deleted, 1,
            "should trim only 1 artifact to get back within budget"
        );
        assert!(
            !disq_old.exists(),
            "oldest disqualified model should be trimmed first (LRU)"
        );
        assert!(
            disq_new.exists(),
            "newer disqualified model stays once under budget"
        );
        assert!(mid.exists(), "qualified model stays once under budget");
        assert!(champ.exists(), "pinned champion stays");

        // Now shrink max_cache_bytes below champ's size while free_disk stays >= min_free_bytes:
        // non-pinned models are trimmed, but pinned champion is STILL preserved.
        let (deleted2, _) =
            reap_unreferenced_models_with_budget(&st, None, 100 * one_size, false, |_, _| {
                hw::StorageBudget {
                    min_free_bytes: 10 * one_size,
                    max_cache_bytes: 0,
                }
            })
            .await
            .unwrap();
        assert_eq!(deleted2, 2);
        assert!(!disq_new.exists());
        assert!(!mid.exists());
        assert!(
            champ.exists(),
            "pinned champion must not be evicted merely for max_cache_bytes during background reap"
        );
    }

    #[tokio::test]
    async fn budget_eviction_is_incremental_and_priority_lru_ordered() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = MsConfig {
            data_root: dir.path().to_path_buf(),
            runtime_dir: dir.path().join("run"),
            keep_top_n_models: 2,
            stage2_top_k: 2,
            stage2_leader_margin: 0.05,
            stage3_repeats: 3,
            ..Default::default()
        };
        let db = Db::open(cfg.db_path()).unwrap();
        let hw = ms_core::types::HardwareProfile {
            id: "hw-test".into(),
            hostname: "localhost".into(),
            detected_at: "2026-01-01T00:00:00Z".into(),
            cpu_model: "test".into(),
            cpu_cores: 8,
            ram_bytes: 64 * GIB,
            rapl_readable: false,
            docker_root_dir: None,
            docker_root_free_bytes: None,
            docker_root_on_root_fs: false,
            data_root_free_bytes: Some(500 * GIB),
            devices: vec![],
        };
        let st = DaemonState::new(cfg, db, hw, vec![]);
        seed_l3_tasks(&st, 2).await;

        let sz = 16_384;
        // Tier 3 (PinnedUnreferenced): rank #1 (champ) and rank #2 (runner)
        let champ = seed_scored_artifact(
            &st,
            "champ",
            ms_core::types::ConfigStatus::Completed,
            4,
            &[true, true],
            200.0,
            "2026-01-01T00:00:00Z",
            "2026-01-01T01:00:00Z",
            sz,
            100,
        )
        .await;
        let runner = seed_scored_artifact(
            &st,
            "runner",
            ms_core::types::ConfigStatus::PassedL2,
            3,
            &[true, true],
            120.0,
            "2026-01-01T01:00:00Z",
            "2026-01-01T02:00:00Z",
            sz,
            100,
        )
        .await;
        // Tier 2 (UnreferencedQualified): higher score vs lower score
        let qual_hi = seed_scored_artifact(
            &st,
            "qual-hi",
            ms_core::types::ConfigStatus::Completed,
            3,
            &[true, false],
            100.0,
            "2026-01-01T02:00:00Z",
            "2026-01-01T03:00:00Z",
            sz,
            100,
        )
        .await;
        let qual_lo = seed_scored_artifact(
            &st,
            "qual-lo",
            ms_core::types::ConfigStatus::Completed,
            3,
            &[false, false],
            90.0,
            "2026-01-01T03:00:00Z",
            "2026-01-01T04:00:00Z",
            sz,
            100,
        )
        .await;
        // Tier 1 (UnreferencedLowValue): disqualified
        let disq = seed_scored_artifact(
            &st,
            "disq",
            ms_core::types::ConfigStatus::Disqualified,
            1,
            &[false, false],
            80.0,
            "2026-01-01T04:00:00Z",
            "2026-01-01T05:00:00Z",
            sz,
            100,
        )
        .await;
        // Tier 4 (InactiveReferenced): queued low-priority vs high-priority
        let queued_lo = seed_scored_artifact(
            &st,
            "queued-lo",
            ms_core::types::ConfigStatus::Queued,
            1,
            &[],
            0.0,
            "2026-01-01T05:00:00Z",
            "2026-01-01T05:00:00Z",
            sz,
            50,
        )
        .await;
        let queued_hi = seed_scored_artifact(
            &st,
            "queued-hi",
            ms_core::types::ConfigStatus::Queued,
            1,
            &[],
            0.0,
            "2026-01-01T06:00:00Z",
            "2026-01-01T06:00:00Z",
            sz,
            400,
        )
        .await;
        // In-flight download artifact: must NEVER be evicted even in Foreground mode!
        let inflight = seed_scored_artifact(
            &st,
            "inflight",
            ms_core::types::ConfigStatus::Disqualified,
            1,
            &[false, false],
            10.0,
            "2026-01-01T00:00:00Z",
            "2026-01-01T00:00:00Z",
            sz,
            10,
        )
        .await;
        st.in_flight_downloads
            .lock()
            .await
            .insert("art-inflight".into(), Arc::new(tokio::sync::Notify::new()));

        let one = dir_size_bytes(&st.cfg.models_cache_dir().join("art-champ"));
        // Currently 8 artifacts on disk = 8 * one.
        // 1. Need room for 1 * one with max_cache = 7 * one -> must evict ONLY 2 artifacts:
        //    `disq` (Tier 1) + `qual_lo` (lowest-scoring Tier 2). `qual_hi` stays!
        evict_for_download_with_budget(
            &st,
            one,
            None,
            DownloadMode::Prefetch,
            100 * one,
            false,
            |_, _| hw::StorageBudget {
                min_free_bytes: 10 * one,
                max_cache_bytes: 7 * one,
            },
        )
        .await
        .unwrap();
        assert!(!disq.exists(), "Tier 1 disqualified evicted first");
        assert!(!qual_lo.exists(), "lowest-scoring Tier 2 evicted second");
        assert!(
            qual_hi.exists(),
            "higher-scoring Tier 2 preserved once budget met"
        );
        assert!(
            champ.exists()
                && runner.exists()
                && queued_lo.exists()
                && queued_hi.exists()
                && inflight.exists()
        );

        // 2a. Prefetch needs room for 3 * one with max_cache = 6 * one (currently 6 * one on disk):
        //     only `qual_hi` (1 * one) is below Tier 3, so even evicting it wouldn't fit. Prefetch
        //     must defer WITHOUT deleting `qual_hi`, pinned finalists, or queued models!
        let prefetch_err = evict_for_download_with_budget(
            &st,
            3 * one,
            None,
            DownloadMode::Prefetch,
            100 * one,
            false,
            |_, _| hw::StorageBudget {
                min_free_bytes: 10 * one,
                max_cache_bytes: 6 * one,
            },
        )
        .await
        .unwrap_err();
        assert!(prefetch_err.to_string().starts_with("prefetch deferred"));
        assert!(
            qual_hi.exists(),
            "deferring Prefetch must not needlessly evict cached models when it still cannot fit"
        );
        assert!(
            runner.exists(),
            "Prefetch must never evict pinned rank #2 finalist"
        );
        assert!(
            champ.exists(),
            "Prefetch must never evict pinned rank #1 champion"
        );
        assert!(queued_lo.exists() && queued_hi.exists() && inflight.exists());

        // 2b. Prefetch that CAN fit by evicting `qual_hi` (1 * one needed, max_cache = 6 * one):
        //     evicts `qual_hi` and succeeds while leaving pinned finalists untouched.
        evict_for_download_with_budget(
            &st,
            one,
            None,
            DownloadMode::Prefetch,
            100 * one,
            false,
            |_, _| hw::StorageBudget {
                min_free_bytes: 10 * one,
                max_cache_bytes: 6 * one,
            },
        )
        .await
        .unwrap();
        assert!(
            !qual_hi.exists(),
            "Prefetch evicts non-pinned Tier 2 when that suffices"
        );
        assert!(
            runner.exists()
                && champ.exists()
                && queued_lo.exists()
                && queued_hi.exists()
                && inflight.exists()
        );

        // 3a. Foreground download needs 1 * one with max_cache = 5 * one (currently 5 * one on disk):
        //     must evict ONLY rank #2 (`runner`) and keep rank #1 (`champ`)!
        evict_for_download_with_budget(
            &st,
            one,
            None,
            DownloadMode::Foreground,
            100 * one,
            false,
            |_, _| hw::StorageBudget {
                min_free_bytes: 10 * one,
                max_cache_bytes: 5 * one,
            },
        )
        .await
        .unwrap();
        assert!(!runner.exists(), "Foreground evicts rank #2 before rank #1");
        assert!(
            champ.exists(),
            "rank #1 champion must survive when evicting rank #2 suffices"
        );
        assert!(queued_lo.exists() && queued_hi.exists() && inflight.exists());

        // 3b. Foreground download needs 1 * one with max_cache = 4 * one (currently 4 * one on disk):
        //     now evicts rank #1 (`champ`) while leaving Tier 4 queued and `inflight` untouched!
        evict_for_download_with_budget(
            &st,
            one,
            None,
            DownloadMode::Foreground,
            100 * one,
            false,
            |_, _| hw::StorageBudget {
                min_free_bytes: 10 * one,
                max_cache_bytes: 4 * one,
            },
        )
        .await
        .unwrap();
        assert!(!champ.exists(), "Foreground evicts rank #1 after rank #2");
        assert!(
            queued_lo.exists() && queued_hi.exists(),
            "Tier 4 queued untouched once budget met"
        );
        assert!(
            inflight.exists(),
            "in-flight download must never be evicted"
        );

        // 4. Foreground needs 1 * one with max_cache = 3 * one (currently 3 * one: queued_lo, queued_hi, inflight):
        //    must evict lowest-priority queued (`queued_lo`, prio 50) and preserve `queued_hi` (prio 400)!
        evict_for_download_with_budget(
            &st,
            one,
            None,
            DownloadMode::Foreground,
            100 * one,
            false,
            |_, _| hw::StorageBudget {
                min_free_bytes: 10 * one,
                max_cache_bytes: 3 * one,
            },
        )
        .await
        .unwrap();
        assert!(
            !queued_lo.exists(),
            "lowest-priority queued model evicted first"
        );
        assert!(queued_hi.exists(), "higher-priority queued model preserved");
        assert!(inflight.exists(), "in-flight download still protected");

        // 5a. Foreground download that cannot fit even after evicting everything fails with
        //     `skipped:insufficient_disk` WITHOUT wiping remaining cached models (`queued_hi`).
        let disk_err = evict_for_download_with_budget(
            &st,
            20 * one,
            None,
            DownloadMode::Foreground,
            25 * one,
            false,
            |_, _| hw::StorageBudget {
                min_free_bytes: 10 * one,
                max_cache_bytes: 5 * one,
            },
        )
        .await
        .unwrap_err();
        assert!(
            disk_err
                .to_string()
                .starts_with("skipped:insufficient_disk")
        );
        assert!(
            queued_hi.exists(),
            "impossible foreground download must not trash cached models before failing"
        );
        assert!(inflight.exists());

        // 5b. Single model larger than max_cache_bytes succeeds when free_disk - next >= min_free_bytes.
        evict_for_download_with_budget(
            &st,
            20 * one,
            None,
            DownloadMode::Foreground,
            50 * one,
            false,
            |_, _| hw::StorageBudget {
                min_free_bytes: 10 * one,
                max_cache_bytes: 5 * one,
            },
        )
        .await
        .unwrap();
        assert!(
            !queued_hi.exists(),
            "all evictable artifacts cleared for oversized foreground model"
        );
        assert!(
            inflight.exists(),
            "in-flight download still protected even for oversized model"
        );
    }

    #[tokio::test]
    async fn reap_pins_finalists_and_pareto_when_delete_on_complete_enabled() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = MsConfig {
            data_root: dir.path().to_path_buf(),
            runtime_dir: dir.path().join("run"),
            delete_models_on_complete: true,
            keep_top_n_models: 1,
            stage2_top_k: 3,
            stage2_leader_margin: 0.15,
            stage3_repeats: 3,
            ..Default::default()
        };
        let db = Db::open(cfg.db_path()).unwrap();
        let hw = ms_core::types::HardwareProfile {
            id: "hw-test".into(),
            hostname: "localhost".into(),
            detected_at: "2026-01-01T00:00:00Z".into(),
            cpu_model: "test".into(),
            cpu_cores: 8,
            ram_bytes: 64 * GIB,
            rapl_readable: false,
            docker_root_dir: None,
            docker_root_free_bytes: None,
            docker_root_on_root_fs: false,
            data_root_free_bytes: Some(500 * GIB),
            devices: vec![],
        };
        let st = DaemonState::new(cfg, db, hw, vec![]);
        seed_l3_tasks(&st, 2).await;

        let champ = seed_scored_artifact(
            &st,
            "champ",
            ms_core::types::ConfigStatus::PassedL2,
            3,
            &[true, true],
            150.0,
            "2026-01-01T00:00:00Z",
            "2026-01-01T01:00:00Z",
            4096,
            100,
        )
        .await;
        let finalist2 = seed_scored_artifact(
            &st,
            "finalist2",
            ms_core::types::ConfigStatus::PassedL2,
            3,
            &[true, true],
            60.0,
            "2026-01-01T02:00:00Z",
            "2026-01-01T03:00:00Z",
            4096,
            100,
        )
        .await;
        // Faster than champ on decode speed -> Pareto frontier even though lower accuracy.
        let pareto = seed_scored_artifact(
            &st,
            "pareto-fast",
            ms_core::types::ConfigStatus::Completed,
            3,
            &[true, false],
            300.0,
            "2026-01-01T04:00:00Z",
            "2026-01-01T05:00:00Z",
            4096,
            100,
        )
        .await;
        let non_finalist = seed_scored_artifact(
            &st,
            "low-score",
            ms_core::types::ConfigStatus::Completed,
            3,
            &[false, false],
            40.0,
            "2026-01-01T06:00:00Z",
            "2026-01-01T07:00:00Z",
            4096,
            100,
        )
        .await;

        let (deleted, _) = reap_unreferenced_models(&st, None).await.unwrap();
        assert_eq!(
            deleted, 1,
            "only non-finalist non-pareto model should be deleted"
        );
        assert!(champ.exists(), "rank #1 champion must be pinned");
        assert!(
            finalist2.exists(),
            "Stage-3 waiting finalist #2 must be pinned"
        );
        assert!(pareto.exists(), "Pareto-frontier model must be pinned");
        assert!(
            !non_finalist.exists(),
            "non-finalist low-score model should be reaped"
        );
    }

    #[tokio::test]
    async fn explicit_gc_reclaims_unreferenced_non_pinned_with_default_config() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = MsConfig {
            data_root: dir.path().to_path_buf(),
            runtime_dir: dir.path().join("run"),
            ..Default::default()
        };
        let db = Db::open(cfg.db_path()).unwrap();
        let hw = ms_core::types::HardwareProfile {
            id: "hw-test".into(),
            hostname: "localhost".into(),
            detected_at: "2026-01-01T00:00:00Z".into(),
            cpu_model: "test".into(),
            cpu_cores: 8,
            ram_bytes: 64 * GIB,
            rapl_readable: false,
            docker_root_dir: None,
            docker_root_free_bytes: None,
            docker_root_on_root_fs: false,
            data_root_free_bytes: Some(500 * GIB),
            devices: vec![],
        };
        let st = DaemonState::new(cfg, db, hw, vec![]);
        seed_l3_tasks(&st, 2).await;

        let champ = seed_scored_artifact(
            &st,
            "champ",
            ms_core::types::ConfigStatus::Completed,
            4,
            &[true, true],
            150.0,
            "2026-01-01T00:00:00Z",
            "2026-01-01T01:00:00Z",
            4096,
            100,
        )
        .await;
        let loser = seed_scored_artifact(
            &st,
            "loser",
            ms_core::types::ConfigStatus::Disqualified,
            1,
            &[false, false],
            40.0,
            "2026-01-01T02:00:00Z",
            "2026-01-01T03:00:00Z",
            4096,
            100,
        )
        .await;
        let active = seed_scored_artifact(
            &st,
            "active-now",
            ms_core::types::ConfigStatus::Completed,
            3,
            &[false, false],
            30.0,
            "2026-01-01T04:00:00Z",
            "2026-01-01T05:00:00Z",
            4096,
            100,
        )
        .await;
        *st.active_artifact_id.write().await = Some("art-active-now".into());

        // `msc gc --models`: reclaims unreferenced non-pinned (loser), keeps pinned (champ) and active.
        let resp = run_gc(
            &st,
            &GcRequest {
                models: true,
                force_all_models: false,
                runs_older_than_days: None,
            },
        )
        .await
        .unwrap();
        assert_eq!(resp.deleted_models, 1);
        assert!(!loser.exists());
        assert!(champ.exists());
        assert!(active.exists());

        // `msc gc --force-all-models`: deletes pinned unreferenced (champ), still protects active!
        let resp_force = run_gc(
            &st,
            &GcRequest {
                models: true,
                force_all_models: true,
                runs_older_than_days: None,
            },
        )
        .await
        .unwrap();
        assert_eq!(resp_force.deleted_models, 1);
        assert!(!champ.exists());
        assert!(
            active.exists(),
            "force_all_models must never delete active_artifact_id"
        );
    }
}
