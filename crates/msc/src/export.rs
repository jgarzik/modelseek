use anyhow::{Result, bail};
use ms_core::config::MsConfig;
use ms_core::scoring::ConfigScore;
use ms_core::types::{ArtifactRecord, ConfigRecord, HardwareProfile, HardwareTarget};
use std::path::Path;

#[derive(Debug, Clone)]
pub struct ExportOptions {
    pub port: u16,
    pub parallel: u32,
    pub alias: Option<String>,
    pub image_tag: String,
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self {
            port: 8080,
            parallel: 1,
            alias: None,
            image_tag: "modelseek-serve".to_string(),
        }
    }
}

fn image_for_device(cfg: &MsConfig, device: HardwareTarget) -> Result<&str> {
    match device {
        HardwareTarget::GpuNvidia => Ok(&cfg.llama_cuda_image),
        HardwareTarget::GpuIntel => Ok(&cfg.llama_vulkan_image),
        HardwareTarget::Cpu => Ok(&cfg.llama_cpu_image),
        HardwareTarget::NpuIntel => bail!("llama.cpp Dockerfile export does not support npu:intel"),
    }
}

fn default_threads(hw: Option<&HardwareProfile>) -> u32 {
    let cores = hw.map(|p| p.cpu_cores).unwrap_or(8);
    if cores <= 2 {
        1
    } else if cores <= 8 {
        cores - 1
    } else {
        (cores * 3 / 4).max(4)
    }
}

fn format_score_comment(scored: Option<&ConfigScore>) -> String {
    let Some(s) = scored else {
        return "unscored (no completed runs yet)".to_string();
    };
    let mut stages = vec![format!("L1 {}/{}", s.l1_passed, s.l1_total)];
    if s.l2_attempted > 0 {
        stages.push(format!("L2 {}/{}", s.l2_passed, s.l2_total));
    }
    if s.l3_attempted > 0 {
        stages.push(format!("L3 {}/{}", s.l3_passed, s.l3_total));
    }
    let mut parts = vec![format!(
        "{:.1}% W-Score ({})",
        s.weighted_score_norm * 100.0,
        stages.join(", ")
    )];
    parts.push(format!("{:.1} tok/s dec", s.decode_tok_s));
    if s.prefill_tok_s > 0.0 {
        parts.push(format!("{:.0} tok/s pre", s.prefill_tok_s));
    }
    if let Some(vram) = s.peak_vram_gib {
        parts.push(format!("{vram:.1} GiB VRAM"));
    } else if let Some(ram) = s.peak_ram_gib {
        parts.push(format!("{ram:.1} GiB RAM"));
    }
    parts.join(" | ")
}

fn json_escape(s: &str) -> String {
    serde_json::to_string(s).unwrap_or_else(|_| format!("\"{s}\""))
}

/// Render a standalone, portable `Dockerfile` serving the given qualified configuration
/// via `llama-server`, fetching weights from Hugging Face at container startup into a
/// persistent `/models` volume (or bind-mounting `/models` for local `file://` weights).
pub fn render_dockerfile(
    cfg: &MsConfig,
    config: &ConfigRecord,
    artifact: &ArtifactRecord,
    scored: Option<&ConfigScore>,
    hw: Option<&HardwareProfile>,
    opts: &ExportOptions,
) -> Result<String> {
    let base_image = image_for_device(cfg, config.device)?;
    let port = opts.port;
    let parallel = opts.parallel.max(1);
    let alias = opts
        .alias
        .as_deref()
        .unwrap_or(&config.model_id)
        .to_string();
    let tag = &opts.image_tag;
    let is_local = artifact.hf_repo == "local";

    let mut cmd_args: Vec<String> = Vec::new();
    if is_local {
        let basename = Path::new(&artifact.filename)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(&artifact.filename);
        cmd_args.push("--model".into());
        cmd_args.push(format!("/models/{basename}"));
    } else {
        cmd_args.push("--hf-repo".into());
        cmd_args.push(artifact.hf_repo.clone());
        cmd_args.push("--hf-file".into());
        cmd_args.push(artifact.filename.clone());
    }

    cmd_args.extend([
        "--alias".into(),
        alias.clone(),
        "--ctx-size".into(),
        config.context_size.to_string(),
        "--parallel".into(),
        parallel.to_string(),
        "--jinja".into(),
        "--metrics".into(),
        "--cache-type-k".into(),
        config.runtime_params.kv_cache_type.clone(),
        "--cache-type-v".into(),
        config.runtime_params.kv_cache_type.clone(),
        "--flash-attn".into(),
        if config.runtime_params.flash_attn {
            "on".into()
        } else {
            "off".into()
        },
    ]);

    let mut extra_env: Vec<(&str, String)> = Vec::new();
    let mut run_hw_flags: Vec<String> = Vec::new();

    match config.device {
        HardwareTarget::GpuNvidia => {
            if config.runtime_params.hybrid_offload {
                let threads = config
                    .runtime_params
                    .threads
                    .unwrap_or_else(|| default_threads(hw));
                cmd_args.extend([
                    "--fit".into(),
                    "on".into(),
                    "--fit-ctx".into(),
                    config.context_size.to_string(),
                    "--fit-target".into(),
                    "1024".into(),
                    "--threads".into(),
                    threads.to_string(),
                ]);
            } else {
                cmd_args.extend([
                    "--n-gpu-layers".into(),
                    config.runtime_params.ngl.to_string(),
                ]);
            }
            run_hw_flags.push("--gpus all".into());
        }
        HardwareTarget::GpuIntel => {
            cmd_args.extend([
                "--n-gpu-layers".into(),
                config.runtime_params.ngl.to_string(),
            ]);
            extra_env.push(("GGML_VULKAN_DEVICE", "0".into()));
            let dev_path = hw
                .and_then(|p| p.device(HardwareTarget::GpuIntel))
                .and_then(|d| d.device_path.as_deref())
                .unwrap_or("/dev/dri/renderD128");
            run_hw_flags.push(format!("--device {dev_path}"));
            if let Some(gid) = hw
                .and_then(|p| p.device(HardwareTarget::GpuIntel))
                .and_then(|d| d.render_gid)
            {
                run_hw_flags.push(format!("--group-add {gid}"));
            }
        }
        HardwareTarget::Cpu => {
            let threads = config
                .runtime_params
                .threads
                .unwrap_or_else(|| default_threads(hw));
            cmd_args.extend([
                "--n-gpu-layers".into(),
                "0".into(),
                "--threads".into(),
                threads.to_string(),
            ]);
        }
        HardwareTarget::NpuIntel => {
            bail!("llama.cpp Dockerfile export does not support npu:intel")
        }
    }

    let ban_tokens =
        ms_core::model_settings::for_model([config.model_id.as_str(), artifact.hf_repo.as_str()])
            .map(ms_core::model_settings::ModelSettings::normalized_ban_tokens)
            .unwrap_or_default();
    let ban_bias = ms_core::model_settings::BAN_TOKEN_LOGIT_BIAS;
    let ban_bias_cli = ban_bias as i32;
    for id in &ban_tokens {
        cmd_args.push("--logit-bias".into());
        cmd_args.push(format!("{id}{ban_bias_cli:+}"));
    }

    let volume_arg = if is_local {
        let host_dir = artifact
            .local_path
            .as_deref()
            .and_then(|p| Path::new(p).parent())
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "/path/to/models".to_string());
        format!("-v {host_dir}:/models:ro")
    } else {
        "-v modelseek-models:/models".to_string()
    };

    let mut run_cmd_lines = vec![format!(
        "#   docker run -d --name {tag} --restart unless-stopped \\"
    )];
    if !run_hw_flags.is_empty() {
        run_cmd_lines.push(format!("#     {} \\", run_hw_flags.join(" ")));
    }
    run_cmd_lines.push(format!("#     -p 127.0.0.1:{port}:{port} \\"));
    run_cmd_lines.push(format!("#     {volume_arg} \\"));
    run_cmd_lines.push(format!("#     {tag}"));

    let mode_note = if config.runtime_params.hybrid_offload {
        "hybrid GPU+CPU (--fit on)"
    } else {
        config.device.as_str()
    };
    let start_period_secs = if artifact.size_bytes > 30 * 1024 * 1024 * 1024 {
        300
    } else {
        120
    };

    let mut out = String::new();
    out.push_str("# Generated by modelseek (`msc export`)\n");
    out.push_str(&format!(
        "# Model:  {} ({} @ {}, {} ctx)\n",
        config.model_id,
        artifact.quantization,
        mode_note,
        crate::render::format_ctx(config.context_size)
    ));
    out.push_str(&format!("# Score:  {}\n", format_score_comment(scored)));
    out.push_str(&format!("# Config: {}\n", config.id));
    if is_local {
        out.push_str(&format!(
            "# Source: local ({})\n",
            artifact.local_path.as_deref().unwrap_or(&artifact.filename)
        ));
    } else {
        out.push_str(&format!(
            "# Source: https://huggingface.co/{} @ {} ({})\n",
            artifact.hf_repo, artifact.hf_commit_sha, artifact.filename
        ));
    }
    out.push_str("#\n");
    out.push_str("# Build:\n");
    out.push_str(&format!("#   docker build -t {tag} .\n"));
    out.push_str("# Run:\n");
    for line in run_cmd_lines {
        out.push_str(&line);
        out.push('\n');
    }
    if !is_local {
        out.push_str(
            "#   (weights download once from Hugging Face into the `modelseek-models` volume;\n",
        );
        out.push_str("#    add `-e HF_TOKEN=\"$HF_TOKEN\"` if the repository is gated)\n");
    }
    out.push_str(
        "# Note: qualified with --parallel 1; increasing --parallel scales KV VRAM linearly.\n",
    );
    if !ban_tokens.is_empty() {
        let json_bias = ban_tokens
            .iter()
            .map(|id| format!("[{id}, {ban_bias:.1}]"))
            .collect::<Vec<_>>()
            .join(", ");
        out.push_str(
            "# Note: older llama-server builds clear CLI --logit-bias on /v1/chat/completions;\n",
        );
        out.push_str(&format!(
            "#       HTTP clients should send \"logit_bias\": [{json_bias}] (finite bias\n"
        ));
        out.push_str(
            "#       required because llama.cpp rejects -inf on EOG tokens with tools).\n",
        );
    }
    out.push_str("# Verify:\n");
    out.push_str(&format!("#   curl http://127.0.0.1:{port}/v1/models\n\n"));

    out.push_str(&format!("FROM {base_image}\n\n"));

    out.push_str(&format!(
        "LABEL org.opencontainers.image.title={} \\\n",
        json_escape(tag)
    ));
    out.push_str(&format!(
        "      org.modelseek.model={} \\\n",
        json_escape(&config.model_id)
    ));
    out.push_str(&format!(
        "      org.modelseek.quant={} \\\n",
        json_escape(&artifact.quantization)
    ));
    out.push_str(&format!(
        "      org.modelseek.config_id={} \\\n",
        json_escape(&config.id)
    ));
    if !is_local {
        out.push_str(&format!(
            "      org.modelseek.hf_repo={} \\\n",
            json_escape(&artifact.hf_repo)
        ));
        out.push_str(&format!(
            "      org.modelseek.hf_commit={}\n\n",
            json_escape(&artifact.hf_commit_sha)
        ));
    } else {
        out.push_str("      org.modelseek.source=\"local\"\n\n");
    }

    let mut env_pairs = vec![
        ("LLAMA_CACHE", "/models".to_string()),
        ("LLAMA_ARG_HOST", "0.0.0.0".to_string()),
        ("LLAMA_ARG_PORT", port.to_string()),
    ];
    env_pairs.extend(extra_env);
    out.push_str("ENV ");
    for (idx, (k, v)) in env_pairs.iter().enumerate() {
        if idx > 0 {
            out.push_str("    ");
        }
        let suffix = if idx + 1 < env_pairs.len() {
            " \\\n"
        } else {
            "\n\n"
        };
        out.push_str(&format!("{k}={v}{suffix}"));
    }

    out.push_str(&format!("EXPOSE {port}\n"));
    out.push_str("VOLUME [\"/models\"]\n\n");

    out.push_str(&format!(
        "HEALTHCHECK --interval=30s --timeout=5s --start-period={start_period_secs}s --retries=3 \\\n  CMD curl -fsS http://127.0.0.1:{port}/health || exit 1\n\n"
    ));

    out.push_str("CMD [");
    for (idx, arg) in cmd_args.iter().enumerate() {
        if idx > 0 {
            out.push_str(", \\\n     ");
        }
        out.push_str(&json_escape(arg));
    }
    out.push_str("]\n");

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ms_core::types::{ArtifactFormat, ConfigStatus, DeviceInfo, ExecMode, RuntimeParams};

    fn sample_config(device: HardwareTarget, hybrid: bool) -> ConfigRecord {
        ConfigRecord {
            id: "27a1fa04043ca90a".into(),
            hardware_profile_id: "hw-1".into(),
            model_id: "Qwen/Qwen3.6-35B-A3B".into(),
            artifact_id: "art-1".into(),
            device,
            backend: "llama.cpp".into(),
            backend_image_digest: "ghcr.io/ggml-org/llama.cpp:server-cuda".into(),
            context_size: 262_144,
            runtime_params: RuntimeParams {
                ngl: 999,
                kv_cache_type: "q8_0".into(),
                flash_attn: true,
                threads: Some(12),
                temperature: 0.2,
                top_p: 0.95,
                seed: 42,
                hybrid_offload: hybrid,
            },
            chat_template_hash: None,
            exec_mode: ExecMode::Staged,
            stage: 2,
            status: ConfigStatus::Completed,
            skip_or_fail_reason: None,
            priority: 100,
            created_at: "2026-01-01T00:00:00Z".into(),
            updated_at: "2026-01-01T00:00:00Z".into(),
            model_display_name: Some("Qwen3.6-35B-A3B".into()),
            quantization: Some("Q4_K_M".into()),
        }
    }

    fn sample_artifact(local: bool) -> ArtifactRecord {
        ArtifactRecord {
            id: "art-1".into(),
            model_id: "Qwen/Qwen3.6-35B-A3B".into(),
            hf_repo: if local {
                "local".into()
            } else {
                "ggml-org/Qwen3.6-35B-A3B-GGUF".into()
            },
            hf_commit_sha: if local {
                "local".into()
            } else {
                "deadbeef1234".into()
            },
            filename: "Qwen3.6-35B-A3B-Q4_K_M.gguf".into(),
            shard_files: vec![],
            quantization: "Q4_K_M".into(),
            format: ArtifactFormat::Gguf,
            size_bytes: 20 * 1024 * 1024 * 1024,
            sha256: None,
            local_path: Some("/var/models/Qwen3.6-35B-A3B-Q4_K_M.gguf".into()),
            gguf_meta: None,
            fetched_at: None,
        }
    }

    fn sample_hw() -> HardwareProfile {
        HardwareProfile {
            id: "hw-1".into(),
            hostname: "host".into(),
            detected_at: "2026-01-01T00:00:00Z".into(),
            cpu_model: "CPU".into(),
            cpu_cores: 16,
            ram_bytes: 64 * 1024 * 1024 * 1024,
            rapl_readable: false,
            docker_root_dir: None,
            docker_root_free_bytes: None,
            docker_root_on_root_fs: false,
            data_root_free_bytes: None,
            devices: vec![DeviceInfo {
                target: HardwareTarget::GpuIntel,
                name: "Intel iGPU".into(),
                memory_bytes: 8 * 1024 * 1024 * 1024,
                available: true,
                backends: vec!["llama.cpp".into()],
                device_path: Some("/dev/dri/renderD128".into()),
                render_gid: Some(993),
                driver_version: None,
                note: None,
            }],
        }
    }

    #[test]
    fn exports_nvidia_full_gpu_hf_dockerfile() {
        let cfg = MsConfig::default();
        let df = render_dockerfile(
            &cfg,
            &sample_config(HardwareTarget::GpuNvidia, false),
            &sample_artifact(false),
            None,
            Some(&sample_hw()),
            &ExportOptions::default(),
        )
        .unwrap();

        assert!(df.contains("FROM ghcr.io/ggml-org/llama.cpp:server-cuda"));
        assert!(df.contains("--gpus all"));
        assert!(df.contains("-v modelseek-models:/models"));
        assert!(df.contains("\"--hf-repo\""));
        assert!(df.contains("\"ggml-org/Qwen3.6-35B-A3B-GGUF\""));
        assert!(df.contains("\"--hf-file\""));
        assert!(df.contains("\"--n-gpu-layers\""));
        assert!(df.contains("\"999\""));
        assert!(df.contains("\"--ctx-size\""));
        assert!(df.contains("\"262144\""));
        assert!(df.contains("HEALTHCHECK"));
        assert!(!df.contains("ARG HF_TOKEN"));
        // Every non-final line inside multi-line CMD JSON array must end with `\` for Dockerfile parser
        let cmd_section = df.split("CMD [").nth(1).unwrap();
        let cmd_lines: Vec<&str> = cmd_section.lines().collect();
        for line in &cmd_lines[..cmd_lines.len() - 1] {
            assert!(
                line.ends_with('\\'),
                "missing Dockerfile line continuation in CMD line: {line}"
            );
        }
    }

    #[test]
    fn exports_nvidia_hybrid_fit_dockerfile() {
        let cfg = MsConfig::default();
        let df = render_dockerfile(
            &cfg,
            &sample_config(HardwareTarget::GpuNvidia, true),
            &sample_artifact(false),
            None,
            Some(&sample_hw()),
            &ExportOptions::default(),
        )
        .unwrap();

        assert!(df.contains("\"--fit\""));
        assert!(df.contains("\"--fit-ctx\""));
        assert!(df.contains("\"--fit-target\""));
        assert!(df.contains("\"--threads\""));
        assert!(!df.contains("\"--n-gpu-layers\""));
    }

    #[test]
    fn exports_intel_vulkan_and_cpu_and_local_dockerfiles() {
        let cfg = MsConfig::default();
        let hw = sample_hw();

        let df_intel = render_dockerfile(
            &cfg,
            &sample_config(HardwareTarget::GpuIntel, false),
            &sample_artifact(false),
            None,
            Some(&hw),
            &ExportOptions::default(),
        )
        .unwrap();
        assert!(df_intel.contains("FROM ghcr.io/ggml-org/llama.cpp:server-vulkan"));
        assert!(df_intel.contains("GGML_VULKAN_DEVICE=0"));
        assert!(df_intel.contains("--device /dev/dri/renderD128 --group-add 993"));

        let df_cpu = render_dockerfile(
            &cfg,
            &sample_config(HardwareTarget::Cpu, false),
            &sample_artifact(true),
            None,
            Some(&hw),
            &ExportOptions::default(),
        )
        .unwrap();
        assert!(df_cpu.contains("FROM ghcr.io/ggml-org/llama.cpp:server\n"));
        assert!(df_cpu.contains("\"--model\""));
        assert!(df_cpu.contains("\"/models/Qwen3.6-35B-A3B-Q4_K_M.gguf\""));
        assert!(df_cpu.contains("-v /var/models:/models:ro"));
        assert!(df_cpu.contains("\"--n-gpu-layers\""));
        assert!(df_cpu.contains("\"0\""));
    }

    #[test]
    fn exports_qwen4_with_logit_bias_flag_and_http_client_note() {
        let cfg = MsConfig::default();
        let hw = sample_hw();

        // Non-banned model (Qwen3.6) emits neither --logit-bias nor a client logit_bias note.
        let df_q36 = render_dockerfile(
            &cfg,
            &sample_config(HardwareTarget::GpuNvidia, false),
            &sample_artifact(false),
            None,
            Some(&hw),
            &ExportOptions::default(),
        )
        .unwrap();
        assert!(!df_q36.contains("--logit-bias"));
        assert!(!df_q36.contains("logit_bias"));

        // Qwen4 emits --logit-bias 248044-100 in CMD (finite bias, never -inf, so tool-calling
        // grammars work) and documents the per-request JSON field for /v1/chat/completions.
        let mut q4_cfg = sample_config(HardwareTarget::GpuNvidia, true);
        q4_cfg.model_id = "unsloth/Qwen4-35B-A3B-GGUF".into();
        let mut q4_art = sample_artifact(false);
        q4_art.model_id = q4_cfg.model_id.clone();
        q4_art.hf_repo = "unsloth/Qwen4-35B-A3B-GGUF".into();
        q4_art.filename = "Qwen4-35B-A3B-UD-Q4_K_XL.gguf".into();

        let df_q4 = render_dockerfile(
            &cfg,
            &q4_cfg,
            &q4_art,
            None,
            Some(&hw),
            &ExportOptions::default(),
        )
        .unwrap();
        assert!(df_q4.contains("\"--logit-bias\""));
        assert!(df_q4.contains("\"248044-100\""));
        assert!(!df_q4.contains("248044-inf"));
        assert!(df_q4.contains("\"logit_bias\": [[248044, -100.0]]"));
    }
}
