use crate::backend::{BackendAdapter, LaunchContext, LoadTelemetry};
use crate::docker::{ContainerLaunchSpec, DockerCtl};
use crate::evaluator::sanitize_container_name;
use crate::hw::{parse_render_gid, recommended_cpu_threads};
use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use ms_core::config::MsConfig;
use ms_core::types::{ArtifactFormat, ConfigRecord, HardwareTarget};
use std::time::{Duration, Instant};

pub struct LlamaCppAdapter;

#[async_trait]
impl BackendAdapter for LlamaCppAdapter {
    fn name(&self) -> &'static str {
        "llama.cpp"
    }

    fn supported_devices(&self) -> &'static [HardwareTarget] {
        &[
            HardwareTarget::GpuNvidia,
            HardwareTarget::GpuIntel,
            HardwareTarget::Cpu,
        ]
    }

    fn supported_formats(&self) -> &'static [ArtifactFormat] {
        &[ArtifactFormat::Gguf]
    }

    fn image_for_device(&self, cfg: &MsConfig, device: HardwareTarget) -> Result<String> {
        match device {
            HardwareTarget::Cpu => Ok(cfg.llama_cpu_image.clone()),
            HardwareTarget::GpuNvidia => Ok(cfg.llama_cuda_image.clone()),
            HardwareTarget::GpuIntel => Ok(cfg.llama_vulkan_image.clone()),
            HardwareTarget::NpuIntel => bail!("llama.cpp does not support npu:intel"),
        }
    }

    fn build_container_spec(
        &self,
        spec: &ConfigRecord,
        ctx: &LaunchContext,
    ) -> Result<ContainerLaunchSpec> {
        let image = self.image_for_device(&ctx.cfg, spec.device)?;
        let model_dir = ctx
            .model_host_path
            .parent()
            .context("model path has no parent directory")?;
        let model_file = ctx
            .model_host_path
            .file_name()
            .and_then(|n| n.to_str())
            .context("invalid model filename")?;

        let mut args = vec![
            "--model".to_string(),
            format!("/models/{model_file}"),
            "--host".to_string(),
            "0.0.0.0".to_string(),
            "--port".to_string(),
            "8080".to_string(),
            "--ctx-size".to_string(),
            spec.context_size.to_string(),
            "--parallel".to_string(),
            "1".to_string(),
            "--jinja".to_string(),
            "--metrics".to_string(),
            "--cache-type-k".to_string(),
            spec.runtime_params.kv_cache_type.clone(),
            "--cache-type-v".to_string(),
            spec.runtime_params.kv_cache_type.clone(),
        ];

        if spec.runtime_params.flash_attn {
            args.push("--flash-attn".to_string());
            args.push("on".to_string());
        } else {
            args.push("--flash-attn".to_string());
            args.push("off".to_string());
        }

        let mut devices = Vec::new();
        let mut extra_groups = Vec::new();
        let mut env = server_env();
        let mut use_nvidia_gpu = false;

        match spec.device {
            HardwareTarget::Cpu => {
                let threads = spec
                    .runtime_params
                    .threads
                    .unwrap_or_else(|| recommended_cpu_threads(ctx.hw_profile.cpu_cores));
                args.push("--n-gpu-layers".to_string());
                args.push("0".to_string());
                args.push("--threads".to_string());
                args.push(threads.to_string());
            }
            HardwareTarget::GpuNvidia => {
                if spec.runtime_params.hybrid_offload {
                    // Hybrid GPU+CPU auto-fit: omit --n-gpu-layers so llama-server's
                    // --fit places attention, KV cache, and as many MoE layers as fit
                    // into VRAM, spilling remaining layers to host CPU threads.
                    let threads = spec
                        .runtime_params
                        .threads
                        .unwrap_or_else(|| recommended_cpu_threads(ctx.hw_profile.cpu_cores));
                    args.push("--fit".to_string());
                    args.push("on".to_string());
                    args.push("--fit-ctx".to_string());
                    args.push(spec.context_size.to_string());
                    args.push("--fit-target".to_string());
                    args.push("1024".to_string());
                    args.push("--threads".to_string());
                    args.push(threads.to_string());
                } else {
                    args.push("--n-gpu-layers".to_string());
                    args.push(spec.runtime_params.ngl.to_string());
                }
                use_nvidia_gpu = true;
            }
            HardwareTarget::GpuIntel => {
                args.push("--n-gpu-layers".to_string());
                args.push(spec.runtime_params.ngl.to_string());
                let render_node = ctx
                    .hw_profile
                    .device(HardwareTarget::GpuIntel)
                    .and_then(|d| d.device_path.clone())
                    .ok_or_else(|| anyhow::anyhow!("Intel iGPU render node not detected"))?;
                devices.push(render_node);
                if let Some(gid) = parse_render_gid(&ctx.hw_profile, HardwareTarget::GpuIntel) {
                    extra_groups.push(gid);
                }
                env.push("GGML_VULKAN_DEVICE=0".to_string());
            }
            HardwareTarget::NpuIntel => bail!("llama.cpp does not support npu:intel"),
        }

        let binds = vec![
            format!("{}:/models:ro", model_dir.display()),
            format!("{}:/tmp:rw", ctx.tmp_dir.display()),
        ];

        Ok(ContainerLaunchSpec {
            name: format!("ms-inf-{}", sanitize_container_name(&spec.id)),
            role: "inference".to_string(),
            image,
            entrypoint: None, // Use image's llama-server entrypoint
            cmd: Some(args),
            env,
            working_dir: None,
            binds,
            network_mode: "bridge".to_string(),
            exposed_port: Some(8080),
            host_loopback_port: Some(ctx.host_port),
            devices,
            extra_groups,
            use_nvidia_gpu,
            memory_limit_bytes: None,
            pids_limit: Some(1024),
            volume_override_dir: ctx.vol_dir.clone(),
        })
    }

    async fn wait_ready(
        &self,
        docker: &DockerCtl,
        container_id: &str,
        endpoint: &str,
        timeout: Duration,
    ) -> Result<LoadTelemetry> {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(3))
            .build()?;
        let health_url = format!("{endpoint}/health");
        let start = Instant::now();
        let deadline = start + timeout;

        while Instant::now() < deadline {
            // Check container didn't crash/OOM before becoming healthy
            if let Ok(info) = docker.raw().inspect_container(container_id, None).await
                && let Some(state) = info.state
                && state.running == Some(false)
            {
                let code = state.exit_code.unwrap_or(-1);
                let oom = state.oom_killed.unwrap_or(false);
                bail!(
                    "inference container exited prematurely (exit_code={code}, oom_killed={oom}); inspect `msc logs --config <id>`"
                );
            }

            if let Ok(resp) = client.get(&health_url).send().await
                && resp.status().is_success()
            {
                return Ok(LoadTelemetry {
                    model_load_secs: start.elapsed().as_secs_f64(),
                    npu_compile_secs: None,
                });
            }
            tokio::time::sleep(Duration::from_millis(500)).await;
        }

        bail!(
            "llama-server did not become healthy within {}s",
            timeout.as_secs()
        )
    }
}

/// Environment of every llama-server container. Slots debug mode keeps the raw text of the
/// last generation, which GET /slots returns: the proxy saves it after a turn that ended in
/// its reasoning, whose end the server's parser never streamed. It does not change
/// generation (it also logs the tokens around a prompt-cache mismatch).
fn server_env() -> Vec<String> {
    vec![
        "TMPDIR=/tmp".to_string(),
        "HOME=/tmp".to_string(),
        "XDG_CACHE_HOME=/tmp/cache".to_string(),
        "LLAMA_SERVER_SLOTS_DEBUG=1".to_string(),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// llama-server keeps the raw text of its last generation (GET /slots) only in its slots
    /// debug mode; the proxy reads it after a turn that ended in its reasoning, whose end the
    /// server's parser never streamed. The mode does not change generation.
    #[test]
    fn server_keeps_the_raw_text_of_its_last_generation() {
        assert!(
            server_env().contains(&"LLAMA_SERVER_SLOTS_DEBUG=1".to_string()),
            "{:?}",
            server_env()
        );
    }
}
