pub mod llamacpp;

use crate::docker::{ContainerLaunchSpec, DockerCtl, WorkDirGuard, pick_free_loopback_port};
use crate::logs::RunLogWriter;
use crate::telemetry::wait_nvidia_vram_reclaimed;
use anyhow::{Context, Result, bail};
use async_trait::async_trait;
use bollard::container::LogOutput;
use futures_util::StreamExt;
use ms_core::config::MsConfig;
use ms_core::log_io::compress_file_zst;
use ms_core::types::{ArtifactFormat, ConfigRecord, HardwareProfile, HardwareTarget, LogStream};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Debug, Clone)]
pub struct LaunchContext {
    pub model_host_path: PathBuf,
    pub host_port: u16,
    pub tmp_dir: PathBuf,
    pub vol_dir: PathBuf,
    pub hw_profile: HardwareProfile,
    pub cfg: MsConfig,
}

#[derive(Debug, Clone)]
pub struct LoadTelemetry {
    pub model_load_secs: f64,
    pub npu_compile_secs: Option<f64>,
}

/// Phase 2 multi-backend abstraction seam (llama.cpp in MVP; vLLM / OpenVINO / MLX later).
#[allow(dead_code)]
#[async_trait]
pub trait BackendAdapter: Send + Sync {
    fn name(&self) -> &'static str;
    fn supported_devices(&self) -> &'static [HardwareTarget];
    fn supported_formats(&self) -> &'static [ArtifactFormat];
    fn image_for_device(&self, cfg: &MsConfig, device: HardwareTarget) -> Result<String>;
    fn build_container_spec(
        &self,
        spec: &ConfigRecord,
        ctx: &LaunchContext,
    ) -> Result<ContainerLaunchSpec>;
    async fn wait_ready(
        &self,
        docker: &DockerCtl,
        container_id: &str,
        endpoint: &str,
        timeout: Duration,
    ) -> Result<LoadTelemetry>;
}

pub fn adapter_for_backend(name: &str) -> Result<Box<dyn BackendAdapter>> {
    match name {
        "llama.cpp" => Ok(Box::new(llamacpp::LlamaCppAdapter)),
        other => bail!("unsupported inference backend '{other}' in MVP"),
    }
}

pub struct RunningInference {
    pub config_id: String,
    pub device: HardwareTarget,
    pub container_id: String,
    pub endpoint: String,
    pub load_telemetry: LoadTelemetry,
    pub log_path: PathBuf,
    log_offset: Arc<AtomicU64>,
    active_run_log: Arc<Mutex<Option<Arc<RunLogWriter>>>>,
    log_task: Option<tokio::task::JoinHandle<()>>,
    _work_guard: WorkDirGuard,
}

impl RunningInference {
    pub async fn start(
        docker: &DockerCtl,
        cfg: &MsConfig,
        hw_profile: &HardwareProfile,
        config_rec: &ConfigRecord,
        model_host_path: &Path,
    ) -> Result<Self> {
        let adapter = adapter_for_backend(&config_rec.backend)?;
        let image = adapter.image_for_device(cfg, config_rec.device)?;
        docker.ensure_image(&image, hw_profile, cfg).await?;

        let host_port = pick_free_loopback_port()?;
        let work_guard =
            WorkDirGuard::create(cfg.work_dir().join(format!("inf_{}", config_rec.id)))?;
        let tmp_dir = work_guard.path().join("tmp");
        let vol_dir = work_guard.path().join("vols");
        fs::create_dir_all(&tmp_dir)?;
        fs::create_dir_all(&vol_dir)?;

        let ctx = LaunchContext {
            model_host_path: model_host_path.to_path_buf(),
            host_port,
            tmp_dir,
            vol_dir,
            hw_profile: hw_profile.clone(),
            cfg: cfg.clone(),
        };
        let launch_spec = adapter.build_container_spec(config_rec, &ctx)?;
        let container_id = docker.create_and_start(&launch_spec).await?;

        let cfg_log_dir = cfg.configs_dir().join(&config_rec.id);
        fs::create_dir_all(&cfg_log_dir)?;
        let log_path = cfg_log_dir.join("inference.log");
        let existing_len = fs::metadata(&log_path).map(|m| m.len()).unwrap_or(0);
        let log_offset = Arc::new(AtomicU64::new(existing_len));
        let active_run_log: Arc<Mutex<Option<Arc<RunLogWriter>>>> = Arc::new(Mutex::new(None));

        let mut inf_file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&log_path)
            .with_context(|| format!("opening {}", log_path.display()))?;

        let docker_logs = docker.clone();
        let cid_logs = container_id.clone();
        let off_bg = log_offset.clone();
        let run_log_bg = active_run_log.clone();
        let max_log_bytes = cfg.max_log_bytes;
        let log_task = tokio::spawn(async move {
            let mut stream = docker_logs.follow_logs(&cid_logs);
            let mut written_this_session = 0_u64;
            let mut truncated = false;
            while let Some(Ok(output)) = stream.next().await {
                let bytes = match output {
                    LogOutput::StdOut { message } | LogOutput::StdErr { message } => message,
                    _ => continue,
                };
                let text = String::from_utf8_lossy(&bytes);
                for line in text.lines() {
                    if !truncated {
                        let line_bytes = line.len() as u64 + 1;
                        if max_log_bytes > 0 && written_this_session + line_bytes > max_log_bytes {
                            truncated = true;
                            let _ = writeln!(inf_file, "[msd] inference log truncated at cap");
                        } else if writeln!(inf_file, "{line}").is_ok() {
                            written_this_session += line_bytes;
                            off_bg.fetch_add(line_bytes, Ordering::Relaxed);
                        }
                    }
                    if let Ok(guard) = run_log_bg.lock()
                        && let Some(ref lw) = *guard
                    {
                        lw.append(LogStream::Inference, line);
                    }
                }
                let _ = inf_file.flush();
            }
        });

        let endpoint = format!("http://127.0.0.1:{host_port}");
        let t0 = Instant::now();
        match adapter
            .wait_ready(docker, &container_id, &endpoint, Duration::from_secs(600))
            .await
        {
            Ok(mut telem) => {
                if telem.model_load_secs <= 0.0 {
                    telem.model_load_secs = t0.elapsed().as_secs_f64();
                }
                Ok(Self {
                    config_id: config_rec.id.clone(),
                    device: config_rec.device,
                    container_id,
                    endpoint,
                    load_telemetry: telem,
                    log_path,
                    log_offset,
                    active_run_log,
                    log_task: Some(log_task),
                    _work_guard: work_guard,
                })
            }
            Err(e) => {
                docker.force_remove_container(&container_id).await;
                log_task.abort();
                Err(e)
            }
        }
    }

    pub fn current_log_offset(&self) -> u64 {
        self.log_offset.load(Ordering::Relaxed)
    }

    pub fn attach_run_log(&self, writer: Option<Arc<RunLogWriter>>) {
        if let Ok(mut g) = self.active_run_log.lock() {
            *g = writer;
        }
    }

    /// Verify that the warm inference container is still running and responds 2xx on `/health`.
    /// Returns `Err(reason)` if the container exited/OOM-killed, disappeared, or `/health` fails.
    pub async fn check_health(&self, docker: &DockerCtl) -> std::result::Result<(), String> {
        match docker
            .raw()
            .inspect_container(&self.container_id, None)
            .await
        {
            Ok(info) => {
                if let Some(state) = info.state
                    && state.running == Some(false)
                {
                    let code = state.exit_code.unwrap_or(-1);
                    let oom = state.oom_killed.unwrap_or(false);
                    return Err(format!(
                        "inference container exited (exit_code={code}, oom_killed={oom})"
                    ));
                }
            }
            Err(e) => {
                return Err(format!("inspect inference container failed: {e}"));
            }
        }
        probe_endpoint_health(&self.endpoint, Duration::from_secs(5)).await
    }

    pub async fn stop(mut self, docker: &DockerCtl, compress_log: bool) {
        self.attach_run_log(None);
        docker
            .stop_and_remove_container(&self.container_id, 10)
            .await;
        if let Some(t) = self.log_task.take() {
            let _ = tokio::time::timeout(Duration::from_secs(3), t).await;
        }
        if self.device == HardwareTarget::GpuNvidia {
            wait_nvidia_vram_reclaimed(Duration::from_secs(10)).await;
        }
        if compress_log && self.log_path.exists() {
            let p = self.log_path.clone();
            let _ = tokio::task::spawn_blocking(move || compress_file_zst(&p)).await;
        }
    }
}

/// Probe `GET {endpoint}/health` with a short timeout; succeeds iff the server answers 2xx.
pub async fn probe_endpoint_health(
    endpoint: &str,
    timeout: Duration,
) -> std::result::Result<(), String> {
    let client = reqwest::Client::builder()
        .timeout(timeout)
        .build()
        .map_err(|e| format!("http client: {e}"))?;
    let url = format!("{}/health", endpoint.trim_end_matches('/'));
    let resp = client
        .get(&url)
        .send()
        .await
        .map_err(|e| format!("GET /health failed: {e}"))?;
    if resp.status().is_success() {
        Ok(())
    } else {
        Err(format!(
            "GET /health returned HTTP {}",
            resp.status().as_u16()
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::Router;
    use axum::http::StatusCode;
    use axum::routing::get;
    use std::sync::atomic::{AtomicBool, Ordering};
    use tokio::net::TcpListener;

    #[tokio::test]
    async fn probe_endpoint_health_detects_healthy_unhealthy_and_dead_server() {
        let healthy = Arc::new(AtomicBool::new(true));
        let h_bg = healthy.clone();
        let app = Router::new().route(
            "/health",
            get(move || {
                let h = h_bg.clone();
                async move {
                    if h.load(Ordering::Relaxed) {
                        StatusCode::OK
                    } else {
                        StatusCode::SERVICE_UNAVAILABLE
                    }
                }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let base = format!("http://{addr}");
        assert!(
            probe_endpoint_health(&base, Duration::from_secs(2))
                .await
                .is_ok()
        );

        healthy.store(false, Ordering::Relaxed);
        let err = probe_endpoint_health(&base, Duration::from_secs(2))
            .await
            .unwrap_err();
        assert!(err.contains("503"), "expected 503 reason, got: {err}");

        server.abort();
        // Also test a guaranteed-closed port (dead container).
        let dead = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let dead_addr = dead.local_addr().unwrap();
        drop(dead);
        let err = probe_endpoint_health(&format!("http://{dead_addr}"), Duration::from_secs(2))
            .await
            .unwrap_err();
        assert!(
            err.contains("GET /health failed"),
            "expected connection error, got: {err}"
        );
    }
}
