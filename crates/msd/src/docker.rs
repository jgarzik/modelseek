use crate::hw;
use anyhow::{Context, Result};
use bollard::Docker;
use bollard::container::{
    Config as ContainerConfig, CreateContainerOptions, KillContainerOptions, ListContainersOptions,
    LogsOptions, RemoveContainerOptions, StartContainerOptions, StopContainerOptions,
    WaitContainerOptions,
};
use bollard::image::CreateImageOptions;
use bollard::network::ListNetworksOptions;
use bollard::secret::{DeviceMapping, DeviceRequest, HostConfig, PortBinding};
use futures_util::StreamExt;
use ms_core::config::MsConfig;
use ms_core::types::HardwareProfile;
use nix::unistd::{getgid, getuid};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use tracing::{info, warn};

pub const LABEL_MANAGED: &str = "modelseek.managed";
pub const LABEL_INSTANCE: &str = "modelseek.instance";
pub const LABEL_ROLE: &str = "modelseek.role";

#[derive(Debug, Clone)]
pub struct ContainerLaunchSpec {
    pub name: String,
    pub role: String,
    pub image: String,
    pub entrypoint: Option<Vec<String>>,
    pub cmd: Option<Vec<String>>,
    pub env: Vec<String>,
    pub working_dir: Option<String>,
    pub binds: Vec<String>,
    pub network_mode: String,
    pub exposed_port: Option<u16>,
    pub host_loopback_port: Option<u16>,
    pub devices: Vec<String>,
    pub extra_groups: Vec<u32>,
    pub use_nvidia_gpu: bool,
    pub memory_limit_bytes: Option<i64>,
    pub pids_limit: Option<i64>,
    /// Host scratch dir under `<data_root>/work/` used to bind-override any
    /// Dockerfile `VOLUME` declarations so Docker never spawns anonymous volumes.
    pub volume_override_dir: PathBuf,
}

#[derive(Clone)]
pub struct DockerCtl {
    docker: Docker,
    boot_id: String,
}

impl DockerCtl {
    pub fn connect(boot_id: String) -> Result<Self> {
        let docker = Docker::connect_with_socket_defaults()
            .context("connecting to /var/run/docker.sock (ensure user is in 'docker' group)")?;
        Ok(Self { docker, boot_id })
    }

    pub fn raw(&self) -> &Docker {
        &self.docker
    }

    /// Sweep any leftover containers or networks from prior crashed msd instances.
    pub async fn reap_orphans(&self) -> Result<(usize, usize)> {
        let mut filters = HashMap::new();
        filters.insert("label".to_string(), vec![format!("{LABEL_MANAGED}=true")]);
        let containers = self
            .docker
            .list_containers(Some(ListContainersOptions {
                all: true,
                filters: filters.clone(),
                ..Default::default()
            }))
            .await
            .unwrap_or_default();

        let mut reaped_containers = 0;
        for c in containers {
            if let Some(id) = c.id {
                let is_mine = c
                    .labels
                    .as_ref()
                    .and_then(|l| l.get(LABEL_INSTANCE))
                    .map(|v| v == &self.boot_id)
                    .unwrap_or(false);
                if !is_mine {
                    let _ = self.force_remove_container(&id).await;
                    reaped_containers += 1;
                }
            }
        }

        let nets = self
            .docker
            .list_networks(Some(ListNetworksOptions { filters }))
            .await
            .unwrap_or_default();
        let mut reaped_nets = 0;
        for n in nets {
            if let Some(id) = n.id {
                let is_mine = n
                    .labels
                    .as_ref()
                    .and_then(|l| l.get(LABEL_INSTANCE))
                    .map(|v| v == &self.boot_id)
                    .unwrap_or(false);
                if !is_mine {
                    let _ = self.docker.remove_network(&id).await;
                    reaped_nets += 1;
                }
            }
        }
        Ok((reaped_containers, reaped_nets))
    }

    /// Ensure an image exists locally; pull it if missing (after checking Docker root headroom).
    pub async fn ensure_image(
        &self,
        image: &str,
        hw_profile: &HardwareProfile,
        cfg: &MsConfig,
    ) -> Result<String> {
        if let Ok(inspect) = self.docker.inspect_image(image).await {
            return Ok(inspect
                .id
                .unwrap_or_else(|| image.to_string()));
        }
        hw::check_docker_root_headroom(hw_profile, cfg)?;
        info!(image, "pulling docker image");
        let mut stream = self.docker.create_image(
            Some(CreateImageOptions {
                from_image: image,
                ..Default::default()
            }),
            None,
            None,
        );
        while let Some(chunk) = stream.next().await {
            chunk.with_context(|| format!("pulling docker image '{image}'"))?;
        }
        let inspect = self
            .docker
            .inspect_image(image)
            .await
            .with_context(|| format!("inspecting pulled image '{image}'"))?;
        Ok(inspect.id.unwrap_or_else(|| image.to_string()))
    }

    /// Launch a container strictly enforcing:
    /// - `--read-only` rootfs
    /// - `--user <host_uid>:<host_gid>` (plus optional render GID)
    /// - zero Docker-managed anonymous/named volumes (auto bind-overrides image `VOLUME`s)
    /// - `modelseek.managed=true` labels
    pub async fn create_and_start(&self, spec: &ContainerLaunchSpec) -> Result<String> {
        let mut binds = spec.binds.clone();

        // Inspect image to bind-override any declared VOLUME paths into `<data_root>/work/`
        // so Docker can never silently create anonymous volumes under DockerRootDir/volumes.
        if let Ok(img) = self.docker.inspect_image(&spec.image).await
            && let Some(vols) = img.config.and_then(|c| c.volumes) {
                for (idx, vol_path) in vols.keys().enumerate() {
                    let already_bound = binds.iter().any(|b| {
                        let parts: Vec<&str> = b.split(':').collect();
                        parts.get(1).map(|p| *p == vol_path.as_str()).unwrap_or(false)
                    });
                    if !already_bound {
                        let host_dir = spec.volume_override_dir.join(format!("vol_{idx}"));
                        fs::create_dir_all(&host_dir)?;
                        binds.push(format!("{}:{}:rw", host_dir.display(), vol_path));
                    }
                }
            }

        let uid = getuid().as_raw();
        let gid = getgid().as_raw();
        let user_spec = format!("{uid}:{gid}");

        let group_add = if spec.extra_groups.is_empty() {
            None
        } else {
            Some(spec.extra_groups.iter().map(|g| g.to_string()).collect())
        };

        let devices = if spec.devices.is_empty() {
            None
        } else {
            Some(
                spec.devices
                    .iter()
                    .map(|p| DeviceMapping {
                        path_on_host: Some(p.clone()),
                        path_in_container: Some(p.clone()),
                        cgroup_permissions: Some("rwm".to_string()),
                    })
                    .collect(),
            )
        };

        let device_requests = if spec.use_nvidia_gpu {
            Some(vec![DeviceRequest {
                driver: Some("nvidia".to_string()),
                count: Some(1),
                capabilities: Some(vec![vec!["gpu".to_string()]]),
                ..Default::default()
            }])
        } else {
            None
        };

        let (exposed_ports, port_bindings) =
            match (spec.exposed_port, spec.host_loopback_port) {
                (Some(cport), Some(hport)) => {
                    let key = format!("{cport}/tcp");
                    let mut exp = HashMap::new();
                    exp.insert(key.clone(), HashMap::new());
                    let mut pb = HashMap::new();
                    pb.insert(
                        key,
                        Some(vec![PortBinding {
                            host_ip: Some("127.0.0.1".to_string()),
                            host_port: Some(hport.to_string()),
                        }]),
                    );
                    (Some(exp), Some(pb))
                }
                _ => (None, None),
            };

        let mut labels = HashMap::new();
        labels.insert(LABEL_MANAGED.to_string(), "true".to_string());
        labels.insert(LABEL_INSTANCE.to_string(), self.boot_id.clone());
        labels.insert(LABEL_ROLE.to_string(), spec.role.clone());

        let host_config = HostConfig {
            binds: Some(binds),
            readonly_rootfs: Some(true),
            network_mode: Some(spec.network_mode.clone()),
            port_bindings,
            devices,
            device_requests,
            group_add,
            memory: spec.memory_limit_bytes,
            pids_limit: spec.pids_limit,
            ..Default::default()
        };

        let config = ContainerConfig {
            image: Some(spec.image.clone()),
            user: Some(user_spec),
            entrypoint: spec.entrypoint.clone(),
            cmd: spec.cmd.clone(),
            env: Some(spec.env.clone()),
            working_dir: spec.working_dir.clone(),
            exposed_ports,
            labels: Some(labels),
            host_config: Some(host_config),
            ..Default::default()
        };

        // Ensure stale container name doesn't block creation
        let _ = self.force_remove_container(&spec.name).await;

        let created = self
            .docker
            .create_container(
                Some(CreateContainerOptions {
                    name: spec.name.as_str(),
                    platform: None,
                }),
                config,
            )
            .await
            .with_context(|| format!("creating container '{}' ({})", spec.name, spec.image))?;

        if let Err(err) = self
            .docker
            .start_container(&created.id, None::<StartContainerOptions<String>>)
            .await
        {
            let _ = self.force_remove_container(&created.id).await;
            return Err(err).with_context(|| format!("starting container '{}'", spec.name));
        }

        Ok(created.id)
    }

    pub async fn stop_and_remove_container(&self, id: &str, grace_secs: i64) {
        let _ = self
            .docker
            .stop_container(id, Some(StopContainerOptions { t: grace_secs }))
            .await;
        self.force_remove_container(id).await;
    }

    pub async fn kill_and_remove_container(&self, id: &str) {
        let _ = self
            .docker
            .kill_container(id, Some(KillContainerOptions { signal: "SIGKILL" }))
            .await;
        self.force_remove_container(id).await;
    }

    pub async fn force_remove_container(&self, id: &str) {
        let res = self
            .docker
            .remove_container(
                id,
                Some(RemoveContainerOptions {
                    force: true,
                    v: true,
                    link: false,
                }),
            )
            .await;
        if let Err(e) = res {
            // 404 is expected when cleaning up stale names
            let s = e.to_string();
            if !s.contains("404") && !s.contains("No such container") {
                warn!(container = id, error = %e, "failed to remove container");
            }
        }
    }

    pub async fn wait_exit_code(&self, id: &str) -> Result<i64> {
        let mut stream = self
            .docker
            .wait_container(id, Some(WaitContainerOptions { condition: "not-running" }));
        if let Some(item) = stream.next().await {
            match item {
                Ok(resp) => return Ok(resp.status_code),
                Err(bollard::errors::Error::DockerContainerWaitError { code, .. }) => {
                    return Ok(code);
                }
                Err(e) => return Err(e).context("waiting for container exit"),
            }
        }
        Ok(-1)
    }

    pub fn follow_logs(
        &self,
        id: &str,
    ) -> impl futures_util::Stream<Item = Result<bollard::container::LogOutput, bollard::errors::Error>>
    {
        self.docker.logs(
            id,
            Some(LogsOptions::<String> {
                follow: true,
                stdout: true,
                stderr: true,
                timestamps: false,
                ..Default::default()
            }),
        )
    }
}

/// RAII cleanup guard that deletes an ephemeral work directory on drop.
pub struct WorkDirGuard {
    pub path: PathBuf,
}

impl WorkDirGuard {
    pub fn create(path: PathBuf) -> Result<Self> {
        fs::create_dir_all(&path)
            .with_context(|| format!("creating work dir {}", path.display()))?;
        Ok(Self { path })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for WorkDirGuard {
    fn drop(&mut self) {
        if self.path.exists() {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}

/// Allocate an ephemeral free loopback TCP port on 127.0.0.1.
pub fn pick_free_loopback_port() -> Result<u16> {
    let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
    Ok(listener.local_addr()?.port())
}
