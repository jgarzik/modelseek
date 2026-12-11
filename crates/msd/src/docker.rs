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
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use tracing::{info, warn};

pub const LABEL_MANAGED: &str = "modelseek.managed";
pub const LABEL_INSTANCE: &str = "modelseek.instance";
pub const LABEL_ROLE: &str = "modelseek.role";
/// Hash of the owning daemon's data root. Separates independent msd instances (e.g. a
/// dev/validation daemon next to a live campaign) so neither reaps the other's containers.
pub const LABEL_SCOPE: &str = "modelseek.scope";

/// Stable short scope ID for a data root.
pub fn scope_for_data_root(data_root: &Path) -> String {
    let canon = fs::canonicalize(data_root).unwrap_or_else(|_| data_root.to_path_buf());
    let digest = Sha256::digest(canon.to_string_lossy().as_bytes());
    hex::encode(&digest[..8])
}

/// Whether a managed resource with `labels` is an orphan this daemon may remove: not from
/// this boot, and owned by this daemon's scope. Resources from before scope labels existed
/// carry no scope; only a daemon on the default data root (the pre-scope behavior) claims
/// those.
pub fn is_reapable_orphan(
    labels: Option<&HashMap<String, String>>,
    boot_id: &str,
    scope: &str,
    claims_unscoped: bool,
) -> bool {
    let get = |k: &str| labels.and_then(|l| l.get(k)).map(String::as_str);
    if get(LABEL_INSTANCE) == Some(boot_id) {
        return false;
    }
    match get(LABEL_SCOPE) {
        Some(s) => s == scope,
        None => claims_unscoped,
    }
}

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
    scope: String,
    claims_unscoped: bool,
}

impl DockerCtl {
    /// Connect for the daemon instance identified by `boot_id` and owning `data_root`.
    pub fn connect(boot_id: String, data_root: &Path) -> Result<Self> {
        let docker = Docker::connect_with_socket_defaults()
            .context("connecting to /var/run/docker.sock (ensure user is in 'docker' group)")?;
        let scope = scope_for_data_root(data_root);
        let claims_unscoped = scope == scope_for_data_root(&ms_core::config::default_data_root());
        Ok(Self {
            docker,
            boot_id,
            scope,
            claims_unscoped,
        })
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
            if let Some(id) = c.id
                && is_reapable_orphan(
                    c.labels.as_ref(),
                    &self.boot_id,
                    &self.scope,
                    self.claims_unscoped,
                )
            {
                let _ = self.force_remove_container(&id).await;
                reaped_containers += 1;
            }
        }

        let nets = self
            .docker
            .list_networks(Some(ListNetworksOptions { filters }))
            .await
            .unwrap_or_default();
        let mut reaped_nets = 0;
        for n in nets {
            if let Some(id) = n.id
                && is_reapable_orphan(
                    n.labels.as_ref(),
                    &self.boot_id,
                    &self.scope,
                    self.claims_unscoped,
                )
            {
                let _ = self.docker.remove_network(&id).await;
                reaped_nets += 1;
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
            return Ok(inspect.id.unwrap_or_else(|| image.to_string()));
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
            && let Some(vols) = img.config.and_then(|c| c.volumes)
        {
            for (idx, vol_path) in vols.keys().enumerate() {
                let already_bound = binds.iter().any(|b| {
                    let parts: Vec<&str> = b.split(':').collect();
                    parts
                        .get(1)
                        .map(|p| *p == vol_path.as_str())
                        .unwrap_or(false)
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

        let (exposed_ports, port_bindings) = match (spec.exposed_port, spec.host_loopback_port) {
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
        labels.insert(LABEL_SCOPE.to_string(), self.scope.clone());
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
        let mut stream = self.docker.wait_container(
            id,
            Some(WaitContainerOptions {
                condition: "not-running",
            }),
        );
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

#[cfg(test)]
mod reap_tests {
    use super::*;

    fn labels(pairs: &[(&str, &str)]) -> HashMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

    #[test]
    fn never_reaps_own_boot() {
        let l = labels(&[(LABEL_INSTANCE, "me"), (LABEL_SCOPE, "s1")]);
        assert!(!is_reapable_orphan(Some(&l), "me", "s1", true));
    }

    #[test]
    fn reaps_crashed_instance_of_same_scope() {
        let l = labels(&[(LABEL_INSTANCE, "old-boot"), (LABEL_SCOPE, "s1")]);
        assert!(is_reapable_orphan(Some(&l), "me", "s1", false));
    }

    #[test]
    fn spares_other_scopes_live_containers() {
        // A dev/validation daemon must not kill the live campaign's containers, and vice versa.
        let l = labels(&[(LABEL_INSTANCE, "live-boot"), (LABEL_SCOPE, "live")]);
        assert!(!is_reapable_orphan(Some(&l), "dev-boot", "dev", false));
        assert!(!is_reapable_orphan(Some(&l), "dev-boot", "dev", true));
    }

    #[test]
    fn unscoped_legacy_resources_only_claimed_by_default_root() {
        let l = labels(&[(LABEL_INSTANCE, "legacy-boot")]);
        assert!(is_reapable_orphan(Some(&l), "me", "default", true));
        assert!(!is_reapable_orphan(Some(&l), "me", "dev", false));
        assert!(!is_reapable_orphan(None, "me", "dev", false));
    }

    #[test]
    fn scope_is_stable_and_root_specific() {
        let a = scope_for_data_root(Path::new("/nonexistent/a"));
        assert_eq!(a, scope_for_data_root(Path::new("/nonexistent/a")));
        assert_ne!(a, scope_for_data_root(Path::new("/nonexistent/b")));
        assert_eq!(a.len(), 16);
    }
}
