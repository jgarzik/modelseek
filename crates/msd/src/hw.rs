use anyhow::{Result, bail};
use bollard::Docker;
use chrono::Utc;
use ms_core::config::{MsConfig, context_rungs, target_context_cap};
use ms_core::types::{DeviceInfo, GgufMeta, HardwareProfile, HardwareTarget};
use nix::sys::statvfs::statvfs;
use nix::unistd::Group;
use sha2::{Digest, Sha256};
use std::fs;
use std::os::unix::fs::MetadataExt;
use std::path::Path;
use std::process::Command;
use sysinfo::System;

const GIB: u64 = 1024 * 1024 * 1024;
const SCRATCH_BYTES: u64 = 1610612736; // 1.5 GiB

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Feasibility {
    Feasible {
        context_size: u32,
        estimated_bytes: u64,
        budget_bytes: u64,
    },
    Skipped {
        reason: String,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StorageBudget {
    pub min_free_bytes: u64,
    pub max_cache_bytes: u64,
}

/// Returns `(total_bytes, available_bytes)` for the filesystem hosting `path`.
pub fn fs_space_bytes(path: &Path) -> Option<(u64, u64)> {
    let target = existing_ancestor(path)?;
    let st = statvfs(target).ok()?;
    let frag = st.fragment_size() as u64;
    let total = (st.blocks() as u64).saturating_mul(frag);
    let avail = (st.blocks_available() as u64).saturating_mul(frag);
    Some((total, avail))
}

pub fn fs_free_bytes(path: &Path) -> Option<u64> {
    fs_space_bytes(path).map(|(_, avail)| avail)
}

/// Compute adaptive storage limits protecting unrelated apps from ever running out of disk:
/// - `min_free_bytes = max(cfg.min_free_disk_gb, cfg.min_free_disk_pct% of fs_total, 15 GiB)`
/// - `max_cache_bytes`: explicit `cfg.max_model_cache_gb` when `> 0`, otherwise
///   `50% of ((fs_avail + current_cache) - min_free_bytes)` with no hardcoded upper ceiling.
pub fn compute_storage_budget(
    fs_total_bytes: u64,
    fs_avail_bytes: u64,
    current_cache_bytes: u64,
    cfg: &MsConfig,
) -> StorageBudget {
    const HARD_MIN_RESERVE: u64 = 15 * GIB;

    let pct_floor = ((fs_total_bytes as u128).saturating_mul(cfg.min_free_disk_pct.min(50) as u128)
        / 100) as u64;
    let min_free_bytes = pct_floor
        .max(cfg.min_free_disk_gb.saturating_mul(GIB))
        .max(HARD_MIN_RESERVE);

    let max_cache_bytes = if cfg.max_model_cache_gb > 0 {
        cfg.max_model_cache_gb.saturating_mul(GIB)
    } else {
        let headroom = fs_avail_bytes
            .saturating_add(current_cache_bytes)
            .saturating_sub(min_free_bytes);
        headroom / 2
    };

    StorageBudget {
        min_free_bytes,
        max_cache_bytes,
    }
}

pub fn is_on_root_fs(path: &Path) -> Option<bool> {
    let root_dev = fs::metadata("/").ok()?.dev();
    let target = existing_ancestor(path)?;
    let target_dev = fs::metadata(target).ok()?.dev();
    Some(root_dev == target_dev)
}

fn existing_ancestor(mut p: &Path) -> Option<&Path> {
    loop {
        if p.exists() {
            return Some(p);
        }
        p = p.parent()?;
    }
}

/// Hard invariant from design.md §3.4: refuse to run with data_root on `/`
/// unless `allow_root_fs` is explicitly set.
pub fn enforce_non_root_data_root(cfg: &MsConfig) -> Result<()> {
    if cfg.allow_root_fs {
        return Ok(());
    }
    if is_on_root_fs(&cfg.data_root) == Some(true) {
        bail!(
            "data_root '{}' resolves to the root filesystem '/'. \
             Move data_root onto a larger partition (e.g. ~/.local/share/modelseek on /home) \
             or pass --allow-root-fs to override.",
            cfg.data_root.display()
        );
    }
    Ok(())
}

/// Verify DockerRootDir has >= `cfg.min_docker_free_gb` GiB free before image pulls/builds.
pub fn check_docker_root_headroom(profile: &HardwareProfile, cfg: &MsConfig) -> Result<()> {
    if let Some(free) = profile.docker_root_free_bytes {
        let min_bytes = cfg.min_docker_free_gb * GIB;
        if free < min_bytes {
            bail!(
                "Docker root '{}' has only {:.2} GiB free (minimum required: {} GiB). \
                 Run `sudo ./scripts/relocate-docker-to-home.sh` to move Docker onto /home.",
                profile
                    .docker_root_dir
                    .as_deref()
                    .unwrap_or("/var/lib/docker"),
                free as f64 / GIB as f64,
                cfg.min_docker_free_gb
            );
        }
    }
    Ok(())
}

pub async fn probe_host(cfg: &MsConfig) -> Result<(HardwareProfile, Vec<String>)> {
    let mut warnings = Vec::new();
    let mut sys = System::new_all();
    sys.refresh_memory();
    sys.refresh_cpu_all();

    let hostname = System::host_name().unwrap_or_else(|| "localhost".to_string());
    let cpu_model = read_cpu_model().unwrap_or_else(|| {
        sys.cpus()
            .first()
            .map(|c| c.brand().trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "Unknown CPU".to_string())
    });
    let cpu_cores = sys.cpus().len().max(1) as u32;
    let ram_bytes = read_memtotal_bytes().unwrap_or_else(|| sys.total_memory());

    let rapl_readable = fs::File::open("/sys/class/powercap/intel-rapl:0/energy_uj").is_ok();
    if !rapl_readable && Path::new("/sys/class/powercap/intel-rapl:0/energy_uj").exists() {
        warnings.push(
            "Intel RAPL energy_uj is not readable without root; CPU energy_wh telemetry will be NULL (non-fatal).".to_string(),
        );
    }

    let render_gid = Group::from_name("render")
        .ok()
        .flatten()
        .map(|g| g.gid.as_raw());

    let (docker_root_dir, docker_has_nvidia) = probe_docker_info().await;
    let docker_root_free_bytes = docker_root_dir
        .as_deref()
        .and_then(|p| fs_free_bytes(Path::new(p)));
    let docker_root_on_root_fs = docker_root_dir
        .as_deref()
        .and_then(|p| is_on_root_fs(Path::new(p)))
        .unwrap_or(false);
    let data_root_free_bytes = fs_free_bytes(&cfg.data_root);

    if docker_root_on_root_fs {
        let free_gib = docker_root_free_bytes.unwrap_or(0) as f64 / GIB as f64;
        if free_gib < 20.0 {
            warnings.push(format!(
                "DockerRootDir '{}' is on '/' with only {:.1} GiB free. Run `sudo ./scripts/relocate-docker-to-home.sh` to move Docker onto /home.",
                docker_root_dir.as_deref().unwrap_or("/var/lib/docker"),
                free_gib
            ));
        }
    }

    let mut devices = Vec::new();

    // 1. CPU (always available)
    devices.push(DeviceInfo {
        target: HardwareTarget::Cpu,
        name: format!("{cpu_model} ({cpu_cores}c)"),
        memory_bytes: ram_bytes,
        available: true,
        backends: vec!["llama.cpp".to_string()],
        device_path: None,
        render_gid: None,
        driver_version: None,
        note: None,
    });

    // 2. NVIDIA dGPU
    if let Some((gpu_name, vram_bytes, driver)) = probe_nvidia() {
        let available = docker_has_nvidia;
        let note = if available {
            None
        } else {
            Some("Docker 'nvidia' runtime not detected".to_string())
        };
        devices.push(DeviceInfo {
            target: HardwareTarget::GpuNvidia,
            name: gpu_name,
            memory_bytes: vram_bytes,
            available,
            backends: if available {
                vec!["llama.cpp".to_string()]
            } else {
                vec![]
            },
            device_path: None,
            render_gid: None,
            driver_version: Some(driver),
            note,
        });
    }

    // 3. Intel iGPU via /dev/dri/renderD* (PCI vendor 0x8086)
    if let Some((render_path, pci_id)) = probe_intel_drm() {
        devices.push(DeviceInfo {
            target: HardwareTarget::GpuIntel,
            name: format!("Intel Integrated Graphics ({pci_id})"),
            memory_bytes: ram_bytes,
            available: true,
            backends: vec!["llama.cpp".to_string()],
            device_path: Some(render_path),
            render_gid,
            driver_version: None,
            note: Some("Unified host RAM via Vulkan".to_string()),
        });
    }

    // 4. Intel NPU via /dev/accel/accel0 (Phase 2a: OpenVINO)
    if Path::new("/dev/accel/accel0").exists() {
        devices.push(DeviceInfo {
            target: HardwareTarget::NpuIntel,
            name: "Intel NPU (/dev/accel/accel0)".to_string(),
            memory_bytes: ram_bytes,
            available: false,
            backends: vec![],
            device_path: Some("/dev/accel/accel0".to_string()),
            render_gid,
            driver_version: None,
            note: Some("phase 2: openvino".to_string()),
        });
    }

    let id = compute_hw_profile_id(&cpu_model, cpu_cores, ram_bytes, &devices);
    let profile = HardwareProfile {
        id,
        hostname,
        detected_at: Utc::now().to_rfc3339(),
        cpu_model,
        cpu_cores,
        ram_bytes,
        rapl_readable,
        docker_root_dir,
        docker_root_free_bytes,
        docker_root_on_root_fs,
        data_root_free_bytes,
        devices,
    };

    Ok((profile, warnings))
}

fn compute_hw_profile_id(
    cpu_model: &str,
    cpu_cores: u32,
    ram_bytes: u64,
    devices: &[DeviceInfo],
) -> String {
    let mut h = Sha256::new();
    h.update(cpu_model.as_bytes());
    h.update(cpu_cores.to_le_bytes());
    h.update((ram_bytes / GIB).to_le_bytes());
    for d in devices {
        h.update(d.target.as_str().as_bytes());
        h.update(d.name.as_bytes());
        h.update((d.memory_bytes / (1024 * 1024)).to_le_bytes());
        if let Some(ref drv) = d.driver_version {
            h.update(drv.as_bytes());
        }
    }
    hex::encode(h.finalize())[..16].to_string()
}

fn read_cpu_model() -> Option<String> {
    let raw = fs::read_to_string("/proc/cpuinfo").ok()?;
    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("model name")
            && let Some((_, val)) = rest.split_once(':')
        {
            let s = val.trim();
            if !s.is_empty() {
                return Some(s.to_string());
            }
        }
    }
    None
}

fn read_memtotal_bytes() -> Option<u64> {
    let raw = fs::read_to_string("/proc/meminfo").ok()?;
    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb * 1024);
        }
    }
    None
}

async fn probe_docker_info() -> (Option<String>, bool) {
    let Ok(docker) = Docker::connect_with_socket_defaults() else {
        return (None, false);
    };
    let Ok(info) = docker.info().await else {
        return (None, false);
    };
    let root = info.docker_root_dir;
    let has_nvidia = info
        .runtimes
        .map(|r| r.contains_key("nvidia"))
        .unwrap_or(false);
    (root, has_nvidia)
}

fn probe_nvidia() -> Option<(String, u64, String)> {
    if let Ok(nvml) = nvml_wrapper::Nvml::init()
        && let Ok(dev) = nvml.device_by_index(0)
    {
        let name = dev.name().unwrap_or_else(|_| "NVIDIA GPU".to_string());
        let mem = dev.memory_info().map(|m| m.total).unwrap_or(0);
        let drv = nvml
            .sys_driver_version()
            .unwrap_or_else(|_| "unknown".to_string());
        if mem > 0 {
            return Some((name, mem, drv));
        }
    }
    // Fallback to nvidia-smi CLI
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let line = String::from_utf8_lossy(&out.stdout)
        .lines()
        .next()?
        .trim()
        .to_string();
    let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
    if parts.len() >= 3 {
        let name = parts[0].to_string();
        let mib: u64 = parts[1].parse().ok()?;
        let drv = parts[2].to_string();
        return Some((name, mib * 1024 * 1024, drv));
    }
    None
}

fn probe_intel_drm() -> Option<(String, String)> {
    let entries = fs::read_dir("/sys/class/drm").ok()?;
    let mut nodes: Vec<String> = entries
        .flatten()
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|n| n.starts_with("renderD"))
        .collect();
    nodes.sort();
    for node in nodes {
        let vendor_path = format!("/sys/class/drm/{node}/device/vendor");
        let vendor = fs::read_to_string(&vendor_path).ok()?;
        if vendor.trim().eq_ignore_ascii_case("0x8086") {
            let dev_id = fs::read_to_string(format!("/sys/class/drm/{node}/device/device"))
                .map(|s| s.trim().to_string())
                .unwrap_or_else(|_| "0x8086".to_string());
            let dev_path = format!("/dev/dri/{node}");
            if Path::new(&dev_path).exists() {
                return Some((dev_path, dev_id));
            }
        }
    }
    None
}

pub fn bytes_per_kv_elem(kv_cache_type: &str) -> f64 {
    match kv_cache_type.to_ascii_lowercase().as_str() {
        "f32" => 4.0,
        "f16" | "bf16" => 2.0,
        "q8_0" => 1.0625,
        "q5_0" | "q5_1" => 0.6875,
        "q4_0" | "q4_1" => 0.5625,
        _ => 2.0,
    }
}

pub fn estimate_memory_bytes(
    artifact_size_bytes: u64,
    gguf_meta: Option<&GgufMeta>,
    context_size: u32,
    kv_cache_type: &str,
) -> u64 {
    let mem_weights = (artifact_size_bytes as f64 * 1.05) as u64;
    let n_layers = gguf_meta
        .and_then(|m| m.kv_layers.or(m.n_layers))
        .unwrap_or(48) as f64;
    let bpe = bytes_per_kv_elem(kv_cache_type);
    let kv_elems_per_tok_per_layer = if let Some(latent) = gguf_meta.and_then(|m| m.kv_latent_dim) {
        latent as f64
    } else {
        let n_kv_heads = gguf_meta.and_then(|m| m.n_kv_heads).unwrap_or(8) as f64;
        let head_dim = gguf_meta.and_then(|m| m.head_dim).unwrap_or(128) as f64;
        2.0 * n_kv_heads * head_dim
    };
    let mem_kv = (n_layers * kv_elems_per_tok_per_layer * (context_size as f64) * bpe) as u64;
    mem_weights
        .saturating_add(mem_kv)
        .saturating_add(SCRATCH_BYTES)
}

/// Stage 0 hybrid GPU+CPU auto-fit feasibility (`llama-server --fit on`) for models
/// whose weights exceed discrete GPU VRAM alone but fit across VRAM + host RAM.
pub fn evaluate_hybrid_feasibility(
    profile: &HardwareProfile,
    target: HardwareTarget,
    artifact_size_bytes: u64,
    gguf_meta: Option<&GgufMeta>,
    explicit_ctx: Option<u32>,
    cfg: &MsConfig,
    kv_cache_type: &str,
) -> Feasibility {
    if target != HardwareTarget::GpuNvidia {
        return Feasibility::Skipped {
            reason: "skipped:hybrid_unsupported_target".to_string(),
        };
    }
    let Some(dev) = profile.device(target) else {
        return Feasibility::Skipped {
            reason: "skipped:device_not_present".to_string(),
        };
    };
    if !dev.available || !dev.backends.iter().any(|b| b == "llama.cpp") {
        return Feasibility::Skipped {
            reason: "skipped:unsupported_backend_device".to_string(),
        };
    }

    // Combined VRAM + host RAM budget leaving OS/sandbox/build headroom.
    let budget_bytes =
        ((dev.memory_bytes as f64 * 0.85) + (profile.ram_bytes as f64 * 0.80)) as u64;
    evaluate_with_budget(
        budget_bytes,
        "skipped:hybrid_oom",
        artifact_size_bytes,
        gguf_meta,
        explicit_ctx,
        cfg,
        kv_cache_type,
    )
}

fn evaluate_with_budget(
    budget_bytes: u64,
    oom_reason: &str,
    artifact_size_bytes: u64,
    gguf_meta: Option<&GgufMeta>,
    explicit_ctx: Option<u32>,
    cfg: &MsConfig,
    kv_cache_type: &str,
) -> Feasibility {
    let model_max_ctx = gguf_meta.and_then(|m| m.context_length);

    if let Some(fixed_ctx) = explicit_ctx {
        let clamped = model_max_ctx.map_or(fixed_ctx, |m| fixed_ctx.min(m));
        let est = estimate_memory_bytes(artifact_size_bytes, gguf_meta, clamped, kv_cache_type);
        return if est <= budget_bytes {
            Feasibility::Feasible {
                context_size: clamped,
                estimated_bytes: est,
                budget_bytes,
            }
        } else {
            Feasibility::Skipped {
                reason: format!(
                    "{oom_reason} (est {:.1} GiB > budget {:.1} GiB at ctx={clamped})",
                    est as f64 / GIB as f64,
                    budget_bytes as f64 / GIB as f64
                ),
            }
        };
    }

    let target_cap = target_context_cap(cfg.default_ctx, model_max_ctx);
    let candidates: Vec<u32> = if cfg.ctx_auto_fit {
        context_rungs(target_cap, cfg.min_ctx)
    } else {
        vec![target_cap]
    };

    let mut smallest_est = u64::MAX;
    for ctx in candidates {
        let est = estimate_memory_bytes(artifact_size_bytes, gguf_meta, ctx, kv_cache_type);
        smallest_est = smallest_est.min(est);
        if est <= budget_bytes {
            return Feasibility::Feasible {
                context_size: ctx,
                estimated_bytes: est,
                budget_bytes,
            };
        }
    }

    Feasibility::Skipped {
        reason: format!(
            "{oom_reason} (min est {:.1} GiB > budget {:.1} GiB)",
            smallest_est as f64 / GIB as f64,
            budget_bytes as f64 / GIB as f64
        ),
    }
}

/// Stage 0 static feasibility check + automatic maximum context-window selection.
pub fn evaluate_feasibility(
    profile: &HardwareProfile,
    target: HardwareTarget,
    artifact_size_bytes: u64,
    gguf_meta: Option<&GgufMeta>,
    explicit_ctx: Option<u32>,
    cfg: &MsConfig,
    kv_cache_type: &str,
) -> Feasibility {
    let Some(dev) = profile.device(target) else {
        return Feasibility::Skipped {
            reason: "skipped:device_not_present".to_string(),
        };
    };
    if !dev.available || !dev.backends.iter().any(|b| b == "llama.cpp") {
        return Feasibility::Skipped {
            reason: "skipped:unsupported_backend_device".to_string(),
        };
    }

    let (budget_bytes, oom_reason) = match target {
        HardwareTarget::GpuNvidia => ((dev.memory_bytes as f64 * 0.92) as u64, "skipped:vram_oom"),
        HardwareTarget::Cpu | HardwareTarget::GpuIntel => {
            ((profile.ram_bytes as f64 * 0.80) as u64, "skipped:ram_oom")
        }
        HardwareTarget::NpuIntel => {
            return Feasibility::Skipped {
                reason: "skipped:unsupported_backend_device".to_string(),
            };
        }
    };

    evaluate_with_budget(
        budget_bytes,
        oom_reason,
        artifact_size_bytes,
        gguf_meta,
        explicit_ctx,
        cfg,
        kv_cache_type,
    )
}

pub fn recommended_cpu_threads(cpu_cores: u32) -> u32 {
    // Leave headroom for OS, OpenCode sandbox, and telemetry proxy on P+E CPUs
    if cpu_cores >= 16 {
        (cpu_cores * 2 / 3).max(8)
    } else {
        (cpu_cores.saturating_sub(2)).max(1)
    }
}

pub fn parse_render_gid(profile: &HardwareProfile, target: HardwareTarget) -> Option<u32> {
    profile.device(target).and_then(|d| d.render_gid)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// 24 cores, 64 GiB RAM, a 32 GiB NVIDIA GPU, an Intel iGPU.
    pub(crate) fn reference_profile() -> HardwareProfile {
        HardwareProfile {
            id: "ref".into(),
            hostname: "workstation".into(),
            detected_at: "2026-11-30T00:00:00Z".into(),
            cpu_model: "Generic 24-Core x86_64 CPU".into(),
            cpu_cores: 24,
            ram_bytes: 64 * GIB,
            rapl_readable: false,
            docker_root_dir: Some("/var/lib/docker".into()),
            docker_root_free_bytes: Some(500 * GIB),
            docker_root_on_root_fs: false,
            data_root_free_bytes: Some(500 * GIB),
            devices: vec![
                DeviceInfo {
                    target: HardwareTarget::Cpu,
                    name: "x86_64 CPU".into(),
                    memory_bytes: 64 * GIB,
                    available: true,
                    backends: vec!["llama.cpp".into()],
                    device_path: None,
                    render_gid: None,
                    driver_version: None,
                    note: None,
                },
                DeviceInfo {
                    target: HardwareTarget::GpuNvidia,
                    name: "Discrete NVIDIA GPU (32 GiB)".into(),
                    memory_bytes: 32 * GIB,
                    available: true,
                    backends: vec!["llama.cpp".into()],
                    device_path: None,
                    render_gid: None,
                    driver_version: Some("570.00".into()),
                    note: None,
                },
                DeviceInfo {
                    target: HardwareTarget::GpuIntel,
                    name: "Integrated Intel GPU".into(),
                    memory_bytes: 64 * GIB,
                    available: true,
                    backends: vec!["llama.cpp".into()],
                    device_path: Some("/dev/dri/renderD128".into()),
                    render_gid: Some(109),
                    driver_version: None,
                    note: None,
                },
                DeviceInfo {
                    target: HardwareTarget::NpuIntel,
                    name: "Integrated Intel NPU".into(),
                    memory_bytes: 64 * GIB,
                    available: false,
                    backends: vec![],
                    device_path: Some("/dev/accel/accel0".into()),
                    render_gid: Some(109),
                    driver_version: None,
                    note: Some("phase 2: openvino".into()),
                },
            ],
        }
    }

    #[test]
    fn qwen3_coder_30b_feasibility_and_max_context() {
        let profile = reference_profile();
        let cfg = MsConfig::default();
        // Qwen3-Coder-30B-A3B: 48 layers, 4 KV heads, 128 head_dim, 262144 max ctx
        let meta = GgufMeta {
            architecture: Some("qwen3moe".into()),
            n_layers: Some(48),
            kv_layers: None,
            n_kv_heads: Some(4),
            head_dim: Some(128),
            kv_latent_dim: None,
            context_length: Some(262_144),
            chat_template_hash: None,
            sampling: None,
        };

        // Q4_K_M (~18.0 GB) fits a 32 GiB NVIDIA GPU at full 256K context with q8_0 KV
        let f_q4_nv = evaluate_feasibility(
            &profile,
            HardwareTarget::GpuNvidia,
            18_000_000_000,
            Some(&meta),
            None,
            &cfg,
            "q8_0",
        );
        assert!(
            matches!(
                f_q4_nv,
                Feasibility::Feasible {
                    context_size: 131_072..=262_144,
                    ..
                }
            ),
            "expected >=128K fit on 32 GiB GPU, got {f_q4_nv:?}"
        );

        // Q8_0 (~32.48 GB) exceeds 32 GiB GPU VRAM -> skipped:vram_oom
        let f_q8_nv = evaluate_feasibility(
            &profile,
            HardwareTarget::GpuNvidia,
            32_480_000_000,
            Some(&meta),
            None,
            &cfg,
            "q8_0",
        );
        assert!(
            matches!(f_q8_nv, Feasibility::Skipped { ref reason } if reason.starts_with("skipped:vram_oom"))
        );

        // Q8_0 fits on CPU & Intel iGPU (64 GiB RAM) at 256K
        let f_q8_cpu = evaluate_feasibility(
            &profile,
            HardwareTarget::Cpu,
            32_480_000_000,
            Some(&meta),
            None,
            &cfg,
            "q8_0",
        );
        assert!(matches!(
            f_q8_cpu,
            Feasibility::Feasible {
                context_size: 262_144,
                ..
            }
        ));

        // NPU is skipped in MVP
        let f_npu = evaluate_feasibility(
            &profile,
            HardwareTarget::NpuIntel,
            18_000_000_000,
            Some(&meta),
            None,
            &cfg,
            "q8_0",
        );
        assert!(
            matches!(f_npu, Feasibility::Skipped { ref reason } if reason == "skipped:unsupported_backend_device")
        );
    }

    #[test]
    fn hybrid_attention_mla_and_hybrid_offload_feasibility() {
        let profile = reference_profile();
        let cfg = MsConfig::default();

        // Hybrid linear+full attention (40 total layers, 10 full-attention KV layers):
        // 23.6 GiB weights fit 32 GiB GPU at full 256K context!
        let hybrid_meta = GgufMeta {
            architecture: Some("qwen3_5_moe_text".into()),
            n_layers: Some(40),
            kv_layers: Some(10),
            n_kv_heads: Some(2),
            head_dim: Some(256),
            kv_latent_dim: None,
            context_length: Some(262_144),
            chat_template_hash: None,
            sampling: None,
        };
        let f_hybrid_attn = evaluate_feasibility(
            &profile,
            HardwareTarget::GpuNvidia,
            (23.6 * GIB as f64) as u64,
            Some(&hybrid_meta),
            None,
            &cfg,
            "q8_0",
        );
        assert!(
            matches!(
                f_hybrid_attn,
                Feasibility::Feasible {
                    context_size: 262_144,
                    ..
                }
            ),
            "expected 256K full-GPU fit for hybrid-attention model, got {f_hybrid_attn:?}"
        );

        // MLA model (47 layers, kv_latent_dim=576): 24.4 GiB weights fit 32 GiB GPU at >= 64K
        let mla_meta = GgufMeta {
            architecture: Some("glm4_moe_lite".into()),
            n_layers: Some(47),
            kv_layers: None,
            n_kv_heads: Some(20),
            head_dim: Some(102),
            kv_latent_dim: Some(576),
            context_length: Some(202_752),
            chat_template_hash: None,
            sampling: None,
        };
        let f_mla = evaluate_feasibility(
            &profile,
            HardwareTarget::GpuNvidia,
            (24.4 * GIB as f64) as u64,
            Some(&mla_meta),
            None,
            &cfg,
            "q8_0",
        );
        assert!(
            matches!(f_mla, Feasibility::Feasible { context_size, .. } if context_size >= 65_536),
            "expected >=64K full-GPU fit for MLA model, got {f_mla:?}"
        );

        // Large 57 GiB MoE model fails full VRAM, passes hybrid GPU+CPU offload at 128K
        let f_full = evaluate_feasibility(
            &profile,
            HardwareTarget::GpuNvidia,
            (57.2 * GIB as f64) as u64,
            Some(&hybrid_meta),
            None,
            &cfg,
            "q8_0",
        );
        assert!(matches!(f_full, Feasibility::Skipped { .. }));

        let f_hyb = evaluate_hybrid_feasibility(
            &profile,
            HardwareTarget::GpuNvidia,
            (57.2 * GIB as f64) as u64,
            Some(&hybrid_meta),
            None,
            &cfg,
            "q8_0",
        );
        assert!(
            matches!(
                f_hyb,
                Feasibility::Feasible {
                    context_size: 262_144,
                    ..
                }
            ),
            "expected 256K hybrid offload fit, got {f_hyb:?}"
        );
    }

    #[test]
    fn adaptive_storage_budget_protects_disk_headroom() {
        let mut cfg = MsConfig::default();
        // Large 1 TiB drive with 780 GiB free, 20 GiB cached -> 10% floor (~102.4 GiB),
        // auto cache = 50% of (780 + 20 - 102.4) GiB with no arbitrary 200 GiB cap.
        let b_large = compute_storage_budget(1024 * GIB, 780 * GIB, 20 * GIB, &cfg);
        let expected_floor = (1024 * GIB * 10) / 100;
        assert_eq!(b_large.min_free_bytes, expected_floor);
        assert_eq!(b_large.max_cache_bytes, (800 * GIB - expected_floor) / 2);
        assert!(
            b_large.max_cache_bytes > 300 * GIB,
            "1 TiB drive with 780 GiB free should scale past 200 GiB, got {}",
            b_large.max_cache_bytes
        );

        // Tight 200 GiB drive with 50 GiB free, 0 GiB cached -> 20 GiB floor, auto cache = 50% of 30 GiB = 15 GiB
        let b_tight = compute_storage_budget(200 * GIB, 50 * GIB, 0, &cfg);
        assert_eq!(b_tight.min_free_bytes, 20 * GIB);
        assert_eq!(b_tight.max_cache_bytes, 15 * GIB);

        // Free space already dipped below reserve (10 GiB free < 20 GiB reserve) with 30 GiB cached:
        // true headroom above floor if cache were empty is (10 + 30) - 20 = 20 GiB -> 10 GiB budget.
        let b_below_floor = compute_storage_budget(200 * GIB, 10 * GIB, 30 * GIB, &cfg);
        assert_eq!(b_below_floor.min_free_bytes, 20 * GIB);
        assert_eq!(b_below_floor.max_cache_bytes, 10 * GIB);

        // Hard 15 GiB floor even if user misconfigures min_free_disk_gb = 0, min_free_disk_pct = 0
        cfg.min_free_disk_gb = 0;
        cfg.min_free_disk_pct = 0;
        let b_floor = compute_storage_budget(100 * GIB, 40 * GIB, 0, &cfg);
        assert_eq!(b_floor.min_free_bytes, 15 * GIB);

        // Explicit max_model_cache_gb override respected
        cfg.max_model_cache_gb = 90;
        let b_explicit = compute_storage_budget(1024 * GIB, 780 * GIB, 0, &cfg);
        assert_eq!(b_explicit.max_cache_bytes, 90 * GIB);
    }

    #[test]
    fn one_million_context_model_is_not_capped_at_256k() {
        // Repro: Qwen4-35B-A3B-Uncensored Q8_0 (~55.9 GiB, 11 KV layers, 2 KV heads, 256 head_dim,
        // 1M native context) fits 32 GiB VRAM + 62 GiB RAM hybrid budget at full 1M context,
        // but a hardcoded 256K default_ctx/CTX_LADDER capped it at 262_144.
        let profile = HardwareProfile {
            id: "hw-rum".into(),
            hostname: "rum".into(),
            detected_at: "2026-12-13T00:00:00Z".into(),
            cpu_model: "Ultra 9".into(),
            cpu_cores: 24,
            ram_bytes: (62.2 * GIB as f64) as u64,
            rapl_readable: false,
            docker_root_dir: None,
            docker_root_free_bytes: None,
            docker_root_on_root_fs: false,
            data_root_free_bytes: Some(500 * GIB),
            devices: vec![DeviceInfo {
                target: HardwareTarget::GpuNvidia,
                name: "RTX 5090".into(),
                memory_bytes: (31.8 * GIB as f64) as u64,
                driver_version: Some("570".into()),
                device_path: None,
                render_gid: None,
                available: true,
                backends: vec!["llama.cpp".into()],
                note: None,
            }],
        };
        let cfg = MsConfig::default();
        let qwen4_meta = GgufMeta {
            architecture: Some("qwen4exp".into()),
            n_layers: Some(41),
            kv_layers: Some(11),
            n_kv_heads: Some(2),
            head_dim: Some(256),
            kv_latent_dim: None,
            context_length: Some(1_048_576),
            chat_template_hash: None,
            sampling: None,
        };
        let f_1m = evaluate_hybrid_feasibility(
            &profile,
            HardwareTarget::GpuNvidia,
            59_993_231_840, // Qwen4-35B-A3B-Uncensored Q8_0
            Some(&qwen4_meta),
            None,
            &cfg,
            "q8_0",
        );
        assert!(
            matches!(
                f_1m,
                Feasibility::Feasible {
                    context_size: 1_048_576,
                    ..
                }
            ),
            "expected full 1M native context fit, got {f_1m:?}"
        );

        // Even larger native context (4M) must step down smoothly to whatever fits in memory
        // rather than hitting a hardcoded ceiling.
        let mut meta_4m = qwen4_meta;
        meta_4m.context_length = Some(4_194_304);
        let f_4m = evaluate_hybrid_feasibility(
            &profile,
            HardwareTarget::GpuNvidia,
            59_993_231_840,
            Some(&meta_4m),
            None,
            &cfg,
            "q8_0",
        );
        assert!(
            matches!(
                f_4m,
                Feasibility::Feasible { context_size, .. } if context_size >= 1_048_576
            ),
            "expected >=1M fit for 4M-native model, got {f_4m:?}"
        );
    }
}
