use bollard::Docker;
use bollard::container::StatsOptions;
use futures_util::StreamExt;
use std::fs;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const GIB: f64 = (1024 * 1024 * 1024) as f64;

#[derive(Debug, Clone, Default)]
pub struct TelemetrySummary {
    pub peak_ram_gib: Option<f64>,
    pub peak_vram_gib: Option<f64>,
    pub peak_inf_rss_gib: Option<f64>,
    pub swap_delta_bytes: i64,
    pub energy_wh: Option<f64>,
}

pub struct TelemetrySamplerHandle {
    stop: Arc<AtomicBool>,
    join: Option<tokio::task::JoinHandle<TelemetrySummary>>,
}

impl TelemetrySamplerHandle {
    pub fn start(
        docker: Option<Docker>,
        inference_container_id: Option<String>,
    ) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = stop.clone();

        let join = tokio::spawn(async move {
            let start_mem = read_proc_meminfo();
            let start_swap_used = start_mem.map(|(_, s)| s).unwrap_or(0);
            let start_rapl_uj = read_rapl_energy_uj();
            let rapl_max_uj = read_rapl_max_uj().unwrap_or(u64::MAX);

            let nvml = nvml_wrapper::Nvml::init().ok();

            let mut peak_ram: Option<f64> = start_mem.map(|(used, _)| used as f64 / GIB);
            let mut peak_vram: Option<f64> = None;
            let mut peak_inf_rss: Option<f64> = None;
            let mut last_swap_used = start_swap_used;
            let mut gpu_energy_wh = 0.0_f64;
            let mut has_gpu_energy = false;
            let mut last_tick = Instant::now();

            let mut interval = tokio::time::interval(Duration::from_secs(1));
            loop {
                interval.tick().await;
                let dt_hours = last_tick.elapsed().as_secs_f64() / 3600.0;
                last_tick = Instant::now();

                if let Some((used_ram, used_swap)) = read_proc_meminfo() {
                    let gib = used_ram as f64 / GIB;
                    peak_ram = Some(peak_ram.map_or(gib, |cur| cur.max(gib)));
                    last_swap_used = used_swap;
                }

                if let Some(ref nv) = nvml
                    && let Ok(dev) = nv.device_by_index(0) {
                        if let Ok(mem) = dev.memory_info() {
                            let vgib = mem.used as f64 / GIB;
                            peak_vram = Some(peak_vram.map_or(vgib, |cur| cur.max(vgib)));
                        }
                        if let Ok(mw) = dev.power_usage() {
                            gpu_energy_wh += (mw as f64 / 1000.0) * dt_hours;
                            has_gpu_energy = true;
                        }
                    }

                if let (Some(d), Some(cid)) = (&docker, &inference_container_id)
                    && let Some(rss_bytes) = sample_container_rss(d, cid).await {
                        let rgib = rss_bytes as f64 / GIB;
                        peak_inf_rss = Some(peak_inf_rss.map_or(rgib, |cur| cur.max(rgib)));
                    }

                if stop_bg.load(Ordering::Relaxed) {
                    break;
                }
            }

            let mut total_energy_wh: Option<f64> = if has_gpu_energy {
                Some(gpu_energy_wh)
            } else {
                None
            };

            if let (Some(start_uj), Some(end_uj)) = (start_rapl_uj, read_rapl_energy_uj()) {
                let delta_uj = if end_uj >= start_uj {
                    end_uj - start_uj
                } else {
                    rapl_max_uj.saturating_sub(start_uj).saturating_add(end_uj)
                };
                let cpu_wh = (delta_uj as f64) / 3_600_000_000.0;
                total_energy_wh = Some(total_energy_wh.unwrap_or(0.0) + cpu_wh);
            }

            TelemetrySummary {
                peak_ram_gib: peak_ram,
                peak_vram_gib: peak_vram,
                peak_inf_rss_gib: peak_inf_rss,
                swap_delta_bytes: (last_swap_used as i64) - (start_swap_used as i64),
                energy_wh: total_energy_wh,
            }
        });

        Self {
            stop,
            join: Some(join),
        }
    }

    pub async fn stop(mut self) -> TelemetrySummary {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(j) = self.join.take() {
            return j.await.unwrap_or_default();
        }
        TelemetrySummary::default()
    }
}

impl Drop for TelemetrySamplerHandle {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

async fn sample_container_rss(docker: &Docker, cid: &str) -> Option<u64> {
    let mut stream = docker.stats(
        cid,
        Some(StatsOptions {
            stream: false,
            one_shot: true,
        }),
    );
    let stats = stream.next().await?.ok()?;
    stats.memory_stats.usage
}

/// Returns `(used_ram_bytes, used_swap_bytes)` from `/proc/meminfo`.
fn read_proc_meminfo() -> Option<(u64, u64)> {
    let raw = fs::read_to_string("/proc/meminfo").ok()?;
    let mut mem_total = 0_u64;
    let mut mem_avail = 0_u64;
    let mut swap_total = 0_u64;
    let mut swap_free = 0_u64;
    for line in raw.lines() {
        let mut parts = line.split_whitespace();
        let key = parts.next().unwrap_or("");
        let val_kb: u64 = parts.next().and_then(|v| v.parse().ok()).unwrap_or(0);
        match key {
            "MemTotal:" => mem_total = val_kb * 1024,
            "MemAvailable:" => mem_avail = val_kb * 1024,
            "SwapTotal:" => swap_total = val_kb * 1024,
            "SwapFree:" => swap_free = val_kb * 1024,
            _ => {}
        }
    }
    if mem_total == 0 {
        return None;
    }
    Some((
        mem_total.saturating_sub(mem_avail),
        swap_total.saturating_sub(swap_free),
    ))
}

fn read_rapl_energy_uj() -> Option<u64> {
    fs::read_to_string("/sys/class/powercap/intel-rapl:0/energy_uj")
        .ok()?
        .trim()
        .parse()
        .ok()
}

fn read_rapl_max_uj() -> Option<u64> {
    fs::read_to_string("/sys/class/powercap/intel-rapl:0/max_energy_range_uj")
        .ok()?
        .trim()
        .parse()
        .ok()
}

/// Wait until NVIDIA VRAM used drops near baseline (or timeout) after tearing down an inference container.
pub async fn wait_nvidia_vram_reclaimed(timeout: Duration) {
    let Ok(nvml) = nvml_wrapper::Nvml::init() else {
        return;
    };
    let baseline = nvml
        .device_by_index(0)
        .and_then(|d| d.memory_info())
        .map(|m| m.used)
        .unwrap_or(0);
    // If already <= 2 GiB used (desktop/driver overhead), return immediately
    if baseline <= 2 * 1024 * 1024 * 1024 {
        return;
    }
    let deadline = Instant::now() + timeout;
    let _guard = Mutex::new(());
    while Instant::now() < deadline {
        if let Ok(dev) = nvml.device_by_index(0)
            && let Ok(m) = dev.memory_info()
                && m.used <= 2 * 1024 * 1024 * 1024 {
                    return;
                }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
}
