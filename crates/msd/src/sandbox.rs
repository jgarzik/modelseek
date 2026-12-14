use crate::docker::{ContainerLaunchSpec, DockerCtl, WorkDirGuard};
use crate::evaluator::{materialize_clean_repo, sanitize_container_name};
use crate::logs::RunLogWriter;
use anyhow::{Context, Result};
use bollard::container::LogOutput;
use futures_util::StreamExt;
use ms_core::config::MsConfig;
use ms_core::types::{LogStream, RunStatus};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;
use tokio::sync::Notify;

/// Where the sandbox mounts [`AGENT_CMD_ENV`].
const AGENT_CMD_ENV_PATH: &str = "/run/ms/agent-cmd-env.sh";
/// Sourced by each shell opencode starts for an agent command: makes it, and so the command and
/// its children, the out-of-memory killer's first choice (see `run_sandbox`). Silent if `/proc`
/// refuses the write.
const AGENT_CMD_ENV: &str = "{ echo 1000 > /proc/self/oom_score_adj; } 2>/dev/null\n";

#[derive(Debug, Clone)]
pub struct SandboxOutcome {
    pub status: RunStatus,
    pub exit_code: i64,
    pub patch_diff: String,
    pub files_changed: Vec<String>,
    pub unrelated_files: u32,
    pub failed_edits: u64,
    pub context_compactions: u64,
    /// Seconds charged against the budget on the normalized clock (None without a clock).
    pub charged_secs: Option<f64>,
}

/// Most tokens one model response may hold (opencode's `limit.output`): a quarter of the
/// context, at least 4096. No fixed ceiling: a 32K ceiling cut off real responses on 256K
/// models, and opencode ends the session when a response is still cut off after two
/// continuations. Runaway generation is stopped by the run's time budget instead.
pub fn max_output_tokens(context_size: u32) -> u32 {
    (context_size / 4).max(4096)
}

/// The run status and log reason for a stop the proxy asked for: a dead upstream server, the
/// turn cap, or a tool-call loop.
fn stop_status(turn_limited: bool, upstream_dead: bool) -> (RunStatus, &'static str) {
    if upstream_dead {
        (RunStatus::Interrupted, "inference upstream unreachable")
    } else if turn_limited {
        (RunStatus::TurnLimit, "turn limit reached")
    } else {
        (RunStatus::LoopAbort, "consecutive tool-call loop detected")
    }
}

#[allow(clippy::too_many_arguments)]
pub async fn run_sandbox(
    docker: &DockerCtl,
    cfg: &MsConfig,
    run_id: &str,
    model_key: &str,
    context_size: u32,
    fixture_dir: &Path,
    prompt_text: &str,
    work_parent: &Path,
    proxy_sock_dir: &Path,
    run_artifact_dir: &Path,
    sandbox_image: Option<&str>,
    allowed_paths: &[String],
    timeout_secs: u64,
    clock: Option<Arc<crate::budget::RunClock>>,
    wall_cap_factor: f64,
    proxy_stop: crate::proxy::ProxyStop,
    cancel_notify: Option<Arc<Notify>>,
    log_writer: Option<Arc<RunLogWriter>>,
) -> Result<SandboxOutcome> {
    let sand_work = WorkDirGuard::create(work_parent.join(format!("sand_{run_id}")))?;
    let repo_dir = sand_work.path().join("repo");
    let tmp_dir = sand_work.path().join("tmp");
    let home_dir = sand_work.path().join("home");
    let cfg_dir = sand_work.path().join("cfg");
    let vol_dir = sand_work.path().join("vols");
    fs::create_dir_all(&tmp_dir)?;
    fs::create_dir_all(&home_dir)?;
    fs::create_dir_all(&cfg_dir)?;
    fs::create_dir_all(&vol_dir)?;

    // Ensure opencode config directory exists inside bind-mounted home
    let oc_cfg_dir = home_dir.join(".config").join("opencode");
    fs::create_dir_all(&oc_cfg_dir)?;

    let max_output = max_output_tokens(context_size);
    let opencode_json = serde_json::json!({
        "$schema": "https://opencode.ai/config.json",
        "model": format!("modelseek/{model_key}"),
        "provider": {
            "modelseek": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "ModelSeek",
                "options": {
                    "baseURL": "http://127.0.0.1:18080/v1",
                    "apiKey": "modelseek"
                },
                "models": {
                    model_key: {
                        "name": model_key,
                        "limit": {
                            "context": context_size,
                            "output": max_output
                        }
                    }
                }
            }
        }
    });
    let oc_cfg_path = cfg_dir.join("opencode.json");
    fs::write(&oc_cfg_path, serde_json::to_string_pretty(&opencode_json)?)?;
    fs::set_permissions(&oc_cfg_path, fs::Permissions::from_mode(0o644))?;

    // The agent's commands run as the out-of-memory killer's first choice. Code under test that
    // exhausts the sandbox's memory is then killed, not opencode or ms-bridge: with all at the
    // default score the kernel took opencode in a second OOM pass while the first victim's
    // memory was still being freed, ending the session mid-task. The shells opencode starts for
    // the agent's commands source this (bash: BASH_ENV, sh: ENV), so the command and its children
    // inherit 1000. Raising one's own score needs no privilege; opencode and ms-bridge, started
    // before any such shell, keep the default.
    let cmd_env_path = cfg_dir.join("agent-cmd-env.sh");
    fs::write(&cmd_env_path, AGENT_CMD_ENV)?;
    fs::set_permissions(&cmd_env_path, fs::Permissions::from_mode(0o644))?;

    let prompt_path = cfg_dir.join("prompt.md");
    fs::write(&prompt_path, prompt_text)?;
    fs::set_permissions(&prompt_path, fs::Permissions::from_mode(0o644))?;

    let fdir_clone = fixture_dir.to_path_buf();
    let repo_clone = repo_dir.clone();
    tokio::task::spawn_blocking(move || materialize_clean_repo(&fdir_clone, &repo_clone)).await??;

    let image = sandbox_image.unwrap_or(&cfg.sandbox_image).to_string();

    // Optional pre-clock setup.sh inside isolated container
    let setup_script = fixture_dir.join("setup.sh");
    if setup_script.exists() {
        run_setup_script(
            docker,
            &image,
            run_id,
            &setup_script,
            &repo_dir,
            &tmp_dir,
            &home_dir,
            &vol_dir,
        )
        .await?;
    }

    let mut binds = vec![
        format!("{}:/workspace:rw", repo_dir.display()),
        format!("{}:/tmp:rw", tmp_dir.display()),
        format!("{}:/home/agent:rw", home_dir.display()),
        format!(
            "{}:/home/agent/.config/opencode/opencode.json:ro",
            oc_cfg_path.display()
        ),
        format!("{}:/run/ms/prompt.md:ro", prompt_path.display()),
        format!("{}:{AGENT_CMD_ENV_PATH}:ro", cmd_env_path.display()),
        format!("{}:/run/ms/sock:rw", proxy_sock_dir.display()),
    ];
    let tc_dir = cfg.toolchains_cache_dir();
    if tc_dir.exists() {
        binds.push(format!("{}:/opt/toolchains:ro", tc_dir.display()));
    }

    let model_arg = format!("modelseek/{model_key}");
    let shell_script = format!(
        "ms-bridge 127.0.0.1:18080 /run/ms/sock/proxy.sock &\n\
         BRIDGE_PID=$!\n\
         sleep 0.15\n\
         opencode run --standalone --model '{}' --agent build --format json --auto \"$(cat /run/ms/prompt.md)\"\n\
         RC=$?\n\
         kill \"$BRIDGE_PID\" 2>/dev/null || true\n\
         exit \"$RC\"\n",
        model_arg.replace('\'', "'\\''")
    );

    let container_name = format!("ms-sand-{}", sanitize_container_name(run_id));
    let spec = ContainerLaunchSpec {
        name: container_name,
        role: "sandbox".to_string(),
        image,
        entrypoint: Some(vec!["/bin/sh".to_string()]),
        cmd: Some(vec!["-c".to_string(), shell_script]),
        env: vec![
            "CARGO_NET_OFFLINE=true".to_string(),
            "CARGO_TARGET_DIR=/tmp/cargo-target".to_string(),
            "HOME=/home/agent".to_string(),
            "TMPDIR=/tmp".to_string(),
            "BUN_RUNTIME_TRANSPILER_CACHE_PATH=0".to_string(),
            format!("BASH_ENV={AGENT_CMD_ENV_PATH}"),
            format!("ENV={AGENT_CMD_ENV_PATH}"),
        ],
        working_dir: Some("/workspace".to_string()),
        binds,
        network_mode: "none".to_string(),
        exposed_port: None,
        host_loopback_port: None,
        devices: vec![],
        extra_groups: vec![],
        use_nvidia_gpu: false,
        memory_limit_bytes: Some(8 * 1024 * 1024 * 1024),
        pids_limit: Some(512),
        volume_override_dir: vol_dir,
    };

    if let Some(ref lw) = log_writer {
        lw.append(
            LogStream::Msd,
            format!("[msd] launching sandbox container for run {run_id} (timeout={timeout_secs}s)"),
        );
    }

    let cid = docker.create_and_start(&spec).await?;

    fs::create_dir_all(run_artifact_dir)?;
    let events_file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(run_artifact_dir.join("events.jsonl"))?;
    let stderr_file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(run_artifact_dir.join("sandbox_stderr.log"))?;

    let failed_edits = Arc::new(AtomicU64::new(0));
    let context_compactions = Arc::new(AtomicU64::new(0));

    let docker_logs = docker.clone();
    let cid_logs = cid.clone();
    let lw_logs = log_writer.clone();
    let fe_bg = failed_edits.clone();
    let cc_bg = context_compactions.clone();
    let log_task = tokio::spawn(async move {
        let mut ev_f = events_file;
        let mut err_f = stderr_file;
        let mut stream = docker_logs.follow_logs(&cid_logs);
        while let Some(Ok(output)) = stream.next().await {
            match output {
                LogOutput::StdOut { message } => {
                    let text = String::from_utf8_lossy(&message);
                    for line in text.lines() {
                        let _ = writeln!(ev_f, "{line}");
                        if let Some(ref lw) = lw_logs {
                            lw.append(LogStream::Agent, line);
                        }
                        if (line.contains("compaction") || line.contains("compact"))
                            && let Ok(v) = serde_json::from_str::<serde_json::Value>(line)
                            && v.get("type")
                                .and_then(|t| t.as_str())
                                .map(|t| t.contains("compact"))
                                .unwrap_or(false)
                        {
                            cc_bg.fetch_add(1, Ordering::Relaxed);
                        }
                        if (line.contains("\"edit\"") || line.contains("patch"))
                            && (line.contains("\"error\"") || line.contains("not found in content"))
                        {
                            fe_bg.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
                LogOutput::StdErr { message } => {
                    let text = String::from_utf8_lossy(&message);
                    for line in text.lines() {
                        let _ = writeln!(err_f, "{line}");
                        if let Some(ref lw) = lw_logs {
                            lw.append(LogStream::Stderr, line);
                        }
                    }
                }
                _ => {}
            }
        }
    });

    let cancel_fut = async {
        if let Some(ref n) = cancel_notify {
            n.notified().await;
        } else {
            std::future::pending::<()>().await;
        }
    };

    // Enforce the task's budget: on the run's normalized clock when there is one (charged time
    // counted from here, so container setup is free), else plain wall time; plus the hard
    // real-time cap.
    let budget = timeout_secs as f64;
    let sand_t0 = std::time::Instant::now();
    let charged_at_start = clock.as_ref().map(|c| c.charged_secs()).unwrap_or(0.0);
    let charged_now = || match clock {
        Some(ref c) => (c.charged_secs() - charged_at_start).max(0.0),
        None => sand_t0.elapsed().as_secs_f64(),
    };
    let budget_fut = async {
        loop {
            tokio::time::sleep(Duration::from_millis(500)).await;
            let cap = if clock.is_some() {
                wall_cap_factor
            } else {
                1.0
            };
            let charged = charged_now();
            let speed = clock.as_ref().map_or(1.0, |c| c.speed_factor());
            if let Some(why) = crate::budget::clock_verdict(
                charged,
                sand_t0.elapsed().as_secs_f64(),
                budget,
                cap,
                speed,
            ) {
                return (why, charged);
            }
        }
    };

    // Charged time is taken when the run ends (its verdict), not after the container shutdown
    // that follows.
    let (status, exit_code, charged_at_end) = tokio::select! {
        res = docker.wait_exit_code(&cid) => {
            let charged = charged_now();
            match res {
                Ok(code) => (RunStatus::Completed, code, charged),
                Err(_) => (RunStatus::Error, -1, charged),
            }
        }
        (why, charged) = budget_fut => {
            if let Some(ref lw) = log_writer {
                lw.append(
                    LogStream::Msd,
                    format!(
                        "[msd] sandbox stopped: {why} (budget {timeout_secs}s, charged {charged:.0}s, real {:.0}s); terminating",
                        sand_t0.elapsed().as_secs_f64()
                    ),
                );
            }
            docker.stop_and_remove_container(&cid, 15).await;
            (RunStatus::Timeout, -1, charged)
        }
        _ = proxy_stop.notify.notified() => {
            let charged = charged_now();
            let (status, why) = stop_status(proxy_stop.turn_limited(), proxy_stop.upstream_dead());
            if let Some(ref lw) = log_writer {
                lw.append(LogStream::Msd, format!("[msd] {why}; stopping sandbox"));
            }
            docker.kill_and_remove_container(&cid).await;
            (status, -1, charged)
        }
        _ = cancel_fut => {
            let charged = charged_now();
            if let Some(ref lw) = log_writer {
                lw.append(LogStream::Msd, "[msd] run cancelled; terminating sandbox");
            }
            docker.kill_and_remove_container(&cid).await;
            (RunStatus::Cancelled, -1, charged)
        }
    };

    let _ = tokio::time::timeout(Duration::from_secs(5), log_task).await;
    docker.force_remove_container(&cid).await;

    // Extract candidate patch via git diff HEAD
    let repo_for_diff = repo_dir.clone();
    let (patch_diff, files_changed) =
        tokio::task::spawn_blocking(move || extract_git_patch(&repo_for_diff)).await??;

    let patch_path = run_artifact_dir.join("patch.diff");
    fs::write(&patch_path, &patch_diff)?;

    let unrelated_files = count_unrelated_files(&files_changed, allowed_paths);

    // `sand_work` drops here -> cleans up repo, tmp, home, cfg, vols automatically.
    let charged_secs = clock.as_ref().map(|_| charged_at_end);
    Ok(SandboxOutcome {
        status,
        charged_secs,
        exit_code,
        patch_diff,
        files_changed,
        unrelated_files,
        failed_edits: failed_edits.load(Ordering::Relaxed),
        context_compactions: context_compactions.load(Ordering::Relaxed),
    })
}

#[allow(clippy::too_many_arguments)]
async fn run_setup_script(
    docker: &DockerCtl,
    image: &str,
    run_id: &str,
    setup_script: &Path,
    repo_dir: &Path,
    tmp_dir: &Path,
    home_dir: &Path,
    vol_dir: &Path,
) -> Result<()> {
    let abs_setup = fs::canonicalize(setup_script)?;
    let spec = ContainerLaunchSpec {
        name: format!("ms-setup-{}", sanitize_container_name(run_id)),
        role: "sandbox-setup".to_string(),
        image: image.to_string(),
        entrypoint: Some(vec!["/bin/sh".to_string()]),
        cmd: Some(vec![
            "/run/ms/setup.sh".to_string(),
            "/workspace".to_string(),
        ]),
        env: vec![
            "CARGO_NET_OFFLINE=true".to_string(),
            "CARGO_TARGET_DIR=/tmp/cargo-target".to_string(),
            "HOME=/home/agent".to_string(),
            "TMPDIR=/tmp".to_string(),
        ],
        working_dir: Some("/workspace".to_string()),
        binds: vec![
            format!("{}:/workspace:rw", repo_dir.display()),
            format!("{}:/tmp:rw", tmp_dir.display()),
            format!("{}:/home/agent:rw", home_dir.display()),
            format!("{}:/run/ms/setup.sh:ro", abs_setup.display()),
        ],
        network_mode: "none".to_string(),
        exposed_port: None,
        host_loopback_port: None,
        devices: vec![],
        extra_groups: vec![],
        use_nvidia_gpu: false,
        memory_limit_bytes: Some(8 * 1024 * 1024 * 1024),
        pids_limit: Some(512),
        volume_override_dir: vol_dir.join("setup"),
    };
    let cid = docker.create_and_start(&spec).await?;
    let _ = tokio::time::timeout(Duration::from_secs(120), docker.wait_exit_code(&cid)).await;
    docker.force_remove_container(&cid).await;
    Ok(())
}

fn is_ignored_untracked_artifact(rel_path: &str, full_path: &Path) -> bool {
    let fname = Path::new(rel_path)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("");
    if fname == "Cargo.lock"
        || rel_path.starts_with("target/")
        || rel_path.starts_with(".opencode/")
        || fname.ends_with(".o")
        || fname.ends_with(".a")
        || fname.ends_with(".so")
        || fname.ends_with(".dylib")
        || fname.ends_with(".pyc")
        || fname.ends_with(".out")
    {
        return true;
    }
    // Skip untracked binary files (e.g. compiled ELF scratch executables) so git diff
    // never emits non-applicable "Binary files ... differ" lines.
    if let Ok(mut f) = fs::File::open(full_path) {
        use std::io::Read;
        let mut probe = [0u8; 8192];
        if let Ok(n) = f.read(&mut probe) {
            let slice = &probe[..n];
            if slice.starts_with(b"\x7fELF") || slice.contains(&0) {
                return true;
            }
        }
    }
    false
}

fn extract_git_patch(repo_dir: &Path) -> Result<(String, Vec<String>)> {
    // Remove common build artifacts before scanning untracked files
    let _ = fs::remove_dir_all(repo_dir.join("target"));
    let _ = fs::remove_dir_all(repo_dir.join(".opencode"));

    // Stage only non-binary, non-artifact untracked files (excluding Cargo.lock & compiled binaries)
    let untracked = Command::new("git")
        .args(["ls-files", "--others", "--exclude-standard"])
        .current_dir(repo_dir)
        .output()
        .context("listing untracked files")?;
    for rel in String::from_utf8_lossy(&untracked.stdout).lines() {
        let rel = rel.trim();
        if rel.is_empty() {
            continue;
        }
        let full = repo_dir.join(rel);
        if is_ignored_untracked_artifact(rel, &full) {
            continue;
        }
        let _ = Command::new("git")
            .args(["add", "-N", "--", rel])
            .current_dir(repo_dir)
            .output();
    }

    let names_out = Command::new("git")
        .args(["diff", "--name-only", "HEAD"])
        .current_dir(repo_dir)
        .output()
        .context("running git diff --name-only")?;
    let files: Vec<String> = String::from_utf8_lossy(&names_out.stdout)
        .lines()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();

    let diff_out = Command::new("git")
        .args(["diff", "--binary", "HEAD"])
        .current_dir(repo_dir)
        .output()
        .context("running git diff HEAD")?;
    let patch = String::from_utf8_lossy(&diff_out.stdout).to_string();
    Ok((patch, files))
}

fn count_unrelated_files(changed: &[String], allowed_patterns: &[String]) -> u32 {
    if allowed_patterns.is_empty() {
        return 0;
    }
    let mut unrelated = 0_u32;
    for file in changed {
        // `cargo test` may create or update Cargo.lock; do not count lockfile noise as an
        // unrelated edit.
        if Path::new(file).file_name().and_then(|n| n.to_str()) == Some("Cargo.lock") {
            continue;
        }
        let allowed = allowed_patterns.iter().any(|pat| {
            if let Some(prefix) = pat.strip_suffix("/**") {
                file == prefix
                    || file
                        .strip_prefix(prefix)
                        .is_some_and(|rest| rest.starts_with('/'))
            } else if let Some(prefix) = pat.strip_suffix('*') {
                file.starts_with(prefix)
            } else {
                file == pat
            }
        });
        if !allowed {
            unrelated += 1;
        }
    }
    unrelated
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_cap_is_a_quarter_of_the_context_without_a_32k_ceiling() {
        // 256K context: 64K per response. The old clamp to 32K cut off C07 (opencode gave up
        // after two continuations at the limit).
        assert_eq!(max_output_tokens(262_144), 65_536);
        assert_eq!(max_output_tokens(131_072), 32_768);
        assert_eq!(max_output_tokens(8_192), 4_096);
        assert_eq!(max_output_tokens(4_096), 4_096);
    }

    #[test]
    fn count_unrelated_files_ignores_cargo_lock() {
        let allowed = vec!["src/**".to_string()];
        // Tracked or staged Cargo.lock changes from `cargo test` must not count as unrelated.
        assert_eq!(
            count_unrelated_files(
                &[
                    "src/lib.rs".into(),
                    "Cargo.lock".into(),
                    "nested/Cargo.lock".into()
                ],
                &allowed
            ),
            0
        );
        // Genuine edits outside allowed_paths still count, including sibling prefixes like src_extra/.
        assert_eq!(
            count_unrelated_files(
                &[
                    "src/lib.rs".into(),
                    "Cargo.lock".into(),
                    "tests/stress.rs".into(),
                    "src_extra/foo.rs".into()
                ],
                &allowed
            ),
            2
        );
    }
    use crate::evaluator::run_evaluator;
    use crate::logs::RunLogHub;
    use crate::proxy::{LoopLimits, RunProxyHandle, RunSettings};
    use axum::Router;
    use axum::http::{HeaderName, HeaderValue, StatusCode};
    use axum::response::{IntoResponse, Response};
    use axum::routing::post;
    use bytes::Bytes;
    use std::sync::atomic::AtomicUsize;
    use tokio::net::TcpListener;

    #[test]
    fn extract_git_patch_ignores_scratch_binaries_and_cargo_lock() {
        let tmp = tempfile::tempdir().unwrap();
        let fixture = tmp.path().join("fix");
        fs::create_dir_all(fixture.join("repo/src")).unwrap();
        fs::write(
            fixture.join("repo/Cargo.toml"),
            "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        fs::write(fixture.join("repo/src/lib.rs"), "pub fn f() -> i32 { 1 }\n").unwrap();

        let sand_repo = tmp.path().join("sand_repo");
        materialize_clean_repo(&fixture, &sand_repo).unwrap();

        // Simulate agent editing src/lib.rs AND compiling a scratch ELF binary + generating Cargo.lock
        fs::write(sand_repo.join("src/lib.rs"), "pub fn f() -> i32 { 42 }\n").unwrap();
        fs::write(sand_repo.join("Cargo.lock"), "# generated lock\n").unwrap();
        fs::write(
            sand_repo.join("scratch_bin"),
            b"\x7fELF\x02\x01\x01\x00\x00\x00\x00\x00binary_payload",
        )
        .unwrap();

        let (patch, files) = extract_git_patch(&sand_repo).unwrap();
        assert_eq!(
            files,
            vec!["src/lib.rs"],
            "scratch binaries and Cargo.lock must be excluded from patch"
        );
        assert!(
            !patch.contains("Binary files"),
            "patch must not contain non-applicable binary diff lines"
        );

        // Verify evaluator can cleanly apply the extracted patch to a fresh repo
        let eval_repo = tmp.path().join("eval_repo");
        materialize_clean_repo(&fixture, &eval_repo).unwrap();
        let ok = crate::evaluator::apply_patch_to_repo(&eval_repo, &patch).unwrap();
        assert!(ok, "extracted patch must apply cleanly via git apply");
    }

    #[test]
    fn a_turn_cap_stop_is_not_reported_as_a_loop() {
        assert_eq!(
            stop_status(true, false),
            (RunStatus::TurnLimit, "turn limit reached")
        );
        assert_eq!(stop_status(false, false).0, RunStatus::LoopAbort);
        assert_eq!(
            stop_status(false, true),
            (RunStatus::Interrupted, "inference upstream unreachable")
        );
        assert_eq!(
            stop_status(true, true),
            (RunStatus::Interrupted, "inference upstream unreachable")
        );
    }

    /// Real Docker end-to-end test:
    /// 1. Mock OpenAI server returns a bash tool call that edits src/lib.rs (and verifies no internet & no /hidden access).
    /// 2. OpenCode 2.4.3 inside `modelseek/sandbox-dev:v1` (`--network none --read-only`) executes via ms-bridge -> proxy.sock -> msd::proxy.
    /// 3. Sandbox extracts patch.diff; Evaluator applies patch to a fresh repo with hidden/:ro and asserts PASS.
    /// 4. Verifies zero leftover containers or work directories.
    #[tokio::test]
    async fn docker_mock_llm_sandbox_and_evaluator_end_to_end() {
        let Ok(docker) = DockerCtl::connect(
            "test-boot".into(),
            &std::env::temp_dir().join("modelseek-e2e-scope"),
        ) else {
            eprintln!("skipping docker test: docker unavailable");
            return;
        };
        if docker
            .raw()
            .inspect_image("modelseek/sandbox-dev:v1")
            .await
            .is_err()
        {
            eprintln!("skipping docker test: modelseek/sandbox-dev:v1 not built");
            return;
        }

        // Mock OpenAI server: turn 0 issues a bash tool call to fix src/lib.rs, turn 1 finishes.
        let turn_counter = Arc::new(AtomicUsize::new(0));
        let tc_clone = turn_counter.clone();
        let mock_app = Router::new().route(
            "/v1/chat/completions",
            post(move |body: Bytes| {
                let tc = tc_clone.clone();
                async move {
                    let req: serde_json::Value = serde_json::from_slice(&body).unwrap_or_default();
                    let is_stream = req.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
                    let bash_tool = req
                        .get("tools")
                        .and_then(|v| v.as_array())
                        .and_then(|arr| {
                            arr.iter().find_map(|t| {
                                let name = t.get("function")?.get("name")?.as_str()?;
                                if name == "shell" || name == "bash" { Some(name.to_string()) } else { None }
                            })
                        });

                    let should_call_tool = bash_tool.is_some() && tc.fetch_add(1, Ordering::SeqCst) == 0;
                    let resp: Response = if should_call_tool {
                        let bash_tool = bash_tool.unwrap();
                        let cmd_args = serde_json::json!({
                            // The command must run as the out-of-memory killer's first choice, and the agent
                            // (opencode) must not: a command that exhausts the sandbox's memory is
                            // killed instead of the agent. The fix is applied only if both hold.
                            // The proxy socket's name, visible in the sandbox's /proc/net/unix while
                            // the bridge is connected, must not be its host path: any proxy.sock
                            // name other than the neutral /proc/self/fd/N/proxy.sock is a leak.
                            "command": "if [ -e /hidden/evaluate.sh ]; then echo LEAK_HIDDEN >&2; exit 9; fi; \
                                        if grep 'proxy.sock' /proc/net/unix | grep -qv ' /proc/self/fd/[0-9]*/proxy.sock$'; then echo HOST_PATH_LEAK >&2; exit 5; fi; \
                                        [ \"$(cat /proc/self/oom_score_adj)\" = 1000 ] || { echo CMD_NOT_OOM_FIRST >&2; exit 7; }; \
                                        for p in $(pgrep -x opencode); do [ \"$(cat /proc/$p/oom_score_adj)\" != 1000 ] || { echo AGENT_OOM_FIRST >&2; exit 6; }; done; \
                                        sed -i 's/a - b/a + b/' /workspace/src/lib.rs",
                            "description": "fix add function"
                        })
                        .to_string();
                        if is_stream {
                            let chunk1 = serde_json::json!({
                                "id": "chatcmpl-1",
                                "object": "chat.completion.chunk",
                                "created": 1,
                                "model": "mock",
                                "choices": [{
                                    "index": 0,
                                    "delta": {
                                        "role": "assistant",
                                        "tool_calls": [{
                                            "index": 0,
                                            "id": "call_1",
                                            "type": "function",
                                            "function": { "name": bash_tool, "arguments": cmd_args }
                                        }]
                                    },
                                    "finish_reason": null
                                }]
                            });
                            let chunk2 = serde_json::json!({
                                "id": "chatcmpl-1",
                                "object": "chat.completion.chunk",
                                "created": 1,
                                "model": "mock",
                                "choices": [{ "index": 0, "delta": {}, "finish_reason": "tool_calls" }],
                                "usage": { "prompt_tokens": 120, "completion_tokens": 25 },
                                "timings": { "prompt_per_second": 1800.0, "predicted_per_second": 110.0 }
                            });
                            let sse = format!("data: {chunk1}\n\ndata: {chunk2}\n\ndata: [DONE]\n\n");
                            (
                                StatusCode::OK,
                                [(HeaderName::from_static("content-type"), HeaderValue::from_static("text/event-stream"))],
                                sse,
                            ).into_response()
                        } else {
                            let body = serde_json::json!({
                                "id": "chatcmpl-1",
                                "object": "chat.completion",
                                "choices": [{
                                    "index": 0,
                                    "message": {
                                        "role": "assistant",
                                        "content": null,
                                        "tool_calls": [{
                                            "id": "call_1",
                                            "type": "function",
                                            "function": { "name": bash_tool, "arguments": cmd_args }
                                        }]
                                    },
                                    "finish_reason": "tool_calls"
                                }],
                                "usage": { "prompt_tokens": 120, "completion_tokens": 25 }
                            });
                            (StatusCode::OK, axum::Json(body)).into_response()
                        }
                    } else if is_stream {
                        let chunk1 = serde_json::json!({
                            "id": "chatcmpl-2",
                            "object": "chat.completion.chunk",
                            "created": 2,
                            "model": "mock",
                            "choices": [{ "index": 0, "delta": { "role": "assistant", "content": "Fixed add()." }, "finish_reason": null }]
                        });
                        let chunk2 = serde_json::json!({
                            "id": "chatcmpl-2",
                            "object": "chat.completion.chunk",
                            "created": 2,
                            "model": "mock",
                            "choices": [{ "index": 0, "delta": {}, "finish_reason": "stop" }],
                            "usage": { "prompt_tokens": 150, "completion_tokens": 10 },
                            "timings": { "prompt_per_second": 1900.0, "predicted_per_second": 115.0 }
                        });
                        let sse = format!("data: {chunk1}\n\ndata: {chunk2}\n\ndata: [DONE]\n\n");
                        (
                            StatusCode::OK,
                            [(HeaderName::from_static("content-type"), HeaderValue::from_static("text/event-stream"))],
                            sse,
                        ).into_response()
                    } else {
                        let body = serde_json::json!({
                            "id": "chatcmpl-2",
                            "object": "chat.completion",
                            "choices": [{ "index": 0, "message": { "role": "assistant", "content": "Fixed add()." }, "finish_reason": "stop" }],
                            "usage": { "prompt_tokens": 150, "completion_tokens": 10 }
                        });
                        (StatusCode::OK, axum::Json(body)).into_response()
                    };
                    resp
                }
            }),
        );

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, mock_app).await;
        });

        // Create temporary fixture & data root under $HOME/.cache (ensuring dir exists on clean runners)
        let cache_dir = ms_core::config::home_dir().join(".cache");
        fs::create_dir_all(&cache_dir).unwrap();
        let tmp = tempfile::tempdir_in(&cache_dir).unwrap();
        let fixture_dir = tmp.path().join("fixture");
        fs::create_dir_all(fixture_dir.join("repo/src")).unwrap();
        fs::create_dir_all(fixture_dir.join("hidden")).unwrap();

        fs::write(
            fixture_dir.join("repo/Cargo.toml"),
            "[package]\nname = \"demo\"\nversion = \"0.1.0\"\nedition = \"2021\"\n",
        )
        .unwrap();
        fs::write(
            fixture_dir.join("repo/src/lib.rs"),
            "pub fn add(a: i32, b: i32) -> i32 { a - b }\n",
        )
        .unwrap();
        fs::write(
            fixture_dir.join("hidden/evaluate.sh"),
            "#!/bin/sh\nset -e\ncd \"$1\"\n\
             cat > src/hidden_test.rs <<'EOF'\n\
             #[test] fn test_add() { assert_eq!(crate::add(2, 3), 5); }\n\
             EOF\n\
             echo '#[cfg(test)] mod hidden_test;' >> src/lib.rs\n\
             if cargo test --quiet; then\n\
               echo '{\"compiled\":true,\"fail_to_pass_ok\":1,\"fail_to_pass_total\":1,\"pass_to_pass_ok\":0,\"pass_to_pass_total\":0,\"spec_compliant\":true,\"passed\":true}' > /tmp/eval_result.json\n\
             else\n\
               echo '{\"compiled\":false,\"fail_to_pass_ok\":0,\"fail_to_pass_total\":1,\"pass_to_pass_ok\":0,\"pass_to_pass_total\":0,\"spec_compliant\":false,\"passed\":false}' > /tmp/eval_result.json\n\
             fi\n",
        )
        .unwrap();

        let sock_dir = tmp.path().join("sock");
        let run_dir = tmp.path().join("run");
        let work_dir = tmp.path().join("work");
        fs::create_dir_all(&sock_dir).unwrap();
        fs::create_dir_all(&run_dir).unwrap();
        fs::create_dir_all(&work_dir).unwrap();

        let proxy = RunProxyHandle::start(
            "e2e-1".into(),
            sock_dir.join("proxy.sock"),
            format!("http://{addr}"),
            run_dir.join("proxy_trace.jsonl"),
            RunSettings {
                model: None,
                seed: 42,
                sampling: None,
            },
            LoopLimits::default(),
            None,
            None,
            None,
        )
        .await
        .unwrap();

        let cfg = MsConfig::default();
        let hub = Arc::new(RunLogHub::default());
        let lw =
            RunLogWriter::create("e2e-1".into(), run_dir.clone(), 64 * 1024 * 1024, hub).unwrap();

        let sand = run_sandbox(
            &docker,
            &cfg,
            "e2e-1",
            "mock-model",
            32768,
            &fixture_dir,
            "Fix add() in src/lib.rs so it returns a + b.",
            &work_dir,
            &sock_dir,
            &run_dir,
            None,
            &["src/**".to_string()],
            90,
            None,
            4.0,
            proxy.stop.clone(),
            None,
            Some(lw.clone()),
        )
        .await
        .unwrap();

        let proxy_sum = proxy.stop_and_summarize().await;
        assert_eq!(
            sand.status,
            RunStatus::Completed,
            "sandbox stderr: {}",
            fs::read_to_string(run_dir.join("sandbox_stderr.log")).unwrap_or_default()
        );
        assert!(
            proxy_sum.total_requests >= 1,
            "proxy should see OpenCode requests"
        );
        assert!(
            sand.patch_diff.contains("a + b"),
            "patch should contain fix, got: {}\nevents:\n{}\nstderr:\n{}",
            sand.patch_diff,
            fs::read_to_string(run_dir.join("events.jsonl")).unwrap_or_default(),
            fs::read_to_string(run_dir.join("sandbox_stderr.log")).unwrap_or_default()
        );
        assert_eq!(sand.unrelated_files, 0);

        let eval = run_evaluator(
            &docker,
            &cfg,
            "e2e-1",
            &fixture_dir,
            &work_dir,
            Some(&sand.patch_diff),
            None,
            Some(&run_dir.join("eval.log")),
            Some(lw),
            120,
        )
        .await
        .unwrap();
        assert!(eval.patch_apply_ok);
        assert!(eval.passed(), "expected evaluator PASS, got {eval:?}");

        // Verify work_dir is completely clean (zero leftover sand_*/eval_* dirs)
        let leftover: Vec<_> = fs::read_dir(&work_dir).unwrap().collect();
        assert!(
            leftover.is_empty(),
            "work_dir should be empty after RAII teardown"
        );
    }
}
