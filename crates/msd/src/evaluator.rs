use crate::docker::{ContainerLaunchSpec, DockerCtl, WorkDirGuard};
use crate::logs::RunLogWriter;
use anyhow::{Context, Result};
use bollard::container::LogOutput;
use futures_util::StreamExt;
use ms_core::config::MsConfig;
use ms_core::types::{EvalResult, LogStream};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

#[derive(Debug, Clone)]
pub struct EvalOutcome {
    pub patch_apply_ok: bool,
    pub eval: Option<EvalResult>,
    pub exit_code: i64,
    pub timed_out: bool,
}

impl EvalOutcome {
    pub fn passed(&self) -> bool {
        // The grader's exit status is required as well as its JSON verdict: the JSON
        // file is writable by anything the code under test left running in the
        // evaluator container, the exit status of evaluate.sh is not.
        if !self.patch_apply_ok || self.timed_out || self.exit_code != 0 {
            return false;
        }
        match &self.eval {
            Some(e) => {
                e.passed
                    && e.compiled
                    && e.spec_compliant
                    && e.fail_to_pass_ok == e.fail_to_pass_total
                    && e.pass_to_pass_ok == e.pass_to_pass_total
            }
            None => false,
        }
    }
}

pub fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<()> {
    fs::create_dir_all(dst).with_context(|| format!("creating {}", dst.display()))?;
    for entry in fs::read_dir(src).with_context(|| format!("reading {}", src.display()))? {
        let entry = entry?;
        let name = entry.file_name();
        if name == ".git" || name == "target" {
            continue;
        }
        let src_path = entry.path();
        let dst_path = dst.join(&name);
        let ty = entry.file_type()?;
        if ty.is_dir() {
            copy_dir_recursive(&src_path, &dst_path)?;
        } else if ty.is_file() {
            fs::copy(&src_path, &dst_path)?;
            if let Ok(meta) = fs::metadata(&src_path) {
                let _ = fs::set_permissions(&dst_path, meta.permissions());
            }
        } else if ty.is_symlink() {
            let link_target = fs::read_link(&src_path)?;
            #[cfg(unix)]
            std::os::unix::fs::symlink(link_target, &dst_path)?;
        }
    }
    Ok(())
}

/// Materialize a fresh git-initialized workspace copy of a fixture's `repo/`.
pub fn materialize_clean_repo(fixture_dir: &Path, dst_repo: &Path) -> Result<()> {
    let repo_src = fixture_dir.join("repo");
    copy_dir_recursive(&repo_src, dst_repo)?;

    let run_git = |args: &[&str]| -> Result<()> {
        let out = Command::new("git")
            .args(args)
            .current_dir(dst_repo)
            .env("GIT_AUTHOR_NAME", "modelseek")
            .env("GIT_AUTHOR_EMAIL", "modelseek@local")
            .env("GIT_COMMITTER_NAME", "modelseek")
            .env("GIT_COMMITTER_EMAIL", "modelseek@local")
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .output()
            .with_context(|| format!("running git {:?}", args))?;
        if !out.status.success() {
            anyhow::bail!(
                "git {:?} failed: {}",
                args,
                String::from_utf8_lossy(&out.stderr)
            );
        }
        Ok(())
    };

    run_git(&["init", "-q"])?;
    run_git(&["add", "-A"])?;
    run_git(&["commit", "-q", "-m", "base"])?;
    Ok(())
}

pub fn apply_patch_to_repo(repo_dir: &Path, patch_diff: &str) -> Result<bool> {
    if patch_diff.trim().is_empty() {
        return Ok(false);
    }
    let patch_file = repo_dir.join(".ms_candidate.patch");
    fs::write(&patch_file, patch_diff)?;

    let check = Command::new("git")
        .args([
            "apply",
            "--check",
            "--whitespace=nowarn",
            ".ms_candidate.patch",
        ])
        .current_dir(repo_dir)
        .output()?;
    if !check.status.success() {
        let _ = fs::remove_file(&patch_file);
        return Ok(false);
    }

    let apply = Command::new("git")
        .args(["apply", "--whitespace=nowarn", ".ms_candidate.patch"])
        .current_dir(repo_dir)
        .output()?;
    let _ = fs::remove_file(&patch_file);
    Ok(apply.status.success())
}

/// Run the independent Evaluator container against a fresh repo copy + candidate patch
/// (or unpatched base if `apply_patch` is false, used by `msc suite validate`).
#[allow(clippy::too_many_arguments)]
pub async fn run_evaluator(
    docker: &DockerCtl,
    cfg: &MsConfig,
    run_id: &str,
    fixture_dir: &Path,
    work_parent: &Path,
    patch_diff: Option<&str>,
    sandbox_image: Option<&str>,
    eval_log_path: Option<&Path>,
    log_writer: Option<Arc<RunLogWriter>>,
    timeout_secs: u64,
) -> Result<EvalOutcome> {
    let eval_work = WorkDirGuard::create(work_parent.join(format!("eval_{run_id}")))?;
    let eval_repo = eval_work.path().join("repo");
    let eval_tmp = eval_work.path().join("tmp");
    let eval_home = eval_work.path().join("home");
    let vol_dir = eval_work.path().join("vols");
    fs::create_dir_all(&eval_tmp)?;
    fs::create_dir_all(&eval_home)?;
    fs::create_dir_all(&vol_dir)?;

    let fdir = fixture_dir.to_path_buf();
    let repo_clone = eval_repo.clone();
    let patch_owned = patch_diff.map(|s| s.to_string());
    let patch_apply_ok = tokio::task::spawn_blocking(move || -> Result<bool> {
        materialize_clean_repo(&fdir, &repo_clone)?;
        if let Some(ref p) = patch_owned {
            apply_patch_to_repo(&repo_clone, p)
        } else {
            Ok(true)
        }
    })
    .await??;

    if !patch_apply_ok {
        if let Some(ref lw) = log_writer {
            lw.append(
                LogStream::Eval,
                "[eval] candidate patch empty or failed to apply",
            );
        }
        return Ok(EvalOutcome {
            patch_apply_ok: false,
            eval: None,
            exit_code: -1,
            timed_out: false,
        });
    }

    let hidden_dir = fs::canonicalize(fixture_dir.join("hidden"))
        .with_context(|| format!("missing hidden/ dir in {}", fixture_dir.display()))?;
    let image = sandbox_image.unwrap_or(&cfg.sandbox_image).to_string();

    let mut binds = vec![
        format!("{}:/workspace:rw", eval_repo.display()),
        format!("{}:/tmp:rw", eval_tmp.display()),
        format!("{}:/home/agent:rw", eval_home.display()),
        format!("{}:/hidden:ro", hidden_dir.display()),
    ];
    let tc_dir = cfg.toolchains_cache_dir();
    if tc_dir.exists() {
        binds.push(format!("{}:/opt/toolchains:ro", tc_dir.display()));
    }

    let container_name = format!("ms-eval-{}", sanitize_container_name(run_id));
    let spec = ContainerLaunchSpec {
        name: container_name,
        role: "evaluator".to_string(),
        image,
        entrypoint: Some(vec!["/bin/sh".to_string()]),
        cmd: Some(vec![
            "/hidden/evaluate.sh".to_string(),
            "/workspace".to_string(),
        ]),
        env: vec![
            "CARGO_NET_OFFLINE=true".to_string(),
            "CARGO_TARGET_DIR=/tmp/cargo-target".to_string(),
            "HOME=/home/agent".to_string(),
            "TMPDIR=/tmp".to_string(),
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

    let cid = docker.create_and_start(&spec).await?;

    let mut log_file = eval_log_path.and_then(|p| {
        if let Some(par) = p.parent() {
            let _ = fs::create_dir_all(par);
        }
        OpenOptions::new().create(true).append(true).open(p).ok()
    });

    // Stream evaluator logs live
    let docker_logs = docker.clone();
    let cid_logs = cid.clone();
    let lw_logs = log_writer.clone();
    let log_task = tokio::spawn(async move {
        let mut stream = docker_logs.follow_logs(&cid_logs);
        while let Some(Ok(output)) = stream.next().await {
            let bytes = match output {
                LogOutput::StdOut { message } | LogOutput::StdErr { message } => message,
                _ => continue,
            };
            let text = String::from_utf8_lossy(&bytes);
            for line in text.lines() {
                if let Some(ref lw) = lw_logs {
                    lw.append(LogStream::Eval, line);
                }
                if let Some(ref mut f) = log_file {
                    let _ = writeln!(f, "{line}");
                }
            }
        }
    });

    let wait_res = tokio::time::timeout(
        Duration::from_secs(timeout_secs),
        docker.wait_exit_code(&cid),
    )
    .await;

    let (exit_code, timed_out) = match wait_res {
        Ok(Ok(code)) => (code, false),
        Ok(Err(_)) => (-1, false),
        Err(_) => {
            if let Some(ref lw) = log_writer {
                lw.append(
                    LogStream::Eval,
                    format!("[eval] timed out after {timeout_secs}s"),
                );
            }
            docker.kill_and_remove_container(&cid).await;
            (-1, true)
        }
    };

    let _ = tokio::time::timeout(Duration::from_secs(5), log_task).await;
    docker.force_remove_container(&cid).await;

    let eval_json_path = eval_tmp.join("eval_result.json");
    let eval = if eval_json_path.exists() {
        fs::read_to_string(&eval_json_path)
            .ok()
            .and_then(|s| serde_json::from_str::<EvalResult>(&s).ok())
    } else {
        None
    };

    // `eval_work` drops here, deleting eval_repo, eval_tmp, eval_home, and vols cleanly.
    Ok(EvalOutcome {
        patch_apply_ok: true,
        eval,
        exit_code,
        timed_out,
    })
}

pub fn sanitize_container_name(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '-'
            }
        })
        .take(48)
        .collect()
}

#[cfg(test)]
mod verdict_tests {
    use super::*;

    fn passing_json() -> EvalResult {
        EvalResult {
            compiled: true,
            fail_to_pass_ok: 3,
            fail_to_pass_total: 3,
            pass_to_pass_ok: 2,
            pass_to_pass_total: 2,
            spec_compliant: true,
            passed: true,
            summary: None,
        }
    }

    fn outcome(exit_code: i64) -> EvalOutcome {
        EvalOutcome {
            patch_apply_ok: true,
            eval: Some(passing_json()),
            exit_code,
            timed_out: false,
        }
    }

    #[test]
    fn passing_json_and_zero_exit_passes() {
        assert!(outcome(0).passed());
    }

    #[test]
    fn passing_json_with_nonzero_exit_fails() {
        // /tmp/eval_result.json sits in a directory the code under test can write to
        // (it runs inside the same evaluator container). A process the candidate left
        // behind could overwrite the grader's verdict between its final write and exit.
        // The exit status of evaluate.sh (PID 1) can't be forged that way, so a pass
        // must have both.
        assert!(!outcome(1).passed());
        assert!(!outcome(-1).passed());
    }

    #[test]
    fn zero_exit_without_json_fails() {
        let mut o = outcome(0);
        o.eval = None;
        assert!(!o.passed());
    }
}
