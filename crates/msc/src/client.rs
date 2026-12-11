use anyhow::{Context, Result, bail};
use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::client::conn::http1;
use hyper::{Method, Request, StatusCode};
use hyper_util::rt::TokioIo;
use ms_core::config::MsConfig;
use ms_core::ipc::{ErrorResponse, HealthResponse};
use nix::fcntl::{Flock, FlockArg};
use serde::Serialize;
use serde::de::DeserializeOwned;
use std::fs::{self, OpenOptions};
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};
use tokio::net::UnixStream;

/// How long `ensure_daemon` waits for a freshly spawned msd to answer /v1/health.
const STARTUP_TIMEOUT_SECS: u64 = 60;

pub struct MscClient {
    pub cfg: MsConfig,
}

impl MscClient {
    pub fn new(cfg: MsConfig) -> Self {
        Self { cfg }
    }

    pub async fn is_daemon_running(&self) -> bool {
        self.get_json::<HealthResponse>("/v1/health").await.is_ok()
    }

    /// Connect to msd, auto-spawning `msd --daemon` under an advisory flock if not running.
    pub async fn ensure_daemon(&self) -> Result<()> {
        if self.is_daemon_running().await {
            return Ok(());
        }

        let lock_path = self.cfg.lock_path();
        if let Some(p) = lock_path.parent() {
            fs::create_dir_all(p)?;
            let _ = fs::set_permissions(p, fs::Permissions::from_mode(0o700));
        }
        let spawn_lock_path = self.cfg.runtime_dir.join("msd.spawn.lock");
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&spawn_lock_path)
            .with_context(|| format!("opening spawn lock {}", spawn_lock_path.display()))?;
        let _guard = Flock::lock(file, FlockArg::LockExclusive)
            .map_err(|(_, e)| anyhow::anyhow!("acquiring spawn lock: {e}"))?;

        // Double-check after acquiring lock to avoid double-spawn race.
        if self.is_daemon_running().await {
            return Ok(());
        }

        let msd_bin = locate_msd_binary()?;
        let mut cmd = Command::new(&msd_bin);
        cmd.arg("--daemon");
        if self.cfg.allow_root_fs {
            cmd.arg("--allow-root-fs");
        }
        cmd.stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        cmd.spawn()
            .with_context(|| format!("auto-spawning {}", msd_bin.display()))?;

        // Poll /v1/health with 50ms backoff. Startup runs crash recovery, the suite sync
        // (hashing every fixture), Stage-3 retro-promotion and orphan reaping before the
        // socket is bound, so allow well beyond the usual sub-second start.
        let deadline = Instant::now() + Duration::from_secs(STARTUP_TIMEOUT_SECS);
        while Instant::now() < deadline {
            if self.is_daemon_running().await {
                return Ok(());
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }

        let log_hint = self.cfg.logs_dir().join("msd.log");
        bail!(
            "msd did not become healthy within {STARTUP_TIMEOUT_SECS}s after auto-spawn; inspect {}",
            log_hint.display()
        )
    }

    pub async fn get_json<T: DeserializeOwned>(&self, uri: &str) -> Result<T> {
        let (status, body) = self.raw_request(Method::GET, uri, None).await?;
        decode_json_response(status, &body)
    }

    pub async fn post_json<Req: Serialize, Resp: DeserializeOwned>(
        &self,
        uri: &str,
        payload: &Req,
    ) -> Result<Resp> {
        let body = serde_json::to_vec(payload)?;
        let (status, resp_body) = self.raw_request(Method::POST, uri, Some(body)).await?;
        decode_json_response(status, &resp_body)
    }

    pub async fn post_empty<Resp: DeserializeOwned>(&self, uri: &str) -> Result<Resp> {
        let (status, resp_body) = self.raw_request(Method::POST, uri, None).await?;
        decode_json_response(status, &resp_body)
    }

    pub async fn patch_json<Req: Serialize, Resp: DeserializeOwned>(
        &self,
        uri: &str,
        payload: &Req,
    ) -> Result<Resp> {
        let body = serde_json::to_vec(payload)?;
        let (status, resp_body) = self.raw_request(Method::PATCH, uri, Some(body)).await?;
        decode_json_response(status, &resp_body)
    }

    /// Connect to a Server-Sent Events endpoint over the Unix socket and invoke `on_event`
    /// for each parsed `(event_name, data)` frame until EOF or callback returns `false`.
    pub async fn stream_sse<F>(&self, uri: &str, mut on_event: F) -> Result<()>
    where
        F: FnMut(&str, &str) -> bool,
    {
        let sock = self.cfg.socket_path();
        let stream = UnixStream::connect(&sock)
            .await
            .with_context(|| format!("connecting to msd socket {}", sock.display()))?;
        let io = TokioIo::new(stream);
        let (mut sender, conn) = http1::handshake(io).await?;
        tokio::spawn(async move {
            let _ = conn.await;
        });

        let req = Request::builder()
            .method(Method::GET)
            .uri(uri)
            .header("host", "localhost")
            .header("accept", "text/event-stream")
            .body(Full::new(Bytes::new()))?;
        let mut resp = sender.send_request(req).await?;
        if !resp.status().is_success() {
            let status = resp.status();
            let b = resp.into_body().collect().await?.to_bytes();
            bail!(
                "msd SSE error ({}): {}",
                status.as_u16(),
                String::from_utf8_lossy(&b)
            );
        }

        let mut buf = String::new();
        let mut cur_event = String::from("message");
        let mut cur_data = String::new();

        while let Some(frame_res) = resp.body_mut().frame().await {
            let frame = frame_res?;
            if let Some(chunk) = frame.data_ref() {
                buf.push_str(&String::from_utf8_lossy(chunk));
                while let Some(pos) = buf.find('\n') {
                    let line = buf[..pos].trim_end_matches('\r').to_string();
                    buf.drain(..=pos);
                    if line.is_empty() {
                        if !cur_data.is_empty() {
                            let keep_going = on_event(&cur_event, cur_data.trim_end_matches('\n'));
                            cur_event = String::from("message");
                            cur_data.clear();
                            if !keep_going {
                                return Ok(());
                            }
                        }
                    } else if let Some(ev) = line.strip_prefix("event:") {
                        cur_event = ev.trim().to_string();
                    } else if let Some(d) = line.strip_prefix("data:") {
                        if !cur_data.is_empty() {
                            cur_data.push('\n');
                        }
                        cur_data.push_str(d.trim_start());
                    }
                }
            }
        }
        Ok(())
    }

    pub async fn raw_request(
        &self,
        method: Method,
        uri: &str,
        body: Option<Vec<u8>>,
    ) -> Result<(StatusCode, Vec<u8>)> {
        let sock = self.cfg.socket_path();
        let stream = UnixStream::connect(&sock)
            .await
            .with_context(|| format!("connecting to msd socket {}", sock.display()))?;
        let io = TokioIo::new(stream);
        let (mut sender, conn) = http1::handshake(io).await?;
        tokio::spawn(async move {
            let _ = conn.await;
        });

        let mut builder = Request::builder()
            .method(method)
            .uri(uri)
            .header("host", "localhost");
        let req_body = if let Some(b) = body {
            builder = builder.header("content-type", "application/json");
            Full::new(Bytes::from(b))
        } else {
            Full::new(Bytes::new())
        };
        let req = builder.body(req_body)?;
        let resp = sender.send_request(req).await?;
        let status = resp.status();
        let collected = resp.into_body().collect().await?.to_bytes();
        Ok((status, collected.to_vec()))
    }
}

fn decode_json_response<T: DeserializeOwned>(status: StatusCode, body: &[u8]) -> Result<T> {
    if !status.is_success() {
        if let Ok(err) = serde_json::from_slice::<ErrorResponse>(body) {
            bail!("msd error ({}): {}", status.as_u16(), err.error);
        }
        bail!(
            "msd error ({}): {}",
            status.as_u16(),
            String::from_utf8_lossy(body)
        );
    }
    serde_json::from_slice::<T>(body).context("decoding JSON response from msd")
}

fn locate_msd_binary() -> Result<PathBuf> {
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let sibling = dir.join("msd");
        if sibling.exists() {
            return Ok(sibling);
        }
    }
    Ok(PathBuf::from("msd"))
}
