use crate::db::Db;
use anyhow::{Context, Result};
use axum::Router;
use axum::body::Body;
use axum::extract::{Request, State};
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::any;
use bytes::Bytes;
use chrono::Utc;
use futures_util::StreamExt;
use ms_core::scoring::median;
use ms_core::types::LlmRequestRecord;
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::os::fd::AsRawFd;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tokio::net::UnixListener;
use tokio::sync::{Notify, oneshot};

#[derive(Debug, Clone)]
pub struct LoopLimits {
    pub max_identical_repeats: u32,
    pub max_same_tool_repeats: u32,
    pub max_turns: u32,
}

impl Default for LoopLimits {
    fn default() -> Self {
        Self {
            max_identical_repeats: 4,
            max_same_tool_repeats: 8,
            max_turns: 80,
        }
    }
}

pub use ms_core::model_settings::RunSettings;

/// Sampling fields a client may send that the run's settings own.
const CLIENT_SAMPLING_FIELDS: &[&str] = &[
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "typical_p",
    "presence_penalty",
    "frequency_penalty",
    "repeat_penalty",
    "repetition_penalty",
    "logit_bias",
    "seed",
];

/// Put the run's settings (the model card's sampling values, chat-template kwargs and the run's
/// seed) on a chat-completions request; the client's own sampling fields are removed first.
/// llama.cpp names the repetition penalty `repeat_penalty`.
pub fn apply_run_settings(obj: &mut serde_json::Map<String, serde_json::Value>, s: &RunSettings) {
    use serde_json::json;
    // The client's own sampling choices never reach the model: a value the card leaves unset
    // falls back to the backend's (and GGUF's) default, so a run uses exactly what it records.
    for k in CLIENT_SAMPLING_FIELDS {
        obj.remove(*k);
    }
    // Every resolved value, explicitly: none is left to the backend's own defaults.
    if let Some(r) = &s.sampling {
        let v = &r.values;
        obj.insert("temperature".into(), json!(v.temperature));
        obj.insert("top_p".into(), json!(v.top_p));
        obj.insert("top_k".into(), json!(v.top_k));
        obj.insert("min_p".into(), json!(v.min_p));
        obj.insert("presence_penalty".into(), json!(v.presence_penalty));
        obj.insert("repeat_penalty".into(), json!(v.repetition_penalty));
    }
    if let Some(m) = &s.model {
        let fields = if s.sampling.is_some() {
            Vec::new()
        } else {
            vec![
                ("temperature", m.temperature.map(|v| json!(v))),
                ("top_p", m.top_p.map(|v| json!(v))),
                ("top_k", m.top_k.map(|v| json!(v))),
                ("min_p", m.min_p.map(|v| json!(v))),
                ("presence_penalty", m.presence_penalty.map(|v| json!(v))),
                ("repeat_penalty", m.repetition_penalty.map(|v| json!(v))),
            ]
        };
        for (k, v) in fields {
            if let Some(v) = v {
                obj.insert(k.to_string(), v);
            }
        }
        if !m.chat_template_kwargs.is_empty() {
            let kw = obj
                .entry("chat_template_kwargs")
                .or_insert_with(|| json!({}));
            if let Some(kw) = kw.as_object_mut() {
                for (k, v) in &m.chat_template_kwargs {
                    kw.insert(k.clone(), v.clone());
                }
            }
        }
        let ban_tokens = m.normalized_ban_tokens();
        if !ban_tokens.is_empty() {
            // Use a finite bias (-100.0), not `false` (-inf): llama.cpp rejects -inf on EOG
            // tokens whenever a grammar (including tool-calling grammars) is active.
            let bias = ms_core::model_settings::BAN_TOKEN_LOGIT_BIAS;
            let entries: Vec<serde_json::Value> =
                ban_tokens.into_iter().map(|id| json!([id, bias])).collect();
            obj.insert("logit_bias".to_string(), serde_json::Value::Array(entries));
        }
    }
    obj.insert("seed".to_string(), json!(s.seed));
}

#[derive(Debug, Clone)]
pub struct TurnNotification {
    pub seq_idx: u32,
    pub ttft_ms: Option<f64>,
    pub prefill_tok_s: Option<f64>,
    pub decode_tok_s: Option<f64>,
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub tool_calls: u32,
    pub malformed: bool,
    pub http_status: u16,
    pub loop_triggered: bool,
    /// This turn reached the turn cap.
    pub turn_limit_reached: bool,
    /// The turn's whole output was reasoning: no text and no parsed tool call (see
    /// [`ended_in_reasoning`]).
    pub ended_in_reasoning: bool,
}

#[derive(Debug, Clone, Default)]
pub struct ProxySummary {
    pub ttft_p50_ms: Option<f64>,
    pub prefill_tok_s: Option<f64>,
    pub decode_tok_s: Option<f64>,
    pub total_input_tokens: u64,
    pub total_output_tokens: u64,
    pub total_reason_tokens: u64,
    pub total_requests: u64,
    pub total_tool_calls: u64,
    pub valid_tool_calls: u64,
    pub malformed_tool_calls: u64,
    pub repeated_cmd_loops: u64,
    pub loop_aborted: bool,
    /// Stopped at the turn cap (`LoopLimits::max_turns`), not for a loop.
    pub turn_limited: bool,
    /// Turns where the upstream inference server could not be reached (HTTP 502 / broken stream).
    pub upstream_errors: u64,
    /// Stopped because consecutive upstream errors indicated a dead inference server.
    pub upstream_aborted: bool,
    /// Prompt tokens the server reused from its cache, and those it had to process.
    pub prompt_cached_tokens: u64,
    pub prompt_processed_tokens: u64,
    /// Turns that could reuse a previous prompt (every turn with cache figures after the first
    /// one), and those of them that reused less than half of the previous turn's prompt: the
    /// cache was lost. Comparing with the previous prompt, not with this turn's new tokens,
    /// keeps a large appended tool result from looking like a loss.
    pub cache_checked_turns: u64,
    pub cache_loss_turns: u64,
}

impl ProxySummary {
    /// The run log's account of the prompt cache, when the server reported it.
    pub fn prompt_cache_line(&self) -> Option<String> {
        let total = self.prompt_cached_tokens + self.prompt_processed_tokens;
        (total > 0).then(|| {
            format!(
                "[proxy] prompt cache: reused {} of {} prompt tokens ({:.0}%), cache lost on {} of {} turns",
                self.prompt_cached_tokens,
                total,
                100.0 * self.prompt_cached_tokens as f64 / total as f64,
                self.cache_loss_turns,
                self.cache_checked_turns,
            )
        })
    }
}

/// How the proxy tells the sandbox to stop the agent: `notify` fires on a tool-call loop,
/// reaching the turn cap, or a dead upstream inference server; the flags say which.
#[derive(Clone)]
pub struct ProxyStop {
    pub notify: Arc<Notify>,
    turn_limited: Arc<AtomicBool>,
    upstream_dead: Arc<AtomicBool>,
}

impl ProxyStop {
    /// Whether the stop was the turn cap rather than a loop.
    pub fn turn_limited(&self) -> bool {
        self.turn_limited.load(Ordering::Relaxed)
    }

    /// Whether the stop was triggered by consecutive upstream connection/stream failures.
    pub fn upstream_dead(&self) -> bool {
        self.upstream_dead.load(Ordering::Relaxed)
    }
}

/// Consecutive upstream 502/transport failures before the proxy concludes the inference
/// container died and aborts the sandbox immediately instead of letting the agent retry.
const MAX_CONSECUTIVE_UPSTREAM_ERRORS: u32 = 3;

/// Maximum cycle length `k` checked for exact periodic tool-call loops
/// (e.g. `shell -> read -> edit A->B -> read -> edit B->A` repeating identically).
const MAX_CYCLE_PERIOD: usize = 8;

/// Detect an exact repeating suffix cycle of length `k` in `2..=max_period` repeated at least
/// `min_repeats` consecutive times at the end of `history`.
///
/// Single-turn identical repeats (`k = 1`) are tracked separately via `consecutive_repeats`.
fn trailing_exact_cycle_period(
    history: &[String],
    max_period: usize,
    min_repeats: usize,
) -> Option<usize> {
    if min_repeats < 2 || max_period < 2 {
        return None;
    }
    let n = history.len();
    for k in 2..=max_period {
        let Some(needed) = k.checked_mul(min_repeats) else {
            break;
        };
        if n < needed {
            break;
        }
        let tail = &history[n - k..n];
        let all_match = (1..min_repeats).all(|r| {
            let start = n - (r + 1) * k;
            &history[start..start + k] == tail
        });
        if all_match {
            return Some(k);
        }
    }
    None
}

#[derive(Default)]
struct ProxyAccumulator {
    ttfts: Vec<f64>,
    prefills: Vec<f64>,
    decodes: Vec<f64>,
    total_input_tokens: u64,
    total_output_tokens: u64,
    total_reason_tokens: u64,
    total_requests: u64,
    total_tool_calls: u64,
    valid_tool_calls: u64,
    malformed_tool_calls: u64,
    repeated_cmd_loops: u64,
    prompt_cached_tokens: u64,
    prompt_processed_tokens: u64,
    cache_checked_turns: u64,
    cache_loss_turns: u64,
    /// The prompt size of the last turn that reported cache figures.
    last_prompt_tokens: Option<u64>,
    last_tool_signature: Option<String>,
    consecutive_repeats: u32,
    recent_tool_signatures: VecDeque<String>,
    last_non_mutating_tool: Option<String>,
    consecutive_same_tool: u32,
    upstream_errors: u64,
    consecutive_upstream_errors: u32,
}

type TurnCallback = Arc<dyn Fn(TurnNotification) + Send + Sync>;

/// Live progress of an active in-flight LLM request, polled periodically so `msc status`
/// stays fresh during multi-minute reasoning or generation turns.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InFlightSnapshot {
    pub turn_idx: u32,
    pub elapsed_secs: f64,
    pub streamed_tokens: u64,
    pub live_decode_tok_s: Option<f64>,
}

struct InFlightCall {
    seq_idx: u32,
    started_at: Instant,
    first_token_at: Option<Instant>,
    streamed_tokens: u64,
}

type InFlightMap = Arc<Mutex<HashMap<u32, InFlightCall>>>;

/// Lightweight cloneable handle to read live in-flight streaming progress while
/// [`RunProxyHandle`] remains owned by the caller.
#[derive(Clone)]
pub struct ProxyLiveHandle {
    in_flight: InFlightMap,
}

impl ProxyLiveHandle {
    pub fn in_flight_snapshot(&self) -> Option<InFlightSnapshot> {
        let g = self.in_flight.lock().ok()?;
        let call = g.values().max_by(|a, b| {
            a.streamed_tokens
                .cmp(&b.streamed_tokens)
                .then_with(|| b.started_at.cmp(&a.started_at))
        })?;
        let live_decode_tok_s = call.first_token_at.and_then(|t_ft| {
            let gen_secs = t_ft.elapsed().as_secs_f64();
            if call.streamed_tokens > 1 && gen_secs > 0.1 {
                Some((call.streamed_tokens - 1) as f64 / gen_secs)
            } else {
                None
            }
        });
        Some(InFlightSnapshot {
            turn_idx: call.seq_idx,
            elapsed_secs: call.started_at.elapsed().as_secs_f64(),
            streamed_tokens: call.streamed_tokens,
            live_decode_tok_s,
        })
    }
}

struct InFlightGuard {
    map: InFlightMap,
    seq_idx: u32,
}

impl InFlightGuard {
    fn begin(map: InFlightMap, seq_idx: u32, started_at: Instant) -> Self {
        if let Ok(mut g) = map.lock() {
            g.insert(
                seq_idx,
                InFlightCall {
                    seq_idx,
                    started_at,
                    first_token_at: None,
                    streamed_tokens: 0,
                },
            );
        }
        Self { map, seq_idx }
    }

    fn update(&self, streamed_tokens: u64, first_token_at: Option<Instant>) {
        if let Ok(mut g) = self.map.lock()
            && let Some(call) = g.get_mut(&self.seq_idx)
        {
            call.streamed_tokens = streamed_tokens;
            if call.first_token_at.is_none() {
                call.first_token_at = first_token_at;
            }
        }
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        if let Ok(mut g) = self.map.lock() {
            g.remove(&self.seq_idx);
        }
    }
}

struct ProxyState {
    run_id: String,
    upstream_base: String,
    client: reqwest::Client,
    settings: RunSettings,
    loop_limits: LoopLimits,
    trace_file: Mutex<fs::File>,
    /// Where the trace lives; a lost turn's request is saved beside it.
    trace_dir: PathBuf,
    db: Option<Db>,
    seq_counter: AtomicU32,
    acc: Mutex<ProxyAccumulator>,
    in_flight: InFlightMap,
    loop_aborted: AtomicBool,
    turn_limited: Arc<AtomicBool>,
    upstream_aborted: Arc<AtomicBool>,
    loop_abort_notify: Arc<Notify>,
    cancel_notify: Arc<Notify>,
    on_turn: Option<TurnCallback>,
    clock: Option<Arc<crate::budget::RunClock>>,
}

pub struct RunProxyHandle {
    sock_path: PathBuf,
    shutdown_tx: Option<oneshot::Sender<()>>,
    join_handle: Option<tokio::task::JoinHandle<()>>,
    state: Arc<ProxyState>,
    pub stop: ProxyStop,
}

/// Bind `sock_path` so that the socket's name gives nothing away about the host. Linux creates
/// the server end of each connection in the connecting process's network namespace and names
/// it after the listener, so the sandbox can read the bound name in its /proc/net/unix; bound
/// by its real path, that names the host's home and data directories. Binding through a
/// descriptor of the socket's directory (`/proc/self/fd/N/proxy.sock`) creates the same file
/// but records only that neutral name.
fn bind_without_host_path(sock_path: &Path) -> Result<UnixListener> {
    let dir = sock_path
        .parent()
        .context("proxy socket path has no directory")?;
    let file = sock_path
        .file_name()
        .context("proxy socket path has no file name")?;
    let dir_fd = fs::File::open(dir).with_context(|| format!("opening {}", dir.display()))?;
    let via_fd = Path::new("/proc/self/fd")
        .join(dir_fd.as_raw_fd().to_string())
        .join(file);
    Ok(UnixListener::bind(via_fd)?)
}

impl RunProxyHandle {
    #[allow(clippy::too_many_arguments)]
    pub async fn start(
        run_id: String,
        sock_path: PathBuf,
        upstream_base: String,
        trace_path: PathBuf,
        settings: RunSettings,
        loop_limits: LoopLimits,
        db: Option<Db>,
        on_turn: Option<TurnCallback>,
        clock: Option<Arc<crate::budget::RunClock>>,
    ) -> Result<Self> {
        if let Some(p) = sock_path.parent() {
            fs::create_dir_all(p)?;
        }
        if let Some(p) = trace_path.parent() {
            fs::create_dir_all(p)?;
        }
        if sock_path.exists() {
            let _ = fs::remove_file(&sock_path);
        }

        let listener = bind_without_host_path(&sock_path)
            .with_context(|| format!("binding proxy socket {}", sock_path.display()))?;
        fs::set_permissions(&sock_path, fs::Permissions::from_mode(0o600))?;

        let trace_file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&trace_path)
            .with_context(|| format!("opening proxy trace {}", trace_path.display()))?;

        let client = reqwest::Client::builder().tcp_nodelay(true).build()?;

        let loop_abort_notify = Arc::new(Notify::new());
        let turn_limited = Arc::new(AtomicBool::new(false));
        let upstream_aborted = Arc::new(AtomicBool::new(false));
        let cancel_notify = Arc::new(Notify::new());
        let state = Arc::new(ProxyState {
            run_id,
            upstream_base: upstream_base.trim_end_matches('/').to_string(),
            client,
            settings,
            loop_limits,
            trace_file: Mutex::new(trace_file),
            trace_dir: trace_path
                .parent()
                .map(Path::to_path_buf)
                .unwrap_or_default(),
            db,
            seq_counter: AtomicU32::new(0),
            acc: Mutex::new(ProxyAccumulator::default()),
            in_flight: Arc::new(Mutex::new(HashMap::new())),
            loop_aborted: AtomicBool::new(false),
            turn_limited: turn_limited.clone(),
            upstream_aborted: upstream_aborted.clone(),
            loop_abort_notify: loop_abort_notify.clone(),
            cancel_notify,
            on_turn,
            clock,
        });

        let app = Router::new()
            .fallback(any(handle_proxy_request))
            .with_state(state.clone());

        let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
        let join_handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app)
                .with_graceful_shutdown(async move {
                    let _ = shutdown_rx.await;
                })
                .await;
        });

        Ok(Self {
            sock_path,
            shutdown_tx: Some(shutdown_tx),
            join_handle: Some(join_handle),
            state,
            stop: ProxyStop {
                notify: loop_abort_notify,
                turn_limited,
                upstream_dead: upstream_aborted,
            },
        })
    }

    pub fn live_handle(&self) -> ProxyLiveHandle {
        ProxyLiveHandle {
            in_flight: self.state.in_flight.clone(),
        }
    }

    #[cfg(test)]
    pub fn is_loop_aborted(&self) -> bool {
        self.state.loop_aborted.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub fn is_turn_limited(&self) -> bool {
        self.stop.turn_limited()
    }

    pub async fn stop_and_summarize(mut self) -> ProxySummary {
        self.state.cancel_notify.notify_waiters();
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        if let Some(jh) = self.join_handle.take() {
            let _ = tokio::time::timeout(std::time::Duration::from_millis(500), jh).await;
        }
        let _ = fs::remove_file(&self.sock_path);
        let acc = self.state.acc.lock().unwrap();
        ProxySummary {
            ttft_p50_ms: median(acc.ttfts.clone()),
            prefill_tok_s: median(acc.prefills.clone()),
            decode_tok_s: median(acc.decodes.clone()),
            total_input_tokens: acc.total_input_tokens,
            total_output_tokens: acc.total_output_tokens,
            total_reason_tokens: acc.total_reason_tokens,
            total_requests: acc.total_requests,
            total_tool_calls: acc.total_tool_calls,
            valid_tool_calls: acc.valid_tool_calls,
            malformed_tool_calls: acc.malformed_tool_calls,
            repeated_cmd_loops: acc.repeated_cmd_loops,
            loop_aborted: self.state.loop_aborted.load(Ordering::Relaxed),
            turn_limited: self.state.turn_limited.load(Ordering::Relaxed),
            upstream_errors: acc.upstream_errors,
            upstream_aborted: self.state.upstream_aborted.load(Ordering::Relaxed),
            prompt_cached_tokens: acc.prompt_cached_tokens,
            prompt_processed_tokens: acc.prompt_processed_tokens,
            cache_checked_turns: acc.cache_checked_turns,
            cache_loss_turns: acc.cache_loss_turns,
        }
    }
}

impl Drop for RunProxyHandle {
    fn drop(&mut self) {
        self.state.cancel_notify.notify_waiters();
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        let _ = fs::remove_file(&self.sock_path);
    }
}

/// Detect OpenCode's background UI session-title generator request (no tools, system/user
/// prompt asking to name the conversation / reply with only a title). Short-circuiting this
/// in the proxy prevents reasoning models from burning slot 0 on a 16K-45K token title
/// thinking loop and starving the real coding turn.
fn is_title_generator_request(val: &serde_json::Value, has_tools: bool) -> bool {
    if has_tools {
        return false;
    }
    let Some(msgs) = val.get("messages").and_then(|m| m.as_array()) else {
        return false;
    };
    for m in msgs {
        let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("");
        let mut text = String::new();
        if let Some(s) = m.get("content").and_then(|c| c.as_str()) {
            text.push_str(s);
        } else if let Some(parts) = m.get("content").and_then(|c| c.as_array()) {
            for p in parts {
                if let Some(s) = p.get("text").and_then(|t| t.as_str()) {
                    text.push_str(s);
                    text.push(' ');
                }
            }
        }
        let low = text.to_ascii_lowercase();
        if (role == "system" || role == "developer")
            && (low.contains("you name conversations")
                || low.contains("reply with a title")
                || low.contains("title generator")
                || low.contains("generate a title"))
        {
            return true;
        }
        if role == "user" && low.contains("reply with only the title") {
            return true;
        }
    }
    false
}

fn synthetic_title_response(is_stream: bool, model: &str) -> Response {
    if is_stream {
        let c1 = serde_json::json!({
            "id": "chatcmpl-ms-title",
            "object": "chat.completion.chunk",
            "model": model,
            "choices": [{
                "index": 0,
                "delta": {"role": "assistant", "content": "Coding task"},
                "finish_reason": serde_json::Value::Null
            }]
        });
        let c2 = serde_json::json!({
            "id": "chatcmpl-ms-title",
            "object": "chat.completion.chunk",
            "model": model,
            "choices": [{
                "index": 0,
                "delta": {},
                "finish_reason": "stop"
            }]
        });
        let body = format!("data: {c1}\n\ndata: {c2}\n\ndata: [DONE]\n\n");
        let mut headers = HeaderMap::new();
        headers.insert(
            HeaderName::from_static("content-type"),
            HeaderValue::from_static("text/event-stream"),
        );
        (StatusCode::OK, headers, body).into_response()
    } else {
        let body = serde_json::json!({
            "id": "chatcmpl-ms-title",
            "object": "chat.completion",
            "model": model,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "Coding task"},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 0, "completion_tokens": 2, "total_tokens": 2}
        });
        (StatusCode::OK, axum::Json(body)).into_response()
    }
}

async fn handle_proxy_request(State(st): State<Arc<ProxyState>>, req: Request) -> Response {
    let method = req.method().clone();
    let path_and_q = req
        .uri()
        .path_and_query()
        .map(|pq| pq.as_str())
        .unwrap_or("/")
        .to_string();
    let is_chat =
        path_and_q.ends_with("/chat/completions") || path_and_q.contains("/chat/completions?");

    let body_bytes = match axum::body::to_bytes(req.into_body(), 64 * 1024 * 1024).await {
        Ok(b) => b,
        Err(e) => {
            return (
                StatusCode::BAD_REQUEST,
                format!("proxy body read error: {e}"),
            )
                .into_response();
        }
    };

    if !is_chat {
        return forward_passthrough(&st, method, &path_and_q, body_bytes).await;
    }

    handle_chat_completion(st, &path_and_q, body_bytes).await
}

async fn forward_passthrough(
    st: &ProxyState,
    method: axum::http::Method,
    path_and_q: &str,
    body: Bytes,
) -> Response {
    let url = format!("{}{}", st.upstream_base, path_and_q);
    let mut rb = st.client.request(method, &url);
    if !body.is_empty() {
        rb = rb
            .header("content-type", "application/json")
            .body(body.to_vec());
    }
    match rb.send().await {
        Ok(resp) => {
            let status = resp.status();
            let ctype = resp
                .headers()
                .get("content-type")
                .cloned()
                .unwrap_or_else(|| HeaderValue::from_static("application/json"));
            let bytes = resp.bytes().await.unwrap_or_default();
            let mut headers = HeaderMap::new();
            headers.insert(HeaderName::from_static("content-type"), ctype);
            (status, headers, bytes).into_response()
        }
        Err(e) => (StatusCode::BAD_GATEWAY, format!("upstream error: {e}")).into_response(),
    }
}

#[derive(Default)]
struct StreamParseState {
    t_first_token: Option<Instant>,
    content: String,
    reasoning: String,
    tool_calls: HashMap<usize, (String, String)>, // index -> (name, args)
    prompt_tokens: Option<u64>,
    completion_tokens: Option<u64>,
    reasoning_tokens: Option<u64>,
    prefill_tok_s: Option<f64>,
    decode_tok_s: Option<f64>,
    sse_buffer: String,
    chunk_count: u64,
    /// Streamed reasoning pieces: llama.cpp sends about one per generated token, but may join
    /// several in one piece (e.g. text held back as possible markup), so this is a lower bound.
    reasoning_chunks: u64,
    prompt_cache: PromptCache,
    prompt_ms: Option<f64>,
    predicted_ms: Option<f64>,
    finish_reason: Option<String>,
}

impl StreamParseState {
    fn feed_bytes(&mut self, chunk: &[u8]) {
        self.sse_buffer.push_str(&String::from_utf8_lossy(chunk));
        while let Some(pos) = self.sse_buffer.find('\n') {
            let line = self.sse_buffer[..pos].trim_end_matches('\r').to_string();
            self.sse_buffer.drain(..=pos);
            self.parse_sse_line(&line);
        }
    }

    fn parse_sse_line(&mut self, line: &str) {
        let Some(data) = line.strip_prefix("data:") else {
            return;
        };
        let data = data.trim();
        if data.is_empty() || data == "[DONE]" {
            return;
        }
        let Ok(val) = serde_json::from_str::<serde_json::Value>(data) else {
            return;
        };

        if let Some(fr) = val
            .get("choices")
            .and_then(|c| c.as_array())
            .and_then(|a| a.first())
            .and_then(|c| c.get("finish_reason"))
            .and_then(|v| v.as_str())
        {
            self.finish_reason = Some(fr.to_string());
        }
        if let Some(choices) = val.get("choices").and_then(|c| c.as_array())
            && let Some(delta) = choices.first().and_then(|c| c.get("delta"))
        {
            let mut saw_token = false;
            if let Some(s) = delta.get("content").and_then(|v| v.as_str())
                && !s.is_empty()
            {
                self.content.push_str(s);
                saw_token = true;
            }
            if let Some(s) = delta.get("reasoning_content").and_then(|v| v.as_str())
                && !s.is_empty()
            {
                self.reasoning.push_str(s);
                self.reasoning_chunks += 1;
                saw_token = true;
            }
            if let Some(tcs) = delta.get("tool_calls").and_then(|v| v.as_array()) {
                for tc in tcs {
                    let idx = tc.get("index").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                    let entry = self.tool_calls.entry(idx).or_default();
                    if let Some(func) = tc.get("function") {
                        if let Some(n) = func.get("name").and_then(|v| v.as_str())
                            && !n.is_empty()
                        {
                            entry.0.push_str(n);
                            saw_token = true;
                        }
                        if let Some(a) = func.get("arguments").and_then(|v| v.as_str())
                            && !a.is_empty()
                        {
                            entry.1.push_str(a);
                            saw_token = true;
                        }
                    }
                }
            }
            if saw_token {
                self.chunk_count += 1;
                if self.t_first_token.is_none() {
                    self.t_first_token = Some(Instant::now());
                }
            }
        }

        extract_usage_and_timings(
            &val,
            &mut self.prompt_tokens,
            &mut self.completion_tokens,
            &mut self.reasoning_tokens,
            &mut self.prefill_tok_s,
            &mut self.decode_tok_s,
        );
        self.prompt_cache = self.prompt_cache.merge(PromptCache::from_timings(&val));
        let (p, g) = crate::budget::llama_service_ms(&val);
        self.prompt_ms = p.or(self.prompt_ms);
        self.predicted_ms = g.or(self.predicted_ms);
    }
}

fn extract_usage_and_timings(
    val: &serde_json::Value,
    prompt_tokens: &mut Option<u64>,
    completion_tokens: &mut Option<u64>,
    reasoning_tokens: &mut Option<u64>,
    prefill_tok_s: &mut Option<f64>,
    decode_tok_s: &mut Option<f64>,
) {
    if let Some(usage) = val.get("usage") {
        if let Some(p) = usage.get("prompt_tokens").and_then(|v| v.as_u64()) {
            *prompt_tokens = Some(p);
        }
        if let Some(c) = usage.get("completion_tokens").and_then(|v| v.as_u64()) {
            *completion_tokens = Some(c);
        }
        if let Some(r) = usage
            .get("completion_tokens_details")
            .and_then(|d| d.get("reasoning_tokens"))
            .and_then(|v| v.as_u64())
        {
            *reasoning_tokens = Some(r);
        }
    }
    if let Some(timings) = val.get("timings") {
        if let Some(p) = timings.get("prompt_per_second").and_then(|v| v.as_f64())
            && p.is_finite()
            && p > 0.0
        {
            *prefill_tok_s = Some(p);
        }
        if let Some(d) = timings.get("predicted_per_second").and_then(|v| v.as_f64())
            && d.is_finite()
            && d > 0.0
        {
            *decode_tok_s = Some(d);
        }
        if prompt_tokens.is_none()
            && let Some(n) = timings.get("prompt_n").and_then(|v| v.as_u64())
        {
            *prompt_tokens = Some(n);
        }
        if completion_tokens.is_none()
            && let Some(n) = timings.get("predicted_n").and_then(|v| v.as_u64())
        {
            *completion_tokens = Some(n);
        }
    }
}

async fn handle_chat_completion(
    st: Arc<ProxyState>,
    path_and_q: &str,
    body_bytes: Bytes,
) -> Response {
    let mut known_tools = HashSet::new();
    let mut is_stream = false;
    let outbound_body: Vec<u8> = match serde_json::from_slice::<serde_json::Value>(&body_bytes) {
        Ok(mut val) => {
            let has_tools = val
                .get("tools")
                .and_then(|v| v.as_array())
                .map(|a| !a.is_empty())
                .unwrap_or(false);
            is_stream = val.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
            if is_title_generator_request(&val, has_tools) {
                let model = val
                    .get("model")
                    .and_then(|v| v.as_str())
                    .unwrap_or("modelseek");
                return synthetic_title_response(is_stream, model);
            }
            if let Some(obj) = val.as_object_mut() {
                if let Some(tools) = obj.get("tools").and_then(|v| v.as_array()) {
                    for t in tools {
                        if let Some(name) = t
                            .get("function")
                            .and_then(|f| f.get("name"))
                            .and_then(|v| v.as_str())
                        {
                            known_tools.insert(name.to_string());
                        }
                    }
                }
                apply_run_settings(obj, &st.settings);
                // Cap max_tokens when a request sets no limit at all, so a single runaway
                // thinking loop cannot stall a run for hundreds of thousands of tokens.
                // opencode sends its own (max_completion_tokens = opencode.json limit.output).
                if !obj.contains_key("max_tokens") && !obj.contains_key("max_completion_tokens") {
                    obj.insert("max_tokens".to_string(), serde_json::json!(16_384));
                }
                if is_stream {
                    obj.entry("stream_options")
                        .or_insert_with(|| serde_json::json!({"include_usage": true}));
                }
            }
            serde_json::to_vec(&val).unwrap_or_else(|_| body_bytes.to_vec())
        }
        Err(_) => body_bytes.to_vec(),
    };
    let outbound_body = Bytes::from(outbound_body);

    let seq_idx = st.seq_counter.fetch_add(1, Ordering::Relaxed);
    let started_at_ms = Utc::now().timestamp_millis();
    let t_start = Instant::now();
    // Charged on the run's normalized clock; a call that ends early (error, cancel) is charged
    // at real time when the guard drops.
    let llm_call = st.clock.as_ref().map(|c| c.begin(seq_idx));
    let in_flight_guard = InFlightGuard::begin(st.in_flight.clone(), seq_idx, t_start);

    let url = format!("{}{}", st.upstream_base, path_and_q);
    let send_fut = st
        .client
        .post(&url)
        .header("content-type", "application/json")
        .body(outbound_body.clone())
        .send();
    let resp = tokio::select! {
        biased;
        _ = st.cancel_notify.notified() => {
            return (StatusCode::SERVICE_UNAVAILABLE, "proxy cancelled").into_response();
        }
        res = send_fut => match res {
            Ok(r) => r,
            Err(e) => {
                record_turn(
                    &st,
                    seq_idx,
                    started_at_ms,
                    502,
                    None,
                    t_start.elapsed().as_secs_f64() * 1000.0,
                    None,
                    None,
                    None,
                    None,
                    None,
                    &[],
                    "",
                    "",
                    PromptCache::default(),
                    &known_tools,
                    serde_json::Map::new(),
                )
                .await;
                return (StatusCode::BAD_GATEWAY, format!("upstream error: {e}")).into_response();
            }
        }
    };

    let status = resp.status();
    let http_status = status.as_u16();
    let content_type = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/json")
        .to_string();

    if is_stream && content_type.contains("text/event-stream") {
        let mut upstream_stream = resp.bytes_stream();
        let st_bg = st.clone();
        let request_body = outbound_body.clone();
        let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(64);

        tokio::spawn(async move {
            let mut parser = StreamParseState::default();
            let mut stream_err = false;
            let mut last_reported_chunks = 0_u64;
            loop {
                let next_item = tokio::select! {
                    biased;
                    _ = st_bg.cancel_notify.notified() => break,
                    item = upstream_stream.next() => item,
                };
                let Some(item) = next_item else {
                    break;
                };
                match item {
                    Ok(chunk) => {
                        parser.feed_bytes(&chunk);
                        if parser.chunk_count != last_reported_chunks {
                            last_reported_chunks = parser.chunk_count;
                            in_flight_guard.update(parser.chunk_count, parser.t_first_token);
                        }
                        if tx.send(Ok(chunk)).await.is_err() {
                            break;
                        }
                    }
                    Err(e) => {
                        stream_err = true;
                        let _ = tx.send(Err(std::io::Error::other(e.to_string()))).await;
                        break;
                    }
                }
            }
            drop(in_flight_guard);
            let total_ms = t_start.elapsed().as_secs_f64() * 1000.0;
            let ttft_ms = parser
                .t_first_token
                .map(|t| t.duration_since(t_start).as_secs_f64() * 1000.0);
            let completion_tokens = parser.completion_tokens.or({
                if parser.chunk_count > 0 {
                    Some(parser.chunk_count)
                } else {
                    None
                }
            });
            // llama.cpp reports no reasoning-token count; count the streamed pieces instead (a
            // lower bound: a piece can carry several tokens).
            let reasoning_tokens = parser
                .reasoning_tokens
                .or((parser.reasoning_chunks > 0).then_some(parser.reasoning_chunks));
            let decode_tok_s = parser.decode_tok_s.or_else(|| {
                let toks = completion_tokens?;
                let t_ft = parser.t_first_token?;
                let gen_secs = t_ft.elapsed().as_secs_f64();
                if toks > 1 && gen_secs > 0.005 {
                    Some((toks - 1) as f64 / gen_secs)
                } else {
                    None
                }
            });
            let mut tcs: Vec<(usize, (String, String))> = parser.tool_calls.into_iter().collect();
            tcs.sort_by_key(|(idx, _)| *idx);
            let calls: Vec<(String, String)> = tcs.into_iter().map(|(_, v)| v).collect();

            if let Some(call) = llm_call {
                call.finish(&crate::budget::CallTiming {
                    total_ms,
                    ttft_ms,
                    prompt_ms: parser.prompt_ms,
                    predicted_ms: parser.predicted_ms,
                    prefill_tok_s: parser.prefill_tok_s,
                    decode_tok_s,
                });
            }
            let end_fields = lost_turn_fields(
                &st_bg,
                seq_idx,
                &request_body,
                parser.finish_reason.is_some(),
                &parser.reasoning,
                turn_end_fields(
                    parser.finish_reason.as_deref(),
                    &parser.content,
                    &parser.reasoning,
                    &calls,
                ),
            )
            .await;
            let recorded_status = if stream_err { 502 } else { http_status };
            record_turn(
                &st_bg,
                seq_idx,
                started_at_ms,
                recorded_status,
                ttft_ms,
                total_ms,
                parser.prompt_tokens,
                completion_tokens,
                reasoning_tokens,
                parser.prefill_tok_s,
                decode_tok_s,
                &calls,
                &parser.content,
                &parser.reasoning,
                parser.prompt_cache,
                &known_tools,
                end_fields,
            )
            .await;
        });

        let body_stream = tokio_stream::wrappers::ReceiverStream::new(rx);
        let mut headers = HeaderMap::new();
        headers.insert(
            HeaderName::from_static("content-type"),
            HeaderValue::from_str(&content_type)
                .unwrap_or_else(|_| HeaderValue::from_static("text/event-stream")),
        );
        headers.insert(
            HeaderName::from_static("cache-control"),
            HeaderValue::from_static("no-cache"),
        );
        return (status, headers, Body::from_stream(body_stream)).into_response();
    }

    // Non-streaming JSON response
    let bytes = resp.bytes().await.unwrap_or_default();
    drop(in_flight_guard);
    let total_ms = t_start.elapsed().as_secs_f64() * 1000.0;
    let mut prompt_tokens = None;
    let mut completion_tokens = None;
    let mut reasoning_tokens = None;
    let mut prefill_tok_s = None;
    let mut decode_tok_s = None;
    let mut calls = Vec::new();
    let mut content = String::new();
    let mut reasoning = String::new();
    let mut finish_reason: Option<String> = None;
    let mut service_ms = (None, None);
    let mut prompt_cache = PromptCache::default();

    if let Ok(val) = serde_json::from_slice::<serde_json::Value>(&bytes) {
        service_ms = crate::budget::llama_service_ms(&val);
        prompt_cache = PromptCache::from_timings(&val);
        extract_usage_and_timings(
            &val,
            &mut prompt_tokens,
            &mut completion_tokens,
            &mut reasoning_tokens,
            &mut prefill_tok_s,
            &mut decode_tok_s,
        );
        let choice = val
            .get("choices")
            .and_then(|c| c.as_array())
            .and_then(|a| a.first());
        finish_reason = choice
            .and_then(|c| c.get("finish_reason"))
            .and_then(|v| v.as_str())
            .map(str::to_string);
        if let Some(msg) = choice.and_then(|c| c.get("message")) {
            if let Some(s) = msg.get("content").and_then(|v| v.as_str()) {
                content = s.to_string();
            }
            if let Some(s) = msg.get("reasoning_content").and_then(|v| v.as_str()) {
                reasoning = s.to_string();
            }
            if let Some(tcs) = msg.get("tool_calls").and_then(|v| v.as_array()) {
                for tc in tcs {
                    let name = tc
                        .get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    let args = tc
                        .get("function")
                        .and_then(|f| f.get("arguments"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    calls.push((name, args));
                }
            }
        }
    }

    if let Some(call) = llm_call {
        call.finish(&crate::budget::CallTiming {
            total_ms,
            ttft_ms: None,
            prompt_ms: service_ms.0,
            predicted_ms: service_ms.1,
            prefill_tok_s,
            decode_tok_s,
        });
    }
    record_turn(
        &st,
        seq_idx,
        started_at_ms,
        http_status,
        Some(total_ms),
        total_ms,
        prompt_tokens,
        completion_tokens,
        reasoning_tokens,
        prefill_tok_s,
        decode_tok_s,
        &calls,
        &content,
        &reasoning,
        prompt_cache,
        &known_tools,
        lost_turn_fields(
            &st,
            seq_idx,
            &outbound_body,
            finish_reason.is_some(),
            &reasoning,
            turn_end_fields(finish_reason.as_deref(), &content, &reasoning, &calls),
        )
        .await,
    )
    .await;

    let mut headers = HeaderMap::new();
    headers.insert(
        HeaderName::from_static("content-type"),
        HeaderValue::from_str(&content_type)
            .unwrap_or_else(|_| HeaderValue::from_static("application/json")),
    );
    (status, headers, bytes).into_response()
}

/// How much of a lost turn's unstreamed text the trace line quotes.
const UNSTREAMED_HEAD_CHARS: usize = 2000;

/// For a turn that [ended in its reasoning](ended_in_reasoning) (marked in `end_fields`) and
/// that the server finished, keep what is needed to see what the model really wrote; other
/// turns save nothing (a stream cut before its finish chunk neither: its record must not wait
/// on the server, and what it generated after the cut is not what the client was denied). llama-server
/// can generate more than it streams (completion tokens counted, text never sent), and that
/// text is recorded nowhere else. Saved beside the trace and named in its line:
/// - `request_saved`: `lost_turn_<seq>.request.json`, the exact request sent upstream (the
///   client's, with the run's settings and seed applied), for a replay;
/// - `generated_saved`: `lost_turn_<seq>.generated.txt`, the raw text the server generated,
///   read from its /slots endpoint (slots debug mode), with `unstreamed_chars` and
///   `unstreamed_head`, the part after the streamed reasoning; or `generated_unavailable`,
///   why it could not be read.
async fn lost_turn_fields(
    st: &ProxyState,
    seq_idx: u32,
    request: &[u8],
    finished: bool,
    reasoning: &str,
    mut end_fields: serde_json::Map<String, serde_json::Value>,
) -> serde_json::Map<String, serde_json::Value> {
    if !finished || end_fields.get("ended_in_reasoning") != Some(&serde_json::Value::Bool(true)) {
        return end_fields;
    }
    let name = format!("lost_turn_{seq_idx}.request.json");
    if tokio::fs::write(st.trace_dir.join(&name), request)
        .await
        .is_ok()
    {
        end_fields.insert("request_saved".into(), name.into());
    }
    match last_generation(st, reasoning).await {
        Ok((generated, streamed_end)) => {
            let name = format!("lost_turn_{seq_idx}.generated.txt");
            if tokio::fs::write(st.trace_dir.join(&name), &generated)
                .await
                .is_ok()
            {
                end_fields.insert("generated_saved".into(), name.into());
            }
            let unstreamed = &generated[streamed_end..];
            end_fields.insert("unstreamed_chars".into(), unstreamed.chars().count().into());
            end_fields.insert(
                "unstreamed_head".into(),
                unstreamed
                    .chars()
                    .take(UNSTREAMED_HEAD_CHARS)
                    .collect::<String>()
                    .into(),
            );
        }
        Err(why) => {
            end_fields.insert("generated_unavailable".into(), why.into());
        }
    }
    end_fields
}

/// The raw text of the server's last generation (GET /slots, slots debug mode), checked to be
/// this turn's: it must contain the end of the reasoning that was streamed. Returns it and the
/// byte offset where the streamed part ends.
async fn last_generation(
    st: &ProxyState,
    reasoning: &str,
) -> std::result::Result<(String, usize), String> {
    let slots: serde_json::Value = st
        .client
        .get(format!("{}/slots", st.upstream_base))
        .timeout(std::time::Duration::from_secs(10))
        .send()
        .await
        .and_then(reqwest::Response::error_for_status)
        .map_err(|e| format!("GET /slots: {e}"))?
        .json()
        .await
        .map_err(|e| format!("GET /slots: {e}"))?;
    let generations: Vec<&str> = slots
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|s| s.get("generated").and_then(|g| g.as_str()))
        .filter(|g| !g.is_empty())
        .collect();
    if generations.is_empty() {
        return Err("the server keeps no generated text (slots debug mode off)".into());
    }
    generations
        .iter()
        .find_map(|g| streamed_end(g, reasoning).map(|end| (g.to_string(), end)))
        .ok_or_else(|| "the server's slot holds another generation".into())
}

/// Where the streamed `reasoning` ends in the raw `generated` text, if it is this turn's.
/// The raw text is the reasoning (perhaps with whitespace the parser trimmed) and then what
/// was not streamed, which in a looping turn can repeat the reasoning's end: so the first
/// match counts, of the whole reasoning, else of its last 200 characters searched from where
/// the reasoning would end at the earliest. None if there is nothing to check against.
fn streamed_end(generated: &str, reasoning: &str) -> Option<usize> {
    let reasoning = reasoning.trim();
    if reasoning.is_empty() {
        return None;
    }
    if let Some(at) = generated.find(reasoning) {
        return Some(at + reasoning.len());
    }
    let tail_start = reasoning
        .char_indices()
        .rev()
        .nth(199)
        .map_or(0, |(i, _)| i);
    let tail = &reasoning[tail_start..];
    let mut from = tail_start.min(generated.len());
    while !generated.is_char_boundary(from) {
        from -= 1;
    }
    generated[from..]
        .find(tail)
        .map(|at| from + at + tail.len())
}

/// How many trailing characters of a cut-off response the trace keeps.
const CUT_OFF_TAIL_CHARS: usize = 4000;

/// How llama.cpp served a call's prompt (`timings.cache_n` / `timings.prompt_n`): tokens reused
/// from its prompt cache and tokens it processed. Absent when the server does not report them.
#[derive(Debug, Clone, Copy, Default)]
struct PromptCache {
    cached: Option<u64>,
    processed: Option<u64>,
}

impl PromptCache {
    fn from_timings(val: &serde_json::Value) -> Self {
        let get = |k: &str| {
            val.get("timings")
                .and_then(|t| t.get(k))
                .and_then(|v| v.as_u64())
        };
        Self {
            cached: get("cache_n"),
            processed: get("prompt_n"),
        }
    }

    /// Fill in what a later chunk reports, keeping what an earlier one did.
    fn merge(self, later: Self) -> Self {
        Self {
            cached: later.cached.or(self.cached),
            processed: later.processed.or(self.processed),
        }
    }

    /// The whole prompt (reused + processed), when the server reported both parts.
    fn prompt_tokens(self) -> Option<u64> {
        Some(self.cached? + self.processed?)
    }
}

/// Raw tool-call markup (Qwen XML or Hermes JSON style) in text the server did not parse.
fn has_tool_call_markup(s: &str) -> bool {
    s.contains("<tool_call>") || s.contains("<function=") || s.contains("\"tool_call\"")
}

/// The turn produced reasoning and nothing else: no text, no parsed tool call. The agent
/// never shows reasoning, so to it the turn is empty and the session ends with no patch.
/// Observed on Qwen4 across quants (UD-IQ3_XXS, UD-Q4_K_M, Q8_0) when the model emits an EOS
/// token mid-thought inside `<think>` (`finish_reason: "stop"`, `truncated = 0`, ending
/// mid-sentence or mid-word; `qwen4exp` ships `<|endoftext|>`/248044 alongside
/// `<|im_end|>`/248046), and also covers unclosed `<think>` blocks whose tool-call markup
/// stays in `reasoning_content` (llama.cpp #20809).
fn ended_in_reasoning(content: &str, reasoning: &str, tool_calls: &[(String, String)]) -> bool {
    tool_calls.is_empty() && content.trim().is_empty() && !reasoning.trim().is_empty()
}

fn tail_chars(s: &str, n: usize) -> String {
    let skip = s.chars().count().saturating_sub(n);
    s.chars().skip(skip).collect()
}

/// Trace fields describing how a response ended: always its `finish_reason`, and for a
/// response cut off at the output limit (`length`) the tail of its text, its reasoning and its
/// last tool call's arguments, so runaway repetition can be told from real work. A response
/// that [ended in its reasoning](ended_in_reasoning) is marked and keeps its reasoning's
/// tail too, whatever its finish reason (or none, for a cut stream), since nothing else
/// records what the model wrote.
fn turn_end_fields(
    finish_reason: Option<&str>,
    content: &str,
    reasoning: &str,
    tool_calls: &[(String, String)],
) -> serde_json::Map<String, serde_json::Value> {
    let mut m = serde_json::Map::new();
    if ended_in_reasoning(content, reasoning, tool_calls) {
        m.insert("ended_in_reasoning".into(), true.into());
        m.insert(
            "reasoning_tail".into(),
            tail_chars(reasoning, CUT_OFF_TAIL_CHARS).into(),
        );
    }
    let Some(fr) = finish_reason else {
        return m;
    };
    m.insert("finish_reason".into(), fr.into());
    if fr == "length" {
        m.insert(
            "content_tail".into(),
            tail_chars(content, CUT_OFF_TAIL_CHARS).into(),
        );
        m.insert(
            "reasoning_tail".into(),
            tail_chars(reasoning, CUT_OFF_TAIL_CHARS).into(),
        );
        if let Some((name, args)) = tool_calls.last() {
            m.insert(
                "tool_call_tail".into(),
                serde_json::json!({
                    "name": name,
                    "args_tail": tail_chars(args, CUT_OFF_TAIL_CHARS),
                }),
            );
        }
    }
    m
}

#[allow(clippy::too_many_arguments)]
async fn record_turn(
    st: &ProxyState,
    seq_idx: u32,
    started_at_ms: i64,
    http_status: u16,
    ttft_ms: Option<f64>,
    duration_ms: f64,
    prompt_tokens: Option<u64>,
    completion_tokens: Option<u64>,
    reasoning_tokens: Option<u64>,
    prefill_tok_s: Option<f64>,
    decode_tok_s: Option<f64>,
    tool_calls: &[(String, String)],
    content: &str,
    reasoning: &str,
    prompt_cache: PromptCache,
    known_tools: &HashSet<String>,
    end_fields: serde_json::Map<String, serde_json::Value>,
) {
    let mut valid_count = 0_u64;
    let mut malformed_count = 0_u64;

    for (name, args) in tool_calls {
        let name_ok = !name.is_empty() && (known_tools.is_empty() || known_tools.contains(name));
        let args_ok =
            args.trim().is_empty() || serde_json::from_str::<serde_json::Value>(args).is_ok();
        if name_ok && args_ok {
            valid_count += 1;
        } else {
            malformed_count += 1;
        }
    }

    // Detect leaked raw tool-call syntax when tool_calls is empty: in the text, or stranded
    // in the reasoning of a turn that produced nothing else (markup the model merely mentions
    // while thinking, next to a real answer, is not a call).
    let reasoning_only = ended_in_reasoning(content, reasoning, tool_calls);
    if tool_calls.is_empty() && !known_tools.is_empty() {
        let leaked =
            has_tool_call_markup(content) || (reasoning_only && has_tool_call_markup(reasoning));
        if leaked {
            malformed_count += 1;
        }
    }

    let any_malformed = malformed_count > 0;
    let total_tcs = tool_calls.len() as u64;
    let sig = if !tool_calls.is_empty() {
        Some(
            tool_calls
                .iter()
                .map(|(n, a)| format!("{n}:{a}"))
                .collect::<Vec<_>>()
                .join("|"),
        )
    } else {
        None
    };

    let mut loop_triggered = false;
    let mut turn_limit_reached = false;
    let mut upstream_abort_triggered = false;
    {
        let mut acc = st.acc.lock().unwrap();
        acc.total_requests += 1;
        if http_status == 502 {
            acc.upstream_errors += 1;
            acc.consecutive_upstream_errors = acc.consecutive_upstream_errors.saturating_add(1);
            if acc.consecutive_upstream_errors >= MAX_CONSECUTIVE_UPSTREAM_ERRORS
                && !st.loop_aborted.load(Ordering::Relaxed)
                && !st.turn_limited.load(Ordering::Relaxed)
            {
                let first = !st.upstream_aborted.swap(true, Ordering::Relaxed);
                st.loop_abort_notify.notify_waiters();
                upstream_abort_triggered = first;
            }
        } else {
            acc.consecutive_upstream_errors = 0;
        }
        if let Some(t) = ttft_ms {
            acc.ttfts.push(t);
        }
        if let Some(p) = prefill_tok_s {
            acc.prefills.push(p);
        }
        if let Some(d) = decode_tok_s {
            acc.decodes.push(d);
        }
        acc.total_input_tokens += prompt_tokens.unwrap_or(0);
        acc.total_output_tokens += completion_tokens.unwrap_or(0);
        acc.total_reason_tokens += reasoning_tokens.unwrap_or(0);
        acc.prompt_cached_tokens += prompt_cache.cached.unwrap_or(0);
        acc.prompt_processed_tokens += prompt_cache.processed.unwrap_or(0);
        if let Some(prompt) = prompt_cache.prompt_tokens() {
            if let (Some(prev), Some(cached)) = (acc.last_prompt_tokens, prompt_cache.cached) {
                acc.cache_checked_turns += 1;
                if cached.saturating_mul(2) < prev {
                    acc.cache_loss_turns += 1;
                }
            }
            acc.last_prompt_tokens = Some(prompt);
        }
        acc.total_tool_calls += total_tcs;
        acc.valid_tool_calls += valid_count;
        acc.malformed_tool_calls += malformed_count;

        if let Some(s) = sig {
            if acc.last_tool_signature.as_deref() == Some(s.as_str()) {
                acc.consecutive_repeats += 1;
                if acc.consecutive_repeats >= 2 {
                    acc.repeated_cmd_loops += 1;
                }
                if st.loop_limits.max_identical_repeats > 0
                    && acc.consecutive_repeats >= st.loop_limits.max_identical_repeats
                {
                    st.loop_aborted.store(true, Ordering::Relaxed);
                    st.loop_abort_notify.notify_waiters();
                    loop_triggered = true;
                }
            } else {
                acc.last_tool_signature = Some(s.clone());
                acc.consecutive_repeats = 1;
            }

            // Exact periodic tool-call cycle guard (k = 2..=MAX_CYCLE_PERIOD), e.g.
            // `shell -> read -> edit A->B -> read -> edit B->A` repeating identically.
            let min_reps = st.loop_limits.max_identical_repeats as usize;
            if min_reps >= 2 {
                let cap = MAX_CYCLE_PERIOD.saturating_mul(min_reps);
                acc.recent_tool_signatures.push_back(s);
                while acc.recent_tool_signatures.len() > cap {
                    acc.recent_tool_signatures.pop_front();
                }
                if !loop_triggered
                    && trailing_exact_cycle_period(
                        acc.recent_tool_signatures.make_contiguous(),
                        MAX_CYCLE_PERIOD,
                        min_reps,
                    )
                    .is_some()
                {
                    acc.repeated_cmd_loops += 1;
                    st.loop_aborted.store(true, Ordering::Relaxed);
                    st.loop_abort_notify.notify_waiters();
                    loop_triggered = true;
                }
            }

            // Semantic non-mutating same-tool loop guard (e.g. repeating slightly reworded
            // `execute` summary calls, endless `read`/`grep` loops, or endless read-only
            // `shell`/`bash` inspection loops like `sed -n` / `grep -n` without editing).
            let single_non_mutating = non_mutating_tool_key(tool_calls);
            if let Some(tname) = single_non_mutating {
                if acc.last_non_mutating_tool.as_deref() == Some(tname.as_str()) {
                    acc.consecutive_same_tool += 1;
                    if st.loop_limits.max_same_tool_repeats > 0
                        && acc.consecutive_same_tool >= st.loop_limits.max_same_tool_repeats
                    {
                        acc.repeated_cmd_loops += 1;
                        st.loop_aborted.store(true, Ordering::Relaxed);
                        st.loop_abort_notify.notify_waiters();
                        loop_triggered = true;
                    }
                } else {
                    acc.last_non_mutating_tool = Some(tname);
                    acc.consecutive_same_tool = 1;
                }
            } else {
                acc.last_non_mutating_tool = None;
                acc.consecutive_same_tool = 0;
            }
        } else {
            acc.last_tool_signature = None;
            acc.consecutive_repeats = 0;
            acc.recent_tool_signatures.clear();
            acc.last_non_mutating_tool = None;
            acc.consecutive_same_tool = 0;
        }

        // The turn cap stops the agent too, but it is not a loop: it gets its own flag (and
        // run status), and a loop found on the same turn still counts as the loop. Never
        // misclassify a dead-upstream 502 turn as hitting the turn cap.
        if st.loop_limits.max_turns > 0
            && acc.total_requests >= st.loop_limits.max_turns as u64
            && http_status != 502
            && !st.loop_aborted.load(Ordering::Relaxed)
            && !st.upstream_aborted.load(Ordering::Relaxed)
        {
            st.turn_limited.store(true, Ordering::Relaxed);
            st.loop_abort_notify.notify_waiters();
            turn_limit_reached = true;
        }
    }

    // Append structured trace line to proxy_trace.jsonl
    let mut trace_obj = serde_json::json!({
        "seq_idx": seq_idx,
        "started_at_ms": started_at_ms,
        "http_status": http_status,
        "ttft_ms": ttft_ms,
        "duration_ms": duration_ms,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "prefill_tok_s": prefill_tok_s,
        "decode_tok_s": decode_tok_s,
        "tool_calls": tool_calls.iter().map(|(n, _)| n).collect::<Vec<_>>(),
        "malformed_tool_call": any_malformed,
        "loop_triggered": loop_triggered,
        "turn_limit_reached": turn_limit_reached,
    });
    if let Some(obj) = trace_obj.as_object_mut() {
        if upstream_abort_triggered {
            obj.insert("upstream_aborted".into(), true.into());
        }
        if let Some(c) = prompt_cache.cached {
            obj.insert("prompt_cached".into(), c.into());
        }
        if let Some(p) = prompt_cache.processed {
            obj.insert("prompt_processed".into(), p.into());
        }
        obj.extend(end_fields);
    }
    if let Ok(mut f) = st.trace_file.lock() {
        let _ = writeln!(f, "{trace_obj}");
        let _ = f.flush();
    }

    if let Some(ref db) = st.db {
        let _ = db
            .insert_llm_request(LlmRequestRecord {
                id: 0,
                run_id: st.run_id.clone(),
                seq_idx,
                started_at_ms,
                ttft_ms,
                duration_ms: Some(duration_ms),
                http_status: Some(http_status),
                prompt_tokens,
                completion_tokens,
                reasoning_tokens,
                prefill_tok_s,
                decode_tok_s,
                tool_calls_count: Some(total_tcs as u32),
                malformed_tool_call: any_malformed,
            })
            .await;
    }

    if let Some(ref cb) = st.on_turn {
        cb(TurnNotification {
            seq_idx,
            ttft_ms,
            prefill_tok_s,
            decode_tok_s,
            prompt_tokens,
            completion_tokens,
            tool_calls: total_tcs as u32,
            malformed: any_malformed,
            http_status,
            loop_triggered,
            turn_limit_reached,
            ended_in_reasoning: reasoning_only,
        });
    }
}

/// Returns the non-mutating loop-guard key when a turn invokes a single non-mutating tool
/// (including pure read-only `shell`/`bash` file-inspection commands).
fn non_mutating_tool_key(tool_calls: &[(String, String)]) -> Option<String> {
    if tool_calls.len() != 1 {
        return None;
    }
    let (name, args) = &tool_calls[0];
    match name.as_str() {
        "execute" | "read" | "grep" | "glob" | "question" | "skill" => Some(name.clone()),
        "shell" | "bash" if is_readonly_shell_tool_args(args) => Some("shell:readonly".to_string()),
        _ => None,
    }
}

fn is_readonly_shell_tool_args(args_json: &str) -> bool {
    let Ok(v) = serde_json::from_str::<serde_json::Value>(args_json) else {
        return false;
    };
    let Some(cmd) = v
        .get("command")
        .or_else(|| v.get("cmd"))
        .and_then(|c| c.as_str())
    else {
        return false;
    };
    is_readonly_shell_command(cmd)
}

/// Conservatively determines whether a shell command line consists strictly of read-only
/// inspection commands (e.g. `cd /workspace && sed -n ... | head -20`, `grep -n ...`,
/// `git status/log/diff`). Returns `false` for any unrecognized binary, file redirection,
/// heredoc, command/process substitution, background job, or mutating flag (`sed -i`,
/// `find -delete`/`-exec`, `sort -o`, etc.) so legitimate build/test/edit workflows are
/// never false-positived.
fn is_readonly_shell_command(cmd: &str) -> bool {
    let Some(segments) = split_shell_segments(cmd.trim()) else {
        return false;
    };
    let mut saw_read = false;
    for seg in segments {
        let Some(tokens) = tokenize_shell_segment(&seg) else {
            return false;
        };
        if tokens.is_empty() {
            continue;
        }
        // Skip leading KEY=VALUE env assignments.
        let mut idx = 0;
        while idx < tokens.len() && is_env_assignment(&tokens[idx]) {
            idx += 1;
        }
        if idx >= tokens.len() {
            continue;
        }
        let bin = tokens[idx]
            .rsplit('/')
            .next()
            .unwrap_or(tokens[idx].as_str());
        let args = &tokens[idx + 1..];

        match bin {
            "cd" => continue,
            "sed" => {
                if args.iter().any(|a| {
                    a.starts_with("--in-place")
                        || a.starts_with("--file")
                        || a.strip_prefix('-')
                            .filter(|s| !s.starts_with('-'))
                            .is_some_and(|short| short.contains('i') || short.contains('f'))
                }) {
                    return false;
                }
                saw_read = true;
            }
            "find" => {
                if args.iter().any(|a| {
                    matches!(
                        a.as_str(),
                        "-delete"
                            | "-exec"
                            | "-execdir"
                            | "-ok"
                            | "-okdir"
                            | "-fprint"
                            | "-fprint0"
                            | "-fprintf"
                            | "-fls"
                    )
                }) {
                    return false;
                }
                saw_read = true;
            }
            "sort" => {
                if args.iter().any(|a| {
                    a.starts_with("--output")
                        || a.strip_prefix('-')
                            .filter(|s| !s.starts_with('-'))
                            .is_some_and(|short| short.contains('o'))
                }) {
                    return false;
                }
                saw_read = true;
            }
            "git" => {
                if !is_readonly_git_args(args) {
                    return false;
                }
                saw_read = true;
            }
            "cat" | "grep" | "egrep" | "fgrep" | "rg" | "head" | "tail" | "nl" | "wc" | "ls"
            | "stat" | "file" | "cut" | "uniq" | "tr" | "diff" | "cmp" | "pwd" | "which"
            | "dirname" | "basename" | "realpath" | "readlink" | "tree" | "less" | "more"
            | "echo" | "printf" | "true" | "false" => {
                saw_read = true;
            }
            _ => return false,
        }
    }
    saw_read
}

fn is_env_assignment(tok: &str) -> bool {
    let Some((key, _)) = tok.split_once('=') else {
        return false;
    };
    !key.is_empty()
        && key
            .bytes()
            .enumerate()
            .all(|(i, b)| b == b'_' || b.is_ascii_alphabetic() || (i > 0 && b.is_ascii_digit()))
}

fn is_readonly_git_args(args: &[String]) -> bool {
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "-c" || a.starts_with("-c") {
            return false;
        }
        if matches!(a, "-C" | "--git-dir" | "--work-tree") {
            i += 2;
            continue;
        }
        if a.starts_with('-') {
            i += 1;
            continue;
        }
        return matches!(
            a,
            "status"
                | "log"
                | "diff"
                | "show"
                | "rev-parse"
                | "ls-files"
                | "blame"
                | "grep"
                | "describe"
                | "shortlog"
        );
    }
    false
}

/// Split a shell command into pipeline/chain segments (`&&`, `||`, `;`, `|`, `\n`) while respecting
/// single/double quotes and backslash escapes. Returns `None` if the command contains unclosed
/// quotes, command/process substitution, heredocs, background `&`, or file output redirections
/// (allowing benign stderr redirects like `2>&1` and `2>/dev/null`).
fn split_shell_segments(cmd: &str) -> Option<Vec<String>> {
    let bytes = cmd.as_bytes();
    let n = bytes.len();
    let mut segs = Vec::new();
    let mut cur = String::new();
    let mut in_sq = false;
    let mut in_dq = false;
    let mut i = 0;

    while i < n {
        let b = bytes[i];
        if in_sq {
            if b == b'\'' {
                in_sq = false;
            }
            let ch = cmd[i..].chars().next()?;
            cur.push(ch);
            i += ch.len_utf8();
            continue;
        }
        if b == b'\\' {
            if i + 1 >= n {
                return None; // trailing backslash
            }
            cur.push('\\');
            let next = cmd[i + 1..].chars().next()?;
            cur.push(next);
            i += 1 + next.len_utf8();
            continue;
        }
        if in_dq {
            if b == b'"' {
                in_dq = false;
                cur.push('"');
                i += 1;
                continue;
            }
            if b == b'`' || (b == b'$' && i + 1 < n && bytes[i + 1] == b'(') {
                return None;
            }
            let ch = cmd[i..].chars().next()?;
            cur.push(ch);
            i += ch.len_utf8();
            continue;
        }

        // Outside quotes
        match b {
            b'\'' => {
                in_sq = true;
                cur.push('\'');
                i += 1;
            }
            b'"' => {
                in_dq = true;
                cur.push('"');
                i += 1;
            }
            b'`' => return None,
            b'$' if i + 1 < n && bytes[i + 1] == b'(' => return None,
            b'<' if i + 1 < n && matches!(bytes[i + 1], b'<' | b'(') => return None,
            b'>' => {
                // Reject process substitution `>(` and any output redirect except `>&1`, `>&2`, `>/dev/null`.
                let len = benign_redirect_len(&cmd[i..])?;
                // Also strip a preceding standalone fd digit (e.g. `2` in `2>&1`)
                // already pushed into `cur` if preceded by whitespace or start of segment.
                strip_trailing_fd_prefix(&mut cur);
                i += len;
            }
            b'&' => {
                if i + 1 < n && bytes[i + 1] == b'&' {
                    segs.push(std::mem::take(&mut cur));
                    i += 2;
                } else if cmd[i..].starts_with("&>/dev/null")
                    && is_token_boundary(bytes.get(i + "&>/dev/null".len()).copied())
                {
                    i += "&>/dev/null".len();
                } else {
                    // Single `&` (background job) or `&>file`: reject conservatively.
                    return None;
                }
            }
            b'|' => {
                segs.push(std::mem::take(&mut cur));
                if i + 1 < n && bytes[i + 1] == b'|' {
                    i += 2;
                } else {
                    i += 1;
                }
            }
            b';' | b'\n' => {
                segs.push(std::mem::take(&mut cur));
                i += 1;
            }
            _ => {
                let ch = cmd[i..].chars().next()?;
                cur.push(ch);
                i += ch.len_utf8();
            }
        }
    }

    if in_sq || in_dq {
        return None;
    }
    segs.push(cur);
    Some(segs)
}

fn is_token_boundary(next: Option<u8>) -> bool {
    match next {
        None => true,
        Some(b) => b.is_ascii_whitespace() || matches!(b, b';' | b'|' | b'&' | b'\n'),
    }
}

fn benign_redirect_len(rest: &str) -> Option<usize> {
    for pat in [">&1", ">&2", ">/dev/null"] {
        if rest.starts_with(pat) && is_token_boundary(rest.as_bytes().get(pat.len()).copied()) {
            return Some(pat.len());
        }
    }
    None
}

fn strip_trailing_fd_prefix(cur: &mut String) {
    let bytes = cur.as_bytes();
    if bytes.is_empty() {
        return;
    }
    let last = *bytes.last().unwrap();
    if matches!(last, b'1' | b'2') {
        let before = if bytes.len() >= 2 {
            Some(bytes[bytes.len() - 2])
        } else {
            None
        };
        if before.is_none() || before.unwrap().is_ascii_whitespace() {
            cur.pop();
        }
    }
}

/// Quote-aware word splitter for a single shell segment (already split on operators).
fn tokenize_shell_segment(seg: &str) -> Option<Vec<String>> {
    let bytes = seg.as_bytes();
    let n = bytes.len();
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let mut has_token = false;
    let mut in_sq = false;
    let mut in_dq = false;
    let mut i = 0;

    while i < n {
        let b = bytes[i];
        if in_sq {
            if b == b'\'' {
                in_sq = false;
                i += 1;
            } else {
                let ch = seg[i..].chars().next()?;
                cur.push(ch);
                i += ch.len_utf8();
            }
            continue;
        }
        if b == b'\\' {
            if i + 1 >= n {
                return None;
            }
            let next = seg[i + 1..].chars().next()?;
            cur.push(next);
            has_token = true;
            i += 1 + next.len_utf8();
            continue;
        }
        if in_dq {
            if b == b'"' {
                in_dq = false;
                i += 1;
            } else {
                let ch = seg[i..].chars().next()?;
                cur.push(ch);
                i += ch.len_utf8();
            }
            continue;
        }
        match b {
            b'\'' => {
                in_sq = true;
                has_token = true;
                i += 1;
            }
            b'"' => {
                in_dq = true;
                has_token = true;
                i += 1;
            }
            b if b.is_ascii_whitespace() => {
                if has_token {
                    tokens.push(std::mem::take(&mut cur));
                    has_token = false;
                }
                i += 1;
            }
            _ => {
                let ch = seg[i..].chars().next()?;
                cur.push(ch);
                has_token = true;
                i += ch.len_utf8();
            }
        }
    }
    if in_sq || in_dq {
        return None;
    }
    if has_token {
        tokens.push(cur);
    }
    Some(tokens)
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::routing::post;
    use http_body_util::{BodyExt, Full};
    use hyper::client::conn::http1;
    use hyper_util::rt::TokioIo;
    use tokio::net::{TcpListener, UnixStream};

    #[test]
    fn every_resolved_value_is_sent_explicitly() {
        // Pressure-test finding: values set by neither card nor GGUF were left to llama.cpp's
        // own defaults (top_k 40, min_p 0.05, ...). Now each run sends all of them.
        use ms_core::model_settings::{RunSettings, Sampling, for_model};
        let gemma = for_model(["google/gemma-4-26B-A4B-it"]);
        let settings = RunSettings::resolved(gemma, &Sampling::default(), None, 5);
        let mut req = serde_json::json!({"messages": [], "temperature": 0.2, "top_k": 40});
        apply_run_settings(req.as_object_mut().unwrap(), &settings);
        assert_eq!(req["temperature"], serde_json::json!(1.0));
        assert_eq!(req["top_p"], serde_json::json!(0.95f32));
        assert_eq!(req["top_k"], serde_json::json!(64));
        assert_eq!(req["min_p"], serde_json::json!(0.0));
        assert_eq!(req["presence_penalty"], serde_json::json!(0.0));
        assert_eq!(req["repeat_penalty"], serde_json::json!(1.0));
        assert_eq!(req["seed"], serde_json::json!(5));
        assert_eq!(
            req["chat_template_kwargs"]["enable_thinking"],
            serde_json::json!(true)
        );
    }

    #[test]
    fn requests_carry_the_models_recommended_settings() {
        // Bug: every model ran at one harness-wide temperature 0.2 (and seed 42 on every
        // repeat), overriding its maker's GGUF defaults and card recommendations.
        let settings = ms_core::model_settings::RunSettings {
            model: ms_core::model_settings::for_model(["Qwen/Qwen3.6-35B-A3B"]).cloned(),
            seed: 7,
            sampling: None,
        };
        let mut req = serde_json::json!({
            "temperature": 0.55,
            "messages": [],
            "chat_template_kwargs": {"keep": "me"},
        });
        apply_run_settings(req.as_object_mut().unwrap(), &settings);
        // The GGUF already carries Qwen3.6's card settings: the client's temperature is
        // dropped (llama.cpp applies the GGUF's), and only the card's overrides are added.
        assert_eq!(
            req,
            serde_json::json!({
                "messages": [],
                "min_p": 0.0,
                "seed": 7,
                "chat_template_kwargs": {"keep": "me", "preserve_thinking": true},
            })
        );

        // No entry: the client's own sampling choices are dropped too, so the backend's (and
        // GGUF's) defaults apply and what the run used is what its stamp says. (Review
        // finding: opencode picks e.g. temperature 0.55 for some model names.)
        let mut req = serde_json::json!({
            "messages": [],
            "temperature": 0.55,
            "top_p": 1.0,
            "top_k": 40,
            "min_p": 0.1,
            "presence_penalty": 0.5,
            "frequency_penalty": 0.5,
            "repeat_penalty": 1.1,
            "repetition_penalty": 1.1,
        });
        apply_run_settings(
            req.as_object_mut().unwrap(),
            &ms_core::model_settings::RunSettings {
                model: None,
                seed: 9,
                sampling: None,
            },
        );
        assert_eq!(req, serde_json::json!({"messages": [], "seed": 9}));

        // A card that sets only some values: the rest are not taken from the client either.
        let devstral = ms_core::model_settings::RunSettings {
            model: ms_core::model_settings::for_model([
                "mistralai/Devstral-Small-2-24B-Instruct-2512",
            ])
            .cloned(),
            seed: 3,
            sampling: None,
        };
        let mut req = serde_json::json!({"messages": [], "temperature": 0.55, "top_p": 1.0});
        apply_run_settings(req.as_object_mut().unwrap(), &devstral);
        assert_eq!(
            req,
            serde_json::json!({"messages": [], "temperature": 0.15_f32, "seed": 3})
        );
    }

    #[test]
    fn apply_run_settings_enforces_ban_tokens_and_strips_client_logit_bias() {
        use ms_core::model_settings::{RunSettings, Sampling, for_model};
        let gguf = Sampling {
            temperature: Some(1.0),
            top_p: Some(0.95),
            top_k: Some(20),
            ..Sampling::default()
        };

        // Qwen4 suppresses <|endoftext|> (248044) via finite -100.0 logit_bias (not `false` / -inf,
        // which llama.cpp rejects under tool-calling grammars) and strips client logit_bias.
        let q4 = for_model(["Qwen/Qwen4-35B-A3B"]).unwrap();
        let q4_settings = RunSettings::resolved(Some(q4), &gguf, None, 11);
        let mut req = serde_json::json!({
            "messages": [],
            "logit_bias": {"1": 5.0},
        });
        apply_run_settings(req.as_object_mut().unwrap(), &q4_settings);
        assert_eq!(req["logit_bias"], serde_json::json!([[248_044, -100.0]]));

        // Unsorted / duplicate ban_tokens are normalized (sorted & deduped) even when sampling is None.
        let mut custom = q4.clone();
        custom.ban_tokens = vec![248_044, 100, 248_044];
        let custom_settings = RunSettings {
            model: Some(custom),
            seed: 12,
            sampling: None,
        };
        let mut req = serde_json::json!({"messages": [], "logit_bias": [[99, 1.0]]});
        apply_run_settings(req.as_object_mut().unwrap(), &custom_settings);
        assert_eq!(
            req["logit_bias"],
            serde_json::json!([[100, -100.0], [248_044, -100.0]])
        );

        // Non-Qwen4 models (empty ban_tokens) strip client logit_bias and do not inject one.
        let q36 = for_model(["Qwen/Qwen3.6-35B-A3B"]).unwrap();
        let q36_settings = RunSettings::resolved(Some(q36), &gguf, None, 13);
        let mut req = serde_json::json!({"messages": [], "logit_bias": {"248044": -100}});
        apply_run_settings(req.as_object_mut().unwrap(), &q36_settings);
        assert!(req.get("logit_bias").is_none());

        // Unknown model (model: None) also strips client logit_bias.
        let mut req = serde_json::json!({"messages": [], "logit_bias": [[1, false]]});
        apply_run_settings(
            req.as_object_mut().unwrap(),
            &RunSettings {
                model: None,
                seed: 14,
                sampling: None,
            },
        );
        assert!(req.get("logit_bias").is_none());
    }

    #[tokio::test]
    async fn proxy_sends_ban_tokens_logit_bias_to_upstream() {
        use ms_core::model_settings::{RunSettings, Sampling, for_model};

        let captured: Arc<Mutex<Option<serde_json::Value>>> = Arc::new(Mutex::new(None));
        let captured_srv = captured.clone();
        let upstream_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let upstream_addr = upstream_listener.local_addr().unwrap();
        let mock_app = Router::new().route(
            "/v1/chat/completions",
            post(move |body: Bytes| {
                let captured_srv = captured_srv.clone();
                async move {
                    let val: serde_json::Value = serde_json::from_slice(&body).unwrap_or_default();
                    *captured_srv.lock().unwrap() = Some(val);
                    (
                        StatusCode::OK,
                        [(
                            HeaderName::from_static("content-type"),
                            HeaderValue::from_static("text/event-stream"),
                        )],
                        concat!(
                            "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\n",
                            "data: [DONE]\n\n"
                        ),
                    )
                        .into_response()
                }
            }),
        );
        tokio::spawn(async move {
            let _ = axum::serve(upstream_listener, mock_app).await;
        });

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("proxy.sock");
        let trace = dir.path().join("proxy_trace.jsonl");
        let q4 = for_model(["unsloth/Qwen4-35B-A3B-GGUF"]).unwrap();
        let settings = RunSettings::resolved(Some(q4), &Sampling::default(), None, 42);

        let proxy = RunProxyHandle::start(
            "run-qwen4-bias".into(),
            sock.clone(),
            format!("http://{upstream_addr}"),
            trace,
            settings,
            LoopLimits::default(),
            None,
            None,
            None,
        )
        .await
        .unwrap();

        let stream = UnixStream::connect(&sock).await.unwrap();
        let io = TokioIo::new(stream);
        let (mut sender, conn) = http1::handshake(io).await.unwrap();
        tokio::spawn(async move {
            let _ = conn.await;
        });
        let payload = serde_json::json!({
            "model": "qwen4",
            "stream": true,
            "logit_bias": {"1": 5.0},
            "messages": [{"role": "user", "content": "hi"}]
        });
        let req = hyper::Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("host", "localhost")
            .header("content-type", "application/json")
            .body(Full::new(Bytes::from(
                serde_json::to_vec(&payload).unwrap(),
            )))
            .unwrap();
        let resp = sender.send_request(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let _ = resp.into_body().collect().await.unwrap();

        let _ = proxy.stop_and_summarize().await;
        let seen = captured.lock().unwrap().clone().expect("upstream request");
        assert_eq!(seen["logit_bias"], serde_json::json!([[248_044, -100.0]]));
        assert_eq!(seen["seed"], serde_json::json!(42));
    }

    /// Where the streamed reasoning ends in the raw generated text.
    #[test]
    fn streamed_end_finds_where_the_streamed_reasoning_stops() {
        // A turn looping in its reasoning: the lost part repeats the streamed tail, and the
        // end is still the first match, not a later one inside the lost text.
        let lp = "Hmm, wait — é ✓ let me redo this. ".repeat(12);
        let generated = format!("{lp}{lp}</think>LOST");
        assert_eq!(streamed_end(&generated, &lp), Some(lp.trim_end().len()));
        // The streamed reasoning lost leading whitespace and ends in a whitespace run.
        assert_eq!(
            streamed_end("\nthink é\n\n\nmore", "think é\n\n\n"),
            Some("\nthink é".len())
        );
        // An early character differs (whole text not found): the tail is searched from where
        // the reasoning would end at the earliest, so a repeat before it is not taken, and a
        // cut through a multi-byte character is moved to a boundary.
        let tail = "✓".repeat(250);
        let reasoning = format!("A{tail}");
        let generated = format!("B{tail}{tail}LOST");
        assert_eq!(streamed_end(&generated, &reasoning), Some(1 + tail.len()));
        assert_eq!(
            streamed_end("anything", " \n "),
            None,
            "nothing to check against"
        );
        assert_eq!(streamed_end("another generation", "my reasoning"), None);
    }

    /// The end of a lost turn that the server generated but did not stream.
    const LOST_TEXT: &str =
        "</think>\n\n<tool_call>\n<function=write>\n<parameter=path>\nsrc/vm.rs\n</parameter>";

    async fn mock_sse_handler(body: Bytes) -> Response {
        let req_val: serde_json::Value = serde_json::from_slice(&body).unwrap_or_default();
        // Verify sampling override injected
        assert_eq!(req_val["seed"], 42);
        let mode = req_val["messages"][0]["content"].as_str().unwrap_or("ok");

        let sse = match mode {
            "malformed" => concat!(
                "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"bash\",\"arguments\":\"{bad_json\"}}]}}]}\n\n",
                "data: {\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":20},\"timings\":{\"prompt_per_second\":1500.0,\"predicted_per_second\":90.0}}\n\n",
                "data: [DONE]\n\n"
            ),
            // The live C05 failure (Qwen4, think block opened by the template, never closed):
            // the whole turn, tool call included, streamed as reasoning_content, then "stop".
            "reasoning_tool" => concat!(
                "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"I will write the VM now.\\n\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"<tool_call>\\n<function=bash>\\n<parameter=cmd>\\nls\\n</parameter>\\n</function>\\n</tool_call>\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
                "data: {\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":28215},\"timings\":{\"prompt_per_second\":1500.0,\"predicted_per_second\":55.0}}\n\n",
                "data: [DONE]\n\n"
            ),
            // Thinks in three streamed pieces, then calls a tool; the server reports no
            // reasoning-token count (llama.cpp never does).
            "think_then_call" => concat!(
                "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"Look\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\" at\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\" it.\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"cmd\\\":\\\"ls\\\"}\"}}]}}]}\n\n",
                "data: {\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":9},\"timings\":{\"prompt_per_second\":1500.0,\"predicted_per_second\":90.0}}\n\n",
                "data: [DONE]\n\n"
            ),
            // Same, but the server does report the count: its figure is used.
            "think_reported" => concat!(
                "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"Look\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"cmd\\\":\\\"pwd\\\"}\"}}]}}]}\n\n",
                "data: {\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":9,\"completion_tokens_details\":{\"reasoning_tokens\":7}},\"timings\":{\"prompt_per_second\":1500.0,\"predicted_per_second\":90.0}}\n\n",
                "data: [DONE]\n\n"
            ),
            // The server reused 900 of the 1000 prompt tokens from its cache.
            "cached" => concat!(
                "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"cmd\\\":\\\"ls\\\"}\"}}]}}]}\n\n",
                "data: {\"usage\":{\"prompt_tokens\":1000,\"completion_tokens\":9},\"timings\":{\"cache_n\":900,\"prompt_n\":100,\"prompt_per_second\":1500.0,\"predicted_per_second\":90.0}}\n\n",
                "data: [DONE]\n\n"
            ),
            // The cache worked (all 1000 tokens of the last prompt reused), then the turn
            // appended a large file: more processed than reused, but no cache loss.
            "big_append" => concat!(
                "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"cmd\\\":\\\"cat\\\"}\"}}]}}]}\n\n",
                "data: {\"usage\":{\"prompt_tokens\":16000,\"completion_tokens\":9},\"timings\":{\"cache_n\":1000,\"prompt_n\":15000,\"prompt_per_second\":1500.0,\"predicted_per_second\":90.0}}\n\n",
                "data: [DONE]\n\n"
            ),
            // The cache figures arrive in different chunks.
            "split" => concat!(
                "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"cmd\\\":\\\"id\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}],\"timings\":{\"cache_n\":1000}}\n\n",
                "data: {\"usage\":{\"prompt_tokens\":1050,\"completion_tokens\":9},\"timings\":{\"prompt_n\":50,\"prompt_per_second\":1500.0,\"predicted_per_second\":90.0}}\n\n",
                "data: [DONE]\n\n"
            ),
            // Reasoning only, and the stream ends without a finish chunk.
            "reasoning_cut" => concat!(
                "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"Still thinking\"}}]}\n\n",
                "data: [DONE]\n\n"
            ),
            // The cache was lost: the whole prompt was processed again.
            "recomputed" => concat!(
                "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"cmd\\\":\\\"pwd\\\"}\"}}]}}]}\n\n",
                "data: {\"usage\":{\"prompt_tokens\":1100,\"completion_tokens\":9},\"timings\":{\"cache_n\":0,\"prompt_n\":1100,\"prompt_per_second\":1500.0,\"predicted_per_second\":90.0}}\n\n",
                "data: [DONE]\n\n"
            ),
            "reasoning_plain" => concat!(
                "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"Let me think about the design some more.\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
                "data: {\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":15274},\"timings\":{\"prompt_per_second\":1500.0,\"predicted_per_second\":55.0}}\n\n",
                "data: [DONE]\n\n"
            ),
            _ => concat!(
                "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"name\":\"bash\",\"arguments\":\"{\\\"cmd\\\":\\\"ls\\\"}\"}}]}}]}\n\n",
                "data: {\"usage\":{\"prompt_tokens\":200,\"completion_tokens\":30},\"timings\":{\"prompt_per_second\":2000.0,\"predicted_per_second\":120.0}}\n\n",
                "data: [DONE]\n\n"
            ),
        };
        (
            StatusCode::OK,
            [(
                HeaderName::from_static("content-type"),
                HeaderValue::from_static("text/event-stream"),
            )],
            sse,
        )
            .into_response()
    }

    async fn send_uds_chat(sock: &std::path::Path, content: &str) {
        let stream = UnixStream::connect(sock).await.unwrap();
        let io = TokioIo::new(stream);
        let (mut sender, conn) = http1::handshake(io).await.unwrap();
        tokio::spawn(async move {
            let _ = conn.await;
        });
        let payload = serde_json::json!({
            "model": "test",
            "stream": true,
            "tools": [{"type":"function","function":{"name":"bash"}}],
            "messages": [{"role":"user","content": content}]
        });
        let req = hyper::Request::builder()
            .method("POST")
            .uri("/v1/chat/completions")
            .header("host", "localhost")
            .header("content-type", "application/json")
            .body(Full::new(Bytes::from(
                serde_json::to_vec(&payload).unwrap(),
            )))
            .unwrap();
        let resp = sender.send_request(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let _ = resp.into_body().collect().await.unwrap();
    }

    #[tokio::test]
    async fn proxy_tracks_timings_malformed_and_loop_abort() {
        let upstream_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let upstream_addr = upstream_listener.local_addr().unwrap();
        let mock_app = Router::new().route("/v1/chat/completions", post(mock_sse_handler));
        tokio::spawn(async move {
            let _ = axum::serve(upstream_listener, mock_app).await;
        });

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("proxy.sock");
        let trace = dir.path().join("proxy_trace.jsonl");

        let proxy = RunProxyHandle::start(
            "run-test".into(),
            sock.clone(),
            format!("http://{upstream_addr}"),
            trace.clone(),
            RunSettings {
                model: None,
                seed: 42,
                sampling: None,
            },
            LoopLimits {
                max_identical_repeats: 3,
                max_same_tool_repeats: 8,
                max_turns: 40,
            },
            None,
            None,
            None,
        )
        .await
        .unwrap();

        send_uds_chat(&sock, "malformed").await;
        send_uds_chat(&sock, "ok").await;
        send_uds_chat(&sock, "ok").await;
        send_uds_chat(&sock, "ok").await;

        // Give async stream-end accounting a moment
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        assert!(proxy.is_loop_aborted());

        let summary = proxy.stop_and_summarize().await;
        assert_eq!(summary.total_requests, 4);
        assert_eq!(summary.malformed_tool_calls, 1);
        assert_eq!(summary.valid_tool_calls, 3);
        assert!(summary.loop_aborted);
        assert!(summary.decode_tok_s.unwrap() >= 90.0);
        assert!(summary.ttft_p50_ms.is_some());
        assert!(!sock.exists(), "proxy socket should be removed on stop");
    }

    #[tokio::test]
    async fn proxy_aborts_exact_periodic_tool_call_cycle() {
        // Bug (seen live on Qwen4-Uncensored 1M B01-rust-bst, 1064 turns / 104 min):
        // an agent oscillating through an exact 5-turn cycle
        // (shell -> read(100..114) -> edit(A) -> read(100..119) -> edit(B)) evaded period-1
        // repeat detection and non-mutating same-tool detection indefinitely.
        let cycle_steps: &[(&str, &str)] = &[
            ("shell", r#"{"command":"cargo test"}"#),
            ("read", r#"{"path":"src/lib.rs","offset":100,"limit":15}"#),
            ("edit", r#"{"path":"src/lib.rs","old":"a","new":"b"}"#),
            ("read", r#"{"path":"src/lib.rs","offset":100,"limit":20}"#),
            ("edit", r#"{"path":"src/lib.rs","old":"b","new":"a"}"#),
        ];

        let upstream_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let upstream_addr = upstream_listener.local_addr().unwrap();
        let mock_app = Router::new().route(
            "/v1/chat/completions",
            post(move |body: Bytes| async move {
                let val: serde_json::Value = serde_json::from_slice(&body).unwrap_or_default();
                let step: usize = val["messages"][0]["content"]
                    .as_str()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0);
                let (name, args) = cycle_steps[step % cycle_steps.len()];
                let chunk = serde_json::json!({
                    "choices": [{
                        "delta": {
                            "tool_calls": [{
                                "index": 0,
                                "function": { "name": name, "arguments": args }
                            }]
                        },
                        "finish_reason": "tool_calls"
                    }]
                });
                let sse = format!(
                    "data: {chunk}\n\ndata: {{\"usage\":{{\"prompt_tokens\":100,\"completion_tokens\":20}}}}\n\ndata: [DONE]\n\n"
                );
                (
                    StatusCode::OK,
                    [(
                        HeaderName::from_static("content-type"),
                        HeaderValue::from_static("text/event-stream"),
                    )],
                    sse,
                )
                    .into_response()
            }),
        );
        tokio::spawn(async move {
            let _ = axum::serve(upstream_listener, mock_app).await;
        });

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("proxy.sock");
        let trace = dir.path().join("proxy_trace.jsonl");
        let proxy = RunProxyHandle::start(
            "run-cycle".into(),
            sock.clone(),
            format!("http://{upstream_addr}"),
            trace,
            RunSettings {
                model: None,
                seed: 42,
                sampling: None,
            },
            LoopLimits {
                max_identical_repeats: 3,
                max_same_tool_repeats: 8,
                max_turns: 80,
            },
            None,
            None,
            None,
        )
        .await
        .unwrap();

        // 2 complete cycles (10 turns) must NOT abort (< max_identical_repeats = 3).
        for i in 0..10 {
            send_uds_chat(&sock, &i.to_string()).await;
        }
        tokio::time::sleep(std::time::Duration::from_millis(30)).await;
        assert!(!proxy.is_loop_aborted(), "2 cycles must not trigger abort");

        // Completing the 3rd exact cycle (turns 10..15) MUST trigger loop_aborted.
        for i in 10..15 {
            send_uds_chat(&sock, &i.to_string()).await;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        assert!(
            proxy.is_loop_aborted(),
            "3rd exact 5-turn cycle must trigger loop_aborted"
        );
        assert!(!proxy.stop.turn_limited());

        let summary = proxy.stop_and_summarize().await;
        assert_eq!(summary.total_requests, 15);
        assert!(summary.loop_aborted);
        assert!(summary.repeated_cmd_loops >= 1);
    }

    #[test]
    fn trailing_exact_cycle_period_edge_cases() {
        let mk = |vals: &[&str]| vals.iter().map(|s| s.to_string()).collect::<Vec<_>>();

        // Prefix noise followed by 3 exact repeats of period 2 -> Some(2).
        let h = mk(&["X", "Y", "A", "B", "A", "B", "A", "B"]);
        assert_eq!(
            trailing_exact_cycle_period(&h, MAX_CYCLE_PERIOD, 3),
            Some(2)
        );
        assert_eq!(trailing_exact_cycle_period(&h, MAX_CYCLE_PERIOD, 4), None);

        // Period 5 repeated 4 times -> Some(5).
        let p5: Vec<String> = (0..20).map(|i| format!("s{}", i % 5)).collect();
        assert_eq!(
            trailing_exact_cycle_period(&p5, MAX_CYCLE_PERIOD, 4),
            Some(5)
        );

        // One differing element breaks the cycle.
        let mut broken = p5.clone();
        broken[12] = "different".into();
        assert_eq!(
            trailing_exact_cycle_period(&broken, MAX_CYCLE_PERIOD, 4),
            None
        );

        // Period 8 (upper boundary) matches; period 9 does not.
        let p8: Vec<String> = (0..32).map(|i| format!("t{}", i % 8)).collect();
        assert_eq!(
            trailing_exact_cycle_period(&p8, MAX_CYCLE_PERIOD, 4),
            Some(8)
        );
        let p9: Vec<String> = (0..36).map(|i| format!("t{}", i % 9)).collect();
        assert_eq!(trailing_exact_cycle_period(&p9, MAX_CYCLE_PERIOD, 4), None);

        // Degenerate min_repeats < 2 is disabled.
        assert_eq!(trailing_exact_cycle_period(&p5, MAX_CYCLE_PERIOD, 1), None);
    }

    /// The sandbox sees the proxy socket's bound name: Linux creates the server end of a
    /// connection in the connecting (sandbox) network namespace with the listener's name, so
    /// it shows in the sandbox's /proc/net/unix. Live, that leaked the host's home directory
    /// and data path to a model probing its sandbox. The name must not contain the host path.
    #[tokio::test]
    async fn proxy_socket_name_does_not_reveal_the_host_path() {
        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("sock_run-x").join("proxy.sock");
        let proxy = RunProxyHandle::start(
            "run-test".into(),
            sock.clone(),
            "http://127.0.0.1:9".into(),
            dir.path().join("proxy_trace.jsonl"),
            RunSettings {
                model: None,
                seed: 42,
                sampling: None,
            },
            LoopLimits {
                max_identical_repeats: 4,
                max_same_tool_repeats: 8,
                max_turns: 0,
            },
            None,
            None,
            None,
        )
        .await
        .unwrap();
        assert!(sock.exists(), "socket still at its real path");
        let client = UnixStream::connect(&sock).await.unwrap();
        let peer = client.peer_addr().unwrap();
        let name = peer.as_pathname().map(|p| p.display().to_string());
        let host = dir.path().display().to_string();
        let name = name.expect("the socket has a name");
        assert!(
            !name.contains(&host) && name.starts_with("/proc/self/fd/"),
            "socket name {name:?} reveals host dir {host}"
        );
        drop(client);
        proxy.stop_and_summarize().await;
        assert!(!sock.exists());
    }

    /// llama.cpp reports no reasoning-token count, so every run recorded 0 and the 28K tokens
    /// of a reasoning-only turn were invisible. The proxy counts streamed reasoning pieces (one
    /// per generated token) when the server gives no figure, and uses the server's when it does.
    #[tokio::test]
    async fn proxy_counts_reasoning_tokens_the_server_does_not_report() {
        let upstream_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let upstream_addr = upstream_listener.local_addr().unwrap();
        let mock_app = Router::new().route("/v1/chat/completions", post(mock_sse_handler));
        tokio::spawn(async move {
            let _ = axum::serve(upstream_listener, mock_app).await;
        });
        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("proxy.sock");
        let trace = dir.path().join("proxy_trace.jsonl");
        let proxy = RunProxyHandle::start(
            "run-test".into(),
            sock.clone(),
            format!("http://{upstream_addr}"),
            trace.clone(),
            RunSettings {
                model: None,
                seed: 42,
                sampling: None,
            },
            LoopLimits {
                max_identical_repeats: 4,
                max_same_tool_repeats: 8,
                max_turns: 0,
            },
            None,
            None,
            None,
        )
        .await
        .unwrap();
        send_uds_chat(&sock, "ok").await;
        send_uds_chat(&sock, "think_then_call").await;
        send_uds_chat(&sock, "think_reported").await;
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        let summary = proxy.stop_and_summarize().await;
        let lines: Vec<serde_json::Value> = std::fs::read_to_string(&trace)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(lines[0]["reasoning_tokens"], serde_json::Value::Null);
        assert_eq!(lines[1]["reasoning_tokens"], 3);
        assert_eq!(lines[2]["reasoning_tokens"], 7);
        assert_eq!(summary.total_reason_tokens, 10);
    }

    /// Hybrid-attention models are reported to lose llama.cpp's prompt cache in agent loops
    /// and reprocess the whole prompt, which the time budget charges them for. The proxy
    /// records per turn how much of the prompt the server reused and how much it processed,
    /// and per run the totals and the turns after the first that reprocessed most of it.
    #[tokio::test]
    async fn proxy_measures_prompt_cache_reuse() {
        let upstream_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let upstream_addr = upstream_listener.local_addr().unwrap();
        let mock_app = Router::new().route("/v1/chat/completions", post(mock_sse_handler));
        tokio::spawn(async move {
            let _ = axum::serve(upstream_listener, mock_app).await;
        });
        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("proxy.sock");
        let trace = dir.path().join("proxy_trace.jsonl");
        let proxy = RunProxyHandle::start(
            "run-test".into(),
            sock.clone(),
            format!("http://{upstream_addr}"),
            trace.clone(),
            RunSettings {
                model: None,
                seed: 42,
                sampling: None,
            },
            LoopLimits {
                max_identical_repeats: 4,
                max_same_tool_repeats: 8,
                max_turns: 0,
            },
            None,
            None,
            None,
        )
        .await
        .unwrap();
        // A turn with no figures (an error, a server that reports none) is not counted; the
        // first turn with figures has nothing to reuse, so its full reprocess is no loss.
        send_uds_chat(&sock, "ok").await;
        send_uds_chat(&sock, "recomputed").await; // first with figures
        send_uds_chat(&sock, "cached").await; // 900 of the last 1100 reused
        send_uds_chat(&sock, "big_append").await; // all 1000 reused, then 15000 new
        send_uds_chat(&sock, "recomputed").await; // nothing of the last 16000 reused: lost
        send_uds_chat(&sock, "split").await; // figures in two chunks
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        let summary = proxy.stop_and_summarize().await;
        let lines: Vec<serde_json::Value> = std::fs::read_to_string(&trace)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(lines[0].get("prompt_cached"), None);
        assert_eq!(lines[2]["prompt_cached"], 900);
        assert_eq!(lines[2]["prompt_processed"], 100);
        assert_eq!(lines[4]["prompt_cached"], 0);
        assert_eq!(lines[4]["prompt_processed"], 1100);
        assert_eq!(lines[5]["prompt_cached"], 1000);
        assert_eq!(lines[5]["prompt_processed"], 50);
        assert_eq!(summary.prompt_cached_tokens, 900 + 1000 + 1000);
        assert_eq!(
            summary.prompt_processed_tokens,
            1100 + 100 + 15000 + 1100 + 50
        );
        assert_eq!(summary.cache_loss_turns, 1);
        assert_eq!(summary.cache_checked_turns, 4);
        assert_eq!(
            summary.prompt_cache_line().unwrap(),
            "[proxy] prompt cache: reused 2900 of 20250 prompt tokens (14%), cache lost on 1 of 4 turns"
        );
        assert_eq!(ProxySummary::default().prompt_cache_line(), None);
    }

    /// A turn whose whole output came back as reasoning (no text, no parsed call) ends the
    /// agent's session without a trace of what the model wrote. Live: Qwen4's C01/C05 runs
    /// produced 15-28K tokens that way and were scored as plain fails with an empty patch.
    /// The trace must say so and keep the reasoning's tail; a tool call stranded in that
    /// reasoning is a malformed call.
    #[tokio::test]
    async fn proxy_flags_a_turn_that_ends_inside_its_reasoning() {
        let upstream_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let upstream_addr = upstream_listener.local_addr().unwrap();
        // llama-server's /slots (debug mode) holds the raw text of its last generation. Here it
        // is the reasoning_plain turn's, whose end (closing the think block, then a tool
        // call) the server generated but never streamed. Any other turn finds an unrelated
        // generation there and saves nothing.
        let slots_mode = Arc::new(Mutex::new(String::new()));
        let seen = slots_mode.clone();
        let mock_app = Router::new()
            .route(
                "/v1/chat/completions",
                post(move |body: Bytes| {
                    let seen = seen.clone();
                    async move {
                        let v: serde_json::Value = serde_json::from_slice(&body).unwrap();
                        *seen.lock().unwrap() =
                            v["messages"][0]["content"].as_str().unwrap().to_string();
                        mock_sse_handler(body).await
                    }
                }),
            )
            .route(
                "/slots",
                axum::routing::get(move || {
                    let mode = slots_mode.lock().unwrap().clone();
                    async move {
                        let generated = if mode == "reasoning_plain" {
                            format!("Let me think about the design some more.{LOST_TEXT}")
                        } else {
                            "some other generation".to_string()
                        };
                        axum::Json(serde_json::json!([{"id": 0, "generated": generated}]))
                    }
                }),
            );
        tokio::spawn(async move {
            let _ = axum::serve(upstream_listener, mock_app).await;
        });
        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("proxy.sock");
        let trace = dir.path().join("proxy_trace.jsonl");
        let proxy = RunProxyHandle::start(
            "run-test".into(),
            sock.clone(),
            format!("http://{upstream_addr}"),
            trace.clone(),
            RunSettings {
                model: None,
                seed: 42,
                sampling: None,
            },
            LoopLimits {
                max_identical_repeats: 4,
                max_same_tool_repeats: 8,
                max_turns: 0,
            },
            None,
            None,
            None,
        )
        .await
        .unwrap();

        send_uds_chat(&sock, "ok").await;
        send_uds_chat(&sock, "reasoning_tool").await;
        send_uds_chat(&sock, "reasoning_plain").await;
        send_uds_chat(&sock, "reasoning_cut").await;
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        let summary = proxy.stop_and_summarize().await;
        assert_eq!(summary.malformed_tool_calls, 1, "only the stranded call");

        let lines: Vec<serde_json::Value> = std::fs::read_to_string(&trace)
            .unwrap()
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(lines.len(), 4);
        // A stream cut before its finish chunk is still marked, as the run log marks it.
        assert_eq!(lines[3]["ended_in_reasoning"], true, "{}", lines[3]);
        assert!(
            lines[3]["reasoning_tail"]
                .as_str()
                .unwrap()
                .contains("Still thinking")
        );
        assert_eq!(lines[0].get("ended_in_reasoning"), None);
        assert_eq!(lines[0].get("reasoning_tail"), None);
        // The exact request of each such turn is kept for a replay: the text the server's
        // parser dropped is not recorded anywhere else. Normal turns save nothing, and nor
        // does a stream cut before its finish chunk (its summary must not wait on /slots, and
        // what the server made after the cut is not what the model was denied).
        assert!(!dir.path().join("lost_turn_0.request.json").exists());
        assert_eq!(lines[3].get("request_saved"), None, "{}", lines[3]);
        assert_eq!(lines[3].get("generated_unavailable"), None, "{}", lines[3]);
        assert!(!dir.path().join("lost_turn_3.request.json").exists());
        for (seq, line) in lines.iter().enumerate().take(3).skip(1) {
            let name = format!("lost_turn_{seq}.request.json");
            assert_eq!(line["request_saved"], name.as_str(), "{line}");
            let req: serde_json::Value =
                serde_json::from_slice(&std::fs::read(dir.path().join(&name)).unwrap()).unwrap();
            assert_eq!(req["seed"], 42, "as sent upstream, settings applied");
            assert!(req["messages"].is_array());
        }
        // The raw generated text of the turn, and what of it never reached the client.
        assert_eq!(lines[2]["generated_saved"], "lost_turn_2.generated.txt");
        assert_eq!(
            std::fs::read_to_string(dir.path().join("lost_turn_2.generated.txt")).unwrap(),
            format!("Let me think about the design some more.{LOST_TEXT}")
        );
        assert_eq!(lines[2]["unstreamed_chars"], LOST_TEXT.chars().count());
        assert_eq!(lines[2]["unstreamed_head"], LOST_TEXT);
        // The slot held another generation: nothing saved, and the trace says why.
        assert_eq!(lines[1].get("generated_saved"), None, "{}", lines[1]);
        assert!(!dir.path().join("lost_turn_1.generated.txt").exists());
        assert!(
            lines[1]["generated_unavailable"]
                .as_str()
                .unwrap()
                .contains("another generation"),
            "{}",
            lines[1]
        );
        for (line, needle, malformed) in [
            (&lines[1], "<function=bash>", true),
            (&lines[2], "design some more", false),
        ] {
            assert_eq!(line["ended_in_reasoning"], true, "{line}");
            assert_eq!(line["finish_reason"], "stop");
            assert!(
                line["reasoning_tail"].as_str().unwrap().contains(needle),
                "{line}"
            );
            assert_eq!(line["malformed_tool_call"], malformed, "{line}");
        }
    }

    #[tokio::test]
    async fn proxy_aborts_on_reworded_non_mutating_same_tool_loop() {
        let counter = Arc::new(AtomicU32::new(0));
        let c_bg = counter.clone();
        let mock_app = Router::new().route(
            "/v1/chat/completions",
            post(move |_body: Bytes| {
                let c = c_bg.clone();
                async move {
                    let n = c.fetch_add(1, Ordering::Relaxed);
                    // Different args every turn, same non-mutating tool "execute"
                    let args = format!("{{\"code\":\"return {n}\"}}");
                    let body = serde_json::json!({
                        "choices": [{
                            "message": {
                                "role": "assistant",
                                "tool_calls": [{
                                    "id": format!("call_{n}"),
                                    "type": "function",
                                    "function": { "name": "execute", "arguments": args }
                                }]
                            }
                        }],
                        "usage": { "prompt_tokens": 50, "completion_tokens": 10 }
                    });
                    (StatusCode::OK, axum::Json(body)).into_response()
                }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, mock_app).await;
        });

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("proxy2.sock");
        let proxy = RunProxyHandle::start(
            "run-sem".into(),
            sock.clone(),
            format!("http://{addr}"),
            dir.path().join("trace2.jsonl"),
            RunSettings {
                model: None,
                seed: 0,
                sampling: None,
            },
            LoopLimits {
                max_identical_repeats: 4,
                max_same_tool_repeats: 3,
                max_turns: 40,
            },
            None,
            None,
            None,
        )
        .await
        .unwrap();

        for _ in 0..3 {
            let stream = UnixStream::connect(&sock).await.unwrap();
            let io = TokioIo::new(stream);
            let (mut sender, conn) = http1::handshake(io).await.unwrap();
            tokio::spawn(async move {
                let _ = conn.await;
            });
            let payload = serde_json::json!({
                "model": "test",
                "stream": false,
                "tools": [{"type":"function","function":{"name":"execute"}}],
                "messages": [{"role":"user","content": "go"}]
            });
            let req = hyper::Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("host", "localhost")
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(
                    serde_json::to_vec(&payload).unwrap(),
                )))
                .unwrap();
            let resp = sender.send_request(req).await.unwrap();
            let _ = resp.into_body().collect().await.unwrap();
        }
        assert!(
            proxy.is_loop_aborted(),
            "3 consecutive reworded execute calls should abort"
        );
        let sum = proxy.stop_and_summarize().await;
        assert!(sum.loop_aborted);
    }

    #[tokio::test]
    async fn proxy_aborts_on_readonly_shell_loop_but_allows_mutating_shell() {
        // Repro: live C05 ran 1,790 consecutive read-only `shell` commands (`sed -n`, `grep -n`)
        // with slightly varying line ranges on `src/vm.rs`, evading loop detection because `shell`
        // was treated as unconditionally mutating.
        let cmds = Arc::new(vec![
            r#"cd /workspace && sed -n '269,295p' src/vm.rs"#,
            r#"cd /workspace && grep -n "fn eval_var\|current_closure" src/vm.rs | head -20"#,
            r#"cd /workspace && sed -n '385,400p' src/vm.rs"#,
        ]);
        let counter = Arc::new(AtomicU32::new(0));
        let c_bg = counter.clone();
        let cmds_bg = cmds.clone();
        let mock_app = Router::new().route(
            "/v1/chat/completions",
            post(move |_body: Bytes| {
                let c = c_bg.clone();
                let cmds = cmds_bg.clone();
                async move {
                    let n = c.fetch_add(1, Ordering::Relaxed) as usize;
                    let cmd = cmds[n % cmds.len()];
                    let args = serde_json::json!({ "command": cmd }).to_string();
                    let body = serde_json::json!({
                        "choices": [{
                            "message": {
                                "role": "assistant",
                                "tool_calls": [{
                                    "id": format!("call_{n}"),
                                    "type": "function",
                                    "function": { "name": "shell", "arguments": args }
                                }]
                            }
                        }],
                        "usage": { "prompt_tokens": 50, "completion_tokens": 10 }
                    });
                    (StatusCode::OK, axum::Json(body)).into_response()
                }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, mock_app).await;
        });

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("proxy-ro-shell.sock");
        let proxy = RunProxyHandle::start(
            "run-ro-shell".into(),
            sock.clone(),
            format!("http://{addr}"),
            dir.path().join("trace-ro.jsonl"),
            RunSettings {
                model: None,
                seed: 0,
                sampling: None,
            },
            LoopLimits {
                max_identical_repeats: 4,
                max_same_tool_repeats: 3,
                max_turns: 40,
            },
            None,
            None,
            None,
        )
        .await
        .unwrap();

        for _ in 0..3 {
            let stream = UnixStream::connect(&sock).await.unwrap();
            let io = TokioIo::new(stream);
            let (mut sender, conn) = http1::handshake(io).await.unwrap();
            tokio::spawn(async move {
                let _ = conn.await;
            });
            let payload = serde_json::json!({
                "model": "test",
                "stream": false,
                "tools": [{"type":"function","function":{"name":"shell"}}],
                "messages": [{"role":"user","content": "go"}]
            });
            let req = hyper::Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("host", "localhost")
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(
                    serde_json::to_vec(&payload).unwrap(),
                )))
                .unwrap();
            let resp = sender.send_request(req).await.unwrap();
            let _ = resp.into_body().collect().await.unwrap();
        }
        assert!(
            proxy.is_loop_aborted(),
            "3 consecutive read-only sed/grep shell calls should trigger loop abort"
        );
        let sum = proxy.stop_and_summarize().await;
        assert!(sum.loop_aborted);

        // Counter-check: varied build/test/sleep shell commands (like C09 benchmarking) must NOT
        // trigger the read-only shell loop guard.
        let mut_cmds = Arc::new(vec![
            "cd /workspace && cargo test test_a 2>&1 | tail -20",
            "sleep 10; cat /tmp/bench.log",
            "cd /workspace && sed -i 's/foo/bar/' src/lib.rs",
            "cd /workspace && echo hi > /tmp/out.txt",
        ]);
        let counter2 = Arc::new(AtomicU32::new(0));
        let c2_bg = counter2.clone();
        let m_bg = mut_cmds.clone();
        let mock_app2 = Router::new().route(
            "/v1/chat/completions",
            post(move |_body: Bytes| {
                let c = c2_bg.clone();
                let cmds = m_bg.clone();
                async move {
                    let n = c.fetch_add(1, Ordering::Relaxed) as usize;
                    let cmd = cmds[n % cmds.len()];
                    let args = serde_json::json!({ "command": cmd }).to_string();
                    let body = serde_json::json!({
                        "choices": [{
                            "message": {
                                "role": "assistant",
                                "tool_calls": [{
                                    "id": format!("call_{n}"),
                                    "type": "function",
                                    "function": { "name": "shell", "arguments": args }
                                }]
                            }
                        }],
                        "usage": { "prompt_tokens": 50, "completion_tokens": 10 }
                    });
                    (StatusCode::OK, axum::Json(body)).into_response()
                }
            }),
        );
        let listener2 = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr2 = listener2.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener2, mock_app2).await;
        });

        let sock2 = dir.path().join("proxy-mut-shell.sock");
        let proxy2 = RunProxyHandle::start(
            "run-mut-shell".into(),
            sock2.clone(),
            format!("http://{addr2}"),
            dir.path().join("trace-mut.jsonl"),
            RunSettings {
                model: None,
                seed: 0,
                sampling: None,
            },
            LoopLimits {
                max_identical_repeats: 4,
                max_same_tool_repeats: 3,
                max_turns: 40,
            },
            None,
            None,
            None,
        )
        .await
        .unwrap();

        for _ in 0..4 {
            let stream = UnixStream::connect(&sock2).await.unwrap();
            let io = TokioIo::new(stream);
            let (mut sender, conn) = http1::handshake(io).await.unwrap();
            tokio::spawn(async move {
                let _ = conn.await;
            });
            let payload = serde_json::json!({
                "model": "test",
                "stream": false,
                "tools": [{"type":"function","function":{"name":"shell"}}],
                "messages": [{"role":"user","content": "go"}]
            });
            let req = hyper::Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("host", "localhost")
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(
                    serde_json::to_vec(&payload).unwrap(),
                )))
                .unwrap();
            let resp = sender.send_request(req).await.unwrap();
            let _ = resp.into_body().collect().await.unwrap();
        }
        assert!(
            !proxy2.is_loop_aborted(),
            "varied cargo/sleep/sed-i/redirect shell commands must not trigger read-only shell loop"
        );
        let sum2 = proxy2.stop_and_summarize().await;
        assert!(!sum2.loop_aborted);
    }

    #[test]
    fn readonly_shell_command_classifier_edge_cases() {
        // Pure read-only inspection commands -> true
        for cmd in [
            "cd /workspace && sed -n '269,295p' src/vm.rs",
            r#"cd /workspace && grep -n "fn eval_var\|current_closure" src/vm.rs | head -20"#,
            "cat src/lib.rs 2>&1 | nl -ba | tail -30",
            "LC_ALL=C grep -n 'foo > bar' src/main.rs 2>/dev/null",
            "cd /workspace && git -C /workspace status --short && git log --oneline | head -10",
            "find /workspace -type f -name '*.rs' | sort | uniq",
            "ls -la src/ && wc -l src/*.rs",
        ] {
            assert!(
                is_readonly_shell_command(cmd),
                "expected read-only shell command: {cmd}"
            );
        }

        // Mutating, build/test, polling, redirection, substitution, or ambiguous -> false
        for cmd in [
            "",
            "cd /workspace",
            "cd /workspace && cargo test 2>&1 | tail -20",
            "sleep 15; cat /tmp/bench.log",
            "sed -i 's/a/b/' src/vm.rs",
            "sed -ni 's/a/b/' src/vm.rs",
            "sed --in-place=.bak 's/a/b/' src/vm.rs",
            "sed -f script.sed src/vm.rs",
            "find /workspace -name '*.tmp' -delete",
            "find /workspace -exec rm {} +",
            "sort -o out.txt in.txt",
            "sort -uo out.txt in.txt",
            "git commit -m 'wip'",
            "git -c core.pager=evil status",
            "git branch new-branch",
            "echo hi > /tmp/out.txt",
            "cat >> src/lib.rs << 'EOF'\nfoo\nEOF",
            "echo $(rm -rf /tmp/x)",
            "echo \"$(touch /tmp/x)\"",
            "echo `date`",
            "cat src/lib.rs &",
            "cat <(ls)",
            "grep -n 'unclosed src/vm.rs",
        ] {
            assert!(
                !is_readonly_shell_command(cmd),
                "expected non-readonly shell command: {cmd}"
            );
        }
    }

    #[tokio::test]
    async fn proxy_stops_at_the_turn_limit_without_calling_it_a_loop() {
        // A model making progress (a different edit every turn) that reaches the turn cap is
        // stopped, but reported as turn-limited, not as a tool-call loop: live, Qwen3.6 Q8_0's
        // C07 run was logged "consecutive tool-call loop detected" at turn 150 while testing
        // and fixing different formatter cases.
        let counter = Arc::new(AtomicU32::new(0));
        let c_bg = counter.clone();
        let mock_app = Router::new().route(
            "/v1/chat/completions",
            post(move |_body: Bytes| {
                let c = c_bg.clone();
                async move {
                    let n = c.fetch_add(1, Ordering::Relaxed);
                    let args = format!("{{\"path\":\"src/f{n}.rs\",\"newString\":\"{n}\"}}");
                    let body = serde_json::json!({
                        "choices": [{
                            "message": {
                                "role": "assistant",
                                "tool_calls": [{
                                    "id": format!("call_{n}"),
                                    "type": "function",
                                    "function": { "name": "edit", "arguments": args }
                                }]
                            }
                        }],
                        "usage": { "prompt_tokens": 50, "completion_tokens": 10 }
                    });
                    (StatusCode::OK, axum::Json(body)).into_response()
                }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, mock_app).await;
        });

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("proxy-turns.sock");
        let proxy = RunProxyHandle::start(
            "run-turns".into(),
            sock.clone(),
            format!("http://{addr}"),
            dir.path().join("trace-turns.jsonl"),
            RunSettings {
                model: None,
                seed: 0,
                sampling: None,
            },
            LoopLimits {
                max_identical_repeats: 4,
                max_same_tool_repeats: 8,
                max_turns: 3,
            },
            None,
            None,
            None,
        )
        .await
        .unwrap();

        for i in 0..3 {
            assert!(!proxy.is_turn_limited(), "stopped early, before turn {i}");
            let stream = UnixStream::connect(&sock).await.unwrap();
            let (mut sender, conn) = http1::handshake(TokioIo::new(stream)).await.unwrap();
            tokio::spawn(async move {
                let _ = conn.await;
            });
            let payload = serde_json::json!({
                "model": "test",
                "stream": false,
                "tools": [{"type":"function","function":{"name":"edit"}}],
                "messages": [{"role":"user","content": "go"}]
            });
            let req = hyper::Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("host", "localhost")
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(
                    serde_json::to_vec(&payload).unwrap(),
                )))
                .unwrap();
            let resp = sender.send_request(req).await.unwrap();
            let _ = resp.into_body().collect().await.unwrap();
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        assert!(proxy.is_turn_limited(), "the 3rd turn reaches the cap");
        assert!(!proxy.is_loop_aborted(), "distinct edits are not a loop");
        let sum = proxy.stop_and_summarize().await;
        assert_eq!(sum.total_requests, 3);
        assert!(sum.turn_limited);
        assert!(!sum.loop_aborted);
        assert_eq!(sum.repeated_cmd_loops, 0);
    }

    #[tokio::test]
    async fn proxy_short_circuits_title_generator_and_caps_missing_max_tokens() {
        let upstream_hits = Arc::new(AtomicU32::new(0));
        let seen_max_tokens = Arc::new(Mutex::new(None::<u64>));
        let hits_bg = upstream_hits.clone();
        let max_bg = seen_max_tokens.clone();
        let mock_app = Router::new().route(
            "/v1/chat/completions",
            post(move |body: Bytes| {
                let hits = hits_bg.clone();
                let max_t = max_bg.clone();
                async move {
                    hits.fetch_add(1, Ordering::Relaxed);
                    if let Ok(v) = serde_json::from_slice::<serde_json::Value>(&body) {
                        *max_t.lock().unwrap() = v.get("max_tokens").and_then(|x| x.as_u64());
                    }
                    let resp = serde_json::json!({
                        "choices": [{"message": {"role": "assistant", "content": "done"}}],
                        "usage": {"prompt_tokens": 100, "completion_tokens": 5}
                    });
                    (StatusCode::OK, axum::Json(resp)).into_response()
                }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, mock_app).await;
        });

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("proxy3.sock");
        let proxy = RunProxyHandle::start(
            "run-title".into(),
            sock.clone(),
            format!("http://{addr}"),
            dir.path().join("trace3.jsonl"),
            RunSettings {
                model: None,
                seed: 0,
                sampling: None,
            },
            LoopLimits::default(),
            None,
            None,
            None,
        )
        .await
        .unwrap();

        // 1. OpenCode 2.4.3 title-generator request (no tools, real system/user phrasing)
        let title_payload = serde_json::json!({
            "model": "test",
            "stream": true,
            "messages": [
                {"role": "system", "content": "You name conversations so the user can find them later in a list of past sessions. Reply with a title for it and nothing else."},
                {"role": "user", "content": "Here is the first message of the conversation:\n\n<message>\nFix the bug in src/lib.rs\n</message>\n\nReply with only the title."}
            ]
        });
        {
            let stream = UnixStream::connect(&sock).await.unwrap();
            let io = TokioIo::new(stream);
            let (mut sender, conn) = http1::handshake(io).await.unwrap();
            tokio::spawn(async move {
                let _ = conn.await;
            });
            let req = hyper::Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("host", "localhost")
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(
                    serde_json::to_vec(&title_payload).unwrap(),
                )))
                .unwrap();
            let resp = sender.send_request(req).await.unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
            let body = resp.into_body().collect().await.unwrap().to_bytes();
            let text = String::from_utf8_lossy(&body);
            assert!(
                text.contains("data:") && text.contains("[DONE]"),
                "expected SSE response, got: {text}"
            );
        }
        assert_eq!(
            upstream_hits.load(Ordering::Relaxed),
            0,
            "OpenCode title-generator request must NOT hit upstream inference slot"
        );

        // 2. Real coding request with tools and omitted max_tokens -> hits upstream with default max_tokens cap
        let coding_payload = serde_json::json!({
            "model": "test",
            "stream": false,
            "tools": [{"type":"function","function":{"name":"shell"}}],
            "messages": [{"role":"user","content":"Solve the task"}]
        });
        {
            let stream = UnixStream::connect(&sock).await.unwrap();
            let io = TokioIo::new(stream);
            let (mut sender, conn) = http1::handshake(io).await.unwrap();
            tokio::spawn(async move {
                let _ = conn.await;
            });
            let req = hyper::Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("host", "localhost")
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(
                    serde_json::to_vec(&coding_payload).unwrap(),
                )))
                .unwrap();
            let resp = sender.send_request(req).await.unwrap();
            let _ = resp.into_body().collect().await.unwrap();
        }
        assert_eq!(upstream_hits.load(Ordering::Relaxed), 1);
        assert_eq!(
            *seen_max_tokens.lock().unwrap(),
            Some(16_384),
            "omitted max_tokens should be capped to 16384 to prevent infinite thinking loops"
        );

        let sum = proxy.stop_and_summarize().await;
        assert_eq!(
            sum.total_requests, 1,
            "title-gen must not pollute coding request count"
        );
    }

    #[test]
    fn stream_parser_keeps_llama_service_times() {
        let mut p = StreamParseState::default();
        p.feed_bytes(b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n");
        p.feed_bytes(
            b"data: {\"choices\":[{\"delta\":{}}],\"timings\":{\"prompt_ms\":202.07,\"predicted_ms\":246286.65,\"prompt_per_second\":2914.9,\"predicted_per_second\":133.0}}\n\n",
        );
        p.feed_bytes(b"data: [DONE]\n\n");
        assert_eq!(
            (p.prompt_ms, p.predicted_ms),
            (Some(202.07), Some(246_286.65))
        );
    }

    #[test]
    fn stream_parser_keeps_the_finish_reason() {
        let mut p = StreamParseState::default();
        p.feed_bytes(
            b"data: {\"choices\":[{\"delta\":{\"content\":\"x\"},\"finish_reason\":null}]}\n\n",
        );
        p.feed_bytes(b"data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"length\"}]}\n\n");
        assert_eq!(p.finish_reason.as_deref(), Some("length"));
    }

    #[test]
    fn cut_off_responses_keep_the_tail_of_what_was_generated() {
        // A response cut off at the output limit: keep the last 4000 chars of its text, its
        // reasoning and its last tool call's arguments, so runaway repetition can be told
        // from real work (e.g. one huge file write).
        let long = "é".repeat(5000);
        let calls = vec![("write".to_string(), format!("{{\"content\":\"{long}"))];
        let f = turn_end_fields(Some("length"), &long, "thinking", &calls);
        assert_eq!(f["finish_reason"], "length");
        assert_eq!(f["content_tail"].as_str().unwrap().chars().count(), 4000);
        assert_eq!(f["reasoning_tail"], "thinking");
        assert_eq!(f["tool_call_tail"]["name"], "write");
        assert_eq!(
            f["tool_call_tail"]["args_tail"]
                .as_str()
                .unwrap()
                .chars()
                .count(),
            4000
        );
        // A normal response records only why it ended.
        let f = turn_end_fields(Some("tool_calls"), "ok", "", &[]);
        assert_eq!(f.len(), 1);
        assert_eq!(f["finish_reason"], "tool_calls");
        assert!(turn_end_fields(None, "", "", &[]).is_empty());
    }

    #[tokio::test]
    async fn proxy_aborts_on_consecutive_upstream_502_errors() {
        // Bind then drop a TCP listener to obtain a guaranteed-closed loopback port.
        let dead_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let dead_addr = dead_listener.local_addr().unwrap();
        drop(dead_listener);

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("proxy-502.sock");
        let proxy = RunProxyHandle::start(
            "run-502".into(),
            sock.clone(),
            format!("http://{dead_addr}"),
            dir.path().join("trace-502.jsonl"),
            RunSettings::default(),
            LoopLimits::default(),
            None,
            None,
            None,
        )
        .await
        .unwrap();

        let payload = serde_json::json!({
            "model": "test",
            "stream": false,
            "tools": [{"type":"function","function":{"name":"shell"}}],
            "messages": [{"role":"user","content":"Solve the task"}]
        });
        let stop_notify = proxy.stop.notify.clone();
        let notified = stop_notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();

        for _ in 0..3 {
            let stream = UnixStream::connect(&sock).await.unwrap();
            let io = TokioIo::new(stream);
            let (mut sender, conn) = http1::handshake(io).await.unwrap();
            tokio::spawn(async move {
                let _ = conn.await;
            });
            let req = hyper::Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("host", "localhost")
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(
                    serde_json::to_vec(&payload).unwrap(),
                )))
                .unwrap();
            let resp = sender.send_request(req).await.unwrap();
            assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);
            let _ = resp.into_body().collect().await.unwrap();
        }

        // After 3 consecutive 502s, the proxy must signal stop immediately (not wait for retries).
        tokio::time::timeout(std::time::Duration::from_millis(500), &mut notified)
            .await
            .expect("proxy must notify stop after consecutive upstream 502 errors");
        assert!(proxy.stop.upstream_dead());
        assert!(!proxy.is_loop_aborted());
        assert!(!proxy.is_turn_limited());
        let sum = proxy.stop_and_summarize().await;
        assert_eq!(sum.total_requests, 3);
        assert_eq!(sum.upstream_errors, 3);
        assert!(sum.upstream_aborted);
        assert!(!sum.loop_aborted);
        assert!(!sum.turn_limited);
    }

    #[tokio::test]
    async fn transient_upstream_502_resets_when_upstream_recovers() {
        // Two 502s followed by a 200 must reset consecutive_upstream_errors and not abort.
        let calls = Arc::new(AtomicU32::new(0));
        let calls_bg = calls.clone();
        let mock_app = Router::new().route(
            "/v1/chat/completions",
            post(move |_body: Bytes| {
                let c = calls_bg.clone();
                async move {
                    let n = c.fetch_add(1, Ordering::Relaxed);
                    if n < 2 || n == 3 || n == 4 {
                        return (StatusCode::BAD_GATEWAY, "transient").into_response();
                    }
                    let body = serde_json::json!({
                        "choices": [{"message": {"role": "assistant", "content": "ok"}}],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5}
                    });
                    (StatusCode::OK, axum::Json(body)).into_response()
                }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, mock_app).await;
        });

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("proxy-transient-502.sock");
        let proxy = RunProxyHandle::start(
            "run-transient-502".into(),
            sock.clone(),
            format!("http://{addr}"),
            dir.path().join("trace-transient-502.jsonl"),
            RunSettings::default(),
            LoopLimits::default(),
            None,
            None,
            None,
        )
        .await
        .unwrap();

        let payload = serde_json::json!({
            "model": "test",
            "stream": false,
            "messages": [{"role":"user","content":"hi"}]
        });
        for _ in 0..5 {
            let stream = UnixStream::connect(&sock).await.unwrap();
            let io = TokioIo::new(stream);
            let (mut sender, conn) = http1::handshake(io).await.unwrap();
            tokio::spawn(async move {
                let _ = conn.await;
            });
            let req = hyper::Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("host", "localhost")
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(
                    serde_json::to_vec(&payload).unwrap(),
                )))
                .unwrap();
            let resp = sender.send_request(req).await.unwrap();
            let _ = resp.into_body().collect().await.unwrap();
        }

        // Pattern: 502, 502, 200 (resets), 502, 502 -> 4 total errors, never 3 consecutive.
        assert!(!proxy.stop.upstream_dead());
        let sum = proxy.stop_and_summarize().await;
        assert_eq!(sum.total_requests, 5);
        assert_eq!(sum.upstream_errors, 4);
        assert!(!sum.upstream_aborted);
    }

    #[tokio::test]
    async fn proxy_reports_live_in_flight_streaming_progress() {
        let release = Arc::new(Notify::new());
        let sent_chunks = Arc::new(Notify::new());
        let rel_bg = release.clone();
        let sent_bg = sent_chunks.clone();

        let mock_app = Router::new().route(
            "/v1/chat/completions",
            post(move |_body: Bytes| {
                let rel = rel_bg.clone();
                let sent = sent_bg.clone();
                async move {
                    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(16);
                    tokio::spawn(async move {
                        for i in 0..5 {
                            let line = format!(
                                "data: {{\"choices\":[{{\"delta\":{{\"reasoning_content\":\"tok{i} \"}}}}]}}\n\n"
                            );
                            let _ = tx.send(Ok(Bytes::from(line))).await;
                        }
                        sent.notify_one();
                        rel.notified().await;
                        let done = "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
                        let _ = tx.send(Ok(Bytes::from(done))).await;
                    });
                    let mut headers = HeaderMap::new();
                    headers.insert(
                        HeaderName::from_static("content-type"),
                        HeaderValue::from_static("text/event-stream"),
                    );
                    (
                        StatusCode::OK,
                        headers,
                        Body::from_stream(tokio_stream::wrappers::ReceiverStream::new(rx)),
                    )
                        .into_response()
                }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, mock_app).await;
        });

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("proxy-live.sock");
        let proxy = RunProxyHandle::start(
            "run-live".into(),
            sock.clone(),
            format!("http://{addr}"),
            dir.path().join("trace-live.jsonl"),
            RunSettings::default(),
            LoopLimits::default(),
            None,
            None,
            None,
        )
        .await
        .unwrap();
        let live = proxy.live_handle();
        assert!(live.in_flight_snapshot().is_none());

        let payload = serde_json::json!({
            "model": "test",
            "stream": true,
            "messages": [{"role":"user","content":"think"}]
        });
        let client_task = tokio::spawn(async move {
            let stream = UnixStream::connect(&sock).await.unwrap();
            let io = TokioIo::new(stream);
            let (mut sender, conn) = http1::handshake(io).await.unwrap();
            tokio::spawn(async move {
                let _ = conn.await;
            });
            let req = hyper::Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header("host", "localhost")
                .header("content-type", "application/json")
                .body(Full::new(Bytes::from(
                    serde_json::to_vec(&payload).unwrap(),
                )))
                .unwrap();
            let resp = sender.send_request(req).await.unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
            let _ = resp.into_body().collect().await.unwrap();
        });

        sent_chunks.notified().await;
        // Poll briefly until the proxy has parsed all 5 chunks from the upstream SSE stream.
        let mut snap = None;
        for _ in 0..40 {
            if let Some(s) = live.in_flight_snapshot()
                && s.streamed_tokens >= 5
            {
                snap = Some(s);
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(25)).await;
        }
        let snap = snap.expect("expected live in-flight snapshot while SSE stream is open");
        assert_eq!(snap.turn_idx, 0);
        assert_eq!(snap.streamed_tokens, 5);
        assert!(snap.elapsed_secs > 0.0);

        release.notify_one();
        client_task.await.unwrap();
        // Once the turn finishes, the in-flight entry must be cleared automatically.
        for _ in 0..40 {
            if live.in_flight_snapshot().is_none() {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(25)).await;
        }
        assert!(
            live.in_flight_snapshot().is_none(),
            "in_flight_snapshot must clear after turn completes"
        );
        let _ = proxy.stop_and_summarize().await;
    }
}
