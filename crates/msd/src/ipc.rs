use crate::artifacts;
use crate::docker::DockerCtl;
use crate::hopper;
use crate::hw;
use crate::state::DaemonState;
use crate::suites;
use axum::extract::{Path as AxumPath, Query, State};
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, patch, post};
use axum::{Json, Router};
use futures_util::stream::Stream;
use ms_core::db_ro;
use ms_core::ipc::{
    ErrorResponse, HealthResponse, HwResponse, InspectRunResponse, LeaderboardQuery,
    LeaderboardResponse, QueueResponse, RunsQuery, StatusResponse, SuitesResponse,
};
use ms_core::log_io::{read_run_log_events, read_text_plain_or_zst};
use ms_core::scoring::{SortMode, build_quant_cliff_reports, score_configs};
use ms_core::types::LogStream;
use serde::Deserialize;
use std::convert::Infallible;
use std::str::FromStr;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;
use tokio_stream::StreamExt;
use tokio_stream::wrappers::BroadcastStream;

pub fn build_router(state: Arc<DaemonState>) -> Router {
    Router::new()
        .route("/v1/health", get(health))
        .route("/v1/status", get(status))
        .route("/v1/daemon/stop", post(daemon_stop))
        .route("/v1/daemon/drain", post(daemon_drain))
        .route("/v1/hw", get(get_hw))
        .route("/v1/hw/refresh", post(refresh_hw))
        .route("/v1/hopper/models", post(post_add_models))
        .route("/v1/hopper/models/{*id}", patch(patch_hopper_model))
        .route("/v1/models/update", post(post_update_models))
        .route("/v1/hopper/queue", get(get_queue))
        .route("/v1/runs/control", post(post_run_control))
        .route("/v1/runs/rerun", post(post_rerun))
        // The same, for msc versions that may name a task: an older msd answers 404 here
        // instead of ignoring the task and re-running every failed run of the model.
        .route("/v1/runs/reruns", post(post_rerun))
        .route("/v1/leaderboard", get(get_leaderboard))
        .route("/v1/runs", get(get_runs))
        .route("/v1/runs/{id}", get(inspect_run))
        .route("/v1/runs/{id}/logs", get(get_run_logs))
        .route("/v1/configs/{id}/logs", get(get_config_logs))
        .route("/v1/reports/quant-cliff/{*model}", get(quant_cliff))
        .route("/v1/suites", get(get_suites).post(post_add_suite))
        .route("/v1/suites/validate", post(post_validate_suites))
        .route("/v1/events", get(events_sse))
        .route("/v1/gc", post(post_gc))
        .with_state(state)
}

#[derive(Debug)]
struct ApiError(StatusCode, String);

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.0, Json(ErrorResponse { error: self.1 })).into_response()
    }
}

fn err_resp(code: StatusCode, msg: impl Into<String>) -> ApiError {
    ApiError(code, msg.into())
}

async fn health(State(st): State<Arc<DaemonState>>) -> Json<HealthResponse> {
    st.touch_activity();
    Json(HealthResponse {
        ok: true,
        version: env!("CARGO_PKG_VERSION").to_string(),
        pid: std::process::id(),
        binary_stale: st.binary_stale(),
        draining: st.drain_requested.load(Ordering::Relaxed),
    })
}

async fn status(State(st): State<Arc<DaemonState>>) -> Result<Json<StatusResponse>, ApiError> {
    st.touch_activity();
    let snapshot = st.current_snapshot();
    let active_run_id = st.active_run_id();
    let l1_min = st.cfg.l1_min_pass_rate;
    let devices = st.cfg.enabled_devices.clone();
    let (queue, champion) = st
        .db
        .read(move |conn| {
            let queue = db_ro::queue_counts(conn, &devices)?;
            let cfgs = db_ro::list_configs(conn)?;
            let tasks = db_ro::list_tasks(conn)?;
            let runs = db_ro::list_runs(
                conn,
                &RunsQuery {
                    model_id: None,
                    config_id: None,
                    status: None,
                    level: None,
                    limit: None,
                },
            )?;
            let (_, qualified, _) = score_configs(&cfgs, &tasks, &runs, l1_min, SortMode::Accuracy);
            Ok((queue, qualified.into_iter().next()))
        })
        .await
        .map_err(|e| err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    Ok(Json(StatusResponse {
        daemon_running: true,
        snapshot: Some(snapshot),
        queue,
        champion,
        active_run_id,
    }))
}

async fn daemon_stop(State(st): State<Arc<DaemonState>>) -> Json<serde_json::Value> {
    st.request_shutdown();
    Json(serde_json::json!({ "stopping": true }))
}

/// Drained stop: let the in-flight run finish and be recorded, then shut down.
async fn daemon_drain(State(st): State<Arc<DaemonState>>) -> Json<serde_json::Value> {
    let immediate = st.request_drain();
    Json(serde_json::json!({ "stopping": true, "draining": !immediate }))
}

async fn post_add_models(
    State(st): State<Arc<DaemonState>>,
    Json(req): Json<ms_core::AddModelsRequest>,
) -> Result<Json<ms_core::AddModelsResponse>, ApiError> {
    st.touch_activity();
    let resp = hopper::enqueue_models(st, req)
        .await
        .map_err(|e| err_resp(StatusCode::BAD_REQUEST, e.to_string()))?;
    Ok(Json(resp))
}

async fn patch_hopper_model(
    State(st): State<Arc<DaemonState>>,
    AxumPath(model_id): AxumPath<String>,
    Json(req): Json<ms_core::PatchModelRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    st.touch_activity();
    hopper::patch_model(&st, &model_id, req)
        .await
        .map_err(|e| err_resp(StatusCode::BAD_REQUEST, e.to_string()))?;
    Ok(Json(serde_json::json!({ "ok": true })))
}

async fn post_run_control(
    State(st): State<Arc<DaemonState>>,
    Json(req): Json<ms_core::RunControlRequest>,
) -> Result<Json<serde_json::Value>, ApiError> {
    st.touch_activity();
    hopper::handle_run_control(&st, req)
        .await
        .map_err(|e| err_resp(StatusCode::BAD_REQUEST, e.to_string()))?;
    Ok(Json(serde_json::json!({ "ok": true })))
}

async fn get_hw(State(st): State<Arc<DaemonState>>) -> Json<HwResponse> {
    st.touch_activity();
    let profile = st.hw_profile.read().await.clone();
    let warnings = st.hw_warnings.read().await.clone();
    Json(HwResponse { profile, warnings })
}

async fn refresh_hw(State(st): State<Arc<DaemonState>>) -> Result<Json<HwResponse>, ApiError> {
    st.touch_activity();
    let (profile, warnings) = hw::probe_host(&st.cfg)
        .await
        .map_err(|e| err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    st.db
        .upsert_hw_profile(profile.clone())
        .await
        .map_err(|e| err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    *st.hw_profile.write().await = profile.clone();
    *st.hw_warnings.write().await = warnings.clone();
    Ok(Json(HwResponse { profile, warnings }))
}

async fn get_queue(State(st): State<Arc<DaemonState>>) -> Result<Json<QueueResponse>, ApiError> {
    st.touch_activity();
    let (models, mut configs) = st
        .db
        .read(|conn| Ok((db_ro::list_models(conn)?, db_ro::list_configs(conn)?)))
        .await
        .map_err(|e| err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    // Say why runnable work on a disabled device does not move.
    for c in configs.iter_mut() {
        if c.status.is_runnable()
            && !st.cfg.device_enabled(c.device)
            && c.skip_or_fail_reason.is_none()
        {
            c.skip_or_fail_reason = Some("device disabled (enabled_devices)".to_string());
        }
    }
    Ok(Json(QueueResponse { models, configs }))
}

async fn get_leaderboard(
    State(st): State<Arc<DaemonState>>,
    Query(q): Query<LeaderboardQuery>,
) -> Result<Json<LeaderboardResponse>, ApiError> {
    st.touch_activity();
    let sort = q.sort.unwrap_or(SortMode::Accuracy);
    let hw_filter = q.hw;
    let level_filter = q.level;
    let show_disq = q.show_disqualified.unwrap_or(true);
    let l1_min = st.cfg.l1_min_pass_rate;

    let resp = st
        .db
        .read(move |conn| {
            let mut cfgs = db_ro::list_configs(conn)?;
            if let Some(hw) = hw_filter {
                cfgs.retain(|c| c.device == hw);
            }
            let mut tasks = db_ro::list_tasks(conn)?;
            if let Some(lvl) = level_filter {
                tasks.retain(|t| t.level == lvl);
            }
            let runs = db_ro::list_runs(
                conn,
                &RunsQuery {
                    model_id: None,
                    config_id: None,
                    status: None,
                    level: level_filter,
                    limit: None,
                },
            )?;
            let (total_suite_weight, qualified, disqualified) =
                score_configs(&cfgs, &tasks, &runs, l1_min, sort);
            Ok(LeaderboardResponse {
                total_suite_weight,
                qualified,
                disqualified: if show_disq { disqualified } else { vec![] },
            })
        })
        .await
        .map_err(|e| err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(resp))
}

async fn get_runs(
    State(st): State<Arc<DaemonState>>,
    Query(q): Query<RunsQuery>,
) -> Result<Json<Vec<ms_core::RunRecord>>, ApiError> {
    st.touch_activity();
    let runs = st
        .db
        .read(move |conn| db_ro::list_runs(conn, &q))
        .await
        .map_err(|e| err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(runs))
}

async fn inspect_run(
    State(st): State<Arc<DaemonState>>,
    AxumPath(run_id): AxumPath<String>,
) -> Result<Json<InspectRunResponse>, ApiError> {
    st.touch_activity();
    let resp = st
        .db
        .read(move |conn| {
            let run = db_ro::get_run(conn, &run_id)?;
            let Some(run) = run else {
                return Ok(None);
            };
            let config = db_ro::get_config(conn, &run.config_id)?;
            let task = db_ro::get_task(conn, &run.task_id)?;
            let requests = db_ro::list_llm_requests(conn, &run.id)?;
            let patch_diff = run.artifact_dir.as_deref().and_then(|d| {
                std::fs::read_to_string(std::path::Path::new(d).join("patch.diff")).ok()
            });
            let eval_log_tail = run
                .artifact_dir
                .as_deref()
                .and_then(|d| {
                    read_text_plain_or_zst(&std::path::Path::new(d).join("eval.log"), Some(80)).ok()
                })
                .flatten();
            let ended_in_reasoning_turns = run
                .artifact_dir
                .as_deref()
                .and_then(|d| {
                    ms_core::log_io::read_ended_in_reasoning_turns(std::path::Path::new(d)).ok()
                })
                .unwrap_or_default();
            Ok(Some(InspectRunResponse {
                run,
                config,
                task,
                requests,
                patch_diff,
                eval_log_tail,
                ended_in_reasoning_turns,
            }))
        })
        .await
        .map_err(|e| err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    match resp {
        Some(r) => Ok(Json(r)),
        None => Err(err_resp(StatusCode::NOT_FOUND, "run not found")),
    }
}

async fn quant_cliff(
    State(st): State<Arc<DaemonState>>,
    AxumPath(model): AxumPath<String>,
) -> Result<Json<ms_core::QuantCliffResponse>, ApiError> {
    st.touch_activity();
    let l1_min = st.cfg.l1_min_pass_rate;
    let reports = st
        .db
        .read(move |conn| {
            let cfgs = db_ro::list_configs(conn)?;
            let tasks = db_ro::list_tasks(conn)?;
            let runs = db_ro::list_runs(
                conn,
                &RunsQuery {
                    model_id: None,
                    config_id: None,
                    status: None,
                    level: None,
                    limit: None,
                },
            )?;
            let (_, mut qual, disq) =
                score_configs(&cfgs, &tasks, &runs, l1_min, SortMode::Accuracy);
            qual.extend(disq);
            Ok(build_quant_cliff_reports(&model, &qual))
        })
        .await
        .map_err(|e| err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(ms_core::QuantCliffResponse { reports }))
}

#[derive(Debug, Deserialize)]
struct RunLogsQuery {
    stream: Option<String>,
    follow: Option<bool>,
    after_seq: Option<u64>,
    tail: Option<usize>,
}

async fn get_run_logs(
    State(st): State<Arc<DaemonState>>,
    AxumPath(run_id): AxumPath<String>,
    Query(q): Query<RunLogsQuery>,
) -> Result<Response, ApiError> {
    st.touch_activity();
    let stream_filter = match q.stream.as_deref() {
        None | Some("all") => None,
        Some(s) => Some(LogStream::from_str(s).map_err(|e| err_resp(StatusCode::BAD_REQUEST, e))?),
    };
    let follow = q.follow.unwrap_or(false);
    let after_seq = q.after_seq;
    let tail = q.tail;

    // 1. Subscribe BEFORE reading disk (race-free historical-to-live handoff)
    let live_rx = if follow {
        st.log_hub.subscribe(&run_id)
    } else {
        None
    };

    let run_dir = st.cfg.runs_dir().join(&run_id);
    let hist = tokio::task::spawn_blocking(move || {
        read_run_log_events(&run_dir, stream_filter, after_seq, tail)
    })
    .await
    .map_err(|e| err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    .map_err(|e| err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    if !follow {
        return Ok(Json(hist).into_response());
    }

    let last_sent = hist.last().map(|e| e.seq).unwrap_or(after_seq.unwrap_or(0));
    let hist_stream = futures_util::stream::iter(hist.into_iter().map(|ev| {
        let id = ev.seq.to_string();
        let data = serde_json::to_string(&ev).unwrap_or_else(|_| "{}".into());
        Ok::<Event, Infallible>(Event::default().id(id).event("log").data(data))
    }));

    if let Some(rx) = live_rx {
        st.active_sse_clients.fetch_add(1, Ordering::Relaxed);
        let guard = SseClientGuard(st.clone());
        let live_stream = BroadcastStream::new(rx).filter_map(move |item| {
            let _keep = &guard;
            match item {
                Ok(ev) => {
                    if ev.seq <= last_sent {
                        return None;
                    }
                    if let Some(sf) = stream_filter
                        && ev.stream != sf
                        && ev.eof_status.is_none()
                    {
                        return None;
                    }
                    let id = ev.seq.to_string();
                    let event_name = if ev.eof_status.is_some() {
                        "eof"
                    } else {
                        "log"
                    };
                    let data = serde_json::to_string(&ev).unwrap_or_else(|_| "{}".into());
                    Some(Ok(Event::default().id(id).event(event_name).data(data)))
                }
                Err(_) => None,
            }
        });
        let combined = hist_stream.chain(live_stream);
        return Ok(Sse::new(combined)
            .keep_alive(KeepAlive::new().interval(Duration::from_secs(10)))
            .into_response());
    }

    let eof_stream = futures_util::stream::once(async {
        Ok::<Event, Infallible>(Event::default().event("eof").data("{}"))
    });
    Ok(Sse::new(hist_stream.chain(eof_stream)).into_response())
}

#[derive(Debug, Deserialize)]
struct ConfigLogsQuery {
    tail: Option<usize>,
}

async fn get_config_logs(
    State(st): State<Arc<DaemonState>>,
    AxumPath(config_id): AxumPath<String>,
    Query(q): Query<ConfigLogsQuery>,
) -> Result<Json<serde_json::Value>, ApiError> {
    st.touch_activity();
    let log_path = st.cfg.configs_dir().join(&config_id).join("inference.log");
    let tail = q.tail;
    let text = tokio::task::spawn_blocking(move || read_text_plain_or_zst(&log_path, tail))
        .await
        .map_err(|e| err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .map_err(|e| err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
        .unwrap_or_default();
    Ok(Json(
        serde_json::json!({ "config_id": config_id, "log": text }),
    ))
}

async fn get_suites(State(st): State<Arc<DaemonState>>) -> Result<Json<SuitesResponse>, ApiError> {
    st.touch_activity();
    // Read-only: never re-sync the live task table here (see `suites::sync_all_suites`).
    let tasks = st
        .db
        .read(db_ro::list_tasks)
        .await
        .map_err(|e| err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let pending = suites::discover_disk_fixtures(&st.cfg)
        .map(|disk| suites::pending_fixture_changes(&disk, &tasks))
        .unwrap_or_default();
    Ok(Json(SuitesResponse { tasks, pending }))
}

async fn post_add_suite(
    State(st): State<Arc<DaemonState>>,
    Json(req): Json<ms_core::AddSuiteRequest>,
) -> Result<Json<SuitesResponse>, ApiError> {
    st.touch_activity();
    let tasks = suites::add_external_suite(&st.cfg, std::path::Path::new(&req.path), &st.db)
        .await
        .map_err(|e| err_resp(StatusCode::BAD_REQUEST, e.to_string()))?;
    Ok(Json(SuitesResponse {
        tasks,
        pending: Vec::new(),
    }))
}

async fn post_validate_suites(
    State(st): State<Arc<DaemonState>>,
    Json(req): Json<ms_core::ValidateSuitesRequest>,
) -> Result<Json<ms_core::ValidateSuitesResponse>, ApiError> {
    st.touch_activity();
    // Validate what is on disk now, overlaid on the active table, without activating it.
    let active = st
        .db
        .read(db_ro::list_tasks)
        .await
        .map_err(|e| err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let disk = suites::discover_disk_fixtures(&st.cfg)
        .map_err(|e| err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let tasks = suites::tasks_for_validation(&disk, &active);
    let docker = DockerCtl::connect(st.boot_id.clone(), &st.cfg.data_root)
        .map_err(|e| err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let resp = suites::validate_suites(&docker, &st.cfg, &tasks, req.level, req.task_id.as_deref())
        .await
        .map_err(|e| err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(resp))
}

struct SseClientGuard(Arc<DaemonState>);
impl Drop for SseClientGuard {
    fn drop(&mut self) {
        self.0.active_sse_clients.fetch_sub(1, Ordering::Relaxed);
        self.0.touch_activity();
    }
}

async fn events_sse(
    State(st): State<Arc<DaemonState>>,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    Sse::new(event_stream(st)).keep_alive(KeepAlive::new().interval(Duration::from_secs(10)))
}

/// Snapshot followed by live events. Ends when shutdown is requested: an open SSE response
/// (e.g. an attached `msc watch`) would otherwise keep axum's graceful shutdown waiting
/// forever, leaving msd alive but no longer serving.
fn event_stream(st: Arc<DaemonState>) -> impl Stream<Item = Result<Event, Infallible>> {
    st.touch_activity();
    st.active_sse_clients.fetch_add(1, Ordering::Relaxed);
    let guard = SseClientGuard(st.clone());
    let rx = st.events_tx.subscribe();
    let initial = st.current_snapshot();

    let init_ev = futures_util::stream::once(async move {
        let data = serde_json::to_string(&initial).unwrap_or_else(|_| "{}".to_string());
        Ok(Event::default().event("snapshot").data(data))
    });

    let live = BroadcastStream::new(rx).filter_map(move |item| {
        let _keep = &guard;
        match item {
            Ok(ev) => {
                let data = serde_json::to_string(&ev).unwrap_or_else(|_| "{}".to_string());
                Some(Ok(Event::default().event("event").data(data)))
            }
            Err(_) => None,
        }
    });

    let stop = async move { st.shutdown_signaled().await };
    futures_util::StreamExt::take_until(init_ev.chain(live), stop)
}

/// Plan re-running finished runs (see `hopper::failed_run_reruns`; a request naming no or
/// several models or tasks is a 400 with what it matched) and, unless
/// `dry_run`, queue it for the scheduler worker, which archives them and re-opens their configs
/// between runs.
async fn post_rerun(
    State(st): State<Arc<DaemonState>>,
    Json(req): Json<ms_core::RerunRequest>,
) -> Result<Json<ms_core::RerunResponse>, ApiError> {
    st.touch_activity();
    let (filter, plan) = hopper::plan_rerun_request(&st, &req).await.map_err(|e| {
        let code = if e.is::<hopper::RerunTargetError>() {
            StatusCode::BAD_REQUEST
        } else {
            StatusCode::INTERNAL_SERVER_ERROR
        };
        err_resp(code, e.to_string())
    })?;
    let dry_run = req.dry_run;
    if !dry_run && !plan.is_empty() {
        st.queue_rerun(filter);
    }
    Ok(Json(ms_core::RerunResponse {
        dry_run,
        configs: plan
            .into_iter()
            .map(|p| ms_core::RerunConfigPlan {
                config_id: p.config_id,
                model_id: p.model_id,
                run_ids: p.run_ids,
                reopen_status: p.reopen_status,
                reopen_stage: p.reopen_stage,
            })
            .collect(),
    }))
}

async fn post_gc(
    State(st): State<Arc<DaemonState>>,
    Json(req): Json<ms_core::GcRequest>,
) -> Result<Json<ms_core::GcResponse>, ApiError> {
    st.touch_activity();
    let resp = artifacts::run_gc(&st, &req)
        .await
        .map_err(|e| err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    Ok(Json(resp))
}

/// Explicitly check Hugging Face for newer model weights (`msc update`).
async fn post_update_models(
    State(st): State<Arc<DaemonState>>,
    Json(req): Json<ms_core::UpdateModelsRequest>,
) -> Result<Json<ms_core::UpdateModelsResponse>, ApiError> {
    st.touch_activity();
    let resp = crate::upstream::run_update(&st, &req).await.map_err(|e| {
        let code = if e.is::<crate::upstream::UpdateTargetError>() {
            StatusCode::BAD_REQUEST
        } else {
            StatusCode::INTERNAL_SERVER_ERROR
        };
        err_resp(code, e.to_string())
    })?;
    Ok(Json(resp))
}

#[cfg(test)]
mod sse_tests {
    use super::*;

    /// A rerun naming nothing is the user's mistake: 400, saying what was wrong.
    #[tokio::test]
    async fn rerun_naming_nothing_is_a_bad_request() {
        let dir = tempfile::tempdir().unwrap();
        let st = crate::state::tests::test_state(dir.path());
        let req = ms_core::RerunRequest {
            level: None,
            model_id: Some("nope".into()),
            task: Some("C05".into()),
            dry_run: true,
        };
        let Err(ApiError(code, msg)) = post_rerun(State(st), Json(req)).await else {
            panic!("expected an error");
        };
        assert_eq!(code, StatusCode::BAD_REQUEST);
        assert!(msg.contains("no model or config"), "{msg}");
    }

    #[tokio::test]
    async fn event_stream_ends_on_shutdown() {
        // An attached `msc watch` used to hold the SSE response open forever, so axum's
        // graceful shutdown never finished and msd stopped serving without exiting.
        let dir = tempfile::tempdir().unwrap();
        let st = crate::state::tests::test_state(dir.path());
        let stream = event_stream(st.clone());
        tokio::pin!(stream);
        assert!(stream.next().await.is_some(), "initial snapshot event");
        st.request_shutdown();
        let end = tokio::time::timeout(Duration::from_secs(2), async {
            while stream.next().await.is_some() {}
        })
        .await;
        assert!(
            end.is_ok(),
            "SSE stream must end once shutdown is requested"
        );
    }

    #[tokio::test]
    async fn update_unknown_model_is_bad_request_and_empty_is_ok() {
        let dir = tempfile::tempdir().unwrap();
        let st = crate::state::tests::test_state(dir.path());

        let ok = post_update_models(
            State(st.clone()),
            Json(ms_core::UpdateModelsRequest {
                dry_run: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(ok.0.models_checked, 0);
        assert!(ok.0.items.is_empty());

        let Err(ApiError(code, msg)) = post_update_models(
            State(st),
            Json(ms_core::UpdateModelsRequest {
                model: Some("missing".into()),
                ..Default::default()
            }),
        )
        .await
        else {
            panic!("expected 400 for unknown model");
        };
        assert_eq!(code, StatusCode::BAD_REQUEST);
        assert!(msg.contains("no model matches"), "got: {msg}");
    }
}
