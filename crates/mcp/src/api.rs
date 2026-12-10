//! A small JSON API next to MCP, for the `wevex` CLI and its hooks. Hooks
//! run on every prompt, so they skip MCP's handshake and call one endpoint.
//!
//! Only local, non-browser callers are served: the `Host` must be a
//! loopback name, there must be no `Origin` header, and every request must
//! carry `x-wevex: 1`. A web page can't set that header without a CORS
//! preflight, which this API never answers, so a page open in the user's
//! browser can't read memories or stop the daemon.

use std::sync::Arc;
use std::time::Instant;

use axum::Json;
use axum::Router;
use axum::extract::{Path, Request, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;
use wevex_core::storage::fragments;
use wevex_core::usage;

use crate::engine::{Engine, RecallArgs, RememberArgs};
use crate::hooks::{self, HookInput};

/// Header every API request must carry.
pub const HEADER: &str = "x-wevex";

#[derive(Clone)]
struct Api {
    engine: Arc<Engine>,
    shutdown: CancellationToken,
    started: Instant,
}

pub fn router(engine: Arc<Engine>, shutdown: CancellationToken) -> Router {
    let state = Api {
        engine,
        shutdown,
        started: Instant::now(),
    };
    Router::new()
        .route("/health", get(health))
        .route("/v1/recall", post(recall))
        .route("/v1/remember", post(remember))
        .route("/v1/briefing", post(briefing))
        .route("/v1/hook/{event}", post(hook))
        .route("/v1/shutdown", post(stop))
        .layer(middleware::from_fn(guard))
        .with_state(state)
}

fn loopback_host(headers: &HeaderMap) -> bool {
    let Some(host) = headers.get(header::HOST).and_then(|h| h.to_str().ok()) else {
        return false;
    };
    let name = if let Some(rest) = host.strip_prefix('[') {
        rest.split(']').next().unwrap_or_default()
    } else {
        host.rsplit_once(':').map_or(host, |(h, _)| h)
    };
    matches!(name, "127.0.0.1" | "localhost" | "::1")
}

async fn guard(req: Request, next: Next) -> Response {
    let h = req.headers();
    if !loopback_host(h)
        || h.contains_key(header::ORIGIN)
        || h.get(HEADER).and_then(|v| v.to_str().ok()) != Some("1")
    {
        return (StatusCode::FORBIDDEN, "local wevex clients only").into_response();
    }
    next.run(req).await
}

struct ApiError(String);

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (StatusCode::BAD_REQUEST, Json(json!({ "error": self.0 }))).into_response()
    }
}

async fn blocking<T: Send + 'static>(
    f: impl FnOnce() -> wevex_core::Result<T> + Send + 'static,
) -> Result<T, ApiError> {
    match tokio::task::spawn_blocking(f).await {
        Ok(Ok(v)) => Ok(v),
        Ok(Err(e)) => Err(ApiError(e.to_string())),
        Err(e) => Err(ApiError(format!("internal error: {e}"))),
    }
}

async fn health(State(s): State<Api>) -> Result<Json<Value>, ApiError> {
    let engine = s.engine.clone();
    let (stats, eff) = blocking(move || {
        engine
            .store()
            .read(|c| Ok((fragments::stats(c)?, usage::efficiency(c, 7)?)))
    })
    .await?;
    Ok(Json(json!({
        "name": "wevex",
        "version": wevex_core::VERSION,
        "pid": std::process::id(),
        "uptime_s": s.started.elapsed().as_secs(),
        "db": s.engine.store().path(),
        "memory_dir": s.engine.memory_dir(),
        "fragments": { "live": stats.live, "total": stats.total, "embedded": stats.with_embedding },
        "recall_7d": {
            "recalls": eff.recalls,
            "returned": eff.returned,
            "used": eff.used,
            "tokens_per_used": eff.tokens_per_used,
            "p95_ms": eff.p95_latency_ms,
        },
    })))
}

#[derive(Deserialize)]
struct RecallBody {
    query: String,
    #[serde(default)]
    scope: Option<String>,
    #[serde(default)]
    k: Option<usize>,
    #[serde(default)]
    full: bool,
}

async fn recall(State(s): State<Api>, Json(b): Json<RecallBody>) -> Result<Json<Value>, ApiError> {
    let args = RecallArgs {
        query: b.query,
        scope: b.scope,
        k: b.k,
        full: b.full,
    };
    let text = blocking(move || s.engine.recall(&args, Some("cli"))).await?;
    Ok(Json(json!({ "text": text })))
}

#[derive(Deserialize)]
struct RememberBody {
    content: String,
    scope: String,
    #[serde(default, rename = "type")]
    kind: Option<String>,
    #[serde(default)]
    valid_until: Option<String>,
    #[serde(default)]
    about: Vec<String>,
    #[serde(default)]
    replaces: Option<String>,
}

async fn remember(
    State(s): State<Api>,
    Json(b): Json<RememberBody>,
) -> Result<Json<Value>, ApiError> {
    let args = RememberArgs {
        content: b.content,
        scope: b.scope,
        kind: b.kind,
        valid_until: b.valid_until,
        about: b.about,
        replaces: b.replaces,
    };
    let engine = s.engine.clone();
    let text = blocking(move || engine.remember(args, Some("cli"))).await?;
    let bg = s.engine.clone();
    tokio::task::spawn_blocking(move || {
        let _ = bg.refresh();
    });
    Ok(Json(json!({ "text": text })))
}

#[derive(Deserialize)]
struct BriefingBody {
    scope: String,
}

async fn briefing(
    State(s): State<Api>,
    Json(b): Json<BriefingBody>,
) -> Result<Json<Value>, ApiError> {
    let br = blocking(move || s.engine.briefing(&b.scope)).await?;
    Ok(Json(
        json!({ "text": br.text(), "stable": br.stable, "now": br.now }),
    ))
}

async fn hook(
    State(s): State<Api>,
    Path(event): Path<String>,
    Json(input): Json<HookInput>,
) -> Result<Json<Value>, ApiError> {
    let engine = s.engine.clone();
    let ev = event.clone();
    let context = blocking(move || hooks::run(&engine, &ev, &input)).await?;
    if event == "user-prompt-submit" || event == "stop" {
        // New digest lines: embed them in the background.
        let bg = s.engine.clone();
        tokio::task::spawn_blocking(move || {
            let _ = bg.refresh();
        });
    }
    Ok(Json(json!({ "context": context })))
}

async fn stop(State(s): State<Api>) -> Json<Value> {
    s.shutdown.cancel();
    Json(json!({ "ok": true }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderValue;

    #[test]
    fn only_loopback_hosts_pass() {
        let mut h = HeaderMap::new();
        for (host, ok) in [
            ("127.0.0.1:8765", true),
            ("localhost:8765", true),
            ("[::1]:8765", true),
            ("localhost", true),
            ("evil.example:8765", false),
            ("127.0.0.1.evil.example", false),
        ] {
            h.insert(header::HOST, HeaderValue::from_str(host).unwrap());
            assert_eq!(loopback_host(&h), ok, "{host}");
        }
    }
}
