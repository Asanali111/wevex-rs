//! MCP server: `recall`, `remember`, `get` and `project_briefing` over
//! streamable HTTP (`127.0.0.1:8765/mcp`, like the Swift bridge) or stdio.

pub mod api;
pub mod engine;
pub mod hooks;
pub mod server;

use std::net::SocketAddr;
use std::sync::Arc;

use rmcp::ServiceExt;
use rmcp::transport::streamable_http_server::{
    StreamableHttpServerConfig, StreamableHttpService, session::local::LocalSessionManager,
};
use tokio_util::sync::CancellationToken;

pub use engine::Engine;
pub use server::WevexServer;

/// Default address, shared with the Swift bridge so clients keep their config.
pub const DEFAULT_ADDR: &str = "127.0.0.1:8765";
/// HTTP path of the MCP endpoint.
pub const PATH: &str = "/mcp";

/// Bind `addr` and return the bound address and a future serving MCP until
/// `ct` is cancelled. Binding first lets callers report a busy port before
/// they start serving, and tests bind port 0.
pub async fn bind_http(
    engine: Arc<Engine>,
    addr: SocketAddr,
    ct: CancellationToken,
) -> std::io::Result<(SocketAddr, impl Future<Output = std::io::Result<()>>)> {
    let engine_api = engine.clone();
    let service = StreamableHttpService::new(
        move || Ok(WevexServer::new(engine.clone())),
        Arc::new(LocalSessionManager::default()),
        StreamableHttpServerConfig::default().with_cancellation_token(ct.child_token()),
    );
    let router = axum::Router::new()
        .route_service(PATH, service)
        .merge(api::router(engine_api, ct.clone()));
    let listener = tokio::net::TcpListener::bind(addr).await?;
    let bound = listener.local_addr()?;
    let serve = async move {
        axum::serve(listener, router)
            .with_graceful_shutdown(async move { ct.cancelled_owned().await })
            .await
    };
    Ok((bound, serve))
}

/// Serve MCP on stdin/stdout until the client disconnects.
pub async fn serve_stdio(engine: Arc<Engine>) -> std::io::Result<()> {
    let running = WevexServer::new(engine)
        .serve(rmcp::transport::stdio())
        .await
        .map_err(std::io::Error::other)?;
    running.waiting().await.map_err(std::io::Error::other)?;
    Ok(())
}
