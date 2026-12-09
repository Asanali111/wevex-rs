//! The MCP surface: four tools over [`Engine`].
//!
//! Tool and parameter descriptions are sent to every client and sit in its
//! context for the whole session, so they are kept short on purpose.

use std::sync::Arc;

use rmcp::handler::server::router::tool::ToolRouter;
use rmcp::handler::server::wrapper::Parameters;
use rmcp::model::{CallToolResult, ContentBlock, Implementation, ServerCapabilities, ServerConfig};
use rmcp::{Peer, RoleServer, ServerHandler, tool, tool_handler, tool_router};
use schemars::JsonSchema;
use serde::Deserialize;

use crate::engine::{Engine, RecallArgs, RememberArgs};

const INSTRUCTIONS: &str = "Wevex is the user's long-term memory, shared by all their agents. \
Call project_briefing once at the start of work in a project. Call recall before answering \
anything that may depend on earlier work or preferences; results are handles, get one for its \
full text. Call remember for decisions, preferences and facts worth keeping, one fact per call.";

#[derive(Debug, Deserialize, JsonSchema)]
pub struct RecallParams {
    /// What to look for, in plain words.
    pub query: String,
    /// Project name or scope handle (project:x). Omit to search everything.
    #[serde(default)]
    pub scope: Option<String>,
    /// Max results (default 5, max 20).
    #[serde(default)]
    pub k: Option<usize>,
    /// Return full text instead of handles.
    #[serde(default)]
    pub full: bool,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct RememberParams {
    /// The fact, first line a short title.
    pub content: String,
    /// Project name or scope handle; `personal` for user-wide preferences.
    pub scope: String,
    /// fact (default), decision, preference, requirement, procedure, state or observation.
    #[serde(default, rename = "type")]
    pub kind: Option<String>,
    /// Date after which the fact no longer holds (YYYY-MM-DD).
    #[serde(default)]
    pub valid_until: Option<String>,
    /// Files or symbols the fact is about.
    #[serde(default)]
    pub about: Vec<String>,
    /// Handle of a fact this one replaces.
    #[serde(default)]
    pub replaces: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct GetParams {
    /// Handle from recall or a briefing.
    pub handle: String,
}

#[derive(Debug, Deserialize, JsonSchema)]
pub struct BriefingParams {
    /// Project name or scope handle.
    pub scope: String,
}

#[derive(Clone)]
pub struct WevexServer {
    engine: Arc<Engine>,
    tool_router: ToolRouter<Self>,
}

impl WevexServer {
    pub fn new(engine: Arc<Engine>) -> Self {
        Self {
            engine,
            tool_router: Self::tool_router(),
        }
    }
}

/// The client's name from its `initialize`, when it sent one.
fn client_name(peer: &Peer<RoleServer>) -> Option<String> {
    peer.peer_info().map(|i| i.client_info.name.clone())
}

/// Run blocking engine work off the async runtime.
async fn blocking<T: Send + 'static>(
    f: impl FnOnce() -> wevex_core::Result<T> + Send + 'static,
) -> Result<T, String> {
    match tokio::task::spawn_blocking(f).await {
        Ok(Ok(v)) => Ok(v),
        Ok(Err(e)) => Err(e.to_string()),
        Err(e) => Err(format!("internal error: {e}")),
    }
}

#[tool_router(router = tool_router)]
impl WevexServer {
    /// Search memory. Returns one handle line per fact: id, type, scope, title.
    #[tool]
    async fn recall(
        &self,
        Parameters(p): Parameters<RecallParams>,
        peer: Peer<RoleServer>,
    ) -> Result<String, String> {
        let engine = self.engine.clone();
        let client = client_name(&peer);
        let args = RecallArgs {
            query: p.query,
            scope: p.scope,
            k: p.k,
            full: p.full,
        };
        blocking(move || engine.recall(&args, client.as_deref())).await
    }

    /// Save one fact to memory.
    #[tool]
    async fn remember(
        &self,
        Parameters(p): Parameters<RememberParams>,
        peer: Peer<RoleServer>,
    ) -> Result<String, String> {
        let engine = self.engine.clone();
        let client = client_name(&peer);
        let args = RememberArgs {
            content: p.content,
            scope: p.scope,
            kind: p.kind,
            valid_until: p.valid_until,
            about: p.about,
            replaces: p.replaces,
        };
        let saved = blocking({
            let engine = engine.clone();
            move || engine.remember(args, client.as_deref())
        })
        .await?;
        // Embed in the background; keyword recall already finds it.
        tokio::task::spawn_blocking(move || {
            let _ = engine.refresh();
        });
        Ok(saved)
    }

    /// Full text of a fact by its handle.
    #[tool]
    async fn get(
        &self,
        Parameters(p): Parameters<GetParams>,
        peer: Peer<RoleServer>,
    ) -> Result<String, String> {
        let engine = self.engine.clone();
        let client = client_name(&peer);
        blocking(move || engine.get(&p.handle, client.as_deref())).await
    }

    /// What to know before working in a project: rules, key facts, recent activity.
    #[tool]
    async fn project_briefing(
        &self,
        Parameters(p): Parameters<BriefingParams>,
    ) -> Result<CallToolResult, String> {
        let engine = self.engine.clone();
        let b = blocking(move || engine.briefing(&p.scope)).await?;
        // Two blocks: the stable one is byte-identical across sessions, so a
        // client's prompt cache keeps hitting on it.
        let mut out = vec![ContentBlock::text(b.stable)];
        if !b.now.is_empty() {
            out.push(ContentBlock::text(b.now));
        }
        Ok(CallToolResult::success(out))
    }
}

#[tool_handler(router = self.tool_router)]
impl ServerHandler for WevexServer {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(Implementation::new("wevex", wevex_core::VERSION))
            .with_instructions(INSTRUCTIONS)
    }
}
