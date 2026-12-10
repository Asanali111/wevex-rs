//! What the MCP tools do, without the protocol: plain blocking calls on the
//! store, the model and the memory files. The server runs these on the
//! blocking pool; tests call them directly.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;

use wevex_core::briefing::{self, Briefing};
use wevex_core::embedding::{VectorIndex, embed_pending, model_key};
use wevex_core::memory::{self, Remember, SyncReport};
use wevex_core::recall::{self, Cutoffs, estimate_tokens};
use wevex_core::storage::{Store, fragments};
use wevex_core::{Error, Result, scope, usage};
use wevex_embed::Embedder;

/// Results a recall returns when the agent does not say.
pub const DEFAULT_K: usize = 5;
/// Most results one recall may ask for.
pub const MAX_K: usize = 20;
/// Token budget for a recall that returns handles (~15 tokens each).
pub const HANDLES_BUDGET: usize = 250;
/// Token budget for a recall with full text (fallback chunk tier: 300–500).
pub const FULL_BUDGET: usize = 500;

pub struct Engine {
    store: Store,
    embedder: Arc<dyn Embedder>,
    model: String,
    index: RwLock<VectorIndex>,
    memory_dir: PathBuf,
    cutoffs: Cutoffs,
    /// One embedding pass at a time.
    embedding: Mutex<()>,
    /// Fragments already injected into each session by the prompt hook, so
    /// a fact is offered once per session.
    pub(crate) injected: Mutex<HashMap<String, HashSet<String>>>,
}

/// A recall request.
#[derive(Debug, Clone, Default)]
pub struct RecallArgs {
    pub query: String,
    pub scope: Option<String>,
    pub k: Option<usize>,
    pub full: bool,
}

/// A fact to remember.
#[derive(Debug, Clone, Default)]
pub struct RememberArgs {
    pub content: String,
    pub scope: String,
    pub kind: Option<String>,
    pub valid_until: Option<String>,
    pub about: Vec<String>,
    /// Handle or id of the fact this one replaces.
    pub replaces: Option<String>,
}

/// `project:x`, `scope:personal` and the like pass through; a bare name is a
/// project (`wevex-rs` is `project:wevex-rs`), and `personal` / `user` mean
/// `scope:personal`.
pub fn normalize_scope(s: &str) -> String {
    let s = s.trim();
    if s.contains(':') {
        return s.to_string();
    }
    match s.to_lowercase().as_str() {
        "personal" | "user" | "me" => scope::PERSONAL.to_string(),
        "" | "general" => scope::GENERAL.to_string(),
        _ => format!("project:{}", scope::slug(s)),
    }
}

impl Engine {
    /// Load the vector index. Call [`Engine::startup`] next to bring the
    /// database in line with the memory files and embed what is new.
    pub fn new(store: Store, embedder: Arc<dyn Embedder>, memory_dir: PathBuf) -> Result<Self> {
        let model = model_key(embedder.as_ref());
        let dim = embedder.dim();
        let index = {
            let model = model.clone();
            store.read(move |c| VectorIndex::load(c, &model, dim))?
        };
        Ok(Self {
            store,
            embedder,
            model,
            index: RwLock::new(index),
            memory_dir,
            cutoffs: Cutoffs::BGE_SMALL,
            embedding: Mutex::new(()),
            injected: Mutex::new(HashMap::new()),
        })
    }

    /// Replace the default (bge-small) relevance cutoffs.
    pub fn with_cutoffs(mut self, c: Cutoffs) -> Self {
        self.cutoffs = c;
        self
    }

    pub fn store(&self) -> &Store {
        &self.store
    }

    pub fn memory_dir(&self) -> &Path {
        &self.memory_dir
    }

    /// Reindex the memory files (cheap when nothing changed). The caller
    /// should run [`Engine::refresh`] afterwards, usually in the background.
    pub fn sync_files(&self) -> Result<SyncReport> {
        let dir = self.memory_dir.clone();
        self.store.write(move |c| memory::sync(c, &dir))
    }

    /// Embed every fragment without a current vector, then reload the index
    /// so recall sees new, changed and retired fragments. Returns how many
    /// were embedded.
    pub fn refresh(&self) -> Result<usize> {
        let _one = self.embedding.lock().unwrap_or_else(|e| e.into_inner());
        let n = embed_pending(&self.store, self.embedder.as_ref())?;
        let (model, dim) = (self.model.clone(), self.embedder.dim());
        let fresh = self
            .store
            .read(move |c| VectorIndex::load(c, &model, dim))?;
        *self.index.write().unwrap_or_else(|e| e.into_inner()) = fresh;
        Ok(n)
    }

    /// Ranked hits for `query` in `scope` (normalized handle) and its
    /// ancestors, or everywhere.
    pub(crate) fn hits(
        &self,
        c: &rusqlite::Connection,
        query: &str,
        scope: Option<&str>,
        k: usize,
    ) -> Result<Vec<recall::Hit>> {
        let scopes: Option<HashSet<String>> = match scope {
            Some(h) => Some(scope::with_ancestors(c, h)?),
            None => None,
        };
        let index = self.index.read().unwrap_or_else(|e| e.into_inner());
        recall::recall(
            c,
            self.embedder.as_ref(),
            &index,
            query,
            scopes.as_ref(),
            k,
            self.cutoffs,
        )
    }

    /// Log a recall for the efficiency metrics. Bookkeeping: failures are
    /// ignored so they never cost the agent its answer.
    pub(crate) fn log(
        &self,
        query: &str,
        scope: Option<&str>,
        client: Option<&str>,
        ids: Vec<String>,
        text: &str,
        started: Instant,
    ) {
        let log = (
            query.to_string(),
            scope.unwrap_or("*").to_string(),
            client.map(str::to_owned),
            ids,
            estimate_tokens(text) as i64,
            started.elapsed().as_secs_f64() * 1000.0,
        );
        let _ = self.store.write(move |c| {
            let (query, scope_handle, client, returned, tokens, latency) = log;
            usage::log_recall(
                c,
                &usage::RecallLog {
                    query: &query,
                    scope_handle: &scope_handle,
                    client: client.as_deref(),
                    returned: &returned,
                    tokens: Some(tokens),
                    latency_ms: Some(latency),
                },
            )
        });
    }

    /// Recall as compact handles (or full text with `full`), logged for the
    /// efficiency metrics.
    pub fn recall(&self, a: &RecallArgs, client: Option<&str>) -> Result<String> {
        let started = Instant::now();
        let k = a.k.unwrap_or(DEFAULT_K).clamp(1, MAX_K);
        let scope = a.scope.as_deref().map(normalize_scope);
        let (text, ids) = self.store.read(|c| {
            let hits = self.hits(c, &a.query, scope.as_deref(), k)?;
            if a.full {
                recall::render_full(c, &hits, FULL_BUDGET)
            } else {
                recall::render_handles(c, &hits, HANDLES_BUDGET)
            }
        })?;
        let text = if ids.is_empty() {
            "No matching memories.".to_string()
        } else {
            text
        };
        self.log(&a.query, scope.as_deref(), client, ids, &text, started);
        Ok(text)
    }

    /// Save a fact as a memory file and a database row. Keyword recall
    /// finds it at once; call [`Engine::refresh`] (the server does, in the
    /// background) for meaning recall.
    pub fn remember(&self, a: RememberArgs, client: Option<&str>) -> Result<String> {
        let dir = self.memory_dir.clone();
        let client = client.map(str::to_owned);
        let (id, rel) = self.store.write(move |c| {
            let scope_handle = normalize_scope(&a.scope);
            let supersedes = match &a.replaces {
                Some(h) => Some(
                    fragments::resolve(c, h)?
                        .ok_or_else(|| Error::NotFound(h.clone()))?
                        .id,
                ),
                None => None,
            };
            let mut r = Remember::new(
                &a.content,
                a.kind.as_deref().unwrap_or("fact"),
                &scope_handle,
            );
            r.valid_until = a.valid_until;
            r.about = a.about;
            r.supersedes = supersedes;
            r.created_by_tool = Some(match &client {
                Some(name) => format!("mcp:{name}"),
                None => "mcp".into(),
            });
            memory::remember(c, &dir, &r)
        })?;
        Ok(format!("saved {} → {rel}", recall::handle(&id)))
    }

    /// The full text of one fact. Counts as use of the latest recall that
    /// returned it.
    pub fn get(&self, handle: &str, client: Option<&str>) -> Result<String> {
        let handle = handle.trim().to_string();
        let (f, scope_handle) = self.store.read(|c| {
            let f =
                fragments::resolve(c, &handle)?.ok_or_else(|| Error::NotFound(handle.clone()))?;
            let s = scope::handle_for(c, &f.scope_id)?.unwrap_or_default();
            Ok((f, s))
        })?;
        let mut out = format!(
            "## {} {} · {scope_handle}\n{}",
            recall::handle(&f.id),
            f.kind,
            f.content.trim()
        );
        let mut notes = Vec::new();
        if let Some(until) = &f.expires_at {
            notes.push(format!("valid until {until}"));
        }
        if let Some(by) = &f.superseded_by {
            notes.push(format!("replaced by {}", recall::handle(by)));
        } else if f.is_stale {
            notes.push("stale".into());
        }
        if !notes.is_empty() {
            out.push_str(&format!("\n({})", notes.join("; ")));
        }
        let (id, client) = (f.id, client.map(str::to_owned));
        let _ = self
            .store
            .write(move |c| usage::mark_used_latest(c, &id, client.as_deref()));
        Ok(out)
    }

    /// Briefing for a scope: stable prefix and volatile suffix.
    pub fn briefing(&self, scope_: &str) -> Result<Briefing> {
        let h = normalize_scope(scope_);
        self.store.read(move |c| briefing::build(c, &h))
    }
}
