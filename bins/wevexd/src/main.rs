//! The Wevex daemon: owns the database and serves MCP.
//!
//! Started by `wevex up` (or launchd); `wevexd --stdio` serves one MCP
//! client on stdin/stdout instead, for clients that only speak stdio. Both
//! take the daemon lock, so only one of them runs at a time. Logs go to
//! stderr; stdout belongs to the protocol in stdio mode.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use clap::Parser;
use tokio_util::sync::CancellationToken;
use wevex_core::lock::InstanceLock;
use wevex_core::storage::Store;
use wevex_core::{memory, paths};
use wevex_embed::{BgeSmall, Embedder, Managed};
use wevex_mcp::Engine;

/// Unload the model after this long without a query or an embedding.
const MODEL_IDLE: Duration = Duration::from_secs(10 * 60);
/// Queries whose vectors are kept for repeat recalls.
const QUERY_CACHE: usize = 256;

/// Wevex daemon. Started by `wevex up`; not meant to be run by hand.
#[derive(Parser)]
#[command(name = "wevexd", version = wevex_core::VERSION, about)]
struct Cli {
    /// Serve MCP on stdin/stdout instead of HTTP.
    #[arg(long)]
    stdio: bool,
    /// HTTP address to listen on [default: $WEVEX_ADDR, else 127.0.0.1:8765].
    #[arg(long)]
    addr: Option<SocketAddr>,
    /// Database file [default: $WEVEX_DB, else <state dir>/wevex.db].
    #[arg(long)]
    db: Option<PathBuf>,
    /// Memory files folder [default: $WEVEX_MEMORY_DIR, else the Obsidian
    /// vault's Wevex/Memory, else ~/wevex-memory].
    #[arg(long)]
    memory_dir: Option<PathBuf>,
}

fn main() {
    let cli = Cli::parse();
    if let Err(e) = run(cli) {
        eprintln!("wevexd: {e}");
        std::process::exit(1);
    }
}

fn run(cli: Cli) -> Result<(), Box<dyn std::error::Error>> {
    let _lock = InstanceLock::acquire(&paths::lock_path()?)?;
    let addr: SocketAddr = match cli.addr {
        Some(a) => a,
        None => paths::daemon_addr().parse()?,
    };
    let db = match cli.db {
        Some(p) => p,
        None => paths::effective_db()?,
    };
    let memory_dir = match cli.memory_dir {
        Some(p) => p,
        None => memory::default_dir()?,
    };
    let store = Store::open(&db)?;
    if let Some(m) = &store.open_report().migration {
        eprintln!("wevexd: migrated database: {m:?}");
    }

    let models = paths::models_dir()?;
    let model = Arc::new(Managed::new(
        BgeSmall::ID,
        BgeSmall::DIM,
        BgeSmall::MAX_INPUT,
        QUERY_CACHE,
        move || Ok(Box::new(BgeSmall::load(&models)?) as Box<dyn Embedder>),
    ));
    let engine = Arc::new(Engine::new(store, model.clone(), memory_dir)?);

    // Files are the truth: bring the database in line before serving.
    let report = engine.sync_files()?;
    if report.changed + report.removed + report.errors.len() > 0 {
        eprintln!(
            "wevexd: memory files: {} files, {} changed, {} removed",
            report.files, report.changed, report.removed
        );
        for e in &report.errors {
            eprintln!("wevexd: memory file: {e}");
        }
    }

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    rt.block_on(async move {
        // Embed whatever is new (first run downloads the model) without
        // holding up the server; keyword recall works meanwhile.
        let bg = engine.clone();
        tokio::task::spawn_blocking(move || {
            if let Err(e) = bg.refresh() {
                eprintln!("wevexd: embedding: {e}");
            }
        });
        let idle = model.clone();
        tokio::spawn(async move {
            let mut tick = tokio::time::interval(Duration::from_secs(60));
            loop {
                tick.tick().await;
                idle.unload_if_idle(MODEL_IDLE);
            }
        });

        if cli.stdio {
            return wevex_mcp::serve_stdio(engine).await;
        }
        let ct = CancellationToken::new();
        let (addr, serve) = wevex_mcp::bind_http(engine, addr, ct.clone()).await?;
        eprintln!("wevexd: MCP on http://{addr}{}", wevex_mcp::PATH);
        // Ctrl-C, or SIGTERM from launchd / `kill`.
        let stop = ct.clone();
        tokio::spawn(async move {
            terminated().await;
            stop.cancel();
        });
        serve.await?;
        eprintln!("wevexd: stopped");
        Ok::<_, std::io::Error>(())
    })?;
    Ok(())
}

async fn terminated() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        if let Ok(mut term) = signal(SignalKind::terminate()) {
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {}
                _ = term.recv() => {}
            }
            return;
        }
    }
    let _ = tokio::signal::ctrl_c().await;
}
