//! Recall bench on a *copy* of a Wevex database with the real model warm:
//! p95 latency and tokens per recall, through the same code path the MCP
//! `recall` tool uses. The source file is only read (backup API).
//!
//!     cargo run --release -p wevexd --example bench -- [db] [query]...
//!
//! Without queries it replays up to 200 past queries from `recall_events`.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use rusqlite::{Connection, OpenFlags};
use wevex_core::recall::estimate_tokens;
use wevex_core::storage::{Store, backup};
use wevex_embed::BgeSmall;
use wevex_mcp::Engine;
use wevex_mcp::engine::RecallArgs;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let src = args
        .next()
        .map(PathBuf::from)
        .unwrap_or(wevex_core::paths::db_path()?);
    let mut queries: Vec<String> = args.collect();

    let work = tempfile::tempdir()?;
    let source = Connection::open_with_flags(&src, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
    if queries.is_empty() {
        queries = source
            .prepare("SELECT DISTINCT query FROM recall_events ORDER BY created_at DESC LIMIT 200")
            .and_then(|mut s| s.query_map([], |r| r.get(0))?.collect())
            .unwrap_or_default();
    }
    if queries.is_empty() {
        return Err("no queries: pass some, or use a database with recall history".into());
    }
    let copy = backup::snapshot(&source, work.path(), "bench")?;
    drop(source);
    let db = work.path().join("wevex.db");
    std::fs::rename(&copy, &db)?;

    let models = std::env::var_os("WEVEX_MODEL_CACHE")
        .map(PathBuf::from)
        .unwrap_or(wevex_core::paths::state_dir()?.join("models"));
    let model = Arc::new(BgeSmall::load(&models)?);
    let engine = Engine::new(Store::open(&db)?, model, work.path().join("memory"))?;
    let t = Instant::now();
    let n = engine.refresh()?;
    println!("embedded   {n} fragments in {:?}", t.elapsed());

    // Warm the model and the caches once, then measure.
    let recall = |q: &str| {
        engine.recall(
            &RecallArgs {
                query: q.to_string(),
                ..Default::default()
            },
            Some("bench"),
        )
    };
    recall(&queries[0])?;
    let (mut times, mut tokens) = (Vec::new(), Vec::new());
    for q in &queries {
        let t = Instant::now();
        let out = recall(q)?;
        times.push(t.elapsed().as_secs_f64() * 1000.0);
        tokens.push(estimate_tokens(&out));
    }
    times.sort_by(f64::total_cmp);
    let pct = |p: f64| times[((times.len() as f64 * p).ceil() as usize).max(1) - 1];
    println!(
        "recalls    {}  p50 {:.1} ms  p95 {:.1} ms  max {:.1} ms",
        times.len(),
        pct(0.5),
        pct(0.95),
        times[times.len() - 1]
    );
    println!(
        "tokens     {:.0} per recall (handles, k = {})",
        tokens.iter().sum::<usize>() as f64 / tokens.len() as f64,
        wevex_mcp::engine::DEFAULT_K
    );
    Ok(())
}
