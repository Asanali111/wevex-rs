//! Contract tests: a real MCP client talks to the server over streamable
//! HTTP, backed by a real store, memory files and the hash embedder.

use std::sync::Arc;
use std::time::Instant;

use rmcp::model::{CallToolRequestParams, CallToolResult, ClientConfig, Implementation};
use rmcp::service::RunningService;
use rmcp::transport::StreamableHttpClientTransport;
use rmcp::{RoleClient, ServiceExt};
use tokio_util::sync::CancellationToken;
use wevex_core::storage::Store;
use wevex_embed::HashEmbedder;
use wevex_mcp::Engine;
use wevex_mcp::engine::{RecallArgs, RememberArgs};

fn engine(dir: &std::path::Path) -> Arc<Engine> {
    let store = Store::open(&dir.join("wevex.db")).unwrap();
    // The hash embedder's similarities are not bge's: no floor.
    Arc::new(
        Engine::new(store, Arc::new(HashEmbedder::new(64)), dir.join("memory"))
            .unwrap()
            .with_min_similarity(0.0),
    )
}

fn text(r: &CallToolResult) -> Vec<String> {
    r.content
        .iter()
        .filter_map(|c| c.as_text().map(|t| t.text.clone()))
        .collect()
}

async fn call(
    client: &RunningService<RoleClient, ClientConfig>,
    tool: &'static str,
    args: serde_json::Value,
) -> CallToolResult {
    let mut p = CallToolRequestParams::new(tool);
    p.arguments = Some(args.as_object().unwrap().clone());
    client.call_tool(p).await.unwrap()
}

#[tokio::test(flavor = "multi_thread")]
async fn tools_over_http() {
    let tmp = tempfile::tempdir().unwrap();
    let engine = engine(tmp.path());
    let ct = CancellationToken::new();
    let (addr, serve) =
        wevex_mcp::bind_http(engine.clone(), "127.0.0.1:0".parse().unwrap(), ct.clone())
            .await
            .unwrap();
    tokio::spawn(serve);

    let client = ClientConfig::new(
        Default::default(),
        Implementation::new("contract-test", "1"),
    )
    .serve(StreamableHttpClientTransport::from_uri(format!(
        "http://{addr}{}",
        wevex_mcp::PATH
    )))
    .await
    .unwrap();

    let info = client.peer_info().unwrap();
    assert_eq!(info.server_info.as_ref().unwrap().name, "wevex");
    assert!(
        info.instructions
            .as_deref()
            .unwrap()
            .contains("project_briefing")
    );

    let mut tools: Vec<String> = client
        .list_all_tools()
        .await
        .unwrap()
        .into_iter()
        .map(|t| t.name.to_string())
        .collect();
    tools.sort();
    assert_eq!(tools, ["get", "project_briefing", "recall", "remember"]);

    // remember writes a memory file and a row.
    let saved = call(
        &client,
        "remember",
        serde_json::json!({
            "content": "Recall fuses BM25 and vectors with RRF k=60",
            "scope": "wevex-rs",
            "type": "decision",
            "about": ["crates/core/src/recall.rs"],
        }),
    )
    .await;
    assert_ne!(saved.is_error, Some(true), "{:?}", text(&saved));
    let line = &text(&saved)[0];
    assert!(line.starts_with("saved "), "{line}");
    assert!(line.contains("projects/wevex-rs/"), "{line}");
    let handle = line.split_whitespace().nth(1).unwrap().to_string();
    assert!(tmp.path().join("memory/MEMORY.md").exists());

    // recall returns compact handles.
    let r = call(
        &client,
        "recall",
        serde_json::json!({ "query": "how is recall fused", "scope": "project:wevex-rs" }),
    )
    .await;
    let out = text(&r).join("\n");
    assert!(
        out.starts_with(&format!("- {handle} decision · project:wevex-rs · ")),
        "{out}"
    );
    assert!(out.len() < 120, "a handle line, not the fact: {out}");

    // get expands the handle and counts as use of that recall.
    let g = call(&client, "get", serde_json::json!({ "handle": handle })).await;
    let full = text(&g).join("\n");
    assert!(full.contains("RRF k=60"), "{full}");
    let used: i64 = engine
        .store()
        .read(|c| {
            Ok(c.query_row(
                "SELECT COUNT(*) FROM recall_links l JOIN recall_events e USING (recall_id)
                 WHERE l.used_at IS NOT NULL AND e.client = 'contract-test'",
                [],
                |r| r.get(0),
            )?)
        })
        .unwrap();
    assert_eq!(used, 1);

    // The briefing lists it in the stable block.
    let b = call(
        &client,
        "project_briefing",
        serde_json::json!({ "scope": "wevex-rs" }),
    )
    .await;
    let blocks = text(&b);
    assert!(blocks[0].starts_with("# Briefing · project:wevex-rs"));
    assert!(blocks[0].contains(&handle));

    // Errors come back as tool errors, not protocol failures.
    let bad = call(&client, "get", serde_json::json!({ "handle": "ffffffff" })).await;
    assert_eq!(bad.is_error, Some(true));
    let bad = call(
        &client,
        "remember",
        serde_json::json!({ "content": "x", "scope": "p", "type": "nonsense" }),
    )
    .await;
    assert_eq!(bad.is_error, Some(true));

    client.cancel().await.unwrap();
    ct.cancel();
}

#[test]
fn replaces_retires_the_old_fact() {
    let tmp = tempfile::tempdir().unwrap();
    let e = engine(tmp.path());
    let first = e
        .remember(
            RememberArgs {
                content: "Deploy target is macOS 14".into(),
                scope: "app".into(),
                ..Default::default()
            },
            None,
        )
        .unwrap();
    let old = first.split_whitespace().nth(1).unwrap().to_string();
    e.remember(
        RememberArgs {
            content: "Deploy target is macOS 15".into(),
            scope: "app".into(),
            replaces: Some(old.clone()),
            ..Default::default()
        },
        None,
    )
    .unwrap();
    e.refresh().unwrap();
    let out = e
        .recall(
            &RecallArgs {
                query: "deploy target macOS".into(),
                scope: Some("app".into()),
                full: true,
                ..Default::default()
            },
            None,
        )
        .unwrap();
    assert!(out.contains("macOS 15"), "{out}");
    assert!(!out.contains("macOS 14"), "{out}");
    assert!(e.get(&old, None).unwrap().contains("replaced by"));
}

#[test]
fn briefing_stable_block_is_identical_across_calls() {
    let tmp = tempfile::tempdir().unwrap();
    let e = engine(tmp.path());
    for (kind, c) in [
        ("decision", "Use SQLite WAL"),
        ("requirement", "Never break the Swift DB"),
    ] {
        e.remember(
            RememberArgs {
                content: c.into(),
                scope: "x".into(),
                kind: Some(kind.into()),
                ..Default::default()
            },
            None,
        )
        .unwrap();
    }
    let a = e.briefing("x").unwrap();
    e.recall(
        &RecallArgs {
            query: "wal".into(),
            ..Default::default()
        },
        None,
    )
    .unwrap();
    let b = e.briefing("project:x").unwrap();
    assert_eq!(a.stable, b.stable);
}

/// p95 of local recall (keyword + vector + fusion + render + log) on 2,000
/// facts. The hash embedder stands in for the model, so this measures
/// everything but inference; the model-warm number comes from the
/// `bench` example on a real database.
#[test]
fn recall_p95_under_100ms() {
    let tmp = tempfile::tempdir().unwrap();
    let e = engine(tmp.path());
    let words = [
        "sqlite", "vector", "scope", "briefing", "cache", "hook", "daemon", "swift", "token",
        "budget", "index", "memory", "recall", "commit", "agent", "session",
    ];
    e.store()
        .write(move |c| {
            let sid = wevex_core::scope::ensure(c, "project:bench")?;
            let (_, owner) = wevex_core::scope::ensure_personal(c)?;
            for i in 0..2000 {
                let text = format!(
                    "Fact {i}: {} {} {} relates to {}",
                    words[i % 16],
                    words[(i / 16) % 16],
                    words[(i * 7) % 16],
                    words[(i * 3) % 16]
                );
                wevex_core::storage::fragments::insert(
                    c,
                    &wevex_core::storage::fragments::NewFragment::new("fact", &text, &sid, &owner),
                )?;
            }
            Ok(())
        })
        .unwrap();
    e.refresh().unwrap();
    let mut times = Vec::new();
    for i in 0..100 {
        let q = format!("{} and {}", words[i % 16], words[(i * 5) % 16]);
        let t = Instant::now();
        e.recall(
            &RecallArgs {
                query: q,
                scope: Some("bench".into()),
                ..Default::default()
            },
            None,
        )
        .unwrap();
        times.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    times.sort_by(f64::total_cmp);
    let p95 = times[94];
    eprintln!("recall p95 {p95:.2} ms");
    assert!(p95 < 100.0, "p95 {p95:.1} ms");
}
