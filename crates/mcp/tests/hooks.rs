//! Hooks and the local JSON API, against a real store and memory files.

use std::sync::Arc;

use wevex_core::recall::Cutoffs;
use wevex_core::storage::Store;
use wevex_embed::HashEmbedder;
use wevex_mcp::Engine;
use wevex_mcp::engine::RememberArgs;
use wevex_mcp::hooks::{self, HookInput};

fn engine(dir: &std::path::Path) -> Arc<Engine> {
    let store = Store::open(&dir.join("wevex.db")).unwrap();
    Arc::new(
        Engine::new(store, Arc::new(HashEmbedder::new(64)), dir.join("memory"))
            .unwrap()
            .with_cutoffs(Cutoffs::floor(2.0)), // keyword leg only
    )
}

fn repo(dir: &std::path::Path, name: &str) -> std::path::PathBuf {
    let r = dir.join(name);
    std::fs::create_dir_all(r.join(".git")).unwrap();
    r
}

fn input(json: serde_json::Value) -> HookInput {
    serde_json::from_value(json).unwrap()
}

fn digest(e: &Engine, session: &str) -> String {
    let id = format!("session:{session}");
    e.store()
        .read(move |c| {
            Ok(
                c.query_row("SELECT content FROM fragments WHERE id = ?1", [&id], |r| {
                    r.get(0)
                })?,
            )
        })
        .unwrap()
}

#[test]
fn prompt_hook_digests_and_injects_each_memory_once() {
    let tmp = tempfile::tempdir().unwrap();
    let e = engine(tmp.path());
    let cwd = repo(tmp.path(), "shop");
    e.remember(
        RememberArgs {
            content: "Payments go through Stripe Atlas because of the KZ entity".into(),
            scope: "shop".into(),
            kind: Some("decision".into()),
            ..Default::default()
        },
        None,
    )
    .unwrap();

    let ask = |prompt: &str| {
        hooks::run(
            &e,
            "user-prompt-submit",
            &input(serde_json::json!({ "session_id": "s1", "cwd": cwd, "prompt": prompt })),
        )
        .unwrap()
    };
    let first = ask("which payments provider do we use with stripe?").expect("relevant memory");
    assert!(
        first.contains("decision · project:shop · Payments go through Stripe"),
        "{first}"
    );
    assert!(
        ask("tell me again about stripe payments").is_none(),
        "once per session"
    );
    assert!(ask("/clear").is_none());
    assert!(ask("<command-name>x</command-name>").is_none());
    assert!(
        ask("zebra accordion").is_none(),
        "nothing relevant, nothing injected"
    );

    let d = digest(&e, "s1");
    let lines: Vec<&str> = d.lines().collect();
    assert!(
        lines[0].starts_with("Session ") && lines[0].ends_with(" in shop"),
        "{d}"
    );
    assert_eq!(
        lines[1],
        "U: which payments provider do we use with stripe?"
    );
    assert_eq!(
        lines.len(),
        4,
        "commands and harness text are not digested: {d}"
    );

    // Another session gets the memory again.
    let other = hooks::run(
        &e,
        "user-prompt-submit",
        &input(serde_json::json!({ "session_id": "s2", "cwd": cwd, "prompt": "stripe payments" })),
    )
    .unwrap();
    assert!(other.is_some());
}

#[test]
fn stop_hook_replaces_the_answer_of_the_same_turn_and_keeps_twenty_lines() {
    let tmp = tempfile::tempdir().unwrap();
    let e = engine(tmp.path());
    let cwd = repo(tmp.path(), "app");
    let run = |event: &str, extra: serde_json::Value| {
        let mut v = serde_json::json!({ "session_id": "s", "cwd": cwd });
        v.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        hooks::run(&e, event, &input(v)).unwrap();
    };
    run(
        "user-prompt-submit",
        serde_json::json!({ "prompt": "fix the build" }),
    );
    run(
        "stop",
        serde_json::json!({ "last_assistant_message": "Working on it" }),
    );
    run(
        "stop",
        serde_json::json!({ "last_assistant_message": "Fixed:\n the  build" }),
    );
    let d = digest(&e, "s");
    assert!(d.ends_with("U: fix the build\nA: Fixed: the build"), "{d}");

    // From the transcript when the hook input has no message.
    let t = tmp.path().join("t.jsonl");
    std::fs::write(
        &t,
        r#"{"type":"assistant","message":{"content":[{"type":"text","text":"From transcript"}]}}"#,
    )
    .unwrap();
    run(
        "user-prompt-submit",
        serde_json::json!({ "prompt": "next" }),
    );
    run("stop", serde_json::json!({ "transcript_path": t }));
    assert!(digest(&e, "s").ends_with("A: From transcript"));

    for i in 0..30 {
        run(
            "user-prompt-submit",
            serde_json::json!({ "prompt": format!("prompt {i}") }),
        );
    }
    let d = digest(&e, "s");
    assert_eq!(d.lines().count(), 1 + hooks::DIGEST_LINES);
    assert!(d.ends_with("U: prompt 29"));
}

#[test]
fn commit_hook_records_a_state_fragment_once() {
    let tmp = tempfile::tempdir().unwrap();
    let e = engine(tmp.path());
    let cwd = tmp.path().join("proj");
    std::fs::create_dir_all(&cwd).unwrap();
    let git = |args: &[&str]| {
        let ok = std::process::Command::new("git")
            .arg("-C")
            .arg(&cwd)
            .args(args)
            .env("GIT_AUTHOR_NAME", "t")
            .env("GIT_AUTHOR_EMAIL", "t@example.com")
            .env("GIT_COMMITTER_NAME", "t")
            .env("GIT_COMMITTER_EMAIL", "t@example.com")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        assert!(ok, "git {args:?}");
    };
    git(&["init", "-q"]);
    git(&["commit", "-q", "--allow-empty", "-m", "Add checkout page"]);

    let hook = |command: &str| {
        hooks::run(
            &e,
            "post-tool-use",
            &input(serde_json::json!({
                "session_id": "s", "cwd": cwd, "tool_name": "Bash",
                "tool_input": { "command": command }
            })),
        )
        .unwrap();
    };
    hook("git status");
    hook("git commit -qm 'Add checkout page'");
    hook("git commit -qm 'Add checkout page'");
    let rows: Vec<(String, String)> = e
        .store()
        .read(|c| {
            let mut s = c.prepare("SELECT id, content FROM fragments WHERE type = 'state'")?;
            let rows = s
                .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
                .collect::<rusqlite::Result<_>>()?;
            Ok(rows)
        })
        .unwrap();
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert!(rows[0].0.starts_with("commit:"));
    assert!(rows[0].1.starts_with("Commit "));
    assert!(
        rows[0].1.ends_with(" in proj: Add checkout page"),
        "{}",
        rows[0].1
    );
}

#[test]
fn session_start_returns_the_briefing() {
    let tmp = tempfile::tempdir().unwrap();
    let e = engine(tmp.path());
    let cwd = repo(tmp.path(), "app");
    let out = hooks::run(
        &e,
        "session-start",
        &input(serde_json::json!({ "cwd": cwd })),
    )
    .unwrap()
    .unwrap();
    assert!(out.starts_with("# Briefing · project:app"));
    assert!(hooks::run(&e, "nope", &input(serde_json::json!({}))).is_err());
}

#[tokio::test(flavor = "multi_thread")]
async fn api_serves_local_clients_only_and_shuts_down() {
    let tmp = tempfile::tempdir().unwrap();
    let e = engine(tmp.path());
    let ct = tokio_util::sync::CancellationToken::new();
    let (addr, serve) = wevex_mcp::bind_http(e, "127.0.0.1:0".parse().unwrap(), ct.clone())
        .await
        .unwrap();
    let server = tokio::spawn(serve);

    let raw = |req: String| async move {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut s = tokio::net::TcpStream::connect(addr).await.unwrap();
        s.write_all(req.as_bytes()).await.unwrap();
        let mut out = String::new();
        s.read_to_string(&mut out).await.unwrap();
        out
    };
    let req = |path: &str, headers: &str, body: &str| {
        format!(
            "POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n{headers}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
    };

    let ok = raw(req("/v1/briefing", "x-wevex: 1\r\n", r#"{"scope":"x"}"#)).await;
    assert!(ok.starts_with("HTTP/1.1 200"), "{ok}");
    assert!(ok.contains("Briefing"));
    let no_header = raw(req("/v1/briefing", "", r#"{"scope":"x"}"#)).await;
    assert!(no_header.starts_with("HTTP/1.1 403"), "{no_header}");
    let browser = raw(req(
        "/v1/briefing",
        "x-wevex: 1\r\nOrigin: http://evil.example\r\n",
        r#"{"scope":"x"}"#,
    ))
    .await;
    assert!(browser.starts_with("HTTP/1.1 403"), "{browser}");
    let rebinding = raw(req("/v1/briefing", "x-wevex: 1\r\n", r#"{"scope":"x"}"#)
        .replace("Host: 127.0.0.1", "Host: evil.example"))
    .await;
    assert!(rebinding.starts_with("HTTP/1.1 403"), "{rebinding}");

    let bye = raw(req("/v1/shutdown", "x-wevex: 1\r\n", "{}")).await;
    assert!(bye.starts_with("HTTP/1.1 200"), "{bye}");
    tokio::time::timeout(std::time::Duration::from_secs(5), server)
        .await
        .expect("server stops after /v1/shutdown")
        .unwrap()
        .unwrap();
}
