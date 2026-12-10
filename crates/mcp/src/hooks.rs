//! Claude Code hooks, run in the daemon. `wevex hook <event>` forwards the
//! hook's JSON here and prints what comes back, so the hook process stays
//! tiny and the model stays warm.
//!
//! Matches the Swift bridge (docs/swift-parity.md):
//!
//! * `session-start`: the project briefing.
//! * `user-prompt-submit`: appends `U: <prompt>` to the session digest and
//!   injects up to [`PROMPT_K`] relevant memories, each once per session.
//!   Nothing is injected when nothing passes the relevance cutoffs.
//! * `stop`: appends `A: <closing message>`, replacing an `A:` line from
//!   the same turn.
//! * `post-tool-use`: a `git commit` becomes a `state` fragment.
//!
//! The digest is one `conversation` fragment per session, id
//! `session:<id>`, header `Session <date> in <project>`, last
//! [`DIGEST_LINES`] lines kept. Commits are `commit:<sha>`.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use rusqlite::{Connection, OptionalExtension};
use serde::Deserialize;
use serde_json::Value;
use wevex_core::recall::render_handles;
use wevex_core::storage::fragments::{self, NewFragment};
use wevex_core::{Error, Result, paths, scope};

use crate::engine::Engine;

/// Memories injected per prompt, at most.
pub const PROMPT_K: usize = 3;
/// Token budget for injected memories.
pub const PROMPT_BUDGET: usize = 120;
/// Lines kept in a session digest, header excluded.
pub const DIGEST_LINES: usize = 20;
pub const USER_LINE_CHARS: usize = 240;
pub const ASSISTANT_LINE_CHARS: usize = 500;
/// Sessions whose injected ids are remembered before the oldest are dropped.
const MAX_SESSIONS: usize = 500;

/// The fields of Claude Code's hook input that the hooks use.
#[derive(Debug, Default, Deserialize)]
pub struct HookInput {
    #[serde(default)]
    pub session_id: Option<String>,
    #[serde(default)]
    pub cwd: Option<PathBuf>,
    #[serde(default)]
    pub prompt: Option<String>,
    #[serde(default)]
    pub transcript_path: Option<PathBuf>,
    #[serde(default)]
    pub last_assistant_message: Option<String>,
    #[serde(default)]
    pub tool_name: Option<String>,
    #[serde(default)]
    pub tool_input: Option<Value>,
}

impl HookInput {
    fn project(&self) -> String {
        let home = paths::home().ok();
        match &self.cwd {
            Some(cwd) => scope::project_handle(cwd, home.as_deref()),
            None => scope::GENERAL.to_string(),
        }
    }
}

/// Run hook `event`. Returns text to add to the agent's context, if any.
pub fn run(engine: &Engine, event: &str, input: &HookInput) -> Result<Option<String>> {
    match event {
        "session-start" => {
            let b = engine.briefing(&input.project())?;
            Ok(Some(b.text()))
        }
        "user-prompt-submit" => user_prompt(engine, input),
        "stop" => {
            stop(engine, input)?;
            Ok(None)
        }
        "post-tool-use" => {
            post_tool_use(engine, input)?;
            Ok(None)
        }
        other => Err(Error::Invalid(format!("unknown hook event `{other}`"))),
    }
}

fn one_line(text: &str, max: usize) -> String {
    let flat = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if flat.chars().count() <= max {
        flat
    } else {
        let cut: String = flat.chars().take(max - 1).collect();
        format!("{}…", cut.trim_end())
    }
}

fn user_prompt(engine: &Engine, input: &HookInput) -> Result<Option<String>> {
    let Some(prompt) = input.prompt.as_deref().map(str::trim) else {
        return Ok(None);
    };
    // Slash commands and harness text (`<command-name>` …) are not the user
    // talking.
    if prompt.is_empty() || prompt.starts_with('/') || prompt.starts_with('<') {
        return Ok(None);
    }
    let project = input.project();
    if let Some(session) = &input.session_id {
        append_digest(
            engine,
            session,
            &project,
            format!("U: {}", one_line(prompt, USER_LINE_CHARS)),
            false,
        )?;
    }

    let started = Instant::now();
    let mut seen: HashSet<String> = match &input.session_id {
        Some(s) => engine
            .injected
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(s)
            .cloned()
            .unwrap_or_default(),
        None => HashSet::new(),
    };
    // This session's own digest now holds the prompt itself.
    if let Some(sid) = &input.session_id {
        seen.insert(format!("session:{sid}"));
    }
    let (text, ids) = engine.store().read(|c| {
        let hits: Vec<_> = engine
            .hits(c, prompt, Some(&project), PROMPT_K + seen.len())?
            .into_iter()
            .filter(|h| !seen.contains(&h.id))
            .take(PROMPT_K)
            .collect();
        render_handles(c, &hits, PROMPT_BUDGET)
    })?;
    engine.log(
        prompt,
        Some(&project),
        Some("hook"),
        ids.clone(),
        &text,
        started,
    );
    if ids.is_empty() {
        return Ok(None);
    }
    if let Some(s) = &input.session_id {
        let mut map = engine.injected.lock().unwrap_or_else(|e| e.into_inner());
        if map.len() >= MAX_SESSIONS && !map.contains_key(s) {
            map.clear();
        }
        map.entry(s.clone()).or_default().extend(ids);
    }
    Ok(Some(format!(
        "Wevex memories that may be relevant (call the wevex `get` tool with a handle for the full text):\n{text}"
    )))
}

fn stop(engine: &Engine, input: &HookInput) -> Result<()> {
    let Some(session) = &input.session_id else {
        return Ok(());
    };
    let message = match &input.last_assistant_message {
        Some(m) if !m.trim().is_empty() => Some(m.clone()),
        _ => input
            .transcript_path
            .as_deref()
            .and_then(last_assistant_text),
    };
    let Some(message) = message else {
        return Ok(());
    };
    append_digest(
        engine,
        session,
        &input.project(),
        format!("A: {}", one_line(&message, ASSISTANT_LINE_CHARS)),
        true,
    )
}

/// The text of the last assistant message in a Claude Code transcript
/// (JSON lines; assistant entries hold `message.content[].text`).
pub fn last_assistant_text(path: &Path) -> Option<String> {
    let text = std::fs::read_to_string(path).ok()?;
    text.lines().rev().find_map(|line| {
        let v: Value = serde_json::from_str(line).ok()?;
        if v.get("type")?.as_str()? != "assistant" {
            return None;
        }
        let content = v.get("message")?.get("content")?;
        let joined = match content {
            Value::String(s) => s.clone(),
            Value::Array(parts) => parts
                .iter()
                .filter(|p| p.get("type").and_then(Value::as_str) == Some("text"))
                .filter_map(|p| p.get("text").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join("\n"),
            _ => return None,
        };
        (!joined.trim().is_empty()).then_some(joined)
    })
}

/// Add `line` to the session's digest, creating it if needed. With
/// `replace_assistant`, a trailing `A:` line (same turn) is replaced.
fn append_digest(
    engine: &Engine,
    session: &str,
    project: &str,
    line: String,
    replace_assistant: bool,
) -> Result<()> {
    let id = format!("session:{session}");
    let project = project.to_string();
    engine.store().write(move |c| {
        let existing: Option<String> = c
            .query_row("SELECT content FROM fragments WHERE id = ?1", [&id], |r| {
                r.get(0)
            })
            .optional()?;
        let (header, mut lines) = match &existing {
            Some(text) => {
                let mut it = text.lines();
                let header = it.next().unwrap_or_default().to_string();
                (header, it.map(str::to_owned).collect::<Vec<_>>())
            }
            None => (header(c, &project)?, Vec::new()),
        };
        if replace_assistant && lines.last().is_some_and(|l| l.starts_with("A:")) {
            lines.pop();
        }
        lines.push(line);
        let skip = lines.len().saturating_sub(DIGEST_LINES);
        let content = std::iter::once(header)
            .chain(lines.into_iter().skip(skip))
            .collect::<Vec<_>>()
            .join("\n");
        if existing.is_some() {
            fragments::update(c, &id, "conversation", &content, None)?;
        } else {
            let sid = scope::ensure(c, &project)?;
            let (_, owner) = scope::ensure_personal(c)?;
            let mut f = NewFragment::new("conversation", &content, &sid, &owner);
            f.id = Some(id.clone());
            f.extraction_method = "auto".into();
            f.created_by_tool = Some("hook:digest".into());
            f.session_id = Some(id.trim_start_matches("session:").to_string());
            fragments::insert(c, &f)?;
        }
        Ok(())
    })
}

fn header(c: &Connection, project: &str) -> Result<String> {
    let date: String = c.query_row("SELECT date('now', 'localtime')", [], |r| r.get(0))?;
    Ok(format!("Session {date} in {}", project_name(project)))
}

fn project_name(handle: &str) -> &str {
    handle.split_once(':').map_or(handle, |(_, n)| n)
}

/// Whether a shell command runs `git commit` (not `git commit-tree` or a
/// mention inside a string we cannot see into).
pub fn is_git_commit(command: &str) -> bool {
    let words: Vec<&str> = command
        .split(|c: char| c.is_whitespace() || c == ';' || c == '&' || c == '|' || c == '(')
        .filter(|w| !w.is_empty())
        .collect();
    words.windows(2).any(|w| w[0] == "git" && w[1] == "commit")
        || words
            .windows(4)
            .any(|w| w[0] == "git" && w[1] == "-C" && w[3] == "commit")
}

fn post_tool_use(engine: &Engine, input: &HookInput) -> Result<()> {
    if input.tool_name.as_deref() != Some("Bash") {
        return Ok(());
    }
    let command = input
        .tool_input
        .as_ref()
        .and_then(|v| v.get("command"))
        .and_then(Value::as_str)
        .unwrap_or_default();
    if !is_git_commit(command) {
        return Ok(());
    }
    let Some(cwd) = &input.cwd else {
        return Ok(());
    };
    let Ok(out) = Command::new("git")
        .arg("-C")
        .arg(cwd)
        .args(["log", "-1", "--format=%H%x1f%h%x1f%s"])
        .output()
    else {
        return Ok(());
    };
    if !out.status.success() {
        return Ok(());
    }
    let line = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let mut parts = line.splitn(3, '\u{1f}');
    let (Some(full), Some(short), Some(subject)) = (parts.next(), parts.next(), parts.next())
    else {
        return Ok(());
    };
    let project = input.project();
    let id = format!("commit:{full}");
    let content = format!("Commit {short} in {}: {subject}", project_name(&project));
    let session = input.session_id.clone();
    engine.store().write(move |c| {
        if fragments::get(c, &id)?.is_some() {
            return Ok(());
        }
        let sid = scope::ensure(c, &project)?;
        let (_, owner) = scope::ensure_personal(c)?;
        let mut f = NewFragment::new("state", &content, &sid, &owner);
        f.id = Some(id);
        f.extraction_method = "auto".into();
        f.created_by_tool = Some("hook:post-tool-use".into());
        f.session_id = session;
        fragments::insert(c, &f)?;
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_git_commit() {
        assert!(is_git_commit("git commit -m 'x'"));
        assert!(is_git_commit("cargo fmt && git commit -qam x"));
        assert!(is_git_commit("git -C /repo commit -m x"));
        assert!(!is_git_commit("git commit-tree abc"));
        assert!(!is_git_commit("git status"));
        assert!(!is_git_commit("echo git"));
    }

    #[test]
    fn one_line_flattens_and_truncates() {
        assert_eq!(one_line("a\n  b\tc", 10), "a b c");
        assert_eq!(one_line("abcdefghij", 5), "abcd…");
    }

    #[test]
    fn reads_the_last_assistant_text_from_a_transcript() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("t.jsonl");
        std::fs::write(
            &p,
            [
                r#"{"type":"user","message":{"role":"user","content":"hi"}}"#,
                r#"{"type":"assistant","message":{"content":[{"type":"text","text":"first"}]}}"#,
                r#"{"type":"assistant","message":{"content":[{"type":"text","text":"Done."},{"type":"tool_use","name":"x"}]}}"#,
                r#"{"type":"assistant","message":{"content":[{"type":"tool_use","name":"y"}]}}"#,
                "not json",
            ]
            .join("\n"),
        )
        .unwrap();
        assert_eq!(last_assistant_text(&p).as_deref(), Some("Done."));
    }
}
