//! Project briefing: what an agent should know when it starts work in a
//! project, inside the tier budgets.
//!
//! A briefing has two parts, returned separately:
//!
//! * **stable** (≤ [`STABLE_BUDGET`] tokens): working rules from
//!   `scope:personal` and the project's decisions, requirements, procedures
//!   and facts. It only changes when those facts change, and its lines are
//!   ordered by age (oldest first) so a new fact is appended at the end.
//!   Nothing in it depends on the clock, so the text is byte-identical
//!   between sessions and a client's prompt cache keeps hitting on it.
//! * **now** (≤ [`NOW_BUDGET`] tokens): the volatile part, recent sessions
//!   and what changed in the last week. It goes after the stable part,
//!   never at token 0.
//!
//! Every line is a handle (`- 1a2b3c4d decision · title`), not the full
//! fact: the agent expands only what it needs with `get`.

use std::collections::HashSet;

use rusqlite::{Connection, params_from_iter};

use crate::Result;
use crate::memory::title;
use crate::recall::estimate_tokens;
use crate::scope;
use crate::storage::fragments::LIVE;

/// Tokens for the stable part (architecture tier: 500–800).
pub const STABLE_BUDGET: usize = 800;
/// Tokens of the stable part the personal rules may use.
pub const RULES_BUDGET: usize = 250;
/// Tokens for the volatile part (state tier: 150–250).
pub const NOW_BUDGET: usize = 250;
/// Recent sessions listed, newest first.
pub const SESSIONS: usize = 4;
/// Days a session stays in the briefing.
pub const SESSION_DAYS: u32 = 30;
/// Recently changed facts listed, newest first.
pub const RECENT: usize = 6;
/// Days a change counts as recent.
pub const RECENT_DAYS: u32 = 7;

const RULE_KINDS: &[&str] = &["preference", "requirement", "procedure"];
const PROJECT_KINDS: &[&str] = &["decision", "requirement", "procedure", "fact", "preference"];

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Briefing {
    /// Cache-friendly prefix. Starts with `# Briefing · <scope>`.
    pub stable: String,
    /// Volatile suffix; empty when nothing happened recently.
    pub now: String,
    /// Every fragment id listed, stable part first.
    pub ids: Vec<String>,
}

impl Briefing {
    /// Both parts as one text, stable first.
    pub fn text(&self) -> String {
        if self.now.is_empty() {
            self.stable.clone()
        } else {
            format!("{}\n\n{}", self.stable, self.now)
        }
    }
}

struct Row {
    id: String,
    kind: String,
    content: String,
    /// julianday(created_at)
    age: f64,
}

fn short(id: &str) -> String {
    crate::recall::handle(id)
}

fn rows(conn: &Connection, sql: &str, args: Vec<String>) -> Result<Vec<Row>> {
    let mut stmt = conn.prepare(sql)?;
    let rows = stmt
        .query_map(params_from_iter(args), |r| {
            Ok(Row {
                id: r.get(0)?,
                kind: r.get(1)?,
                content: r.get(2)?,
                age: r.get::<_, Option<f64>>(3)?.unwrap_or(0.0),
            })
        })?
        .collect::<rusqlite::Result<_>>()?;
    Ok(rows)
}

/// Live fragments of `kinds` in any of `scope_ids`, most valuable first.
fn valuable(conn: &Connection, scope_ids: &[String], kinds: &[&str]) -> Result<Vec<Row>> {
    if scope_ids.is_empty() {
        return Ok(Vec::new());
    }
    let scopes = vec!["?"; scope_ids.len()].join(", ");
    let marks = vec!["?"; kinds.len()].join(", ");
    let mut args = scope_ids.to_vec();
    args.extend(kinds.iter().map(|k| k.to_string()));
    rows(
        conn,
        &format!(
            "SELECT id, type, content, julianday(created_at) FROM fragments
              WHERE scope_id IN ({scopes}) AND type IN ({marks}) AND {LIVE}
              ORDER BY value DESC, julianday(created_at), id"
        ),
        args,
    )
}

/// The most valuable rows whose lines fit `budget`, ordered oldest first so
/// the text grows at the end. Returns `(lines, ids, tokens used)`.
fn pick(
    rows: Vec<Row>,
    budget: usize,
    line: impl Fn(&Row) -> String,
) -> (Vec<String>, Vec<String>, usize) {
    let mut chosen: Vec<(f64, String, String)> = Vec::new();
    let mut used = 0;
    for r in rows {
        let l = line(&r);
        let cost = estimate_tokens(&l) + 1;
        if used + cost <= budget {
            used += cost;
            chosen.push((r.age, r.id, l));
        }
    }
    chosen.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let (mut lines, mut ids) = (Vec::new(), Vec::new());
    for (_, id, l) in chosen {
        ids.push(id);
        lines.push(l);
    }
    (lines, ids, used)
}

/// The briefing for scope `handle` (usually `project:<slug>`). An unknown
/// scope gets the header and the personal rules only.
pub fn build(conn: &Connection, handle: &str) -> Result<Briefing> {
    let mut stable =
        format!("# Briefing · {handle}\nLines are handles; `get` one to read the whole fact.\n");
    let mut ids = Vec::new();

    // Sorted so the stable text does not depend on hash order.
    let mut personal: Vec<String> = scope::personal_ids(conn)?.into_iter().collect();
    personal.sort();
    let own_personal = scope::is_personal(handle);
    if !own_personal {
        let (lines, got, _) = pick(valuable(conn, &personal, RULE_KINDS)?, RULES_BUDGET, |r| {
            format!("- {} {}", short(&r.id), title(&r.content))
        });
        if !lines.is_empty() {
            stable.push_str("\n## Rules\n");
            stable.push_str(&lines.join("\n"));
            stable.push('\n');
        }
        ids.extend(got);
    }

    let scope_id = scope::id_for(conn, handle)?;
    // A personal briefing covers every personal scope.
    let main: Vec<String> = match (&scope_id, own_personal) {
        (Some(_), true) => personal.clone(),
        (Some(sid), false) => vec![sid.clone()],
        (None, _) => Vec::new(),
    };
    if !main.is_empty() {
        let (lines, got, _) = pick(
            valuable(conn, &main, PROJECT_KINDS)?,
            STABLE_BUDGET
                .saturating_sub(estimate_tokens(&stable) + estimate_tokens("\n## Project\n")),
            |r| format!("- {} {} · {}", short(&r.id), r.kind, title(&r.content)),
        );
        if !lines.is_empty() {
            stable.push_str("\n## Project\n");
            stable.push_str(&lines.join("\n"));
            stable.push('\n');
        }
        ids.extend(got);
    }
    if ids.is_empty() {
        stable.push_str("\nNothing remembered for this scope yet.\n");
    }

    let mut now = String::new();
    if let Some(sid) = &scope_id {
        let shown: HashSet<String> = ids.iter().cloned().collect();
        let mut used = estimate_tokens("## Now\n");
        let mut lines = Vec::new();
        let sessions = rows(
            conn,
            &format!(
                "SELECT id, type, content, julianday(updated_at) FROM fragments
                  WHERE scope_id = ?1 AND type = 'conversation' AND {LIVE}
                    AND julianday(updated_at) >= julianday('now', '-{SESSION_DAYS} days')
                  ORDER BY julianday(updated_at) DESC, id LIMIT {SESSIONS}"
            ),
            vec![sid.clone()],
        )?;
        let recent = rows(
            conn,
            &format!(
                "SELECT id, type, content, julianday(updated_at) FROM fragments
                  WHERE scope_id = ?1 AND type <> 'conversation' AND {LIVE}
                    AND julianday(updated_at) >= julianday('now', '-{RECENT_DAYS} days')
                  ORDER BY julianday(updated_at) DESC, id LIMIT {}",
                RECENT + shown.len()
            ),
            vec![sid.clone()],
        )?;
        let recent = recent
            .into_iter()
            .filter(|r| !shown.contains(&r.id))
            .take(RECENT);
        for r in sessions.into_iter().chain(recent) {
            let l = format!("- {} {} · {}", short(&r.id), r.kind, title(&r.content));
            let cost = estimate_tokens(&l) + 1;
            if used + cost > NOW_BUDGET {
                break;
            }
            used += cost;
            lines.push(l);
            ids.push(r.id);
        }
        if !lines.is_empty() {
            now = format!("## Now\n{}", lines.join("\n"));
        }
    }

    Ok(Briefing {
        stable: stable.trim_end().to_string(),
        now,
        ids,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::fragments::{self, NewFragment};

    fn db() -> Connection {
        let mut c = Connection::open_in_memory().unwrap();
        crate::storage::migrations::migrate(&mut c).unwrap();
        c
    }

    fn add(c: &Connection, scope: &str, kind: &str, text: &str, created: &str) -> String {
        let sid = scope::ensure(c, scope).unwrap();
        let (_, owner) = scope::ensure_personal(c).unwrap();
        let id = fragments::insert(c, &NewFragment::new(kind, text, &sid, &owner))
            .unwrap()
            .id()
            .to_string();
        c.execute(
            "UPDATE fragments SET created_at = ?2, updated_at = ?2 WHERE id = ?1",
            [&id, created],
        )
        .unwrap();
        id
    }

    #[test]
    fn stable_part_lists_rules_and_project_facts_oldest_first() {
        let c = db();
        add(
            &c,
            "scope:personal",
            "preference",
            "Answer in short sentences",
            "2026-01-01",
        );
        add(
            &c,
            "scope:personal",
            "fact",
            "Lives in a place",
            "2026-01-01",
        );
        let b = add(&c, "project:x", "decision", "Use SQLite WAL", "2026-02-02");
        let a = add(
            &c,
            "project:x",
            "requirement",
            "Never break the Swift DB",
            "2026-01-05",
        );
        add(&c, "project:y", "decision", "Other project", "2026-01-01");

        let br = build(&c, "project:x").unwrap();
        assert!(br.stable.starts_with("# Briefing · project:x\n"));
        assert!(br.stable.contains("## Rules\n- "));
        assert!(br.stable.contains("Answer in short sentences"));
        assert!(
            !br.stable.contains("Lives in a place"),
            "personal facts are not rules"
        );
        assert!(!br.stable.contains("Other project"));
        let pa = br.stable.find(&a[..8]).unwrap();
        let pb = br.stable.find(&b[..8]).unwrap();
        assert!(pa < pb, "oldest first");
        assert!(br.now.is_empty(), "nothing recent");
        assert!(estimate_tokens(&br.stable) <= STABLE_BUDGET);
    }

    #[test]
    fn stable_part_does_not_change_when_only_recent_state_does() {
        let c = db();
        add(&c, "project:x", "decision", "Use SQLite WAL", "2026-02-02");
        let before = build(&c, "project:x").unwrap();
        let s = add(
            &c,
            "project:x",
            "state",
            "Commit abc in x: fix recall",
            "2099-01-01",
        );
        // Recent means updated in the last week relative to now.
        c.execute(
            "UPDATE fragments SET updated_at = datetime('now') WHERE id = ?1",
            [&s],
        )
        .unwrap();
        let session = add(
            &c,
            "project:x",
            "conversation",
            "Session 2026-12-09 in x",
            "2099-01-01",
        );
        c.execute(
            "UPDATE fragments SET updated_at = datetime('now') WHERE id = ?1",
            [&session],
        )
        .unwrap();
        let after = build(&c, "project:x").unwrap();
        assert_eq!(before.stable, after.stable, "token 0 onwards unchanged");
        assert!(after.now.starts_with("## Now\n"));
        assert!(after.now.contains("fix recall"));
        assert!(after.now.contains("conversation · Session"));
        assert!(after.text().starts_with(&after.stable));
    }

    #[test]
    fn stays_inside_budgets_with_many_facts() {
        let c = db();
        for i in 0..400 {
            add(
                &c,
                "project:x",
                "fact",
                &format!("Fact number {i} about a fairly long subject line here"),
                "2026-01-01",
            );
        }
        for i in 0..50 {
            let id = add(
                &c,
                "project:x",
                "state",
                &format!("State {i}"),
                "2026-01-01",
            );
            c.execute(
                "UPDATE fragments SET updated_at = datetime('now') WHERE id = ?1",
                [&id],
            )
            .unwrap();
        }
        let b = build(&c, "project:x").unwrap();
        assert!(
            estimate_tokens(&b.stable) <= STABLE_BUDGET,
            "{}",
            estimate_tokens(&b.stable)
        );
        assert!(estimate_tokens(&b.now) <= NOW_BUDGET);
        assert!(b.now.lines().count() <= 1 + SESSIONS + RECENT);
    }

    #[test]
    fn rules_include_legacy_personal_scope() {
        let c = db();
        let (_, owner) = scope::ensure_personal(&c).unwrap();
        c.execute(
            "INSERT INTO scopes (id, handle, type, name, owner_id)
             VALUES ('old', 'personal:me', 'personal', 'me', ?1)",
            [&owner],
        )
        .unwrap();
        c.execute(
            "INSERT INTO fragments (id, type, content, scope_id, owner_id)
             VALUES ('f1', 'decision', 'Prefer short answers', 'old', ?1)",
            [&owner],
        )
        .unwrap();
        c.execute(
            "INSERT INTO fragments (id, type, content, scope_id, owner_id)
             VALUES ('f2', 'requirement', 'Never add attribution trailers', 'old', ?1)",
            [&owner],
        )
        .unwrap();
        add(&c, "project:x", "decision", "Use WAL", "2026-01-01");
        let b = build(&c, "project:x").unwrap();
        assert!(
            b.stable.contains("Never add attribution trailers"),
            "{}",
            b.stable
        );
        let p2 = build(&c, scope::PERSONAL).unwrap();
        assert!(p2.stable.contains("Prefer short answers"), "{}", p2.stable);
    }

    #[test]
    fn unknown_scope_says_so() {
        let c = db();
        let b = build(&c, "project:nope").unwrap();
        assert!(b.stable.contains("Nothing remembered"));
        assert!(b.ids.is_empty());
    }
}
