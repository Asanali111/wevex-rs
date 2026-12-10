//! Scopes: which project a session belongs to, and the scope rows behind it.
//!
//! Matches the Swift bridge (`ScopeResolver`, `Storage.ensureProjectScope`):
//!
//! * A session's project is the nearest ancestor of its working directory
//!   that holds `.git`, never the home folder itself: `project:<slug>`.
//! * The home folder is never a project, even when it is a git repo.
//!   Anything outside a repo is `project:general`.
//! * Unknown `project:` scopes are created on demand under `scope:personal`.

use std::collections::HashSet;
use std::path::Path;

use rusqlite::{Connection, OptionalExtension, params};

use crate::Result;

pub const GENERAL: &str = "project:general";
pub const PERSONAL: &str = "scope:personal";
const LOCAL_USER: &str = "user:local";

/// Lowercase; characters outside `a-z0-9._-` become `-`; trimmed of `-`;
/// empty becomes `default`.
pub fn slug(name: &str) -> String {
    let mapped: String = name
        .to_lowercase()
        .chars()
        .map(|c| {
            if c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '.' | '_' | '-') {
                c
            } else {
                '-'
            }
        })
        .collect();
    let trimmed = mapped.trim_matches('-');
    if trimmed.is_empty() {
        "default".to_string()
    } else {
        trimmed.to_string()
    }
}

/// The project handle for a working directory. `home` is never a project
/// and the search stops there.
pub fn project_handle(cwd: &Path, home: Option<&Path>) -> String {
    for dir in cwd.ancestors() {
        if home.is_some_and(|h| dir == h) {
            break;
        }
        if dir.join(".git").exists()
            && let Some(name) = dir.file_name()
        {
            return format!("project:{}", slug(&name.to_string_lossy()));
        }
    }
    GENERAL.to_string()
}

/// The scope id for `handle`, or `None` if there is no such scope.
pub fn id_for(conn: &Connection, handle: &str) -> Result<Option<String>> {
    Ok(conn
        .query_row("SELECT id FROM scopes WHERE handle = ?1", [handle], |r| {
            r.get(0)
        })
        .optional()?)
}

/// The handle for a scope id.
pub fn handle_for(conn: &Connection, id: &str) -> Result<Option<String>> {
    Ok(conn
        .query_row("SELECT handle FROM scopes WHERE id = ?1", [id], |r| {
            r.get(0)
        })
        .optional()?)
}

/// `(scope id, owner id)` of `scope:personal`, creating it (and a local user
/// identity, if the database has no user yet) on a fresh database.
pub fn ensure_personal(conn: &Connection) -> Result<(String, String)> {
    if let Some(row) = conn
        .query_row(
            "SELECT id, owner_id FROM scopes WHERE handle = ?1",
            [PERSONAL],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .optional()?
    {
        return Ok(row);
    }
    let owner: String = match conn
        .query_row(
            "SELECT id FROM identities WHERE type = 'user' ORDER BY created_at, id LIMIT 1",
            [],
            |r| r.get(0),
        )
        .optional()?
    {
        Some(id) => id,
        None => {
            let id = new_id();
            conn.execute(
                "INSERT INTO identities (id, handle, type, name) VALUES (?1, ?2, 'user', 'Local user')",
                params![id, LOCAL_USER],
            )?;
            id
        }
    };
    let id = new_id();
    conn.execute(
        "INSERT INTO scopes (id, handle, type, name, owner_id) VALUES (?1, ?2, 'personal', 'Personal', ?3)",
        params![id, PERSONAL, owner],
    )?;
    Ok((id, owner))
}

/// The id of scope `handle`, creating it if needed. New `project:` scopes go
/// under `scope:personal` with its owner, like the Swift bridge.
pub fn ensure(conn: &Connection, handle: &str) -> Result<String> {
    if let Some(id) = id_for(conn, handle)? {
        return Ok(id);
    }
    let (personal, owner) = ensure_personal(conn)?;
    if handle == PERSONAL {
        return Ok(personal);
    }
    let (kind, name) = match handle.split_once(':') {
        Some(("project", n)) => ("project", n),
        Some(("team", n)) => ("team", n),
        Some(("org", n)) => ("org", n),
        Some(("public", n)) => ("public", n),
        Some((_, n)) => ("personal", n),
        None => ("project", handle),
    };
    let id = new_id();
    conn.execute(
        "INSERT INTO scopes (id, handle, type, name, parent_scope_id, owner_id)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
        params![id, handle, kind, name, personal, owner],
    )?;
    Ok(id)
}

/// Every scope that holds the user's own facts: `scope:personal` and any
/// top-level `personal`-type scope. Python v0.2.2 wrote personal facts to
/// `personal:<username>`; Swift and Rust use `scope:personal`. Reading both
/// keeps old preferences in recall and briefings without moving rows the
/// other builds still read.
pub fn personal_ids(conn: &Connection) -> Result<HashSet<String>> {
    let mut stmt = conn.prepare(
        "SELECT id FROM scopes
          WHERE handle = ?1 OR (type = 'personal' AND parent_scope_id IS NULL)",
    )?;
    let ids = stmt
        .query_map([PERSONAL], |r| r.get(0))?
        .collect::<rusqlite::Result<_>>()?;
    Ok(ids)
}

/// Whether `handle` names one of the [`personal_ids`] scopes (`personal`,
/// `scope:personal`, `personal:<name>`).
pub fn is_personal(handle: &str) -> bool {
    handle == PERSONAL || handle.starts_with("personal:")
}

/// Scope ids a recall in `handle` searches: the scope, its ancestors and the
/// user's personal scopes, so a project recall also sees personal
/// preferences. Empty when `handle` is unknown.
pub fn with_ancestors(conn: &Connection, handle: &str) -> Result<HashSet<String>> {
    let mut stmt = conn.prepare(
        "WITH RECURSIVE up(id, parent) AS (
           SELECT id, parent_scope_id FROM scopes WHERE handle = ?1
           UNION
           SELECT s.id, s.parent_scope_id FROM scopes s JOIN up ON s.id = up.parent
         )
         SELECT id FROM up",
    )?;
    let mut ids: HashSet<String> = stmt
        .query_map([handle], |r| r.get(0))?
        .collect::<rusqlite::Result<_>>()?;
    if !ids.is_empty() {
        ids.extend(personal_ids(conn)?);
    }
    Ok(ids)
}

pub fn new_id() -> String {
    uuid::Uuid::new_v4().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slug_matches_swift_rules() {
        assert_eq!(slug("Wevex-RS"), "wevex-rs");
        assert_eq!(slug("my project (v2)"), "my-project--v2");
        assert_eq!(slug("--__--"), "__");
        assert_eq!(slug("***"), "default");
        assert_eq!(slug(""), "default");
        assert_eq!(slug("Проект"), "default");
        assert_eq!(slug("a.b_c"), "a.b_c");
    }

    #[test]
    fn project_is_nearest_repo_below_home_and_home_is_never_one() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().join("home");
        let repo = home.join("code").join("Wevex RS");
        let deep = repo.join("crates").join("core");
        std::fs::create_dir_all(&deep).unwrap();
        std::fs::create_dir_all(home.join(".git")).unwrap();
        std::fs::create_dir_all(repo.join(".git")).unwrap();
        let other = home.join("notes");
        std::fs::create_dir_all(&other).unwrap();

        assert_eq!(project_handle(&deep, Some(&home)), "project:wevex-rs");
        assert_eq!(project_handle(&repo, Some(&home)), "project:wevex-rs");
        assert_eq!(
            project_handle(&other, Some(&home)),
            GENERAL,
            "home repo ignored"
        );
        assert_eq!(project_handle(&home, Some(&home)), GENERAL);

        // A worktree or submodule has a `.git` file rather than a directory.
        let sub = repo.join("vendor").join("lib");
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::write(sub.join(".git"), "gitdir: ../../.git/modules/lib").unwrap();
        assert_eq!(project_handle(&sub, Some(&home)), "project:lib");
    }

    fn db() -> Connection {
        let mut c = Connection::open_in_memory().unwrap();
        crate::storage::migrations::migrate(&mut c).unwrap();
        c
    }

    #[test]
    fn ensure_creates_projects_under_personal_once() {
        let c = db();
        let a = ensure(&c, "project:wevex").unwrap();
        let b = ensure(&c, "project:wevex").unwrap();
        assert_eq!(a, b);
        let (personal, owner) = ensure_personal(&c).unwrap();
        let (parent, own, kind): (String, String, String) = c
            .query_row(
                "SELECT parent_scope_id, owner_id, type FROM scopes WHERE id = ?1",
                [&a],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .unwrap();
        assert_eq!(
            (parent.as_str(), own.as_str(), kind.as_str()),
            (personal.as_str(), owner.as_str(), "project")
        );
        assert_eq!(ensure(&c, PERSONAL).unwrap(), personal);

        let ids = with_ancestors(&c, "project:wevex").unwrap();
        assert_eq!(ids, HashSet::from([a, personal]));
        assert!(with_ancestors(&c, "project:nope").unwrap().is_empty());
    }

    #[test]
    fn legacy_personal_scope_counts_as_personal() {
        let c = db();
        let (personal, owner) = ensure_personal(&c).unwrap();
        c.execute(
            "INSERT INTO scopes (id, handle, type, name, owner_id)
             VALUES ('old', 'personal:ameliomar', 'personal', 'ameliomar', ?1)",
            [&owner],
        )
        .unwrap();
        let p = ensure(&c, "project:x").unwrap();
        assert_eq!(
            personal_ids(&c).unwrap(),
            HashSet::from([personal.clone(), "old".to_string()])
        );
        assert_eq!(
            with_ancestors(&c, "project:x").unwrap(),
            HashSet::from([p, personal, "old".to_string()])
        );
        assert!(is_personal("personal:ameliomar") && is_personal(PERSONAL));
        assert!(!is_personal("project:personal"));
    }

    #[test]
    fn ensure_personal_reuses_an_existing_user() {
        let c = db();
        c.execute_batch(
            "INSERT INTO identities (id, handle, type, name) VALUES ('u1', 'me', 'user', 'Me');",
        )
        .unwrap();
        let (_, owner) = ensure_personal(&c).unwrap();
        assert_eq!(owner, "u1");
    }
}
