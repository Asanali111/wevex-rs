//! Typed access to the `fragments` table.

use std::collections::BTreeMap;

use rusqlite::{Connection, OptionalExtension, Row, params};
use serde::Serialize;

use crate::{Error, Result, scope, value};

/// A fragment is "live" when recall should consider it. `julianday()` is
/// used because Python stored `expires_at` both as `YYYY-MM-DD HH:MM:SS`
/// and as ISO-8601 with a `T`, and plain string comparison mixes them up.
pub const LIVE: &str = "is_stale = 0
     AND superseded_by_fragment_id IS NULL
     AND (expires_at IS NULL OR julianday(expires_at) > julianday('now'))";

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Fragment {
    pub id: String,
    pub kind: String,
    pub content: String,
    pub scope_id: String,
    pub owner_id: String,
    pub confidence: Option<f64>,
    pub tags: Vec<String>,
    pub territory: Option<String>,
    pub is_stale: bool,
    pub expires_at: Option<String>,
    pub supersedes: Option<String>,
    pub superseded_by: Option<String>,
    pub extraction_method: String,
    pub value: f64,
    pub recall_hits: i64,
    pub has_embedding: bool,
    pub created_at: String,
    pub updated_at: String,
}

const COLUMNS: &str = "id, type, content, scope_id, owner_id, confidence, tags,
     territory, is_stale, expires_at, supersedes_fragment_id,
     superseded_by_fragment_id, extraction_method, value, recall_hits,
     content_embedding IS NOT NULL, created_at, updated_at";

impl Fragment {
    fn from_row(r: &Row<'_>) -> rusqlite::Result<Self> {
        let tags: String = r.get(6)?;
        Ok(Self {
            id: r.get(0)?,
            kind: r.get(1)?,
            content: r.get(2)?,
            scope_id: r.get(3)?,
            owner_id: r.get(4)?,
            confidence: r.get(5)?,
            // Tolerate malformed legacy JSON rather than failing the read.
            tags: serde_json::from_str(&tags).unwrap_or_default(),
            territory: r.get(7)?,
            is_stale: r.get(8)?,
            expires_at: r.get(9)?,
            supersedes: r.get(10)?,
            superseded_by: r.get(11)?,
            extraction_method: r.get(12)?,
            value: r.get(13)?,
            recall_hits: r.get(14)?,
            has_embedding: r.get(15)?,
            created_at: r.get(16)?,
            updated_at: r.get(17)?,
        })
    }
}

pub fn get(conn: &Connection, id: &str) -> Result<Option<Fragment>> {
    Ok(conn
        .query_row(
            &format!("SELECT {COLUMNS} FROM fragments WHERE id = ?1"),
            [id],
            Fragment::from_row,
        )
        .optional()?)
}

/// The fragment a full id or a unique id prefix (a recall handle) names.
/// `None` when nothing matches or the prefix is ambiguous.
pub fn resolve(conn: &Connection, handle: &str) -> Result<Option<Fragment>> {
    if let Some(f) = get(conn, handle)? {
        return Ok(Some(f));
    }
    // At least 4 characters after any `kind:` prefix, so `commit:` alone
    // never matches every commit.
    let tail = handle.rsplit_once(':').map_or(handle, |(_, t)| t);
    if tail.chars().count() < 4 {
        return Ok(None);
    }
    // Prefix match on the id as stored (UUIDs are lowercase; legacy ids keep
    // their case), with LIKE wildcards escaped.
    let pattern = format!(
        "{}%",
        handle
            .replace('\\', "\\\\")
            .replace('%', "\\%")
            .replace('_', "\\_")
    );
    let mut stmt = conn.prepare(&format!(
        "SELECT {COLUMNS} FROM fragments WHERE id LIKE ?1 ESCAPE '\\' LIMIT 2"
    ))?;
    let mut found: Vec<Fragment> = stmt
        .query_map([pattern], Fragment::from_row)?
        .collect::<rusqlite::Result<_>>()?;
    Ok(if found.len() == 1 { found.pop() } else { None })
}

/// Most recently updated live fragments. Sorted by `julianday()` because
/// rows mix `YYYY-MM-DD HH:MM:SS` and ISO-8601 `T` timestamps, which sort
/// wrongly against each other as text within the same day.
pub fn recent(conn: &Connection, limit: usize) -> Result<Vec<Fragment>> {
    let mut stmt = conn.prepare(&format!(
        "SELECT {COLUMNS} FROM fragments WHERE {LIVE}
         ORDER BY julianday(updated_at) DESC LIMIT ?1"
    ))?;
    let rows = stmt
        .query_map([limit as i64], Fragment::from_row)?
        .collect::<rusqlite::Result<_>>()?;
    Ok(rows)
}

#[derive(Debug, Default, Clone, PartialEq, Serialize)]
pub struct Stats {
    pub total: i64,
    pub live: i64,
    pub stale: i64,
    pub expired: i64,
    pub superseded: i64,
    pub with_embedding: i64,
    pub live_by_type: BTreeMap<String, i64>,
}

pub fn stats(conn: &Connection) -> Result<Stats> {
    let mut s = conn.query_row(
        &format!(
            "SELECT
               COUNT(*),
               COALESCE(SUM({LIVE}), 0),
               COALESCE(SUM(is_stale = 1), 0),
               COALESCE(SUM(is_stale = 0 AND expires_at IS NOT NULL
                            AND julianday(expires_at) <= julianday('now')), 0),
               COALESCE(SUM(superseded_by_fragment_id IS NOT NULL), 0),
               COALESCE(SUM(content_embedding IS NOT NULL), 0)
             FROM fragments"
        ),
        [],
        |r| {
            Ok(Stats {
                total: r.get(0)?,
                live: r.get(1)?,
                stale: r.get(2)?,
                expired: r.get(3)?,
                superseded: r.get(4)?,
                with_embedding: r.get(5)?,
                live_by_type: BTreeMap::new(),
            })
        },
    )?;
    let mut stmt = conn.prepare(&format!(
        "SELECT type, COUNT(*) FROM fragments WHERE {LIVE} GROUP BY type"
    ))?;
    for row in stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get(1)?)))? {
        let (k, n) = row?;
        s.live_by_type.insert(k, n);
    }
    Ok(s)
}

// ---------------------------------------------------------------------------
// Writes. Run these inside `Store::write`. Vectors are not touched here:
// `embedding::embed_pending` re-embeds any fragment whose content hash no
// longer matches its vector.

pub const KINDS: &[&str] = &[
    "preference",
    "fact",
    "decision",
    "state",
    "observation",
    "requirement",
    "procedure",
    "conversation",
];

/// A fragment to insert. Only `kind`, `content`, `scope_id` and `owner_id`
/// are required; [`NewFragment::new`] fills the rest with defaults.
#[derive(Debug, Clone, PartialEq)]
pub struct NewFragment {
    /// Use this id instead of a fresh one (memory files carry their own).
    pub id: Option<String>,
    pub kind: String,
    pub content: String,
    pub scope_id: String,
    pub owner_id: String,
    pub tags: Vec<String>,
    pub territory: Option<String>,
    /// When the fact stops being true. Any timestamp SQLite's `julianday()`
    /// reads; recall drops the fragment after it.
    pub valid_until: Option<String>,
    pub extraction_method: String,
    pub created_by_tool: Option<String>,
    pub session_id: Option<String>,
    /// Files and symbols the fact is about.
    pub about: Vec<String>,
    pub metadata: serde_json::Value,
    /// Live fragments in the same scope with the same key are updated in
    /// place instead of duplicated.
    pub dedupe_key: Option<String>,
}

impl NewFragment {
    pub fn new(kind: &str, content: &str, scope_id: &str, owner_id: &str) -> Self {
        Self {
            id: None,
            kind: kind.to_string(),
            content: content.to_string(),
            scope_id: scope_id.to_string(),
            owner_id: owner_id.to_string(),
            tags: Vec::new(),
            territory: None,
            valid_until: None,
            extraction_method: "explicit".to_string(),
            created_by_tool: None,
            session_id: None,
            about: Vec::new(),
            metadata: serde_json::Value::Object(Default::default()),
            dedupe_key: None,
        }
    }

    fn validate(&self) -> Result<()> {
        if !KINDS.contains(&self.kind.as_str()) {
            return Err(Error::Invalid(format!(
                "unknown fragment type `{}`",
                self.kind
            )));
        }
        if self.content.trim().is_empty() {
            return Err(Error::Invalid("fragment content is empty".into()));
        }
        Ok(())
    }
}

/// What [`insert`] did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Written {
    Inserted(String),
    /// A live fragment with the same dedupe key existed; it was updated.
    Updated(String),
    /// A live fragment with the same dedupe key already said exactly this.
    Unchanged(String),
}

impl Written {
    pub fn id(&self) -> &str {
        match self {
            Written::Inserted(id) | Written::Updated(id) | Written::Unchanged(id) => id,
        }
    }
}

fn check_time(conn: &Connection, t: Option<&str>) -> Result<()> {
    if let Some(t) = t {
        let ok: Option<f64> = conn.query_row("SELECT julianday(?1)", [t], |r| r.get(0))?;
        if ok.is_none() {
            return Err(Error::Invalid(format!("`{t}` is not a date or time")));
        }
    }
    Ok(())
}

/// Insert a fragment, or update the live one with the same dedupe key.
pub fn insert(conn: &Connection, f: &NewFragment) -> Result<Written> {
    f.validate()?;
    check_time(conn, f.valid_until.as_deref())?;
    if let Some(key) = &f.dedupe_key {
        let existing: Option<(String, String, String)> = conn
            .query_row(
                &format!(
                    "SELECT id, content, type FROM fragments
                     WHERE dedupe_key = ?1 AND scope_id = ?2 AND {LIVE}
                     ORDER BY julianday(updated_at) DESC LIMIT 1"
                ),
                params![key, f.scope_id],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .optional()?;
        if let Some((id, content, kind)) = existing {
            if content == f.content && kind == f.kind {
                return Ok(Written::Unchanged(id));
            }
            update(conn, &id, &f.kind, &f.content, f.valid_until.as_deref())?;
            return Ok(Written::Updated(id));
        }
    }

    let id = f.id.clone().unwrap_or_else(scope::new_id);
    let value = value::compute(&value::FragmentFacts {
        kind: &f.kind,
        content: &f.content,
        extraction_method: &f.extraction_method,
        created_by_tool: f.created_by_tool.as_deref(),
        metadata: &f.metadata,
    });
    conn.execute(
        "INSERT INTO fragments (id, type, content, scope_id, owner_id, tags, territory,
           expires_at, extraction_method, created_by_tool, created_in_session_id,
           files_open_at_creation, metadata, dedupe_key, value)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15)",
        params![
            id,
            f.kind,
            f.content,
            f.scope_id,
            f.owner_id,
            serde_json::to_string(&f.tags)?,
            f.territory,
            f.valid_until,
            f.extraction_method,
            f.created_by_tool,
            f.session_id,
            serde_json::to_string(&f.about)?,
            serde_json::to_string(&f.metadata)?,
            f.dedupe_key,
            value,
        ],
    )?;
    Ok(Written::Inserted(id))
}

/// Change what a fragment says. Bumps `version`; the vector is refreshed by
/// the next embedding pass.
pub fn update(
    conn: &Connection,
    id: &str,
    kind: &str,
    content: &str,
    valid_until: Option<&str>,
) -> Result<()> {
    if !KINDS.contains(&kind) {
        return Err(Error::Invalid(format!("unknown fragment type `{kind}`")));
    }
    check_time(conn, valid_until)?;
    let n = conn.execute(
        "UPDATE fragments SET type = ?2, content = ?3, expires_at = ?4, version = version + 1
         WHERE id = ?1",
        params![id, kind, content, valid_until],
    )?;
    if n == 0 {
        return Err(Error::NotFound(id.to_string()));
    }
    Ok(())
}

/// Replace `old_id` with a new fragment. The old one stays for history but
/// drops out of recall.
pub fn supersede(conn: &Connection, old_id: &str, new: &NewFragment) -> Result<String> {
    if get(conn, old_id)?.is_none() {
        return Err(Error::NotFound(old_id.to_string()));
    }
    let mut new = new.clone();
    new.dedupe_key = None;
    let id = insert(conn, &new)?.id().to_string();
    conn.execute(
        "UPDATE fragments SET supersedes_fragment_id = ?2 WHERE id = ?1",
        params![id, old_id],
    )?;
    conn.execute(
        "UPDATE fragments SET superseded_by_fragment_id = ?2 WHERE id = ?1",
        params![old_id, id],
    )?;
    Ok(id)
}

/// Take a fragment out of recall without deleting it.
pub fn mark_stale(conn: &Connection, id: &str, reason: &str) -> Result<()> {
    let n = conn.execute(
        "UPDATE fragments SET is_stale = 1, stale_reason = ?2 WHERE id = ?1",
        params![id, reason],
    )?;
    if n == 0 {
        return Err(Error::NotFound(id.to_string()));
    }
    Ok(())
}
