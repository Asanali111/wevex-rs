//! Curated memory as markdown files: one fact per file, readable and
//! editable by hand (Obsidian, an editor, git). The files are the truth;
//! the database indexes them for recall.
//!
//! ```text
//! <memory_dir>/
//!   MEMORY.md                 ~100-token map of everything below (generated)
//!   user/                     personal preferences
//!   feedback/                 how agents should work (procedures, requirements)
//!   projects/<slug>/          facts about one project
//!   reference/                everything else
//!   */INDEX.md                one line per fact (generated)
//! ```
//!
//! A file is front matter plus a body:
//!
//! ```text
//! ---
//! id: 6f1c…                    (added by sync when missing)
//! type: decision               (default fact)
//! scope: project:wevex         (default from the folder)
//! valid_until: 2027-01-01      (optional; recall drops it afterwards)
//! about: ["crates/core/src/recall.rs", "recall::rrf"]
//! supersedes: 1b2e…            (optional)
//! ---
//! Recall merges BM25 and vector ranks with RRF, k = 60.
//! ```
//!
//! Lists may be JSON-style (`[a, b]`) or YAML block lists (`- a`), which is
//! what Obsidian writes. Keys this module does not know are left alone.

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};

use rusqlite::{Connection, OptionalExtension, params};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::storage::fragments::{self, KINDS, LIVE, NewFragment};
use crate::{Error, Result, scope};

pub const INDEX: &str = "INDEX.md";
pub const ROOT: &str = "MEMORY.md";
/// `stale_reason` for fragments whose file was deleted.
pub const DELETED: &str = "memory file deleted";

/// The memory directory: `WEVEX_MEMORY_DIR`, else `<Obsidian vault>/Wevex/Memory`
/// for the first vault Obsidian knows about, else `~/wevex-memory`.
pub fn default_dir() -> Result<PathBuf> {
    if let Some(d) = std::env::var_os("WEVEX_MEMORY_DIR").filter(|d| !d.is_empty()) {
        return Ok(PathBuf::from(d));
    }
    let home = crate::paths::home()?;
    if let Some(vault) = obsidian_vault(&home) {
        return Ok(vault.join("Wevex").join("Memory"));
    }
    Ok(home.join("wevex-memory"))
}

/// The open (else first) vault in Obsidian's `obsidian.json`.
fn obsidian_vault(home: &Path) -> Option<PathBuf> {
    let config = if cfg!(target_os = "macos") {
        home.join("Library/Application Support/obsidian/obsidian.json")
    } else if cfg!(windows) {
        PathBuf::from(std::env::var_os("APPDATA")?)
            .join("obsidian")
            .join("obsidian.json")
    } else {
        home.join(".config/obsidian/obsidian.json")
    };
    let v: Value = serde_json::from_str(&std::fs::read_to_string(config).ok()?).ok()?;
    let vaults = v.get("vaults")?.as_object()?;
    let pick = vaults
        .values()
        .find(|x| x.get("open").and_then(Value::as_bool) == Some(true))
        .or_else(|| vaults.values().next())?;
    let path = PathBuf::from(pick.get("path")?.as_str()?);
    path.is_dir().then_some(path)
}

/// A parsed memory file.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MemoryFile {
    pub id: Option<String>,
    pub kind: Option<String>,
    pub scope: Option<String>,
    pub valid_until: Option<String>,
    pub about: Vec<String>,
    pub tags: Vec<String>,
    pub supersedes: Option<String>,
    pub body: String,
}

/// Split `text` into front-matter lines and body.
fn split_front(text: &str) -> (Vec<&str>, &str) {
    let t = text.strip_prefix('\u{feff}').unwrap_or(text);
    let Some(rest) = t
        .strip_prefix("---\n")
        .or_else(|| t.strip_prefix("---\r\n"))
    else {
        return (Vec::new(), t);
    };
    let mut lines = Vec::new();
    let mut offset = 0;
    for line in rest.split_inclusive('\n') {
        offset += line.len();
        let l = line.trim_end_matches(['\n', '\r']);
        if l == "---" {
            return (lines, &rest[offset..]);
        }
        lines.push(l);
    }
    (Vec::new(), t) // unterminated: treat it all as body
}

fn scalar(v: &str) -> String {
    let v = v.trim();
    if v.starts_with('"') {
        if let Ok(s) = serde_json::from_str::<String>(v) {
            return s;
        }
    }
    v.trim_matches('\'').to_string()
}

fn list(v: &str) -> Vec<String> {
    let v = v.trim();
    if v.is_empty() {
        return Vec::new();
    }
    if let Ok(items) = serde_json::from_str::<Vec<String>>(v) {
        return items;
    }
    v.trim_start_matches('[')
        .trim_end_matches(']')
        .split(',')
        .map(scalar)
        .filter(|s| !s.is_empty())
        .collect()
}

pub fn parse(text: &str) -> MemoryFile {
    let (front, body) = split_front(text);
    let mut m = MemoryFile {
        body: body.trim().to_string(),
        ..Default::default()
    };
    let mut i = 0;
    while i < front.len() {
        let line = front[i];
        i += 1;
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        if line.starts_with([' ', '\t', '-']) {
            continue;
        }
        let key = key.trim();
        let mut value = value.trim().to_string();
        // YAML block list: following indented `- item` lines.
        if value.is_empty() {
            let mut items = Vec::new();
            while i < front.len() && front[i].trim_start().starts_with("- ") {
                items.push(scalar(&front[i].trim_start()[2..]));
                i += 1;
            }
            value = serde_json::to_string(&items).unwrap_or_default();
        }
        let s = scalar(&value);
        let opt = (!s.is_empty()).then_some(s);
        match key {
            "id" => m.id = opt,
            "type" => m.kind = opt,
            "scope" => m.scope = opt,
            "valid_until" => m.valid_until = opt,
            "supersedes" => m.supersedes = opt,
            "about" => m.about = list(&value),
            "tags" => m.tags = list(&value),
            _ => {}
        }
    }
    m
}

fn yaml_str(s: &str) -> String {
    let plain = !s.is_empty()
        && s.chars()
            .all(|c| c.is_alphanumeric() || " ._-/:+@".contains(c))
        && !s.starts_with([' ', '-', ':'])
        && !s.ends_with(' ')
        && !s.contains(": ");
    if plain {
        s.to_string()
    } else {
        serde_json::to_string(s).unwrap_or_default()
    }
}

pub fn render(m: &MemoryFile) -> String {
    let mut out = String::from("---\n");
    let mut field = |k: &str, v: &Option<String>| {
        if let Some(v) = v {
            out.push_str(&format!("{k}: {}\n", yaml_str(v)));
        }
    };
    field("id", &m.id);
    field("type", &m.kind);
    field("scope", &m.scope);
    field("valid_until", &m.valid_until);
    field("supersedes", &m.supersedes);
    for (k, v) in [("about", &m.about), ("tags", &m.tags)] {
        if !v.is_empty() {
            out.push_str(&format!(
                "{k}: {}\n",
                serde_json::to_string(v).unwrap_or_default()
            ));
        }
    }
    out.push_str("---\n");
    out.push_str(m.body.trim());
    out.push('\n');
    out
}

/// First line of a fact, without markdown heading marks, at most 80 chars.
pub fn title(content: &str) -> String {
    let line = content
        .lines()
        .map(|l| l.trim().trim_start_matches('#').trim())
        .find(|l| !l.is_empty())
        .unwrap_or("");
    if line.chars().count() <= 80 {
        line.to_string()
    } else {
        let cut: String = line.chars().take(79).collect();
        format!("{}…", cut.trim_end())
    }
}

/// Folder (relative to the memory dir) for a fact.
pub fn category(scope_handle: &str, kind: &str) -> PathBuf {
    match scope_handle.strip_prefix("project:") {
        Some(p) if p != "general" => Path::new("projects").join(scope::slug(p)),
        _ => PathBuf::from(match kind {
            "preference" => "user",
            "procedure" | "requirement" => "feedback",
            _ => "reference",
        }),
    }
}

/// The scope a file belongs to when its front matter names none.
fn scope_from_path(rel: &Path) -> String {
    let mut parts = rel.components().map(|c| c.as_os_str().to_string_lossy());
    match (parts.next().as_deref(), parts.next()) {
        (Some("projects"), Some(p)) if rel.components().count() > 2 => {
            format!("project:{}", scope::slug(&p))
        }
        _ => scope::PERSONAL.to_string(),
    }
}

fn file_name(content: &str, id: &str) -> String {
    let mut s = scope::slug(&title(content));
    if s == "default" {
        s = "note".into();
    }
    let s: String = s.chars().take(50).collect();
    format!(
        "{}-{}.md",
        s.trim_end_matches(['-', '.']),
        &id[..id.len().min(8)]
    )
}

fn rel_string(rel: &Path) -> String {
    rel.components()
        .map(|c| c.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("/")
}

fn hash(text: &str) -> String {
    Sha256::digest(text.as_bytes())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Write via a temp file and rename, so a crash never leaves half a fact.
fn write_atomic(path: &Path, text: &str) -> Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = path.with_extension("md.tmp");
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// A fact to remember.
#[derive(Debug, Clone)]
pub struct Remember {
    pub content: String,
    pub kind: String,
    pub scope: String,
    pub valid_until: Option<String>,
    pub about: Vec<String>,
    pub tags: Vec<String>,
    /// Replace this fact (its file is deleted, its row superseded).
    pub supersedes: Option<String>,
    pub created_by_tool: Option<String>,
    pub session_id: Option<String>,
}

impl Remember {
    pub fn new(content: &str, kind: &str, scope: &str) -> Self {
        Self {
            content: content.to_string(),
            kind: kind.to_string(),
            scope: scope.to_string(),
            valid_until: None,
            about: Vec::new(),
            tags: Vec::new(),
            supersedes: None,
            created_by_tool: None,
            session_id: None,
        }
    }
}

/// Save a fact: file first (the truth), then the database row. Returns the
/// id and the file's path relative to `dir`.
pub fn remember(conn: &Connection, dir: &Path, r: &Remember) -> Result<(String, String)> {
    if !KINDS.contains(&r.kind.as_str()) || r.kind == "conversation" {
        return Err(Error::Invalid(format!("`{}` is not a memory type", r.kind)));
    }
    let content = r.content.trim();
    if content.is_empty() {
        return Err(Error::Invalid("nothing to remember".into()));
    }
    let id = scope::new_id();
    let rel = category(&r.scope, &r.kind).join(file_name(content, &id));
    let file = MemoryFile {
        id: Some(id.clone()),
        kind: Some(r.kind.clone()),
        scope: Some(r.scope.clone()),
        valid_until: r.valid_until.clone(),
        about: r.about.clone(),
        tags: r.tags.clone(),
        supersedes: r.supersedes.clone(),
        body: content.to_string(),
    };
    let text = render(&file);
    // Validate before touching disk.
    if let Some(t) = &r.valid_until {
        let ok: Option<f64> = conn.query_row("SELECT julianday(?1)", [t], |x| x.get(0))?;
        if ok.is_none() {
            return Err(Error::Invalid(format!("`{t}` is not a date or time")));
        }
    }
    write_atomic(&dir.join(&rel), &text)?;
    let rel = rel_string(&rel);
    upsert(
        conn,
        &file,
        &rel,
        &hash(&text),
        r.created_by_tool.as_deref(),
        r.session_id.as_deref(),
    )?;
    if let Some(old) = &r.supersedes {
        if let Some(old_rel) = file_of(conn, old)? {
            let _ = std::fs::remove_file(dir.join(&old_rel));
        }
    }
    write_indexes(conn, dir)?;
    Ok((id, rel))
}

fn file_of(conn: &Connection, id: &str) -> Result<Option<String>> {
    Ok(conn
        .query_row(
            "SELECT json_extract(metadata, '$.memory_file') FROM fragments WHERE id = ?1",
            [id],
            |r| r.get::<_, Option<String>>(0),
        )
        .optional()?
        .flatten())
}

/// Insert or update the row for a parsed file. Returns true if anything changed.
fn upsert(
    conn: &Connection,
    f: &MemoryFile,
    rel: &str,
    file_hash: &str,
    tool: Option<&str>,
    session: Option<&str>,
) -> Result<bool> {
    let id =
        f.id.as_deref()
            .ok_or_else(|| Error::Invalid("memory file has no id".into()))?;
    let kind = f.kind.clone().unwrap_or_else(|| "fact".into());
    let scope_handle = f
        .scope
        .clone()
        .unwrap_or_else(|| scope_from_path(Path::new(rel)));
    let scope_id = scope::ensure(conn, &scope_handle)?;
    let existing: Option<(Option<String>, i64, Option<String>)> = conn
        .query_row(
            "SELECT json_extract(metadata, '$.memory_hash'), is_stale, stale_reason
             FROM fragments WHERE id = ?1",
            [id],
            |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
        )
        .optional()?;
    let meta = json!({ "memory_file": rel, "memory_hash": file_hash });
    match existing {
        None => {
            let (_, owner) = scope::ensure_personal(conn)?;
            let mut nf = NewFragment::new(&kind, &f.body, &scope_id, &owner);
            nf.id = Some(id.to_string());
            nf.valid_until = f.valid_until.clone();
            nf.about = f.about.clone();
            nf.tags = f.tags.clone();
            nf.metadata = meta;
            nf.created_by_tool = tool.map(str::to_string);
            nf.session_id = session.map(str::to_string);
            fragments::insert(conn, &nf)?;
        }
        Some((old_hash, stale, reason)) => {
            let revived = stale == 1 && reason.as_deref() == Some(DELETED);
            if old_hash.as_deref() == Some(file_hash) && !revived {
                return Ok(false);
            }
            fragments::update(conn, id, &kind, &f.body, f.valid_until.as_deref())?;
            conn.execute(
                "UPDATE fragments SET scope_id = ?2, tags = ?3, files_open_at_creation = ?4,
                   metadata = json_patch(metadata, ?5),
                   is_stale = CASE WHEN stale_reason = ?6 THEN 0 ELSE is_stale END,
                   stale_reason = CASE WHEN stale_reason = ?6 THEN NULL ELSE stale_reason END
                 WHERE id = ?1",
                params![
                    id,
                    scope_id,
                    serde_json::to_string(&f.tags)?,
                    serde_json::to_string(&f.about)?,
                    meta.to_string(),
                    DELETED
                ],
            )?;
        }
    }
    if let Some(old) = &f.supersedes {
        if old != id {
            conn.execute(
                "UPDATE fragments SET superseded_by_fragment_id = ?2 WHERE id = ?1",
                params![old, id],
            )?;
            conn.execute(
                "UPDATE fragments SET supersedes_fragment_id = ?2 WHERE id = ?1",
                params![id, old],
            )?;
        }
    }
    Ok(true)
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct SyncReport {
    pub files: usize,
    pub changed: usize,
    /// Files that had no id and were given one.
    pub assigned_ids: usize,
    /// Rows whose file is gone, now marked stale.
    pub removed: usize,
    pub errors: Vec<String>,
}

fn walk(dir: &Path, root: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Ok(());
    };
    for e in entries {
        let e = e?;
        let name = e.file_name();
        let name = name.to_string_lossy();
        if name.starts_with('.') {
            continue;
        }
        let path = e.path();
        if e.file_type()?.is_dir() {
            walk(&path, root, out)?;
        } else if name.ends_with(".md") && name != INDEX && name != ROOT {
            out.push(path.strip_prefix(root).unwrap_or(&path).to_path_buf());
        }
    }
    Ok(())
}

/// Bring the database in line with the files under `dir`, then regenerate
/// the indexes. Cheap when nothing changed: one hash per file.
pub fn sync(conn: &Connection, dir: &Path) -> Result<SyncReport> {
    let mut report = SyncReport::default();
    let mut files = Vec::new();
    walk(dir, dir, &mut files)?;
    files.sort();
    let mut seen = HashSet::new();
    for rel in files {
        let path = dir.join(&rel);
        let rel_s = rel_string(&rel);
        let text = match std::fs::read_to_string(&path) {
            Ok(t) => t,
            Err(e) => {
                report.errors.push(format!("{rel_s}: {e}"));
                continue;
            }
        };
        let mut f = parse(&text);
        if f.body.is_empty() {
            continue;
        }
        if let Some(k) = &f.kind {
            if !KINDS.contains(&k.as_str()) {
                report.errors.push(format!("{rel_s}: unknown type `{k}`"));
                continue;
            }
        }
        let mut text = text;
        if f.id.is_none() || f.id.as_ref().is_some_and(|i| seen.contains(i)) {
            // Hand-written file, or a copy of another one: give it an id.
            let id = scope::new_id();
            text = insert_id(&text, &id);
            write_atomic(&path, &text)?;
            f.id = Some(id);
            report.assigned_ids += 1;
        }
        seen.insert(f.id.clone().unwrap_or_default());
        report.files += 1;
        match upsert(conn, &f, &rel_s, &hash(&text), None, None) {
            Ok(true) => report.changed += 1,
            Ok(false) => {}
            Err(e) => report.errors.push(format!("{rel_s}: {e}")),
        }
    }

    let tracked: Vec<String> = {
        let mut stmt = conn.prepare(
            "SELECT id FROM fragments
             WHERE json_extract(metadata, '$.memory_file') IS NOT NULL AND is_stale = 0",
        )?;
        stmt.query_map([], |r| r.get(0))?
            .collect::<rusqlite::Result<_>>()?
    };
    for id in tracked.into_iter().filter(|id| !seen.contains(id)) {
        fragments::mark_stale(conn, &id, DELETED)?;
        report.removed += 1;
    }
    write_indexes(conn, dir)?;
    Ok(report)
}

/// Add `id:` to a file's front matter, creating front matter if it has none.
fn insert_id(text: &str, id: &str) -> String {
    let t = text.strip_prefix('\u{feff}').unwrap_or(text);
    let (front, _) = split_front(t);
    if !front.is_empty() || t.starts_with("---\n---") {
        let rest = t.split_once('\n').map(|(_, r)| r).unwrap_or("");
        format!("---\nid: {id}\n{rest}")
    } else {
        format!("---\nid: {id}\n---\n{t}")
    }
}

/// File name, type, title, valid until.
type IndexLine = (String, String, String, Option<String>);

/// Regenerate every `INDEX.md` and the root `MEMORY.md` from live facts.
pub fn write_indexes(conn: &Connection, dir: &Path) -> Result<()> {
    let mut stmt = conn.prepare(&format!(
        "SELECT json_extract(metadata, '$.memory_file'), type, content, expires_at
         FROM fragments
         WHERE json_extract(metadata, '$.memory_file') IS NOT NULL AND {LIVE}"
    ))?;
    let rows: Vec<(String, String, String, Option<String>)> = stmt
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))?
        .collect::<rusqlite::Result<_>>()?;

    let mut by_dir: BTreeMap<String, Vec<IndexLine>> = BTreeMap::new();
    for (rel, kind, content, until) in rows {
        let (folder, name) = rel.rsplit_once('/').unwrap_or(("", rel.as_str()));
        by_dir.entry(folder.to_string()).or_default().push((
            name.to_string(),
            kind,
            title(&content),
            until,
        ));
    }

    // Drop indexes for folders that no longer hold live facts.
    let mut old = Vec::new();
    collect_indexes(dir, dir, &mut old);
    for rel in old {
        let folder = rel.rsplit_once('/').map(|(f, _)| f).unwrap_or("");
        if !by_dir.contains_key(folder) {
            let _ = std::fs::remove_file(dir.join(&rel));
        }
    }

    let mut root = String::from(
        "# Memory\n\nOne fact per file. Read a folder's INDEX.md, then only the files you need.\n\n",
    );
    for (folder, mut facts) in by_dir {
        facts.sort_by(|a, b| (&a.1, &a.2).cmp(&(&b.1, &b.2)));
        let mut idx = format!(
            "# {}\n\n",
            if folder.is_empty() { "memory" } else { &folder }
        );
        let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
        for (name, kind, t, until) in &facts {
            *counts.entry(kind).or_default() += 1;
            let until = until
                .as_deref()
                .map(|u| format!(" · until {u}"))
                .unwrap_or_default();
            idx.push_str(&format!("- [{t}]({name}) · {kind}{until}\n"));
        }
        let index_rel = if folder.is_empty() {
            INDEX.to_string()
        } else {
            format!("{folder}/{INDEX}")
        };
        write_if_changed(&dir.join(&index_rel), &idx)?;
        let summary: Vec<String> = counts.iter().map(|(k, n)| format!("{n} {k}")).collect();
        root.push_str(&format!(
            "- [{}]({index_rel}): {}\n",
            if folder.is_empty() { "." } else { &folder },
            summary.join(", ")
        ));
    }
    write_if_changed(&dir.join(ROOT), &root)?;
    Ok(())
}

fn collect_indexes(dir: &Path, root: &Path, out: &mut Vec<String>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for e in entries.flatten() {
        let name = e.file_name().to_string_lossy().to_string();
        if name.starts_with('.') {
            continue;
        }
        let p = e.path();
        if p.is_dir() {
            collect_indexes(&p, root, out);
        } else if name == INDEX {
            out.push(rel_string(p.strip_prefix(root).unwrap_or(&p)));
        }
    }
}

/// Skip unchanged writes so file watchers and sync tools stay quiet.
fn write_if_changed(path: &Path, text: &str) -> Result<()> {
    if std::fs::read_to_string(path).ok().as_deref() == Some(text) {
        return Ok(());
    }
    write_atomic(path, text)
}
