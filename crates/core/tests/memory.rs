use std::path::Path;

use rusqlite::Connection;
use wevex_core::memory::{self, Remember};
use wevex_core::storage::{fragments, migrations};

fn db() -> Connection {
    let mut c = Connection::open_in_memory().unwrap();
    migrations::migrate(&mut c).unwrap();
    c
}

fn live(c: &Connection, id: &str) -> bool {
    c.query_row(
        &format!("SELECT {} FROM fragments WHERE id = ?1", fragments::LIVE),
        [id],
        |r| r.get(0),
    )
    .unwrap()
}

fn read(p: &Path) -> String {
    std::fs::read_to_string(p).unwrap()
}

#[test]
fn remember_writes_a_file_then_indexes_it() {
    let c = db();
    let dir = tempfile::tempdir().unwrap();
    let mut r = Remember::new(
        "Recall merges BM25 and vector ranks with RRF, k = 60.",
        "decision",
        "project:wevex",
    );
    r.about = vec!["crates/core/src/recall.rs".into()];
    let (id, rel) = memory::remember(&c, dir.path(), &r).unwrap();

    assert!(
        rel.starts_with("projects/wevex/recall-merges-bm25"),
        "{rel}"
    );
    let text = read(&dir.path().join(&rel));
    let parsed = memory::parse(&text);
    assert_eq!(parsed.id.as_deref(), Some(id.as_str()));
    assert_eq!(parsed.kind.as_deref(), Some("decision"));
    assert_eq!(parsed.about, vec!["crates/core/src/recall.rs"]);
    assert!(live(&c, &id));

    let index = read(&dir.path().join("projects/wevex/INDEX.md"));
    assert!(index.contains("Recall merges BM25"), "{index}");
    let root = read(&dir.path().join("MEMORY.md"));
    assert!(
        root.contains("projects/wevex/INDEX.md): 1 decision"),
        "{root}"
    );

    // A second sync of unchanged files changes nothing.
    let rep = memory::sync(&c, dir.path()).unwrap();
    assert_eq!((rep.files, rep.changed, rep.removed), (1, 0, 0));

    assert!(
        memory::remember(
            &c,
            dir.path(),
            &Remember::new("x", "conversation", "scope:personal")
        )
        .is_err()
    );
    assert!(
        memory::remember(
            &c,
            dir.path(),
            &Remember::new("  ", "fact", "scope:personal")
        )
        .is_err()
    );
}

#[test]
fn sync_follows_hand_edits_deletes_and_restores() {
    let c = db();
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    std::fs::create_dir_all(d.join("projects/app")).unwrap();
    std::fs::create_dir_all(d.join("user")).unwrap();
    std::fs::create_dir_all(d.join(".obsidian")).unwrap();
    std::fs::write(d.join(".obsidian/ignored.md"), "not memory").unwrap();
    std::fs::write(d.join("projects/app/db.md"), "The app uses Postgres 16.\n").unwrap();
    std::fs::write(
        d.join("user/style.md"),
        "---\ntype: preference\ntags:\n  - style\n  - rust\n---\nPrefers small PRs.\n",
    )
    .unwrap();

    let rep = memory::sync(&c, d).unwrap();
    assert_eq!(
        (rep.files, rep.changed, rep.assigned_ids),
        (2, 2, 2),
        "{rep:?}"
    );
    let db_file = memory::parse(&read(&d.join("projects/app/db.md")));
    let id = db_file.id.clone().unwrap();
    let style = memory::parse(&read(&d.join("user/style.md")));
    assert_eq!(
        style.tags,
        vec!["style", "rust"],
        "Obsidian block list kept"
    );

    let (scope, content): (String, String) = c
        .query_row(
            "SELECT s.handle, f.content FROM fragments f JOIN scopes s ON s.id = f.scope_id WHERE f.id = ?1",
            [&id],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .unwrap();
    assert_eq!(
        (scope.as_str(), content.as_str()),
        ("project:app", "The app uses Postgres 16.")
    );

    // Edit by hand.
    let text = read(&d.join("projects/app/db.md")).replace("Postgres 16", "Postgres 17");
    std::fs::write(d.join("projects/app/db.md"), &text).unwrap();
    assert_eq!(memory::sync(&c, d).unwrap().changed, 1);
    assert_eq!(
        fragments::get(&c, &id).unwrap().unwrap().content,
        "The app uses Postgres 17."
    );

    // Delete: out of recall and out of the index. Restore: back.
    std::fs::remove_file(d.join("projects/app/db.md")).unwrap();
    assert_eq!(memory::sync(&c, d).unwrap().removed, 1);
    assert!(!live(&c, &id));
    assert!(!d.join("projects/app/INDEX.md").exists());
    std::fs::write(d.join("projects/app/db.md"), &text).unwrap();
    memory::sync(&c, d).unwrap();
    assert!(live(&c, &id));

    // A copied file gets its own id instead of fighting over one row.
    std::fs::write(d.join("projects/app/copy.md"), &text).unwrap();
    let rep = memory::sync(&c, d).unwrap();
    assert_eq!(rep.assigned_ids, 1);
}

#[test]
fn expired_and_superseded_facts_leave_recall_and_indexes() {
    let c = db();
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    let mut old = Remember::new("Deploys go out on Fridays.", "fact", "project:app");
    old.valid_until = Some("2000-01-01".into());
    let (old_id, _) = memory::remember(&c, d, &old).unwrap();
    assert!(!live(&c, &old_id), "valid_until in the past");

    let (a, a_rel) =
        memory::remember(&c, d, &Remember::new("API is v1.", "fact", "project:app")).unwrap();
    let mut b = Remember::new("API is v2.", "fact", "project:app");
    b.supersedes = Some(a.clone());
    let (b_id, _) = memory::remember(&c, d, &b).unwrap();
    assert!(!live(&c, &a));
    assert!(live(&c, &b_id));
    assert!(!d.join(&a_rel).exists(), "superseded file removed");

    let index = read(&d.join("projects/app/INDEX.md"));
    assert!(
        index.contains("API is v2.") && !index.contains("v1") && !index.contains("Fridays"),
        "{index}"
    );
    assert!(
        memory::remember(&c, d, &{
            let mut r = Remember::new("x", "fact", "project:app");
            r.valid_until = Some("someday".into());
            r
        })
        .is_err()
    );
}

#[test]
fn parse_and_render_round_trip() {
    let m = memory::MemoryFile {
        id: Some("abc".into()),
        kind: Some("fact".into()),
        scope: Some("project:x".into()),
        valid_until: Some("2027-01-01".into()),
        about: vec!["a.rs".into(), "b: c".into()],
        tags: vec![],
        supersedes: None,
        body: "Line one\n\nLine two".into(),
    };
    assert_eq!(memory::parse(&memory::render(&m)), m);
    assert_eq!(memory::parse("no front matter").body, "no front matter");
    assert_eq!(
        memory::parse("---\nid: x\nunterminated").body,
        "---\nid: x\nunterminated"
    );
    assert_eq!(memory::title("## Heading\nbody"), "Heading");
}
