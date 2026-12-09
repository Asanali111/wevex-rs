use rusqlite::Connection;
use wevex_core::recall::{self, Hit};
use wevex_core::scope;
use wevex_core::storage::fragments::{self, NewFragment, Written};
use wevex_core::storage::migrations;

fn setup() -> (Connection, String, String) {
    let mut c = Connection::open_in_memory().unwrap();
    migrations::migrate(&mut c).unwrap();
    let s = scope::ensure(&c, "project:app").unwrap();
    let (_, owner) = scope::ensure_personal(&c).unwrap();
    (c, s, owner)
}

fn live_ids(c: &Connection) -> Vec<String> {
    let mut stmt = c
        .prepare(&format!(
            "SELECT id FROM fragments WHERE {} ORDER BY content",
            fragments::LIVE
        ))
        .unwrap();
    stmt.query_map([], |r| r.get(0))
        .unwrap()
        .map(Result::unwrap)
        .collect()
}

#[test]
fn insert_validates_and_scores() {
    let (c, s, o) = setup();
    let w = fragments::insert(&c, &NewFragment::new("decision", "Use SQLite.", &s, &o)).unwrap();
    let f = fragments::get(&c, w.id()).unwrap().unwrap();
    assert_eq!(f.kind, "decision");
    assert!(f.value > 0.5, "explicit decisions start high: {}", f.value);

    assert!(fragments::insert(&c, &NewFragment::new("gossip", "x", &s, &o)).is_err());
    assert!(fragments::insert(&c, &NewFragment::new("fact", " \n", &s, &o)).is_err());
    let mut bad = NewFragment::new("fact", "x", &s, &o);
    bad.valid_until = Some("tomorrow-ish".into());
    assert!(fragments::insert(&c, &bad).is_err());
}

#[test]
fn dedupe_key_updates_in_place() {
    let (c, s, o) = setup();
    let mut f = NewFragment::new("state", "Build is red.", &s, &o);
    f.dedupe_key = Some("ci-status".into());
    let first = fragments::insert(&c, &f).unwrap();
    assert!(matches!(first, Written::Inserted(_)));
    assert!(matches!(
        fragments::insert(&c, &f).unwrap(),
        Written::Unchanged(_)
    ));
    f.content = "Build is green.".into();
    let again = fragments::insert(&c, &f).unwrap();
    assert_eq!(again, Written::Updated(first.id().to_string()));
    let row = fragments::get(&c, first.id()).unwrap().unwrap();
    assert_eq!(row.content, "Build is green.");
    assert_eq!(live_ids(&c).len(), 1);
}

#[test]
fn supersede_and_stale_drop_out_of_recall() {
    let (c, s, o) = setup();
    let old = fragments::insert(&c, &NewFragment::new("fact", "API v1", &s, &o)).unwrap();
    let new =
        fragments::supersede(&c, old.id(), &NewFragment::new("fact", "API v2", &s, &o)).unwrap();
    assert_eq!(live_ids(&c), vec![new.clone()]);
    let row = fragments::get(&c, old.id()).unwrap().unwrap();
    assert_eq!(row.superseded_by.as_deref(), Some(new.as_str()));
    assert_eq!(
        fragments::get(&c, &new)
            .unwrap()
            .unwrap()
            .supersedes
            .as_deref(),
        Some(old.id())
    );

    fragments::mark_stale(&c, &new, "wrong").unwrap();
    assert!(live_ids(&c).is_empty());
    assert!(fragments::mark_stale(&c, "missing", "x").is_err());
    assert!(fragments::supersede(&c, "missing", &NewFragment::new("fact", "x", &s, &o)).is_err());
}

#[test]
fn handles_resolve_and_render_within_budget() {
    let (c, s, o) = setup();
    let mut hits = Vec::new();
    for i in 0..20 {
        let w = fragments::insert(
            &c,
            &NewFragment::new(
                "fact",
                &format!("Fact number {i} about the deploy pipeline\nmore detail"),
                &s,
                &o,
            ),
        )
        .unwrap();
        hits.push(Hit {
            id: w.id().to_string(),
            score: 1.0,
            by_keyword: true,
            by_meaning: false,
        });
    }
    let (text, ids) = recall::render_handles(&c, &hits, 60).unwrap();
    assert!(
        !ids.is_empty() && ids.len() < 20,
        "budget cuts the list: {}",
        ids.len()
    );
    assert!(recall::estimate_tokens(&text) <= 60);
    assert!(
        text.starts_with(&format!(
            "- {} fact · project:app · Fact number 0",
            &ids[0][..8]
        )),
        "{text}"
    );
    assert!(!text.contains("more detail"), "handles carry titles only");

    let (full, _) = recall::render_full(&c, &hits[..1], 1000).unwrap();
    assert!(full.contains("more detail"));

    let f = fragments::resolve(&c, &ids[0][..8]).unwrap().unwrap();
    assert_eq!(f.id, ids[0]);
    assert!(fragments::resolve(&c, "zz").unwrap().is_none());

    // A budget smaller than one line still returns the best hit.
    assert_eq!(recall::render_handles(&c, &hits, 1).unwrap().1.len(), 1);
}
