//! Tune the recall relevance cutoffs on a *copy* of a real database with
//! the real model. Prints, per query, the best cosine and BM25 scores, then
//! for a grid of cutoffs how many related queries keep a result and how many
//! unrelated ones wrongly return something.
//!
//!     cargo run --release -p wevexd --example tune -- [db] [related query]...
//!
//! Related queries default to past queries in `recall_events`. Unrelated
//! queries are a fixed list of topics a coding memory should know nothing
//! about.

use std::path::PathBuf;
use std::sync::Arc;

use rusqlite::{Connection, OpenFlags};
use wevex_core::embedding::{VectorIndex, embed_pending, model_key};
use wevex_core::recall::{Cutoffs, PER_LEG, RRF_K, cut_keyword, cut_meaning, keyword, rrf};
use wevex_core::storage::{Store, backup};
use wevex_embed::{BgeSmall, Embedder};

const UNRELATED: &[&str] = &[
    "zebra accordion recipe",
    "best pizza dough hydration",
    "how tall is mount kilimanjaro",
    "knitting a scarf for beginners",
    "medieval french poetry",
    "tax rules for selling a house in portugal",
    "how to train a parrot to talk",
    "symptoms of a sprained ankle",
    "who won the 1998 world cup",
    "watercolor landscape techniques",
    "orbital period of jupiter moons",
    "vegan chocolate cake without eggs",
    "how do tides work",
    "best hiking boots for winter",
    "history of the byzantine empire",
    "jazz piano chord voicings",
    "how to grow tomatoes on a balcony",
    "ballet terminology glossary",
    "wine pairing with salmon",
    "surfing in bali in july",
];

struct Scores {
    query: String,
    related: bool,
    meaning: Vec<(String, f32)>,
    keyword: Vec<(String, f64)>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let src = args
        .next()
        .map(PathBuf::from)
        .unwrap_or(wevex_core::paths::db_path()?);
    let mut related: Vec<String> = args.collect();

    let work = tempfile::tempdir()?;
    let source = Connection::open_with_flags(&src, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
    if related.is_empty() {
        related = source
            .prepare("SELECT DISTINCT query FROM recall_events ORDER BY created_at DESC LIMIT 200")
            .and_then(|mut s| s.query_map([], |r| r.get(0))?.collect())
            .unwrap_or_default();
    }
    let copy = backup::snapshot(&source, work.path(), "tune")?;
    drop(source);
    let db = work.path().join("wevex.db");
    std::fs::rename(&copy, &db)?;
    let store = Store::open(&db)?;

    let models = std::env::var_os("WEVEX_MODEL_CACHE")
        .map(PathBuf::from)
        .unwrap_or(wevex_core::paths::state_dir()?.join("models"));
    let model = Arc::new(BgeSmall::load(&models)?);
    embed_pending(&store, model.as_ref())?;
    let index = store.read(|c| VectorIndex::load(c, &model_key(model.as_ref()), model.dim()))?;

    let mut all = Vec::new();
    for (q, rel) in related
        .iter()
        .map(|q| (q.as_str(), true))
        .chain(UNRELATED.iter().map(|q| (*q, false)))
    {
        let v = model.embed_query(q)?;
        let meaning = index.search(&v, PER_LEG, None);
        let kw = store.read(|c| keyword(c, q, None, PER_LEG))?;
        all.push(Scores {
            query: q.to_string(),
            related: rel,
            meaning,
            keyword: kw,
        });
    }

    println!(
        "{:<8} {:>6} {:>6} {:>8} {:>4}  query",
        "kind", "cos1", "cos5", "bm25_1", "kw#"
    );
    for s in &all {
        println!(
            "{:<8} {:>6.3} {:>6.3} {:>8.2} {:>4}  {}",
            if s.related { "related" } else { "unrel" },
            s.meaning.first().map_or(0.0, |m| m.1),
            s.meaning.get(4).map_or(0.0, |m| m.1),
            s.keyword.first().map_or(0.0, |k| k.1),
            s.keyword.len(),
            s.query
        );
    }

    let n_rel = all.iter().filter(|s| s.related).count();
    let n_un = all.len() - n_rel;
    println!(
        "\nfloor  drop  kwr  kwf  related_kept/{n_rel}  avg_results  unrelated_nonempty/{n_un}  avg_results"
    );
    for floor in [
        0.50f32, 0.55, 0.58, 0.60, 0.62, 0.64, 0.66, 0.68, 0.70, 0.72, 0.75,
    ] {
        for drop in [0.05f32, 0.08, 0.10, 0.15, f32::INFINITY] {
            for (kwr, kwf) in [
                (0.0f64, 0.0f64),
                (0.25, 0.0),
                (0.5, 0.0),
                (0.25, 2.0),
                (0.25, 4.0),
                (0.25, 6.0),
            ] {
                let c = Cutoffs {
                    min_similarity: floor,
                    max_drop: drop,
                    keyword_ratio: kwr,
                    min_bm25: kwf,
                };
                let (mut rk, mut rn, mut un, mut unn) = (0, 0, 0, 0);
                for s in &all {
                    let m = cut_meaning(s.meaning.clone(), c);
                    let k = cut_keyword(s.keyword.clone(), c);
                    let n = rrf(&[k, m], RRF_K).len().min(5);
                    if s.related {
                        rk += usize::from(n > 0);
                        rn += n;
                    } else {
                        un += usize::from(n > 0);
                        unn += n;
                    }
                }
                println!(
                    "{floor:.2}  {drop:>4.2}  {kwr:.2}  {kwf:.0}  {rk:>3}  {:>5.1}  {un:>3}  {:>5.1}",
                    rn as f64 / n_rel.max(1) as f64,
                    unn as f64 / n_un.max(1) as f64
                );
            }
        }
    }
    Ok(())
}
