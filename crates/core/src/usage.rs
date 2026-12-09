//! Recall bookkeeping: what each recall returned, what it cost, and which
//! results the agent went on to use. This is the data the ranking learns
//! from and the efficiency metrics are computed from.

use rusqlite::{Connection, params};

use crate::{Result, scope};

/// One recall to log.
pub struct RecallLog<'a> {
    pub query: &'a str,
    /// The scope searched, or `*` for every scope.
    pub scope_handle: &'a str,
    pub client: Option<&'a str>,
    /// Fragment ids in the order returned.
    pub returned: &'a [String],
    /// Tokens handed to the agent (estimate is fine).
    pub tokens: Option<i64>,
    pub latency_ms: Option<f64>,
}

/// Log a recall and bump `recall_hits` on every returned fragment. Returns
/// the recall id that [`mark_used`] takes.
pub fn log_recall(conn: &Connection, r: &RecallLog<'_>) -> Result<String> {
    let id = scope::new_id();
    conn.execute(
        "INSERT INTO recall_events (recall_id, query, scope_handle, client, tokens, latency_ms)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
        params![
            id,
            r.query,
            r.scope_handle,
            r.client,
            r.tokens,
            r.latency_ms
        ],
    )?;
    let mut link = conn.prepare_cached(
        "INSERT OR IGNORE INTO recall_links (recall_id, fragment_id, rank) VALUES (?1, ?2, ?3)",
    )?;
    let mut bump = conn.prepare_cached(
        "UPDATE fragments SET recall_hits = recall_hits + 1, last_recalled_at = datetime('now')
         WHERE id = ?1",
    )?;
    for (rank, fid) in r.returned.iter().enumerate() {
        link.execute(params![id, fid, rank as i64])?;
        bump.execute([fid])?;
    }
    Ok(id)
}

/// Record that the agent used `fragment_id` from recall `recall_id` (it
/// expanded the handle, cited it, or acted on it). False when that recall
/// did not return that fragment.
pub fn mark_used(conn: &Connection, recall_id: &str, fragment_id: &str) -> Result<bool> {
    Ok(conn.execute(
        "UPDATE recall_links SET used_at = COALESCE(used_at, datetime('now'))
         WHERE recall_id = ?1 AND fragment_id = ?2",
        params![recall_id, fragment_id],
    )? > 0)
}

/// Mark `fragment_id` used in the most recent recall (last 24 hours) that
/// returned it, optionally only recalls by `client`. This is how an MCP
/// `get` on a handle counts as use without the agent passing a recall id.
/// False when no such recall exists.
pub fn mark_used_latest(
    conn: &Connection,
    fragment_id: &str,
    client: Option<&str>,
) -> Result<bool> {
    Ok(conn.execute(
        "UPDATE recall_links SET used_at = COALESCE(used_at, datetime('now'))
         WHERE fragment_id = ?1 AND recall_id = (
           SELECT e.recall_id FROM recall_events e
             JOIN recall_links l USING (recall_id)
            WHERE l.fragment_id = ?1
              AND e.created_at >= datetime('now', '-1 day')
              AND (?2 IS NULL OR e.client IS ?2)
            ORDER BY e.created_at DESC, e.rowid DESC LIMIT 1)",
        params![fragment_id, client],
    )? > 0)
}

/// Efficiency over recalls in the last `days` days.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct Efficiency {
    pub recalls: i64,
    pub returned: i64,
    pub used: i64,
    /// Total tokens handed out divided by results used; `None` when nothing
    /// was used or token counts were not logged.
    pub tokens_per_used: Option<f64>,
    pub p95_latency_ms: Option<f64>,
}

pub fn efficiency(conn: &Connection, days: u32) -> Result<Efficiency> {
    let since = format!("-{days} days");
    let (recalls, tokens): (i64, Option<i64>) = conn.query_row(
        "SELECT COUNT(*), SUM(tokens) FROM recall_events WHERE created_at >= datetime('now', ?1)",
        [&since],
        |r| Ok((r.get(0)?, r.get(1)?)),
    )?;
    let (returned, used): (i64, i64) = conn.query_row(
        "SELECT COUNT(*), COALESCE(SUM(l.used_at IS NOT NULL), 0)
         FROM recall_links l JOIN recall_events e USING (recall_id)
         WHERE e.created_at >= datetime('now', ?1)",
        [&since],
        |r| Ok((r.get(0)?, r.get(1)?)),
    )?;
    let mut stmt = conn.prepare(
        "SELECT latency_ms FROM recall_events
         WHERE created_at >= datetime('now', ?1) AND latency_ms IS NOT NULL
         ORDER BY latency_ms",
    )?;
    let lat: Vec<f64> = stmt
        .query_map([&since], |r| r.get(0))?
        .collect::<rusqlite::Result<_>>()?;
    let p95 =
        (!lat.is_empty()).then(|| lat[((lat.len() as f64 * 0.95).ceil() as usize).max(1) - 1]);
    Ok(Efficiency {
        recalls,
        returned,
        used,
        tokens_per_used: match (tokens, used) {
            (Some(t), u) if u > 0 => Some(t as f64 / u as f64),
            _ => None,
        },
        p95_latency_ms: p95,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::fragments::{self, NewFragment};

    #[test]
    fn logs_recalls_marks_use_and_reports_efficiency() {
        let mut c = Connection::open_in_memory().unwrap();
        crate::storage::migrations::migrate(&mut c).unwrap();
        let s = scope::ensure(&c, "project:x").unwrap();
        let (_, owner) = scope::ensure_personal(&c).unwrap();
        let a = fragments::insert(&c, &NewFragment::new("fact", "alpha", &s, &owner))
            .unwrap()
            .id()
            .to_string();
        let b = fragments::insert(&c, &NewFragment::new("fact", "beta", &s, &owner))
            .unwrap()
            .id()
            .to_string();

        let rid = log_recall(
            &c,
            &RecallLog {
                query: "q",
                scope_handle: "project:x",
                client: Some("test"),
                returned: &[a.clone(), b.clone()],
                tokens: Some(40),
                latency_ms: Some(12.0),
            },
        )
        .unwrap();
        assert!(mark_used(&c, &rid, &b).unwrap());
        assert!(!mark_used(&c, &rid, "nope").unwrap());
        assert!(mark_used_latest(&c, &a, Some("test")).unwrap());
        assert!(!mark_used_latest(&c, &a, Some("other")).unwrap());
        // Marking twice keeps the first time and still counts once.
        assert!(mark_used_latest(&c, &a, None).unwrap());
        assert_eq!(fragments::get(&c, &a).unwrap().unwrap().recall_hits, 1);

        let e = efficiency(&c, 7).unwrap();
        assert_eq!((e.recalls, e.returned, e.used), (1, 2, 2));
        assert_eq!(e.tokens_per_used, Some(20.0));
        assert_eq!(e.p95_latency_ms, Some(12.0));
    }
}
