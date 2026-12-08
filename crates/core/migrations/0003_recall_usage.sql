-- 0003: learn from recall. Each recall already logs its query and the
-- fragments it returned (recall_events / recall_links). Migration code adds
-- the columns the efficiency metrics need first (see RECALL_USAGE_COLUMNS
-- in migrations.rs): recall_links.rank and .used_at (did the agent use it),
-- recall_events.client, .tokens and .latency_ms. All nullable, so Python
-- v0.2.2 and the Swift bridge keep working.

CREATE INDEX IF NOT EXISTS idx_recall_links_used ON recall_links(used_at) WHERE used_at IS NOT NULL;
