# Swift bridge parity

The Swift build (`~/Documents/wevex-swift`) runs on the Mac until this Rust
core can replace it. Both read the same database. This file lists the Swift
behaviour Rust has to match, and is updated whenever the Swift bridge changes.

## Scopes

| Rule | Swift source | Rust |
|---|---|---|
| A session's project is the nearest ancestor of its working directory holding `.git`, below the home folder: handle `project:<slug of folder name>` | `Hooks.swift` `ScopeResolver.projectHandle` | `scope.rs` |
| The home folder is never a project, even when it is a git repo. Anything outside a repo resolves to `project:general` (added 2026-11-19; the live DB's old `project:ameliomar` scope was renamed to it) | same | `scope.rs` |
| Slug: lowercase, characters outside `a-z0-9._-` become `-`, trimmed; empty becomes `default` | `ScopeResolver.slug` | `scope.rs` |
| Unknown `project:` scopes are created on demand under `scope:personal` | `Storage.ensureProjectScope` | `scope.rs` |
| Recall with no scope searches every scope | `RecallEngine` | `recall::recall(scopes = None)`; with a scope, Rust also searches its ancestors (`scope::with_ancestors`) so personal preferences show up in project recall. Differs from Swift on purpose |

## Hooks (`wevex hook <event>`, Claude Code)

| Event | Behaviour | Rust |
|---|---|---|
| `session-start` | Briefing for the project: last sessions (`conversation` fragments, 30 days, up to 4) and recent non-conversation fragments (up to 6) | `hooks.rs`: the two-part project briefing |
| `user-prompt-submit` | Appends `U: <prompt>` (≤240 chars) to the session digest `session:<id>`; skips `/` commands and `<`-prefixed harness text; injects up to 3 relevant memories once per session | `hooks.rs`: also skips this session's own digest; nothing injected below the relevance cutoffs |
| `stop` | Appends `A: <closing message>` (≤500 chars), replacing a previous `A:` line from the same turn | `hooks.rs`: `last_assistant_message`, else the transcript's last assistant text |
| `post-tool-use` | A `git commit` in a repo becomes a `state` fragment: `Commit <short> in <project>: <subject>` | `hooks.rs`: id `commit:<full sha>` |
| Digest | One `conversation` fragment per session, header `Session <date> in <project>`, last 20 lines kept | `hooks.rs`: id `session:<id>` |
| Errors | Never fail the hook; log to `~/.config/wevex/logs/hooks.log` | `wevex hook`: exits 0 always; errors to `<state dir>/logs/hooks.log` |
| Testing | `WEVEX_DB` overrides the database path | `wevexd` (`WEVEX_DB`); also `WEVEX_ADDR`, `WEVEX_HOME`, `WEVEX_MEMORY_DIR`, `WEVEX_MODEL_CACHE` |

## MCP tools

Rust serves these on `127.0.0.1:8765/mcp` (streamable HTTP, same address as
Swift) and on stdio (`wevexd --stdio`). Scope arguments take a handle
(`project:x`) or a bare project name (`x`); `personal` means `scope:personal`.

| Tool | Rust |
|---|---|
| `recall(query, scope?)` | `crates/mcp`: also `k?`, `full?`. Returns handle lines (~15 tokens each) instead of full text unless `full` |
| `remember(content, scope, type?)` | `crates/mcp`: also `valid_until?`, `about?`, `replaces?`. Writes a memory file, then the row; embeds in the background |
| `project_briefing(scope)` | `crates/mcp` + `briefing.rs`: two blocks, a stable one (rules + project facts, ≤800 tokens, oldest first, no clock-dependent text) and a volatile one (recent sessions and changes, ≤250 tokens). Differs from Swift on purpose so prompt caches hit |
| — | `get(handle)`: full text of one fact; counts as use of the recall that returned it. New in Rust |

## CLI

`up`, `down`, `restart`, `status`, `doctor`, `note`, `recall`, `briefing`
(`connect` is a stub in Swift too). Rust: `bins/wevex`, talking to the
daemon's local JSON API (`/health`, `/v1/*`, loopback `Host`, no `Origin`,
`x-wevex: 1` required). Also `hook <event>`, `hooks` (prints the
`settings.json` block) and `service install|uninstall|status` (launchd label
`dev.wevex.wevexd`, Windows task `wevexd`; separate from the Swift agent).

## Planned, not in Swift yet

- `/wlog`: the agent writes a conversation summary and passes it to a
  `log_conversation` MCP tool, which saves it in the Obsidian vault (found via
  Obsidian's `obsidian.json`) and indexes it. Design: vault note
  `20 Projects/Wevex/01_Vision.md`.

## Decided, not in Swift yet

- **Memory files (2026-11-20).** Memory chosen on purpose (decisions,
  preferences, `remember` facts, `/wlog` logs) lives as markdown files, one
  fact per file, in `user/`, `feedback/`, `projects/<name>/`, `reference/`
  with generated `INDEX.md` files and a root `MEMORY.md`. The files are the
  truth; the database indexes them. Automatic capture (session digests,
  commits) stays database-only. Location is the `memory_dir` setting;
  default `<Obsidian vault>/Wevex/Memory/` (vault from `obsidian.json`),
  fallback `~/wevex-memory`. Swift draft: `Sources/WevexCore/Memory/MemoryFiles.swift`
  (uncommitted, does not compile). Rust: `memory.rs` (`remember`, `sync`,
  generated indexes); `WEVEX_MEMORY_DIR` overrides the location.
