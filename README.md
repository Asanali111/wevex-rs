# wevex

Local context bus for AI coding agents. One CLI, one background daemon, the same code on macOS and Windows.

This is the Rust rewrite that replaces the Python ([wevex](https://github.com/Asanali111/wevex), v0.2.2) and Swift versions. **Work in progress, not ready for use yet.**

## Targets

| Platform | Target | Status |
|---|---|---|
| macOS, Apple Silicon | `aarch64-apple-darwin` | primary |
| macOS, Intel | `x86_64-apple-darwin` | shipped in a universal binary |
| Windows | `x86_64-pc-windows-msvc` | supported |

## Layout

```
crates/core      storage, migrations, scopes, entities, hybrid recall
crates/embed     local embeddings (bge-small via candle)
crates/mcp       MCP server (recall, remember, get, project_briefing), 127.0.0.1:8765/mcp or stdio
crates/watchers  file, git and transcript watchers
crates/service   launchd (macOS) / Scheduled Task (Windows)
bins/wevex       the CLI
bins/wevexd      the daemon, started by `wevex up`
```

## Build

```
cargo build --release
```

## Use

```
wevex up                  # start the daemon (MCP on 127.0.0.1:8765/mcp)
wevex status | doctor     # what it holds | check DB, model, memory folder, port, hooks
wevex note "fact" -t decision
wevex recall "query"      # this folder's project; --all for every scope
wevex briefing
wevex hooks               # settings.json block for the Claude Code hooks
wevex service install     # start at login (launchd / Task Scheduler)
```

`WEVEX_ADDR` moves the daemon off 8765, e.g. to run beside the Swift bridge.

## MCP

`wevexd` serves MCP on `http://127.0.0.1:8765/mcp`; `wevexd --stdio` serves one
client on stdin/stdout. Both hold the daemon lock, so run one at a time.

Recall latency on a copy of a real database, model warm:

```
cargo run --release -p wevexd --example bench -- ~/.config/wevex/wevex.db
```

## License

Apache-2.0
