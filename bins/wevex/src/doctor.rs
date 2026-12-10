//! `wevex doctor`: check everything wevex needs, without changing anything.

use std::path::Path;

use rusqlite::{Connection, OpenFlags};
use wevex_core::storage::{backup, migrations};
use wevex_core::{memory, paths};

use crate::Res;
use crate::client::Client;

struct Report {
    problems: usize,
}

impl Report {
    fn ok(&self, what: &str, detail: impl AsRef<str>) {
        println!("✓ {what:<10} {}", detail.as_ref());
    }
    fn warn(&self, what: &str, detail: impl AsRef<str>) {
        println!("! {what:<10} {}", detail.as_ref());
    }
    fn bad(&mut self, what: &str, detail: impl AsRef<str>) {
        self.problems += 1;
        println!("✗ {what:<10} {}", detail.as_ref());
    }
}

pub fn run(client: &Client) -> Res {
    let mut r = Report { problems: 0 };
    database(&mut r);
    model(&mut r);
    memory_dir(&mut r);
    daemon(&mut r, client);
    hooks(&mut r);
    match wevex_service::status() {
        Ok(wevex_service::Status::Installed { running }) => r.ok(
            "service",
            format!(
                "installed, {}",
                if running { "running" } else { "not running" }
            ),
        ),
        Ok(wevex_service::Status::NotInstalled) => {
            r.warn("service", "not installed (`wevex service install`)")
        }
        Err(e) => r.warn("service", e.to_string()),
    }
    if r.problems > 0 {
        Err(format!("{} problem(s) found", r.problems).into())
    } else {
        Ok(())
    }
}

fn database(r: &mut Report) {
    let path = match paths::effective_db() {
        Ok(p) => p,
        Err(e) => return r.bad("database", e.to_string()),
    };
    if !path.exists() {
        return r.warn(
            "database",
            format!("{} does not exist yet; wevexd creates it", path.display()),
        );
    }
    let conn = match Connection::open_with_flags(&path, OpenFlags::SQLITE_OPEN_READ_ONLY) {
        Ok(c) => c,
        Err(e) => return r.bad("database", format!("{}: {e}", path.display())),
    };
    // The full check: doctor is the one place it is worth the time.
    match backup::integrity_check(&conn) {
        Ok(p) if p.is_empty() => {}
        Ok(p) => return r.bad("database", format!("integrity check: {}", p.join("; "))),
        Err(e) => return r.bad("database", e.to_string()),
    }
    let version = migrations::user_version(&conn).unwrap_or(-1);
    let live: i64 = conn
        .query_row(
            &format!(
                "SELECT COUNT(*) FROM fragments WHERE {}",
                wevex_core::storage::fragments::LIVE
            ),
            [],
            |row| row.get(0),
        )
        .unwrap_or(0);
    let schema = if version < migrations::LATEST {
        format!(
            "schema v{version}, wevexd migrates to v{} (snapshot first)",
            migrations::LATEST
        )
    } else if version > migrations::LATEST {
        r.problems += 1;
        format!(
            "schema v{version} is newer than this build (v{})",
            migrations::LATEST
        )
    } else {
        format!("schema v{version}")
    };
    r.ok(
        "database",
        format!("{}, {schema}, {live} live fragments", path.display()),
    );
}

fn model(r: &mut Report) {
    let Ok(dir) = paths::models_dir() else {
        return r.bad("model", "no state directory");
    };
    let model = dir.join("bge-small-en-v1.5");
    let have = ["config.json", "tokenizer.json", "model.safetensors"]
        .iter()
        .all(|f| model.join(f).exists());
    if have {
        r.ok("model", model.display().to_string());
    } else {
        r.warn(
            "model",
            format!(
                "not downloaded to {}; the daemon fetches it (~134 MB) on first start. \
                 WEVEX_MODEL_CACHE points it at an existing copy",
                dir.display()
            ),
        );
    }
}

fn writable(dir: &Path) -> bool {
    let probe = dir.join(".wevex-doctor");
    let ok = std::fs::write(&probe, b"").is_ok();
    let _ = std::fs::remove_file(probe);
    ok
}

fn memory_dir(r: &mut Report) {
    let dir = match memory::default_dir() {
        Ok(d) => d,
        Err(e) => return r.bad("memory", e.to_string()),
    };
    if !dir.exists() {
        r.warn(
            "memory",
            format!(
                "{} does not exist yet; created on first remember",
                dir.display()
            ),
        );
    } else if writable(&dir) {
        let facts = walk(&dir);
        r.ok("memory", format!("{} ({facts} files)", dir.display()));
    } else {
        r.bad("memory", format!("{} is not writable", dir.display()));
    }
}

fn walk(dir: &Path) -> usize {
    std::fs::read_dir(dir)
        .map(|it| {
            it.flatten()
                .map(|e| {
                    let p = e.path();
                    if p.is_dir() {
                        walk(&p)
                    } else {
                        usize::from(p.extension().is_some_and(|x| x == "md"))
                    }
                })
                .sum()
        })
        .unwrap_or(0)
}

fn daemon(r: &mut Report, client: &Client) {
    match client.health() {
        Ok(h) => r.ok(
            "daemon",
            format!("running on {}, pid {}", client.addr(), h["pid"]),
        ),
        Err(_) if client.port_open() => r.bad(
            "daemon",
            format!(
                "{} is taken by another program (the Swift bridge?); set WEVEX_ADDR or stop it",
                client.addr()
            ),
        ),
        Err(_) => r.warn("daemon", "not running (`wevex up`)"),
    }
}

fn hooks(r: &mut Report) {
    let Ok(home) = paths::home() else { return };
    let settings = home.join(".claude").join("settings.json");
    let text = std::fs::read_to_string(&settings).unwrap_or_default();
    let events = [
        "session-start",
        "user-prompt-submit",
        "stop",
        "post-tool-use",
    ];
    let installed: Vec<&str> = events
        .iter()
        .copied()
        .filter(|e| text.contains(&format!("hook {e}")) && text.contains("wevex"))
        .collect();
    match installed.len() {
        4 => r.ok("hooks", format!("all four in {}", settings.display())),
        0 => r.warn(
            "hooks",
            "not installed; `wevex hooks` prints the settings to add",
        ),
        _ => r.warn(
            "hooks",
            format!(
                "only {} installed; `wevex hooks` prints all four",
                installed.join(", ")
            ),
        ),
    }
}
