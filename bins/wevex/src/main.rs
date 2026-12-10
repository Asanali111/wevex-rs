//! The `wevex` CLI. Talks to the daemon over its local JSON API; only
//! `doctor` reads the database file itself, read-only.

mod client;
mod doctor;

use std::io::Read;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use clap::{Parser, Subcommand};
use serde_json::{Value, json};
use wevex_core::{paths, scope};

use client::Client;

/// Wevex: local memory for AI coding agents.
#[derive(Parser)]
#[command(name = "wevex", version = wevex_core::VERSION, about)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Start the daemon in the background.
    Up,
    /// Stop the daemon.
    Down,
    /// Stop, then start the daemon.
    Restart,
    /// Is the daemon running, and what does it hold.
    Status,
    /// Check the database, model, memory folder, port and hooks.
    Doctor,
    /// Remember a fact.
    Note {
        /// The fact; the first line is its title.
        #[arg(required = true)]
        text: Vec<String>,
        /// Project name or scope handle [default: this folder's project].
        #[arg(long, short)]
        scope: Option<String>,
        /// fact, decision, preference, requirement, procedure, state, observation.
        #[arg(long = "type", short = 't', default_value = "fact")]
        kind: String,
    },
    /// Search memory.
    Recall {
        #[arg(required = true)]
        query: Vec<String>,
        /// Project name or scope handle [default: this folder's project].
        #[arg(long, short)]
        scope: Option<String>,
        /// Search every scope.
        #[arg(long, conflicts_with = "scope")]
        all: bool,
        /// Max results.
        #[arg(short, default_value_t = 5)]
        k: usize,
        /// Full text instead of handles.
        #[arg(long)]
        full: bool,
    },
    /// The project briefing an agent gets at session start.
    Briefing {
        /// Project name or scope handle [default: this folder's project].
        #[arg(long, short)]
        scope: Option<String>,
    },
    /// Run a Claude Code hook (reads the hook's JSON on stdin). Never fails.
    Hook {
        /// session-start, user-prompt-submit, stop or post-tool-use.
        event: String,
    },
    /// Print the Claude Code settings that install the hooks.
    Hooks,
    /// Run the daemon at login (launchd on macOS, Task Scheduler on Windows).
    Service {
        #[command(subcommand)]
        action: ServiceAction,
    },
}

#[derive(Subcommand)]
enum ServiceAction {
    Install,
    Uninstall,
    Status,
}

type Res<T = ()> = Result<T, Box<dyn std::error::Error>>;

fn main() {
    let cli = Cli::parse();
    if let Cmd::Hook { event } = &cli.cmd {
        hook(event);
        return;
    }
    if let Err(e) = run(cli.cmd) {
        eprintln!("wevex: {e}");
        std::process::exit(1);
    }
}

fn run(cmd: Cmd) -> Res {
    let client = Client::new(&paths::daemon_addr(), Duration::from_secs(30));
    match cmd {
        Cmd::Up => up(&client),
        Cmd::Down => down(&client),
        Cmd::Restart => {
            down(&client)?;
            up(&client)
        }
        Cmd::Status => status(&client),
        Cmd::Doctor => doctor::run(&client),
        Cmd::Note { text, scope, kind } => {
            let r = client.post(
                "/v1/remember",
                &json!({ "content": text.join(" "), "scope": scope.unwrap_or_else(here), "type": kind }),
            )?;
            println!("{}", r["text"].as_str().unwrap_or_default());
            Ok(())
        }
        Cmd::Recall {
            query,
            scope,
            all,
            k,
            full,
        } => {
            let scope = if all {
                None
            } else {
                Some(scope.unwrap_or_else(here))
            };
            let r = client.post(
                "/v1/recall",
                &json!({ "query": query.join(" "), "scope": scope, "k": k, "full": full }),
            )?;
            println!("{}", r["text"].as_str().unwrap_or_default());
            Ok(())
        }
        Cmd::Briefing { scope } => {
            let r = client.post(
                "/v1/briefing",
                &json!({ "scope": scope.unwrap_or_else(here) }),
            )?;
            println!("{}", r["text"].as_str().unwrap_or_default());
            Ok(())
        }
        Cmd::Hook { .. } => unreachable!("handled in main"),
        Cmd::Hooks => {
            println!("{}", hooks_settings());
            Ok(())
        }
        Cmd::Service { action } => service(action),
    }
}

/// The project of the current folder.
fn here() -> String {
    let cwd = std::env::current_dir().unwrap_or_default();
    scope::project_handle(&cwd, paths::home().ok().as_deref())
}

fn daemon_path() -> Res<PathBuf> {
    let exe = std::env::current_exe()?;
    let name = if cfg!(windows) {
        "wevexd.exe"
    } else {
        "wevexd"
    };
    let path = exe.with_file_name(name);
    if path.exists() {
        Ok(path)
    } else {
        Err(format!("{} not found next to wevex", path.display()).into())
    }
}

fn wait_until(timeout: Duration, mut f: impl FnMut() -> bool) -> bool {
    let start = Instant::now();
    while start.elapsed() < timeout {
        if f() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(150));
    }
    false
}

fn up(client: &Client) -> Res {
    if let Ok(h) = client.health() {
        println!("wevex is already running (pid {})", h["pid"]);
        return Ok(());
    }
    if client.port_open() {
        return Err(format!(
            "{} is taken by another program (the Swift bridge?). Stop it, or set WEVEX_ADDR",
            client.addr()
        )
        .into());
    }
    let logs = paths::logs_dir()?;
    std::fs::create_dir_all(&logs)?;
    let log = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(logs.join("wevexd.log"))?;
    let mut cmd = Command::new(daemon_path()?);
    cmd.stdin(Stdio::null())
        .stdout(log.try_clone()?)
        .stderr(log);
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        // Own process group: Ctrl-C in this terminal doesn't reach it.
        cmd.process_group(0);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const DETACHED_PROCESS: u32 = 0x0000_0008;
        const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
        cmd.creation_flags(DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP);
    }
    let mut child = cmd.spawn()?;
    let ok = wait_until(Duration::from_secs(15), || {
        client.health().is_ok() || matches!(child.try_wait(), Ok(Some(_)))
    });
    if ok && client.health().is_ok() {
        println!("wevex is running on http://{}/mcp", client.addr());
        Ok(())
    } else {
        Err(format!(
            "wevexd did not start; see {}",
            logs.join("wevexd.log").display()
        )
        .into())
    }
}

fn down(client: &Client) -> Res {
    if client.health().is_err() {
        println!("wevex is not running");
        return Ok(());
    }
    client.post("/v1/shutdown", &json!({}))?;
    if wait_until(Duration::from_secs(10), || client.health().is_err()) {
        println!("wevex stopped");
        Ok(())
    } else {
        Err("wevexd did not stop within 10 s".into())
    }
}

fn status(client: &Client) -> Res {
    let h = match client.health() {
        Ok(h) => h,
        Err(_) => {
            println!("wevex is not running");
            if client.port_open() {
                println!("{} is taken by another program", client.addr());
            }
            return Ok(());
        }
    };
    let f = &h["fragments"];
    let r = &h["recall_7d"];
    println!(
        "wevex {} running, pid {}",
        h["version"].as_str().unwrap_or("?"),
        h["pid"]
    );
    println!("mcp        http://{}/mcp", client.addr());
    println!("database   {}", h["db"].as_str().unwrap_or("?"));
    println!("memory     {}", h["memory_dir"].as_str().unwrap_or("?"));
    println!(
        "fragments  {} live, {} embedded, {} total",
        f["live"], f["embedded"], f["total"]
    );
    let fmt = |v: &Value| v.as_f64().map_or("-".to_string(), |x| format!("{x:.1}"));
    println!(
        "recall 7d  {} recalls, {} results, {} used, {} tokens/used, p95 {} ms",
        r["recalls"],
        r["returned"],
        r["used"],
        fmt(&r["tokens_per_used"]),
        fmt(&r["p95_ms"])
    );
    Ok(())
}

/// Run a hook. Whatever happens, exit 0 and never print anything but the
/// hook output, so a broken daemon can never block the user's prompt.
fn hook(event: &str) {
    let mut input = String::new();
    let _ = std::io::stdin().read_to_string(&mut input);
    let client = Client::new(&paths::daemon_addr(), Duration::from_secs(3));
    let body: Value = serde_json::from_str(&input).unwrap_or(json!({}));
    match client.post(&format!("/v1/hook/{event}"), &body) {
        Ok(r) => {
            if let Some(ctx) = r["context"].as_str().filter(|c| !c.is_empty()) {
                let name = match event {
                    "session-start" => "SessionStart",
                    "user-prompt-submit" => "UserPromptSubmit",
                    _ => return,
                };
                println!(
                    "{}",
                    json!({ "hookSpecificOutput": { "hookEventName": name, "additionalContext": ctx } })
                );
            }
        }
        Err(e) => log_hook_error(event, &e.to_string()),
    }
}

fn log_hook_error(event: &str, msg: &str) {
    use std::io::Write;
    let Ok(dir) = paths::logs_dir() else { return };
    let _ = std::fs::create_dir_all(&dir);
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(dir.join("hooks.log"))
    {
        let secs = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let _ = writeln!(f, "{secs} {event}: {msg}");
    }
}

/// `hooks` block for `~/.claude/settings.json`.
fn hooks_settings() -> String {
    let exe = std::env::current_exe()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|_| "wevex".into());
    let entry = |event: &str, matcher: Option<&str>| {
        let mut e = json!({ "hooks": [{ "type": "command", "command": format!("\"{exe}\" hook {event}"), "timeout": 5 }] });
        if let Some(m) = matcher {
            e["matcher"] = json!(m);
        }
        json!([e])
    };
    serde_json::to_string_pretty(&json!({
        "hooks": {
            "SessionStart": entry("session-start", None),
            "UserPromptSubmit": entry("user-prompt-submit", None),
            "Stop": entry("stop", None),
            "PostToolUse": entry("post-tool-use", Some("Bash")),
        }
    }))
    .unwrap_or_default()
}

fn service(action: ServiceAction) -> Res {
    match action {
        ServiceAction::Install => {
            let log = paths::logs_dir()?.join("wevexd.log");
            wevex_service::install(&daemon_path()?, &log)?;
            println!("installed; wevexd now starts at login");
        }
        ServiceAction::Uninstall => {
            wevex_service::uninstall()?;
            println!("uninstalled");
        }
        ServiceAction::Status => match wevex_service::status()? {
            wevex_service::Status::NotInstalled => println!("not installed"),
            wevex_service::Status::Installed { running } => println!(
                "installed, {}",
                if running { "running" } else { "not running" }
            ),
        },
    }
    Ok(())
}
