//! Background service install: launchd on macOS, Scheduled Task on Windows.
//!
//! The service runs `wevexd` at login and restarts it if it crashes. It
//! uses its own label (`dev.wevex.wevexd` / task `wevexd`), separate from
//! the Swift bridge's, so installing it does not touch the Swift setup;
//! the daemon lock still stops both daemons running at once.

use std::path::{Path, PathBuf};
use std::process::Command;

/// launchd label and Windows task name.
pub const LABEL: &str = "dev.wevex.wevexd";
pub const TASK: &str = "wevexd";

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error("{0}")]
    Command(String),
    #[error("background service install is only supported on macOS and Windows")]
    Unsupported,
}

pub type Result<T, E = Error> = std::result::Result<T, E>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Status {
    NotInstalled,
    /// Installed; `running` when the OS reports it running.
    Installed {
        running: bool,
    },
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// The launchd property list for `daemon`, logging to `log`.
pub fn plist(daemon: &Path, log: &Path) -> String {
    let d = xml_escape(&daemon.to_string_lossy());
    let l = xml_escape(&log.to_string_lossy());
    format!(
        r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>{LABEL}</string>
  <key>ProgramArguments</key><array><string>{d}</string></array>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><dict><key>SuccessfulExit</key><false/></dict>
  <key>ThrottleInterval</key><integer>10</integer>
  <key>ProcessType</key><string>Background</string>
  <key>StandardOutPath</key><string>{l}</string>
  <key>StandardErrorPath</key><string>{l}</string>
</dict>
</plist>
"#
    )
}

#[cfg_attr(not(any(target_os = "macos", windows)), allow(dead_code))]
fn run(cmd: &mut Command) -> Result<String> {
    let out = cmd.output()?;
    if out.status.success() {
        Ok(String::from_utf8_lossy(&out.stdout).into_owned())
    } else {
        Err(Error::Command(format!(
            "{:?} failed: {}",
            cmd,
            String::from_utf8_lossy(&out.stderr).trim()
        )))
    }
}

fn home() -> Result<PathBuf> {
    let var = if cfg!(windows) { "USERPROFILE" } else { "HOME" };
    std::env::var_os(var)
        .map(PathBuf::from)
        .ok_or_else(|| Error::Command("no home directory".into()))
}

/// Where the macOS plist goes.
pub fn plist_path() -> Result<PathBuf> {
    Ok(home()?
        .join("Library/LaunchAgents")
        .join(format!("{LABEL}.plist")))
}

#[cfg(target_os = "macos")]
fn gui_domain() -> Result<String> {
    let uid = run(Command::new("id").arg("-u"))?;
    Ok(format!("gui/{}", uid.trim()))
}

/// Install and start the service for `daemon` (absolute path to `wevexd`).
pub fn install(daemon: &Path, log: &Path) -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        let path = plist_path()?;
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        if let Some(dir) = log.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let domain = gui_domain()?;
        // Replace an older install cleanly.
        let _ = run(Command::new("launchctl").args(["bootout", &format!("{domain}/{LABEL}")]));
        std::fs::write(&path, plist(daemon, log))?;
        run(Command::new("launchctl")
            .arg("bootstrap")
            .arg(&domain)
            .arg(&path))?;
        Ok(())
    }
    #[cfg(windows)]
    {
        let _ = log;
        let tr = format!("\"{}\"", daemon.display());
        run(Command::new("schtasks").args([
            "/Create", "/TN", TASK, "/TR", &tr, "/SC", "ONLOGON", "/RL", "LIMITED", "/F",
        ]))?;
        run(Command::new("schtasks").args(["/Run", "/TN", TASK]))?;
        Ok(())
    }
    #[cfg(not(any(target_os = "macos", windows)))]
    {
        let _ = (daemon, log);
        Err(Error::Unsupported)
    }
}

/// Stop and remove the service. Fine when it is not installed.
pub fn uninstall() -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        let domain = gui_domain()?;
        let _ = run(Command::new("launchctl").args(["bootout", &format!("{domain}/{LABEL}")]));
        let path = plist_path()?;
        if path.exists() {
            std::fs::remove_file(path)?;
        }
        Ok(())
    }
    #[cfg(windows)]
    {
        let _ = run(Command::new("schtasks").args(["/End", "/TN", TASK]));
        let _ = run(Command::new("schtasks").args(["/Delete", "/TN", TASK, "/F"]));
        Ok(())
    }
    #[cfg(not(any(target_os = "macos", windows)))]
    {
        Err(Error::Unsupported)
    }
}

pub fn status() -> Result<Status> {
    #[cfg(target_os = "macos")]
    {
        if !plist_path()?.exists() {
            return Ok(Status::NotInstalled);
        }
        let domain = gui_domain()?;
        let out = run(Command::new("launchctl").args(["print", &format!("{domain}/{LABEL}")]));
        Ok(Status::Installed {
            running: out.is_ok_and(|o| o.contains("state = running")),
        })
    }
    #[cfg(windows)]
    {
        match run(Command::new("schtasks").args(["/Query", "/TN", TASK, "/FO", "LIST"])) {
            Ok(o) => Ok(Status::Installed {
                running: o.contains("Running"),
            }),
            Err(_) => Ok(Status::NotInstalled),
        }
    }
    #[cfg(not(any(target_os = "macos", windows)))]
    {
        Ok(Status::NotInstalled)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plist_names_the_daemon_and_escapes_paths() {
        let p = plist(Path::new("/Apps/a&b/wevexd"), Path::new("/tmp/w.log"));
        assert!(p.contains("<string>dev.wevex.wevexd</string>"));
        assert!(p.contains("<string>/Apps/a&amp;b/wevexd</string>"));
        assert!(p.contains("<key>KeepAlive</key>"));
    }
}
