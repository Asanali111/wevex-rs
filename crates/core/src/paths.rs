//! Per-user state directory. Matches Python v0.2.2 so both can share a database:
//!
//! * macOS / Linux: `~/.config/wevex/`
//! * Windows: `%APPDATA%\wevex\` (fallback `~\AppData\Roaming\wevex\`)
//!
//! `WEVEX_HOME` overrides both, for tests and side-by-side runs.

use std::path::PathBuf;

use crate::{Error, Result};

pub fn state_dir() -> Result<PathBuf> {
    if let Some(dir) = std::env::var_os("WEVEX_HOME") {
        return Ok(PathBuf::from(dir));
    }
    if cfg!(windows) {
        if let Some(appdata) = std::env::var_os("APPDATA") {
            return Ok(PathBuf::from(appdata).join("wevex"));
        }
        return Ok(home()?.join("AppData").join("Roaming").join("wevex"));
    }
    Ok(home()?.join(".config").join("wevex"))
}

pub fn db_path() -> Result<PathBuf> {
    Ok(state_dir()?.join("wevex.db"))
}

pub fn lock_path() -> Result<PathBuf> {
    Ok(state_dir()?.join("daemon.lock"))
}

pub fn home() -> Result<PathBuf> {
    let var = if cfg!(windows) { "USERPROFILE" } else { "HOME" };
    std::env::var_os(var)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .ok_or(Error::NoHome)
}

/// Where the daemon listens: `WEVEX_ADDR`, else `127.0.0.1:8765` (the
/// address the Swift bridge used, so MCP client configs keep working).
pub fn daemon_addr() -> String {
    std::env::var("WEVEX_ADDR")
        .ok()
        .filter(|a| !a.trim().is_empty())
        .unwrap_or_else(|| "127.0.0.1:8765".to_string())
}

/// Log files: daemon output and `hooks.log`.
pub fn logs_dir() -> Result<PathBuf> {
    Ok(state_dir()?.join("logs"))
}

/// The database `wevexd` opens: `WEVEX_DB`, else [`db_path`].
pub fn effective_db() -> Result<PathBuf> {
    match std::env::var_os("WEVEX_DB").filter(|v| !v.is_empty()) {
        Some(p) => Ok(PathBuf::from(p)),
        None => db_path(),
    }
}

/// Embedding model cache: `WEVEX_MODEL_CACHE`, else `<state dir>/models`.
pub fn models_dir() -> Result<PathBuf> {
    match std::env::var_os("WEVEX_MODEL_CACHE").filter(|v| !v.is_empty()) {
        Some(p) => Ok(PathBuf::from(p)),
        None => Ok(state_dir()?.join("models")),
    }
}
