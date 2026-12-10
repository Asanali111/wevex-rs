//! Storage, schema migrations, scopes, entities and hybrid recall.

pub mod briefing;
pub mod embedding;
pub mod error;
pub mod lock;
pub mod memory;
pub mod paths;
pub mod recall;
pub mod scope;
pub mod storage;
pub mod usage;
pub mod value;

pub use error::{Error, Result};

/// Crate version, shared by every workspace member.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
