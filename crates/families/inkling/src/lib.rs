//! Native execution of Thinking Machines' looped Inkling 2 decoder.
pub mod checkpoint;
pub mod config;
pub mod model;
mod native;
pub mod protocol;
pub mod template;
pub mod vision;

/// Errors retain context from checkpoint validation and native execution.
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
