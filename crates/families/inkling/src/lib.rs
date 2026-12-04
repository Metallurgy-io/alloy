//! Native execution of Thinking Machines' looped Inkling 2 decoder.
pub mod checkpoint;
pub mod config;
mod native;
pub mod model;
pub mod template;
pub mod protocol;
pub mod vision;

/// Errors retain context from checkpoint validation and native execution.
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
