//! Shared unified-memory MLX runtime adapter for all model families.

mod architecture;
mod artifact;
mod backend;
mod cache;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod checkpoint_watch;
mod constraints;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub use checkpoint_watch::hash_checkpoint;
mod memory;
mod output;

#[path = "../gemma3/loading.rs"]
mod gemma3_loading;
#[path = "../gemma4/loading.rs"]
mod gemma4_loading;
#[path = "../hybrid/loading.rs"]
mod hybrid_loading;
#[path = "../inkling/loading.rs"]
mod inkling_loading;
#[path = "../inkling/protocol.rs"]
mod inkling_protocol;
#[path = "../phi/loading.rs"]
mod phi_loading;
#[path = "../qwen/loading.rs"]
mod qwen_loading;

pub use architecture::{
    BackendFamily, GEMMA3_CACHE_REPRESENTATION, GEMMA3_TEXT_TEMPLATE, GEMMA3_TOOL_TEMPLATE,
    GEMMA4_TEXT_TEMPLATE, GEMMA4_TOOL_TEMPLATE, MINISTRAL3_TEXT_TEMPLATE, MINISTRAL3_TOOL_TEMPLATE,
    ORNITH_TEXT_TEMPLATE, ORNITH_TOOL_TEMPLATE, PHI_CACHE_REPRESENTATION, PHI_TEXT_TEMPLATE,
    PHI_TOOL_TEMPLATE, QWEN3_CODER_TEXT_TEMPLATE, QWEN3_CODER_TOOL_TEMPLATE,
    QWEN35_CACHE_REPRESENTATION, QWEN35_TEXT_TEMPLATE, QWEN35_TOOL_TEMPLATE,
};
pub use artifact::{FilePin, Qwen3Artifact, parse_config};
pub use backend::*;
