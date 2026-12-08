//! Executable adapters for the shared family-independent runtime.

/// Shared unified-memory MLX execution, verified loading, and pinned rendering.
pub mod mlx;
/// Qwen compatibility re-exports over the shared MLX backend adapter.
pub mod qwen;

pub use mlx::{
    FilePin, MlxBackend, Qwen3Artifact, Qwen3Backend, Qwen3BackendLimits, Qwen3Execution,
};

pub mod llama;
