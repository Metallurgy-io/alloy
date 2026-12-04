//! Native fast normalization for all model-family consumers.
//!
//! Arrays stay MLX-owned. Each call borrows the worker's stream and returns an
//! owned lazy graph; it neither materializes tensors on the host nor chooses a
//! device. Native promotion, specialized/fallback dispatch and errors apply.
use super::{OperationResult, PendingArray};
use crate::{Array, Stream, bindings as sys};

fn optional(array: Option<&Array>) -> sys::mlx_array {
    array.map_or(
        sys::mlx_array {
            ctx: std::ptr::null_mut(),
        },
        Array::as_raw,
    )
}

/// RMS normalization over the final axis, with optional affine weight.
///
/// MLX derives the result dtype from input/weight promotion and rejects a
/// non-floating result. Weight must be a vector matching the final dimension.
/// Epsilon is forwarded unchanged, including zero and nonfinite values; this
/// general API does not inherit the legacy F32 helper's positive-only policy.
/// Backend support remains native and observable; no dtype/device fallback is
/// introduced by Rust. Empty shapes and strided inputs retain MLX semantics.
pub fn rms_norm(
    input: &Array,
    weight: Option<&Array>,
    epsilon: f32,
    stream: &Stream,
) -> OperationResult<Array> {
    let mut output = PendingArray::new();
    // SAFETY: borrowed live handles, null explicitly denotes an absent optional
    // array, and output is uniquely owned. Native validates rank/affine metadata
    // before shape accesses and retains graph dependencies on success.
    let status = unsafe {
        sys::mlx_fast_rms_norm(
            &mut output.raw,
            input.as_raw(),
            optional(weight),
            epsilon,
            stream.as_raw(),
        )
    };
    output.finish(status)
}

/// Layer normalization over the final axis with independently optional weight
/// and bias. Affine parameters must be vectors matching the final dimension.
///
/// Native output-type policy is preserved exactly: with weight, MLX promotes
/// input/weight/optional bias; without weight, output type follows input even
/// when a bias is present. MLX owns F32 normalization and output casts. Epsilon
/// and backend failures are forwarded unchanged, as for [`rms_norm`].
pub fn layer_norm(
    input: &Array,
    weight: Option<&Array>,
    bias: Option<&Array>,
    epsilon: f32,
    stream: &Stream,
) -> OperationResult<Array> {
    let mut output = PendingArray::new();
    // SAFETY: live borrowed handles and optional null parameters. MLX validates
    // ranks/widths, retains dependencies, and writes the unique pending output.
    let status = unsafe {
        sys::mlx_fast_layer_norm(
            &mut output.raw,
            input.as_raw(),
            optional(weight),
            optional(bias),
            epsilon,
            stream.as_raw(),
        )
    };
    output.finish(status)
}
