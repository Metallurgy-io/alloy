//! Native E4M3 FP8 conversion, shared by all model families.
use super::{OperationResult, PendingArray};
use crate::{Array, DType, Stream, bindings as sys};

/// Decode uint8 E4M3 storage into a native real floating dtype.
/// Shape, striding, dtype validation and backend support follow MLX. The lazy
/// result retains its input; Rust neither materializes it nor selects a device.
pub fn from_fp8(input: &Array, dtype: DType, stream: &Stream) -> OperationResult<Array> {
    let mut output = PendingArray::new();
    // SAFETY: live borrowed handles and uniquely owned pending output. Native
    // validates both dtypes before creating the dependency-retaining graph.
    let status = unsafe {
        sys::mlx_from_fp8(
            &mut output.raw,
            input.as_raw(),
            dtype as u32,
            stream.as_raw(),
        )
    };
    output.finish(status)
}

/// Encode a native real floating array as uint8 E4M3 storage.
/// Rounding, saturation, signed zero and nonfinite values follow MLX exactly;
/// no hidden casts, host transfers or backend fallback are introduced.
pub fn to_fp8(input: &Array, stream: &Stream) -> OperationResult<Array> {
    let mut output = PendingArray::new();
    // SAFETY: live borrowed handles and uniquely owned pending output. Native
    // validates the input and retains it in the returned graph.
    let status = unsafe { sys::mlx_to_fp8(&mut output.raw, input.as_raw(), stream.as_raw()) };
    output.finish(status)
}
