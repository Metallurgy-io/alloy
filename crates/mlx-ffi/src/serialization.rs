//! Native MLX function serialization.
use crate::{Array, Closure, Result, VectorArray, bindings as sys, check};
use std::ffi::CStr;

/// Export a shape-specialized function through MLX's native file writer.
///
/// The supplied path may be overwritten. The closure runs during tracing;
/// native graph constants, signatures and primitive state are serialized.
/// Unsupported primitives return native errors, with no graph substitution.
/// A failure may leave a partial output file, following the native contract.
/// Arrays, callback and path are borrowed only for this synchronous operation.
/// Shapeless export is not exposed here because Rust callback shape proofs
/// would not rerun when an imported trace is applied to different shapes.
pub fn export_function(file: &CStr, function: &Closure, inputs: &[Array]) -> Result<()> {
    let inputs = VectorArray::from_arrays(inputs)?;
    // SAFETY: NUL-terminated borrowed path and live callable/input handles.
    // Export traces synchronously; native owns the writer and catches failures.
    check(unsafe {
        sys::mlx_export_function(file.as_ptr(), function.as_raw(), inputs.as_raw(), false)
    })
}
