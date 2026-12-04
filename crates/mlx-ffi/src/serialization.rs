//! Native MLX function serialization.
use crate::{Array, Closure, Error, Result, VectorArray, bindings as sys, check};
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

/// Worker-local native writer retaining its source callback across traces.
/// Each appended input shape/dtype signature is specialized independently.
/// Dropping closes the writer; [`Self::finish`] also reports native cleanup
/// errors. This handle cannot be sent or shared between worker threads.
///
/// ```compile_fail
/// fn send(exporter: mlx_ffi::serialization::FunctionExporter) {
///     std::thread::spawn(move || drop(exporter));
/// }
/// ```
pub struct FunctionExporter {
    raw: sys::mlx_function_exporter,
}

impl FunctionExporter {
    /// Open or overwrite a native function file with shape specialization.
    /// MLX retains the callback independently of its Rust closure handle.
    pub fn new(file: &CStr, function: &Closure) -> Result<Self> {
        // SAFETY: live callable and NUL-terminated path. The constructor copies
        // the callback and catches native exceptions, returning a null handle.
        let raw =
            unsafe { sys::mlx_function_exporter_new(file.as_ptr(), function.as_raw(), false) };
        if raw.ctx.is_null() {
            return Err(Error::NullHandle);
        }
        Ok(Self { raw })
    }

    /// Trace and append a positional input signature. Native rejects duplicate
    /// signatures. Unsupported primitives can leave a partial file;
    /// callers must not treat a failed append as a successful export.
    pub fn append(&mut self, inputs: &[Array]) -> Result<()> {
        let inputs = VectorArray::from_arrays(inputs)?;
        // SAFETY: uniquely borrowed writer and live inputs; native owns traces.
        check(unsafe { sys::mlx_function_exporter_apply(self.raw, inputs.as_raw()) })
    }

    /// Release the writer and report the native destructor's status.
    pub fn finish(mut self) -> Result<()> {
        let raw = std::mem::replace(
            &mut self.raw,
            sys::mlx_function_exporter {
                ctx: std::ptr::null_mut(),
            },
        );
        // SAFETY: transfers the unique owned writer exactly once to native free.
        check(unsafe { sys::mlx_function_exporter_free(raw) })
    }
}

impl Drop for FunctionExporter {
    fn drop(&mut self) {
        if !self.raw.ctx.is_null() {
            // SAFETY: this handle uniquely owns its writer. Drop cannot report
            // errors; explicit finish exposes the same native cleanup status.
            unsafe {
                sys::mlx_function_exporter_free(self.raw);
            }
        }
    }
}
