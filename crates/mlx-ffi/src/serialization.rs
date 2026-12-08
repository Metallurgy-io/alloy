//! Native MLX function serialization.
use crate::{Array, Closure, Error, Result, VectorArray, bindings as sys, check};
use std::ffi::CStr;

/// Failure at the checked serialized-graph boundary. Native diagnostics are
/// copied on the owning worker before another native call can overwrite them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImportError {
    /// The serialized primitive has no audited checked-import implementation.
    UnsupportedPrimitive(String),
    /// A known primitive or graph mode requires additional validation.
    UnsupportedState(String),
    /// Malformed metadata, unavailable backend, file IO, or a native call error.
    Native(String),
    /// Rust ownership or argument-vector construction failed.
    Array(Error),
}

impl std::fmt::Display for ImportError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnsupportedPrimitive(name) => write!(f, "unsupported imported primitive: {name}"),
            Self::UnsupportedState(state) => write!(f, "unsupported imported state: {state}"),
            Self::Native(message) => f.write_str(message),
            Self::Array(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for ImportError {}

impl From<Error> for ImportError {
    fn from(error: Error) -> Self {
        Self::Array(error)
    }
}

fn import_error() -> ImportError {
    let message = crate::attention::native_error_message();
    if let Some(name) = message.strip_prefix("[checked_import] unsupported primitive: ") {
        ImportError::UnsupportedPrimitive(name.to_owned())
    } else if let Some(state) = message.strip_prefix("[checked_import] unsupported state: ") {
        ImportError::UnsupportedState(state.to_owned())
    } else {
        ImportError::Native(message)
    }
}

/// Import a shape-specialized MLX 0.32.5 graph through the checked native path.
///
/// File-controlled primitive names are checked before their state is
/// deserialized. Only the audited subset in `native/import_policy.tsv` is
/// accepted; other primitives, custom kernels, shapeless graphs, and integral
/// division/remainder states, and shapes exceeding signed 32-bit native index
/// capacity return explicit errors. This is not full upstream
/// import coverage. Raw bindings retain the caller's unsafe native contract.
///
/// Constants are copied at import. Indexed consumers use frozen, range-checked
/// values on every call, including per-axis dynamic slice/update starts.
/// Masked scatter likewise freezes masks and checks source capacity per batch.
/// Validation can synchronously evaluate an index
/// subgraph and inspect its values on the CPU, including for Metal consumers.
/// Numerical operations retain their serialized backend with no fallback.
///
/// The path is borrowed synchronously and may point to an untrusted file. This
/// API does not promise a resource quota or isolation from native allocation
/// exhaustion. Use the worker's existing admission controls for resource limits.
pub fn import_function(file: &CStr) -> std::result::Result<ImportedFunction, ImportError> {
    let mut raw = sys::mlx_imported_function {
        ctx: std::ptr::null_mut(),
    };
    // SAFETY: live output slot and NUL-terminated path. This entry point checks
    // primitive policy before construction, validates metadata and owns constants.
    let status = unsafe { sys::mlx_alloy_import_function(&mut raw, file.as_ptr()) };
    if status != 0 {
        let error = import_error();
        if !raw.ctx.is_null() {
            // SAFETY: unique partial output, if supplied by native on failure.
            unsafe { sys::mlx_imported_function_free(raw) };
        }
        return Err(error);
    }
    if raw.ctx.is_null() {
        return Err(ImportError::Array(Error::NullHandle));
    }
    Ok(ImportedFunction { raw })
}

/// An owned, checked, shape-specialized imported function on its creating worker.
/// Output arrays retain their graph and constants after this handle is dropped.
/// Signatures must match the exported positional arguments exactly; a mismatch
/// returns an error and leaves the function usable for a subsequent valid call.
///
/// ```compile_fail
/// fn send(function: mlx_ffi::serialization::ImportedFunction) {
///     std::thread::spawn(move || drop(function));
/// }
/// ```
pub struct ImportedFunction {
    raw: sys::mlx_imported_function,
}

impl ImportedFunction {
    /// Apply an exported positional signature, returning owned lazy outputs.
    /// Data-dependent index checks run before scheduling their indexed consumer.
    pub fn apply(&self, inputs: &[Array]) -> std::result::Result<Vec<Array>, ImportError> {
        let inputs = VectorArray::from_arrays(inputs)?;
        let mut raw = sys::mlx_vector_array {
            ctx: std::ptr::null_mut(),
        };
        // SAFETY: checked function, live arguments, unique output slot. Native
        // matches shape/dtype signatures and revalidates indexed inputs per call.
        let status =
            unsafe { sys::mlx_imported_function_apply(&mut raw, self.raw, inputs.as_raw()) };
        if status != 0 {
            let error = import_error();
            if !raw.ctx.is_null() {
                // SAFETY: unique partial output, released once on failure.
                unsafe { sys::mlx_vector_array_free(raw) };
            }
            return Err(error);
        }
        // SAFETY: successful call transferred the owned native output vector.
        let outputs = unsafe { VectorArray::from_raw(raw) }?;
        Ok(outputs.to_arrays()?)
    }
}

impl Drop for ImportedFunction {
    fn drop(&mut self) {
        // SAFETY: this worker-local handle owns its imported function exactly once.
        unsafe { sys::mlx_imported_function_free(self.raw) };
    }
}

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
