//! RAII wrappers for custom Metal kernels (`mlx.core.fast.metal_kernel`).
//! Dispatch is unsafe because arbitrary Metal source can violate buffer bounds,
//! aliasing, initialization, and native element-representation invariants.

use crate::{Array, DType, Error, Result, Stream, VectorArray, bindings as sys};
use std::ffi::CString;
use std::os::raw::c_int;

/// Options controlling custom Metal kernel compilation and input preparation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MetalKernelOptions<'a> {
    /// Optional Metal header source prepended before the kernel body.
    pub header: &'a str,
    /// Ensure inputs are row-contiguous before kernel dispatch.
    pub ensure_row_contiguous: bool,
    /// Use atomic output buffers where supported by MLX.
    pub atomic_outputs: bool,
}

impl Default for MetalKernelOptions<'_> {
    fn default() -> Self {
        Self {
            header: "",
            ensure_row_contiguous: true,
            atomic_outputs: false,
        }
    }
}

struct NativeStrings(sys::mlx_vector_string);

impl NativeStrings {
    fn new(values: &[&str]) -> Result<Self> {
        // SAFETY: allocates an empty native string vector; freed on Drop.
        let raw = unsafe { sys::mlx_vector_string_new() };
        if raw.ctx.is_null() {
            return Err(Error::NullHandle);
        }
        let mut owned = Self(raw);
        for value in values {
            let cstr = CString::new(*value).map_err(|_| Error::InvalidShape)?;
            // SAFETY: owned vector and valid NUL-terminated C string.
            let rc = unsafe { sys::mlx_vector_string_append_value(owned.0, cstr.as_ptr()) };
            if rc != 0 {
                return Err(Error::Status(rc));
            }
        }
        let _ = &mut owned;
        Ok(owned)
    }
}

impl Drop for NativeStrings {
    fn drop(&mut self) {
        // SAFETY: this wrapper exclusively owns the native string vector.
        unsafe { sys::mlx_vector_string_free(self.0) };
    }
}

fn c_string(value: &str) -> Result<CString> {
    if value.is_empty() {
        return Err(Error::InvalidShape);
    }
    CString::new(value).map_err(|_| Error::InvalidShape)
}

fn c_dim(value: usize) -> Result<c_int> {
    c_int::try_from(value)
        .ok()
        .filter(|&v| v > 0)
        .ok_or(Error::InvalidShape)
}

fn c_template_int(value: i64) -> Result<c_int> {
    c_int::try_from(value).map_err(|_| Error::InvalidShape)
}

/// Configuration for launching a [`MetalKernel`].
/// Set both grid and threadgroup dimensions before calling [`MetalKernel::apply`].
pub struct MetalKernelConfig {
    raw: sys::mlx_fast_metal_kernel_config,
    grid_set: bool,
    thread_group_set: bool,
}

impl MetalKernelConfig {
    /// Allocate a new empty Metal kernel launch configuration.
    pub fn new() -> Result<Self> {
        // SAFETY: constructs an owned native config handle; checked for null before wrapping.
        let raw = unsafe { sys::mlx_fast_metal_kernel_config_new() };
        if raw.ctx.is_null() {
            return Err(Error::NullHandle);
        }
        Ok(Self {
            raw,
            grid_set: false,
            thread_group_set: false,
        })
    }

    /// Declare one output tensor shape and dtype in the order of `output_names`.
    pub fn add_output_arg(&mut self, shape: &[usize], dtype: DType) -> Result<()> {
        let dims: Vec<c_int> = shape
            .iter()
            .copied()
            .map(|d| c_int::try_from(d).map_err(|_| Error::InvalidShape))
            .collect::<Result<_>>()?;
        // SAFETY: owned config handle and live dimension slice.
        let rc = unsafe {
            sys::mlx_fast_metal_kernel_config_add_output_arg(
                self.raw,
                dims.as_ptr(),
                dims.len(),
                dtype as sys::mlx_dtype,
            )
        };
        if rc != 0 {
            return Err(Error::Status(rc));
        }
        Ok(())
    }

    /// Set the 3D Metal compute grid dimensions `(x, y, z)`.
    pub fn set_grid(&mut self, x: usize, y: usize, z: usize) -> Result<()> {
        // SAFETY: owned config handle and validated positive dimensions.
        let rc = unsafe {
            sys::mlx_fast_metal_kernel_config_set_grid(self.raw, c_dim(x)?, c_dim(y)?, c_dim(z)?)
        };
        if rc != 0 {
            return Err(Error::Status(rc));
        }
        self.grid_set = true;
        Ok(())
    }

    /// Set the 3D Metal threadgroup dimensions `(x, y, z)`.
    pub fn set_thread_group(&mut self, x: usize, y: usize, z: usize) -> Result<()> {
        let (x, y, z) = (c_dim(x)?, c_dim(y)?, c_dim(z)?);
        // The native evaluator multiplies signed ints before its device-limit
        // check. Reject overflow before storing any part of the configuration.
        x.checked_mul(y)
            .and_then(|xy| xy.checked_mul(z))
            .ok_or(Error::InvalidShape)?;
        // SAFETY: owned config handle, positive dimensions and checked product.
        let rc = unsafe { sys::mlx_fast_metal_kernel_config_set_thread_group(self.raw, x, y, z) };
        if rc != 0 {
            return Err(Error::Status(rc));
        }
        self.thread_group_set = true;
        Ok(())
    }

    /// Set the optional initial fill value for output buffers.
    pub fn set_init_value(&mut self, value: f32) -> Result<()> {
        // SAFETY: owned config handle.
        let rc = unsafe { sys::mlx_fast_metal_kernel_config_set_init_value(self.raw, value) };
        if rc != 0 {
            return Err(Error::Status(rc));
        }
        Ok(())
    }

    /// Enable or disable verbose Metal source/compiler logging.
    pub fn set_verbose(&mut self, verbose: bool) -> Result<()> {
        // SAFETY: owned config handle.
        let rc = unsafe { sys::mlx_fast_metal_kernel_config_set_verbose(self.raw, verbose) };
        if rc != 0 {
            return Err(Error::Status(rc));
        }
        Ok(())
    }

    /// Bind a Metal template type parameter to an MLX [`DType`].
    pub fn add_template_arg_dtype(&mut self, name: &str, dtype: DType) -> Result<()> {
        let cname = c_string(name)?;
        // SAFETY: owned config handle and valid NUL-terminated name.
        let rc = unsafe {
            sys::mlx_fast_metal_kernel_config_add_template_arg_dtype(
                self.raw,
                cname.as_ptr(),
                dtype as sys::mlx_dtype,
            )
        };
        if rc != 0 {
            return Err(Error::Status(rc));
        }
        Ok(())
    }

    /// Bind a Metal template integer parameter.
    pub fn add_template_arg_int(&mut self, name: &str, value: i64) -> Result<()> {
        let cname = c_string(name)?;
        // SAFETY: owned config handle and valid NUL-terminated name.
        let rc = unsafe {
            sys::mlx_fast_metal_kernel_config_add_template_arg_int(
                self.raw,
                cname.as_ptr(),
                c_template_int(value)?,
            )
        };
        if rc != 0 {
            return Err(Error::Status(rc));
        }
        Ok(())
    }

    /// Bind a Metal template boolean parameter.
    pub fn add_template_arg_bool(&mut self, name: &str, value: bool) -> Result<()> {
        let cname = c_string(name)?;
        // SAFETY: owned config handle and valid NUL-terminated name.
        let rc = unsafe {
            sys::mlx_fast_metal_kernel_config_add_template_arg_bool(self.raw, cname.as_ptr(), value)
        };
        if rc != 0 {
            return Err(Error::Status(rc));
        }
        Ok(())
    }
}

impl Drop for MetalKernelConfig {
    fn drop(&mut self) {
        // SAFETY: this wrapper exclusively owns the native config handle.
        unsafe { sys::mlx_fast_metal_kernel_config_free(self.raw) };
    }
}

/// Owned compiled Metal kernel callable (`mlx_fast_metal_kernel`).
pub struct MetalKernel {
    raw: sys::mlx_fast_metal_kernel,
    expected_inputs: usize,
}

impl MetalKernel {
    /// Construct a custom Metal kernel from input/output names and Metal source.
    pub fn new(
        name: &str,
        input_names: &[&str],
        output_names: &[&str],
        source: &str,
        options: MetalKernelOptions<'_>,
    ) -> Result<Self> {
        let cname = c_string(name)?;
        if output_names.is_empty() {
            return Err(Error::InvalidShape);
        }
        let csource = c_string(source)?;
        let cheader = CString::new(options.header).map_err(|_| Error::InvalidShape)?;
        let inputs = NativeStrings::new(input_names)?;
        let outputs = NativeStrings::new(output_names)?;
        // SAFETY: all C strings and string vectors are valid and live for this call.
        let raw = unsafe {
            sys::mlx_fast_metal_kernel_new(
                cname.as_ptr(),
                inputs.0,
                outputs.0,
                csource.as_ptr(),
                cheader.as_ptr(),
                options.ensure_row_contiguous,
                options.atomic_outputs,
            )
        };
        if raw.ctx.is_null() {
            return Err(Error::NullHandle);
        }
        Ok(Self {
            raw,
            expected_inputs: input_names.len(),
        })
    }

    /// Build a lazy kernel application with `inputs` and `config` on `stream`.
    /// Arbitrary Metal source requires an explicit caller safety proof.
    ///
    /// # Safety
    ///
    /// For every eventual evaluation of a returned graph, the caller must ensure
    /// that the source, header, template arguments, and launch configuration:
    /// - access only initialized elements within the supplied buffer bounds;
    /// - never write to borrowed inputs or create conflicting/unsynchronized
    ///   accesses to aliased storage;
    /// - initialize every output element (or supply an appropriate init value);
    /// - preserve valid representations for the declared output dtypes,
    ///   including canonical zero/one bytes for Boolean outputs.
    ///
    /// Geometry and arity checks do not validate arbitrary shader memory access.
    /// This obligation covers deferred execution after this method returns.
    ///
    /// ```compile_fail
    /// use mlx_ffi::{Array, Stream, metal_kernel::{MetalKernel, MetalKernelConfig}};
    /// fn unchecked_launch(kernel: &MetalKernel, input: &Array,
    ///                     config: &MetalKernelConfig, stream: &Stream) {
    ///     let _ = kernel.apply(&[input], config, stream);
    /// }
    /// ```
    pub unsafe fn apply(
        &self,
        inputs: &[&Array],
        config: &MetalKernelConfig,
        stream: &Stream,
    ) -> Result<Vec<Array>> {
        if inputs.len() != self.expected_inputs || !config.grid_set || !config.thread_group_set {
            return Err(Error::InvalidShape);
        }
        let owned_inputs: Vec<Array> = inputs.iter().map(|a| (*a).clone()).collect();
        let input_vec = VectorArray::from_arrays(&owned_inputs)?;
        // SAFETY: allocates an empty output vector; RAII frees on drop or error.
        let mut output_vec = unsafe { VectorArray::from_raw(sys::mlx_vector_array_new()) }?;
        // SAFETY: kernel, input vector, config, and stream are valid owned handles.
        let rc = unsafe {
            sys::mlx_fast_metal_kernel_apply(
                &mut output_vec.raw,
                self.raw,
                input_vec.as_raw(),
                config.raw,
                stream.as_raw(),
            )
        };
        if rc != 0 {
            return Err(Error::Status(rc));
        }
        let mut results = Vec::with_capacity(output_vec.len());
        for i in 0..output_vec.len() {
            results.push(output_vec.get(i)?);
        }
        Ok(results)
    }
}

impl Drop for MetalKernel {
    fn drop(&mut self) {
        // SAFETY: this wrapper exclusively owns the native kernel handle.
        unsafe { sys::mlx_fast_metal_kernel_free(self.raw) };
    }
}
