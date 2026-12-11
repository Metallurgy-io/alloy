//! # mlx-ffi — RAII layer over vendored mlx-c (Phase 0 spike)
//!
//! Safe, ownership-correct wrappers over the mlx-c C API surface this
//! phase exercises: arrays, devices, streams, closures, and `mlx_compile`
//! (SPEC-1 §3.2; the FFI layer is deliberately policy-free and low-level).
//!
//! ## Ownership conventions (verified against the vendored headers)
//!
//! - Handles (`mlx_array`, `mlx_device`, `mlx_stream`, `mlx_closure`,
//!   `mlx_vector_array`, ...) are single-field structs (`{ void* ctx }`)
//!   passed **by value**. A null `ctx` is the empty/failure handle.
//! - Functions returning `int` are status codes: `0` = success. A richer
//!   error surface (mlx/c/error.h) is a post-Phase-0 follow-up; this
//!   layer maps non-zero statuses to [`Error::Status`].
//! - Out-parameters (`mlx_array* res`, ...) yield **owned** handles that
//!   the caller must free; every wrapper here frees in its `Drop`.
//! - `const` by-value arguments are borrowed, never freed by us.
//! - Streams are thread-affine per mlx/c/stream.h: a stream must be used
//!   from its creating thread. The raw-pointer handle field makes all
//!   wrapper types `!Send + !Sync` automatically, which is correct.
//!
//! ## Verified deviations from the mlx-c headers
//!
//! - The data accessors (`mlx_array_data_*`) are documented as returning
//!   NULL for unevaluated arrays. At the vendored pin they instead
//!   dereference a null buffer and segfault. [`Array::data_f32`] therefore
//!   checks [`Array::is_available`] first and never reaches the accessor
//!   for a lazy array.
//! - `DType` and `DeviceType` values are hardcoded from mlx/c/array.h and
//!   mlx/c/device.h (`MLX_BOOL = 0 … MLX_COMPLEX64 = 13`; `MLX_CPU = 0`,
//!   `MLX_GPU = 1`). This file never references bindgen's enum codegen,
//!   which varies by bindgen version.
//!
//! ## Named-test mapping (Phase 0 execution plan)
//!
//! - tests 1, 5: [`Array`] create/clone/eval + [`Stream::synchronize`]
//! - test 2: [`Device`], [`Stream`], default selection
//! - test 3: [`Closure::wrap_fn`] + [`Closure::apply`]
//! - test 4: [`Closure::compile`] (mlx_compile)
//! - tests 6, 7: raw [`bindings`] (unified memory views, quantized ops)

#![warn(unsafe_op_in_unsafe_fn)]
#![warn(missing_docs)]

/// Raw bindgen output over every public mlx-c header. Regenerated only
/// by `scripts/bindgen_check.sh` (pinned bindgen + pinned libclang);
/// checked in and treated as unstable — do not rely on item names.
#[allow(
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals,
    dead_code,
    missing_docs,
    clippy::all
)]
pub mod bindings;

use std::fmt;
use std::mem;
use std::os::raw::{c_int, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::slice;

use bindings as sys;

/// Explicit-stream rotary position encoding and grouped-query attention.
pub mod attention;
/// Distributed communication groups and collectives.
pub mod distributed;
/// Worker-local execution contexts using MLX defaults or explicit streams.
pub mod execution;
pub mod interop;
/// MLX allocator observations, limits, and explicit cache reclamation.
pub mod memory;
/// Custom Metal kernel RAII handles with an explicit unsafe dispatch boundary.
pub mod metal_kernel;
/// Neural-network modules, activations, and losses composed over MLX operations.
pub mod nn;
/// Explicit-stream MLX operations used by native model implementations.
pub mod ops;
/// Array-native optimizers and learning-rate schedules.
pub mod optimizers;
pub mod serialization;
/// Owned native automatic-differentiation results and transformation interfaces.
pub mod transforms;
/// Parameter-tree utilities over MLX-owned arrays.
pub mod tree_utils;

/// Copy the current thread's last native ABI error message.
///
/// An empty string means the most recent supplemental operation succeeded.
/// Read immediately after an error, before another supplemental operation.
/// The returning default mlx-c handler also records failures here. Successful
/// legacy calls do not clear it. Explicit raw error-handler overrides retain
/// their own behavior.
pub fn native_error_message() -> String {
    // SAFETY: the native function returns a non-null thread-local C string.
    // Copy it before this thread can invoke another supplemental operation.
    unsafe { std::ffi::CStr::from_ptr(sys::mlx_alloy_last_error()) }
        .to_string_lossy()
        .into_owned()
}

/// Errors surfaced by the mlx-c C API.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// Shape is invalid, overflows, or does not match the supplied host buffer.
    InvalidShape,
    /// A typed data view was requested for a different array dtype.
    DTypeMismatch,
    /// A flat borrowed slice requires row-contiguous array storage.
    NotContiguous,
    /// An explicitly requested native device is unavailable; no fallback ran.
    UnavailableDevice {
        /// Requested native device kind.
        kind: DeviceType,
        /// Requested device index.
        index: c_int,
    },
    /// A C call returned a non-zero status code.
    Status(c_int),
    /// A constructor or out-parameter returned the empty (null) handle.
    NullHandle,
    /// The array has not been evaluated, so it has no data buffer yet.
    NotEvaluated,
    /// Arbitrary shapeless graphs require per-application safety guarantees.
    ShapelessRequiresUnsafeApplication,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::InvalidShape => write!(f, "array shape does not match its host buffer"),
            Error::DTypeMismatch => write!(f, "array dtype does not match the requested data view"),
            Error::NotContiguous => write!(f, "array storage is not row-contiguous"),
            Error::UnavailableDevice { kind, index } => {
                write!(f, "MLX device {kind:?}:{index} is unavailable")
            }
            Error::Status(code) => write!(f, "mlx-c call failed with status {code}"),
            Error::NullHandle => write!(f, "mlx-c returned an empty (null) handle"),
            Error::NotEvaluated => write!(f, "array has not been evaluated"),
            Error::ShapelessRequiresUnsafeApplication => write!(
                f,
                "use compile_shapeless and explicitly validate each unsafe application; Rust shape checks do not rerun on native cache hits"
            ),
        }
    }
}

impl std::error::Error for Error {}

/// Result type for this crate.
pub type Result<T> = std::result::Result<T, Error>;

fn check(status: c_int) -> Result<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(Error::Status(status))
    }
}

/// Element type of an [`Array`]. Mirrors `mlx_dtype` in mlx/c/array.h.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum DType {
    /// `bool`
    Bool = 0,
    /// `uint8`
    Uint8 = 1,
    /// `uint16`
    Uint16 = 2,
    /// `uint32`
    Uint32 = 3,
    /// `uint64`
    Uint64 = 4,
    /// `int8`
    Int8 = 5,
    /// `int16`
    Int16 = 6,
    /// `int32`
    Int32 = 7,
    /// `int64`
    Int64 = 8,
    /// `float16`
    Float16 = 9,
    /// `float32`
    Float32 = 10,
    /// `float64`
    Float64 = 11,
    /// `bfloat16`
    BFloat16 = 12,
    /// `complex64`
    Complex64 = 13,
}

// Compile-time check that the hardcoded discriminants match the generated
// constants. If an mlx-c pin ever renumbers mlx_dtype, the build fails here
// instead of silently misreading dtypes.
const _: () = {
    assert!(sys::mlx_dtype__MLX_BOOL == DType::Bool as u32);
    assert!(sys::mlx_dtype__MLX_UINT8 == DType::Uint8 as u32);
    assert!(sys::mlx_dtype__MLX_FLOAT32 == DType::Float32 as u32);
    assert!(sys::mlx_dtype__MLX_COMPLEX64 == DType::Complex64 as u32);
};

impl TryFrom<u32> for DType {
    type Error = Error;

    fn try_from(raw: u32) -> Result<Self> {
        Ok(match raw {
            0 => DType::Bool,
            1 => DType::Uint8,
            2 => DType::Uint16,
            3 => DType::Uint32,
            4 => DType::Uint64,
            5 => DType::Int8,
            6 => DType::Int16,
            7 => DType::Int32,
            8 => DType::Int64,
            9 => DType::Float16,
            10 => DType::Float32,
            11 => DType::Float64,
            12 => DType::BFloat16,
            13 => DType::Complex64,
            _ => return Err(Error::NullHandle),
        })
    }
}

/// Device type. Mirrors `mlx_device_type` in mlx/c/device.h.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum DeviceType {
    /// Host CPU.
    Cpu = 0,
    /// GPU (Metal on Apple Silicon).
    Gpu = 1,
}

/// An owned MLX array.
///
/// Wraps `mlx_array`; freed with `mlx_array_free` on drop. Arrays are
/// lazy: nothing is computed until [`Array::eval`] (or a synchronizing
/// op) runs.
pub struct Array {
    raw: sys::mlx_array,
}

fn validate_host_shape(elements: usize, shape: &[i32]) -> Result<()> {
    if shape.len() > c_int::MAX as usize || shape.iter().any(|&d| d < 0) {
        return Err(Error::InvalidShape);
    }
    let expected = shape
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d as usize));
    if expected != Some(elements) {
        return Err(Error::InvalidShape);
    }
    Ok(())
}

// The pointer adapters below preserve the generated native storage layouts.
const _: () = {
    assert!(mem::size_of::<sys::float16_t>() == mem::size_of::<u16>());
    assert!(mem::align_of::<sys::float16_t>() == mem::align_of::<u16>());
    assert!(mem::size_of::<sys::mlx_complex64_t>() == mem::size_of::<[f32; 2]>());
    assert!(mem::align_of::<sys::mlx_complex64_t>() == mem::align_of::<[f32; 2]>());
    assert!(mem::offset_of!(sys::mlx_complex64_t, re) == 0);
    assert!(mem::offset_of!(sys::mlx_complex64_t, im) == mem::size_of::<f32>());
};
unsafe extern "C" fn f16_bits_data(array: sys::mlx_array) -> *const u16 {
    // SAFETY: only called after dtype/evaluation/contiguity checks. The
    // generated native half is repr(transparent) over u16, checked above.
    unsafe { sys::mlx_array_data_float16(array).cast() }
}
unsafe extern "C" fn complex_pairs_data(array: sys::mlx_array) -> *const [f32; 2] {
    // SAFETY: only called after dtype/evaluation/contiguity checks. The native
    // interleaved pair size,alignment and component offsets are checked above.
    unsafe { sys::mlx_array_data_complex64(array).cast() }
}

impl Array {
    /// Copy raw Float16 bit patterns. Each u16 is one floating element;
    /// this preserves bits rather than numerically converting integers.
    pub fn from_f16_bits(data: &[u16], shape: &[i32]) -> Result<Self> {
        validate_host_shape(data.len(), shape)?;
        // SAFETY: complete native 16-bit storage elements, validated shape;
        // constructor copies synchronously and retains no host borrow.
        let raw = unsafe {
            sys::mlx_array_new_data(
                data.as_ptr().cast(),
                shape.as_ptr(),
                shape.len() as c_int,
                DType::Float16 as u32,
            )
        };
        // SAFETY: owned native constructor result, checked for null.
        unsafe { Self::from_raw(raw) }
    }
    /// Copy raw BFloat16 bit patterns. Each u16 is one floating element;
    /// this preserves bits rather than numerically converting integers.
    pub fn from_bf16_bits(data: &[u16], shape: &[i32]) -> Result<Self> {
        validate_host_shape(data.len(), shape)?;
        // SAFETY: complete native 16-bit storage elements, validated shape;
        // constructor copies synchronously and retains no host borrow.
        let raw = unsafe {
            sys::mlx_array_new_data(
                data.as_ptr().cast(),
                shape.as_ptr(),
                shape.len() as c_int,
                DType::BFloat16 as u32,
            )
        };
        // SAFETY: owned native constructor result, checked for null.
        unsafe { Self::from_raw(raw) }
    }
    /// Copy exact row-major `bool` elements into native Bool storage.
    pub fn from_bool_slice(data: &[bool], shape: &[i32]) -> Result<Self> {
        validate_host_shape(data.len(), shape)?;
        // SAFETY: readable complete bool elements, matching native dtype and
        // validated shape. Native copies synchronously and retains no borrow.
        let raw = unsafe {
            sys::mlx_array_new_data(
                data.as_ptr().cast(),
                shape.as_ptr(),
                shape.len() as c_int,
                DType::Bool as u32,
            )
        };
        // SAFETY: uniquely owned constructor result, checked for null.
        unsafe { Self::from_raw(raw) }
    }
    /// Copy exact row-major `u8` elements into native Uint8 storage.
    pub fn from_u8_slice(data: &[u8], shape: &[i32]) -> Result<Self> {
        validate_host_shape(data.len(), shape)?;
        // SAFETY: readable complete u8 elements, matching native dtype and
        // validated shape. Native copies synchronously and retains no borrow.
        let raw = unsafe {
            sys::mlx_array_new_data(
                data.as_ptr().cast(),
                shape.as_ptr(),
                shape.len() as c_int,
                DType::Uint8 as u32,
            )
        };
        // SAFETY: uniquely owned constructor result, checked for null.
        unsafe { Self::from_raw(raw) }
    }
    /// Copy exact row-major `u16` elements into native Uint16 storage.
    pub fn from_u16_slice(data: &[u16], shape: &[i32]) -> Result<Self> {
        validate_host_shape(data.len(), shape)?;
        // SAFETY: readable complete u16 elements, matching native dtype and
        // validated shape. Native copies synchronously and retains no borrow.
        let raw = unsafe {
            sys::mlx_array_new_data(
                data.as_ptr().cast(),
                shape.as_ptr(),
                shape.len() as c_int,
                DType::Uint16 as u32,
            )
        };
        // SAFETY: uniquely owned constructor result, checked for null.
        unsafe { Self::from_raw(raw) }
    }
    /// Copy exact row-major `u64` elements into native Uint64 storage.
    pub fn from_u64_slice(data: &[u64], shape: &[i32]) -> Result<Self> {
        validate_host_shape(data.len(), shape)?;
        // SAFETY: readable complete u64 elements, matching native dtype and
        // validated shape. Native copies synchronously and retains no borrow.
        let raw = unsafe {
            sys::mlx_array_new_data(
                data.as_ptr().cast(),
                shape.as_ptr(),
                shape.len() as c_int,
                DType::Uint64 as u32,
            )
        };
        // SAFETY: uniquely owned constructor result, checked for null.
        unsafe { Self::from_raw(raw) }
    }
    /// Copy exact row-major `i8` elements into native Int8 storage.
    pub fn from_i8_slice(data: &[i8], shape: &[i32]) -> Result<Self> {
        validate_host_shape(data.len(), shape)?;
        // SAFETY: readable complete i8 elements, matching native dtype and
        // validated shape. Native copies synchronously and retains no borrow.
        let raw = unsafe {
            sys::mlx_array_new_data(
                data.as_ptr().cast(),
                shape.as_ptr(),
                shape.len() as c_int,
                DType::Int8 as u32,
            )
        };
        // SAFETY: uniquely owned constructor result, checked for null.
        unsafe { Self::from_raw(raw) }
    }
    /// Copy exact row-major `i16` elements into native Int16 storage.
    pub fn from_i16_slice(data: &[i16], shape: &[i32]) -> Result<Self> {
        validate_host_shape(data.len(), shape)?;
        // SAFETY: readable complete i16 elements, matching native dtype and
        // validated shape. Native copies synchronously and retains no borrow.
        let raw = unsafe {
            sys::mlx_array_new_data(
                data.as_ptr().cast(),
                shape.as_ptr(),
                shape.len() as c_int,
                DType::Int16 as u32,
            )
        };
        // SAFETY: uniquely owned constructor result, checked for null.
        unsafe { Self::from_raw(raw) }
    }
    /// Copy exact row-major `i32` elements into native Int32 storage.
    pub fn from_i32_slice(data: &[i32], shape: &[i32]) -> Result<Self> {
        validate_host_shape(data.len(), shape)?;
        // SAFETY: readable complete i32 elements, matching native dtype and
        // validated shape. Native copies synchronously and retains no borrow.
        let raw = unsafe {
            sys::mlx_array_new_data(
                data.as_ptr().cast(),
                shape.as_ptr(),
                shape.len() as c_int,
                DType::Int32 as u32,
            )
        };
        // SAFETY: uniquely owned constructor result, checked for null.
        unsafe { Self::from_raw(raw) }
    }
    /// Copy exact row-major `i64` elements into native Int64 storage.
    pub fn from_i64_slice(data: &[i64], shape: &[i32]) -> Result<Self> {
        validate_host_shape(data.len(), shape)?;
        // SAFETY: readable complete i64 elements, matching native dtype and
        // validated shape. Native copies synchronously and retains no borrow.
        let raw = unsafe {
            sys::mlx_array_new_data(
                data.as_ptr().cast(),
                shape.as_ptr(),
                shape.len() as c_int,
                DType::Int64 as u32,
            )
        };
        // SAFETY: uniquely owned constructor result, checked for null.
        unsafe { Self::from_raw(raw) }
    }
    /// Copy exact row-major F64 elements without narrowing through F32.
    pub fn from_f64_slice(data: &[f64], shape: &[i32]) -> Result<Self> {
        validate_host_shape(data.len(), shape)?;
        // SAFETY: readable complete f64 elements, validated shape and native
        // synchronous copy. No host borrow is retained.
        let raw = unsafe {
            sys::mlx_array_new_data(
                data.as_ptr().cast(),
                shape.as_ptr(),
                shape.len() as c_int,
                DType::Float64 as u32,
            )
        };
        // SAFETY: uniquely owned native constructor result, checked for null.
        unsafe { Self::from_raw(raw) }
    }
    /// New array from a buffer of `f32` elements (copied) with `shape`
    /// (row-major element counts per dimension).
    pub fn from_f32_slice(data: &[f32], shape: &[i32]) -> Result<Self> {
        validate_host_shape(data.len(), shape)?;
        // SAFETY: `data`/`shape` are valid for the call and mlx-c copies
        // the buffer synchronously.
        let raw = unsafe {
            sys::mlx_array_new_data(
                data.as_ptr() as *const c_void,
                shape.as_ptr(),
                shape.len() as c_int,
                DType::Float32 as u32,
            )
        };
        // SAFETY: transfer a valid owned native constructor/result handle into RAII.
        unsafe { Array::from_raw(raw) }
    }

    /// New array from a buffer of `u32` elements (copied) with `shape`.
    pub fn from_u32_slice(data: &[u32], shape: &[i32]) -> Result<Self> {
        validate_host_shape(data.len(), shape)?;
        // SAFETY: `data`/`shape` are valid for the call and mlx-c copies
        // the buffer synchronously.
        let raw = unsafe {
            sys::mlx_array_new_data(
                data.as_ptr() as *const c_void,
                shape.as_ptr(),
                shape.len() as c_int,
                DType::Uint32 as u32,
            )
        };
        // SAFETY: transfer a valid owned native constructor/result handle into RAII.
        unsafe { Array::from_raw(raw) }
    }

    /// Copy complex64 values from row-major `[real, imaginary]` pairs.
    /// Shape counts complex elements, rather than individual components.
    /// The source slice may be released as soon as this constructor returns.
    pub fn from_complex64_slice(data: &[[f32; 2]], shape: &[i32]) -> Result<Self> {
        validate_host_shape(data.len(), shape)?;
        // SAFETY: contiguous real/imaginary f32 pairs have the interleaved
        // representation required by MLX complex64 (std::complex<float>).
        // Shape matches the number of complete pairs, and native copies data
        // synchronously; no Rust borrow is retained by the array.
        let raw = unsafe {
            sys::mlx_array_new_data(
                data.as_ptr().cast(),
                shape.as_ptr(),
                shape.len() as c_int,
                DType::Complex64 as u32,
            )
        };
        // SAFETY: uniquely owned native constructor result, checked for null.
        unsafe { Array::from_raw(raw) }
    }

    /// New scalar `f32` array.
    pub fn from_f32(value: f32) -> Result<Self> {
        // SAFETY: plain constructor call.
        let raw = unsafe { sys::mlx_array_new_float32(value) };
        // SAFETY: transfer a valid owned native constructor/result handle into RAII.
        unsafe { Array::from_raw(raw) }
    }

    /// Adopt an owned raw handle (e.g. an op out-parameter result).
    ///
    /// # Safety
    /// A non-null handle must be valid and uniquely owned by the caller. This
    /// call transfers that ownership; no other owner may free the same handle.
    /// A null handle is allowed and returns [`Error::NullHandle`].
    ///
    /// ```compile_fail
    /// let raw = mlx_ffi::bindings::mlx_array { ctx: std::ptr::null_mut() };
    /// let _ = mlx_ffi::Array::from_raw(raw); // raw adoption requires unsafe
    /// ```
    pub unsafe fn from_raw(raw: sys::mlx_array) -> Result<Self> {
        if raw.ctx.is_null() {
            Err(Error::NullHandle)
        } else {
            Ok(Array { raw })
        }
    }

    /// Number of elements.
    pub fn size(&self) -> usize {
        // SAFETY: valid handle; `mlx_array_size` has no failure mode.
        unsafe { sys::mlx_array_size(self.raw) }
    }

    /// Number of dimensions.
    pub fn ndim(&self) -> usize {
        // SAFETY: valid handle.
        unsafe { sys::mlx_array_ndim(self.raw) }
    }

    /// Shape (element counts per dimension).
    pub fn shape(&self) -> Vec<usize> {
        let ndim = self.ndim();
        (0..ndim)
            .map(|d| {
                // SAFETY: valid handle, in-range dimension index.
                unsafe { sys::mlx_array_dim(self.raw, d as c_int) as usize }
            })
            .collect()
    }

    /// Element type.
    pub fn dtype(&self) -> DType {
        // SAFETY: valid handle. An unknown dtype is impossible while the
        // vendored pin and `DType` stay in sync.
        DType::try_from(unsafe { sys::mlx_array_dtype(self.raw) } as u32)
            .expect("mlx_dtype out of sync with DType")
    }

    /// Materialize this (possibly lazy) array.
    pub fn eval(&self) -> Result<()> {
        // SAFETY: valid handle; `mlx_array_eval` takes the handle by value.
        check(unsafe { sys::mlx_array_eval(self.raw) })
    }

    /// Whether the array has been evaluated and its data is available.
    /// Safe to call on lazy arrays.
    pub fn is_available(&self) -> Result<bool> {
        let mut avail = false;
        // SAFETY: valid out-target and handle; this documented internal
        // helper is safe on unevaluated arrays.
        check(unsafe { sys::_mlx_array_is_available(&mut avail, self.raw) })?;
        Ok(avail)
    }

    /// Value of a scalar `float32` array.
    pub fn item_f32(&self) -> Result<f32> {
        let mut out = 0.0f32;
        // SAFETY: `out` is a valid write target for the call.
        check(unsafe { sys::mlx_array_item_float32(&mut out, self.raw) })?;
        Ok(out)
    }

    /// Contiguous `f32` data of an **evaluated** array. Returns
    /// [`Error::NotEvaluated`] for lazy arrays instead of touching their
    /// (null) buffer: at the vendored pin, mlx-c's data accessors do not
    /// return NULL for unevaluated arrays, they dereference a null buffer.
    ///
    /// The borrow is tied to `&self`: the underlying buffer lives as long
    /// as the array handle, and MLX arrays are immutable once evaluated.
    pub fn data_f32(&self) -> Result<&[f32]> {
        self.contiguous_data(DType::Float32, sys::mlx_array_data_float32)
    }

    /// Borrow evaluated, row-contiguous F64 storage without numerical conversion.
    pub fn data_f64(&self) -> Result<&[f64]> {
        self.contiguous_data(DType::Float64, sys::mlx_array_data_float64)
    }

    /// Borrow evaluated, row-contiguous unsigned 32-bit integer storage.
    pub fn data_u32(&self) -> Result<&[u32]> {
        self.contiguous_data(DType::Uint32, sys::mlx_array_data_uint32)
    }

    /// Borrow evaluated, row-contiguous signed 32-bit integer storage.
    pub fn data_i32(&self) -> Result<&[i32]> {
        self.contiguous_data(DType::Int32, sys::mlx_array_data_int32)
    }

    /// Borrow evaluated, row-contiguous Boolean storage.
    pub fn data_bool(&self) -> Result<&[bool]> {
        self.contiguous_data(DType::Bool, sys::mlx_array_data_bool)
    }

    /// Borrow evaluated row-contiguous `u8` storage without conversion.
    pub fn data_u8(&self) -> Result<&[u8]> {
        self.contiguous_data(DType::Uint8, sys::mlx_array_data_uint8)
    }
    /// Borrow evaluated row-contiguous `u16` storage without conversion.
    pub fn data_u16(&self) -> Result<&[u16]> {
        self.contiguous_data(DType::Uint16, sys::mlx_array_data_uint16)
    }
    /// Borrow evaluated row-contiguous `u64` storage without conversion.
    pub fn data_u64(&self) -> Result<&[u64]> {
        self.contiguous_data(DType::Uint64, sys::mlx_array_data_uint64)
    }
    /// Borrow evaluated row-contiguous `i8` storage without conversion.
    pub fn data_i8(&self) -> Result<&[i8]> {
        self.contiguous_data(DType::Int8, sys::mlx_array_data_int8)
    }
    /// Borrow evaluated row-contiguous `i16` storage without conversion.
    pub fn data_i16(&self) -> Result<&[i16]> {
        self.contiguous_data(DType::Int16, sys::mlx_array_data_int16)
    }
    /// Borrow evaluated row-contiguous `i64` storage without conversion.
    pub fn data_i64(&self) -> Result<&[i64]> {
        self.contiguous_data(DType::Int64, sys::mlx_array_data_int64)
    }
    /// Borrow evaluated row-contiguous F16 bit patterns without conversion.
    pub fn data_f16_bits(&self) -> Result<&[u16]> {
        self.contiguous_data(DType::Float16, f16_bits_data)
    }
    /// Borrow evaluated row-contiguous BF16 bit patterns without conversion.
    pub fn data_bf16_bits(&self) -> Result<&[u16]> {
        self.contiguous_data(DType::BFloat16, sys::mlx_array_data_bfloat16)
    }
    /// Borrow evaluated row-contiguous complex64 as `[real, imaginary]` pairs.
    pub fn data_complex64(&self) -> Result<&[[f32; 2]]> {
        self.contiguous_data(DType::Complex64, complex_pairs_data)
    }
    fn contiguous_data<T>(
        &self,
        dtype: DType,
        accessor: unsafe extern "C" fn(sys::mlx_array) -> *const T,
    ) -> Result<&[T]> {
        if self.dtype() != dtype {
            return Err(Error::DTypeMismatch);
        }
        if !self.is_available()? {
            return Err(Error::NotEvaluated);
        }
        if self.size() == 0 {
            return Ok(&[]);
        }
        let shape = self.shape();
        // SAFETY: a valid array exposes ndim stride entries for its lifetime.
        let strides = if shape.is_empty() {
            &[]
        } else {
            // SAFETY: non-scalar valid array has ndim initialized stride entries.
            unsafe { slice::from_raw_parts(sys::mlx_array_strides(self.raw), shape.len()) }
        };
        let mut expected = 1usize;
        for (&dimension, &stride) in shape.iter().zip(strides).rev() {
            if dimension > 1 && stride != expected {
                return Err(Error::NotContiguous);
            }
            expected = expected.checked_mul(dimension).ok_or(Error::InvalidShape)?;
        }
        // SAFETY: valid, evaluated storage; the private callers pair T with
        // its matching native dtype/accessor. Row-contiguity was checked.
        let ptr = unsafe { accessor(self.raw) };
        if ptr.is_null() {
            return Err(Error::NullHandle);
        }
        // SAFETY: mlx-c guarantees `size()` elements, readable for the
        // lifetime of the handle (and the borrow).
        Ok(unsafe { slice::from_raw_parts(ptr, self.size()) })
    }

    /// Raw handle, for tests and future op wrappers.
    pub fn as_raw(&self) -> sys::mlx_array {
        self.raw
    }
}

impl Clone for Array {
    fn clone(&self) -> Self {
        let mut raw = sys::mlx_array {
            ctx: std::ptr::null_mut(),
        };
        // SAFETY: `raw` is a valid out-target; source handle is valid.
        let status = unsafe { sys::mlx_array_set(&mut raw, self.raw) };
        if status != 0 || raw.ctx.is_null() {
            // SAFETY: best-effort free of an owned handle.
            unsafe { sys::mlx_array_free(raw) };
            panic!("mlx_array_set failed with status {status}");
        }
        Array { raw }
    }
}

impl Drop for Array {
    fn drop(&mut self) {
        // SAFETY: we own exactly one reference to this handle.
        // Status is ignored: failing a destructor is worse than leaking.
        unsafe { sys::mlx_array_free(self.raw) };
    }
}

impl fmt::Debug for Array {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Array")
            .field("shape", &self.shape())
            .field("dtype", &self.dtype())
            .finish()
    }
}

/// An owned MLX device.
pub struct Device {
    raw: sys::mlx_device,
}

impl Device {
    /// New device of `kind` at `index`.
    pub fn new(kind: DeviceType, index: c_int) -> Result<Self> {
        // SAFETY: plain constructor call.
        let raw = unsafe { sys::mlx_device_new_type(kind as u32, index) };
        if raw.ctx.is_null() {
            return Err(Error::NullHandle);
        }
        Ok(Device { raw })
    }

    /// The process-wide default device (owned handle).
    pub fn get_default() -> Result<Self> {
        let mut raw = sys::mlx_device {
            ctx: std::ptr::null_mut(),
        };
        // SAFETY: valid out-target; status-checked.
        check(unsafe { sys::mlx_get_default_device(&mut raw) })?;
        if raw.ctx.is_null() {
            return Err(Error::NullHandle);
        }
        Ok(Device { raw })
    }

    /// Make this the process-wide default device.
    pub fn set_as_default(&self) -> Result<()> {
        // SAFETY: valid handle.
        check(unsafe { sys::mlx_set_default_device(self.raw) })
    }

    /// Device kind.
    pub fn kind(&self) -> Result<DeviceType> {
        let mut ty = 0u32;
        // SAFETY: valid out-target and handle.
        check(unsafe { sys::mlx_device_get_type(&mut ty, self.raw) })?;
        Ok(match ty {
            1 => DeviceType::Gpu,
            _ => DeviceType::Cpu,
        })
    }

    /// Device index within its kind.
    pub fn index(&self) -> Result<c_int> {
        let mut idx = 0;
        // SAFETY: valid out-target and handle.
        check(unsafe { sys::mlx_device_get_index(&mut idx, self.raw) })?;
        Ok(idx)
    }

    /// Number of available devices of `kind`.
    pub fn count(kind: DeviceType) -> Result<c_int> {
        let mut n = 0;
        // SAFETY: valid out-target.
        check(unsafe { sys::mlx_device_count(&mut n, kind as u32) })?;
        Ok(n)
    }

    /// Whether this device is usable on this host.
    pub fn is_available(&self) -> Result<bool> {
        let mut avail = false;
        // SAFETY: valid out-target and handle.
        check(unsafe { sys::mlx_device_is_available(&mut avail, self.raw) })?;
        Ok(avail)
    }

    /// Handle equality (same kind and index).
    pub fn equals(&self, other: &Device) -> bool {
        // SAFETY: both handles valid; `mlx_device_equal` has no failure mode.
        unsafe { sys::mlx_device_equal(self.raw, other.raw) }
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        // SAFETY: owned handle; status ignored in destructor.
        unsafe { sys::mlx_device_free(self.raw) };
    }
}

impl fmt::Debug for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Device")
            .field("kind", &self.kind())
            .field("index", &self.index())
            .finish()
    }
}

/// An owned MLX stream. **Thread-affine**: must be used from the thread
/// that created it (per mlx/c/stream.h); this type is `!Send + !Sync`.
pub struct Stream {
    raw: sys::mlx_stream,
}

impl Stream {
    /// New stream on `device`. Affine to the calling thread.
    pub fn new(device: &Device) -> Result<Self> {
        // SAFETY: valid device handle.
        let raw = unsafe { sys::mlx_stream_new_device(device.raw) };
        if raw.ctx.is_null() {
            return Err(Error::NullHandle);
        }
        Ok(Stream { raw })
    }

    /// The default stream on `device` (owned handle).
    pub fn get_default(device: &Device) -> Result<Self> {
        let mut raw = sys::mlx_stream {
            ctx: std::ptr::null_mut(),
        };
        // SAFETY: valid out-target and device handle.
        check(unsafe { sys::mlx_get_default_stream(&mut raw, device.raw) })?;
        if raw.ctx.is_null() {
            return Err(Error::NullHandle);
        }
        Ok(Stream { raw })
    }

    /// Block until all work enqueued on this stream has completed.
    pub fn synchronize(&self) -> Result<()> {
        // SAFETY: valid handle.
        check(unsafe { sys::mlx_synchronize(self.raw) })
    }

    /// The device this stream runs on.
    pub fn device(&self) -> Result<Device> {
        let mut raw = sys::mlx_device {
            ctx: std::ptr::null_mut(),
        };
        // SAFETY: valid out-target and stream handle.
        check(unsafe { sys::mlx_stream_get_device(&mut raw, self.raw) })?;
        if raw.ctx.is_null() {
            return Err(Error::NullHandle);
        }
        Ok(Device { raw })
    }

    /// Raw handle.
    pub fn as_raw(&self) -> sys::mlx_stream {
        self.raw
    }
}

/// Synchronize the default stream.
pub fn synchronize_default_stream() -> Result<()> {
    // SAFETY: takes no arguments.
    check(unsafe { sys::mlx_synchronize_default() })
}

impl Drop for Stream {
    fn drop(&mut self) {
        // SAFETY: owned handle; status ignored in destructor.
        unsafe { sys::mlx_stream_free(self.raw) };
    }
}

/// An owned `mlx_vector_array` (MLX's vector-of-arrays argument type,
/// used by closures and by multi-result ops such as `mlx_quantize`).
pub struct VectorArray {
    raw: sys::mlx_vector_array,
}

impl VectorArray {
    /// Build from [`Array`]s (handles are copied; inputs remain valid).
    pub fn from_arrays(arrays: &[Array]) -> Result<Self> {
        let raws: Vec<sys::mlx_array> = arrays.iter().map(|a| a.as_raw()).collect();
        // SAFETY: `raws` is a valid, length-matched buffer of handles.
        let raw = unsafe { sys::mlx_vector_array_new_data(raws.as_ptr(), raws.len()) };
        // SAFETY: transfer a valid owned native constructor/result handle into RAII.
        unsafe { VectorArray::from_raw(raw) }
    }

    /// Adopt an owned raw handle (e.g. an op out-parameter result).
    ///
    /// # Safety
    /// A non-null handle must be a valid, uniquely owned mlx_vector_array.
    /// Ownership transfers to this wrapper. Null returns [`Error::NullHandle`].
    ///
    /// ```compile_fail
    /// let raw = mlx_ffi::bindings::mlx_vector_array { ctx: std::ptr::null_mut() };
    /// let _ = mlx_ffi::VectorArray::from_raw(raw);
    /// ```
    pub unsafe fn from_raw(raw: sys::mlx_vector_array) -> Result<Self> {
        if raw.ctx.is_null() {
            Err(Error::NullHandle)
        } else {
            Ok(VectorArray { raw })
        }
    }

    /// Element count.
    pub fn len(&self) -> usize {
        // SAFETY: valid handle; no failure mode.
        unsafe { sys::mlx_vector_array_size(self.raw) }
    }

    /// Whether the vector is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Owned copy of the array at `idx`.
    pub fn get(&self, idx: usize) -> Result<Array> {
        let mut raw = sys::mlx_array {
            ctx: std::ptr::null_mut(),
        };
        // SAFETY: valid out-target and handle; an out-of-range index is
        // reported through the status return.
        check(unsafe { sys::mlx_vector_array_get(&mut raw, self.raw, idx) })?;
        // SAFETY: transfer a valid owned native constructor/result handle into RAII.
        unsafe { Array::from_raw(raw) }
    }

    /// Owned copies of all elements.
    pub fn to_arrays(&self) -> Result<Vec<Array>> {
        (0..self.len()).map(|i| self.get(i)).collect()
    }

    /// Consume the wrapper, yielding the raw handle (transfers ownership
    /// to the caller). Used by the closure trampoline to hand its
    /// result to mlx-c without a double free.
    fn into_raw(mut self) -> sys::mlx_vector_array {
        let raw = self.raw;
        self.raw.ctx = std::ptr::null_mut();
        mem::forget(self);
        raw
    }

    /// Raw handle.
    pub fn as_raw(&self) -> sys::mlx_vector_array {
        self.raw
    }
}

impl Drop for VectorArray {
    fn drop(&mut self) {
        if self.raw.ctx.is_null() {
            return;
        }
        // SAFETY: owned handle; status ignored in destructor.
        unsafe { sys::mlx_vector_array_free(self.raw) };
    }
}

/// The erased payload type behind [`Closure::wrap_fn`].
type ClosurePayload = std::cell::RefCell<Box<dyn FnMut(&[Array]) -> Vec<Array>>>;

/// An owned MLX closure (`mlx_closure`), a callable over
/// vector-of-arrays.
pub struct Closure {
    raw: sys::mlx_closure,
}

impl Closure {
    /// Wrap a Rust closure as an MLX closure.
    ///
    /// The boxed closure is owned by the MLX closure and freed with it
    /// (via the payload destructor). Panics inside `f` are caught at the
    /// FFI boundary and reported as a status error, never unwound into C.
    /// Reentrant invocation of the same `FnMut` payload returns an error.
    pub fn wrap_fn<F>(f: F) -> Result<Self>
    where
        F: FnMut(&[Array]) -> Vec<Array> + 'static,
    {
        // Double-box: `Box<dyn FnMut>` is a fat pointer, so box it again to
        // get a thin pointer that survives a round trip through `void*`.
        let payload: Box<ClosurePayload> = Box::new(std::cell::RefCell::new(Box::new(f)));

        // SAFETY: the payload pointer comes from `Box::into_raw` and is
        // released by `payload_dtor`, which mlx-c calls when the closure
        // is freed.
        let raw = unsafe {
            sys::mlx_closure_new_func_payload(
                Some(trampoline),
                Box::into_raw(payload) as *mut c_void,
                Some(payload_dtor),
            )
        };
        if raw.ctx.is_null() {
            return Err(Error::NullHandle);
        }
        Ok(Closure { raw })
    }

    /// Call the closure. Returns an owned result vector.
    pub fn apply(&self, input: &VectorArray) -> Result<VectorArray> {
        let mut res = sys::mlx_vector_array {
            ctx: std::ptr::null_mut(),
        };
        // SAFETY: valid out-target and handles; `input` is borrowed
        // (const by value) and remains owned by the caller.
        check(unsafe { sys::mlx_closure_apply(&mut res, self.raw, input.as_raw()) })?;
        // SAFETY: transfer a valid owned native constructor/result handle into RAII.
        unsafe { VectorArray::from_raw(res) }
    }

    /// Compile this closure with `mlx_compile` into an optimized
    /// equivalent (SPEC-1: the compiled-decode path's entry point).
    /// Shape specialization preserves callback shape checks by retracing for
    /// new shapes. `shapeless = true` returns a typed error: use
    /// [`Closure::compile_shapeless`] for the explicit native safety boundary.
    pub fn compile(&self, shapeless: bool) -> Result<Closure> {
        if shapeless {
            return Err(Error::ShapelessRequiresUnsafeApplication);
        }
        self.compile_native(false)
    }

    /// Compile a native shape-polymorphic graph. Construction is safe, but
    /// each application must uphold its graph's dynamic shape assumptions.
    /// Native cache hits bypass the original Rust callback and its validators.
    pub fn compile_shapeless(&self) -> Result<ShapelessClosure> {
        self.compile_native(true)
            .map(|inner| ShapelessClosure { inner })
    }

    fn compile_native(&self, shapeless: bool) -> Result<Closure> {
        let mut output = Closure {
            raw: sys::mlx_closure {
                ctx: std::ptr::null_mut(),
            },
        };
        // SAFETY: valid out-target; `self` is borrowed and remains owned
        // by the caller.
        check(unsafe { sys::mlx_compile(&mut output.raw, self.raw, shapeless) })?;
        if output.raw.ctx.is_null() {
            return Err(Error::NullHandle);
        }
        Ok(output)
    }

    /// Raw handle.
    pub fn as_raw(&self) -> sys::mlx_closure {
        self.raw
    }
}

/// Owned native shapeless compiled callable with explicit application safety.
/// It cannot be converted into a safely applicable generic [`Closure`].
pub struct ShapelessClosure {
    inner: Closure,
}

impl ShapelessClosure {
    /// Apply the native shapeless cache without retracing Rust validators.
    ///
    /// # Safety
    /// The caller must ensure every operation in the traced graph is valid
    /// for these actual input shapes, including captured index bounds,
    /// slice dimensions, reshapes and custom primitive requirements. Checks
    /// performed by the original callback on its first shape do not establish
    /// validity for another shape. The native runtime only keys on rank/dtype.
    ///
    /// ```compile_fail
    /// fn apply(f: &mlx_ffi::ShapelessClosure, input: &mlx_ffi::VectorArray) {
    ///     let _ = f.apply(input);
    /// }
    /// ```
    pub unsafe fn apply(&self, input: &VectorArray) -> Result<VectorArray> {
        self.inner.apply(input)
    }
}

impl Drop for Closure {
    fn drop(&mut self) {
        // SAFETY: owned handle; frees the Rust payload via its dtor.
        if !self.raw.ctx.is_null() {
            // SAFETY: this wrapper uniquely owns the non-null native closure.
            unsafe { sys::mlx_closure_free(self.raw) };
        }
    }
}

/// Payload destructor: drops the double-boxed Rust closure.
unsafe extern "C" fn payload_dtor(payload: *mut c_void) {
    // SAFETY: `payload` was produced by `Box::into_raw` in `wrap_fn`.
    // A captured user value may panic in Drop; never unwind through the C++
    // shared_ptr destructor. The payload allocation is still consumed once.
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: payload was allocated once by wrap_fn and ownership transfers
        // to this native destructor callback exactly once.
        drop(unsafe { Box::from_raw(payload as *mut ClosurePayload) });
    }));
}

/// Trampoline between mlx-c and a Rust closure.
///
/// Contract: `input` is borrowed (the caller retains ownership); `res` is
/// an out-target that receives an owned `mlx_vector_array` on success.
unsafe extern "C" fn trampoline(
    res: *mut sys::mlx_vector_array,
    input: sys::mlx_vector_array,
    payload: *mut c_void,
) -> c_int {
    // Unwinding into C is undefined behavior: catch everything.
    let outcome = catch_unwind(AssertUnwindSafe(|| -> Result<sys::mlx_vector_array> {
        // SAFETY: `payload` came from `wrap_fn`'s `Box::into_raw`.
        let cell = unsafe { &*(payload as *const ClosurePayload) };
        // Shared Rust access to Closure::apply may reenter through a captured
        // handle. Refuse that call before creating a second mutable F borrow.
        let mut f = cell.try_borrow_mut().map_err(|_| Error::Status(1))?;

        // Borrowed input: wrap it, read it, then `forget` the wrapper so
        // `Drop` never frees a vector the caller still owns.
        let borrowed = VectorArray { raw: input };
        let inputs = borrowed.to_arrays();
        mem::forget(borrowed);
        let inputs = inputs?;

        let outputs = f(&inputs);
        let owned = VectorArray::from_arrays(&outputs)?;
        Ok(owned.into_raw())
    }));
    match outcome {
        Ok(Ok(raw)) => {
            // SAFETY: `res` is mlx-c's out-target for this call.
            unsafe { *res = raw };
            0
        }
        Ok(Err(e)) => {
            eprintln!("mlx-ffi: closure failed: {e}");
            1
        }
        Err(panic) => {
            eprintln!("mlx-ffi: closure panicked: {panic:?}");
            1
        }
    }
}
