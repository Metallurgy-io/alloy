//! Dtype-general native array creation with explicit execution streams.
use super::{OperationError, OperationResult, PendingArray};
use crate::{Array, DType, Stream, bindings as sys};

/// Broadcast values into the requested shape and explicitly cast to `dtype`.
/// Values remain native arrays; MLX owns broadcasting and conversion semantics.
pub fn full(
    shape: &[i32],
    values: &Array,
    dtype: DType,
    stream: &Stream,
) -> OperationResult<Array> {
    let mut output = PendingArray::new();
    // SAFETY: readable shape slice, live borrowed values/stream and unique
    // output. MLX validates shape, broadcasting and dtype before evaluation.
    let status = unsafe {
        sys::mlx_full(
            &mut output.raw,
            shape.as_ptr(),
            shape.len(),
            values.as_raw(),
            dtype as u32,
            stream.as_raw(),
        )
    };
    output.finish(status)
}

/// Create native zeros with explicit dtype, including scalar/empty shapes.
pub fn zeros(shape: &[i32], dtype: DType, stream: &Stream) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: readable shape and uniquely owned output; native shape validation.
    let status = unsafe {
        sys::mlx_zeros(
            &mut out.raw,
            shape.as_ptr(),
            shape.len(),
            dtype as u32,
            stream.as_raw(),
        )
    };
    out.finish(status)
}
/// Create native ones with explicit dtype.
pub fn ones(shape: &[i32], dtype: DType, stream: &Stream) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: readable shape and uniquely owned output; native shape validation.
    let status = unsafe {
        sys::mlx_ones(
            &mut out.raw,
            shape.as_ptr(),
            shape.len(),
            dtype as u32,
            stream.as_raw(),
        )
    };
    out.finish(status)
}
/// Fill another array's shape with native broadcast values and explicit dtype.
pub fn full_like(
    input: &Array,
    values: &Array,
    dtype: DType,
    stream: &Stream,
) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: live borrowed input/value/stream handles and unique result.
    let status = unsafe {
        sys::mlx_full_like(
            &mut out.raw,
            input.as_raw(),
            values.as_raw(),
            dtype as u32,
            stream.as_raw(),
        )
    };
    out.finish(status)
}
/// Zeros matching shape; omitted dtype preserves the native input dtype.
pub fn zeros_like(input: &Array, dtype: Option<DType>, stream: &Stream) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: live borrowed handles, fixed dtype and unique result.
    let status = unsafe {
        match dtype {
            Some(dtype) => sys::mlx_zeros_like_dtype(
                &mut out.raw,
                input.as_raw(),
                dtype as u32,
                stream.as_raw(),
            ),
            None => sys::mlx_zeros_like(&mut out.raw, input.as_raw(), stream.as_raw()),
        }
    };
    out.finish(status)
}
/// Ones matching shape; omitted dtype preserves the native input dtype.
pub fn ones_like(input: &Array, dtype: Option<DType>, stream: &Stream) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: live borrowed handles, fixed dtype and unique result.
    let status = unsafe {
        match dtype {
            Some(dtype) => sys::mlx_ones_like_dtype(
                &mut out.raw,
                input.as_raw(),
                dtype as u32,
                stream.as_raw(),
            ),
            None => sys::mlx_ones_like(&mut out.raw, input.as_raw(), stream.as_raw()),
        }
    };
    out.finish(status)
}
/// Native numeric range with an explicitly selected dtype.
/// Reject a negative computed size below C int's range, which would otherwise
/// reach an undefined floating-to-integer conversion in MLX0.32.5.
pub fn arange(
    start: f64,
    stop: f64,
    step: f64,
    dtype: DType,
    stream: &Stream,
) -> OperationResult<Array> {
    if start.is_finite()
        && stop.is_finite()
        && step != 0.
        && ((stop - start) / step).ceil() < f64::from(i32::MIN)
    {
        return Err(OperationError::InvalidInput(
            "arange negative length exceeds native integer conversion",
        ));
    }
    let mut out = PendingArray::new();
    // SAFETY: scalar metadata; dangerous negative float-to-int conversion is
    // excluded. Native rejects zero step, NaN, infinite bounds and large sizes.
    let status = unsafe {
        sys::mlx_arange(
            &mut out.raw,
            start,
            stop,
            step,
            dtype as u32,
            stream.as_raw(),
        )
    };
    out.finish(status)
}
/// Native evenly spaced samples with explicit endpoint policy and dtype.
pub fn linspace(
    start: f64,
    stop: f64,
    count: i32,
    endpoint: bool,
    dtype: DType,
    stream: &Stream,
) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: scalar metadata and unique owned result. Native validates count.
    let status = unsafe {
        sys::mlx_linspace_endpoint(
            &mut out.raw,
            start,
            stop,
            count,
            endpoint,
            dtype as u32,
            stream.as_raw(),
        )
    };
    out.finish(status)
}
/// Native rectangular identity with a diagonal offset. Reject minimum i32:
/// upstream negates the offset, which is undefined for that value.
pub fn eye(
    rows: i32,
    columns: i32,
    offset: i32,
    dtype: DType,
    stream: &Stream,
) -> OperationResult<Array> {
    if offset == i32::MIN {
        return Err(OperationError::InvalidInput(
            "eye offset cannot be negated by native integer arithmetic",
        ));
    }
    let mut out = PendingArray::new();
    // SAFETY: scalar dimensions/offset and unique result; negation is safe.
    let status = unsafe {
        sys::mlx_eye(
            &mut out.raw,
            rows,
            columns,
            offset,
            dtype as u32,
            stream.as_raw(),
        )
    };
    out.finish(status)
}
/// Native square identity, preserving native dimension and dtype validation.
pub fn identity(size: i32, dtype: DType, stream: &Stream) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: scalar metadata and unique owned result.
    let status = unsafe { sys::mlx_identity(&mut out.raw, size, dtype as u32, stream.as_raw()) };
    out.finish(status)
}
