//! Native diagonal and triangular operations with guarded offset arithmetic.
use super::{OperationError, OperationResult, PendingArray};
use crate::{Array, DType, Stream, bindings as sys};

fn offset_valid(offset: i32) -> OperationResult<()> {
    if offset == i32::MIN {
        return Err(OperationError::InvalidInput(
            "diagonal offset cannot be negated by native integer arithmetic",
        ));
    }
    Ok(())
}

/// Extract a diagonal on explicit native axes. Negative axes and ordinary
/// out-of-range offsets retain native semantics. Minimum i32 is rejected
/// before native signed negation; native validates ranks and axes.
pub fn diagonal(
    input: &Array,
    offset: i32,
    axis1: i32,
    axis2: i32,
    stream: &Stream,
) -> OperationResult<Array> {
    offset_valid(offset)?;
    let mut out = PendingArray::new();
    // SAFETY: live borrowed handles and unique result. Offset negation is
    // checked; native validates axes before shape metadata access.
    let status = unsafe {
        sys::mlx_diagonal(
            &mut out.raw,
            input.as_raw(),
            offset,
            axis1,
            axis2,
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// Construct a diagonal matrix from a vector,or extract from a matrix.
/// Rank/offset rules stay native; vector width plus abs(offset) is checked
/// before native signed addition. Other input ranks return native errors.
pub fn diag(input: &Array, offset: i32, stream: &Stream) -> OperationResult<Array> {
    offset_valid(offset)?;
    if input.ndim() == 1
        && (input.size() as u64 + i64::from(offset).unsigned_abs()) > i32::MAX as u64
    {
        return Err(OperationError::InvalidInput(
            "diagonal matrix width exceeds native integer arithmetic",
        ));
    }
    let mut out = PendingArray::new();
    // SAFETY: borrowed handles,checked signed offset/dimension arithmetic and
    // unique result. Native validates input rank before remaining shape reads.
    let status = unsafe { sys::mlx_diag(&mut out.raw, input.as_raw(), offset, stream.as_raw()) };
    out.finish(status)
}

/// Sum a native diagonal,with optional explicit reduction dtype. None uses
/// the input dtype before native sum promotion,including Bool->I32.
pub fn trace(
    input: &Array,
    offset: i32,
    axis1: i32,
    axis2: i32,
    dtype: Option<DType>,
    stream: &Stream,
) -> OperationResult<Array> {
    offset_valid(offset)?;
    let mut out = PendingArray::new();
    // SAFETY: borrowed handles and unique result;offset negation checked.
    // Native validates rank/axes and casts only when explicitly requested.
    let status = unsafe {
        sys::mlx_trace_axes(
            &mut out.raw,
            input.as_raw(),
            offset,
            axis1,
            axis2,
            dtype.unwrap_or_else(|| input.dtype()) as u32,
            stream.as_raw(),
        )
    };
    out.finish(status)
}

fn triangle_arithmetic(columns: i32, offset: i64) -> OperationResult<()> {
    if i32::try_from(-offset).is_err() || i32::try_from(i64::from(columns) - offset).is_err() {
        return Err(OperationError::InvalidInput(
            "triangular offset exceeds native integer arithmetic",
        ));
    }
    Ok(())
}

/// Native lower-triangle mask with explicit dimensions,offset and dtype.
pub fn tri(
    rows: i32,
    columns: i32,
    offset: i32,
    dtype: DType,
    stream: &Stream,
) -> OperationResult<Array> {
    triangle_arithmetic(columns, i64::from(offset))?;
    let mut out = PendingArray::new();
    // SAFETY: signed negation/subtraction used by native arange is checked;
    // scalar dimensions/dtype,live stream and unique owned result.
    let status = unsafe {
        sys::mlx_tri(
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

/// Retain the native lower triangle across the final two dimensions.
pub fn tril(input: &Array, offset: i32, stream: &Stream) -> OperationResult<Array> {
    if input.ndim() >= 2 {
        triangle_arithmetic(*input.shape().last().unwrap() as i32, i64::from(offset))?;
    }
    let mut out = PendingArray::new();
    // SAFETY: native validates rank;triangular arithmetic prechecked for valid
    // ranks. Borrowed handles and unique output.
    let status = unsafe { sys::mlx_tril(&mut out.raw, input.as_raw(), offset, stream.as_raw()) };
    out.finish(status)
}

/// Retain the native upper triangle. Native offset-1 and subsequent mask
/// negation/subtraction are checked in wider arithmetic before FFI.
pub fn triu(input: &Array, offset: i32, stream: &Stream) -> OperationResult<Array> {
    if input.ndim() >= 2 {
        let mask_offset = i64::from(offset) - 1;
        if i32::try_from(mask_offset).is_err() {
            return Err(OperationError::InvalidInput(
                "upper triangular offset subtraction overflows",
            ));
        }
        triangle_arithmetic(*input.shape().last().unwrap() as i32, mask_offset)?;
    }
    let mut out = PendingArray::new();
    // SAFETY: native validates rank;all mask offset arithmetic prechecked.
    let status = unsafe { sys::mlx_triu(&mut out.raw, input.as_raw(), offset, stream.as_raw()) };
    out.finish(status)
}
