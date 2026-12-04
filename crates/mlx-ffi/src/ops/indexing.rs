//! Shared indexing. MLX's gather kernels assume in-range indices, so arbitrary
//! user indices are validated once before they can enter a safe take operation.
//! Argsort-produced indices carry that proof without a host observation.
use super::{
    OperationError, OperationResult, PendingArray,
    native::{Binary, Reduction, Unary},
};
use crate::{Array, DType, Stream, bindings as sys};

/// Owned integer indices proven valid for an axis extent. Negative signed
/// indices use native wrapping within `[-extent, extent)`. No mutable access
/// is exposed. This type is worker-local, like its owned native array.
pub struct Indices {
    array: Array,
    extent: usize,
}

impl Indices {
    /// Upload caller-owned token/index metadata with a host-side range proof.
    /// No numerical array is read back and no native evaluation is required.
    pub fn from_u32_slice(values: &[u32], extent: usize) -> OperationResult<Self> {
        if extent > i32::MAX as usize
            || values.len() > i32::MAX as usize
            || values.iter().any(|&value| value as usize >= extent)
        {
            return Err(OperationError::InvalidInput(
                "index metadata exceeds its axis extent",
            ));
        }
        Ok(Self {
            array: Array::from_u32_slice(values, &[values.len() as i32])?,
            extent,
        })
    }

    /// Narrow a proven vector to a prefix without observing its values.
    pub fn prefix(&self, count: usize, stream: &Stream) -> OperationResult<Self> {
        if self.array.ndim() != 1 || count > self.array.size() || count > i32::MAX as usize {
            return Err(OperationError::InvalidInput("invalid proven-index prefix"));
        }
        Ok(Self {
            array: slice(&self.array, &[0], &[count as i32], &[1], stream)?,
            extent: self.extent,
        })
    }

    /// Reshape owned index metadata without changing its values or range proof.
    pub fn reshaped(&self, shape: &[i32], stream: &Stream) -> OperationResult<Self> {
        Ok(Self {
            array: reshape(&self.array, shape, stream)?,
            extent: self.extent,
        })
    }

    /// Keep a prefix of each final-axis row while preserving the range proof.
    pub(crate) fn last_axis_prefix(&self, count: usize, stream: &Stream) -> OperationResult<Self> {
        let shape = self.array.shape();
        if shape.is_empty() || count > *shape.last().unwrap() || count > i32::MAX as usize {
            return Err(OperationError::InvalidInput(
                "invalid proven-index row prefix",
            ));
        }
        let start = vec![0; shape.len()];
        let mut stop: Vec<i32> = shape.iter().map(|&n| n as i32).collect();
        *stop.last_mut().unwrap() = count as i32;
        Ok(Self {
            array: slice(&self.array, &start, &stop, &vec![1; shape.len()], stream)?,
            extent: self.extent,
        })
    }

    /// Bound a native unsigned scalar before it enters a gather. Return the
    /// original range predicate too, so an invalid result can never commit.
    pub(super) fn bounded_scalar(
        array: Array,
        extent: usize,
        stream: &Stream,
    ) -> OperationResult<(Self, Array)> {
        if array.dtype() != DType::Uint32
            || array.ndim() != 0
            || extent == 0
            || extent > i32::MAX as usize
        {
            return Err(OperationError::InvalidInput(
                "invalid native scalar index metadata",
            ));
        }
        let upper = Array::from_u32_slice(&[extent as u32], &[])?;
        let in_range = Binary::Less.apply(&array, &upper, stream)?;
        let last = Array::from_u32_slice(&[(extent - 1) as u32], &[])?;
        let array = Binary::Minimum.apply(&array, &last, stream)?;
        Ok((Self { array, extent }, in_range))
    }

    /// Validate arbitrary integer indices using native comparisons and one
    /// reduced Boolean observation. Retain the evaluated source array so the
    /// range proof survives input-handle drops. This is an explicit evaluation
    /// boundary; use [`argsort`] for native-proven indices without that boundary.
    pub fn checked(array: Array, extent: usize, stream: &Stream) -> OperationResult<Self> {
        if extent > i32::MAX as usize {
            return Err(OperationError::InvalidInput(
                "index extent exceeds native dimension range",
            ));
        }
        let signed = match array.dtype() {
            DType::Int8 | DType::Int16 | DType::Int32 | DType::Int64 => true,
            DType::Uint8 | DType::Uint16 | DType::Uint32 | DType::Uint64 => false,
            _ => {
                return Err(OperationError::InvalidInput(
                    "indices must have an integer dtype",
                ));
            }
        };
        let bound = Array::from_u32_slice(&[extent as u32], &[])?;
        let bound = super::astype(
            &bound,
            if signed { DType::Int64 } else { DType::Uint64 },
            stream,
        )?;
        let upper = Binary::Less.apply(&array, &bound, stream)?;
        let valid = if signed {
            let lower = Unary::Negative.apply(&bound, stream)?;
            Binary::LogicalAnd.apply(
                &Binary::GreaterEqual.apply(&array, &lower, stream)?,
                &upper,
                stream,
            )?
        } else {
            upper
        };
        let valid = Reduction::All.apply(&valid, None, false, stream)?;
        valid.eval()?;
        if !valid.data_bool()?[0] {
            return Err(OperationError::InvalidInput("index is out of bounds"));
        }
        Ok(Self { array, extent })
    }

    /// Borrow the native index array for serialization or diagnostics.
    pub fn array(&self) -> &Array {
        &self.array
    }

    /// Axis extent for which the indices have a valid range proof.
    pub fn extent(&self) -> usize {
        self.extent
    }
}

fn extent(input: &Array, axis: Option<i32>) -> OperationResult<usize> {
    match axis {
        None => Ok(input.size()),
        Some(axis) => {
            let rank = input.ndim() as i64;
            let normalized = if axis < 0 {
                axis as i64 + rank
            } else {
                axis as i64
            };
            if normalized < 0 || normalized >= rank {
                return Err(OperationError::InvalidInput("index axis is out of range"));
            }
            Ok(input.shape()[normalized as usize])
        }
    }
}

fn validate_slice(
    input: &Array,
    start: &[i32],
    stop: &[i32],
    strides: &[i32],
) -> OperationResult<()> {
    let shape = input.shape();
    if start.len() != shape.len() || stop.len() != shape.len() || strides.len() != shape.len() {
        return Err(OperationError::InvalidInput(
            "slice metadata must match input rank",
        ));
    }
    for (((n, s), e), step) in shape.iter().zip(start).zip(stop).zip(strides) {
        if *step == 0 || *step == i32::MIN {
            return Err(OperationError::InvalidInput(
                "slice stride is zero or cannot be negated natively",
            ));
        }
        // Native normalize_slice uses signed 32-bit arithmetic, including
        // span + abs(stride) - 1. Check its intermediates in wider metadata
        // arithmetic before calling it; no tensor values are computed here.
        let n = *n as i64;
        let s = if *s < 0 { *s as i64 + n } else { *s as i64 };
        let e = if *e < 0 { *e as i64 + n } else { *e as i64 };
        let span = if *step < 0 {
            let st = s.min(n - 1);
            st - e.max(-1).min(st)
        } else {
            let st = s.clamp(0, n);
            e.clamp(0, n).max(st) - st
        };
        if span + (*step as i64).abs() > i32::MAX as i64 {
            return Err(OperationError::InvalidInput(
                "slice metadata would overflow native dimension arithmetic",
            ));
        }
    }
    Ok(())
}

/// Gather native elements using range-proven indices. `None` flattens the
/// input first, as in the C++ no-axis overload. No index readback occurs here.
pub fn take(
    input: &Array,
    indices: &Indices,
    axis: Option<i32>,
    stream: &Stream,
) -> OperationResult<Array> {
    if extent(input, axis)? != indices.extent {
        return Err(OperationError::InvalidInput(
            "index range proof belongs to another extent",
        ));
    }
    let mut out = PendingArray::new();
    // SAFETY: live inputs, matching proven index bounds, and owned output.
    let status = unsafe {
        match axis {
            None => sys::mlx_take(
                &mut out.raw,
                input.as_raw(),
                indices.array.as_raw(),
                stream.as_raw(),
            ),
            Some(axis) => sys::mlx_take_axis(
                &mut out.raw,
                input.as_raw(),
                indices.array.as_raw(),
                axis,
                stream.as_raw(),
            ),
        }
    };
    out.finish(status)
}

/// Native argsort with owned, range-proven uint32 indices. `None` sorts the
/// flattened input. MLX controls ordering and tie behavior; no host validation
/// or evaluation is required for these indices.
pub fn argsort(input: &Array, axis: Option<i32>, stream: &Stream) -> OperationResult<Indices> {
    let extent = extent(input, axis)?;
    let mut out = PendingArray::new();
    // SAFETY: borrowed input/stream and unique output; native argsort produces
    // indices bounded by the validated axis extent.
    let status = unsafe {
        match axis {
            None => sys::mlx_argsort(&mut out.raw, input.as_raw(), stream.as_raw()),
            Some(axis) => {
                sys::mlx_argsort_axis(&mut out.raw, input.as_raw(), axis, stream.as_raw())
            }
        }
    };
    Ok(Indices {
        array: out.finish(status)?,
        extent,
    })
}

/// Native argmin with owned range-proven indices. Empty inputs are refused
/// before native reduction; ties and NaNs follow MLX. No values are observed.
pub fn argmin(
    input: &Array,
    axis: Option<i32>,
    keepdims: bool,
    stream: &Stream,
) -> OperationResult<Indices> {
    let extent = extent(input, axis)?;
    if input.size() == 0 || extent == 0 {
        return Err(OperationError::InvalidInput(
            "argmin requires nonempty input",
        ));
    }
    let mut out = PendingArray::new();
    // SAFETY: live borrowed handles and unique output. Validated nonempty
    // reduction axis proves every returned index is in [0, extent).
    let status = unsafe {
        match axis {
            None => sys::mlx_argmin(&mut out.raw, input.as_raw(), keepdims, stream.as_raw()),
            Some(axis) => sys::mlx_argmin_axis(
                &mut out.raw,
                input.as_raw(),
                axis,
                keepdims,
                stream.as_raw(),
            ),
        }
    };
    Ok(Indices {
        array: out.finish(status)?,
        extent,
    })
}

/// Dtype-general reshape, including native inferred-dimension semantics.
pub fn reshape(input: &Array, shape: &[i32], stream: &Stream) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live input/stream, readable shape, owned output slot.
    let status = unsafe {
        sys::mlx_reshape(
            &mut out.raw,
            input.as_raw(),
            shape.as_ptr(),
            shape.len(),
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// Native dtype-general transpose. `None` reverses axes; an explicit
/// permutation retains MLX negative-axis normalization and validation.
pub fn transpose(input: &Array, axes: Option<&[i32]>, stream: &Stream) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: live borrowed handles and readable optional permutation. Native
    // validates its axes before constructing the owned view graph.
    let status = unsafe {
        match axes {
            None => sys::mlx_transpose(&mut out.raw, input.as_raw(), stream.as_raw()),
            Some(axes) => sys::mlx_transpose_axes(
                &mut out.raw,
                input.as_raw(),
                axes.as_ptr(),
                axes.len(),
                stream.as_raw(),
            ),
        }
    };
    out.finish(status)
}

/// Native dtype-general concatenation with upstream promotion and axis rules.
/// Borrow the array list while MLX retains each dependency in the result.
pub fn concatenate(inputs: &[Array], axis: i32, stream: &Stream) -> OperationResult<Array> {
    let vector = crate::VectorArray::from_arrays(inputs)?;
    let mut out = PendingArray::new();
    // SAFETY: owned vector retains all array handles through the call. Native
    // validates nonempty list, axis and matching dimensions.
    let status =
        unsafe { sys::mlx_concatenate_axis(&mut out.raw, vector.as_raw(), axis, stream.as_raw()) };
    out.finish(status)
}

/// Insert singleton dimensions at native normalized output axes. Empty axes
/// preserve the input; duplicate or out-of-range axes return native errors.
pub fn expand_dims(input: &Array, axes: &[i32], stream: &Stream) -> OperationResult<Array> {
    if input
        .ndim()
        .checked_add(axes.len())
        .is_none_or(|rank| rank > i32::MAX as usize)
    {
        return Err(OperationError::InvalidInput(
            "expanded rank exceeds native integer range",
        ));
    }
    let mut out = PendingArray::new();
    // SAFETY: live borrowed input/stream, readable axes and checked output
    // rank. Native normalizes and validates axes before output shape access.
    let status = unsafe {
        sys::mlx_expand_dims_axes(
            &mut out.raw,
            input.as_raw(),
            axes.as_ptr(),
            axes.len(),
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// Remove all singleton axes (`None`) or only an explicit list. An empty list
/// is distinct from omitted axes and returns the native unchanged-shape form.
pub fn squeeze(input: &Array, axes: Option<&[i32]>, stream: &Stream) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: readable optional axis slice and live borrowed handles. Native
    // validates each explicit axis before accessing shape metadata.
    let status = unsafe {
        match axes {
            None => sys::mlx_squeeze(&mut out.raw, input.as_raw(), stream.as_raw()),
            Some(axes) => sys::mlx_squeeze_axes(
                &mut out.raw,
                input.as_raw(),
                axes.as_ptr(),
                axes.len(),
                stream.as_raw(),
            ),
        }
    };
    out.finish(status)
}
/// Collapse a native inclusive axis interval. Native clamping and scalar
/// behavior are preserved, including out-of-range interval errors.
pub fn flatten(input: &Array, start: i32, end: i32, stream: &Stream) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: scalar axis metadata and live handles; native validates interval.
    let status =
        unsafe { sys::mlx_flatten(&mut out.raw, input.as_raw(), start, end, stream.as_raw()) };
    out.finish(status)
}
/// Move one native axis without changing the relative order of the others.
pub fn moveaxis(
    input: &Array,
    source: i32,
    destination: i32,
    stream: &Stream,
) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: native checks both axes before vector/shape indexing.
    let status = unsafe {
        sys::mlx_moveaxis(
            &mut out.raw,
            input.as_raw(),
            source,
            destination,
            stream.as_raw(),
        )
    };
    out.finish(status)
}
/// Swap two axes with native negative-axis normalization and validation.
pub fn swapaxes(input: &Array, first: i32, second: i32, stream: &Stream) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: native validates both axes before permutation indexing.
    let status =
        unsafe { sys::mlx_swapaxes(&mut out.raw, input.as_raw(), first, second, stream.as_raw()) };
    out.finish(status)
}
/// Repeat elements along an axis; `None` selects the native flattened form.
pub fn repeat(
    input: &Array,
    repeats: i32,
    axis: Option<i32>,
    stream: &Stream,
) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: native validates axis/repeats and checks expanded dimensions
    // using int64 arithmetic before narrowing. Borrowed live handles.
    let status = unsafe {
        match axis {
            Some(axis) => {
                sys::mlx_repeat_axis(&mut out.raw, input.as_raw(), repeats, axis, stream.as_raw())
            }
            None => sys::mlx_repeat(&mut out.raw, input.as_raw(), repeats, stream.as_raw()),
        }
    };
    out.finish(status)
}
/// Tile with native leading-axis extension and checked output dimensions.
pub fn tile(input: &Array, repetitions: &[i32], stream: &Stream) -> OperationResult<Array> {
    if input.ndim().max(repetitions.len()) > i32::MAX as usize / 2 {
        return Err(OperationError::InvalidInput(
            "tile expanded rank exceeds native integer range",
        ));
    }
    let mut out = PendingArray::new();
    // SAFETY: readable repetitions and live handles. Native computes expanded
    // dimensions in int64 and validates constructed shapes.
    let status = unsafe {
        sys::mlx_tile(
            &mut out.raw,
            input.as_raw(),
            repetitions.as_ptr(),
            repetitions.len(),
            stream.as_raw(),
        )
    };
    out.finish(status)
}
/// Stack equal-shaped arrays on a newly inserted native axis. Dtype promotion
/// remains native; returned graph owns its dependencies after the list drops.
pub fn stack(inputs: &[Array], axis: i32, stream: &Stream) -> OperationResult<Array> {
    let vector = crate::VectorArray::from_arrays(inputs)?;
    let mut out = PendingArray::new();
    // SAFETY: owned list retains input handles. Native validates nonempty list,
    // equal shapes and axis before constructing the graph.
    let status =
        unsafe { sys::mlx_stack_axis(&mut out.raw, vector.as_raw(), axis, stream.as_raw()) };
    out.finish(status)
}

/// Split a dimension into equally sized parts. Native rejects zero/negative
/// counts and indivisible dimensions. Each output owns its native dependency.
pub fn split(input: &Array, parts: i32, axis: i32, stream: &Stream) -> OperationResult<Vec<Array>> {
    let mut vector = crate::VectorArray::from_arrays(&[])?;
    // SAFETY: owned vector out-target; native validates axis and count before
    // division and slicing. RAII retains any partial result on failure.
    let status = unsafe {
        sys::mlx_split(
            &mut vector.raw,
            input.as_raw(),
            parts,
            axis,
            stream.as_raw(),
        )
    };
    split_outputs(&vector, status)
}
/// Split at explicit indices, preserving native negative/out-of-order index
/// slicing semantics and empty output parts.
pub fn split_at(
    input: &Array,
    indices: &[i32],
    axis: i32,
    stream: &Stream,
) -> OperationResult<Vec<Array>> {
    if indices.len() >= i32::MAX as usize {
        return Err(OperationError::InvalidInput(
            "split index count exceeds native loop arithmetic",
        ));
    }
    let mut vector = crate::VectorArray::from_arrays(&[])?;
    // SAFETY: readable index slice, live handles and owned vector output.
    // Native validates the axis then constructs native slices for indices.
    let status = unsafe {
        sys::mlx_split_sections(
            &mut vector.raw,
            input.as_raw(),
            indices.as_ptr(),
            indices.len(),
            axis,
            stream.as_raw(),
        )
    };
    split_outputs(&vector, status)
}
fn split_outputs(vector: &crate::VectorArray, status: i32) -> OperationResult<Vec<Array>> {
    if status != 0 {
        return Err(OperationError::Mlx(crate::Error::Status(status)));
    }
    (0..vector.len())
        .map(|index| {
            let mut out = PendingArray::new();
            // SAFETY: in-range index and independent owned result slot. Native
            // copies handle ownership, so outputs survive vector destruction.
            let status = unsafe { sys::mlx_vector_array_get(&mut out.raw, vector.as_raw(), index) };
            out.finish(status)
        })
        .collect()
}

/// Native per-axis gather with range-proven indices. Shape/rank broadcasting
/// is validated by MLX; the selected-axis extent must match the index proof.
pub fn take_along_axis(
    input: &Array,
    indices: &Indices,
    axis: i32,
    stream: &Stream,
) -> OperationResult<Array> {
    if extent(input, Some(axis))? != indices.extent {
        return Err(OperationError::InvalidInput(
            "index range proof belongs to another extent",
        ));
    }
    let mut out = PendingArray::new();
    // SAFETY: live inputs, proven index bounds, valid axis, owned output slot.
    let status = unsafe {
        sys::mlx_take_along_axis(
            &mut out.raw,
            input.as_raw(),
            indices.array.as_raw(),
            axis,
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// Native dtype-general slicing with explicit start, stop and stride vectors.
/// MLX handles negative indices, clamping and strides; metadata is copied
/// during graph construction. This is not a zero-copy allocation promise.
pub fn slice(
    input: &Array,
    start: &[i32],
    stop: &[i32],
    strides: &[i32],
    stream: &Stream,
) -> OperationResult<Array> {
    validate_slice(input, start, stop, strides)?;
    let mut out = PendingArray::new();
    // SAFETY: readable metadata slices, live input/stream, owned output.
    let status = unsafe {
        sys::mlx_slice(
            &mut out.raw,
            input.as_raw(),
            start.as_ptr(),
            start.len(),
            stop.as_ptr(),
            stop.len(),
            strides.as_ptr(),
            strides.len(),
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// Native functional slice update. Caller retains the returned array; the
/// API does not guarantee allocation reuse, donation, or in-place mutation.
pub fn slice_update(
    input: &Array,
    update: &Array,
    start: &[i32],
    stop: &[i32],
    strides: &[i32],
    stream: &Stream,
) -> OperationResult<Array> {
    validate_slice(input, start, stop, strides)?;
    let mut out = PendingArray::new();
    // SAFETY: live borrowed arrays/stream, readable metadata, unique output.
    let status = unsafe {
        sys::mlx_slice_update(
            &mut out.raw,
            input.as_raw(),
            update.as_raw(),
            start.as_ptr(),
            start.len(),
            stop.as_ptr(),
            stop.len(),
            strides.as_ptr(),
            strides.len(),
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// Native broadcasted selection with MLX promotion of the two value branches.
pub fn select(
    condition: &Array,
    if_true: &Array,
    if_false: &Array,
    stream: &Stream,
) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: live borrowed inputs/stream and a uniquely owned output target.
    let status = unsafe {
        sys::mlx_where(
            &mut out.raw,
            condition.as_raw(),
            if_true.as_raw(),
            if_false.as_raw(),
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// Native cumulative sum, flattening when no axis is supplied. Reverse and
/// inclusive flags preserve native scan semantics. Optional dtype explicitly
/// selects the accumulation/output dtype; None uses MLX's default promotion.
pub fn cumsum(
    input: &Array,
    axis: Option<i32>,
    reverse: bool,
    inclusive: bool,
    dtype: Option<DType>,
    stream: &Stream,
) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    let dtype = sys::mlx_optional_dtype {
        value: dtype.map_or(0, |d| d as u32),
        has_value: dtype.is_some(),
    };
    // SAFETY: live borrowed input/stream; optional dtype encoded per pinned ABI.
    let status = unsafe {
        match axis {
            None => sys::mlx_cumsum(
                &mut out.raw,
                input.as_raw(),
                reverse,
                inclusive,
                dtype,
                stream.as_raw(),
            ),
            Some(axis) => sys::mlx_cumsum_axis(
                &mut out.raw,
                input.as_raw(),
                axis,
                reverse,
                inclusive,
                dtype,
                stream.as_raw(),
            ),
        }
    };
    out.finish(status)
}

/// Native cumulative product. Omitted axis flattens input; dtype is an
/// optional explicit native cast before accumulation, not a Rust conversion.
pub fn cumprod(
    input: &Array,
    axis: Option<i32>,
    reverse: bool,
    inclusive: bool,
    dtype: Option<DType>,
    stream: &Stream,
) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    let dtype = sys::mlx_optional_dtype {
        value: dtype.map_or(0, |d| d as u32),
        has_value: dtype.is_some(),
    };
    // SAFETY: live borrowed handles, scalar axis/flags and ABI optional dtype.
    // Native normalizes axis before constructing its Scan primitive.
    let status = unsafe {
        match axis {
            None => sys::mlx_cumprod(
                &mut out.raw,
                input.as_raw(),
                reverse,
                inclusive,
                dtype,
                stream.as_raw(),
            ),
            Some(axis) => sys::mlx_cumprod_axis(
                &mut out.raw,
                input.as_raw(),
                axis,
                reverse,
                inclusive,
                dtype,
                stream.as_raw(),
            ),
        }
    };
    out.finish(status)
}

/// Native cumulative maximum, preserving input dtype. Omitted axis flattens;
/// reverse and inclusive flags select the corresponding native scan.
pub fn cummax(
    input: &Array,
    axis: Option<i32>,
    reverse: bool,
    inclusive: bool,
    stream: &Stream,
) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live handles and scalar flags; native normalizes axes.
    let status = unsafe {
        match axis {
            None => sys::mlx_cummax(
                &mut out.raw,
                input.as_raw(),
                reverse,
                inclusive,
                stream.as_raw(),
            ),
            Some(axis) => sys::mlx_cummax_axis(
                &mut out.raw,
                input.as_raw(),
                axis,
                reverse,
                inclusive,
                stream.as_raw(),
            ),
        }
    };
    out.finish(status)
}

/// Native cumulative minimum with unchanged dtype and explicit scan policy.
pub fn cummin(
    input: &Array,
    axis: Option<i32>,
    reverse: bool,
    inclusive: bool,
    stream: &Stream,
) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live handles and scalar flags; native normalizes axes.
    let status = unsafe {
        match axis {
            None => sys::mlx_cummin(
                &mut out.raw,
                input.as_raw(),
                reverse,
                inclusive,
                stream.as_raw(),
            ),
            Some(axis) => sys::mlx_cummin_axis(
                &mut out.raw,
                input.as_raw(),
                axis,
                reverse,
                inclusive,
                stream.as_raw(),
            ),
        }
    };
    out.finish(status)
}
