//! Additional safe wrappers for MLX 0.32.5 C ABI operations.
use super::{OperationError, OperationResult, PendingArray};
use crate::{Array, DType, Stream, VectorArray, bindings as sys};
use std::{ffi::CStr, ptr};

fn opt_float(value: Option<f32>) -> sys::mlx_optional_float {
    match value {
        Some(v) => sys::mlx_optional_float {
            value: v,
            has_value: true,
        },
        None => sys::mlx_optional_float {
            value: 0.0,
            has_value: false,
        },
    }
}

/// Elementwise closeness check returning a scalar Boolean array.
pub fn allclose(
    a: &Array,
    b: &Array,
    rtol: f64,
    atol: f64,
    equal_nan: bool,
    stream: &Stream,
) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live inputs/stream and unique output slot.
    let status = unsafe {
        sys::mlx_allclose(
            &mut out.raw,
            a.as_raw(),
            b.as_raw(),
            rtol,
            atol,
            equal_nan,
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// Elementwise closeness check returning a Boolean array of broadcasted shape.
pub fn isclose(
    a: &Array,
    b: &Array,
    rtol: f64,
    atol: f64,
    equal_nan: bool,
    stream: &Stream,
) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live inputs/stream and unique output slot.
    let status = unsafe {
        sys::mlx_isclose(
            &mut out.raw,
            a.as_raw(),
            b.as_raw(),
            rtol,
            atol,
            equal_nan,
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// Exact array equality check (shape and elements), returning a scalar Boolean array.
pub fn array_equal(
    a: &Array,
    b: &Array,
    equal_nan: bool,
    stream: &Stream,
) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live inputs/stream and unique output slot.
    let status = unsafe {
        sys::mlx_array_equal(
            &mut out.raw,
            a.as_raw(),
            b.as_raw(),
            equal_nan,
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// Clip elements of `a` to `[a_min, a_max]`.
pub fn clip(a: &Array, a_min: &Array, a_max: &Array, stream: &Stream) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live inputs/stream and unique output slot.
    let status = unsafe {
        sys::mlx_clip(
            &mut out.raw,
            a.as_raw(),
            a_min.as_raw(),
            a_max.as_raw(),
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// Elementwise complex conjugate.
pub fn conjugate(a: &Array, stream: &Stream) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live input/stream and unique output slot.
    let status = unsafe { sys::mlx_conjugate(&mut out.raw, a.as_raw(), stream.as_raw()) };
    out.finish(status)
}

/// Elementwise quotient and remainder `(a // b, a % b)`.
pub fn divmod(a: &Array, b: &Array, stream: &Stream) -> OperationResult<(Array, Array)> {
    let mut results = VectorArray::from_arrays(&[])?;
    // SAFETY: live empty owned vector out-target and borrowed inputs/stream.
    let status =
        unsafe { sys::mlx_divmod(&mut results.raw, a.as_raw(), b.as_raw(), stream.as_raw()) };
    if status != 0 {
        return Err(OperationError::Mlx(crate::Error::Status(status)));
    }
    if results.len() != 2 {
        return Err(OperationError::InvalidInput(
            "divmod did not return 2 arrays",
        ));
    }
    let mut q = PendingArray::new();
    let mut r = PendingArray::new();
    // SAFETY: indices 0 and 1 are within bounds of `results`.
    let q_status = unsafe { sys::mlx_vector_array_get(&mut q.raw, results.raw, 0) };
    let q = q.finish(q_status)?;
    // SAFETY: results has two entries; r owns a distinct empty output slot.
    let r_status = unsafe { sys::mlx_vector_array_get(&mut r.raw, results.raw, 1) };
    let r = r.finish(r_status)?;
    Ok((q, r))
}

/// Fast Walsh-Hadamard transform along the last axis.
pub fn hadamard_transform(
    a: &Array,
    scale: Option<f32>,
    stream: &Stream,
) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live input/stream and unique output slot.
    let status = unsafe {
        sys::mlx_hadamard_transform(&mut out.raw, a.as_raw(), opt_float(scale), stream.as_raw())
    };
    out.finish(status)
}

/// Replace NaN and +/-infinity values with finite numbers.
pub fn nan_to_num(
    a: &Array,
    nan: f32,
    posinf: Option<f32>,
    neginf: Option<f32>,
    stream: &Stream,
) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live input/stream and unique output slot.
    let status = unsafe {
        sys::mlx_nan_to_num(
            &mut out.raw,
            a.as_raw(),
            nan,
            opt_float(posinf),
            opt_float(neginf),
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// Round elements to the given number of decimals.
pub fn round(a: &Array, decimals: i32, stream: &Stream) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live input/stream and unique output slot.
    let status = unsafe { sys::mlx_round(&mut out.raw, a.as_raw(), decimals, stream.as_raw()) };
    out.finish(status)
}

/// Cumulative log-sum-exp over flattened input.
pub fn logcumsumexp(
    a: &Array,
    reverse: bool,
    inclusive: bool,
    stream: &Stream,
) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live input/stream and unique output slot.
    let status = unsafe {
        sys::mlx_logcumsumexp(
            &mut out.raw,
            a.as_raw(),
            reverse,
            inclusive,
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// Roll array elements along flattened axes.
pub fn roll(a: &Array, shift: &[i32], stream: &Stream) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live input/stream, readable shift slice, unique output slot.
    let status = unsafe {
        sys::mlx_roll(
            &mut out.raw,
            a.as_raw(),
            shift.as_ptr(),
            shift.len(),
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// Return the `k` largest elements along the last axis.
pub fn topk(a: &Array, k: i32, stream: &Stream) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live input/stream and unique output slot.
    let status = unsafe { sys::mlx_topk(&mut out.raw, a.as_raw(), k, stream.as_raw()) };
    out.finish(status)
}

/// Generate `num` evenly spaced values over `[start, stop]`.
pub fn linspace(
    start: f64,
    stop: f64,
    num: i32,
    dtype: DType,
    stream: &Stream,
) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live stream and unique output slot.
    let status = unsafe {
        sys::mlx_linspace(
            &mut out.raw,
            start,
            stop,
            num,
            dtype as u32,
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// Bartlett window of length `m`.
pub fn bartlett(m: i32, stream: &Stream) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live stream and unique output slot.
    let status = unsafe { sys::mlx_bartlett(&mut out.raw, m, stream.as_raw()) };
    out.finish(status)
}

/// Blackman window of length `m`.
pub fn blackman(m: i32, stream: &Stream) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live stream and unique output slot.
    let status = unsafe { sys::mlx_blackman(&mut out.raw, m, stream.as_raw()) };
    out.finish(status)
}

/// Hamming window of length `m`.
pub fn hamming(m: i32, stream: &Stream) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live stream and unique output slot.
    let status = unsafe { sys::mlx_hamming(&mut out.raw, m, stream.as_raw()) };
    out.finish(status)
}

fn opt_int(value: Option<i32>) -> sys::mlx_optional_int {
    match value {
        Some(v) => sys::mlx_optional_int {
            value: v,
            has_value: true,
        },
        None => sys::mlx_optional_int {
            value: 0,
            has_value: false,
        },
    }
}

fn null_array() -> sys::mlx_array {
    sys::mlx_array {
        ctx: ptr::null_mut(),
    }
}

fn from_array_refs(arrays: &[&Array]) -> OperationResult<VectorArray> {
    let owned: Vec<Array> = arrays.iter().map(|a| (*a).clone()).collect();
    Ok(VectorArray::from_arrays(&owned)?)
}

fn vector_to_vec(vector: &VectorArray, status: i32) -> OperationResult<Vec<Array>> {
    if status != 0 {
        return Err(OperationError::Mlx(crate::Error::Status(status)));
    }
    (0..vector.len())
        .map(|i| {
            let mut out = PendingArray::new();
            // SAFETY: `i` is within bounds of `vector`.
            let s = unsafe { sys::mlx_vector_array_get(&mut out.raw, vector.raw, i) };
            out.finish(s)
        })
        .collect()
}

type ScatterFn = unsafe extern "C" fn(
    *mut sys::mlx_array,
    sys::mlx_array,
    sys::mlx_vector_array,
    sys::mlx_array,
    *const i32,
    usize,
    sys::mlx_stream,
) -> i32;

fn scatter_op(
    op: ScatterFn,
    a: &Array,
    indices: &[&Array],
    updates: &Array,
    axes: &[i32],
    stream: &Stream,
) -> OperationResult<Array> {
    let idx_vec = from_array_refs(indices)?;
    let mut out = PendingArray::new();
    // SAFETY: borrowed live arrays/stream, valid vector handle, readable axes slice.
    let status = unsafe {
        op(
            &mut out.raw,
            a.as_raw(),
            idx_vec.raw,
            updates.as_raw(),
            axes.as_ptr(),
            axes.len(),
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// Hanning window of length `m`.
pub fn hanning(m: i32, stream: &Stream) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live stream and unique output slot.
    let status = unsafe { sys::mlx_hanning(&mut out.raw, m, stream.as_raw()) };
    out.finish(status)
}

/// Concatenate arrays along axis 0.
pub fn concatenate(arrays: &[&Array], stream: &Stream) -> OperationResult<Array> {
    let vec = from_array_refs(arrays)?;
    let mut out = PendingArray::new();
    // SAFETY: valid vector handle, borrowed stream, unique output slot.
    let status = unsafe { sys::mlx_concatenate(&mut out.raw, vec.raw, stream.as_raw()) };
    out.finish(status)
}

/// Stack arrays along a new axis 0.
pub fn stack(arrays: &[&Array], stream: &Stream) -> OperationResult<Array> {
    let vec = from_array_refs(arrays)?;
    let mut out = PendingArray::new();
    // SAFETY: valid vector handle, borrowed stream, unique output slot.
    let status = unsafe { sys::mlx_stack(&mut out.raw, vec.raw, stream.as_raw()) };
    out.finish(status)
}

/// Unstack an array along axis 0 into a vector of arrays.
pub fn unstack(a: &Array, stream: &Stream) -> OperationResult<Vec<Array>> {
    let mut results = VectorArray::from_arrays(&[])?;
    // SAFETY: live empty vector out-target and borrowed input/stream.
    let status = unsafe { sys::mlx_unstack(&mut results.raw, a.as_raw(), stream.as_raw()) };
    vector_to_vec(&results, status)
}

/// Pad an array along `axes` with `low_pad_size`, `high_pad_size`, `pad_value`, and `mode`.
pub fn pad(
    a: &Array,
    axes: &[i32],
    low_pad_size: &[i32],
    high_pad_size: &[i32],
    pad_value: &Array,
    mode: &CStr,
    stream: &Stream,
) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live arrays/stream, readable slices and C string, unique output slot.
    let status = unsafe {
        sys::mlx_pad(
            &mut out.raw,
            a.as_raw(),
            axes.as_ptr(),
            axes.len(),
            low_pad_size.as_ptr(),
            low_pad_size.len(),
            high_pad_size.as_ptr(),
            high_pad_size.len(),
            pad_value.as_raw(),
            mode.as_ptr(),
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// Gather slices from `a` at `indices` along `axes` with `slice_sizes`.
pub fn gather(
    a: &Array,
    indices: &[&Array],
    axes: &[i32],
    slice_sizes: &[i32],
    stream: &Stream,
) -> OperationResult<Array> {
    let idx_vec = from_array_refs(indices)?;
    let mut out = PendingArray::new();
    // SAFETY: borrowed live arrays/stream, valid vector handle, readable slices.
    let status = unsafe {
        sys::mlx_gather(
            &mut out.raw,
            a.as_raw(),
            idx_vec.raw,
            axes.as_ptr(),
            axes.len(),
            slice_sizes.as_ptr(),
            slice_sizes.len(),
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// Scatter `updates` into `a` at `indices` along `axes`.
pub fn scatter(
    a: &Array,
    indices: &[&Array],
    updates: &Array,
    axes: &[i32],
    stream: &Stream,
) -> OperationResult<Array> {
    scatter_op(sys::mlx_scatter, a, indices, updates, axes, stream)
}

/// Scatter-add `updates` into `a` at `indices` along `axes`.
pub fn scatter_add(
    a: &Array,
    indices: &[&Array],
    updates: &Array,
    axes: &[i32],
    stream: &Stream,
) -> OperationResult<Array> {
    scatter_op(sys::mlx_scatter_add, a, indices, updates, axes, stream)
}

/// Scatter-max `updates` into `a` at `indices` along `axes`.
pub fn scatter_max(
    a: &Array,
    indices: &[&Array],
    updates: &Array,
    axes: &[i32],
    stream: &Stream,
) -> OperationResult<Array> {
    scatter_op(sys::mlx_scatter_max, a, indices, updates, axes, stream)
}

/// Scatter-min `updates` into `a` at `indices` along `axes`.
pub fn scatter_min(
    a: &Array,
    indices: &[&Array],
    updates: &Array,
    axes: &[i32],
    stream: &Stream,
) -> OperationResult<Array> {
    scatter_op(sys::mlx_scatter_min, a, indices, updates, axes, stream)
}

/// Scatter-prod `updates` into `a` at `indices` along `axes`.
pub fn scatter_prod(
    a: &Array,
    indices: &[&Array],
    updates: &Array,
    axes: &[i32],
    stream: &Stream,
) -> OperationResult<Array> {
    scatter_op(sys::mlx_scatter_prod, a, indices, updates, axes, stream)
}

/// Scatter-add `values` into `a` at `indices` along `axis`.
pub fn scatter_add_axis(
    a: &Array,
    indices: &Array,
    values: &Array,
    axis: i32,
    stream: &Stream,
) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live arrays/stream and unique output slot.
    let status = unsafe {
        sys::mlx_scatter_add_axis(
            &mut out.raw,
            a.as_raw(),
            indices.as_raw(),
            values.as_raw(),
            axis,
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// Put `values` into `a` at `indices` along `axis`.
pub fn put_along_axis(
    a: &Array,
    indices: &Array,
    values: &Array,
    axis: i32,
    stream: &Stream,
) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live arrays/stream and unique output slot.
    let status = unsafe {
        sys::mlx_put_along_axis(
            &mut out.raw,
            a.as_raw(),
            indices.as_raw(),
            values.as_raw(),
            axis,
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// Scatter `src` into `a` where `mask` is true.
pub fn masked_scatter(
    a: &Array,
    mask: &Array,
    src: &Array,
    stream: &Stream,
) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live arrays/stream and unique output slot.
    let status = unsafe {
        sys::mlx_masked_scatter(
            &mut out.raw,
            a.as_raw(),
            mask.as_raw(),
            src.as_raw(),
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// Partition flattened `a` around the `kth` element.
pub fn partition(a: &Array, kth: i32, stream: &Stream) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live input/stream and unique output slot.
    let status = unsafe { sys::mlx_partition(&mut out.raw, a.as_raw(), kth, stream.as_raw()) };
    out.finish(status)
}

/// Return indices that would partition flattened `a` around `kth`.
pub fn argpartition(a: &Array, kth: i32, stream: &Stream) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live input/stream and unique output slot.
    let status = unsafe { sys::mlx_argpartition(&mut out.raw, a.as_raw(), kth, stream.as_raw()) };
    out.finish(status)
}

/// Find insertion indices for `values` in `sorted_sequence` (`side`: `b"left\0"` or `b"right\0"`).
pub fn searchsorted(
    sorted_sequence: &Array,
    values: &Array,
    side: &CStr,
    stream: &Stream,
) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live arrays/stream, valid C string, unique output slot.
    let status = unsafe {
        sys::mlx_searchsorted(
            &mut out.raw,
            sorted_sequence.as_raw(),
            values.as_raw(),
            side.as_ptr(),
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// `n`-th discrete difference along `axis`.
pub fn diff(a: &Array, n: i32, axis: i32, stream: &Stream) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live input/stream and unique output slot.
    let status = unsafe { sys::mlx_diff(&mut out.raw, a.as_raw(), n, axis, stream.as_raw()) };
    out.finish(status)
}

/// Unflatten `axis` of `a` into `shape`.
pub fn unflatten(a: &Array, axis: i32, shape: &[i32], stream: &Stream) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live input/stream, readable shape slice, unique output slot.
    let status = unsafe {
        sys::mlx_unflatten(
            &mut out.raw,
            a.as_raw(),
            axis,
            shape.as_ptr(),
            shape.len(),
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// Generate coordinate matrices from coordinate vectors (`indexing`: `b"xy\0"` or `b"ij\0"`).
pub fn meshgrid(
    arrays: &[&Array],
    sparse: bool,
    indexing: &CStr,
    stream: &Stream,
) -> OperationResult<Vec<Array>> {
    let in_vec = from_array_refs(arrays)?;
    let mut results = VectorArray::from_arrays(&[])?;
    // SAFETY: valid vector handle, readable C string, borrowed stream.
    let status = unsafe {
        sys::mlx_meshgrid(
            &mut results.raw,
            in_vec.raw,
            sparse,
            indexing.as_ptr(),
            stream.as_raw(),
        )
    };
    vector_to_vec(&results, status)
}

/// Einstein summation over `operands` according to `subscripts`.
pub fn einsum(subscripts: &CStr, operands: &[&Array], stream: &Stream) -> OperationResult<Array> {
    let op_vec = from_array_refs(operands)?;
    let mut out = PendingArray::new();
    // SAFETY: readable C string, valid vector handle, borrowed stream.
    let status = unsafe {
        sys::mlx_einsum(
            &mut out.raw,
            subscripts.as_ptr(),
            op_vec.raw,
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// Count nonzero elements in `a`.
pub fn count_nonzero(a: &Array, keepdims: bool, stream: &Stream) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live input/stream and unique output slot.
    let status =
        unsafe { sys::mlx_count_nonzero(&mut out.raw, a.as_raw(), keepdims, stream.as_raw()) };
    out.finish(status)
}

/// Count elements along `axes` (or complement when `inverted` is true).
pub fn number_of_elements(
    a: &Array,
    axes: &[i32],
    inverted: bool,
    dtype: DType,
    stream: &Stream,
) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live input/stream, readable axes slice, unique output slot.
    let status = unsafe {
        sys::mlx_number_of_elements(
            &mut out.raw,
            a.as_raw(),
            axes.as_ptr(),
            axes.len(),
            inverted,
            dtype as u32,
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// Fused cross-entropy loss over `logits` and integer `targets`.
pub fn fast_cross_entropy(
    logits: &Array,
    targets: &Array,
    stream: &Stream,
) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live arrays/stream and unique output slot.
    let status = unsafe {
        sys::mlx_fast_cross_entropy(
            &mut out.raw,
            logits.as_raw(),
            targets.as_raw(),
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// Quantize `w` using `mode` (e.g. `b"affine\0"`), returning `[wq, scales, ...]` arrays.
pub fn quantize(
    w: &Array,
    group_size: Option<i32>,
    bits: Option<i32>,
    mode: &CStr,
    global_scale: Option<&Array>,
    stream: &Stream,
) -> OperationResult<Vec<Array>> {
    let mut results = VectorArray::from_arrays(&[])?;
    let gs = global_scale.map_or_else(null_array, Array::as_raw);
    // SAFETY: borrowed live arrays/stream, readable C string, live empty vector out-target.
    let status = unsafe {
        sys::mlx_quantize(
            &mut results.raw,
            w.as_raw(),
            opt_int(group_size),
            opt_int(bits),
            mode.as_ptr(),
            gs,
            stream.as_raw(),
        )
    };
    vector_to_vec(&results, status)
}

/// Attach `dependencies` as execution dependencies to `inputs`.
pub fn depends(inputs: &[&Array], dependencies: &[&Array]) -> OperationResult<Vec<Array>> {
    let in_vec = from_array_refs(inputs)?;
    let dep_vec = from_array_refs(dependencies)?;
    let mut results = VectorArray::from_arrays(&[])?;
    // SAFETY: valid vector handles and live empty vector out-target.
    let status = unsafe { sys::mlx_depends(&mut results.raw, in_vec.raw, dep_vec.raw) };
    vector_to_vec(&results, status)
}
