//! Native matrix compositions with checked metadata at unsafe native boundaries.
use super::{OperationError, OperationResult, PendingArray};
use crate::{Array, Stream, bindings as sys};

/// Native outer product after flattening both operands. Promotion remains
/// native. Reject flattened dimensions outside native signed integer range.
pub fn outer(a: &Array, b: &Array, stream: &Stream) -> OperationResult<Array> {
    if a.size() > i32::MAX as usize || b.size() > i32::MAX as usize {
        return Err(OperationError::InvalidInput(
            "outer flattened dimension exceeds native integer range",
        ));
    }
    b.shape()
        .iter()
        .try_fold(1i64, |product, &dimension| {
            product.checked_mul(dimension as i64)
        })
        .ok_or(OperationError::InvalidInput(
            "outer native flatten intermediate overflows",
        ))?;
    let mut out = PendingArray::new();
    // SAFETY: live borrowed handles, unique owned output and checked native
    // flattened dimensions before upstream narrowing to int.
    let status = unsafe { sys::mlx_outer(&mut out.raw, a.as_raw(), b.as_raw(), stream.as_raw()) };
    out.finish(status)
}

fn contraction(a: &Array, b: &Array, axes_a: &[i32], axes_b: &[i32]) -> OperationResult<()> {
    if axes_a.len() != axes_b.len() {
        return Err(OperationError::InvalidInput(
            "contraction axis counts differ",
        ));
    }
    let check_axes = |array: &Array, axes: &[i32]| -> OperationResult<(Vec<usize>, Vec<bool>)> {
        let shape = array.shape();
        let mut used = vec![false; shape.len()];
        let mut dimensions = Vec::with_capacity(axes.len());
        let mut contracted = 1usize;
        for &axis in axes {
            let normalized = if axis < 0 {
                i64::from(axis) + shape.len() as i64
            } else {
                i64::from(axis)
            };
            if normalized < 0 || normalized >= shape.len() as i64 {
                return Err(OperationError::InvalidInput(
                    "contraction axis is out of bounds",
                ));
            }
            let axis = normalized as usize;
            if used[axis] {
                return Err(OperationError::InvalidInput(
                    "contraction axes must be unique",
                ));
            }
            used[axis] = true;
            contracted = contracted
                .checked_mul(shape[axis])
                .filter(|&n| n <= i32::MAX as usize)
                .ok_or(OperationError::InvalidInput(
                    "contracted dimension exceeds native integer arithmetic",
                ))?;
            dimensions.push(shape[axis]);
        }
        shape
            .iter()
            .zip(&used)
            .filter(|(_, used)| !**used)
            .try_fold(1usize, |n, (&dimension, _)| {
                n.checked_mul(dimension).filter(|&n| n <= i32::MAX as usize)
            })
            .ok_or(OperationError::InvalidInput(
                "free dimension exceeds native integer arithmetic",
            ))?;
        Ok((dimensions, used))
    };
    let (ad, _) = check_axes(a, axes_a)?;
    let (bd, _) = check_axes(b, axes_b)?;
    if ad != bd {
        return Err(OperationError::InvalidInput("contracted dimensions differ"));
    }
    Ok(())
}

/// Explicit native tensor contraction. Axis bounds/uniqueness and every
/// native signed-int dimension product are checked before shape indexing.
pub fn tensordot(
    a: &Array,
    b: &Array,
    axes_a: &[i32],
    axes_b: &[i32],
    stream: &Stream,
) -> OperationResult<Array> {
    contraction(a, b, axes_a, axes_b)?;
    let mut out = PendingArray::new();
    // SAFETY: validated readable axes, bounded native dimension products,
    // borrowed live handles and unique owned output.
    let status = unsafe {
        sys::mlx_tensordot(
            &mut out.raw,
            a.as_raw(),
            b.as_raw(),
            axes_a.as_ptr(),
            axes_a.len(),
            axes_b.as_ptr(),
            axes_b.len(),
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// Contract the last `count` dimensions of a with the first of b.
pub fn tensordot_count(
    a: &Array,
    b: &Array,
    count: i32,
    stream: &Stream,
) -> OperationResult<Array> {
    if count < 0 || count as usize > a.ndim().min(b.ndim()) {
        return Err(OperationError::InvalidInput(
            "contraction count is out of bounds",
        ));
    }
    let axes_a: Vec<_> = (-count..0).collect();
    let axes_b: Vec<_> = (0..count).collect();
    contraction(a, b, &axes_a, &axes_b)?;
    let mut out = PendingArray::new();
    // SAFETY: validated count, shapes and all native product arithmetic.
    let status = unsafe {
        sys::mlx_tensordot_axis(&mut out.raw, a.as_raw(), b.as_raw(), count, stream.as_raw())
    };
    out.finish(status)
}

/// Native inner product; scalars multiply, other inputs contract last axes.
pub fn inner(a: &Array, b: &Array, stream: &Stream) -> OperationResult<Array> {
    if a.ndim() != 0 && b.ndim() != 0 {
        contraction(a, b, &[-1], &[-1])?;
    }
    let mut out = PendingArray::new();
    // SAFETY: internal contraction's native shape reads/products checked.
    let status = unsafe { sys::mlx_inner(&mut out.raw, a.as_raw(), b.as_raw(), stream.as_raw()) };
    out.finish(status)
}

/// Native vector dot product, conjugating a and reducing the selected axis.
pub fn vecdot(a: &Array, b: &Array, axis: i32, stream: &Stream) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: native checks nonzero ranks and axis bounds before shape access.
    let status =
        unsafe { sys::mlx_vecdot(&mut out.raw, a.as_raw(), b.as_raw(), axis, stream.as_raw()) };
    out.finish(status)
}

/// Native `beta*C + alpha*(A@B)` with native batch,vector and dtype rules.
pub fn addmm(
    c: &Array,
    a: &Array,
    b: &Array,
    alpha: f32,
    beta: f32,
    stream: &Stream,
) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: live borrowed handles, scalar coefficients and unique output.
    // Native validates input ranks before its trailing-dimension accesses.
    let status = unsafe {
        sys::mlx_addmm(
            &mut out.raw,
            c.as_raw(),
            a.as_raw(),
            b.as_raw(),
            alpha,
            beta,
            stream.as_raw(),
        )
    };
    out.finish(status)
}
