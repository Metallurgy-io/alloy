//! Native linear algebra with explicit streams and owned lazy results.
//! Dtype, shape, batch semantics and backend refusals remain those of MLX.
use super::{OperationError, OperationResult, PendingArray};
use crate::{Array, Stream, bindings as sys};

/// Triangle read or produced by a native matrix operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Triangle {
    /// Lower triangle.
    Lower,
    /// Upper triangle.
    Upper,
}

/// Compute a Cholesky factor using the selected triangle. This native operation
/// accepts CPU or CUDA in MLX0.32.5; unsupported placement returns its native
/// error rather than changing streams. Input and result stay MLX-owned.
pub fn cholesky(input: &Array, triangle: Triangle, stream: &Stream) -> OperationResult<Array> {
    let mut result = PendingArray::new();
    // SAFETY: live borrowed input/stream, fixed Boolean and unique owned output.
    // Native checks dtype, rank and square dimensions before indexing shapes.
    let status = unsafe {
        sys::mlx_linalg_cholesky(
            &mut result.raw,
            input.as_raw(),
            triangle == Triangle::Upper,
            stream.as_raw(),
        )
    };
    result.finish(status)
}

/// Native `linalg::inv` with unchanged dtype, batch shape and backend validation.
pub fn inv(input: &Array, stream: &Stream) -> OperationResult<Array> {
    let mut result = PendingArray::new();
    // SAFETY: live borrowed handles and unique owned output.
    let status = unsafe { sys::mlx_linalg_inv(&mut result.raw, input.as_raw(), stream.as_raw()) };
    result.finish(status)
}

/// Native `linalg::pinv` with unchanged dtype, batch shape and backend validation.
pub fn pinv(input: &Array, stream: &Stream) -> OperationResult<Array> {
    let mut result = PendingArray::new();
    // SAFETY: live borrowed handles and unique owned output.
    let status = unsafe { sys::mlx_linalg_pinv(&mut result.raw, input.as_raw(), stream.as_raw()) };
    result.finish(status)
}

/// Native `linalg::det` with unchanged dtype, batch shape and backend validation.
pub fn det(input: &Array, stream: &Stream) -> OperationResult<Array> {
    let mut result = PendingArray::new();
    // SAFETY: live borrowed handles and unique owned output.
    let status = unsafe { sys::mlx_linalg_det(&mut result.raw, input.as_raw(), stream.as_raw()) };
    result.finish(status)
}

/// Native `linalg::eigvals` with unchanged dtype, batch shape and backend validation.
pub fn eigvals(input: &Array, stream: &Stream) -> OperationResult<Array> {
    let mut result = PendingArray::new();
    // SAFETY: live borrowed handles and unique owned output.
    let status =
        unsafe { sys::mlx_linalg_eigvals(&mut result.raw, input.as_raw(), stream.as_raw()) };
    result.finish(status)
}

/// Native `linalg::cholesky_inv` with unchanged dtype, batch shape and backend validation.
pub fn cholesky_inv(input: &Array, triangle: Triangle, stream: &Stream) -> OperationResult<Array> {
    let mut result = PendingArray::new();
    // SAFETY: live borrowed handles and unique owned output.
    let status = unsafe {
        sys::mlx_linalg_cholesky_inv(
            &mut result.raw,
            input.as_raw(),
            triangle == Triangle::Upper,
            stream.as_raw(),
        )
    };
    result.finish(status)
}

/// Native `linalg::tri_inv` with unchanged dtype, batch shape and backend validation.
pub fn tri_inv(input: &Array, triangle: Triangle, stream: &Stream) -> OperationResult<Array> {
    let mut result = PendingArray::new();
    // SAFETY: live borrowed handles and unique owned output.
    let status = unsafe {
        sys::mlx_linalg_tri_inv(
            &mut result.raw,
            input.as_raw(),
            triangle == Triangle::Upper,
            stream.as_raw(),
        )
    };
    result.finish(status)
}

/// Native `linalg::qr` with unchanged dtype, batch shape and backend validation.
pub fn qr(input: &Array, stream: &Stream) -> OperationResult<(Array, Array)> {
    let mut first = PendingArray::new();
    let mut second = PendingArray::new();
    // SAFETY: live borrowed handles and distinct owned output slots.
    let status = unsafe {
        sys::mlx_linalg_qr(
            &mut first.raw,
            &mut second.raw,
            input.as_raw(),
            stream.as_raw(),
        )
    };
    Ok((first.finish(status)?, second.finish(status)?))
}

/// Native `linalg::eig` with unchanged dtype, batch shape and backend validation.
pub fn eig(input: &Array, stream: &Stream) -> OperationResult<(Array, Array)> {
    let mut first = PendingArray::new();
    let mut second = PendingArray::new();
    // SAFETY: live borrowed handles and distinct owned output slots.
    let status = unsafe {
        sys::mlx_linalg_eig(
            &mut first.raw,
            &mut second.raw,
            input.as_raw(),
            stream.as_raw(),
        )
    };
    Ok((first.finish(status)?, second.finish(status)?))
}

/// Native `linalg::lu_factor` with unchanged dtype, batch shape and backend validation.
pub fn lu_factor(input: &Array, stream: &Stream) -> OperationResult<(Array, Array)> {
    let mut first = PendingArray::new();
    let mut second = PendingArray::new();
    // SAFETY: live borrowed handles and distinct owned output slots.
    let status = unsafe {
        sys::mlx_linalg_lu_factor(
            &mut first.raw,
            &mut second.raw,
            input.as_raw(),
            stream.as_raw(),
        )
    };
    Ok((first.finish(status)?, second.finish(status)?))
}

/// Native `linalg::slogdet` with unchanged dtype, batch shape and backend validation.
pub fn slogdet(input: &Array, stream: &Stream) -> OperationResult<(Array, Array)> {
    let mut first = PendingArray::new();
    let mut second = PendingArray::new();
    // SAFETY: live borrowed handles and distinct owned output slots.
    let status = unsafe {
        sys::mlx_linalg_slogdet(
            &mut first.raw,
            &mut second.raw,
            input.as_raw(),
            stream.as_raw(),
        )
    };
    Ok((first.finish(status)?, second.finish(status)?))
}

impl Triangle {
    fn uplo(self) -> &'static std::ffi::CStr {
        match self {
            Self::Lower => c"L",
            Self::Upper => c"U",
        }
    }
}

/// Eigenvalues and eigenvectors of a Hermitian matrix, reading only the
/// selected triangle. The native implementation controls output ordering.
pub fn eigh(input: &Array, triangle: Triangle, stream: &Stream) -> OperationResult<(Array, Array)> {
    let mut values = PendingArray::new();
    let mut vectors = PendingArray::new();
    // SAFETY: live handles, static terminated UPLO and distinct owned outputs.
    let status = unsafe {
        sys::mlx_linalg_eigh(
            &mut values.raw,
            &mut vectors.raw,
            input.as_raw(),
            triangle.uplo().as_ptr(),
            stream.as_raw(),
        )
    };
    Ok((values.finish(status)?, vectors.finish(status)?))
}

/// Hermitian eigenvalues using the selected triangle, without eigenvectors.
pub fn eigvalsh(input: &Array, triangle: Triangle, stream: &Stream) -> OperationResult<Array> {
    let mut result = PendingArray::new();
    // SAFETY: borrowed handles, static terminated UPLO and owned result.
    let status = unsafe {
        sys::mlx_linalg_eigvalsh(
            &mut result.raw,
            input.as_raw(),
            triangle.uplo().as_ptr(),
            stream.as_raw(),
        )
    };
    result.finish(status)
}

/// Solve a native batched square system without a host numerical conversion.
pub fn solve(a: &Array, b: &Array, stream: &Stream) -> OperationResult<Array> {
    let mut result = PendingArray::new();
    // SAFETY: live borrowed operands and stream, unique owned result.
    let status =
        unsafe { sys::mlx_linalg_solve(&mut result.raw, a.as_raw(), b.as_raw(), stream.as_raw()) };
    result.finish(status)
}

/// Solve using the selected triangle with MLX's native batch semantics.
pub fn solve_triangular(
    a: &Array,
    b: &Array,
    triangle: Triangle,
    stream: &Stream,
) -> OperationResult<Array> {
    let mut result = PendingArray::new();
    // SAFETY: live borrowed operands and stream, Boolean and unique output.
    let status = unsafe {
        sys::mlx_linalg_solve_triangular(
            &mut result.raw,
            a.as_raw(),
            b.as_raw(),
            triangle == Triangle::Upper,
            stream.as_raw(),
        )
    };
    result.finish(status)
}

/// Native cross product, including two-element inputs and broadcasting.
/// Axis normalization and bounds checking remain native.
pub fn cross(a: &Array, b: &Array, axis: i32, stream: &Stream) -> OperationResult<Array> {
    let mut result = PendingArray::new();
    // SAFETY: live borrowed handles and owned output. Native validates axis
    // before indexing either operand's shape.
    let status = unsafe {
        sys::mlx_linalg_cross(
            &mut result.raw,
            a.as_raw(),
            b.as_raw(),
            axis,
            stream.as_raw(),
        )
    };
    result.finish(status)
}

fn vector_results(vector: &crate::VectorArray, status: i32) -> OperationResult<Vec<Array>> {
    if status != 0 {
        return Err(OperationError::Mlx(crate::Error::Status(status)));
    }
    (0..vector.len())
        .map(|index| {
            let mut output = PendingArray::new();
            // SAFETY: index is within the live vector; get copies array ownership
            // into an independent RAII slot. Vector may be dropped afterwards.
            let status =
                unsafe { sys::mlx_vector_array_get(&mut output.raw, vector.as_raw(), index) };
            output.finish(status)
        })
        .collect()
}

/// Native LU decomposition in upstream permutation, lower, upper order.
pub fn lu(input: &Array, stream: &Stream) -> OperationResult<Vec<Array>> {
    let mut results = crate::VectorArray::from_arrays(&[])?;
    // SAFETY: live empty owned vector out-target and borrowed input/stream.
    let status = unsafe { sys::mlx_linalg_lu(&mut results.raw, input.as_raw(), stream.as_raw()) };
    vector_results(&results, status)
}

/// Native full SVD. With vectors, returns `[U,S,Vt]`; without vectors,
/// returns `[S]`. Shapes and supported backend/dtypes follow MLX0.32.5.
pub fn svd(input: &Array, compute_vectors: bool, stream: &Stream) -> OperationResult<Vec<Array>> {
    let mut results = crate::VectorArray::from_arrays(&[])?;
    // SAFETY: live owned vector out-target and borrowed input/stream.
    let status = unsafe {
        sys::mlx_linalg_svd(
            &mut results.raw,
            input.as_raw(),
            compute_vectors,
            stream.as_raw(),
        )
    };
    vector_results(&results, status)
}

/// Native norm order, keeping the distinct no-order and matrix-string forms.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NormOrder {
    /// Native no-order L2/Frobenius composition; omitted axes flatten input.
    Default,
    /// Numeric vector or matrix order, including positive/negative infinity.
    Numeric(f64),
    /// Matrix Frobenius norm.
    Frobenius,
    /// Matrix nuclear norm (sum of singular values).
    Nuclear,
}

/// Native norm. `None` means omitted axes; `Some(&[])` is an explicit empty
/// axis list and retains the corresponding native semantics and errors.
pub fn norm(
    input: &Array,
    order: NormOrder,
    axes: Option<&[i32]>,
    keepdims: bool,
    stream: &Stream,
) -> OperationResult<Array> {
    let (axis, len) = axes.map_or((std::ptr::null(), 0), |axes| (axes.as_ptr(), axes.len()));
    let mut output = PendingArray::new();
    // SAFETY: optional readable axis buffer, static terminated order strings,
    // live borrowed input/stream and one unique RAII output.
    let status = unsafe {
        match order {
            NormOrder::Default => sys::mlx_linalg_norm_l2(
                &mut output.raw,
                input.as_raw(),
                axis,
                len,
                keepdims,
                stream.as_raw(),
            ),
            NormOrder::Numeric(order) => sys::mlx_linalg_norm(
                &mut output.raw,
                input.as_raw(),
                order,
                axis,
                len,
                keepdims,
                stream.as_raw(),
            ),
            NormOrder::Frobenius | NormOrder::Nuclear => sys::mlx_linalg_norm_matrix(
                &mut output.raw,
                input.as_raw(),
                if order == NormOrder::Frobenius {
                    c"fro"
                } else {
                    c"nuc"
                }
                .as_ptr(),
                axis,
                len,
                keepdims,
                stream.as_raw(),
            ),
        }
    };
    output.finish(status)
}
