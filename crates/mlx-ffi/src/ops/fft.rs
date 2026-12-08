//! Safe wrappers for MLX Fast Fourier Transform (FFT) operations.
use super::{OperationResult, PendingArray};
use crate::{Array, Stream, bindings as sys};

/// Normalization mode for MLX FFT operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum FftNorm {
    /// Scale inverse transforms by `1 / n`.
    Backward = sys::mlx_fft_norm__MLX_FFT_NORM_BACKWARD,
    /// Scale both forward and inverse transforms by `1 / sqrt(n)`.
    Ortho = sys::mlx_fft_norm__MLX_FFT_NORM_ORTHO,
    /// Scale forward transforms by `1 / n`.
    Forward = sys::mlx_fft_norm__MLX_FFT_NORM_FORWARD,
}

type Fft1dFn = unsafe extern "C" fn(
    *mut sys::mlx_array,
    sys::mlx_array,
    i32,
    i32,
    sys::mlx_fft_norm,
    sys::mlx_stream,
) -> i32;

type FftNdFn = unsafe extern "C" fn(
    *mut sys::mlx_array,
    sys::mlx_array,
    *const i32,
    usize,
    *const i32,
    usize,
    sys::mlx_fft_norm,
    sys::mlx_stream,
) -> i32;

type FftShiftFn = unsafe extern "C" fn(
    *mut sys::mlx_array,
    sys::mlx_array,
    *const i32,
    usize,
    sys::mlx_stream,
) -> i32;

fn call_fft_1d(
    op: Fft1dFn,
    input: &Array,
    n: i32,
    axis: i32,
    norm: FftNorm,
    stream: &Stream,
) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live input and stream; unique output slot.
    let status = unsafe {
        op(
            &mut out.raw,
            input.as_raw(),
            n,
            axis,
            norm as sys::mlx_fft_norm,
            stream.as_raw(),
        )
    };
    out.finish(status)
}

fn call_fft_nd(
    op: FftNdFn,
    input: &Array,
    n: &[i32],
    axes: &[i32],
    norm: FftNorm,
    stream: &Stream,
) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live input and stream, readable slices, unique output slot.
    let status = unsafe {
        op(
            &mut out.raw,
            input.as_raw(),
            n.as_ptr(),
            n.len(),
            axes.as_ptr(),
            axes.len(),
            norm as sys::mlx_fft_norm,
            stream.as_raw(),
        )
    };
    out.finish(status)
}

fn call_fft_shift(
    op: FftShiftFn,
    input: &Array,
    axes: &[i32],
    stream: &Stream,
) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live input and stream, readable axes slice, unique output slot.
    let status = unsafe {
        op(
            &mut out.raw,
            input.as_raw(),
            axes.as_ptr(),
            axes.len(),
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// One-dimensional discrete Fourier transform.
pub fn fft(
    input: &Array,
    n: i32,
    axis: i32,
    norm: FftNorm,
    stream: &Stream,
) -> OperationResult<Array> {
    call_fft_1d(sys::mlx_fft_fft, input, n, axis, norm, stream)
}

/// One-dimensional inverse discrete Fourier transform.
pub fn ifft(
    input: &Array,
    n: i32,
    axis: i32,
    norm: FftNorm,
    stream: &Stream,
) -> OperationResult<Array> {
    call_fft_1d(sys::mlx_fft_ifft, input, n, axis, norm, stream)
}

/// One-dimensional real-input discrete Fourier transform.
pub fn rfft(
    input: &Array,
    n: i32,
    axis: i32,
    norm: FftNorm,
    stream: &Stream,
) -> OperationResult<Array> {
    call_fft_1d(sys::mlx_fft_rfft, input, n, axis, norm, stream)
}

/// One-dimensional inverse real-output discrete Fourier transform.
pub fn irfft(
    input: &Array,
    n: i32,
    axis: i32,
    norm: FftNorm,
    stream: &Stream,
) -> OperationResult<Array> {
    call_fft_1d(sys::mlx_fft_irfft, input, n, axis, norm, stream)
}

/// Two-dimensional discrete Fourier transform.
pub fn fft2(
    input: &Array,
    n: &[i32],
    axes: &[i32],
    norm: FftNorm,
    stream: &Stream,
) -> OperationResult<Array> {
    call_fft_nd(sys::mlx_fft_fft2, input, n, axes, norm, stream)
}

/// N-dimensional discrete Fourier transform.
pub fn fftn(
    input: &Array,
    n: &[i32],
    axes: &[i32],
    norm: FftNorm,
    stream: &Stream,
) -> OperationResult<Array> {
    call_fft_nd(sys::mlx_fft_fftn, input, n, axes, norm, stream)
}

/// Two-dimensional inverse discrete Fourier transform.
pub fn ifft2(
    input: &Array,
    n: &[i32],
    axes: &[i32],
    norm: FftNorm,
    stream: &Stream,
) -> OperationResult<Array> {
    call_fft_nd(sys::mlx_fft_ifft2, input, n, axes, norm, stream)
}

/// N-dimensional inverse discrete Fourier transform.
pub fn ifftn(
    input: &Array,
    n: &[i32],
    axes: &[i32],
    norm: FftNorm,
    stream: &Stream,
) -> OperationResult<Array> {
    call_fft_nd(sys::mlx_fft_ifftn, input, n, axes, norm, stream)
}

/// Two-dimensional real-input discrete Fourier transform.
pub fn rfft2(
    input: &Array,
    n: &[i32],
    axes: &[i32],
    norm: FftNorm,
    stream: &Stream,
) -> OperationResult<Array> {
    call_fft_nd(sys::mlx_fft_rfft2, input, n, axes, norm, stream)
}

/// N-dimensional real-input discrete Fourier transform.
pub fn rfftn(
    input: &Array,
    n: &[i32],
    axes: &[i32],
    norm: FftNorm,
    stream: &Stream,
) -> OperationResult<Array> {
    call_fft_nd(sys::mlx_fft_rfftn, input, n, axes, norm, stream)
}

/// Two-dimensional inverse real-output discrete Fourier transform.
pub fn irfft2(
    input: &Array,
    n: &[i32],
    axes: &[i32],
    norm: FftNorm,
    stream: &Stream,
) -> OperationResult<Array> {
    call_fft_nd(sys::mlx_fft_irfft2, input, n, axes, norm, stream)
}

/// N-dimensional inverse real-output discrete Fourier transform.
pub fn irfftn(
    input: &Array,
    n: &[i32],
    axes: &[i32],
    norm: FftNorm,
    stream: &Stream,
) -> OperationResult<Array> {
    call_fft_nd(sys::mlx_fft_irfftn, input, n, axes, norm, stream)
}

/// Shift the zero-frequency component to the center of the spectrum.
pub fn fftshift(input: &Array, axes: &[i32], stream: &Stream) -> OperationResult<Array> {
    call_fft_shift(sys::mlx_fft_fftshift, input, axes, stream)
}

/// Inverse of `fftshift`.
pub fn ifftshift(input: &Array, axes: &[i32], stream: &Stream) -> OperationResult<Array> {
    call_fft_shift(sys::mlx_fft_ifftshift, input, axes, stream)
}

/// Return the discrete Fourier transform sample frequencies.
pub fn fftfreq(n: i32, d: f64, stream: &Stream) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live stream; unique output slot.
    let status = unsafe { sys::mlx_fft_fftfreq(&mut out.raw, n, d, stream.as_raw()) };
    out.finish(status)
}

/// Return the sample frequencies for `rfft`.
pub fn rfftfreq(n: i32, d: f64, stream: &Stream) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live stream; unique output slot.
    let status = unsafe { sys::mlx_fft_rfftfreq(&mut out.raw, n, d, stream.as_raw()) };
    out.finish(status)
}
