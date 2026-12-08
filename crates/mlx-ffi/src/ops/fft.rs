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

macro_rules! fft_1d_ops {
    ($($fn_name:ident => $c_fn:ident, $doc:literal),* $(,)?) => {
        $(
            #[doc = $doc]
            pub fn $fn_name(
                input: &Array,
                n: i32,
                axis: i32,
                norm: FftNorm,
                stream: &Stream,
            ) -> OperationResult<Array> {
                let mut out = PendingArray::new();
                // SAFETY: borrowed live input and stream; unique output slot.
                let status = unsafe {
                    sys::$c_fn(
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
        )*
    };
}

macro_rules! fft_nd_ops {
    ($($fn_name:ident => $c_fn:ident, $doc:literal),* $(,)?) => {
        $(
            #[doc = $doc]
            pub fn $fn_name(
                input: &Array,
                n: &[i32],
                axes: &[i32],
                norm: FftNorm,
                stream: &Stream,
            ) -> OperationResult<Array> {
                let mut out = PendingArray::new();
                // SAFETY: borrowed live input and stream, readable slices, unique output slot.
                let status = unsafe {
                    sys::$c_fn(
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
        )*
    };
}

macro_rules! fft_shift_ops {
    ($($fn_name:ident => $c_fn:ident, $doc:literal),* $(,)?) => {
        $(
            #[doc = $doc]
            pub fn $fn_name(
                input: &Array,
                axes: &[i32],
                stream: &Stream,
            ) -> OperationResult<Array> {
                let mut out = PendingArray::new();
                // SAFETY: borrowed live input and stream, readable axes slice, unique output slot.
                let status = unsafe {
                    sys::$c_fn(
                        &mut out.raw,
                        input.as_raw(),
                        axes.as_ptr(),
                        axes.len(),
                        stream.as_raw(),
                    )
                };
                out.finish(status)
            }
        )*
    };
}

fft_1d_ops! {
    fft => mlx_fft_fft, "One-dimensional discrete Fourier transform.",
    ifft => mlx_fft_ifft, "One-dimensional inverse discrete Fourier transform.",
    rfft => mlx_fft_rfft, "One-dimensional real-input discrete Fourier transform.",
    irfft => mlx_fft_irfft, "One-dimensional inverse real-output discrete Fourier transform.",
}

fft_nd_ops! {
    fft2 => mlx_fft_fft2, "Two-dimensional discrete Fourier transform.",
    fftn => mlx_fft_fftn, "N-dimensional discrete Fourier transform.",
    ifft2 => mlx_fft_ifft2, "Two-dimensional inverse discrete Fourier transform.",
    ifftn => mlx_fft_ifftn, "N-dimensional inverse discrete Fourier transform.",
    rfft2 => mlx_fft_rfft2, "Two-dimensional real-input discrete Fourier transform.",
    rfftn => mlx_fft_rfftn, "N-dimensional real-input discrete Fourier transform.",
    irfft2 => mlx_fft_irfft2, "Two-dimensional inverse real-output discrete Fourier transform.",
    irfftn => mlx_fft_irfftn, "N-dimensional inverse real-output discrete Fourier transform.",
}

fft_shift_ops! {
    fftshift => mlx_fft_fftshift, "Shift the zero-frequency component to the center of the spectrum.",
    ifftshift => mlx_fft_ifftshift, "Inverse of `fftshift`.",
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
