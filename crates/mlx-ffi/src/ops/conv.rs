//! Safe wrappers for MLX convolution and transposed-convolution operations.
use super::{OperationResult, PendingArray};
use crate::{Array, Stream, bindings as sys};

/// 1D convolution over `(batch, length, in_channels)` with `(out_channels, kernel, in_channels / groups)` weights.
pub fn conv1d(
    input: &Array,
    weight: &Array,
    stride: i32,
    padding: i32,
    dilation: i32,
    groups: i32,
    stream: &Stream,
) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live input, weight, and stream; unique output slot.
    let status = unsafe {
        sys::mlx_conv1d(
            &mut out.raw,
            input.as_raw(),
            weight.as_raw(),
            stride,
            padding,
            dilation,
            groups,
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// 2D convolution over `(batch, height, width, in_channels)`.
pub fn conv2d(
    input: &Array,
    weight: &Array,
    stride: [i32; 2],
    padding: [i32; 2],
    dilation: [i32; 2],
    groups: i32,
    stream: &Stream,
) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live input, weight, and stream; unique output slot.
    let status = unsafe {
        sys::mlx_conv2d(
            &mut out.raw,
            input.as_raw(),
            weight.as_raw(),
            stride[0],
            stride[1],
            padding[0],
            padding[1],
            dilation[0],
            dilation[1],
            groups,
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// 3D convolution over `(batch, depth, height, width, in_channels)`.
pub fn conv3d(
    input: &Array,
    weight: &Array,
    stride: [i32; 3],
    padding: [i32; 3],
    dilation: [i32; 3],
    groups: i32,
    stream: &Stream,
) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live input, weight, and stream; unique output slot.
    let status = unsafe {
        sys::mlx_conv3d(
            &mut out.raw,
            input.as_raw(),
            weight.as_raw(),
            stride[0],
            stride[1],
            stride[2],
            padding[0],
            padding[1],
            padding[2],
            dilation[0],
            dilation[1],
            dilation[2],
            groups,
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// General N-dimensional convolution with asymmetric padding, dilations, and optional kernel flip.
#[allow(clippy::too_many_arguments)]
pub fn conv_general(
    input: &Array,
    weight: &Array,
    stride: &[i32],
    padding_lo: &[i32],
    padding_hi: &[i32],
    kernel_dilation: &[i32],
    input_dilation: &[i32],
    groups: i32,
    flip: bool,
    stream: &Stream,
) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live arrays/stream and readable parameter slices; unique output slot.
    let status = unsafe {
        sys::mlx_conv_general(
            &mut out.raw,
            input.as_raw(),
            weight.as_raw(),
            stride.as_ptr(),
            stride.len(),
            padding_lo.as_ptr(),
            padding_lo.len(),
            padding_hi.as_ptr(),
            padding_hi.len(),
            kernel_dilation.as_ptr(),
            kernel_dilation.len(),
            input_dilation.as_ptr(),
            input_dilation.len(),
            groups,
            flip,
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// 1D transposed convolution.
#[allow(clippy::too_many_arguments)]
pub fn conv_transpose1d(
    input: &Array,
    weight: &Array,
    stride: i32,
    padding: i32,
    dilation: i32,
    output_padding: i32,
    groups: i32,
    stream: &Stream,
) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live input, weight, and stream; unique output slot.
    let status = unsafe {
        sys::mlx_conv_transpose1d(
            &mut out.raw,
            input.as_raw(),
            weight.as_raw(),
            stride,
            padding,
            dilation,
            output_padding,
            groups,
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// 2D transposed convolution.
#[allow(clippy::too_many_arguments)]
pub fn conv_transpose2d(
    input: &Array,
    weight: &Array,
    stride: [i32; 2],
    padding: [i32; 2],
    dilation: [i32; 2],
    output_padding: [i32; 2],
    groups: i32,
    stream: &Stream,
) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live input, weight, and stream; unique output slot.
    let status = unsafe {
        sys::mlx_conv_transpose2d(
            &mut out.raw,
            input.as_raw(),
            weight.as_raw(),
            stride[0],
            stride[1],
            padding[0],
            padding[1],
            dilation[0],
            dilation[1],
            output_padding[0],
            output_padding[1],
            groups,
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// 3D transposed convolution.
#[allow(clippy::too_many_arguments)]
pub fn conv_transpose3d(
    input: &Array,
    weight: &Array,
    stride: [i32; 3],
    padding: [i32; 3],
    dilation: [i32; 3],
    output_padding: [i32; 3],
    groups: i32,
    stream: &Stream,
) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live input, weight, and stream; unique output slot.
    let status = unsafe {
        sys::mlx_conv_transpose3d(
            &mut out.raw,
            input.as_raw(),
            weight.as_raw(),
            stride[0],
            stride[1],
            stride[2],
            padding[0],
            padding[1],
            padding[2],
            dilation[0],
            dilation[1],
            dilation[2],
            output_padding[0],
            output_padding[1],
            output_padding[2],
            groups,
            stream.as_raw(),
        )
    };
    out.finish(status)
}
