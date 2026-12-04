//! Native statistical reductions with explicit degrees of freedom and streams.
use super::{OperationResult, PendingArray};
use crate::{Array, Stream, bindings as sys};

/// Native variance. `None` reduces all axes; `Some(&[])` selects the native
/// empty-axis form. Negative degrees of freedom remain permitted upstream.
/// Complex inputs produce real mean-squared magnitudes, not squared complex
/// deviations. No dtype cast or host numerical reduction is introduced.
pub fn variance(
    input: &Array,
    axes: Option<&[i32]>,
    keepdims: bool,
    ddof: i32,
    stream: &Stream,
) -> OperationResult<Array> {
    let mut output = PendingArray::new();
    // SAFETY: live borrowed handles, readable optional axes and unique output.
    // Native mean validates axes before subsequent shape/index calculations.
    let status = unsafe {
        match axes {
            None => sys::mlx_var(
                &mut output.raw,
                input.as_raw(),
                keepdims,
                ddof,
                stream.as_raw(),
            ),
            Some(axes) => sys::mlx_var_axes(
                &mut output.raw,
                input.as_raw(),
                axes.as_ptr(),
                axes.len(),
                keepdims,
                ddof,
                stream.as_raw(),
            ),
        }
    };
    output.finish(status)
}

/// Native standard deviation with the same axes and degrees-of-freedom
/// contract as variance. Native square root preserves output dtype/errors.
pub fn standard_deviation(
    input: &Array,
    axes: Option<&[i32]>,
    keepdims: bool,
    ddof: i32,
    stream: &Stream,
) -> OperationResult<Array> {
    let mut output = PendingArray::new();
    // SAFETY: live borrowed handles, optional readable axes and unique output.
    let status = unsafe {
        match axes {
            None => sys::mlx_std(
                &mut output.raw,
                input.as_raw(),
                keepdims,
                ddof,
                stream.as_raw(),
            ),
            Some(axes) => sys::mlx_std_axes(
                &mut output.raw,
                input.as_raw(),
                axes.as_ptr(),
                axes.len(),
                keepdims,
                ddof,
                stream.as_raw(),
            ),
        }
    };
    output.finish(status)
}
