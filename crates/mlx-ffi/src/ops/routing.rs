//! Original sigmoid/bias top-k routing. Expert IDs and probabilities remain
//! native arrays. The selection bias affects IDs, not normalized weights.
use super::{
    OperationError, OperationResult,
    indexing::{self, Indices},
    native::{self, Binary as B, Reduction as R, Unary as U},
};
use crate::{Array, DType, execution::ExecutionContext};
use std::num::NonZeroUsize;

/// Owned selection with range-proven expert indices and F32 routing weights.
pub struct ExpertSelection {
    indices: Indices,
    weights: Array,
}

impl ExpertSelection {
    /// Native selected expert IDs, in descending score order. Pinned CPU/Metal
    /// conformance checks low-index ordering of equal selection scores.
    pub fn indices(&self) -> &Indices {
        &self.indices
    }
    /// Softmax(logsigmoid(selected logits)) times the explicit route scale.
    pub fn weights(&self) -> &Array {
        &self.weights
    }
}

/// Select top-k by `sigmoid(logits)+bias`, then normalize the *unbiased*
/// selected logits using log-sigmoid softmax. This preserves nonzero relative
/// weights when direct sigmoid values underflow. F32 inputs may be a vector or a nonempty matrix of token rows. The
/// bias is a shared expert vector, and normalization is per final-axis row. Inputs must have
/// nonzero expert length and finite values; route_scale is finite and positive.
///
/// Reads one reduced Boolean for input validity. Selection, ordering, gathers
/// and normalization are native graphs without host expert IDs or probabilities.
pub fn sigmoid_topk(
    logits: &Array,
    bias: &Array,
    topk: NonZeroUsize,
    route_scale: f32,
    context: &ExecutionContext,
) -> OperationResult<ExpertSelection> {
    if !matches!(logits.ndim(), 1 | 2)
        || logits.size() == 0
        || logits.dtype() != DType::Float32
        || bias.ndim() != 1
        || bias.size() != *logits.shape().last().unwrap_or(&0)
        || bias.dtype() != DType::Float32
        || topk.get() > bias.size()
        || !route_scale.is_finite()
        || route_scale <= 0.
    {
        return Err(OperationError::InvalidInput(
            "routing requires finite F32 token rows, shared expert bias, valid top-k and positive finite scale",
        ));
    }
    let stream = context.stream();
    let finite = R::All.apply(
        &B::LogicalAnd.apply(
            &U::Isfinite.apply(logits, stream)?,
            &U::Isfinite.apply(bias, stream)?,
            stream,
        )?,
        None,
        false,
        stream,
    )?;
    context.evaluate(std::slice::from_ref(&finite))?;
    if !finite.data_bool()?[0] {
        return Err(OperationError::InvalidInput(
            "routing inputs must be finite",
        ));
    }
    let scores = B::Add.apply(&U::Sigmoid.apply(logits, stream)?, bias, stream)?;
    let indices = indexing::argsort(&U::Negative.apply(&scores, stream)?, Some(-1), stream)?
        .last_axis_prefix(topk.get(), stream)?;
    let selected = indexing::take_along_axis(logits, &indices, -1, stream)?;
    let log_sigmoid = U::Negative.apply(
        &B::Logaddexp.apply(
            &Array::from_f32(0.)?,
            &U::Negative.apply(&selected, stream)?,
            stream,
        )?,
        stream,
    )?;
    let probabilities = native::softmax(&log_sigmoid, Some(&[-1]), true, stream)?;
    let weights = B::Multiply.apply(&probabilities, &Array::from_f32(route_scale)?, stream)?;
    Ok(ExpertSelection { indices, weights })
}
