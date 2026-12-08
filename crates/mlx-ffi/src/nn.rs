//! Neural-network modules, activations, and losses composed over MLX operations.
use crate::ops::{
    self, OperationError, OperationResult,
    native::{Binary, Reduction, Unary},
    normalization,
};
use crate::tree_utils::ArrayTree;
use crate::{Array, DType, Stream};
use std::collections::BTreeMap;

/// A stateful neural-network module whose parameters live in MLX-owned [`Array`]s.
pub trait Module {
    /// Return a tree of trainable parameter arrays.
    fn parameters(&self) -> ArrayTree;

    /// Replace trainable parameters from a matching [`ArrayTree`].
    fn update(&mut self, parameters: &ArrayTree) -> OperationResult<()>;
}

/// Affine linear layer `y = x @ W^T + b`.
#[derive(Clone)]
pub struct Linear {
    /// Weight matrix of shape `[out_features, in_features]`.
    pub weight: Array,
    /// Optional bias vector of shape `[out_features]`.
    pub bias: Option<Array>,
}

impl Linear {
    /// Create a new linear layer from existing weight and optional bias arrays.
    pub fn new(weight: Array, bias: Option<Array>) -> Self {
        Self { weight, bias }
    }

    /// Apply `x @ weight^T (+ bias)` on `stream`.
    pub fn forward(&self, input: &Array, stream: &Stream) -> OperationResult<Array> {
        let wt = ops::transpose(&self.weight, &[1, 0], stream)?;
        let mut out = Binary::Matmul.apply(input, &wt, stream)?;
        if let Some(bias) = &self.bias {
            out = Binary::Add.apply(&out, bias, stream)?;
        }
        Ok(out)
    }
}

impl Module for Linear {
    fn parameters(&self) -> ArrayTree {
        let mut map = BTreeMap::new();
        map.insert("weight".to_owned(), ArrayTree::Leaf(self.weight.clone()));
        if let Some(bias) = &self.bias {
            map.insert("bias".to_owned(), ArrayTree::Leaf(bias.clone()));
        }
        ArrayTree::Map(map)
    }

    fn update(&mut self, parameters: &ArrayTree) -> OperationResult<()> {
        let ArrayTree::Map(map) = parameters else {
            return Err(OperationError::InvalidInput(
                "Linear::update expects an ArrayTree::Map",
            ));
        };
        let ArrayTree::Leaf(weight) = map
            .get("weight")
            .ok_or(OperationError::InvalidInput("missing Linear weight"))?
        else {
            return Err(OperationError::InvalidInput(
                "Linear weight must be a leaf",
            ));
        };
        self.weight = weight.clone();
        if self.bias.is_some() {
            let ArrayTree::Leaf(bias) = map
                .get("bias")
                .ok_or(OperationError::InvalidInput("missing Linear bias"))?
            else {
                return Err(OperationError::InvalidInput("Linear bias must be a leaf"));
            };
            self.bias = Some(bias.clone());
        }
        Ok(())
    }
}

/// RMS normalization layer.
#[derive(Clone)]
pub struct RmsNorm {
    /// Optional scale weight of shape `[dims]`.
    pub weight: Option<Array>,
    /// Numerical stability epsilon.
    pub eps: f32,
}

impl RmsNorm {
    /// Apply RMS normalization on `stream`.
    pub fn forward(&self, input: &Array, stream: &Stream) -> OperationResult<Array> {
        normalization::rms_norm(input, self.weight.as_ref(), self.eps, stream)
    }
}

/// Layer normalization layer.
#[derive(Clone)]
pub struct LayerNorm {
    /// Optional scale weight of shape `[dims]`.
    pub weight: Option<Array>,
    /// Optional shift bias of shape `[dims]`.
    pub bias: Option<Array>,
    /// Numerical stability epsilon.
    pub eps: f32,
}

impl LayerNorm {
    /// Apply layer normalization on `stream`.
    pub fn forward(&self, input: &Array, stream: &Stream) -> OperationResult<Array> {
        normalization::layer_norm(
            input,
            self.weight.as_ref(),
            self.bias.as_ref(),
            self.eps,
            stream,
        )
    }
}

/// Elementwise ReLU activation `max(x, 0)`.
pub fn relu(input: &Array, stream: &Stream) -> OperationResult<Array> {
    let zero = Array::from_f32_slice(&[0.0], &[]).map_err(OperationError::from)?;
    let zero = ops::astype(&zero, input.dtype(), stream)?;
    Binary::Maximum.apply(input, &zero, stream)
}

/// Elementwise SiLU activation `x * sigmoid(x)`.
pub fn silu(input: &Array, stream: &Stream) -> OperationResult<Array> {
    let sig = Unary::Sigmoid.apply(input, stream)?;
    Binary::Multiply.apply(input, &sig, stream)
}

/// Mean squared error loss `mean((predictions - targets)^2)`.
pub fn mse_loss(
    predictions: &Array,
    targets: &Array,
    stream: &Stream,
) -> OperationResult<Array> {
    let diff = Binary::Subtract.apply(predictions, targets, stream)?;
    let sq = Unary::Square.apply(&diff, stream)?;
    Reduction::Mean.apply(&sq, None, false, stream)
}

/// Cross-entropy loss over integer class indices `targets` and 2D `[batch, classes]` `logits`.
pub fn cross_entropy_loss(
    logits: &Array,
    targets: &[u32],
    stream: &Stream,
) -> OperationResult<Array> {
    let shape = logits.shape();
    if shape.len() != 2 || shape[0] != targets.len() {
        return Err(OperationError::InvalidInput(
            "cross_entropy_loss expects [batch, classes] logits and matching target length",
        ));
    }
    let lse = Reduction::Logsumexp.apply(logits, Some(&[-1]), true, stream)?;
    let log_probs = Binary::Subtract.apply(logits, &lse, stream)?;
    let idx = ops::indexing::Indices::from_u32_slice(targets, shape[1])?
        .reshaped(&[targets.len() as i32, 1], stream)?;
    let selected = ops::indexing::take_along_axis(&log_probs, &idx, -1, stream)?;
    let neg = Unary::Negative.apply(&selected, stream)?;
    let mean = Reduction::Mean.apply(&neg, None, false, stream)?;
    ops::astype(&mean, DType::Float32, stream)
}
