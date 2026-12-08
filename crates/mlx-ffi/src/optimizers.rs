//! Array-native optimizers and learning-rate schedules over [`ArrayTree`].
use crate::ops::{
    OperationError, OperationResult,
    native::{Binary, Unary},
};
use crate::tree_utils::ArrayTree;
use crate::{Array, Stream};

/// Common interface for stateful MLX-array optimizers.
pub trait Optimizer {
    /// Compute updated parameter arrays given `parameters` and `gradients`.
    fn update(
        &mut self,
        parameters: &ArrayTree,
        gradients: &ArrayTree,
        stream: &Stream,
    ) -> OperationResult<ArrayTree>;
}

/// Stochastic gradient descent with optional momentum and weight decay.
#[derive(Clone)]
pub struct Sgd {
    /// Step size.
    pub learning_rate: f32,
    /// Momentum factor (`0.0` disables momentum).
    pub momentum: f32,
    /// L2 weight decay factor (`0.0` disables weight decay).
    pub weight_decay: f32,
    velocity: Option<ArrayTree>,
}

impl Sgd {
    /// Construct an SGD optimizer.
    pub fn new(learning_rate: f32, momentum: f32, weight_decay: f32) -> Self {
        Self {
            learning_rate,
            momentum,
            weight_decay,
            velocity: None,
        }
    }
}

impl Optimizer for Sgd {
    fn update(
        &mut self,
        parameters: &ArrayTree,
        gradients: &ArrayTree,
        stream: &Stream,
    ) -> OperationResult<ArrayTree> {
        let effective_grad = if self.weight_decay != 0.0 {
            let wd = Array::from_f32_slice(&[self.weight_decay], &[])
                .map_err(OperationError::from)?;
            parameters.zip_map(gradients, |p, g| {
                let decay = Binary::Multiply.apply(p, &wd, stream)?;
                Binary::Add.apply(g, &decay, stream)
            })?
        } else {
            gradients.clone()
        };

        let delta = if self.momentum != 0.0 {
            let mu = Array::from_f32_slice(&[self.momentum], &[]).map_err(OperationError::from)?;
            let next_v = match &self.velocity {
                Some(prev) => prev.zip_map(&effective_grad, |v, g| {
                    let scaled = Binary::Multiply.apply(v, &mu, stream)?;
                    Binary::Add.apply(&scaled, g, stream)
                })?,
                None => effective_grad,
            };
            self.velocity = Some(next_v.clone());
            next_v
        } else {
            effective_grad
        };

        let lr = Array::from_f32_slice(&[self.learning_rate], &[]).map_err(OperationError::from)?;
        parameters.zip_map(&delta, |p, d| {
            let step = Binary::Multiply.apply(d, &lr, stream)?;
            Binary::Subtract.apply(p, &step, stream)
        })
    }
}

/// AdamW optimizer with decoupled weight decay and array-native moment state.
#[derive(Clone)]
pub struct AdamW {
    /// Learning rate.
    pub learning_rate: f32,
    /// Exponential decay rates `(beta1, beta2)`.
    pub betas: (f32, f32),
    /// Numerical stability epsilon.
    pub eps: f32,
    /// Decoupled weight decay factor.
    pub weight_decay: f32,
    step: u64,
    m: Option<ArrayTree>,
    v: Option<ArrayTree>,
}

impl AdamW {
    /// Construct an AdamW optimizer.
    pub fn new(learning_rate: f32, betas: (f32, f32), eps: f32, weight_decay: f32) -> Self {
        Self {
            learning_rate,
            betas,
            eps,
            weight_decay,
            step: 0,
            m: None,
            v: None,
        }
    }
}

impl Optimizer for AdamW {
    fn update(
        &mut self,
        parameters: &ArrayTree,
        gradients: &ArrayTree,
        stream: &Stream,
    ) -> OperationResult<ArrayTree> {
        self.step += 1;
        let (b1, b2) = self.betas;
        let b1_arr = Array::from_f32_slice(&[b1], &[]).map_err(OperationError::from)?;
        let one_minus_b1 =
            Array::from_f32_slice(&[1.0 - b1], &[]).map_err(OperationError::from)?;
        let b2_arr = Array::from_f32_slice(&[b2], &[]).map_err(OperationError::from)?;
        let one_minus_b2 =
            Array::from_f32_slice(&[1.0 - b2], &[]).map_err(OperationError::from)?;

        let next_m = match &self.m {
            Some(prev) => prev.zip_map(gradients, |m, g| {
                let t1 = Binary::Multiply.apply(m, &b1_arr, stream)?;
                let t2 = Binary::Multiply.apply(g, &one_minus_b1, stream)?;
                Binary::Add.apply(&t1, &t2, stream)
            })?,
            None => gradients.map(|g| Binary::Multiply.apply(g, &one_minus_b1, stream))?,
        };
        let next_v = match &self.v {
            Some(prev) => prev.zip_map(gradients, |v, g| {
                let t1 = Binary::Multiply.apply(v, &b2_arr, stream)?;
                let g2 = Unary::Square.apply(g, stream)?;
                let t2 = Binary::Multiply.apply(&g2, &one_minus_b2, stream)?;
                Binary::Add.apply(&t1, &t2, stream)
            })?,
            None => gradients.map(|g| {
                let g2 = Unary::Square.apply(g, stream)?;
                Binary::Multiply.apply(&g2, &one_minus_b2, stream)
            })?,
        };

        let bias_c1 = 1.0 - b1.powi(self.step as i32);
        let bias_c2 = 1.0 - b2.powi(self.step as i32);
        let lr_eff = Array::from_f32_slice(&[self.learning_rate / bias_c1], &[])
            .map_err(OperationError::from)?;
        let inv_bias_c2 =
            Array::from_f32_slice(&[1.0 / bias_c2], &[]).map_err(OperationError::from)?;
        let eps_arr = Array::from_f32_slice(&[self.eps], &[]).map_err(OperationError::from)?;
        let wd_scale = Array::from_f32_slice(&[1.0 - self.learning_rate * self.weight_decay], &[])
            .map_err(OperationError::from)?;

        let m_leaves = next_m.flatten();
        let v_leaves = next_v.flatten();
        let p_leaves = parameters.flatten();
        if m_leaves.len() != p_leaves.len() || v_leaves.len() != p_leaves.len() {
            return Err(OperationError::InvalidInput(
                "AdamW parameter and moment tree sizes do not match",
            ));
        }

        let mut updated = Vec::with_capacity(p_leaves.len());
        for ((p, m), v) in p_leaves.iter().zip(&m_leaves).zip(&v_leaves) {
            let v_hat = Binary::Multiply.apply(v, &inv_bias_c2, stream)?;
            let denom = Binary::Add.apply(&Unary::Sqrt.apply(&v_hat, stream)?, &eps_arr, stream)?;
            let ratio = Binary::Divide.apply(m, &denom, stream)?;
            let step = Binary::Multiply.apply(&ratio, &lr_eff, stream)?;
            let decayed = if self.weight_decay != 0.0 {
                Binary::Multiply.apply(p, &wd_scale, stream)?
            } else {
                p.clone()
            };
            updated.push(Binary::Subtract.apply(&decayed, &step, stream)?);
        }

        self.m = Some(next_m);
        self.v = Some(next_v);
        parameters.unflatten(&updated)
    }
}

/// Cosine-decay learning-rate schedule with floor `0.0`.
pub fn cosine_decay(init_lr: f32, step: usize, decay_steps: usize) -> f32 {
    if decay_steps == 0 || step >= decay_steps {
        return 0.0;
    }
    let progress = step as f32 / decay_steps as f32;
    0.5 * init_lr * (1.0 + (std::f32::consts::PI * progress).cos())
}
