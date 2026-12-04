//! Token selection over native arrays. Graph construction never copies the
//! vocabulary to the host. A pending selection changes request RNG state only
//! when its scalar result is validated and committed.
//!
//! Scores are explicitly F32, centered before temperature scaling. Top-k
//! precedes top-p; the nucleus keeps the smallest descending prefix reaching
//! the requested mass. Native argsort determines ties. NaN/+infinity is refused
//! even in masked input positions; negative infinity can exclude candidates.
//! Observation evaluates token/validity/key state together. Only a Boolean
//! and selected ID are read back. An observed result can be dropped after a
//! cancellation/admission check without advancing the committed request key.
use super::{
    OperationError, OperationResult, astype, greedy_token, indexing,
    native::{Binary, Reduction, Unary},
    random::{self, CategoricalOutput, RandomKey},
};
use crate::{Array, DType, execution::ExecutionContext};
use std::num::NonZeroUsize;

/// F32 native stochastic-selection policy. Top-k is applied before top-p.
#[derive(Debug, Clone, Copy)]
pub struct Options {
    /// Strictly positive finite temperature; scores are centered before scaling.
    pub temperature: f32,
    /// Retain at most this many descending candidates; values above vocabulary
    /// size have no effect. Native argsort determines ordering of tied logits.
    pub top_k: Option<NonZeroUsize>,
    /// Retain the smallest descending prefix reaching this mass, in (0,1].
    /// One disables nucleus filtering to avoid rounding-dependent exclusions.
    pub top_p: Option<f32>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            temperature: 1.,
            top_k: None,
            top_p: None,
        }
    }
}

impl Options {
    fn validate(self) -> OperationResult<()> {
        if !self.temperature.is_finite()
            || self.temperature <= 0.
            || self
                .top_p
                .is_some_and(|p| !p.is_finite() || p <= 0. || p > 1.)
        {
            return Err(OperationError::InvalidInput(
                "invalid temperature or nucleus probability",
            ));
        }
        Ok(())
    }
}

/// Native selection policy.
#[derive(Debug, Clone, Copy, Default)]
pub enum Mode {
    /// Highest eligible logit; does not advance RNG state.
    #[default]
    Greedy,
    /// Native categorical sampling with explicit key splitting.
    Sampling(Options),
}

/// Request-owned, worker-local native RNG state. No global RNG mutation.
pub struct Sampler {
    key: RandomKey,
}

impl Sampler {
    /// Start a request from all 64 seed bits.
    pub fn new(seed: u64) -> OperationResult<Self> {
        Ok(Self {
            key: RandomKey::from_seed(seed)?,
        })
    }

    /// Restore an explicitly checkpointed native key.
    pub fn from_key(key: RandomKey) -> Self {
        Self { key }
    }

    /// Borrow committed key state for explicit persistence or diagnostics.
    pub fn key(&self) -> &RandomKey {
        &self.key
    }

    /// Build a lazy selection on the shared worker context. Logits must be a
    /// nonempty F32/F16/BF16 vector. An optional Boolean eligibility vector
    /// must have the same shape. Computation explicitly uses F32 scores.
    /// NaN/+infinity inputs and an empty finite candidate set fail at commit.
    pub fn prepare<'a>(
        &'a mut self,
        logits: &Array,
        mode: Mode,
        allowed: Option<&Array>,
        context: &'a ExecutionContext,
    ) -> OperationResult<PendingToken<'a>> {
        super::validate_vocabulary(logits)?;
        if let Mode::Sampling(options) = mode {
            options.validate()?;
        }
        if allowed.is_some_and(|mask| mask.dtype() != DType::Bool || mask.shape() != logits.shape())
        {
            return Err(OperationError::InvalidInput(
                "eligibility mask must be a Boolean vocabulary vector",
            ));
        }
        let stream = context.stream();
        let scores = astype(logits, DType::Float32, stream)?;
        let acceptable = Reduction::All.apply(
            &Binary::LogicalOr.apply(
                &Unary::Isfinite.apply(&scores, stream)?,
                &Unary::Isneginf.apply(&scores, stream)?,
                stream,
            )?,
            None,
            false,
            stream,
        )?;
        let scores = if let Some(mask) = allowed {
            indexing::select(mask, &scores, &Array::from_f32(f32::NEG_INFINITY)?, stream)?
        } else {
            scores
        };
        let candidates = Reduction::Any.apply(
            &Unary::Isfinite.apply(&scores, stream)?,
            None,
            false,
            stream,
        )?;
        let mut valid = Binary::LogicalAnd.apply(&acceptable, &candidates, stream)?;
        let (token, next_key) = match mode {
            Mode::Greedy => (greedy_token(&scores, stream)?, None),
            Mode::Sampling(options) => {
                let maximum = Reduction::Max.apply(&scores, None, false, stream)?;
                let centered = Binary::Subtract.apply(&scores, &maximum, stream)?;
                let mut scores = Binary::Divide.apply(
                    &centered,
                    &Array::from_f32(options.temperature)?,
                    stream,
                )?;
                let retained = options
                    .top_k
                    .map_or(scores.size(), |k| k.get().min(scores.size()));
                let nucleus = options.top_p.filter(|p| *p < 1.);
                let mut order = None;
                if retained < scores.size() || nucleus.is_some() {
                    let sorted =
                        indexing::argsort(&Unary::Negative.apply(&scores, stream)?, None, stream)?;
                    scores = indexing::take(&scores, &sorted, None, stream)?;
                    if retained < scores.size() {
                        scores = indexing::slice(&scores, &[0], &[retained as i32], &[1], stream)?;
                    }
                    order = Some(sorted.prefix(retained, stream)?);
                    if let Some(p) = nucleus {
                        let normalizer =
                            Reduction::Logsumexp.apply(&scores, None, false, stream)?;
                        let probabilities = Unary::Exp.apply(
                            &Binary::Subtract.apply(&scores, &normalizer, stream)?,
                            stream,
                        )?;
                        let before =
                            indexing::cumsum(&probabilities, None, false, false, None, stream)?;
                        let keep = Binary::Less.apply(&before, &Array::from_f32(p)?, stream)?;
                        scores = indexing::select(
                            &keep,
                            &scores,
                            &Array::from_f32(f32::NEG_INFINITY)?,
                            stream,
                        )?;
                    }
                }
                let finite = Reduction::Any.apply(
                    &Unary::Isfinite.apply(&scores, stream)?,
                    None,
                    false,
                    stream,
                )?;
                valid = Binary::LogicalAnd.apply(&valid, &finite, stream)?;
                let (draw, next) = self.key.split(stream)?;
                let local =
                    random::categorical(&scores, 0, CategoricalOutput::Reduced, &draw, stream)?;
                // Clamp only to make the deferred gather memory-safe. The
                // original index-range predicate is required for commit, so
                // no invalid or fabricated selection can become a token.
                let (local, in_range) =
                    indexing::Indices::bounded_scalar(local, scores.size(), stream)?;
                valid = Binary::LogicalAnd.apply(&valid, &in_range, stream)?;
                let token = if let Some(order) = order {
                    indexing::take(order.array(), &local, None, stream)?
                } else {
                    local.array().clone()
                };
                (token, Some(next))
            }
        };
        Ok(PendingToken {
            owner: self,
            context,
            token,
            valid,
            next_key,
            vocabulary: logits.size(),
        })
    }
}

/// A prepared selection borrowing its request state and worker context.
/// Dropping it aborts the selection without advancing the request key.
///
/// ```compile_fail
/// use mlx_ffi::{Array,execution::ExecutionContext,ops::sampling::{Sampler,Mode}};
/// let context=ExecutionContext::mlx_default().unwrap();
/// let logits=Array::from_f32_slice(&[0.,1.],&[2]).unwrap();
/// let mut sampler=Sampler::new(42).unwrap();
/// let first=sampler.prepare(&logits,Mode::Greedy,None,&context).unwrap();
/// let _second=sampler.prepare(&logits,Mode::Greedy,None,&context).unwrap();
/// first.commit().unwrap();
/// ```
#[must_use = "commit the selection or drop it to abort without advancing RNG"]
pub struct PendingToken<'a> {
    owner: &'a mut Sampler,
    context: &'a ExecutionContext,
    token: Array,
    valid: Array,
    next_key: Option<RandomKey>,
    vocabulary: usize,
}

impl<'a> PendingToken<'a> {
    /// Evaluate output/state together, observe one Boolean and one token ID,
    /// and commit key advancement only on success. No vocabulary readback.
    pub fn commit(self) -> OperationResult<u32> {
        Ok(self.observe()?.commit())
    }

    /// Evaluate and validate a scalar token without advancing request state.
    /// Callers can check cancellation/admission before committing the observed
    /// result. Dropping the result aborts the draw after native work is drained.
    pub fn observe(self) -> OperationResult<ObservedToken<'a>> {
        let key = self.next_key.as_ref().unwrap_or(&self.owner.key);
        self.context
            .evaluate(&[self.valid.clone(), self.token.clone(), key.array().clone()])?;
        if !self.valid.data_bool()?[0] {
            return Err(OperationError::InvalidInput(
                "invalid logits or no eligible finite token",
            ));
        }
        let token = self.token.data_u32()?[0];
        if token as usize >= self.vocabulary {
            return Err(OperationError::InvalidInput(
                "native token index is out of range",
            ));
        }
        Ok(ObservedToken {
            owner: self.owner,
            token,
            next_key: self.next_key,
        })
    }
}

/// Validated scalar selection awaiting the caller's admission/commit decision.
#[must_use = "commit an admitted token or drop it to abort without advancing RNG"]
pub struct ObservedToken<'a> {
    owner: &'a mut Sampler,
    token: u32,
    next_key: Option<RandomKey>,
}

impl ObservedToken<'_> {
    /// Read the selected token ID without changing request RNG state.
    pub fn token(&self) -> u32 {
        self.token
    }

    /// Install the prepared next key and return this token ID.
    /// All native evaluation and validation completed during observation.
    pub fn commit(self) -> u32 {
        if let Some(next_key) = self.next_key {
            self.owner.key = next_key;
        }
        self.token
    }
}
