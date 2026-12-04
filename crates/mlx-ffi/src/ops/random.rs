//! Explicit MLX PRNG keys. Splitting builds native graphs on the caller stream.
//! Keys are immutable; callers decide when a generated token commits new state.
use super::{OperationError, OperationResult, PendingArray};
use crate::{Array, DType, Stream, bindings as sys};

/// An owned native uint32 array of shape `[2]`, suitable for MLX random APIs.
/// Cloning preserves the same key; it does not advance the random sequence.
#[derive(Clone)]
pub struct RandomKey(Array);

/// Native random unsigned integers. `width` is measured in bytes (1, 2, or 4).
/// MLX rejects unsupported widths and shapes; the key is always explicit.
pub fn bits(shape: &[i32], width: i32, key: &RandomKey, stream: &Stream) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: readable shape, live borrowed key/stream, unique output slot.
    let status = unsafe {
        sys::mlx_random_bits(
            &mut out.raw,
            shape.as_ptr(),
            shape.len(),
            width,
            key.array().as_raw(),
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// Native shuffled indices for `[0, count)`, with MLX's output dtype.
pub fn permutation_indices(count: i32, key: &RandomKey, stream: &Stream) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: live borrowed key/stream and owned output; native validates count.
    let status = unsafe {
        sys::mlx_random_permutation_arange(
            &mut out.raw,
            count,
            key.array().as_raw(),
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// Shuffle an array along an axis without casting its elements.
pub fn permutation(
    input: &Array,
    axis: i32,
    key: &RandomKey,
    stream: &Stream,
) -> OperationResult<Array> {
    // MLX permutation indexes x.shape(axis) before validating the axis.
    // Guard this metadata access to avoid an unchecked native index.
    let rank = input.ndim() as i64;
    if (axis as i64) < -rank || (axis as i64) >= rank {
        return Err(OperationError::InvalidInput(
            "permutation axis is out of range",
        ));
    }
    let mut out = PendingArray::new();
    // SAFETY: axis is in range; borrowed live inputs and owned output slot.
    let status = unsafe {
        sys::mlx_random_permutation(
            &mut out.raw,
            input.as_raw(),
            axis,
            key.array().as_raw(),
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// Native multivariate-normal sampling, including its SVD dependency.
/// MLX currently requires float32; unsupported backend failures may occur
/// during evaluation of the returned graph. There is no processor fallback.
pub fn multivariate_normal(
    mean: &Array,
    covariance: &Array,
    shape: &[i32],
    dtype: DType,
    key: &RandomKey,
    stream: &Stream,
) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: live borrowed arrays/key/stream, readable shape and owned output.
    let status = unsafe {
        sys::mlx_random_multivariate_normal(
            &mut out.raw,
            mean.as_raw(),
            covariance.as_raw(),
            shape.as_ptr(),
            shape.len(),
            dtype as u32,
            key.array().as_raw(),
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// Which MLX categorical overload to call. Samples use replacement.
#[derive(Debug, Clone, Copy)]
pub enum CategoricalOutput<'a> {
    /// Remove the sampled axis from the logits shape.
    Reduced,
    /// Append a sample dimension after the reduced logits dimensions.
    Samples(i32),
    /// Explicit output shape, broadcast-compatible with the reduced logits.
    Shape(&'a [i32]),
}

/// Sample native categorical indices without materializing the logits.
///
/// The owned result is uint32. MLX validates axes, shapes and dtypes and
/// selects its Gumbel or inverse-CDF algorithm. The supplied key is borrowed
/// and is never advanced; split and commit request state explicitly.
pub fn categorical(
    logits: &Array,
    axis: i32,
    output: CategoricalOutput<'_>,
    key: &RandomKey,
    stream: &Stream,
) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: live borrowed arrays/stream, valid shape slice for the call and
    // a unique output slot. Every overload receives a non-null explicit key.
    let status = unsafe {
        match output {
            CategoricalOutput::Reduced => sys::mlx_random_categorical(
                &mut out.raw,
                logits.as_raw(),
                axis,
                key.array().as_raw(),
                stream.as_raw(),
            ),
            CategoricalOutput::Samples(count) => sys::mlx_random_categorical_num_samples(
                &mut out.raw,
                logits.as_raw(),
                axis,
                count,
                key.array().as_raw(),
                stream.as_raw(),
            ),
            CategoricalOutput::Shape(shape) => sys::mlx_random_categorical_shape(
                &mut out.raw,
                logits.as_raw(),
                axis,
                shape.as_ptr(),
                shape.len(),
                key.array().as_raw(),
                stream.as_raw(),
            ),
        }
    };
    out.finish(status)
}

/// Native uniform samples in `[low, high)` with broadcastable array bounds.
/// Output shape and floating dtype are explicit; MLX validates both.
pub fn uniform(
    low: &Array,
    high: &Array,
    shape: &[i32],
    dtype: DType,
    key: &RandomKey,
    stream: &Stream,
) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live inputs, readable shape and unique output slot.
    let status = unsafe {
        sys::mlx_random_uniform(
            &mut out.raw,
            low.as_raw(),
            high.as_raw(),
            shape.as_ptr(),
            shape.len(),
            dtype as u32,
            key.array().as_raw(),
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// Native normal samples with scalar location and scale parameters.
/// MLX owns floating/complex dtype and parameter conversion semantics.
pub fn normal(
    shape: &[i32],
    dtype: DType,
    loc: f32,
    scale: f32,
    key: &RandomKey,
    stream: &Stream,
) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: readable shape, borrowed live key/stream and unique output slot.
    let status = unsafe {
        sys::mlx_random_normal(
            &mut out.raw,
            shape.as_ptr(),
            shape.len(),
            dtype as u32,
            loc,
            scale,
            key.array().as_raw(),
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// Native normal samples with optional array location and scale, broadcast to
/// the requested shape. `None` preserves MLX's native absent-parameter form.
pub fn normal_broadcast(
    shape: &[i32],
    dtype: DType,
    loc: Option<&Array>,
    scale: Option<&Array>,
    key: &RandomKey,
    stream: &Stream,
) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    let absent = sys::mlx_array {
        ctx: std::ptr::null_mut(),
    };
    // SAFETY: optional absent handles are supported by the pinned adapter;
    // present inputs are live and output is uniquely owned.
    let status = unsafe {
        sys::mlx_random_normal_broadcast(
            &mut out.raw,
            shape.as_ptr(),
            shape.len(),
            dtype as u32,
            loc.map_or(absent, Array::as_raw),
            scale.map_or(absent, Array::as_raw),
            key.array().as_raw(),
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// Native standard Gumbel samples; no host RNG or numerical fallback.
pub fn gumbel(
    shape: &[i32],
    dtype: DType,
    key: &RandomKey,
    stream: &Stream,
) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: readable shape and live borrowed key/stream; owned output slot.
    let status = unsafe {
        sys::mlx_random_gumbel(
            &mut out.raw,
            shape.as_ptr(),
            shape.len(),
            dtype as u32,
            key.array().as_raw(),
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// Native Laplace samples with scalar location and scale.
pub fn laplace(
    shape: &[i32],
    dtype: DType,
    loc: f32,
    scale: f32,
    key: &RandomKey,
    stream: &Stream,
) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: readable shape and live borrowed key/stream; owned output slot.
    let status = unsafe {
        sys::mlx_random_laplace(
            &mut out.raw,
            shape.as_ptr(),
            shape.len(),
            dtype as u32,
            loc,
            scale,
            key.array().as_raw(),
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// Native truncated-normal samples with broadcastable array bounds.
pub fn truncated_normal(
    lower: &Array,
    upper: &Array,
    shape: &[i32],
    dtype: DType,
    key: &RandomKey,
    stream: &Stream,
) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: live borrowed arrays/stream, readable shape and owned output.
    let status = unsafe {
        sys::mlx_random_truncated_normal(
            &mut out.raw,
            lower.as_raw(),
            upper.as_raw(),
            shape.as_ptr(),
            shape.len(),
            dtype as u32,
            key.array().as_raw(),
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// Native Boolean Bernoulli samples with broadcastable probability array.
/// Preserve native out-of-range/NaN probability behavior without host clipping.
pub fn bernoulli(
    probability: &Array,
    shape: &[i32],
    key: &RandomKey,
    stream: &Stream,
) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: live borrowed array/key/stream, readable shape and owned output.
    let status = unsafe {
        sys::mlx_random_bernoulli(
            &mut out.raw,
            probability.as_raw(),
            shape.as_ptr(),
            shape.len(),
            key.array().as_raw(),
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// Native integer samples in `[low, high)` with broadcastable array bounds.
/// MLX defines dtype, bounds conversion and degenerate-range behavior.
pub fn randint(
    low: &Array,
    high: &Array,
    shape: &[i32],
    dtype: DType,
    key: &RandomKey,
    stream: &Stream,
) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: live borrowed arrays/key/stream, readable shape and owned output.
    let status = unsafe {
        sys::mlx_random_randint(
            &mut out.raw,
            low.as_raw(),
            high.as_raw(),
            shape.as_ptr(),
            shape.len(),
            dtype as u32,
            key.array().as_raw(),
            stream.as_raw(),
        )
    };
    out.finish(status)
}

impl RandomKey {
    /// Construct a key from all 64 seed bits without changing the global RNG.
    /// MLX's seed constructor has no stream parameter.
    pub fn from_seed(seed: u64) -> OperationResult<Self> {
        let mut out = PendingArray::new();
        // SAFETY: a unique owned output slot; native key takes only a seed.
        let status = unsafe { sys::mlx_random_key(&mut out.raw, seed) };
        Ok(Self(out.finish(status)?))
    }

    /// Adopt a checkpointed key with native shape and dtype, without evaluation.
    pub fn from_array(array: Array) -> OperationResult<Self> {
        if array.dtype() != DType::Uint32 || array.shape() != [2] {
            return Err(OperationError::InvalidInput(
                "PRNG key requires uint32 shape [2]",
            ));
        }
        Ok(Self(array))
    }

    /// Borrow the MLX-owned array for serialization or another native operation.
    pub fn array(&self) -> &Array {
        &self.0
    }

    /// Split into two owned keys; the source key remains reusable and unchanged.
    pub fn split(&self, stream: &Stream) -> OperationResult<(Self, Self)> {
        let mut first = PendingArray::new();
        let mut second = PendingArray::new();
        // SAFETY: distinct owned outputs and borrowed live key/stream handles.
        let status = unsafe {
            sys::mlx_random_split(
                &mut first.raw,
                &mut second.raw,
                self.0.as_raw(),
                stream.as_raw(),
            )
        };
        Ok((Self(first.finish(status)?), Self(second.finish(status)?)))
    }

    /// Split into an owned `[count, 2]` uint32 array. Zero is allowed by MLX;
    /// negative counts return the native error. No key is read back to the host.
    pub fn split_array(&self, count: i32, stream: &Stream) -> OperationResult<Array> {
        let mut out = PendingArray::new();
        // SAFETY: unique output and live borrowed inputs; native validates count.
        let status = unsafe {
            sys::mlx_random_split_num(&mut out.raw, self.0.as_raw(), count, stream.as_raw())
        };
        out.finish(status)
    }
}
