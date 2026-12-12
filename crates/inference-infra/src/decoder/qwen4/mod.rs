//! Qwen4-35B-A3B text components. Decode one token at a time so a backing
//! store can read just the selected experts instead of the whole bank.
use mlx_ffi::{
    Array, Stream,
    ops::{self, AffineExperts, OperationError, OperationResult, SwitchGluExperts},
};
pub const WIDTH: usize = 2048;
pub const INNER: usize = 512;
pub const EXPERTS: usize = 256;
pub const TOP_K: usize = 8;

/// Packed MLX affine 4-bit, group 64. Weights are transposed in the checkpoint.
pub struct Packed {
    pub words: Array,
    pub scales: Array,
    pub biases: Array,
}
impl Packed {
    fn bank(&self) -> AffineExperts<'_> {
        AffineExperts {
            packed: &self.words,
            scales: &self.scales,
            biases: &self.biases,
            bits: 4,
            group_size: 64,
        }
    }
    pub fn project(&self, x: &Array, stream: &Stream) -> OperationResult<Array> {
        ops::quantized_matmul(
            x,
            &self.words,
            &self.scales,
            &self.biases,
            true,
            64,
            4,
            stream,
        )
    }
}
pub struct Expert {
    pub gate: Packed,
    pub up: Packed,
    pub down: Packed,
}
pub struct MoeLayer {
    /// BF16 router expanded to F32 for the dot products and top-k scores.
    pub router: Array,
    pub shared: Expert,
    pub shared_gate: Packed,
}
impl MoeLayer {
    /// The callback returns eight contiguous expert slices in the requested
    /// order. A failure leaves all decoder state untouched.
    pub fn decode(
        &self,
        x: &Array,
        stream: &Stream,
        load: impl FnOnce(&[usize; TOP_K]) -> OperationResult<Expert>,
    ) -> OperationResult<Array> {
        if x.shape() != [1, WIDTH] || self.router.shape() != [EXPERTS, WIDTH] {
            return Err(OperationError::InvalidInput("Qwen4 router shape"));
        }
        let logits = ops::to_vec_f32(&ops::linear(x, &self.router, stream)?, stream)?;
        let ids = route(&logits)?;
        let expert = load(&ids)?;
        if expert.gate.words.shape() != [TOP_K, INNER, WIDTH / 8]
            || self.shared.gate.words.shape() != [INNER, WIDTH / 8]
        {
            return Err(OperationError::InvalidInput("Qwen4 expert shape"));
        }
        let scores = Array::from_f32_slice(&ids.map(|i| logits[i]), &[1, TOP_K as i32])?;
        let banks = SwitchGluExperts {
            gate: expert.gate.bank(),
            up: expert.up.bank(),
            down: expert.down.bank(),
        };
        let routed = ops::routed_swiglu(x, &scores, &banks, TOP_K, true, stream)?;
        let gate = ops::silu(&self.shared.gate.project(x, stream)?, stream)?;
        let hidden = ops::multiply(&gate, &self.shared.up.project(x, stream)?, stream)?;
        let shared = self.shared.down.project(&hidden, stream)?;
        let weight = ops::sigmoid(&self.shared_gate.project(x, stream)?, stream)?;
        if weight.shape() != [1, 1] {
            return Err(OperationError::InvalidInput(
                "Qwen4 shared gate must be scalar",
            ));
        }
        let weighted = ops::multiply(
            &shared,
            &ops::broadcast_to(&weight, &[1, WIDTH], stream)?,
            stream,
        )?;
        ops::residual_add(&routed, &weighted, stream)
    }
}
fn route(logits: &[f32]) -> OperationResult<[usize; TOP_K]> {
    if logits.len() != EXPERTS || logits.iter().any(|v| !v.is_finite()) {
        return Err(OperationError::InvalidInput("invalid Qwen4 router logits"));
    }
    let mut ids: [usize; EXPERTS] = std::array::from_fn(|i| i);
    ids.sort_unstable_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
    Ok(std::array::from_fn(|i| ids[i]))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn top_eight_are_distinct_and_stable() {
        let mut scores = [0.; EXPERTS];
        scores[220] = 1000.;
        scores[33] = 100.;
        assert_eq!(route(&scores).unwrap(), [220, 33, 0, 1, 2, 3, 4, 5]);
        scores[240] = f32::NAN;
        assert!(route(&scores).is_err());
    }
}
mod store;
pub use store::Store;
mod text;
pub use text::Decoder;
