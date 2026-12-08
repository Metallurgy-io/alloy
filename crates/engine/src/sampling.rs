//! Worker-local seeded token selection; no model-global RNG or mutable policy.
use crate::{
    error::EngineError,
    family::{ExecutionControl, NativeTokenLogits},
    types::{DecodingMode, GenerationOptions},
};
use std::hash::{BuildHasher, Hasher};

pub(crate) struct TokenSampler {
    state: u64,
    seed: u64,
    native: Option<mlx_ffi::ops::sampling::Sampler>,
}
impl TokenSampler {
    pub(crate) fn new(options: &GenerationOptions) -> Self {
        // RandomState obtains per-instance entropy without a process-wide RNG.
        // Explicit seeds instead make a request's draw sequence reproducible.
        let seed = options.seed().unwrap_or_else(|| {
            std::collections::hash_map::RandomState::new()
                .build_hasher()
                .finish()
        });
        Self {
            state: seed,
            seed,
            native: None,
        }
    }

    /// Observe a scalar selection on the owning native worker. The returned
    /// selection retains the uncommitted next key through model execution;
    /// cancellation/error drops it without advancing request state.
    pub(crate) fn observe_native<'a>(
        &'a mut self,
        logits: &'a NativeTokenLogits,
        mode: &DecodingMode,
        mask: Option<&mlx_ffi::Array>,
        control: &ExecutionControl,
    ) -> Result<mlx_ffi::ops::sampling::ObservedToken<'a>, EngineError> {
        use mlx_ffi::ops::sampling::{Mode, Options, Sampler};
        control.check_cancelled()?;
        if self.native.is_none() {
            self.native = Some(Sampler::new(self.seed).map_err(native_sampling_error)?);
        }
        let sampler = self.native.as_mut().ok_or_else(|| EngineError::Internal {
            message: "native sampler initialization lost state".to_owned(),
        })?;
        let mode = match mode {
            DecodingMode::Greedy => Mode::Greedy,
            DecodingMode::Sampling {
                temperature,
                top_k,
                top_p,
            } => Mode::Sampling(Options {
                temperature: *temperature,
                top_k: *top_k,
                top_p: *top_p,
            }),
        };
        let observed = sampler
            .prepare(logits.array(), mode, mask, logits.context())
            .map_err(native_sampling_error)?
            .observe()
            .map_err(native_sampling_error)?;
        control.check_cancelled()?;
        Ok(observed)
    }
    fn uniform(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.state;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        x ^= x >> 31;
        (x >> 11) as f64 * (1.0 / 9007199254740992.0)
    }
    pub(crate) fn select(
        &mut self,
        logits: &[f32],
        mode: &DecodingMode,
    ) -> Result<u32, EngineError> {
        if logits.is_empty() || logits.iter().any(|x| !x.is_finite()) {
            return Err(EngineError::invalid_request(
                "logits",
                "expected a nonempty finite vocabulary",
            ));
        }
        let greedy = || {
            let mut best = 0;
            for i in 1..logits.len() {
                if logits[i] > logits[best] {
                    best = i;
                }
            }
            u32::try_from(best)
                .map_err(|_| EngineError::invalid_request("vocabulary", "token exceeds u32"))
        };
        let DecodingMode::Sampling {
            temperature,
            top_p,
            top_k,
        } = mode
        else {
            return greedy();
        };
        if !temperature.is_finite()
            || *temperature <= 0.0
            || top_p.is_some_and(|p| !p.is_finite() || p <= 0.0 || p > 1.0)
        {
            return Err(EngineError::invalid_request(
                "sampling",
                "invalid temperature or nucleus probability",
            ));
        }
        let mut candidates = Vec::new();
        candidates
            .try_reserve_exact(logits.len())
            .map_err(|_| EngineError::AllocationFailed {
                operation: "sampling vocabulary",
                requested_bytes: logits
                    .len()
                    .checked_mul(std::mem::size_of::<(usize, f64)>())
                    .and_then(|n| u64::try_from(n).ok()),
            })?;
        candidates.extend(logits.iter().enumerate().map(|(i, &v)| (i, f64::from(v))));
        candidates.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        if let Some(k) = top_k {
            candidates.truncate(k.get().min(candidates.len()));
        }
        let maximum = candidates[0].1;
        for (_, value) in &mut candidates {
            *value = ((*value - maximum) / f64::from(*temperature)).exp();
        }
        let sum: f64 = candidates.iter().map(|x| x.1).sum();
        if let Some(p) = top_p {
            let threshold = f64::from(*p) * sum;
            let mut cumulative = 0.0;
            let mut retained = 0;
            for (_, value) in &candidates {
                cumulative += value;
                retained += 1;
                if cumulative >= threshold {
                    break;
                }
            }
            candidates.truncate(retained);
        }
        let sum: f64 = candidates.iter().map(|x| x.1).sum();
        let draw = self.uniform() * sum;
        let mut cumulative = 0.0;
        for &(id, weight) in &candidates {
            cumulative += weight;
            if draw < cumulative {
                return u32::try_from(id)
                    .map_err(|_| EngineError::invalid_request("vocabulary", "token exceeds u32"));
            }
        }
        u32::try_from(candidates.last().expect("nonempty nucleus").0)
            .map_err(|_| EngineError::invalid_request("vocabulary", "token exceeds u32"))
    }
}

fn native_sampling_error(error: mlx_ffi::ops::OperationError) -> EngineError {
    EngineError::ExecutionFailed {
        stage: "native token selection",
        message: error.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::num::NonZeroUsize;

    #[test]
    fn native_request_sampling_commits_only_successful_draws() {
        use crate::{cancellation::CancellationSource, types::RequestId};
        use std::rc::Rc;
        let context = Rc::new(mlx_ffi::execution::ExecutionContext::mlx_default().unwrap());
        let logits = NativeTokenLogits::new(
            mlx_ffi::Array::from_f32_slice(&[0., 1., 2., 3.], &[4]).unwrap(),
            context,
        )
        .unwrap();
        let mode = DecodingMode::Sampling {
            temperature: 0.75,
            top_k: NonZeroUsize::new(3),
            top_p: Some(0.9),
        };
        let options = GenerationOptions::new(8, mode.clone(), Some(73)).unwrap();
        let mut a = TokenSampler::new(&options);
        let mut b = TokenSampler::new(&options);
        let cancellation = CancellationSource::new();
        let control = ExecutionControl::new(
            RequestId::new("native-sampling").unwrap(),
            cancellation.token(),
        );
        let abandoned = a.observe_native(&logits, &mode, None, &control).unwrap();
        let first = abandoned.token();
        drop(abandoned);
        for index in 0..8 {
            let observed = a.observe_native(&logits, &mode, None, &control).unwrap();
            let expected = b.observe_native(&logits, &mode, None, &control).unwrap();
            if index == 0 {
                assert_eq!(observed.token(), first);
            }
            assert_eq!(observed.token(), expected.token());
            assert!((1..=3).contains(&observed.token()));
            observed.commit();
            expected.commit();
        }
        cancellation.request_cancel();
        assert!(a.observe_native(&logits, &mode, None, &control).is_err());
    }
    #[test]
    fn seeded_temperature_sampling_repeats_and_obeys_top_k_and_nucleus() {
        let mode = DecodingMode::Sampling {
            temperature: 1.,
            top_p: Some(1.),
            top_k: None,
        };
        let opts = GenerationOptions::new(64, mode.clone(), Some(73)).unwrap();
        let mut a = TokenSampler::new(&opts);
        let mut b = TokenSampler::new(&opts);
        let draws: Vec<_> = (0..128)
            .map(|_| a.select(&[0., 0., 0., 0.], &mode).unwrap())
            .collect();
        assert_eq!(
            draws,
            (0..128)
                .map(|_| b.select(&[0., 0., 0., 0.], &mode).unwrap())
                .collect::<Vec<_>>()
        );
        assert!(draws.iter().all(|x| *x < 4));
        for id in 0..4 {
            assert!(draws.contains(&id));
        }
        for (p, k) in [(Some(0.01), None), (None, NonZeroUsize::new(1))] {
            let constrained = DecodingMode::Sampling {
                temperature: 0.5,
                top_p: p,
                top_k: k,
            };
            for _ in 0..32 {
                assert_eq!(a.select(&[-10., 5., 0.], &constrained).unwrap(), 1);
            }
        }
    }
    #[test]
    fn greedy_ties_and_invalid_logits_are_explicit() {
        let mut sampler = TokenSampler::new(&GenerationOptions::greedy(1).unwrap());
        assert_eq!(
            sampler
                .select(&[2., 2., 1.], &DecodingMode::Greedy)
                .unwrap(),
            0
        );
        assert!(sampler.select(&[], &DecodingMode::Greedy).is_err());
        assert!(sampler.select(&[f32::NAN], &DecodingMode::Greedy).is_err());
    }
}
