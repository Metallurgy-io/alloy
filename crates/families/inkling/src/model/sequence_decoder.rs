//! Transactional sequence decoder using the same 48 application schedule.
use super::*;

impl Model {
    /// Execute a nonempty original-quantized token chunk as sequence arrays.
    /// Requested positions are relative to this chunk; their order and repeats
    /// are preserved. Output is `[requested_positions, unpadded_vocabulary]`.
    /// Cache publication occurs only after output and all state roots finish.
    pub fn sequence_array_with_cancel(
        &self,
        tokens: &[u32],
        cache: &mut Cache,
        stream: &Stream,
        cancelled: &mut dyn FnMut() -> bool,
        requested_positions: &[usize],
    ) -> Result<Array> {
        if self.contract != NumericalContract::OriginalQuantized
            || cache.owner != self.owner
            || tokens.is_empty()
            || tokens.len() > cache.capacity.saturating_sub(cache.len)
            || tokens
                .iter()
                .any(|&id| id as usize >= self.config.text_config.unpadded_vocab_size)
            || requested_positions.is_empty()
            || requested_positions.len() > tokens.len()
            || requested_positions
                .iter()
                .any(|&position| position >= tokens.len())
        {
            return Err("invalid original sequence request or foreign/full cache".into());
        }
        check_cancel(cancelled)?;
        let context = self
            .context
            .as_ref()
            .ok_or("sequence decoder requires shared execution context")?;
        let input = self.embedding_sequence(tokens, stream)?;
        let mut layers = cache.layers.clone();
        let hidden = self.step_native(&input, &mut layers, cache.len, stream, cancelled, false)?;
        if hidden.shape() != [tokens.len(), self.config.text_config.hidden_size] {
            return Err("sequence decoder returned invalid hidden geometry".into());
        }
        check_cancel(cancelled)?;
        let ids: Vec<u32> = requested_positions
            .iter()
            .map(|&position| u32::try_from(position))
            .collect::<std::result::Result<_, _>>()?;
        let indices = mlx_ffi::ops::indexing::Indices::from_u32_slice(&ids, tokens.len())?;
        let selected = mlx_ffi::ops::indexing::take(&hidden, &indices, Some(0), stream)?;
        let op = self.operations(stream);
        let c = &self.config.text_config;
        let logits = op.f32(&op.linear(&selected, self.w("lm_head.weight")?)?)?;
        let logits = op.slice(
            &logits,
            &[0, 0],
            &[
                requested_positions.len() as i32,
                c.unpadded_vocab_size as i32,
            ],
            &[1, 1],
        )?;
        let result = op.scale(
            &op.tanh(&op.scale(&logits, c.final_logit_softcapping.recip())?)?,
            c.final_logit_softcapping,
        )?;
        let mut roots = vec![result.clone(), hidden];
        roots.extend(layers.iter().flat_map(|layer| {
            layer
                .keys
                .iter()
                .chain(layer.values.iter())
                .chain(layer.conv.iter().flatten())
                .cloned()
        }));
        // Observe one combined predicate for every published numerical root,
        // including unrequested hidden positions and all48application states.
        let mut finite = Array::from_bool_slice(&[true], &[])?;
        for root in &roots {
            let valid = mlx_ffi::ops::native::Reduction::All.apply(
                &mlx_ffi::ops::native::Unary::Isfinite.apply(root, stream)?,
                None,
                false,
                stream,
            )?;
            finite = mlx_ffi::ops::native::Binary::LogicalAnd.apply(&finite, &valid, stream)?;
        }
        roots.push(finite.clone());
        let pending = context.evaluate_async(&roots)?;
        let cancellation = check_cancel(cancelled);
        pending.wait()?;
        cancellation?;
        if !finite.data_bool()?[0] {
            return Err("non-finite sequence decoder output".into());
        }
        check_cancel(cancelled)?;
        cache.layers = layers;
        cache.len += tokens.len();
        Ok(result)
    }
}

#[cfg(test)]
mod diagnostic_tests {
    use super::*;
    #[test]
    #[ignore = "requires original synthetic checkpoint; diagnostic source-local trace"]
    fn sequence_first_divergent_layer_diagnostic() -> Result<()> {
        let directory =
            std::path::PathBuf::from(std::env::var("ALLOY_INKLING_ORIGINAL_REFERENCE_DIR")?);
        let reference: serde_json::Value = serde_json::from_slice(&std::fs::read(
            directory.join("original_quantized_reference.json"),
        )?)?;
        let tokens: Vec<u32> = reference["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect();
        let device = mlx_ffi::Device::new(mlx_ffi::DeviceType::Cpu, 0)?;
        let context = Rc::new(mlx_ffi::execution::ExecutionContext::for_device(&device)?);
        let model = Model::load_original_with_cancel(&directory, context.clone(), &mut || false)?;
        let mut cache = model.new_cache(tokens.len())?;
        let mut expected = Vec::new();
        for &token in &tokens {
            let (_, trace) = model.step_traced(token, &mut cache, context.stream())?;
            expected.push(trace);
        }
        *model.trace.borrow_mut() = Some(Vec::new());
        let mut cache = model.new_cache(tokens.len())?;
        let _ = model.sequence_array_with_cancel(
            &tokens,
            &mut cache,
            context.stream(),
            &mut || false,
            &[tokens.len() - 1],
        )?;
        let actual = model.trace.borrow_mut().take().unwrap();
        let width = model.config.text_config.hidden_size;
        for (application, (physical, values)) in actual.iter().enumerate() {
            let mut maximum = 0f32;
            let mut worst = 0;
            for token in 0..tokens.len() {
                for col in 0..width {
                    let e = expected[token][application].1[col];
                    let a = values[token * width + col];
                    if (a - e).abs() > maximum {
                        maximum = (a - e).abs();
                        worst = token;
                    }
                }
            }
            eprintln!(
                "sequence trace application={application} physical={physical} max_abs={maximum} worst_token={worst}"
            );
            if maximum > 0. {
                break;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod precision_diagnostics {
    use super::*;
    #[test]
    #[ignore = "requires original fixture and explicit external diagnostic destination"]
    fn original_layer12_precision_components() -> Result<()> {
        let directory =
            std::path::PathBuf::from(std::env::var("ALLOY_INKLING_ORIGINAL_REFERENCE_DIR")?);
        let output = std::path::PathBuf::from(std::env::var("ALLOY_INKLING_COMPONENT_OUTPUT")?);
        if !output.starts_with("/Users/ryanoboyle/.codex/artifacts/") || output.exists() {
            return Err("diagnostic output must be new external artifact".into());
        }
        let reference: serde_json::Value = serde_json::from_slice(&std::fs::read(
            directory.join("original_quantized_reference.json"),
        )?)?;
        let tokens: Vec<u32> = reference["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .take(3)
            .map(|x| x.as_u64().unwrap() as u32)
            .collect();
        let device = mlx_ffi::Device::new(mlx_ffi::DeviceType::Cpu, 0)?;
        let context = Rc::new(mlx_ffi::execution::ExecutionContext::for_device(&device)?);
        let model = Model::load_original_with_cancel(&directory, context.clone(), &mut || false)?;
        let mut cache = model.new_cache(8)?;
        let mut components = Vec::new();
        for token in tokens {
            let (_, _, values) =
                model.step_component_traced(token, &mut cache, context.stream(), 12)?;
            components.push(values);
        }
        std::fs::write(output, serde_json::to_vec_pretty(&components)?)?;
        Ok(())
    }
}
