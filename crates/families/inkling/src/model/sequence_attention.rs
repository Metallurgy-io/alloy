//! Sequence-axis attention. Cache storage remains fixed-capacity; the attention
//! context is a bounded old prefix plus this admitted chunk, never stored history.
use super::*;
use mlx_ffi::ops::{creation, indexing};

impl Model {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attention_sequence(
        &self,
        p: &str,
        q_input: &Array,
        k_input: &Array,
        v_input: &Array,
        cache: &mut LayerCache,
        position: usize,
        local: bool,
        op: &TensorOps<'_>,
    ) -> Result<Array> {
        let c = &self.config.text_config;
        let shape = q_input.shape();
        if !op.is_original()
            || shape.len() != 2
            || shape[0] == 0
            || shape[1] != c.hidden_size
            || k_input.shape() != shape
            || v_input.shape() != shape
        {
            return Err("sequence attention requires matching original-mode hidden rows".into());
        }
        let length = shape[0];
        let context_length = position
            .min(cache.kv_capacity)
            .checked_add(length)
            .filter(|&n| n <= i32::MAX as usize)
            .ok_or("sequence attention context too large")?;
        length
            .checked_mul(context_length)
            .filter(|&n| n <= i32::MAX as usize)
            .ok_or("sequence attention metadata exceeds native dimension range")?;
        let end = position
            .checked_add(length)
            .ok_or("attention position overflow")?;
        if end > i32::MAX as usize {
            return Err("attention positions exceed native dimensions".into());
        }
        let a = format!("{p}.self_attn");
        let (heads, kv, dim, extent) = if local {
            (
                c.swa_num_attention_heads,
                c.swa_num_key_value_heads,
                c.swa_head_dim,
                c.sliding_window_size,
            )
        } else {
            (
                c.num_attention_heads,
                c.num_key_value_heads,
                c.head_dim,
                c.rel_extent,
            )
        };
        if heads == 0 || kv == 0 || dim == 0 || extent == 0 || !heads.is_multiple_of(kv) {
            return Err("invalid sequence attention head geometry".into());
        }
        let mut q = op.reshape(
            &op.linear(q_input, self.w(&format!("{a}.q_proj.linear.weight"))?)?,
            &[length, heads, dim],
        )?;
        self.component(&format!("{a}.q_proj.linear"), &q, op)?;
        q = op.clip(
            &op.mul(
                &op.f32(&q)?,
                &op.f32(self.w(&format!("{a}.q_proj.norm.scale"))?)?,
            )?,
            c.qk_l2_clip_threshold,
        )?;
        self.component(&format!("{a}.q_proj"), &q, op)?;
        let tau = if local {
            None
        } else {
            let values: Vec<f32> = (position..end)
                .map(|p| {
                    1. + c.log_scaling_alpha
                        * ((p + 1) as f32 / c.log_scaling_n_floor as f32).max(1.).ln()
                })
                .collect();
            Some(Array::from_f32_slice(&values, &[length as i32, 1, 1])?)
        };
        if let Some(tau) = &tau {
            q = op.bf16(&op.mul(&op.f32(&q)?, tau)?)?;
        }
        let k = self.convolution(
            &format!("{a}.k_proj.sconv"),
            &op.linear(k_input, self.w(&format!("{a}.k_proj.linear.weight"))?)?,
            if local { None } else { Some(k_input) },
            &mut cache.conv[0],
            kv,
            op,
        )?;
        let k = op.clip(&op.reshape(&k, &[length, kv, dim])?, c.qk_l2_clip_threshold)?;
        self.component(&format!("{a}.k_proj"), &k, op)?;
        self.component(&format!("{a}.v_proj.linear.input"), v_input, op)?;
        let v = self.convolution(
            &format!("{a}.v_proj.sconv"),
            &op.linear(v_input, self.w(&format!("{a}.v_proj.linear.weight"))?)?,
            if local { None } else { Some(v_input) },
            &mut cache.conv[1],
            kv,
            op,
        )?;
        let v = op.bf16(&op.norm(&op.reshape(&v, &[length, kv, dim])?, None, c.rms_norm_eps)?)?;
        self.component(&format!("{a}.v_proj"), &v, op)?;
        let (key_storage, keys) =
            sequence_kv_update(cache.keys.as_ref(), &k, cache.kv_capacity, position, op.0)?;
        let (value_storage, values) =
            sequence_kv_update(cache.values.as_ref(), &v, cache.kv_capacity, position, op.0)?;
        let old_count = position.min(cache.kv_capacity);
        let key_start = position - old_count;
        let n = keys.shape()[0];
        let groups = indexing::Indices::from_u32_slice(
            &(0..heads)
                .map(|i| (i / (heads / kv)) as u32)
                .collect::<Vec<_>>(),
            kv,
        )?;
        let keys = indexing::take(&keys, &groups, Some(1), op.0)?;
        let keys = op.transpose(&keys, &[1, 2, 0])?;
        let q = op.transpose(&q, &[1, 0, 2])?;
        let mut scores =
            op.bf16(&op.scale(&op.matmul(&q, &keys)?, (dim as f32).sqrt().recip())?)?;
        let mut rel = op.reshape(
            &op.linear(
                q_input,
                self.w(&format!("{a}.relative_position_bias.linear.weight"))?,
            )?,
            &[length, heads, c.d_rel],
        )?;
        self.component(&format!("{a}.relative_position_bias.linear"), &rel, op)?;
        rel = op.clip(
            &op.mul(
                &op.f32(&rel)?,
                &op.f32(self.w(&format!("{a}.relative_position_bias.norm.scale"))?)?,
            )?,
            c.rel_l2_clip_threshold,
        )?;
        if let Some(tau) = &tau {
            rel = op.bf16(&op.mul(&op.f32(&rel)?, tau)?)?;
        }
        let rel_logits = op.transpose(
            &op.matmul(&rel, self.w(&format!("{a}.relative_position_bias.proj"))?)?,
            &[1, 0, 2],
        )?;
        let mut distances = Vec::with_capacity(length * n);
        let mut bias_mask = Vec::with_capacity(length * n);
        let mut attention_mask = Vec::with_capacity(length * n);
        for query in position..end {
            for key in key_start..end {
                let lag = query.checked_sub(key);
                distances.push(lag.unwrap_or(0).min(extent - 1) as u32);
                bias_mask.push(if lag.is_some_and(|d| d < extent) {
                    1.
                } else {
                    0.
                });
                attention_mask.push(if lag.is_some_and(|d| !local || d < extent) {
                    0.
                } else {
                    f32::NEG_INFINITY
                });
            }
        }
        let ids = indexing::Indices::from_u32_slice(&distances, extent)?
            .reshaped(&[1, length as i32, n as i32], op.0)?;
        let bias = indexing::take_along_axis(&rel_logits, &ids, -1, op.0)?;
        let bias_mask = Array::from_f32_slice(&bias_mask, &[1, length as i32, n as i32])?;
        let bias = op.bf16(&op.mul(&op.f32(&bias)?, &bias_mask)?)?;
        scores = op.add(&scores, &bias)?;
        let mask = op.bf16(&Array::from_f32_slice(
            &attention_mask,
            &[1, length as i32, n as i32],
        )?)?;
        scores = op.add(&scores, &mask)?;
        self.component(&format!("{a}.scores_after_bias"), &scores, op)?;
        let sinks = op.transpose(
            &op.reshape(
                &op.linear(q_input, self.w(&format!("{a}.sink_proj.weight"))?)?,
                &[length, heads, 1],
            )?,
            &[1, 0, 2],
        )?;
        self.component(&format!("{a}.sink_proj"), &sinks, op)?;
        let probs = op.bf16(&op.softmax(&op.f32(&op.concat(&[scores, sinks], 2)?)?, 2)?)?;
        let probs = op.slice(
            &probs,
            &[0, 0, 0],
            &[heads as i32, length as i32, n as i32],
            &[1, 1, 1],
        )?;
        self.component(&format!("{a}.probabilities"), &probs, op)?;
        let values = op.transpose(
            &indexing::take(&values, &groups, Some(1), op.0)?,
            &[1, 0, 2],
        )?;
        // BF16 probabilities/values are exactly represented in F32. Accumulate
        // through native F32 matmul and perform the original BF16 output cast
        // explicitly: BNNS BF16 output conversion depends on batch geometry
        // at a proven ties-to-even midpoint. This remains MLX-native on the
        // selected stream and does not reproduce a CPU instruction order.
        let content = attention_product::bf16_attention_product(&probs, &values, op.0)?;
        let result = op.reshape(&op.transpose(&content, &[1, 0, 2])?, &[length, heads * dim])?;
        self.component(&format!("{a}.attention_content"), &result, op)?;
        let gate = op.sigmoid(
            &op.f32(&op.linear(q_input, self.w(&format!("{a}.o_proj.gate_proj.weight"))?)?)?,
        )?;
        self.component(&format!("{a}.o_proj.gate"), &gate, op)?;
        let result = op.bf16(&op.mul(&op.f32(&result)?, &gate)?)?;
        self.component(&format!("{a}.o_proj.input"), &result, op)?;
        let output = op.linear(&result, self.w(&format!("{a}.o_proj.linear.weight"))?)?;
        cache.keys = Some(key_storage);
        cache.values = Some(value_storage);
        Ok(output)
    }
}

/// Publish at most two contiguous ring writes, independent of chunk length.
/// The returned chronological context includes old rows and all admitted new
/// rows, so early queries in a long local chunk never lose their required past.
fn sequence_kv_update(
    previous: Option<&Array>,
    current: &Array,
    capacity: usize,
    position: usize,
    stream: &Stream,
) -> Result<(Array, Array)> {
    let shape = current.shape();
    if capacity == 0
        || capacity > i32::MAX as usize
        || shape.len() != 3
        || shape.contains(&0)
        || position
            .checked_add(shape[0])
            .is_none_or(|n| n > i32::MAX as usize)
    {
        return Err("invalid sequence KV geometry".into());
    }
    let (length, heads, dim) = (shape[0], shape[1], shape[2]);
    let storage_shape = [capacity as i32, heads as i32, dim as i32];
    let empty;
    let previous = if let Some(previous) = previous {
        if previous.shape() != [capacity, heads, dim] || previous.dtype() != current.dtype() {
            return Err("sequence KV storage shape/dtype mismatch".into());
        }
        previous
    } else {
        if position != 0 {
            return Err("missing sequence KV history".into());
        }
        empty = creation::zeros(&storage_shape, current.dtype(), stream)?;
        &empty
    };
    let old_count = position.min(capacity);
    let context = if old_count == 0 {
        current.clone()
    } else {
        let ids: Vec<u32> = ((position - old_count)..position)
            .map(|p| (p % capacity) as u32)
            .collect();
        let ids = indexing::Indices::from_u32_slice(&ids, capacity)?;
        let old = indexing::take(previous, &ids, Some(0), stream)?;
        indexing::concatenate(&[old, current.clone()], 0, stream)?
    };
    let skip = length.saturating_sub(capacity);
    let count = length - skip;
    let first_slot = (position + skip) % capacity;
    let first_count = count.min(capacity - first_slot);
    let first = indexing::slice(
        current,
        &[skip as i32, 0, 0],
        &[(skip + first_count) as i32, heads as i32, dim as i32],
        &[1, 1, 1],
        stream,
    )?;
    let mut storage = indexing::slice_update(
        previous,
        &first,
        &[first_slot as i32, 0, 0],
        &[(first_slot + first_count) as i32, heads as i32, dim as i32],
        &[1, 1, 1],
        stream,
    )?;
    if first_count < count {
        let rest = count - first_count;
        let second = indexing::slice(
            current,
            &[(skip + first_count) as i32, 0, 0],
            &[length as i32, heads as i32, dim as i32],
            &[1, 1, 1],
            stream,
        )?;
        storage = indexing::slice_update(
            &storage,
            &second,
            &[0, 0, 0],
            &[rest as i32, heads as i32, dim as i32],
            &[1, 1, 1],
            stream,
        )?;
    }
    Ok((storage, context))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sequence_ring_preserves_context_storage_and_owned_snapshots() -> Result<()> {
        for kind in [mlx_ffi::DeviceType::Cpu, mlx_ffi::DeviceType::Gpu] {
            let device = mlx_ffi::Device::new(kind, 0)?;
            if !device.is_available()? {
                continue;
            }
            let context = mlx_ffi::execution::ExecutionContext::for_device(&device)?;
            let stream = context.stream();
            for capacity in [1, 3, 5] {
                for dtype in [DType::Float32, DType::BFloat16] {
                    let mut previous = None;
                    let mut position = 0usize;
                    let mut snapshot = None;
                    for length in [1, 3, 8, 2] {
                        let values: Vec<f32> = (position..position + length)
                            .flat_map(|p| [p as f32; 4])
                            .collect();
                        let current = Array::from_f32_slice(&values, &[length as i32, 2, 2])?;
                        let current = mlx_ffi::ops::astype(&current, dtype, stream)?;
                        let (storage, all) = sequence_kv_update(
                            previous.as_ref(),
                            &current,
                            capacity,
                            position,
                            stream,
                        )?;
                        assert_eq!(storage.shape(), [capacity, 2, 2]);
                        assert_eq!(all.shape(), [position.min(capacity) + length, 2, 2]);
                        let expected: Vec<f32> = (position.saturating_sub(capacity)
                            ..position + length)
                            .flat_map(|p| [p as f32; 4])
                            .collect();
                        let all = mlx_ffi::ops::astype(&all, DType::Float32, stream)?;
                        assert_eq!(mlx_ffi::ops::to_vec_f32(&all, stream)?, expected);
                        position += length;
                        let ids = indexing::Indices::from_u32_slice(
                            &(position.saturating_sub(capacity)..position)
                                .map(|p| (p % capacity) as u32)
                                .collect::<Vec<_>>(),
                            capacity,
                        )?;
                        let chronological = indexing::take(&storage, &ids, Some(0), stream)?;
                        let chronological =
                            mlx_ffi::ops::astype(&chronological, DType::Float32, stream)?;
                        let expected: Vec<f32> = (position.saturating_sub(capacity)..position)
                            .flat_map(|p| [p as f32; 4])
                            .collect();
                        assert_eq!(mlx_ffi::ops::to_vec_f32(&chronological, stream)?, expected);
                        if snapshot.is_none() {
                            snapshot = Some(storage.clone());
                        }
                        previous = Some(storage);
                    }
                    let first =
                        mlx_ffi::ops::astype(snapshot.as_ref().unwrap(), DType::Float32, stream)?;
                    assert_eq!(
                        mlx_ffi::ops::to_vec_f32(&first, stream)?,
                        vec![0.; capacity * 4]
                    );
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod diagnostic_tests {
    use super::*;

    #[test]
    #[ignore = "requires original tiny checkpoint; diagnostic sequence/scalar component localization"]
    fn sequence_attention_matches_scalar_components() -> Result<()> {
        let directory =
            std::path::PathBuf::from(std::env::var("ALLOY_INKLING_ORIGINAL_REFERENCE_DIR")?);
        let kind = if std::env::var_os("ALLOY_INKLING_ATTENTION_METAL").is_some() {
            mlx_ffi::DeviceType::Gpu
        } else {
            mlx_ffi::DeviceType::Cpu
        };
        let device = mlx_ffi::Device::new(kind, 0)?;
        let context = std::rc::Rc::new(mlx_ffi::execution::ExecutionContext::for_device(&device)?);
        let model = Model::load_original_with_cancel(&directory, context.clone(), &mut || false)?;
        let stream = context.stream();
        let op = model.operations(stream);
        let tokens = [1, 17, 3, 42, 5, 23, 8, 31];
        let input = model.embedding_sequence(&tokens, stream)?;
        let mut divergent = Vec::new();
        let only_layer = std::env::var("ALLOY_INKLING_ATTENTION_LAYER")
            .ok()
            .map(|v| v.parse::<usize>())
            .transpose()?;
        for layer in 0..model.config.text_config.num_hidden_layers {
            if only_layer.is_some_and(|only| only != layer) {
                continue;
            }
            let local = model.config.text_config.local_layer_ids.contains(&layer);
            let capacity = if local {
                model.config.text_config.sliding_window_size
            } else {
                16
            };
            let p = format!("model.layers.{layer}");
            let prefix = format!("{p}.self_attn.");
            *model.components.borrow_mut() = Some((prefix.clone(), BTreeMap::new()));
            let mut sequence_cache = LayerCache {
                kv_capacity: capacity,
                ..LayerCache::default()
            };
            let sequence = model.attention_sequence(
                &p,
                &input,
                &input,
                &input,
                &mut sequence_cache,
                0,
                local,
                &op,
            )?;
            let sequence = mlx_ffi::ops::to_vec_f32(&op.f32(&sequence)?, stream)?;
            let sequence_components = model.components.borrow_mut().take().unwrap().1;
            *model.components.borrow_mut() = Some((prefix, BTreeMap::new()));
            let mut scalar_cache = LayerCache {
                kv_capacity: capacity,
                ..LayerCache::default()
            };
            let mut expected = Vec::new();
            for position in 0..tokens.len() {
                let row = op.row(&input, position)?;
                let output = model.attention(
                    &p,
                    &row,
                    &row,
                    &row,
                    &mut scalar_cache,
                    position,
                    local,
                    &op,
                )?;
                expected.extend(mlx_ffi::ops::to_vec_f32(&op.f32(&output)?, stream)?);
            }
            let scalar_components = model.components.borrow_mut().take().unwrap().1;
            let max = sequence
                .iter()
                .zip(&expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            eprintln!("attention diagnostic physical={layer} local={local} output_max_abs={max}");
            if max > 0. {
                divergent.push((layer, max));
            }
            let probability_name = format!("{p}.self_attn.probabilities");
            let value_name = format!("{p}.self_attn.v_proj");
            let content_name = format!("{p}.self_attn.attention_content");
            if let (Some(probabilities), Some(values), Some(contents), Some(scalar_contents)) = (
                sequence_components.get(&probability_name),
                sequence_components.get(&value_name),
                sequence_components.get(&content_name),
                scalar_components.get(&content_name),
            ) {
                let h = probabilities[0]["shape"][0].as_u64().unwrap() as usize;
                let n = probabilities[0]["shape"][2].as_u64().unwrap() as usize;
                let kv = values[0]["shape"][1].as_u64().unwrap() as usize;
                let d = values[0]["shape"][2].as_u64().unwrap() as usize;
                let batched = contents[0]["values"].as_array().unwrap();
                let scalar = scalar_contents[0]["values"].as_array().unwrap();
                let mut product = Vec::new();
                for head in 0..h {
                    let probability = probabilities[0]["values"][head * tokens.len() * n]
                        .as_f64()
                        .unwrap() as f32;
                    for channel in 0..d {
                        let value = values[0]["values"][(head / (h / kv)) * d + channel]
                            .as_f64()
                            .unwrap() as f32;
                        product.push(probability * value);
                    }
                }
                let rounded =
                    op.bf16(&Array::from_f32_slice(&product, &[product.len() as i32])?)?;
                let rounded = mlx_ffi::ops::to_vec_f32(&op.f32(&rounded)?, stream)?;
                for (index, (batch, scalar)) in batched.iter().zip(scalar).enumerate() {
                    let batch = batch.as_f64().unwrap() as f32;
                    let scalar = scalar.as_f64().unwrap() as f32;
                    if batch != scalar {
                        let head = index / d;
                        let channel = index % d;
                        let probability = probabilities[0]["values"][head * tokens.len() * n]
                            .as_f64()
                            .unwrap() as f32;
                        let value = values[0]["values"][(head / (h / kv)) * d + channel]
                            .as_f64()
                            .unwrap() as f32;
                        eprintln!(
                            "attention firsttoken product physical={layer} index={index} p0={probability:?} v0={value:?} f32_product={:?} rounded_bf16={} batch={batch} scalar={scalar}",
                            product[index], rounded[index]
                        );
                        break;
                    }
                }
            }
            for (name, batch) in sequence_components {
                if name.ends_with("sink_proj") {
                    continue;
                } // Stored head-major instead of token-major.
                let scalar_name = name.replace("attention_content_f32_matmul", "attention_content");
                let Some(rows) = scalar_components.get(&scalar_name) else {
                    continue;
                };
                if batch.len() != 1 || rows.len() != tokens.len() {
                    continue;
                }
                if name.ends_with("scores_after_bias") || name.ends_with("probabilities") {
                    let heads = batch[0]["shape"][0].as_u64().unwrap() as usize;
                    let n = batch[0]["shape"][2].as_u64().unwrap() as usize;
                    let values = batch[0]["values"].as_array().unwrap();
                    let mut maximum = 0f32;
                    let mut first = None;
                    for (token, row) in rows.iter().enumerate() {
                        let m = row["shape"][2].as_u64().unwrap() as usize;
                        let key_start = (token + 1).saturating_sub(capacity);
                        for head in 0..heads {
                            for key in 0..m {
                                let actual = values
                                    [(head * tokens.len() + token) * n + key_start + key]
                                    .as_f64()
                                    .unwrap() as f32;
                                let expected =
                                    row["values"][head * m + key].as_f64().unwrap() as f32;
                                maximum = maximum.max((actual - expected).abs());
                                if actual != expected && first.is_none() {
                                    first = Some((token, head, key, actual, expected));
                                }
                            }
                        }
                    }
                    if let Some(first) = first {
                        eprintln!(
                            "attention diagnostic component={name} max_abs={maximum} first_token_head_key_actual_expected={first:?}"
                        );
                    }
                    continue;
                }
                let actual: Vec<f32> = batch[0]["values"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_f64().unwrap() as f32)
                    .collect();
                let scalar: Vec<f32> = rows
                    .iter()
                    .flat_map(|r| {
                        r["values"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|v| v.as_f64().unwrap() as f32)
                    })
                    .collect();
                assert_eq!(actual.len(), scalar.len(), "component {name}");
                let maximum = actual
                    .iter()
                    .zip(&scalar)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max);
                if maximum > 0. {
                    let first = actual
                        .iter()
                        .zip(&scalar)
                        .position(|(a, b)| a != b)
                        .unwrap();
                    eprintln!(
                        "attention diagnostic component={name} max_abs={maximum} first_index={first} batch={} scalar={}",
                        actual[first], scalar[first]
                    );
                }
            }
        }
        assert!(
            divergent.is_empty(),
            "attention diagnostic divergent layers: {divergent:?}"
        );
        Ok(())
    }
}

#[cfg(test)]
mod application40_diagnostics {
    use super::*;

    fn tensor(array: &Array, op: &TensorOps<'_>) -> Result<serde_json::Value> {
        Ok(serde_json::json!({
            "shape": array.shape(), "dtype": format!("{:?}",array.dtype()),
            "values": mlx_ffi::ops::to_vec_f32(&op.f32(array)?,op.0)?,
        }))
    }

    #[test]
    #[ignore = "requires original tiny checkpoint and new external application40 trace destination"]
    fn sequence_application40_value_projection_components() -> Result<()> {
        let directory =
            std::path::PathBuf::from(std::env::var("ALLOY_INKLING_ORIGINAL_REFERENCE_DIR")?);
        let output =
            std::path::PathBuf::from(std::env::var("ALLOY_INKLING_APPLICATION40_TRACE_PATH")?);
        if !output.starts_with("/Users/ryanoboyle/.codex/artifacts/") || output.exists() {
            return Err("application40 trace must be a new external artifact".into());
        }
        let reference: serde_json::Value = serde_json::from_slice(&std::fs::read(
            directory.join("original_quantized_reference.json"),
        )?)?;
        let tokens = reference["tokens"]
            .as_array()
            .ok_or("missing diagnostic tokens")?
            .iter()
            .map(|token| {
                token
                    .as_u64()
                    .and_then(|n| u32::try_from(n).ok())
                    .ok_or("invalid diagnostic token")
            })
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let kind = if std::env::var_os("ALLOY_INKLING_ATTENTION_METAL").is_some() {
            mlx_ffi::DeviceType::Gpu
        } else {
            mlx_ffi::DeviceType::Cpu
        };
        let device = mlx_ffi::Device::new(kind, 0)?;
        let context = Rc::new(mlx_ffi::execution::ExecutionContext::for_device(&device)?);
        let model = Model::load_original_with_cancel(&directory, context.clone(), &mut || false)?;
        let execution = model.config.execution_layers();
        if execution.len() != 48 || execution[40] != 16 {
            return Err("application40 diagnostic fixture mapping changed".into());
        }
        let op = model.operations(context.stream());
        let mut full_cache = model.new_cache(tokens.len() + 2)?;
        *model.components.borrow_mut() = Some(("model.layers.16.".into(), BTreeMap::new()));
        *model.trace.borrow_mut() = Some(Vec::new());
        let requested: Vec<usize> = (0..tokens.len()).collect();
        let result = model.sequence_array_with_cancel(
            &tokens,
            &mut full_cache,
            context.stream(),
            &mut || false,
            &requested,
        )?;
        let full_logits = mlx_ffi::ops::to_vec_f32(&result, op.0)?;
        let full_layers = model.trace.borrow_mut().take().unwrap_or_default();
        let full_components = model
            .components
            .borrow_mut()
            .take()
            .map(|(_, map)| map)
            .unwrap_or_default();
        let layer = &full_cache.layers[40];
        let mut conv = BTreeMap::new();
        for (index, array) in layer.conv.iter().enumerate() {
            if let Some(array) = array {
                conv.insert(index.to_string(), tensor(array, &op)?);
            }
        }
        let full_state = serde_json::json!({
            "length":full_cache.len,"kv_capacity":layer.kv_capacity,
            "keys":layer.keys.as_ref().map(|a|tensor(a,&op)).transpose()?,
            "values":layer.values.as_ref().map(|a|tensor(a,&op)).transpose()?,
            "conv":conv,
            "layout":"Native fixed ring raw slot order; absolute position p is slot p%kv_capacity",
        });
        let mut scalar_cache = model.new_cache(tokens.len() + 2)?;
        let mut incremental = Vec::new();
        let mut scalar_layers = Vec::new();
        for &token in &tokens {
            let (logits, layers, components) =
                model.step_component_traced(token, &mut scalar_cache, context.stream(), 16)?;
            incremental.push(serde_json::json!({"token":token,"logits":logits,"layer_outputs":layers,"components":components}));
            scalar_layers.push(layers);
        }
        let width = model.config.text_config.hidden_size;
        let mut differences = Vec::new();
        for (application, (physical, actual)) in full_layers.iter().enumerate() {
            if actual.len() != tokens.len() * width {
                return Err("unexpected full layer diagnostic geometry".into());
            }
            let mut first = None;
            let mut maximum = 0f32;
            for (token, rows) in scalar_layers.iter().enumerate() {
                let expected = &rows[application].1;
                for channel in 0..width {
                    let a = actual[token * width + channel];
                    let e = expected[channel];
                    maximum = maximum.max((a - e).abs());
                    if a != e && first.is_none() {
                        first = Some((token, channel, a, e));
                    }
                }
            }
            if let Some(first) = first {
                differences.push(serde_json::json!({"application":application,"physical_layer":physical,"max_abs":maximum,"first_token_channel_full_scalar":first}));
            }
        }
        let record = serde_json::json!({
            "diagnostic":"Actual full sequence vs actual scalar incremental component traces; not an independent oracle",
            "physical_layer":16,"application":40,"reference_slot":46,"target_visit":2,
            "tokens":tokens,"backend":format!("{kind:?}"),
            "full":{"components":full_components,"layer_outputs":full_layers,"logits":full_logits,"cache_application40":full_state},
            "incremental":incremental,"first_application_differences":differences,
        });
        std::fs::write(&output, serde_json::to_vec_pretty(&record)?)?;
        eprintln!(
            "application40 trace saved={} full/scalar layer differences={}",
            output.display(),
            record["first_application_differences"]
                .as_array()
                .unwrap()
                .len()
        );
        Ok(())
    }
}
