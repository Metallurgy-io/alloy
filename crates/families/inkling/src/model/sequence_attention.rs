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
        self.component(&format!("{a}.k_proj.linear.input"), k_input, op)?;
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
        application_components(40)
    }

    #[test]
    #[ignore = "requires original tiny checkpoint and new external application30 key trace destination"]
    fn sequence_application30_key_projection_components() -> Result<()> {
        application_components(30)
    }

    fn application_components(default_application: usize) -> Result<()> {
        let directory =
            std::path::PathBuf::from(std::env::var("ALLOY_INKLING_ORIGINAL_REFERENCE_DIR")?);
        let output = std::path::PathBuf::from(
            std::env::var("ALLOY_INKLING_SEQUENCE_TRACE_PATH")
                .or_else(|_| std::env::var("ALLOY_INKLING_APPLICATION40_TRACE_PATH"))?,
        );
        if !output.starts_with("/Users/ryanoboyle/.codex/artifacts/") || output.exists() {
            return Err("sequence application trace must be a new external artifact".into());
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
        let application = std::env::var("ALLOY_INKLING_TRACE_APPLICATION")
            .ok()
            .map(|v| v.parse::<usize>())
            .transpose()?
            .unwrap_or(default_application);
        if execution.len() != 48 || application >= execution.len() {
            return Err("invalid diagnostic application mapping".into());
        }
        let physical_layer = execution[application];
        if let Ok(value) = std::env::var("ALLOY_INKLING_TRACE_PHYSICAL_LAYER")
            && value.parse::<usize>()? != physical_layer
        {
            return Err("diagnostic physical layer does not match application".into());
        }
        let target_visit = execution[..application]
            .iter()
            .filter(|&&layer| layer == physical_layer)
            .count();
        let c = &model.config.text_config;
        let reference_slot = if target_visit == 0 {
            physical_layer
        } else {
            c.num_hidden_layers
                + (target_visit - 1) * (c.loop_config.core_end - c.loop_config.core_start)
                + physical_layer
                - c.loop_config.core_start
        };
        let op = model.operations(context.stream());
        let mut full_cache = model.new_cache(tokens.len() + 2)?;
        *model.components.borrow_mut() =
            Some((format!("model.layers.{physical_layer}."), BTreeMap::new()));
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
        let layer = &full_cache.layers[application];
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
            let (logits, layers, components) = model.step_component_traced(
                token,
                &mut scalar_cache,
                context.stream(),
                physical_layer,
            )?;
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
        let mut record = serde_json::json!({
            "diagnostic":"Actual full sequence vs actual scalar incremental component traces; not an independent oracle",
            "physical_layer":physical_layer,"application":application,"reference_slot":reference_slot,"target_visit":target_visit,
            "tokens":tokens,"backend":format!("{kind:?}"),
            "full":{"components":full_components,"layer_outputs":full_layers,"logits":full_logits,"cache_application":full_state},
            "incremental":incremental,"first_application_differences":differences,
        });
        // Preserve the existing app40 diagnostic field for prior readers.
        if application == 40 {
            record["full"]["cache_application40"] = record["full"]["cache_application"].clone();
        }
        std::fs::write(&output, serde_json::to_vec_pretty(&record)?)?;
        eprintln!(
            "application trace application={application} physical={physical_layer} visit={target_visit} saved={} full/scalar layer differences={}",
            output.display(),
            record["first_application_differences"]
                .as_array()
                .unwrap()
                .len()
        );
        Ok(())
    }
}

#[cfg(test)]
mod captured_rms_diagnostics {
    use super::*;

    fn floats(value: &serde_json::Value) -> Result<Vec<f32>> {
        value
            .as_array()
            .ok_or("missing diagnostic float array")?
            .iter()
            .map(|v| {
                v.as_f64()
                    .map(|v| v as f32)
                    .ok_or_else(|| "invalid diagnostic float".into())
            })
            .collect()
    }
    fn ordered(value: f32) -> u32 {
        let bits = value.to_bits();
        if bits & 0x80000000 != 0 {
            !bits
        } else {
            bits | 0x80000000
        }
    }
    fn compare(actual: &[f32], expected: &[f32]) -> serde_json::Value {
        assert_eq!(actual.len(), expected.len());
        let mut count = 0;
        let mut maximum = 0f32;
        let mut ulps = 0u32;
        for (&a, &e) in actual.iter().zip(expected) {
            count += usize::from(a != e);
            maximum = maximum.max((a - e).abs());
            ulps = ulps.max(ordered(a).abs_diff(ordered(e)));
        }
        serde_json::json!({"different":count,"max_abs":maximum,"max_ulp":ulps})
    }

    #[test]
    #[ignore = "requires captured original/raw operands and new external RMS diagnostic output"]
    fn captured_retrieval_shared_rms_primitive_comparison() -> Result<()> {
        let native_path =
            std::path::PathBuf::from(std::env::var("ALLOY_INKLING_RETRIEVAL_NATIVE_TRACE")?);
        let original_path =
            std::path::PathBuf::from(std::env::var("ALLOY_INKLING_RETRIEVAL_ORIGINAL_TRACE")?);
        let output = std::path::PathBuf::from(std::env::var("ALLOY_INKLING_RETRIEVAL_RMS_OUTPUT")?);
        if !output.starts_with("/Users/ryanoboyle/.codex/artifacts/") || output.exists() {
            return Err("RMS diagnostic output must be new external artifact".into());
        }
        let native: serde_json::Value = serde_json::from_slice(&std::fs::read(&native_path)?)?;
        let original: serde_json::Value = serde_json::from_slice(&std::fs::read(&original_path)?)?;
        let prefix = "model.layers.16.attention_input";
        let component = &original["chunks"][0]["components"][format!("{prefix}.norm")][2];
        let raw_values = floats(&component["inputs"][0]["values"])?;
        let expected = floats(&component["output"]["values"])?;
        let shape: Vec<i32> = component["inputs"][0]["shape"]
            .as_array()
            .ok_or("missing raw shape")?
            .iter()
            .skip(1)
            .map(|v| {
                v.as_i64()
                    .and_then(|n| i32::try_from(n).ok())
                    .ok_or("invalid shape")
            })
            .collect::<std::result::Result<_, _>>()?;
        if shape != [8, 4, 32] {
            return Err("captured diagnostic geometry changed".into());
        }
        let reference_output =
            floats(&original["chunks"][0]["components"][prefix][2]["output"][0]["values"])?;
        let query_values = floats(
            &native["full"]["components"][format!("{prefix}.retrieval.queries")][2]["values"],
        )?;
        let expected_native_raw = floats(
            &native["full"]["components"][format!("{prefix}.retrieval.raw_states")][2]["values"],
        )?;
        assert_eq!(
            raw_values, expected_native_raw,
            "identical captured raw states required"
        );
        let mathematical_f64_variance: Vec<f64> = raw_values
            .as_chunks::<32>()
            .0
            .iter()
            .map(|row| {
                row.iter()
                    .map(|&x| f64::from(x) * f64::from(x))
                    .sum::<f64>()
                    / 32.
            })
            .collect();
        let mut records = Vec::new();
        for kind in [mlx_ffi::DeviceType::Cpu, mlx_ffi::DeviceType::Gpu] {
            let device = mlx_ffi::Device::new(kind, 0)?;
            if !device.is_available()? {
                return Err("required RMS diagnostic backend unavailable".into());
            }
            let context = mlx_ffi::execution::ExecutionContext::for_device(&device)?;
            let op = TensorOps(context.stream(), NumericalContract::OriginalQuantized);
            let raw = Array::from_f32_slice(&raw_values, &shape)?;
            let weight = Array::from_f32_slice(&[1.; 32], &[32])?;
            let queries = Array::from_f32_slice(&query_values, &[1, 32])?;
            let manual = op.norm(&raw, None, 1e-6)?;
            let shared = mlx_ffi::ops::rms_norm(&raw, &weight, 1e-6, op.0)?;
            let mut modes = Vec::new();
            for (name, normalized) in [
                ("existing_mean_reciprocal_sqrt", manual),
                ("shared_native_rms_norm", shared),
            ] {
                let values = mlx_ffi::ops::to_vec_f32(&normalized, op.0)?;
                let logits = op.scale(
                    &op.matmul(&queries, &op.transpose(&normalized, &[0, 2, 1])?)?,
                    (32f64).powf(-0.5) as f32,
                )?;
                let probabilities = op.softmax(&logits, -1)?;
                let weighted = op.matmul(&probabilities, &normalized)?;
                let weighted_values = mlx_ffi::ops::to_vec_f32(&weighted, op.0)?;
                // Evaluate the public MLX scaled-attention operation, allowing
                // MLX's documented backend implementation choice. This does
                // not force a CPU fallback or reproduce a CPU instruction order.
                let query4 = mlx_ffi::ops::broadcast_to(
                    &op.reshape(&queries, &[1, 1, 1, 32])?,
                    &[8, 1, 1, 32],
                    op.0,
                )?;
                let states4 = op.reshape(&normalized, &[8, 1, 4, 32])?;
                let scaled_attention = mlx_ffi::attention::scaled_dot_product_attention(
                    &query4,
                    &states4,
                    &states4,
                    mlx_ffi::attention::NativeAttentionOptions::new((32f64).powf(-0.5) as f32),
                    op.0,
                )?;
                let scaled_values = mlx_ffi::ops::to_vec_f32(&scaled_attention, op.0)?;
                let record = serde_json::json!({
                    "mode":name,"normalization_vs_original":compare(&values,&expected),
                    "normalized_token6_block2_channel4":values[(6*4+2)*32+4],
                    "original_normalized_token6_block2_channel4":expected[(6*4+2)*32+4],
                    "retrieval_vs_original":compare(&weighted_values,&reference_output),
                    "retrieval_token6_channel4":weighted_values[6*32+4],
                    "original_retrieval_token6_channel4":reference_output[6*32+4],
                    "normalized_shape":normalized.shape(),"normalized_values":values,
                    "retrieval_values":weighted_values,
                    "native_scaled_attention_vs_original":compare(&scaled_values,&reference_output),
                    "native_scaled_attention_token6_channel4":scaled_values[6*32+4],
                    "native_scaled_attention_values":scaled_values,
                    "native_scaled_attention_options":"scale=32^-0.5,fullmask,no sinks,no window,force_fused=false; MLX chooses documented implementation",
                    "native_scaled_attention_source_note":"Pinned fast.cpp:836 fallback scales query before dot; explicit eager reference scales logits after dot. Mathematically equivalent API contract, floating association may differ; no bit-exact equivalence claim.",
                });
                eprintln!(
                    "captured RMS {kind:?} {name}: normalization={} retrieval={} token6block2ch4={} retrievaltoken6ch4={}",
                    record["normalization_vs_original"],
                    record["retrieval_vs_original"],
                    record["normalized_token6_block2_channel4"],
                    record["retrieval_token6_channel4"]
                );
                eprintln!(
                    "captured native scaled attention {kind:?} {name}: error={} retrievaltoken6ch4={}",
                    record["native_scaled_attention_vs_original"],
                    record["native_scaled_attention_token6_channel4"]
                );
                modes.push(record);
            }
            records.push(serde_json::json!({"backend":format!("{kind:?}"),"modes":modes}));
        }
        let record = serde_json::json!({
            "kind":"Diagnostic shared-native RMS vs existing native composition on identical captured operands; no production or policy changes",
            "native_trace":native_path,"original_trace":original_path,
            "application":40,"physical_layer":16,"visit":2,"raw_shape":shape,
            "mathematical_f64_variance_diagnostic_only":mathematical_f64_variance,
            "records":records,
            "limitations":"F64 is host diagnostic only. No CPU-order emulation, backend fallback, tolerance selection, or full-model qualification.",
        });
        std::fs::write(output, serde_json::to_vec_pretty(&record)?)?;
        Ok(())
    }
}

#[cfg(test)]
mod captured_weighted_norm_diagnostics {
    use super::*;
    fn values(value: &serde_json::Value) -> Result<Vec<f32>> {
        value
            .as_array()
            .ok_or("missing norm diagnostic values")?
            .iter()
            .map(|v| {
                v.as_f64()
                    .map(|v| v as f32)
                    .ok_or_else(|| "invalid norm diagnostic value".into())
            })
            .collect()
    }
    fn metric(actual: &[f32], expected: &[f32]) -> serde_json::Value {
        assert_eq!(actual.len(), expected.len());
        let differences = actual.iter().zip(expected).filter(|(a, b)| a != b).count();
        let maximum = actual
            .iter()
            .zip(expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        serde_json::json!({"different":differences,"max_abs":maximum})
    }
    #[test]
    #[ignore = "requires captured app30/app40 operands, original checkpoint and new external output"]
    fn captured_application30_and40_weighted_norm_comparison() -> Result<()> {
        let directory =
            std::path::PathBuf::from(std::env::var("ALLOY_INKLING_ORIGINAL_REFERENCE_DIR")?);
        let output = std::path::PathBuf::from(std::env::var("ALLOY_INKLING_WEIGHTED_NORM_OUTPUT")?);
        if !output.starts_with("/Users/ryanoboyle/.codex/artifacts/") || output.exists() {
            return Err("weighted norm diagnostic output must be new external artifact".into());
        }
        let key_native =
            std::path::PathBuf::from(std::env::var("ALLOY_INKLING_KEY_NORM_NATIVE_TRACE")?);
        let key_original =
            std::path::PathBuf::from(std::env::var("ALLOY_INKLING_KEY_NORM_ORIGINAL_TRACE")?);
        let value_native =
            std::path::PathBuf::from(std::env::var("ALLOY_INKLING_VALUE_NORM_NATIVE_TRACE")?);
        let value_original =
            std::path::PathBuf::from(std::env::var("ALLOY_INKLING_VALUE_NORM_ORIGINAL_TRACE")?);
        let cases = [
            (
                30usize,
                6usize,
                "k",
                5usize,
                3usize,
                31usize,
                key_native,
                key_original,
            ),
            (40, 16, "v", 6, 6, 4, value_native, value_original),
        ];
        let mut records = Vec::new();
        for kind in [mlx_ffi::DeviceType::Cpu, mlx_ffi::DeviceType::Gpu] {
            let device = mlx_ffi::Device::new(kind, 0)?;
            if !device.is_available()? {
                return Err("weighted norm diagnostic backend unavailable".into());
            }
            let context = Rc::new(mlx_ffi::execution::ExecutionContext::for_device(&device)?);
            let model =
                Model::load_original_with_cancel(&directory, context.clone(), &mut || false)?;
            let op = model.operations(context.stream());
            for (
                application,
                physical,
                branch,
                norm_index,
                target_token,
                target_channel,
                native_path,
                original_path,
            ) in &cases
            {
                let native: serde_json::Value =
                    serde_json::from_slice(&std::fs::read(native_path)?)?;
                let original: serde_json::Value =
                    serde_json::from_slice(&std::fs::read(original_path)?)?;
                let prefix = format!("model.layers.{physical}");
                let native_components = &native["full"]["components"];
                let original_components = &original["chunks"][0]["components"];
                let native_operand = values(
                    &native_components[format!("{prefix}.{branch}_message_gate")][1]["values"],
                )?;
                let original_operand = values(
                    &original_components[format!("{prefix}.{branch}_message_gate")][1]["output"]["values"],
                )?;
                let source_expected = values(
                    &original_components[format!("{prefix}.input_layernorm")][*norm_index]["output"]
                        ["values"],
                )?;
                let source_bf16 = values(
                    &original_components[format!("{prefix}.self_attn.{branch}_proj.linear")][2]["inputs"]
                        [0]["values"],
                )?;
                let captured_existing = values(
                    &native_components[format!("{prefix}.{branch}_input_layernorm.raw")][2]["values"],
                )?;
                let weight = op.f32(model.w(&format!("{prefix}.input_layernorm.weight"))?)?;
                let target = target_token * 32 + target_channel;
                for (operand_name, operand) in [
                    ("native_captured", &native_operand),
                    ("original_captured", &original_operand),
                ] {
                    assert_eq!(operand.len(), 256);
                    let input = Array::from_f32_slice(operand, &[8, 32])?;
                    let variance = op.mean(&op.mul(&input, &input)?, -1, true)?;
                    let inverse = op.div(
                        &op.scalar(1.)?,
                        &op.sqrt(&op.add(
                            &variance,
                            &op.scalar(model.config.text_config.rms_norm_eps)?,
                        )?)?,
                    )?;
                    let existing =
                        op.norm(&input, Some(&weight), model.config.text_config.rms_norm_eps)?;
                    let shared = mlx_ffi::ops::rms_norm(
                        &input,
                        &weight,
                        model.config.text_config.rms_norm_eps,
                        op.0,
                    )?;
                    let existing_values = mlx_ffi::ops::to_vec_f32(&existing, op.0)?;
                    let shared_values = mlx_ffi::ops::to_vec_f32(&shared, op.0)?;
                    let existing_bf16 =
                        mlx_ffi::ops::to_vec_f32(&op.f32(&op.bf16(&existing)?)?, op.0)?;
                    let shared_bf16 = mlx_ffi::ops::to_vec_f32(&op.f32(&op.bf16(&shared)?)?, op.0)?;
                    let record = serde_json::json!({
                        "backend":format!("{kind:?}"),"application":application,"physical_layer":physical,"branch":branch,
                        "operand":operand_name,"target_token":target_token,"target_channel":target_channel,
                        "native_trace":native_path,"original_trace":original_path,
                        "operand_values":operand,"weight_values":mlx_ffi::ops::to_vec_f32(&weight,op.0)?,
                        "mean_square":mlx_ffi::ops::to_vec_f32(&variance,op.0)?,"inverse_rms":mlx_ffi::ops::to_vec_f32(&inverse,op.0)?,
                        "existing_values":existing_values,"shared_native_rms_values":shared_values,
                        "existing_vs_original_raw":metric(&existing_values,&source_expected),
                        "shared_vs_original_raw":metric(&shared_values,&source_expected),
                        "existing_vs_captured_existing":metric(&existing_values,&captured_existing),
                        "existing_bf16_vs_original":metric(&existing_bf16,&source_bf16),
                        "shared_bf16_vs_original":metric(&shared_bf16,&source_bf16),
                        "target_original_raw":source_expected[target],"target_captured_existing_raw":captured_existing[target],
                        "target_existing_raw":existing_values[target],"target_shared_raw":shared_values[target],
                        "target_original_bf16":source_bf16[target],"target_existing_bf16":existing_bf16[target],"target_shared_bf16":shared_bf16[target],
                        "original_raw_values":source_expected,"original_bf16_values":source_bf16,
                    });
                    eprintln!(
                        "weighted RMS {kind:?} app={application} operand={operand_name} existingraw={} sharedraw={} refraw={} existingbf16={} sharedbf16={} refbf16={} existingerror={} sharederror={}",
                        record["target_existing_raw"],
                        record["target_shared_raw"],
                        record["target_original_raw"],
                        record["target_existing_bf16"],
                        record["target_shared_bf16"],
                        record["target_original_bf16"],
                        record["existing_bf16_vs_original"],
                        record["shared_bf16_vs_original"]
                    );
                    records.push(record);
                }
            }
        }
        std::fs::write(
            output,
            serde_json::to_vec_pretty(&serde_json::json!({
                "kind":"Diagnostic shared weighted native RMS primitive versus existing composition on captured app30key/app40value operands",
                "records":records,"limitations":"No production changes, no CPU-order emulation, no threshold changes; source operands and mathematical equations retained. Native shared primitive is evaluated on same stream/backend, not forced CPU fallback.",
            }))?,
        )?;
        Ok(())
    }
}
