//! Historical saved numerical comparisons, executed entirely in Rust.
//! ALLOY_INKLING_REFERENCE_DIR selects archived data; these tests run no Python.
use inkling::{Result, config::Config, model::Model};
use mlx_ffi::{Device, DeviceType, Stream};
use serde_json::{Value, json};
use std::path::PathBuf;

fn setup() -> Result<(Model, Stream, Value)> {
    let dir = PathBuf::from(std::env::var("ALLOY_INKLING_REFERENCE_DIR")?);
    let fixture: Value = serde_json::from_slice(&std::fs::read(dir.join("tiny_reference.json"))?)?;
    assert_eq!(
        fixture["source"]["transformers_revision"],
        "4d486205a390655c6e9706e7ad2ecb70c6433a6e"
    );
    use sha2::{Digest, Sha256};
    assert_eq!(
        format!(
            "{:x}",
            Sha256::digest(std::fs::read(
                dir.join("tiny_reference_weights.safetensors")
            )?)
        ),
        fixture["weights_sha256"]
            .as_str()
            .ok_or("reference weight hash")?
    );
    let mut text = fixture["config"].clone();
    for (new, old) in [
        ("model_max_length", "max_position_embeddings"),
        ("sconv_kernel_size", "conv_kernel_size"),
        ("intermediate_size", "moe_intermediate_size"),
    ] {
        text[new] = text[old].clone();
    }
    text["local_layer_ids"] = Value::Array(
        text["layer_types"]
            .as_array()
            .ok_or("missing layer types")?
            .iter()
            .enumerate()
            .filter(|(_, v)| v.as_str() == Some("hybrid_sliding"))
            .map(|(i, _)| json!(i))
            .collect(),
    );
    let config = Config::from_json(&serde_json::to_vec(&json!({
        "architectures":["Inkling2LoopForConditionalGeneration"],"model_type":"inkling2_loop","eos_token_id":63,
        "text_config":text,"vision_config":{"model_type":"inkling2_vision","text_hidden_size":text["hidden_size"],"temporal_patch_size":2,"native_patch_size":20,"adapter_merge_size":2,"projection_hidden_dim":64,"projector_bias":false,"hidden_size":32,"num_hidden_layers":1,"num_attention_heads":4,"mlp_ratio":4.,"posemb_grid_size":2,"layer_norm_eps":1e-5}
    }))?)?;
    let device = Device::new(
        if std::env::var_os("ALLOY_INKLING_REFERENCE_CPU").is_some() {
            DeviceType::Cpu
        } else {
            DeviceType::Gpu
        },
        0,
    )?;
    assert!(device.is_available()?);
    let stream = Stream::new(&device)?;
    let model = Model::from_reference_checkpoint(
        config,
        &dir.join("tiny_reference_weights.safetensors"),
        &stream,
    )?;
    Ok((model, stream, fixture))
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
#[ignore = "requires independently generated pinned reference and Metal"]
fn inkling_transformers_tiny_numerical() -> Result<()> {
    let (model, stream, f) = setup()?;
    let tokens: Vec<u32> = f["tokens"]
        .as_array()
        .ok_or("tokens")?
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect();
    let expected = f["incremental_logits"]
        .as_array()
        .ok_or("reference logits")?;
    let mut cache = model.new_cache(tokens.len())?;
    let mut max_abs = 0f32;
    let mut max_rel = 0f32;
    for (row, &token) in tokens.iter().enumerate() {
        let (values, trace) = model.step_traced(token, &mut cache, &stream)?;
        if row == tokens.len() - 1
            || row == 0
            || (row == 1 && f["layer_applications"][0].get("second_hidden").is_some())
        {
            for (application, ((layer, got), reference)) in trace
                .iter()
                .zip(
                    f["layer_applications"]
                        .as_array()
                        .ok_or("layer reference")?,
                )
                .enumerate()
            {
                let reference = reference[if row == 0 {
                    "first_hidden"
                } else if row == 1 {
                    "second_hidden"
                } else {
                    "last_hidden"
                }]
                .as_array()
                .ok_or("hidden reference")?;
                let max = got
                    .iter()
                    .zip(reference)
                    .map(|(a, b)| (*a - b.as_f64().unwrap() as f32).abs())
                    .fold(0f32, f32::max);
                if max > 0. {
                    eprintln!(
                        "row={row} application={application} physical={layer} hidden_max_abs={max}"
                    );
                }
            }
        }
        let reference = expected[row].as_array().ok_or("reference row")?;
        assert_eq!(values.len(), reference.len());
        for (i, (&got, want)) in values.iter().zip(reference).enumerate() {
            let want = want.as_f64().ok_or("reference scalar")? as f32;
            let abs = (got - want).abs();
            let relative = abs / want.abs().max(1e-20);
            max_abs = max_abs.max(abs);
            max_rel = max_rel.max(relative);
            if abs >= 0.02 || relative >= 0.01 {
                eprintln!("row={row} token={i} got={got} ref={want} abs={abs} rel={relative}");
            }
        }
    }
    eprintln!("max_abs={max_abs} max_relative={max_rel}");
    assert!(max_abs < 0.02, "FR8 absolute error");
    assert!(max_rel < 0.01, "FR8 pointwise relative error");
    assert_eq!(cache.len(), tokens.len());
    assert!(cache.buffer_bytes()? > 0);
    // Cache reset must reconstruct the exact same token history, not reuse
    // a prior loop pass's convolution or KV state.
    cache.reset();
    let a = model.step(tokens[0], &mut cache, &stream)?;
    let mut fresh = model.new_cache(tokens.len())?;
    let b = model.step(tokens[0], &mut fresh, &stream)?;
    assert_eq!(a, b);
    // Cancellation inside a token leaves the committed cache unchanged.
    let before = cache.len();
    let mut calls = 0usize;
    assert!(
        model
            .step_with_cancel(tokens[1], &mut cache, &stream, &mut || {
                calls += 1;
                calls > 5
            })
            .is_err()
    );
    assert_eq!(cache.len(), before);
    let resumed = model.step(tokens[1], &mut cache, &stream)?;
    let cold = model.step(tokens[1], &mut fresh, &stream)?;
    assert_eq!(resumed, cold);
    Ok(())
}

#[test]
#[ignore = "requires independently generated pinned diagnostic reference and Metal diagnostic kernels"]
fn inkling_native_output_matches_diagnostic_and_preserves_transactional_cache() -> Result<()> {
    let (model, stream, fixture) = setup()?;
    let tokens: Vec<_> = fixture["tokens"]
        .as_array()
        .ok_or("tokens")?
        .iter()
        .map(|value| value.as_u64().unwrap() as u32)
        .collect();
    let mut native_cache = model.new_cache(tokens.len())?;
    let mut host_cache = model.new_cache(tokens.len())?;
    for &token in tokens.iter().take(2) {
        let output =
            model.step_array_with_cancel(token, &mut native_cache, &stream, &mut || false)?;
        assert_eq!(output.dtype(), mlx_ffi::DType::Float32);
        assert_eq!(
            output.shape(),
            [model.config().text_config.unpadded_vocab_size]
        );
        let selected = mlx_ffi::ops::greedy_token(&output, &stream)?;
        let diagnostic = model.step(token, &mut host_cache, &stream)?;
        assert_eq!(mlx_ffi::ops::to_vec_f32(&output, &stream)?, diagnostic);
        let expected = diagnostic
            .iter()
            .enumerate()
            .fold(0, |best, (index, value)| {
                if *value > diagnostic[best] {
                    index
                } else {
                    best
                }
            });
        selected.eval()?;
        assert_eq!(selected.data_u32()?, [expected as u32]);
        assert_eq!(native_cache.len(), host_cache.len());
    }
    let before = native_cache.len();
    let mut calls = 0;
    assert!(
        model
            .step_array_with_cancel(tokens[2], &mut native_cache, &stream, &mut || {
                calls += 1;
                calls > 5
            })
            .is_err()
    );
    assert_eq!(native_cache.len(), before);
    let resumed =
        model.step_array_with_cancel(tokens[2], &mut native_cache, &stream, &mut || false)?;
    assert_eq!(
        mlx_ffi::ops::to_vec_f32(&resumed, &stream)?,
        model.step(tokens[2], &mut host_cache, &stream)?
    );
    Ok(())
}

#[test]
#[ignore = "requires independently generated original-format synthetic checkpoint/reference"]
fn inkling_original_quantized_tiny_matches_independent_cached_reference() -> Result<()> {
    use inkling::model::NumericalContract;
    use sha2::{Digest, Sha256};
    use std::rc::Rc;
    let directory = PathBuf::from(std::env::var("ALLOY_INKLING_ORIGINAL_REFERENCE_DIR")?);
    let reference: Value = serde_json::from_slice(&std::fs::read(
        directory.join("original_quantized_reference.json"),
    )?)?;
    let provenance: Value =
        serde_json::from_slice(&std::fs::read(directory.join("provenance.json"))?)?;
    assert_eq!(
        format!(
            "{:x}",
            Sha256::digest(std::fs::read(
                directory.join("model-00001-of-00001.safetensors")
            )?)
        ),
        provenance["checkpoint_sha256"]
            .as_str()
            .ok_or("checkpoint hash")?
    );
    let device = Device::new(
        if std::env::var_os("ALLOY_INKLING_ORIGINAL_REFERENCE_CPU").is_some() {
            DeviceType::Cpu
        } else {
            DeviceType::Gpu
        },
        0,
    )?;
    let context = Rc::new(mlx_ffi::execution::ExecutionContext::for_device(&device)?);
    let model = Model::load_original_with_cancel(&directory, context.clone(), &mut || false)?;
    assert_eq!(
        model.numerical_contract(),
        NumericalContract::OriginalQuantized
    );
    let tokens: Vec<_> = reference["tokens"]
        .as_array()
        .ok_or("tokens")?
        .iter()
        .map(|token| token.as_u64().unwrap() as u32)
        .collect();
    let mut cache = model.new_cache(tokens.len())?;
    let mut max_abs = 0f32;
    let mut max_relative = 0f32;
    let mut incremental_outputs = Vec::new();
    let sequence_embeddings = model.embedding_sequence(&tokens, context.stream())?;
    assert_eq!(
        sequence_embeddings.shape(),
        [tokens.len(), model.config().text_config.hidden_size]
    );
    for (position, &token) in tokens.iter().enumerate() {
        let width = model.config().text_config.hidden_size;
        let row = mlx_ffi::ops::indexing::slice(
            &sequence_embeddings,
            &[position as i32, 0],
            &[(position + 1) as i32, width as i32],
            &[1, 1],
            context.stream(),
        )?;
        let row = mlx_ffi::ops::indexing::reshape(&row, &[width as i32], context.stream())?;
        let scalar = model.embedding(token, context.stream())?;
        let row = mlx_ffi::ops::astype(&row, mlx_ffi::DType::Float32, context.stream())?;
        let scalar = mlx_ffi::ops::astype(&scalar, mlx_ffi::DType::Float32, context.stream())?;
        assert_eq!(
            mlx_ffi::ops::to_vec_f32(&row, context.stream())?,
            mlx_ffi::ops::to_vec_f32(&scalar, context.stream())?
        );
    }
    assert!(model.embedding_sequence(&[], context.stream()).is_err());
    assert!(
        model
            .embedding_sequence(&[u32::MAX], context.stream())
            .is_err()
    );
    let layer_reference: Option<Value> =
        if std::env::var_os("ALLOY_INKLING_TRACE_ORIGINAL").is_some() {
            Some(serde_json::from_slice(&std::fs::read(
                directory.join("original_quantized_layers.json"),
            )?)?)
        } else {
            None
        };
    for (position, &token) in tokens.iter().enumerate() {
        let values = if let Some(layer_reference) = &layer_reference {
            let embedding = model.embedding(token, context.stream())?;
            let embedding =
                mlx_ffi::ops::astype(&embedding, mlx_ffi::DType::Float32, context.stream())?;
            let embedding = mlx_ffi::ops::to_vec_f32(&embedding, context.stream())?;
            let expected = layer_reference[position]["embedding"]
                .as_array()
                .ok_or("embedding reference")?;
            let max_embedding = embedding
                .iter()
                .zip(expected)
                .map(|(a, b)| (*a - b.as_f64().unwrap() as f32).abs())
                .fold(0f32, f32::max);
            eprintln!("original trace position={position} embedding_max_abs={max_embedding}");
            let (values, trace) =
                if let Ok(path) = std::env::var("ALLOY_INKLING_ORIGINAL_COMPONENTS") {
                    let layer = std::env::var("ALLOY_INKLING_ORIGINAL_COMPONENT_LAYER")
                        .ok()
                        .map(|value| value.parse::<usize>())
                        .transpose()?
                        .unwrap_or(9);
                    let (values, trace, components) =
                        model.step_component_traced(token, &mut cache, context.stream(), layer)?;
                    std::fs::write(
                        format!("{path}-{position}.json"),
                        serde_json::to_vec_pretty(&components)?,
                    )?;
                    (values, trace)
                } else {
                    model.step_traced(token, &mut cache, context.stream())?
                };
            let expected = layer_reference[position]["layers"]
                .as_array()
                .ok_or("layer reference")?;
            assert_eq!(trace.len(), expected.len());
            for (application, ((physical, actual), expected)) in
                trace.iter().zip(expected).enumerate()
            {
                assert_eq!(
                    *physical,
                    expected["physical_layer"].as_u64().unwrap() as usize
                );
                let expected: Vec<_> = expected["values"]
                    .as_array()
                    .ok_or("layer values")?
                    .iter()
                    .map(|v| v.as_f64().unwrap() as f32)
                    .collect();
                let maximum = actual
                    .iter()
                    .zip(&expected)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max);
                if maximum > 0. {
                    eprintln!(
                        "original first layer divergence position={position} application={application} physical={physical} max_abs={maximum} actual={actual:?} expected={expected:?}"
                    );
                    break;
                }
            }
            values
        } else {
            let output =
                model.step_array_with_cancel(token, &mut cache, context.stream(), &mut || false)?;
            assert_eq!(output.dtype(), mlx_ffi::DType::Float32);
            mlx_ffi::ops::to_vec_f32(&output, context.stream())?
        };
        let expected = reference["incremental_logits"][position]
            .as_array()
            .ok_or("reference row")?;
        assert_eq!(values.len(), expected.len());
        let mut row_abs = 0f32;
        let mut row_relative = 0f32;
        for (&value, expected) in values.iter().zip(expected) {
            assert!(value.is_finite());
            let expected = expected.as_f64().ok_or("reference value")? as f32;
            let absolute = (value - expected).abs();
            let relative = absolute / expected.abs().max(1e-20);
            row_abs = row_abs.max(absolute);
            row_relative = row_relative.max(relative);
        }
        eprintln!(
            "original quantized {:?} position={position} max_abs={row_abs} max_relative={row_relative}",
            device.kind()?
        );
        max_abs = max_abs.max(row_abs);
        max_relative = max_relative.max(row_relative);
        incremental_outputs.push(values);
        assert_eq!(cache.len(), position + 1);
    }
    assert!(
        max_abs
            < reference["absolute_error_exclusive"]
                .as_f64()
                .ok_or("absolute threshold")? as f32,
        "original quantized absolute error"
    );
    assert!(
        max_relative
            < reference["pointwise_relative_error_exclusive"]
                .as_f64()
                .ok_or("relative threshold")? as f32,
        "original quantized pointwise relative error"
    );
    // Normal original-mode prefill advances sequence arrays through all48
    // applications and projects only the final position. Compare each chunk
    // boundary against the maintained independently checked incremental route.
    for chunk_size in 1..=tokens.len() {
        let mut chunk_cache = model.new_cache(tokens.len())?;
        for chunk in tokens.chunks(chunk_size) {
            let result = model.prefill_array_with_cancel(
                chunk,
                &mut chunk_cache,
                context.stream(),
                &mut || false,
            )?;
            let actual = mlx_ffi::ops::to_vec_f32(&result, context.stream())?;
            assert_eq!(actual, incremental_outputs[chunk_cache.len() - 1]);
        }
        assert_eq!(chunk_cache.len(), tokens.len());
        assert!(
            model
                .prefill_array_with_cancel(
                    &tokens[..1],
                    &mut chunk_cache,
                    context.stream(),
                    &mut || false
                )
                .is_err()
        );
    }
    let mut cancelled_cache = model.new_cache(tokens.len())?;
    let mut one_token_checks = 0;
    let initial = model.prefill_array_with_cancel(
        &tokens[..1],
        &mut cancelled_cache,
        context.stream(),
        &mut || {
            one_token_checks += 1;
            false
        },
    )?;
    assert_eq!(
        mlx_ffi::ops::to_vec_f32(&initial, context.stream())?,
        incremental_outputs[0]
    );
    let initial_bytes = cancelled_cache.buffer_bytes()?;
    // Interrupt an executing multi-token sequence graph. Partial layer/state
    // work must not publish into the caller-owned cache.
    let cancel_at = one_token_checks / 2;
    let mut checks = 0;
    assert!(
        model
            .prefill_array_with_cancel(
                &tokens[1..],
                &mut cancelled_cache,
                context.stream(),
                &mut || {
                    checks += 1;
                    checks >= cancel_at
                }
            )
            .is_err()
    );
    assert_eq!(
        checks, cancel_at,
        "cancellation must interrupt an executing chunk"
    );
    assert_eq!(
        cancelled_cache.len(),
        1,
        "partial chunk must not be published"
    );
    assert_eq!(cancelled_cache.buffer_bytes()?, initial_bytes);
    // Sequence stage completion and wrapper publication each check cancellation
    // after the post-enqueue check. Cancel at that enqueue boundary and verify
    // the guard drains before
    // returning without publishing any staged cache state.
    assert!(one_token_checks > 2);
    let after_enqueue = one_token_checks - 2;
    let mut scheduled_checks = 0;
    assert!(
        model
            .prefill_array_with_cancel(
                &tokens[1..2],
                &mut cancelled_cache,
                context.stream(),
                &mut || {
                    scheduled_checks += 1;
                    scheduled_checks >= after_enqueue
                }
            )
            .is_err()
    );
    assert_eq!(scheduled_checks, after_enqueue);
    assert_eq!(cancelled_cache.len(), 1);
    assert_eq!(cancelled_cache.buffer_bytes()?, initial_bytes);
    for invalid in [vec![], vec![u32::MAX], vec![tokens[0], u32::MAX]] {
        assert!(
            model
                .prefill_array_with_cancel(
                    &invalid,
                    &mut cancelled_cache,
                    context.stream(),
                    &mut || false
                )
                .is_err()
        );
        assert_eq!(cancelled_cache.len(), 1);
    }
    let retried = model.prefill_array_with_cancel(
        &tokens[1..],
        &mut cancelled_cache,
        context.stream(),
        &mut || false,
    )?;
    assert_eq!(
        mlx_ffi::ops::to_vec_f32(&retried, context.stream())?,
        *incremental_outputs.last().unwrap()
    );
    cancelled_cache.reset();
    assert!(cancelled_cache.is_empty());
    assert_eq!(cancelled_cache.buffer_bytes()?, 0);
    let reset = model.prefill_array_with_cancel(
        &tokens,
        &mut cancelled_cache,
        context.stream(),
        &mut || false,
    )?;
    assert_eq!(
        mlx_ffi::ops::to_vec_f32(&reset, context.stream())?,
        *incremental_outputs.last().unwrap()
    );
    Ok(())
}

/// Full-vocabulary comparison against a separate CPU Transformers process.
/// The native loader reads the original frozen checkpoint; expected logits
/// is archived historical reference data, not a newly generated Rust oracle.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
#[ignore = "requires trusted original ALLOY_INKLING_ARTIFACT and independent ALLOY_INKLING_FULL_REFERENCE; large Metal model"]
fn inkling_transformers_original_full_numerical() -> Result<()> {
    let artifact = PathBuf::from(std::env::var("ALLOY_INKLING_ARTIFACT")?);
    let fixture: Value = serde_json::from_slice(&std::fs::read(std::env::var(
        "ALLOY_INKLING_FULL_REFERENCE",
    )?)?)?;
    assert_eq!(
        fixture["transformers_revision"],
        "4d486205a390655c6e9706e7ad2ecb70c6433a6e"
    );
    assert_eq!(
        fixture["source_checkpoint_sha256"],
        "65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1"
    );
    assert_eq!(fixture["activation_contract"], "bf16_dequantized_reference");
    let tokens: Vec<u32> = fixture["tokens"]
        .as_array()
        .ok_or("reference tokens")?
        .iter()
        .map(|x| {
            x.as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .ok_or("invalid reference token")
        })
        .collect::<std::result::Result<_, _>>()?;
    if tokens.is_empty() {
        return Err("empty independent reference".into());
    }
    let expected = fixture["logits"]
        .as_array()
        .ok_or("independent full-vocabulary logits")?;
    assert_eq!(expected.len(), tokens.len());
    let layer_reference = std::env::var_os("ALLOY_INKLING_LAYER_REFERENCE")
        .map(|path| -> Result<Value> { Ok(serde_json::from_slice(&std::fs::read(path)?)?) })
        .transpose()?;
    if let Some(reference) = &layer_reference {
        for key in [
            "transformers_revision",
            "source_checkpoint_sha256",
            "activation_contract",
            "tokens",
        ] {
            assert_eq!(
                reference[key], fixture[key],
                "independent layer reference {key}"
            );
        }
    }
    let native_trace_path = std::env::var_os("ALLOY_INKLING_NATIVE_TRACE").map(PathBuf::from);
    let component_layer = std::env::var("ALLOY_INKLING_NATIVE_COMPONENT_LAYER")
        .ok()
        .map(|value| value.parse::<usize>())
        .transpose()?
        .unwrap_or(0);
    let component_trace_path =
        std::env::var_os("ALLOY_INKLING_NATIVE_COMPONENT_TRACE").map(PathBuf::from);
    let mut native_components = Vec::new();
    for path in native_trace_path.iter().chain(component_trace_path.iter()) {
        let base = PathBuf::from(std::env::var("HOME")?).join(".codex/artifacts");
        if !path.is_absolute()
            || !path.starts_with(&base)
            || path
                .components()
                .any(|c| matches!(c, std::path::Component::ParentDir))
        {
            return Err(
                "ALLOY_INKLING_NATIVE_TRACE must be an absolute path beneath ~/.codex/artifacts"
                    .into(),
            );
        }
        let parent = path.parent().ok_or("trace parent")?;
        std::fs::create_dir_all(parent)?;
        if !parent.canonicalize()?.starts_with(base.canonicalize()?) {
            return Err("trace parent resolves outside artifact directory".into());
        }
    }
    let capture_layers =
        layer_reference.is_some() || native_trace_path.is_some() || component_trace_path.is_some();
    let mut native_layers = Vec::new();
    let device = Device::new(DeviceType::Gpu, 0)?;
    assert!(device.is_available()?);
    let stream = Stream::new(&device)?;
    let started = std::time::Instant::now();
    let model = Model::load(&artifact, &stream)?;
    eprintln!(
        "unified load: weight_backing_bytes={} allocator={:?} elapsed={:?}",
        model.weight_buffer_bytes()?,
        mlx_ffi::memory::snapshot()?,
        started.elapsed()
    );
    let mut cache = model.new_cache(tokens.len())?;
    let mut initial = Vec::new();
    let mut max_abs = 0f32;
    let mut max_relative = 0f32;
    for (position, &token) in tokens.iter().enumerate() {
        let actual = if component_trace_path.is_some() {
            let (logits, trace, components) =
                model.step_component_traced(token, &mut cache, &stream, component_layer)?;
            native_layers.push(trace);
            native_components.push(components);
            logits
        } else if capture_layers {
            let (logits, trace) = model.step_traced(token, &mut cache, &stream)?;
            native_layers.push(trace);
            logits
        } else {
            model.step(token, &mut cache, &stream)?
        };
        let reference = expected[position].as_array().ok_or("reference logit row")?;
        assert_eq!(actual.len(), model.config().text_config.unpadded_vocab_size);
        assert_eq!(
            actual.len(),
            reference.len(),
            "position {position}: full vocabulary required"
        );
        for (&a, value) in actual.iter().zip(reference) {
            let b = value.as_f64().ok_or("invalid reference logit")? as f32;
            assert!(a.is_finite() && b.is_finite());
            let error = (a - b).abs();
            let relative = if b == 0. {
                if error == 0. { 0. } else { f32::INFINITY }
            } else {
                error / b.abs()
            };
            max_abs = max_abs.max(error);
            max_relative = max_relative.max(relative);
        }
        initial.push(actual);
    }
    eprintln!(
        "unified execution: cache_backing_bytes={} allocator={:?} elapsed={:?}",
        cache.buffer_bytes()?,
        mlx_ffi::memory::snapshot()?,
        started.elapsed()
    );
    eprintln!(
        "original full checkpoint positions={} vocab={} max_abs={max_abs} max_relative={max_relative}",
        tokens.len(),
        model.config().text_config.unpadded_vocab_size
    );
    // Publish all diagnostic values before the unchanged acceptance assertions.
    if let Some(path) = native_trace_path {
        let record = json!({"transformers_revision":fixture["transformers_revision"],
            "source_checkpoint_sha256":fixture["source_checkpoint_sha256"],
            "activation_contract":fixture["activation_contract"],"tokens":tokens,
            "logits":initial,"layer_traces":native_layers,
            "max_absolute_error":max_abs,"max_relative_error":max_relative});
        use std::io::Write;
        let mut writer = std::io::BufWriter::new(std::fs::File::create(&path)?);
        serde_json::to_writer(&mut writer, &record)?;
        writer.flush()?;
        writer.get_ref().sync_all()?;
        eprintln!("native diagnostic trace saved to {}", path.display());
    }
    if let Some(path) = component_trace_path {
        use std::io::Write;
        let record = json!({"transformers_revision":fixture["transformers_revision"],"source_checkpoint_sha256":fixture["source_checkpoint_sha256"],"activation_contract":fixture["activation_contract"],"tokens":tokens,"layer":component_layer,"positions":native_components});
        let mut writer = std::io::BufWriter::new(std::fs::File::create(&path)?);
        serde_json::to_writer(&mut writer, &record)?;
        writer.flush()?;
        writer.get_ref().sync_all()?;
        eprintln!("native component trace saved to {}", path.display());
    }
    if let Some(reference) = layer_reference {
        let applications = reference["layer_applications"]
            .as_array()
            .ok_or("reference layer_applications")?;
        for (position, traces) in native_layers.iter().enumerate() {
            assert_eq!(
                applications.len(),
                traces.len(),
                "position {position}: layer application count"
            );
            let mut first = None;
            for (application, ((layer, actual), expected)) in
                traces.iter().zip(applications).enumerate()
            {
                assert_eq!(
                    expected["layer"].as_u64(),
                    Some(*layer as u64),
                    "physical layer at application {application}"
                );
                let hidden = expected["hidden"][position]
                    .as_array()
                    .ok_or("reference per-position hidden")?;
                assert_eq!(actual.len(), hidden.len());
                let mut maximum = 0f32;
                let mut relative = 0f32;
                for (a, b) in actual.iter().zip(hidden) {
                    let b = b.as_f64().ok_or("reference hidden scalar")? as f32;
                    let delta = (a - b).abs();
                    maximum = maximum.max(delta);
                    relative = relative.max(if b == 0. {
                        if delta == 0. { 0. } else { f32::INFINITY }
                    } else {
                        delta / b.abs()
                    });
                }
                if maximum > 0. && first.is_none() {
                    first = Some((application, layer, maximum, relative));
                }
                eprintln!(
                    "original hidden position={position} application={application} physical={layer} max_abs={maximum} max_relative={relative}"
                );
            }
            eprintln!("original first hidden divergence position={position}: {first:?}");
        }
    }
    assert!(
        max_abs < 0.02,
        "FR8 original full-vocabulary absolute error"
    );
    assert!(
        max_relative < 0.01,
        "FR8 original full-vocabulary pointwise relative error"
    );
    // Sequential execution split at an arbitrary caller boundary must preserve
    // exactly the same incremental cache result. There is no separate batch API.
    cache.reset();
    let split = tokens.len().div_ceil(2);
    for chunk in [&tokens[..split], &tokens[split..]] {
        for &token in chunk {
            let position = cache.len();
            assert_eq!(
                model.step(token, &mut cache, &stream)?,
                initial[position],
                "chunk boundary changed cached result at {position}"
            );
        }
    }
    // Rebuilding the complete prefix in a fresh cache checks cold continuation.
    let mut cold = model.new_cache(tokens.len())?;
    for (position, &token) in tokens.iter().enumerate() {
        assert_eq!(
            model.step(token, &mut cold, &stream)?,
            initial[position],
            "cold prefix changed result at {position}"
        );
    }
    Ok(())
}
