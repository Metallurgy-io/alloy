//! Matching-mode conformance against frozen independent original-model references.
//! This test deliberately reads native arrays only as an explicit diagnostic.
use super::*;
use serde::Deserialize;
use sha2::{Digest, Sha256};

const CHECKPOINT_SHA: &str = "557ed18418c4fc839bb855f4d54ed7b660dac37a2e1229ae45e4959a9ff5f2d9";
const ARCHITECTURE_SHA: &str = "6c2ea1859c77b8f255facaaa1ede45dc9d77ab4573a0fcc89c96f8b033eaddb5";
const ABSOLUTE: f32 = 0.02;
const RELATIVE: f32 = 0.01;

#[derive(Deserialize)]
struct Reference {
    tokens: Vec<u32>,
    #[serde(default)]
    incremental_logits: Vec<Vec<f32>>,
    #[serde(default)]
    sequence_logits: Vec<Vec<f32>>,
    continuation_tokens: Vec<u32>,
    continuation_logits: Vec<Vec<f32>>,
    absolute_error_exclusive: f32,
    pointwise_relative_error_exclusive: f32,
}
#[derive(Deserialize)]
struct Snapshot {
    length: usize,
    layers: Vec<ReferenceLayer>,
}
#[derive(Deserialize)]
struct ReferenceLayer {
    keys: ReferenceTensor,
    values: ReferenceTensor,
    conv: BTreeMap<String, ReferenceTensor>,
}
#[derive(Deserialize)]
struct ReferenceTensor {
    shape: Vec<usize>,
    dtype: String,
    values: Vec<f32>,
}
#[derive(Default)]
struct ErrorMetrics {
    maximum_absolute: f32,
    maximum_relative: f32,
    values: usize,
    tensors: usize,
    differing_values: usize,
    audit_only: bool,
    capture_actual_states: bool,
    audit_tensors: Vec<StateTensorErrors>,
    actual_state_tensors: Vec<ActualStateTensor>,
}
#[derive(serde::Serialize)]
struct StateTensorErrors {
    label: String,
    absolute_errors: Vec<f32>,
    relative_errors: Vec<f32>,
}
/// Optional diagnostic snapshots preserve signs and exact F32 bit patterns.
/// KV snapshots include the entire native ring backing (including unused zero
/// rows), rather than only the original reference's shorter required history.
#[derive(serde::Serialize)]
struct ActualStateTensor {
    label: String,
    shape: Vec<usize>,
    source_dtype: String,
    materialized_dtype: &'static str,
    layout: &'static str,
    values: Vec<f32>,
    f32_bits: Vec<u32>,
    reference_comparison: ReferenceStateComparison,
}
#[derive(serde::Serialize)]
struct ReferenceStateComparison {
    shape: Vec<usize>,
    source_dtype: String,
    layout: &'static str,
    actual_values: Vec<f32>,
    actual_f32_bits: Vec<u32>,
    reference_values: Vec<f32>,
    reference_f32_bits: Vec<u32>,
}
impl ReferenceStateComparison {
    fn new(
        shape: Vec<usize>,
        dtype: &str,
        layout: &'static str,
        actual: &[f32],
        reference: &[f32],
    ) -> Self {
        assert_eq!(actual.len(), reference.len());
        assert_eq!(shape.iter().product::<usize>(), actual.len());
        Self {
            shape,
            source_dtype: dtype.to_owned(),
            layout,
            actual_values: actual.to_vec(),
            actual_f32_bits: actual.iter().map(|value| value.to_bits()).collect(),
            reference_values: reference.to_vec(),
            reference_f32_bits: reference.iter().map(|value| value.to_bits()).collect(),
        }
    }
}
impl ErrorMetrics {
    #[allow(clippy::too_many_arguments)]
    fn record_actual_state(
        &mut self,
        label: &str,
        shape: &[usize],
        dtype: DType,
        layout: &'static str,
        values: Vec<f32>,
        reference_comparison: ReferenceStateComparison,
    ) {
        if !self.capture_actual_states {
            return;
        }
        assert_eq!(
            shape.iter().product::<usize>(),
            values.len(),
            "{label}: snapshot shape"
        );
        assert!(
            values.iter().all(|value| value.is_finite()),
            "{label}: nonfinite snapshot"
        );
        self.actual_state_tensors.push(ActualStateTensor {
            label: label.to_owned(),
            shape: shape.to_vec(),
            source_dtype: format!("{dtype:?}"),
            materialized_dtype: "Float32",
            layout,
            f32_bits: values.iter().map(|value| value.to_bits()).collect(),
            values,
            reference_comparison,
        });
    }

    fn compare(&mut self, actual: &[f32], expected: &[f32], label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label}: number of values");
        let mut absolute = 0f32;
        let mut relative = 0f32;
        let mut worst_absolute = 0;
        let mut worst_relative = 0;
        let mut absolute_errors = Vec::new();
        let mut relative_errors = Vec::new();
        for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            assert!(
                actual.is_finite() && expected.is_finite(),
                "{label}: nonfinite value at {index}"
            );
            let error = (actual - expected).abs();
            let fraction = error / expected.abs().max(1e-20);
            self.differing_values += usize::from(actual != expected);
            if self.audit_only {
                absolute_errors.push(error);
                relative_errors.push(fraction);
            }
            if error > absolute {
                absolute = error;
                worst_absolute = index;
            }
            if fraction > relative {
                relative = fraction;
                worst_relative = index;
            }
        }
        if self.audit_only {
            self.audit_tensors.push(StateTensorErrors {
                label: label.to_owned(),
                absolute_errors,
                relative_errors,
            });
        } else {
            assert!(
                absolute < ABSOLUTE,
                "{label}: max_abs={absolute} at {worst_absolute}, actual={} expected={} (frozen gate <{ABSOLUTE})",
                actual[worst_absolute],
                expected[worst_absolute]
            );
            assert!(
                relative < RELATIVE,
                "{label}: max_relative={relative} at {worst_relative}, actual={} expected={} (frozen gate <{RELATIVE})",
                actual[worst_relative],
                expected[worst_relative]
            );
        }
        self.maximum_absolute = self.maximum_absolute.max(absolute);
        self.maximum_relative = self.maximum_relative.max(relative);
        self.values += actual.len();
        self.tensors += 1;
    }
}

fn digest(path: &Path) -> Result<String> {
    Ok(format!("{:x}", Sha256::digest(std::fs::read(path)?)))
}

fn read_reference(
    directory: &Path,
    calibration: &serde_json::Value,
    mode: &str,
) -> Result<(Reference, Vec<Snapshot>, Vec<usize>)> {
    let provenance: serde_json::Value =
        serde_json::from_slice(&std::fs::read(directory.join("provenance.json"))?)?;
    assert_eq!(provenance["architecture_sha256"], ARCHITECTURE_SHA);
    assert_eq!(provenance["checkpoint_sha256"], CHECKPOINT_SHA);
    assert_eq!(
        digest(&directory.join("model-00001-of-00001.safetensors"))?,
        CHECKPOINT_SHA
    );
    let expected = &calibration["identities"][mode];
    let logits_sha = digest(&directory.join("original_quantized_reference.json"))?;
    assert_eq!(
        logits_sha,
        provenance["reference_sha256"]
            .as_str()
            .ok_or("reference provenance digest")?
    );
    assert_eq!(
        logits_sha,
        expected["reference_sha256"]
            .as_str()
            .ok_or("frozen calibration reference digest")?
    );
    let cache_sha = digest(&directory.join("original_quantized_cache.json"))?;
    assert_eq!(
        cache_sha,
        provenance["cache_reference_sha256"]
            .as_str()
            .ok_or("cache provenance digest")?
    );
    assert_eq!(
        cache_sha,
        expected["cache_sha256"]
            .as_str()
            .ok_or("frozen calibration cache digest")?
    );
    assert_eq!(provenance["chunk_sizes"], expected["chunk_sizes"]);
    let chunks: Vec<usize> = serde_json::from_value(expected["chunk_sizes"].clone())?;
    let reference: Reference = serde_json::from_slice(&std::fs::read(
        directory.join("original_quantized_reference.json"),
    )?)?;
    assert_eq!(reference.absolute_error_exclusive, ABSOLUTE);
    assert_eq!(reference.pointwise_relative_error_exclusive, RELATIVE);
    assert_eq!(reference.continuation_tokens, [1, 17]);
    assert_eq!(reference.continuation_logits.len(), 2);
    assert_eq!(chunks.iter().sum::<usize>(), reference.tokens.len());
    let states = serde_json::from_slice(&std::fs::read(
        directory.join("original_quantized_cache.json"),
    )?)?;
    Ok((reference, states, chunks))
}

fn compare_kv(
    storage: Option<&Array>,
    reference: &ReferenceTensor,
    cache: &Cache,
    layer: usize,
    op: &TensorOps<'_>,
    metrics: &mut ErrorMetrics,
    label: &str,
) -> Result<()> {
    let storage = storage.ok_or("missing published sequence KV state")?;
    let capacity = cache.layers[layer].kv_capacity;
    assert_eq!(reference.dtype, "torch.bfloat16");
    assert_eq!(storage.dtype(), DType::BFloat16, "{label}: dtype");
    assert_eq!(reference.shape.len(), 4);
    assert_eq!(reference.shape[0], 1);
    let heads = reference.shape[1];
    let retained = reference.shape[2];
    let width = reference.shape[3];
    assert_eq!(
        storage.shape(),
        [capacity, heads, width],
        "{label}: backing shape"
    );
    assert!(retained <= capacity.min(cache.len));
    // The original sliding cache retains window-1 rows for the next query;
    // native ring retains window rows. Compare the entire future-required
    // original state, in chronological order, without treating capacities as equal.
    let indices: Vec<u32> = (cache.len - retained..cache.len)
        .map(|position| u32::try_from(position % capacity).unwrap())
        .collect();
    let indices = mlx_ffi::ops::indexing::Indices::from_u32_slice(&indices, capacity)?;
    let rows = mlx_ffi::ops::indexing::take(storage, &indices, Some(0), op.0)?;
    let rows = op.transpose(&rows, &[1, 0, 2])?;
    let actual = mlx_ffi::ops::to_vec_f32(&op.f32(&rows)?, op.0)?;
    assert_eq!(
        reference.values.len(),
        reference.shape.iter().product::<usize>()
    );
    metrics.compare(&actual, &reference.values, label);
    if metrics.capture_actual_states {
        let backing = mlx_ffi::ops::to_vec_f32(&op.f32(storage)?, op.0)?;
        metrics.record_actual_state(
            label,
            &storage.shape(),
            storage.dtype(),
            "physical ring [capacity,heads,width]; row index is absolute token position modulo capacity; unused rows retained",
            backing,
            ReferenceStateComparison::new(
                reference.shape.clone(), &reference.dtype,
                "original future-required chronological [batch=1,heads,retained,width]",
                &actual, &reference.values,
            ),
        );
    }
    Ok(())
}

fn compare_cache(
    cache: &Cache,
    snapshot: &Snapshot,
    reference_slots: &[usize],
    op: &TensorOps<'_>,
    metrics: &mut ErrorMetrics,
    label: &str,
) -> Result<()> {
    assert_eq!(cache.len, snapshot.length);
    assert_eq!(
        cache.layers.len(),
        48,
        "all loop applications must have distinct state"
    );
    assert_eq!(snapshot.layers.len(), 48);
    assert_eq!(reference_slots.len(), 48);
    let mut sorted_slots = reference_slots.to_vec();
    sorted_slots.sort_unstable();
    assert_eq!(
        sorted_slots,
        (0..48).collect::<Vec<_>>(),
        "reference cache mapping must be bijective"
    );
    for (index, actual) in cache.layers.iter().enumerate() {
        let reference_slot = reference_slots[index];
        let expected = &snapshot.layers[reference_slot];
        let base = format!(
            "{label} length={} application={index} reference_slot={reference_slot}",
            cache.len
        );
        compare_kv(
            actual.keys.as_ref(),
            &expected.keys,
            cache,
            index,
            op,
            metrics,
            &format!("{base} keys"),
        )?;
        compare_kv(
            actual.values.as_ref(),
            &expected.values,
            cache,
            index,
            op,
            metrics,
            &format!("{base} values"),
        )?;
        assert_eq!(expected.conv.len(), 4);
        for slot in 0..4 {
            let actual = actual.conv[slot]
                .as_ref()
                .ok_or("missing convolution state")?;
            let expected = expected
                .conv
                .get(&slot.to_string())
                .ok_or("missing reference convolution state")?;
            assert_eq!(actual.dtype(), DType::Float32);
            assert_eq!(expected.dtype, "torch.float32");
            assert_eq!(expected.shape.len(), 3);
            assert_eq!(expected.shape[0], 1);
            let width = expected.shape[1];
            let original_kernel = expected.shape[2];
            assert_eq!(expected.values.len(), width * original_kernel);
            assert_eq!(actual.ndim(), 2);
            let retained = actual.shape()[0];
            assert_eq!(actual.shape()[1], width);
            assert_eq!(
                retained + 1,
                original_kernel,
                "native retains only future-required K-1 history"
            );
            let mut tail = Vec::with_capacity(retained * width);
            for time in original_kernel - retained..original_kernel {
                for channel in 0..width {
                    tail.push(expected.values[channel * original_kernel + time]);
                }
            }
            let values = mlx_ffi::ops::to_vec_f32(actual, op.0)?;
            let label = format!("{base} convolution={slot}");
            metrics.compare(&values, &tail, &label);
            if metrics.capture_actual_states {
                let comparison = ReferenceStateComparison::new(
                    actual.shape(),
                    &expected.dtype,
                    "original K-row channel-major cache trimmed/transposed to future-required [kernel-1,channels]",
                    &values,
                    &tail,
                );
                metrics.record_actual_state(
                    &label,
                    &actual.shape(),
                    actual.dtype(),
                    "oldest-to-newest future-required history [kernel-1,channels]",
                    values,
                    comparison,
                );
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires frozen independent ALLOY_INKLING_SEQUENCE_REFERENCE_ROOT and CPU/Metal native execution"]
fn full_incremental_and_chunked_decoder_match_frozen_logits_and_all48_states() -> Result<()> {
    run_frozen_sequence_validation(true)
}

/// Frozen logits retain their acceptance thresholds; all cache numerical
/// errors are retained as an audit because no separate state policy was frozen.
#[test]
#[ignore = "requires frozen independent references; state numerical qualification remains OPEN"]
fn full_incremental_and_chunked_frozen_logits_with_cache_error_audit() -> Result<()> {
    run_frozen_sequence_validation(false)
}

#[derive(Deserialize)]
struct MlxDecoderReference {
    backend: String,
    mode: String,
    tokens: Vec<u32>,
    continuation_tokens: Vec<u32>,
    prompt_logits: Vec<Vec<f32>>,
    continuation_logits: Vec<Vec<f32>>,
    snapshots: Vec<MlxSnapshot>,
}
#[derive(Deserialize)]
struct MlxSnapshot {
    length: usize,
    kv_layout: String,
    conv_layout: String,
    layers: Vec<MlxLayer>,
}
#[derive(Deserialize)]
struct MlxLayer {
    application: usize,
    physical_layer: usize,
    reference_slot: usize,
    keys: ReferenceTensor,
    values: ReferenceTensor,
    conv: BTreeMap<String, ReferenceTensor>,
}

/// Matching-MLX evidence subcheck of the unified original-source contract.
/// It cannot waive the unchanged required original Torch comparisons above.
#[test]
#[ignore = "MLX evidence subcheck; requires pinned manifest/checkpoint and CPU/Metal; unified qualification also requires original evidence"]
fn full_incremental_and_chunked_decoder_match_independent_mlx_all48_states() -> Result<()> {
    use std::collections::BTreeSet;
    const CONFIG_SHA: &str = "65694768c523a8f3142b800bec4237ef8af832a5102aa9f0bce32f4e004c0eda";
    const MAPPING_SHA: &str = "ef3df91dd3774525fa58bce43e5164331121d897dedfa4eff297de28915e1e1d";
    let directory =
        std::path::PathBuf::from(std::env::var("ALLOY_INKLING_MLX_DECODER_REFERENCE_DIR")?);
    let directory = directory.canonicalize()?;
    let checkpoint =
        std::path::PathBuf::from(std::env::var("ALLOY_INKLING_ORIGINAL_REFERENCE_DIR")?);
    let hash = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
    assert_eq!(
        hash(&std::fs::read(checkpoint.join("config.json"))?),
        CONFIG_SHA
    );
    assert_eq!(
        hash(&std::fs::read(
            checkpoint.join("model-00001-of-00001.safetensors")
        )?),
        CHECKPOINT_SHA
    );
    let manifest_bytes = std::fs::read(directory.join("decoder_manifest.json"))?;
    assert_eq!(
        hash(&manifest_bytes),
        "6e60c5332d9ee70a965f960453fc5348da13aad370606f05bb80b32403e3af43",
        "frozen manifest, generator identities and operator policy"
    );
    let manifest: serde_json::Value = serde_json::from_slice(&manifest_bytes)?;
    for (key, expected) in [
        ("reference_kind", "independent_original_mlx"),
        ("mlx_version", "0.32.5"),
        ("checkpoint_sha256", CHECKPOINT_SHA),
        ("config_sha256", CONFIG_SHA),
        ("architecture_sha256", ARCHITECTURE_SHA),
        ("name_mapping_sha256", MAPPING_SHA),
        ("milestone", "complete"),
    ] {
        assert_eq!(
            manifest[key].as_str(),
            Some(expected),
            "independent MLX manifest {key}"
        );
    }
    assert_eq!(mlx_ffi::execution::runtime_version()?, "0.32.5");
    // The frozen policy is recorded with the independent oracle. This gate
    // does not infer source equivalence merely from matching floating results.
    assert!(manifest["operator_policy"].is_object());
    for key in ["generator_sha256", "quantization_helper_sha256"] {
        let value = manifest[key]
            .as_str()
            .ok_or("missing reference generator identity")?;
        assert_eq!(value.len(), 64);
        assert!(value.bytes().all(|v| v.is_ascii_hexdigit()));
    }
    let files = manifest["files"]
        .as_array()
        .ok_or("missing independent MLX references")?;
    assert_eq!(files.len(), 10);
    let mut seen = BTreeSet::new();
    for file in files {
        let backend = file["backend"].as_str().ok_or("missing MLX backend")?;
        let mode = file["mode"].as_str().ok_or("missing MLX mode")?;
        assert!(["Cpu", "Gpu"].contains(&backend));
        assert!(["incremental", "full", "chunk2", "chunk3", "chunk5"].contains(&mode));
        assert!(
            seen.insert((backend.to_owned(), mode.to_owned())),
            "duplicate MLX reference identity"
        );
    }
    let backend_filter =
        std::env::var("ALLOY_INKLING_SEQUENCE_BACKEND").unwrap_or_else(|_| "both".into());
    assert!(["cpu", "metal", "both"].contains(&backend_filter.as_str()));
    let mode_filter = std::env::var("ALLOY_INKLING_SEQUENCE_MODE").ok();
    if let Some(mode) = &mode_filter {
        assert!(["incremental", "full", "chunk2", "chunk3", "chunk5"].contains(&mode.as_str()));
    }
    let mut combinations = 0;
    let mut total_state_values = 0;
    let mut total_state_differences = 0;
    for file in files {
        let backend = file["backend"].as_str().unwrap();
        let mode = file["mode"].as_str().unwrap();
        let path = directory
            .join(file["path"].as_str().ok_or("missing MLX reference path")?)
            .canonicalize()?;
        assert!(
            path.starts_with(&directory),
            "reference path escapes pinned manifest"
        );
        let bytes = std::fs::read(path)?;
        assert_eq!(
            Some(hash(&bytes).as_str()),
            file["sha256"].as_str(),
            "MLX reference digest"
        );
        if (backend_filter == "cpu" && backend == "Gpu")
            || (backend_filter == "metal" && backend == "Cpu")
            || mode_filter.as_ref().is_some_and(|filter| filter != mode)
        {
            continue;
        }
        let reference: MlxDecoderReference = serde_json::from_slice(&bytes)?;
        assert_eq!(reference.backend, backend);
        assert_eq!(reference.mode, mode);
        assert_eq!(reference.tokens, [1, 17, 3, 42, 5, 23, 8, 31]);
        assert_eq!(reference.continuation_tokens, [1, 17]);
        assert_eq!(reference.prompt_logits.len(), 8);
        assert_eq!(reference.continuation_logits.len(), 2);
        assert!(
            reference
                .prompt_logits
                .iter()
                .chain(&reference.continuation_logits)
                .all(|row| row.len() == 64)
        );
        let size = match mode {
            "incremental" => 1,
            "full" => 8,
            "chunk2" => 2,
            "chunk3" => 3,
            "chunk5" => 5,
            _ => unreachable!(),
        };
        let boundaries: Vec<usize> = (0..8)
            .step_by(size)
            .map(|start| (start + size).min(8))
            .chain([9, 10])
            .collect();
        assert_eq!(
            reference
                .snapshots
                .iter()
                .map(|snapshot| snapshot.length)
                .collect::<Vec<_>>(),
            boundaries
        );
        let device = mlx_ffi::Device::new(
            if backend == "Cpu" {
                mlx_ffi::DeviceType::Cpu
            } else {
                mlx_ffi::DeviceType::Gpu
            },
            0,
        )?;
        assert!(
            device.is_available()?,
            "required independent MLX backend unavailable"
        );
        let context = Rc::new(mlx_ffi::execution::ExecutionContext::for_device(&device)?);
        let model = Model::load_original_with_cancel(&checkpoint, context.clone(), &mut || false)?;
        let op = model.operations(context.stream());
        let mut cache = model.new_cache(10)?;
        let mut state_metrics = ErrorMetrics::default();
        let mut logit_metrics = ErrorMetrics::default();
        let mut boundary = 0;
        for snapshot in &reference.snapshots {
            let values;
            let expected;
            if boundary < 8 {
                let end = snapshot.length;
                assert!(end <= 8 && end > boundary);
                if mode == "incremental" {
                    values = mlx_ffi::ops::to_vec_f32(
                        &model.step_array_with_cancel(
                            reference.tokens[boundary],
                            &mut cache,
                            op.0,
                            &mut || false,
                        )?,
                        op.0,
                    )?;
                } else {
                    let requested: Vec<usize> = (0..end - boundary).collect();
                    values = mlx_ffi::ops::to_vec_f32(
                        &model.sequence_array_with_cancel(
                            &reference.tokens[boundary..end],
                            &mut cache,
                            op.0,
                            &mut || false,
                            &requested,
                        )?,
                        op.0,
                    )?;
                }
                expected = reference.prompt_logits[boundary..end]
                    .iter()
                    .flatten()
                    .copied()
                    .collect::<Vec<_>>();
            } else {
                let index = boundary - 8;
                values = mlx_ffi::ops::to_vec_f32(
                    &model.step_array_with_cancel(
                        reference.continuation_tokens[index],
                        &mut cache,
                        op.0,
                        &mut || false,
                    )?,
                    op.0,
                )?;
                expected = reference.continuation_logits[index].clone();
            }
            logit_metrics.compare(
                &values,
                &expected,
                &format!("MLX {backend} {mode} length={} logits", snapshot.length),
            );
            compare_mlx_snapshot(&model, &cache, snapshot, &op, &mut state_metrics)?;
            boundary = snapshot.length;
        }
        eprintln!(
            "independent MLX {backend} {mode}: applications=48 snapshots={} state_tensors={} state_values={} state_differing_values={} state_max_abs={} state_max_relative={} logit_max_abs={} logit_max_relative={}; unified qualification also requires original evidence",
            reference.snapshots.len(),
            state_metrics.tensors,
            state_metrics.values,
            state_metrics.differing_values,
            state_metrics.maximum_absolute,
            state_metrics.maximum_relative,
            logit_metrics.maximum_absolute,
            logit_metrics.maximum_relative
        );
        total_state_values += state_metrics.values;
        total_state_differences += state_metrics.differing_values;
        combinations += 1;
    }
    assert_eq!(
        combinations,
        (if backend_filter == "both" { 2 } else { 1 })
            * (if mode_filter.is_none() { 5 } else { 1 })
    );
    eprintln!(
        "MLX evidence subcheck only: combinations={combinations} state_values={total_state_values} state_differing_values={total_state_differences}; unchanged abs<{ABSOLUTE} AND relative<{RELATIVE}"
    );
    Ok(())
}

fn compare_mlx_snapshot(
    model: &Model,
    cache: &Cache,
    snapshot: &MlxSnapshot,
    op: &TensorOps<'_>,
    metrics: &mut ErrorMetrics,
) -> Result<()> {
    assert_eq!(cache.len, snapshot.length);
    assert_eq!(snapshot.kv_layout, "batch-head-time-channel-chronological");
    assert_eq!(
        snapshot.conv_layout,
        "future-required-time-channel-K-minus-1"
    );
    assert_eq!(snapshot.layers.len(), 48);
    assert_eq!(cache.layers.len(), 48);
    let execution = model.config.execution_layers();
    let mut visits = [0usize; 24];
    let mut slots = std::collections::BTreeSet::new();
    for (application, (reference, actual)) in snapshot.layers.iter().zip(&cache.layers).enumerate()
    {
        let physical = execution[application];
        let visit = visits[physical];
        visits[physical] += 1;
        let slot = if visit == 0 {
            physical
        } else {
            24 + (visit - 1) * 12 + physical - 6
        };
        assert_eq!(
            (
                reference.application,
                reference.physical_layer,
                reference.reference_slot
            ),
            (application, physical, slot)
        );
        assert!(slots.insert(slot));
        for (name, expected, storage) in [
            ("keys", &reference.keys, actual.keys.as_ref()),
            ("values", &reference.values, actual.values.as_ref()),
        ] {
            let storage = storage.ok_or("missing maintained KV state")?;
            let retained = if model.config.text_config.local_layer_ids.contains(&physical) {
                cache.len.min(3)
            } else {
                cache.len
            };
            assert_eq!(expected.dtype, "BF16");
            assert_eq!(expected.shape, [1, 2, retained, 8]);
            assert!(expected.values.iter().all(|v| v.to_bits() & 0xffff == 0));
            assert_eq!(storage.dtype(), DType::BFloat16);
            assert_eq!(storage.shape(), [actual.kv_capacity, 2, 8]);
            let indices: Vec<u32> = (cache.len - retained..cache.len)
                .map(|position| u32::try_from(position % actual.kv_capacity).unwrap())
                .collect();
            let indices =
                mlx_ffi::ops::indexing::Indices::from_u32_slice(&indices, actual.kv_capacity)?;
            let rows = mlx_ffi::ops::indexing::take(storage, &indices, Some(0), op.0)?;
            let rows = op.transpose(&rows, &[1, 0, 2])?;
            let values = mlx_ffi::ops::to_vec_f32(&op.f32(&rows)?, op.0)?;
            metrics.compare(
                &values,
                &expected.values,
                &format!(
                    "MLX length={} application={application} reference_slot={slot} {name}",
                    cache.len
                ),
            );
        }
        assert_eq!(reference.conv.len(), 4);
        for index in 0..4 {
            let expected = reference
                .conv
                .get(&index.to_string())
                .ok_or("missing MLX convolution state")?;
            let actual = actual.conv[index]
                .as_ref()
                .ok_or("missing maintained convolution state")?;
            assert_eq!(expected.dtype, "F32");
            assert_eq!(expected.shape, [3, if index < 2 { 16 } else { 32 }]);
            assert_eq!(actual.shape(), expected.shape);
            assert_eq!(actual.dtype(), DType::Float32);
            let values = mlx_ffi::ops::to_vec_f32(actual, op.0)?;
            metrics.compare(&values, &expected.values, &format!("MLX length={} application={application} reference_slot={slot} convolution={index}", cache.len));
        }
    }
    assert_eq!(slots, (0..48).collect());
    Ok(())
}

fn run_frozen_sequence_validation(strict_cache: bool) -> Result<()> {
    // Additional evidence only: neither this switch nor snapshot equality
    // changes the existing frozen original-reference acceptance thresholds.
    let capture_actual_states = match std::env::var("ALLOY_INKLING_SEQUENCE_CAPTURE_ACTUAL_STATE") {
        Ok(value) if value == "1" => !strict_cache,
        Ok(value) if value == "0" => false,
        Err(std::env::VarError::NotPresent) => false,
        _ => return Err("ALLOY_INKLING_SEQUENCE_CAPTURE_ACTUAL_STATE must be 0 or 1".into()),
    };
    let root = std::path::PathBuf::from(std::env::var("ALLOY_INKLING_SEQUENCE_REFERENCE_ROOT")?);
    let calibration: serde_json::Value = serde_json::from_slice(&std::fs::read(
        root.join("sequence-mode-reference-calibration.json"),
    )?)?;
    assert_eq!(
        calibration["gates"]["absolute_error_exclusive"].as_f64(),
        Some(0.02)
    );
    assert_eq!(
        calibration["gates"]["pointwise_relative_error_exclusive"].as_f64(),
        Some(0.01)
    );
    assert_eq!(calibration["all48_state_applications"], true);
    let requested_backend =
        std::env::var("ALLOY_INKLING_SEQUENCE_BACKEND").unwrap_or_else(|_| "both".into());
    assert!(matches!(
        requested_backend.as_str(),
        "cpu" | "metal" | "both"
    ));
    let requested_mode = std::env::var("ALLOY_INKLING_SEQUENCE_MODE").ok();
    if let Some(mode) = &requested_mode {
        assert!(["incremental", "full", "chunk2", "chunk3", "chunk5"].contains(&mode.as_str()));
    }
    for kind in [mlx_ffi::DeviceType::Cpu, mlx_ffi::DeviceType::Gpu] {
        if (requested_backend == "cpu" && kind == mlx_ffi::DeviceType::Gpu)
            || (requested_backend == "metal" && kind == mlx_ffi::DeviceType::Cpu)
        {
            continue;
        }
        let device = mlx_ffi::Device::new(kind, 0)?;
        assert!(
            device.is_available()?,
            "explicit sequence conformance backend unavailable: {kind:?}"
        );
        let context = Rc::new(mlx_ffi::execution::ExecutionContext::for_device(&device)?);
        let model = Model::load_original_with_cancel(
            &root.join("tiny-original-incremental-state-reference-v1"),
            context.clone(),
            &mut || false,
        )?;
        assert_eq!(model.config.execution_layers().len(), 48);
        // Original DynamicCache uses physical layer IDs for pass0, then
        // appends loop-only passes. Native Cache stores execution order instead.
        // Reconcile identities, not values: all48slots must map one-to-one.
        let execution_layers = model.config.execution_layers();
        let config = &model.config.text_config;
        let loop_width = config.loop_config.core_end - config.loop_config.core_start;
        let mut visits = vec![0usize; config.num_hidden_layers];
        let reference_slots: Vec<usize> = execution_layers
            .iter()
            .map(|&physical| {
                let pass = visits[physical];
                visits[physical] += 1;
                if pass == 0 {
                    physical
                } else {
                    assert!(
                        (config.loop_config.core_start..config.loop_config.core_end)
                            .contains(&physical)
                    );
                    config.num_hidden_layers + (pass - 1) * loop_width + physical
                        - config.loop_config.core_start
                }
            })
            .collect();
        let mut sorted_slots = reference_slots.clone();
        sorted_slots.sort_unstable();
        assert_eq!(sorted_slots, (0..48).collect::<Vec<_>>());
        let op = model.operations(context.stream());
        for mode in ["incremental", "full", "chunk2", "chunk3", "chunk5"] {
            if requested_mode
                .as_ref()
                .is_some_and(|selected| selected != mode)
            {
                continue;
            }
            let directory = root.join(format!("tiny-original-{mode}-state-reference-v1"));
            let (reference, states, chunks) = read_reference(&directory, &calibration, mode)?;
            let logits = if mode == "incremental" {
                &reference.incremental_logits
            } else {
                &reference.sequence_logits
            };
            assert_eq!(logits.len(), reference.tokens.len());
            let vocabulary = model.config.text_config.unpadded_vocab_size;
            assert!(logits.iter().all(|row| row.len() == vocabulary));
            let mut cache =
                model.new_cache(reference.tokens.len() + reference.continuation_tokens.len())?;
            // Reject metadata before scheduling or publishing any cache roots.
            for (tokens, requested) in [
                (Vec::<u32>::new(), vec![0usize]),
                (vec![reference.tokens[0]], Vec::new()),
                (vec![reference.tokens[0]], vec![1usize]),
                (vec![reference.tokens[0]], vec![0usize, 0usize]),
                (vec![u32::MAX], vec![0usize]),
                (vec![reference.tokens[0]; cache.capacity + 1], vec![0usize]),
            ] {
                assert!(
                    model
                        .sequence_array_with_cancel(
                            &tokens,
                            &mut cache,
                            op.0,
                            &mut || false,
                            &requested
                        )
                        .is_err()
                );
                assert_eq!(cache.len, 0);
                assert!(cache.layers.iter().all(|layer| layer.keys.is_none()
                    && layer.values.is_none()
                    && layer.conv.iter().all(Option::is_none)));
            }
            let mut foreign = model.new_cache(cache.capacity)?;
            foreign.owner = model.owner.wrapping_add(1);
            assert!(
                model
                    .sequence_array_with_cancel(
                        &reference.tokens[..1],
                        &mut foreign,
                        op.0,
                        &mut || false,
                        &[0]
                    )
                    .is_err()
            );
            assert_eq!(foreign.len, 0);
            let mut sequence_checks = 0;
            let mut actual_prompt_logits = Vec::<Vec<f32>>::new();
            let mut actual_continuation_logits = Vec::<Vec<f32>>::new();
            let mut logit_metrics = ErrorMetrics::default();
            let mut state_metrics = ErrorMetrics {
                audit_only: !strict_cache,
                capture_actual_states,
                ..ErrorMetrics::default()
            };
            let mut boundary = 0;
            let mut snapshots = 0;
            for chunk in chunks {
                let tokens = &reference.tokens[boundary..boundary + chunk];
                let values = if mode == "incremental" {
                    assert_eq!(chunk, 1);
                    let output =
                        model.step_array_with_cancel(tokens[0], &mut cache, op.0, &mut || false)?;
                    assert_eq!(output.shape(), [vocabulary]);
                    assert_eq!(output.dtype(), DType::Float32);
                    mlx_ffi::ops::to_vec_f32(&output, op.0)?
                } else {
                    let positions: Vec<usize> = (0..chunk).collect();
                    let output = model.sequence_array_with_cancel(
                        tokens,
                        &mut cache,
                        op.0,
                        &mut || {
                            sequence_checks += 1;
                            false
                        },
                        &positions,
                    )?;
                    assert_eq!(output.shape(), [chunk, vocabulary]);
                    assert_eq!(output.dtype(), DType::Float32);
                    mlx_ffi::ops::to_vec_f32(&output, op.0)?
                };
                let expected: Vec<f32> = logits[boundary..boundary + chunk]
                    .iter()
                    .flatten()
                    .copied()
                    .collect();
                if capture_actual_states {
                    actual_prompt_logits
                        .extend(values.chunks_exact(vocabulary).map(<[f32]>::to_vec));
                }
                boundary += chunk;
                logit_metrics.compare(
                    &values,
                    &expected,
                    &format!("{kind:?} {mode} prompt boundary={boundary}"),
                );
                let snapshot = states
                    .iter()
                    .find(|state| state.length == boundary)
                    .ok_or("missing frozen prompt-boundary state")?;
                compare_cache(
                    &cache,
                    snapshot,
                    &reference_slots,
                    &op,
                    &mut state_metrics,
                    &format!("{kind:?} {mode}"),
                )?;
                snapshots += 1;
            }
            if mode == "full" {
                // The final successful callback is immediately before publication;
                // the preceding callback follows async enqueue. Replaying that
                // cancellation must drain outstanding work and retain published state.
                assert!(sequence_checks >= 2);
                let before_length = cache.len;
                let before_bytes = cache.buffer_bytes()?;
                let mut cancellation_checks = 0;
                let result = model.sequence_array_with_cancel(
                    &reference.continuation_tokens[..1],
                    &mut cache,
                    op.0,
                    &mut || {
                        cancellation_checks += 1;
                        cancellation_checks == sequence_checks - 1
                    },
                    &[0],
                );
                assert!(
                    result.is_err(),
                    "post-enqueue sequence cancellation must fail"
                );
                assert_eq!(cancellation_checks, sequence_checks - 1);
                assert_eq!(cache.len, before_length);
                assert_eq!(cache.buffer_bytes()?, before_bytes);
                let snapshot = states
                    .iter()
                    .find(|state| state.length == before_length)
                    .ok_or("missing rollback reference")?;
                compare_cache(
                    &cache,
                    snapshot,
                    &reference_slots,
                    &op,
                    &mut state_metrics,
                    &format!("{kind:?} full cancelled rollback"),
                )?;
            }
            for (index, &token) in reference.continuation_tokens.iter().enumerate() {
                // Reference continuations are incremental; consume the sequence-produced
                // cache through the maintained single-token decoder entry point.
                let output =
                    model.step_array_with_cancel(token, &mut cache, op.0, &mut || false)?;
                assert_eq!(output.shape(), [vocabulary]);
                let values = mlx_ffi::ops::to_vec_f32(&output, op.0)?;
                if capture_actual_states {
                    actual_continuation_logits.push(values.clone());
                }
                logit_metrics.compare(
                    &values,
                    &reference.continuation_logits[index],
                    &format!("{kind:?} {mode} continuation={index}"),
                );
                let snapshot = states
                    .iter()
                    .find(|state| state.length == cache.len)
                    .ok_or("missing frozen continuation state")?;
                compare_cache(
                    &cache,
                    snapshot,
                    &reference_slots,
                    &op,
                    &mut state_metrics,
                    &format!("{kind:?} {mode}"),
                )?;
                snapshots += 1;
            }
            assert_eq!(
                snapshots,
                states.len(),
                "every frozen state boundary must be exercised"
            );
            if !strict_cache {
                let directory = std::env::var_os("ALLOY_INKLING_SEQUENCE_STATE_AUDIT_DIR")
                    .map(std::path::PathBuf::from)
                    .unwrap_or_else(|| root.parent().unwrap().join("sequence-state-error-audit"));
                let artifact_root =
                    std::path::PathBuf::from(std::env::var("HOME")?).join(".codex/artifacts");
                if !directory.is_absolute() || !directory.starts_with(&artifact_root) {
                    return Err(
                        "sequence state audit output must be under ~/.codex/artifacts".into(),
                    );
                }
                std::fs::create_dir_all(&directory)?;
                let stamp = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)?
                    .as_nanos();
                let path = directory.join(format!("{kind:?}-{mode}-{stamp}.json"));
                let audit = serde_json::json!({
                    "status": "STATE NUMERICAL QUALIFICATION OPEN",
                    "strict_state_diagnostic": {
                        "absolute_error_exclusive": ABSOLUTE,
                        "pointwise_relative_error_exclusive": RELATIVE,
                        "absolute_pass": state_metrics.maximum_absolute < ABSOLUTE,
                        "pointwise_relative_pass": state_metrics.maximum_relative < RELATIVE,
                        "overall_pass": state_metrics.maximum_absolute < ABSOLUTE && state_metrics.maximum_relative < RELATIVE,
                        "policy_status": "Existing conservative strict diagnostic thresholds retained unchanged; no separate independently frozen state policy is asserted. Audit does not turn unmet strict checks into a pass.",
                    },
                    "policy": "Existing conservative strict state diagnostic failures are reported nonfatally in this audit and remain unmet where indicated; no separate independently frozen state policy is asserted. Frozen logits gates remain enforced unchanged.",
                    "backend": format!("{kind:?}"), "mode": mode,
                    "snapshots": snapshots, "applications": 48,
                    "state_tensors": state_metrics.tensors, "state_values": state_metrics.values,
                    "differing_values": state_metrics.differing_values,
                    "maximum_absolute": state_metrics.maximum_absolute,
                    "maximum_pointwise_relative": state_metrics.maximum_relative,
                    "state_errors": state_metrics.audit_tensors,
                    "actual_state_values_captured": capture_actual_states,
                    "tokens": reference.tokens,
                    "continuation_tokens": reference.continuation_tokens,
                    "actual_prompt_logits": actual_prompt_logits,
                    "actual_continuation_logits": actual_continuation_logits,
                    "actual_state_layout_note": "Optional diagnostic snapshots preserve the complete native physical KV ring backing and K-1 convolution history; F32 materializations include exact bit patterns. No new pass/fail policy.",
                    "actual_state_tensors": state_metrics.actual_state_tensors,
                });
                std::fs::write(&path, serde_json::to_vec_pretty(&audit)?)?;
                eprintln!(
                    "STATE NUMERICAL QUALIFICATION OPEN: {kind:?} mode={mode} state_tensors={} state_values={} differing_values={} audit={}",
                    state_metrics.tensors,
                    state_metrics.values,
                    state_metrics.differing_values,
                    path.display()
                );
            }
            eprintln!(
                "sequence decoder {kind:?} mode={mode}:prompt={} continuation=2 snapshots={snapshots} applications=48 logit_max_abs={} logit_max_relative={} state_tensors={} state_values={} state_max_abs={} state_max_relative={}",
                reference.tokens.len(),
                logit_metrics.maximum_absolute,
                logit_metrics.maximum_relative,
                state_metrics.tensors,
                state_metrics.values,
                state_metrics.maximum_absolute,
                state_metrics.maximum_relative
            );
        }
    }
    Ok(())
}
