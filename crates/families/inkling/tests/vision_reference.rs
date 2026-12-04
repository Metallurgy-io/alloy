//! Independent golden fixtures produced by the pinned upstream processor and
//! Inkling2VisionModel, never by this native candidate. See fixture provenance.
use inkling::{
    Result,
    config::VisionConfig,
    vision::{VisionLimits, VisionModel, payload_plan, preprocess_pixels},
};
use serde_json::Value;
use std::path::PathBuf;

fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/vision/tiny_vision_reference.json")).unwrap()
}
fn tiny_config(v: &Value) -> VisionConfig {
    VisionConfig {
        model_type: "inkling2_vision".into(),
        text_hidden_size: v["text_hidden_size"].as_u64().unwrap() as usize,
        temporal_patch_size: 2,
        native_patch_size: v["patch_size"].as_u64().unwrap() as usize,
        adapter_merge_size: v["spatial_merge_size"].as_u64().unwrap() as usize,
        projection_hidden_dim: v["projection_hidden_dim"].as_u64().unwrap() as usize,
        projector_bias: false,
        hidden_size: v["hidden_size"].as_u64().unwrap() as usize,
        num_hidden_layers: v["num_hidden_layers"].as_u64().unwrap() as usize,
        num_attention_heads: v["num_attention_heads"].as_u64().unwrap() as usize,
        mlp_ratio: v["mlp_ratio"].as_f64().unwrap(),
        posemb_grid_size: v["posemb_grid_size"].as_u64().unwrap() as usize,
        layer_norm_eps: v["layer_norm_eps"].as_f64().unwrap() as f32,
    }
}
fn original_pixels(case: &Value) -> Vec<u8> {
    case["original_pixels"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n.as_u64().unwrap() as u8)
        .collect()
}
fn process(case: &Value) -> Result<inkling::vision::PreprocessedImage> {
    preprocess_pixels(
        &original_pixels(case),
        case["width"].as_u64().unwrap() as usize,
        case["height"].as_u64().unwrap() as usize,
        case["channels"].as_u64().unwrap() as usize,
        4096 * 4096,
        4096,
        &mut || false,
    )
}

#[test]
fn rgb_rgba_checkerboard_padding_and_patch_order_match_publisher_processor() -> Result<()> {
    let reference = fixture();
    assert_eq!(
        reference["transformers_revision"],
        "4d486205a390655c6e9706e7ad2ecb70c6433a6e"
    );
    for case in reference["cases"].as_array().unwrap() {
        let image = process(case)?;
        let grid: Vec<usize> = case["grid"][0]
            .as_array()
            .unwrap()
            .iter()
            .map(|n| n.as_u64().unwrap() as usize)
            .collect();
        assert_eq!(image.grid_thw().as_slice(), grid.as_slice());
        let expected = case["preprocessed"].as_array().unwrap();
        assert_eq!(image.pixel_values.len(), expected.len());
        let mut max_abs = 0f32;
        for (&got, want) in image.pixel_values.iter().zip(expected) {
            max_abs = max_abs.max((got - want.as_f64().unwrap() as f32).abs());
        }
        assert!(max_abs < 3e-7, "processor max absolute error {max_abs}");
    }
    Ok(())
}

#[test]
fn image_dimensions_budgets_and_cancellation_are_checked_before_encoding() -> Result<()> {
    assert!(preprocess_pixels(&[0; 3], 0, 1, 3, 100, 10, &mut || false).is_err());
    assert!(preprocess_pixels(&[0; 3], 4097, 1, 3, usize::MAX, usize::MAX, &mut || false).is_err());
    assert!(preprocess_pixels(&[0; 3], 1, 1, 1, 100, 10, &mut || false).is_err());
    assert!(preprocess_pixels(&[0; 3], 1, 1, 3, 0, 10, &mut || false).is_err());
    assert!(preprocess_pixels(&[0; 3], 1, 1, 3, 100, 0, &mut || false).is_err());
    assert!(preprocess_pixels(&[0; 3], 1, 1, 3, 100, 10, &mut || true).is_err());
    let reference = fixture();
    let c = tiny_config(&reference["config"]);
    let small = process(&reference["cases"][0])?;
    let large = process(&reference["cases"][1])?;
    let a = payload_plan(&c, &small)?;
    let b = payload_plan(&c, &large)?;
    assert_eq!(a.encoder_tokens, 5);
    assert_eq!(b.encoder_tokens, 25);
    assert!(b.attention_bytes > a.attention_bytes);
    assert!(b.total_workspace_bytes > a.total_workspace_bytes);
    Ok(())
}

#[test]
fn native_vision_embeddings_match_independent_pinned_model() -> Result<()> {
    use mlx_ffi::{DType, Device, DeviceType, Stream, ops};
    let reference = fixture();
    let config = tiny_config(&reference["config"]);
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/vision/tiny_vision_weights.safetensors");
    let mut cp = inkling::checkpoint::Checkpoint::open(&path)?;
    let device = Device::new(
        if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            DeviceType::Gpu
        } else {
            DeviceType::Cpu
        },
        0,
    )?;
    let stream = Stream::new(&device)?;
    let model = VisionModel::from_canonical_checkpoint(&mut cp, &config, &stream, &mut || false)?;
    assert!(model.weight_buffer_bytes()? > 0);
    for case in reference["cases"].as_array().unwrap() {
        let image = process(case)?;
        let plan = payload_plan(&config, &image)?;
        assert!(
            model
                .encode(
                    &image,
                    VisionLimits {
                        max_image_tokens: 0,
                        max_workspace_bytes: plan.total_workspace_bytes
                    },
                    &stream,
                    &mut || false
                )
                .is_err()
        );
        assert!(
            model
                .encode(
                    &image,
                    VisionLimits {
                        max_image_tokens: plan.image_tokens,
                        max_workspace_bytes: plan.total_workspace_bytes - 1
                    },
                    &stream,
                    &mut || false
                )
                .is_err()
        );
        assert!(
            model
                .encode(
                    &image,
                    VisionLimits {
                        max_image_tokens: plan.image_tokens,
                        max_workspace_bytes: plan.total_workspace_bytes
                    },
                    &stream,
                    &mut || true
                )
                .is_err()
        );
        let output = model.encode(
            &image,
            VisionLimits {
                max_image_tokens: plan.image_tokens,
                max_workspace_bytes: plan.total_workspace_bytes,
            },
            &stream,
            &mut || false,
        )?;
        assert_eq!(output.shape(), [plan.image_tokens, config.text_hidden_size]);
        // Use the public raw dtype conversion only at this test readback boundary.
        let mut raw = mlx_ffi::bindings::mlx_array {
            ctx: std::ptr::null_mut(),
        };
        // SAFETY: output and stream are live, converted array is immediately owned.
        let status = unsafe {
            mlx_ffi::bindings::mlx_astype(
                &mut raw,
                output.as_raw(),
                DType::Float32 as u32,
                stream.as_raw(),
            )
        };
        assert_eq!(status, 0);
        // SAFETY: transfer a valid owned native constructor/result handle into RAII.
        let values = ops::to_vec_f32(&unsafe { mlx_ffi::Array::from_raw(raw) }?, &stream)?;
        let expected: Vec<f32> = case["image_embeddings"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|row| {
                row.as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_f64().unwrap() as f32)
            })
            .collect();
        assert_eq!(values.len(), expected.len());
        let mut max_abs = 0f32;
        let mut max_rel = 0f32;
        for (i, (&got, &want)) in values.iter().zip(&expected).enumerate() {
            let abs = (got - want).abs();
            let rel = abs / want.abs().max(1e-20);
            max_abs = max_abs.max(abs);
            max_rel = max_rel.max(rel);
            if abs >= 0.02 || rel >= 0.01 {
                eprintln!(
                    "vision {}x{} i={i} got={got} ref={want} abs={abs} relative={rel}",
                    case["width"], case["height"]
                );
            }
        }
        eprintln!(
            "vision {}x{} max_abs={max_abs} max_relative={max_rel}",
            case["width"], case["height"]
        );
        assert!(max_abs < 0.02, "FR8 absolute vision error {max_abs}");
        assert!(
            max_rel < 0.01,
            "FR8 pointwise relative vision error {max_rel}"
        );
    }
    Ok(())
}

#[test]
fn original_names_preserve_non_square_position_table_and_cancel_recovers() -> Result<()> {
    use mlx_ffi::{DType, Device, DeviceType, Stream, ops};
    let reference = fixture();
    let config = tiny_config(&reference["config"]);
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/vision/tiny_vision_original_names.safetensors");
    let mut cp = inkling::checkpoint::Checkpoint::open(&path)?;
    assert_eq!(
        cp.info("model.visual.backbone.embeddings.position_embedding")?
            .shape,
        [16, 32]
    );
    let device = Device::new(
        if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            DeviceType::Gpu
        } else {
            DeviceType::Cpu
        },
        0,
    )?;
    let stream = Stream::new(&device)?;
    let model = VisionModel::load(&mut cp, &config, &stream, &mut || false)?;
    let case = &reference["cases"][1];
    let image = process(case)?;
    let plan = payload_plan(&config, &image)?;
    let limits = VisionLimits {
        max_image_tokens: plan.image_tokens,
        max_workspace_bytes: plan.total_workspace_bytes,
    };
    let mut observations = 0;
    assert!(
        model
            .encode(&image, limits, &stream, &mut || {
                observations += 1;
                observations == 3
            })
            .is_err()
    );
    assert_eq!(observations, 3);
    let output = model.encode(&image, limits, &stream, &mut || false)?;
    let mut raw = mlx_ffi::bindings::mlx_array {
        ctx: std::ptr::null_mut(),
    };
    // SAFETY: output and stream live through the conversion; returned handle is owned below.
    let status = unsafe {
        mlx_ffi::bindings::mlx_astype(
            &mut raw,
            output.as_raw(),
            DType::Float32 as u32,
            stream.as_raw(),
        )
    };
    assert_eq!(status, 0);
    // SAFETY: transfer a valid owned native constructor/result handle into RAII.
    let values = ops::to_vec_f32(&unsafe { mlx_ffi::Array::from_raw(raw) }?, &stream)?;
    let expected: Vec<f32> = case["image_embeddings"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|row| {
            row.as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
        })
        .collect();
    assert_eq!(
        values, expected,
        "original-name encoder differs from independent upstream oracle"
    );
    Ok(())
}
