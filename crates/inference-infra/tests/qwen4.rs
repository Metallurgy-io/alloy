//! Optional numerical comparison with selected slices from the published
//! MLX text checkpoint. The dense NumPy reference is computed outside MLX.
use inference_infra::decoder::qwen4::*;
use mlx_ffi::{Array, Device, DeviceType, Stream, ops};

fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|v| f32::from_le_bytes(*v))
        .collect()
}
#[test]
#[ignore = "requires layer-zero sample and independent reference under ALLOY_QWEN4_SAMPLE"]
fn released_layer_zero() {
    let root = std::path::PathBuf::from(std::env::var_os("ALLOY_QWEN4_SAMPLE").unwrap());
    let expected = floats(&std::fs::read(root.join("expected")).unwrap());
    assert_eq!(expected.len(), WIDTH);
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        let stream = Stream::get_default(&device).unwrap();
        let mut weights = Store::open(&[&root.join("shard1.safetensors")]).unwrap();
        let x = Array::from_f32_slice(
            &floats(&std::fs::read(root.join("input")).unwrap()),
            &[1, 2048],
        )
        .unwrap();
        let result = weights.moe(0, &x, &stream).unwrap();
        let output = ops::to_vec_f32(&result, &stream).unwrap();
        assert_eq!(output.len(), WIDTH);
        let error = output
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .reduce(f32::max)
            .unwrap();
        println!("{kind:?} maximum absolute error {error}");
        assert!(output.iter().all(|v| v.is_finite()) && error < 1e-4);
    }
}

/// A sparse shape and cache traversal only. Unfetched embedding and logit
/// weights are zero, so this cannot establish generation quality.
#[test]
#[ignore = "requires sparse model headers from qwen4_sample.py"]
fn sparse_text_traversal() {
    let root = std::path::PathBuf::from(std::env::var_os("ALLOY_QWEN4_SAMPLE").unwrap());
    let files: Vec<_> = (1..=7)
        .map(|i| root.join(format!("shard{i}.safetensors")))
        .collect();
    let paths: Vec<_> = files.iter().map(|p| p.as_path()).collect();
    let store = Store::open(&paths).unwrap();
    let mut decoder = Decoder::new(store, 2).unwrap();
    let device = Device::new(DeviceType::Gpu, 0).unwrap();
    let stream = Stream::get_default(&device).unwrap();
    for id in [248044, 151] {
        let logits = decoder.step(id, &stream).unwrap();
        assert_eq!(logits.len(), 248320);
        assert!(logits.iter().all(|&v| v == 0.));
    }
    assert!(decoder.step(151, &stream).is_err());
}
