use mlx_ffi::{
    Array, Device, DeviceType,
    execution::ExecutionContext,
    ops::{self, routing},
};
use std::num::NonZeroUsize;

fn floats(value: &str) -> Vec<f32> {
    value.split(',').map(|v| v.parse().unwrap()).collect()
}

#[test]
fn original_expert_selection_matches_independent_reference_and_ties_low() {
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let context = ExecutionContext::for_device(&device).unwrap();
        let mut count = 0;
        for line in include_str!("fixtures/inkling-original-routing.tsv")
            .lines()
            .filter(|line| !line.starts_with('#') && !line.is_empty())
        {
            let f: Vec<_> = line.split('\t').collect();
            let values = floats(f[3]);
            let logits = Array::from_f32_slice(&values, &[values.len() as i32]).unwrap();
            let bias = Array::from_f32_slice(&floats(f[4]), &[values.len() as i32]).unwrap();
            let selected = routing::sigmoid_topk(
                &logits,
                &bias,
                NonZeroUsize::new(f[1].parse().unwrap()).unwrap(),
                f[2].parse().unwrap(),
                &context,
            )
            .unwrap();
            assert!(!selected.indices().array().is_available().unwrap());
            assert!(!selected.weights().is_available().unwrap());
            selected.indices().array().eval().unwrap();
            let expected: Vec<u32> = f[5].split(',').map(|v| v.parse().unwrap()).collect();
            assert_eq!(
                selected.indices().array().data_u32().unwrap(),
                expected,
                "{kind:?}: {line}"
            );
            let weights = ops::to_vec_f32(selected.weights(), context.stream()).unwrap();
            for (actual, expected) in weights.iter().zip(floats(f[6])) {
                assert!(
                    (actual - expected).abs() <= 1e-6 + expected.abs() * 1e-5,
                    "{kind:?}: actual={actual} expected={expected}; {line}"
                );
            }
            count += 1;
        }
        assert_eq!(count, 28);
    }
}

#[test]
fn original_expert_selection_refuses_invalid_inputs_and_recovers() {
    let context = ExecutionContext::mlx_default().unwrap();
    let good = Array::from_f32_slice(&[0., 1.], &[2]).unwrap();
    let bias = Array::from_f32_slice(&[0., 0.], &[2]).unwrap();
    for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let invalid = Array::from_f32_slice(&[invalid, 0.], &[2]).unwrap();
        assert!(
            routing::sigmoid_topk(&invalid, &bias, NonZeroUsize::new(1).unwrap(), 8., &context)
                .is_err()
        );
        assert!(
            routing::sigmoid_topk(&good, &invalid, NonZeroUsize::new(1).unwrap(), 8., &context)
                .is_err()
        );
    }
    assert!(
        routing::sigmoid_topk(&good, &bias, NonZeroUsize::new(3).unwrap(), 8., &context).is_err()
    );
    for scale in [0., -1., f32::NAN, f32::INFINITY] {
        assert!(
            routing::sigmoid_topk(&good, &bias, NonZeroUsize::new(1).unwrap(), scale, &context)
                .is_err()
        );
    }
    let valid =
        routing::sigmoid_topk(&good, &bias, NonZeroUsize::new(1).unwrap(), 8., &context).unwrap();
    valid.indices().array().eval().unwrap();
    assert_eq!(valid.indices().array().data_u32().unwrap(), [1]);
    assert_eq!(
        ops::to_vec_f32(valid.weights(), context.stream()).unwrap(),
        [8.]
    );
}

#[test]
fn original_expert_selection_batches_independent_token_rows() {
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let context = ExecutionContext::for_device(&device).unwrap();
        let mut count = 0;
        for line in include_str!("fixtures/inkling-original-routing.tsv")
            .lines()
            .filter(|line| !line.starts_with('#') && !line.is_empty())
        {
            let f: Vec<_> = line.split('\t').collect();
            let values = floats(f[3]);
            let n = values.len();
            let k: usize = f[1].parse().unwrap();
            let scale: f32 = f[2].parse().unwrap();
            // A second, distinct row exercises the same bias with known logits.
            let mut batch = values.clone();
            batch.extend(vec![0.; n]);
            let logits = Array::from_f32_slice(&batch, &[2, n as i32]).unwrap();
            let bias_values = floats(f[4]);
            let bias = Array::from_f32_slice(&bias_values, &[n as i32]).unwrap();
            let selected = routing::sigmoid_topk(
                &logits,
                &bias,
                NonZeroUsize::new(k).unwrap(),
                scale,
                &context,
            )
            .unwrap();
            assert_eq!(selected.weights().shape(), vec![2, k]);
            let index_copy =
                ops::native::contiguous(selected.indices().array(), context.stream()).unwrap();
            index_copy.eval().unwrap();
            let ids = index_copy.data_u32().unwrap();
            let expected: Vec<u32> = f[5].split(',').map(|v| v.parse().unwrap()).collect();
            assert_eq!(&ids[..k], expected);
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| (0.5f32 + bias_values[b]).total_cmp(&(0.5f32 + bias_values[a])));
            assert_eq!(
                &ids[k..],
                &order[..k].iter().map(|&v| v as u32).collect::<Vec<_>>()
            );
            let weights = ops::to_vec_f32(selected.weights(), context.stream()).unwrap();
            for (actual, expected) in weights[..k].iter().zip(floats(f[6])) {
                assert!((actual - expected).abs() <= 1e-6 + expected.abs() * 1e-5);
            }
            for value in &weights[k..] {
                assert!((value - scale / k as f32).abs() <= 1e-5);
            }
            count += 1;
        }
        assert_eq!(count, 28);
    }
}
