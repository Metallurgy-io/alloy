use engine::family::{NativeTokenLogits, TokenLogits};
use mlx_ffi::{
    Array, DType, Device, DeviceType,
    execution::ExecutionContext,
    ops::{
        self,
        native::Binary,
        sampling::{Mode, Sampler},
    },
};
use std::rc::Rc;

#[test]
fn native_logits_stay_lazy_through_scalar_selection_and_report_real_storage() {
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let context = Rc::new(ExecutionContext::for_device(&device).unwrap());
        for dtype in [DType::Float32, DType::Float16, DType::BFloat16] {
            let input = ops::astype(
                &Array::from_f32_slice(&[0., 5., 1.], &[3]).unwrap(),
                dtype,
                context.stream(),
            )
            .unwrap();
            let array = Binary::Add.apply(&input, &input, context.stream()).unwrap();
            let logits = NativeTokenLogits::new(array, context.clone()).unwrap();
            assert_eq!(logits.vocabulary_size(), 3);
            assert!(!logits.array().is_available().unwrap());
            let mut sampler = Sampler::new(42).unwrap();
            assert_eq!(
                sampler
                    .prepare(logits.array(), Mode::Greedy, None, logits.context())
                    .unwrap()
                    .commit()
                    .unwrap(),
                1
            );
            let bytes = logits.retained_buffer_bytes().unwrap();
            assert_eq!(
                bytes,
                mlx_ffi::memory::array_buffer_bytes(&[logits.array()]).unwrap() as u64
            );
            assert!(bytes >= 3 * if dtype == DType::Float32 { 4 } else { 2 });
            assert_eq!(logits.materialize_host().unwrap(), [0., 10., 2.]);
        }
    }
}

#[test]
fn native_logits_reject_invalid_metadata_without_materializing_values() {
    let context = Rc::new(ExecutionContext::mlx_default().unwrap());
    assert!(
        NativeTokenLogits::new(Array::from_f32_slice(&[], &[0]).unwrap(), context.clone()).is_err()
    );
    assert!(
        NativeTokenLogits::new(
            Array::from_f32_slice(&[0., 1.], &[1, 2]).unwrap(),
            context.clone()
        )
        .is_err()
    );
    assert!(
        NativeTokenLogits::new(Array::from_u32_slice(&[0, 1], &[2]).unwrap(), context).is_err()
    );
}

#[test]
fn token_logits_require_explicit_native_materialization() {
    let context = Rc::new(ExecutionContext::mlx_default().unwrap());
    let input = Array::from_f32_slice(&[1., 3., 2.], &[3]).unwrap();
    let array = Binary::Add.apply(&input, &input, context.stream()).unwrap();
    let logits = TokenLogits::from_native(array, context).unwrap();
    assert_eq!(logits.vocabulary_size(), 3);
    assert!(logits.host_values().is_err());
    assert!(!logits.native().unwrap().array().is_available().unwrap());
    assert_eq!(logits.materialize_host().unwrap(), [2., 6., 4.]);
    assert!(logits.into_host_values().is_err());

    let host = TokenLogits::new(vec![1., 2.]).unwrap();
    assert!(host.native().is_none());
    assert_eq!(host.host_values().unwrap(), [1., 2.]);
    assert_eq!(host.into_host_values().unwrap(), [1., 2.]);
}
