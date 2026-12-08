use mlx_ffi::{
    Array, DType, Device, DeviceType, Stream,
    attention::{self, NativeAttentionMask, NativeAttentionOptions},
    ops,
};
use std::num::NonZeroU32;

fn make_stream(device: DeviceType) -> Stream {
    Stream::new(&Device::new(device, 0).unwrap()).unwrap()
}

#[test]
fn native_window_causal_bias_sinks_and_dtype_contract() {
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            eprintln!("unavailable backend: {kind:?}");
            continue;
        }
        let stream = Stream::new(&device).unwrap();
        for dtype in [DType::Float32, DType::Float16, DType::BFloat16] {
            let q = ops::astype(
                &Array::from_f32_slice(&[0., 0.], &[1, 1, 2, 1]).unwrap(),
                dtype,
                &stream,
            )
            .unwrap();
            let k = q.clone();
            let v = ops::astype(
                &Array::from_f32_slice(&[2., 6.], &[1, 1, 2, 1]).unwrap(),
                dtype,
                &stream,
            )
            .unwrap();
            let mut options = NativeAttentionOptions::new(1.);
            options.mask = NativeAttentionMask::Causal;
            options.window_size = NonZeroU32::new(1);
            let output =
                attention::scaled_dot_product_attention(&q, &k, &v, options, &stream).unwrap();
            assert_eq!(output.dtype(), dtype);
            assert_eq!(output.shape(), [1, 1, 2, 1]);
            assert_eq!(
                ops::to_vec_f32(
                    &ops::astype(&output, DType::Float32, &stream).unwrap(),
                    &stream
                )
                .unwrap(),
                [2., 6.]
            );

            // Bias suppresses the second key. A zero sink doubles the softmax
            // denominator for the remaining zero score, yielding value 1.
            let bias = ops::astype(
                &Array::from_f32_slice(&[0., f32::NEG_INFINITY], &[1, 2]).unwrap(),
                dtype,
                &stream,
            )
            .unwrap();
            let sinks =
                ops::astype(&Array::from_f32_slice(&[0.], &[1]).unwrap(), dtype, &stream).unwrap();
            let mut options = NativeAttentionOptions::new(1.);
            options.mask = NativeAttentionMask::Array(&bias);
            options.sinks = Some(&sinks);
            let output =
                attention::scaled_dot_product_attention(&q, &k, &v, options, &stream).unwrap();
            drop((q, k, v, bias, sinks));
            assert_eq!(
                ops::to_vec_f32(
                    &ops::astype(&output, DType::Float32, &stream).unwrap(),
                    &stream
                )
                .unwrap(),
                [1., 1.]
            );
        }
    }
}

#[test]
fn invalid_inputs_return_errors_and_next_call_recovers() {
    let stream = make_stream(DeviceType::Cpu);
    let q = Array::from_f32_slice(&[0., 0.], &[1, 1, 2, 1]).unwrap();
    let bad = Array::from_f32_slice(&[0., 0.], &[2]).unwrap();
    let options = NativeAttentionOptions::new(1.);
    assert!(attention::scaled_dot_product_attention(&bad, &q, &q, options, &stream).is_err());
    let wrong_batch = Array::from_f32_slice(&[0.; 4], &[2, 1, 2, 1]).unwrap();
    assert!(
        attention::scaled_dot_product_attention(&q, &wrong_batch, &wrong_batch, options, &stream)
            .is_err()
    );
    assert!(attention::native_error_message().contains("mismatching batch"));
    let mut overflow = options;
    overflow.window_size = NonZeroU32::new(u32::MAX);
    assert!(attention::scaled_dot_product_attention(&q, &q, &q, overflow, &stream).is_err());
    let output = attention::scaled_dot_product_attention(&q, &q, &q, options, &stream).unwrap();
    assert!(attention::native_error_message().is_empty());
    assert_eq!(ops::to_vec_f32(&output, &stream).unwrap(), [0., 0.]);
}

#[test]
fn nonfinite_scales_match_independent_mlx0325_behavior() {
    // Pinned Python MLX 0.32.5 accepts these scales on CPU and Metal and
    // produces NaNs for zero Q/K/V. Legacy F32 GQA keeps its finite-only
    // contract; this test exercises the general native entry point.
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let stream = Stream::new(&device).unwrap();
        let q = Array::from_f32_slice(&[0., 0.], &[1, 1, 2, 1]).unwrap();
        for scale in [f32::NAN, f32::INFINITY] {
            let output = attention::scaled_dot_product_attention(
                &q,
                &q,
                &q,
                NativeAttentionOptions::new(scale),
                &stream,
            )
            .unwrap();
            assert_eq!(output.shape(), [1, 1, 2, 1]);
            assert!(
                ops::to_vec_f32(&output, &stream)
                    .unwrap()
                    .iter()
                    .all(|v| v.is_nan())
            );
        }
    }
}

#[test]
fn native_error_storage_is_thread_local() {
    let stream = make_stream(DeviceType::Cpu);
    let q = Array::from_f32_slice(&[0., 0.], &[1, 1, 2, 1]).unwrap();
    let wrong_batch = Array::from_f32_slice(&[0.; 4], &[2, 1, 2, 1]).unwrap();
    assert!(
        attention::scaled_dot_product_attention(
            &q,
            &wrong_batch,
            &wrong_batch,
            NativeAttentionOptions::new(1.),
            &stream
        )
        .is_err()
    );
    let original = attention::native_error_message();
    std::thread::spawn(|| {
        assert!(attention::native_error_message().is_empty());
        let stream = make_stream(DeviceType::Cpu);
        let q = Array::from_f32_slice(&[0., 0.], &[1, 1, 2, 1]).unwrap();
        attention::scaled_dot_product_attention(
            &q,
            &q,
            &q,
            NativeAttentionOptions::new(1.),
            &stream,
        )
        .unwrap();
        assert!(attention::native_error_message().is_empty());
    })
    .join()
    .unwrap();
    assert_eq!(attention::native_error_message(), original);
}
