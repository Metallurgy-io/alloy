use mlx_ffi::{Array, Device, DeviceType, Stream, execution::ExecutionContext, ops};

#[test]
fn defaults_are_observed_without_mutation() {
    let before = Device::get_default().unwrap();
    let context = ExecutionContext::mlx_default().unwrap();
    assert_eq!(before.kind(), context.device().unwrap().kind());
    assert_eq!(before.index(), context.device().unwrap().index());
    assert_eq!(before.kind(), Device::get_default().unwrap().kind());
}

#[test]
fn inspection_reports_linked_version_and_resolved_stream_without_changing_defaults() {
    let before = Device::get_default().unwrap();
    let cpu = Device::new(DeviceType::Cpu, 0).unwrap();
    let context = ExecutionContext::for_device(&cpu).unwrap();
    let info = context.inspect().unwrap();
    assert_eq!(info.mlx_version, "0.32.5");
    assert_eq!(
        info.macos_deployment_target.as_deref(),
        option_env!("ALLOY_MLX_MACOS_DEPLOYMENT_TARGET")
    );
    let bytes = Array::from_u8_slice(&[56], &[1]).unwrap();
    let double = ops::fp8::from_fp8(&bytes, mlx_ffi::DType::Float64, context.stream()).unwrap();
    assert_eq!(double.eval().is_ok(), info.cpu_fp8_f64_compiled);
    assert_eq!(info.device_kind, DeviceType::Cpu);
    assert_eq!(info.device_index, 0);
    assert!(info.stream_index >= 0);
    assert!(info.cpu_available);
    assert_eq!(info.distributed.len(), 4);
    assert_eq!(before.kind(), Device::get_default().unwrap().kind());
    assert_eq!(before.index(), Device::get_default().unwrap().index());
    eprintln!("resolved execution capabilities: {info:?}");
}

#[test]
fn unavailable_explicit_device_returns_typed_error_without_fallback() {
    let before = Device::get_default().unwrap();
    for index in [-1, i32::MAX] {
        let unavailable = Device::new(DeviceType::Cpu, index).unwrap();
        assert!(matches!(ExecutionContext::for_device(&unavailable),
            Err(mlx_ffi::Error::UnavailableDevice { kind: DeviceType::Cpu, index: actual }) if actual == index));
    }
    assert_eq!(before.kind(), Device::get_default().unwrap().kind());
    assert_eq!(before.index(), Device::get_default().unwrap().index());
}

#[test]
fn array_native_selection_keeps_scalar_results_and_explicit_keys() {
    let cpu = Device::new(DeviceType::Cpu, 0).unwrap();
    let context = ExecutionContext::from_stream(Stream::new(&cpu).unwrap());
    let logits = Array::from_f32_slice(&[-100., 100., -100.], &[3]).unwrap();
    let key = ops::sampling_key(42).unwrap();
    let greedy = ops::greedy_token(&logits, context.stream()).unwrap();
    let sampled = ops::categorical_token(&logits, &key, context.stream()).unwrap();
    context
        .evaluate(&[greedy.clone(), sampled.clone()])
        .unwrap();
    assert_eq!(greedy.ndim(), 0);
    assert_eq!(sampled.ndim(), 0);
    // Scalar observation only; no vocabulary readback.
    assert_eq!(greedy.data_u32().unwrap(), [1]);
    assert_eq!(sampled.data_u32().unwrap(), [1]);
}

#[test]
fn async_roots_survive_input_handles_and_cross_stream_dependencies() {
    let cpu = Device::new(DeviceType::Cpu, 0).unwrap();
    let producer = ExecutionContext::from_stream(Stream::new(&cpu).unwrap());
    let consumer = ExecutionContext::from_stream(Stream::new(&cpu).unwrap());
    let input = Array::from_f32_slice(&[2., 3.], &[2]).unwrap();
    let intermediate = ops::multiply(&input, &input, producer.stream()).unwrap();
    let output = ops::multiply(&intermediate, &input, consumer.stream()).unwrap();
    let pending = consumer
        .evaluate_async(std::slice::from_ref(&output))
        .unwrap();
    drop(input);
    drop(intermediate);
    pending.wait().unwrap();
    assert_eq!(
        ops::to_vec_f32(&output, consumer.stream()).unwrap(),
        [8., 27.]
    );
}

#[test]
fn dropping_async_guard_drains_cross_stream_outputs_without_implicit_observation_eval() {
    let cpu = Device::new(DeviceType::Cpu, 0).unwrap();
    let producer = ExecutionContext::for_device(&cpu).unwrap();
    for backend in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(backend, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let consumer = ExecutionContext::for_device(&device).unwrap();
        let input = Array::from_f32_slice(&[2., 3.], &[2]).unwrap();
        let intermediate = ops::multiply(&input, &input, producer.stream()).unwrap();
        let output = ops::multiply(&intermediate, &input, consumer.stream()).unwrap();
        let pending = consumer
            .evaluate_async(std::slice::from_ref(&output))
            .unwrap();
        drop(input);
        drop(intermediate);
        drop(pending);
        // This borrowed access rejects a lazy array instead of evaluating it.
        assert_eq!(output.data_f32().unwrap(), [8., 27.]);
    }
}
