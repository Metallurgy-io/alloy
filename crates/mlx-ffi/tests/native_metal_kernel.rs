use mlx_ffi::{
    Array, DType, Device, DeviceType, Stream,
    memory::{self, MemoryError},
    metal_kernel::{MetalKernel, MetalKernelConfig, MetalKernelOptions},
};

#[test]
fn threadgroup_product_is_rejected_before_native_launch() {
    let mut config = MetalKernelConfig::new().unwrap();
    for dimensions in [
        (65_536, 65_536, 1),
        (1, 65_536, 65_536),
        (i32::MAX as usize, 2, 1),
    ] {
        assert!(
            config
                .set_thread_group(dimensions.0, dimensions.1, dimensions.2)
                .is_err(),
            "threadgroup product must fit the native signed integer"
        );
    }
    config.set_thread_group(4, 1, 1).unwrap();
}

#[test]
fn custom_metal_kernel_rejects_missing_launch_geometry() {
    let gpu = Device::new(DeviceType::Gpu, 0).unwrap();
    if !gpu.is_available().unwrap() {
        return;
    }
    let stream = Stream::new(&gpu).unwrap();
    let kernel = MetalKernel::new(
        "alloy_geometry_validation",
        &["a"],
        &["out"],
        "out[0] = a[0];",
        MetalKernelOptions::default(),
    )
    .unwrap();
    let a = Array::from_f32_slice(&[3.0], &[1]).unwrap();
    let mut config = MetalKernelConfig::new().unwrap();
    config.add_output_arg(&[1], DType::Float32).unwrap();
    // SAFETY: incomplete geometry is rejected before any graph is returned.
    assert!(unsafe { kernel.apply(&[&a], &config, &stream) }.is_err());
    config.set_grid(1, 1, 1).unwrap();
    // SAFETY: incomplete geometry is rejected before any graph is returned.
    assert!(unsafe { kernel.apply(&[&a], &config, &stream) }.is_err());
    config.set_thread_group(1, 1, 1).unwrap();
    // SAFETY: one thread reads one F32 input and initializes one F32 output.
    let outputs = unsafe { kernel.apply(&[&a], &config, &stream) }.unwrap();
    outputs[0].eval().unwrap();
    assert_eq!(outputs[0].data_f32().unwrap(), &[3.0]);

    let mut config = MetalKernelConfig::new().unwrap();
    config.add_output_arg(&[1], DType::Float32).unwrap();
    config.set_thread_group(1, 1, 1).unwrap();
    // SAFETY: incomplete geometry is rejected before any graph is returned.
    assert!(unsafe { kernel.apply(&[&a], &config, &stream) }.is_err());
    config.set_grid(1, 1, 1).unwrap();
    // Invalid updates must not replace an already valid launch configuration.
    assert!(config.set_thread_group(65_536, 65_536, 1).is_err());
    // SAFETY: the rejected update preserves the valid one-thread F32 copy.
    let outputs = unsafe { kernel.apply(&[&a], &config, &stream) }.unwrap();
    outputs[0].eval().unwrap();
    assert_eq!(outputs[0].data_f32().unwrap(), &[3.0]);
}

#[test]
fn custom_metal_kernel_executes_and_validates_inputs() {
    let gpu = Device::new(DeviceType::Gpu, 0).expect("GPU device handle");
    if !gpu.is_available().expect("query GPU availability") {
        return;
    }
    let stream = Stream::new(&gpu).expect("GPU stream");
    let kernel = MetalKernel::new(
        "alloy_test_axpy",
        &["a", "b"],
        &["out"],
        "
        uint elem = thread_position_in_grid.x;
        if (elem < N) {
            T scale = USE_SCALE ? T(2) : T(1);
            out[elem] = a[elem] * scale + b[elem];
        }
        ",
        MetalKernelOptions::default(),
    )
    .expect("construct MetalKernel");

    let a = Array::from_f32_slice(&[1.0, 2.0, 3.0, 4.0], &[4]).expect("a");
    let b = Array::from_f32_slice(&[10.0, 20.0, 30.0, 40.0], &[4]).expect("b");

    let mut config = MetalKernelConfig::new().expect("MetalKernelConfig");
    config
        .add_output_arg(&[4], DType::Float32)
        .expect("output arg");
    config.set_grid(4, 1, 1).expect("set grid");
    config.set_thread_group(4, 1, 1).expect("set threadgroup");
    config
        .add_template_arg_dtype("T", DType::Float32)
        .expect("template dtype");
    config.add_template_arg_int("N", 4).expect("template int");
    config
        .add_template_arg_bool("USE_SCALE", true)
        .expect("template bool");
    config.set_init_value(0.0).expect("init value");
    config.set_verbose(false).expect("verbose");

    // SAFETY: four threads read the four-element F32 inputs and initialize
    // all four F32 outputs without writing inputs or accessing other storage.
    let outputs = unsafe { kernel.apply(&[&a, &b], &config, &stream) }.expect("apply MetalKernel");
    assert_eq!(outputs.len(), 1);
    outputs[0].eval().expect("eval output");
    assert_eq!(outputs[0].shape(), vec![4]);
    assert_eq!(outputs[0].dtype(), DType::Float32);
    assert_eq!(
        outputs[0].data_f32().expect("read output"),
        vec![12.0, 24.0, 36.0, 48.0]
    );

    // Mismatched input arity must fail cleanly without panicking.
    // SAFETY: the input-arity guard rejects this call before returning a graph.
    assert!(unsafe { kernel.apply(&[&a], &config, &stream) }.is_err());

    // Invalid empty name or NUL byte must fail cleanly.
    assert!(
        MetalKernel::new(
            "",
            &["a"],
            &["out"],
            "out[0] = a[0];",
            MetalKernelOptions::default()
        )
        .is_err()
    );
    assert!(
        MetalKernel::new(
            "bad\0name",
            &["a"],
            &["out"],
            "out[0] = a[0];",
            MetalKernelOptions::default()
        )
        .is_err()
    );
}

#[test]
fn metal_capture_validates_paths_and_reports_native_status() {
    assert!(matches!(
        memory::start_metal_capture(std::path::Path::new("")),
        Err(MemoryError::InvalidInput(_))
    ));
    let capture_path = std::env::temp_dir().join("alloy_metal_capture_test.gputrace");
    if !cfg!(target_os = "macos") {
        // Pinned MLX's no-Metal backend implements capture as a no-op.
        memory::start_metal_capture(&capture_path).expect("no-Metal capture no-op");
        memory::stop_metal_capture().expect("no-Metal stop no-op");
        return;
    }
    // Without MTL_CAPTURE_ENABLED=1, MLX returns a native error status rather than panicking.
    if std::env::var_os("MTL_CAPTURE_ENABLED").is_none() {
        let err = memory::start_metal_capture(&capture_path).expect_err("capture disabled");
        assert!(matches!(err, MemoryError::Native { .. }));
    }
}
