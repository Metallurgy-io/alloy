use mlx_ffi::{
    Array, DType, Device, DeviceType,
    ops::{self, indexing, native},
};

fn dtype(value: &str) -> DType {
    match value {
        "float32" => DType::Float32,
        "float16" => DType::Float16,
        "bfloat16" => DType::BFloat16,
        "int32" => DType::Int32,
        "uint32" => DType::Uint32,
        "bool" | "bool_" => DType::Bool,
        other => panic!("{other}"),
    }
}
fn shape(value: &str) -> Vec<i32> {
    if matches!(value, "-" | "empty") {
        vec![]
    } else {
        value.split(',').map(|v| v.parse().unwrap()).collect()
    }
}
fn values(value: &str) -> Vec<f32> {
    if value == "-" {
        vec![]
    } else {
        value.split(',').map(|v| v.parse().unwrap()).collect()
    }
}

#[test]
fn shape_and_softmax_match_independent_mlx0325_contracts() {
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let stream = mlx_ffi::Stream::new(&device).unwrap();
        let mut count = 0;
        for line in include_str!("fixtures/mlx0325-shape-softmax.tsv")
            .lines()
            .filter(|line| !line.starts_with('#') && !line.is_empty())
        {
            let f: Vec<_> = line.split('\t').collect();
            assert_eq!(f.len(), 9);
            let input = Array::from_f32_slice(&values(f[3]), &shape(f[2])).unwrap();
            let input = ops::astype(&input, dtype(f[1]), &stream).unwrap();
            let axes = if matches!(f[4], "all" | "none") {
                None
            } else {
                Some(shape(f[4]))
            };
            let result = match f[0] {
                "transpose" => indexing::transpose(&input, axes.as_deref(), &stream),
                "concatenate" => indexing::concatenate(
                    &[input.clone(), input.clone()],
                    f[4].parse().unwrap(),
                    &stream,
                ),
                "concatenate_one" => indexing::concatenate(
                    std::slice::from_ref(&input),
                    f[4].parse().unwrap(),
                    &stream,
                ),
                "softmax" => native::softmax(&input, axes.as_deref(), f[5] == "1", &stream),
                name => panic!("{name}"),
            };
            if f[6] == "ERROR" {
                assert!(result.is_err(), "expected native error: {line}");
                let diagnostic = mlx_ffi::attention::native_error_message();
                assert!(
                    diagnostic == f[8]
                        || diagnostic
                            .strip_prefix(f[8])
                            .is_some_and(|suffix| suffix.starts_with(" at ")),
                    "{kind:?}: {diagnostic}; {line}"
                );
            } else {
                let result = result.unwrap_or_else(|error| panic!("{kind:?}: {error}; {line}"));
                assert_eq!(result.dtype(), dtype(f[6]), "{kind:?}: {line}");
                assert_eq!(
                    result.shape(),
                    shape(f[7])
                        .into_iter()
                        .map(|n| n as usize)
                        .collect::<Vec<_>>()
                );
                let actual = ops::astype(&result, DType::Float32, &stream).unwrap();
                let actual = ops::to_vec_f32(&actual, &stream).unwrap();
                let expected = values(f[8]);
                assert_eq!(actual.len(), expected.len());
                let (atol, rtol) = match result.dtype() {
                    DType::Float32 => (1e-6, 1e-5),
                    DType::Float16 => (1e-3, 1e-3),
                    DType::BFloat16 => (1e-2, 1e-2),
                    _ => (0., 0.),
                };
                for (a, e) in actual.iter().zip(expected) {
                    assert!(
                        (a - e).abs() <= atol + rtol * e.abs(),
                        "{kind:?}: actual={a} expected={e}; {line}"
                    );
                }
            }
            count += 1;
        }
        assert_eq!(count, 186);
    }
}

#[test]
fn softmax_refuses_axes_before_native_unchecked_fast_path_shape_lookup() {
    let context = mlx_ffi::execution::ExecutionContext::mlx_default().unwrap();
    let input = Array::from_f32_slice(&[1.; 6], &[2, 3]).unwrap();
    for axes in [
        &[-3, -1][..],
        &[2, -1][..],
        &[i32::MIN, -1][..],
        &[0, 2][..],
    ] {
        assert!(matches!(
            native::softmax(&input, Some(axes), true, context.stream()),
            Err(ops::OperationError::InvalidInput(
                "softmax axis is out of bounds"
            ))
        ));
    }
}
