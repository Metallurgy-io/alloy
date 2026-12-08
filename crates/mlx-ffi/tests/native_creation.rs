use mlx_ffi::{
    Array, DType, Device, DeviceType, Stream,
    ops::{self, creation},
};

fn dims(text: &str) -> Vec<i32> {
    if text == "-" {
        vec![]
    } else {
        text.split(',').map(|n| n.parse().unwrap()).collect()
    }
}
fn dtype(text: &str) -> DType {
    match text {
        "float32" => DType::Float32,
        "float16" => DType::Float16,
        "bfloat16" => DType::BFloat16,
        "int32" => DType::Int32,
        "uint32" => DType::Uint32,
        "bool" | "bool_" => DType::Bool,
        other => panic!("{other}"),
    }
}

#[test]
fn creation_matches_independent_native_contracts_on_cpu_and_metal() {
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let stream = Stream::new(&device).unwrap();
        let input = ops::astype(
            &Array::from_f32_slice(&[0., 1., 2., 3., 4., 5.], &[2, 3]).unwrap(),
            DType::Float16,
            &stream,
        )
        .unwrap();
        let values = Array::from_f32_slice(&[1., 2., 3.], &[3]).unwrap();
        let mut count = 0;
        for line in include_str!("fixtures/mlx0325-creation.tsv")
            .lines()
            .filter(|s| !s.starts_with('#') && !s.is_empty())
        {
            let f: Vec<_> = line.split('\t').collect();
            let dt = dtype(f[1]);
            let result = match f[0] {
                "zeros" => creation::zeros(&dims(f[2]), dt, &stream),
                "ones" => creation::ones(&dims(f[2]), dt, &stream),
                "full" => creation::full(&dims(f[2]), &values, dt, &stream),
                "full_like" => creation::full_like(&input, &values, dt, &stream),
                "zeros_like" => {
                    creation::zeros_like(&input, (f[2] != "preserve").then_some(dt), &stream)
                }
                "ones_like" => {
                    creation::ones_like(&input, (f[2] != "preserve").then_some(dt), &stream)
                }
                "arange" => {
                    let a: Vec<f64> = f[2].split(',').map(|v| v.parse().unwrap()).collect();
                    creation::arange(a[0], a[1], a[2], dt, &stream)
                }
                "linspace" => {
                    let a: Vec<_> = f[2].split(',').collect();
                    creation::linspace(
                        a[0].parse().unwrap(),
                        a[1].parse().unwrap(),
                        a[2].parse().unwrap(),
                        a[3] == "1",
                        dt,
                        &stream,
                    )
                }
                "eye" => {
                    let a = dims(f[2]);
                    creation::eye(a[0], a[1], a[2], dt, &stream)
                }
                "identity" => creation::identity(f[2].parse().unwrap(), dt, &stream),
                other => panic!("{other}"),
            }
            .and_then(|a| {
                a.eval()?;
                Ok(a)
            });
            if f[3] == "ERROR" {
                assert!(result.is_err(), "{kind:?}: expected error: {line}");
            } else {
                let result = result.unwrap_or_else(|e| {
                    panic!(
                        "{kind:?}: {e};{};{line}",
                        mlx_ffi::attention::native_error_message()
                    )
                });
                assert_eq!(result.dtype(), dtype(f[3]), "{line}");
                assert_eq!(
                    result.shape(),
                    dims(f[4]).iter().map(|&v| v as usize).collect::<Vec<_>>(),
                    "{line}"
                );
                let result = ops::astype(&result, DType::Float32, &stream).unwrap();
                let values = ops::to_vec_f32(&result, &stream).unwrap();
                let expected: Vec<f32> = if f[5] == "-" {
                    vec![]
                } else {
                    f[5].split(',').map(|v| v.parse().unwrap()).collect()
                };
                assert_eq!(values.len(), expected.len());
                for (actual, expected) in values.iter().zip(expected) {
                    assert!(
                        (actual - expected).abs() <= 1e-6 + expected.abs() * 1e-6,
                        "{kind:?}:{actual} vs {expected};{line}"
                    );
                }
            }
            count += 1;
        }
        assert_eq!(count, 246);
    }
}

#[test]
fn creation_rejects_unsafe_native_integer_boundaries() {
    let device = Device::new(DeviceType::Cpu, 0).unwrap();
    let stream = Stream::new(&device).unwrap();
    assert!(creation::eye(2, 2, i32::MIN, DType::Float32, &stream).is_err());
    assert!(creation::arange(1e300, -1e300, 1e-100, DType::Float32, &stream).is_err());
    assert_eq!(
        creation::identity(2, DType::Float32, &stream)
            .unwrap()
            .shape(),
        [2, 2]
    );
}

#[test]
fn native_full_broadcasts_values_with_explicit_dtype_and_recovers_from_error() {
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let stream = Stream::new(&device).unwrap();
        let values = Array::from_f32_slice(&[1., 2., 3.], &[1, 3]).unwrap();
        let result = creation::full(&[2, 3], &values, DType::BFloat16, &stream).unwrap();
        assert_eq!(result.dtype(), DType::BFloat16);
        assert_eq!(result.shape(), [2, 3]);
        let result = ops::astype(&result, DType::Float32, &stream).unwrap();
        assert_eq!(
            ops::to_vec_f32(&result, &stream).unwrap(),
            [1., 2., 3., 1., 2., 3.]
        );
        assert!(creation::full(&[2, 2], &values, DType::Float32, &stream).is_err());
        assert_eq!(
            creation::full(&[0, 3], &values, DType::Float32, &stream)
                .unwrap()
                .size(),
            0
        );
    }
}
