use mlx_ffi::{
    Array, Device, DeviceType, Stream,
    ops::{self, statistics},
};
use std::rc::Rc;

fn shape(text: &str) -> Vec<i32> {
    if matches!(text, "-" | "empty") {
        vec![]
    } else {
        text.split(',').map(|n| n.parse().unwrap()).collect()
    }
}
fn numbers(text: &str) -> Vec<f32> {
    if text == "-" {
        vec![]
    } else {
        text.split(',').map(|n| n.parse().unwrap()).collect()
    }
}
fn dtype(text: &str) -> mlx_ffi::DType {
    use mlx_ffi::DType as D;
    match text {
        "float32" => D::Float32,
        "float16" => D::Float16,
        "bfloat16" => D::BFloat16,
        "int32" => D::Int32,
        "uint32" => D::Uint32,
        "bool" | "bool_" => D::Bool,
        "complex64" => D::Complex64,
        other => panic!("{other}"),
    }
}

#[test]
fn compiled_real_and_complex_statistics_retrace_and_retain_callbacks() {
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let stream = Rc::new(Stream::new(&device).unwrap());
        let captured = Rc::clone(&stream);
        let source = mlx_ffi::Closure::wrap_fn(move |inputs| {
            vec![
                statistics::variance(&inputs[0], Some(&[-1]), true, 1, &captured).unwrap(),
                statistics::standard_deviation(&inputs[0], Some(&[-1]), true, 1, &captured)
                    .unwrap(),
            ]
        })
        .unwrap();
        let compiled = source.compile(false).unwrap();
        drop(source);
        for complex in [false, true] {
            for dimensions in [[2, 3], [1, 3], [2, 3]] {
                let real: Vec<f32> = (0..dimensions[0] * dimensions[1])
                    .map(|v| (v + 1) as f32)
                    .collect();
                let input = if complex {
                    let pairs: Vec<_> = real.iter().map(|&v| [v, 2. * v]).collect();
                    Array::from_complex64_slice(&pairs, &dimensions).unwrap()
                } else {
                    Array::from_f32_slice(&real, &dimensions).unwrap()
                };
                let expected = [
                    statistics::variance(&input, Some(&[-1]), true, 1, &stream).unwrap(),
                    statistics::standard_deviation(&input, Some(&[-1]), true, 1, &stream).unwrap(),
                ];
                let arguments = mlx_ffi::VectorArray::from_arrays(&[input]).unwrap();
                let actual = compiled.apply(&arguments).unwrap().to_arrays().unwrap();
                drop(arguments);
                assert_eq!(actual.len(), 2);
                for (a, e) in actual.iter().zip(expected) {
                    assert_eq!(a.shape(), e.shape());
                    assert_eq!(a.dtype(), e.dtype());
                    let av = ops::to_vec_f32(a, &stream).unwrap();
                    let ev = ops::to_vec_f32(&e, &stream).unwrap();
                    for (a, e) in av.iter().zip(ev) {
                        assert!((a - e).abs() <= 2e-5 + e.abs() * 2e-5);
                    }
                }
            }
        }
    }
}

#[test]
fn statistical_reductions_match_independent_native_contracts() {
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let stream = Rc::new(Stream::new(&device).unwrap());
        let mut count = 0;
        for line in include_str!("fixtures/mlx0325-statistics.tsv")
            .lines()
            .filter(|l| !l.starts_with('#') && !l.is_empty())
        {
            let f: Vec<_> = line.split('\t').collect();
            let real = numbers(f[3]);
            let imaginary = numbers(f[4]);
            let dimensions = shape(f[2]);
            let input = if f[1] == "complex64" {
                let pairs: Vec<_> = real.iter().zip(imaginary).map(|(&r, i)| [r, i]).collect();
                Array::from_complex64_slice(&pairs, &dimensions).unwrap()
            } else {
                ops::astype(
                    &Array::from_f32_slice(&real, &dimensions).unwrap(),
                    dtype(f[1]),
                    &stream,
                )
                .unwrap()
            };
            let axes = (f[5] != "all").then(|| shape(f[5]));
            let keep = f[6] == "1";
            let ddof = f[7].parse().unwrap();
            let one = |r: ops::OperationResult<Array>| r.map(|a| vec![a]);
            let result = match f[0] {
                "var" => one(statistics::variance(
                    &input,
                    axes.as_deref(),
                    keep,
                    ddof,
                    &stream,
                )),
                "std" => one(statistics::standard_deviation(
                    &input,
                    axes.as_deref(),
                    keep,
                    ddof,
                    &stream,
                )),
                "jvp_var" | "vjp_var" | "jvp_std" | "vjp_std" => {
                    let captured = Rc::clone(&stream);
                    let std = f[0].ends_with("_std");
                    let function = mlx_ffi::Closure::wrap_fn(move |inputs| {
                        vec![
                            if std {
                                statistics::standard_deviation(
                                    &inputs[0],
                                    Some(&[-1]),
                                    false,
                                    ddof,
                                    &captured,
                                )
                            } else {
                                statistics::variance(
                                    &inputs[0],
                                    Some(&[-1]),
                                    false,
                                    ddof,
                                    &captured,
                                )
                            }
                            .unwrap(),
                        ]
                    })
                    .unwrap();
                    let vector = ops::creation::ones(
                        if f[0].starts_with("jvp") {
                            &[2, 3]
                        } else {
                            &[2]
                        },
                        mlx_ffi::DType::Float32,
                        &stream,
                    )
                    .unwrap();
                    let r = if f[0].starts_with("jvp") {
                        mlx_ffi::transforms::jvp(&function, &[input], &[vector])
                    } else {
                        mlx_ffi::transforms::vjp(&function, &[input], &[vector])
                    };
                    r.map(|r| r.values.into_iter().chain(r.derivatives).collect())
                        .map_err(ops::OperationError::from)
                }
                other => panic!("{other}"),
            }
            .and_then(|arrays| {
                for a in &arrays {
                    a.eval()?;
                }
                Ok(arrays)
            });
            if f[8] == "ERROR" {
                assert!(result.is_err(), "{kind:?}:expectederror:{line}");
            } else {
                let result = result.unwrap_or_else(|e| {
                    panic!(
                        "{kind:?}:{e};{};{line}",
                        mlx_ffi::attention::native_error_message()
                    )
                });
                let expected: Vec<_> = f[8].split(';').collect();
                assert_eq!(result.len(), expected.len());
                for (a, e) in result.iter().zip(expected) {
                    let e: Vec<_> = e.split(':').collect();
                    assert_eq!(a.dtype(), dtype(e[0]), "{line}");
                    assert_eq!(
                        a.shape(),
                        shape(e[1]).iter().map(|&n| n as usize).collect::<Vec<_>>(),
                        "{line}"
                    );
                    let (atol, rtol) = match a.dtype() {
                        mlx_ffi::DType::BFloat16 => (0.02, 0.01),
                        mlx_ffi::DType::Float16 => (0.002, 0.002),
                        _ => (2e-5, 2e-5),
                    };
                    let a = ops::astype(a, mlx_ffi::DType::Float32, &stream).unwrap();
                    let values = ops::to_vec_f32(&a, &stream).unwrap();
                    let expected = numbers(e[2]);
                    assert_eq!(values.len(), expected.len());
                    for (actual, expected) in values.iter().zip(expected) {
                        assert!(
                            *actual == expected
                                || (actual.is_nan() && expected.is_nan())
                                || (actual.is_finite()
                                    && expected.is_finite()
                                    && (actual - expected).abs() <= atol + expected.abs() * rtol),
                            "{kind:?}:{actual} vs {expected};{line}"
                        );
                    }
                }
            }
            count += 1;
        }
        assert_eq!(count, 2360);
    }
}

#[test]
fn copied_complex_values_use_native_real_variance() {
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let stream = Stream::new(&device).unwrap();
        let x = {
            let source = vec![[1., 2.], [3., 6.]];
            Array::from_complex64_slice(&source, &[2]).unwrap()
        };
        let real = ops::native::Unary::Real.apply(&x, &stream).unwrap();
        let imag = ops::native::Unary::Imag.apply(&x, &stream).unwrap();
        assert_eq!(ops::to_vec_f32(&real, &stream).unwrap(), [1., 3.]);
        assert_eq!(ops::to_vec_f32(&imag, &stream).unwrap(), [2., 6.]);
        let y = statistics::variance(&x, None, false, 0, &stream).unwrap();
        assert_eq!(y.dtype(), mlx_ffi::DType::Float32);
        assert_eq!(ops::to_vec_f32(&y, &stream).unwrap(), [5.]);
        assert!(Array::from_complex64_slice(&[[1., 2.]], &[2]).is_err());
    }
}

#[test]
fn variance_preserves_native_degrees_of_freedom_and_axis_errors() {
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let stream = Stream::new(&device).unwrap();
        let x = Array::from_f32_slice(&[1., 3.], &[2]).unwrap();
        assert!(statistics::variance(&x, Some(&[99]), false, 0, &stream).is_err());
        let y = statistics::variance(&x, None, false, 1, &stream).unwrap();
        assert_eq!(ops::to_vec_f32(&y, &stream).unwrap(), [2.]);
        let y = statistics::variance(&x, None, true, -2, &stream).unwrap();
        assert_eq!(y.shape(), [1]);
        assert_eq!(ops::to_vec_f32(&y, &stream).unwrap(), [0.5]);
    }
}
