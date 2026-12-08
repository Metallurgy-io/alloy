use mlx_ffi::{
    Array, Device, DeviceType, Stream,
    ops::{self, indexing},
};
use std::rc::Rc;

fn shape(text: &str) -> Vec<i32> {
    if text == "-" {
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
        other => panic!("{other}"),
    }
}

#[test]
fn compiled_native_scans_retrace_shapes_and_preserve_owned_callbacks() {
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let stream = Rc::new(Stream::new(&device).unwrap());
        for operation in 0..4 {
            let captured = Rc::clone(&stream);
            let source = mlx_ffi::Closure::wrap_fn(move |inputs| {
                let x = &inputs[0];
                let y = match operation {
                    0 => indexing::cumsum(x, Some(-1), true, false, None, &captured),
                    1 => indexing::cumprod(x, Some(-1), true, false, None, &captured),
                    2 => indexing::cummin(x, Some(-1), true, false, &captured),
                    _ => indexing::cummax(x, Some(-1), true, false, &captured),
                }
                .unwrap();
                vec![y]
            })
            .unwrap();
            let compiled = source.compile(false).unwrap();
            drop(source);
            for dimensions in [[2, 3], [1, 3], [2, 3]] {
                let values: Vec<f32> = (0..dimensions[0] * dimensions[1])
                    .map(|v| (v % 4) as f32)
                    .collect();
                let input = Array::from_f32_slice(&values, &dimensions).unwrap();
                let expected = match operation {
                    0 => indexing::cumsum(&input, Some(-1), true, false, None, &stream),
                    1 => indexing::cumprod(&input, Some(-1), true, false, None, &stream),
                    2 => indexing::cummin(&input, Some(-1), true, false, &stream),
                    _ => indexing::cummax(&input, Some(-1), true, false, &stream),
                }
                .unwrap();
                let arguments = mlx_ffi::VectorArray::from_arrays(&[input]).unwrap();
                let actual = compiled.apply(&arguments).unwrap().get(0).unwrap();
                drop(arguments);
                assert_eq!(actual.shape(), expected.shape());
                assert_eq!(
                    ops::to_vec_f32(&actual, &stream).unwrap(),
                    ops::to_vec_f32(&expected, &stream).unwrap()
                );
            }
        }
    }
}

#[test]
fn scans_match_independent_native_values_dtypes_errors_and_derivatives() {
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let stream = Rc::new(Stream::new(&device).unwrap());
        let mut count = 0;
        for line in include_str!("fixtures/mlx0325-scans.tsv")
            .lines()
            .filter(|s| !s.starts_with('#') && !s.is_empty())
        {
            let f: Vec<_> = line.split('\t').collect();
            let input = Array::from_f32_slice(&numbers(f[3]), &shape(f[2])).unwrap();
            let input = ops::astype(&input, dtype(f[1]), &stream).unwrap();
            let axis = if matches!(f[4], "none" | "pipeline") {
                None
            } else {
                Some(f[4].parse().unwrap())
            };
            let reverse = f[5] == "1";
            let inclusive = f[6] == "1";
            let cast = (f[7] != "none").then(|| dtype(f[7]));
            let one = |r: ops::OperationResult<Array>| r.map(|a| vec![a]);
            let result = match f[0] {
                "cumsum" => one(indexing::cumsum(
                    &input, axis, reverse, inclusive, cast, &stream,
                )),
                "cumprod" => one(indexing::cumprod(
                    &input, axis, reverse, inclusive, cast, &stream,
                )),
                "cummax" => one(indexing::cummax(&input, axis, reverse, inclusive, &stream)),
                "cummin" => one(indexing::cummin(&input, axis, reverse, inclusive, &stream)),
                "jvp" | "vjp" | "jvp_sum" | "vjp_sum" | "jvp_min" | "vjp_min" | "jvp_max"
                | "vjp_max" => {
                    let captured = Rc::clone(&stream);
                    let sum_only = f[0].ends_with("_sum");
                    let min_only = f[0].ends_with("_min");
                    let max_only = f[0].ends_with("_max");
                    let function = mlx_ffi::Closure::wrap_fn(move |inputs| {
                        let value = if min_only {
                            indexing::cummin(&inputs[0], Some(-1), true, false, &captured).unwrap()
                        } else if max_only {
                            indexing::cummax(&inputs[0], Some(-1), true, false, &captured).unwrap()
                        } else if sum_only {
                            indexing::cumsum(&inputs[0], Some(-1), true, false, None, &captured)
                                .unwrap()
                        } else {
                            let product = indexing::cumprod(
                                &inputs[0],
                                Some(-1),
                                true,
                                false,
                                None,
                                &captured,
                            )
                            .unwrap();
                            indexing::cumsum(&product, Some(0), false, true, None, &captured)
                                .unwrap()
                        };
                        vec![value]
                    })
                    .unwrap();
                    let vector = ops::creation::ones_like(&input, None, &stream).unwrap();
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
                assert!(result.is_err(), "{kind:?}:expected error:{line}");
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
                    let a = ops::astype(a, mlx_ffi::DType::Float32, &stream).unwrap();
                    let actual = ops::to_vec_f32(&a, &stream).unwrap();
                    let expected = numbers(e[2]);
                    assert_eq!(actual.len(), expected.len());
                    for (actual, expected) in actual.iter().zip(expected) {
                        assert!(
                            *actual == expected
                                || (actual.is_nan() && expected.is_nan())
                                || (actual.is_finite()
                                    && expected.is_finite()
                                    && (actual - expected).abs() <= 1e-5 + expected.abs() * 1e-5),
                            "{kind:?}:{actual} vs {expected};{line}"
                        );
                    }
                }
            }
            count += 1;
        }
        assert_eq!(count, 1744);
    }
}

#[test]
fn native_product_scan_preserves_axis_reverse_exclusive_and_error_recovery() {
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let stream = Stream::new(&device).unwrap();
        let input = Array::from_f32_slice(&[2., 3., 4., 5., 6., 7.], &[2, 3]).unwrap();
        assert!(indexing::cumprod(&input, Some(99), false, true, None, &stream).is_err());
        let output = indexing::cumprod(&input, Some(-1), true, false, None, &stream).unwrap();
        assert_eq!(
            ops::to_vec_f32(&output, &stream).unwrap(),
            [12., 4., 1., 42., 7., 1.]
        );
        let output = indexing::cumprod(&input, None, false, true, None, &stream).unwrap();
        assert_eq!(output.shape(), [6]);
        assert_eq!(
            ops::to_vec_f32(&output, &stream).unwrap(),
            [2., 6., 24., 120., 720., 5040.]
        );
    }
}
