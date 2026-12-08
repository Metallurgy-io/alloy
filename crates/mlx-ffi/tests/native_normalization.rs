use mlx_ffi::{
    Array, DType, Device, DeviceType, Stream,
    ops::{self, normalization},
};
use std::rc::Rc;

fn shape(text: &str) -> Vec<i32> {
    if text == "-" {
        vec![]
    } else {
        text.split(',').map(|v| v.parse().unwrap()).collect()
    }
}
fn numbers(text: &str) -> Vec<f32> {
    if text == "-" {
        vec![]
    } else {
        text.split(',').map(|v| v.parse().unwrap()).collect()
    }
}
fn dtype(text: &str) -> DType {
    match text {
        "float32" => DType::Float32,
        "float16" => DType::Float16,
        "bfloat16" => DType::BFloat16,
        "int32" => DType::Int32,
        "uint32" => DType::Uint32,
        "bool_" | "bool" => DType::Bool,
        "complex64" => DType::Complex64,
        _ => panic!("unknown dtype {text}"),
    }
}
fn input(text: &str, stream: &Stream) -> Array {
    let fields: Vec<_> = text.split(':').collect();
    let values = numbers(fields[2]);
    let dimensions = shape(fields[1]);
    let array = if fields[0] == "complex64" {
        Array::from_complex64_slice(
            &values.iter().map(|&v| [v, 0.5]).collect::<Vec<_>>(),
            &dimensions,
        )
        .unwrap()
    } else {
        ops::astype(
            &Array::from_f32_slice(&values, &dimensions).unwrap(),
            dtype(fields[0]),
            stream,
        )
        .unwrap()
    };
    if fields[3] == "transpose" {
        ops::indexing::transpose(&array, None, stream).unwrap()
    } else {
        array
    }
}

#[test]
fn normalization_matches_independent_dtype_backend_and_transform_contracts() {
    for (backend, kind) in [("Cpu", DeviceType::Cpu), ("Gpu", DeviceType::Gpu)] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let stream = Rc::new(Stream::new(&device).unwrap());
        let mut count = 0;
        for line in include_str!("fixtures/mlx0325-normalization.tsv")
            .lines()
            .filter(|line| !line.starts_with('#') && !line.is_empty())
        {
            let f: Vec<_> = line.split('\t').collect();
            if f[0] != backend {
                continue;
            }
            let x = input(f[3], &stream);
            let weight = (f[4] != "-").then(|| input(f[4], &stream));
            let bias = (f[5] != "-").then(|| input(f[5], &stream));
            let epsilon = f[6].parse::<f32>().unwrap();
            let rms = f[2] == "rms";
            let result: ops::OperationResult<Vec<Array>> = if f[1] == "eval" {
                (if rms {
                    normalization::rms_norm(&x, weight.as_ref(), epsilon, &stream)
                } else {
                    normalization::layer_norm(&x, weight.as_ref(), bias.as_ref(), epsilon, &stream)
                })
                .map(|a| vec![a])
            } else {
                let captured = Rc::clone(&stream);
                let function = mlx_ffi::Closure::wrap_fn(move |inputs| {
                    vec![
                        (if rms {
                            normalization::rms_norm(&inputs[0], weight.as_ref(), epsilon, &captured)
                        } else {
                            normalization::layer_norm(
                                &inputs[0],
                                weight.as_ref(),
                                bias.as_ref(),
                                epsilon,
                                &captured,
                            )
                        })
                        .unwrap(),
                    ]
                })
                .unwrap();
                let tangent = ops::creation::ones(
                    &shape(f[3].split(':').nth(1).unwrap()),
                    DType::Float32,
                    &stream,
                )
                .unwrap();
                let derivative = if f[1] == "jvp" {
                    mlx_ffi::transforms::jvp(&function, &[x], &[tangent])
                } else {
                    mlx_ffi::transforms::vjp(&function, &[x], &[tangent])
                };
                derivative
                    .map(|r| r.values.into_iter().chain(r.derivatives).collect())
                    .map_err(ops::OperationError::from)
            };
            let result = result.and_then(|arrays| {
                for array in &arrays {
                    array.eval()?;
                }
                Ok(arrays)
            });
            if f[7] == "ERROR" {
                assert!(result.is_err(), "expected native refusal: {line}");
            } else {
                let result = result.unwrap_or_else(|error| {
                    panic!(
                        "{error}: {}: {line}",
                        mlx_ffi::attention::native_error_message()
                    )
                });
                let expected: Vec<_> = f[7].split(';').collect();
                assert_eq!(result.len(), expected.len(), "{line}");
                for (actual, expected) in result.iter().zip(expected) {
                    let e: Vec<_> = expected.split(':').collect();
                    assert_eq!(actual.dtype(), dtype(e[0]), "{line}");
                    assert_eq!(
                        actual.shape(),
                        shape(e[1]).iter().map(|&v| v as usize).collect::<Vec<_>>(),
                        "{line}"
                    );
                    let values = ops::to_vec_f32(
                        &ops::astype(actual, DType::Float32, &stream).unwrap(),
                        &stream,
                    )
                    .unwrap();
                    let expected = numbers(e[2]);
                    assert_eq!(values.len(), expected.len());
                    let tolerance = match (rms, actual.dtype()) {
                        (true, DType::Float32) => 1e-6,
                        (true, DType::Float16) => 1e-3,
                        (true, DType::BFloat16) => 1e-2,
                        (false, DType::Float32) => 1e-5,
                        (false, DType::Float16) => 5e-3,
                        (false, DType::BFloat16) => 5e-2,
                        _ => panic!("unexpected native output type"),
                    };
                    for (a, b) in values.iter().zip(expected) {
                        if b.is_nan() {
                            assert!(a.is_nan(), "{line}");
                        } else if b.is_infinite() {
                            assert_eq!(*a, b, "{line}");
                        } else {
                            assert!(
                                (a - b).abs() < tolerance,
                                "actual={a} expected={b} tolerance={tolerance}: {line}"
                            );
                        }
                    }
                }
            }
            count += 1;
        }
        assert_eq!(count, 1192);
        eprintln!("{backend}: {count} independent normalization cases passed");
    }
}

#[test]
fn shared_normalization_preserves_native_promotion_and_legacy_policy() {
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let stream = Stream::new(&device).unwrap();
        let input = Array::from_f32_slice(&[1., 2., 3., 4.], &[1, 4]).unwrap();
        let input = ops::astype(&input, DType::Float16, &stream).unwrap();
        let weight = Array::from_f32_slice(&[1.; 4], &[4]).unwrap();
        let result = normalization::rms_norm(&input, Some(&weight), 0., &stream).unwrap();
        assert_eq!(result.dtype(), DType::Float32);
        assert_eq!(result.shape(), [1, 4]);
        let values = ops::to_vec_f32(&result, &stream).unwrap();
        for (value, expected) in values.iter().zip([1., 2., 3., 4.]) {
            assert!((value - expected / 7.5f32.sqrt()).abs() < 1e-6);
        }
        assert!(ops::rms_norm(&input, &weight, 0., &stream).is_err());
        let layer = normalization::layer_norm(&input, None, Some(&weight), 1e-5, &stream).unwrap();
        assert_eq!(layer.dtype(), DType::Float16);
        assert!(
            ops::to_vec_f32(
                &ops::astype(&layer, DType::Float32, &stream).unwrap(),
                &stream
            )
            .unwrap()
            .iter()
            .all(|v| v.is_finite())
        );
    }
}

#[test]
fn compiled_shared_normalization_retains_affine_arrays_and_retraces() {
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let stream = Rc::new(Stream::new(&device).unwrap());
        let weight = Array::from_f32_slice(&[1., 1.125, 1.25, 1.375], &[4]).unwrap();
        let bias = Array::from_f32_slice(&[0.125; 4], &[4]).unwrap();
        let w = weight.clone();
        let b = bias.clone();
        let captured = Rc::clone(&stream);
        let function = mlx_ffi::Closure::wrap_fn(move |inputs| {
            vec![
                normalization::rms_norm(&inputs[0], None, 1e-5, &captured).unwrap(),
                normalization::rms_norm(&inputs[0], Some(&w), 1e-5, &captured).unwrap(),
                normalization::layer_norm(&inputs[0], None, None, 1e-5, &captured).unwrap(),
                normalization::layer_norm(&inputs[0], Some(&w), Some(&b), 1e-5, &captured).unwrap(),
            ]
        })
        .unwrap();
        let compiled = function.compile(false).unwrap();
        drop(function);
        for dtype in [DType::Float16, DType::BFloat16, DType::Float32] {
            for rows in [2, 1, 2] {
                let values: Vec<f32> = (0..rows * 4)
                    .map(|v| ((v * 7) % 19 - 8) as f32 / 4.)
                    .collect();
                let x = ops::astype(
                    &Array::from_f32_slice(&values, &[rows, 4]).unwrap(),
                    dtype,
                    &stream,
                )
                .unwrap();
                let expected = [
                    normalization::rms_norm(&x, None, 1e-5, &stream).unwrap(),
                    normalization::rms_norm(&x, Some(&weight), 1e-5, &stream).unwrap(),
                    normalization::layer_norm(&x, None, None, 1e-5, &stream).unwrap(),
                    normalization::layer_norm(&x, Some(&weight), Some(&bias), 1e-5, &stream)
                        .unwrap(),
                ];
                let arguments = mlx_ffi::VectorArray::from_arrays(&[x]).unwrap();
                let actual = compiled.apply(&arguments).unwrap().to_arrays().unwrap();
                drop(arguments);
                assert_eq!(actual.len(), 4);
                for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
                    assert_eq!(a.dtype(), e.dtype());
                    assert_eq!(a.shape(), e.shape());
                    let av =
                        ops::to_vec_f32(&ops::astype(a, DType::Float32, &stream).unwrap(), &stream)
                            .unwrap();
                    let ev = ops::to_vec_f32(
                        &ops::astype(&e, DType::Float32, &stream).unwrap(),
                        &stream,
                    )
                    .unwrap();
                    let tolerance = match (index < 2, a.dtype()) {
                        (true, DType::Float32) => 1e-6,
                        (true, DType::Float16) => 1e-3,
                        (true, DType::BFloat16) => 1e-2,
                        (false, DType::Float32) => 1e-5,
                        (false, DType::Float16) => 5e-3,
                        (false, DType::BFloat16) => 5e-2,
                        _ => unreachable!(),
                    };
                    for (a, e) in av.iter().zip(ev) {
                        assert!((a - e).abs() < tolerance);
                    }
                }
            }
        }
    }
}
