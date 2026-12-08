use mlx_ffi::{
    Array, Device, DeviceType, Stream,
    ops::{self, matrix},
};
use std::rc::Rc;

fn shape(text: &str) -> Vec<i32> {
    if matches!(text, "-" | "empty") {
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
fn input(text: &str, stream: &Stream) -> Array {
    let f: Vec<_> = text.split(':').collect();
    let real = numbers(f[2]);
    let dimensions = shape(f[1]);
    if f[0] == "complex64" {
        let imaginary = numbers(f[3]);
        let pairs: Vec<_> = real.iter().zip(imaginary).map(|(&r, i)| [r, i]).collect();
        Array::from_complex64_slice(&pairs, &dimensions).unwrap()
    } else {
        ops::astype(
            &Array::from_f32_slice(&real, &dimensions).unwrap(),
            dtype(f[0]),
            stream,
        )
        .unwrap()
    }
}

fn compiled_outputs(a: &Array, b: &Array, stream: &Stream) -> ops::OperationResult<Vec<Array>> {
    let c = Array::from_f32(1.)?;
    Ok(vec![
        matrix::outer(a, b, stream)?,
        matrix::inner(a, a, stream)?,
        matrix::vecdot(a, a, -1, stream)?,
        matrix::tensordot(a, b, &[-1], &[0], stream)?,
        matrix::tensordot_count(a, b, 1, stream)?,
        matrix::addmm(&c, a, b, 1.5, -0.25, stream)?,
    ])
}

#[test]
fn compiled_matrix_compositions_retain_callbacks_and_retrace_shapes() {
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let stream = Rc::new(Stream::new(&device).unwrap());
        let captured = Rc::clone(&stream);
        let source = mlx_ffi::Closure::wrap_fn(move |inputs| {
            compiled_outputs(&inputs[0], &inputs[1], &captured).unwrap()
        })
        .unwrap();
        let compiled = source.compile(false).unwrap();
        drop(source);
        for rows in [2, 1, 2] {
            let values: Vec<f32> = (1..=rows * 3).map(|n| n as f32).collect();
            let a = Array::from_f32_slice(&values, &[rows, 3]).unwrap();
            let b = Array::from_f32_slice(&[1., 2., 3., 4., 5., 6.], &[3, 2]).unwrap();
            let expected = compiled_outputs(&a, &b, &stream).unwrap();
            let arguments = mlx_ffi::VectorArray::from_arrays(&[a, b]).unwrap();
            let actual = compiled.apply(&arguments).unwrap().to_arrays().unwrap();
            drop(arguments);
            assert_eq!(actual.len(), 6);
            for (a, e) in actual.iter().zip(expected) {
                assert_eq!(a.shape(), e.shape());
                let av = ops::to_vec_f32(a, &stream).unwrap();
                let ev = ops::to_vec_f32(&e, &stream).unwrap();
                assert_eq!(av, ev);
            }
        }
    }
}

#[test]
fn matrix_compositions_match_independent_native_reference_and_derivatives() {
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let stream = Rc::new(Stream::new(&device).unwrap());
        let mut count = 0;
        for line in include_str!("fixtures/mlx0325-matrix.tsv")
            .lines()
            .filter(|line| !line.starts_with('#') && !line.is_empty())
        {
            let f: Vec<_> = line.split('\t').collect();
            let a = input(f[1], &stream);
            let b = input(f[2], &stream);
            let one = |r: ops::OperationResult<Array>| r.map(|a| vec![a]);
            let result = match f[0] {
                "outer" => one(matrix::outer(&a, &b, &stream)),
                "inner" => one(matrix::inner(&a, &b, &stream)),
                "vecdot" => one(matrix::vecdot(&a, &b, f[3].parse().unwrap(), &stream)),
                "addmm" => {
                    let c = ops::astype(&Array::from_f32(1.).unwrap(), a.dtype(), &stream).unwrap();
                    one(matrix::addmm(&c, &a, &b, 1.5, -0.25, &stream))
                }
                "tensordot_count" => one(matrix::tensordot_count(
                    &a,
                    &b,
                    f[3].parse().unwrap(),
                    &stream,
                )),
                "tensordot" => {
                    let (left, right) = f[3].split_once('/').unwrap();
                    one(matrix::tensordot(
                        &a,
                        &b,
                        &shape(left),
                        &shape(right),
                        &stream,
                    ))
                }
                "jvp" | "vjp" => {
                    let captured = Rc::clone(&stream);
                    let function = mlx_ffi::Closure::wrap_fn(move |inputs| {
                        let c = Array::from_f32(1.).unwrap();
                        let first =
                            matrix::addmm(&c, &inputs[0], &inputs[1], 1.5, -0.25, &captured)
                                .unwrap();
                        let second =
                            matrix::tensordot_count(&inputs[0], &inputs[1], 1, &captured).unwrap();
                        vec![
                            ops::native::Binary::Add
                                .apply(&first, &second, &captured)
                                .unwrap(),
                        ]
                    })
                    .unwrap();
                    let vectors = if f[0] == "jvp" {
                        vec![
                            ops::creation::ones_like(&a, None, &stream).unwrap(),
                            ops::creation::ones_like(&b, None, &stream).unwrap(),
                        ]
                    } else {
                        vec![
                            ops::creation::ones(&[2, 2], mlx_ffi::DType::Float32, &stream).unwrap(),
                        ]
                    };
                    let r = if f[0] == "jvp" {
                        mlx_ffi::transforms::jvp(&function, &[a, b], &vectors)
                    } else {
                        mlx_ffi::transforms::vjp(&function, &[a, b], &vectors)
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
            if f[4] == "ERROR" {
                assert!(result.is_err(), "{kind:?}:expectederror:{line}");
            } else {
                let result = result.unwrap_or_else(|e| {
                    panic!(
                        "{kind:?}:{e};{};{line}",
                        mlx_ffi::attention::native_error_message()
                    )
                });
                let expected: Vec<_> = f[4].split(';').collect();
                assert_eq!(result.len(), expected.len());
                for (a, e) in result.iter().zip(expected) {
                    let e: Vec<_> = e.split(':').collect();
                    assert_eq!(a.dtype(), dtype(e[0]), "{line}");
                    assert_eq!(
                        a.shape(),
                        shape(e[1]).iter().map(|&v| v as usize).collect::<Vec<_>>(),
                        "{line}"
                    );
                    let (atol, rtol) = match a.dtype() {
                        mlx_ffi::DType::BFloat16 => (0.1, 0.01),
                        mlx_ffi::DType::Float16 => (0.01, 0.002),
                        _ => (1e-4, 2e-5),
                    };
                    for (part, expected) in [
                        (ops::native::Unary::Real, e[2]),
                        (ops::native::Unary::Imag, e[3]),
                    ] {
                        let a = part.apply(a, &stream).unwrap();
                        let a = ops::astype(&a, mlx_ffi::DType::Float32, &stream).unwrap();
                        let values = ops::to_vec_f32(&a, &stream).unwrap();
                        let expected = numbers(expected);
                        assert_eq!(values.len(), expected.len());
                        for (a, e) in values.iter().zip(expected) {
                            assert!(
                                *a == e
                                    || (a.is_nan() && e.is_nan())
                                    || (a.is_finite()
                                        && e.is_finite()
                                        && (a - e).abs() <= atol + e.abs() * rtol),
                                "{kind:?}:{a} vs{e};{line}"
                            );
                        }
                    }
                }
            }
            count += 1;
        }
        assert_eq!(count, 1304);
    }
}

#[test]
fn contraction_rejects_unsafe_axes_and_virtual_integer_overflow() {
    let device = Device::new(DeviceType::Cpu, 0).unwrap();
    let stream = Stream::new(&device).unwrap();
    let x = Array::from_f32_slice(&[1., 2., 3., 4.], &[2, 2]).unwrap();
    for axes in [&[i32::MIN][..], &[i32::MAX][..], &[0, 0][..]] {
        assert!(matrix::tensordot(&x, &x, axes, axes, &stream).is_err());
    }
    let scalar = Array::from_f32(1.).unwrap();
    let huge = ops::broadcast_to(&scalar, &[65536, 65536], &stream).unwrap();
    assert!(matrix::outer(&huge, &x, &stream).is_err());
    assert!(matrix::tensordot_count(&huge, &huge, 2, &stream).is_err());
    let wide = ops::broadcast_to(&scalar, &[65536, 65536, 1], &stream).unwrap();
    let vector = Array::from_f32_slice(&[1.], &[1]).unwrap();
    assert!(matrix::inner(&wide, &vector, &stream).is_err());
    assert!(!huge.is_available().unwrap());
    assert!(!wide.is_available().unwrap());
    assert_eq!(matrix::inner(&x, &x, &stream).unwrap().shape(), [2, 2]);
}

#[test]
fn outer_flattens_native_operands_and_retains_owned_inputs() {
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let stream = Stream::new(&device).unwrap();
        let output = {
            let a = Array::from_f32_slice(&[1., 2.], &[1, 2]).unwrap();
            let b = Array::from_f32_slice(&[3., 4., 5.], &[3]).unwrap();
            matrix::outer(&a, &b, &stream).unwrap()
        };
        assert_eq!(output.shape(), [2, 3]);
        assert_eq!(
            ops::to_vec_f32(&output, &stream).unwrap(),
            [3., 4., 5., 6., 8., 10.]
        );
    }
}
