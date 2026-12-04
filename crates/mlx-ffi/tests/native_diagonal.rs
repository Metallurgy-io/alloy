use mlx_ffi::{
    Array, Device, DeviceType, Stream,
    ops::{self, diagonal},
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
        let pairs: Vec<_> = real
            .iter()
            .zip(numbers(f[3]))
            .map(|(&r, i)| [r, i])
            .collect();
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
fn pipeline(x: &Array, stream: &Stream) -> ops::OperationResult<Array> {
    use ops::native::{Binary as B, Reduction as R};
    let lower = R::Sum.apply(&diagonal::tril(x, 0, stream)?, None, false, stream)?;
    let trace = diagonal::trace(x, 0, 0, 1, None, stream)?;
    let off = R::Sum.apply(
        &diagonal::diagonal(x, 1, 0, 1, stream)?,
        None,
        false,
        stream,
    )?;
    let rebuilt = diagonal::diag(&diagonal::diagonal(x, 0, 0, 1, stream)?, 1, stream)?;
    let rebuilt = R::Sum.apply(&rebuilt, None, false, stream)?;
    B::Add.apply(
        &B::Add.apply(&lower, &trace, stream)?,
        &B::Add.apply(&off, &rebuilt, stream)?,
        stream,
    )
}

fn compiled_outputs(x: &Array, stream: &Stream) -> ops::OperationResult<Vec<Array>> {
    let dimensions = x.shape();
    Ok(vec![
        diagonal::diag(x, 1, stream)?,
        diagonal::diagonal(x, 0, -2, -1, stream)?,
        diagonal::trace(x, 0, 0, 1, None, stream)?,
        diagonal::tril(x, 0, stream)?,
        diagonal::triu(x, 1, stream)?,
        diagonal::tri(
            dimensions[0] as i32,
            dimensions[1] as i32,
            0,
            x.dtype(),
            stream,
        )?,
    ])
}

#[test]
fn compiled_diagonal_family_retains_callbacks_and_retraces_shapes() {
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let stream = Rc::new(Stream::new(&device).unwrap());
        let captured = Rc::clone(&stream);
        let source = mlx_ffi::Closure::wrap_fn(move |inputs| {
            compiled_outputs(&inputs[0], &captured).unwrap()
        })
        .unwrap();
        let compiled = source.compile(false).unwrap();
        drop(source);
        for rows in [2, 1, 2] {
            let values: Vec<f32> = (1..=rows * 3).map(|n| n as f32).collect();
            let x = Array::from_f32_slice(&values, &[rows, 3]).unwrap();
            let expected = compiled_outputs(&x, &stream).unwrap();
            let arguments = mlx_ffi::VectorArray::from_arrays(&[x]).unwrap();
            let actual = compiled.apply(&arguments).unwrap().to_arrays().unwrap();
            drop(arguments);
            assert_eq!(actual.len(), 6);
            for (a, e) in actual.iter().zip(expected) {
                assert_eq!(a.shape(), e.shape());
                assert_eq!(a.dtype(), e.dtype());
                assert_eq!(
                    ops::to_vec_f32(a, &stream).unwrap(),
                    ops::to_vec_f32(&e, &stream).unwrap()
                );
            }
        }
    }
}

#[test]
fn diagonal_trace_and_triangles_match_independent_native_reference() {
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let stream = Rc::new(Stream::new(&device).unwrap());
        let mut count = 0;
        for line in include_str!("fixtures/mlx0325-diagonal.tsv")
            .lines()
            .filter(|l| !l.starts_with('#') && !l.is_empty())
        {
            let fields: Vec<_> = line.split('\t').collect();
            if fields[0]
                != if kind == DeviceType::Cpu {
                    "cpu"
                } else {
                    "gpu"
                }
            {
                continue;
            }
            let f = &fields[1..];
            let x = input(f[1], &stream);
            let one = |r: ops::OperationResult<Array>| r.map(|a| vec![a]);
            let result = match f[0] {
                "diag" => one(diagonal::diag(&x, f[2].parse().unwrap(), &stream)),
                "tril" => one(diagonal::tril(&x, f[2].parse().unwrap(), &stream)),
                "triu" => one(diagonal::triu(&x, f[2].parse().unwrap(), &stream)),
                "diagonal" => {
                    let a = shape(f[2]);
                    one(diagonal::diagonal(&x, a[0], a[1], a[2], &stream))
                }
                "trace" => {
                    let a: Vec<_> = f[2].split(',').collect();
                    one(diagonal::trace(
                        &x,
                        a[0].parse().unwrap(),
                        a[1].parse().unwrap(),
                        a[2].parse().unwrap(),
                        (a[3] != "none").then(|| dtype(a[3])),
                        &stream,
                    ))
                }
                "tri" => {
                    let a = shape(f[2]);
                    one(diagonal::tri(a[0], a[1], a[2], x.dtype(), &stream))
                }
                "jvp" | "vjp" => {
                    let captured = Rc::clone(&stream);
                    let function = mlx_ffi::Closure::wrap_fn(move |inputs| {
                        vec![pipeline(&inputs[0], &captured).unwrap()]
                    })
                    .unwrap();
                    let vector = ops::creation::ones(
                        if f[0] == "jvp" { &[2, 3] } else { &[] },
                        mlx_ffi::DType::Float32,
                        &stream,
                    )
                    .unwrap();
                    let r = if f[0] == "jvp" {
                        mlx_ffi::transforms::jvp(&function, &[x], &[vector])
                    } else {
                        mlx_ffi::transforms::vjp(&function, &[x], &[vector])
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
            if f[3] == "ERROR" {
                assert!(result.is_err(), "{kind:?}:expectederror:{line}");
            } else {
                let result = result.unwrap_or_else(|e| {
                    panic!(
                        "{kind:?}:{e};{};{line}",
                        mlx_ffi::attention::native_error_message()
                    )
                });
                let expected: Vec<_> = f[3].split(';').collect();
                assert_eq!(result.len(), expected.len());
                for (a, e) in result.iter().zip(expected) {
                    let e: Vec<_> = e.split(':').collect();
                    assert_eq!(a.dtype(), dtype(e[0]), "{line}");
                    assert_eq!(
                        a.shape(),
                        shape(e[1]).iter().map(|&n| n as usize).collect::<Vec<_>>(),
                        "{line}"
                    );
                    for (part, expected) in [
                        (ops::native::Unary::Real, e[2]),
                        (ops::native::Unary::Imag, e[3]),
                    ] {
                        let v = part.apply(a, &stream).unwrap();
                        let v = ops::astype(&v, mlx_ffi::DType::Float32, &stream).unwrap();
                        assert_eq!(
                            ops::to_vec_f32(&v, &stream).unwrap(),
                            numbers(expected),
                            "{kind:?}:{line}"
                        );
                    }
                }
            }
            count += 1;
        }
        assert_eq!(count, 2634);
    }
}

#[test]
fn diagonal_family_guards_native_signed_offset_arithmetic() {
    let device = Device::new(DeviceType::Cpu, 0).unwrap();
    let stream = Stream::new(&device).unwrap();
    let x = Array::from_f32_slice(&[1., 2., 3., 4.], &[2, 2]).unwrap();
    assert!(diagonal::diag(&x, i32::MIN, &stream).is_err());
    assert!(diagonal::trace(&x, i32::MIN, 0, 1, None, &stream).is_err());
    assert!(diagonal::tril(&x, i32::MIN, &stream).is_err());
    assert!(diagonal::triu(&x, i32::MIN, &stream).is_err());
    assert!(diagonal::triu(&x, i32::MIN + 1, &stream).is_err());
    assert!(diagonal::tri(2, i32::MAX, -1, mlx_ffi::DType::Float32, &stream).is_err());
    let scalar = Array::from_f32(1.).unwrap();
    let huge = ops::broadcast_to(&scalar, &[i32::MAX as usize], &stream).unwrap();
    assert!(diagonal::diag(&huge, 1, &stream).is_err());
    assert!(!huge.is_available().unwrap());
    assert_eq!(
        ops::to_vec_f32(
            &diagonal::trace(&x, 0, 0, 1, None, &stream).unwrap(),
            &stream
        )
        .unwrap(),
        [5.]
    );
}

#[test]
fn diagonal_preserves_offsets_axes_errors_and_owned_graph() {
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let stream = Stream::new(&device).unwrap();
        let output = {
            let x = Array::from_f32_slice(&[1., 2., 3., 4., 5., 6.], &[2, 3]).unwrap();
            assert!(diagonal::diagonal(&x, 0, 0, 0, &stream).is_err());
            assert!(diagonal::diagonal(&x, i32::MIN, 0, 1, &stream).is_err());
            diagonal::diagonal(&x, 1, -2, -1, &stream).unwrap()
        };
        assert_eq!(ops::to_vec_f32(&output, &stream).unwrap(), [2., 6.]);
    }
}
