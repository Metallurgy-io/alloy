use mlx_ffi::{
    Array, Device, DeviceType, Stream,
    ops::{self, indexing},
};
use std::rc::Rc;

fn ints(text: &str) -> Vec<i32> {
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
        other => panic!("{other}"),
    }
}
fn pipeline(input: &Array, stream: &Stream) -> ops::OperationResult<Array> {
    let x = indexing::expand_dims(input, &[0], stream)?;
    let x = indexing::tile(&x, &[2, 1, 1], stream)?;
    let x = indexing::moveaxis(&x, 0, 2, stream)?;
    let parts = indexing::split(&x, 2, 2, stream)?;
    let parts = parts
        .iter()
        .map(|a| indexing::squeeze(a, Some(&[-1]), stream))
        .collect::<ops::OperationResult<Vec<_>>>()?;
    let x = indexing::stack(&parts, 0, stream)?;
    indexing::repeat(&indexing::flatten(&x, 0, 1, stream)?, 2, Some(1), stream)
}

#[test]
fn compiled_shape_pipeline_retains_callback_and_retraces_shapes() {
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let stream = Rc::new(Stream::new(&device).unwrap());
        let captured = Rc::clone(&stream);
        let source =
            mlx_ffi::Closure::wrap_fn(move |inputs| vec![pipeline(&inputs[0], &captured).unwrap()])
                .unwrap();
        let compiled = source.compile(false).unwrap();
        drop(source);
        for shape in [[2, 3], [1, 3], [2, 3]] {
            let values: Vec<f32> = (0..shape[0] * shape[1]).map(|n| n as f32).collect();
            let input = Array::from_f32_slice(&values, &shape).unwrap();
            let expected = pipeline(&input, &stream).unwrap();
            let arguments = mlx_ffi::VectorArray::from_arrays(&[input]).unwrap();
            let output = compiled.apply(&arguments).unwrap().get(0).unwrap();
            drop(arguments);
            assert_eq!(output.shape(), expected.shape());
            assert_eq!(
                ops::to_vec_f32(&output, &stream).unwrap(),
                ops::to_vec_f32(&expected, &stream).unwrap()
            );
        }
    }
}

#[test]
fn shape_views_match_independent_contracts_and_composed_derivatives() {
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let stream = Rc::new(Stream::new(&device).unwrap());
        let mut count = 0;
        for line in include_str!("fixtures/mlx0325-shape-views.tsv")
            .lines()
            .filter(|line| !line.starts_with('#') && !line.is_empty())
        {
            let f: Vec<_> = line.split('\t').collect();
            let input = Array::from_f32_slice(&numbers(f[3]), &ints(f[2])).unwrap();
            let input = ops::astype(&input, dtype(f[1]), &stream).unwrap();
            let one = |result: ops::OperationResult<Array>| result.map(|x| vec![x]);
            let result = match f[0] {
                "expand_dims" => one(indexing::expand_dims(&input, &ints(f[4]), &stream)),
                "squeeze" => {
                    let axes = (f[4] != "none").then(|| ints(f[4]));
                    one(indexing::squeeze(&input, axes.as_deref(), &stream))
                }
                "flatten" => {
                    let a = ints(f[4]);
                    one(indexing::flatten(&input, a[0], a[1], &stream))
                }
                "moveaxis" => {
                    let a = ints(f[4]);
                    one(indexing::moveaxis(&input, a[0], a[1], &stream))
                }
                "swapaxes" => {
                    let a = ints(f[4]);
                    one(indexing::swapaxes(&input, a[0], a[1], &stream))
                }
                "repeat" => {
                    let a: Vec<_> = f[4].split(',').collect();
                    one(indexing::repeat(
                        &input,
                        a[0].parse().unwrap(),
                        if a[1] == "none" {
                            None
                        } else {
                            Some(a[1].parse().unwrap())
                        },
                        &stream,
                    ))
                }
                "tile" => one(indexing::tile(&input, &ints(f[4]), &stream)),
                "stack" => one(indexing::stack(
                    &[input.clone(), input.clone()],
                    f[4].parse().unwrap(),
                    &stream,
                )),
                "split" => {
                    let a = ints(f[4]);
                    indexing::split(&input, a[0], a[1], &stream)
                }
                "split_at" => indexing::split_at(&input, &ints(f[4]), -1, &stream),
                "jvp" | "vjp" => {
                    let captured = Rc::clone(&stream);
                    let function = mlx_ffi::Closure::wrap_fn(move |arrays| {
                        vec![pipeline(&arrays[0], &captured).unwrap()]
                    })
                    .unwrap();
                    let y = pipeline(&input, &stream).unwrap();
                    let vectors = ops::creation::ones_like(
                        if f[0] == "jvp" { &input } else { &y },
                        None,
                        &stream,
                    )
                    .unwrap();
                    let result = if f[0] == "jvp" {
                        mlx_ffi::transforms::jvp(&function, &[input], &[vectors])
                    } else {
                        mlx_ffi::transforms::vjp(&function, &[input], &[vectors])
                    }
                    .unwrap();
                    Ok(result
                        .values
                        .into_iter()
                        .chain(result.derivatives)
                        .collect())
                }
                other => panic!("{other}"),
            }
            .and_then(|arrays| {
                for a in &arrays {
                    a.eval()?;
                }
                Ok(arrays)
            });
            if f[5] == "ERROR" {
                assert!(result.is_err(), "{kind:?}:expected error:{line}");
            } else {
                let actual = result.unwrap_or_else(|e| {
                    panic!(
                        "{kind:?}:{e};{};{line}",
                        mlx_ffi::attention::native_error_message()
                    )
                });
                let expected: Vec<_> = f[5].split(';').collect();
                assert_eq!(actual.len(), expected.len(), "{line}");
                for (a, e) in actual.iter().zip(expected) {
                    let e: Vec<_> = e.split(':').collect();
                    assert_eq!(a.dtype(), dtype(e[0]), "{line}");
                    assert_eq!(
                        a.shape(),
                        ints(e[1]).iter().map(|&n| n as usize).collect::<Vec<_>>(),
                        "{line}"
                    );
                    let a = ops::astype(a, mlx_ffi::DType::Float32, &stream).unwrap();
                    assert_eq!(
                        ops::to_vec_f32(&a, &stream).unwrap(),
                        numbers(e[2]),
                        "{kind:?}:{line}"
                    );
                }
            }
            count += 1;
        }
        assert_eq!(count, 938);
    }
}

#[test]
fn expand_dims_retains_owned_graph_and_native_axis_validation() {
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let stream = Stream::new(&device).unwrap();
        let output = {
            let input = Array::from_f32_slice(&[1., 2., 3., 4., 5., 6.], &[2, 3]).unwrap();
            assert!(indexing::expand_dims(&input, &[0, 0], &stream).is_err());
            assert!(indexing::expand_dims(&input, &[i32::MIN], &stream).is_err());
            indexing::expand_dims(&input, &[0, -1], &stream).unwrap()
        };
        assert_eq!(output.shape(), [1, 2, 3, 1]);
        assert_eq!(
            ops::to_vec_f32(&output, &stream).unwrap(),
            [1., 2., 3., 4., 5., 6.]
        );
    }
}
