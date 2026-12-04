use mlx_ffi::{
    Array, Closure, DType, Device, DeviceType, Stream,
    ops::{
        self,
        native::{Binary, Unary},
    },
    transforms,
};
use std::rc::Rc;

fn tensor(values: &[f32], shape: &[i32], dtype: DType, stream: &Stream) -> Array {
    ops::astype(
        &Array::from_f32_slice(values, shape).unwrap(),
        dtype,
        stream,
    )
    .unwrap()
}

fn function(stream: Rc<Stream>) -> Closure {
    Closure::wrap_fn(move |input| {
        let product = Binary::Multiply
            .apply(&input[0], &input[1], &stream)
            .unwrap();
        let sin = Unary::Sin.apply(&input[0], &stream).unwrap();
        vec![
            Binary::Add.apply(&product, &sin, &stream).unwrap(),
            Binary::Add.apply(&input[0], &input[1], &stream).unwrap(),
        ]
    })
    .unwrap()
}

#[test]
fn multi_input_output_jvp_and_vjp_match_independent_reference() {
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let stream = Rc::new(Stream::new(&device).unwrap());
        let mut count = 0;
        for (name, dtype, atol, rtol) in [
            ("float32", DType::Float32, 1e-6, 1e-5),
            ("float16", DType::Float16, 1e-3, 1e-3),
            ("bfloat16", DType::BFloat16, 1e-2, 1e-2),
        ] {
            for mode in ["jvp", "vjp"] {
                let x = tensor(&[0.5, 1., -0.5, 2.], &[2, 2], dtype, &stream);
                let y = tensor(&[2., -1.], &[2], dtype, &stream);
                let vectors = if mode == "jvp" {
                    vec![
                        tensor(&[0.25, 0.5, -1., 2.], &[2, 2], dtype, &stream),
                        tensor(&[1., -0.5], &[2], dtype, &stream),
                    ]
                } else {
                    vec![
                        tensor(&[1., -2., 0.5, 3.], &[2, 2], dtype, &stream),
                        tensor(&[0., 1., 2., -1.], &[2, 2], dtype, &stream),
                    ]
                };
                let f = function(stream.clone());
                let inputs = [x, y];
                let result = if mode == "jvp" {
                    transforms::jvp(&f, &inputs, &vectors)
                } else {
                    transforms::vjp(&f, &inputs, &vectors)
                }
                .unwrap();
                drop((f, inputs, vectors));
                for line in include_str!("fixtures/mlx0325-transforms.tsv")
                    .lines()
                    .filter(|l| !l.starts_with('#'))
                {
                    let f: Vec<_> = line.split('\t').collect();
                    if f[0] != mode || f[1] != name {
                        continue;
                    }
                    let outputs = if f[2] == "values" {
                        &result.values
                    } else {
                        &result.derivatives
                    };
                    assert_eq!(outputs.len(), 2);
                    let out = &outputs[f[3].parse::<usize>().unwrap()];
                    assert_eq!(out.dtype(), dtype);
                    assert_eq!(
                        out.shape(),
                        f[5].split(',')
                            .map(|n| n.parse::<usize>().unwrap())
                            .collect::<Vec<_>>()
                    );
                    let expected = f[6]
                        .split(',')
                        .map(|n| n.parse::<f32>().unwrap())
                        .collect::<Vec<_>>();
                    let actual = ops::to_vec_f32(
                        &ops::astype(out, DType::Float32, &stream).unwrap(),
                        &stream,
                    )
                    .unwrap();
                    assert_eq!(actual.len(), expected.len());
                    for (a, e) in actual.iter().zip(expected) {
                        assert!(
                            (*a - e).abs() <= atol + rtol * e.abs(),
                            "{kind:?}: {line}: expected {e}, got {a}"
                        );
                    }
                    count += 1;
                }
            }
        }
        assert_eq!(count, 24);
        eprintln!("{kind:?}: {count} independent JVP/VJP array outputs passed");
    }
}

#[test]
fn differentiation_rejects_invalid_vectors_and_recovers_after_callback_panic() {
    use std::cell::Cell;
    let stream = Rc::new(Stream::new(&Device::new(DeviceType::Cpu, 0).unwrap()).unwrap());
    let f = function(stream.clone());
    let x = tensor(&[0.5, 1., -0.5, 2.], &[2, 2], DType::Float32, &stream);
    let y = tensor(&[2., -1.], &[2], DType::Float32, &stream);
    let inputs = [x.clone(), y.clone()];
    assert!(transforms::jvp(&f, &inputs, &[]).is_err());
    assert!(transforms::jvp(&f, &inputs, &[y.clone(), y]).is_err());
    assert!(transforms::vjp(&f, &inputs, &[]).is_err());
    assert!(transforms::vjp(&f, &inputs, &[Array::from_f32(1.).unwrap(), x.clone()]).is_err());
    let called = Rc::new(Cell::new(false));
    let callback_called = called.clone();
    let callback_stream = stream.clone();
    let flaky = Closure::wrap_fn(move |input| {
        assert!(
            callback_called.replace(true),
            "intentional first trace panic"
        );
        vec![Unary::Square.apply(&input[0], &callback_stream).unwrap()]
    })
    .unwrap();
    assert!(transforms::jvp(&flaky, std::slice::from_ref(&x), std::slice::from_ref(&x)).is_err());
    let recovered =
        transforms::jvp(&flaky, std::slice::from_ref(&x), std::slice::from_ref(&x)).unwrap();
    drop((flaky, x));
    assert_eq!(
        ops::to_vec_f32(&recovered.derivatives[0], &stream).unwrap(),
        [0.5, 2., 0.5, 8.]
    );
}

fn scalar_loss(stream: Rc<Stream>) -> Closure {
    Closure::wrap_fn(move |input| {
        let square = Unary::Square.apply(&input[0], &stream).unwrap();
        let product = Binary::Multiply.apply(&square, &input[1], &stream).unwrap();
        let sin = Unary::Sin.apply(&input[0], &stream).unwrap();
        vec![
            Binary::Add.apply(&product, &sin, &stream).unwrap(),
            Binary::Add.apply(&input[0], &input[1], &stream).unwrap(),
        ]
    })
    .unwrap()
}

#[test]
fn value_and_grad_and_grad_preserve_auxiliary_outputs_and_callback_ownership() {
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let stream = Rc::new(Stream::new(&device).unwrap());
        let mut count = 0;
        for line in include_str!("fixtures/mlx0325-value-grad.tsv")
            .lines()
            .filter(|l| !l.starts_with('#'))
        {
            let f: Vec<_> = line.split('\t').collect();
            let (dtype, atol, rtol) = match f[0] {
                "float32" => (DType::Float32, 1e-6, 1e-5),
                "float16" => (DType::Float16, 1e-3, 1e-3),
                "bfloat16" => (DType::BFloat16, 1e-2, 1e-2),
                _ => unreachable!(),
            };
            let argnums = f[1]
                .split(',')
                .map(|v| v.parse::<i32>().unwrap())
                .collect::<Vec<_>>();
            let source = scalar_loss(stream.clone());
            let transform = transforms::value_and_grad(&source, &argnums).unwrap();
            let gradient = transforms::grad(&source, &argnums).unwrap();
            drop(source);
            let inputs = [
                tensor(&[0.5], &[], dtype, &stream),
                tensor(&[2.], &[], dtype, &stream),
            ];
            let result = transform.apply(&inputs).unwrap();
            let grads = gradient.apply(&inputs).unwrap();
            drop((transform, gradient, inputs));
            for (arrays, expected) in [
                (&result.values, f[2]),
                (&result.derivatives, f[3]),
                (&grads, f[3]),
            ] {
                let expected = expected
                    .split(',')
                    .map(|v| v.parse::<f32>().unwrap())
                    .collect::<Vec<_>>();
                assert_eq!(arrays.len(), expected.len());
                for (a, e) in arrays.iter().zip(expected) {
                    assert_eq!(a.shape(), Vec::<usize>::new());
                    assert_eq!(a.dtype(), dtype);
                    let actual =
                        ops::to_vec_f32(&ops::astype(a, DType::Float32, &stream).unwrap(), &stream)
                            .unwrap()[0];
                    assert!(
                        (actual - e).abs() <= atol + rtol * e.abs(),
                        "{kind:?}: {line}: expected {e}, got {actual}"
                    );
                }
            }
            count += 1;
        }
        assert_eq!(count, 9);
    }
}

#[test]
fn value_and_grad_validates_argument_indices_and_scalar_loss() {
    let stream = Rc::new(Stream::new(&Device::new(DeviceType::Cpu, 0).unwrap()).unwrap());
    let f = scalar_loss(stream.clone());
    let inputs = [Array::from_f32(0.5).unwrap(), Array::from_f32(2.).unwrap()];
    assert!(transforms::value_and_grad(&f, &[]).is_err());
    for indices in [&[0, 0][..], &[3][..], &[-3][..]] {
        assert!(
            transforms::value_and_grad(&f, indices)
                .unwrap()
                .apply(&inputs)
                .is_err()
        );
    }
    let negative = transforms::value_and_grad(&f, &[-1])
        .unwrap()
        .apply(&inputs)
        .unwrap();
    assert_eq!(
        ops::to_vec_f32(&negative.derivatives[0], &stream).unwrap(),
        [0.25]
    );
    let vectors = [
        tensor(&[0.5, 1.], &[2], DType::Float32, &stream),
        Array::from_f32(2.).unwrap(),
    ];
    assert!(
        transforms::value_and_grad(&f, &[0])
            .unwrap()
            .apply(&vectors)
            .is_err()
    );
    // Reuse the same callable after failures without poisoning native tracing.
    assert_eq!(
        transforms::grad(&f, &[1])
            .unwrap()
            .apply(&inputs)
            .unwrap()
            .len(),
        1
    );
}

#[test]
fn vmap_defaults_explicit_axes_and_unmapped_inputs_match_independent_reference() {
    use mlx_ffi::VectorArray;
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let stream = Rc::new(Stream::new(&device).unwrap());
        let mut count = 0;
        for (name, dtype, atol, rtol) in [
            ("float32", DType::Float32, 1e-6, 1e-5),
            ("float16", DType::Float16, 1e-3, 1e-3),
            ("bfloat16", DType::BFloat16, 1e-2, 1e-2),
        ] {
            for mode in ["mapped", "unmapped", "default"] {
                let x = tensor(&[0.5, 1., -0.5, 2., 0., 1.5], &[2, 3], dtype, &stream);
                let y = if mode == "unmapped" {
                    tensor(&[2., -1.], &[2], dtype, &stream)
                } else {
                    tensor(&[2., 1., 0., 0., 1., 2.], &[2, 3], dtype, &stream)
                };
                let f = function(stream.clone());
                let mapped = match mode {
                    "mapped" => transforms::vmap(&f, &[0, 0], &[0, 0]),
                    "unmapped" => transforms::vmap(&f, &[1, -1], &[1, 0]),
                    "default" => transforms::vmap(&f, &[], &[]),
                    _ => unreachable!(),
                }
                .unwrap();
                drop(f);
                let inputs = VectorArray::from_arrays(&[x, y]).unwrap();
                let outputs = mapped.apply(&inputs).unwrap().to_arrays().unwrap();
                drop((mapped, inputs));
                assert_eq!(outputs.len(), 2);
                for line in include_str!("fixtures/mlx0325-vmap.tsv")
                    .lines()
                    .filter(|l| !l.starts_with('#'))
                {
                    let f: Vec<_> = line.split('\t').collect();
                    if f[0] != name || f[1] != mode {
                        continue;
                    }
                    let out = &outputs[f[2].parse::<usize>().unwrap()];
                    assert_eq!(out.dtype(), dtype);
                    assert_eq!(
                        out.shape(),
                        f[3].split(',')
                            .map(|v| v.parse::<usize>().unwrap())
                            .collect::<Vec<_>>()
                    );
                    let actual = ops::to_vec_f32(
                        &ops::astype(out, DType::Float32, &stream).unwrap(),
                        &stream,
                    )
                    .unwrap();
                    let expected = f[4]
                        .split(',')
                        .map(|v| v.parse::<f32>().unwrap())
                        .collect::<Vec<_>>();
                    assert_eq!(actual.len(), expected.len());
                    for (a, e) in actual.iter().zip(expected) {
                        assert!(
                            (*a - e).abs() <= atol + rtol * e.abs(),
                            "{kind:?}: {line}: {a} != {e}"
                        );
                    }
                    count += 1;
                }
            }
        }
        assert_eq!(count, 18);
    }
}

#[test]
fn vmap_rejects_axis_boundaries_before_unchecked_native_shape_access() {
    use mlx_ffi::VectorArray;
    let stream = Rc::new(Stream::new(&Device::new(DeviceType::Cpu, 0).unwrap()).unwrap());
    let f = function(stream.clone());
    let input = Array::from_f32_slice(&[1., 2.], &[2]).unwrap();
    let inputs = VectorArray::from_arrays(&[input.clone(), input]).unwrap();
    for (in_axes, out_axes) in [
        (&[1, 0][..], &[0, 0][..]),
        (&[-2, 0][..], &[0, 0][..]),
        (&[0][..], &[0, 0][..]),
        (&[0, 0][..], &[0][..]),
        (&[0, 0][..], &[3, 0][..]),
    ] {
        let mapped = transforms::vmap(&f, in_axes, out_axes).unwrap();
        assert!(
            mapped.apply(&inputs).is_err(),
            "axes {in_axes:?}, {out_axes:?}"
        );
    }
    let mapped = transforms::vmap(&f, &[0, 0], &[0, 0]).unwrap();
    assert_eq!(mapped.apply(&inputs).unwrap().len(), 2);
    // Validate every application, including after a successful first trace.
    let scalar_inputs =
        VectorArray::from_arrays(&[Array::from_f32(1.).unwrap(), Array::from_f32(2.).unwrap()])
            .unwrap();
    assert!(mapped.apply(&scalar_inputs).is_err());
    assert_eq!(mapped.apply(&inputs).unwrap().len(), 2);
}

#[test]
fn checkpoint_retains_callback_and_preserves_value_and_gradient() {
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let stream = Rc::new(Stream::new(&device).unwrap());
        let calls = Rc::new(std::cell::Cell::new(0));
        let called = calls.clone();
        let inner = scalar_loss(stream.clone());
        let source = Closure::wrap_fn(move |inputs| {
            called.set(called.get() + 1);
            inner
                .apply(&mlx_ffi::VectorArray::from_arrays(inputs).unwrap())
                .unwrap()
                .to_arrays()
                .unwrap()
        })
        .unwrap();
        let checkpoint = transforms::checkpoint(&source).unwrap();
        drop(source);
        let gradient = transforms::value_and_grad(&checkpoint, &[0, 1]).unwrap();
        drop(checkpoint);
        let result = gradient
            .apply(&[Array::from_f32(0.5).unwrap(), Array::from_f32(2.).unwrap()])
            .unwrap();
        assert!(
            calls.get() >= 2,
            "checkpoint must retrace the source for its VJP"
        );
        drop(gradient);
        assert_eq!(result.values.len(), 2);
        assert_eq!(ops::to_vec_f32(&result.values[1], &stream).unwrap(), [2.5]);
        assert_eq!(
            ops::to_vec_f32(&result.derivatives[1], &stream).unwrap(),
            [0.25]
        );
        let dx = ops::to_vec_f32(&result.derivatives[0], &stream).unwrap()[0];
        assert!((dx - (2. + 0.5f32.cos())).abs() < 1e-6);
    }
}

#[test]
fn nested_reverse_mode_preserves_second_derivative() {
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let stream = Rc::new(Stream::new(&device).unwrap());
        let source = scalar_loss(stream.clone());
        let first = transforms::grad(&source, &[0]).unwrap();
        drop(source);
        let first_function = Closure::wrap_fn(move |inputs| first.apply(inputs).unwrap()).unwrap();
        let second = transforms::grad(&first_function, &[0]).unwrap();
        drop(first_function);
        let out = second
            .apply(&[Array::from_f32(0.5).unwrap(), Array::from_f32(2.).unwrap()])
            .unwrap();
        drop(second);
        let actual = ops::to_vec_f32(&out[0], &stream).unwrap()[0];
        // d²/dx² (x²y + sin x) = 2y - sin x.
        assert!((actual - (4. - 0.5f32.sin())).abs() < 1e-6);
    }
}
