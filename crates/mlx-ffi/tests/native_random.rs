use mlx_ffi::{
    Array, DType, Device, DeviceType, Stream,
    ops::{
        self,
        random::{self, CategoricalOutput, RandomKey},
    },
};

#[test]
fn categorical_overloads_match_independent_mlx0325_reference() {
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let stream = Stream::new(&device).unwrap();
        let mut count = 0;
        for line in include_str!("fixtures/mlx0325-categorical.tsv")
            .lines()
            .filter(|l| !l.starts_with('#'))
        {
            let f: Vec<_> = line.split('\t').collect();
            let dtype = match f[1] {
                "float32" => DType::Float32,
                "float16" => DType::Float16,
                "bfloat16" => DType::BFloat16,
                other => panic!("unexpected dtype {other}"),
            };
            let logits = ops::astype(
                &Array::from_f32_slice(&[1., 0., -1., 0., 2., -2.], &[2, 3]).unwrap(),
                dtype,
                &stream,
            )
            .unwrap();
            let key = RandomKey::from_seed(f[0].parse().unwrap()).unwrap();
            let shape: Vec<i32> = if f[3] == "shape" {
                f[4].split(',').map(|n| n.parse().unwrap()).collect()
            } else {
                vec![]
            };
            let output = match f[3] {
                "default" => CategoricalOutput::Reduced,
                "samples" => CategoricalOutput::Samples(f[4].parse().unwrap()),
                "shape" => CategoricalOutput::Shape(&shape),
                _ => unreachable!(),
            };
            let result =
                random::categorical(&logits, f[2].parse().unwrap(), output, &key, &stream).unwrap();
            drop((logits, key));
            assert_eq!(result.dtype(), DType::Uint32);
            assert_eq!(
                result.shape(),
                f[5].split(',')
                    .map(|n| n.parse::<usize>().unwrap())
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                words(&result),
                f[6].split(',')
                    .map(|n| n.parse::<u32>().unwrap())
                    .collect::<Vec<_>>(),
                "{kind:?}: {line}"
            );
            count += 1;
        }
        assert_eq!(count, 90);
        eprintln!("{kind:?}: {count} exact independent categorical cases passed");
    }
}

fn words(array: &Array) -> Vec<u32> {
    array.eval().unwrap();
    array.data_u32().unwrap().to_vec()
}

fn parse_shape(value: &str) -> Vec<i32> {
    if value == "-" {
        vec![]
    } else {
        value.split(',').map(|n| n.parse().unwrap()).collect()
    }
}

#[test]
fn bits_match_independent_cpp_mlx0325_reference() {
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let stream = Stream::new(&device).unwrap();
        let mut count = 0;
        for line in include_str!("fixtures/mlx0325-bits.tsv")
            .lines()
            .filter(|l| !l.starts_with('#'))
        {
            let f: Vec<_> = line.split('\t').collect();
            let key = RandomKey::from_seed(f[0].parse().unwrap()).unwrap();
            let width: i32 = f[1].parse().unwrap();
            let shape = parse_shape(f[2]);
            let out = random::bits(&shape, width, &key, &stream).unwrap();
            assert_eq!(
                out.dtype(),
                match width {
                    1 => DType::Uint8,
                    2 => DType::Uint16,
                    4 => DType::Uint32,
                    _ => unreachable!(),
                }
            );
            assert_eq!(
                out.shape(),
                shape.into_iter().map(|n| n as usize).collect::<Vec<_>>()
            );
            let expected = if f[3] == "-" {
                vec![]
            } else {
                f[3].split(',')
                    .map(|n| n.parse::<u32>().unwrap())
                    .collect::<Vec<_>>()
            };
            drop(key);
            assert_eq!(
                words(&ops::astype(&out, DType::Uint32, &stream).unwrap()),
                expected,
                "{kind:?}: {line}"
            );
            count += 1;
        }
        assert_eq!(count, 27);
    }
}

#[test]
fn permutation_overloads_match_independent_mlx0325_reference() {
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let stream = Stream::new(&device).unwrap();
        for line in include_str!("fixtures/mlx0325-permutation.tsv")
            .lines()
            .filter(|l| !l.starts_with('#'))
        {
            let f: Vec<_> = line.split('\t').collect();
            let key = RandomKey::from_seed(f[0].parse().unwrap()).unwrap();
            let out = if f[1] == "arange" {
                random::permutation_indices(6, &key, &stream).unwrap()
            } else {
                random::permutation(
                    &Array::from_f32_slice(&[0., 1., 2., 3., 4., 5.], &[2, 3]).unwrap(),
                    f[2].parse().unwrap(),
                    &key,
                    &stream,
                )
                .unwrap()
            };
            assert_eq!(
                out.dtype(),
                if f[1] == "arange" {
                    DType::Uint32
                } else {
                    DType::Float32
                }
            );
            assert_eq!(
                out.shape(),
                parse_shape(f[3])
                    .into_iter()
                    .map(|n| n as usize)
                    .collect::<Vec<_>>()
            );
            let expected = f[4]
                .split(',')
                .map(|n| n.parse::<f32>().unwrap())
                .collect::<Vec<_>>();
            assert_eq!(
                ops::to_vec_f32(
                    &ops::astype(&out, DType::Float32, &stream).unwrap(),
                    &stream
                )
                .unwrap(),
                expected,
                "{kind:?}: {line}"
            );
        }
    }
}

#[test]
fn multivariate_matches_cpu_reference_and_preserves_native_gpu_unavailability() {
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let stream = Stream::new(&device).unwrap();
        for line in include_str!("fixtures/mlx0325-multivariate.tsv")
            .lines()
            .filter(|l| !l.starts_with('#'))
        {
            let f: Vec<_> = line.split('\t').collect();
            let key = RandomKey::from_seed(f[0].parse().unwrap()).unwrap();
            let mean = Array::from_f32_slice(&[1., -1.], &[2]).unwrap();
            let covariance = Array::from_f32_slice(&[1., 0.25, 0.25, 2.], &[2, 2]).unwrap();
            let out = random::multivariate_normal(
                &mean,
                &covariance,
                &parse_shape(f[1]),
                DType::Float32,
                &key,
                &stream,
            );
            if kind == DeviceType::Gpu {
                assert!(out.is_err());
                assert!(
                    mlx_ffi::attention::native_error_message()
                        .contains("not yet supported on the GPU")
                );
                continue;
            }
            let out = out.unwrap();
            assert_eq!(out.dtype(), DType::Float32);
            assert_eq!(
                out.shape(),
                parse_shape(f[2])
                    .into_iter()
                    .map(|n| n as usize)
                    .collect::<Vec<_>>()
            );
            let expected = if f[3] == "-" {
                vec![]
            } else {
                f[3].split(',')
                    .map(|n| n.parse::<f32>().unwrap())
                    .collect::<Vec<_>>()
            };
            let actual = ops::to_vec_f32(&out, &stream).unwrap();
            assert_eq!(actual.len(), expected.len());
            for (a, e) in actual.iter().zip(expected) {
                assert!(
                    (*a - e).abs() <= 1e-6 + 1e-5 * e.abs(),
                    "{line}: expected {e}, got {a}"
                );
            }
        }
        // Unsupported capability must not poison subsequent native work.
        let key = RandomKey::from_seed(42).unwrap();
        assert_eq!(words(&key.split_array(2, &stream).unwrap()).len(), 4);
    }
}

fn dtype(value: &str) -> DType {
    match value {
        "float32" => DType::Float32,
        "float16" => DType::Float16,
        "bfloat16" => DType::BFloat16,
        "int32" => DType::Int32,
        "uint32" => DType::Uint32,
        "bool_" | "bool" => DType::Bool,
        other => panic!("unhandled fixture dtype {other}"),
    }
}

#[test]
fn complex_normal_and_absent_parameters_match_independent_reference() {
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let stream = Stream::new(&device).unwrap();
        let mut count = 0;
        for line in include_str!("fixtures/mlx0325-complex-normal.tsv")
            .lines()
            .filter(|l| !l.starts_with('#'))
        {
            let f: Vec<_> = line.split('\t').collect();
            let key = RandomKey::from_seed(f[0].parse().unwrap()).unwrap();
            let shape = parse_shape(f[1]);
            let out = match f[2] {
                "scalar" => random::normal(&shape, DType::Complex64, 0.25, 1.5, &key, &stream),
                "absent" => {
                    random::normal_broadcast(&shape, DType::Complex64, None, None, &key, &stream)
                }
                "broadcast" => random::normal_broadcast(
                    &shape,
                    DType::Complex64,
                    Some(&Array::from_f32(0.25).unwrap()),
                    Some(&Array::from_f32(1.5).unwrap()),
                    &key,
                    &stream,
                ),
                _ => unreachable!(),
            }
            .unwrap();
            assert_eq!(out.dtype(), DType::Complex64);
            assert_eq!(
                out.shape(),
                shape.iter().map(|n| *n as usize).collect::<Vec<_>>()
            );
            for (operation, index) in [(ops::native::Unary::Real, 3), (ops::native::Unary::Imag, 4)]
            {
                let actual =
                    ops::to_vec_f32(&operation.apply(&out, &stream).unwrap(), &stream).unwrap();
                let expected = if f[index] == "-" {
                    vec![]
                } else {
                    f[index]
                        .split(',')
                        .map(|v| v.parse::<f32>().unwrap())
                        .collect::<Vec<_>>()
                };
                assert_eq!(actual.len(), expected.len());
                for (a, e) in actual.iter().zip(expected) {
                    assert!(
                        (*a - e).abs() <= 1e-6 + 1e-5 * e.abs(),
                        "{kind:?}: {line}: {a} != {e}"
                    );
                }
            }
            count += 1;
        }
        assert_eq!(count, 27);
    }
}

#[test]
fn categorical_single_distribution_and_infinite_logits_match_reference() {
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let stream = Stream::new(&device).unwrap();
        let mut count = 0;
        for line in include_str!("fixtures/mlx0325-categorical-edge.tsv")
            .lines()
            .filter(|l| !l.starts_with('#'))
        {
            let f: Vec<_> = line.split('\t').collect();
            let values = f[4]
                .split(',')
                .map(|v| v.parse::<f32>().unwrap())
                .collect::<Vec<_>>();
            let logits = ops::astype(
                &Array::from_f32_slice(&values, &parse_shape(f[2])).unwrap(),
                dtype(f[3]),
                &stream,
            )
            .unwrap();
            let key = RandomKey::from_seed(f[1].parse().unwrap()).unwrap();
            let shape = if f[6] == "shape" {
                parse_shape(f[7])
            } else {
                vec![]
            };
            let output = match f[6] {
                "default" => CategoricalOutput::Reduced,
                "samples" => CategoricalOutput::Samples(f[7].parse().unwrap()),
                "shape" => CategoricalOutput::Shape(&shape),
                _ => unreachable!(),
            };
            let result =
                random::categorical(&logits, f[5].parse().unwrap(), output, &key, &stream).unwrap();
            assert_eq!(
                result.shape(),
                parse_shape(f[8])
                    .into_iter()
                    .map(|n| n as usize)
                    .collect::<Vec<_>>()
            );
            assert_eq!(result.dtype(), DType::Uint32);
            let expected = if f[9] == "-" {
                vec![]
            } else {
                f[9].split(',')
                    .map(|v| v.parse::<u32>().unwrap())
                    .collect::<Vec<_>>()
            };
            assert_eq!(words(&result), expected, "{kind:?}: {line}");
            count += 1;
        }
        assert_eq!(count, 21);
    }
}

#[test]
fn explicit_random_work_does_not_advance_the_global_key_sequence() {
    use mlx_ffi::bindings as sys;
    let stream = Stream::new(&Device::new(DeviceType::Cpu, 0).unwrap()).unwrap();
    let global_bits = || {
        let mut raw = sys::mlx_array {
            ctx: std::ptr::null_mut(),
        };
        // SAFETY: valid output and borrowed stream; null key deliberately
        // exercises native global RNG only in this isolated test process.
        assert_eq!(
            // SAFETY: same live output, stream and absent-key contract above.
            unsafe {
                sys::mlx_random_bits(
                    &mut raw,
                    [4].as_ptr(),
                    1,
                    4,
                    sys::mlx_array {
                        ctx: std::ptr::null_mut(),
                    },
                    stream.as_raw(),
                )
            },
            0
        );
        // SAFETY: successful native constructor returned one owned handle.
        words(&unsafe { Array::from_raw(raw) }.unwrap())
    };
    // SAFETY: controlled test-only global sequence, no global-RNG tests run
    // concurrently; production wrappers always pass explicit non-null keys.
    assert_eq!(unsafe { sys::mlx_random_seed(987) }, 0);
    let first = global_bits();
    let second = global_bits();
    // SAFETY: reset the same isolated sequence for the interleaved replay.
    assert_eq!(unsafe { sys::mlx_random_seed(987) }, 0);
    assert_eq!(global_bits(), first);
    let key = RandomKey::from_seed(42).unwrap();
    let (draw, next) = key.split(&stream).unwrap();
    random::normal(&[3], DType::Float32, 0., 1., &draw, &stream)
        .unwrap()
        .eval()
        .unwrap();
    random::categorical(
        &Array::from_f32_slice(&[0., 1., 2.], &[3]).unwrap(),
        0,
        CategoricalOutput::Reduced,
        &next,
        &stream,
    )
    .unwrap()
    .eval()
    .unwrap();
    assert_eq!(global_bits(), second);
}

#[test]
fn compiled_categorical_retains_callback_and_uses_each_input_key() {
    use mlx_ffi::{Closure, VectorArray};
    use std::rc::Rc;
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let stream = Rc::new(Stream::new(&device).unwrap());
        let callback_stream = stream.clone();
        let source = Closure::wrap_fn(move |inputs| {
            let key = RandomKey::from_array(inputs[1].clone()).unwrap();
            vec![
                random::categorical(
                    &inputs[0],
                    -1,
                    CategoricalOutput::Reduced,
                    &key,
                    &callback_stream,
                )
                .unwrap(),
            ]
        })
        .unwrap();
        let compiled = source.compile(false).unwrap();
        drop(source);
        for line in include_str!("fixtures/mlx0325-categorical.tsv")
            .lines()
            .filter(|l| !l.starts_with('#'))
        {
            let f: Vec<_> = line.split('\t').collect();
            if f[1] != "float32" || f[2] != "-1" || f[3] != "default" {
                continue;
            }
            let logits = Array::from_f32_slice(&[1., 0., -1., 0., 2., -2.], &[2, 3]).unwrap();
            let key = RandomKey::from_seed(f[0].parse().unwrap()).unwrap();
            let input = VectorArray::from_arrays(&[logits, key.array().clone()]).unwrap();
            let output = compiled.apply(&input).unwrap().get(0).unwrap();
            drop((input, key));
            assert_eq!(
                words(&output),
                f[6].split(',')
                    .map(|v| v.parse::<u32>().unwrap())
                    .collect::<Vec<_>>(),
                "{kind:?}: {line}"
            );
        }
    }
}

#[test]
fn distribution_and_categorical_failures_are_recoverable() {
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let stream = Stream::new(&device).unwrap();
        let key = RandomKey::from_seed(42).unwrap();
        let zero = Array::from_f32(0.).unwrap();
        let one = Array::from_f32(1.).unwrap();
        let bad_bounds = Array::from_f32_slice(&[0., 1.], &[2]).unwrap();
        assert!(random::uniform(&zero, &one, &[-1], DType::Float32, &key, &stream).is_err());
        assert!(random::uniform(&zero, &one, &[2], DType::Int32, &key, &stream).is_err());
        assert!(random::uniform(&bad_bounds, &one, &[3], DType::Float32, &key, &stream).is_err());
        assert!(random::normal(&[2], DType::Int32, 0., 1., &key, &stream).is_err());
        assert!(
            random::normal_broadcast(&[3], DType::Float32, Some(&bad_bounds), None, &key, &stream)
                .is_err()
        );
        assert!(random::gumbel(&[2], DType::Int32, &key, &stream).is_err());
        assert!(random::laplace(&[2], DType::Int32, 0., 1., &key, &stream).is_err());
        assert!(random::truncated_normal(&zero, &one, &[2], DType::Int32, &key, &stream).is_err());
        assert!(random::bernoulli(&bad_bounds, &[3], &key, &stream).is_err());
        assert!(random::randint(&zero, &one, &[2], DType::Float32, &key, &stream).is_err());
        assert!(random::bits(&[2], 3, &key, &stream).is_err());
        assert!(random::bits(&[-1], 4, &key, &stream).is_err());
        assert!(random::permutation_indices(-1, &key, &stream).is_err());
        assert!(random::permutation(&bad_bounds, 1, &key, &stream).is_err());
        assert!(random::permutation(&bad_bounds, -2, &key, &stream).is_err());
        assert!(random::permutation(&zero, 0, &key, &stream).is_err());
        assert!(random::categorical(&zero, 0, CategoricalOutput::Reduced, &key, &stream).is_err());
        assert!(
            random::categorical(&bad_bounds, 1, CategoricalOutput::Reduced, &key, &stream).is_err()
        );
        assert!(
            random::categorical(
                &bad_bounds,
                0,
                CategoricalOutput::Samples(-1),
                &key,
                &stream
            )
            .is_err()
        );
        let logits = Array::from_f32_slice(&[0.; 6], &[2, 3]).unwrap();
        assert!(
            random::categorical(&logits, -1, CategoricalOutput::Shape(&[3]), &key, &stream)
                .is_err()
        );
        assert_eq!(
            random::categorical(&bad_bounds, 0, CategoricalOutput::Samples(0), &key, &stream)
                .unwrap()
                .shape(),
            [0]
        );
        assert!(
            random::multivariate_normal(&zero, &one, &[], DType::Float32, &key, &stream).is_err()
        );
        // A fresh native graph remains usable after all rejected calls.
        let out = random::uniform(&zero, &one, &[2], DType::Float32, &key, &stream).unwrap();
        assert_eq!(ops::to_vec_f32(&out, &stream).unwrap().len(), 2);
        assert_eq!(words(key.array()), [0, 42]);
    }
}

#[test]
fn distributions_match_independent_mlx0325_reference() {
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let stream = Stream::new(&device).unwrap();
        let mut count = 0;
        for line in include_str!("fixtures/mlx0325-distributions.tsv")
            .lines()
            .filter(|l| !l.starts_with('#'))
        {
            let f: Vec<_> = line.split('\t').collect();
            let key = RandomKey::from_seed(f[1].parse().unwrap()).unwrap();
            let shape = parse_shape(f[3]);
            let dt = if f[2] == "-" {
                DType::Float32
            } else {
                dtype(f[2])
            };
            let scalar = |v| Array::from_f32(v).unwrap();
            let result = match f[0] {
                "uniform" => random::uniform(&scalar(-2.), &scalar(3.), &shape, dt, &key, &stream),
                "normal" => random::normal(&shape, dt, 0.25, 1.5, &key, &stream),
                "normal_broadcast" => {
                    let (loc, scale) = if shape.is_empty() {
                        (scalar(-0.5), scalar(2.))
                    } else {
                        (
                            Array::from_f32_slice(&[-0.5, 0., 0.5], &[3]).unwrap(),
                            Array::from_f32_slice(&[1., 2., 0.5], &[3]).unwrap(),
                        )
                    };
                    random::normal_broadcast(&shape, dt, Some(&loc), Some(&scale), &key, &stream)
                }
                "gumbel" => random::gumbel(&shape, dt, &key, &stream),
                "laplace" => random::laplace(&shape, dt, 0.25, 1.5, &key, &stream),
                "truncated_normal" => {
                    random::truncated_normal(&scalar(-1.), &scalar(2.), &shape, dt, &key, &stream)
                }
                "bernoulli" => random::bernoulli(&scalar(0.375), &shape, &key, &stream),
                "randint" => random::randint(
                    &scalar(-3.),
                    &scalar(7.),
                    &shape,
                    DType::Int32,
                    &key,
                    &stream,
                ),
                other => panic!("unhandled operation {other}"),
            }
            .unwrap();
            drop(key);
            assert_eq!(result.dtype(), dtype(f[4]), "{line}");
            assert_eq!(
                result.shape(),
                parse_shape(f[5])
                    .into_iter()
                    .map(|n| n as usize)
                    .collect::<Vec<_>>()
            );
            let expected: Vec<f32> = if f[6] == "-" {
                vec![]
            } else {
                f[6].split(',').map(|n| n.parse().unwrap()).collect()
            };
            result.eval().unwrap();
            if result.dtype() == DType::Bool {
                assert_eq!(
                    result.data_bool().unwrap(),
                    expected.iter().map(|v| *v != 0.).collect::<Vec<_>>()
                );
            } else if result.dtype() == DType::Int32 {
                assert_eq!(
                    result.data_i32().unwrap(),
                    expected.iter().map(|v| *v as i32).collect::<Vec<_>>()
                );
            } else {
                let actual = ops::to_vec_f32(
                    &ops::astype(&result, DType::Float32, &stream).unwrap(),
                    &stream,
                )
                .unwrap();
                assert_eq!(actual.len(), expected.len());
                let (atol, rtol) = match dt {
                    DType::Float32 => (1e-6, 1e-5),
                    DType::Float16 => (1e-3, 1e-3),
                    DType::BFloat16 => (1e-2, 1e-2),
                    _ => unreachable!(),
                };
                for (a, e) in actual.iter().zip(expected) {
                    assert!(
                        (*a - e).abs() <= atol + rtol * e.abs(),
                        "{kind:?}: {line}: expected {e}, got {a}"
                    );
                }
            }
            count += 1;
        }
        assert_eq!(count, 180);
        eprintln!("{kind:?}: {count} independent distribution cases passed");
    }
}

#[test]
fn explicit_keys_match_independent_mlx0325_seed_and_split_reference() {
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            eprintln!("unavailable backend: {kind:?}");
            continue;
        }
        let stream = Stream::new(&device).unwrap();
        for line in include_str!("fixtures/mlx0325-random.tsv")
            .lines()
            .filter(|l| !l.starts_with('#'))
        {
            let fields: Vec<_> = line.split('\t').collect();
            let expected = |i: usize| {
                fields[i]
                    .split(',')
                    .map(|v| v.parse::<u32>().unwrap())
                    .collect::<Vec<_>>()
            };
            let key = RandomKey::from_seed(fields[0].parse().unwrap()).unwrap();
            assert_eq!(key.array().shape(), [2]);
            assert_eq!(words(key.array()), expected(1));
            let restored = RandomKey::from_array(key.array().clone()).unwrap();
            let (first, second) = restored.split(&stream).unwrap();
            let five = key.split_array(5, &stream).unwrap();
            let repeated = key.split_array(5, &stream).unwrap();
            drop((key, restored));
            assert_eq!(words(first.array()), expected(2)[..2]);
            assert_eq!(words(second.array()), expected(2)[2..]);
            assert_eq!(five.shape(), [5, 2]);
            assert_eq!(words(&five), expected(3));
            assert_eq!(words(&repeated), expected(3));
        }
    }
}

#[test]
fn key_metadata_and_invalid_split_fail_without_mutating_the_key() {
    let stream = Stream::new(&Device::new(DeviceType::Cpu, 0).unwrap()).unwrap();
    assert!(RandomKey::from_array(Array::from_f32_slice(&[0., 1.], &[2]).unwrap()).is_err());
    assert!(RandomKey::from_array(Array::from_u32_slice(&[0, 1], &[1, 2]).unwrap()).is_err());
    let key = RandomKey::from_seed(42).unwrap();
    assert!(key.split_array(-1, &stream).is_err());
    let empty = key.split_array(0, &stream).unwrap();
    assert_eq!(empty.shape(), [0, 2]);
    assert!(words(&empty).is_empty());
    assert_eq!(words(key.array()), [0, 42]);
    assert_eq!(words(&key.split_array(2, &stream).unwrap()).len(), 4);
}
