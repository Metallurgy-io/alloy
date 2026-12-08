use mlx_ffi::{
    Array, DType, Device, DeviceType, Stream,
    ops::{
        self,
        indexing::{self, Indices},
    },
};

fn parse_dtype(name: &str) -> DType {
    match name {
        "float32" => DType::Float32,
        "float16" => DType::Float16,
        "bfloat16" => DType::BFloat16,
        "int32" => DType::Int32,
        "uint32" => DType::Uint32,
        "bool" | "bool_" => DType::Bool,
        _ => panic!("unexpected dtype {name}"),
    }
}

#[test]
fn host_index_metadata_owns_range_proof_and_preserves_exact_gathers() {
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let stream = Stream::new(&device).unwrap();
        let mut metadata = vec![2, 0, 2];
        let indices = Indices::from_u32_slice(&metadata, 3).unwrap();
        metadata.fill(u32::MAX);
        drop(metadata);
        let input = Array::from_u64_slice(&[7, 2, u64::MAX], &[3]).unwrap();
        let result = indexing::take(&input, &indices, Some(0), &stream).unwrap();
        result.eval().unwrap();
        assert_eq!(result.data_u64().unwrap(), [u64::MAX, 7, u64::MAX]);
        let wrong = Array::from_u64_slice(&[7, 2], &[2]).unwrap();
        assert!(indexing::take(&wrong, &indices, Some(0), &stream).is_err());
    }
    assert!(Indices::from_u32_slice(&[u32::MAX], 3).is_err());
    assert!(Indices::from_u32_slice(&[0], 0).is_err());
    assert!(Indices::from_u32_slice(&[], i32::MAX as usize + 1).is_err());
}

#[test]
fn native_argmin_indices_are_lazy_and_range_proven() {
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let stream = Stream::new(&device).unwrap();
        let input = Array::from_f32_slice(&[3., 1., 1., 0., 2., 0.], &[2, 3]).unwrap();
        let indices = indexing::argmin(&input, Some(-1), false, &stream).unwrap();
        assert!(!indices.array().is_available().unwrap());
        let table = Array::from_f32_slice(&[10., 20., 30.], &[3]).unwrap();
        let selected = indexing::take(&table, &indices, None, &stream).unwrap();
        assert_eq!(ops::to_vec_f32(&selected, &stream).unwrap(), [20., 10.]);
        let all = indexing::argmin(&input, None, true, &stream).unwrap();
        assert_eq!(all.array().shape(), [1, 1]);
        all.array().eval().unwrap();
        assert_eq!(all.array().data_u32().unwrap(), [3]);
        assert!(indexing::argmin(&input, Some(2), false, &stream).is_err());
        assert!(
            indexing::argmin(
                &Array::from_f32_slice(&[], &[0]).unwrap(),
                None,
                false,
                &stream
            )
            .is_err()
        );
    }
}

#[test]
fn checked_indices_feed_native_take_and_reject_unsafe_ranges() {
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let stream = Stream::new(&device).unwrap();
        let input = Array::from_f32_slice(&[10., 20.], &[2]).unwrap();
        let raw = Array::from_u32_slice(&[1, 0], &[2]).unwrap();
        let indices = Indices::checked(raw, 2, &stream).unwrap();
        let result = indexing::take(&input, &indices, Some(0), &stream).unwrap();
        drop((input, indices));
        assert_eq!(ops::to_vec_f32(&result, &stream).unwrap(), [20., 10.]);
        for invalid in [[2u32, 0], [u32::MAX, 1]] {
            assert!(
                Indices::checked(Array::from_u32_slice(&invalid, &[2]).unwrap(), 2, &stream)
                    .is_err()
            );
        }
        let negative = ops::astype(
            &Array::from_f32_slice(&[-1., -2.], &[2]).unwrap(),
            DType::Int32,
            &stream,
        )
        .unwrap();
        let negative = Indices::checked(negative, 2, &stream).unwrap();
        assert_eq!(
            ops::to_vec_f32(
                &indexing::take(
                    &Array::from_f32_slice(&[10., 20.], &[2]).unwrap(),
                    &negative,
                    None,
                    &stream
                )
                .unwrap(),
                &stream
            )
            .unwrap(),
            [20., 10.]
        );
        let too_negative =
            ops::astype(&Array::from_f32(-3.).unwrap(), DType::Int64, &stream).unwrap();
        assert!(Indices::checked(too_negative, 2, &stream).is_err());
        assert!(Indices::checked(Array::from_f32(0.).unwrap(), 2, &stream).is_err());
        assert!(
            indexing::take(
                &Array::from_f32_slice(&[1., 2., 3.], &[3]).unwrap(),
                &negative,
                None,
                &stream
            )
            .is_err()
        );
    }
}

#[test]
fn native_sort_indices_need_no_host_validation_before_take() {
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let stream = Stream::new(&device).unwrap();
        let input = Array::from_f32_slice(&[3., 1., 2.], &[3]).unwrap();
        let indices = indexing::argsort(&input, None, &stream).unwrap();
        assert!(!indices.array().is_available().unwrap());
        let sorted = indexing::take(&input, &indices, None, &stream).unwrap();
        assert!(!sorted.is_available().unwrap());
        assert_eq!(ops::to_vec_f32(&sorted, &stream).unwrap(), [1., 2., 3.]);
    }
}

#[test]
fn invalid_slice_metadata_is_rejected_before_native_arithmetic_and_recovers() {
    let stream = Stream::new(&Device::new(DeviceType::Cpu, 0).unwrap()).unwrap();
    let input = Array::from_f32_slice(&[1., 2., 3.], &[3]).unwrap();
    let update = Array::from_f32(9.).unwrap();
    for strides in [vec![0], vec![i32::MIN], vec![i32::MAX], vec![]] {
        assert!(indexing::slice(&input, &[0], &[3], &strides, &stream).is_err());
        assert!(indexing::slice_update(&input, &update, &[0], &[3], &strides, &stream).is_err());
    }
    let updated = indexing::slice_update(&input, &update, &[1], &[2], &[1], &stream).unwrap();
    assert_eq!(ops::to_vec_f32(&updated, &stream).unwrap(), [1., 9., 3.]);
    assert_eq!(ops::to_vec_f32(&input, &stream).unwrap(), [1., 2., 3.]);
    assert!(indexing::reshape(&input, &[2, 2], &stream).is_err());
    assert_eq!(
        indexing::reshape(&input, &[-1, 1], &stream)
            .unwrap()
            .shape(),
        [3, 1]
    );
}

#[test]
fn safe_compilation_retraces_index_bounds_when_input_shape_changes() {
    use mlx_ffi::{Closure, Error, VectorArray};
    let stream = std::rc::Rc::new(Stream::new(&Device::new(DeviceType::Cpu, 0).unwrap()).unwrap());
    let indices = Indices::checked(Array::from_u32_slice(&[2], &[1]).unwrap(), 3, &stream).unwrap();
    let callback_stream = stream.clone();
    let source = Closure::wrap_fn(move |input| {
        vec![
            indexing::take(&input[0], &indices, None, &callback_stream)
                .expect("captured indices require extent three"),
        ]
    })
    .unwrap();
    assert!(matches!(
        source.compile(true),
        Err(Error::ShapelessRequiresUnsafeApplication)
    ));
    let compiled = source.compile(false).unwrap();
    drop(source);
    let valid = VectorArray::from_arrays(&[Array::from_f32_slice(&[10., 20., 30.], &[3]).unwrap()])
        .unwrap();
    assert_eq!(
        ops::to_vec_f32(&compiled.apply(&valid).unwrap().get(0).unwrap(), &stream).unwrap(),
        [30.]
    );
    let invalid =
        VectorArray::from_arrays(&[Array::from_f32_slice(&[10., 20.], &[2]).unwrap()]).unwrap();
    // Returns a contained callback error before an out-of-bounds gather graph
    // is constructed. Never run the unsafe native shapeless counterexample.
    assert!(compiled.apply(&invalid).is_err());
    assert_eq!(
        ops::to_vec_f32(&compiled.apply(&valid).unwrap().get(0).unwrap(), &stream).unwrap(),
        [30.]
    );
}

#[test]
fn shape_and_index_overloads_match_independent_reference() {
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let stream = Stream::new(&device).unwrap();
        let mut count = 0;
        for line in include_str!("fixtures/mlx0325-indexing.tsv")
            .lines()
            .filter(|l| !l.starts_with('#'))
        {
            let f: Vec<_> = line.split('\t').collect();
            let dtype = match f[1] {
                "float32" => DType::Float32,
                "float16" => DType::Float16,
                "bfloat16" => DType::BFloat16,
                "int32" => DType::Int32,
                "uint32" => DType::Uint32,
                "bool" | "bool_" => DType::Bool,
                _ => unreachable!(),
            };
            let input = ops::astype(
                &Array::from_f32_slice(&[5., 1., 4., 0., 3., 2.], &[2, 3]).unwrap(),
                dtype,
                &stream,
            )
            .unwrap();
            let result = match f[0] {
                "take" => {
                    let axis = if f[2] == "none" {
                        None
                    } else {
                        Some(f[2].parse::<i32>().unwrap())
                    };
                    let extent = match axis {
                        None => 6,
                        Some(0) => 2,
                        _ => 3,
                    };
                    let raw = ops::astype(
                        &Array::from_f32_slice(&[-1., 0.], &[2]).unwrap(),
                        DType::Int32,
                        &stream,
                    )
                    .unwrap();
                    let indices = Indices::checked(raw, extent, &stream).unwrap();
                    indexing::take(&input, &indices, axis, &stream).unwrap()
                }
                "argsort" => indexing::argsort(
                    &input,
                    if f[2] == "none" {
                        None
                    } else {
                        Some(f[2].parse().unwrap())
                    },
                    &stream,
                )
                .unwrap()
                .array()
                .clone(),
                "reshape" => indexing::reshape(
                    &input,
                    &f[2]
                        .split(',')
                        .map(|v| v.parse::<i32>().unwrap())
                        .collect::<Vec<_>>(),
                    &stream,
                )
                .unwrap(),
                "take_along_axis" => {
                    let raw = ops::astype(
                        &Array::from_f32_slice(&[-1., 0., 1., 0.], &[2, 2]).unwrap(),
                        DType::Int32,
                        &stream,
                    )
                    .unwrap();
                    let indices = Indices::checked(raw, 3, &stream).unwrap();
                    indexing::take_along_axis(&input, &indices, 1, &stream).unwrap()
                }
                "slice" => indexing::slice(&input, &[0, 2], &[2, -4], &[1, -1], &stream).unwrap(),
                "slice_update" => {
                    let update = ops::astype(
                        &Array::from_f32_slice(&[8.], &[1, 1]).unwrap(),
                        dtype,
                        &stream,
                    )
                    .unwrap();
                    indexing::slice_update(&input, &update, &[0, 1], &[1, 2], &[1, 1], &stream)
                        .unwrap()
                }
                "select" => {
                    let condition = ops::astype(
                        &Array::from_u32_slice(&[1, 0, 1], &[1, 3]).unwrap(),
                        DType::Bool,
                        &stream,
                    )
                    .unwrap();
                    indexing::select(&condition, &input, &Array::from_f32(-1.).unwrap(), &stream)
                        .unwrap()
                }
                "cumsum" => {
                    let arguments: Vec<_> = f[2].split(',').collect();
                    indexing::cumsum(
                        &input,
                        if arguments[0] == "none" {
                            None
                        } else {
                            Some(arguments[0].parse().unwrap())
                        },
                        arguments[1] == "1",
                        arguments[2] == "1",
                        if arguments[3] == "none" {
                            None
                        } else {
                            Some(parse_dtype(arguments[3]))
                        },
                        &stream,
                    )
                    .unwrap()
                }
                _ => unreachable!(),
            };
            drop(input);
            assert_eq!(result.dtype(), parse_dtype(f[3]));
            assert_eq!(
                result.shape(),
                f[4].split(',')
                    .map(|v| v.parse::<usize>().unwrap())
                    .collect::<Vec<_>>()
            );
            let expected = f[5]
                .split(',')
                .map(|v| v.parse::<f32>().unwrap())
                .collect::<Vec<_>>();
            let actual = ops::to_vec_f32(
                &ops::astype(&result, DType::Float32, &stream).unwrap(),
                &stream,
            )
            .unwrap();
            assert_eq!(actual, expected, "{kind:?}: {line}");
            count += 1;
        }
        assert_eq!(count, 176);
    }
}
