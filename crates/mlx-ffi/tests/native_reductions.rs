use mlx_ffi::{
    Array, DType, Device, DeviceType, Stream,
    ops::{self, native::Reduction},
};

fn dtype(name: &str) -> DType {
    match name {
        "float32" => DType::Float32,
        "float16" => DType::Float16,
        "bfloat16" => DType::BFloat16,
        "int32" => DType::Int32,
        "uint32" => DType::Uint32,
        "bool" | "bool_" => DType::Bool,
        _ => panic!("unknown dtype {name}"),
    }
}

fn shape(text: &str) -> Vec<i32> {
    if text == "-" {
        vec![]
    } else {
        text.split(',').map(|s| s.parse().unwrap()).collect()
    }
}

#[test]
fn reductions_match_independent_mlx0325_reference() {
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let stream = Stream::new(&device).unwrap();
        let mut count = 0;
        for line in include_str!("fixtures/mlx0325-reductions.tsv")
            .lines()
            .filter(|l| !l.starts_with('#'))
        {
            let f: Vec<_> = line.split('\t').collect();
            let values = if f[3] == "-" {
                vec![]
            } else {
                f[3].split(',')
                    .map(|v| v.parse::<f32>().unwrap())
                    .collect::<Vec<_>>()
            };
            let input = ops::astype(
                &Array::from_f32_slice(&values, &shape(f[2])).unwrap(),
                dtype(f[1]),
                &stream,
            )
            .unwrap();
            let axes = if matches!(f[4], "all" | "none") {
                vec![]
            } else {
                shape(f[4])
            };
            let selected = if f[4] == "all" {
                None
            } else {
                Some(axes.as_slice())
            };
            let op = Reduction::from_name(f[0]).expect("known reduction");
            let result = op.apply(&input, selected, f[5] == "1", &stream);
            if f[6] == "ERROR" {
                assert!(result.is_err(), "expected native failure: {line}");
                let diagnostic = mlx_ffi::attention::native_error_message();
                // mlx-c appends its adapter source location; the reference
                // Python binding reports the same core diagnostic without it.
                assert!(
                    diagnostic == f[8]
                        || diagnostic
                            .strip_prefix(f[8])
                            .is_some_and(|suffix| suffix.starts_with(" at ")),
                    "{diagnostic}"
                );
                count += 1;
                continue;
            }
            let result = result.unwrap();
            drop(input);
            assert_eq!(result.dtype(), dtype(f[6]), "{line}");
            assert_eq!(
                result.shape(),
                shape(f[7])
                    .into_iter()
                    .map(|n| n as usize)
                    .collect::<Vec<_>>()
            );
            let expected = if f[8] == "-" {
                vec![]
            } else {
                f[8].split(',')
                    .map(|n| n.parse::<f32>().unwrap())
                    .collect::<Vec<_>>()
            };
            result.eval().unwrap();
            match result.dtype() {
                DType::Bool => assert_eq!(
                    result.data_bool().unwrap(),
                    expected.iter().map(|v| *v != 0.).collect::<Vec<_>>()
                ),
                DType::Int32 => assert_eq!(
                    result.data_i32().unwrap(),
                    expected.iter().map(|v| *v as i32).collect::<Vec<_>>()
                ),
                DType::Uint32 => assert_eq!(
                    result.data_u32().unwrap(),
                    expected.iter().map(|v| *v as u32).collect::<Vec<_>>()
                ),
                dt => {
                    let actual = ops::to_vec_f32(
                        &ops::astype(&result, DType::Float32, &stream).unwrap(),
                        &stream,
                    )
                    .unwrap();
                    let (atol, rtol) = match dt {
                        DType::Float32 => (1e-6, 1e-5),
                        DType::Float16 => (1e-3, 1e-3),
                        DType::BFloat16 => (1e-2, 1e-2),
                        _ => unreachable!(),
                    };
                    assert_eq!(actual.len(), expected.len());
                    for (a, e) in actual.iter().zip(expected) {
                        assert!(
                            *a == e
                                || (a.is_nan() && e.is_nan())
                                || (a.is_finite()
                                    && e.is_finite()
                                    && (*a - e).abs() <= atol + rtol * e.abs()),
                            "{kind:?}: {line}: {a} != {e}"
                        );
                    }
                }
            }
            count += 1;
        }
        assert_eq!(count, 603);
        eprintln!("{kind:?}: {count} independent reduction cases passed");
    }
}

#[test]
fn reduction_axis_errors_do_not_poison_subsequent_graphs() {
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let stream = Stream::new(&device).unwrap();
        let input = Array::from_f32_slice(&[1., 2., 3., 4.], &[2, 2]).unwrap();
        for op in Reduction::ALL {
            for axes in [&[2][..], &[-3][..], &[0, 0][..]] {
                assert!(
                    op.apply(&input, Some(axes), false, &stream).is_err(),
                    "{}: {axes:?}",
                    op.name()
                );
            }
            let valid = op.apply(&input, None, false, &stream).unwrap();
            valid.eval().unwrap();
            assert_eq!(valid.shape(), Vec::<usize>::new());
        }
    }
}
