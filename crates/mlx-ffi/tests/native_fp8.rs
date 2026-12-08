use mlx_ffi::{Array, DType, Device, DeviceType, Stream, interop, ops};

#[test]
fn fp8_compilation_and_transform_refusals_match_independent_mlx() {
    use mlx_ffi::{Closure, VectorArray, transforms};
    use std::rc::Rc;
    for (name, kind) in [("Cpu", DeviceType::Cpu), ("Gpu", DeviceType::Gpu)] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let stream = Rc::new(Stream::new(&device).unwrap());
        let mut count = 0;
        for line in include_str!("fixtures/mlx0325-fp8-transforms.tsv")
            .lines()
            .skip(1)
        {
            let f: Vec<_> = line.split('\t').collect();
            if f[0] != name {
                continue;
            }
            count += 1;
            let dtype = match f[2] {
                "float32" => DType::Float32,
                "float16" => DType::Float16,
                "bfloat16" => DType::BFloat16,
                "float64" => DType::Float64,
                _ => unreachable!(),
            };
            let encode = f[1] == "encode";
            let input = if encode {
                ops::astype(
                    &Array::from_f32_slice(&[0., -0., 1.0625, -1.1875, 448., -449.], &[2, 3])
                        .unwrap(),
                    dtype,
                    &stream,
                )
                .unwrap()
            } else {
                Array::from_u8_slice(&[0, 128, 56, 185, 126, 255], &[2, 3]).unwrap()
            };
            let captured = Rc::clone(&stream);
            let function = Closure::wrap_fn(move |inputs| {
                vec![if encode {
                    ops::fp8::to_fp8(&inputs[0], &captured).unwrap()
                } else {
                    ops::fp8::from_fp8(&inputs[0], dtype, &captured).unwrap()
                }]
            })
            .unwrap();
            let result = (|| -> Result<Vec<Array>, Box<dyn std::error::Error>> {
                let outputs = match f[3] {
                    "compile" | "vmap" => {
                        let transformed = if f[3] == "compile" {
                            function.compile(false)?
                        } else {
                            transforms::vmap(&function, &[0], &[0])?
                        };
                        drop(function);
                        transformed
                            .apply(&VectorArray::from_arrays(&[input])?)?
                            .to_arrays()?
                    }
                    "jvp" => {
                        let tangent = ops::creation::ones(&[2, 3], input.dtype(), &stream)?;
                        let result = transforms::jvp(&function, &[input], &[tangent])?;
                        result
                            .values
                            .into_iter()
                            .chain(result.derivatives)
                            .collect()
                    }
                    "vjp" => {
                        let cotangent = ops::creation::ones(
                            &[2, 3],
                            if encode { DType::Uint8 } else { dtype },
                            &stream,
                        )?;
                        let result = transforms::vjp(&function, &[input], &[cotangent])?;
                        result
                            .values
                            .into_iter()
                            .chain(result.derivatives)
                            .collect()
                    }
                    _ => unreachable!(),
                };
                for output in &outputs {
                    output.eval()?;
                }
                Ok(outputs)
            })();
            if f[4] == "ERROR" {
                assert!(result.is_err(), "{line}");
                continue;
            }
            let outputs = result.unwrap_or_else(|e| panic!("{line}: {e:?}"));
            let expected: Vec<_> = f[4].split(';').collect();
            assert_eq!(outputs.len(), expected.len());
            for (output, expected) in outputs.iter().zip(expected) {
                let (kind, values) = expected.split_once(':').unwrap();
                let expected_dtype = match kind {
                    "uint8" => DType::Uint8,
                    "float32" => DType::Float32,
                    "float16" => DType::Float16,
                    "bfloat16" => DType::BFloat16,
                    _ => unreachable!(),
                };
                assert_eq!(output.dtype(), expected_dtype);
                assert_eq!(output.shape(), vec![2, 3]);
                let actual = ops::to_vec_f32(
                    &ops::astype(output, DType::Float32, &stream).unwrap(),
                    &stream,
                )
                .unwrap();
                let expected: Vec<f32> = values.split(',').map(|v| v.parse().unwrap()).collect();
                assert_eq!(actual.len(), expected.len());
                for (a, b) in actual.iter().zip(expected) {
                    if b.is_nan() {
                        assert!(a.is_nan());
                    } else {
                        assert_eq!(a.to_bits(), b.to_bits(), "{line}");
                    }
                }
            }
        }
        assert_eq!(count, 24);
    }
}

#[test]
fn fp8_boundaries_geometry_and_f64_match_independent_native_results() {
    for (name, kind) in [("Cpu", DeviceType::Cpu), ("Gpu", DeviceType::Gpu)] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let stream = Stream::new(&device).unwrap();
        for line in include_str!("fixtures/mlx0325-fp8-boundaries.tsv")
            .lines()
            .skip(1)
        {
            let f: Vec<_> = line.split('\t').collect();
            if f[0] != name {
                continue;
            }
            let dtype = match f[2] {
                "float32" => DType::Float32,
                "float16" => DType::Float16,
                "bfloat16" => DType::BFloat16,
                "float64" => DType::Float64,
                _ => unreachable!(),
            };
            let shape: Vec<i32> = if f[3] == "-" {
                vec![]
            } else {
                f[3].split(',').map(|v| v.parse().unwrap()).collect()
            };
            let values: Vec<f64> = if f[5] == "-" {
                vec![]
            } else {
                f[5].split(',').map(|v| v.parse().unwrap()).collect()
            };
            let result = (|| -> Result<Array, Box<dyn std::error::Error>> {
                let input = if f[1] == "decode" {
                    Array::from_u8_slice(
                        &values.iter().map(|&v| v as u8).collect::<Vec<_>>(),
                        &shape,
                    )?
                } else if dtype == DType::Float64 {
                    interop::from_slice(&values, &shape)?
                } else {
                    ops::astype(
                        &Array::from_f32_slice(
                            &values.iter().map(|&v| v as f32).collect::<Vec<_>>(),
                            &shape,
                        )?,
                        dtype,
                        &stream,
                    )?
                };
                let input = if f[4] == "transpose" {
                    ops::indexing::transpose(&input, None, &stream)?
                } else {
                    input
                };
                let output = if f[1] == "decode" {
                    ops::fp8::from_fp8(&input, dtype, &stream)?
                } else {
                    ops::fp8::to_fp8(&input, &stream)?
                };
                output.eval()?;
                Ok(output)
            })();
            if f[6] == "ERROR" {
                assert!(result.is_err(), "{line}");
                continue;
            }
            // Alloy's pinned build.rs targets macOS 14. Native ConvertFP8
            // explicitly disables double kernels below deployment target 15.
            // Preserve that observable error rather than casting through F32.
            // This does not qualify F64 parity with the macOS-15 Python wheel.
            let legacy_double_capability = cfg!(target_os = "macos")
                && option_env!("ALLOY_MLX_MACOS_DEPLOYMENT_TARGET")
                    .unwrap_or("14.0")
                    .split('.')
                    .next()
                    .unwrap()
                    .parse::<u32>()
                    .unwrap()
                    < 15;
            if legacy_double_capability && dtype == DType::Float64 {
                assert!(result.is_err(), "macOS-14 FP8 F64 capability changed");
                continue;
            }
            let output = result.unwrap_or_else(|error| panic!("{line}: {error:?}"));
            let expected_shape: Vec<usize> = if f[4] == "transpose" {
                shape.iter().rev().map(|&v| v as usize).collect()
            } else {
                shape.iter().map(|&v| v as usize).collect()
            };
            assert_eq!(output.shape(), expected_shape, "{line}");
            assert_eq!(
                output.dtype(),
                if f[1] == "decode" {
                    dtype
                } else {
                    DType::Uint8
                }
            );
            let expected: Vec<f64> = if f[6] == "-" {
                vec![]
            } else {
                f[6].split(',').map(|v| v.parse().unwrap()).collect()
            };
            if f[1] == "encode" {
                assert_eq!(
                    interop::copy_to_host::<u8>(&output, &stream).unwrap(),
                    expected.iter().map(|&v| v as u8).collect::<Vec<_>>(),
                    "{line}"
                );
            } else {
                let actual: Vec<f64> = if dtype == DType::Float64 {
                    interop::copy_to_host(&output, &stream).unwrap()
                } else {
                    ops::to_vec_f32(
                        &ops::astype(&output, DType::Float32, &stream).unwrap(),
                        &stream,
                    )
                    .unwrap()
                    .into_iter()
                    .map(f64::from)
                    .collect()
                };
                assert_eq!(actual.len(), expected.len());
                for (a, b) in actual.iter().zip(expected) {
                    if b.is_nan() {
                        assert!(a.is_nan());
                    } else {
                        assert_eq!(a.to_bits(), b.to_bits(), "{line}");
                    }
                }
            }
        }
    }
}

#[test]
fn fp8_matches_all_independent_storage_codes_on_cpu_and_metal() {
    for (name, kind) in [("Cpu", DeviceType::Cpu), ("Gpu", DeviceType::Gpu)] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let stream = Stream::new(&device).unwrap();
        let codes: Vec<u8> = (0..=255).collect();
        for line in include_str!("fixtures/mlx0325-fp8.tsv").lines().skip(1) {
            let f: Vec<_> = line.split('\t').collect();
            if f[0] != name {
                continue;
            }
            let dtype = match f[1] {
                "float32" => DType::Float32,
                "float16" => DType::Float16,
                "bfloat16" => DType::BFloat16,
                "float64" => DType::Float64,
                _ => unreachable!(),
            };
            let input = Array::from_u8_slice(&codes, &[16, 16]).unwrap();
            let decoded = ops::fp8::from_fp8(&input, dtype, &stream).unwrap();
            drop(input);
            if dtype == DType::Float64
                && cfg!(target_os = "macos")
                && option_env!("ALLOY_MLX_MACOS_DEPLOYMENT_TARGET")
                    .unwrap_or("14.0")
                    .split('.')
                    .next()
                    .unwrap()
                    .parse::<u32>()
                    .unwrap()
                    < 15
            {
                assert!(decoded.eval().is_err());
                continue;
            }
            assert_eq!(decoded.dtype(), dtype);
            assert_eq!(decoded.shape(), vec![16, 16]);
            let actual = ops::to_vec_f32(
                &ops::astype(&decoded, DType::Float32, &stream).unwrap(),
                &stream,
            )
            .unwrap();
            for (a, expected) in actual.iter().zip(f[2].split(',')) {
                let b: f32 = expected.parse().unwrap();
                if b.is_nan() {
                    assert!(a.is_nan());
                } else {
                    assert_eq!(a.to_bits(), b.to_bits(), "{name} {} {expected}", f[1]);
                }
            }
            let encoded = ops::fp8::to_fp8(&decoded, &stream).unwrap();
            assert_eq!(encoded.dtype(), DType::Uint8);
            let expected: Vec<u8> = f[3].split(',').map(|v| v.parse().unwrap()).collect();
            assert_eq!(
                interop::copy_to_host::<u8>(&encoded, &stream).unwrap(),
                expected
            );
        }
        let floats = Array::from_f32_slice(&[1.], &[1]).unwrap();
        let bytes = Array::from_u8_slice(&[0], &[1]).unwrap();
        assert!(ops::fp8::from_fp8(&floats, DType::Float32, &stream).is_err());
        assert!(ops::fp8::from_fp8(&bytes, DType::Int32, &stream).is_err());
        assert!(ops::fp8::to_fp8(&bytes, &stream).is_err());
    }
}
