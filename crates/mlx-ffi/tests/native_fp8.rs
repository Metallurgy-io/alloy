use mlx_ffi::{Array, DType, Device, DeviceType, Stream, interop, ops};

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
            if cfg!(target_os = "macos") && dtype == DType::Float64 {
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
                _ => unreachable!(),
            };
            let input = Array::from_u8_slice(&codes, &[16, 16]).unwrap();
            let decoded = ops::fp8::from_fp8(&input, dtype, &stream).unwrap();
            drop(input);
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
