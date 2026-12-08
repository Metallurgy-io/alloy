//! Original NVFP4 activation fixtures from pinned independent Four Over Six.
//! These checks do not establish original weight/projection/model conformance.
use mlx_ffi::{
    Array, DType, Device, DeviceType,
    execution::ExecutionContext,
    ops::{self, quantization},
};

fn floats(field: &str) -> Vec<f32> {
    field
        .split(',')
        .map(|value| value.parse().unwrap())
        .collect()
}

#[test]
fn original_nvfp4_outer_scale_epilogue_preserves_bf16_midpoint() {
    let fields: Vec<_> = include_str!("fixtures/inkling-original-nvfp4-epilogue.tsv")
        .trim()
        .split('\t')
        .collect();
    assert_eq!(fields.len(), 6);
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let context = ExecutionContext::for_device(&device).unwrap();
        let stream = context.stream();
        let input = Array::from_f32_slice(&floats(fields[0]).repeat(2), &[2, 32]).unwrap();
        let input = ops::astype(&input, DType::BFloat16, stream).unwrap();
        let words: Vec<u32> = fields[1].split(',').map(|v| v.parse().unwrap()).collect();
        let weight = Array::from_u32_slice(&words.repeat(2), &[2, 64, 4]).unwrap();
        let scales = Array::from_f32_slice(&floats(fields[2]).repeat(2), &[2, 64, 2]).unwrap();
        let scales = ops::astype(&scales, DType::Uint8, stream).unwrap();
        let amax = Array::from_f32_slice(&floats(fields[3]).repeat(2), &[2]).unwrap();
        let denominator = Array::from_f32_slice(&floats(fields[4]), &[1]).unwrap();
        let output = quantization::OriginalProjection::Nvfp4 {
            weight: &weight,
            scales: &scales,
            amax: &amax,
            denominator: &denominator,
        }
        .apply_bf16(&input, &context)
        .unwrap();
        let output = ops::astype(&output, DType::Float32, stream).unwrap();
        let actual = ops::to_vec_f32(&output, stream).unwrap();
        assert_eq!(
            actual[25],
            floats(fields[5])[0],
            "{kind:?}: original epilogue midpoint"
        );
    }
}

#[test]
fn original_projection_activation_diagnostic() {
    let text = include_str!("fixtures/inkling-original-down-activation.tsv");
    let device = Device::new(DeviceType::Cpu, 0).unwrap();
    let context = ExecutionContext::for_device(&device).unwrap();
    for (row, line) in text.lines().enumerate() {
        let (input, expected) = line.split_once('\t').unwrap();
        let input = floats(input);
        let expected = floats(expected);
        let x = Array::from_f32_slice(&input, &[1, input.len() as i32]).unwrap();
        let q = quantization::nvfp4_mae(&x, &context).unwrap();
        let actual = ops::to_vec_f32(q.decoded(), context.stream()).unwrap();
        let differences: Vec<_> = actual
            .iter()
            .zip(&expected)
            .enumerate()
            .filter(|(_, (a, b))| a != b)
            .collect();
        eprintln!("activation row={row} differences={differences:?}");
        assert_eq!(actual, expected, "quantized activation row {row}");
    }
}

#[test]
fn shared_packed_float_decode_preserves_native_values_on_both_backends() {
    use quantization::{PackedFloatFormat as Format, dequantize_block_scaled};
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let context = ExecutionContext::for_device(&device).unwrap();
        // Native CPU NVFP4 fallback reshapes packed words in groups of four.
        let weights =
            Array::from_u32_slice(&[0x76543210, 0xfedcba98, 0x76543210, 0xfedcba98], &[2, 2])
                .unwrap();
        let scales = ops::astype(
            &Array::from_u32_slice(&[0x38; 2], &[2, 1]).unwrap(),
            DType::Uint8,
            context.stream(),
        )
        .unwrap();
        let decoded = dequantize_block_scaled(
            &weights,
            &scales,
            Format::Nvfp4,
            DType::Float32,
            context.stream(),
        )
        .unwrap_or_else(|error| {
            panic!(
                "{kind:?}: {error}; {}",
                mlx_ffi::attention::native_error_message()
            )
        });
        assert_eq!(
            ops::to_vec_f32(&decoded, context.stream()).unwrap(),
            [
                0., 0.5, 1., 1.5, 2., 3., 4., 6., -0., -0.5, -1., -1.5, -2., -3., -4., -6.
            ]
            .repeat(2)
        );
        let weights = Array::from_u32_slice(&[0xc0403800; 8], &[1, 8]).unwrap();
        let scales = ops::astype(
            &Array::from_u32_slice(&[127], &[1, 1]).unwrap(),
            DType::Uint8,
            context.stream(),
        )
        .unwrap();
        let decoded = dequantize_block_scaled(
            &weights,
            &scales,
            Format::Mxfp8,
            DType::Float32,
            context.stream(),
        )
        .unwrap();
        assert_eq!(
            ops::to_vec_f32(&decoded, context.stream()).unwrap(),
            [0., 1., 2., -2.].repeat(8)
        );
    }
}

#[test]
fn original_packed_decode_and_projection_match_independent_references() {
    use ops::{
        indexing::{self, Indices},
        native::Binary,
    };
    use quantization::{OriginalProjection, PackedFloatFormat as Format, dequantize_block_scaled};
    let fixture = include_str!("fixtures/inkling-original-projection.tsv");
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let context = ExecutionContext::for_device(&device).unwrap();
        let stream = context.stream();
        let mut cases = 0;
        for line in fixture
            .lines()
            .filter(|line| !line.starts_with('#') && !line.is_empty())
        {
            let f: Vec<_> = line.split('\t').collect();
            assert_eq!(f.len(), 13);
            let k: usize = f[3].parse().unwrap();
            let n: usize = f[4].parse().unwrap();
            let nvfp4 = f[1] == "nvfp4";
            let format = if nvfp4 {
                Format::Nvfp4
            } else {
                assert_eq!(f[1], "mxfp8");
                Format::Mxfp8
            };
            let words: Vec<u32> = f[6].split(',').map(|v| v.parse().unwrap()).collect();
            let weight = Array::from_u32_slice(
                &words,
                &[3, n as i32, (k / if nvfp4 { 8 } else { 4 }) as i32],
            )
            .unwrap();
            let scales = Array::from_f32_slice(
                &floats(f[7]),
                &[3, n as i32, (k / if nvfp4 { 16 } else { 32 }) as i32],
            )
            .unwrap();
            let scales = ops::astype(&scales, DType::Uint8, stream).unwrap();
            let amax = if nvfp4 {
                Some(Array::from_f32_slice(&floats(f[8]), &[3]).unwrap())
            } else {
                None
            };
            let denominator = Array::from_f32_slice(&floats(f[9]), &[1]).unwrap();
            let mut decoded =
                dequantize_block_scaled(&weight, &scales, format, DType::Float32, stream).unwrap();
            if let Some(amax) = &amax {
                let ratio = Binary::Divide.apply(amax, &denominator, stream).unwrap();
                decoded = Binary::Multiply
                    .apply(
                        &decoded,
                        &indexing::reshape(&ratio, &[3, 1, 1], stream).unwrap(),
                        stream,
                    )
                    .unwrap();
            }
            let decoded = ops::to_vec_f32(&decoded, stream).unwrap();
            let expected = floats(f[11]);
            assert_eq!(decoded.len(), expected.len());
            for (index, (actual, expected)) in decoded.iter().zip(expected).enumerate() {
                assert!(
                    (actual - expected).abs() <= 1e-6 + expected.abs() * 1e-5,
                    "{} {kind:?} decoded[{index}] actual={actual} expected={expected}",
                    f[0]
                );
            }
            let order: Vec<u32> = f[10].split(',').map(|v| v.parse().unwrap()).collect();
            let rows = order.len();
            let indices = Indices::checked(
                Array::from_u32_slice(&order, &[rows as i32]).unwrap(),
                3,
                stream,
            )
            .unwrap();
            let weight = indexing::take(&weight, &indices, Some(0), stream).unwrap();
            let scales = indexing::take(&scales, &indices, Some(0), stream).unwrap();
            let amax = amax.map(|a| indexing::take(&a, &indices, Some(0), stream).unwrap());
            let projection = match &amax {
                Some(amax) => OriginalProjection::Nvfp4 {
                    weight: &weight,
                    scales: &scales,
                    amax,
                    denominator: &denominator,
                },
                None => OriginalProjection::Mxfp8 {
                    weight: &weight,
                    scales: &scales,
                },
            };
            let input = Array::from_f32_slice(&floats(f[5]), &[rows as i32, k as i32]).unwrap();
            let dtype = match f[2] {
                "float32" => DType::Float32,
                "bfloat16" => DType::BFloat16,
                name => panic!("{name}"),
            };
            let input = ops::astype(&input, dtype, stream).unwrap();
            let output = projection.apply_bf16(&input, &context).unwrap();
            assert_eq!(output.dtype(), DType::BFloat16);
            assert_eq!(output.shape(), [rows, n]);
            let output = ops::astype(&output, DType::Float32, stream).unwrap();
            let actual = ops::to_vec_f32(&output, stream).unwrap();
            let expected = floats(f[12]);
            let max_abs = expected.iter().map(|v| v.abs()).fold(0f32, f32::max);
            for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
                assert!(
                    (actual - expected).abs() <= 1e-3 * max_abs + 1e-2 * expected.abs(),
                    "{} {kind:?} projection[{index}] actual={actual} expected={expected}",
                    f[0]
                );
            }
            cases += 1;
        }
        assert_eq!(cases, 12);
    }
}

#[test]
fn packed_decode_rejects_unsafe_dimension_arithmetic_before_native_work() {
    use quantization::{PackedFloatFormat as Format, dequantize_block_scaled};
    let context = ExecutionContext::mlx_default().unwrap();
    let width = i32::MAX as usize / 32 + 1;
    // Broadcast constructs metadata over a scalar; no giant allocation/eval.
    let virtual_weight =
        ops::broadcast_to(&Array::from_f32(0.).unwrap(), &[1, width], context.stream()).unwrap();
    let virtual_weight =
        ops::native::bitcast_32(&virtual_weight, DType::Uint32, context.stream()).unwrap();
    let scales = ops::astype(
        &Array::from_u32_slice(&[127], &[1, 1]).unwrap(),
        DType::Uint8,
        context.stream(),
    )
    .unwrap();
    assert!(matches!(
        dequantize_block_scaled(
            &virtual_weight,
            &scales,
            Format::Nvfp4,
            DType::Float32,
            context.stream()
        ),
        Err(ops::OperationError::InvalidInput(
            "packed decode metadata exceeds native dimension arithmetic"
        ))
    ));
}

#[test]
fn packed_float_output_dtypes_and_outer_metadata_are_explicit() {
    use quantization::{OriginalProjection, PackedFloatFormat as Format, dequantize_block_scaled};
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let context = ExecutionContext::for_device(&device).unwrap();
        let stream = context.stream();
        let weights =
            Array::from_u32_slice(&[0x76543210, 0xfedcba98, 0x76543210, 0xfedcba98], &[1, 4])
                .unwrap();
        let scales = ops::astype(
            &Array::from_u32_slice(&[127], &[1, 1]).unwrap(),
            DType::Uint8,
            stream,
        )
        .unwrap();
        let expected = [
            0., 0.5, 1., 1.5, 2., 3., 4., 6., -0., -0.5, -1., -1.5, -2., -3., -4., -6.,
        ]
        .repeat(2);
        for dtype in [DType::Float32, DType::Float16, DType::BFloat16] {
            let output =
                dequantize_block_scaled(&weights, &scales, Format::Mxfp4, dtype, stream).unwrap();
            assert_eq!(output.dtype(), dtype);
            let output = ops::astype(&output, DType::Float32, stream).unwrap();
            assert_eq!(ops::to_vec_f32(&output, stream).unwrap(), expected);
        }
        let nv_scales = ops::astype(
            &Array::from_u32_slice(&[0x38; 2], &[1, 2]).unwrap(),
            DType::Uint8,
            stream,
        )
        .unwrap();
        let amax = Array::from_f32_slice(&[1.], &[1]).unwrap();
        let input = Array::from_f32_slice(&[1.; 32], &[1, 32]).unwrap();
        for invalid in [0., -1., f32::NAN, f32::INFINITY] {
            let denominator = Array::from_f32(invalid).unwrap();
            let projection = OriginalProjection::Nvfp4 {
                weight: &weights,
                scales: &nv_scales,
                amax: &amax,
                denominator: &denominator,
            };
            assert!(projection.apply_bf16(&input, &context).is_err());
        }
        assert!(
            dequantize_block_scaled(&weights, &scales, Format::Mxfp4, DType::Uint32, stream)
                .is_err()
        );
    }
}

#[test]
fn native_bitcast_preserves_ieee_patterns_without_numerical_conversion() {
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let context = ExecutionContext::for_device(&device).unwrap();
        let patterns = [
            0, 0x80000000, 0x3f800000, 0x7fc00001, 0x00400000, 0x7f800000,
        ];
        let raw = Array::from_u32_slice(&patterns, &[2, 3]).unwrap();
        let viewed = ops::native::bitcast_32(&raw, DType::Float32, context.stream()).unwrap();
        let roundtrip = ops::native::bitcast_32(&viewed, DType::Uint32, context.stream()).unwrap();
        assert_eq!(roundtrip.shape(), [2, 3]);
        roundtrip.eval().unwrap();
        assert_eq!(roundtrip.data_u32().unwrap(), patterns);
        assert!(ops::native::bitcast_32(&raw, DType::Float16, context.stream()).is_err());
        let scalar = Array::from_f32(-0.).unwrap();
        let bits = ops::native::bitcast_32(&scalar, DType::Uint32, context.stream()).unwrap();
        bits.eval().unwrap();
        assert_eq!(bits.data_u32().unwrap(), [0x80000000]);
    }
}

#[test]
fn original_mxfp8_matches_pinned_kernel_cpu_adapter() {
    let fixture = include_str!("fixtures/inkling-original-mxfp8-activation.tsv");
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let context = ExecutionContext::for_device(&device).unwrap();
        let mut count = 0;
        for line in fixture
            .lines()
            .filter(|line| !line.starts_with('#') && !line.is_empty())
        {
            let fields: Vec<_> = line.split('\t').collect();
            assert_eq!(fields.len(), 7);
            let values = floats(fields[2]);
            let input = Array::from_f32_slice(&values, &[1, values.len() as i32]).unwrap();
            let dtype = match fields[1] {
                "float32" => DType::Float32,
                "bfloat16" => DType::BFloat16,
                other => panic!("{other}"),
            };
            let input = ops::astype(&input, dtype, context.stream()).unwrap();
            let quantized = quantization::mxfp8_round_up(&input, &context).unwrap();
            for (actual, field) in [
                (quantized.value_bytes(), 3),
                (quantized.scale_bytes(), 4),
                (quantized.values(), 5),
                (quantized.decoded(), 6),
            ] {
                let actual = ops::astype(actual, DType::Float32, context.stream()).unwrap();
                assert_eq!(
                    ops::to_vec_f32(&actual, context.stream()).unwrap(),
                    floats(fields[field]),
                    "{} {kind:?} field={field}",
                    fields[0]
                );
            }
            count += 1;
        }
        assert_eq!(count, 64);
    }
}

#[test]
fn original_mxfp8_refuses_invalid_shapes_dtypes_and_nonfinite_input() {
    let context = ExecutionContext::mlx_default().unwrap();
    for (values, shape) in [
        (vec![0.; 32], vec![32]),
        (vec![0.; 16], vec![1, 16]),
        (vec![], vec![0, 32]),
        (vec![f32::NAN; 32], vec![1, 32]),
        (vec![f32::INFINITY; 32], vec![1, 32]),
    ] {
        let input = Array::from_f32_slice(&values, &shape).unwrap();
        assert!(quantization::mxfp8_round_up(&input, &context).is_err());
    }
    let input = Array::from_u32_slice(&[0; 32], &[1, 32]).unwrap();
    assert!(quantization::mxfp8_round_up(&input, &context).is_err());
}

#[test]
fn original_nvfp4_activation_matches_independent_scale_and_packing_fixtures() {
    let fixture = include_str!("fixtures/inkling-original-nvfp4-activation.tsv");
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let context = ExecutionContext::for_device(&device).unwrap();
        let mut count = 0;
        for line in fixture
            .lines()
            .filter(|line| !line.starts_with('#') && !line.is_empty())
        {
            let fields: Vec<_> = line.split('\t').collect();
            assert_eq!(fields.len(), 8);
            let values = floats(fields[2]);
            let input = Array::from_f32_slice(&values, &[1, values.len() as i32]).unwrap();
            let dtype = match fields[1] {
                "float32" => DType::Float32,
                "bfloat16" => DType::BFloat16,
                other => panic!("{other}"),
            };
            let input = ops::astype(&input, dtype, context.stream()).unwrap();
            let quantized = quantization::nvfp4_mae(&input, &context).unwrap();
            for (actual, field) in [
                (quantized.amax(), 3),
                (quantized.packed(), 4),
                (quantized.scale_bytes(), 5),
                (quantized.scales(), 6),
            ] {
                let actual = ops::astype(actual, DType::Float32, context.stream()).unwrap();
                assert_eq!(
                    ops::to_vec_f32(&actual, context.stream()).unwrap(),
                    floats(fields[field]),
                    "{} {kind:?} field={field}",
                    fields[0]
                );
            }
            let actual = ops::to_vec_f32(quantized.decoded(), context.stream()).unwrap();
            let expected = floats(fields[7]);
            assert_eq!(actual.len(), expected.len());
            for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
                assert!(
                    (actual - expected).abs() <= 1e-6 + expected.abs() * 1e-5,
                    "{} {kind:?} decoded[{index}] actual={actual} expected={expected}",
                    fields[0]
                );
            }
            count += 1;
        }
        assert_eq!(count, 60);
    }
}

#[test]
fn original_nvfp4_activation_refuses_invalid_metadata_and_nonfinite_values() {
    let context = ExecutionContext::mlx_default().unwrap();
    for (values, shape) in [
        (vec![0.; 16], vec![16]),
        (vec![0.; 15], vec![1, 15]),
        (vec![], vec![0, 16]),
        (vec![f32::NAN; 16], vec![1, 16]),
        (vec![f32::INFINITY; 16], vec![1, 16]),
    ] {
        let input = Array::from_f32_slice(&values, &shape).unwrap();
        assert!(
            quantization::nvfp4_mae(&input, &context).is_err(),
            "shape={shape:?} input={values:?}"
        );
    }
}

#[test]
fn original_nvfp4_activation_scales_each_token_independently() {
    let fixture = include_str!("fixtures/inkling-original-nvfp4-activation.tsv");
    let cases: Vec<Vec<_>> = ["levels-32--12-float32", "levels-32-12-float32"]
        .iter()
        .map(|name| {
            fixture
                .lines()
                .find(|line| line.starts_with(&format!("{name}\t")))
                .unwrap()
                .split('\t')
                .collect()
        })
        .collect();
    for kind in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let context = ExecutionContext::for_device(&device).unwrap();
        let values: Vec<_> = cases.iter().flat_map(|case| floats(case[2])).collect();
        let input = Array::from_f32_slice(&values, &[2, 32]).unwrap();
        let quantized = quantization::nvfp4_mae(&input, &context).unwrap();
        for (actual, field) in [
            (quantized.amax(), 3),
            (quantized.packed(), 4),
            (quantized.scale_bytes(), 5),
            (quantized.scales(), 6),
        ] {
            let actual = ops::astype(actual, DType::Float32, context.stream()).unwrap();
            let expected: Vec<_> = cases.iter().flat_map(|case| floats(case[field])).collect();
            assert_eq!(
                ops::to_vec_f32(&actual, context.stream()).unwrap(),
                expected,
                "{kind:?} field={field}"
            );
        }
    }
}
