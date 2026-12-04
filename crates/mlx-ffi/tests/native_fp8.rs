use mlx_ffi::{Array, DType, Device, DeviceType, Stream, interop, ops};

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
