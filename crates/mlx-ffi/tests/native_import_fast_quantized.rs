//! Compare Metal fast and quantized imports against independent MLX 0.32.5 raw words.
use mlx_ffi::{Array, DType, Device, DeviceType, Stream, interop, serialization};
use std::{ffi::CString, path::PathBuf};

#[test]
#[ignore = "requires ALLOY_MLX_IMPORT_FAST_QUANTIZED independent exact-word fixtures"]
fn checked_fast_and_quantized_imports_match_independent_raw_words() {
    let root = PathBuf::from(std::env::var_os("ALLOY_MLX_IMPORT_FAST_QUANTIZED").unwrap());
    let manifest = std::fs::read_to_string(root.join("outputs.tsv")).unwrap();
    let readback = Stream::new(&Device::new(DeviceType::Cpu, 0).unwrap()).unwrap();
    let mut count = 0;
    for line in manifest.lines() {
        let fields: Vec<_> = line.split('\t').collect();
        assert_eq!(fields.len(), 4);
        let file = CString::new(root.join(fields[0]).as_os_str().as_encoded_bytes()).unwrap();
        let function =
            serialization::import_function(&file).unwrap_or_else(|e| panic!("{}: {e}", fields[0]));
        let shape: Vec<i32> = fields[1].split(',').map(|s| s.parse().unwrap()).collect();
        let input_bits: Vec<f32> = fields[2]
            .split(',')
            .map(|s| f32::from_bits(u32::from_str_radix(s, 16).unwrap()))
            .collect();
        let input = Array::from_f32_slice(&input_bits, &shape).unwrap();
        let wrong = Array::from_f32_slice(&[0.], &[1]).unwrap();
        assert!(
            function.apply(&[wrong]).is_err(),
            "{} accepted wrong input signature",
            fields[0]
        );
        let outputs = function
            .apply(&[input])
            .unwrap_or_else(|e| panic!("{}: {e}", fields[0]));
        let expected_specs: Vec<_> = fields[3].split(';').collect();
        assert_eq!(outputs.len(), expected_specs.len(), "{}", fields[0]);
        for (output, spec) in outputs.iter().zip(expected_specs) {
            let parts: Vec<_> = spec.split(':').collect();
            assert_eq!(parts.len(), 3);
            assert_eq!(output.dtype() as u32, parts[0].parse::<u32>().unwrap());
            let out_shape: Vec<usize> = parts[1].split(',').map(|s| s.parse().unwrap()).collect();
            assert_eq!(output.shape(), out_shape, "{}", fields[0]);
            output.eval().unwrap();
            let actual: Vec<u32> = match output.dtype() {
                DType::Float32 => interop::copy_to_host::<f32>(output, &readback)
                    .unwrap()
                    .iter()
                    .map(|x| x.to_bits())
                    .collect(),
                DType::Uint32 => interop::copy_to_host::<u32>(output, &readback).unwrap(),
                dtype => panic!("unexpected output {dtype:?}"),
            };
            let expected: Vec<u32> = parts[2]
                .split(',')
                .map(|s| u32::from_str_radix(s, 16).unwrap())
                .collect();
            assert_eq!(actual, expected, "{}", fields[0]);
        }
        count += 1;
    }
    assert_eq!(count, 9, "incomplete fast/quantized fixture set: {count}");
}
