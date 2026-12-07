//! Compare both complex components as exact bits after explicit typed readback.
use mlx_ffi::{Array, DType, Device, DeviceType, Stream, interop, serialization};
use std::{ffi::CString, path::PathBuf};

#[test]
#[ignore = "requires ALLOY_MLX_IMPORT_FFT independent exact-word fixtures"]
fn checked_fft_imports_match_independent_raw_words() {
    let root = PathBuf::from(std::env::var_os("ALLOY_MLX_IMPORT_FFT").unwrap());
    let manifest = std::fs::read_to_string(root.join("outputs.tsv")).unwrap();
    let readback = Stream::new(&Device::new(DeviceType::Cpu, 0).unwrap()).unwrap();
    let mut count = 0;
    for line in manifest.lines() {
        let fields: Vec<_> = line.split('\t').collect();
        assert_eq!(fields.len(), 6);
        let file = CString::new(root.join(fields[0]).as_os_str().as_encoded_bytes()).unwrap();
        let function =
            serialization::import_function(&file).unwrap_or_else(|e| panic!("{}: {e}", fields[0]));
        let inputs = if fields[3] == "none" {
            vec![]
        } else {
            let shape: Vec<i32> = if fields[3] == "-" {
                vec![]
            } else {
                fields[3].split(',').map(|s| s.parse().unwrap()).collect()
            };
            let input_bits: Vec<u32> = if fields[4] == "-" {
                vec![]
            } else {
                fields[4]
                    .split(',')
                    .map(|s| u32::from_str_radix(s, 16).unwrap())
                    .collect()
            };
            vec![
                Array::from_f32_slice(
                    &input_bits
                        .into_iter()
                        .map(f32::from_bits)
                        .collect::<Vec<_>>(),
                    &shape,
                )
                .unwrap(),
            ]
        };
        if !inputs.is_empty() {
            let wrong = Array::from_f32_slice(&[0.], &[1]).unwrap();
            assert!(
                function.apply(&[wrong]).is_err(),
                "{} accepted wrong input signature",
                fields[0]
            );
        }
        for _ in 0..2 {
            let outputs = function
                .apply(&inputs)
                .unwrap_or_else(|e| panic!("{}: {e}", fields[0]));
            assert_eq!(outputs.len(), 1);
            let output = &outputs[0];
            assert_eq!(output.dtype() as u32, fields[1].parse::<u32>().unwrap());
            let shape: Vec<usize> = if fields[2] == "-" {
                vec![]
            } else {
                fields[2].split(',').map(|s| s.parse().unwrap()).collect()
            };
            assert_eq!(output.shape(), shape);
            output.eval().unwrap();
            let actual: Vec<u64> = match output.dtype() {
                DType::Float32 => interop::copy_to_host::<f32>(output, &readback)
                    .unwrap()
                    .iter()
                    .map(|x| x.to_bits() as u64)
                    .collect(),
                DType::Complex64 => interop::copy_to_host::<[f32; 2]>(output, &readback)
                    .unwrap()
                    .iter()
                    .map(|x| x[0].to_bits() as u64 | ((x[1].to_bits() as u64) << 32))
                    .collect(),
                dtype => panic!("unexpected FFT output {dtype:?}"),
            };
            let expected: Vec<u64> = if fields[5] == "-" {
                vec![]
            } else {
                fields[5]
                    .split(',')
                    .map(|s| u64::from_str_radix(s, 16).unwrap())
                    .collect()
            };
            assert_eq!(actual, expected, "{}", fields[0]);
        }
        let retained = function.apply(&inputs).unwrap();
        drop(function);
        drop(inputs);
        retained[0].eval().unwrap();
        count += 1;
    }
    assert!(count == 40, "incomplete FFT fixture set: {count}");
}
