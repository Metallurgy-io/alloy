//! Compare View outputs as raw words: no float32 conversion of random bits.
use mlx_ffi::{Array, DType, serialization};
use std::{ffi::CString, path::PathBuf};

#[test]
#[ignore = "requires ALLOY_MLX_IMPORT_VIEWS independent exact-word fixtures"]
fn checked_view_imports_match_independent_raw_words() {
    let root = PathBuf::from(std::env::var_os("ALLOY_MLX_IMPORT_VIEWS").unwrap());
    let manifest = std::fs::read_to_string(root.join("outputs.tsv")).unwrap();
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
            let key: Vec<u32> = if fields[4] == "-" {
                vec![]
            } else {
                fields[4]
                    .split(',')
                    .map(|s| u32::from_str_radix(s, 16).unwrap())
                    .collect()
            };
            vec![Array::from_u32_slice(&key, &shape).unwrap()]
        };
        if !inputs.is_empty() {
            let wrong = Array::from_u32_slice(&[0], &[1]).unwrap();
            assert!(
                function.apply(&[wrong]).is_err(),
                "{} accepted wrong key signature",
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
                DType::Float32 => output
                    .data_f32()
                    .unwrap()
                    .iter()
                    .map(|x| x.to_bits() as u64)
                    .collect(),
                DType::Float64 => output
                    .data_f64()
                    .unwrap()
                    .iter()
                    .map(|x| x.to_bits())
                    .collect(),
                DType::Float16 => output
                    .data_f16_bits()
                    .unwrap()
                    .iter()
                    .map(|x| *x as u64)
                    .collect(),
                DType::BFloat16 => output
                    .data_bf16_bits()
                    .unwrap()
                    .iter()
                    .map(|x| *x as u64)
                    .collect(),
                DType::Uint8 => output
                    .data_u8()
                    .unwrap()
                    .iter()
                    .map(|x| *x as u64)
                    .collect(),
                DType::Uint16 => output
                    .data_u16()
                    .unwrap()
                    .iter()
                    .map(|x| *x as u64)
                    .collect(),
                DType::Uint32 => output
                    .data_u32()
                    .unwrap()
                    .iter()
                    .map(|x| *x as u64)
                    .collect(),
                DType::Uint64 => output.data_u64().unwrap().to_vec(),
                DType::Int8 => output
                    .data_i8()
                    .unwrap()
                    .iter()
                    .map(|x| *x as u8 as u64)
                    .collect(),
                DType::Int16 => output
                    .data_i16()
                    .unwrap()
                    .iter()
                    .map(|x| *x as u16 as u64)
                    .collect(),
                DType::Int32 => output
                    .data_i32()
                    .unwrap()
                    .iter()
                    .map(|x| *x as u32 as u64)
                    .collect(),
                DType::Int64 => output
                    .data_i64()
                    .unwrap()
                    .iter()
                    .map(|x| *x as u64)
                    .collect(),
                DType::Bool => output
                    .data_bool()
                    .unwrap()
                    .iter()
                    .map(|x| u64::from(*x))
                    .collect(),
                DType::Complex64 => output
                    .data_complex64()
                    .unwrap()
                    .iter()
                    .map(|x| x[0].to_bits() as u64 | ((x[1].to_bits() as u64) << 32))
                    .collect(),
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
    assert!(count == 31, "incomplete View fixture set: {count}");
}

#[test]
#[ignore = "requires exact View fixtures"]
fn checked_view_bool_rejects_runtime_bytes_and_recovers() {
    let root = PathBuf::from(std::env::var_os("ALLOY_MLX_IMPORT_VIEWS").unwrap());
    for backend in ["Cpu", "Gpu"] {
        let file = CString::new(
            root.join(format!("{backend}-View0.mlxfn"))
                .as_os_str()
                .as_encoded_bytes(),
        )
        .unwrap();
        let function = serialization::import_function(&file).unwrap();
        let bad = Array::from_u32_slice(&[2, 0, 0, 0], &[4]).unwrap();
        let error = function
            .apply(&[bad])
            .err()
            .expect("bad Boolean bytes accepted");
        assert!(
            error
                .to_string()
                .contains("Invalid Boolean view representation"),
            "{error}"
        );
        let good = Array::from_u32_slice(&[1, 0, 0, 0], &[4]).unwrap();
        let result = function.apply(&[good]).unwrap();
        result[0].eval().unwrap();
        assert_eq!(
            result[0].data_bool().unwrap(),
            &[
                true, false, false, false, false, false, false, false, false, false, false, false,
                false, false, false, false
            ]
        );
    }
}
