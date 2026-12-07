//! Compare generator outputs as raw words: no float32 conversion of random bits.
use mlx_ffi::{Array, DType, serialization};
use std::{ffi::CString, path::PathBuf};

#[test]
#[ignore = "requires ALLOY_MLX_IMPORT_GENERATORS independent exact-word fixtures"]
fn checked_generator_imports_match_independent_raw_words() {
    let root = PathBuf::from(std::env::var_os("ALLOY_MLX_IMPORT_GENERATORS").unwrap());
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
            let shape: Vec<i32> = fields[3].split(',').map(|s| s.parse().unwrap()).collect();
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
                dtype => panic!("unexpected {dtype:?}"),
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
    assert!(count == 121, "incomplete generator fixture set: {count}");
}

#[test]
#[ignore = "requires source-qualified Metal random-tail policy fixtures"]
fn checked_random_import_rejects_unbounded_metal_tail_before_execution() {
    let root = PathBuf::from(std::env::var_os("ALLOY_MLX_IMPORT_GENERATORS").unwrap());
    let manifest = std::fs::read_to_string(root.join("guarded.tsv")).unwrap();
    let mut count = 0;
    for line in manifest.lines() {
        let (name, state) = line.split_once('\t').unwrap();
        let file = CString::new(root.join(name).as_os_str().as_encoded_bytes()).unwrap();
        let error = match serialization::import_function(&file) {
            Ok(_) => panic!("accepted {name}"),
            Err(e) => e,
        };
        assert_eq!(
            error,
            serialization::ImportError::UnsupportedState(state.to_owned()),
            "{name}"
        );
        count += 1;
    }
    assert_eq!(count, 10);
}
