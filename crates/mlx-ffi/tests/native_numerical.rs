//! Independent MLX 0.32.5 Python reference cases. Fixture generation and its
//! upstream comparison policy are pinned in scripts/mlx_reference_fixtures.py.
use mlx_ffi::{
    Array, DType, Device, DeviceType, Stream,
    ops::{self, native},
};

fn dtype(name: &str) -> DType {
    match name {
        "float32" => DType::Float32,
        "float16" => DType::Float16,
        "bfloat16" => DType::BFloat16,
        "int32" => DType::Int32,
        "uint32" => DType::Uint32,
        "bool_" | "bool" => DType::Bool,
        other => panic!("unrecognized fixture dtype {other}"),
    }
}

fn shape(text: &str) -> Vec<i32> {
    if text == "-" {
        Vec::new()
    } else {
        text.split(',').map(|n| n.parse().unwrap()).collect()
    }
}

fn numbers(text: &str) -> Vec<f32> {
    text.split(',').map(|n| n.parse().unwrap()).collect()
}

fn input(kind: &str, dims: &str, values: &str, stream: &Stream) -> Array {
    let array = Array::from_f32_slice(&numbers(values), &shape(dims)).unwrap();
    ops::astype(&array, dtype(kind), stream).unwrap()
}

#[test]
fn dtype_general_operations_match_independent_mlx0325_reference() {
    let fixtures = include_str!("fixtures/mlx0325.tsv");
    assert!(fixtures.starts_with("# MLX 0.32.5 independent Python reference"));
    for backend in [DeviceType::Cpu, DeviceType::Gpu] {
        let device = Device::new(backend, 0).unwrap();
        if !device.is_available().unwrap() {
            eprintln!("unavailable reference comparison backend: {backend:?}");
            continue;
        }
        let stream = Stream::new(&device).unwrap();
        let mut count = 0;
        let mut seen = std::collections::BTreeSet::new();
        for line in fixtures
            .lines()
            .filter(|l| !l.starts_with('#') && !l.is_empty())
        {
            let columns: Vec<_> = line.split('\t').collect();
            assert_eq!(columns.len(), 10);
            let a = input(columns[1], columns[2], columns[3], &stream);
            let b = input(columns[4], columns[5], columns[6], &stream);
            let output = if columns[0] == "add" {
                native::add(&a, &b, &stream)
            } else if let Some(op) = native::Unary::from_name(columns[0]) {
                op.apply(&a, &stream)
            } else if let Some(op) = native::Binary::from_name(columns[0]) {
                op.apply(&a, &b, &stream)
            } else {
                panic!("unimplemented fixture operation {}", columns[0])
            }
            .unwrap();
            seen.insert(columns[0]);
            assert_eq!(output.dtype(), dtype(columns[7]), "{backend:?}: {line}");
            assert_eq!(
                output.shape(),
                shape(columns[8])
                    .iter()
                    .map(|&n| n as usize)
                    .collect::<Vec<_>>()
            );
            // Explicit diagnostic readback only. Production operations retain
            // their original native dtype and do not materialize host vectors.
            let contiguous = native::contiguous(&output, &stream).unwrap();
            contiguous.eval().unwrap();
            stream.synchronize().unwrap();
            if matches!(output.dtype(), DType::Bool | DType::Int32 | DType::Uint32) {
                let values: Vec<i64> = match output.dtype() {
                    DType::Bool => contiguous
                        .data_bool()
                        .unwrap()
                        .iter()
                        .map(|&v| i64::from(v))
                        .collect(),
                    DType::Int32 => contiguous
                        .data_i32()
                        .unwrap()
                        .iter()
                        .map(|&v| i64::from(v))
                        .collect(),
                    DType::Uint32 => contiguous
                        .data_u32()
                        .unwrap()
                        .iter()
                        .map(|&v| i64::from(v))
                        .collect(),
                    _ => unreachable!(),
                };
                let expected: Vec<i64> =
                    columns[9].split(',').map(|v| v.parse().unwrap()).collect();
                assert_eq!(values, expected, "{backend:?}: {line}");
                count += 1;
                continue;
            }
            let values = ops::to_vec_f32(
                &ops::astype(&output, DType::Float32, &stream).unwrap(),
                &stream,
            )
            .unwrap();
            let expected = numbers(columns[9]);
            assert_eq!(values.len(), expected.len());
            let (atol, rtol) = match output.dtype() {
                DType::Float32 => (1e-6, 1e-5),
                DType::Float16 => (1e-3, 1e-3),
                DType::BFloat16 => (1e-2, 1e-2),
                other => panic!("missing frozen policy for {other:?}"),
            };
            for (actual, reference) in values.iter().zip(expected) {
                assert!(
                    *actual == reference
                        || (actual.is_nan() && reference.is_nan())
                        || (actual - reference).abs() <= atol + rtol * reference.abs(),
                    "{backend:?}: {line}: {actual} != {reference}"
                );
            }
            count += 1;
        }
        let expected_count: usize = fixtures
            .lines()
            .find_map(|l| l.strip_prefix("# cases:"))
            .unwrap()
            .parse()
            .unwrap();
        assert_eq!(
            count, expected_count,
            "fixtures must not be silently skipped"
        );
        for name in native::Unary::ALL
            .iter()
            .map(|op| op.name())
            .chain(native::Binary::ALL.iter().map(|op| op.name()))
        {
            assert!(seen.contains(name), "no conformance fixture for {name}");
        }
        eprintln!("{backend:?}: {count} independent reference cases passed");
    }
}

#[test]
fn native_broadcast_failure_returns_error_and_recovers() {
    let cpu = Device::new(DeviceType::Cpu, 0).unwrap();
    let stream = Stream::new(&cpu).unwrap();
    let a = Array::from_f32_slice(&[1.; 4], &[2, 2]).unwrap();
    let bad = Array::from_f32_slice(&[1.; 3], &[3]).unwrap();
    assert!(native::add(&a, &bad, &stream).is_err());
    let scalar = Array::from_f32(2.).unwrap();
    assert_eq!(
        ops::to_vec_f32(&native::add(&a, &scalar, &stream).unwrap(), &stream).unwrap(),
        [3.; 4]
    );
}
