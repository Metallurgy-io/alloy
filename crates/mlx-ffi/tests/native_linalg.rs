use mlx_ffi::{
    Array, Device, DeviceType, Stream,
    ops::{
        self,
        linalg::{self, Triangle},
    },
};

fn dtype(name: &str) -> mlx_ffi::DType {
    use mlx_ffi::DType as D;
    match name {
        "float32" => D::Float32,
        "float16" => D::Float16,
        "bfloat16" => D::BFloat16,
        "int32" => D::Int32,
        "uint32" => D::Uint32,
        "complex64" => D::Complex64,
        other => panic!("dtype {other}"),
    }
}
fn numbers(text: &str) -> Vec<f32> {
    if text == "-" {
        vec![]
    } else {
        text.split(',').map(|v| v.parse().unwrap()).collect()
    }
}
fn shape(text: &str) -> Vec<i32> {
    if text == "-" {
        vec![]
    } else {
        text.split(',').map(|v| v.parse().unwrap()).collect()
    }
}

#[test]
fn linalg_matches_independent_mlx0325_reference() {
    use mlx_ffi::ops::linalg::NormOrder as N;
    use mlx_ffi::ops::native::Unary as U;
    let mut count = 0;
    let cpu = Device::new(DeviceType::Cpu, 0).unwrap();
    let gpu = Device::new(DeviceType::Gpu, 0).unwrap();
    let cpu_stream = Stream::new(&cpu).unwrap();
    let gpu_stream = gpu
        .is_available()
        .unwrap()
        .then(|| Stream::new(&gpu).unwrap());
    for line in include_str!("fixtures/mlx0325-linalg.tsv")
        .lines()
        .filter(|line| !line.starts_with('#') && !line.is_empty())
    {
        let fields: Vec<_> = line.split('\t').collect();
        let kind = if fields[0] == "cpu" {
            DeviceType::Cpu
        } else {
            DeviceType::Gpu
        };
        let stream = match kind {
            DeviceType::Cpu => &cpu_stream,
            DeviceType::Gpu => {
                if let Some(stream) = &gpu_stream {
                    stream
                } else {
                    continue;
                }
            }
        };
        let input = Array::from_f32_slice(&numbers(fields[4]), &shape(fields[3])).unwrap();
        let input = ops::astype(&input, dtype(fields[2]), stream).unwrap();
        let one = |result: ops::OperationResult<Array>| result.map(|a| vec![a]);
        let pair = |result: ops::OperationResult<(Array, Array)>| result.map(|(a, b)| vec![a, b]);
        let result = match fields[1] {
            "cholesky_lower" => one(linalg::cholesky(&input, Triangle::Lower, stream)),
            "cholesky_upper" => one(linalg::cholesky(&input, Triangle::Upper, stream)),
            "cholesky_inv" => one(linalg::cholesky_inv(&input, Triangle::Lower, stream)),
            "tri_inv" => one(linalg::tri_inv(&input, Triangle::Lower, stream)),
            "inv" => one(linalg::inv(&input, stream)),
            "pinv" => one(linalg::pinv(&input, stream)),
            "det" => one(linalg::det(&input, stream)),
            "eigvals" => one(linalg::eigvals(&input, stream)),
            "eig" => pair(linalg::eig(&input, stream)),
            "eigh" => pair(linalg::eigh(&input, Triangle::Lower, stream)),
            "eigvalsh" => one(linalg::eigvalsh(&input, Triangle::Lower, stream)),
            "lu" => linalg::lu(&input, stream),
            "lu_factor" => pair(linalg::lu_factor(&input, stream)),
            "qr" => pair(linalg::qr(&input, stream)),
            "slogdet" => pair(linalg::slogdet(&input, stream)),
            "solve" => one(linalg::solve(&input, &input, stream)),
            "solve_triangular" => one(linalg::solve_triangular(
                &input,
                &input,
                Triangle::Lower,
                stream,
            )),
            "svd" => linalg::svd(&input, true, stream),
            "svd_values" => linalg::svd(&input, false, stream),
            "cross" => one(linalg::cross(&input, &input, -1, stream)),
            "norm" => one(linalg::norm(&input, N::Default, None, false, stream)),
            "norm_empty" => one(linalg::norm(&input, N::Default, Some(&[]), false, stream)),
            "norm_numeric" => one(linalg::norm(&input, N::Numeric(2.), None, false, stream)),
            "norm_frobenius" => one(linalg::norm(&input, N::Frobenius, None, false, stream)),
            "norm_nuclear" => one(linalg::norm(&input, N::Nuclear, None, false, stream)),
            op => panic!("{op}"),
        }
        .and_then(|arrays| {
            for a in &arrays {
                a.eval()?;
            }
            Ok(arrays)
        });
        if fields[5] == "ERROR" {
            assert!(result.is_err(), "expected error: {line}");
        } else {
            let result = result.unwrap_or_else(|e| {
                panic!(
                    "{e}: {}; {line}",
                    mlx_ffi::attention::native_error_message()
                )
            });
            let outputs: Vec<_> = fields[5].split(';').collect();
            assert_eq!(result.len(), outputs.len(), "{line}");
            for (actual, expected) in result.iter().zip(outputs) {
                let e: Vec<_> = expected.split(':').collect();
                assert_eq!(actual.dtype(), dtype(e[0]), "{line}");
                assert_eq!(
                    actual.shape(),
                    shape(e[1]).iter().map(|&v| v as usize).collect::<Vec<_>>(),
                    "{line}"
                );
                for (part, expected) in [(U::Real, e[2]), (U::Imag, e[3])] {
                    let array = part.apply(actual, stream).unwrap();
                    let array = ops::astype(&array, mlx_ffi::DType::Float32, stream).unwrap();
                    let values = ops::to_vec_f32(&array, stream).unwrap();
                    let expected = numbers(expected);
                    assert_eq!(values.len(), expected.len());
                    for (actual, expected) in values.iter().zip(expected) {
                        assert!(
                            (actual - expected).abs() <= 2e-5 + expected.abs() * 2e-5
                                || (actual.is_nan() && expected.is_nan()),
                            "{actual} vs {expected}: {line}"
                        );
                    }
                }
            }
        }
        count += 1;
    }
    assert_eq!(count, if gpu_stream.is_some() { 600 } else { 300 });
}

#[test]
fn cholesky_uses_explicit_native_placement_and_recovers_after_errors() {
    let cpu = Device::new(DeviceType::Cpu, 0).unwrap();
    let stream = Stream::new(&cpu).unwrap();
    let matrix = Array::from_f32_slice(&[4., 2., 2., 5.], &[2, 2]).unwrap();
    let lower = linalg::cholesky(&matrix, Triangle::Lower, &stream).unwrap();
    assert_eq!(ops::to_vec_f32(&lower, &stream).unwrap(), [2., 0., 1., 2.]);
    let upper = linalg::cholesky(&matrix, Triangle::Upper, &stream).unwrap();
    assert_eq!(ops::to_vec_f32(&upper, &stream).unwrap(), [2., 1., 0., 2.]);
    let invalid = Array::from_f32_slice(&[1., 2., 3.], &[3]).unwrap();
    assert!(linalg::cholesky(&invalid, Triangle::Lower, &stream).is_err());
    let gpu = Device::new(DeviceType::Gpu, 0).unwrap();
    if gpu.is_available().unwrap() {
        let gpu_stream = Stream::new(&gpu).unwrap();
        assert!(linalg::cholesky(&matrix, Triangle::Lower, &gpu_stream).is_err());
    }
    assert_eq!(
        ops::to_vec_f32(
            &linalg::cholesky(&matrix, Triangle::Lower, &stream).unwrap(),
            &stream
        )
        .unwrap(),
        [2., 0., 1., 2.]
    );
}
