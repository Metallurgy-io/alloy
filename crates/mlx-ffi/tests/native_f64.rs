use mlx_ffi::{
    Array, DType, Device, DeviceType, Stream, interop,
    ops::{
        self, creation, indexing, linalg,
        native::{Binary as B, Reduction as R, Unary as U},
        statistics,
    },
};

#[test]
fn f64_operation_values_and_backend_refusals_match_pinned_reference() {
    let cpu = Device::new(DeviceType::Cpu, 0).unwrap();
    let cpu_stream = Stream::new(&cpu).unwrap();
    let gpu = Device::new(DeviceType::Gpu, 0).unwrap();
    let gpu_stream = gpu
        .is_available()
        .unwrap()
        .then(|| Stream::new(&gpu).unwrap());
    let a = Array::from_f64_slice(
        &[1. + f64::EPSILON, 2., 3., 4. + 4. * f64::EPSILON],
        &[2, 2],
    )
    .unwrap();
    let b = Array::from_f64_slice(&[2., 0.5, 1., 2.], &[2, 2]).unwrap();
    let mut counts = [0, 0];
    for line in include_str!("fixtures/mlx0325-f64.tsv")
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
    {
        let f: Vec<_> = line.split('\t').collect();
        let (stream, backend) = if f[0] == "cpu" {
            (&cpu_stream, 0)
        } else if let Some(stream) = &gpu_stream {
            (stream, 1)
        } else {
            continue;
        };
        let one = |r: ops::OperationResult<Array>| r.map(|a| vec![a]);
        let pair = |r: ops::OperationResult<(Array, Array)>| r.map(|(a, b)| vec![a, b]);
        let result = match f[1] {
            "abs" => one(U::Abs.apply(&a, stream)),
            "negative" => one(U::Negative.apply(&a, stream)),
            "sin" => one(U::Sin.apply(&a, stream)),
            "exp" => one(U::Exp.apply(&a, stream)),
            "log" => one(U::Log.apply(&a, stream)),
            "sqrt" => one(U::Sqrt.apply(&a, stream)),
            "add" => one(B::Add.apply(&a, &b, stream)),
            "multiply" => one(B::Multiply.apply(&a, &b, stream)),
            "divide" => one(B::Divide.apply(&a, &b, stream)),
            "matmul" => one(B::Matmul.apply(&a, &b, stream)),
            "sum" => one(R::Sum.apply(&a, Some(&[-1]), false, stream)),
            "mean" => one(R::Mean.apply(&a, Some(&[-1]), false, stream)),
            "logsumexp" => one(R::Logsumexp.apply(&a, Some(&[-1]), false, stream)),
            "cumsum" => one(indexing::cumsum(&a, Some(-1), false, true, None, stream)),
            "cumprod" => one(indexing::cumprod(&a, Some(-1), false, true, None, stream)),
            "var" => one(statistics::variance(&a, Some(&[-1]), false, 0, stream)),
            "std" => one(statistics::standard_deviation(
                &a,
                Some(&[-1]),
                false,
                0,
                stream,
            )),
            "det" => one(linalg::det(&a, stream)),
            "inv" => one(linalg::inv(&a, stream)),
            "qr" => pair(linalg::qr(&a, stream)),
            "eigh" => pair(linalg::eigh(&a, linalg::Triangle::Lower, stream)),
            "svd" => linalg::svd(&a, true, stream),
            "transpose" => one(indexing::transpose(&a, None, stream)),
            "reshape" => one(indexing::reshape(&a, &[4], stream)),
            "arange" => one(creation::arange(0., 1., 0.25, DType::Float64, stream)),
            "linspace" => one(creation::linspace(0., 1., 5, true, DType::Float64, stream)),
            other => panic!("{other}"),
        }
        .and_then(|arrays| {
            for a in &arrays {
                a.eval()?;
            }
            Ok(arrays)
        });
        if f[2] == "ERROR" {
            assert!(result.is_err(), "expected native refusal:{line}");
        } else {
            let result = result.unwrap_or_else(|e| {
                panic!("{e};{};{line}", mlx_ffi::attention::native_error_message())
            });
            let expected: Vec<_> = f[2].split(';').collect();
            assert_eq!(result.len(), expected.len());
            for (a, e) in result.iter().zip(expected) {
                let e: Vec<_> = e.split(':').collect();
                assert_eq!(e[0], "float64");
                assert_eq!(a.dtype(), DType::Float64);
                let shape: Vec<usize> = if e[1] == "-" {
                    vec![]
                } else {
                    e[1].split(',').map(|v| v.parse().unwrap()).collect()
                };
                assert_eq!(a.shape(), shape);
                let actual = interop::copy_to_host::<f64>(a, &cpu_stream).unwrap();
                let expected: Vec<f64> = e[2].split(',').map(|v| v.parse().unwrap()).collect();
                assert_eq!(actual.len(), expected.len());
                for (actual, expected) in actual.iter().zip(expected) {
                    assert!(
                        *actual == expected
                            || (actual.is_nan() && expected.is_nan())
                            || (actual.is_finite()
                                && expected.is_finite()
                                && (actual - expected).abs() <= 2e-14 + expected.abs() * 2e-13),
                        "{actual} vs{expected};{line}"
                    );
                }
            }
        }
        counts[backend] += 1;
    }
    assert_eq!(counts, [26, if gpu_stream.is_some() { 26 } else { 0 }]);
    let x = Array::from_f64_slice(&[1. + f64::EPSILON], &[1]).unwrap();
    let epsilon = Array::from_f64_slice(&[f64::EPSILON], &[1]).unwrap();
    let result = B::Add.apply(&x, &epsilon, &cpu_stream).unwrap();
    let value = interop::copy_to_host::<f64>(&result, &cpu_stream).unwrap();
    assert_eq!(value[0].to_bits(), (1. + 2. * f64::EPSILON).to_bits());
}
