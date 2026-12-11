use mlx_ffi::ops::{extra, to_vec_f32};
use mlx_ffi::{Array, DType, Device, DeviceType, Stream};

fn cpu_stream() -> Stream {
    let cpu = Device::new(DeviceType::Cpu, 0).expect("cpu device");
    Stream::new(&cpu).expect("cpu stream")
}

#[test]
fn extra_ops_match_expected_contracts() {
    check_extra_ops(cpu_stream());
}

#[test]
fn extra_ops_match_expected_contracts_on_metal() {
    let gpu = Device::new(DeviceType::Gpu, 0).unwrap();
    if !gpu.is_available().unwrap() {
        return;
    }
    check_extra_ops(Stream::new(&gpu).unwrap());
}

fn check_extra_ops(stream: Stream) {
    let a = Array::from_f32_slice(&[1.0, 2.0, 3.0, 4.0], &[4]).unwrap();
    let b = Array::from_f32_slice(&[1.0, 2.00001, 3.0, 4.0], &[4]).unwrap();

    let allc = extra::allclose(&a, &b, 1e-4, 1e-4, false, &stream).unwrap();
    allc.eval().unwrap();
    assert_eq!(allc.dtype(), DType::Bool);
    assert_eq!(allc.data_bool().unwrap(), &[true]);

    let isc = extra::isclose(&a, &b, 1e-4, 1e-4, false, &stream).unwrap();
    isc.eval().unwrap();
    assert_eq!(isc.shape(), vec![4]);
    assert_eq!(isc.data_bool().unwrap(), &[true; 4]);

    let eq = extra::array_equal(&a, &a, false, &stream).unwrap();
    eq.eval().unwrap();
    assert_eq!(eq.dtype(), DType::Bool);
    assert_eq!(eq.data_bool().unwrap(), &[true]);
    let unequal = extra::array_equal(&a, &b, false, &stream).unwrap();
    unequal.eval().unwrap();
    assert_eq!(unequal.data_bool().unwrap(), &[false]);

    let min_v = Array::from_f32_slice(&[1.5], &[1]).unwrap();
    let max_v = Array::from_f32_slice(&[3.5], &[1]).unwrap();
    let clipped = extra::clip(&a, &min_v, &max_v, &stream).unwrap();
    assert_eq!(
        to_vec_f32(&clipped, &stream).unwrap(),
        vec![1.5, 2.0, 3.0, 3.5]
    );

    let conj = extra::conjugate(&a, &stream).unwrap();
    assert_eq!(
        to_vec_f32(&conj, &stream).unwrap(),
        vec![1.0, 2.0, 3.0, 4.0]
    );

    let two = Array::from_f32_slice(&[2.0], &[1]).unwrap();
    let (q, r) = extra::divmod(&a, &two, &stream).unwrap();
    assert_eq!(to_vec_f32(&q, &stream).unwrap(), vec![0.0, 1.0, 1.0, 2.0]);
    assert_eq!(to_vec_f32(&r, &stream).unwrap(), vec![1.0, 0.0, 1.0, 0.0]);

    let had = extra::hadamard_transform(&a, None, &stream).unwrap();
    had.eval().unwrap();
    assert_eq!(had.shape(), vec![4]);

    let nans =
        Array::from_f32_slice(&[f32::NAN, f32::INFINITY, -f32::INFINITY, 2.0], &[4]).unwrap();
    let clean = extra::nan_to_num(&nans, 0.0, Some(9.0), Some(-9.0), &stream).unwrap();
    assert_eq!(
        to_vec_f32(&clean, &stream).unwrap(),
        vec![0.0, 9.0, -9.0, 2.0]
    );

    let frac = Array::from_f32_slice(&[1.234, 2.678], &[2]).unwrap();
    let rnd = extra::round(&frac, 1, &stream).unwrap();
    let rnd_v = to_vec_f32(&rnd, &stream).unwrap();
    assert!((rnd_v[0] - 1.2).abs() < 1e-5 && (rnd_v[1] - 2.7).abs() < 1e-5);

    let lce = extra::logcumsumexp(&a, false, true, &stream).unwrap();
    lce.eval().unwrap();
    assert_eq!(lce.shape(), vec![4]);

    let rolled = extra::roll(&a, &[1], &stream).unwrap();
    assert_eq!(
        to_vec_f32(&rolled, &stream).unwrap(),
        vec![4.0, 1.0, 2.0, 3.0]
    );

    let tk = extra::topk(&a, 2, &stream).unwrap();
    let mut tk_v = to_vec_f32(&tk, &stream).unwrap();
    tk_v.sort_by(|x, y| x.total_cmp(y));
    assert_eq!(tk_v, vec![3.0, 4.0]);

    let lin = extra::linspace(0.0, 1.0, 5, DType::Float32, &stream).unwrap();
    assert_eq!(
        to_vec_f32(&lin, &stream).unwrap(),
        vec![0.0, 0.25, 0.5, 0.75, 1.0]
    );

    for w in [
        extra::bartlett(5, &stream).unwrap(),
        extra::blackman(5, &stream).unwrap(),
        extra::hamming(5, &stream).unwrap(),
        extra::hanning(5, &stream).unwrap(),
    ] {
        w.eval().unwrap();
        assert_eq!(w.shape(), vec![5]);
    }

    let x = Array::from_f32_slice(&[1.0, 2.0], &[2]).unwrap();
    let y = Array::from_f32_slice(&[3.0, 4.0], &[2]).unwrap();
    assert_eq!(
        to_vec_f32(&extra::concatenate(&[&x, &y], &stream).unwrap(), &stream).unwrap(),
        vec![1.0, 2.0, 3.0, 4.0]
    );
    let stacked = extra::stack(&[&x, &y], &stream).unwrap();
    assert_eq!(stacked.shape(), vec![2, 2]);
    let unstacked = extra::unstack(&stacked, &stream).unwrap();
    assert_eq!(unstacked.len(), 2);

    let zero = Array::from_f32_slice(&[0.0], &[]).unwrap();
    let padded = extra::pad(&x, &[0], &[1], &[1], &zero, c"constant", &stream).unwrap();
    assert_eq!(
        to_vec_f32(&padded, &stream).unwrap(),
        vec![0.0, 1.0, 2.0, 0.0]
    );

    let idx = Array::from_i32_slice(&[1, 0], &[2]).unwrap();
    let gathered = extra::gather(&x, &[&idx], &[0], &[1], &stream).unwrap();
    assert_eq!(to_vec_f32(&gathered, &stream).unwrap(), vec![2.0, 1.0]);

    let upd = Array::from_f32_slice(&[5.0, 6.0], &[2, 1]).unwrap();
    assert_eq!(
        to_vec_f32(
            &extra::scatter(&x, &[&idx], &upd, &[0], &stream).unwrap(),
            &stream
        )
        .unwrap(),
        vec![6.0, 5.0]
    );
    assert_eq!(
        to_vec_f32(
            &extra::scatter_add(&x, &[&idx], &upd, &[0], &stream).unwrap(),
            &stream
        )
        .unwrap(),
        vec![7.0, 7.0]
    );
    assert_eq!(
        to_vec_f32(
            &extra::scatter_max(&x, &[&idx], &upd, &[0], &stream).unwrap(),
            &stream
        )
        .unwrap(),
        vec![6.0, 5.0]
    );
    assert_eq!(
        to_vec_f32(
            &extra::scatter_min(&x, &[&idx], &upd, &[0], &stream).unwrap(),
            &stream
        )
        .unwrap(),
        vec![1.0, 2.0]
    );
    assert_eq!(
        to_vec_f32(
            &extra::scatter_prod(&x, &[&idx], &upd, &[0], &stream).unwrap(),
            &stream
        )
        .unwrap(),
        vec![6.0, 10.0]
    );

    let vals = Array::from_f32_slice(&[10.0, 20.0], &[2]).unwrap();
    assert_eq!(
        to_vec_f32(
            &extra::scatter_add_axis(&x, &idx, &vals, 0, &stream).unwrap(),
            &stream
        )
        .unwrap(),
        vec![21.0, 12.0]
    );
    assert_eq!(
        to_vec_f32(
            &extra::put_along_axis(&x, &idx, &vals, 0, &stream).unwrap(),
            &stream
        )
        .unwrap(),
        vec![20.0, 10.0]
    );

    let mask = Array::from_bool_slice(&[true, false], &[2]).unwrap();
    let src = Array::from_f32_slice(&[9.0, 8.0], &[2]).unwrap();
    assert_eq!(
        to_vec_f32(
            &extra::masked_scatter(&x, &mask, &src, &stream).unwrap(),
            &stream
        )
        .unwrap(),
        vec![9.0, 2.0]
    );

    let part = extra::partition(&a, 1, &stream).unwrap();
    part.eval().unwrap();
    assert_eq!(part.shape(), vec![4]);
    let argpart = extra::argpartition(&a, 1, &stream).unwrap();
    argpart.eval().unwrap();
    assert_eq!(argpart.shape(), vec![4]);

    let ss = extra::searchsorted(
        &a,
        &Array::from_f32_slice(&[2.5], &[1]).unwrap(),
        c"left",
        &stream,
    )
    .unwrap();
    ss.eval().unwrap();
    assert_eq!(ss.shape(), vec![1]);

    assert_eq!(
        to_vec_f32(&extra::diff(&a, 1, 0, &stream).unwrap(), &stream).unwrap(),
        vec![1.0, 1.0, 1.0]
    );
    assert_eq!(
        extra::unflatten(&a, 0, &[2, 2], &stream).unwrap().shape(),
        vec![2, 2]
    );
    let mg = extra::meshgrid(&[&x, &y], false, c"xy", &stream).unwrap();
    assert_eq!(mg.len(), 2);

    let dot = extra::einsum(c"i,i->", &[&x, &y], &stream).unwrap();
    assert_eq!(to_vec_f32(&dot, &stream).unwrap(), vec![11.0]);

    let cnz = extra::count_nonzero(&a, false, &stream).unwrap();
    cnz.eval().unwrap();
    let noe = extra::number_of_elements(&a, &[0], false, DType::Int32, &stream).unwrap();
    noe.eval().unwrap();

    let logits = Array::from_f32_slice(&[1.0, 2.0, 0.5, 0.5, 2.0, 1.0], &[2, 3]).unwrap();
    let targets = Array::from_i32_slice(&[1, 1], &[2]).unwrap();
    let ce = extra::fast_cross_entropy(&logits, &targets, &stream).unwrap();
    ce.eval().unwrap();
    assert_eq!(ce.shape(), vec![2]);

    let w = Array::from_f32_slice(&[0.1; 32], &[1, 32]).unwrap();
    let q_parts = extra::quantize(&w, Some(32), Some(4), c"affine", None, &stream).unwrap();
    assert_eq!(q_parts.len(), 3);

    let deps = extra::depends(&[&x], &[&y]).unwrap();
    assert_eq!(deps.len(), 1);
}
