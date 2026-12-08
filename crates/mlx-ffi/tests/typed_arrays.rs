use mlx_ffi::{
    Array, DType, Device, DeviceType, Error, Stream,
    ops::{self, indexing},
};

#[test]
fn explicit_copied_and_borrowed_interop_preserves_exact_dtype_and_storage() {
    use mlx_ffi::interop::{self, Bf16Bits, F16Bits};
    let device = Device::new(DeviceType::Cpu, 0).unwrap();
    let stream = Stream::new(&device).unwrap();
    let values = [i64::MIN, 9_007_199_254_740_993, -1, i64::MAX];
    let input = interop::from_slice(&values, &[2, 2]).unwrap();
    input.eval().unwrap();
    assert_eq!(interop::borrow::<i64>(&input).unwrap(), values);
    let view = indexing::transpose(&input, None, &stream).unwrap();
    let copied = interop::copy_to_host::<i64>(&view, &stream).unwrap();
    drop((input, view));
    assert_eq!(copied, [i64::MIN, -1, 9_007_199_254_740_993, i64::MAX]);
    let half = [F16Bits(0x8000), F16Bits(0x7e42)];
    let h = interop::from_slice(&half, &[2]).unwrap();
    assert_eq!(interop::copy_to_host::<F16Bits>(&h, &stream).unwrap(), half);
    assert!(interop::copy_to_host::<u16>(&h, &stream).is_err());
    let bf = [Bf16Bits(0x0001), Bf16Bits(0x7fc2)];
    let b = interop::from_slice(&bf, &[2]).unwrap();
    assert_eq!(interop::copy_to_host::<Bf16Bits>(&b, &stream).unwrap(), bf);
    let c = interop::from_slice(&[[1., 2.], [-3., -0.]], &[2]).unwrap();
    assert_eq!(
        interop::copy_to_host::<[f32; 2]>(&c, &stream).unwrap(),
        [[1., 2.], [-3., -0.]]
    );
}

#[test]
fn floating_storage_bits_and_complex_pairs_roundtrip_without_casts() {
    let half = [0x0000, 0x8000, 0x0001, 0x3c00, 0x7c00, 0x7e42];
    let bf = [0x0000, 0x8000, 0x0001, 0x3f80, 0x7f80, 0x7fc2];
    let h = {
        let source = half.to_vec();
        Array::from_f16_bits(&source, &[2, 3]).unwrap()
    };
    h.eval().unwrap();
    assert_eq!(h.dtype(), DType::Float16);
    assert_eq!(h.data_f16_bits().unwrap(), half);
    let b = Array::from_bf16_bits(&bf, &[2, 3]).unwrap();
    b.eval().unwrap();
    assert_eq!(b.dtype(), DType::BFloat16);
    assert_eq!(b.data_bf16_bits().unwrap(), bf);
    assert!(matches!(b.data_f16_bits(), Err(Error::DTypeMismatch)));
    let values = [
        [1. + f32::EPSILON, -0.],
        [f32::from_bits(1), f32::INFINITY],
        [f32::from_bits(0x7fc00042), -3.],
    ];
    let c = {
        let source = values.to_vec();
        Array::from_complex64_slice(&source, &[3]).unwrap()
    };
    c.eval().unwrap();
    assert_eq!(
        c.data_complex64()
            .unwrap()
            .iter()
            .flatten()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        values
            .iter()
            .flatten()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );
    assert!(Array::from_f16_bits(&half, &[5]).is_err());
    assert!(Array::from_bf16_bits(&bf, &[-1, 6]).is_err());
}

#[test]
fn exact_integer_and_boolean_copies_preserve_extremes_and_independent_lifetimes() {
    macro_rules! check {
        ($ty:ty,$new:ident,$data:ident,$dtype:ident,$values:expr) => {{
            let values: Vec<$ty> = $values;
            let array = {
                let source = values.clone();
                Array::$new(&source, &[2, 2]).unwrap()
            };
            array.eval().unwrap();
            assert_eq!(array.dtype(), DType::$dtype);
            assert_eq!(array.$data().unwrap(), values);
            let clone = array.clone();
            drop(array);
            assert_eq!(clone.$data().unwrap(), values);
            let scalar = Array::$new(&values[..1], &[]).unwrap();
            scalar.eval().unwrap();
            assert_eq!(scalar.$data().unwrap(), &values[..1]);
            let empty = Array::$new(&[], &[0, 3]).unwrap();
            empty.eval().unwrap();
            assert!(empty.$data().unwrap().is_empty());
            assert!(Array::$new(&values, &[-1, 4]).is_err());
            assert!(Array::$new(&values, &[3]).is_err());
        }};
    }
    check!(u8, from_u8_slice, data_u8, Uint8, vec![0, 1, 127, u8::MAX]);
    check!(
        u16,
        from_u16_slice,
        data_u16,
        Uint16,
        vec![0, 1, 32769, u16::MAX]
    );
    check!(
        u32,
        from_u32_slice,
        data_u32,
        Uint32,
        vec![0, 1, 16_777_217, u32::MAX]
    );
    check!(
        u64,
        from_u64_slice,
        data_u64,
        Uint64,
        vec![0, 1, 9_007_199_254_740_993, u64::MAX]
    );
    check!(
        i8,
        from_i8_slice,
        data_i8,
        Int8,
        vec![i8::MIN, -1, 0, i8::MAX]
    );
    check!(
        i16,
        from_i16_slice,
        data_i16,
        Int16,
        vec![i16::MIN, -1, 0, i16::MAX]
    );
    check!(
        i32,
        from_i32_slice,
        data_i32,
        Int32,
        vec![i32::MIN, -1, 16_777_217, i32::MAX]
    );
    check!(
        i64,
        from_i64_slice,
        data_i64,
        Int64,
        vec![i64::MIN, -1, 9_007_199_254_740_993, i64::MAX]
    );
    check!(
        bool,
        from_bool_slice,
        data_bool,
        Bool,
        vec![false, true, true, false]
    );
}

#[test]
fn typed_borrows_reject_noncontiguous_and_lazy_storage_without_implicit_eval() {
    let device = Device::new(DeviceType::Cpu, 0).unwrap();
    let stream = Stream::new(&device).unwrap();
    let input = Array::from_i64_slice(&[1, 2, 3, 4, 5, 6], &[2, 3]).unwrap();
    let transposed = indexing::transpose(&input, None, &stream).unwrap();
    assert!(!transposed.is_available().unwrap());
    assert!(matches!(transposed.data_i64(), Err(Error::NotEvaluated)));
    transposed.eval().unwrap();
    assert!(matches!(transposed.data_i64(), Err(Error::NotContiguous)));
    let contiguous = ops::native::contiguous(&transposed, &stream).unwrap();
    contiguous.eval().unwrap();
    assert_eq!(contiguous.data_i64().unwrap(), [1, 4, 2, 5, 3, 6]);
    assert!(matches!(contiguous.data_u64(), Err(Error::DTypeMismatch)));
}

#[test]
fn copied_f64_preserves_precision_and_borrow_validation() {
    let device = Device::new(DeviceType::Cpu, 0).unwrap();
    let stream = Stream::new(&device).unwrap();
    let values = [
        1. + f64::EPSILON,
        -0.,
        f64::MIN_POSITIVE,
        f64::from_bits(1),
        f64::INFINITY,
        f64::from_bits(0x7ff8000000000042),
    ];
    let array = Array::from_f64_slice(&values, &[2, 3]).unwrap();
    array.eval().unwrap();
    assert_eq!(array.dtype(), DType::Float64);
    assert_eq!(
        array
            .data_f64()
            .unwrap()
            .iter()
            .map(|x| x.to_bits())
            .collect::<Vec<_>>(),
        values.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );
    assert!(matches!(array.data_f32(), Err(Error::DTypeMismatch)));
    let transposed = indexing::transpose(&array, None, &stream).unwrap();
    transposed.eval().unwrap();
    assert!(matches!(transposed.data_f64(), Err(Error::NotContiguous)));
    assert!(Array::from_f64_slice(&values, &[3]).is_err());
    let lazy = indexing::reshape(&array, &[6], &stream).unwrap();
    if !lazy.is_available().unwrap() {
        assert!(matches!(lazy.data_f64(), Err(Error::NotEvaluated)));
    }
    let empty = Array::from_f64_slice(&[], &[0, 3]).unwrap();
    empty.eval().unwrap();
    assert!(empty.data_f64().unwrap().is_empty());
    let _ = ops::creation::ones(&[2], DType::Float64, &stream).unwrap();
}
