use mlx_ffi::{Array, Closure, Error, VectorArray, attention};

#[test]
fn copied_host_buffers_reject_out_of_bounds_shapes_before_native_reads() {
    for shape in [&[2][..], &[-1][..], &[i32::MAX, i32::MAX, i32::MAX][..]] {
        assert!(matches!(
            Array::from_f32_slice(&[1.], shape),
            Err(Error::InvalidShape)
        ));
        assert!(matches!(
            Array::from_u32_slice(&[1], shape),
            Err(Error::InvalidShape)
        ));
    }
    assert!(matches!(
        Array::from_f32_slice(&[], &[]),
        Err(Error::InvalidShape)
    ));
    assert_eq!(
        Array::from_f32_slice(&[1.], &[]).unwrap().shape(),
        Vec::<usize>::new()
    );
    assert_eq!(Array::from_u32_slice(&[], &[0]).unwrap().size(), 0);
}

#[test]
fn typed_data_views_validate_dtype_and_storage_layout() {
    use mlx_ffi::{DType, Device, DeviceType, Stream, ops};
    let stream = Stream::new(&Device::new(DeviceType::Cpu, 0).unwrap()).unwrap();
    let array = Array::from_f32_slice(&[1., 2., 3., 4.], &[2, 2]).unwrap();
    array.eval().unwrap();
    assert!(matches!(array.data_u32(), Err(Error::DTypeMismatch)));
    let transposed = ops::transpose(&array, &[1, 0], &stream).unwrap();
    transposed.eval().unwrap();
    assert!(matches!(transposed.data_f32(), Err(Error::NotContiguous)));
    let integer = ops::astype(&array, DType::Uint32, &stream).unwrap();
    integer.eval().unwrap();
    assert_eq!(integer.data_u32().unwrap(), [1, 2, 3, 4]);
    let scalar = Array::from_f32(2.).unwrap();
    scalar.eval().unwrap();
    assert_eq!(scalar.data_f32().unwrap(), [2.]);
}

#[test]
fn legacy_native_failure_and_callback_panic_return_errors_without_exit() {
    let values = VectorArray::from_arrays(&[Array::from_f32(3.).unwrap()]).unwrap();
    assert!(values.get(4).is_err());
    assert!(!attention::native_error_message().is_empty());
    assert_eq!(values.get(0).unwrap().size(), 1);
    let closure = Closure::wrap_fn(|_| panic!("intentional callback panic")).unwrap();
    assert!(closure.apply(&values).is_err());
    let succeeding = Closure::wrap_fn(|input| input.to_vec()).unwrap();
    assert_eq!(succeeding.apply(&values).unwrap().len(), 1);
}

#[test]
fn native_error_messages_preserve_literal_percent_sequences() {
    use mlx_ffi::{Device, DeviceType, Stream, bindings as sys};
    let stream = Stream::new(&Device::new(DeviceType::Cpu, 0).unwrap()).unwrap();
    let filename = c"/nonexistent/alloy-mlx-ffi-%s-%n.npy";
    let mut output = sys::mlx_array {
        ctx: std::ptr::null_mut(),
    };
    // SAFETY: NUL-terminated path, live stream and valid output slot. This
    // intentionally missing file exercises the native exception boundary.
    let status = unsafe { sys::mlx_load(&mut output, filename.as_ptr(), stream.as_raw()) };
    assert_ne!(status, 0);
    assert!(attention::native_error_message().contains("%s-%n"));
    if !output.ctx.is_null() {
        // SAFETY: the failed operation's partial output is uniquely owned here.
        unsafe {
            sys::mlx_array_free(output);
        }
    }
    assert_eq!(Array::from_f32(1.).unwrap().size(), 1);
}

#[test]
fn backend_query_distinguishes_false_from_native_failure() {
    use mlx_ffi::bindings as sys;
    let mut available = true;
    // SAFETY: writable Boolean and a static name; upstream returns false for
    // an unrecognized backend without constructing any group.
    let status = unsafe {
        sys::mlx_alloy_distributed_is_available(&mut available, c"unknown-backend".as_ptr())
    };
    assert_eq!(status, 0);
    assert!(!available);
    // SAFETY: deliberate null output is validated by the supplemental ABI.
    let status =
        unsafe { sys::mlx_alloy_distributed_is_available(std::ptr::null_mut(), c"ring".as_ptr()) };
    assert_ne!(status, 0);
    assert!(attention::native_error_message().contains("requires output"));
}

#[test]
fn captured_destructor_panic_does_not_cross_native_boundary() {
    struct Panics;
    impl Drop for Panics {
        fn drop(&mut self) {
            panic!("intentional payload destructor panic")
        }
    }
    let captured = Panics;
    let closure = Closure::wrap_fn(move |arrays| {
        let _keep_capture = &captured;
        arrays.to_vec()
    })
    .unwrap();
    drop(closure);
    assert_eq!(Array::from_f32(1.).unwrap().size(), 1);
}

#[test]
fn recursive_fnmut_callback_is_refused_without_corrupting_outer_call() {
    use std::{
        cell::{Cell, RefCell},
        rc::Rc,
    };
    let slot: Rc<RefCell<Option<Closure>>> = Rc::new(RefCell::new(None));
    let weak = Rc::downgrade(&slot);
    let refused = Rc::new(Cell::new(0));
    let observed = refused.clone();
    let closure = Closure::wrap_fn(move |arrays| {
        let owner = weak.upgrade().unwrap();
        let input = VectorArray::from_arrays(arrays).unwrap();
        assert!(owner.borrow().as_ref().unwrap().apply(&input).is_err());
        observed.set(observed.get() + 1);
        arrays.to_vec()
    })
    .unwrap();
    *slot.borrow_mut() = Some(closure);
    let input = VectorArray::from_arrays(&[Array::from_f32(3.).unwrap()]).unwrap();
    for _ in 0..2 {
        let output = slot.borrow().as_ref().unwrap().apply(&input).unwrap();
        assert_eq!(output.get(0).unwrap().item_f32().unwrap(), 3.);
    }
    assert_eq!(refused.get(), 2);
    drop(slot); // the captured Weak avoids an ownership cycle
}

#[test]
fn same_callback_can_recover_after_a_contained_panic() {
    let mut first = true;
    let closure = Closure::wrap_fn(move |arrays| {
        if first {
            first = false;
            panic!("intentional first-call failure");
        }
        arrays.to_vec()
    })
    .unwrap();
    let input = VectorArray::from_arrays(&[Array::from_f32(4.).unwrap()]).unwrap();
    assert!(closure.apply(&input).is_err());
    assert_eq!(
        closure
            .apply(&input)
            .unwrap()
            .get(0)
            .unwrap()
            .item_f32()
            .unwrap(),
        4.
    );
}
