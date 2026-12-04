//! Exercise both ABIs through the installed native library, not only bindgen.
use mlx_ffi::{Array, Device, DeviceType, Stream, bindings as sys};

#[path = "../native/generator.rs"]
mod generator;
#[path = "../native/import_validation.rs"]
mod import_validation;

#[test]
fn generates_from_the_pinned_vendor_sources() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let import_output =
        std::env::temp_dir().join(format!("alloy-import-{}.cpp", std::process::id()));
    import_validation::generate(&root.join("vendor/mlx"), &import_output).unwrap();
    assert!(
        std::fs::read_to_string(&import_output)
            .unwrap()
            .contains("Inconsistent sibling metadata")
    );
    std::fs::remove_file(import_output).unwrap();
    let output = std::env::temp_dir().join(format!("alloy-attention-{}.cpp", std::process::id()));
    generator::generate(
        &root.join("vendor/mlx-c"),
        &root.join("vendor/mlx"),
        &output,
    )
    .unwrap();
    let generated = std::fs::read_to_string(&output).unwrap();
    std::fs::remove_file(output).unwrap();
    assert!(generated.contains("-1, // Preserve the legacy C ABI"));
    let output = std::env::temp_dir().join(format!("alloy-error-{}.cpp", std::process::id()));
    generator::generate_error(&root.join("vendor/mlx-c"), &output).unwrap();
    let generated = std::fs::read_to_string(&output).unwrap();
    std::fs::remove_file(output).unwrap();
    assert!(!generated.contains("exit(-1)"));
    assert!(generated.contains("alloy_mlx_record_error(msg)"));
    let output = std::env::temp_dir().join(format!("alloy-safe-errors-{}", std::process::id()));
    assert!(generator::generate_safe_errors(&root.join("vendor/mlx-c"), &output).unwrap() > 0);
    for path in std::fs::read_dir(&output).unwrap() {
        let text = std::fs::read_to_string(path.unwrap().path()).unwrap();
        assert!(!text.contains("mlx_error(e.what());"));
    }
    std::fs::remove_dir_all(output).unwrap();
}

#[test]
fn legacy_attention_matches_explicit_default_window() {
    let device = Device::new(DeviceType::Cpu, 0).unwrap();
    let stream = Stream::get_default(&device).unwrap();
    let q = Array::from_f32_slice(&[1., 0., 0., 1.], &[1, 1, 2, 2]).unwrap();
    let k = Array::from_f32_slice(&[1., 0., 0., 1.], &[1, 1, 2, 2]).unwrap();
    let v = Array::from_f32_slice(&[2., 4., 6., 8.], &[1, 1, 2, 2]).unwrap();
    let null = sys::mlx_array {
        ctx: std::ptr::null_mut(),
    };
    let mut legacy = null;
    let mut explicit = null;
    // SAFETY: handles remain live on this thread until each returned array is adopted.
    unsafe {
        assert_eq!(
            sys::mlx_fast_scaled_dot_product_attention(
                &mut legacy,
                q.as_raw(),
                k.as_raw(),
                v.as_raw(),
                1.,
                c"".as_ptr(),
                null,
                null,
                false,
                stream.as_raw()
            ),
            0
        );
        assert_eq!(
            sys::mlx_fast_scaled_dot_product_attention_windowed(
                &mut explicit,
                q.as_raw(),
                k.as_raw(),
                v.as_raw(),
                1.,
                -1,
                c"".as_ptr(),
                null,
                null,
                false,
                stream.as_raw()
            ),
            0
        );
    }
    // SAFETY: transfer a valid owned native constructor/result handle into RAII.
    let legacy = unsafe { Array::from_raw(legacy) }.unwrap();
    // SAFETY: transfer a valid owned native constructor/result handle into RAII.
    let explicit = unsafe { Array::from_raw(explicit) }.unwrap();
    let actual = mlx_ffi::ops::to_vec_f32(&explicit, &stream).unwrap();
    let expected = mlx_ffi::ops::to_vec_f32(&legacy, &stream).unwrap();
    assert_eq!(actual, expected);
    let p = 1.0_f32.exp() / (1.0_f32.exp() + 1.);
    let analytic = [
        2. * p + 6. * (1. - p),
        4. * p + 8. * (1. - p),
        2. * (1. - p) + 6. * p,
        4. * (1. - p) + 8. * p,
    ];
    for (a, b) in actual.iter().zip(analytic) {
        assert!((a - b).abs() < 1e-5);
    }
}
