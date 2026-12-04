use mlx_ffi::{Array, Closure, DType, Device, DeviceType, Stream, ops, serialization};
use std::{ffi::CString, path::PathBuf, rc::Rc};

#[test]
#[ignore = "requires ALLOY_MLX_EXPORT_TEST_OUTPUT naming a new external artifact directory"]
fn native_export_matches_independent_primitive_capabilities() {
    let root = PathBuf::from(
        std::env::var_os("ALLOY_MLX_EXPORT_TEST_OUTPUT").expect("external output path"),
    );
    assert!(!root.starts_with(env!("CARGO_MANIFEST_DIR")));
    std::fs::create_dir(&root).unwrap();
    for (name, kind) in [("Cpu", DeviceType::Cpu), ("Gpu", DeviceType::Gpu)] {
        let device = Device::new(kind, 0).unwrap();
        if !device.is_available().unwrap() {
            continue;
        }
        let stream = Rc::new(Stream::new(&device).unwrap());
        let captured = Rc::clone(&stream);
        let captured_constant = Array::from_f32_slice(&[0.5], &[1]).unwrap();
        let function = Closure::wrap_fn(move |inputs| {
            vec![
                ops::native::Binary::Add
                    .apply(&inputs[0], &captured_constant, &captured)
                    .unwrap(),
            ]
        })
        .unwrap();
        let path = root.join(format!("{name}-multiple.mlxfn"));
        let path = CString::new(path.as_os_str().as_encoded_bytes()).unwrap();
        let mut exporter = serialization::FunctionExporter::new(&path, &function).unwrap();
        drop(function);
        for n in [2, 4] {
            let input = Array::from_f32_slice(&vec![1.; n], &[n as i32]).unwrap();
            exporter.append(&[input]).unwrap();
        }
        let duplicate = Array::from_f32_slice(&[1., 1.], &[2]).unwrap();
        assert!(exporter.append(&[duplicate]).is_err());
        assert!(mlx_ffi::attention::native_error_message().contains("same signature"));
        exporter.finish().unwrap();
        for op in ["encode", "decode", "add"] {
            let captured = Rc::clone(&stream);
            let function = Closure::wrap_fn(move |inputs| {
                vec![match op {
                    "encode" => ops::fp8::to_fp8(&inputs[0], &captured).unwrap(),
                    "decode" => ops::fp8::from_fp8(&inputs[0], DType::Float32, &captured).unwrap(),
                    _ => ops::native::Binary::Add
                        .apply(&inputs[0], &inputs[0], &captured)
                        .unwrap(),
                }]
            })
            .unwrap();
            let input = if op == "decode" {
                Array::from_u8_slice(&[0, 128, 56, 126], &[4]).unwrap()
            } else {
                Array::from_f32_slice(&[0., -0., 1.0625, 448.], &[4]).unwrap()
            };
            let path = root.join(format!("{name}-{op}.mlxfn"));
            let path = CString::new(path.as_os_str().as_encoded_bytes()).unwrap();
            let result = serialization::export_function(&path, &function, &[input]);
            if op == "add" {
                result.unwrap();
            } else {
                assert!(result.is_err());
                let message = mlx_ffi::attention::native_error_message();
                assert!(
                    message.contains(if op == "encode" {
                        "Unable to serialize primitive ToFP8"
                    } else {
                        "Unable to serialize primitive FromFP8"
                    }),
                    "{message}"
                );
            }
        }
    }
}
