//! Bounded malformed-format checks; arbitrary native graph execution remains
//! outside the safe serialization API until primitive contracts are validated.
use mlx_ffi::{attention::native_error_message, bindings as sys};
use std::{ffi::CString, path::PathBuf};

#[test]
#[ignore = "requires independent fixtures and a new ALLOY_MLX_IMPORT_MUTATION_OUTPUT directory"]
fn imported_constant_indices_survive_file_mutation() {
    use mlx_ffi::{Array, Device, DeviceType, Stream, VectorArray, ops};
    struct Imported(sys::mlx_imported_function);
    impl Drop for Imported {
        fn drop(&mut self) {
            // SAFETY: uniquely owned native imported function.
            unsafe { sys::mlx_imported_function_free(self.0) };
        }
    }
    let source = PathBuf::from(std::env::var_os("ALLOY_MLX_IMPORT_ELEMENTWISE").unwrap());
    let root = PathBuf::from(std::env::var_os("ALLOY_MLX_IMPORT_MUTATION_OUTPUT").unwrap());
    assert!(!root.starts_with(env!("CARGO_MANIFEST_DIR")));
    std::fs::create_dir(&root).unwrap();
    let cpu = Device::new(DeviceType::Cpu, 0).unwrap();
    let stream = Stream::new(&cpu).unwrap();
    for backend in ["Cpu", "Gpu"] {
        let path = root.join(format!("{backend}-GatherTake.mlxfn"));
        std::fs::copy(source.join(path.file_name().unwrap()), &path).unwrap();
        let filename = CString::new(path.as_os_str().as_encoded_bytes()).unwrap();
        // SAFETY: independent trusted fixture with the audited fixed input.
        let function = Imported(unsafe { sys::mlx_imported_function_new(filename.as_ptr()) });
        assert!(!function.0.ctx.is_null(), "{}", native_error_message());
        let size = std::fs::metadata(&path).unwrap().len() as usize;
        // Mutate only the disposable copy after import, before graph execution.
        std::fs::write(&path, vec![0xff; size]).unwrap();
        let arguments =
            VectorArray::from_arrays(&[Array::from_f32_slice(&[1., 2., 3., 4.], &[4]).unwrap()])
                .unwrap();
        let mut raw = sys::mlx_vector_array {
            ctx: std::ptr::null_mut(),
        };
        // SAFETY: live owned function, exact input signature and output slot.
        let status =
            unsafe { sys::mlx_imported_function_apply(&mut raw, function.0, arguments.as_raw()) };
        if status != 0 {
            if !raw.ctx.is_null() {
                // SAFETY: release uniquely owned partial output on failure.
                unsafe { sys::mlx_vector_array_free(raw) };
            }
            panic!("{backend}: {}", native_error_message());
        }
        // SAFETY: status-checked, uniquely owned native output vector.
        let outputs = unsafe { VectorArray::from_raw(raw) }
            .unwrap()
            .to_arrays()
            .unwrap();
        drop(function);
        drop(arguments);
        assert_eq!(outputs.len(), 1);
        assert_eq!(ops::to_vec_f32(&outputs[0], &stream).unwrap(), [4., 1., 2.]);
    }
}

#[test]
#[ignore = "requires ALLOY_MLX_IMPORT_ELEMENTWISE independent external graph fixtures"]
fn valid_imported_elementwise_graphs_execute_against_independent_outputs() {
    use mlx_ffi::{Array, DType, Device, DeviceType, Stream, VectorArray, ops};
    struct Imported(sys::mlx_imported_function);
    impl Drop for Imported {
        fn drop(&mut self) {
            // SAFETY: uniquely owned nonnull result of the native constructor.
            unsafe {
                sys::mlx_imported_function_free(self.0);
            }
        }
    }
    let root = PathBuf::from(
        std::env::var_os("ALLOY_MLX_IMPORT_ELEMENTWISE").expect("independent fixtures"),
    );
    let manifest = std::fs::read_to_string(root.join("outputs.tsv")).unwrap();
    let cpu = Device::new(DeviceType::Cpu, 0).unwrap();
    let readback = Stream::new(&cpu).unwrap();
    let mut count = 0;
    for line in manifest.lines() {
        let (name, expected) = line.split_once('\t').unwrap();
        assert!(!name.contains('/') && !name.contains('\\'));
        let path = CString::new(root.join(name).as_os_str().as_encoded_bytes()).unwrap();
        // SAFETY: these valid graphs come from the maintained pinned Python
        // generator, with audited input values/signature. This raw test does
        // not expose an importer for arbitrary external files as a safe API.
        let function = Imported(unsafe { sys::mlx_imported_function_new(path.as_ptr()) });
        assert!(
            !function.0.ctx.is_null(),
            "{name}: {}",
            native_error_message()
        );
        let arguments =
            VectorArray::from_arrays(&[Array::from_f32_slice(&[1., 2., 3., 4.], &[4]).unwrap()])
                .unwrap();
        let mut raw_outputs = sys::mlx_vector_array {
            ctx: std::ptr::null_mut(),
        };
        // SAFETY: live native callable, exact generator input signature, owned
        // output slot. The native function retains all graph dependencies.
        let status = unsafe {
            sys::mlx_imported_function_apply(&mut raw_outputs, function.0, arguments.as_raw())
        };
        if status != 0 {
            if !raw_outputs.ctx.is_null() {
                // SAFETY: cleanup of a uniquely owned partial output.
                unsafe {
                    sys::mlx_vector_array_free(raw_outputs);
                }
            }
            panic!("{name}: {}", native_error_message());
        }
        // SAFETY: take the unique status-checked native vector result.
        let outputs = unsafe { VectorArray::from_raw(raw_outputs) }
            .unwrap()
            .to_arrays()
            .unwrap_or_else(|error| panic!("{name}: {error:?}: {}", native_error_message()));
        drop(function);
        drop(arguments);
        let expected: Vec<_> = expected.split(';').collect();
        assert_eq!(outputs.len(), expected.len());
        for (output, encoded) in outputs.iter().zip(expected) {
            let parts: Vec<_> = encoded.split(':').collect();
            assert_eq!(parts.len(), 3);
            let (dtype, shape, values) = (parts[0], parts[1], parts[2]);
            assert_eq!(
                output.dtype(),
                match dtype {
                    "float32" => DType::Float32,
                    "float16" => DType::Float16,
                    "bfloat16" => DType::BFloat16,
                    "int32" => DType::Int32,
                    "uint32" => DType::Uint32,
                    "uint8" => DType::Uint8,
                    "uint16" => DType::Uint16,
                    "bool" | "bool_" => DType::Bool,
                    _ => panic!("unexpected dtype {dtype}"),
                }
            );
            let shape: Vec<usize> = if shape == "-" {
                vec![]
            } else {
                shape.split(',').map(|v| v.parse().unwrap()).collect()
            };
            assert_eq!(output.shape(), shape);
            let values: Vec<f32> = if values == "-" {
                vec![]
            } else {
                values.split(',').map(|v| v.parse().unwrap()).collect()
            };
            let actual = ops::to_vec_f32(
                &ops::astype(output, DType::Float32, &readback).unwrap(),
                &readback,
            )
            .unwrap_or_else(|error| panic!("{name}: {error:?}: {}", native_error_message()));
            assert_eq!(actual.len(), values.len());
            for (a, b) in actual.iter().zip(values) {
                assert_eq!(a.to_bits(), b.to_bits(), "{name}");
            }
        }
        count += 1;
    }
    let family = std::env::var("ALLOY_MLX_IMPORT_CASE_GROUP").unwrap_or_else(|_| "all".into());
    assert_eq!(
        count,
        match family.as_str() {
            "slice" => 12,
            "broadcast" => 10,
            "reduction" => 28,
            "indexed" => 30,
            "layout" => 22,
            "runtime" => 32,
            "all" => 460,
            _ => panic!("unknown case group"),
        }
    );
}

#[test]
#[ignore = "requires ALLOY_MLX_IMPORT_CORPUS external generated corpus"]
fn malformed_native_import_metadata_is_rejected_and_valid_import_recovers() {
    let root = PathBuf::from(std::env::var_os("ALLOY_MLX_IMPORT_CORPUS").expect("external corpus"));
    let manifest = std::fs::read_to_string(root.join("manifest.tsv")).unwrap();
    let mut count = 0;
    let family = std::env::var("ALLOY_MLX_IMPORT_CASE_GROUP").unwrap_or_else(|_| "all".into());
    for line in manifest.lines() {
        let (name, expected) = line.split_once('\t').unwrap();
        if family != "all"
            && !name.starts_with("valid")
            && !match family.as_str() {
                "slice" => name.starts_with("slice-"),
                "broadcast" => name.starts_with("broadcast-"),
                "reduction" => name.starts_with("reduce-"),
                "indexed" => name.starts_with("indexed-"),
                "layout" => name.starts_with("layout-"),
                _ => panic!("unknown case group"),
            }
        {
            continue;
        }
        assert!(!name.contains('/') && !name.contains('\\'));
        let file = CString::new(
            root.join(format!("{name}.mlxfn"))
                .as_os_str()
                .as_encoded_bytes(),
        )
        .unwrap();
        // SAFETY: live NUL-terminated fixture path. This deliberately exercises
        // the raw importer with bounded malformed metadata under the generated
        // native validation adapter. No unvalidated graph is ever evaluated.
        let raw = unsafe { sys::mlx_imported_function_new(file.as_ptr()) };
        if expected == "OK" {
            assert!(!raw.ctx.is_null(), "{name}: {}", native_error_message());
            // SAFETY: unique successful native constructor result freed once.
            assert_eq!(unsafe { sys::mlx_imported_function_free(raw) }, 0);
        } else {
            if !raw.ctx.is_null() {
                // SAFETY: unexpected but owned successful constructor result.
                unsafe {
                    sys::mlx_imported_function_free(raw);
                }
                panic!("malformed case accepted: {name}");
            }
            if expected != "ERROR" {
                assert!(
                    native_error_message().contains(expected),
                    "{name}: {}",
                    native_error_message()
                );
            }
        }
        count += 1;
    }
    assert!(
        count >= if family == "all" { 206 } else { 6 },
        "incomplete corpus: {count}"
    );
}

#[test]
#[ignore = "requires ALLOY_MLX_IMPORT_RUNTIME independent runtime-index fixtures"]
fn runtime_indices_are_checked_before_indexed_execution_and_recover() {
    use mlx_ffi::{Array, Device, DeviceType, Stream, VectorArray, ops};
    let root = PathBuf::from(std::env::var_os("ALLOY_MLX_IMPORT_RUNTIME").unwrap());
    let cpu = Device::new(DeviceType::Cpu, 0).unwrap();
    let readback = Stream::new(&cpu).unwrap();
    for backend in ["Cpu", "Gpu"] {
        for name in [
            "RuntimeGather",
            "RuntimeGatherI64",
            "RuntimeGatherU64",
            "RuntimeGatherNegative",
            "RuntimeGatherAxis",
            "RuntimeScatter",
            "RuntimeScatterAxis",
            "RuntimeNested",
        ] {
            let path = root.join(format!("{backend}-{name}.mlxfn"));
            let filename = CString::new(path.as_os_str().as_encoded_bytes()).unwrap();
            // SAFETY: fixed independently exported fixture; native handle checked below.
            let function = unsafe { sys::mlx_imported_function_new(filename.as_ptr()) };
            assert!(!function.ctx.is_null(), "{}", native_error_message());
            // Check each side of the one-wrap interval, then reuse the same
            // function successfully after both failures.
            let (low, high): (&[f32], &[f32]) = if name == "RuntimeGatherNegative" {
                (&[0., 2., 3., 4.], &[9., 2., 3., 4.])
            } else {
                (&[-4., 2., 3., 4.], &[1., 2., 3., 5.])
            };
            for (values, valid) in [(low, false), (high, false), (&[1., 2., 3., 4.][..], true)] {
                let arguments =
                    VectorArray::from_arrays(&[Array::from_f32_slice(values, &[4]).unwrap()])
                        .unwrap();
                let mut raw = sys::mlx_vector_array {
                    ctx: std::ptr::null_mut(),
                };
                // SAFETY: live function, matching input signature, unique output slot.
                let status = unsafe {
                    sys::mlx_imported_function_apply(&mut raw, function, arguments.as_raw())
                };
                if valid {
                    assert_eq!(status, 0, "{backend}-{name}: {}", native_error_message());
                    // SAFETY: successful call transferred an owned output vector.
                    let outputs = unsafe { VectorArray::from_raw(raw) }
                        .unwrap()
                        .to_arrays()
                        .unwrap();
                    assert_eq!(outputs.len(), 1);
                    let expected = match name {
                        "RuntimeScatter" => vec![2., 3., 4., 5.],
                        "RuntimeScatterAxis" => vec![1.; 4],
                        _ => vec![1., 2., 3., 4.],
                    };
                    assert_eq!(
                        ops::to_vec_f32(&outputs[0], &readback).unwrap(),
                        expected,
                        "{backend}-{name}"
                    );
                } else {
                    assert_ne!(
                        status, 0,
                        "{backend}-{name} accepted invalid computed indices"
                    );
                    let error = native_error_message();
                    if !raw.ctx.is_null() {
                        // SAFETY: uniquely owned partial output on native error.
                        unsafe { sys::mlx_vector_array_free(raw) };
                    }
                    assert!(
                        error.contains("index outside source slice bounds"),
                        "{backend}-{name}: {error}"
                    );
                }
            }
            // SAFETY: uniquely owned imported function after all applications.
            unsafe { sys::mlx_imported_function_free(function) };
        }
    }
}
