//! Exercise the safe public entry point with independent CPU and Metal graphs.
use mlx_ffi::{
    Array, DType, Device, DeviceType, Stream, ops,
    serialization::{self, ImportError},
};
use std::{
    ffi::CString,
    path::{Path, PathBuf},
};

fn filename(path: &Path) -> CString {
    CString::new(path.as_os_str().as_encoded_bytes()).unwrap()
}
fn fixture_root() -> PathBuf {
    PathBuf::from(
        std::env::var_os("ALLOY_MLX_IMPORT_ELEMENTWISE").expect("independent fixture directory"),
    )
}

#[test]
#[ignore = "requires ALLOY_MLX_IMPORT_ELEMENTWISE independent CPU/Metal fixtures"]
fn checked_public_import_matches_independent_outputs_and_owns_graphs() {
    let root = fixture_root();
    let readback = Stream::new(&Device::new(DeviceType::Cpu, 0).unwrap()).unwrap();
    let manifest = std::fs::read_to_string(root.join("outputs.tsv")).unwrap();
    let mut passed = 0;
    let mut shapeless = 0;
    for line in manifest.lines() {
        let (name, encoded) = line.split_once('\t').unwrap();
        let result = serialization::import_function(&filename(&root.join(name)));
        if name.contains("BroadcastDynamic") || name.contains("BroadcastAxes") {
            assert!(
                matches!(result, Err(ImportError::UnsupportedState(_))),
                "{name}"
            );
            shapeless += 1;
            continue;
        }
        let function = result.unwrap_or_else(|e| panic!("{name}: {e}"));
        let wrong = Array::from_f32_slice(&[1., 2.], &[2]).unwrap();
        assert!(
            function.apply(&[wrong]).is_err(),
            "{name}: signature accepted"
        );
        let input = Array::from_f32_slice(&[1., 2., 3., 4.], &[4]).unwrap();
        let outputs = function
            .apply(&[input])
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        drop(function);
        let expected: Vec<_> = encoded.split(';').collect();
        assert_eq!(outputs.len(), expected.len(), "{name}");
        for (output, expected) in outputs.iter().zip(expected) {
            let parts: Vec<_> = expected.split(':').collect();
            let dtype = match parts[0] {
                "float32" => DType::Float32,
                "float16" => DType::Float16,
                "bfloat16" => DType::BFloat16,
                "int32" => DType::Int32,
                "uint32" => DType::Uint32,
                "uint8" => DType::Uint8,
                "uint16" => DType::Uint16,
                "bool" | "bool_" => DType::Bool,
                dtype => panic!("unexpected reference dtype {dtype}"),
            };
            assert_eq!(output.dtype(), dtype, "{name}");
            let shape: Vec<usize> = if parts[1] == "-" {
                vec![]
            } else {
                parts[1].split(',').map(|x| x.parse().unwrap()).collect()
            };
            assert_eq!(output.shape(), shape, "{name}");
            let values: Vec<f32> = if parts[2] == "-" {
                vec![]
            } else {
                parts[2].split(',').map(|x| x.parse().unwrap()).collect()
            };
            let actual = ops::to_vec_f32(
                &ops::astype(output, DType::Float32, &readback).unwrap(),
                &readback,
            )
            .unwrap();
            assert_eq!(actual.len(), values.len(), "{name}");
            for (a, b) in actual.iter().zip(values) {
                assert_eq!(a.to_bits(), b.to_bits(), "{name}");
            }
        }
        passed += 1;
    }
    assert_eq!(passed, 518);
    assert_eq!(shapeless, 4);
}

#[test]
#[ignore = "requires ALLOY_MLX_IMPORT_CORPUS external malformed and policy corpus"]
fn checked_public_import_rejects_malformed_metadata_and_every_unaudited_primitive() {
    let root = PathBuf::from(std::env::var_os("ALLOY_MLX_IMPORT_CORPUS").unwrap());
    let mut checked = 0;
    let mut rejected = std::collections::BTreeSet::new();
    let mut rejected_calls = 0;
    for manifest in ["manifest.tsv", "checked-manifest.tsv"] {
        for line in std::fs::read_to_string(root.join(manifest))
            .unwrap()
            .lines()
        {
            let (name, expected) = line.split_once('\t').unwrap();
            let result =
                serialization::import_function(&filename(&root.join(format!("{name}.mlxfn"))));
            if expected == "OK" {
                let function = result.unwrap_or_else(|e| panic!("{name}: {e}"));
                if name == "axis-softmax-empty-metal" {
                    let input = Array::from_f32_slice(&[], &[0]).unwrap();
                    let outputs = function.apply(&[input]).unwrap();
                    assert_eq!(outputs.len(), 1);
                    assert_eq!(outputs[0].shape(), [0]);
                    outputs[0].eval().unwrap();
                }
            } else {
                let error = match result {
                    Ok(_) => panic!("accepted {name}"),
                    Err(e) => e,
                };
                if let Some(primitive) =
                    expected.strip_prefix("[checked_import] unsupported primitive: ")
                {
                    rejected.insert(primitive.to_owned());
                    rejected_calls += 1;
                    assert_eq!(
                        error,
                        ImportError::UnsupportedPrimitive(primitive.to_owned()),
                        "{name}"
                    );
                } else if let Some(state) =
                    expected.strip_prefix("[checked_import] unsupported state: ")
                {
                    assert_eq!(
                        error,
                        ImportError::UnsupportedState(state.to_owned()),
                        "{name}"
                    );
                } else if name.starts_with("layout-strided-density")
                    || name.starts_with("shape-flatten-overflow")
                {
                    assert_eq!(
                        error,
                        ImportError::UnsupportedState(
                            "array exceeds checked native index capacity".into()
                        ),
                        "{name}"
                    );
                } else if expected != "ERROR" {
                    assert!(
                        error.to_string().contains(expected),
                        "{name}: {error}; expected {expected}"
                    );
                }
            }
            checked += 1;
        }
    }
    assert!(
        checked > 500,
        "incomplete malformed/policy corpus: {checked}"
    );
    let expected_rejected: std::collections::BTreeSet<_> =
        include_str!("../native/import_policy.tsv")
            .lines()
            .filter_map(|line| line.split_once('\t'))
            .filter(|(_, policy)| *policy == "reject")
            .map(|(name, _)| name.to_owned())
            .collect();
    assert_eq!(rejected, expected_rejected);
    assert_eq!(rejected_calls, 2 * expected_rejected.len());
    // Constructor errors restore the checked-mode scope and allow recovery.
    let function = serialization::import_function(&filename(&root.join("valid.mlxfn"))).unwrap();
    let input = Array::from_f32_slice(&[1., 2., 3., 4.], &[4]).unwrap();
    assert_eq!(function.apply(&[input]).unwrap().len(), 1);
}

#[test]
#[ignore = "requires independent fixtures and new ALLOY_MLX_CHECKED_MUTATION_OUTPUT directory"]
fn checked_import_owns_all_constant_payloads_after_file_mutation_and_drop() {
    let source = fixture_root();
    let root = PathBuf::from(std::env::var_os("ALLOY_MLX_CHECKED_MUTATION_OUTPUT").unwrap());
    std::fs::create_dir(&root).unwrap();
    let readback = Stream::new(&Device::new(DeviceType::Cpu, 0).unwrap()).unwrap();
    for backend in ["Cpu", "Gpu"] {
        for (name, expected) in [
            ("Add", vec![3., 4., 5., 6.]),
            ("DependsSingle", vec![1., 2., 3., 4.]),
            ("Conv1d", vec![5., 8., 11.]),
            ("FFTReal", vec![10., -2., -2.]),
            ("HadamardBasic", vec![5., -1., -2., 0.]),
            (
                "ViewLowBits",
                vec![
                    f32::from_bits(0x3f800002),
                    f32::from_bits(0x3f800003),
                    f32::from_bits(0x3f800004),
                    f32::from_bits(0x3f800005),
                ],
            ),
            ("LogicalAnd", vec![1., 0., 1., 0.]),
            ("GatherTake", vec![4., 1., 2.]),
            ("SliceUpdateSet", vec![1., 8., 9., 4.]),
            ("MaskedConstant", vec![8., 2., 9., 4.]),
            ("DynamicSlice", vec![2., 3.]),
            ("DynamicUpdate", vec![1., 8., 9., 4.]),
            ("PadConstant", vec![9., 1., 2., 3., 4., 9., 9.]),
        ] {
            let path = root.join(format!("{backend}-{name}.mlxfn"));
            std::fs::copy(source.join(path.file_name().unwrap()), &path).unwrap();
            let function = serialization::import_function(&filename(&path)).unwrap();
            let bytes = std::fs::metadata(&path).unwrap().len() as usize;
            std::fs::write(&path, vec![0xff; bytes]).unwrap();
            let input = Array::from_f32_slice(&[1., 2., 3., 4.], &[4]).unwrap();
            let outputs = function.apply(&[input]).unwrap();
            drop(function);
            std::fs::remove_file(&path).unwrap();
            let output = ops::astype(&outputs[0], DType::Float32, &readback).unwrap();
            assert_eq!(
                ops::to_vec_f32(&output, &readback).unwrap(),
                expected,
                "{backend}-{name}"
            );
        }
    }
}

#[test]
#[ignore = "requires ALLOY_MLX_IMPORT_ELEMENTWISE runtime-index fixtures"]
fn checked_import_validates_computed_indices_on_each_application() {
    let root = fixture_root();
    let readback = Stream::new(&Device::new(DeviceType::Cpu, 0).unwrap()).unwrap();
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
            let function = serialization::import_function(&filename(
                &root.join(format!("{backend}-{name}.mlxfn")),
            ))
            .unwrap();
            let bad = if name == "RuntimeGatherNegative" {
                [0., 2., 3., 4.]
            } else {
                [1., 2., 3., 5.]
            };
            let input = Array::from_f32_slice(&bad, &[4]).unwrap();
            let error = match function.apply(&[input]) {
                Ok(_) => panic!("accepted {backend}-{name}"),
                Err(e) => e,
            };
            assert!(
                error
                    .to_string()
                    .contains("index outside source slice bounds"),
                "{backend}-{name}: {error}"
            );
            let input = Array::from_f32_slice(&[1., 2., 3., 4.], &[4]).unwrap();
            let outputs = function.apply(&[input]).unwrap();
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
        }
    }
}

#[test]
#[ignore = "requires independent scan reference and external checked mutation output base"]
fn checked_log_scan_exports_and_imports_with_the_native_alias() {
    use mlx_ffi::{Closure, bindings as sys};
    use std::rc::Rc;
    let mut root = PathBuf::from(std::env::var_os("ALLOY_MLX_CHECKED_MUTATION_OUTPUT").unwrap());
    root.set_extension("scan-export");
    std::fs::create_dir(&root).unwrap();
    let reference = std::fs::read_to_string(fixture_root().join("outputs.tsv")).unwrap();
    let readback = Stream::new(&Device::new(DeviceType::Cpu, 0).unwrap()).unwrap();
    for (backend, kind) in [("Cpu", DeviceType::Cpu), ("Gpu", DeviceType::Gpu)] {
        let stream = Rc::new(Stream::new(&Device::new(kind, 0).unwrap()).unwrap());
        let captured = Rc::clone(&stream);
        let callback = Closure::wrap_fn(move |inputs| {
            let mut raw = sys::mlx_array {
                ctx: std::ptr::null_mut(),
            };
            // SAFETY: fixed F32 rank-one input and normalized axis, live output
            // slot and captured stream. The callback retains this worker's stream.
            let status = unsafe {
                sys::mlx_logcumsumexp_axis(
                    &mut raw,
                    inputs[0].as_raw(),
                    0,
                    false,
                    true,
                    captured.as_raw(),
                )
            };
            assert_eq!(status, 0, "{}", mlx_ffi::attention::native_error_message());
            // SAFETY: status-checked, uniquely owned native array result.
            vec![unsafe { Array::from_raw(raw) }.unwrap()]
        })
        .unwrap();
        let input = Array::from_f32_slice(&[1., 2., 3., 4.], &[4]).unwrap();
        let path = filename(&root.join(format!("{backend}-LogScan.mlxfn")));
        serialization::export_function(&path, &callback, &[input]).unwrap();
        drop(callback);
        let function = serialization::import_function(&path).unwrap();
        let input = Array::from_f32_slice(&[1., 2., 3., 4.], &[4]).unwrap();
        let output = function.apply(&[input]).unwrap();
        drop(function);
        let actual = ops::to_vec_f32(&output[0], &readback).unwrap();
        let name = format!("{backend}-CumLogAddExp.mlxfn");
        let row = reference
            .lines()
            .find_map(|line| {
                let (file, values) = line.split_once('\t').unwrap();
                (file == name).then_some(values)
            })
            .unwrap();
        let expected: Vec<f32> = row
            .split(':')
            .nth(2)
            .unwrap()
            .split(',')
            .map(|s| s.parse().unwrap())
            .collect();
        assert_eq!(
            actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "{backend}"
        );
    }
}

#[test]
#[ignore = "requires independent unavailable-backend fixture manifest"]
fn checked_import_preserves_independent_backend_failures() {
    let root = fixture_root();
    let manifest = std::fs::read_to_string(root.join("unavailable.tsv")).unwrap();
    let mut count = 0;
    for line in manifest.lines() {
        let (name, expected) = line.split_once('\t').unwrap();
        let function = serialization::import_function(&filename(&root.join(name))).unwrap();
        let input = Array::from_f32_slice(&[1., 2., 3., 4.], &[4]).unwrap();
        let outputs = function.apply(&[input]).unwrap();
        assert!(outputs[0].eval().is_err(), "{name} unexpectedly available");
        assert!(
            mlx_ffi::attention::native_error_message().contains(expected),
            "{name}: {}",
            mlx_ffi::attention::native_error_message()
        );
        count += 1;
    }
    assert_eq!(count, 2);
}

#[test]
#[ignore = "requires independent dynamic slice/update reference fixtures"]
fn checked_dynamic_starts_are_checked_per_axis_and_recover_after_each_failure() {
    let root = fixture_root();
    let readback = Stream::new(&Device::new(DeviceType::Cpu, 0).unwrap()).unwrap();
    for backend in ["Cpu", "Gpu"] {
        for name in [
            "RuntimeDynamicSlice",
            "RuntimeDynamicUpdate",
            "RuntimeDynamicAxes",
            "RuntimeDynamicUpdateAxes",
        ] {
            let function = serialization::import_function(&filename(
                &root.join(format!("{backend}-{name}.mlxfn")),
            ))
            .unwrap();
            let mut invalid = vec![[-1., 2., 3., 4.], [3., 2., 3., 4.]];
            if name.ends_with("Axes") {
                // These values fit the other axis: the proof must be per entry.
                invalid.extend([[1., 3., 3., 4.], [1., 1., 3., 4.]]);
            }
            for bad in invalid {
                let input = Array::from_f32_slice(&bad, &[4]).unwrap();
                let error = match function.apply(&[input]) {
                    Ok(_) => panic!("accepted {backend}-{name}: {bad:?}"),
                    Err(e) => e,
                };
                assert!(
                    error
                        .to_string()
                        .contains("Dynamic start outside source region bounds"),
                    "{backend}-{name}: {error}"
                );
                let input = Array::from_f32_slice(&[1., 2., 3., 4.], &[4]).unwrap();
                let outputs = function.apply(&[input]).unwrap();
                let expected = if name.contains("Update") {
                    vec![1., 8., 9., 4.]
                } else {
                    vec![2., 3.]
                };
                assert_eq!(
                    ops::to_vec_f32(&outputs[0], &readback).unwrap(),
                    expected,
                    "{backend}-{name}"
                );
            }
        }
    }
}

#[test]
#[ignore = "requires generated direct Pad/NumberOfElements edge fixtures"]
fn checked_pad_and_count_edge_states_execute_with_exact_outputs() {
    let root = PathBuf::from(std::env::var_os("ALLOY_MLX_IMPORT_CORPUS").unwrap());
    let readback = Stream::new(&Device::new(DeviceType::Cpu, 0).unwrap()).unwrap();
    for suffix in ["", "-metal"] {
        for (name, shape, input, expected) in [
            (
                "valid-numel-repeated",
                vec![4],
                vec![1., 2., 3., 4.],
                vec![16.],
            ),
            (
                "valid-numel-inverse",
                vec![4],
                vec![1., 2., 3., 4.],
                vec![0.25],
            ),
            ("valid-numel-i8", vec![4], vec![1., 2., 3., 4.], vec![64.]),
            ("valid-numel-f16", vec![4], vec![1., 2., 3., 4.], vec![4.]),
            ("valid-numel-scalar", vec![], vec![1.], vec![1.]),
            (
                "valid-numel-empty-axes",
                vec![4],
                vec![1., 2., 3., 4.],
                vec![1.],
            ),
            (
                "valid-numel-inverse-zero",
                vec![0],
                vec![],
                vec![f32::INFINITY],
            ),
            ("valid-numel-inverse-zero-bool", vec![0], vec![], vec![1.]),
            (
                "valid-pad-repeated-negative",
                vec![4],
                vec![1., 2., 3., 4.],
                vec![9., 9., 9., 1., 2., 3., 4., 9.],
            ),
        ] {
            let path = root.join(format!("{name}{suffix}.mlxfn"));
            let function = serialization::import_function(&filename(&path)).unwrap();
            let input = Array::from_f32_slice(&input, &shape).unwrap();
            let outputs = function.apply(&[input]).unwrap();
            let output = ops::astype(&outputs[0], DType::Float32, &readback).unwrap();
            let actual = ops::to_vec_f32(&output, &readback).unwrap();
            assert_eq!(
                actual.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                expected.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                "{name}{suffix}"
            );
        }
    }
}

#[test]
#[ignore = "requires independent computed-mask reference fixtures"]
fn checked_mask_population_is_validated_per_batch_and_recovers() {
    let root = fixture_root();
    let readback = Stream::new(&Device::new(DeviceType::Cpu, 0).unwrap()).unwrap();
    for backend in ["Cpu", "Gpu"] {
        for name in [
            "RuntimeMasked",
            "RuntimeMaskedReverse",
            "RuntimeMaskedEmpty",
            "RuntimeMaskBatch",
        ] {
            let function = serialization::import_function(&filename(
                &root.join(format!("{backend}-{name}.mlxfn")),
            ))
            .unwrap();
            let invalid = match name {
                "RuntimeMaskBatch" => vec![[2., 2., 3., 5.], [1., 3., 4., 4.]],
                "RuntimeMaskedEmpty" => vec![[1., 2., 3., 5.]],
                _ => vec![[3., 3., 3., 4.]],
            };
            for bad in invalid {
                let input = Array::from_f32_slice(&bad, &[4]).unwrap();
                let error = match function.apply(&[input]) {
                    Ok(_) => panic!("accepted {backend}-{name}: {bad:?}"),
                    Err(e) => e,
                };
                assert!(
                    error
                        .to_string()
                        .contains("Masked scatter source is shorter than mask population"),
                    "{backend}-{name}: {error}"
                );
                let input = Array::from_f32_slice(&[1., 2., 3., 4.], &[4]).unwrap();
                let outputs = function.apply(&[input]).unwrap();
                let expected = match name {
                    "RuntimeMaskBatch" => vec![1., 8., 3., 9.],
                    "RuntimeMaskedReverse" => vec![8., 9., 3., 4.],
                    "RuntimeMaskedEmpty" => vec![1., 2., 3., 4.],
                    _ => vec![1., 2., 8., 9.],
                };
                assert_eq!(
                    ops::to_vec_f32(&outputs[0], &readback).unwrap(),
                    expected,
                    "{backend}-{name}"
                );
            }
        }
    }
}

#[test]
#[ignore = "requires direct empty-mask/batch corpus fixtures"]
fn checked_empty_masks_and_batches_do_not_consume_source_elements() {
    let root = PathBuf::from(std::env::var_os("ALLOY_MLX_IMPORT_CORPUS").unwrap());
    let readback = Stream::new(&Device::new(DeviceType::Cpu, 0).unwrap()).unwrap();
    for suffix in ["", "-metal"] {
        for (name, shape, values) in [
            (
                "valid-masked-empty-source",
                vec![1, 4],
                vec![1., 2., 3., 4.],
            ),
            ("valid-masked-empty-batch", vec![0, 2], vec![]),
        ] {
            let function = serialization::import_function(&filename(
                &root.join(format!("{name}{suffix}.mlxfn")),
            ))
            .unwrap();
            let input = Array::from_f32_slice(&values, &shape).unwrap();
            let outputs = function.apply(&[input]).unwrap();
            assert_eq!(
                ops::to_vec_f32(&outputs[0], &readback).unwrap(),
                values,
                "{name}{suffix}"
            );
        }
    }
}
