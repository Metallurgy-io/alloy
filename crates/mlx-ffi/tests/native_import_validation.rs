//! Bounded malformed-format checks; arbitrary native graph execution remains
//! outside the safe serialization API until primitive contracts are validated.
use mlx_ffi::{attention::native_error_message, bindings as sys};
use std::{ffi::CString, path::PathBuf};

#[test]
#[ignore = "requires ALLOY_MLX_IMPORT_CORPUS external generated corpus"]
fn malformed_native_import_metadata_is_rejected_and_valid_import_recovers() {
    let root = PathBuf::from(std::env::var_os("ALLOY_MLX_IMPORT_CORPUS").expect("external corpus"));
    let manifest = std::fs::read_to_string(root.join("manifest.tsv")).unwrap();
    let mut count = 0;
    for line in manifest.lines() {
        let (name, expected) = line.split_once('\t').unwrap();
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
    assert!(count >= 206, "incomplete corpus: {count}");
}
