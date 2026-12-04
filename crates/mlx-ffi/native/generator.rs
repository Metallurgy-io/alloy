//! Build-time compatibility generation; upstream vendor sources remain immutable.
use std::{fs, io, path::Path};

pub fn generate(mlx_c: &Path, mlx: &Path, output: &Path) -> io::Result<()> {
    let header = fs::read_to_string(mlx.join("mlx/fast.h"))?;
    let source = fs::read_to_string(mlx_c.join("mlx/c/fast.cpp"))?;
    let generated = literal_exception_messages(&attention_adapter(&source, &header)?)?;
    fs::write(output, generated)
}

/// Export mlx-c translation units with exception text passed as data to its
/// printf-style error API. Vendor sources and public ABI remain unchanged.
pub fn generate_safe_errors(mlx_c: &Path, output: &Path) -> io::Result<usize> {
    fs::create_dir_all(output)?;
    let mut files = fs::read_dir(mlx_c.join("mlx/c"))?
        .map(|entry| entry.map(|entry| entry.path()))
        .collect::<io::Result<Vec<_>>>()?;
    files.sort();
    let mut count = 0;
    for path in files {
        if path.extension().is_some_and(|ext| ext == "cpp") {
            let source = fs::read_to_string(&path)?;
            fs::write(
                output.join(path.file_name().expect("source filename")),
                literal_exception_messages(&source)?,
            )?;
            count += 1;
        }
    }
    Ok(count)
}

fn literal_exception_messages(source: &str) -> io::Result<String> {
    let generated = source
        .replace("mlx_error(e.what());", "mlx_error(\"%s\", e.what());")
        .replace(
            "mlx_error(error.what());",
            "mlx_error(\"%s\", error.what());",
        );
    for line in generated.lines() {
        if line.contains("mlx_error(")
            && line.contains(".what()")
            && !line.contains("mlx_error(\"%s\", ")
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unsupported exception forwarding: review pinned mlx-c error adapter",
            ));
        }
    }
    Ok(generated)
}

/// Generate a returning default handler so native failures become Rust errors.
/// Explicit raw mlx-c handler installation remains available to legacy callers.
pub fn generate_error(mlx_c: &Path, output: &Path) -> io::Result<()> {
    let source = fs::read_to_string(mlx_c.join("mlx/c/error.cpp"))?;
    fs::write(output, error_adapter(&source)?)
}

fn error_adapter(source: &str) -> io::Result<String> {
    let old = "  printf(\"MLX error: %s\\n\", msg);\n  exit(-1);";
    if source.matches(old).count() != 1 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unsupported mlx-c default error handler: review the pinned native adapter",
        ));
    }
    let source = source.replacen(old, "  alloy_mlx_record_error(msg);", 1);
    Ok(format!(
        "// Generated returning-error compatibility adapter.\nextern void alloy_mlx_record_error(const char*);\n{source}"
    ))
}

fn attention_adapter(source: &str, header: &str) -> io::Result<String> {
    let old = "            scale,\n            std::string(mask_mode),";
    if !header.contains("int window_size = -1") || source.matches(old).count() != 1 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unsupported attention signature: review the pinned native adapter",
        ));
    }
    Ok(source.replacen(old,
        "            scale,\n            -1, // Preserve the legacy C ABI's unbounded window.\n            std::string(mask_mode),", 1))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn preserves_legacy_default() {
        let result = attention_adapter(
            "            scale,\n            std::string(mask_mode),",
            "int window_size = -1",
        )
        .unwrap();
        assert!(result.contains("-1, // Preserve"));
    }
    #[test]
    fn refuses_signature_drift_and_duplicate_calls() {
        let call = "            scale,\n            std::string(mask_mode),";
        assert!(attention_adapter(call, "int window_size = 0").is_err());
        assert!(attention_adapter(&call.repeat(2), "int window_size = -1").is_err());
    }

    #[test]
    fn returning_errors_preserve_explicit_handler_support() {
        let source =
            "  printf(\"MLX error: %s\\n\", msg);\n  exit(-1);\nvoid mlx_set_error_handler();";
        let generated = error_adapter(source).unwrap();
        assert!(!generated.contains("exit(-1)"));
        assert!(generated.contains("mlx_set_error_handler"));
        assert!(generated.contains("alloy_mlx_record_error(msg)"));
        assert!(error_adapter("different handler").is_err());
        assert!(error_adapter(&source.repeat(2)).is_err());
    }

    #[test]
    fn exception_messages_are_data_not_printf_formats() {
        let result =
            literal_exception_messages("mlx_error(e.what());\nmlx_error(error.what());").unwrap();
        assert_eq!(
            result,
            "mlx_error(\"%s\", e.what());\nmlx_error(\"%s\", error.what());"
        );
        assert!(literal_exception_messages("mlx_error(unknown.what());").is_err());
    }
}
