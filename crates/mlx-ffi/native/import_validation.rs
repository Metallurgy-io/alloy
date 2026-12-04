//! Pinned native serialization hardening; never mutate vendored MLX sources.
use std::{fs, io, path::Path};

pub fn generate(mlx: &Path, output: &Path) -> io::Result<()> {
    fs::write(
        output,
        adapt(&fs::read_to_string(mlx.join("mlx/export.cpp"))?)?,
    )
}

fn replace(source: &mut String, old: &str, new: &str, count: usize) -> io::Result<()> {
    if source.matches(old).count() != count {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unsupported native import source: review pinned serialization validation",
        ));
    }
    *source = source.replace(old, new);
    Ok(())
}

fn adapt(input: &str) -> io::Result<String> {
    let mut source = input.to_owned();
    replace(
        &mut source,
        "#include <map>",
        "#include <map>\n#include <limits>\n#include <unordered_set>",
        1,
    )?;
    replace(
        &mut source,
        "template <typename T>\nT deserialize(Reader& is) {",
        r#"
// Check file-backed counts before allocation or seeking past constant payloads.
uint64_t alloy_import_remaining(Reader& is) {
  auto position = is.tell();
  is.seek(0, std::ios_base::end);
  auto end = is.tell();
  is.seek(position);
  if (position == std::numeric_limits<size_t>::max() || end < position) {
    throw std::runtime_error("[import_function] Invalid file position.");
  }
  return static_cast<uint64_t>(end - position);
}

void alloy_import_shape(const Shape& shape, Dtype dtype) {
  size_t elements = 1;
  for (auto dimension : shape) {
    if (dimension < 0 || (dimension && elements > std::numeric_limits<size_t>::max() / static_cast<size_t>(dimension))) {
      throw std::runtime_error("[import_function] Invalid or overflowing shape.");
    }
    elements *= static_cast<size_t>(dimension);
  }
  if (elements > std::numeric_limits<size_t>::max() / dtype.size()) {
    throw std::runtime_error("[import_function] Overflowing array byte size.");
  }
}

template <typename T>
T deserialize(Reader& is) {"#,
        1,
    )?;
    replace(
        &mut source,
        "  if constexpr (std::is_arithmetic_v<T>) {\n    T v;",
        r#"  if constexpr (std::is_same_v<T, bool>) {
    uint8_t value;
    is.read(reinterpret_cast<char*>(&value), sizeof(value));
    if (value > 1) throw std::runtime_error("[import_function] Invalid Boolean encoding.");
    return value != 0;
  } else if constexpr (std::is_arithmetic_v<T>) {
    T v{};"#,
        1,
    )?;
    replace(
        &mut source,
        "    v.reserve(size);\n    for (int i = 0; i < size; ++i) {",
        r#"    if (size > alloy_import_remaining(is) || size > std::numeric_limits<size_t>::max() / sizeof(typename T::value_type)) {
      throw std::runtime_error("[import_function] Invalid container size.");
    }
    v.reserve(size);
    for (uint64_t i = 0; i < size; ++i) {"#,
        1,
    )?;
    replace(
        &mut source,
        "  return Dtype(val, size);",
        r#"  constexpr Dtype types[] = {bool_, uint8, uint16, uint32, uint64,
      int8, int16, int32, int64, float16, float32, float64, bfloat16, complex64};
  auto index = static_cast<int>(val);
  if (index < 0 || index >= 14 || size != types[index].size()) {
    throw std::runtime_error("[import_function] Invalid dtype encoding.");
  }
  return types[index];"#,
        1,
    )?;
    // These three forms have different indentation in the pinned source.
    for indent in ["  ", "          ", "            "] {
        let old = format!("{indent}auto type = deserialize<Dtype>(is);");
        let new = format!("{old}\n{indent}alloy_import_shape(shape, type);");
        // Match the whole line to avoid matching suffixes of deeper indents.
        replace(&mut source, &format!("\n{old}\n"), &format!("\n{new}\n"), 1)?;
    }
    replace(
        &mut source,
        "  auto function_count = deserialize<int>(is);",
        r#"  auto function_count = deserialize<int>(is);
  if (function_count < 0 || static_cast<uint64_t>(function_count) > alloy_import_remaining(is)) {
    throw std::runtime_error("[import_function] Invalid function count.");
  }"#,
        1,
    )?;
    replace(
        &mut source,
        "    tape.reserve(tape_size);",
        r#"    if (tape_size > alloy_import_remaining(is) || tape_size > tape.max_size()) {
      throw std::runtime_error("[import_function] Invalid tape size.");
    }
    tape.reserve(tape_size);"#,
        1,
    )?;
    replace(
        &mut source,
        "          auto arrays = array::make_arrays(",
        r#"          if (num_siblings == std::numeric_limits<uint64_t>::max() ||
              ids.size() != num_siblings + 1 || shapes.size() != ids.size() || types.size() != ids.size() ||
              std::unordered_set<uint64_t>(ids.begin(), ids.end()).size() != ids.size() ||
              std::find(ids.begin(), ids.end(), id) == ids.end()) {
            throw std::runtime_error("[import_function] Inconsistent sibling metadata.");
          }
          for (size_t sibling = 0; sibling < shapes.size(); ++sibling) {
            alloy_import_shape(shapes[sibling], types[sibling]);
          }
          auto arrays = array::make_arrays("#,
        1,
    )?;
    replace(
        &mut source,
        "            is.seek(offset + tape.back().nbytes());",
        r#"            if (tape.back().nbytes() > alloy_import_remaining(is)) {
              throw std::runtime_error("[import_function] Truncated constant data.");
            }
            is.seek(offset + tape.back().nbytes());"#,
        1,
    )?;
    replace(
        &mut source,
        "    ftable->insert(\n        std::move(kwarg_keys),",
        r#"    if (kwarg_keys.size() > trace_inputs.size() ||
        std::unordered_set<std::string>(kwarg_keys.begin(), kwarg_keys.end()).size() != kwarg_keys.size()) {
      throw std::runtime_error("[import_function] Invalid keyword input metadata.");
    }
    ftable->insert(
        std::move(kwarg_keys),"#,
        1,
    )?;
    Ok(source)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pinned_import_validation_rejects_source_drift() {
        let source = include_str!("../../../vendor/mlx/mlx/export.cpp");
        let result = adapt(source).unwrap();
        assert!(result.contains("Inconsistent sibling metadata"));
        assert!(result.contains("Invalid Boolean encoding"));
        assert!(adapt(&source.replace("    tape.reserve(tape_size);", "changed")).is_err());
        assert!(adapt(&format!("{source}\n    tape.reserve(tape_size);")).is_err());
    }
}
