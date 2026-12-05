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

// The public op constructors cast and broadcast these stateless primitives
// before creating their nodes. Validate arity before output_shapes: its native
// implementations index inputs[0] and are not validators for untrusted input.
void alloy_import_elementwise(Primitive& primitive, const std::vector<array>& inputs,
    const std::vector<Shape>& shapes, const std::vector<Dtype>& types) {
  std::string name = primitive.name();
  static const std::unordered_set<std::string> arithmetic = {
      "Add", "Subtract", "Multiply", "Divide", "Remainder", "Power",
      "Maximum", "Minimum", "LogAddExp", "DivMod"};
  static const std::unordered_set<std::string> comparison = {
      "Equal", "NotEqual", "Greater", "GreaterEqual", "Less", "LessEqual"};
  static const std::unordered_set<std::string> logical = {"LogicalAnd", "LogicalOr"};
  static const std::unordered_set<std::string> unary = {
      "Negative", "Sign", "Square", "Copy", "StopGradient", "Conjugate"};
  bool binary = arithmetic.count(name) || comparison.count(name) || logical.count(name);
  if (!binary && !unary.count(name)) return;
  size_t arity = binary ? 2 : 1;
  size_t outputs = name == "DivMod" ? 2 : 1;
  if (inputs.size() != arity || shapes.size() != outputs || types.size() != outputs) {
    throw std::runtime_error("[import_function] Invalid elementwise primitive arity.");
  }
  if (binary && (inputs[0].shape() != inputs[1].shape() || inputs[0].dtype() != inputs[1].dtype())) {
    throw std::runtime_error("[import_function] Inconsistent elementwise input metadata.");
  }
  if ((logical.count(name) && inputs[0].dtype() != bool_) ||
      (name == "DivMod" && inputs[0].dtype() == complex64)) {
    throw std::runtime_error("[import_function] Invalid elementwise input dtype.");
  }
  auto expected = primitive.output_shapes(inputs);
  auto output_type = comparison.count(name) || logical.count(name) ? bool_ : inputs[0].dtype();
  if (expected != shapes || std::any_of(types.begin(), types.end(),
      [output_type](Dtype type) { return type != output_type; })) {
    throw std::runtime_error("[import_function] Inconsistent elementwise output metadata.");
  }
}

void alloy_import_stateful(Primitive& primitive, const std::vector<array>& inputs,
    const std::vector<Shape>& shapes, const std::vector<Dtype>& types) {
  auto* transpose = dynamic_cast<Transpose*>(&primitive);
  auto* reshape = dynamic_cast<Reshape*>(&primitive);
  auto* cast = dynamic_cast<AsType*>(&primitive);
  if (!transpose && !reshape && !cast) return;
  if (inputs.size() != 1 || shapes.size() != 1 || types.size() != 1) {
    throw std::runtime_error("[import_function] Invalid stateful primitive arity.");
  }
  if (transpose) {
    auto axes = transpose->state();
    if (axes.size() != inputs[0].ndim()) {
      throw std::runtime_error("[import_function] Invalid transpose axes.");
    }
    std::unordered_set<int> seen;
    for (auto axis : axes) {
      if (axis < 0 || static_cast<size_t>(axis) >= inputs[0].ndim() || !seen.insert(axis).second) {
        throw std::runtime_error("[import_function] Invalid transpose axes.");
      }
    }
  }
  if (reshape) {
    auto dimensions = reshape->state();
    bool inferred = false;
    for (auto& dimension : dimensions) {
      if (dimension == -1 && !inferred) { inferred = true; dimension = 1; }
      else if (dimension < 0) {
        throw std::runtime_error("[import_function] Invalid reshape dimensions.");
      }
    }
    alloy_import_shape(dimensions, inputs[0].dtype());
  }
  auto expected = primitive.output_shapes(inputs);
  auto output_type = cast ? cast->state() : inputs[0].dtype();
  if (shapes != expected || types[0] != output_type) {
    throw std::runtime_error("[import_function] Inconsistent stateful output metadata.");
  }
}

void alloy_import_broadcast_reduce_slice(Primitive& primitive,
    const std::vector<array>& inputs, const std::vector<Shape>& shapes,
    const std::vector<Dtype>& types) {
  auto* broadcast = dynamic_cast<Broadcast*>(&primitive);
  auto* broadcast_axes = dynamic_cast<BroadcastAxes*>(&primitive);
  auto* reduce = dynamic_cast<Reduce*>(&primitive);
  auto* slice = dynamic_cast<Slice*>(&primitive);
  if (!broadcast && !broadcast_axes && !reduce && !slice) return;
  if (inputs.empty() || shapes.size() != 1 || types.size() != 1 ||
      ((reduce || slice) && inputs.size() != 1)) {
    throw std::runtime_error("[import_function] Invalid broadcast/reduce/slice arity.");
  }
  auto output_type = inputs[0].dtype();
  std::vector<Shape> expected;
  if (broadcast) {
    alloy_import_shape(broadcast->state(), output_type);
    expected = primitive.output_shapes(inputs);
  } else if (broadcast_axes) {
    auto axes = broadcast_axes->state();
    for (size_t index = 0; index < axes.size(); ++index) {
      if (axes[index] >= 0 || (index && axes[index] <= axes[index - 1])) {
        throw std::runtime_error("[import_function] Invalid broadcast ignore axes.");
      }
      for (const auto& input : inputs) {
        if (static_cast<int64_t>(axes[index]) < -static_cast<int64_t>(input.ndim())) {
          throw std::runtime_error("[import_function] Invalid broadcast ignore axes.");
        }
      }
    }
    expected = primitive.output_shapes(inputs);
  } else if (reduce) {
    auto [kind, axes] = reduce->state();
    if (static_cast<int>(kind) < static_cast<int>(Reduce::And) ||
        static_cast<int>(kind) > static_cast<int>(Reduce::Max) || axes.empty()) {
      throw std::runtime_error("[import_function] Invalid reduction state.");
    }
    for (size_t index = 0; index < axes.size(); ++index) {
      if (axes[index] < 0 || static_cast<size_t>(axes[index]) >= inputs[0].ndim() ||
          (index && axes[index] <= axes[index - 1])) {
        throw std::runtime_error("[import_function] Invalid reduction axes.");
      }
      if ((kind == Reduce::Min || kind == Reduce::Max) && inputs[0].shape(axes[index]) == 0) {
        throw std::runtime_error("[import_function] Empty min/max reduction axis.");
      }
    }
    if (kind == Reduce::And || kind == Reduce::Or) output_type = bool_;
    else if (kind == Reduce::Sum || kind == Reduce::Prod) {
      if (issubdtype(output_type, signedinteger)) output_type = output_type.size() <= 4 ? int32 : int64;
      else if (issubdtype(output_type, unsignedinteger)) output_type = output_type.size() <= 4 ? uint32 : uint64;
      else if (output_type == bool_) output_type = int32;
    }
    expected = primitive.output_shapes(inputs);
  } else {
    auto [start, stop, strides] = slice->state();
    auto rank = inputs[0].ndim();
    if (start.size() != rank || stop.size() != rank || strides.size() != rank) {
      throw std::runtime_error("[import_function] Invalid slice metadata rank.");
    }
    Shape shape;
    for (size_t axis = 0; axis < rank; ++axis) {
      int64_t size = inputs[0].shape()[axis], first = start[axis];
      int64_t end = stop[axis], step = strides[axis];
      if (!step || step == std::numeric_limits<ShapeElem>::min()) {
        throw std::runtime_error("[import_function] Invalid slice stride.");
      }
      // Pinned normalize_slice stores normalized starts and ORIGINAL stops.
      // Use wide metadata arithmetic; do not normalize the start a second time.
      if (end < 0) end += size;
      int64_t length;
      if (step > 0) {
        if (first < 0 || first > size) throw std::runtime_error("[import_function] Invalid slice start.");
        end = std::max(first, std::max(int64_t{0}, std::min(end, size)));
        length = (end - first + step - 1) / step;
      } else {
        if (first >= size) throw std::runtime_error("[import_function] Invalid slice start.");
        end = std::min(first, std::max(end, int64_t{-1}));
        length = (first - end - step - 1) / -step;
        if (length && (first < 0 || first + (length - 1) * step < 0)) {
          throw std::runtime_error("[import_function] Slice addresses outside input.");
        }
      }
      shape.push_back(static_cast<ShapeElem>(length));
    }
    expected.push_back(std::move(shape));
  }
  if (shapes != expected || types[0] != output_type) {
    throw std::runtime_error("[import_function] Inconsistent broadcast/reduce/slice output metadata.");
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
    replace(
        &mut source,
        "  return Stream(stream_index, Device(device_type, device_index));",
        r#"  if (stream_index < 0 || device_index < 0 ||
      (device_type != Device::cpu && device_type != Device::gpu)) {
    throw std::runtime_error("[import_function] Invalid stream/device metadata.");
  }
  Device device(device_type, device_index);
  if (!is_available(device)) {
    throw std::runtime_error("[import_function] Serialized device is unavailable.");
  }
  return Stream(stream_index, device);"#,
        1,
    )?;
    replace(
        &mut source,
        "    if (auto it = stream_map.find(stream.index); it != stream_map.end()) {\n      return it->second;",
        r#"    if (auto it = stream_map.find(stream.index); it != stream_map.end()) {
      if (it->second.device != stream.device) {
        throw std::runtime_error("[import_function] Serialized stream identity changes device.");
      }
      return it->second;"#,
        1,
    )?;
    replace(
        &mut source,
        r#"    // Try to find an existing stream on the same device
    for (auto& s : get_streams()) {
      if (s.device == stream.device) {
        stream_map.emplace(stream.index, s);
        return s;
      }
    }
    // No stream on that device, make a new one
    Stream s = new_stream(stream.device);"#,
        r#"    // Stream registries are process-wide, but native command encoders
    // belong to the creating worker. Never adopt another worker's stream.
    Stream s = default_stream(stream.device);"#,
        1,
    )?;
    replace(
        &mut source,
        "    std::unordered_map<uint64_t, array> array_map;",
        r#"    std::unordered_map<uint64_t, array> array_map;
    auto resolve_id = [&array_map](uint64_t id) -> array {
      auto found = array_map.find(id);
      if (found == array_map.end()) {
        throw std::runtime_error("[import_function] Undefined graph identity.");
      }
      return found->second;
    };
    std::unordered_set<uint64_t> tape_ids;"#,
        1,
    )?;
    replace(&mut source, "array_map.at(id)", "resolve_id(id)", 3)?;
    replace(
        &mut source,
        "      array_map.emplace(trace_input_ids[i], trace_inputs[i]);",
        r#"      if (!array_map.emplace(trace_input_ids[i], trace_inputs[i]).second) {
        throw std::runtime_error("[import_function] Duplicate input identity.");
      }"#,
        1,
    )?;
    replace(
        &mut source,
        "          // Load constant\n          if (auto it = constants.find(id); it != constants.end()) {",
        r#"          // Load constant
          if (array_map.find(id) != array_map.end()) {
            throw std::runtime_error("[import_function] Constant identity collides with an existing array.");
          }
          if (auto it = constants.find(id); it != constants.end()) {"#,
        1,
    )?;
    replace(
        &mut source,
        "          // Function inputs are in the map\n          tape.push_back(resolve_id(id));",
        r#"          // Function inputs are in the map
          if (std::find(trace_input_ids.begin(), trace_input_ids.end(), id) == trace_input_ids.end()) {
            throw std::runtime_error("[import_function] Invalid placeholder identity.");
          }
          tape.push_back(resolve_id(id));"#,
        1,
    )?;
    replace(
        &mut source,
        "      auto id = deserialize<uint64_t>(is);\n      if (deserialize<bool>(is)) {",
        r#"      auto id = deserialize<uint64_t>(is);
      if (!tape_ids.insert(id).second) {
        throw std::runtime_error("[import_function] Duplicate tape identity.");
      }
      if (deserialize<bool>(is)) {
        if (array_map.find(id) != array_map.end()) {
          throw std::runtime_error("[import_function] Primitive identity collides with an existing array.");
        }"#,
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
        "          tape.emplace_back(\n              std::move(shape), type, std::move(prim), std::move(inputs));",
        r#"          alloy_import_elementwise(*prim, inputs, {shape}, {type});
          alloy_import_stateful(*prim, inputs, {shape}, {type});
          alloy_import_broadcast_reduce_slice(*prim, inputs, {shape}, {type});
          tape.emplace_back(
              std::move(shape), type, std::move(prim), std::move(inputs));"#,
        1,
    )?;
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
            if (array_map.find(ids[sibling]) != array_map.end()) {
              throw std::runtime_error("[import_function] Sibling identity collides with an existing array.");
            }
            alloy_import_shape(shapes[sibling], types[sibling]);
          }
          alloy_import_elementwise(*prim, inputs, shapes, types);
          alloy_import_stateful(*prim, inputs, shapes, types);
          alloy_import_broadcast_reduce_slice(*prim, inputs, shapes, types);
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
