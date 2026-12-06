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
        "#include <map>\n#include <limits>\n#include <cstring>\n#include <unordered_set>\n#include \"mlx/ops.h\"",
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

// Inspect integral constant payloads directly, without evaluating a file-supplied
// graph. Track negative and nonnegative ranges separately for one-wrap indexing.
struct AlloyIndexRange {
  __int128 low = 0;
  __int128 negative_high = -(__int128{1} << 100);
  __int128 positive_high = -1;
};
using AlloyIndexRanges = std::unordered_map<std::uintptr_t, AlloyIndexRange>;

template <typename T>
void alloy_import_scan_indices(const array& snapshot, AlloyIndexRanges& ranges) {
  AlloyIndexRange range;
  for (size_t i = 0; i < snapshot.size(); ++i) {
    __int128 index = snapshot.data<T>()[i];
    range.low = std::min(range.low, index);
    if (index < 0) range.negative_high = std::max(range.negative_high, index);
    else range.positive_high = std::max(range.positive_high, index);
  }
  ranges.emplace(snapshot.id(), range);
}

void alloy_import_scan_indices(const array& value, AlloyIndexRanges& ranges) {
  switch (value.dtype().val()) {
    case Dtype::Val::int8: alloy_import_scan_indices<int8_t>(value, ranges); break;
    case Dtype::Val::int16: alloy_import_scan_indices<int16_t>(value, ranges); break;
    case Dtype::Val::int32: alloy_import_scan_indices<int32_t>(value, ranges); break;
    case Dtype::Val::int64: alloy_import_scan_indices<int64_t>(value, ranges); break;
    case Dtype::Val::uint8: alloy_import_scan_indices<uint8_t>(value, ranges); break;
    case Dtype::Val::uint16: alloy_import_scan_indices<uint16_t>(value, ranges); break;
    case Dtype::Val::uint32: alloy_import_scan_indices<uint32_t>(value, ranges); break;
    case Dtype::Val::uint64: alloy_import_scan_indices<uint64_t>(value, ranges); break;
    default: break;
  }
}

void alloy_import_constant_indices(Reader& reader, array& value, AlloyIndexRanges& ranges) {
  if (!issubdtype(value.dtype(), integer)) return;
  // Own the bytes checked at import rather than retain a mutable lazy file load.
  array snapshot(allocator::malloc(value.nbytes()), value.shape(), value.dtype());
  if (value.nbytes()) reader.read(snapshot.data<char>(), value.nbytes());
  value = std::move(snapshot);
  alloy_import_scan_indices(value, ranges);
}

// Called in tape order, before constructing any indexed consumer. Evaluating
// an index can execute earlier nodes, whose own indexed inputs are checked first.
void alloy_import_runtime_indices(Primitive& primitive, std::vector<array>& inputs,
    AlloyIndexRanges& ranges) {
  size_t count = 0;
  if (dynamic_cast<GatherAxis*>(&primitive) || dynamic_cast<ScatterAxis*>(&primitive)) count = 1;
  else if (auto* gather = dynamic_cast<Gather*>(&primitive)) count = gather->state().first.size();
  else if (auto* scatter = dynamic_cast<Scatter*>(&primitive)) count = scatter->state().second.size();
  for (size_t i = 1; i <= count; ++i) {
    auto& value = inputs.at(i);
    if (ranges.count(value.id())) continue;
    auto host = contiguous(copy(value, Device::cpu), false, Device::cpu);
    host.eval();
    // Freeze the exact checked values, including aliases of caller-owned inputs.
    array snapshot(allocator::malloc(host.nbytes()), host.shape(), host.dtype());
    if (host.nbytes()) std::memcpy(snapshot.data<char>(), host.data<char>(), host.nbytes());
    value = std::move(snapshot);
    alloy_import_scan_indices(value, ranges);
  }
}

// Shared bounds contract for import-time constants and call-time computed values.
void alloy_import_indexed(Primitive& primitive, const std::vector<array>& inputs,
    const std::vector<Shape>& shapes, const std::vector<Dtype>& types,
    const AlloyIndexRanges& ranges) {
  auto* gather = dynamic_cast<Gather*>(&primitive);
  auto* gather_axis = dynamic_cast<GatherAxis*>(&primitive);
  auto* scatter = dynamic_cast<Scatter*>(&primitive);
  auto* scatter_axis = dynamic_cast<ScatterAxis*>(&primitive);
  if (!gather && !gather_axis && !scatter && !scatter_axis) return;
  if (inputs.empty() || shapes.size() != 1 || types.size() != 1) {
    throw std::runtime_error("[import_function] Invalid indexed primitive arity.");
  }
  const auto& source = inputs[0];
  auto valid_axis = [&](int axis) {
    if (axis < 0 || static_cast<size_t>(axis) >= source.ndim()) {
      throw std::runtime_error("[import_function] Invalid indexed axis.");
    }
  };
  auto index_type = [](Dtype type) {
    if (!issubdtype(type, integer)) {
      throw std::runtime_error("[import_function] Invalid index dtype.");
    }
  };
  auto constant_bounds = [&](const array& index, int axis, int slice) {
    auto found = ranges.find(index.id());
    if (found == ranges.end() || !index.size() || !slice) return;
    const auto& r = found->second;
    __int128 size = source.shape(axis);
    if (r.low < -size || r.negative_high > -static_cast<__int128>(slice) ||
        r.positive_high > size - slice) {
      throw std::runtime_error("[import_function] Constant index outside source slice bounds.");
    }
  };
  Shape expected;
  if (gather_axis || scatter_axis) {
    if (inputs.size() != (gather_axis ? 2 : 3)) {
      throw std::runtime_error("[import_function] Invalid indexed primitive arity.");
    }
    int axis;
    if (gather_axis) axis = gather_axis->state();
    else {
      auto [kind, ax] = scatter_axis->state();
      if (kind != ScatterAxis::Sum && kind != ScatterAxis::None) {
        throw std::runtime_error("[import_function] Invalid scatter reduction.");
      }
      axis = ax;
    }
    valid_axis(axis);
    index_type(inputs[1].dtype());
    if (inputs[1].ndim() != source.ndim()) {
      throw std::runtime_error("[import_function] Invalid axis index shape.");
    }
    for (size_t dim = 0; dim < source.ndim(); ++dim) {
      if (dim != static_cast<size_t>(axis) && source.shape(dim) != inputs[1].shape(dim)) {
        throw std::runtime_error("[import_function] Invalid axis index shape.");
      }
    }
    if (scatter_axis && (inputs[2].shape() != inputs[1].shape() || inputs[2].dtype() != source.dtype())) {
      throw std::runtime_error("[import_function] Invalid scatter update metadata.");
    }
    expected = gather_axis ? inputs[1].shape() : source.shape();
    // A nonempty result cannot read or write an empty indexed dimension.
    if (!source.shape(axis) && (gather_axis ? inputs[1].size() : inputs[2].size())) {
      throw std::runtime_error("[import_function] Empty indexed dimension.");
    }
    if (gather_axis ? inputs[1].size() : inputs[2].size()) constant_bounds(inputs[1], axis, 1);
  } else {
    std::vector<int> axes;
    Shape slices;
    if (gather) std::tie(axes, slices) = gather->state();
    else {
      auto [kind, ax] = scatter->state();
      if (kind < Scatter::Max || kind > Scatter::None) {
        throw std::runtime_error("[import_function] Invalid scatter reduction.");
      }
      axes = std::move(ax);
    }
    if (axes.size() > source.ndim() || inputs.size() != axes.size() + (gather ? 1 : 2)) {
      throw std::runtime_error("[import_function] Invalid indexed primitive arity.");
    }
    std::unordered_set<int> seen;
    for (auto axis : axes) {
      valid_axis(axis);
      if (!seen.insert(axis).second) throw std::runtime_error("[import_function] Duplicate indexed axis.");
    }
    Shape index_shape;
    if (!axes.empty()) {
      index_shape = inputs[1].shape();
      for (size_t i = 1; i <= axes.size(); ++i) {
        index_type(inputs[i].dtype());
        if (inputs[i].shape() != index_shape || inputs[i].dtype() != inputs[1].dtype()) {
          throw std::runtime_error("[import_function] Inconsistent index metadata.");
        }
      }
    }
    if (gather) {
      if (slices.size() != source.ndim()) throw std::runtime_error("[import_function] Invalid gather slice rank.");
      for (size_t i = 0; i < slices.size(); ++i) {
        if (slices[i] < 0 || slices[i] > source.shape(i)) {
          throw std::runtime_error("[import_function] Invalid gather slice size.");
        }
      }
      expected = index_shape;
      expected.insert(expected.end(), slices.begin(), slices.end());
      alloy_import_shape(expected, source.dtype());
      if (std::find(expected.begin(), expected.end(), 0) == expected.end()) {
        for (size_t i = 0; i < axes.size(); ++i) constant_bounds(inputs[i + 1], axes[i], slices[axes[i]]);
      }
    } else {
      const auto& update = inputs.back();
      if (update.dtype() != source.dtype() || update.ndim() != index_shape.size() + source.ndim() ||
          !std::equal(index_shape.begin(), index_shape.end(), update.shape().begin())) {
        throw std::runtime_error("[import_function] Invalid scatter update metadata.");
      }
      for (size_t i = 0; i < source.ndim(); ++i) {
        if (update.shape(i + index_shape.size()) > source.shape(i)) {
          throw std::runtime_error("[import_function] Invalid scatter update metadata.");
        }
      }
      if (primitive.stream().device == Device::gpu && source.dtype().size() == 8 &&
          !(source.dtype() == complex64 && scatter->state().first == Scatter::Sum)) {
        throw std::runtime_error("[import_function] Unsupported Metal scatter dtype.");
      }
      expected = source.shape();
      if (update.size()) {
        for (size_t i = 0; i < axes.size(); ++i) constant_bounds(inputs[i + 1], axes[i], update.shape(index_shape.size() + axes[i]));
      }
    }
  }
  if (shapes[0] != expected || types[0] != source.dtype()) {
    throw std::runtime_error("[import_function] Inconsistent indexed output metadata.");
  }
}

void alloy_import_layout(Primitive& primitive, const std::vector<array>& inputs,
    const std::vector<Shape>& shapes, const std::vector<Dtype>& types) {
  auto* strided = dynamic_cast<AsStrided*>(&primitive);
  auto* split = dynamic_cast<Split*>(&primitive);
  auto* concat = dynamic_cast<Concatenate*>(&primitive);
  if (!strided && !split && !concat) return;
  if (inputs.empty() || ((!concat) && inputs.size() != 1) ||
      shapes.empty() || types.size() != shapes.size() || ((!split) && shapes.size() != 1)) {
    throw std::runtime_error("[import_function] Invalid layout primitive arity.");
  }
  const auto& input = inputs[0];
  std::vector<Shape> expected;
  if (strided) {
    auto [shape, strides, offset] = strided->state();
    alloy_import_shape(shape, input.dtype());
    if (shape.size() != strides.size()) throw std::runtime_error("[import_function] Invalid strided rank.");
    // Wide intermediate arithmetic prevents the bounds check itself overflowing.
    __int128 low = offset, high = offset;
    bool empty = std::find(shape.begin(), shape.end(), 0) != shape.end();
    __int128 native_low = 0, native_high = 0, dense_product = 1;
    for (size_t i = 0; i < shape.size(); ++i) {
      __int128 delta = static_cast<__int128>(strides[i]) * (shape[i] - 1);
      if (delta < std::numeric_limits<int64_t>::min() || delta > std::numeric_limits<int64_t>::max()) {
        throw std::runtime_error("[import_function] Overflowing strided span.");
      }
      // The pinned evaluator computes this span even for an empty output.
      if (strides[i] < 0) native_low += delta; else native_high += delta;
      if (shape[i] > 1 && strides[i] != 0) {
        dense_product *= shape[i];
        if (dense_product > std::numeric_limits<int64_t>::max()) {
          throw std::runtime_error("[import_function] Overflowing strided density.");
        }
      }
      if (!empty) { if (delta < 0) low += delta; else high += delta; }
    }
    if (native_low < std::numeric_limits<int64_t>::min() ||
        native_high > std::numeric_limits<int64_t>::max() ||
        native_high - native_low >= std::numeric_limits<int64_t>::max()) {
      throw std::runtime_error("[import_function] Overflowing strided span.");
    }
    if (offset > input.size() || (!empty && (low < 0 || high >= input.size())) ||
        high - low > std::numeric_limits<int64_t>::max()) {
      throw std::runtime_error("[import_function] Strided view outside input.");
    }
    expected.push_back(std::move(shape));
  } else {
    int axis = concat ? concat->state() : split->state().second;
    if (axis < 0 || static_cast<size_t>(axis) >= input.ndim()) {
      throw std::runtime_error("[import_function] Invalid layout axis.");
    }
    if (concat) {
      for (const auto& other : inputs) {
        if (other.ndim() != input.ndim() || other.dtype() != input.dtype()) {
          throw std::runtime_error("[import_function] Invalid concatenate input metadata.");
        }
        for (size_t i = 0; i < input.ndim(); ++i) {
          if (i != static_cast<size_t>(axis) && other.shape(i) != input.shape(i)) {
            throw std::runtime_error("[import_function] Invalid concatenate input metadata.");
          }
        }
      }
      expected = primitive.output_shapes(inputs);
    } else {
      auto cuts = split->state().first;
      if (cuts.empty() || cuts.front() <= 0 || cuts.back() >= input.shape(axis) ||
          !std::is_sorted(cuts.begin(), cuts.end())) {
        throw std::runtime_error("[import_function] Invalid split indices.");
      }
      int start = 0;
      for (size_t i = 0; i <= cuts.size(); ++i) {
        auto shape = input.shape();
        int stop = i < cuts.size() ? cuts[i] : input.shape(axis);
        shape[axis] = stop - start;
        expected.push_back(std::move(shape));
        start = stop;
      }
    }
  }
  if (shapes != expected || std::any_of(types.begin(), types.end(),
      [&](Dtype type) { return type != input.dtype(); })) {
    throw std::runtime_error("[import_function] Inconsistent layout output metadata.");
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
          alloy_import_indexed(*prim, inputs, {shape}, {type}, index_ranges);
          alloy_import_layout(*prim, inputs, {shape}, {type});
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
        "  auto mlx_version = deserialize<std::string>(is);",
        r#"  auto mlx_version = deserialize<std::string>(is);
  if (mlx_version != "0.32.5") {
    throw std::runtime_error("[import_function] Unsupported serialized MLX version.");
  }"#,
        1,
    )?;
    replace(
        &mut source,
        "  for (int i = 0; i < function_count; ++i) {\n    import_one();\n  }",
        r#"  for (int i = 0; i < function_count; ++i) {
    import_one();
  }
  if (alloy_import_remaining(is) != 0) {
    throw std::runtime_error("[import_function] Trailing serialized data.");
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
          alloy_import_indexed(*prim, inputs, shapes, types, index_ranges);
          alloy_import_layout(*prim, inputs, shapes, types);
          auto arrays = array::make_arrays("#,
        1,
    )?;
    replace(
        &mut source,
        "            is.seek(offset + tape.back().nbytes());",
        r#"            if (tape.back().nbytes() > alloy_import_remaining(is)) {
              throw std::runtime_error("[import_function] Truncated constant data.");
            }
            alloy_import_constant_indices(is, tape.back(), index_ranges);
            is.seek(offset + tape.back().nbytes());"#,
        1,
    )?;
    replace(
        &mut source,
        "  std::unordered_map<std::uintptr_t, array> constants;",
        "  std::unordered_map<std::uintptr_t, array> constants;\n  AlloyIndexRanges index_ranges;",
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
    let compile = include_str!("../../../vendor/mlx/mlx/compile.cpp");
    let start = compile
        .find("std::vector<array> compile_replace(\n")
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "missing pinned graph reconstruction",
            )
        })?;
    let end = compile[start..]
        .find("\nbool skip_compile()")
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "missing pinned reconstruction boundary",
            )
        })?
        + start;
    let mut reconstruction = compile[start..end].to_owned();
    replace(
        &mut reconstruction,
        "compile_replace(",
        "alloy_import_replace(",
        1,
    )?;
    replace(
        &mut reconstruction,
        "  std::unordered_map<uintptr_t, array> trace_to_real;",
        "  AlloyIndexRanges index_ranges;\n  std::unordered_map<uintptr_t, array> trace_to_real;",
        1,
    )?;
    replace(
        &mut reconstruction,
        "      if (a.siblings().empty()) {",
        r#"      alloy_import_runtime_indices(a.primitive(), real_inputs, index_ranges);
      auto checked_outputs = a.outputs();
      std::vector<Shape> checked_shapes;
      std::vector<Dtype> checked_types;
      for (auto& output : checked_outputs) {
        checked_shapes.push_back(output.shape());
        checked_types.push_back(output.dtype());
      }
      if (shapeless) checked_shapes = a.primitive().output_shapes(real_inputs);
      alloy_import_indexed(a.primitive(), real_inputs, checked_shapes, checked_types, index_ranges);
      if (a.siblings().empty()) {"#,
        1,
    )?;
    replace(
        &mut source,
        "  return detail::compile_replace(",
        "  return alloy_import_replace(",
        1,
    )?;
    replace(
        &mut source,
        "std::vector<array> ImportedFunction::operator()(const Kwargs& kwargs) const {",
        &format!(
            "{reconstruction}\nstd::vector<array> ImportedFunction::operator()(const Kwargs& kwargs) const {{"
        ),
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
