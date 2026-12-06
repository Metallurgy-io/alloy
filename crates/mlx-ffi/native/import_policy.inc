// Included inside mlx::core by the pinned import adapter. This mode belongs to
// one constructor call; each FunctionTable persists it for later applications.


bool alloy_import_supported(const std::string& name) {
  static const std::unordered_set<std::string> supported = {
    // ALLOY_CHECKED_PRIMITIVES
  };
  return supported.count(name);
}

void alloy_import_require_supported(const std::string& name) {
  if (alloy_import_checked && !alloy_import_supported(name)) {
    throw std::runtime_error("[checked_import] unsupported primitive: " + name);
  }
}

// Called for raw and checked import. These proofs precede both output_shapes
// and array construction; evaluator metadata access is not itself validation.
void alloy_import_additional(Primitive& primitive, const std::vector<array>& inputs,
    const std::vector<Shape>& shapes, const std::vector<Dtype>& types) {
  auto fail = [](const char* message) { throw std::runtime_error(message); };
  auto arity = [&](size_t n) {
    if (inputs.size() != n || shapes.size() != 1 || types.size() != 1)
      fail("[import_function] Invalid additional primitive arity.");
  };
  auto output = [&](const Shape& shape, Dtype type) {
    if (shapes.size() != 1 || types.size() != 1 || shapes[0] != shape || types[0] != type)
      fail("[import_function] Inconsistent additional output metadata.");
  };
  auto axis = [&](int ax) {
    if (ax < 0 || static_cast<size_t>(ax) >= inputs[0].ndim())
      fail("[import_function] Invalid additional axis.");
  };
  if (auto* log = dynamic_cast<Log*>(&primitive)) {
    if (log->state() < Log::two || log->state() > Log::e)
      fail("[import_function] Invalid logarithm base.");
  }
  // Names derived from enum state are used only after validating that state.
  std::string name = primitive.name();
  static const std::unordered_set<std::string> same_unary = {
      "Abs", "Ceil", "Floor", "Round"};
  static const std::unordered_set<std::string> floating_unary = {
      "ArcCos", "ArcCosh", "ArcSin", "ArcSinh", "ArcTan", "ArcTanh",
      "Cos", "Cosh", "Erf", "ErfInv", "Exp", "Expm1", "Log", "Log2",
      "Log10", "Log1p", "Sigmoid", "Sin", "Sinh", "Sqrt", "Rsqrt", "Tan", "Tanh"};
  if (same_unary.count(name) || floating_unary.count(name) || name == "LogicalNot" ||
      name == "Real" || name == "Imag") {
    arity(1);
    auto type = inputs[0].dtype();
    if (floating_unary.count(name) && !issubdtype(type, inexact))
      fail("[import_function] Invalid floating unary dtype.");
    if ((name == "Erf" || name == "ErfInv" || name == "Sigmoid") && type == complex64)
      fail("[import_function] Invalid real unary dtype.");
    if (name == "LogicalNot") {
      if (type != bool_) fail("[import_function] Invalid logical unary dtype.");
    } else if (name == "Real" || name == "Imag") {
      if (type != complex64) fail("[import_function] Invalid complex projection dtype.");
      type = float32;
    }
    output(inputs[0].shape(), type);
    return;
  }
  if (dynamic_cast<Squeeze*>(&primitive) || dynamic_cast<ExpandDims*>(&primitive) ||
      dynamic_cast<Flatten*>(&primitive) || dynamic_cast<Unflatten*>(&primitive)) {
    arity(1);
    Shape shape = inputs[0].shape();
    if (auto* p = dynamic_cast<Squeeze*>(&primitive)) {
      auto axes = p->state();
      for (size_t i = 0; i < axes.size(); ++i) {
        axis(axes[i]);
        if ((i && axes[i] <= axes[i-1]) || shape[axes[i]] != 1)
          fail("[import_function] Invalid squeeze axes.");
      }
      for (auto it = axes.rbegin(); it != axes.rend(); ++it) shape.erase(shape.begin()+*it);
    }
    if (auto* p = dynamic_cast<ExpandDims*>(&primitive)) {
      auto axes = p->state();
      for (size_t i = 0; i < axes.size(); ++i) {
        if (axes[i] < 0 || static_cast<size_t>(axes[i]) > shape.size() ||
            (i && axes[i] <= axes[i-1])) fail("[import_function] Invalid expand axes.");
        shape.insert(shape.begin()+axes[i], 1);
      }
    }
    if (auto* p = dynamic_cast<Flatten*>(&primitive)) {
      auto [first,last] = p->state(); axis(first); axis(last);
      if (first > last) fail("[import_function] Invalid flatten axes.");
      __int128 size = 1;
      for (int i = first; i <= last; ++i) {
        size *= shape[i];
        if (size > std::numeric_limits<ShapeElem>::max())
          fail("[import_function] Overflowing flatten dimension.");
      }
      shape.erase(shape.begin()+first+1, shape.begin()+last+1);
      shape[first] = static_cast<ShapeElem>(size);
    }
    if (auto* p = dynamic_cast<Unflatten*>(&primitive)) {
      auto [ax, dimensions] = p->state(); axis(ax);
      if (dimensions.empty()) fail("[import_function] Empty unflatten shape.");
      alloy_import_shape(dimensions, inputs[0].dtype());
      __int128 size = 1;
      for (int dimension : dimensions) {
        size *= dimension;
        if (size > std::numeric_limits<ShapeElem>::max())
          fail("[import_function] Overflowing unflatten dimension.");
      }
      if (size != shape[ax]) fail("[import_function] Invalid unflatten size.");
      shape.erase(shape.begin()+ax);
      shape.insert(shape.begin()+ax, dimensions.begin(), dimensions.end());
    }
    alloy_import_shape(shape, inputs[0].dtype());
    output(shape, inputs[0].dtype());
    return;
  }
  if (dynamic_cast<Select*>(&primitive)) {
    if (inputs.size() != 3 || shapes.size() != 1 || types.size() != 1)
      fail("[import_function] Invalid select arity.");
    if (inputs[0].dtype() != bool_ || inputs[1].dtype() != inputs[2].dtype() ||
        inputs[0].shape() != inputs[1].shape() || inputs[1].shape() != inputs[2].shape())
      fail("[import_function] Invalid select input metadata.");
    if (shapes[0] != inputs[1].shape() || types[0] != inputs[1].dtype())
      fail("[import_function] Inconsistent select output metadata.");
    return;
  }
  if (name == "ArcTan2" || name == "FloorDivide" || dynamic_cast<BitwiseBinary*>(&primitive)) {
    arity(2);
    auto type = inputs[0].dtype();
    if (inputs[0].shape() != inputs[1].shape() || type != inputs[1].dtype())
      fail("[import_function] Invalid binary input metadata.");
    if (name == "ArcTan2" && !issubdtype(type, floating))
      fail("[import_function] Invalid arctan2 dtype.");
    if (auto* bits = dynamic_cast<BitwiseBinary*>(&primitive)) {
      if (bits->state() < BitwiseBinary::And || bits->state() > BitwiseBinary::RightShift ||
          !(issubdtype(type, integer) || type == bool_))
        fail("[import_function] Invalid bitwise state or dtype.");
    }
    output(inputs[0].shape(), type);
    return;
  }
  if (dynamic_cast<Matmul*>(&primitive) || dynamic_cast<AddMM*>(&primitive)) {
    bool add = dynamic_cast<AddMM*>(&primitive);
    arity(add ? 3 : 2);
    const auto& a = inputs[0]; const auto& b = inputs[1];
    if (a.ndim() < 2 || b.ndim() != a.ndim() || a.dtype() != b.dtype() ||
        !issubdtype(a.dtype(), floating) || a.shape(-1) != b.shape(-2))
      fail("[import_function] Invalid matrix input metadata.");
    for (size_t i = 0; i + 2 < a.ndim(); ++i) {
      if (a.shape(i) != b.shape(i)) fail("[import_function] Invalid matrix batch dimensions.");
    }
    auto shape = a.shape(); shape.back() = b.shape(-1);
    alloy_import_shape(shape, a.dtype());
    if (add && (inputs[2].shape() != shape || inputs[2].dtype() != a.dtype()))
      fail("[import_function] Invalid addmm accumulator metadata.");
    output(shape, a.dtype());
    return;
  }
  if (dynamic_cast<Sort*>(&primitive) || dynamic_cast<ArgSort*>(&primitive) ||
      dynamic_cast<Partition*>(&primitive) || dynamic_cast<ArgPartition*>(&primitive) ||
      dynamic_cast<ArgReduce*>(&primitive) || dynamic_cast<Scan*>(&primitive)) {
    arity(1);
    Shape shape = inputs[0].shape(); Dtype type = inputs[0].dtype();
    int ax = 0;
    if (auto* p = dynamic_cast<Sort*>(&primitive)) ax = p->state();
    if (auto* p = dynamic_cast<ArgSort*>(&primitive)) { ax = p->state(); type = uint32; }
    auto kth = [&](int k, int a) {
      axis(a);
      if (k < 0 || k >= inputs[0].shape(a)) fail("[import_function] Invalid partition kth.");
    };
    if (auto* p = dynamic_cast<Partition*>(&primitive)) { auto [k,a] = p->state(); ax = a; kth(k,a); }
    if (auto* p = dynamic_cast<ArgPartition*>(&primitive)) { auto [k,a] = p->state(); ax = a; kth(k,a); type = uint32; }
    if (auto* p = dynamic_cast<ArgReduce*>(&primitive)) {
      auto [kind,a] = p->state(); ax = a; axis(ax);
      if (kind < ArgReduce::ArgMin || kind > ArgReduce::ArgMax || inputs[0].size() == 0)
        fail("[import_function] Invalid arg reduction state.");
      shape[ax] = 1; type = uint32;
    }
    if (auto* p = dynamic_cast<Scan*>(&primitive)) {
      auto [kind,a,reverse,inclusive] = p->state(); ax = a;
      if (kind < Scan::Max || kind > Scan::LogAddExp)
        fail("[import_function] Invalid scan kind.");
      if (kind == Scan::Sum && type == bool_) type = int32;
      if (kind == Scan::LogAddExp && !issubdtype(type, floating))
        fail("[import_function] Invalid logarithmic scan dtype.");
    }
    axis(ax);
    output(shape, type);
    return;
  }
  if (dynamic_cast<Softmax*>(&primitive)) {
    arity(1);
    if (inputs[0].ndim() == 0 || !issubdtype(inputs[0].dtype(), floating))
      fail("[import_function] Invalid softmax input metadata.");
    // The CPU kernel divides by the last dimension before its dispatch.
    if (primitive.stream().device == Device::cpu && inputs[0].shape(-1) == 0)
      fail("[import_function] Empty CPU softmax axis.");
    output(inputs[0].shape(), inputs[0].dtype());
    return;
  }
  if (dynamic_cast<SearchSorted*>(&primitive)) {
    arity(2);
    if (inputs[0].ndim() != 1 || inputs[0].size() > UINT32_MAX || inputs[0].dtype() != inputs[1].dtype())
      fail("[import_function] Invalid searchsorted input metadata.");
    output(inputs[1].shape(), uint32);
    return;
  }
  if (dynamic_cast<Full*>(&primitive)) {
    arity(1);
    // Public full first broadcasts its value to the target shape.
    output(inputs[0].shape(), inputs[0].dtype());
  }
}

void alloy_import_checked_values(Primitive& primitive, const std::vector<array>& inputs) {
  if (!alloy_import_checked) return;
  // Integral division/remainder have data-dependent zero/overflow preconditions
  // in the CPU evaluator. Do not admit those states without a value proof.
  std::string name = primitive.name();
  if ((name == "DivMod" || name == "Remainder" || name == "FloorDivide") &&
      !issubdtype(inputs.at(0).dtype(), floating)) {
    throw std::runtime_error("[checked_import] unsupported state: integral division or remainder");
  }
  if (name == "Divide" && !issubdtype(inputs.at(0).dtype(), inexact))
    throw std::runtime_error("[import_function] Invalid division dtype.");
  if (name == "LogAddExp" && !issubdtype(inputs.at(0).dtype(), inexact))
    throw std::runtime_error("[import_function] Invalid logaddexp dtype.");
  if (name == "Negative" && inputs.at(0).dtype() == bool_)
    throw std::runtime_error("[import_function] Invalid negative dtype.");
}
