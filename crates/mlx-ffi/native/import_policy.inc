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

// Starts are read only from owned, contiguous snapshots. One aggregate range
// is insufficient: each entry has its own axis and slice/update extent.
template <typename T>
void alloy_import_dynamic_bounds_typed(const array& start, const std::vector<int>& axes,
    const Shape& source, const Shape& region) {
  for (size_t i = 0; i < axes.size(); ++i) {
    __int128 value = start.data<T>()[i];
    if (value < 0 || value > static_cast<__int128>(source[axes[i]]) - region[axes[i]])
      throw std::runtime_error("[import_function] Dynamic start outside source region bounds.");
  }
}

void alloy_import_dynamic_bounds(const array& start, const std::vector<int>& axes,
    const Shape& source, const Shape& region, const AlloyIndexRanges& ranges) {
  if (!ranges.count(start.id())) return; // Computed starts are checked per call.
  switch (start.dtype().val()) {
    case Dtype::Val::int8: alloy_import_dynamic_bounds_typed<int8_t>(start, axes, source, region); break;
    case Dtype::Val::int16: alloy_import_dynamic_bounds_typed<int16_t>(start, axes, source, region); break;
    case Dtype::Val::int32: alloy_import_dynamic_bounds_typed<int32_t>(start, axes, source, region); break;
    case Dtype::Val::int64: alloy_import_dynamic_bounds_typed<int64_t>(start, axes, source, region); break;
    case Dtype::Val::uint8: alloy_import_dynamic_bounds_typed<uint8_t>(start, axes, source, region); break;
    case Dtype::Val::uint16: alloy_import_dynamic_bounds_typed<uint16_t>(start, axes, source, region); break;
    case Dtype::Val::uint32: alloy_import_dynamic_bounds_typed<uint32_t>(start, axes, source, region); break;
    case Dtype::Val::uint64: alloy_import_dynamic_bounds_typed<uint64_t>(start, axes, source, region); break;
    default: throw std::runtime_error("[import_function] Invalid dynamic start dtype.");
  }
}

// Called for raw and checked import. These proofs precede both output_shapes
// and array construction; evaluator metadata access is not itself validation.
void alloy_import_additional(Primitive& primitive, const std::vector<array>& inputs,
    const std::vector<Shape>& shapes, const std::vector<Dtype>& types,
    const AlloyIndexRanges& ranges) {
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
  if (dynamic_cast<Depends*>(&primitive)) {
    if (shapes.empty() || types.size() != shapes.size() || inputs.size() <= shapes.size() ||
        inputs.size() > static_cast<size_t>(std::numeric_limits<ShapeElem>::max()))
      fail("[import_function] Invalid depends arity.");
    for (size_t i = 0; i < shapes.size(); ++i) {
      if (shapes[i] != inputs[i].shape() || types[i] != inputs[i].dtype())
        fail("[import_function] Inconsistent depends output metadata.");
    }
    return;
  }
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
  if (auto* p = dynamic_cast<FFT*>(&primitive)) {
    arity(1);
    const auto& a = inputs[0];
    auto [axes, inverse, real, odd] = p->state();
    if (a.ndim() == 0 || axes.empty() || axes.size() > a.ndim() ||
        (odd && !(real && inverse)))
      fail("[import_function] Invalid FFT state.");
    std::unordered_set<size_t> seen;
    int64_t transformed = 1;
    for (auto ax : axes) {
      if (ax >= a.ndim() || !seen.insert(ax).second || a.shape(ax) <= 0)
        fail("[import_function] Invalid FFT axes or lengths.");
      transformed *= a.shape(ax);
      if (transformed > std::numeric_limits<ShapeElem>::max())
        fail("[checked_import] unsupported state: FFT normalization capacity");
    }
    Dtype in_type = real && !inverse ? float32 : complex64;
    Dtype out_type = real && inverse ? float32 : complex64;
    if (a.dtype() != in_type) fail("[import_function] Invalid FFT input dtype.");
    Shape shape = a.shape();
    if (real) {
      auto ax = axes.back();
      int64_t length = inverse ? 2LL*(shape[ax]-1)+int(odd) : shape[ax]/2+1;
      if (length <= 0 || length > std::numeric_limits<ShapeElem>::max())
        fail("[import_function] Invalid FFT real output length.");
      shape[ax] = static_cast<ShapeElem>(length);
    }
    alloy_import_shape(shape, out_type);
    output(shape, out_type);
    if (primitive.stream().device == Device::gpu) {
      // The native planner computes 2*n-1 and rounds Bluestein workspaces
      // up to a signed-int power of two, even for valid serialized shapes.
      for (auto ax : axes) {
        int64_t n = out_type == float32 ? shape[ax] : a.shape(ax);
        int64_t workspace = 1;
        while (workspace < 2*n-1 && workspace <= (1LL<<29)) workspace *= 2;
        __int128 batch = 1;
        for (size_t j = 0; j < shape.size(); ++j)
          if (j != ax) batch *= std::max(shape[j], a.shape(j));
        if (workspace > (1LL<<29) || batch*workspace > std::numeric_limits<ShapeElem>::max())
          fail("[checked_import] unsupported state: Metal FFT workspace capacity");
      }
    }
    return;
  }
  if (auto* p = dynamic_cast<Hadamard*>(&primitive)) {
    arity(1);
    const auto& a = inputs[0];
    if (a.ndim() == 0 || a.size() == 0 || a.shape(-1) <= 1 ||
        (a.dtype() != float32 && a.dtype() != float16 && a.dtype() != bfloat16))
      fail("[import_function] Invalid Hadamard input metadata.");
    int n = a.shape(-1);
    if ((n & (n-1)) != 0) {
      bool found = false;
      for (int m : {12, 20, 28}) {
        if (n % m == 0) { n /= m; found = true; break; }
      }
      if (!found || (n & (n-1)) != 0)
        fail("[import_function] Invalid Hadamard length decomposition.");
    }
    if (n > (1<<26) || !std::isfinite(p->state()))
      fail("[import_function] Invalid Hadamard scale or capacity.");
    output(a.shape(), a.dtype());
    return;
  }
  if (auto* p = dynamic_cast<Convolution*>(&primitive)) {
    arity(2);
    const auto& a = inputs[0]; const auto& w = inputs[1];
    if (a.ndim() < 3 || a.ndim() > 5 || w.ndim() != a.ndim() ||
        a.dtype() != w.dtype() ||
        (a.dtype() != float32 && a.dtype() != float16 && a.dtype() != bfloat16))
      fail("[import_function] Invalid convolution input metadata.");
    auto [strides, lo, hi, kd, id, groups, flip] = p->state();
    size_t dims = a.ndim() - 2;
    if (strides.size() != dims || lo.size() != dims || hi.size() != dims ||
        kd.size() != dims || id.size() != dims)
      fail("[import_function] Invalid convolution parameter lengths.");
    if (groups <= 0 || (dims == 3 && groups != 1) || a.shape(-1) <= 0 ||
        w.shape(-1) <= 0 || w.shape(0) <= 0 || a.shape(-1) % groups ||
        w.shape(0) % groups || static_cast<int64_t>(groups) * w.shape(-1) != a.shape(-1))
      fail("[import_function] Invalid convolution groups or channels.");
    Shape shape = a.shape(); shape.back() = w.shape(0);
    constexpr int64_t limit = std::numeric_limits<ShapeElem>::max();
    __int128 kernel = w.shape(-1), rows = std::max(ShapeElem{1}, a.shape(0));
    auto gcd = [](int64_t x, int64_t y) {
      while (y) { auto r = x % y; x = y; y = r; }
      return x;
    };
    for (size_t i = 0; i < dims; ++i) {
      if (strides[i] <= 0 || kd[i] <= 0 || id[i] <= 0 || lo[i] < 0 || hi[i] < 0 ||
          a.shape(i+1) <= 0 || w.shape(i+1) <= 0)
        fail("[import_function] Invalid convolution spatial state.");
      int64_t dilated = 1 + static_cast<int64_t>(a.shape(i+1)-1)*id[i];
      int64_t filter = 1 + static_cast<int64_t>(w.shape(i+1)-1)*kd[i];
      int64_t padded = dilated + lo[i] + static_cast<int64_t>(hi[i]);
      if (padded < filter) fail("[import_function] Convolution kernel exceeds padded input.");
      int64_t length = (padded-filter)/strides[i]+1;
      // Native CPU/Metal index expressions use signed int, including border
      // ceil divisions and last output origin plus the dilated filter span.
      int64_t full_input = static_cast<int64_t>(a.shape(i+1))*id[i];
      int64_t full_filter = static_cast<int64_t>(w.shape(i+1))*kd[i];
      if (full_input + lo[i] + static_cast<int64_t>(hi[i]) + strides[i] + full_filter > limit ||
          static_cast<int64_t>(id[i])/gcd(id[i],kd[i])*kd[i] > limit ||
          static_cast<int64_t>(id[i])/gcd(id[i],strides[i])*strides[i] > limit || length > limit)
        fail("[checked_import] unsupported state: convolution index arithmetic capacity");
      shape[i+1] = static_cast<ShapeElem>(length);
      kernel *= w.shape(i+1); rows *= length;
      if (kernel > limit || rows > limit)
        fail("[checked_import] unsupported state: convolution workspace capacity");
    }
    if (kernel * rows > limit)
      fail("[checked_import] unsupported state: convolution workspace capacity");
    if (primitive.stream().device == Device::gpu && dims <= 2) {
      auto aligned = [](int n) { return (static_cast<int64_t>(n)+31)/32*32; };
      auto padded_capacity = [&](const Shape& sh) {
        __int128 elements = aligned(sh.back());
        for (size_t j = 0; j+1 < sh.size(); ++j) elements *= std::max(ShapeElem{1},sh[j]);
        return elements <= limit;
      };
      if (!padded_capacity(a.shape()) || !padded_capacity(w.shape()) || !padded_capacity(shape) ||
          rows * (kernel / w.shape(-1)) * aligned(w.shape(-1)) > limit)
        fail("[checked_import] unsupported state: Metal convolution padded capacity");
      if (dims == 2 && groups == 1 && !flip && w.shape(1) == 3 && w.shape(2) == 3 &&
          strides[0] == 1 && strides[1] == 1 && kd[0] == 1 && kd[1] == 1 &&
          id[0] == 1 && id[1] == 1 && a.shape(-1)%32 == 0 && w.shape(0)%32 == 0) {
        __int128 padded = std::max(ShapeElem{1},a.shape(0))*static_cast<__int128>(a.shape(-1));
        __int128 tiles = std::max(ShapeElem{1},a.shape(0));
        for (size_t j = 0; j < 2; ++j) {
          int64_t extent = static_cast<int64_t>(a.shape(j+1))+2LL*lo[j];
          int64_t rounded = 6*((extent-2+5)/6)+2;
          if (rounded > limit) fail("[checked_import] unsupported state: Metal convolution transformed capacity");
          padded *= rounded;
          tiles *= (static_cast<int64_t>(shape[j+1])+5)/6;
        }
        if (padded > limit || 64LL*static_cast<__int128>(a.shape(-1))*w.shape(0) > limit ||
            64*tiles*(static_cast<int64_t>(a.shape(-1))+w.shape(0)) > limit)
          fail("[checked_import] unsupported state: Metal convolution transformed capacity");
      }
    }
    alloy_import_shape(shape, a.dtype());
    output(shape, a.dtype());
    return;
  }
  if (auto* p = dynamic_cast<View*>(&primitive)) {
    arity(1);
    const auto& source = inputs[0];
    Dtype type = p->state();
    auto input_bytes = source.dtype().size(), output_bytes = type.size();
    Shape shape = source.shape();
    if (shape.empty()) {
      if (input_bytes != output_bytes)
        fail("[import_function] Invalid scalar view width.");
    } else {
      int64_t bytes = static_cast<int64_t>(shape.back()) * input_bytes;
      if (bytes % output_bytes) fail("[import_function] Indivisible view last dimension.");
      int64_t length = bytes/output_bytes;
      if (length > std::numeric_limits<ShapeElem>::max())
        fail("[import_function] Overflowing view last dimension.");
      shape.back() = static_cast<ShapeElem>(length);
    }
    alloy_import_shape(shape, type);
    output(shape, type);
    if (type == bool_ && ranges.count(source.id())) {
      for (size_t i = 0; i < source.nbytes(); ++i) {
        if (source.data<uint8_t>()[i] > 1)
          fail("[import_function] Invalid Boolean view representation.");
      }
    }
    return;
  }
  if (auto* p = dynamic_cast<Arange*>(&primitive)) {
    arity(0);
    auto [start, stop, step] = p->state();
    if (!std::isfinite(start) || !std::isfinite(stop) || !std::isfinite(step) || step == 0)
      fail("[import_function] Invalid arange state.");
    double length = std::ceil((stop - start) / step);
    if (!std::isfinite(length) || length < std::numeric_limits<int>::min() ||
        length > std::numeric_limits<ShapeElem>::max())
      fail("[import_function] Invalid arange length.");
    auto size = static_cast<ShapeElem>(std::max(length, 0.0));
    Dtype type = types[0];
    if (type == bool_) fail("[import_function] Invalid arange dtype.");
    double next = start + step;
    if (!std::isfinite(next)) fail("[import_function] Invalid arange next value.");
    if (issubdtype(type, integer)) {
      bool is_signed = issubdtype(type, signedinteger);
      int bits = type.size() * 8;
      double upper = std::ldexp(1.0, bits - (is_signed ? 1 : 0));
      double lower = is_signed ? -upper : 0;
      auto valid_cast = [&](double value) {
        value = std::trunc(value);
        return value >= lower && value < upper;
      };
      if (!valid_cast(start) || !valid_cast(next))
        fail("[import_function] Unrepresentable arange scalar.");
      if (is_signed && bits >= 32) {
        __int128 first = static_cast<__int128>(std::trunc(start));
        __int128 delta = static_cast<__int128>(std::trunc(next)) - first;
        __int128 limit = __int128{1} << (bits - 1);
        __int128 after_last = first + static_cast<__int128>(size) * delta;
        // CPU increments once after writing the last element. Prove that
        // increment and the native typed subtraction, not just stored values.
        if (delta < -limit || delta >= limit || after_last < -limit || after_last >= limit)
          fail("[import_function] Overflowing signed arange progression.");
      }
    } else {
      double maximum = type == float16 ? 65504.0 : type == bfloat16 ?
          std::ldexp(2.0 - std::ldexp(1.0, -7), 127) : type == float64 ?
          std::numeric_limits<double>::max() : std::numeric_limits<float>::max();
      if (std::abs(start) > maximum || std::abs(next) > maximum)
        fail("[import_function] Unrepresentable arange scalar.");
    }
    output({size}, type);
    return;
  }
  if (auto* p = dynamic_cast<RandomBits*>(&primitive)) {
    arity(1);
    auto [shape, width] = p->state();
    if (width != 1 && width != 2 && width != 4)
      fail("[import_function] Invalid random bit width.");
    Dtype type = width == 1 ? uint8 : width == 2 ? uint16 : uint32;
    alloy_import_shape(shape, type);
    const auto& keys = inputs[0];
    if (keys.dtype() != uint32 || keys.ndim() == 0 || keys.shape(-1) != 2)
      fail("[import_function] Invalid random key metadata.");
    if (shape.size() + 1 < keys.ndim() ||
        !std::equal(keys.shape().begin(), keys.shape().end()-1, shape.begin()))
      fail("[import_function] Invalid random key batch prefix.");
    if (keys.size() > static_cast<size_t>(std::numeric_limits<ShapeElem>::max()))
      fail("[import_function] Random key count exceeds native indexing capacity.");
    output(shape, type);
    size_t elements = 1;
    for (int dim : shape) elements *= static_cast<size_t>(dim);
    if (elements > static_cast<size_t>(std::numeric_limits<ShapeElem>::max()))
      fail("[import_function] Random output exceeds native indexing capacity.");
    if (elements) {
      size_t key_count = keys.size()/2;
      // Prefix equality guarantees nonzero key_count for a nonempty output.
      size_t bytes_per_key = (elements/key_count)*width;
      size_t words_per_key = (bytes_per_key+3)/4;
      // Pinned Metal rbits{c} always stores four bytes for the primary word,
      // including its final odd word. Do not dispatch an unbounded short tail.
      if (primitive.stream().device == Device::gpu && bytes_per_key%4 && words_per_key%2)
        throw std::runtime_error("[checked_import] unsupported state: unaligned Metal random tail");
    }
    return;
  }
  if (dynamic_cast<MaskedScatter*>(&primitive)) {
    arity(3);
    const auto& destination = inputs[0];
    const auto& mask = inputs[1];
    const auto& source = inputs[2];
    if (destination.ndim() == 0 || mask.shape() != destination.shape() || mask.dtype() != bool_)
      fail("[import_function] Invalid masked scatter mask metadata.");
    if (source.ndim() == 0 || source.shape(0) != destination.shape(0) || source.dtype() != destination.dtype())
      fail("[import_function] Invalid masked scatter source metadata.");
    output(destination.shape(), destination.dtype());
    if (mask.size() && ranges.count(mask.id())) {
      size_t batches = mask.shape(0);
      size_t mask_batch = mask.size() / batches;
      size_t source_batch = source.size() / batches;
      const auto* values = mask.data<uint8_t>();
      for (size_t batch = 0; batch < batches; ++batch) {
        size_t used = 0;
        for (size_t i = 0; i < mask_batch; ++i) {
          if (values[batch * mask_batch + i] > 1)
            fail("[import_function] Invalid Boolean mask payload.");
          used += values[batch * mask_batch + i];
        }
        if (used > source_batch)
          fail("[import_function] Masked scatter source is shorter than mask population.");
      }
    }
    return;
  }
  if (auto* p = dynamic_cast<SliceUpdate*>(&primitive)) {
    arity(2);
    auto [kind, start, stop, strides] = p->state();
    if (kind < SliceUpdate::Max || kind > SliceUpdate::None)
      fail("[import_function] Invalid slice update reduction.");
    if (inputs[1].dtype() != inputs[0].dtype())
      fail("[import_function] Invalid slice update dtype.");
    Slice region(primitive.stream(), start, stop, strides);
    // The public constructor has already cast/broadcast the update. Reuse
    // Slice's normalized-start/original-stop and wide-footprint proof.
    alloy_import_broadcast_reduce_slice(region, {inputs[0]},
        {inputs[1].shape()}, {inputs[0].dtype()});
    output(inputs[0].shape(), inputs[0].dtype());
    return;
  }
  if (auto* p = dynamic_cast<NumberOfElements*>(&primitive)) {
    arity(1);
    auto [axes, inverted, type] = p->state();
    double value = 1;
    // Repeated and unsorted normalized axes are part of the native contract.
    for (int ax : axes) { axis(ax); value *= inputs[0].shape(ax); }
    if (inverted) value = 1.0 / value;
    if (issubdtype(type, integer)) {
      int bits = type.size() * 8 - (issubdtype(type, signedinteger) ? 1 : 0);
      if (!std::isfinite(value) || value >= std::ldexp(1.0, bits))
        fail("[import_function] Unrepresentable element count.");
    } else if (type != bool_) {
      double maximum = type == float16 ? 65504.0 : type == bfloat16 ?
          std::ldexp(2.0 - std::ldexp(1.0, -7), 127) : type == float64 ?
          std::numeric_limits<double>::max() : std::numeric_limits<float>::max();
      // Explicit infinities/NaNs are valid floating values (e.g. inverse zero).
      if (std::isfinite(value) && value > maximum)
        fail("[import_function] Unrepresentable element count.");
    }
    output({}, type);
    return;
  }
  if (dynamic_cast<DynamicSlice*>(&primitive) || dynamic_cast<DynamicSliceUpdate*>(&primitive)) {
    auto* sliced = dynamic_cast<DynamicSlice*>(&primitive);
    arity(sliced ? 2 : 3);
    const auto& source = inputs[0];
    const auto& start = inputs[sliced ? 1 : 2];
    std::vector<int> axes;
    Shape region;
    if (sliced) std::tie(axes, region) = sliced->state();
    else {
      axes = static_cast<DynamicSliceUpdate&>(primitive).state();
      region = inputs[1].shape();
      if (inputs[1].dtype() != source.dtype())
        fail("[import_function] Invalid dynamic update dtype.");
    }
    if (region.size() != source.ndim())
      fail("[import_function] Invalid dynamic region rank.");
    for (size_t i = 0; i < region.size(); ++i) {
      if (region[i] < 0 || region[i] > source.shape(i))
        fail("[import_function] Invalid dynamic region size.");
    }
    if (!issubdtype(start.dtype(), integer))
      fail("[import_function] Invalid dynamic start dtype.");
    if (start.ndim() > 1 || start.size() != axes.size() || axes.size() > source.ndim())
      fail("[import_function] Invalid dynamic start shape.");
    std::unordered_set<int> seen;
    for (int ax : axes) {
      axis(ax);
      if (!seen.insert(ax).second) fail("[import_function] Duplicate dynamic axis.");
    }
    alloy_import_dynamic_bounds(start, axes, source.shape(), region, ranges);
    output(sliced ? region : source.shape(), source.dtype());
    return;
  }
  if (auto* p = dynamic_cast<Pad*>(&primitive)) {
    arity(2);
    const auto& source = inputs[0];
    auto [axes, low, high] = p->state();
    if (axes.size() != low.size() || axes.size() != high.size())
      fail("[import_function] Invalid pad state lengths.");
    if (inputs[1].size() != 1 || inputs[1].dtype() != source.dtype())
      fail("[import_function] Invalid pad value metadata.");
    Shape shape = source.shape();
    // Pad stores original axes, including negatives and repeated axes.
    for (size_t i = 0; i < axes.size(); ++i) {
      int64_t ax = axes[i];
      if (ax < 0) ax += source.ndim();
      if (ax < 0 || ax >= static_cast<int64_t>(source.ndim()))
        fail("[import_function] Invalid pad axis.");
      if (low[i] < 0 || high[i] < 0)
        fail("[import_function] Negative pad width.");
      int64_t size = static_cast<int64_t>(shape[ax]) + low[i] + high[i];
      if (size > std::numeric_limits<ShapeElem>::max())
        fail("[import_function] Overflowing padded dimension.");
      shape[ax] = static_cast<ShapeElem>(size);
    }
    alloy_import_shape(shape, source.dtype());
    output(shape, source.dtype());
    return;
  }
  if (auto* q = dynamic_cast<fast::Quantize*>(&primitive)) {
    auto state = q->state();
    int group_size = std::get<1>(state);
    int bits = std::get<2>(state);
    QuantizationMode mode = std::get<3>(state);
    bool dequantize = std::get<4>(state);
    if (static_cast<int>(mode) < 0 || static_cast<int>(mode) > 3 ||
        group_size <= 0 || bits <= 0 || (32 % bits) != 0 ||
        ((group_size * bits) % 32) != 0)
      fail("[import_function] Invalid Quantize parameters.");
    size_t expected_in = dequantize ? (mode == QuantizationMode::Affine ? 3 : 2) : 1;
    size_t expected_out = dequantize ? 1 : (mode == QuantizationMode::Affine ? 3 : 2);
    if (inputs.size() != expected_in || shapes.size() != expected_out || types.size() != expected_out)
      fail("[import_function] Invalid Quantize arity.");
    if (inputs[0].ndim() == 0)
      fail("[import_function] Invalid Quantize input rank.");
    if (!dequantize && (!issubdtype(inputs[0].dtype(), floating) ||
                        inputs[0].shape(-1) % group_size != 0))
      fail("[import_function] Invalid Quantize input metadata.");
    if (dequantize && inputs[0].dtype() != uint32)
      fail("[import_function] Invalid Dequantize packed input dtype.");
    if (shapes != primitive.output_shapes(inputs))
      fail("[import_function] Inconsistent Quantize output shapes.");
    if (dequantize && !issubdtype(types[0], floating))
      fail("[import_function] Invalid Dequantize output dtype.");
    if (!dequantize && types[0] != uint32)
      fail("[import_function] Invalid Quantize packed output dtype.");
    return;
  }
  if (auto* qmm = dynamic_cast<QuantizedMatmul*>(&primitive)) {
    auto [group_size, bits, mode, transpose] = qmm->state();
    (void)transpose;
    if (static_cast<int>(mode) < 0 || static_cast<int>(mode) > 3 ||
        group_size <= 0 || bits <= 0 || (32 % bits) != 0)
      fail("[import_function] Invalid QuantizedMatmul parameters.");
    size_t expected_in = mode == QuantizationMode::Affine ? 4 : 3;
    if (inputs.size() != expected_in || shapes.size() != 1 || types.size() != 1)
      fail("[import_function] Invalid QuantizedMatmul arity.");
    if (inputs[0].ndim() < 2 || inputs[1].ndim() < 2 ||
        !issubdtype(inputs[0].dtype(), floating) || inputs[1].dtype() != uint32)
      fail("[import_function] Invalid QuantizedMatmul input metadata.");
    auto expected = primitive.output_shapes(inputs);
    if (expected.size() != 1)
      fail("[import_function] Inconsistent QuantizedMatmul output shapes.");
    output(expected[0], inputs[0].dtype());
    return;
  }
  if (dynamic_cast<GatherMM*>(&primitive)) {
    if (inputs.size() != 4 || shapes.size() != 1 || types.size() != 1)
      fail("[import_function] Invalid GatherMM arity.");
    const auto& a = inputs[0];
    const auto& b = inputs[1];
    const auto& li = inputs[2];
    const auto& ri = inputs[3];
    if (a.ndim() < 2 || b.ndim() < 2 || a.shape(-1) != b.shape(-2) ||
        !issubdtype(a.dtype(), floating) || b.dtype() != a.dtype())
      fail("[import_function] Invalid GatherMM operand metadata.");
    if (!issubdtype(li.dtype(), integer) || !issubdtype(ri.dtype(), integer) ||
        li.shape() != ri.shape())
      fail("[import_function] Invalid GatherMM index metadata.");
    auto expected = primitive.output_shapes(inputs);
    if (expected.size() != 1)
      fail("[import_function] Inconsistent GatherMM output shapes.");
    output(expected[0], a.dtype());
    return;
  }
  if (auto* gqmm = dynamic_cast<GatherQMM*>(&primitive)) {
    auto [group_size, bits, mode, transpose, ls, rs] = gqmm->state();
    (void)transpose; (void)ls; (void)rs;
    if (static_cast<int>(mode) < 0 || static_cast<int>(mode) > 3 ||
        group_size <= 0 || bits <= 0 || (32 % bits) != 0)
      fail("[import_function] Invalid GatherQMM parameters.");
    size_t min_in = mode == QuantizationMode::Affine ? 6 : 5;
    size_t max_in = mode == QuantizationMode::Nvfp4 ? 6 : min_in;
    if (inputs.size() < min_in || inputs.size() > max_in || shapes.size() != 1 || types.size() != 1)
      fail("[import_function] Invalid GatherQMM arity.");
    if (inputs[0].ndim() < 2 || inputs[1].ndim() < 2 ||
        !issubdtype(inputs[0].dtype(), floating) || inputs[1].dtype() != uint32)
      fail("[import_function] Invalid GatherQMM input metadata.");
    const auto& li = inputs[inputs.size() - 2];
    const auto& ri = inputs[inputs.size() - 1];
    if (!issubdtype(li.dtype(), integer) || !issubdtype(ri.dtype(), integer) ||
        li.shape() != ri.shape())
      fail("[import_function] Invalid GatherQMM index metadata.");
    auto expected = primitive.output_shapes(inputs);
    if (expected.size() != 1)
      fail("[import_function] Inconsistent GatherQMM output shapes.");
    output(expected[0], inputs[0].dtype());
    return;
  }
  if (auto* bmm = dynamic_cast<BlockMaskedMM*>(&primitive)) {
    if (bmm->state() <= 0)
      fail("[import_function] Invalid BlockMaskedMM block_size.");
    if (inputs.size() < 2 || inputs.size() > 5 || shapes.size() != 1 || types.size() != 1)
      fail("[import_function] Invalid BlockMaskedMM arity.");
    const auto& a = inputs[0];
    const auto& b = inputs[1];
    if (a.ndim() < 2 || b.ndim() < 2 || a.shape(-1) != b.shape(-2) ||
        !issubdtype(a.dtype(), floating) || b.dtype() != a.dtype())
      fail("[import_function] Invalid BlockMaskedMM operand metadata.");
    Shape out_shape = a.shape();
    out_shape.back() = b.shape(-1);
    output(out_shape, a.dtype());
    return;
  }
  if (dynamic_cast<fast::RMSNorm*>(&primitive)) {
    if (inputs.size() != 2 || shapes.size() != 1 || types.size() != 1)
      fail("[import_function] Invalid RMSNorm arity.");
    const auto& x = inputs[0];
    const auto& w = inputs[1];
    if (x.ndim() == 0 || !issubdtype(x.dtype(), floating) || w.dtype() != x.dtype())
      fail("[import_function] Invalid RMSNorm input metadata.");
    if (w.ndim() != 0 && (w.ndim() != 1 || w.size() != x.shape(-1)))
      fail("[import_function] Invalid RMSNorm weight shape.");
    if (fast::RMSNorm::use_fallback(primitive.stream()))
      fail("[import_function] RMSNorm requires a supported GPU stream.");
    output(x.shape(), x.dtype());
    return;
  }
  if (dynamic_cast<fast::RMSNormVJP*>(&primitive)) {
    if (inputs.size() != 3 || shapes.size() != 2 || types.size() != 2)
      fail("[import_function] Invalid RMSNormVJP arity.");
    const auto& x = inputs[0];
    const auto& w = inputs[1];
    const auto& g = inputs[2];
    if (x.ndim() == 0 || g.shape() != x.shape() || !issubdtype(x.dtype(), floating) ||
        w.dtype() != x.dtype() || g.dtype() != x.dtype())
      fail("[import_function] Invalid RMSNormVJP input metadata.");
    if (w.ndim() != 0 && (w.ndim() != 1 || w.size() != x.shape(-1)))
      fail("[import_function] Invalid RMSNormVJP weight shape.");
    if (fast::RMSNorm::use_fallback(primitive.stream()))
      fail("[import_function] RMSNormVJP requires a supported GPU stream.");
    if (shapes[0] != x.shape() || shapes[1] != w.shape() ||
        types[0] != x.dtype() || types[1] != w.dtype())
      fail("[import_function] Inconsistent RMSNormVJP output metadata.");
    return;
  }
  if (dynamic_cast<fast::LayerNorm*>(&primitive)) {
    if (inputs.size() != 3 || shapes.size() != 1 || types.size() != 1)
      fail("[import_function] Invalid LayerNorm arity.");
    const auto& x = inputs[0];
    const auto& w = inputs[1];
    const auto& b = inputs[2];
    if (x.ndim() == 0 || !issubdtype(x.dtype(), floating) ||
        w.dtype() != x.dtype() || b.dtype() != x.dtype())
      fail("[import_function] Invalid LayerNorm input metadata.");
    if (w.ndim() != 0 && (w.ndim() != 1 || w.size() != x.shape(-1)))
      fail("[import_function] Invalid LayerNorm weight shape.");
    if (b.ndim() != 0 && (b.ndim() != 1 || b.size() != x.shape(-1)))
      fail("[import_function] Invalid LayerNorm bias shape.");
    if (fast::LayerNorm::use_fallback(primitive.stream()))
      fail("[import_function] LayerNorm requires a supported GPU stream.");
    output(x.shape(), x.dtype());
    return;
  }
  if (dynamic_cast<fast::LayerNormVJP*>(&primitive)) {
    if (inputs.size() != 4 || shapes.size() != 3 || types.size() != 3)
      fail("[import_function] Invalid LayerNormVJP arity.");
    const auto& x = inputs[0];
    const auto& w = inputs[1];
    const auto& b = inputs[2];
    const auto& g = inputs[3];
    if (x.ndim() == 0 || g.shape() != x.shape() || !issubdtype(x.dtype(), floating) ||
        w.dtype() != x.dtype() || b.dtype() != x.dtype() || g.dtype() != x.dtype())
      fail("[import_function] Invalid LayerNormVJP input metadata.");
    if (w.ndim() != 0 && (w.ndim() != 1 || w.size() != x.shape(-1)))
      fail("[import_function] Invalid LayerNormVJP weight shape.");
    if (b.ndim() != 0 && (b.ndim() != 1 || b.size() != x.shape(-1)))
      fail("[import_function] Invalid LayerNormVJP bias shape.");
    if (fast::LayerNorm::use_fallback(primitive.stream()))
      fail("[import_function] LayerNormVJP requires a supported GPU stream.");
    if (shapes[0] != x.shape() || shapes[1] != w.shape() || shapes[2] != b.shape() ||
        types[0] != x.dtype() || types[1] != w.dtype() || types[2] != b.dtype())
      fail("[import_function] Inconsistent LayerNormVJP output metadata.");
    return;
  }
  if (auto* rope = dynamic_cast<fast::RoPE*>(&primitive)) {
    if ((inputs.size() != 2 && inputs.size() != 3) || shapes.size() != 1 || types.size() != 1)
      fail("[import_function] Invalid RoPE arity.");
    const auto& x = inputs[0];
    const auto& offset = inputs[1];
    auto state = rope->state();
    int dims = std::get<1>(state);
    if (x.ndim() < 3 || !issubdtype(x.dtype(), floating))
      fail("[import_function] Invalid RoPE input metadata.");
    if (dims <= 0 || (dims % 2) != 0 || dims > x.shape(-1))
      fail("[import_function] Invalid RoPE dims.");
    if (!issubdtype(offset.dtype(), integer) || offset.dtype().size() != 4 || offset.ndim() > 1)
      fail("[import_function] Invalid RoPE offset metadata.");
    if (inputs.size() == 3 &&
        (inputs[2].ndim() != 1 || inputs[2].shape(0) != dims / 2 || inputs[2].dtype() != float32))
      fail("[import_function] Invalid RoPE freqs metadata.");
    if (fast::RoPE::use_fallback(primitive.stream()))
      fail("[import_function] RoPE requires a supported GPU stream.");
    output(x.shape(), x.dtype());
    return;
  }
  if (auto* sdpa = dynamic_cast<fast::ScaledDotProductAttention*>(&primitive)) {
    auto state = sdpa->state();
    bool do_causal = std::get<2>(state);
    bool has_sinks = std::get<3>(state);
    int window_size = std::get<4>(state);
    bool output_logsumexp = std::get<5>(state);
    bool force_fused = std::get<6>(state);
    size_t base_inputs = has_sinks ? 4 : 3;
    if (inputs.size() != base_inputs && inputs.size() != base_inputs + 1)
      fail("[import_function] Invalid ScaledDotProductAttention arity.");
    bool has_arr_mask = inputs.size() == base_inputs + 1;
    const auto& q = inputs[0];
    const auto& k = inputs[1];
    const auto& v = inputs[2];
    if (q.ndim() != 4 || k.ndim() != 4 || v.ndim() != 4 ||
        !issubdtype(q.dtype(), floating) || k.dtype() != q.dtype() || v.dtype() != q.dtype())
      fail("[import_function] Invalid ScaledDotProductAttention QKV metadata.");
    if (q.shape(0) != k.shape(0) || q.shape(0) != v.shape(0) ||
        k.shape(1) != v.shape(1) || k.shape(2) != v.shape(2) || q.shape(3) != k.shape(3) ||
        q.shape(1) <= 0 || k.shape(1) <= 0 || (q.shape(1) % k.shape(1)) != 0)
      fail("[import_function] Incompatible ScaledDotProductAttention QKV shapes.");
    if (has_arr_mask) {
      const auto& mask = inputs[3];
      Shape mask_shape{q.shape(0), q.shape(1), q.shape(2), k.shape(2)};
      if (mask.shape() != mask_shape || (mask.dtype() != q.dtype() && mask.dtype() != bool_))
        fail("[import_function] Invalid ScaledDotProductAttention mask.");
    }
    if (has_sinks) {
      const auto& sinks = inputs[has_arr_mask ? 4 : 3];
      if (sinks.ndim() != 1 || sinks.shape(0) != q.shape(1) || sinks.dtype() != q.dtype())
        fail("[import_function] Invalid ScaledDotProductAttention sinks.");
    }
    if (fast::ScaledDotProductAttention::use_fallback(
            q, k, v, do_causal || has_arr_mask, has_arr_mask, do_causal,
            has_sinks, window_size, output_logsumexp, output_logsumexp,
            force_fused, primitive.stream()))
      fail("[import_function] ScaledDotProductAttention requires a supported fused GPU configuration.");
    Shape out_shape{q.shape(0), q.shape(1), q.shape(2), v.shape(3)};
    if (output_logsumexp) {
      Shape lse_shape{q.shape(0), q.shape(1), q.shape(2), 1};
      if (shapes.size() != 2 || types.size() != 2 ||
          shapes[0] != out_shape || shapes[1] != lse_shape ||
          types[0] != q.dtype() || types[1] != float32)
        fail("[import_function] Inconsistent ScaledDotProductAttention output metadata.");
    } else {
      output(out_shape, q.dtype());
    }
    return;
  }
  if (dynamic_cast<QRF*>(&primitive)) {
    if (inputs.size() != 1) fail("[import_function] Invalid QRF arity.");
    const auto& a = inputs[0];
    if (a.ndim() < 2 || a.shape(-1) == 0 || a.shape(-2) == 0)
      fail("[import_function] Invalid QRF input shape.");
    if (a.dtype() != float32 && a.dtype() != float64)
      fail("[import_function] Invalid QRF dtype.");
    int k = std::min(a.shape(-2), a.shape(-1));
    Shape q_shape = a.shape();
    q_shape.back() = k;
    Shape r_shape = a.shape();
    r_shape[r_shape.size() - 2] = k;
    if (shapes.size() != 2 || types.size() != 2 || shapes[0] != q_shape ||
        shapes[1] != r_shape || types[0] != a.dtype() || types[1] != a.dtype())
      fail("[import_function] Inconsistent QRF output metadata.");
    return;
  }
  if (auto* svd = dynamic_cast<SVD*>(&primitive)) {
    if (inputs.size() != 1) fail("[import_function] Invalid SVD arity.");
    const auto& a = inputs[0];
    if (a.ndim() < 2 || a.shape(-1) == 0 || a.shape(-2) == 0)
      fail("[import_function] Invalid SVD input shape.");
    if (a.dtype() != float32 && a.dtype() != float64 && a.dtype() != complex64)
      fail("[import_function] Invalid SVD dtype.");
    bool compute_uv = svd->state();
    Shape s_shape = a.shape();
    s_shape.pop_back();
    s_shape[a.ndim() - 2] = std::min(a.shape(-2), a.shape(-1));
    Dtype s_dtype = a.dtype() == complex64 ? float32 : a.dtype();
    if (!compute_uv) {
      output(s_shape, s_dtype);
      return;
    }
    Shape u_shape = a.shape();
    u_shape[a.ndim() - 2] = a.shape(-2);
    u_shape[a.ndim() - 1] = a.shape(-2);
    Shape vt_shape = a.shape();
    vt_shape[a.ndim() - 2] = a.shape(-1);
    vt_shape[a.ndim() - 1] = a.shape(-1);
    if (shapes.size() != 3 || types.size() != 3 || shapes[0] != u_shape ||
        shapes[1] != s_shape || shapes[2] != vt_shape || types[0] != a.dtype() ||
        types[1] != s_dtype || types[2] != a.dtype())
      fail("[import_function] Inconsistent SVD output metadata.");
    return;
  }
  if (dynamic_cast<Inverse*>(&primitive) || dynamic_cast<Cholesky*>(&primitive)) {
    arity(1);
    const auto& a = inputs[0];
    if (a.ndim() < 2 || a.shape(-1) == 0 || a.shape(-1) != a.shape(-2))
      fail("[import_function] Invalid square matrix input shape.");
    if (a.dtype() != float32 && a.dtype() != float64)
      fail("[import_function] Invalid square matrix dtype.");
    output(a.shape(), a.dtype());
    return;
  }
  if (auto* eig = dynamic_cast<Eig*>(&primitive)) {
    if (inputs.size() != 1) fail("[import_function] Invalid Eig arity.");
    const auto& a = inputs[0];
    if (a.ndim() < 2 || a.shape(-1) == 0 || a.shape(-1) != a.shape(-2))
      fail("[import_function] Invalid Eig input shape.");
    if (a.dtype() != float32 && a.dtype() != float64 && a.dtype() != complex64)
      fail("[import_function] Invalid Eig dtype.");
    Shape val_shape(a.shape().begin(), a.shape().end() - 1);
    bool compute_vec = eig->state();
    if (!compute_vec) {
      output(val_shape, complex64);
      return;
    }
    if (shapes.size() != 2 || types.size() != 2 || shapes[0] != val_shape ||
        shapes[1] != a.shape() || types[0] != complex64 || types[1] != complex64)
      fail("[import_function] Inconsistent Eig output metadata.");
    return;
  }
  if (auto* eigh = dynamic_cast<Eigh*>(&primitive)) {
    if (inputs.size() != 1) fail("[import_function] Invalid Eigh arity.");
    const auto& a = inputs[0];
    if (a.ndim() < 2 || a.shape(-1) == 0 || a.shape(-1) != a.shape(-2))
      fail("[import_function] Invalid Eigh input shape.");
    if (a.dtype() != float32 && a.dtype() != float64 && a.dtype() != complex64)
      fail("[import_function] Invalid Eigh dtype.");
    auto [uplo, compute_vec] = eigh->state();
    if (uplo != "L" && uplo != "U")
      fail("[import_function] Invalid Eigh uplo.");
    Shape val_shape(a.shape().begin(), a.shape().end() - 1);
    Dtype val_dtype = a.dtype() == complex64 ? float32 : a.dtype();
    if (!compute_vec) {
      output(val_shape, val_dtype);
      return;
    }
    if (shapes.size() != 2 || types.size() != 2 || shapes[0] != val_shape ||
        shapes[1] != a.shape() || types[0] != val_dtype || types[1] != a.dtype())
      fail("[import_function] Inconsistent Eigh output metadata.");
    return;
  }
  if (dynamic_cast<LogSumExp*>(&primitive)) {
    arity(1);
    if (inputs[0].ndim() == 0 || inputs[0].shape(-1) == 0)
      fail("[import_function] Invalid LogSumExp input shape.");
    if (!issubdtype(inputs[0].dtype(), floating))
      fail("[import_function] Invalid LogSumExp dtype.");
    Shape expected = inputs[0].shape();
    expected.back() = 1;
    output(expected, inputs[0].dtype());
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
