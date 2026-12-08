// Independent C++ reference for public random::bits, absent from Python's API.
// Build against the separately installed, version-locked MLX reference wheel.
#include <iostream>
#include <limits>
#include <string>
#include "mlx/mlx.h"
#include "mlx/version.h"

int main() {
  namespace mx = mlx::core;
  if (std::string(mx::version()) != "0.32.5") return 2;
  std::cout << "# seed\twidth\tshape\tvalues\n";
  for (uint64_t seed : {uint64_t(0), uint64_t(42), std::numeric_limits<uint64_t>::max()}) {
    for (int width : {1, 2, 4}) {
      for (auto shape : {mx::Shape{}, mx::Shape{2, 3}, mx::Shape{0, 3}}) {
        auto out = mx::astype(mx::random::bits(shape, width, mx::random::key(seed), mx::Device::cpu), mx::uint32, mx::Device::cpu);
        mx::eval(out);
        std::cout << seed << '\t' << width << '\t';
        if (shape.empty()) std::cout << '-';
        for (size_t i = 0; i < shape.size(); ++i) std::cout << (i ? "," : "") << shape[i];
        std::cout << '\t';
        if (!out.size()) std::cout << '-';
        for (size_t i = 0; i < out.size(); ++i) std::cout << (i ? "," : "") << out.data<uint32_t>()[i];
        std::cout << '\n';
      }
    }
  }
}
