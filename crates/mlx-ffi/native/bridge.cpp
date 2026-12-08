#include "bridge.h"

#include "mlx/c/error.h"
#include "mlx/c/private/mlx.h"
#include "mlx/fast.h"
#include "mlx/distributed/distributed.h"
#include "mlx/transforms.h"
#include "mlx/export.h"

namespace mlx::core {
ImportedFunction alloy_import_checked_function(const std::string& file);
}

namespace {
thread_local std::string last_error;
}

// Internal linkage contract with the generated mlx-c default error adapter.
void alloy_mlx_record_error(const char* message) {
  last_error = message ? message : "unknown MLX error";
}

extern "C" const char* mlx_alloy_last_error(void) {
  return last_error.c_str();
}

extern "C" int mlx_alloy_import_function(mlx_imported_function* result, const char* file) {
  last_error.clear();
  try {
    if (!result || !file) throw std::invalid_argument("checked import requires output and path");
    *result = mlx_imported_function_new_(mlx::core::alloy_import_checked_function(file));
    return 0;
  } catch (const std::exception& error) {
    last_error = error.what();
    return 1;
  } catch (...) {
    last_error = "unknown native checked import exception";
    return 1;
  }
}

extern "C" int mlx_alloy_vmap(mlx_closure* result, mlx_closure function,
                               const int* in_axes, size_t in_axes_len,
                               const int* out_axes, size_t out_axes_len) {
  last_error.clear();
  try {
    if (!result || !function.ctx || (in_axes_len && !in_axes) ||
        (out_axes_len && !out_axes)) {
      throw std::invalid_argument("vmap requires callable, output, and readable axes");
    }
    std::vector<int> inputs, outputs;
    if (in_axes_len) inputs.assign(in_axes, in_axes + in_axes_len);
    if (out_axes_len) outputs.assign(out_axes, out_axes + out_axes_len);
    auto vectorized = mlx::core::vmap(mlx_closure_get_(function), inputs, outputs);
    // Native 0.32.5 trace validates `axis > ndim`, then indexes shape(axis).
    // Reject axis == ndim and values below the -1 unmapped sentinel before
    // that unchecked metadata access. The check must run on every application.
    auto safe_vectorized = [vectorized, inputs](const std::vector<mlx::core::array>& arrays) mutable {
      auto axes = inputs;
      if (axes.empty()) axes.resize(arrays.size(), 0);
      if (axes.size() != arrays.size()) {
        throw std::invalid_argument("vmap input axis count must match input count");
      }
      for (size_t i = 0; i < axes.size(); ++i) {
        if (axes[i] != -1 && (axes[i] < 0 || axes[i] >= arrays[i].ndim())) {
          throw std::invalid_argument("vmap input axis is out of range");
        }
      }
      return vectorized(arrays);
    };
    mlx_closure_set_(*result, safe_vectorized);
    return 0;
  } catch (const std::exception& error) {
    last_error = error.what();
    return 1;
  } catch (...) {
    last_error = "unknown native vmap exception";
    return 1;
  }
}

extern "C" int mlx_alloy_distributed_is_available(bool* result, const char* backend) {
  last_error.clear();
  try {
    if (result == nullptr || backend == nullptr) {
      throw std::invalid_argument("backend query requires output and backend name");
    }
    *result = mlx::core::distributed::is_available(backend);
    return 0;
  } catch (const std::exception& error) {
    last_error = error.what();
    return 1;
  } catch (...) {
    last_error = "unknown native backend query exception";
    return 1;
  }
}

extern "C" int mlx_fast_scaled_dot_product_attention_windowed(
    mlx_array* result,
    mlx_array queries,
    mlx_array keys,
    mlx_array values,
    float scale,
    int window_size,
    const char* mask_mode,
    mlx_array mask,
    mlx_array sinks,
    bool force_fused,
    mlx_stream stream) {
  last_error.clear();
  try {
    if (result == nullptr || mask_mode == nullptr) {
      throw std::invalid_argument("attention requires output and mask mode");
    }
    mlx_array_set_(
        *result,
        mlx::core::fast::scaled_dot_product_attention(
            mlx_array_get_(queries),
            mlx_array_get_(keys),
            mlx_array_get_(values),
            scale,
            window_size,
            mask_mode,
            mask.ctx ? std::make_optional(mlx_array_get_(mask)) : std::nullopt,
            sinks.ctx ? std::make_optional(mlx_array_get_(sinks)) : std::nullopt,
            force_fused,
            mlx_stream_get_(stream)));
    return 0;
  } catch (const std::exception& error) {
    last_error = error.what();
    return 1;
  } catch (...) {
    last_error = "unknown native attention exception";
    return 1;
  }
}
