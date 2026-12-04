#pragma once

#include "mlx/c/array.h"
#include "mlx/c/closure.h"
#include "mlx/c/stream.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Thread-local native ABI error. Default mlx-c failures are recorded here too.
 * Borrowed until the next recorded error or supplemental operation on this
 * thread. Explicit raw mlx-c error-handler overrides retain their behavior. */
const char* mlx_alloy_last_error(void);

/* Status-bearing backend query: false availability is distinct from failure. */
int mlx_alloy_distributed_is_available(bool* result, const char* backend);

/* Public native vmap; mlx-c 0.8.0 only exposes internal trace/replace pieces. */
int mlx_alloy_vmap(mlx_closure* result, mlx_closure function,
                   const int* in_axes, size_t in_axes_len,
                   const int* out_axes, size_t out_axes_len);

/* MLX 0.32.5 attention, including native sliding-window semantics. */
int mlx_fast_scaled_dot_product_attention_windowed(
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
    mlx_stream stream);

#ifdef __cplusplus
}
#endif
