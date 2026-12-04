# Inkling original quantization and MLX precision contract

This document distinguishes the original model's required numerical semantics
from a particular framework's floating-point implementation. It applies to the
pinned original-format synthetic checkpoint and MLX 0.32.5 qualification. It does
not qualify trained payloads, CUDA kernels, performance, or normal sessions.

There is one original-source numerical contract and one shared MLX execution
path. CPU and Metal are backends of that path. Original Torch and independent
MLX references supply complementary evidence for the same contract; they are
not selectable acceptance policies. A passing subcheck cannot make the unified
outcome pass while another required comparison fails.

## Authority and source identities

The goal's fixed decisions require MLX-native execution, original activation and
weight quantization, and two complementary references: original model/quantization
and independent MLX 0.32.5. They expressly exclude reproducing CPU SIMD instruction
order. Gate 2 requires exact discrete checks, version-locked upstream dtype-specific
floating operation tolerances, and independently frozen model calibration before
replacement testing. This document neither changes those decisions nor introduces
new tolerances.

Sources are identified by repository-relative paths and SHA-256, so local caches
are not required to interpret this product contract. Line numbers below refer to
these exact bytes.

| Source | Version / SHA-256 |
| --- | --- |
| Transformers `models/inkling2_loop/modeling_inkling2_loop.py` | `6c2ea1859c77b8f255facaaa1ede45dc9d77ab4573a0fcc89c96f8b033eaddb5` |
| vLLM revision | `0c1634b03aa5c6976f098485b0da6050db7c4514` |
| vLLM `tests/models/inkling2/test_moe.py` | `86bc14c8929c8fe8a99436bd47dbaf37e43c5fc5534a16579ab3e6effd57ce89` |
| vLLM `vllm/models/inkling2/nvidia/ops/moe.py` | `c22ab11f1bd0b9624ac8296bcdf5e7f54ddeb373e3ad59e65aa62dad3f884139` |
| vLLM `vllm/models/inkling2/nvidia/ops/activation.py` | `cfe5c9953da78906a4c4f09848d5fee15ef0260cf110438e37a3c0b341aa4a2f` |
| vLLM `vllm/models/inkling2/nvidia/ops/mxfp8.py` | `58431169170558babc59b193eecfa94ddc57d4bfd89d02c5fab20698decc7799` |
| vLLM `vllm/models/inkling2/nvidia/ops/trtllm_bmm.py` | `ac7cddf5e1de1ed9142c69f47267f768c63a09a02175391ae42a8bfa2bedbc73` |
| Four Over Six revision | `dadfad6901d473a734fe71e0b082e70ee993e23a` |
| Four Over Six `src/fouroversix/quantize/pytorch/reference.py` | `a953d69aa757cd0e64d9b78a0fb2f101254872bc4b4aba55c091584b10faba60` |
| Original `hf_quant_config.json` | `7c656207d3ce37879c7be209a036b0dde43bf01f78159bff06880b868ed57143` |
| MLX revision / release | `cfc675e9e59cb6ee29a647cf8fe87ef844eff879` / `0.32.5` |
| MLX `mlx/fast.cpp` | `2536e67f55c22187f47685ca9986b9945db83b59fdfff60d46aa27c2666ab64b` |
| MLX `mlx/backend/cpu/matmul.cpp` | `1102be48a923dc8d446278d1fb21e055a513420b7be42134d57cba8548d3b9d7` |
| MLX `mlx/backend/cpu/reduce.cpp` | `5c9e3fe80074e99da8552eb7876692859fecc280d9bb44da5667daa9ac69209b` |

The frozen synthetic checkpoint SHA is
`557ed18418c4fc839bb855f4d54ed7b660dac37a2e1229ae45e4959a9ff5f2d9`.
Reference manifests must additionally identify configuration, name mapping,
generator, operator policy, backend, token IDs, and mode. A source identity alone
is not evidence that a backend or test ran.

## Required original semantics

1. **Storage and quantization:** distinguish raw E4M3 code bytes from numerical
   casts. NVFP4 uses 16-value blocks, E2M1 values, E4M3 scales, per-token amax,
   nearest rounding, and the metadata-selected Four Over Six MAE scale rule.
   MXFP8 uses 32-value blocks, E4M3 values and UE8M0 block scales. Preserve
   low-first FP4 nibble packing, expert layouts, interleaved gate/up pairs,
   outer amax/denominator metadata, and specified tie behavior. These discrete
   rules admit exact fixture comparisons; a format name alone establishes none
   of them. Four Over Six `compute_nv_scale_factors`/`select_fouroversix` and
   vLLM `mxfp8.py::_mxfp8_block` are the independent encoding authorities.
2. **Architecture types and casts:** original RMSNorm converts input to F32,
   computes squared mean and reciprocal square root with epsilon, multiplies
   normalized states by weight, and casts the result to the original input type
   (`Inkling2LoopRMSNorm.forward`, architecture lines 775–790). A native fused
   implementation must preserve this type contract. Supplying F32 operands and
   F32 weights to shared MLX RMSNorm, followed by the explicit original output
   cast, avoids accidentally moving BF16 rounding before the weight multiply.
   Weighted and unweighted normalization must use their source epsilon.
3. **Attention:** original `eager_attention_forward`, lines 113–146, applies
   query/key matmul, scalar scaling, relative bias, and mask in order; sinks add
   one zero-value softmax logit per query. Softmax uses F32 logits, probabilities
   cast back to query type, then content matmul. Preserve the BF16 boundaries,
   causal/window masks, grouped KV head ordering, relative-distance extent, and
   global position-dependent scaling. F32 accumulation of exact BF16 operands
   followed by BF16 content output is a numerical implementation of that output
   contract; it is not proof of executing Torch's or CUDA's kernel.
4. **State:** cache identities follow application rather than physical layer.
   The original 24-layer schedule has 48 applications with independent KV and
   four convolution states. `Inkling2LoopDynamicShortConvolution.forward`, lines
   441–504, defines lag zero as current token and sums F32 products before the
   residual/divisor/output cast. Preserve static convolution orientation,
   previous-token tails, loop restart/message retrieval, residual block
   boundaries, and chronological future-required cache suffixes. A local
   window retains `window−1` future-required KV rows in the original dynamic
   cache; a larger fixed backing buffer can be compared by chronological suffix.
   Matching logits alone does not establish any of these state requirements.

## CPU reference and original GPU algebra are distinct

The original test reference is intentionally high precision. In
`test_moe.py::_moe_reference`, lines 550–598, dequantized weights become F64;
NV outer scales are distributed onto decoded weights/activations before the
F64 matrix product; projection output casts to BF16. Gate/up are converted to
F64 for activation arithmetic, and expert outputs accumulate in F64 before the
final BF16 cast. Some scalar scale expressions are evaluated in their existing
F32 tensor dtype **before** `.double()`; describing every step as exact F64 would
also misstate this source. Its `quantize` branch depends on original platform
capabilities; a reference manifest must state which branch it selected.

Original GPU `moe.py::_row_scales`, lines 348–355, instead explicitly computes
`(activation_amax * weight_amax) * rcp_rn(1536 * denominator)` in F32. The
block-scaled matrix product receives this combined outer epilogue before BF16
output. `activation.py::_situ`, lines 63–80, loads BF16 interleaved gate/up,
uses F32 activation arithmetic in the written association
`(((softcapped_gate * sigmoid(raw_gate)) * softcapped_up) * route_weight)`,
and casts to BF16 before down-input quantization. Its sigmoid and softcap
helpers, lines 21–55, contain PTX approximate transcendental instructions.

Consequently the CPU-F64 test equation, GPU-F32 algebra, a Torch-F32 algebra
replay, and a native MLX replay are separately labeled references. Reassociating
scales or changing accumulation precision can alter a BF16 midpoint despite
identical discrete quantization. CPU reference values must remain preserved;
a source-derived GPU-F32 reference does not retroactively make them wrong.
An MLX replay of GPU algebra does not measure the original GPU kernel or emulate
its approximate transcendental instruction implementation.

## What MLX source guarantees, and what remains numerical behavior

MLX `fast.cpp::rms_norm`, lines 53–112, validates ranks/weight shape, derives
output type from input and weight, and defines a F32 square/mean/rsqrt fallback.
Its graph and specialized primitive implement the normalization equation;
this is not a promise of Torch's reduction tree or reciprocal-square-root bits.
The fallback casts normalized values to its output type before multiplying the
weight, hence callers must choose operand types deliberately as described above.

MLX CPU `Matmul::eval_cpu` (matmul.cpp line 109 onward) delegates through native
dtype dispatch; CPU reductions construct a reduction plan (reduce.cpp line 167)
and dispatch by dtype (`Reduce::eval_cpu`, line 489 onward). Shape, strides,
backend, kernel specialization, and reduction implementation can change floating
rounding while retaining the operation/type contract. F32 does not prescribe a
single summation order or bitwise agreement between frameworks, CPU and Metal,
full batches and incremental calls. Algebraic equality of `rsqrt(x)` and
`1/sqrt(x)` likewise does not establish identical floating evaluation.

This is a bounded source conclusion: these inspected implementations do not
establish cross-framework bitwise identity. It does not exempt a discrepancy
from diagnosis. Wrong dtypes, misplaced casts/scales, incorrect quantization,
state layout, mask, or update order remain semantic failures even when their
observed floating error is small. A nearby BF16 midpoint is evidence to inspect
operands and stages, not permission to add a constant, replay a CPU instruction
order, or widen a gate.

## Layered validation without changing existing gates

1. **Keep historical results intact.** Preserve original Torch fixture bytes,
   tolerances, source hashes, and failed full-state comparisons. Label these
   results with their actual CPU-F64 or GPU-F32 reference policy and backend.
   A passing independent MLX comparison must not overwrite or relabel a failed
   Torch comparison as passed.
2. **Prove discrete/source invariants independently.** Exact shape/dtype, byte
   packing, scales, quantization ties, routing identities where specified, and
   all 48 cache/application mappings remain necessary. Floating operation tests
   use the already version-locked upstream dtype-specific criteria. Component
   proofs do not establish full-decoder qualification.
3. **Freeze the independent MLX oracle before candidate comparison.** Inputs
   are pinned original checkpoint/config/metadata and archived token IDs only.
   Record the operator policy and generator hashes before comparisons; keep
   CPU/Metal and full/incremental/chunked results distinct. Rust candidate
   arrays, target failures, or expected output values must not supply numerical
   operands or determine a tolerance.
   The current full-decoder MLX oracle was generated after the existing Rust
   implementation and frozen before its own conformance comparisons. It does
   not retroactively establish calibration before replacement development.
4. **Compare matching executions with unchanged gates.** Check prompt and
   continuation logits plus every KV and convolution state at all required
   boundaries, including local-window wrap and chunk crossings. Report the
   independent references' cross-mode variation separately. A matching-backend
   MLX pass establishes Rust-to-MLX conformance for that case; original source
   conformance and preserved cross-framework discrepancies remain separate
   evidence. If a required frozen gate fails, report it failed and continue
   source/operand diagnosis; this document provides no waiver.
5. **Keep release gates separate.** Numerical synthetic references do not
   establish trained-model behavior, ordinary session wiring, cancellation,
   resource recovery, ABI completeness, regressions, or measured performance.
   Production qualification stays unavailable until its required evidence exists.
