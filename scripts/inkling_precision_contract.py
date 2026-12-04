#!/usr/bin/env python3
"""Validate pinned source identities and explicit Inkling numerical-policy scope.

Pure standard-library metadata: never imports MLX or reads candidate arrays.
"""
import argparse
import hashlib
import json
from pathlib import Path

SOURCE_PINS = {'architecture': {'sha256': '6c2ea1859c77b8f255facaaa1ede45dc9d77ab4573a0fcc89c96f8b033eaddb5', 'identities': [{'symbol': 'Inkling2LoopRMSNorm', 'start_line': 775, 'end_line': 792}, {'symbol': 'Inkling2LoopUnweightedRMSNorm', 'start_line': 67, 'end_line': 78}, {'symbol': 'Inkling2LoopBlockAttentionResidual', 'start_line': 872, 'end_line': 897}, {'symbol': 'Inkling2LoopSlidingAttention', 'start_line': 591, 'end_line': 681}]}, 'vllm_cpu_oracle': {'sha256': '86bc14c8929c8fe8a99436bd47dbaf37e43c5fc5534a16579ab3e6effd57ce89', 'identities': [{'symbol': '_moe_reference', 'start_line': 550, 'end_line': 598}, {'symbol': 'test_bmm_matches_dequantized_matmul', 'start_line': 291, 'end_line': 354}]}, 'vllm_gpu_scales': {'sha256': 'c22ab11f1bd0b9624ac8296bcdf5e7f54ddeb373e3ad59e65aa62dad3f884139', 'identities': [{'symbol': '_row_scales', 'start_line': 348, 'end_line': 355}]}, 'mlx_public_norm': {'sha256': '2536e67f55c22187f47685ca9986b9945db83b59fdfff60d46aa27c2666ab64b', 'identities': [{'symbol': 'array rms_norm(', 'start_line': 53}]}, 'mlx_public_matmul': {'sha256': '1b53ba745f589baa29ddf3ee4ce23c5643bb9d10b80e673e811cb649029585f6', 'identities': [{'symbol': 'array matmul(', 'start_line': 3650}]}, 'mlx_cpu_matmul': {'sha256': '1102be48a923dc8d446278d1fb21e055a513420b7be42134d57cba8548d3b9d7', 'identities': [{'symbol': 'void Matmul::eval_cpu', 'start_line': 109}]}, 'vllm_gpu_activation': {'sha256': 'cfe5c9953da78906a4c4f09848d5fee15ef0260cf110438e37a3c0b341aa4a2f', 'identities': [{'symbol': '_sigmoid_approx', 'start_line': 21, 'end_line': 31}, {'symbol': '_div_rn', 'start_line': 35, 'end_line': 45}, {'symbol': '_softcap', 'start_line': 49, 'end_line': 59}, {'symbol': '_situ', 'start_line': 63, 'end_line': 79}]}, 'vllm_gpu_bmm': {'sha256': 'ac7cddf5e1de1ed9142c69f47267f768c63a09a02175391ae42a8bfa2bedbc73', 'identities': [{'symbol': 'bmm', 'start_line': 291, 'end_line': 329}]}, 'vllm_gpu_mxfp8': {'sha256': '58431169170558babc59b193eecfa94ddc57d4bfd89d02c5fab20698decc7799', 'identities': [{'symbol': '_mxfp8_block', 'start_line': 15, 'end_line': 30}]}}
POLICY = {
    "architecture": "Pinned original equations and explicit source dtype casts",
    "cpu_oracle": "Original test oracle uses F64 dequantized GEMM/expert combination; remains a separate unchanged gate",
    "gpu_reference": "F32 source algebra and correctly rounded row-scale reciprocal; independent transcendental implementation, no PTX/CUDA equivalence claim",
    "mlx_norm": "Public MLX fast.rms_norm F32 implementation of source equation; framework realization, not Torch bitwise equivalence",
    "mlx_linear": "Public MLX native BF16 matmul at source compute dtype; backend/geometry numerical behavior, not universal F32 accumulation guarantee",
    "attention_product": "F32 product then BF16 output supported by exact independent bounded midpoint/product fixtures; no universal GEMM equivalence inference",
    "exact_quantization": "Exact packing/scale/projection fixtures qualify only tested operands, formats, and backends",
    "backend_equivalence": "CPU and Metal evaluated independently; equality must be measured per case and geometry",
    "numerical_reference": "Original Torch and independent MLX provide complementary evidence for one original-source numerical contract; neither replaces the other",
    "chronology": "Frozen before this conformance comparison; generated after existing Rust implementation, does not fulfill original before-replacement calibration chronology",
    "acceptance": "One unified outcome requires all applicable original-source and MLX checks; original failures retained, no selectable acceptance contract and no tolerance widened",
}

def validate_policy(policy):
    if policy != POLICY:
        raise ValueError("unknown or modified precision policy")


def generate_contract(paths, policy=None):
    validate_policy(POLICY if policy is None else policy)
    if set(paths) != set(SOURCE_PINS):
        raise ValueError("missing or unknown pinned source identity")
    verified = {}
    for name, pin in SOURCE_PINS.items():
        path = Path(paths[name])
        if hashlib.sha256(path.read_bytes()).hexdigest() != pin["sha256"]:
            raise ValueError(f"pinned source changed: {name}")
        verified[name] = dict(pin, path=str(path))
    return dict(schema_version=1, mlx_version="0.32.5",
        mlx_revision="cfc675e9e59cb6ee29a647cf8fe87ef844eff879",
        policy=dict(POLICY), sources=verified,
        required_evidence=["original_torch", "independent_mlx"],
        required_backends=["Cpu", "Gpu"],
        original_gate_status="required evidence; historical failures remain failures",
        state_qualification="one unified original-source contract; all applicable Torch and MLX checks must pass")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-paths", type=Path, required=True,
                        help="JSON object mapping exact SOURCE_PINS names to source paths")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    contract = generate_contract(json.loads(args.source_paths.read_text()))
    with args.output.open("x") as output:
        output.write(json.dumps(contract, indent=2) + "\n")

if __name__ == "__main__":
    main()
