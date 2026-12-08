#!/usr/bin/env python3
"""Independent MLX 0.32.5 original-Inkling quantization reference helpers.

Equations are transcribed from pinned Four Over Six and original vLLM sources,
not imported from the Rust implementation. FP8 is represented by explicit code
bytes because MLX has no E4M3 storage dtype. This is reference tooling only.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import struct

import mlx.core as mx

MLX_VERSION = "0.32.5"
VLLM_REVISION = "0c1634b03aa5c6976f098485b0da6050db7c4514"
FOUROVERSIX_REVISION = "dadfad6901d473a734fe71e0b082e70ee993e23a"
METADATA_SHA256 = "7c656207d3ce37879c7be209a036b0dde43bf01f78159bff06880b868ed57143"
SOURCE_HASHES = {
    "vllm/models/inkling2/nvidia/ops/mxfp8.py": "58431169170558babc59b193eecfa94ddc57d4bfd89d02c5fab20698decc7799",
    "vllm/models/inkling2/nvidia/ops/moe.py": "c22ab11f1bd0b9624ac8296bcdf5e7f54ddeb373e3ad59e65aa62dad3f884139",
    "vllm/models/inkling2/nvidia/ops/activation.py": "cfe5c9953da78906a4c4f09848d5fee15ef0260cf110438e37a3c0b341aa4a2f",
    "vllm/models/inkling2/nvidia/ops/trtllm_bmm.py": "ac7cddf5e1de1ed9142c69f47267f768c63a09a02175391ae42a8bfa2bedbc73",
    "tests/models/inkling2/test_moe.py": "86bc14c8929c8fe8a99436bd47dbaf37e43c5fc5534a16579ab3e6effd57ce89",
}
FOUROVERSIX_REFERENCE_SHA256 = "a953d69aa757cd0e64d9b78a0fb2f101254872bc4b4aba55c091584b10faba60"
F4 = (0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_provenance(source_root: Path, fouroversix_source: Path | None = None,
                      quant_metadata: Path | None = None) -> dict:
    """Verify the exact numerical source identities before creating an oracle."""
    source_root = Path(source_root)
    version = importlib.metadata.version("mlx")
    if version != MLX_VERSION:
        raise ValueError(f"reference requires MLX {MLX_VERSION}, found {version}")
    files = {}
    for name, expected in SOURCE_HASHES.items():
        path = source_root / name
        if sha256(path) != expected:
            raise ValueError(f"pinned source changed: {path}")
        files[str(path)] = expected
    if fouroversix_source is None:
        fouroversix_source = (source_root.parent.parent / "fouroversix-reference/source" /
                              ("fouroversix-" + FOUROVERSIX_REVISION))
    reference = Path(fouroversix_source) / "src/fouroversix/quantize/pytorch/reference.py"
    if sha256(reference) != FOUROVERSIX_REFERENCE_SHA256:
        raise ValueError("pinned Four Over Six reference changed")
    files[str(reference)] = FOUROVERSIX_REFERENCE_SHA256
    metadata = Path(quant_metadata) if quant_metadata else source_root.parent / "hf_quant_config.json"
    if sha256(metadata) != METADATA_SHA256:
        raise ValueError("original activation metadata changed")
    files[str(metadata)] = METADATA_SHA256
    return dict(mlx_version=version, vllm_revision=VLLM_REVISION,
        fouroversix_revision=FOUROVERSIX_REVISION, source_sha256=files,
        helper_sha256=sha256(Path(__file__)),
        equations=["FourOverSix compute_nv_scale_factors/select_fouroversix, ScaleRule.mae nearest",
                   "original _mxfp8_block round-up exponent and E4M3 nearest-even",
                   "NV F32 block-scaled GEMM followed by combined GPU F32 outer epilogue before BF16"],
        limitations=["MLX reference operation/backend behavior, not execution of original PTX/CUDA kernels",
                     "FP8 conversion uses analytical IEEE E4M3FN rounding; packing and scale fixtures must pass separately"])


def load_checkpoint(path: Path, expected_sha256: str | None = None) -> dict[str, mx.array]:
    """Read original safetensors without dtype-changing third-party loaders.

    Original names are retained. F8_E4M3 tensors remain uint8 *code bytes*;
    callers must use decode_e4m3/decode_weight rather than numeric casts.
    BF16 and F32 numerical tensors retain their declared numerical dtype.
    """
    path = Path(path)
    if path.is_dir():
        files = sorted(path.glob("*.safetensors"))
        if not files:
            raise ValueError("checkpoint directory has no safetensors")
        if expected_sha256 and len(files) != 1:
            raise ValueError("single payload hash cannot identify multiple checkpoint shards")
    else:
        files = [path]
    result = {}
    for payload in files:
        raw = payload.read_bytes()
        if expected_sha256 and hashlib.sha256(raw).hexdigest() != expected_sha256:
            raise ValueError("checkpoint payload identity changed")
        if len(raw) < 8:
            raise ValueError("truncated checkpoint header")
        header_len = struct.unpack_from("<Q", raw)[0]
        if header_len > len(raw) - 8:
            raise ValueError("checkpoint header exceeds payload")
        header = json.loads(raw[8:8 + header_len])
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            if name in result:
                raise ValueError("duplicate checkpoint tensor")
            start, end = meta["data_offsets"]
            if not 0 <= start <= end <= len(raw) - 8 - header_len:
                raise ValueError("checkpoint tensor range exceeds payload")
            data = raw[8 + header_len + start:8 + header_len + end]
            shape = tuple(meta["shape"])
            count = math.prod(shape)
            dtype = meta["dtype"]
            if dtype == "BF16":
                if len(data) != count * 2:
                    raise ValueError("BF16 tensor byte length mismatch")
                values = [struct.unpack("<f", struct.pack("<I", b << 16))[0]
                          for b in struct.unpack("<" + "H" * count, data)]
                array = mx.array(values, mx.float32).astype(mx.bfloat16)
            elif dtype == "F32":
                if len(data) != count * 4:
                    raise ValueError("F32 tensor byte length mismatch")
                array = mx.array(struct.unpack("<" + "f" * count, data), mx.float32)
            elif dtype in ("U8", "F8_E4M3", "F8_E4M3FN"):
                if len(data) != count:
                    raise ValueError("byte tensor length mismatch")
                array = mx.array(list(data), mx.uint8)
            elif dtype == "U32":
                if len(data) != count * 4:
                    raise ValueError("U32 tensor byte length mismatch")
                array = mx.array(struct.unpack("<" + "I" * count, data), mx.uint32)
            else:
                raise ValueError(f"unsupported original reference dtype: {dtype}")
            result[name] = array.reshape(shape)
    return result


def _f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def decode_e4m3(codes: mx.array) -> mx.array:
    """Exact mathematical interpretation of finite E4M3FN code bytes."""
    u = codes.astype(mx.uint32)
    exponent, mantissa = (u >> 3) & 15, u & 7
    magnitude = mx.where(exponent == 0, mantissa.astype(mx.float32) * (2. ** -9),
        (1. + mantissa.astype(mx.float32) / 8.) * mx.power(2., exponent.astype(mx.float32) - 7.))
    magnitude = mx.where((exponent == 15) & (mantissa == 7), mx.array(float("nan")), magnitude)
    return mx.where((u & 128) != 0, -magnitude, magnitude)


def encode_e4m3(x: mx.array) -> tuple[mx.array, mx.array]:
    """Saturating nearest-even E4M3FN using IEEE spacing, not a candidate LUT."""
    x = x.astype(mx.float32)
    magnitude = mx.minimum(mx.abs(x), 448.)
    exponent = mx.floor(mx.log2(mx.maximum(magnitude, 2. ** -6)))
    spacing = mx.where(magnitude < 2. ** -6, mx.array(2. ** -9), mx.power(2., exponent - 3.))
    rounded = mx.minimum(mx.round(magnitude / spacing) * spacing, 448.)
    bits = rounded.view(mx.uint32)
    normal = ((((bits >> 23) & 255) - 120) << 3) | ((bits >> 20) & 7)
    subnormal = mx.round(rounded * 512.).astype(mx.uint32)
    positive_code = mx.where(rounded < 2. ** -6, subnormal, normal)
    sign = x.view(mx.uint32) >> 31
    codes = (positive_code | (sign << 7)).astype(mx.uint8)
    return decode_e4m3(codes), codes


def _e2m1(x: mx.array) -> tuple[mx.array, mx.array]:
    """Four Over Six fake_quantize_to_e2m1 nearest equations and byte packing."""
    a = mx.abs(x)
    half = mx.round(2. * a) / 2.
    whole = mx.round(a)
    double = 2. * mx.round(a / 2.)
    magnitude = mx.where(a < 2., half, mx.where(a < 4., whole, double))
    signed = mx.sign(x) * magnitude
    code = mx.where(magnitude < 2., magnitude * 2.,
                    mx.where(magnitude < 4., magnitude + 2., magnitude / 2. + 4.)).astype(mx.uint32)
    sign = signed.view(mx.uint32) >> 31
    return signed, (code | (sign << 3)).astype(mx.uint8)


def nvfp4_activations(x: mx.array) -> dict[str, mx.array]:
    """Per-row amax and per16 MAE selection from pinned Four Over Six equations."""
    if x.ndim != 2 or min(x.shape) <= 0 or x.shape[1] % 16:
        raise ValueError("NVFP4 reference requires nonempty [rows,width%16==0]")
    x = x.astype(mx.float32)
    rows, width = x.shape
    blocks = x.reshape(rows, width // 16, 16)
    amax = mx.max(mx.abs(x), axis=-1, keepdims=True)
    encode = mx.where(amax != 0, 1536. / amax, 0.)[:, :, None]
    decode = mx.where(amax != 0, 1. / (1536. / amax), 0.)[:, :, None]
    base_scale = (mx.max(mx.abs(blocks), axis=-1, keepdims=True) / 6.) * encode
    candidates = []
    for expansion in (1., 1.5):
        scales, scale_bytes = encode_e4m3(base_scale * expansion)
        scaled = mx.where(scales != 0, blocks * (1. / (decode * scales)), 0.)
        values, codes = _e2m1(scaled)
        # Preserve Four Over Six's MAE comparison association explicitly.
        decoded = ((values * scales) * amax[:, :, None]) / 1536.
        error = mx.sum(mx.abs(decoded - blocks), axis=-1, keepdims=True)
        candidates.append((values, codes, scales, scale_bytes, error))
    six, four = candidates
    select_four = four[4] < six[4]
    values = mx.where(select_four, four[0], six[0])
    codes = mx.where(select_four, four[1], six[1]).reshape(rows, width)
    scales = mx.where(select_four, four[2], six[2])
    scale_bytes = mx.where(select_four, four[3], six[3])
    packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
    block_decoded = (values * scales).reshape(rows, width)
    # Reference reconstruction, distinct from GPU projection's epilogue scale.
    decoded = (block_decoded * amax) / 1536.
    return dict(packed=packed.astype(mx.uint8), scale_bytes=scale_bytes.reshape(rows, width // 16),
        scales=scales.reshape(rows, width // 16), amax=amax,
        block_decoded=block_decoded, decoded=decoded)


def mxfp8_activations(x: mx.array) -> dict[str, mx.array]:
    """Original _mxfp8_block F32 exponent rounding and finite E4M3 conversion."""
    if x.ndim != 2 or min(x.shape) <= 0 or x.shape[1] % 32:
        raise ValueError("MXFP8 reference requires nonempty [rows,width%32==0]")
    x = x.astype(mx.float32)
    rows, width = x.shape
    blocks = x.reshape(rows, width // 32, 32)
    amax = mx.max(mx.abs(blocks), axis=-1, keepdims=True)
    raw_scale = amax * _f32(1. / 448.)
    exponent = ((raw_scale.view(mx.uint32) + 0x007fffff) & 0x7f800000) >> 23
    exponent = mx.where(raw_scale <= 2. ** -127, 0, mx.minimum(exponent, 254)).astype(mx.uint32)
    scale = mx.maximum((exponent << 23).view(mx.float32), 2. ** -127)
    inverse = mx.where(exponent == 0, mx.array(2. ** 127, mx.float32), 1. / scale)
    rounded, codes = encode_e4m3(mx.clip(blocks * inverse, -448., 448.))
    decoded = rounded * mx.power(2., exponent.astype(mx.float32) - 127.)
    return dict(value_bytes=codes.reshape(rows, width), scale_bytes=exponent.reshape(rows, width // 32).astype(mx.uint8),
                values=rounded.reshape(rows, width), decoded=decoded.reshape(rows, width))


def decode_weight(weight: mx.array, scales: mx.array, format: str) -> mx.array:
    """Logical checkpoint decode; no native/global outer-scale convention inferred."""
    if format == "nvfp4":
        u = weight.astype(mx.uint32)
        codes = mx.stack((u & 15, u >> 4), axis=-1).reshape(*weight.shape[:-1], weight.shape[-1] * 2)
        values = mx.take(mx.array(F4, mx.float32), codes, axis=0)
        block_scales = decode_e4m3(scales)
        return (values.reshape(*values.shape[:-1], -1, 16) * block_scales[..., None]).reshape(values.shape)
    if format == "mxfp8":
        values = decode_e4m3(weight)
        block_scales = mx.power(2., scales.astype(mx.float32) - 127.)
        return (values.reshape(*values.shape[:-1], -1, 32) * block_scales[..., None]).reshape(values.shape)
    raise ValueError("unknown original expert format")


def original_projection(x: mx.array, bank: dict[str, mx.array], ids: mx.array,
                        format: str) -> mx.array:
    """Native F32 block dot then original output scaling/BF16, per selected row."""
    if x.ndim != 2 or ids.size != x.shape[0]:
        raise ValueError("projection requires one expert ID per activation row")
    ids = ids.astype(mx.int32).reshape(-1)
    selected_weight = mx.take(bank["weight"], ids, axis=0)
    selected_scales = mx.take(bank["scales"], ids, axis=0)
    weight = decode_weight(selected_weight, selected_scales, format)
    if format == "nvfp4":
        activation = nvfp4_activations(x)
        a = activation["block_decoded"]
    elif format == "mxfp8":
        activation = mxfp8_activations(x)
        a = activation["decoded"]
    else:
        raise ValueError("unknown original expert format")
    result = mx.matmul(a[:, None, :], mx.swapaxes(weight, -1, -2))[:, 0, :]
    if format == "nvfp4":
        denominator = float(bank["denominator"].reshape(-1)[0].item())
        if not math.isfinite(denominator) or denominator <= 0:
            raise ValueError("invalid original NVFP4 denominator")
        # Metadata constant only: emulate source rcp_rn with one correctly
        # rounded F32 reciprocal, not Torch's approximate F32 reciprocal.
        reciprocal = mx.array(_f32(1. / _f32(1536. * denominator)), mx.float32)
        row_scale = (activation["amax"] * mx.take(bank["amax"], ids, axis=0)[:, None]) * reciprocal
        result = result * row_scale
    return result.astype(mx.bfloat16)


def _flatten(value: mx.array) -> list:
    mx.eval(value)
    return value.reshape(-1).tolist()


def validate_components(fixtures_root: Path) -> dict:
    """Check independently frozen original fixtures; no Rust candidate imports."""
    root = Path(fixtures_root)
    nv_path = root / "nvfp4-reference-v2/inkling-original-nvfp4-activation.tsv"
    mx_path = root / "mxfp8-reference-v2/inkling-original-mxfp8-activation.tsv"
    projection_path = root / "projection-reference-v1/inkling-original-projection.tsv"
    expected_hashes = {nv_path: "38b8aea85c11e4f101fc5fc4f85dd82107507c19b37f5ac1f52ec9b7cfa8060e",
        mx_path: "bf136412fd9e9faeda4dbce8b284bf91f25dfe690612b3257f57e80d4a4cdfb7",
        projection_path: "fb7110001b66cb0a2015e6a054aba0c8ffa1f7582b495128a44eaddcb48b694e"}
    for path, expected in expected_hashes.items():
        if sha256(path) != expected:
            raise ValueError("frozen independent fixture changed: " + str(path))
    records = []
    for device in (mx.cpu, mx.gpu):
        mx.set_default_device(device)
        counts = dict(nvfp4=0, mxfp8=0, projections=0)
        max_projection = 0.
        for path, format in ((nv_path, "nvfp4"), (mx_path, "mxfp8")):
            for line in path.read_text().splitlines():
                if not line or line.startswith("#"):
                    continue
                fields = line.split("\t")
                numbers = lambda index: [float(v) for v in fields[index].split(",")]
                x = mx.array(numbers(2), mx.float32).reshape(1, -1)
                if fields[1] == "bfloat16":
                    x = x.astype(mx.bfloat16)
                quantized = nvfp4_activations(x) if format == "nvfp4" else mxfp8_activations(x)
                if format == "nvfp4":
                    checks = {"amax": numbers(3), "packed": numbers(4), "scale_bytes": numbers(5)}
                    decoded = numbers(7)
                else:
                    checks = {"value_bytes": numbers(3), "scale_bytes": numbers(4)}
                    decoded = numbers(6)
                for name, expected in checks.items():
                    actual = _flatten(quantized[name])
                    if actual != expected:
                        raise AssertionError((str(device), fields[0], name, actual, expected))
                actual = _flatten(quantized["decoded"])
                if any(abs(a - e) > 1e-6 + 1e-5 * abs(e) for a, e in zip(actual, decoded)):
                    raise AssertionError((str(device), fields[0], "decoded"))
                counts[format] += 1
        for line in projection_path.read_text().splitlines():
            if not line or line.startswith("#"):
                continue
            f = line.split("\t")
            vals = lambda i: [float(v) for v in f[i].split(",")]
            format, k, n = f[1], int(f[3]), int(f[4])
            order = [int(v) for v in vals(10)]
            words = [int(v) for v in vals(6)]
            raw = struct.pack("<" + "I" * len(words), *words)
            pack = 2 if format == "nvfp4" else 1
            bank = dict(weight=mx.array(list(raw), mx.uint8).reshape(3, n, k // pack),
                scales=mx.array([int(v) for v in vals(7)], mx.uint8).reshape(3, n, k // (16 if format == "nvfp4" else 32)))
            if format == "nvfp4":
                bank.update(amax=mx.array(vals(8), mx.float32), denominator=mx.array(vals(9), mx.float32))
            x = mx.array(vals(5), mx.float32).reshape(len(order), k)
            if f[2] == "bfloat16":
                x = x.astype(mx.bfloat16)
            actual = _flatten(original_projection(x, bank, mx.array(order), format))
            expected = vals(12)
            maximum = max(abs(v) for v in expected)
            max_projection = max(max_projection, max(abs(a-e) for a,e in zip(actual,expected)))
            if any(abs(a-e) > .001*maximum + .01*abs(e) for a,e in zip(actual,expected)):
                raise AssertionError((str(device), f[0], "original projection"))
            counts["projections"] += 1
        records.append(dict(device=str(device), **counts, projection_max_abs=max_projection))
    return dict(status="component fixtures passed", records=records,
        fixture_sha256={str(p):sha256(p) for p in expected_hashes},
        projection_gate="Existing independently frozen test_moe tolerance: atol=.001*maxabs,rtol=.01; CPU F64 oracle remains distinct from GPU F32 epilogue",
        limitations="Component tests do not establish all48 states, full decoder, actual GPU PTX, or trained checkpoint qualification")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--fouroversix-source", type=Path)
    parser.add_argument("--quant-metadata", type=Path)
    parser.add_argument("--fixtures-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("reference report must be new and outside checkout")
    provenance = source_provenance(args.source_root, args.fouroversix_source, args.quant_metadata)
    result = validate_components(args.fixtures_root)
    args.output.write_text(json.dumps(dict(provenance=provenance, **result), indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
