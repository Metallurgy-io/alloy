#!/usr/bin/env python3
"""Generate independent, version-locked numerical fixtures; never production code.

Run with the isolated MLX 0.32.5 Python interpreter. Outputs are kept outside
the checkout, then deliberately adopted as product conformance test data.
"""
import argparse
import hashlib
import importlib.metadata
import json
import re
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    if output.is_relative_to(root):
        parser.error("reference run output must be outside the checkout")
    import mlx.core as mx
    version = importlib.metadata.version("mlx")
    if version != "0.32.5" or mx.__version__ != version:
        raise RuntimeError(f"expected MLX 0.32.5, got distribution={version} native={mx.__version__}")
    # Frozen upstream generic operation comparison policy, before Rust tests.
    # Shape, dtype, integer and Boolean results are checked exactly in Rust.
    policy = root / "vendor/mlx/python/tests/test_ops.py"
    blas_policy = root / "vendor/mlx/python/tests/test_blas.py"
    policy_text = policy.read_text()
    if '("float16", 1e-3, 1e-3), ("float32", 1e-6, 1e-5)' not in policy_text or '(mx.bfloat16, 1e-2)' not in blas_policy.read_text():
        raise RuntimeError("review the pinned upstream floating comparison policy")
    output.mkdir(parents=True, exist_ok=True)
    lines = ["# MLX 0.32.5 independent Python reference; F32 atol=1e-6 rtol=1e-5; F16 atol=rtol=1e-3; BF16 atol=rtol=1e-2",
             "# operation\tleft_dtype\tleft_shape\tleft_values\tright_dtype\tright_shape\tright_values\toutput_dtype\toutput_shape\toutput_values"]
    def shape_text(shape):
        return ",".join(map(str, shape)) if shape else "-"
    def values_text(values):
        return ",".join(str(int(v)) if isinstance(v, (int, bool)) else repr(float(v)) for v in values)
    dtypes = ["float32", "float16", "bfloat16", "int32", "uint32", "bool_"]
    for dtype in dtypes:
        for scalar in (False, True):
            left_shape = [2, 2]
            right_shape = [] if scalar else [2]
            left_values = [1., 2., 3., 4.]
            right_values = [2.] if scalar else [2., 3.]
            a = mx.array(left_values, dtype=getattr(mx, dtype)).reshape(left_shape)
            b = mx.array(right_values, dtype=getattr(mx, dtype)).reshape(right_shape)
            result = mx.add(a, b, stream=mx.cpu)
            mx.eval(result)
            output_dtype = str(result.dtype).removeprefix("mlx.core.")
            lines.append("\t".join(["add", dtype, shape_text(left_shape), values_text(left_values),
                                     dtype, shape_text(right_shape), values_text(right_values),
                                     output_dtype, shape_text(result.shape), values_text(result.reshape(-1).tolist())]))
    registry = root / "crates/mlx-ffi/src/ops/native.rs"
    source = registry.read_text()
    for category in ("unary", "binary"):
        block = re.search(category + r"_operations!\s*\{(.*?)\n\}", source, re.S)
        if block is None:
            raise RuntimeError(f"missing {category} operation registry")
        operations = re.findall(r'=>\s*mlx_\w+\s*=\s*"(\w+)"', block[1])
        for operation in operations:
            if operation == "add":
                continue  # Retain the original first-behavior cases.
            integer = operation.startswith("bitwise_") or operation in ("left_shift", "right_shift")
            kinds = ["int32", "uint32"] if integer else ["float32", "float16", "bfloat16"]
            for dtype in kinds:
                left_shape, right_shape = [2, 2], [2]
                left_values = [1., 2., 3., 4.] if integer or category == "binary" else [.75, .25, .875, .5]
                if operation == "arccosh":
                    left_values = [v + 1. for v in left_values]
                right_values = [2., 3.]
                a = mx.array(left_values, dtype=getattr(mx, dtype)).reshape(left_shape)
                b = mx.array(right_values, dtype=getattr(mx, dtype)).reshape(right_shape)
                if operation == "copy":
                    with mx.stream(mx.cpu):
                        result = mx.asarray(a, copy=True)
                elif operation in ("sort", "argsort"):
                    # C++ no-axis overloads flatten; Python defaults to axis=-1.
                    result = getattr(mx, operation)(a, axis=None, stream=mx.cpu)
                else:
                    function = getattr(mx, operation)
                    result = function(a, stream=mx.cpu) if category == "unary" else function(a, b, stream=mx.cpu)
                mx.eval(result)
                output_dtype = str(result.dtype).removeprefix("mlx.core.")
                lines.append("\t".join([operation, dtype, shape_text(left_shape), values_text(left_values),
                                         dtype, shape_text(right_shape), values_text(right_values),
                                         output_dtype, shape_text(result.shape), values_text(result.reshape(-1).tolist())]))
    path = output / "mlx0325.tsv"
    case_count = len(lines) - 2
    lines.insert(2, f"# cases:{case_count}")
    path.write_text("\n".join(lines) + "\n")
    provenance = {"mlx_version": version, "mlx_native_version": mx.__version__,
                  "mlx_metal_version": importlib.metadata.version("mlx-metal"),
                  "reference_backend": "cpu", "cases": case_count,
                  "fixture_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                  "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "operation_registry_sha256": hashlib.sha256(registry.read_bytes()).hexdigest(),
                  "tolerance_policy": str(policy.relative_to(root)),
                  "tolerance_policy_sha256": hashlib.sha256(policy.read_bytes()).hexdigest(),
                  "bfloat16_policy": str(blas_policy.relative_to(root)),
                  "bfloat16_policy_sha256": hashlib.sha256(blas_policy.read_bytes()).hexdigest(),
                  "floating_policy": {"float32": {"atol":1e-6,"rtol":1e-5}, "float16":{"atol":1e-3,"rtol":1e-3}, "bfloat16":{"atol":1e-2,"rtol":1e-2}}}
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance))


if __name__ == "__main__":
    main()
