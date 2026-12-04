#!/usr/bin/env python3
"""Pinned independent native transpose/concatenate/softmax reference cases."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.output.resolve().is_relative_to(root):
        parser.error("reference output must be outside checkout")
    import mlx.core as mx
    if importlib.metadata.version("mlx") != "0.32.5" or mx.__version__ != "0.32.5":
        raise RuntimeError("reference requires MLX 0.32.5")
    rows = ["# operation\tdtype\tshape\tinput\targument\tprecise\toutput_dtype\toutput_shape\toutput"]

    def add(op, dtype, values, shape, argument, precise=False):
        input = mx.array(values, dtype=dtype).reshape(shape)
        try:
            if op == "transpose":
                output = mx.transpose(input, None if argument == "none" else tuple(map(int, argument.split(","))))
            elif op == "concatenate":
                output = mx.concatenate([input, input], axis=int(argument))
            elif op == "concatenate_one":
                output = mx.concatenate([input], axis=int(argument))
            else:
                axis = None if argument == "all" else (() if argument == "empty" else tuple(map(int, argument.split(","))))
                output = mx.softmax(input, axis=axis, precise=precise)
            mx.eval(output)
            result = [str(output.dtype).removeprefix("mlx.core."),
                      ",".join(map(str, output.shape)) or "-",
                      ",".join(repr(float(v)) for v in output.reshape(-1).tolist()) or "-"]
        except Exception as error:
            result = ["ERROR", "-", str(error).replace("\n", " ").replace("\t", " ")]
        rows.append("\t".join([op, str(dtype).removeprefix("mlx.core."),
                                ",".join(map(str, shape)) or "-",
                                ",".join(map(repr, values)) or "-", argument,
                                str(int(precise)), *result]))

    with mx.stream(mx.cpu):
        for dtype in (mx.float32, mx.float16, mx.bfloat16, mx.int32, mx.uint32, mx.bool_):
            for axes in ("none", "1,0", "-1,-2", "0,0", "0", "2,0"):
                add("transpose", dtype, [0., 1., 2., 3., 4., 5.], (2, 3), axes)
            for axis in ("0", "1", "-1", "2"):
                add("concatenate", dtype, [0., 1., 2., 3., 4., 5.], (2, 3), axis)
            add("concatenate_one", dtype, [1., 2.], (2,), "99")
            for axes in ("all", "empty", "0", "1", "-1", "0,1", "1,0", "1,1"):
                for precise in (False, True):
                    add("softmax", dtype, [0., 1., 2., 3., 4., 5.], (2, 3), axes, precise)
            for op, axes in [("transpose", "none"), ("softmax", "all"), ("softmax", "empty")]:
                add(op, dtype, [2.], (), axes)
            add("softmax", dtype, [], (0, 3), "-999,-1", True)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "mlx0325-shape-softmax.tsv"
    path.write_text("\n".join(rows) + "\n")
    provenance = {"mlx_version": mx.__version__, "reference_backend": "cpu", "cases": len(rows)-1,
                  "fixture_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                  "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "scope": "Selected shape and softmax contracts; full API/dtypes/transforms remain open"}
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance))


if __name__ == "__main__":
    main()
