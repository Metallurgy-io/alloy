#!/usr/bin/env python3
"""Capture the frozen independent upstream oracle on the current Metal device.

GPU float32 transcendental results are device dependent. Never regenerate the
checked-in golden files or relax output tolerances to accommodate that fact.
Run their hash-pinned generator in a fresh evidence directory instead.
"""
import argparse
import hashlib
import importlib.metadata
import inspect
import json
from pathlib import Path
import shutil
import subprocess
import sys


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def capture_phi(fixture, output):
    import mlx.core as mx
    import mlx_lm
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.utils import load_model

    pins = json.loads((fixture / "oracle-pins.json").read_text())
    versions = {name: importlib.metadata.version(name) for name in pins["versions"]}
    if versions != pins["versions"]:
        raise RuntimeError(f"Unpinned Phi reference packages: {versions}")
    package = Path(inspect.getfile(mlx_lm)).parent
    for name, expected in pins["upstream"].items():
        if digest(package / name) != expected:
            raise RuntimeError(f"Unpinned Phi upstream: {name}")
    frozen = json.loads((fixture / "manifest.json").read_text())
    for name, expected in frozen.items():
        if digest(fixture / name) != expected:
            raise RuntimeError(f"Frozen Phi fixture changed: {name}")
    # Load the existing verified quantized checkpoint. Never generate new weights
    # or alter the original frozen reference to accommodate a different GPU.
    mx.disable_compile()
    mx.set_default_device(mx.gpu)
    model, _ = load_model(fixture, lazy=False)
    original = json.loads((fixture / "reference.json").read_text())
    tokens = original["tokens"]
    reference = dict(versions=versions, compile_enabled=False,
                     regime="long", tokens=tokens)
    for name, device in (("gpu", mx.gpu), ("cpu", mx.cpu)):
        mx.set_default_device(device)
        full = model(mx.array([tokens]))
        mx.eval(full)
        results = dict(full=full.flatten().tolist(), splits=[])
        for split in range(1, len(tokens)):
            cache = make_prompt_cache(model)
            prefix = model(mx.array([tokens[:split]]), cache=cache)
            mx.eval(prefix)
            suffix = model(mx.array([tokens[split:]]), cache=cache)
            mx.eval(suffix)
            results["splits"].append(dict(prefix=prefix.flatten().tolist(),
                                         suffix=suffix.flatten().tolist()))
        reference[name] = results
    output.mkdir(parents=True, exist_ok=False)
    text = json.dumps(reference, separators=(",", ":"), allow_nan=False) + "\n"
    (output / "reference.json").write_text(text)
    bundle = dict(reference_text=text, reference_sha256=hashlib.sha256(text.encode()).hexdigest(),
                  pins=pins, frozen_manifest=frozen, device=mx.metal.device_info())
    (output / "verified-reference.json").write_text(json.dumps(bundle) + "\n")
    differences = {}
    for device in ("cpu", "gpu"):
        pairs = list(zip(reference[device]["full"], original[device]["full"]))
        differences[device] = dict(max_absolute=max(abs(a-b) for a, b in pairs),
                                   max_relative=max(abs(a-b)/abs(b) for a, b in pairs if b))
    (output / "cross-device-differences.json").write_text(json.dumps(differences, indent=2) + "\n")
    print("Phi unchanged-checkpoint upstream capture:", json.dumps(differences), flush=True)


def capture(fixture, output):
    import mlx.core as mx
    from mlx_lm.models import ministral3, rope_utils

    versions = {name: importlib.metadata.version(name) for name in ("mlx", "mlx-lm")}
    if versions != {"mlx": "0.32.4", "mlx-lm": "0.31.2"}:
        raise RuntimeError(f"Unpinned reference packages: {versions}")
    frozen = json.loads((fixture / "manifest.json").read_text())
    for name, expected in frozen["files"].items():
        if digest(fixture / name) != expected:
            raise RuntimeError(f"Frozen fixture changed: {name}")
    for module in (ministral3, rope_utils):
        source = Path(inspect.getfile(module))
        if digest(source) != frozen["upstream"][source.name]:
            raise RuntimeError(f"Unpinned upstream source: {source.name}")
    output.mkdir(parents=True, exist_ok=False)
    for name in ("config.json", "generate.py"):
        shutil.copyfile(fixture / name, output / name)
    subprocess.run([sys.executable, "-I", "-B", str(output / "generate.py")],
                   check=True, timeout=120)
    manifest = json.loads((output / "manifest.json").read_text())
    for key in ("upstream", "artifact_revision"):
        if manifest[key] != frozen[key]:
            raise RuntimeError(f"Capture provenance mismatch: {key}")
    reference = (output / "reference.json").read_text()
    bundle = {"reference_text": reference, "manifest": manifest,
              "device": mx.metal.device_info(), "versions": versions}
    (output / "verified-reference.json").write_text(json.dumps(bundle) + "\n")
    # Retain the cross-device mismatch as diagnostic evidence, never acceptance.
    old = json.loads((fixture / "reference.json").read_text())
    new = json.loads(reference)
    differences = []
    for actual, expected in zip(new["devices"]["gpu"], old["devices"]["gpu"]):
        for name in ("frequencies", "query", "key"):
            pairs = list(zip(actual[name], expected[name]))
            differences.append({"offset": actual["offset"],
                                "mscale_all_dim": actual["mscale_all_dim"], "array": name,
                                "max_absolute": max(abs(a-b) for a, b in pairs),
                                "max_relative": max(abs(a-b)/abs(b) for a, b in pairs if b)})
    (output / "cross-device-differences.json").write_text(json.dumps(differences, indent=2) + "\n")
    print(json.dumps({"device": bundle["device"], "versions": versions,
                      "reference": str(output / "verified-reference.json")}), flush=True)
    capture_phi(fixture.parent / "phi_model", output / "phi-model")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    capture(args.fixture.resolve(), args.output.resolve())
