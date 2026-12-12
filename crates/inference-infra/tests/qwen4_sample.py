"""Opt-in NumPy oracle. Set ALLOY_QWEN4_SAMPLE to a new directory on a
sparse-capable volume and run this script with Python 3.11+, NumPy and curl.
Only selected ranges are downloaded. Never use the sparse files for chat.
"""

import json
import os
import subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np

root = Path(os.environ["ALLOY_QWEN4_SAMPLE"])
root.mkdir(mode=0o700)
url = "https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit-text/resolve/a273992c21ffb7ce7fdfd67c360a6497d5bb364f/"


def fetch(shard, start, end):
    data = subprocess.check_output(
        [
            "curl",
            "-fsSL",
            "--retry",
            "2",
            "--max-time",
            "120",
            "--max-filesize",
            str(max(16384, end - start)),
            "--range",
            f"{start}-{end - 1}",
            url + f"model-{shard:05d}-of-00007.safetensors",
        ]
    )
    if len(data) != end - start:
        raise ValueError("unexpected range length")
    return data


def header(shard):
    d = fetch(shard, 0, 262144)
    base = 8 + int.from_bytes(d[:8], "little")
    h = json.loads(d[8:base])
    path = root / f"shard{shard}.safetensors"
    with path.open("xb") as f:
        f.truncate(
            base
            + max(v["data_offsets"][1] for k, v in h.items() if k != "__metadata__")
        )
        f.write(d[:base])
    return {k: (shard, path, base, v) for k, v in h.items() if k != "__metadata__"}


tensors = {}
for i in range(1, 8):
    tensors.update(header(i))


def load(pair):
    k, idx = pair
    shard, path, base, v = tensors[k]
    a, b = v["data_offsets"]
    if idx is not None:
        stride = (b - a) // v["shape"][0]
        a += stride * int(idx)
        b = a + stride
    data = fetch(shard, base + a, base + b)
    with path.open("r+b") as f:
        f.seek(base + a)
        f.write(data)
    if v["dtype"] == "U32":
        return np.frombuffer(data, np.uint8)
    if v["dtype"] != "BF16":
        raise ValueError(k)
    return (np.frombuffer(data, "<u2").astype("uint32") << 16).view("float32")


x = np.random.default_rng(1729).normal(0, 0.3, 2048).astype("float32")
x.tofile(root / "input")
m = "model.layers.0.mlp."
router = load((m + "gate.weight", None)).reshape(256, -1)
logits = router @ x
ids = np.argsort(-logits)[:8]
l = "model.layers.0.linear_attn."
h = "model.layers.0.attn_hyper_connection."
a = "model.layers.3.self_attn."
requests = [
    (k, i)
    for k in tensors
    if k.startswith((l, h, a, m + "shared", m + "switch"))
    for i in (ids if k.startswith(m + "switch") else [None])
]
with ThreadPoolExecutor(5) as pool:
    data = dict(zip(requests, pool.map(load, requests), strict=True))


def linear(k, x, i=None):
    packed = data[k + ".weight", i]
    quant = np.stack((packed % 16, packed // 16), axis=1).reshape(-1, 64)
    w = quant * data[k + ".scales", i][:, None] + data[k + ".biases", i][:, None]
    return w.reshape(-1, len(x)) @ x


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def silu(x):
    return x * sigmoid(x)


def rms(x):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)


def ffn(prefix, i=None):
    g = linear(prefix + ".gate_proj", x, i)
    return linear(prefix + ".down_proj", silu(g) * linear(prefix + ".up_proj", x, i), i)


w = np.exp(logits[ids] - max(logits))
w /= w.sum()
expected = sum(t * ffn(m + "switch_mlp", i) for i, t in zip(ids, w)) + ffn(
    m + "shared_expert"
) * sigmoid(linear(m + "shared_expert_gate", x))
expected.tofile(root / "expected")

streams = rms(np.tile(x, (4, 1))).flatten() * data[h + "hc_norm.weight", None]
down = linear(h + "input_mix_weight_down", streams) / 4
mixed = streams * sigmoid(linear(h + "input_mix_weight_up", silu(down[:256])))
mixed.reshape(4, -1).mean(axis=0).tofile(root / "mix")

conv = silu(
    linear(l + "in_proj_qkv", x) * data[l + "conv1d.weight", None].reshape(-1, 4)[:, -1]
)
q, k, v = np.split(conv.reshape(-1, 128), [16, 32])


def unit(t):
    return np.repeat(t / np.sqrt((t * t).sum(axis=1, keepdims=True) + 1e-6), 2, axis=0)


beta = sigmoid(linear(l + "in_proj_b", x))
o = v * (unit(q) * unit(k)).sum(axis=1, keepdims=True) * beta[:, None] / np.sqrt(128.0)
gated = (
    rms(o)
    * data[l + "norm.weight", None]
    * sigmoid(linear(l + "in_proj_z", x)).reshape(-1, 128)
)
linear(l + "out_proj", gated.flatten()).astype("float32").tofile(root / "linear")
gate = linear(a + "q_proj", x).reshape(16, 512)[:, 256:]
values = np.repeat(linear(a + "v_proj", x).reshape(2, 256), 8, axis=0)
linear(a + "o_proj", (values * sigmoid(gate)).flatten()).tofile(root / "full")
