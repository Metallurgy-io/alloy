#!/usr/bin/env python3
"""Build a synthetic original-format checkpoint and independent cached oracle.

Uses pinned official Transformers architecture, pinned original vLLM MoE
reference, Four Over Six CPU NVFP4 and the original MXFP8 CPU block adapter.
The historical BF16 diagnostic checkpoint/oracles are never overwritten.
"""
import argparse
import ast
import hashlib
import inspect
import json
from pathlib import Path
from types import MethodType, SimpleNamespace

import torch
from safetensors.torch import load_file, save_file

from inkling_mxfp8_reference import Tensor, load_kernel
from inkling_quantization_reference import load_reference
from inkling_routing_reference import StableTopk


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()



# Additional source-algebra precision adapter; the existing CPU oracle remains
# the default. This is not an execution of CUDA/PTX or a hardware measurement.
GPU_PRECISION_SOURCES = {
    "vllm/models/inkling2/nvidia/ops/trtllm_bmm.py": "ac7cddf5e1de1ed9142c69f47267f768c63a09a02175391ae42a8bfa2bedbc73",
    "vllm/models/inkling2/nvidia/ops/moe.py": "c22ab11f1bd0b9624ac8296bcdf5e7f54ddeb373e3ad59e65aa62dad3f884139",
    "vllm/models/inkling2/nvidia/ops/activation.py": "cfe5c9953da78906a4c4f09848d5fee15ef0260cf110438e37a3c0b341aa4a2f",
}


def gpu_f32_moe_reference(namespace):
    """Compose original GPU algebra/precision with independent CPU Torch ops.

    Pinned moe.py::_row_scales and activation.py::_quantize_situ place the
    combined F32 outer scale after the block-scaled GEMM. activation.py::_situ
    evaluates (((softcapped_gate * sigmoid(gate)) * softcapped_up) * gamma)
    in F32, then rounds to BF16 before down-input quantization. CUDA's PTX
    approximate sigmoid/tanh and instruction-level reduction behavior are NOT
    emulated: this adapter explicitly uses independent Torch F32 transcendentals.
    The GPU's rcp_rn is modeled by a reference-only F64 reciprocal rounded to
    F32, avoiding Torch CPU reciprocal's potentially approximate F32 lowering.
    """
    def _moe_reference(moe, weights, x, cfg):
        logits = torch.nn.functional.linear(x.float(), moe.gate.weight.float())
        routing_weights, ids = namespace["_torch_select_experts"](
            logits, moe.gate.bias, cfg.num_experts_per_tok, cfg.route_scale)
        nvfp4 = moe.experts.nvfp4

        def linear(a, name, e):
            prefix = f"experts.{name}_weight"
            w, scales = weights[prefix][e], weights[f"{prefix}_scale"][e]
            if nvfp4:
                # Keep only the block scales inside the matrix operands.
                # All scalar multiplications/divisions below use F32 tensors,
                # so Python double scalar folding cannot reassociate epilogue.
                w = namespace["dequant_nvfp4"](w, scales).float()
                av, activation_scales, activation_amax = namespace["nvfp4_quantize"](a)
                a = namespace["dequant_nvfp4"](av, activation_scales).float()
                weight_amax = weights[f"{prefix}_amax"][e].float()
                denominator = weights[f"{prefix}_outer_scale_denominator"].float()
                denominator = torch.tensor(1536., dtype=torch.float32, device=a.device) * denominator
                # tldevice.rcp_rn requires correctly rounded F32 reciprocal.
                # Torch CPU reciprocal may use an approximate instruction, so
                # use F64 only in this independent reference to round 1/d to
                # F32 explicitly. Operands/GEMM/epilogue remain F32; this is not
                # the CPU-F64 MoE equation or a production F64 computation.
                reciprocal_rn = torch.reciprocal(denominator.double()).float()
                row_scale = (activation_amax.float() * weight_amax) * reciprocal_rn
                projected = a @ w.T
                return (projected * row_scale[:, None]).bfloat16()
            w = namespace["dequant_mxfp8"](w, scales).float()
            a = namespace["dequant_mxfp8"](*namespace["mxfp8_quantize"](a)).float()
            return (a @ w.T).bfloat16()

        out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
        for t in range(x.shape[0]):
            for slot in range(ids.shape[1]):
                e = ids[t, slot].item()
                gate_up = linear(x[t:t + 1], "w13", e).float()
                gate, up = gate_up[:, 0::2], gate_up[:, 1::2]
                sigmoid = torch.sigmoid(gate)
                capped_gate = cfg.mlp_gate_softcap * torch.tanh(gate / cfg.mlp_gate_softcap)
                capped_up = cfg.mlp_up_softcap * torch.tanh(up / cfg.mlp_up_softcap)
                act = (((capped_gate * sigmoid) * capped_up) * routing_weights[t, slot])
                out[t] += linear(act.bfloat16(), "w2", e)[0].float()
        return out.bfloat16()
    return _moe_reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostic-reference", type=Path, required=True)
    parser.add_argument("--fouroversix-source", type=Path, required=True)
    parser.add_argument("--vllm-source", type=Path, required=True)
    parser.add_argument("--quant-metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trace-layers", action="store_true")
    parser.add_argument("--trace-sequence-components", action="store_true",
                        help="Write separate shape-aware selected-layer component/MoE traces for every visit; supports full/chunked execution without changing reference logits/cache")
    parser.add_argument("--trace-component-layer", type=int, default=9)
    parser.add_argument("--token-count", type=int, default=3,
                        help="Prefix length from the archived independent input sequence")
    parser.add_argument("--expect-reference-sha256")
    parser.add_argument("--execution-mode", choices=("incremental", "full", "chunked"),
                        default="incremental")
    parser.add_argument("--chunk-size", type=int)
    parser.add_argument("--continuation-count", type=int, default=0)
    parser.add_argument("--export-cache", action="store_true")
    parser.add_argument("--moe-reference-precision", choices=("cpu-f64", "gpu-f32"),
                        default="cpu-f64", help="Original CPU oracle (default) or additional source-algebra GPU-F32 precision adapter; neither executes CUDA")
    args = parser.parse_args()
    if args.execution_mode == "chunked":
        if args.chunk_size is None or not 1 <= args.chunk_size <= args.token_count:
            raise ValueError("chunked execution requires chunk size within token count")
    elif args.chunk_size is not None:
        raise ValueError("chunk size applies only to chunked execution")
    if args.trace_layers and args.execution_mode != "incremental":
        raise ValueError("per-token layer traces require incremental execution")
    root = Path(__file__).resolve().parents[1]
    if args.output.resolve().is_relative_to(root) or args.output.exists():
        raise ValueError("reference output must be a new directory outside checkout")
    from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM
    import transformers.models.inkling2_loop.modeling_inkling2_loop as architecture
    architecture_path = Path(inspect.getfile(architecture))
    if sha(architecture_path) != "6c2ea1859c77b8f255facaaa1ede45dc9d77ab4573a0fcc89c96f8b033eaddb5":
        raise ValueError("architecture differs from pinned official Transformers source")
    if sha(args.quant_metadata) != "7c656207d3ce37879c7be209a036b0dde43bf01f78159bff06880b868ed57143":
        raise ValueError("original quantization metadata changed")
    archived = json.loads((args.diagnostic_reference / "tiny_reference.json").read_text())
    if not 1 <= args.token_count <= len(archived["tokens"]):
        raise ValueError("token count must select a nonempty archived input prefix")
    if not 0 <= args.continuation_count <= len(archived["tokens"]):
        raise ValueError("continuation count must select an archived input prefix")
    weights_path = args.diagnostic_reference / "tiny_reference_weights.safetensors"
    if sha(weights_path) != archived["weights_sha256"]:
        raise ValueError("historical diagnostic input weights changed")
    weights = load_file(str(weights_path))
    config = Inkling2LoopTextConfig.from_dict(archived["config"])
    if not 0 <= args.trace_component_layer < config.num_hidden_layers:
        raise ValueError("component trace layer outside physical model")
    config._attn_implementation = "eager"
    torch.set_num_threads(1)
    nv, enums = load_reference(args.fouroversix_source)
    mx, source_manifest, _, _ = load_kernel(args.vllm_source)
    original_meta = json.loads(args.quant_metadata.read_text())
    groups = original_meta["model"]["parameter_groups"]
    precision = {name: group for group in groups for name in group["tensors"]}
    mappings_path = root / "crates/families/inkling/tests/fixtures/original-names.json"
    mappings = json.loads(mappings_path.read_text())["mappings"]
    checkpoint = {}
    for item in mappings:
        source = item["source"]
        target = item["target"].replace("model.language_model.", "model.", 1)
        if not source.startswith("model.llm.") or ".mlp.experts." in source or target not in weights:
            continue
        group = precision[source]
        if group["weight_transform"] != "cast":
            raise ValueError(f"unexpected nonexpert transform: {source}")
        dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[group["output_dtype"]]
        checkpoint[source] = weights[target].to(dtype).contiguous()
        weights[target] = checkpoint[source]
    messages = weights["model.message_input.query"]
    checkpoint["model.llm.middle_cycle_cross_pass_queries"] = messages[:, [0, 3]].reshape(-1, config.hidden_size).contiguous()
    checkpoint["model.llm.middle_cycle_cross_pass_kv_queries"] = messages[:, 1:3].reshape(-1, config.hidden_size).contiguous()
    # Independent vision fixture supplies structurally complete original names;
    # this text oracle does not claim to exercise vision computations.
    vision_path = root / "crates/families/inkling/tests/fixtures/vision/tiny_vision_original_names.safetensors"
    checkpoint.update(load_file(str(vision_path)))
    expert_weights = []
    for layer in range(config.num_hidden_layers):
        bank = {}
        for name, tensor_name in [("w13", "gate_up_proj"), ("w2", "down_proj")]:
            value = weights[f"model.layers.{layer}.mlp.experts.{tensor_name}"]
            e, n, k = value.shape
            if name == "w13":
                value = value.reshape(e, 2, n // 2, k).permute(0, 2, 1, 3).reshape(e, n, k).contiguous()
            prefix = f"model.llm.layers.{layer}.mlp.experts.{name}_weight"
            if layer < 20:
                quantized = [nv.quantize(row, fp4_format=enums.DataType.nvfp4,
                             scale_rule=enums.ScaleRule.static_6,
                             round_style=enums.RoundStyle.nearest,
                             use_blackwell_scale_layout=False) for row in value]
                packed = torch.stack([q[0] for q in quantized])
                scales = torch.stack([q[1].reshape(n, k // 16) for q in quantized])
                amax = torch.stack([q[2].reshape(()) for q in quantized])
                checkpoint[prefix + "_amax"] = amax
                checkpoint[prefix + "_outer_scale_denominator"] = torch.tensor([2688.])
                bank[f"experts.{name}_weight_amax"] = amax
                bank[f"experts.{name}_weight_outer_scale_denominator"] = torch.tensor(2688.)
            else:
                # Original metadata requires32x32 weight blocks. Execute the
                # unchanged block quantizer over each flattened weight tile.
                tiles = value.float().reshape(e, n // 32, 32, k // 32, 32).permute(0, 1, 3, 2, 4)
                packed, exponents = mx(Tensor(tiles.reshape(-1, 1024)))
                packed = packed.data.reshape(e, n // 32, k // 32, 32, 32).permute(0, 1, 3, 2, 4).reshape(e, n, k).contiguous()
                scales = exponents.data.to(torch.uint8).reshape(e, n // 32, k // 32).repeat_interleave(32, dim=1).contiguous()
            checkpoint[prefix] = packed
            checkpoint[prefix + "_scale"] = scales
            bank[f"experts.{name}_weight"] = packed
            bank[f"experts.{name}_weight_scale"] = scales
        expert_weights.append(bank)
    text = config.to_dict()
    for new, old in [("model_max_length", "max_position_embeddings"),
                     ("sconv_kernel_size", "conv_kernel_size"),
                     ("intermediate_size", "moe_intermediate_size")]:
        text[new] = text[old]
    text["local_layer_ids"] = [i for i, value in enumerate(text["layer_types"]) if value == "hybrid_sliding"]
    exported_config = {"architectures": ["Inkling2LoopForConditionalGeneration"], "model_type": "inkling2_loop",
        "eos_token_id": 63, "text_config": text, "vision_config": {
            "model_type": "inkling2_vision", "text_hidden_size": config.hidden_size,
            "temporal_patch_size": 2, "native_patch_size": 20, "adapter_merge_size": 2,
            "projection_hidden_dim": 64, "projector_bias": False, "hidden_size": 32,
            "num_hidden_layers": 2, "num_attention_heads": 4, "mlp_ratio": 2.,
            "posemb_grid_size": 4, "layer_norm_eps": 1e-5}}
    args.output.mkdir(parents=True)
    save_file({name: value.contiguous() for name, value in checkpoint.items()}, str(args.output / "model-00001-of-00001.safetensors"))
    (args.output / "config.json").write_text(json.dumps(exported_config, indent=2) + "\n")
    # Keep the architecture and normalization body upstream; substitute the
    # explicitly selected original quantized MoE equations, not candidate Rust.
    reference_path = args.vllm_source / "tests/models/inkling2/test_moe.py"
    if sha(reference_path) != source_manifest["files"]["tests/models/inkling2/test_moe.py"]:
        raise ValueError("original MoE reference changed")
    module = ast.parse(reference_path.read_text())
    required = {"dequant_nvfp4", "dequant_mxfp8", "_torch_select_experts", "_moe_reference"}
    definitions = [node for node in module.body if (
        isinstance(node, ast.FunctionDef) and node.name in required) or (
        isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "E2M1" for t in node.targets))]

    def quant_nv(x):
        result = [nv.quantize(row[None], scale_rule=enums.ScaleRule.mae,
                  round_style=enums.RoundStyle.nearest, use_blackwell_scale_layout=False) for row in x]
        return (torch.cat([q[0] for q in result]),
                torch.stack([q[1].reshape(-1) for q in result]), torch.stack([q[2].reshape(()) for q in result]))

    def quant_mx(x):
        values, exponents = mx(Tensor(x.float().reshape(-1, 32)))
        return values.data.reshape_as(x), exponents.data.to(torch.uint8).reshape(x.shape[0], -1)

    namespace = {"torch": StableTopk(), "_is_rocm": False,
        "linear_k_groups": lambda x, w: torch.nn.functional.linear(x.float(), w.float()),
        "nvfp4_quantize": quant_nv, "mxfp8_quantize": quant_mx}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(reference_path), "exec"), namespace)
    reference_trace_paths = {str(reference_path)}
    if args.moe_reference_precision == "gpu-f32":
        if source_manifest["revision"] != "0c1634b03aa5c6976f098485b0da6050db7c4514":
            raise ValueError("incorrect original GPU precision source revision")
        for source, expected in GPU_PRECISION_SOURCES.items():
            if sha(args.vllm_source / source) != expected:
                raise ValueError(f"original GPU precision source changed: {source}")
        namespace["_moe_reference"] = gpu_f32_moe_reference(namespace)
        reference_trace_paths.add(namespace["_moe_reference"].__code__.co_filename)

    model = Inkling2LoopForCausalLM(config).eval()
    model.load_state_dict(weights, strict=True, assign=True)
    # assign=True restores checkpoint storage dtypes. Apply the pinned
    # architecture's ordinary strict-F32 loading policy separately; storage
    # dtype is not the same as the forward compute dtype for these modules.
    strict_f32 = architecture.Inkling2LoopPreTrainedModel._keep_in_fp32_modules_strict
    for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
        if any(pattern in name for pattern in strict_f32):
            tensor.data = tensor.data.float()
    def trace_value(value):
        if isinstance(value, torch.Tensor):
            return {"shape": list(value.shape), "dtype": str(value.dtype),
                    "values": value.detach().reshape(-1).tolist()}
        if isinstance(value, (list, tuple)):
            return [trace_value(item) for item in value]
        if isinstance(value, dict):
            return {str(key): trace_value(item) for key, item in value.items()}
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        return {"type": type(value).__name__}

    for layer, block in enumerate(model.model.layers):
        router = block.mlp.gate
        stub = SimpleNamespace(gate=SimpleNamespace(weight=router.weight,
            bias=router.e_score_correction_bias), experts=SimpleNamespace(nvfp4=layer < 20, sm100=True, sm120=False))
        cfg = SimpleNamespace(num_experts_per_tok=config.num_experts_per_tok, route_scale=config.route_scale,
            mlp_gate_softcap=config.mlp_gate_softcap, mlp_up_softcap=config.mlp_up_softcap)
        bank = expert_weights[layer]

        def forward(self, hidden, stub=stub, bank=bank, cfg=cfg, layer=layer):
            if (args.trace_layers or args.trace_sequence_components) and layer == args.trace_component_layer:
                import sys
                captured = {"input": hidden.detach().float().reshape(-1).tolist(), "linear": []}
                linear_inputs = {}
                linear_tensor_inputs = {}
                if args.trace_sequence_components:
                    captured["input_tensor"] = trace_value(hidden)
                def observe(frame, event, result):
                    if event == "call" and frame.f_code.co_filename in reference_trace_paths and frame.f_code.co_name == "linear":
                        linear_inputs[id(frame)] = frame.f_locals["a"].detach().float().reshape(-1).tolist()
                        if args.trace_sequence_components:
                            linear_tensor_inputs[id(frame)] = trace_value(frame.f_locals["a"])
                    if event == "return" and frame.f_code.co_filename in reference_trace_paths:
                        if frame.f_code.co_name == "linear":
                            captured["linear"].append({"name": frame.f_locals["name"], "expert": frame.f_locals["e"],
                                "unquantized_input": linear_inputs.pop(id(frame)),
                                "input": frame.f_locals["a"].detach().float().reshape(-1).tolist(),
                                "output": result.detach().float().reshape(-1).tolist()})
                            if args.trace_sequence_components:
                                captured["linear"][-1].update(
                                    unquantized_input_tensor=linear_tensor_inputs.pop(id(frame)),
                                    input_tensor=trace_value(frame.f_locals["a"]),
                                    output_tensor=trace_value(result))
                        elif frame.f_code.co_name == "_moe_reference":
                            for key in ("routing_weights", "ids", "act"):
                                captured[key] = frame.f_locals[key].detach().float().reshape(-1).tolist()
                                if args.trace_sequence_components:
                                    captured[key + "_tensor"] = trace_value(frame.f_locals[key])
                previous = sys.getprofile()
                sys.setprofile(observe)
                try:
                    result = namespace["_moe_reference"](stub, bank, hidden.reshape(-1, config.hidden_size), cfg)
                finally:
                    sys.setprofile(previous)
                if args.trace_layers:
                    current_trace.setdefault("moe", []).append(captured)
                if args.trace_sequence_components:
                    captured["output_tensor"] = trace_value(result.reshape_as(hidden))
                    current_sequence_trace.setdefault("moe", []).append(captured)
                return result.reshape_as(hidden)
            return namespace["_moe_reference"](stub, bank, hidden.reshape(-1, config.hidden_size), cfg).reshape_as(hidden)
        block.mlp.forward = MethodType(forward, block.mlp)
    # Original metadata explicitly overrides unembedding forward output toF32.
    model.lm_head.forward = MethodType(lambda self, x: torch.nn.functional.linear(x.float(), self.weight.float()), model.lm_head)
    traces, current_trace, hooks = [], {}, []
    sequence_traces, current_sequence_trace = [], {}
    expected_component_visits = (config.loop_num_passes
        if config.loop_layer_index_start <= args.trace_component_layer < config.loop_layer_index_end else 1)
    if args.trace_sequence_components:
        selected_name = f"model.layers.{args.trace_component_layer}"
        for name, module in model.named_modules():
            if name == selected_name or name.startswith(selected_name + "."):
                def capture_sequence_component(module, inputs, kwargs, output, name=name):
                    current_sequence_trace.setdefault("components", {}).setdefault(name, []).append({
                        "inputs": trace_value(inputs), "kwargs": trace_value(kwargs),
                        "output": trace_value(output)})
                hooks.append(module.register_forward_hook(capture_sequence_component, with_kwargs=True))

    def capture_sequence_chunk(start, chunk, phase):
        if args.trace_sequence_components:
            visits = len(current_sequence_trace.get("components", {}).get(selected_name, []))
            if visits != expected_component_visits:
                raise ValueError(f"sequence component trace expected{expected_component_visits}visits, observed{visits}")
            if len(current_sequence_trace.get("moe", [])) != expected_component_visits:
                raise ValueError("sequence MoE trace missing selected-layer visits")
            sequence_traces.append({"phase": phase, "start": start, "tokens": list(chunk),
                "physical_layer": args.trace_component_layer, "visits": visits,
                **current_sequence_trace})

    if args.trace_layers:
        for name, module in model.named_modules():
            if name.startswith(f"model.layers.{args.trace_component_layer}."):
                def capture_component(module, inputs, output, name=name):
                    if isinstance(output, torch.Tensor):
                        current_trace.setdefault("components", {}).setdefault(name, []).append(
                            output.detach().float().reshape(-1).tolist())
                hooks.append(module.register_forward_hook(capture_component))
        for index, block in enumerate(model.model.layers):
            def capture(module, inputs, output, index=index):
                current_trace.setdefault("layers", []).append({"physical_layer": index,
                    "values": output.detach().float().reshape(-1).tolist()})
            hooks.append(block.register_forward_hook(capture))
        hooks.append(model.model.embed_tokens.register_forward_hook(
            lambda module, inputs, output: current_trace.update(
                embedding=output.detach().float().reshape(-1).tolist())))
    tokens = archived["tokens"][:args.token_count]
    logits, cache = [], None
    chunk_size = {"incremental": 1, "full": len(tokens),
                  "chunked": args.chunk_size}[args.execution_mode]
    chunk_sizes = []
    cache_snapshots = []

    def capture_cache():
        def tensor(value):
            return {"shape": list(value.shape), "dtype": str(value.dtype),
                    "values": value.detach().float().reshape(-1).tolist()}
        layers = []
        for layer in cache.layers:
            state = {name: tensor(getattr(layer, name)) for name in ("keys", "values")
                     if isinstance(getattr(layer, name, None), torch.Tensor)}
            state["conv"] = {str(index): tensor(value) for index, value in
                             getattr(layer, "conv_states", {}).items()
                             if isinstance(value, torch.Tensor)}
            layers.append(state)
        if len(layers) != 48:
            raise ValueError("cache reference must retain all48 layer applications")
        cache_snapshots.append({"length": cache.get_seq_length(), "layers": layers})

    with torch.no_grad():
        for start in range(0, len(tokens), chunk_size):
            chunk = tokens[start:start + chunk_size]
            chunk_sizes.append(len(chunk))
            current_trace.clear()
            current_sequence_trace.clear()
            output = model(input_ids=torch.tensor([chunk]), cache=cache, use_cache=True)
            cache = output.cache
            if output.logits.shape[1] != len(chunk):
                raise ValueError("reference must expose every requested sequence position")
            logits.extend(output.logits[0].float().tolist())
            capture_sequence_chunk(start, chunk, "prompt")
            if args.export_cache:
                capture_cache()
            if args.trace_layers:
                if len(current_trace["layers"]) != 48:
                    raise ValueError("reference trace does not cover all48 applications")
                traces.append(dict(current_trace))
        continuation_tokens = archived["tokens"][:args.continuation_count]
        continuation_logits = []
        for continuation_index, token in enumerate(continuation_tokens):
            current_sequence_trace.clear()
            output = model(input_ids=torch.tensor([[token]]), cache=cache, use_cache=True)
            cache = output.cache
            continuation_logits.append(output.logits[0, -1].float().tolist())
            capture_sequence_chunk(len(tokens) + continuation_index, [token], "continuation")
            if args.export_cache:
                capture_cache()
    reference = {"contract": "original-quantized synthetic checkpoint; incremental cached execution",
        "transformers_revision": "4d486205a390655c6e9706e7ad2ecb70c6433a6e",
        "vllm_revision": source_manifest["revision"], "tokens": tokens, "incremental_logits": logits,
        "absolute_error_exclusive": .02, "pointwise_relative_error_exclusive": .01,
        "scope": "Independent composite CPU reference; not actual checkpoint payload, CUDA execution or production qualification"}
    if args.execution_mode != "incremental":
        reference["contract"] = f"original-quantized synthetic checkpoint; {args.execution_mode} cached execution"
        reference["execution_mode"] = args.execution_mode
        reference["chunk_sizes"] = chunk_sizes
        reference["sequence_logits"] = reference.pop("incremental_logits")
    if args.moe_reference_precision == "gpu-f32":
        reference["contract"] += "; additional original GPU-F32 source-algebra precision adapter"
        reference["moe_reference_precision"] = "gpu-f32"
        reference["precision_boundary"] = "CPU Torch F32 arithmetic/transcendentals; not PTX approximation emulation, original CUDA instruction-order equivalence, GPU measurement, or production qualification"
    if continuation_tokens:
        reference["continuation_tokens"] = continuation_tokens
        reference["continuation_logits"] = continuation_logits
    (args.output / "original_quantized_reference.json").write_text(json.dumps(reference, indent=2, allow_nan=False) + "\n")
    if args.expect_reference_sha256 and sha(args.output / "original_quantized_reference.json") != args.expect_reference_sha256:
        raise ValueError("traced reference changed frozen logits")
    if args.trace_layers:
        (args.output / "original_quantized_layers.json").write_text(json.dumps(traces, indent=2, allow_nan=False) + "\n")
    if args.export_cache:
        (args.output / "original_quantized_cache.json").write_text(
            json.dumps(cache_snapshots, indent=2, allow_nan=False) + "\n")
    if args.trace_sequence_components:
        (args.output / "original_quantized_sequence_components.json").write_text(json.dumps({
            "contract": "Independent selected-layer sequence component tracing; reference logits/cache files unchanged",
            "architecture_sha256": sha(architecture_path),
            "moe_reference_precision": args.moe_reference_precision,
            "execution_mode": args.execution_mode,
            "physical_layer": args.trace_component_layer,
            "visits_per_chunk": expected_component_visits,
            "chunks": sequence_traces,
        }, indent=2, allow_nan=False) + "\n")
    provenance = {"architecture_sha256": sha(architecture_path), "moe_reference_sha256": sha(reference_path),
        "diagnostic_input_weights_sha256": sha(weights_path), "vision_input_sha256": sha(vision_path),
        "name_mapping_sha256": sha(mappings_path), "quant_metadata_sha256": sha(args.quant_metadata),
        "script_sha256": sha(Path(__file__)), "torch_version": torch.__version__,
        "token_count": len(tokens),
        "execution_mode": args.execution_mode,
        "chunk_sizes": chunk_sizes,
        "continuation_count": args.continuation_count,
        "cache_reference_sha256": sha(args.output / "original_quantized_cache.json") if args.export_cache else None,
        "trace_component_layer": args.trace_component_layer if args.trace_layers else None,
        "checkpoint_sha256": sha(args.output / "model-00001-of-00001.safetensors"),
        "reference_sha256": sha(args.output / "original_quantized_reference.json"),
        "adapters": ["Pinned vLLM MoE reference substituted for BF16 diagnostic MoE",
                     "Stable low-index tie policy", "CPU native quantization references",
                     "Pinned architecture strict-F32 loading policy applied after checkpoint dtype assignment",
                     "Explicit original metadata F32 unembedding output"],
        "status": "reference generated; candidate conformance unverified"}
    provenance["moe_reference_precision"] = args.moe_reference_precision
    if args.trace_sequence_components:
        provenance["sequence_components_sha256"] = sha(args.output / "original_quantized_sequence_components.json")
        provenance["trace_sequence_component_layer"] = args.trace_component_layer
    if args.moe_reference_precision == "gpu-f32":
        provenance["gpu_precision_adapter_revision"] = 2
        provenance["gpu_precision_sources"] = {"revision": source_manifest["revision"], "files": GPU_PRECISION_SOURCES}
        provenance["adapters"].extend([
            "Additional independent original GPU-F32 source algebra: NV block-scaled F32 GEMM then combined F32 outer-scale epilogue before BF16; MX F32 GEMM before BF16",
            "Original activation F32 association (((softcap(gate)*sigmoid(gate))*softcap(up))*routing_weight before BF16/down quantization; expert accumulation F32",
            "CPU Torch F32 transcendental functions substitute mathematical sigmoid/tanh for PTX approx instructions; no bit-exact PTX or GPU measurement claim",
            "GPU rcp_rn modeled by independent F64 reciprocal rounded once to F32 after denominator1536*weight_denominator is computed in F32; Torch CPU F32 reciprocal approximation is not used",
        ])
    (args.output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps({"checkpoint_tensors": len(checkpoint), **provenance}))


if __name__ == "__main__":
    main()
