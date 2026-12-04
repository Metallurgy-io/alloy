#!/usr/bin/env python3
"""Independent MLX0.32.5 original-quantized Inkling2Loop decoder reference.

Architecture equations/cache identities follow the pinned original Transformers
implementation; original packed quantization follows separately pinned source
helpers. No Rust code, captures, logits, or numerical states are input operands.
This is a synthetic-checkpoint reference, not a CUDA or trained-model claim.
"""
import argparse
import ast
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import sys

# Permanent reference helpers are imported without checkout bytecode artifacts.
sys.dont_write_bytecode = True

CHECKPOINT_SHA = '557ed18418c4fc839bb855f4d54ed7b660dac37a2e1229ae45e4959a9ff5f2d9'
CONFIG_SHA = '65694768c523a8f3142b800bec4237ef8af832a5102aa9f0bce32f4e004c0eda'
ARCHITECTURE_SHA = '6c2ea1859c77b8f255facaaa1ede45dc9d77ab4573a0fcc89c96f8b033eaddb5'
MAPPING_SHA = 'ef3df91dd3774525fa58bce43e5164331121d897dedfa4eff297de28915e1e1d'
QUANT_METADATA_SHA = '7c656207d3ce37879c7be209a036b0dde43bf01f78159bff06880b868ed57143'
TOKENS = [1, 17, 3, 42, 5, 23, 8, 31]
CONTINUATION = [1, 17]
OPERATOR_POLICY = {
    'rms_norm': 'Public MLX fast.rms_norm on F32 operands/scales, uniformly for weighted/unweighted source RMSNorm; cast back to source input dtype',
    'dense_linear': 'Cast inputs to checkpoint/strict-source compute weight dtype; native MLX matmul in that dtype, including native BF16 dense matmul',
    'attention_content': 'F32 matmul of BF16 probability/value operands then BF16 cast; independently established original attention-product precision contract',
    'attention_scores': 'Native BF16 query/key matmul then F32 scale and BF16 output; BF16 bias/mask addition; F32 precise softmax then BF16',
    'convolution': 'Original static depthwise convolution via MLX conv1d; dynamic source lag windows/taps with F32 products and native F32 reduction; original F32 residual/divisor then input dtype',
    'routing': 'Original sigmoid+bias expert selection with low-index stable tie keys; log-sigmoid normalized F32 route weights',
    'experts': 'Pinned original GPU-F32 source algebra/quantization helper; no PTX approximation emulation or GPU hardware measurement',
    'qualification': 'Frozen before this conformance comparison, generated after existing Rust implementation; original before-replacement calibration chronology not established; historical Torch references and numerical gates unchanged',
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_contract(path):
    if sha(path) != ARCHITECTURE_SHA:
        raise ValueError('original architecture SHA differs from pinned source')
    tree = ast.parse(path.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef)
        and node.name == 'Inkling2LoopPreTrainedModel')
    keep = None
    for node in cls.body:
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name)
                and target.id == '_keep_in_fp32_modules_strict' for target in node.targets):
            keep = ast.literal_eval(node.value)
    if not keep:
        raise ValueError('missing original strict-F32 module policy')
    required = ['Inkling2LoopBlockAttentionResidual', 'Inkling2LoopMessageAttentionResidual',
        'Inkling2LoopSlidingDecoderLayer', 'Inkling2LoopSlidingLoopDecoderLayer',
        'Inkling2LoopFullDecoderLayer', 'Inkling2LoopFullLoopDecoderLayer',
        'Inkling2LoopShortConvolution', 'Inkling2LoopDynamicShortConvolution']
    if not set(required).issubset({node.name for node in tree.body if isinstance(node, ast.ClassDef)}):
        raise ValueError('original source architecture components missing')
    return keep


class OriginalMlxDecoder:
    """Batch-one original equations with independent original cache-slot IDs."""
    def __init__(self, mx, quant, directory, mappings, strict_f32, trace=False):
        self.mx, self.quant = mx, quant
        self.c = json.loads((directory / 'config.json').read_text())['text_config']
        self.raw = quant.load_checkpoint(directory / 'model-00001-of-00001.safetensors')
        self.weights = {}
        for entry in mappings:
            source = entry['source']
            if not source.startswith('model.llm.') or '.mlp.experts.' in source or source not in self.raw:
                continue
            target = entry['target'].replace('model.language_model.', 'model.', 1)
            tensor = self.raw[source]
            if any(pattern in target for pattern in strict_f32):
                tensor = tensor.astype(mx.float32)
            self.weights[target] = tensor
        c = self.c
        self.start, self.end, self.passes = c['loop_layer_index_start'], c['loop_layer_index_end'], c['loop_num_passes']
        self.loop_width = self.end - self.start
        q = self.raw['model.llm.middle_cycle_cross_pass_queries'].reshape(self.loop_width, 2, c['hidden_size'])
        kv = self.raw['model.llm.middle_cycle_cross_pass_kv_queries'].reshape(self.loop_width, 2, c['hidden_size'])
        self.weights['model.message_input.query'] = mx.stack([q[:, 0], kv[:, 0], kv[:, 1], q[:, 1]], axis=1).astype(mx.float32)
        self.schedule = [(physical, physical) for physical in range(self.end)]
        for visit in range(1, self.passes):
            self.schedule.extend((physical, c['num_hidden_layers'] + (visit - 1) * self.loop_width + physical - self.start)
                for physical in range(self.start, self.end))
        self.schedule.extend((physical, physical) for physical in range(self.end, c['num_hidden_layers']))
        if len(self.schedule) != 48 or sorted(slot for _, slot in self.schedule) != list(range(48)):
            raise ValueError('frozen original model must have 48 unique cache applications')
        self.cache = [dict(keys=None, values=None, conv={}) for _ in range(48)]
        self.length = 0
        self.trace = trace
        self.layer_outputs = []
        self.embedding_outputs = []
        self.banks = []
        for layer in range(c['num_hidden_layers']):
            bank_pair = []
            for name in ('w13', 'w2'):
                prefix = f'model.llm.layers.{layer}.mlp.experts.{name}_weight'
                bank = dict(weight=self.raw[prefix], scales=self.raw[prefix + '_scale'])
                if layer < 20:
                    bank.update(amax=self.raw[prefix + '_amax'], denominator=self.raw[prefix + '_outer_scale_denominator'])
                bank_pair.append(bank)
            self.banks.append(bank_pair)

    def w(self, name):
        return self.weights[name]

    def linear(self, x, weight):
        return x.astype(weight.dtype) @ self.mx.swapaxes(weight, -2, -1)

    def rms(self, x, weight=None, eps=1e-6):
        mx = self.mx
        dtype = x.dtype
        scale = mx.ones((x.shape[-1],), dtype=mx.float32) if weight is None else weight.astype(mx.float32)
        return mx.fast.rms_norm(x.astype(mx.float32), scale, eps).astype(dtype)

    def retrieval(self, query, blocks, partial):
        mx = self.mx
        # Original BlockAttentionResidual: concatenate old blocks and partial,
        # normalize the states themselves, then use them as both keys/values.
        states = mx.stack([*blocks, partial], axis=1).astype(mx.float32)
        states = self.rms(states)
        q = query.astype(mx.float32).reshape(-1, self.c['hidden_size'])
        logits = (q @ mx.swapaxes(states, -2, -1)) * (self.c['hidden_size'] ** -0.5)
        probabilities = mx.softmax(logits, axis=-1, precise=True)
        retrieved = probabilities @ states
        return [retrieved[:, index, :] for index in range(q.shape[0])]

    def message_gate(self, prefix, x, message):
        mx = self.mx
        x, message = x.astype(mx.float32), message.astype(mx.float32)
        normalized = mx.concatenate([self.rms(x, eps=self.c['rms_norm_eps']),
            self.rms(message, eps=self.c['rms_norm_eps'])], axis=-1)
        hidden = self.linear(normalized, self.w(prefix + '.down_proj.weight')).astype(mx.float32)
        forget = mx.tanh(self.linear(hidden, self.w(prefix + '.forget_gate_proj.weight')))
        gain = mx.tanh(self.linear(hidden, self.w(prefix + '.message_gate_proj.weight')))
        return (1.0 - forget) * x + gain * message

    def convolution(self, prefix, x, slot, index, source=None, heads=1):
        mx, c = self.mx, self.c
        dtype, length, channels = x.dtype, x.shape[0], x.shape[1]
        kernel = c['sconv_kernel_size'] if '.self_attn.' in prefix else c['conv_kernel_size']
        if kernel < 1 or heads < 1 or channels % heads:
            raise ValueError('invalid original convolution head/kernel geometry')
        current = x.astype(mx.float32)
        previous = self.cache[slot]['conv'].get(index)
        if previous is None:
            previous = mx.zeros((kernel - 1, channels), dtype=mx.float32)
        context = mx.concatenate([previous, current], axis=0)
        if source is None:
            # Torch depthwise [C,1,K] cross-correlation -> MLX [C,K,1].
            stored = self.w(prefix + '.conv1d.weight')
            if stored.shape != (channels, 1, kernel):
                raise ValueError('original depthwise convolution weight geometry differs')
            weights = stored.astype(mx.float32).transpose(0, 2, 1)
            result = mx.conv1d(context[None, :, :], weights, groups=channels)[0]
            divisor = math.sqrt(kernel + 1)
        else:
            dynamic = self.linear(source, self.w(prefix + '.weight_proj.weight')).astype(mx.float32)
            dynamic = dynamic.reshape(length, heads, 1, kernel)
            stored = self.w(prefix + '.static_weight')
            if stored.shape != (kernel, channels):
                raise ValueError('original dynamic convolution static-tap geometry differs')
            static = stored.astype(mx.float32).T.reshape(heads, channels // heads, kernel)
            weights = static[None, :, :, :] + dynamic
            # Original unfold(...).flip(-1): lag0 is current, lagK-1 oldest.
            windows = mx.stack([context[kernel - 1 - lag:kernel - 1 - lag + length]
                for lag in range(kernel)], axis=-1).reshape(length, heads, channels // heads, kernel)
            result = mx.sum(windows * weights, axis=-1).reshape(length, channels)
            divisor = math.sqrt(2 * kernel + 1)
        self.cache[slot]['conv'][index] = context[-(kernel - 1):] if kernel > 1 else context[:0]
        return ((result + current) / divisor).astype(dtype)

    def l2_clip(self, x, threshold, scale=None):
        mx = self.mx
        dtype = x.dtype
        value = x.astype(mx.float32)
        if scale is not None:
            value = value * scale.astype(mx.float32)
        norm = mx.linalg.norm(value, axis=-1, keepdims=True)
        return (value * mx.minimum(threshold / (norm + 1e-6), 1.0)).astype(dtype)

    def log_scale(self, x, position):
        mx, c = self.mx, self.c
        positions = mx.arange(position + 1, position + x.shape[0] + 1, dtype=mx.int32).astype(mx.float32)
        tau = 1.0 + c['log_scaling_alpha'] * mx.log(mx.maximum(positions / c['log_scaling_n_floor'], 1.0))
        return (x.astype(mx.float32) * tau[:, None, None]).astype(x.dtype)

    def attention(self, physical, q_input, k_input, v_input, slot, position):
        mx, c = self.mx, self.c
        local = c['layer_types'][physical] == 'hybrid_sliding'
        heads = c['swa_num_attention_heads'] if local else c['num_attention_heads']
        kv_heads = c['swa_num_key_value_heads'] if local else c['num_key_value_heads']
        dim = c['swa_head_dim'] if local else c['head_dim']
        extent = c['sliding_window_size'] if local else c['rel_extent']
        prefix = f'model.layers.{physical}.self_attn'
        length = q_input.shape[0]
        query = self.linear(q_input, self.w(prefix + '.q_proj.linear.weight')).reshape(length, heads, dim)
        query = self.l2_clip(query, c['qk_l2_clip_threshold'], self.w(prefix + '.q_proj.norm.scale'))
        if not local:
            query = self.log_scale(query, position)
        projected = []
        for index, (branch, value) in enumerate([('k', k_input), ('v', v_input)]):
            result = self.linear(value, self.w(prefix + f'.{branch}_proj.linear.weight'))
            result = self.convolution(prefix + f'.{branch}_proj.sconv', result, slot, index,
                None if local else value, kv_heads).reshape(length, kv_heads, dim)
            result = (self.l2_clip(result, c['qk_l2_clip_threshold']) if branch == 'k'
                else self.rms(result, eps=c['rms_norm_eps']))
            projected.append(result)
        contexts = []
        for name, current in zip(('keys', 'values'), projected):
            previous = self.cache[slot][name]
            context = current if previous is None else mx.concatenate([previous, current], axis=0)
            # Original DynamicSlidingWindowLayer keeps window-1 for future use.
            keep = c['sliding_window_size'] - 1 if local else context.shape[0]
            self.cache[slot][name] = context[-keep:] if keep else context[:0]
            contexts.append(context)
        keys, values = contexts
        key_start = position + length - keys.shape[0]
        repeated_keys = mx.repeat(keys, heads // kv_heads, axis=1).transpose(1, 2, 0)
        scores = query.transpose(1, 0, 2) @ repeated_keys
        scores = (scores.astype(mx.float32) * (dim ** -0.5)).astype(query.dtype)
        rel = self.linear(q_input, self.w(prefix + '.relative_position_bias.linear.weight')).reshape(length, heads, c['d_rel'])
        rel = self.l2_clip(rel, c['rel_l2_clip_threshold'], self.w(prefix + '.relative_position_bias.norm.scale'))
        if not local:
            rel = self.log_scale(rel, position)
        rel_logits = (rel @ self.w(prefix + '.relative_position_bias.proj')).transpose(1, 0, 2)
        distances = mx.arange(position, position + length, dtype=mx.int32)[:, None] - mx.arange(key_start, position + length, dtype=mx.int32)[None, :]
        gather_ids = mx.clip(distances, 0, extent - 1)[None, :, :]
        bias = mx.take_along_axis(rel_logits, gather_ids, axis=-1)
        bias = mx.where(((distances >= 0) & (distances < extent))[None, :, :], bias, mx.zeros_like(bias))
        scores = scores + bias
        allowed = distances >= 0
        if local:
            allowed = allowed & (distances < c['sliding_window_size'])
        # Source masks use BF16 minimum rather than a candidate-derived mask.
        mask = mx.where(allowed, mx.array(0., dtype=query.dtype), mx.array(-3.3895313892515355e38, dtype=query.dtype))
        scores = scores + mask[None, :, :]
        sinks = self.linear(q_input, self.w(prefix + '.sink_proj.weight')).reshape(length, heads, 1).transpose(1, 0, 2)
        probabilities = mx.softmax(mx.concatenate([scores, sinks], axis=-1).astype(mx.float32), axis=-1, precise=True).astype(query.dtype)[..., :-1]
        repeated_values = mx.repeat(values, heads // kv_heads, axis=1).transpose(1, 0, 2)
        content = (probabilities.astype(mx.float32) @ repeated_values.astype(mx.float32)).astype(query.dtype)
        content = content.transpose(1, 0, 2).reshape(length, heads * dim)
        gate_linear = self.linear(q_input, self.w(prefix + '.o_proj.gate_proj.weight')).astype(mx.float32)
        gate = mx.sigmoid(gate_linear)
        content = (content.astype(mx.float32) * gate).astype(content.dtype)
        return self.linear(content, self.w(prefix + '.o_proj.linear.weight'))

    def moe(self, physical, x):
        mx, c = self.mx, self.c
        prefix = f'model.layers.{physical}.mlp.gate'
        logits = self.linear(x.astype(mx.float32), self.w(prefix + '.weight').astype(mx.float32))
        bias = self.w(prefix + '.e_score_correction_bias').astype(mx.float32)
        scores = mx.sigmoid(logits) + bias
        # Pinned original moe.py::_selection_keys: order-preserving F32 bits
        # in the high word and reversed expert ID in the low16bits guarantee
        # low-index ties independently of an argsort implementation's stability.
        bits = scores.view(mx.uint32)
        ordered = bits ^ mx.where((bits & mx.array(0x80000000, mx.uint32)) != 0,
            mx.array(0xffffffff, mx.uint32), mx.array(0x80000000, mx.uint32))
        experts = scores.shape[-1]
        low_ids = mx.array(experts, mx.uint64) - mx.arange(experts, dtype=mx.uint64)
        keys = (ordered.astype(mx.uint64) << 16) | low_ids
        order = mx.argsort(~keys, axis=-1)
        ids = order[:, :c['num_experts_per_tok']]
        selected = mx.take_along_axis(logits, ids, axis=-1)
        log_sigmoid = -mx.logaddexp(mx.array(0., dtype=mx.float32), -selected)
        weights = mx.softmax(log_sigmoid, axis=-1, precise=True) * c['route_scale']
        length, topk, hidden = x.shape[0], c['num_experts_per_tok'], c['hidden_size']
        rows = mx.broadcast_to(x[:, None, :], (length, topk, hidden)).reshape(length * topk, hidden).astype(mx.bfloat16)
        ids = ids.reshape(-1)
        fmt = 'nvfp4' if physical < 20 else 'mxfp8'
        gate_up = self.quant.original_projection(rows, self.banks[physical][0], ids, fmt).astype(mx.float32)
        gate, up = gate_up[:, 0::2], gate_up[:, 1::2]
        capped_gate = c['mlp_gate_softcap'] * mx.tanh(gate / c['mlp_gate_softcap'])
        capped_up = c['mlp_up_softcap'] * mx.tanh(up / c['mlp_up_softcap'])
        activation = (((capped_gate * mx.sigmoid(gate)) * capped_up) * weights.reshape(-1, 1)).astype(mx.bfloat16)
        down = self.quant.original_projection(activation, self.banks[physical][1], ids, fmt)
        return mx.sum(down.astype(mx.float32).reshape(length, topk, hidden), axis=1).astype(mx.bfloat16)

    def layer(self, physical, x, blocks, slot, application, position, messages=None):
        mx, c = self.mx, self.c
        prefix = f'model.layers.{physical}'
        local = c['layer_types'][physical] == 'hybrid_sliding'
        residual_input = x
        inputs = ([x] if physical == 0 else self.retrieval(self.w(prefix + '.attention_input.query'), blocks, x))
        if local:
            inputs = [inputs[0], inputs[0], inputs[0]]
        if messages is not None:
            inputs = [self.message_gate(prefix + f'.{branch}_message_gate', value, messages[index])
                for index, (branch, value) in enumerate(zip(('q', 'k', 'v'), inputs))]
        normalized = [self.rms(value, self.w(prefix + ('.input_layernorm.weight' if local else f'.{branch}_input_layernorm.weight')),
            c['rms_norm_eps']).astype(x.dtype) for branch, value in zip(('q', 'k', 'v'), inputs)]
        attention = self.attention(physical, *normalized, slot, position)
        attention = self.convolution(prefix + '.post_attention_convolution', attention, slot, 2)
        boundary = physical % c['n_layers_per_attn_res_block'] == 0
        residual = attention.astype(mx.float32) if boundary else residual_input.astype(mx.float32) + attention.astype(mx.float32)
        mlp_blocks = [*blocks, residual_input] if boundary else blocks
        mlp = self.retrieval(self.w(prefix + '.mlp_input.query'), mlp_blocks, residual)[0]
        if messages is not None:
            mlp = self.message_gate(prefix + '.mlp_message_gate', mlp, messages[3])
        mlp = self.rms(mlp, self.w(prefix + '.post_attention_layernorm.weight'), c['rms_norm_eps']).astype(x.dtype)
        mlp = self.convolution(prefix + '.post_mlp_convolution', self.moe(physical, mlp), slot, 3)
        output = (residual + mlp.astype(mx.float32)).astype(x.dtype)
        if self.trace:
            self.layer_outputs.append(dict(position=position, length=x.shape[0], application=application,
                physical_layer=physical, reference_slot=slot, output=serialize(self.mx, output)))
        return output

    def embedding(self, tokens):
        mx = self.mx
        ids = mx.array(tokens, dtype=mx.int32)
        embedded = self.w('model.embed_tokens.weight')[ids]
        return self.rms(embedded, self.w('model.embed_tokens.embed_norm.weight'), self.c['rms_norm_eps'])

    def forward(self, tokens, milestone=False):
        mx, c = self.mx, self.c
        if not tokens or any(token < 0 or token >= c['unpadded_vocab_size'] for token in tokens):
            raise ValueError('invalid reference token chunk')
        position = self.length
        x = self.embedding(tokens)
        if self.trace:
            self.embedding_outputs.append(dict(position=position, tokens=tokens, output=serialize(mx, x)))
        blocks, application = [], 0
        if milestone:
            output = self.layer(0, x, blocks, 0, 0, position)
            self.length += len(tokens)
            return dict(embedding=serialize(mx, x), layer0=serialize(mx, output))
        for physical in range(self.start):
            old = x
            x = self.layer(physical, x, blocks, physical, application, position)
            if physical % c['n_layers_per_attn_res_block'] == 0:
                blocks = [*blocks, old]
            application += 1
        pre_hidden, pre_blocks = x, blocks
        n_pre = len(blocks)
        for visit in range(self.passes):
            if visit:
                previous_hidden, previous_blocks = x, blocks[n_pre + 1:]
                x, blocks = pre_hidden, pre_blocks
            for physical in range(self.start, self.end):
                slot = physical if visit == 0 else c['num_hidden_layers'] + (visit - 1) * self.loop_width + physical - self.start
                messages = None if visit == 0 else self.retrieval(self.w('model.message_input.query')[physical - self.start], previous_blocks, previous_hidden)
                old = x
                x = self.layer(physical, x, blocks, slot, application, position, messages)
                if physical % c['n_layers_per_attn_res_block'] == 0:
                    blocks = [*blocks, old]
                application += 1
        for physical in range(self.end, c['num_hidden_layers']):
            old = x
            x = self.layer(physical, x, blocks, physical, application, position)
            if physical % c['n_layers_per_attn_res_block'] == 0:
                blocks = [*blocks, old]
            application += 1
        if application != 48:
            raise ValueError('incomplete original application schedule')
        hidden = self.retrieval(self.w('model.final_input.query'), blocks, x)[0]
        hidden = self.rms(hidden, self.w('model.norm.weight'), c['rms_norm_eps']).astype(x.dtype)
        logits = self.linear(hidden.astype(mx.float32), self.w('lm_head.weight').astype(mx.float32)).astype(mx.float32)
        logits = logits[:, :c['unpadded_vocab_size']]
        logits = c['final_logit_softcapping'] * mx.tanh(logits / c['final_logit_softcapping'])
        self.length += len(tokens)
        roots = [logits]
        for state in self.cache:
            roots.extend([state['keys'], state['values'], *state['conv'].values()])
        mx.eval(*roots)
        return logits

    def snapshot(self):
        mx = self.mx
        layers = []
        for application, (physical, slot) in enumerate(self.schedule):
            state = self.cache[slot]
            if state['keys'] is None or set(state['conv']) != {0, 1, 2, 3}:
                raise ValueError('all48cache applications must have KV and four convolution roots')
            layers.append(dict(application=application, physical_layer=physical, reference_slot=slot,
                keys=serialize(mx, state['keys'].transpose(1, 0, 2)[None]),
                values=serialize(mx, state['values'].transpose(1, 0, 2)[None]),
                conv={str(index):serialize(mx, state['conv'][index]) for index in range(4)}))
        return dict(length=self.length, kv_layout='batch-head-time-channel-chronological',
            conv_layout='future-required-time-channel-K-minus-1', layers=layers)


def serialize(mx, value):
    mx.eval(value)
    dtype = {mx.float32:'F32', mx.bfloat16:'BF16'}.get(value.dtype)
    if dtype is None:
        raise ValueError(f'unexpected decoder export dtype {value.dtype}')
    values = value.astype(mx.float32).reshape(-1).tolist()
    if not all(math.isfinite(item) for item in values):
        raise ValueError('nonfinite independent reference output')
    return dict(shape=list(value.shape), dtype=dtype, values=values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint-directory', type=Path, required=True)
    parser.add_argument('--original-source', type=Path, required=True)
    parser.add_argument('--vllm-source', type=Path, required=True)
    parser.add_argument('--fouroversix-source', type=Path)
    parser.add_argument('--quant-metadata', type=Path, required=True)
    parser.add_argument('--name-mapping', type=Path)
    parser.add_argument('--backend', choices=('cpu','metal','both'), default='both')
    parser.add_argument('--mode', choices=('incremental','full','chunk2','chunk3','chunk5','all'), default='all')
    parser.add_argument('--milestone', choices=('complete','embedding-layer'), default='complete')
    parser.add_argument('--trace-applications', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.output.exists() or args.output.resolve().is_relative_to(root):
        raise ValueError('independent reference output must be a new directory outside checkout')
    checkpoint = args.checkpoint_directory / 'model-00001-of-00001.safetensors'
    config = args.checkpoint_directory / 'config.json'
    mapping = args.name_mapping or root / 'crates/families/inkling/tests/fixtures/original-names.json'
    if sha(checkpoint) != CHECKPOINT_SHA or sha(config) != CONFIG_SHA or sha(mapping) != MAPPING_SHA:
        raise ValueError('frozen checkpoint/config/mapping identity changed')
    if sha(args.quant_metadata) != QUANT_METADATA_SHA:
        raise ValueError('original quantization metadata identity changed')
    strict = source_contract(args.original_source)
    import mlx.core as mx
    import inkling_mlx_decoder_quantization as quant
    version = importlib.metadata.version('mlx')
    if version != '0.32.5' or mx.__version__ != version:
        raise ValueError('requires pinned distribution/native MLX0.32.5')
    import inkling_precision_contract as precision
    helper_provenance = quant.source_provenance(args.vllm_source, args.fouroversix_source, args.quant_metadata)
    mappings = json.loads(mapping.read_text())['mappings']
    args.output.mkdir(parents=True)
    # Save policy/input lineage before any candidate comparison is possible.
    manifest = dict(reference_kind='independent_original_mlx', mlx_version=version,
        checkpoint_sha256=CHECKPOINT_SHA, config_sha256=CONFIG_SHA, architecture_sha256=ARCHITECTURE_SHA,
        name_mapping_sha256=MAPPING_SHA, quant_metadata_sha256=QUANT_METADATA_SHA,
        generator_sha256=sha(Path(__file__)), quantization_helper_sha256=sha(Path(quant.__file__)),
        original_source_path=str(args.original_source), helper_provenance=helper_provenance,
        tokens=TOKENS, continuation_tokens=CONTINUATION, operator_policy=OPERATOR_POLICY,
        precision_contract_policy=precision.POLICY,
        precision_contract_generator_sha256=sha(Path(precision.__file__)),
        reference_operand_lineage='Frozen original checkpoint/config and explicit archived token IDs only; no Rust captures or candidate numerical arrays read',
        cache_contract=dict(application_order='original execution schedule with explicit original reference_slot identity',
            kv_layout='batch-head-time-channel-chronological; local retains window-1',
            conv_layout='future-required-time-channel-K-minus-1'),
        scope='Synthetic original-format48application reference; not trained payload/CUDA execution/production qualification',
        milestone=args.milestone, files=[])
    (args.output / 'decoder_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    for backend, device, label in [('cpu',mx.cpu,'Cpu'),('metal',mx.gpu,'Gpu')]:
        if args.backend not in ('both',backend):
            continue
        if backend == 'metal' and not mx.metal.is_available():
            raise RuntimeError('explicit Metal reference backend unavailable')
        with mx.stream(mx.new_stream(device)):
            modes = ['incremental','full','chunk2','chunk3','chunk5'] if args.mode == 'all' else [args.mode]
            if args.milestone == 'embedding-layer':
                model = OriginalMlxDecoder(mx,quant,args.checkpoint_directory,mappings,strict,True)
                result = model.forward(TOKENS, milestone=True)
                result.update(backend=label,scope='First original embedding+physical-layer0 only,not complete decoder',
                    layer0_cache={str(index):serialize(mx,value) for index,value in model.cache[0]['conv'].items()})
                file=args.output/f'milestone-{label}.json';file.write_text(json.dumps(result,indent=2)+'\n')
                manifest['files'].append(dict(backend=label,mode='embedding-layer',path=file.name,sha256=sha(file)))
                print(json.dumps(dict(backend=label,milestone='embedding-layer',embedding_shape=result['embedding']['shape'],layer0_shape=result['layer0']['shape'])))
                continue
            for mode in modes:
                model=OriginalMlxDecoder(mx,quant,args.checkpoint_directory,mappings,strict,args.trace_applications)
                size={'incremental':1,'full':8,'chunk2':2,'chunk3':3,'chunk5':5}[mode]
                prompt_logits,snapshots=[],[]
                for start in range(0,len(TOKENS),size):
                    result=model.forward(TOKENS[start:start+size])
                    prompt_logits.extend(result.astype(mx.float32).tolist())
                    snapshots.append(model.snapshot())
                continuation_logits=[]
                for token in CONTINUATION:
                    result=model.forward([token])
                    continuation_logits.append(result[0].astype(mx.float32).tolist())
                    snapshots.append(model.snapshot())
                result=dict(backend=label,mode=mode,tokens=TOKENS,continuation_tokens=CONTINUATION,
                    prompt_logits=prompt_logits,continuation_logits=continuation_logits,snapshots=snapshots)
                if args.trace_applications:
                    result.update(layer_outputs=model.layer_outputs,embedding_outputs=model.embedding_outputs)
                file=args.output/f'{label}-{mode}.json';file.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
                manifest['files'].append(dict(backend=label,mode=mode,path=file.name,sha256=sha(file)))
                (args.output/'decoder_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
                print(json.dumps(dict(backend=label,mode=mode,prompt=8,continuation=2,snapshots=len(snapshots),applications=48,path=file.name,sha256=sha(file))))
    (args.output/'decoder_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__ == '__main__':
    main()
