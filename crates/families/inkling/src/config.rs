//! Architecture validation and checked payload planning for Inkling 2 Loop.
//! Payload allowances describe the current worker's explicit tensors and host
//! vectors. They are not process-RSS or MLX-allocator hard limits.
use serde::Deserialize;
use std::{collections::BTreeSet, mem::size_of};

fn add(a: usize, b: usize) -> crate::Result<usize> {
    a.checked_add(b)
        .ok_or_else(|| "Inkling dimension addition overflow".into())
}
fn mul(a: usize, b: usize) -> crate::Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| "Inkling dimension multiplication overflow".into())
}
fn bytes(elements: usize, width: usize) -> crate::Result<u64> {
    Ok(u64::try_from(mul(elements, width)?)?)
}

fn enabled() -> bool {
    true
}
fn bf16_dtype() -> String {
    "bfloat16".into()
}
fn text_model_type() -> String {
    "inkling2_loop_text".into()
}

#[derive(Clone, Debug, Deserialize)]
pub struct LoopConfig {
    pub core_start: usize,
    pub core_end: usize,
    pub num_passes: usize,
    pub gate_rank: usize,
    pub is_varloop: bool,
}

#[derive(Clone, Debug, Deserialize)]
pub struct TextConfig {
    #[serde(default = "text_model_type")]
    pub model_type: String,
    #[serde(default = "bf16_dtype")]
    pub torch_dtype: String,
    #[serde(default)]
    pub q_bias: bool,
    #[serde(default)]
    pub o_bias: bool,
    #[serde(default = "enabled")]
    pub use_value_norm_no_gamma: bool,
    #[serde(default = "enabled")]
    pub attn_res_normalize_values: bool,
    #[serde(default)]
    pub n_shared_experts: usize,
    #[serde(default = "enabled")]
    pub use_gate_bias: bool,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub vocab_size: usize,
    pub unpadded_vocab_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub d_rel: usize,
    pub rel_extent: usize,
    pub rms_norm_eps: f32,
    pub qk_l2_clip_threshold: f32,
    pub rel_l2_clip_threshold: f32,
    pub local_layer_ids: Vec<usize>,
    pub sconv_kernel_size: usize,
    pub swa_head_dim: usize,
    pub swa_num_attention_heads: usize,
    pub swa_num_key_value_heads: usize,
    pub sliding_window_size: usize,
    pub n_layers_per_attn_res_block: usize,
    pub n_routed_experts: usize,
    pub num_experts_per_tok: usize,
    pub intermediate_size: usize,
    pub mlp_gate_softcap: f32,
    pub mlp_up_softcap: f32,
    pub route_scale: f32,
    pub final_logit_softcapping: f32,
    pub log_scaling_n_floor: usize,
    pub log_scaling_alpha: f32,
    pub model_max_length: usize,
    pub loop_config: LoopConfig,
}

#[derive(Clone, Debug, Deserialize)]
pub struct VisionConfig {
    pub model_type: String,
    pub text_hidden_size: usize,
    pub temporal_patch_size: usize,
    pub native_patch_size: usize,
    pub adapter_merge_size: usize,
    pub projection_hidden_dim: usize,
    pub projector_bias: bool,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub mlp_ratio: f64,
    pub posemb_grid_size: usize,
    pub layer_norm_eps: f32,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Config {
    #[serde(default = "bf16_dtype")]
    pub dtype: String,
    pub architectures: Vec<String>,
    pub model_type: String,
    pub eos_token_id: u32,
    pub text_config: TextConfig,
    pub vision_config: VisionConfig,
}

/// Native transaction cache payload allowance. All values include every physical
/// layer application, including separate histories for repeated loop passes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CachePayloadPlan {
    pub kv_bytes: u64,
    pub convolution_bytes: u64,
    pub container_bytes: u64,
    pub total_bytes: u64,
}

/// Simultaneously retained logical payloads for one token of text execution.
/// Native/library scratch and process overhead require separate headroom.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkspacePayloadPlan {
    pub block_state_bytes: u64,
    pub projection_bytes: u64,
    pub routed_expert_bytes: u64,
    pub attention_bytes: u64,
    pub logits_bytes: u64,
    pub total_bytes: u64,
}

/// Logical sequence workspace for the active application and retained block state.
/// Relies on MLX releasing dead intermediates as it evaluates the sequence graph.
/// Allocator fragmentation, native scratch and process overhead remain separate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SequenceWorkspacePayloadPlan {
    pub embedding_bytes: u64,
    pub block_state_bytes: u64,
    pub projection_bytes: u64,
    pub routed_expert_bytes: u64,
    pub quantizer_bytes: u64,
    pub attention_bytes: u64,
    pub convolution_bytes: u64,
    pub logits_bytes: u64,
    pub total_bytes: u64,
}

impl Config {
    pub fn from_json(bytes: &[u8]) -> crate::Result<Self> {
        let config: Self = serde_json::from_slice(bytes)?;
        config.validate()?;
        Ok(config)
    }

    pub fn validate(&self) -> crate::Result<()> {
        let c = &self.text_config;
        let l = &c.loop_config;
        let v = &self.vision_config;
        let dimensions = [
            c.hidden_size,
            c.num_hidden_layers,
            c.vocab_size,
            c.unpadded_vocab_size,
            c.num_attention_heads,
            c.num_key_value_heads,
            c.head_dim,
            c.d_rel,
            c.rel_extent,
            c.sconv_kernel_size,
            c.swa_head_dim,
            c.swa_num_attention_heads,
            c.swa_num_key_value_heads,
            c.sliding_window_size,
            c.n_layers_per_attn_res_block,
            c.n_routed_experts,
            c.num_experts_per_tok,
            c.intermediate_size,
            c.log_scaling_n_floor,
            c.model_max_length,
            l.num_passes,
            l.gate_rank,
            v.text_hidden_size,
            v.temporal_patch_size,
            v.native_patch_size,
            v.adapter_merge_size,
            v.projection_hidden_dim,
            v.hidden_size,
            v.num_hidden_layers,
            v.num_attention_heads,
            v.posemb_grid_size,
        ];
        if self.model_type != "inkling2_loop"
            || self.architectures != ["Inkling2LoopForConditionalGeneration"]
            || self.dtype != "bfloat16"
            || c.torch_dtype != "bfloat16"
            || c.model_type != "inkling2_loop_text"
            || c.q_bias
            || c.o_bias
            || !c.use_value_norm_no_gamma
            || !c.attn_res_normalize_values
            || c.n_shared_experts != 0
            || !c.use_gate_bias
            || dimensions
                .iter()
                .any(|&x| x == 0 || i32::try_from(x).is_err())
            || !c
                .num_attention_heads
                .is_multiple_of(c.num_key_value_heads.max(1))
            || !c
                .swa_num_attention_heads
                .is_multiple_of(c.swa_num_key_value_heads.max(1))
            || !v.hidden_size.is_multiple_of(v.num_attention_heads.max(1))
            || c.num_experts_per_tok > c.n_routed_experts
            || c.unpadded_vocab_size > c.vocab_size
            || self.eos_token_id as usize >= c.unpadded_vocab_size
            || l.core_start == 0
            || l.core_start >= l.core_end
            || l.core_end > c.num_hidden_layers
            || !l
                .core_start
                .is_multiple_of(c.n_layers_per_attn_res_block.max(1))
            || !l
                .core_end
                .is_multiple_of(c.n_layers_per_attn_res_block.max(1))
            || l.is_varloop
            || c.local_layer_ids.iter().any(|&i| i >= c.num_hidden_layers)
            || c.local_layer_ids
                .iter()
                .copied()
                .collect::<BTreeSet<_>>()
                .len()
                != c.local_layer_ids.len()
            || [
                c.rms_norm_eps,
                c.qk_l2_clip_threshold,
                c.rel_l2_clip_threshold,
                c.mlp_gate_softcap,
                c.mlp_up_softcap,
                c.route_scale,
                c.final_logit_softcapping,
                v.layer_norm_eps,
            ]
            .iter()
            .any(|x| !x.is_finite() || *x <= 0.0)
            || !c.log_scaling_alpha.is_finite()
            || c.log_scaling_alpha < 0.0
            || v.model_type != "inkling2_vision"
            || v.text_hidden_size != c.hidden_size
            || v.projector_bias
            || !v.mlp_ratio.is_finite()
            || v.mlp_ratio <= 0.0
        {
            return Err("invalid or unsupported Inkling 2 loop configuration".into());
        }
        let applications = add(
            c.num_hidden_layers,
            mul(l.core_end - l.core_start, l.num_passes - 1)?,
        )?;
        // This is a metadata/resource boundary, not a trained-model claim.
        // A 16 MiB header cannot usefully describe an unbounded layer schedule.
        if applications > 65_536 || c.num_hidden_layers > 1024 || v.num_hidden_layers > 1024 {
            return Err("Inkling layer metadata exceeds implementation limit".into());
        }
        self.vision_intermediate_size()?;
        for width in [
            mul(c.num_attention_heads, c.head_dim)?,
            mul(c.num_key_value_heads, c.head_dim)?,
            mul(c.swa_num_attention_heads, c.swa_head_dim)?,
            mul(c.swa_num_key_value_heads, c.swa_head_dim)?,
            mul(c.num_attention_heads, c.d_rel)?,
            mul(c.swa_num_attention_heads, c.d_rel)?,
        ] {
            i32::try_from(width)?;
            bytes(mul(width, c.hidden_size)?, 4)?;
        }
        bytes(mul(c.vocab_size, c.hidden_size)?, 4)?;
        bytes(
            mul(
                mul(c.n_routed_experts, mul(c.intermediate_size, 2)?)?,
                c.hidden_size,
            )?,
            1,
        )?;
        mul(mul(v.native_patch_size, v.native_patch_size)?, 3)?;
        mul(v.posemb_grid_size, v.posemb_grid_size)?;
        mul(
            mul(v.adapter_merge_size, v.adapter_merge_size)?,
            v.hidden_size,
        )?;
        Ok(())
    }

    pub fn vision_intermediate_size(&self) -> crate::Result<usize> {
        let v = &self.vision_config;
        let n = v.hidden_size as f64 * v.mlp_ratio;
        if !n.is_finite() || n.fract() != 0.0 || n < 1.0 || n > i32::MAX as f64 {
            return Err("invalid vision intermediate width".into());
        }
        Ok(n as usize)
    }

    pub fn cache_payload_plan(&self, capacity: usize) -> crate::Result<CachePayloadPlan> {
        self.validate()?;
        let c = &self.text_config;
        if capacity == 0 || capacity > c.model_max_length {
            return Err("invalid cache capacity".into());
        }
        let mut kv = 0usize;
        let mut convolution = 0usize;
        let mut containers = mul(3, size_of::<Vec<usize>>())?;
        for i in self.execution_layers() {
            let local = c.local_layer_ids.contains(&i);
            let width = if local {
                mul(c.swa_num_key_value_heads, c.swa_head_dim)?
            } else {
                mul(c.num_key_value_heads, c.head_dim)?
            };
            let retained = add(
                if local {
                    capacity.min(c.sliding_window_size)
                } else {
                    capacity
                },
                1,
            )?;
            // BF16 K,V for published, chunk-progress and staged fixed storage,
            // plus one chronological ring view used by attention. Atomic chunk
            // publication retains the initial cache while advancing tokens.
            // Keep the extra row allowance conservative for native scratch.
            kv = add(kv, mul(mul(retained, width)?, 8)?)?;
            let conv_channels = add(mul(width, 2)?, mul(c.hidden_size, 2)?)?;
            // F32 convolution slices can retain the entire kernel-row context;
            // published, chunk-progress and staged contexts may coexist.
            convolution = add(
                convolution,
                mul(mul(conv_channels, c.sconv_kernel_size)?, 3)?,
            )?;
            // Three LayerCache collections, each with six optional native handles.
            containers = add(containers, mul(18, size_of::<Option<mlx_ffi::Array>>())?)?;
            containers = add(containers, mul(3, size_of::<usize>())?)?;
        }
        let kv_bytes = bytes(kv, 2)?;
        let convolution_bytes = bytes(convolution, 4)?;
        let container_bytes = u64::try_from(containers)?;
        let total_bytes = kv_bytes
            .checked_add(convolution_bytes)
            .and_then(|n| n.checked_add(container_bytes))
            .ok_or("cache byte overflow")?;
        Ok(CachePayloadPlan {
            kv_bytes,
            convolution_bytes,
            container_bytes,
            total_bytes,
        })
    }

    pub fn cache_bound(&self, capacity: usize) -> crate::Result<u64> {
        Ok(self.cache_payload_plan(capacity)?.total_bytes)
    }

    pub fn workspace_payload_plan(&self, capacity: usize) -> crate::Result<WorkspacePayloadPlan> {
        self.validate()?;
        let c = &self.text_config;
        if capacity == 0 || capacity > c.model_max_length {
            return Err("invalid workspace capacity".into());
        }
        let blocks = add(c.num_hidden_layers / c.n_layers_per_attn_res_block, 2)?;
        // Eight simultaneous block-state copies cover pre-loop, previous pass,
        // current pass, retrieval normalization and their cloned residuals.
        let block_state_bytes = bytes(mul(mul(blocks, c.hidden_size)?, 8)?, 4)?;
        // Q/K/V, relative-state and output projections retain input, output,
        // cast and residual representations (four F32-sized copies per scalar).
        // Fixed common weights upload row-major; no extra weight copy is
        // expected. The 16 bytes/output scalar include the custom kernel
        // F32 result plus BF16 result (6 bytes) and other intermediates.
        let q = mul(c.num_attention_heads, c.head_dim)?
            .max(mul(c.swa_num_attention_heads, c.swa_head_dim)?);
        let kv = mul(c.num_key_value_heads, c.head_dim)?
            .max(mul(c.swa_num_key_value_heads, c.swa_head_dim)?);
        let rel = mul(
            c.num_attention_heads.max(c.swa_num_attention_heads),
            c.d_rel,
        )?;
        let projection_elements = add(add(q, mul(kv, 2)?)?, add(rel, mul(c.hidden_size, 12)?)?)?;
        let projection_bytes = bytes(mul(projection_elements, 4)?, 4)?;
        // Selected up and down banks may coexist in the lazy graph. For each
        // logical weight charge F32 decode + F32 outer-scale product + BF16
        // rounded weight + possible BF16 row-contiguous kernel input copy
        // + at most one byte packed data + one byte scales: 4+4+2+2+1+1.
        // These are possible distinct allocations in one unified MLX pool;
        // they do not represent assumed CPU/GPU duplication.
        let selected = mul(
            mul(mul(c.hidden_size, c.intermediate_size)?, 3)?,
            c.num_experts_per_tok,
        )?;
        let routed = mul(
            add(mul(c.intermediate_size, 3)?, c.hidden_size)?,
            c.num_experts_per_tok,
        )?;
        // Both up and down kernel exits may retain F32 and BF16 outputs.
        let kernel_outputs = mul(
            add(mul(c.intermediate_size, 2)?, c.hidden_size)?,
            c.num_experts_per_tok,
        )?;
        let routed_expert_bytes = bytes(selected, 14)?
            .checked_add(bytes(kernel_outputs, 6)?)
            .ok_or("expert kernel output byte overflow")?
            .checked_add(bytes(
                add(mul(routed, 2)?, mul(c.n_routed_experts, 4)?)?,
                4,
            )?)
            .ok_or("expert workspace byte overflow")?;
        // Attention operates on ALL heads. Account for score, relative bias,
        // masked bias, sink concatenation, F32 softmax and BF16 probabilities
        // as eight F32-sized vectors, plus gathered K and V (BF16 plus F32
        // scratch). Use the larger local/global shape, including one sink.
        let heads = c.num_attention_heads.max(c.swa_num_attention_heads);
        let score = bytes(mul(mul(add(capacity, 1)?, heads)?, 8)?, 4)?;
        let repeated_kv = bytes(mul(add(capacity, 1)?, q)?, 12)?;
        let relative = bytes(mul(heads, c.rel_extent.max(c.sliding_window_size))?, 12)?;
        let attention_bytes = score
            .checked_add(repeated_kv)
            .and_then(|n| n.checked_add(relative))
            .ok_or("attention workspace byte overflow")?;
        // Output logits include dense projection, dtype conversion/readback,
        // softcap/output ownership and final TokenLogits transfer overlap.
        // Six F32-sized copies (24 bytes/scalar) include the custom kernel
        // F32 output and BF16 rounded output (6 bytes/scalar).
        let logits_bytes = bytes(mul(c.vocab_size, 6)?, 4)?;
        let total_bytes = [
            block_state_bytes,
            projection_bytes,
            routed_expert_bytes,
            attention_bytes,
            logits_bytes,
        ]
        .into_iter()
        .try_fold(0u64, |a, b| {
            a.checked_add(b).ok_or("workspace byte overflow")
        })?;
        Ok(WorkspacePayloadPlan {
            block_state_bytes,
            projection_bytes,
            routed_expert_bytes,
            attention_bytes,
            logits_bytes,
            total_bytes,
        })
    }
    pub fn workspace_bound(&self) -> crate::Result<u64> {
        Ok(self
            .workspace_payload_plan(self.text_config.model_max_length)?
            .total_bytes)
    }

    /// Conservative prompt-wide gather/normalization overlap. This is separate
    /// from the per-token decoder workspace until sequence layers are added.
    pub fn sequence_embedding_workspace_bound(&self, tokens: usize) -> crate::Result<u64> {
        self.validate()?;
        if tokens == 0 || tokens > self.text_config.model_max_length {
            return Err("invalid embedding sequence capacity".into());
        }
        let hidden = self.text_config.hidden_size;
        // BF16 gather/output and F32 cast/square/normalization/weight product,
        // plus reduction vectors, index metadata and the F32 norm weight.
        let matrices = bytes(mul(tokens, hidden)?, 32)?;
        let vectors = bytes(tokens, 32)?;
        let norm_weight = bytes(hidden, 4)?;
        matrices
            .checked_add(vectors)
            .and_then(|value| value.checked_add(norm_weight))
            .ok_or_else(|| "sequence embedding workspace overflow".into())
    }

    /// Estimate sequence workspace, including selected expert banks for every
    /// token of the active application and retained block-state payloads.
    /// Assumes MLX releases dead application intermediates during evaluation;
    /// transactional cache state is reserved separately by [`Self::cache_bound`].
    /// This is logical payload admission, not a universal native allocator bound.
    pub fn sequence_workspace_payload_plan(
        &self,
        capacity: usize,
        tokens: usize,
    ) -> crate::Result<SequenceWorkspacePayloadPlan> {
        self.sequence_plan(capacity, tokens, false)
    }

    /// Workspace for the streamed loader. It evaluates at most one batch of
    /// routed weight matrices at a time, retaining all token activations.
    pub fn streamed_workspace_payload_plan(
        &self,
        capacity: usize,
        tokens: usize,
    ) -> crate::Result<SequenceWorkspacePayloadPlan> {
        self.sequence_plan(capacity, tokens, true)
    }

    fn sequence_plan(
        &self,
        capacity: usize,
        tokens: usize,
        streamed: bool,
    ) -> crate::Result<SequenceWorkspacePayloadPlan> {
        let one = self.workspace_payload_plan(capacity)?;
        if tokens == 0 || tokens > capacity {
            return Err("invalid decoder sequence capacity".into());
        }
        let c = &self.text_config;
        let token_count = u64::try_from(tokens)?;
        let per_token = |value: u64| -> crate::Result<u64> {
            value
                .checked_mul(token_count)
                .ok_or_else(|| "sequence retained application payload overflow".into())
        };
        let embedding_bytes = self.sequence_embedding_workspace_bound(tokens)?;
        let block_state_bytes = per_token(one.block_state_bytes)?;
        // Four possible message gates each retain two normalized hidden rows,
        // concatenation/casts, low-rank projection, two gate projections and
        // residual products. Gate rank is independent of hidden size in valid
        // metadata, so charge it explicitly instead of assuming rank<=hidden.
        let message_gate = bytes(c.hidden_size, 128)?
            .checked_add(bytes(c.loop_config.gate_rank, 16)?)
            .and_then(|value| value.checked_mul(4))
            .ok_or("sequence message gate payload overflow")?;
        let projection_bytes = per_token(
            one.projection_bytes
                .checked_add(message_gate)
                .ok_or("sequence projection payload overflow")?,
        )?;
        // The scalar plan includes simultaneously selected up/down packed data,
        // block scales, F32 decoding, epilogue and cast/contiguous copies.
        // Rust drops per-layer intermediate Array handles when each layer returns,
        // so MLX's topological evaluator reclaims dead layer intermediates before
        // the next application's buffers are allocated (1x application peak, not 48x).
        let router_intermediates = bytes(c.n_routed_experts, 16 * size_of::<f32>())?;
        // Only the weight decode buffers and quantizer tables have a
        // bounded lifetime. Outputs, routing, permutations and activations
        // remain proportional to the entire prompt chunk.
        let routes = mul(tokens, c.num_experts_per_tok)?;
        let active = if streamed {
            routes.min(STREAMED_ROUTES)
        } else {
            routes
        };
        let weights = bytes(mul(mul(c.hidden_size, c.intermediate_size)?, 3)?, 14)?;
        let retained = one
            .routed_expert_bytes
            .checked_sub(
                weights
                    .checked_mul(u64::try_from(c.num_experts_per_tok)?)
                    .ok_or("expert matrix overflow")?,
            )
            .and_then(|n| n.checked_add(router_intermediates))
            .ok_or("sequence router payload overflow")?;
        let reorder = if streamed {
            bytes(
                mul(routes, add(c.hidden_size, mul(c.intermediate_size, 2)?)?)?,
                16,
            )?
        } else {
            0
        };
        let routed_expert_bytes = weights
            .checked_mul(u64::try_from(active)?)
            .and_then(|n| n.checked_add(reorder))
            .and_then(|n| n.checked_add(per_token(retained).ok()?))
            .ok_or("sequence routed expert workspace overflow")?;
        let activation_elements = mul(active, add(c.hidden_size, c.intermediate_size)?)?;
        // ops/quantization.rs::nearest explicitly broadcasts subtract and abs
        // against an E4M3 table (<=256 entries). Allow four F32 table-sized
        // arrays per activation scalar for the active application: 4*256*4=4096 bytes.
        let quantizer_bytes = bytes(activation_elements, 4 * 256 * size_of::<f32>())?;
        let heads = c.num_attention_heads.max(c.swa_num_attention_heads);
        let q = mul(c.num_attention_heads, c.head_dim)?
            .max(mul(c.swa_num_attention_heads, c.swa_head_dim)?);
        let kv = mul(c.num_key_value_heads, c.head_dim)?
            .max(mul(c.swa_num_key_value_heads, c.swa_head_dim)?);
        // A local chunk may need an existing full window plus every new row
        // before publishing the bounded ring. Global chronology is <=capacity;
        // the larger capacity+tokens upper bound covers both without relying
        // on a backend-specific view, reuse or cache-donation behavior.
        let key_rows = add(add(capacity, tokens)?, 1)?;
        let query_keys = mul(tokens, key_rows)?;
        let scores = bytes(mul(mul(query_keys, heads)?, 8)?, 4)?;
        let repeated_kv = bytes(mul(key_rows, q)?, 12)?;
        let relative = bytes(
            mul(mul(tokens, heads)?, c.rel_extent.max(c.sliding_window_size))?,
            12,
        )?;
        // Causal/window/range masks and gather metadata are native arrays too.
        let masks = bytes(query_keys, 16)?;
        let attention_bytes = [scores, repeated_kv, relative, masks]
            .into_iter()
            .try_fold(0u64, |a, value| {
                a.checked_add(value)
                    .ok_or("sequence attention payload overflow")
            })?;
        let conv_channels = add(mul(kv, 2)?, mul(c.hidden_size, 2)?)?;
        let context_elements = mul(add(tokens, c.sconv_kernel_size - 1)?, conv_channels)?;
        let window_elements = mul(mul(tokens, c.sconv_kernel_size)?, conv_channels)?;
        // F32 contexts, stacked windows, dynamic taps, residual products and
        // outputs; 16 F32-sized window copies also cover dynamic projection
        // rows, head broadcasts, reversal indices and reduced outputs.
        let convolution_bytes = bytes(context_elements, 16)?
            .checked_add(bytes(window_elements, 64)?)
            .ok_or("sequence convolution payload overflow")?;
        // Public callers may request every sequence position, not just the
        // final prompt row. The final vocabulary projection runs once.
        let logits_bytes = one
            .logits_bytes
            .checked_mul(u64::try_from(tokens)?)
            .ok_or("sequence logits payload overflow")?;
        let total_bytes = [
            embedding_bytes,
            block_state_bytes,
            projection_bytes,
            routed_expert_bytes,
            quantizer_bytes,
            attention_bytes,
            convolution_bytes,
            logits_bytes,
        ]
        .into_iter()
        .try_fold(0u64, |a, value| {
            a.checked_add(value)
                .ok_or("sequence workspace payload overflow")
        })?;
        Ok(SequenceWorkspacePayloadPlan {
            embedding_bytes,
            block_state_bytes,
            projection_bytes,
            routed_expert_bytes,
            quantizer_bytes,
            attention_bytes,
            convolution_bytes,
            logits_bytes,
            total_bytes,
        })
    }

    /// Physical layers share weights across passes, but never cache state.
    /// Call validate() before using manually constructed configuration values.
    pub fn execution_layers(&self) -> Vec<usize> {
        let c = &self.text_config;
        let l = &c.loop_config;
        (0..l.core_start)
            .chain((0..l.num_passes).flat_map(|_| l.core_start..l.core_end))
            .chain(l.core_end..c.num_hidden_layers)
            .collect()
    }
}

/// Maximum expert rows materialized before a synchronous projection.
pub(crate) const STREAMED_ROUTES: usize = 8;
