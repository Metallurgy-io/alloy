//! Tensor-native, incremental Inkling 2 Loop decoder.
//!
//! Explicit original-quantized MLX execution and the preserved Transformers
//! BF16-dequantized diagnostic contract are distinct model modes. Selecting
//! original mode does not establish production qualification. Every loop
//! application owns separate state.
use crate::{
    Result,
    checkpoint::Checkpoint,
    config::Config,
    native::{self, TensorOps},
};
use mlx_ffi::{Array, DType, Stream, bindings as sys};
use std::{
    collections::BTreeMap,
    path::Path,
    rc::Rc,
    sync::atomic::{AtomicU64, Ordering},
};

mod attention_product;
mod sequence_attention;
mod sequence_decoder;
#[cfg(test)]
mod sequence_validation;

type LayerTrace = Vec<(usize, Vec<f32>)>;
type ComponentTrace = BTreeMap<String, Vec<serde_json::Value>>;
type SelectedComponents = Option<(String, ComponentTrace)>;

/// Numerical behavior explicitly selected for an Inkling model instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NumericalContract {
    /// Original activation/weight quantization and native MLX arithmetic.
    OriginalQuantized,
    /// Preserved Transformers BF16-dequantized diagnostic comparison path.
    DiagnosticBf16,
}

struct Nvfp4Outer {
    amax: Array,
    denominator: Array,
}

enum Bank {
    Paged {
        file: Rc<std::cell::RefCell<Checkpoint>>,
        prefix: String,
        outer: Option<Nvfp4Outer>,
    },
    Dense(Array),
    Packed {
        weight: Array,
        scales: Array,
        global: Option<Array>,
        outer: Option<Nvfp4Outer>,
        nvfp4: bool,
    },
}
struct ExpertPair {
    up: Bank,
    down: Bank,
    interleaved: bool,
}
#[derive(Clone, Default)]
struct LayerCache {
    kv_capacity: usize,
    keys: Option<Array>,
    values: Option<Array>,
    conv: [Option<Array>; 4],
}

/// An owned native cache; foreign-model handles are rejected before execution.
pub struct Cache {
    owner: u64,
    len: usize,
    capacity: usize,
    layers: Vec<LayerCache>,
}
impl Cache {
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn capacity(&self) -> usize {
        self.capacity
    }
    pub fn reset(&mut self) {
        self.len = 0;
        self.layers.iter_mut().for_each(|l| {
            *l = LayerCache {
                kv_capacity: l.kv_capacity,
                ..LayerCache::default()
            }
        });
    }
    pub fn buffer_bytes(&self) -> Result<u64> {
        let arrays: Vec<_> = self
            .layers
            .iter()
            .flat_map(|l| {
                l.keys
                    .iter()
                    .chain(l.values.iter())
                    .chain(l.conv.iter().flatten())
            })
            .collect();
        evaluated_buffer_bytes(&arrays)
    }
}

/// Worker-local native model. All projections, routing, residual attention,
/// convolutions and KV tensors stay on the selected MLX stream.
pub struct Model {
    config: Config,
    weights: BTreeMap<String, Array>,
    experts: Vec<ExpertPair>,
    owner: u64,
    trace: std::cell::RefCell<Option<LayerTrace>>,
    components: std::cell::RefCell<SelectedComponents>,
    contract: NumericalContract,
    context: Option<Rc<mlx_ffi::execution::ExecutionContext>>,
}
impl Model {
    /// Actual numerical mode; storage format alone does not establish it.
    pub fn numerical_contract(&self) -> NumericalContract {
        self.contract
    }

    fn operations<'a>(&self, stream: &'a Stream) -> TensorOps<'a> {
        TensorOps(stream, self.contract)
    }

    /// Load original packed weights with one caller-owned shared MLX context.
    /// No device selection or process-default changes occur in this family.
    /// The unembedding weight is explicitly retained in F32 to implement its
    /// original F32 forward-output override without per-token BF16 rounding.
    pub fn load_original_with_cancel(
        directory: &Path,
        context: Rc<mlx_ffi::execution::ExecutionContext>,
        cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<Self> {
        Self::original(directory, context, cancelled, false)
    }
    pub fn load_streamed(
        directory: &Path,
        context: Rc<mlx_ffi::execution::ExecutionContext>,
        cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<Self> {
        Self::original(directory, context, cancelled, true)
    }
    fn original(
        directory: &Path,
        context: Rc<mlx_ffi::execution::ExecutionContext>,
        cancelled: &mut dyn FnMut() -> bool,
        paged: bool,
    ) -> Result<Self> {
        let mut model = Self::load_impl(directory, context.stream(), cancelled, paged)?;
        for pair in &model.experts {
            for bank in [&pair.up, &pair.down] {
                match bank {
                    Bank::Paged { .. } if paged => {}
                    Bank::Packed { nvfp4: false, .. } | Bank::Packed { nvfp4: true, outer: Some(_), .. } => {}
                    _ => return Err("original quantized mode requires packed experts and explicit NVFP4 outer metadata".into()),
                }
            }
        }
        let head = native::cast(model.w("lm_head.weight")?, DType::Float32, context.stream())?;
        head.eval()?;
        check_cancel(cancelled)?;
        model.weights.insert("lm_head.weight".into(), head);
        model.contract = NumericalContract::OriginalQuantized;
        model.context = Some(context);
        Ok(model)
    }
    pub fn config(&self) -> &Config {
        &self.config
    }
    /// Load the preserved BF16 diagnostic contract for explicit comparisons.
    pub fn load(directory: &Path, s: &Stream) -> Result<Self> {
        Self::load_with_cancel(directory, s, &mut || false)
    }
    /// Cancellable preserved BF16 diagnostic loader. Normal original-quantized
    /// consumers use `load_original_with_cancel` with their shared context.
    pub fn load_with_cancel(
        directory: &Path,
        s: &Stream,
        cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<Self> {
        Self::load_impl(directory, s, cancelled, false)
    }
    fn load_impl(
        directory: &Path,
        s: &Stream,
        cancelled: &mut dyn FnMut() -> bool,
        paged: bool,
    ) -> Result<Self> {
        check_cancel(cancelled)?;
        let config = Config::from_json(&std::fs::read(directory.join("config.json"))?)?;
        let mut cp = Checkpoint::open(&directory.join("model-00001-of-00001.safetensors"))?;
        cp.validate_model(&config)?;
        let names: Vec<String> = cp
            .names()
            .filter(|n| n.starts_with("model.llm.") && !n.contains(".mlp.experts."))
            .map(str::to_owned)
            .collect();
        let mut weights = BTreeMap::new();
        for name in names {
            check_cancel(cancelled)?;
            let mut a = native::tensor_with_cancel(&mut cp, &name, s, cancelled)?;
            let target = original_name(&name);
            if target.contains(".mlp.gate.weight")
                || target.contains("post_attention_convolution")
                || target.contains("post_mlp_convolution")
                || target.contains("sconv.conv1d")
                || target.contains("forget_gate_proj")
                || target.contains("message_gate_proj")
            {
                a = native::cast(&a, DType::Float32, s)?;
            }
            a.eval()?;
            weights.insert(target, a);
        }
        let op = TensorOps::diagnostic(s);
        let c = &config.text_config;
        let count = c.loop_config.core_end - c.loop_config.core_start;
        let q = weights
            .remove("model.middle_cycle_cross_pass_queries")
            .ok_or("missing loop message queries")?;
        let kv = weights
            .remove("model.middle_cycle_cross_pass_kv_queries")
            .ok_or("missing loop KV queries")?;
        let q = op.reshape(&q, &[count, 2, c.hidden_size])?;
        let kv = op.reshape(&kv, &[count, 2, c.hidden_size])?;
        let q0 = op.slice(
            &q,
            &[0, 0, 0],
            &[count as i32, 1, c.hidden_size as i32],
            &[1, 1, 1],
        )?;
        let q1 = op.slice(
            &q,
            &[0, 1, 0],
            &[count as i32, 2, c.hidden_size as i32],
            &[1, 1, 1],
        )?;
        check_cancel(cancelled)?;
        let merged_queries = op.concat(&[q0, kv, q1], 1)?;
        merged_queries.eval()?;
        check_cancel(cancelled)?;
        weights.insert("model.message_input.query".into(), merged_queries);
        let cp = Rc::new(std::cell::RefCell::new(cp));
        let mut bank = |p: &str| -> Result<Bank> {
            check_cancel(cancelled)?;
            if !paged {
                return load_bank(&mut cp.borrow_mut(), p, s, cancelled);
            }
            let nvfp4 = cp.borrow().info(&format!("{p}_weight"))?.dtype == "U8";
            let outer = if nvfp4 {
                Some(load_outer(
                    &mut cp.borrow_mut(),
                    p,
                    s,
                    cancelled,
                    c.n_routed_experts,
                )?)
            } else {
                None
            };
            Ok(Bank::Paged {
                file: Rc::clone(&cp),
                prefix: p.to_owned(),
                outer,
            })
        };
        let mut experts = Vec::with_capacity(c.num_hidden_layers);
        for i in 0..c.num_hidden_layers {
            let p = format!("model.llm.layers.{i}.mlp.experts");
            experts.push(ExpertPair {
                up: bank(&format!("{p}.w13"))?,
                down: bank(&format!("{p}.w2"))?,
                interleaved: true,
            });
        }
        Self::finish(config, weights, experts, s)
    }

    /// Load an independently generated dense HF fixture. This path retains
    /// canonical HF tensor names and is never selected for production assets.
    #[doc(hidden)]
    pub fn from_reference_checkpoint(config: Config, path: &Path, s: &Stream) -> Result<Self> {
        config.validate()?;
        let mut cp = Checkpoint::open(path)?;
        let names: Vec<String> = cp.names().map(str::to_owned).collect();
        let mut weights = BTreeMap::new();
        for n in names {
            let a = native::tensor(&mut cp, &n, s)?;
            a.eval()?;
            weights.insert(n, a);
        }
        let mut experts = Vec::new();
        for i in 0..config.text_config.num_hidden_layers {
            let p = format!("model.layers.{i}.mlp.experts");
            let up = weights
                .remove(&format!("{p}.gate_up_proj"))
                .ok_or("missing dense expert input")?;
            let down = weights
                .remove(&format!("{p}.down_proj"))
                .ok_or("missing dense expert output")?;
            experts.push(ExpertPair {
                up: Bank::Dense(up),
                down: Bank::Dense(down),
                interleaved: false,
            });
        }
        Self::finish(config, weights, experts, s)
    }
    fn finish(
        config: Config,
        weights: BTreeMap<String, Array>,
        experts: Vec<ExpertPair>,
        s: &Stream,
    ) -> Result<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let owner = NEXT
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
            .map_err(|_| "model instance identity exhausted")?;
        let model = Self {
            config,
            weights,
            experts,
            owner,
            trace: std::cell::RefCell::new(None),
            components: std::cell::RefCell::new(None),
            contract: NumericalContract::DiagnosticBf16,
            context: None,
        };
        model.validate_weights()?;
        s.synchronize()?;
        Ok(model)
    }
    fn w(&self, name: &str) -> Result<&Array> {
        self.weights
            .get(name)
            .ok_or_else(|| format!("missing Inkling parameter {name}").into())
    }
    fn expect(&self, name: &str, shape: &[usize]) -> Result<()> {
        let a = self.w(name)?;
        if a.shape() != shape || !matches!(a.dtype(), DType::Float32 | DType::BFloat16) {
            return Err(format!("{name}: wrong shape or dtype").into());
        }
        Ok(())
    }
    fn validate_weights(&self) -> Result<()> {
        let c = &self.config.text_config;
        let h = c.hidden_size;
        self.expect("model.embed_tokens.weight", &[c.vocab_size, h])?;
        self.expect("lm_head.weight", &[c.vocab_size, h])?;
        for n in [
            "model.embed_tokens.embed_norm.weight",
            "model.norm.weight",
            "model.final_input.query",
        ] {
            self.expect(n, &[h])?;
        }
        self.expect(
            "model.message_input.query",
            &[c.loop_config.core_end - c.loop_config.core_start, 4, h],
        )?;
        if self.experts.len() != c.num_hidden_layers {
            return Err("expert/layer count mismatch".into());
        }
        for i in 0..c.num_hidden_layers {
            let p = format!("model.layers.{i}");
            let a = format!("{p}.self_attn");
            let local = c.local_layer_ids.contains(&i);
            let (heads, kv, dim, extent) = if local {
                (
                    c.swa_num_attention_heads,
                    c.swa_num_key_value_heads,
                    c.swa_head_dim,
                    c.sliding_window_size,
                )
            } else {
                (
                    c.num_attention_heads,
                    c.num_key_value_heads,
                    c.head_dim,
                    c.rel_extent,
                )
            };
            for (n, shape) in [
                ("q_proj.linear.weight", vec![heads * dim, h]),
                ("k_proj.linear.weight", vec![kv * dim, h]),
                ("v_proj.linear.weight", vec![kv * dim, h]),
                ("o_proj.linear.weight", vec![h, heads * dim]),
                ("o_proj.gate_proj.weight", vec![heads * dim, h]),
                ("sink_proj.weight", vec![heads, h]),
                ("q_proj.norm.scale", vec![heads, dim]),
                ("relative_position_bias.norm.scale", vec![heads, c.d_rel]),
                (
                    "relative_position_bias.linear.weight",
                    vec![heads * c.d_rel, h],
                ),
                ("relative_position_bias.proj", vec![c.d_rel, extent]),
            ] {
                self.expect(&format!("{a}.{n}"), &shape)?;
            }
            if i > 0 {
                self.expect(
                    &format!("{p}.attention_input.query"),
                    &if local { vec![h] } else { vec![3, h] },
                )?;
            }
            for n in if local {
                &["input_layernorm.weight", "post_attention_layernorm.weight"][..]
            } else {
                &[
                    "q_input_layernorm.weight",
                    "k_input_layernorm.weight",
                    "v_input_layernorm.weight",
                    "post_attention_layernorm.weight",
                ][..]
            } {
                self.expect(&format!("{p}.{n}"), &[h])?;
            }
            self.expect(&format!("{p}.mlp_input.query"), &[h])?;
            self.expect(&format!("{p}.mlp.gate.weight"), &[c.n_routed_experts, h])?;
            self.expect(
                &format!("{p}.mlp.gate.e_score_correction_bias"),
                &[c.n_routed_experts],
            )?;
            for n in ["post_attention_convolution", "post_mlp_convolution"] {
                self.expect(
                    &format!("{p}.{n}.conv1d.weight"),
                    &[h, 1, c.sconv_kernel_size],
                )?;
            }
            for n in ["k_proj", "v_proj"] {
                if local {
                    self.expect(
                        &format!("{a}.{n}.sconv.conv1d.weight"),
                        &[kv * dim, 1, c.sconv_kernel_size],
                    )?;
                } else {
                    self.expect(
                        &format!("{a}.{n}.sconv.static_weight"),
                        &[c.sconv_kernel_size, kv * dim],
                    )?;
                    self.expect(
                        &format!("{a}.{n}.sconv.weight_proj.weight"),
                        &[kv * c.sconv_kernel_size, h],
                    )?;
                }
            }
            if (c.loop_config.core_start..c.loop_config.core_end).contains(&i) {
                for gate in ["q", "k", "v", "mlp"] {
                    self.expect(
                        &format!("{p}.{gate}_message_gate.down_proj.weight"),
                        &[c.loop_config.gate_rank, 2 * h],
                    )?;
                    for n in ["forget_gate_proj", "message_gate_proj"] {
                        self.expect(
                            &format!("{p}.{gate}_message_gate.{n}.weight"),
                            &[h, c.loop_config.gate_rank],
                        )?;
                    }
                }
            }
            self.experts[i]
                .up
                .validate(c.n_routed_experts, 2 * c.intermediate_size, h)?;
            self.experts[i]
                .down
                .validate(c.n_routed_experts, h, c.intermediate_size)?;
        }
        Ok(())
    }
    pub fn weight_buffer_bytes(&self) -> Result<u64> {
        let mut arrays: Vec<&Array> = self.weights.values().collect();
        for e in &self.experts {
            e.up.arrays(&mut arrays);
            e.down.arrays(&mut arrays);
        }
        evaluated_buffer_bytes(&arrays)
    }
    pub fn new_cache(&self, capacity: usize) -> Result<Cache> {
        if capacity == 0 || capacity > self.config.text_config.model_max_length {
            return Err("invalid Inkling cache capacity".into());
        }
        Ok(Cache {
            owner: self.owner,
            len: 0,
            capacity,
            layers: self
                .config
                .execution_layers()
                .into_iter()
                .map(|i| LayerCache {
                    kv_capacity: if self.config.text_config.local_layer_ids.contains(&i) {
                        capacity.min(self.config.text_config.sliding_window_size)
                    } else {
                        capacity
                    },
                    ..LayerCache::default()
                })
                .collect(),
        })
    }
    /// Normalized token embedding; vision replaces these values at validated
    /// image placeholder positions before entering the same decoder.
    pub fn embedding(&self, token: u32, s: &Stream) -> Result<Array> {
        let c = &self.config.text_config;
        if token as usize >= c.unpadded_vocab_size {
            return Err("token outside vocabulary".into());
        }
        let op = self.operations(s);
        op.bf16(&op.norm(
            &op.row(self.w("model.embed_tokens.weight")?, token as usize)?,
            Some(self.w("model.embed_tokens.embed_norm.weight")?),
            c.rms_norm_eps,
        )?)
    }

    /// Gather and normalize a prompt sequence as one native `[tokens,H]` array.
    pub fn embedding_sequence(&self, tokens: &[u32], s: &Stream) -> Result<Array> {
        let c = &self.config.text_config;
        if tokens.is_empty()
            || tokens
                .iter()
                .any(|&token| token as usize >= c.unpadded_vocab_size)
        {
            return Err("empty or out-of-vocabulary Inkling embedding sequence".into());
        }
        let weight = self.w("model.embed_tokens.weight")?;
        // Stored vocabulary may include padding rows. The range proof uses
        // the stored axis; request IDs remain bounded by unpadded vocabulary.
        let indices = mlx_ffi::ops::indexing::Indices::from_u32_slice(tokens, weight.shape()[0])?;
        let rows = mlx_ffi::ops::indexing::take(weight, &indices, Some(0), s)?;
        let op = self.operations(s);
        op.bf16(&op.norm(
            &rows,
            Some(self.w("model.embed_tokens.embed_norm.weight")?),
            c.rms_norm_eps,
        )?)
    }
    pub fn step(&self, token: u32, cache: &mut Cache, s: &Stream) -> Result<Vec<f32>> {
        self.step_with_cancel(token, cache, s, &mut || false)
    }
    /// Explicit diagnostic boundary, used only by independently pinned numerical
    /// fixtures. Normal execution never reads intermediate activations back.
    #[doc(hidden)]
    pub fn step_traced(
        &self,
        token: u32,
        cache: &mut Cache,
        s: &Stream,
    ) -> Result<(Vec<f32>, LayerTrace)> {
        *self.trace.borrow_mut() = Some(Vec::new());
        let result = self.step(token, cache, s);
        let trace = self.trace.borrow_mut().take().unwrap_or_default();
        Ok((result?, trace))
    }
    /// Explicit selected-layer diagnostic; normal generation retains native arrays.
    #[doc(hidden)]
    pub fn step_component_traced(
        &self,
        token: u32,
        cache: &mut Cache,
        s: &Stream,
        layer: usize,
    ) -> Result<(Vec<f32>, LayerTrace, ComponentTrace)> {
        if layer >= self.config.text_config.num_hidden_layers {
            return Err("invalid diagnostic layer".into());
        }
        *self.components.borrow_mut() = Some((format!("model.layers.{layer}."), BTreeMap::new()));
        let result = self.step_traced(token, cache, s);
        let components = self
            .components
            .borrow_mut()
            .take()
            .map(|(_, values)| values)
            .unwrap_or_default();
        let (logits, layers) = result?;
        Ok((logits, layers, components))
    }
    fn component(&self, name: &str, a: &Array, op: &TensorOps<'_>) -> Result<()> {
        let mut state = self.components.borrow_mut();
        if let Some((prefix, values)) = state.as_mut()
            && (name.starts_with(prefix.as_str()) || name.starts_with("model.embed_tokens"))
        {
            if a.size() > 1_000_000 {
                return Err("diagnostic tensor exceeds one million values".into());
            }
            values.entry(name.into()).or_default().push(serde_json::json!({"shape":a.shape(),"dtype":format!("{:?}",a.dtype()),"values":mlx_ffi::ops::to_vec_f32(&op.f32(a)?,op.0)?}));
        }
        Ok(())
    }
    pub fn step_with_cancel(
        &self,
        token: u32,
        cache: &mut Cache,
        s: &Stream,
        cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<Vec<f32>> {
        check_cancel(cancelled)?;
        let x = self.embedding(token, s)?;
        self.component("model.embed_tokens", &x, &self.operations(s))?;
        self.step_embedded_with_cancel(&x, cache, s, cancelled)
    }

    /// Execute one token while retaining final vocabulary logits as an owned
    /// MLX array. Numerical mode is unchanged; this is not a claim that the
    /// preserved BF16 diagnostic expert path implements original quantization.
    pub fn step_array_with_cancel(
        &self,
        token: u32,
        cache: &mut Cache,
        s: &Stream,
        cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<Array> {
        check_cancel(cancelled)?;
        let input = self.embedding(token, s)?;
        self.component("model.embed_tokens", &input, &self.operations(s))?;
        self.step_embedded_array_with_cancel(&input, cache, s, cancelled)
    }

    /// Advance a bounded prompt chunk and project only its final position.
    /// Original mode uses sequence arrays through every application; explicit
    /// diagnostic mode retains its incremental arithmetic. Cache publication
    /// is atomic for validation, numerical failure and cancellation.
    pub fn prefill_array_with_cancel(
        &self,
        tokens: &[u32],
        cache: &mut Cache,
        s: &Stream,
        cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<Array> {
        if cache.owner != self.owner
            || tokens.is_empty()
            || tokens.len() > cache.capacity.saturating_sub(cache.len)
            || tokens
                .iter()
                .any(|&token| token as usize >= self.config.text_config.unpadded_vocab_size)
        {
            return Err("invalid Inkling prompt chunk or foreign/full cache".into());
        }
        check_cancel(cancelled)?;
        if self.contract == NumericalContract::OriginalQuantized {
            let mut staged = Cache {
                owner: cache.owner,
                len: cache.len,
                capacity: cache.capacity,
                layers: cache.layers.clone(),
            };
            let output = self.sequence_array_with_cancel(
                tokens,
                &mut staged,
                s,
                cancelled,
                &[tokens.len() - 1],
            )?;
            let output = self
                .operations(s)
                .reshape(&output, &[self.config.text_config.unpadded_vocab_size])?;
            check_cancel(cancelled)?;
            cache.layers = staged.layers;
            cache.len = staged.len;
            return Ok(output);
        }
        let mut staged_cache = Cache {
            owner: cache.owner,
            len: cache.len,
            capacity: cache.capacity,
            layers: cache.layers.clone(),
        };
        let mut output = None;
        for (position, &token) in tokens.iter().enumerate() {
            check_cancel(cancelled)?;
            let input = self.embedding(token, s)?;
            self.component("model.embed_tokens", &input, &self.operations(s))?;
            let project = position + 1 == tokens.len();
            let (result, layers) =
                self.stage_embedded_step(&input, &staged_cache, s, cancelled, project)?;
            staged_cache.layers = layers;
            staged_cache.len += 1;
            if project {
                output = Some(result);
            }
        }
        check_cancel(cancelled)?;
        let output = output.ok_or("missing final Inkling prompt logits")?;
        cache.layers = staged_cache.layers;
        cache.len = staged_cache.len;
        Ok(output)
    }

    /// Native vocabulary output for a supplied text or vision embedding.
    /// Only a reduced finite-value flag is observed before cache publication.
    pub fn step_embedded_array_with_cancel(
        &self,
        input: &Array,
        cache: &mut Cache,
        s: &Stream,
        cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<Array> {
        let (result, staged) = self.stage_embedded_step(input, cache, s, cancelled, true)?;
        check_cancel(cancelled)?;
        cache.layers = staged;
        cache.len += 1;
        Ok(result)
    }

    pub fn step_embedded_with_cancel(
        &self,
        input: &Array,
        cache: &mut Cache,
        s: &Stream,
        cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<Vec<f32>> {
        let (result, staged) = self.stage_embedded_step(input, cache, s, cancelled, true)?;
        // Explicit legacy/diagnostic host materialization. Publish cache only
        // after the requested copy and cancellation check both succeed.
        let values = mlx_ffi::ops::to_vec_f32(&result, s)?;
        check_cancel(cancelled)?;
        cache.layers = staged;
        cache.len += 1;
        Ok(values)
    }

    fn stage_embedded_step(
        &self,
        input: &Array,
        cache: &Cache,
        s: &Stream,
        cancelled: &mut dyn FnMut() -> bool,
        project_logits: bool,
    ) -> Result<(Array, Vec<LayerCache>)> {
        if cache.owner != self.owner || cache.len >= cache.capacity {
            return Err("foreign or full Inkling cache".into());
        }
        if input.shape() != [self.config.text_config.hidden_size]
            || !matches!(input.dtype(), DType::BFloat16 | DType::Float32)
        {
            return Err("invalid decoder embedding shape/dtype".into());
        }
        check_cancel(cancelled)?;
        let mut staged = cache.layers.clone();
        let result =
            self.step_native(input, &mut staged, cache.len, s, cancelled, project_logits)?;
        let finite = mlx_ffi::ops::native::Reduction::All.apply(
            &mlx_ffi::ops::native::Unary::Isfinite.apply(&result, s)?,
            None,
            false,
            s,
        )?;
        if let Some(context) = &self.context {
            // Publish one evaluated output/state tree per token. The guard
            // retains every cache root and drains scheduled work even when
            // cancellation arrives immediately after asynchronous admission.
            let mut roots = vec![result.clone(), finite.clone()];
            roots.extend(staged.iter().flat_map(|layer| {
                layer
                    .keys
                    .iter()
                    .chain(layer.values.iter())
                    .chain(layer.conv.iter().flatten())
                    .cloned()
            }));
            let pending = context.evaluate_async(&roots)?;
            let cancellation = check_cancel(cancelled);
            pending.wait()?;
            cancellation?;
        } else {
            finite.eval()?;
        }
        if !finite.data_bool()?[0] {
            return Err("non-finite Inkling decoder output".into());
        }
        check_cancel(cancelled)?;
        Ok((result, staged))
    }
    #[allow(clippy::too_many_arguments)]
    fn step_native(
        &self,
        input: &Array,
        layers: &mut [LayerCache],
        position: usize,
        s: &Stream,
        cancelled: &mut dyn FnMut() -> bool,
        project_logits: bool,
    ) -> Result<Array> {
        let c = &self.config.text_config;
        let op = self.operations(s);
        let mut x = op.bf16(input)?;
        let mut blocks = Vec::new();
        let mut slot = 0;
        for i in 0..c.loop_config.core_start {
            x = self.layer(
                i,
                &x,
                &mut blocks,
                None,
                &mut layers[slot],
                position,
                &op,
                cancelled,
            )?;
            slot += 1;
        }
        let pre_x = x.clone();
        let pre_blocks = blocks.clone();
        let n_pre = blocks.len();
        let mut previous_x = x.clone();
        let mut previous_blocks = Vec::new();
        for pass in 0..c.loop_config.num_passes {
            if pass > 0 {
                previous_x = x;
                previous_blocks = blocks[n_pre + 1..].to_vec();
                x = pre_x.clone();
                blocks = pre_blocks.clone();
            }
            for i in c.loop_config.core_start..c.loop_config.core_end {
                let messages = if pass == 0 {
                    None
                } else {
                    let q = self.w("model.message_input.query")?;
                    let j = i - c.loop_config.core_start;
                    let q = op.reshape(
                        &op.slice(
                            q,
                            &[j as i32, 0, 0],
                            &[(j + 1) as i32, 4, c.hidden_size as i32],
                            &[1, 1, 1],
                        )?,
                        &[4, c.hidden_size],
                    )?;
                    Some(retrieve(&q, &previous_blocks, &previous_x, &op)?)
                };
                x = self.layer(
                    i,
                    &x,
                    &mut blocks,
                    messages.as_deref(),
                    &mut layers[slot],
                    position,
                    &op,
                    cancelled,
                )?;
                slot += 1;
            }
        }
        for i in c.loop_config.core_end..c.num_hidden_layers {
            x = self.layer(
                i,
                &x,
                &mut blocks,
                None,
                &mut layers[slot],
                position,
                &op,
                cancelled,
            )?;
            slot += 1;
        }
        if slot != layers.len() {
            return Err("decoder application schedule and cache slots differ".into());
        }
        let x = retrieve(self.w("model.final_input.query")?, &blocks, &x, &op)?.remove(0);
        let x = op.bf16(&op.norm(&x, Some(self.w("model.norm.weight")?), c.rms_norm_eps)?)?;
        if !project_logits {
            return Ok(x);
        }
        let logits = op.f32(&op.linear(&x, self.w("lm_head.weight")?)?)?;
        let logits = op.slice(&logits, &[0], &[c.unpadded_vocab_size as i32], &[1])?;
        op.scale(
            &op.tanh(&op.scale(&logits, c.final_logit_softcapping.recip())?)?,
            c.final_logit_softcapping,
        )
    }
    #[allow(clippy::too_many_arguments)]
    fn layer(
        &self,
        i: usize,
        x: &Array,
        blocks: &mut Vec<Array>,
        messages: Option<&[Array]>,
        cache: &mut LayerCache,
        position: usize,
        op: &TensorOps<'_>,
        cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<Array> {
        check_cancel(cancelled)?;
        let c = &self.config.text_config;
        let p = format!("model.layers.{i}");
        let local = c.local_layer_ids.contains(&i);
        let inputs = if i == 0 {
            vec![x.clone()]
        } else {
            retrieve_impl(
                self.w(&format!("{p}.attention_input.query"))?,
                blocks,
                x,
                op,
                Some((self, &format!("{p}.attention_input"))),
            )?
        };
        for input in &inputs {
            self.component(&format!("{p}.attention_input"), input, op)?;
        }
        let mut q = inputs[0].clone();
        let mut k = inputs[if local { 0 } else { 1 }].clone();
        let mut v = inputs[if local { 0 } else { 2 }].clone();
        if let Some(m) = messages {
            q = self.message_gate(&format!("{p}.q_message_gate"), &q, &m[0], op)?;
            k = self.message_gate(&format!("{p}.k_message_gate"), &k, &m[1], op)?;
            v = self.message_gate(&format!("{p}.v_message_gate"), &v, &m[2], op)?;
        }
        let names = if local {
            ["input_layernorm.weight"; 3]
        } else {
            [
                "q_input_layernorm.weight",
                "k_input_layernorm.weight",
                "v_input_layernorm.weight",
            ]
        };
        q = op.bf16(&op.norm(
            &q,
            Some(self.w(&format!("{p}.{}", names[0]))?),
            c.rms_norm_eps,
        )?)?;
        let k_normalized = op.norm(
            &k,
            Some(self.w(&format!("{p}.{}", names[1]))?),
            c.rms_norm_eps,
        )?;
        self.component(&format!("{p}.k_input_layernorm.raw"), &k_normalized, op)?;
        k = op.bf16(&k_normalized)?;
        let v_normalized = op.norm(
            &v,
            Some(self.w(&format!("{p}.{}", names[2]))?),
            c.rms_norm_eps,
        )?;
        self.component(&format!("{p}.v_input_layernorm.raw"), &v_normalized, op)?;
        v = op.bf16(&v_normalized)?;
        self.component(
            &format!(
                "{p}.{}",
                if local {
                    "input_layernorm"
                } else {
                    "q_input_layernorm"
                }
            ),
            &q,
            op,
        )?;
        if !local {
            self.component(&format!("{p}.k_input_layernorm"), &k, op)?;
            self.component(&format!("{p}.v_input_layernorm"), &v, op)?;
        }
        let a = self.attention(&p, &q, &k, &v, cache, position, local, op)?;
        self.component(&format!("{p}.self_attn"), &a, op)?;
        let a = self.convolution(
            &format!("{p}.post_attention_convolution"),
            &a,
            None,
            &mut cache.conv[2],
            1,
            op,
        )?;
        let boundary = i.is_multiple_of(c.n_layers_per_attn_res_block);
        let residual = if boundary {
            op.f32(&a)?
        } else {
            op.add(&op.f32(x)?, &op.f32(&a)?)?
        };
        let mut mlp_blocks = blocks.clone();
        if boundary {
            mlp_blocks.push(op.f32(x)?);
        }
        let mut mlp = retrieve_impl(
            self.w(&format!("{p}.mlp_input.query"))?,
            &mlp_blocks,
            &residual,
            op,
            Some((self, &format!("{p}.mlp_input"))),
        )?
        .remove(0);
        self.component(&format!("{p}.mlp_input"), &mlp, op)?;
        if let Some(m) = messages {
            mlp = self.message_gate(&format!("{p}.mlp_message_gate"), &mlp, &m[3], op)?;
        }
        mlp = op.bf16(&op.norm(
            &mlp,
            Some(self.w(&format!("{p}.post_attention_layernorm.weight"))?),
            c.rms_norm_eps,
        )?)?;
        self.component(&format!("{p}.post_attention_layernorm"), &mlp, op)?;
        let mlp = self.moe(i, &mlp, op)?;
        self.component(&format!("{p}.mlp"), &mlp, op)?;
        let mlp = self.convolution(
            &format!("{p}.post_mlp_convolution"),
            &mlp,
            None,
            &mut cache.conv[3],
            1,
            op,
        )?;
        let y = op.bf16(&op.add(&residual, &op.f32(&mlp)?)?)?;
        // Original execution observes the output/state tree at the token
        // boundary. Explicit diagnostic mode preserves its historical layer
        // evaluation; tracing below is also an explicit host observation.
        if self.contract == NumericalContract::DiagnosticBf16 {
            y.eval()?;
        }
        check_cancel(cancelled)?;
        if let Some(trace) = self.trace.borrow_mut().as_mut() {
            trace.push((i, mlx_ffi::ops::to_vec_f32(&op.f32(&y)?, op.0)?));
        }
        if boundary {
            blocks.push(op.f32(x)?);
        }
        Ok(y)
    }
    fn message_gate(
        &self,
        p: &str,
        x: &Array,
        message: &Array,
        op: &TensorOps<'_>,
    ) -> Result<Array> {
        self.component(&format!("{p}.input"), x, op)?;
        self.component(&format!("{p}.message"), message, op)?;
        let result = message_gate_impl(
            x,
            message,
            self.w(&format!("{p}.down_proj.weight"))?,
            self.w(&format!("{p}.forget_gate_proj.weight"))?,
            self.w(&format!("{p}.message_gate_proj.weight"))?,
            self.config.text_config.rms_norm_eps,
            op,
        )?;
        self.component(p, &result, op)?;
        Ok(result)
    }

    fn convolution(
        &self,
        p: &str,
        x: &Array,
        source: Option<&Array>,
        history: &mut Option<Array>,
        heads: usize,
        op: &TensorOps<'_>,
    ) -> Result<Array> {
        let kernel = self.config.text_config.sconv_kernel_size;
        if x.ndim() == 2 {
            let width = x.shape()[1];
            let taps = if source.is_some() {
                self.w(&format!("{p}.static_weight"))?.clone()
            } else {
                op.transpose(
                    &op.reshape(self.w(&format!("{p}.conv1d.weight"))?, &[width, kernel])?,
                    &[1, 0],
                )?
            };
            let dynamic = if let Some(source) = source {
                Some((source, self.w(&format!("{p}.weight_proj.weight"))?))
            } else {
                None
            };
            let (output, next) =
                sequence_convolution(x, &taps, dynamic, history.as_ref(), heads, op)?;
            self.component(&format!("{p}.input"), x, op)?;
            self.component(p, &output, op)?;
            *history = Some(next);
            return Ok(output);
        }
        let width = x.size();
        self.component(&format!("{p}.input"), x, op)?;
        let current = op.reshape(&op.f32(x)?, &[1, width])?;
        let past = if let Some(h) = history {
            h.clone()
        } else {
            mlx_ffi::ops::creation::zeros(
                &[(kernel - 1) as i32, width as i32],
                DType::Float32,
                op.0,
            )?
        };
        let context = op.concat(&[past, current], 0)?;
        let mut weight;
        if let Some(source) = source {
            let dynamic =
                op.f32(&op.linear(source, self.w(&format!("{p}.weight_proj.weight"))?)?)?;
            let dynamic = op.reshape(&dynamic, &[heads, kernel])?;
            let dynamic = op.reshape(&op.transpose(&dynamic, &[1, 0])?, &[kernel, heads, 1])?;
            // Broadcast per-head dynamic taps over channels with a native ones tensor.
            let ones = mlx_ffi::ops::creation::ones(
                &[1, 1, (width / heads) as i32],
                DType::Float32,
                op.0,
            )?;
            weight = op.add(
                &op.f32(self.w(&format!("{p}.static_weight"))?)?,
                &op.reshape(&op.mul(&dynamic, &ones)?, &[kernel, width])?,
            )?;
            let reverse = Array::from_u32_slice(
                &(0..kernel as u32).rev().collect::<Vec<_>>(),
                &[kernel as i32],
            )?;
            weight = op.take(&weight, &reverse, 0)?;
        } else {
            weight = op.transpose(
                &op.reshape(
                    &op.f32(self.w(&format!("{p}.conv1d.weight"))?)?,
                    &[width, kernel],
                )?,
                &[1, 0],
            )?;
        }
        let y = op.sum(&op.mul(&context, &weight)?, 0, false)?;
        let divisor = (kernel as f32 * if source.is_some() { 2. } else { 1. } + 1.).sqrt();
        let y = op.bf16(&op.scale(&op.add(&y, &op.f32(x)?)?, divisor.recip())?)?;
        self.component(p, &y, op)?;
        *history = Some(op.slice(&context, &[1, 0], &[kernel as i32, width as i32], &[1, 1])?);
        Ok(y)
    }
    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        p: &str,
        q_input: &Array,
        k_input: &Array,
        v_input: &Array,
        cache: &mut LayerCache,
        position: usize,
        local: bool,
        op: &TensorOps<'_>,
    ) -> Result<Array> {
        if q_input.ndim() == 2 {
            return self
                .attention_sequence(p, q_input, k_input, v_input, cache, position, local, op);
        }
        let c = &self.config.text_config;
        let a = format!("{p}.self_attn");
        let (heads, kv, dim, extent) = if local {
            (
                c.swa_num_attention_heads,
                c.swa_num_key_value_heads,
                c.swa_head_dim,
                c.sliding_window_size,
            )
        } else {
            (
                c.num_attention_heads,
                c.num_key_value_heads,
                c.head_dim,
                c.rel_extent,
            )
        };
        let mut q = op.reshape(
            &op.linear(q_input, self.w(&format!("{a}.q_proj.linear.weight"))?)?,
            &[heads, dim],
        )?;
        self.component(&format!("{a}.q_proj.linear"), &q, op)?;
        q = op.clip(
            &op.mul(
                &op.f32(&q)?,
                &op.f32(self.w(&format!("{a}.q_proj.norm.scale"))?)?,
            )?,
            c.qk_l2_clip_threshold,
        )?;
        self.component(&format!("{a}.q_proj"), &q, op)?;
        let tau = if local {
            1.
        } else {
            1. + c.log_scaling_alpha
                * ((position + 1) as f32 / c.log_scaling_n_floor as f32)
                    .max(1.)
                    .ln()
        };
        if !local {
            q = op.bf16(&op.scale(&op.f32(&q)?, tau)?)?;
        }
        self.component(&format!("{a}.k_proj.linear.input"), k_input, op)?;
        let k = self.convolution(
            &format!("{a}.k_proj.sconv"),
            &op.linear(k_input, self.w(&format!("{a}.k_proj.linear.weight"))?)?,
            if local { None } else { Some(k_input) },
            &mut cache.conv[0],
            kv,
            op,
        )?;
        let k = op.clip(&op.reshape(&k, &[kv, dim])?, c.qk_l2_clip_threshold)?;
        self.component(&format!("{a}.k_proj"), &k, op)?;
        self.component(&format!("{a}.v_proj.linear.input"), v_input, op)?;
        let v = self.convolution(
            &format!("{a}.v_proj.sconv"),
            &op.linear(v_input, self.w(&format!("{a}.v_proj.linear.weight"))?)?,
            if local { None } else { Some(v_input) },
            &mut cache.conv[1],
            kv,
            op,
        )?;
        let v = op.bf16(&op.norm(&op.reshape(&v, &[kv, dim])?, None, c.rms_norm_eps)?)?;
        self.component(&format!("{a}.v_proj"), &v, op)?;
        let (key_storage, keys) =
            bounded_kv_update(cache.keys.as_ref(), &k, cache.kv_capacity, position, op.0)?;
        let (value_storage, values) =
            bounded_kv_update(cache.values.as_ref(), &v, cache.kv_capacity, position, op.0)?;
        let n = keys.shape()[0];
        let groups = Array::from_u32_slice(
            &(0..heads)
                .map(|i| (i / (heads / kv)) as u32)
                .collect::<Vec<_>>(),
            &[heads as i32],
        )?;
        let keys_repeated = op.transpose(&op.take(&keys, &groups, 1)?, &[1, 2, 0])?;
        let mut scores = op.matmul(&op.reshape(&q, &[heads, 1, dim])?, &keys_repeated)?;
        scores = op.bf16(&op.scale(&scores, (dim as f32).sqrt().recip())?)?;
        let mut rel = op.reshape(
            &op.linear(
                q_input,
                self.w(&format!("{a}.relative_position_bias.linear.weight"))?,
            )?,
            &[heads, c.d_rel],
        )?;
        self.component(&format!("{a}.relative_position_bias.linear"), &rel, op)?;
        rel = op.clip(
            &op.mul(
                &op.f32(&rel)?,
                &op.f32(self.w(&format!("{a}.relative_position_bias.norm.scale"))?)?,
            )?,
            c.rel_l2_clip_threshold,
        )?;
        if !local {
            rel = op.bf16(&op.scale(&op.f32(&rel)?, tau)?)?;
        }
        let rel_logits = op.matmul(&rel, self.w(&format!("{a}.relative_position_bias.proj"))?)?;
        let distances: Vec<u32> = (0..n).rev().map(|lag| lag.min(extent - 1) as u32).collect();
        let ids = Array::from_u32_slice(&distances, &[n as i32])?;
        let bias = op.take(&rel_logits, &ids, 1)?;
        let mask = Array::from_f32_slice(
            &(0..n)
                .rev()
                .map(|lag| if lag < extent { 1. } else { 0. })
                .collect::<Vec<_>>(),
            &[1, n as i32],
        )?;
        let bias = op.bf16(&op.mul(&op.f32(&bias)?, &mask)?)?;
        scores = op.add(&scores, &op.reshape(&bias, &[heads, 1, n])?)?;
        self.component(&format!("{a}.scores_after_bias"), &scores, op)?;
        let sinks = op.reshape(
            &op.linear(q_input, self.w(&format!("{a}.sink_proj.weight"))?)?,
            &[heads, 1, 1],
        )?;
        self.component(&format!("{a}.sink_proj"), &sinks, op)?;
        let probs = op.bf16(&op.softmax(&op.f32(&op.concat(&[scores, sinks], 2)?)?, 2)?)?;
        let probs = op.slice(&probs, &[0, 0, 0], &[heads as i32, 1, n as i32], &[1, 1, 1])?;
        self.component(&format!("{a}.probabilities"), &probs, op)?;
        let value = op.transpose(&op.take(&values, &groups, 1)?, &[1, 0, 2])?;
        let content = if op.is_original() {
            attention_product::bf16_attention_product(&probs, &value, op.0)?
        } else {
            op.matmul(&probs, &value)?
        };
        let result = op.reshape(&content, &[heads * dim])?;
        self.component(&format!("{a}.attention_content"), &result, op)?;
        let gate = op.sigmoid(
            &op.f32(&op.linear(q_input, self.w(&format!("{a}.o_proj.gate_proj.weight"))?)?)?,
        )?;
        self.component(&format!("{a}.o_proj.gate"), &gate, op)?;
        let result = op.bf16(&op.mul(&op.f32(&result)?, &gate)?)?;
        cache.keys = Some(key_storage);
        cache.values = Some(value_storage);
        self.component(&format!("{a}.o_proj.input"), &result, op)?;
        let y = op.linear(&result, self.w(&format!("{a}.o_proj.linear.weight"))?)?;
        Ok(y)
    }
    fn moe(&self, i: usize, x: &Array, op: &TensorOps<'_>) -> Result<Array> {
        if self.contract == NumericalContract::OriginalQuantized {
            return self.moe_original(i, x, op);
        }
        let c = &self.config.text_config;
        let p = format!("model.layers.{i}.mlp.gate");
        let router_logits = op.linear(&op.f32(x)?, self.w(&format!("{p}.weight"))?)?;
        self.component(&format!("{p}.logits"), &router_logits, op)?;
        let scores = op.sigmoid(&router_logits)?;
        self.component(&format!("{p}.score_fn"), &scores, op)?;
        let selection = op.add(
            &scores,
            &op.f32(self.w(&format!("{p}.e_score_correction_bias"))?)?,
        )?;
        let k = c.num_experts_per_tok;
        let e = c.n_routed_experts;
        // SAFETY: validated expert count and top-k are positive and in range.
        let partition = native::call(|out| unsafe {
            sys::mlx_argpartition_axis(out, selection.as_raw(), -(k as i32), 0, op.0.as_raw())
        })?;
        let indices = op.slice(&partition, &[(e - k) as i32], &[e as i32], &[1])?;
        self.component(&format!("{p}.indices"), &indices, op)?;
        let weights = op.take(&scores, &indices, 0)?;
        let weights = op.scale(
            &op.div(
                &weights,
                &op.add(&op.sum(&weights, 0, true)?, &op.scalar(1e-20)?)?,
            )?,
            c.route_scale,
        )?;
        self.component(&format!("{p}.weights"), &weights, op)?;
        let banks = &self.experts[i];
        let input = op.reshape(x, &[1, 1, c.hidden_size])?;
        let up = banks.up.project(&input, &indices, op)?;
        let m = c.intermediate_size;
        let up = op.reshape(&up, &[k, 2 * m])?;
        self.component(&format!("model.layers.{i}.mlp.experts.gate_up"), &up, op)?;
        let (gate, up) = if banks.interleaved {
            (
                op.slice(&up, &[0, 0], &[k as i32, (2 * m) as i32], &[1, 2])?,
                op.slice(&up, &[0, 1], &[k as i32, (2 * m) as i32], &[1, 2])?,
            )
        } else {
            (
                op.slice(&up, &[0, 0], &[k as i32, m as i32], &[1, 1])?,
                op.slice(&up, &[0, m as i32], &[k as i32, (2 * m) as i32], &[1, 1])?,
            )
        };
        let gate = op.f32(&gate)?;
        let up = op.f32(&up)?;
        let activation = op.mul(
            &op.mul(
                &op.scale(
                    &op.tanh(&op.scale(&gate, c.mlp_gate_softcap.recip())?)?,
                    c.mlp_gate_softcap,
                )?,
                &op.sigmoid(&gate)?,
            )?,
            &op.scale(
                &op.tanh(&op.scale(&up, c.mlp_up_softcap.recip())?)?,
                c.mlp_up_softcap,
            )?,
        )?;
        let activation = op.reshape(&op.bf16(&activation)?, &[k, 1, m])?;
        self.component(
            &format!("model.layers.{i}.mlp.experts.act_fn"),
            &activation,
            op,
        )?;
        let down = op.reshape(
            &banks.down.project(&activation, &indices, op)?,
            &[k, c.hidden_size],
        )?;
        self.component(
            &format!("model.layers.{i}.mlp.experts.routed_outputs"),
            &down,
            op,
        )?;
        let result = op.sum(
            &op.mul(&op.f32(&down)?, &op.reshape(&weights, &[k, 1])?)?,
            0,
            false,
        )?;
        let result = op.bf16(&result)?;
        Ok(result)
    }

    fn moe_original(&self, i: usize, x: &Array, op: &TensorOps<'_>) -> Result<Array> {
        let context = self
            .context
            .as_ref()
            .ok_or("original numerical mode lacks shared context")?;
        let c = &self.config.text_config;
        let tokens = match x.shape().as_slice() {
            [width] if *width == c.hidden_size => 1,
            [tokens, width] if *tokens > 0 && *width == c.hidden_size => *tokens,
            _ => return Err("original MoE requires nonempty hidden-size token rows".into()),
        };
        let sequence = x.ndim() == 2;
        let k = c.num_experts_per_tok;
        let rows = tokens
            .checked_mul(k)
            .filter(|&n| n <= i32::MAX as usize)
            .ok_or("original MoE token/expert rows overflow")?;
        let gate = format!("model.layers.{i}.mlp.gate");
        let logits = op.linear(&op.f32(x)?, self.w(&format!("{gate}.weight"))?)?;
        let bias = op.f32(self.w(&format!("{gate}.e_score_correction_bias"))?)?;
        let selection = mlx_ffi::ops::routing::sigmoid_topk(
            &logits,
            &bias,
            std::num::NonZeroUsize::new(c.num_experts_per_tok).ok_or("empty expert selection")?,
            c.route_scale,
            context,
        )?;
        self.component(&format!("model.layers.{i}.mlp.original.input"), x, op)?;
        self.component(
            &format!("model.layers.{i}.mlp.original.weights"),
            selection.weights(),
            op,
        )?;
        let indices = selection.indices().reshaped(&[rows as i32], op.0)?;
        let input = op.bf16(&mlx_ffi::ops::broadcast_to(
            &op.reshape(&op.f32(x)?, &[tokens, 1, c.hidden_size])?,
            &[tokens, k, c.hidden_size],
            op.0,
        )?)?;
        let input = op.reshape(&input, &[rows, c.hidden_size])?;
        let banks = &self.experts[i];
        if !banks.interleaved {
            return Err("original experts require interleaved gate/up rows".into());
        }
        let gate_up = banks.up.project_original(&input, &indices, context)?;
        self.component(
            &format!("model.layers.{i}.mlp.original.gate_up"),
            &gate_up,
            op,
        )?;
        let m = c.intermediate_size;
        let gate =
            op.f32(&op.slice(&gate_up, &[0, 0], &[rows as i32, (2 * m) as i32], &[1, 2])?)?;
        let up =
            op.f32(&op.slice(&gate_up, &[0, 1], &[rows as i32, (2 * m) as i32], &[1, 2])?)?;
        let capped_gate = op.scale(
            &op.tanh(&op.div(&gate, &op.scalar(c.mlp_gate_softcap)?)?)?,
            c.mlp_gate_softcap,
        )?;
        let capped_up = op.scale(
            &op.tanh(&op.div(&up, &op.scalar(c.mlp_up_softcap)?)?)?,
            c.mlp_up_softcap,
        )?;
        let activated = op.mul(&op.mul(&capped_gate, &op.sigmoid(&gate)?)?, &capped_up)?;
        // Original routing weights apply before BF16 rounding and down-input
        // quantization. Applying them to the down result changes this model.
        let activated =
            op.bf16(&op.mul(&activated, &op.reshape(selection.weights(), &[rows, 1])?)?)?;
        self.component(
            &format!("model.layers.{i}.mlp.original.activated"),
            &activated,
            op,
        )?;
        let down = banks.down.project_original(&activated, &indices, context)?;
        self.component(&format!("model.layers.{i}.mlp.original.down"), &down, op)?;
        let down = op.reshape(&op.f32(&down)?, &[tokens, k, c.hidden_size])?;
        let result = op.bf16(&op.sum(&down, 1, false)?)?;
        if sequence {
            Ok(result)
        } else {
            op.reshape(&result, &[c.hidden_size])
        }
    }
}

// Feature-axis message mixing supports both vectors and sequence rows.
fn message_gate_impl(
    x: &Array,
    message: &Array,
    down: &Array,
    forget_weight: &Array,
    gain_weight: &Array,
    eps: f32,
    op: &TensorOps<'_>,
) -> Result<Array> {
    if !matches!(x.ndim(), 1 | 2)
        || x.size() == 0
        || x.shape() != message.shape()
        || !eps.is_finite()
        || eps <= 0.
    {
        return Err(
            "message gate requires matching nonempty hidden rows and positive epsilon".into(),
        );
    }
    let input = op.concat(&[op.norm(x, None, eps)?, op.norm(message, None, eps)?], -1)?;
    let projected = op.f32(&op.linear(&input, down)?)?;
    let forget_linear = op.linear(&projected, forget_weight)?;
    let gain_linear = op.linear(&projected, gain_weight)?;
    let forget = op.tanh(&forget_linear)?;
    let gain = op.tanh(&gain_linear)?;
    let y = op.add(
        &op.mul(&op.sub(&op.scalar(1.)?, &forget)?, &op.f32(x)?)?,
        &op.mul(&gain, &op.f32(message)?)?,
    )?;
    Ok(y)
}

/// Sequence-axis static/dynamic convolution with separately gathered history.
fn sequence_convolution(
    input: &Array,
    taps: &Array,
    dynamic: Option<(&Array, &Array)>,
    history: Option<&Array>,
    heads: usize,
    op: &TensorOps<'_>,
) -> Result<(Array, Array)> {
    use mlx_ffi::ops::{creation, indexing};
    if !op.is_original()
        || input.ndim() != 2
        || input.size() == 0
        || !matches!(input.dtype(), DType::Float32 | DType::BFloat16)
        || taps.ndim() != 2
        || taps.size() == 0
    {
        return Err("invalid native sequence convolution inputs".into());
    }
    let length = input.shape()[0];
    let width = input.shape()[1];
    let kernel = taps.shape()[0];
    let context_length = length
        .checked_add(kernel - 1)
        .filter(|&size| size <= i32::MAX as usize)
        .ok_or("sequence convolution context exceeds native dimensions")?;
    if taps.shape()[1] != width || heads == 0 || !width.is_multiple_of(heads) {
        return Err("invalid sequence convolution taps/head geometry".into());
    }
    let zero;
    let past = if let Some(history) = history {
        if history.shape() != [kernel - 1, width] || history.dtype() != DType::Float32 {
            return Err("invalid sequence convolution history".into());
        }
        history
    } else {
        zero = creation::zeros(&[(kernel - 1) as i32, width as i32], DType::Float32, op.0)?;
        &zero
    };
    let context = op.concat(&[past.clone(), op.f32(input)?], 0)?;
    let windows = (0..kernel)
        .map(|tap| {
            let window = op.slice(
                &context,
                &[tap as i32, 0],
                &[(tap + length) as i32, width as i32],
                &[1, 1],
            )?;
            op.reshape(&window, &[length, 1, width])
        })
        .collect::<Result<Vec<_>>>()?;
    let windows = op.concat(&windows, 1)?;
    let weights = if let Some((source, projection)) = dynamic {
        let channels = heads
            .checked_mul(kernel)
            .filter(|&value| value <= i32::MAX as usize)
            .ok_or("sequence dynamic projection exceeds native dimensions")?;
        if source.ndim() != 2
            || source.shape()[0] != length
            || source.size() == 0
            || projection.shape() != [channels, source.shape()[1]]
        {
            return Err("invalid sequence dynamic convolution projection".into());
        }
        let projected = op.f32(&op.linear(source, projection)?)?;
        let projected = op.reshape(&projected, &[length, heads, kernel])?;
        let projected = op.reshape(
            &op.transpose(&projected, &[0, 2, 1])?,
            &[length, kernel, heads, 1],
        )?;
        let ones = creation::ones(&[1, 1, 1, (width / heads) as i32], DType::Float32, op.0)?;
        let projected = op.reshape(&op.mul(&projected, &ones)?, &[length, kernel, width])?;
        let weights = op.add(&op.f32(taps)?, &projected)?;
        let reverse: Vec<u32> = (0..kernel as u32).rev().collect();
        let reverse = indexing::Indices::from_u32_slice(&reverse, kernel)?;
        indexing::take(&weights, &reverse, Some(1), op.0)?
    } else {
        op.f32(taps)?
    };
    let output = op.sum(&op.mul(&windows, &weights)?, 1, false)?;
    let divisor = (kernel as f32 * if dynamic.is_some() { 2. } else { 1. } + 1.).sqrt();
    let output = op.bf16(&op.scale(&op.add(&output, &op.f32(input)?)?, divisor.recip())?)?;
    // MLX Copy aliases storage. Gather only the retained tail so a short
    // history cannot keep the entire prompt context's backing allocation.
    let indices: Vec<u32> = (length..context_length).map(|index| index as u32).collect();
    let indices = indexing::Indices::from_u32_slice(&indices, context_length)?;
    let next = indexing::take(&context, &indices, Some(0), op.0)?;
    Ok((output, next))
}

/// Functional native ring update. Storage extent is fixed; allocation reuse
/// is deliberately not assumed. Chronological views preserve attention order.
fn bounded_kv_update(
    previous: Option<&Array>,
    current: &Array,
    capacity: usize,
    position: usize,
    stream: &Stream,
) -> Result<(Array, Array)> {
    use mlx_ffi::ops::{creation, indexing};
    if capacity == 0 || capacity > i32::MAX as usize || current.shape().len() != 2 {
        return Err("invalid bounded KV dimensions".into());
    }
    let shape = current.shape();
    let storage_shape = [capacity as i32, shape[0] as i32, shape[1] as i32];
    let empty;
    let previous = if let Some(previous) = previous {
        if previous.shape() != [capacity, shape[0], shape[1]] || previous.dtype() != current.dtype()
        {
            return Err("bounded KV storage shape/dtype mismatch".into());
        }
        previous
    } else {
        if position != 0 {
            return Err("missing bounded KV history".into());
        }
        empty = creation::zeros(&storage_shape, current.dtype(), stream)?;
        &empty
    };
    let slot = (position % capacity) as i32;
    let update = indexing::reshape(current, &[1, shape[0] as i32, shape[1] as i32], stream)?;
    let storage = indexing::slice_update(
        previous,
        &update,
        &[slot, 0, 0],
        &[slot + 1, shape[0] as i32, shape[1] as i32],
        &[1, 1, 1],
        stream,
    )?;
    let used = position.saturating_add(1).min(capacity);
    let view = if position < capacity {
        indexing::slice(
            &storage,
            &[0, 0, 0],
            &[used as i32, shape[0] as i32, shape[1] as i32],
            &[1, 1, 1],
            stream,
        )?
    } else {
        let first = (position % capacity + 1) % capacity;
        if first == 0 {
            storage.clone()
        } else {
            let tail = indexing::slice(
                &storage,
                &[first as i32, 0, 0],
                &storage_shape,
                &[1, 1, 1],
                stream,
            )?;
            let head = indexing::slice(
                &storage,
                &[0, 0, 0],
                &[first as i32, shape[0] as i32, shape[1] as i32],
                &[1, 1, 1],
                stream,
            )?;
            indexing::concatenate(&[tail, head], 0, stream)?
        }
    };
    Ok((storage, view))
}

fn evaluated_buffer_bytes(arrays: &[&Array]) -> Result<u64> {
    for array in arrays {
        array.eval()?;
    }
    Ok(mlx_ffi::memory::array_buffer_bytes(arrays)? as u64)
}

#[cfg(all(test, target_os = "macos", target_arch = "aarch64"))]
mod sequence_convolution_tests {
    use super::*;

    #[derive(serde::Deserialize)]
    struct Fixture {
        cases: Vec<Case>,
    }
    #[derive(serde::Deserialize)]
    struct Case {
        name: String,
        dynamic: bool,
        length: usize,
        kernel: usize,
        width: usize,
        heads: usize,
        source_width: usize,
        dtype: String,
        history: Vec<f32>,
        taps: Vec<f32>,
        projection: Vec<f32>,
        input: Vec<f32>,
        source: Vec<f32>,
        output: Vec<f32>,
        state: Vec<f32>,
        probe: Vec<f32>,
        probe_source: Vec<f32>,
        continuation: Vec<f32>,
        continuation_state: Vec<f32>,
    }

    #[test]
    fn sequence_convolution_matches_original_modules_and_retains_only_bounded_history() -> Result<()>
    {
        use mlx_ffi::{Device, DeviceType};
        let fixture: Fixture = serde_json::from_str(include_str!(
            "../tests/fixtures/inkling-sequence-convolution.json"
        ))?;
        assert_eq!(fixture.cases.len(), 72);
        for backend in [DeviceType::Cpu, DeviceType::Gpu] {
            let device = Device::new(backend, 0)?;
            if !device.is_available()? {
                continue;
            }
            let context = mlx_ffi::execution::ExecutionContext::for_device(&device)?;
            let op = TensorOps(context.stream(), NumericalContract::OriginalQuantized);
            let mut max_abs = 0f32;
            let mut retained_max: BTreeMap<usize, usize> = BTreeMap::new();
            for case in &fixture.cases {
                // Gather requests only the retained history. The pinned pool
                // may provide an existing buffer strictly below twice that
                // request; it does not promise exact-sized allocations.
                let dtype = match case.dtype.as_str() {
                    "torch.float32" => DType::Float32,
                    "torch.bfloat16" => DType::BFloat16,
                    _ => return Err("unknown convolution fixture dtype".into()),
                };
                let array = |values: &[f32], rows: usize, width: usize, dtype| -> Result<Array> {
                    let value = Array::from_f32_slice(values, &[rows as i32, width as i32])?;
                    Ok(mlx_ffi::ops::astype(&value, dtype, context.stream())?)
                };
                let input = array(&case.input, case.length, case.width, dtype)?;
                let source = array(&case.source, case.length, case.source_width, dtype)?;
                let taps = array(&case.taps, case.kernel, case.width, DType::Float32)?;
                let projection = if case.dynamic {
                    Some(array(
                        &case.projection,
                        case.heads * case.kernel,
                        case.source_width,
                        dtype,
                    )?)
                } else {
                    None
                };
                let history = if case.history.is_empty() {
                    None
                } else {
                    Some(array(
                        &case.history,
                        case.kernel - 1,
                        case.width,
                        DType::Float32,
                    )?)
                };
                let dynamic = projection.as_ref().map(|projection| (&source, projection));
                let (output, next) = sequence_convolution(
                    &input,
                    &taps,
                    dynamic,
                    history.as_ref(),
                    case.heads,
                    &op,
                )?;
                context.evaluate(&[output.clone(), next.clone()])?;
                assert_eq!(output.shape(), [case.length, case.width]);
                assert_eq!(output.dtype(), DType::BFloat16);
                assert_eq!(next.shape(), [case.kernel - 1, case.width]);
                assert_eq!(next.data_f32()?, case.state);
                let bytes = mlx_ffi::memory::array_buffer_bytes(&[&next])?;
                let logical = (case.kernel - 1) * case.width * 4;
                let within_pool_bound = |bytes| {
                    if logical == 0 {
                        bytes == 0
                    } else {
                        bytes >= logical && bytes < 2 * logical
                    }
                };
                assert!(
                    within_pool_bound(bytes),
                    "{} {backend:?}: history allocation {bytes}, logical {logical}",
                    case.name
                );
                if let Some(history) = &history {
                    assert_eq!(history.data_f32()?, case.history);
                }
                let probe = array(&case.probe, 2, case.width, dtype)?;
                let probe_source = array(&case.probe_source, 2, case.source_width, dtype)?;
                let dynamic = projection
                    .as_ref()
                    .map(|projection| (&probe_source, projection));
                let (continuation, final_state) =
                    sequence_convolution(&probe, &taps, dynamic, Some(&next), case.heads, &op)?;
                context.evaluate(&[continuation.clone(), final_state.clone()])?;
                assert_eq!(final_state.data_f32()?, case.continuation_state);
                let final_bytes = mlx_ffi::memory::array_buffer_bytes(&[&final_state])?;
                assert!(
                    within_pool_bound(final_bytes),
                    "{} {backend:?}: continuation history allocation {final_bytes}, logical {logical}",
                    case.name
                );
                retained_max
                    .entry(logical)
                    .and_modify(|size| *size = (*size).max(bytes).max(final_bytes))
                    .or_insert(bytes.max(final_bytes));
                assert_eq!(
                    next.data_f32()?,
                    case.state,
                    "caller-owned state must remain intact"
                );
                for (actual, expected) in
                    [(&output, &case.output), (&continuation, &case.continuation)]
                {
                    let value = op.f32(actual)?;
                    let values = mlx_ffi::ops::to_vec_f32(&value, context.stream())?;
                    assert_eq!(values.len(), expected.len());
                    for (&a, &b) in values.iter().zip(expected) {
                        max_abs = max_abs.max((a - b).abs());
                        assert!(
                            a.is_finite() && (a - b).abs() <= 1e-5 + 0.016 * b.abs(),
                            "{} {backend:?}: actual={a} expected={b}",
                            case.name
                        );
                    }
                }
            }
            eprintln!(
                "sequence convolution {backend:?}:72independent cases+continuations, exact states, logical->max allocated histories={retained_max:?}, max_abs={max_abs}"
            );
            let input = Array::from_f32_slice(&[1.; 8], &[1, 8])?;
            let taps = Array::from_f32_slice(&[1.; 24], &[3, 8])?;
            let wrong = Array::from_f32_slice(&[0.; 8], &[1, 8])?;
            assert!(sequence_convolution(&input, &taps, None, Some(&wrong), 1, &op).is_err());
            assert!(sequence_convolution(&input, &taps, None, None, 0, &op).is_err());
            assert!(sequence_convolution(&input, &taps, None, None, 3, &op).is_err());
        }
        Ok(())
    }
}

#[cfg(all(test, target_os = "macos", target_arch = "aarch64"))]
mod bounded_kv_tests {
    use super::*;

    #[test]
    fn native_ring_preserves_chronology_snapshots_and_fixed_storage() -> Result<()> {
        use mlx_ffi::{Device, DeviceType};
        for backend in [DeviceType::Cpu, DeviceType::Gpu] {
            let device = Device::new(backend, 0)?;
            if !device.is_available()? {
                continue;
            }
            let context = mlx_ffi::execution::ExecutionContext::for_device(&device)?;
            let stream = context.stream();
            for capacity in [1, 3, 5] {
                for dtype in [DType::Float32, DType::BFloat16] {
                    let mut storage: Option<Array> = None;
                    let mut first_snapshot = None;
                    let mut measured_bytes = None;
                    let mut retained_input_reuses = 0;
                    for position in 0..13 {
                        let row = Array::from_f32_slice(&[position as f32; 4], &[2, 2])?;
                        let row = mlx_ffi::ops::astype(&row, dtype, stream)?;
                        let (next, view) =
                            bounded_kv_update(storage.as_ref(), &row, capacity, position, stream)?;
                        next.eval()?;
                        assert_eq!(next.shape(), [capacity, 2, 2]);
                        let width = if dtype == DType::Float32 { 4 } else { 2 };
                        let allocated = mlx_ffi::memory::array_buffer_bytes(&[&next])?;
                        assert!(allocated >= capacity * 4 * width);
                        // Pinned BufferCache may reuse a larger allocation,
                        // strictly below twice this small aligned request.
                        // Bound retained capacity; allocation identity/size can
                        // change with pool history without growing KV history.
                        assert!(allocated < 2 * capacity * 4 * width);
                        measured_bytes = Some(
                            measured_bytes
                                .map_or(allocated, |previous: usize| previous.max(allocated)),
                        );
                        if dtype == DType::Float32
                            && let Some(old) = &storage
                        {
                            retained_input_reuses +=
                                usize::from(old.data_f32()?.as_ptr() == next.data_f32()?.as_ptr());
                        }
                        let expected: Vec<f32> =
                            (position.saturating_add(1).saturating_sub(capacity)..=position)
                                .flat_map(|i| [i as f32; 4])
                                .collect();
                        let actual = mlx_ffi::ops::astype(&view, DType::Float32, stream)?;
                        assert_eq!(mlx_ffi::ops::to_vec_f32(&actual, stream)?, expected);
                        if position == 0 {
                            first_snapshot = Some(next.clone());
                        }
                        storage = Some(next);
                    }
                    // Functional updates must leave a still-owned cache snapshot
                    // intact; native donation must not mutate published state.
                    let snapshot = mlx_ffi::ops::astype(
                        first_snapshot.as_ref().unwrap(),
                        DType::Float32,
                        stream,
                    )?;
                    assert_eq!(
                        mlx_ffi::ops::to_vec_f32(&snapshot, stream)?,
                        vec![0.; capacity * 4]
                    );
                    eprintln!(
                        "bounded KV {:?} capacity={capacity} dtype={dtype:?} logical_bytes={} measured_bytes={} retained_input_pointer_reuses={retained_input_reuses}",
                        device.kind()?,
                        capacity * 4 * if dtype == DType::Float32 { 4 } else { 2 },
                        measured_bytes.unwrap()
                    );
                }
            }
            let row = Array::from_f32_slice(&[1.; 4], &[2, 2])?;
            assert!(bounded_kv_update(None, &row, 0, 0, stream).is_err());
            assert!(bounded_kv_update(None, &row, 3, 1, stream).is_err());
            let wrong = Array::from_f32_slice(&[0.; 8], &[2, 2, 2])?;
            assert!(bounded_kv_update(Some(&wrong), &row, 3, 1, stream).is_err());
        }
        Ok(())
    }
}

fn check_cancel(cancelled: &mut dyn FnMut() -> bool) -> Result<()> {
    if cancelled() {
        Err("Inkling execution cancelled".into())
    } else {
        Ok(())
    }
}
fn retrieve(
    queries: &Array,
    blocks: &[Array],
    partial: &Array,
    op: &TensorOps<'_>,
) -> Result<Vec<Array>> {
    retrieve_impl(queries, blocks, partial, op, None)
}
fn retrieve_impl(
    queries: &Array,
    blocks: &[Array],
    partial: &Array,
    op: &TensorOps<'_>,
    capture: Option<(&Model, &str)>,
) -> Result<Vec<Array>> {
    let record = |stage: &str, value: &Array| -> Result<()> {
        if let Some((model, prefix)) = capture {
            model.component(&format!("{prefix}.retrieval.{stage}"), value, op)?;
        }
        Ok(())
    };
    let sequence = partial.ndim() == 2;
    if !matches!(partial.ndim(), 1 | 2)
        || partial.size() == 0
        || blocks.iter().any(|block| block.shape() != partial.shape())
        || (sequence && !op.is_original())
    {
        return Err("invalid Inkling retrieval state shape/contract".into());
    }
    let h = *partial
        .shape()
        .last()
        .ok_or("missing retrieval hidden axis")?;
    if !matches!(queries.ndim(), 1 | 2) || queries.size() == 0 || queries.shape().last() != Some(&h)
    {
        return Err("invalid Inkling retrieval query geometry".into());
    }
    let length = if sequence { partial.shape()[0] } else { 1 };
    let state_shape = if sequence {
        vec![length, 1, h]
    } else {
        vec![1, h]
    };
    let mut states: Vec<Array> = blocks
        .iter()
        .map(|x| op.reshape(&op.f32(x)?, &state_shape))
        .collect::<Result<_>>()?;
    states.push(op.reshape(&op.f32(partial)?, &state_shape)?);
    let states = op.concat(&states, if sequence { 1 } else { 0 })?;
    record("raw_states", &states)?;
    let variance = if op.is_original() {
        op.mean(&op.mul(&states, &states)?, -1, true)?
    } else {
        native::source_order_mean_square(&states, op.0)?
    };
    record("mean_square", &variance)?;
    let inverse = op.div(
        &op.scalar(1.)?,
        &op.sqrt(&op.add(&variance, &op.scalar(1e-6)?)?)?,
    )?;
    record("inverse_rms", &inverse)?;
    let states = op.mul(&states, &inverse)?;
    record("normalized_states", &states)?;
    let count = queries.size() / h;
    let queries = op.reshape(&op.f32(queries)?, &[count, h])?;
    record("queries", &queries)?;
    let transpose: &[i32] = if sequence { &[0, 2, 1] } else { &[1, 0] };
    let unscaled = op.matmul(&queries, &op.transpose(&states, transpose)?)?;
    record("unscaled_logits", &unscaled)?;
    // Publisher Python evaluates this scalar in float64 before F32 use.
    let logits = op.scale(&unscaled, (h as f64).powf(-0.5) as f32)?;
    record("scaled_logits", &logits)?;
    let probabilities = op.softmax(&logits, if sequence { 2 } else { 1 })?;
    record("probabilities", &probabilities)?;
    let out = op.matmul(&probabilities, &states)?;
    record("weighted_output", &out)?;
    (0..count)
        .map(|i| {
            if sequence {
                let value = op.slice(
                    &out,
                    &[0, i as i32, 0],
                    &[length as i32, (i + 1) as i32, h as i32],
                    &[1, 1, 1],
                )?;
                op.reshape(&value, &[length, h])
            } else {
                op.row(&out, i)
            }
        })
        .collect()
}

#[cfg(all(test, target_os = "macos", target_arch = "aarch64"))]
mod sequence_retrieval_tests {
    use super::*;

    #[test]
    fn sequence_retrieval_matches_original_module_across_tokens_and_queries() -> Result<()> {
        use mlx_ffi::{Device, DeviceType};
        fn values(field: &str) -> Vec<f32> {
            if field.is_empty() {
                return Vec::new();
            }
            field.split(',').map(|v| v.parse().unwrap()).collect()
        }
        for backend in [DeviceType::Cpu, DeviceType::Gpu] {
            let device = Device::new(backend, 0)?;
            if !device.is_available()? {
                continue;
            }
            let context = mlx_ffi::execution::ExecutionContext::for_device(&device)?;
            let op = TensorOps(context.stream(), NumericalContract::OriginalQuantized);
            let mut cases = 0;
            let mut max_abs = 0f32;
            for line in include_str!("../tests/fixtures/inkling-sequence-retrieval.tsv").lines() {
                let f: Vec<_> = line.split('\t').collect();
                assert_eq!(f.len(), 10);
                let length: usize = f[1].parse()?;
                let hidden: usize = f[2].parse()?;
                let queries: usize = f[3].parse()?;
                let count: usize = f[4].parse()?;
                let dtype = match f[5] {
                    "torch.float32" => DType::Float32,
                    "torch.bfloat16" => DType::BFloat16,
                    _ => return Err("unexpected retrieval fixture dtype".into()),
                };
                let query = Array::from_f32_slice(&values(f[6]), &[queries as i32, hidden as i32])?;
                let raw_blocks = values(f[7]);
                assert_eq!(raw_blocks.len(), count * length * hidden);
                let blocks = raw_blocks
                    .chunks(length * hidden)
                    .map(|block| {
                        let input = Array::from_f32_slice(block, &[length as i32, hidden as i32])?;
                        Ok(mlx_ffi::ops::astype(&input, dtype, context.stream())?)
                    })
                    .collect::<Result<Vec<_>>>()?;
                let partial =
                    Array::from_f32_slice(&values(f[8]), &[length as i32, hidden as i32])?;
                let partial = mlx_ffi::ops::astype(&partial, dtype, context.stream())?;
                let output = retrieve(&query, &blocks, &partial, &op)?;
                assert_eq!(output.len(), queries);
                let expected = values(f[9]);
                assert_eq!(expected.len(), queries * length * hidden);
                for (index, output) in output.iter().enumerate() {
                    assert_eq!(output.shape(), [length, hidden]);
                    let actual = mlx_ffi::ops::to_vec_f32(output, context.stream())?;
                    for (actual, expected) in actual
                        .iter()
                        .zip(&expected[index * length * hidden..][..length * hidden])
                    {
                        max_abs = max_abs.max((actual - expected).abs());
                        assert!(
                            actual.is_finite()
                                && (actual - expected).abs() <= 1e-5 + 1.3e-6 * expected.abs(),
                            "{} {backend:?}: actual={actual} expected={expected}",
                            f[0]
                        );
                    }
                }
                cases += 1;
            }
            assert_eq!(cases, 36);
            eprintln!(
                "sequence retrieval {backend:?}: {cases} independent cases, max_abs={max_abs}"
            );
            let query = Array::from_f32_slice(&[0.; 4], &[1, 4])?;
            let partial = Array::from_f32_slice(&[0.; 8], &[2, 4])?;
            let wrong = Array::from_f32_slice(&[0.; 4], &[1, 4])?;
            assert!(retrieve(&query, &[wrong], &partial, &op).is_err());
            let bad_query = Array::from_f32_slice(&[0.; 3], &[1, 3])?;
            assert!(retrieve(&bad_query, &[], &partial, &op).is_err());
            let empty = Array::from_f32_slice(&[], &[0, 4])?;
            assert!(retrieve(&query, &[], &empty, &op).is_err());
        }
        Ok(())
    }
}

impl Bank {
    fn arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
        match self {
            Self::Paged { outer, .. } => {
                if let Some(o) = outer {
                    out.push(&o.amax);
                    out.push(&o.denominator);
                }
            }
            Self::Dense(a) => out.push(a),
            Self::Packed {
                weight,
                scales,
                global,
                outer,
                ..
            } => {
                out.push(weight);
                out.push(scales);
                out.extend(global.iter());
                if let Some(outer) = outer {
                    out.push(&outer.amax);
                    out.push(&outer.denominator);
                }
            }
        }
    }
    fn validate(&self, count: usize, rows: usize, columns: usize) -> Result<()> {
        match self {
            Self::Paged {
                file,
                prefix,
                outer,
            } => {
                let cp = file.borrow();
                let t = cp.info(&format!("{prefix}_weight"))?;
                if t.shape != [count, rows, columns / if outer.is_some() { 2 } else { 1 }] {
                    return Err("paged bank geometry mismatch".into());
                }
                Ok(())
            }
            Self::Dense(a)
                if a.shape() == [count, rows, columns] && a.dtype() == DType::BFloat16 =>
            {
                Ok(())
            }
            Self::Packed {
                weight,
                scales,
                nvfp4,
                ..
            } if weight.shape() == [count, rows, columns / if *nvfp4 { 8 } else { 4 }]
                && scales.shape() == [count, rows, columns / if *nvfp4 { 16 } else { 32 }] =>
            {
                Ok(())
            }
            _ => Err("expert tensor geometry/dtype mismatch".into()),
        }
    }
    fn project(&self, x: &Array, indices: &Array, op: &TensorOps<'_>) -> Result<Array> {
        match self {
            Self::Paged { .. } => Err("paged experts require original arithmetic".into()),
            Self::Dense(weight) => {
                if weight.dtype() == DType::BFloat16 {
                    return native::cpu_order_bf16_linear(x, &op.take(weight, indices, 0)?, op.0);
                }
                let transposed = op.transpose(weight, &[0, 2, 1])?;
                let none = sys::mlx_array {
                    ctx: std::ptr::null_mut(),
                };
                // SAFETY: validated dense expert geometry; indices originate from bounded router partition.
                native::call(|out| unsafe {
                    sys::mlx_gather_mm(
                        out,
                        x.as_raw(),
                        transposed.as_raw(),
                        none,
                        indices.as_raw(),
                        false,
                        op.0.as_raw(),
                    )
                })
            }
            Self::Packed {
                weight,
                scales,
                global,
                nvfp4,
                ..
            } => {
                // Select only the active experts, then reproduce BF16 weight
                // dequantization rounding before matmul. No full bank expansion.
                let weight = op.take(weight, indices, 0)?;
                let scales = op.take(scales, indices, 0)?;
                let none = sys::mlx_array {
                    ctx: std::ptr::null_mut(),
                };
                let group = sys::mlx_optional_int {
                    value: if *nvfp4 { 16 } else { 32 },
                    has_value: true,
                };
                let bits = sys::mlx_optional_int {
                    value: if *nvfp4 { 4 } else { 8 },
                    has_value: true,
                };
                let dtype = sys::mlx_optional_dtype {
                    value: DType::BFloat16 as u32,
                    has_value: true,
                };
                // Apply per-expert outer scale explicitly after F32 decoding,
                // matching Transformers' conversion before BF16 rounding.
                let f32dtype = sys::mlx_optional_dtype {
                    value: DType::Float32 as u32,
                    has_value: true,
                };
                // SAFETY: selected validated packed geometry, native-owned live arrays and explicit stream.
                let decoded = native::call(|out| unsafe {
                    sys::mlx_dequantize(
                        out,
                        weight.as_raw(),
                        scales.as_raw(),
                        none,
                        group,
                        bits,
                        if *nvfp4 {
                            c"nvfp4".as_ptr()
                        } else {
                            c"mxfp8".as_ptr()
                        },
                        none,
                        if global.is_some() { f32dtype } else { dtype },
                        op.0.as_raw(),
                    )
                })?;
                let decoded = if let Some(global) = global {
                    let selected = op.take(global, indices, 0)?;
                    op.bf16(&op.mul(&decoded, &op.reshape(&selected, &[indices.size(), 1, 1])?)?)?
                } else {
                    decoded
                };
                native::cpu_order_bf16_linear(x, &decoded, op.0)
            }
        }
    }

    fn project_original(
        &self,
        input: &Array,
        indices: &mlx_ffi::ops::indexing::Indices,
        context: &mlx_ffi::execution::ExecutionContext,
    ) -> Result<Array> {
        use mlx_ffi::ops::{indexing, quantization::OriginalProjection};
        if let Self::Paged {
            file,
            prefix,
            outer,
        } = self
        {
            let s = context.stream();
            let ids = native::cast(indices.array(), DType::Uint32, s)?;
            ids.eval()?;
            let ids = ids.data_u32()?;
            // Group prefill rows by expert so repeated routes share the same
            // checkpoint read. Undo the permutation before the weighted sum.
            // Single-token decoding needs no additional gather.
            let mut order: Vec<u32> = (0..u32::try_from(ids.len())?).collect();
            let mut inverse = vec![0; ids.len()];
            let sorted;
            let grouped;
            let (ids, input) = if ids.len() > crate::config::STREAMED_ROUTES {
                order.sort_unstable_by_key(|&i| ids[i as usize]);
                for (position, &row) in order.iter().enumerate() {
                    inverse[row as usize] = position as u32;
                }
                sorted = order.iter().map(|&i| ids[i as usize]).collect::<Vec<_>>();
                let rows = indexing::Indices::from_u32_slice(&order, ids.len())?;
                grouped = indexing::take(input, &rows, Some(0), s)?;
                (sorted.as_slice(), &grouped)
            } else {
                (ids, input)
            };
            let mut results = Vec::new();
            let width = i32::try_from(input.shape()[1])?;
            for (offset, chunk) in ids.chunks(crate::config::STREAMED_ROUTES).enumerate() {
                let read = |suffix: &str, dtype: DType| -> Result<Array> {
                    let name = format!("{prefix}_{suffix}");
                    let mut cp = file.borrow_mut();
                    let mut dims = cp.info(&name)?.shape.clone();
                    dims[0] = chunk.len();
                    if dtype == DType::Uint32 {
                        *dims.last_mut().ok_or("missing weight width")? /= 4;
                    }
                    native::upload(&cp.expert_rows(&name, chunk)?, &dims, dtype)
                };
                let weight = read("weight", DType::Uint32)?;
                let scales = read("weight_scale", DType::Uint8)?;
                let start = i32::try_from(offset * crate::config::STREAMED_ROUTES)?;
                let x = indexing::slice(
                    input,
                    &[start, 0],
                    &[start + i32::try_from(chunk.len())?, width],
                    &[1, 1],
                    s,
                )?;
                let y = if let Some(o) = outer {
                    let rows = indexing::Indices::from_u32_slice(chunk, indices.extent())?;
                    let amax = indexing::take(&o.amax, &rows, Some(0), s)?;
                    OriginalProjection::Nvfp4 {
                        weight: &weight,
                        scales: &scales,
                        amax: &amax,
                        denominator: &o.denominator,
                    }
                    .apply_bf16(&x, context)?
                } else {
                    OriginalProjection::Mxfp8 {
                        weight: &weight,
                        scales: &scales,
                    }
                    .apply_bf16(&x, context)?
                };
                // Force the upload and projection before releasing the staging allowance.
                y.eval()?;
                results.push(y);
            }
            let output = indexing::concatenate(&results, 0, s)?;
            if ids.len() > crate::config::STREAMED_ROUTES {
                let rows = indexing::Indices::from_u32_slice(&inverse, ids.len())?;
                return Ok(indexing::take(&output, &rows, Some(0), s)?);
            }
            return Ok(output);
        }
        let Self::Packed {
            weight,
            scales,
            outer,
            nvfp4,
            ..
        } = self
        else {
            return Err("original mode cannot substitute dense diagnostic experts".into());
        };
        let stream = context.stream();
        let weight = indexing::take(weight, indices, Some(0), stream)?;
        let scales = indexing::take(scales, indices, Some(0), stream)?;
        if *nvfp4 {
            let metadata = outer
                .as_ref()
                .ok_or("missing original NVFP4 outer metadata")?;
            let amax = indexing::take(&metadata.amax, indices, Some(0), stream)?;
            Ok(OriginalProjection::Nvfp4 {
                weight: &weight,
                scales: &scales,
                amax: &amax,
                denominator: &metadata.denominator,
            }
            .apply_bf16(input, context)?)
        } else {
            Ok(OriginalProjection::Mxfp8 {
                weight: &weight,
                scales: &scales,
            }
            .apply_bf16(input, context)?)
        }
    }
}
fn load_outer(
    cp: &mut Checkpoint,
    p: &str,
    s: &Stream,
    cancelled: &mut dyn FnMut() -> bool,
    count: usize,
) -> Result<Nvfp4Outer> {
    let amax = native::tensor_with_cancel(cp, &format!("{p}_weight_amax"), s, cancelled)?;
    let denominator = native::tensor_with_cancel(
        cp,
        &format!("{p}_weight_outer_scale_denominator"),
        s,
        cancelled,
    )?;
    if amax.dtype() != DType::Float32
        || amax.shape() != [count]
        || denominator.dtype() != DType::Float32
        || denominator.size() != 1
    {
        return Err("invalid expert outer scale metadata".into());
    }
    use mlx_ffi::ops::native::{Binary as B, Reduction as R, Unary as U};
    let zero = Array::from_f32(0.)?;
    let valid_amax = B::LogicalAnd.apply(
        &U::Isfinite.apply(&amax, s)?,
        &B::GreaterEqual.apply(&amax, &zero, s)?,
        s,
    )?;
    let valid_den = B::LogicalAnd.apply(
        &U::Isfinite.apply(&denominator, s)?,
        &B::Greater.apply(&denominator, &zero, s)?,
        s,
    )?;
    let valid = R::All.apply(
        &B::LogicalAnd.apply(&valid_amax, &valid_den, s)?,
        None,
        false,
        s,
    )?;
    valid.eval()?;
    if !valid.data_bool()?[0] {
        return Err("invalid expert outer scale values".into());
    }
    Ok(Nvfp4Outer { amax, denominator })
}
fn load_bank(
    cp: &mut Checkpoint,
    p: &str,
    s: &Stream,
    cancelled: &mut dyn FnMut() -> bool,
) -> Result<Bank> {
    let n = format!("{p}_weight");
    let info = cp.info(&n)?.clone();
    let nvfp4 = info.dtype == "U8";
    let mut shape = info.shape.clone();
    let last = shape.last_mut().ok_or("missing packed dimension")?;
    if !last.is_multiple_of(4) {
        return Err("unaligned packed expert storage".into());
    }
    *last /= 4;
    let weight = native::upload(
        &cp.bytes_with_cancel(&n, 1024 * 1024 * 1024, cancelled)?,
        &shape,
        DType::Uint32,
    )?;
    let n = format!("{p}_weight_scale");
    let shape = cp.info(&n)?.shape.clone();
    let scales = native::upload(
        &cp.bytes_with_cancel(&n, 128 * 1024 * 1024, cancelled)?,
        &shape,
        DType::Uint8,
    )?;
    let outer = if nvfp4 {
        Some(load_outer(cp, p, s, cancelled, weight.shape()[0])?)
    } else {
        None
    };
    let global = if let Some(outer) = &outer {
        let ratio =
            mlx_ffi::ops::native::Binary::Divide.apply(&outer.amax, &outer.denominator, s)?;
        if !mlx_ffi::ops::all_finite(&ratio, s)? {
            return Err("nonfinite expert outer scale ratio".into());
        }
        Some(ratio)
    } else {
        None
    };
    weight.eval()?;
    scales.eval()?;
    Ok(Bank::Packed {
        weight,
        scales,
        global,
        outer,
        nvfp4,
    })
}
fn original_name(name: &str) -> String {
    if name == "model.llm.unembed.weight" {
        return "lm_head.weight".into();
    }
    let mut n = name.replacen("model.llm.", "model.", 1);
    if let Some(index) = n
        .strip_prefix("model.attn_res.attn_queries.")
        .and_then(|x| x.parse::<usize>().ok())
    {
        return format!("model.layers.{}.attention_input.query", index + 1);
    }
    if let Some(index) = n
        .strip_prefix("model.attn_res.mlp_queries.")
        .and_then(|x| x.parse::<usize>().ok())
    {
        return format!("model.layers.{index}.mlp_input.query");
    }
    for (from, to) in [
        ("embed.weight", "embed_tokens.weight"),
        ("embed_norm.", "embed_tokens.embed_norm."),
        ("attn_res.output_query", "final_input.query"),
        (".controllers.attn.", ".q_message_gate."),
        (".controllers.k.", ".k_message_gate."),
        (".controllers.v.", ".v_message_gate."),
        (".controllers.mlp.", ".mlp_message_gate."),
        (".attn.", ".self_attn."),
        (".wq_du.", ".q_proj.linear."),
        (".wk_dv.", ".k_proj.linear."),
        (".wv_dv.", ".v_proj.linear."),
        (".wo_ud.", ".o_proj.linear."),
        (".gate_attn.", ".o_proj.gate_proj."),
        (".attn_sink_proj.", ".sink_proj."),
        (".wr_du.", ".relative_position_bias.linear."),
        (".rel_logits_proj.", ".relative_position_bias."),
        (".q_l2_clip.", ".q_proj.norm."),
        (".rel_l2_clip.", ".relative_position_bias.norm."),
        (".k_sconv.", ".k_proj.sconv."),
        (".v_sconv.", ".v_proj.sconv."),
        (".attn_sconv.", ".post_attention_convolution."),
        (".mlp_sconv.", ".post_mlp_convolution."),
        (".q_input_norm.", ".q_input_layernorm."),
        (".k_input_norm.", ".k_input_layernorm."),
        (".v_input_norm.", ".v_input_layernorm."),
        (".attn_norm.", ".input_layernorm."),
        (".mlp_norm.", ".post_attention_layernorm."),
        (".down_weight", ".down_proj.weight"),
        (".forget_weight", ".forget_gate_proj.weight"),
        (".gain_weight", ".message_gate_proj.weight"),
        (".mlp.gate.bias", ".mlp.gate.e_score_correction_bias"),
    ] {
        n = n.replace(from, to);
    }
    if n.ends_with(".sconv.weight") || n.ends_with("_convolution.weight") {
        n = n.trim_end_matches(".weight").to_owned() + ".conv1d.weight";
    }
    if n.ends_with(".sconv.static_w") {
        n = n.trim_end_matches(".static_w").to_owned() + ".static_weight";
    }
    if n.ends_with(".sconv.weight_proj") {
        n.push_str(".weight");
    }
    n
}

#[cfg(all(test, target_os = "macos", target_arch = "aarch64"))]
mod packed_reference_tests {
    use super::*;
    #[test]
    fn inline_mxfp8_routed_projection() -> Result<()> {
        let context = mlx_ffi::execution::ExecutionContext::mlx_default()?;
        let stream = context.stream();
        let op = TensorOps::diagnostic(stream);
        // Exact E4M3 values; UE8M0 scales alternate between 1 and 2.
        let patterns = [(0u8, 0f32), (56, 1.), (184, -1.), (64, 2.), (48, 0.5)];
        let mut bytes = Vec::new();
        let mut scales = Vec::new();
        for expert in 0..4 {
            for row in 0..8 {
                for column in 0..64 {
                    bytes.push(patterns[(expert + row + column) % patterns.len()].0);
                }
                scales.extend([127u8, 128u8]);
            }
        }
        let bank = Bank::Packed {
            weight: native::upload(&bytes, &[4, 8, 16], DType::Uint32)?,
            scales: native::upload(&scales, &[4, 8, 2], DType::Uint8)?,
            global: None,
            outer: None,
            nvfp4: false,
        };
        bank.validate(4, 8, 64)?;
        let order = [3u32, 0, 2, 1];
        let indices = Array::from_u32_slice(&order, &[4])?;
        let inputs: Vec<f32> = (0..256).map(|i| ((i % 7) as f32 - 3.) / 4.).collect();
        let input = op.bf16(&Array::from_f32_slice(&inputs, &[4, 1, 64])?)?;
        let actual =
            mlx_ffi::ops::to_vec_f32(&op.f32(&bank.project(&input, &indices, &op)?)?, stream)?;
        let mut expected = Vec::new();
        for (route, expert) in order.into_iter().enumerate() {
            for row in 0..8 {
                let sum = (0..64)
                    .map(|column| {
                        let weight = patterns[(expert as usize + row + column) % patterns.len()].1;
                        let scale = if column < 32 { 1. } else { 2. };
                        inputs[route * 64 + column] * weight * scale
                    })
                    .sum::<f32>();
                expected.push(sum);
            }
        }
        assert_eq!(actual, expected);
        Ok(())
    }
    #[test]
    fn inline_nvfp4_routed_projection() -> Result<()> {
        let context = mlx_ffi::execution::ExecutionContext::mlx_default()?;
        let stream = context.stream();
        let op = TensorOps::diagnostic(stream);
        let levels = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let mut bytes = Vec::new();
        for expert in 0..4 {
            for row in 0..8 {
                let low = (expert + row) % 8;
                let high = (expert * 2 + row + 1) % 8;
                bytes.extend(std::iter::repeat_n((low | high << 4) as u8, 32));
            }
        }
        let bank = Bank::Packed {
            weight: native::upload(&bytes, &[4, 8, 8], DType::Uint32)?,
            scales: native::upload(&[56u8; 128], &[4, 8, 4], DType::Uint8)?,
            global: Some(Array::from_f32_slice(&[1.; 4], &[4])?),
            outer: None,
            nvfp4: true,
        };
        bank.validate(4, 8, 64)?;
        let order = [3u32, 0, 2, 1];
        let indices = Array::from_u32_slice(&order, &[4])?;
        let input = op.bf16(&Array::from_f32_slice(&[0.25; 256], &[4, 1, 64])?)?;
        let actual =
            mlx_ffi::ops::to_vec_f32(&op.f32(&bank.project(&input, &indices, &op)?)?, stream)?;
        let expected: Vec<f32> = order
            .into_iter()
            .flat_map(|expert| {
                (0..8).map(move |row| {
                    let expert = expert as usize;
                    8. * (levels[(expert + row) % 8] + levels[(expert * 2 + row + 1) % 8])
                })
            })
            .collect();
        assert_eq!(actual, expected);
        Ok(())
    }
    #[test]
    #[ignore = "requires independent pinned Transformers expert fixtures and Metal"]
    fn packed_experts_match_transformers() -> Result<()> {
        let dir = std::path::PathBuf::from(std::env::var("ALLOY_INKLING_REFERENCE_DIR")?);
        let fixture: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("tiny_quantized_reference.json"))?)?;
        assert_eq!(
            fixture["transformers_commit"],
            "4d486205a390655c6e9706e7ad2ecb70c6433a6e"
        );
        let device = mlx_ffi::Device::new(mlx_ffi::DeviceType::Gpu, 0)?;
        let stream = Stream::new(&device)?;
        let op = TensorOps::diagnostic(&stream);
        let mut cp = Checkpoint::open(&dir.join("tiny_quantized_weights.safetensors"))?;
        for case in fixture["cases"].as_array().ok_or("missing cases")? {
            let name = case["format"].as_str().ok_or("missing format")?;
            let packed = cp.info(&format!("{name}.weight"))?.clone();
            let mut shape = packed.shape;
            *shape.last_mut().ok_or("empty shape")? /= 4;
            let weight = native::upload(
                &cp.bytes(&format!("{name}.weight"), 4096)?,
                &shape,
                DType::Uint32,
            )?;
            let scale_name = format!("{name}.scale");
            let scale_shape = cp.info(&scale_name)?.shape.clone();
            let scales = native::upload(&cp.bytes(&scale_name, 4096)?, &scale_shape, DType::Uint8)?;
            let global = if name == "nvfp4" {
                let a = op.f32(&native::tensor(&mut cp, &format!("{name}.amax"), &stream)?)?;
                let d = op.f32(&native::tensor(
                    &mut cp,
                    &format!("{name}.denominator"),
                    &stream,
                )?)?;
                Some(op.div(&a, &op.reshape(&d, &[])?)?)
            } else {
                None
            };
            let bank = Bank::Packed {
                weight,
                scales,
                global,
                outer: None,
                nvfp4: name == "nvfp4",
            };
            bank.validate(4, 8, 64)?;
            for routed in [false, true] {
                let inputs = if routed {
                    case["route_inputs"]
                        .as_array()
                        .ok_or("route inputs")?
                        .iter()
                        .flat_map(|a| {
                            a.as_array()
                                .unwrap()
                                .iter()
                                .map(|x| x.as_f64().unwrap() as f32)
                        })
                        .collect::<Vec<_>>()
                } else {
                    case["common_input"]
                        .as_array()
                        .ok_or("common input")?
                        .iter()
                        .map(|x| x.as_f64().unwrap() as f32)
                        .collect()
                };
                let x = op.bf16(&Array::from_f32_slice(
                    &inputs,
                    if routed { &[4, 1, 64] } else { &[1, 64] },
                )?)?;
                let order = if routed {
                    vec![3u32, 0, 2, 1]
                } else {
                    vec![0u32, 1, 2, 3]
                };
                let indices = Array::from_u32_slice(&order, &[4])?;
                let actual =
                    mlx_ffi::ops::to_vec_f32(&op.f32(&bank.project(&x, &indices, &op)?)?, &stream)?;
                let expected = case[if routed {
                    "route_output"
                } else {
                    "common_output"
                }]
                .as_array()
                .unwrap()
                .iter()
                .flat_map(|a| {
                    a.as_array()
                        .unwrap()
                        .iter()
                        .map(|x| x.as_f64().unwrap() as f32)
                })
                .collect::<Vec<_>>();
                assert_eq!(actual.len(), expected.len());
                let mut abs = 0f32;
                let mut rel = 0f32;
                for (a, b) in actual.iter().zip(&expected) {
                    let d = (a - b).abs();
                    abs = abs.max(d);
                    rel = rel.max(if *b == 0. {
                        if d == 0. { 0. } else { f32::INFINITY }
                    } else {
                        d / b.abs()
                    });
                }
                eprintln!("packed={name} routed={routed} max_abs={abs} max_relative={rel}");
                assert!(abs < 0.02 && rel < 0.01, "independent packed expert gate");
                assert_eq!(
                    actual, expected,
                    "packed source-order projection must be bitwise equal"
                );
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod original_name_tests {
    use super::original_name;
    #[test]
    fn original_nonexpert_names_match_upstream() -> super::Result<()> {
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../tests/fixtures/original-names.json"))?;
        assert_eq!(
            fixture["transformers_revision"],
            "4d486205a390655c6e9706e7ad2ecb70c6433a6e"
        );
        let mut checked = 0;
        for mapping in fixture["mappings"].as_array().ok_or("missing mappings")? {
            let source = mapping["source"].as_str().ok_or("mapping source")?;
            if !source.starts_with("model.llm.")
                || source.contains(".mlp.experts.")
                || source.contains("middle_cycle_cross_pass")
            {
                continue;
            }
            let target = mapping["target"]
                .as_str()
                .ok_or("mapping target")?
                .replacen("model.language_model.", "model.", 1);
            assert_eq!(
                original_name(source),
                target,
                "upstream original source {source}"
            );
            checked += 1;
        }
        assert!(
            checked == 644,
            "must cover full nonexpert original inventory, got {checked}"
        );
        eprintln!("independent original mappings checked={checked}");
        Ok(())
    }
    #[test]
    fn original_checkpoint_names_preserve_controller_ownership() {
        // Publisher conversion_mapping.py controller renames precede generic
        // attention renaming. These names exercise the original loader route.
        for (controller, target) in [("attn", "q"), ("k", "k"), ("v", "v"), ("mlp", "mlp")] {
            for (source, projection) in [
                ("down_weight", "down_proj"),
                ("forget_weight", "forget_gate_proj"),
                ("gain_weight", "message_gate_proj"),
            ] {
                assert_eq!(
                    original_name(&format!(
                        "model.llm.layers.12.controllers.{controller}.{source}"
                    )),
                    format!("model.layers.12.{target}_message_gate.{projection}.weight")
                );
            }
        }
        for (source, target) in [
            (
                "model.llm.layers.12.attn.wq_du.weight",
                "model.layers.12.self_attn.q_proj.linear.weight",
            ),
            (
                "model.llm.layers.12.attn.k_sconv.weight_proj",
                "model.layers.12.self_attn.k_proj.sconv.weight_proj.weight",
            ),
            (
                "model.llm.layers.12.attn.k_sconv.static_w",
                "model.layers.12.self_attn.k_proj.sconv.static_weight",
            ),
            (
                "model.llm.layers.12.attn_sconv.weight",
                "model.layers.12.post_attention_convolution.conv1d.weight",
            ),
            (
                "model.llm.layers.12.mlp.gate.bias",
                "model.layers.12.mlp.gate.e_score_correction_bias",
            ),
            (
                "model.llm.attn_res.attn_queries.11",
                "model.layers.12.attention_input.query",
            ),
            (
                "model.llm.attn_res.mlp_queries.12",
                "model.layers.12.mlp_input.query",
            ),
            ("model.llm.attn_res.output_query", "model.final_input.query"),
            ("model.llm.unembed.weight", "lm_head.weight"),
        ] {
            assert_eq!(original_name(source), target, "source {source}");
        }
    }
}

#[cfg(all(test, target_os = "macos", target_arch = "aarch64"))]
mod weight_accounting_tests {
    use super::*;
    #[test]
    fn original_merged_queries_are_evaluated_before_memory_measurement() -> Result<()> {
        let device = mlx_ffi::Device::new(mlx_ffi::DeviceType::Cpu, 0)?;
        let stream = Stream::new(&device)?;
        let op = TensorOps::diagnostic(&stream);
        let queries = Array::from_f32_slice(&[1.; 16], &[1, 2, 8])?;
        let kv = Array::from_f32_slice(&[2.; 16], &[1, 2, 8])?;
        let q = op.slice(&queries, &[0, 0, 0], &[1, 1, 8], &[1, 1, 1])?;
        let mlp = op.slice(&queries, &[0, 1, 0], &[1, 2, 8], &[1, 1, 1])?;
        let merged = op.concat(&[q, kv, mlp], 1)?;
        let bytes = evaluated_buffer_bytes(&[&merged])?;
        assert!(bytes >= 128, "merged F32[1,4,8] payload must be accounted");
        assert_eq!(evaluated_buffer_bytes(&[&merged])?, bytes);
        assert_eq!(
            mlx_ffi::ops::to_vec_f32(&merged, &stream)?,
            [vec![1.; 8], vec![2.; 16], vec![1.; 8]].concat()
        );
        Ok(())
    }
}

#[cfg(test)]
mod sequence_moe_tests {
    use super::*;

    #[test]
    #[ignore = "requires frozen original-format tiny checkpoint in ALLOY_INKLING_ORIGINAL_REFERENCE_DIR"]
    fn sequence_experts_match_individual_token_rows() -> Result<()> {
        let path = std::path::PathBuf::from(std::env::var("ALLOY_INKLING_ORIGINAL_REFERENCE_DIR")?);
        for kind in [mlx_ffi::DeviceType::Cpu, mlx_ffi::DeviceType::Gpu] {
            let device = mlx_ffi::Device::new(kind, 0)?;
            if !device.is_available()? {
                continue;
            }
            let context =
                std::rc::Rc::new(mlx_ffi::execution::ExecutionContext::for_device(&device)?);
            let model = Model::load_original_with_cancel(&path, context.clone(), &mut || false)?;
            let op = TensorOps(context.stream(), NumericalContract::OriginalQuantized);
            let width = model.config.text_config.hidden_size;
            for tokens in [1, 3, 8] {
                let values: Vec<f32> = (0..tokens * width)
                    .map(|n| ((n as f32 + 3.) * 0.17).sin())
                    .collect();
                let input = op.bf16(&Array::from_f32_slice(
                    &values,
                    &[tokens as i32, width as i32],
                )?)?;
                for layer in 0..model.experts.len() {
                    let batch = model.moe_original(layer, &input, &op)?;
                    assert_eq!(batch.shape(), vec![tokens, width]);
                    let actual = mlx_ffi::ops::to_vec_f32(&op.f32(&batch)?, context.stream())?;
                    for token in 0..tokens {
                        let row = op.row(&input, token)?;
                        let expected = model.moe_original(layer, &row, &op)?;
                        let expected =
                            mlx_ffi::ops::to_vec_f32(&op.f32(&expected)?, context.stream())?;
                        assert_eq!(
                            &actual[token * width..(token + 1) * width],
                            expected,
                            "{kind:?} tokens={tokens} layer={layer} token={token}"
                        );
                    }
                }
            }
            eprintln!(
                "sequence original MoE {kind:?}: lengths1/3/8 allphysical layers exact against individual rows"
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod sequence_message_gate_tests {
    use super::*;
    #[derive(serde::Deserialize)]
    struct Fixture {
        cases: Vec<Case>,
    }
    #[derive(serde::Deserialize)]
    struct Case {
        length: usize,
        width: usize,
        rank: usize,
        dtype: String,
        eps: f32,
        input: Vec<f32>,
        message: Vec<f32>,
        down: Vec<f32>,
        forget: Vec<f32>,
        gain: Vec<f32>,
        expected: Vec<f32>,
    }
    #[test]
    fn message_gate_sequence_matches_original_module() -> Result<()> {
        let fixture: Fixture = serde_json::from_str(include_str!(
            "../tests/fixtures/inkling-sequence-message-gate.json"
        ))?;
        for kind in [mlx_ffi::DeviceType::Cpu, mlx_ffi::DeviceType::Gpu] {
            let device = mlx_ffi::Device::new(kind, 0)?;
            if !device.is_available()? {
                continue;
            }
            let context = mlx_ffi::execution::ExecutionContext::for_device(&device)?;
            let op = TensorOps(context.stream(), NumericalContract::OriginalQuantized);
            let mut maximum = 0f32;
            for c in &fixture.cases {
                let bf16 = c.dtype == "torch.bfloat16";
                let cast = |v: &[f32], shape: &[i32]| -> Result<Array> {
                    let a = Array::from_f32_slice(v, shape)?;
                    if bf16 { op.bf16(&a) } else { Ok(a) }
                };
                let x = cast(&c.input, &[c.length as i32, c.width as i32])?;
                let message = cast(&c.message, &[c.length as i32, c.width as i32])?;
                let down = cast(&c.down, &[c.rank as i32, (2 * c.width) as i32])?;
                let forget = Array::from_f32_slice(&c.forget, &[c.width as i32, c.rank as i32])?;
                let gain = Array::from_f32_slice(&c.gain, &[c.width as i32, c.rank as i32])?;
                let result = message_gate_impl(&x, &message, &down, &forget, &gain, c.eps, &op)?;
                assert_eq!(result.shape(), [c.length, c.width]);
                assert_eq!(result.dtype(), DType::Float32);
                let actual = mlx_ffi::ops::to_vec_f32(&result, op.0)?;
                let rtol = if bf16 { 0.016 } else { 1.3e-6 };
                for (a, e) in actual.iter().zip(&c.expected) {
                    maximum = maximum.max((a - e).abs());
                    assert!(
                        (a - e).abs() <= 1e-5 + rtol * e.abs(),
                        "{kind:?} dtype={} length={} a={a} e={e}",
                        c.dtype,
                        c.length
                    );
                }
                let scalar = message_gate_impl(
                    &op.row(&x, 0)?,
                    &op.row(&message, 0)?,
                    &down,
                    &forget,
                    &gain,
                    c.eps,
                    &op,
                )?;
                let scalar = mlx_ffi::ops::to_vec_f32(&scalar, op.0)?;
                for (a, e) in scalar.iter().zip(&c.expected[..c.width]) {
                    assert!((a - e).abs() <= 1e-5 + rtol * e.abs());
                }
                let wrong = Array::from_f32_slice(&[1.], &[1])?;
                assert!(message_gate_impl(&x, &wrong, &down, &forget, &gain, c.eps, &op).is_err());
            }
            eprintln!(
                "sequence message gate {kind:?}:12independent cases and scalar rows,max_abs={maximum}"
            );
        }
        Ok(())
    }
}

#[test]
#[ignore = "requires ALLOY_INKLING_ARTIFACT and Metal"]
fn streamed_experts_match_resident_banks() -> Result<()> {
    use mlx_ffi::ops::indexing::Indices;
    let root = std::path::PathBuf::from(
        std::env::var_os("ALLOY_INKLING_ARTIFACT").ok_or("missing model")?,
    );
    let cp = Checkpoint::open(&root.join("model-00001-of-00001.safetensors"))?;
    cp.validate_model(&Config::from_json(&std::fs::read(
        root.join("config.json"),
    )?)?)?;
    let file = Rc::new(std::cell::RefCell::new(cp));
    let ctx = mlx_ffi::execution::ExecutionContext::mlx_default()?;
    let s = ctx.stream();
    for i in [0, 20] {
        let prefix = format!("model.llm.layers.{i}.mlp.experts.w2");
        let dense = load_bank(&mut file.borrow_mut(), &prefix, s, &mut || false)?;
        let outer = if i == 0 {
            Some(load_outer(
                &mut file.borrow_mut(),
                &prefix,
                s,
                &mut || false,
                128,
            )?)
        } else {
            None
        };
        let paged = Bank::Paged {
            file: Rc::clone(&file),
            prefix,
            outer,
        };
        let ids = Indices::from_u32_slice(&[127, 0, 2, 4, 2, 7, 68, 3, 22], 128)?;
        let data: Vec<_> = (0..9 * 1152).map(|j| (j % 37) as f32 / 37. - 0.5).collect();
        let x = native::cast(
            &Array::from_f32_slice(&data, &[9, 1152])?,
            DType::BFloat16,
            s,
        )?;
        let run = |bank: &Bank| -> Result<Vec<f32>> {
            let y = bank.project_original(&x, &ids, &ctx)?;
            Ok(mlx_ffi::ops::to_vec_f32(
                &native::cast(&y, DType::Float32, s)?,
                s,
            )?)
        };
        let a = run(&dense)?;
        let b = run(&paged)?;
        assert_eq!(a.len(), 9 * 2304);
        assert!(a.iter().any(|&v| v != 0.));
        assert!(a == b, "layer {i} differs");
    }
    Ok(())
}
