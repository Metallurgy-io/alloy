//! Bounded, seek-based access and semantic validation of the original checkpoint.
//! Validation precedes native allocation and covers text and vision tensor sets.
use crate::config::Config;
use serde::{
    Deserialize,
    de::{MapAccess, Visitor},
};
use std::{
    collections::BTreeMap,
    fmt,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

const MAX_HEADER_BYTES: u64 = 16 * 1024 * 1024;
const MAX_TENSORS: usize = 65_536;

#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct TensorInfo {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offsets: [u64; 2],
}
impl TensorInfo {
    pub fn payload_bytes(&self) -> crate::Result<u64> {
        let width = match self.dtype.as_str() {
            "F32" => 4,
            "BF16" => 2,
            "U8" | "F8_E4M3" => 1,
            _ => return Err(format!("unsupported dtype {}", self.dtype).into()),
        };
        let elements = self
            .shape
            .iter()
            .try_fold(1u64, |a, &b| a.checked_mul(u64::try_from(b).ok()?))
            .ok_or("tensor shape overflow")?;
        if elements == 0 {
            return Err("zero-sized tensor is not supported".into());
        }
        elements
            .checked_mul(width)
            .ok_or_else(|| "tensor byte overflow".into())
    }
}

/// Original checkpoint expert representation; format is validated per physical
/// layer, rather than guessed from top-level quant_algo or layer position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertFormat {
    Nvfp4,
    Mxfp8,
}

#[derive(Clone, Debug)]
pub struct ValidatedInventory {
    pub tensors: BTreeMap<String, TensorInfo>,
    pub expert_formats: Vec<ExpertFormat>,
    pub text_payload_bytes: u64,
    pub vision_payload_bytes: u64,
    pub source_payload_bytes: u64,
    pub largest_tensor_bytes: u64,
    /// Conservative explicit residency: packed experts stay packed; other BF16
    /// tensors may be retained as F32, including host normalization vectors.
    pub resident_payload_allowance: u64,
    /// Residency plus one source upload and one native/cast representation.
    /// Metadata/allocator/process overhead is separate from this allowance.
    pub loading_payload_allowance: u64,
}

impl ValidatedInventory {
    /// Only expert matrices and per-block scales are paged. Retain the full
    /// dense upload overlap, outer metadata and 256 MiB for routed staging.
    pub fn streamed_allowances(&self) -> crate::Result<(u64, u64)> {
        let mut paged = 0u64;
        for (name, t) in &self.tensors {
            if name.starts_with("model.llm.")
                && name.contains(".mlp.experts.")
                && (name.ends_with("_weight") || name.ends_with("_weight_scale"))
            {
                paged = paged
                    .checked_add(t.payload_bytes()?)
                    .ok_or("expert size overflow")?;
            }
        }
        let bound = |value: u64| {
            value
                .checked_sub(paged)
                .and_then(|n| n.checked_add(256 * 1024 * 1024))
                .ok_or("invalid expert allowance")
        };
        Ok((
            bound(self.resident_payload_allowance)?,
            bound(self.loading_payload_allowance)?,
        ))
    }
}

pub struct Checkpoint {
    modified: std::time::SystemTime,
    file: File,
    base: u64,
    size: u64,
    tensors: BTreeMap<String, TensorInfo>,
}

struct Header(BTreeMap<String, TensorInfo>);
impl<'de> Deserialize<'de> for Header {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        struct HeaderVisitor;
        impl<'de> Visitor<'de> for HeaderVisitor {
            type Value = Header;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a checkpoint tensor object with unique names")
            }
            fn visit_map<M: MapAccess<'de>>(
                self,
                mut map: M,
            ) -> std::result::Result<Header, M::Error> {
                let mut values = BTreeMap::new();
                let mut metadata_seen = false;
                while let Some(k) = map.next_key::<String>()? {
                    if k == "__metadata__" {
                        if metadata_seen {
                            return Err(serde::de::Error::custom("duplicate metadata"));
                        }
                        metadata_seen = true;
                        let _: BTreeMap<String, String> = map.next_value()?;
                        continue;
                    }
                    let v: TensorInfo = map.next_value()?;
                    if values.len() >= MAX_TENSORS || values.insert(k, v).is_some() {
                        return Err(serde::de::Error::custom(
                            "duplicate tensor name or excessive tensor count",
                        ));
                    }
                }
                Ok(Header(values))
            }
        }
        d.deserialize_map(HeaderVisitor)
    }
}

impl Checkpoint {
    pub fn open(path: &Path) -> crate::Result<Self> {
        let mut file = File::open(path)?;
        let modified = file.metadata()?.modified()?;
        let size = file.metadata()?.len();
        let mut prefix = [0; 8];
        file.read_exact(&mut prefix)?;
        let n = u64::from_le_bytes(prefix);
        let base = n.checked_add(8).ok_or("header offset overflow")?;
        if n == 0 || n > MAX_HEADER_BYTES || base > size {
            return Err("invalid safetensors header size".into());
        }
        let mut bytes = vec![0; usize::try_from(n)?];
        file.read_exact(&mut bytes)?;
        let Header(tensors) = serde_json::from_slice(&bytes)?;
        if tensors.is_empty() {
            return Err("checkpoint has no tensors".into());
        }
        let mut ranges = Vec::with_capacity(tensors.len());
        for (name, t) in &tensors {
            let [start, end] = t.data_offsets;
            if start > end || end > size - base || t.payload_bytes()? != end - start {
                return Err(format!(
                    "invalid tensor payload range or incomplete checkpoint: {name}"
                )
                .into());
            }
            ranges.push((start, end));
        }
        ranges.sort_unstable();
        let mut end = 0;
        for (start, next) in ranges {
            if start != end {
                return Err("overlapping or noncontiguous tensor payloads".into());
            }
            end = next;
        }
        if end != size - base {
            return Err("unindexed trailing checkpoint bytes".into());
        }
        Ok(Self {
            modified,
            file,
            base,
            size,
            tensors,
        })
    }
    pub fn info(&self, name: &str) -> crate::Result<&TensorInfo> {
        self.tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor {name}").into())
    }
    pub fn validate_model(&self, config: &Config) -> crate::Result<ValidatedInventory> {
        validate_inventory(config, &self.tensors)
    }
    pub fn bytes(&mut self, name: &str, limit: u64) -> crate::Result<Vec<u8>> {
        self.bytes_with_cancel(name, limit, &mut || false)
    }
    /// Read/initialize in bounded chunks so native model loading can observe
    /// the scheduler's cancellation handle while uploading large matrices.
    pub fn bytes_with_cancel(
        &mut self,
        name: &str,
        limit: u64,
        cancelled: &mut dyn FnMut() -> bool,
    ) -> crate::Result<Vec<u8>> {
        if cancelled() {
            return Err("Inkling checkpoint read cancelled".into());
        }
        let [start, end] = self.info(name)?.data_offsets;
        let n = end.checked_sub(start).ok_or("invalid tensor range")?;
        if n > limit {
            return Err(format!("tensor {name} exceeds upload allowance").into());
        }
        if self.file.metadata()?.len() != self.size {
            return Err("checkpoint length changed after validation".into());
        }
        let mut out = Vec::new();
        out.try_reserve_exact(usize::try_from(n)?)?;
        self.file.seek(SeekFrom::Start(
            self.base.checked_add(start).ok_or("tensor seek overflow")?,
        ))?;
        let length = usize::try_from(n)?;
        while out.len() < length {
            if cancelled() {
                return Err("Inkling checkpoint read cancelled".into());
            }
            let start = out.len();
            let end = start.saturating_add(1024 * 1024).min(length);
            out.resize(end, 0);
            self.file.read_exact(&mut out[start..end])?;
        }
        if cancelled() {
            return Err("Inkling checkpoint read cancelled".into());
        }
        Ok(out)
    }
    /// Gather complete first-axis rows on the same validated file handle.
    pub(crate) fn expert_rows(&mut self, name: &str, ids: &[u32]) -> crate::Result<Vec<u8>> {
        let t = self.info(name)?;
        let count = *t.shape.first().ok_or("missing expert axis")?;
        let [start, end] = t.data_offsets;
        let stride = usize::try_from(end.checked_sub(start).ok_or("invalid expert range")?)?
            .checked_div(count)
            .ok_or("zero experts")?;
        let size = stride
            .checked_mul(ids.len())
            .ok_or("expert read overflow")?;
        let meta = self.file.metadata()?;
        if stride == 0
            || size > 64 * 1024 * 1024
            || meta.len() != self.size
            || meta.modified()? != self.modified
        {
            return Err("invalid expert read".into());
        }
        let mut bytes = vec![0; size];
        for (index, &id) in ids.iter().enumerate() {
            let offset = index * stride;
            if index > 0 && ids[index - 1] == id {
                bytes.copy_within(offset - stride..offset, offset);
                continue;
            }
            let buf = &mut bytes[offset..offset + stride];
            if id as usize >= count {
                return Err("expert index outside checkpoint".into());
            }
            self.file.seek(SeekFrom::Start(
                self.base + start + id as u64 * stride as u64,
            ))?;
            self.file.read_exact(buf)?;
        }
        if self.file.metadata()?.modified()? != self.modified {
            return Err("checkpoint changed during expert read".into());
        }
        Ok(bytes)
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }
}

fn mul(a: usize, b: usize) -> crate::Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| "tensor dimension overflow".into())
}
fn push(
    expected: &mut BTreeMap<String, (&'static str, Vec<usize>)>,
    name: String,
    dtype: &'static str,
    shape: &[usize],
) -> crate::Result<()> {
    if shape.iter().any(|&n| n == 0 || i32::try_from(n).is_err()) {
        return Err(format!("tensor {name} exceeds native dimension limits").into());
    }
    let t = TensorInfo {
        dtype: dtype.into(),
        shape: shape.into(),
        data_offsets: [0, 0],
    };
    t.payload_bytes()?;
    if expected.insert(name, (dtype, shape.into())).is_some() {
        return Err("duplicate expected tensor name".into());
    }
    Ok(())
}

/// Validate all original-checkpoint text and vision tensors without reading their
/// multi-gigabyte payloads. File/range validity is additionally enforced by open.
/// Exact model revision and payload hashes remain the artifact policy's job.
pub fn validate_inventory(
    config: &Config,
    tensors: &BTreeMap<String, TensorInfo>,
) -> crate::Result<ValidatedInventory> {
    config.validate()?;
    let c = &config.text_config;
    let v = &config.vision_config;
    let h = c.hidden_size;
    let m = c.intermediate_size;
    let mut expected = BTreeMap::new();
    let mut formats = Vec::with_capacity(c.num_hidden_layers);
    for name in ["embed.weight", "unembed.weight"] {
        push(
            &mut expected,
            format!("model.llm.{name}"),
            "BF16",
            &[c.vocab_size, h],
        )?;
    }
    for name in ["embed_norm.weight", "norm.weight"] {
        push(&mut expected, format!("model.llm.{name}"), "BF16", &[h])?;
    }
    push(
        &mut expected,
        "model.llm.attn_res.output_query".into(),
        "F32",
        &[h],
    )?;
    let loop_rows = mul(c.loop_config.core_end - c.loop_config.core_start, 2)?;
    for name in [
        "middle_cycle_cross_pass_queries",
        "middle_cycle_cross_pass_kv_queries",
    ] {
        push(
            &mut expected,
            format!("model.llm.{name}"),
            "F32",
            &[loop_rows, h],
        )?;
    }
    for i in 0..c.num_hidden_layers {
        let p = format!("model.llm.layers.{i}");
        let a = format!("{p}.attn");
        let local = c.local_layer_ids.contains(&i);
        let (heads, kvheads, dim, extent) = if local {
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
        let q = mul(heads, dim)?;
        let kv = mul(kvheads, dim)?;
        for (name, shape) in [
            ("wq_du.weight", vec![q, h]),
            ("wk_dv.weight", vec![kv, h]),
            ("wv_dv.weight", vec![kv, h]),
            ("wo_ud.weight", vec![h, q]),
            ("gate_attn.weight", vec![q, h]),
            ("attn_sink_proj.weight", vec![heads, h]),
            ("wr_du.weight", vec![mul(heads, c.d_rel)?, h]),
            ("q_l2_clip.scale", vec![heads, dim]),
            ("rel_l2_clip.scale", vec![heads, c.d_rel]),
            ("rel_logits_proj.proj", vec![c.d_rel, extent]),
        ] {
            push(&mut expected, format!("{a}.{name}"), "BF16", &shape)?;
        }
        for prefix in ["k_sconv", "v_sconv"] {
            if local {
                push(
                    &mut expected,
                    format!("{a}.{prefix}.weight"),
                    "BF16",
                    &[kv, 1, c.sconv_kernel_size],
                )?;
            } else {
                push(
                    &mut expected,
                    format!("{a}.{prefix}.static_w"),
                    "BF16",
                    &[c.sconv_kernel_size, kv],
                )?;
                push(
                    &mut expected,
                    format!("{a}.{prefix}.weight_proj"),
                    "BF16",
                    &[mul(kvheads, c.sconv_kernel_size)?, h],
                )?;
            }
        }
        for name in ["attn_sconv.weight", "mlp_sconv.weight"] {
            push(
                &mut expected,
                format!("{p}.{name}"),
                "BF16",
                &[h, 1, c.sconv_kernel_size],
            )?;
        }
        for name in if local {
            &["attn_norm.weight", "mlp_norm.weight"][..]
        } else {
            &[
                "q_input_norm.weight",
                "k_input_norm.weight",
                "v_input_norm.weight",
                "mlp_norm.weight",
            ][..]
        } {
            push(&mut expected, format!("{p}.{name}"), "BF16", &[h])?;
        }
        if i > 0 {
            push(
                &mut expected,
                format!("model.llm.attn_res.attn_queries.{}", i - 1),
                "F32",
                &if local { vec![h] } else { vec![3, h] },
            )?;
        }
        push(
            &mut expected,
            format!("model.llm.attn_res.mlp_queries.{i}"),
            "F32",
            &[h],
        )?;
        push(
            &mut expected,
            format!("{p}.mlp.gate.weight"),
            "BF16",
            &[c.n_routed_experts, h],
        )?;
        push(
            &mut expected,
            format!("{p}.mlp.gate.bias"),
            "F32",
            &[c.n_routed_experts],
        )?;
        if (c.loop_config.core_start..c.loop_config.core_end).contains(&i) {
            for controller in ["attn", "k", "v", "mlp"] {
                for (name, shape) in [
                    ("down_weight", vec![c.loop_config.gate_rank, mul(h, 2)?]),
                    ("forget_weight", vec![h, c.loop_config.gate_rank]),
                    ("gain_weight", vec![h, c.loop_config.gate_rank]),
                ] {
                    push(
                        &mut expected,
                        format!("{p}.controllers.{controller}.{name}"),
                        "BF16",
                        &shape,
                    )?;
                }
            }
        }
        let prefix = format!("{p}.mlp.experts");
        let format = match tensors
            .get(&format!("{prefix}.w13_weight"))
            .map(|t| t.dtype.as_str())
        {
            Some("U8") => ExpertFormat::Nvfp4,
            Some("F8_E4M3") => ExpertFormat::Mxfp8,
            _ => return Err(format!("missing or unsupported expert weight in layer {i}").into()),
        };
        formats.push(format);
        let (dtype, scale_dtype, pack, group) = match format {
            ExpertFormat::Nvfp4 => ("U8", "F8_E4M3", 2, 16),
            ExpertFormat::Mxfp8 => ("F8_E4M3", "U8", 1, 32),
        };
        for (name, rows, columns) in [("w13", mul(m, 2)?, h), ("w2", h, m)] {
            if !columns.is_multiple_of(group) {
                return Err(format!("layer {i} expert input is not group-aligned").into());
            }
            push(
                &mut expected,
                format!("{prefix}.{name}_weight"),
                dtype,
                &[c.n_routed_experts, rows, columns / pack],
            )?;
            push(
                &mut expected,
                format!("{prefix}.{name}_weight_scale"),
                scale_dtype,
                &[c.n_routed_experts, rows, columns / group],
            )?;
            if format == ExpertFormat::Nvfp4 {
                push(
                    &mut expected,
                    format!("{prefix}.{name}_weight_amax"),
                    "F32",
                    &[c.n_routed_experts],
                )?;
                push(
                    &mut expected,
                    format!("{prefix}.{name}_weight_outer_scale_denominator"),
                    "F32",
                    &[1],
                )?;
            }
        }
    }
    let vh = v.hidden_size;
    let vi = config.vision_intermediate_size()?;
    let patch = mul(mul(v.native_patch_size, v.native_patch_size)?, 3)?;
    for name in ["class_embedding", "cls_position_embedding"] {
        push(
            &mut expected,
            format!("model.visual.backbone.embeddings.{name}"),
            "BF16",
            &[vh],
        )?;
    }
    push(
        &mut expected,
        "model.visual.backbone.embeddings.patch_embedding.weight".into(),
        "BF16",
        &[vh, patch],
    )?;
    push(
        &mut expected,
        "model.visual.backbone.embeddings.position_embedding".into(),
        "BF16",
        &[mul(v.posemb_grid_size, v.posemb_grid_size)?, vh],
    )?;
    for suffix in ["weight", "bias"] {
        push(
            &mut expected,
            format!("model.visual.backbone.ln_pre.{suffix}"),
            "BF16",
            &[vh],
        )?;
    }
    let merged = mul(mul(v.adapter_merge_size, v.adapter_merge_size)?, vh)?;
    push(
        &mut expected,
        "model.visual.proj_in.weight".into(),
        "BF16",
        &[v.projection_hidden_dim, merged],
    )?;
    push(
        &mut expected,
        "model.visual.proj_out.weight".into(),
        "BF16",
        &[h, v.projection_hidden_dim],
    )?;
    for i in 0..v.num_hidden_layers {
        let p = format!("model.visual.backbone.layers.{i}");
        for name in [
            "ln_1.weight",
            "ln_1.bias",
            "ln_2.weight",
            "ln_2.bias",
            "ls_1.gamma",
            "ls_2.gamma",
        ] {
            push(&mut expected, format!("{p}.{name}"), "BF16", &[vh])?;
        }
        for name in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            push(
                &mut expected,
                format!("{p}.self_attn.{name}.weight"),
                "BF16",
                &[vh, vh],
            )?;
            push(
                &mut expected,
                format!("{p}.self_attn.{name}.bias"),
                "BF16",
                &[vh],
            )?;
        }
        for (name, shape) in [
            ("c_fc.weight", vec![vi, vh]),
            ("c_fc.bias", vec![vi]),
            ("c_proj.weight", vec![vh, vi]),
            ("c_proj.bias", vec![vh]),
        ] {
            push(&mut expected, format!("{p}.mlp.{name}"), "BF16", &shape)?;
        }
    }
    if tensors.len() != expected.len() {
        return Err(format!(
            "unexpected checkpoint tensor count: expected {}, got {}",
            expected.len(),
            tensors.len()
        )
        .into());
    }
    let mut text = 0u64;
    let mut vision = 0u64;
    let mut resident = 0u64;
    let mut largest = 0u64;
    for (name, (dtype, shape)) in expected {
        let t = tensors
            .get(&name)
            .ok_or_else(|| format!("missing required tensor {name}"))?;
        if t.dtype != dtype || t.shape != shape {
            return Err(format!(
                "tensor {name}: expected {dtype} {shape:?}, got {} {:?}",
                t.dtype, t.shape
            )
            .into());
        }
        let n = t.payload_bytes()?;
        let is_text = name.starts_with("model.llm.");
        let sum = if is_text { &mut text } else { &mut vision };
        *sum = sum.checked_add(n).ok_or("inventory byte overflow")?;
        if is_text {
            let cast_to_f32 = dtype == "BF16"
                && (name == "model.llm.unembed.weight"
                    || name.contains(".mlp.gate.weight")
                    || name.contains(".attn_sconv.")
                    || name.contains(".mlp_sconv.")
                    || name.contains(".k_sconv.")
                    || name.contains(".v_sconv.")
                    || name.ends_with(".forget_weight")
                    || name.ends_with(".gain_weight"));
            let expanded = if cast_to_f32 {
                n.checked_mul(2).ok_or("expanded tensor byte overflow")?
            } else {
                n
            };
            resident = resident
                .checked_add(expanded)
                .ok_or("resident byte overflow")?;
            largest = largest.max(n);
        }
    }
    let source = text.checked_add(vision).ok_or("source byte overflow")?;
    let loading = resident
        .checked_add(largest.checked_mul(3).ok_or("upload overlap overflow")?)
        .ok_or("loading overlap overflow")?;
    Ok(ValidatedInventory {
        tensors: tensors.clone(),
        expert_formats: formats,
        text_payload_bytes: text,
        vision_payload_bytes: vision,
        source_payload_bytes: source,
        largest_tensor_bytes: largest,
        resident_payload_allowance: resident,
        loading_payload_allowance: loading,
    })
}
