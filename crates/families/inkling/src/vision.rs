//! Native Inkling image preprocessing and encoder. The contract follows pinned
//! Transformers 4d486205a390655c6e9706e7ad2ecb70c6433a6e, Inkling2ImageProcessor
//! and Inkling2VisionModel (Apache-2.0). Image pixels and position metadata are
//! host data; encoder activations remain on the explicitly supplied MLX stream.
use crate::{
    Result,
    checkpoint::Checkpoint,
    config::VisionConfig,
    native::{TensorOps, call, upload},
};
use mlx_ffi::{Array, DType, Stream, bindings as sys};

fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| "vision dimension overflow".into())
}
fn add(a: usize, b: usize) -> Result<usize> {
    a.checked_add(b)
        .ok_or_else(|| "vision dimension overflow".into())
}
fn cancelled(cancel: &mut dyn FnMut() -> bool) -> Result<()> {
    if cancel() {
        Err("Inkling vision cancelled".into())
    } else {
        Ok(())
    }
}

/// One image in upstream language-token tile order, NHWC per tile. Padding is
/// the normalized -1 sentinel on the original 0..255 pixel scale.
#[derive(Clone, Debug)]
pub struct PreprocessedImage {
    pub pixel_values: Vec<f32>,
    pub rows: usize,
    pub columns: usize,
    pub tile_size: usize,
}
impl PreprocessedImage {
    pub fn image_tokens(&self) -> Result<usize> {
        mul(self.rows, self.columns)
    }
    pub fn grid_thw(&self) -> [usize; 3] {
        [1, self.rows, self.columns]
    }
}

/// Convert raw interleaved RGB/RGBA pixels. The upstream processor does not
/// resize: it pads to 40x40 language-token tiles. RGBA uses its exact integer
/// checkerboard alpha composite (8-pixel squares, backgrounds 204 and 153).
#[allow(clippy::too_many_arguments)]
pub fn preprocess_pixels(
    pixels: &[u8],
    width: usize,
    height: usize,
    channels: usize,
    max_pixels: usize,
    max_image_tokens: usize,
    cancel: &mut dyn FnMut() -> bool,
) -> Result<PreprocessedImage> {
    cancelled(cancel)?;
    if width == 0 || height == 0 || width > 4096 || height > 4096 || !matches!(channels, 3 | 4) {
        return Err("unsupported Inkling image dimensions or channels".into());
    }
    let count = mul(width, height)?;
    if count > max_pixels || pixels.len() != mul(count, channels)? {
        return Err("image pixels exceed allowance or byte count differs".into());
    }
    let tile = 40usize;
    let rows = height.div_ceil(tile);
    let columns = width.div_ceil(tile);
    let tokens = mul(rows, columns)?;
    if tokens > max_image_tokens {
        return Err("image token count exceeds allowance".into());
    }
    let n = mul(mul(mul(tokens, tile)?, tile)?, 3)?;
    let mut out = Vec::new();
    out.try_reserve_exact(n)?;
    for row in 0..rows {
        cancelled(cancel)?;
        for column in 0..columns {
            for dy in 0..tile {
                for dx in 0..tile {
                    let y = row * tile + dy;
                    let x = column * tile + dx;
                    for channel in 0..3 {
                        let value = if y >= height || x >= width {
                            -1.0
                        } else {
                            let offset = (y * width + x) * channels;
                            let p = u32::from(pixels[offset + channel]);
                            if channels == 4 {
                                let alpha = u32::from(pixels[offset + 3]);
                                let background = if ((y / 8) + (x / 8)).is_multiple_of(2) {
                                    204
                                } else {
                                    153
                                };
                                ((p * alpha + background * (255 - alpha) + 127) / 255) as f32
                            } else {
                                p as f32
                            }
                        };
                        // Torchvision fuses rescale with normalization into mean/std
                        // on the original pixel scale (both equal to 127.5).
                        out.push((value - 127.5) / 127.5);
                    }
                }
            }
        }
    }
    Ok(PreprocessedImage {
        pixel_values: out,
        rows,
        columns,
        tile_size: tile,
    })
}

/// Caller-selected limits; no encoder quadratic allocation is silently admitted.
#[derive(Clone, Copy, Debug)]
pub struct VisionLimits {
    pub max_image_tokens: usize,
    pub max_workspace_bytes: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct VisionPayloadPlan {
    pub image_tokens: usize,
    pub encoder_tokens: usize,
    pub preprocessed_bytes: u64,
    pub attention_bytes: u64,
    pub activation_bytes: u64,
    pub total_workspace_bytes: u64,
}

pub fn payload_plan(config: &VisionConfig, image: &PreprocessedImage) -> Result<VisionPayloadPlan> {
    validate_config(config)?;
    let image_tokens = image.image_tokens()?;
    let merge = config.adapter_merge_size;
    let encoder_tokens = add(mul(image_tokens, mul(merge, merge)?)?, 1)?;
    let h = config.hidden_size;
    let vi = vision_mlp_width(config)?;
    let pixels = mul(image.pixel_values.len(), 4)?;
    // Scores, scaled scores, softmax and cast/workspace overlap for all heads.
    let attention = mul(
        mul(
            mul(encoder_tokens, encoder_tokens)?,
            config.num_attention_heads,
        )?,
        16,
    )?;
    // Q/K/V/output plus normalization, residual and cast intermediates; FFN
    // input/output overlap is charged separately. Layers are evaluated in turn.
    let activations = add(
        mul(mul(encoder_tokens, h)?, 48)?,
        mul(mul(encoder_tokens, vi)?, 16)?,
    )?;
    let positions = mul(mul(encoder_tokens, h / config.num_attention_heads)?, 12)?;
    let projected = mul(mul(image_tokens, config.text_hidden_size)?, 8)?;
    let total = add(
        add(add(pixels, attention)?, activations)?,
        add(positions, projected)?,
    )?;
    Ok(VisionPayloadPlan {
        image_tokens,
        encoder_tokens,
        preprocessed_bytes: u64::try_from(pixels)?,
        attention_bytes: u64::try_from(attention)?,
        activation_bytes: u64::try_from(activations)?,
        total_workspace_bytes: u64::try_from(total)?,
    })
}
fn vision_mlp_width(c: &VisionConfig) -> Result<usize> {
    let width = c.hidden_size as f64 * c.mlp_ratio;
    if !width.is_finite() || width < 1. || width.fract() != 0. || width > i32::MAX as f64 {
        return Err("invalid vision MLP width".into());
    }
    Ok(width as usize)
}
fn validate_config(c: &VisionConfig) -> Result<()> {
    if [
        c.hidden_size,
        c.num_attention_heads,
        c.num_hidden_layers,
        c.posemb_grid_size,
        c.text_hidden_size,
        c.projection_hidden_dim,
    ]
    .into_iter()
    .any(|n| n == 0 || i32::try_from(n).is_err())
    {
        return Err("vision configuration exceeds native dimension limits".into());
    }
    if c.model_type != "inkling2_vision"
        || c.projector_bias
        || c.native_patch_size != 20
        || c.adapter_merge_size != 2
        || c.hidden_size == 0
        || c.num_attention_heads == 0
        || !c.hidden_size.is_multiple_of(c.num_attention_heads.max(1))
        || !(c.hidden_size / c.num_attention_heads.max(1)).is_multiple_of(4)
        || c.num_hidden_layers == 0
        || c.num_hidden_layers > 1024
        || c.posemb_grid_size == 0
        || c.text_hidden_size == 0
        || c.projection_hidden_dim == 0
        || !c.layer_norm_eps.is_finite()
        || c.layer_norm_eps <= 0.
    {
        return Err("unsupported Inkling vision configuration".into());
    }
    vision_mlp_width(c)?;
    mul(c.posemb_grid_size, c.posemb_grid_size)?;
    Ok(())
}

struct Dense {
    weight: Array,
    bias: Option<Array>,
}
impl Dense {
    fn load(
        cp: &mut Checkpoint,
        prefix: &str,
        input: usize,
        output: usize,
        bias: bool,
        s: &Stream,
        cancel: &mut dyn FnMut() -> bool,
    ) -> Result<Self> {
        let weight = checked_tensor(cp, &format!("{prefix}.weight"), &[output, input], s, cancel)?;
        let bias = if bias {
            Some(checked_tensor(
                cp,
                &format!("{prefix}.bias"),
                &[output],
                s,
                cancel,
            )?)
        } else {
            None
        };
        Ok(Self { weight, bias })
    }
    fn apply(&self, x: &Array, t: &TensorOps<'_>) -> Result<Array> {
        if x.shape().last() != self.weight.shape().get(1) {
            return Err("vision linear width mismatch".into());
        }
        let x = t.bf16(x)?;
        if let Some(bias) = &self.bias {
            let transpose = t.transpose(&self.weight, &[1, 0])?;
            // SAFETY: validated rank-two geometry, live operands and stream.
            call(|out| unsafe {
                sys::mlx_addmm(
                    out,
                    bias.as_raw(),
                    x.as_raw(),
                    transpose.as_raw(),
                    1.,
                    1.,
                    t.0.as_raw(),
                )
            })
        } else {
            t.linear(&x, &self.weight)
        }
    }
    fn arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
        out.push(&self.weight);
        if let Some(b) = &self.bias {
            out.push(b);
        }
    }
}
struct LayerNorm {
    weight: Array,
    bias: Array,
}
impl LayerNorm {
    fn load(
        cp: &mut Checkpoint,
        prefix: &str,
        width: usize,
        s: &Stream,
        cancel: &mut dyn FnMut() -> bool,
    ) -> Result<Self> {
        Ok(Self {
            weight: checked_tensor(cp, &format!("{prefix}.weight"), &[width], s, cancel)?,
            bias: checked_tensor(cp, &format!("{prefix}.bias"), &[width], s, cancel)?,
        })
    }
    fn apply(&self, x: &Array, eps: f32, t: &TensorOps<'_>) -> Result<Array> {
        // SAFETY: norm parameters match the validated model hidden width.
        call(|out| unsafe {
            sys::mlx_fast_layer_norm(
                out,
                x.as_raw(),
                self.weight.as_raw(),
                self.bias.as_raw(),
                eps,
                t.0.as_raw(),
            )
        })
    }
    fn arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
        out.extend([&self.weight, &self.bias]);
    }
}
struct VisionLayer {
    q: Dense,
    k: Dense,
    v: Dense,
    output: Dense,
    before: LayerNorm,
    after: LayerNorm,
    lambda1: Array,
    lambda2: Array,
    fc1: Dense,
    fc2: Dense,
}

/// One loaded native encoder. Original checkpoint and canonical-HF oracle
/// constructors share identical execution; only source tensor names differ.
pub struct VisionModel {
    config: VisionConfig,
    patch: Dense,
    position: Array,
    class: Array,
    class_position: Array,
    pre_norm: LayerNorm,
    layers: Vec<VisionLayer>,
    proj_in: Dense,
    proj_out: Dense,
}
fn checked_tensor(
    cp: &mut Checkpoint,
    name: &str,
    shape: &[usize],
    _s: &Stream,
    cancel: &mut dyn FnMut() -> bool,
) -> Result<Array> {
    let info = cp.info(name)?;
    if info.dtype != "BF16" || info.shape != shape {
        return Err(format!("vision tensor {name} has unexpected shape/dtype").into());
    }
    cancelled(cancel)?;
    let length = info.payload_bytes()?;
    let bytes = cp.bytes_with_cancel(name, length, cancel)?;
    let array = upload(&bytes, shape, DType::BFloat16)?;
    array.eval()?;
    cancelled(cancel)?;
    Ok(array)
}
impl VisionModel {
    pub fn load(
        cp: &mut Checkpoint,
        config: &VisionConfig,
        s: &Stream,
        cancel: &mut dyn FnMut() -> bool,
    ) -> Result<Self> {
        Self::load_named(cp, config, s, cancel, false)
    }
    /// Canonical HF names are used by the independent, pinned tiny-model oracle.
    pub fn from_canonical_checkpoint(
        cp: &mut Checkpoint,
        config: &VisionConfig,
        s: &Stream,
        cancel: &mut dyn FnMut() -> bool,
    ) -> Result<Self> {
        Self::load_named(cp, config, s, cancel, true)
    }
    fn load_named(
        cp: &mut Checkpoint,
        config: &VisionConfig,
        s: &Stream,
        cancel: &mut dyn FnMut() -> bool,
        canonical: bool,
    ) -> Result<Self> {
        validate_config(config)?;
        cancelled(cancel)?;
        let prefix = if canonical {
            ""
        } else {
            "model.visual.backbone."
        };
        let h = config.hidden_size;
        let name = |suffix: &str| format!("{prefix}{suffix}");
        let patch = Dense::load(
            cp,
            &name("embeddings.patch_embedding"),
            mul(mul(config.native_patch_size, config.native_patch_size)?, 3)?,
            h,
            false,
            s,
            cancel,
        )?;
        let side = config.posemb_grid_size;
        // Upstream conversion_mapping renames this parameter without a
        // transpose. The real 1024x1024 square table otherwise hides a layout
        // mistake; the independent tiny fixture deliberately has 16x32 shape.
        let position = checked_tensor(
            cp,
            &name(if canonical {
                "embeddings.position_embedding.weight"
            } else {
                "embeddings.position_embedding"
            }),
            &[mul(side, side)?, h],
            s,
            cancel,
        )?;
        let class = checked_tensor(cp, &name("embeddings.class_embedding"), &[h], s, cancel)?;
        let class_position = checked_tensor(
            cp,
            &name("embeddings.cls_position_embedding"),
            &[h],
            s,
            cancel,
        )?;
        let pre_norm = LayerNorm::load(
            cp,
            &name(if canonical { "pre_layernorm" } else { "ln_pre" }),
            h,
            s,
            cancel,
        )?;
        let mlp_width = vision_mlp_width(config)?;
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            cancelled(cancel)?;
            let p = format!("{prefix}layers.{i}");
            let linear = |cp: &mut Checkpoint,
                          suffix: &str,
                          input,
                          output,
                          bias,
                          cancel: &mut dyn FnMut() -> bool| {
                Dense::load(cp, &format!("{p}.{suffix}"), input, output, bias, s, cancel)
            };
            layers.push(VisionLayer {
                q: linear(cp, "self_attn.q_proj", h, h, true, cancel)?,
                k: linear(cp, "self_attn.k_proj", h, h, true, cancel)?,
                v: linear(cp, "self_attn.v_proj", h, h, true, cancel)?,
                output: linear(cp, "self_attn.out_proj", h, h, true, cancel)?,
                before: LayerNorm::load(
                    cp,
                    &format!(
                        "{p}.{}",
                        if canonical {
                            "layernorm_before"
                        } else {
                            "ln_1"
                        }
                    ),
                    h,
                    s,
                    cancel,
                )?,
                after: LayerNorm::load(
                    cp,
                    &format!("{p}.{}", if canonical { "layernorm_after" } else { "ln_2" }),
                    h,
                    s,
                    cancel,
                )?,
                lambda1: checked_tensor(
                    cp,
                    &format!("{p}.{}", if canonical { "lambda_1" } else { "ls_1.gamma" }),
                    &[h],
                    s,
                    cancel,
                )?,
                lambda2: checked_tensor(
                    cp,
                    &format!("{p}.{}", if canonical { "lambda_2" } else { "ls_2.gamma" }),
                    &[h],
                    s,
                    cancel,
                )?,
                fc1: linear(
                    cp,
                    if canonical { "mlp.fc1" } else { "mlp.c_fc" },
                    h,
                    mlp_width,
                    true,
                    cancel,
                )?,
                fc2: linear(
                    cp,
                    if canonical { "mlp.fc2" } else { "mlp.c_proj" },
                    mlp_width,
                    h,
                    true,
                    cancel,
                )?,
            });
        }
        let merged = mul(
            mul(config.adapter_merge_size, config.adapter_merge_size)?,
            h,
        )?;
        let proj_in = Dense::load(
            cp,
            if canonical {
                "merger.linear_1"
            } else {
                "model.visual.proj_in"
            },
            merged,
            config.projection_hidden_dim,
            false,
            s,
            cancel,
        )?;
        let proj_out = Dense::load(
            cp,
            if canonical {
                "merger.linear_2"
            } else {
                "model.visual.proj_out"
            },
            config.projection_hidden_dim,
            config.text_hidden_size,
            false,
            s,
            cancel,
        )?;
        cancelled(cancel)?;
        Ok(Self {
            config: config.clone(),
            patch,
            position,
            class,
            class_position,
            pre_norm,
            layers,
            proj_in,
            proj_out,
        })
    }
    pub fn weight_buffer_bytes(&self) -> Result<u64> {
        let mut arrays = vec![&self.position, &self.class, &self.class_position];
        self.patch.arrays(&mut arrays);
        self.pre_norm.arrays(&mut arrays);
        self.proj_in.arrays(&mut arrays);
        self.proj_out.arrays(&mut arrays);
        for l in &self.layers {
            for d in [&l.q, &l.k, &l.v, &l.output, &l.fc1, &l.fc2] {
                d.arrays(&mut arrays);
            }
            l.before.arrays(&mut arrays);
            l.after.arrays(&mut arrays);
            arrays.extend([&l.lambda1, &l.lambda2]);
        }
        Ok(u64::try_from(mlx_ffi::memory::array_buffer_bytes(
            &arrays,
        )?)?)
    }
    pub fn encode(
        &self,
        image: &PreprocessedImage,
        limits: VisionLimits,
        s: &Stream,
        cancel: &mut dyn FnMut() -> bool,
    ) -> Result<Array> {
        cancelled(cancel)?;
        let c = &self.config;
        let plan = payload_plan(c, image)?;
        if image.tile_size != mul(c.native_patch_size, c.adapter_merge_size)?
            || image.rows == 0
            || image.columns == 0
            || image.pixel_values.len()
                != mul(
                    mul(mul(plan.image_tokens, image.tile_size)?, image.tile_size)?,
                    3,
                )?
            || image.pixel_values.iter().any(|x| !x.is_finite())
        {
            return Err("invalid preprocessed image geometry/pixels".into());
        }
        if plan.image_tokens > limits.max_image_tokens
            || plan.total_workspace_bytes > limits.max_workspace_bytes
        {
            return Err("vision encoder exceeds admitted image/workspace allowance".into());
        }
        let t = TensorOps::diagnostic(s);
        let n = plan.encoder_tokens;
        let h = c.hidden_size;
        let heads = c.num_attention_heads;
        let dim = h / heads;
        let patch = c.native_patch_size;
        let merge = c.adapter_merge_size;
        let raw = Array::from_f32_slice(
            &image.pixel_values,
            &[
                i32::try_from(plan.image_tokens)?,
                i32::try_from(image.tile_size)?,
                i32::try_from(image.tile_size)?,
                3,
            ],
        )?;
        let patches = t.reshape(
            &t.transpose(
                &t.reshape(&raw, &[plan.image_tokens, merge, patch, merge, patch, 3])?,
                &[0, 1, 3, 2, 4, 5],
            )?,
            &[n - 1, mul(mul(patch, patch)?, 3)?],
        )?;
        let mut hidden = self.patch.apply(&patches, &t)?;
        let (indices, weights, cos, sin) = position_metadata(c, image, n, s)?;
        let gathered = t.take(&self.position, &indices, 0)?;
        let positions = t.bf16(&t.sum(&t.mul(&t.f32(&gathered)?, &weights)?, 1, false)?)?;
        hidden = t.add(&hidden, &positions)?;
        let cls = t.reshape(&t.add(&self.class, &self.class_position)?, &[1, h])?;
        hidden = t.concat(&[cls, hidden], 0)?;
        hidden = self.pre_norm.apply(&hidden, c.layer_norm_eps, &t)?;
        for layer in &self.layers {
            cancelled(cancel)?;
            let input = layer.before.apply(&hidden, c.layer_norm_eps, &t)?;
            let q = t.reshape(&layer.q.apply(&input, &t)?, &[n, heads, dim])?;
            let k = t.reshape(&layer.k.apply(&input, &t)?, &[n, heads, dim])?;
            let v = t.transpose(
                &t.reshape(&layer.v.apply(&input, &t)?, &[n, heads, dim])?,
                &[1, 0, 2],
            )?;
            let q = t.transpose(&rotary(&q, &cos, &sin, &t)?, &[1, 0, 2])?;
            let k = t.transpose(&rotary(&k, &cos, &sin, &t)?, &[1, 2, 0])?;
            let scores = t.bf16(&t.scale(&t.matmul(&q, &k)?, (dim as f32).sqrt().recip())?)?;
            let probabilities = t.bf16(&t.softmax(&t.f32(&scores)?, -1)?)?;
            let attended = t.reshape(
                &t.transpose(&t.matmul(&probabilities, &v)?, &[1, 0, 2])?,
                &[n, h],
            )?;
            hidden = t.add(
                &hidden,
                &t.mul(&layer.lambda1, &layer.output.apply(&attended, &t)?)?,
            )?;
            let input = layer.after.apply(&hidden, c.layer_norm_eps, &t)?;
            let mlp = layer
                .fc2
                .apply(&gelu(&layer.fc1.apply(&input, &t)?, &t)?, &t)?;
            hidden = t.add(&hidden, &t.mul(&layer.lambda2, &mlp)?)?;
            // Bound graph lifetime to one evaluated layer instead of retaining
            // all encoder workspaces through the last language projection.
            hidden.eval()?;
            cancelled(cancel)?;
        }
        let patch_states = t.slice(
            &hidden,
            &[1, 0],
            &[i32::try_from(n)?, i32::try_from(h)?],
            &[1, 1],
        )?;
        let merged = t.reshape(
            &patch_states,
            &[plan.image_tokens, mul(mul(merge, merge)?, h)?],
        )?;
        let output = self
            .proj_out
            .apply(&gelu(&self.proj_in.apply(&merged, &t)?, &t)?, &t)?;
        output.eval()?;
        cancelled(cancel)?;
        Ok(output)
    }
}

fn gelu(x: &Array, t: &TensorOps<'_>) -> Result<Array> {
    let x = t.f32(x)?;
    let scaled = t.scale(&x, std::f32::consts::FRAC_1_SQRT_2)?;
    // SAFETY: live native floating array and explicit stream.
    let erf = call(|out| unsafe { sys::mlx_erf(out, scaled.as_raw(), t.0.as_raw()) })?;
    t.bf16(&t.scale(&t.mul(&x, &t.add(&erf, &t.scalar(1.)?)?)?, 0.5)?)
}
fn rotary(x: &Array, cos: &Array, sin: &Array, t: &TensorOps<'_>) -> Result<Array> {
    let dim = *x.shape().last().ok_or("empty rotary shape")?;
    let indices: Vec<u32> = (0..dim)
        .map(|i| u32::try_from(i ^ 1))
        .collect::<std::result::Result<_, _>>()?;
    let signs: Vec<f32> = (0..dim)
        .map(|i| if i % 2 == 0 { -1. } else { 1. })
        .collect();
    let x = t.f32(x)?;
    let swapped = t.take(
        &x,
        &Array::from_u32_slice(&indices, &[i32::try_from(dim)?])?,
        2,
    )?;
    let rotated = t.mul(
        &swapped,
        &Array::from_f32_slice(&signs, &[i32::try_from(dim)?])?,
    )?;
    t.bf16(&t.add(&t.mul(&x, cos)?, &t.mul(&rotated, sin)?)?)
}

fn position_metadata(
    c: &VisionConfig,
    image: &PreprocessedImage,
    n: usize,
    _s: &Stream,
) -> Result<(Array, Array, Array, Array)> {
    let merge = c.adapter_merge_size;
    let ph = mul(image.rows, merge)?;
    let pw = mul(image.columns, merge)?;
    let dim = c.hidden_size / c.num_attention_heads;
    let side = c.posemb_grid_size;
    let mut indices = Vec::with_capacity(mul(n - 1, 4)?);
    let mut weights = Vec::with_capacity(mul(n - 1, 4)?);
    let mut cos = vec![1.; mul(n, dim)?];
    let mut sin = vec![0.; mul(n, dim)?];
    let mut patch_index = 0;
    for br in 0..image.rows {
        for bc in 0..image.columns {
            for ir in 0..merge {
                for ic in 0..merge {
                    let row = br * merge + ir;
                    let column = bc * merge + ic;
                    let axis = |index: usize, size: usize| {
                        let source = (index as f32 + 0.5) * side as f32 / size as f32 - 0.5;
                        let floor = source.floor();
                        let fraction = source - floor;
                        (
                            [
                                (floor as i64).clamp(0, side as i64 - 1) as usize,
                                (floor as i64 + 1).clamp(0, side as i64 - 1) as usize,
                            ],
                            [1. - fraction, fraction],
                        )
                    };
                    let (ht, hw) = axis(row, ph);
                    let (wt, ww) = axis(column, pw);
                    for a in 0..2 {
                        for b in 0..2 {
                            indices.push(u32::try_from(ht[a] * side + wt[b])?);
                            weights.push(hw[a] * ww[b]);
                        }
                    }
                    for pair in 0..dim / 2 {
                        let spatial_dim = dim / 2;
                        let frequency =
                            10000_f32.powf(-(((pair % (dim / 4)) * 2) as f32) / spatial_dim as f32);
                        let coordinate = if pair < dim / 4 { column + 1 } else { row + 1 };
                        let angle = coordinate as f32 * frequency;
                        for j in 0..2 {
                            cos[(patch_index + 1) * dim + 2 * pair + j] = angle.cos();
                            sin[(patch_index + 1) * dim + 2 * pair + j] = angle.sin();
                        }
                    }
                    patch_index += 1;
                }
            }
        }
    }
    Ok((
        Array::from_u32_slice(&indices, &[i32::try_from(n - 1)?, 4])?,
        Array::from_f32_slice(&weights, &[i32::try_from(n - 1)?, 4, 1])?,
        Array::from_f32_slice(&cos, &[i32::try_from(n)?, 1, i32::try_from(dim)?])?,
        Array::from_f32_slice(&sin, &[i32::try_from(n)?, 1, i32::try_from(dim)?])?,
    ))
}
