//! Native array composition of NVFP4 per-token amax and MAE 4/6 selection.
//!
//! This is distinct from MLX's standard NVFP4 quantizer. Scale rounding uses
//! native nearest-codebook selection with ties to even. Numerical input never
//! enters a Rust loop; Rust constructs only fixed format codebooks. This
//! correctness-first composition is not a fused or performance-qualified path.
use super::{
    OperationError, OperationResult, PendingArray, astype, indexing,
    native::{Binary as B, Reduction as R, Unary as U},
};
use crate::{Array, DType, Stream, bindings as sys, execution::ExecutionContext};

/// Native block-scaled floating packed-weight format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackedFloatFormat {
    /// E2M1 values with E4M3FN scales per16 elements.
    Nvfp4,
    /// E2M1 values with UE8M0 scales per32 elements.
    Mxfp4,
    /// E4M3FN values with UE8M0 scales per32 elements.
    Mxfp8,
}

/// Original-checkpoint projection operands. NVFP4 outer metadata is explicit
/// and mandatory; MXFP8 has no substitute outer scale.
pub enum OriginalProjection<'a> {
    /// Original E2M1/E4M3 weights and separate per-expert amax/denominator.
    Nvfp4 {
        /// Row-major uint32 words containing eight E2M1 values each.
        weight: &'a Array,
        /// Row-major E4M3FN scale bytes for16-value blocks.
        scales: &'a Array,
        /// F32 amax vector for the selected expert matrices.
        amax: &'a Array,
        /// Single positive finite F32 outer-scale denominator.
        denominator: &'a Array,
    },
    /// Original E4M3/UE8M0 weights.
    Mxfp8 {
        /// Row-major uint32 words containing four E4M3FN values each.
        weight: &'a Array,
        /// Row-major UE8M0 scale bytes for32-value blocks.
        scales: &'a Array,
    },
}

impl OriginalProjection<'_> {
    /// Quantize activation rows according to their original format, decode
    /// selected packed blocks in F32 and execute native F32 matmul. NVFP4
    /// applies the original combined outer row scale in the GEMM epilogue,
    /// then casts to BF16. Weight values are never prematurely rounded to
    /// BF16. This native composition is not a fused GEMM claim.
    ///
    /// Input is `[rows,K]`; weights are `[N,K/pack]` or selected
    /// `[rows,N,K/pack]`. Returned shape is `[rows,N]`. The caller selects
    /// experts using shared range-proven indices before this operation.
    pub fn apply_bf16(&self, input: &Array, context: &ExecutionContext) -> OperationResult<Array> {
        let stream = context.stream();
        let (weight, scales, format) = match self {
            Self::Nvfp4 { weight, scales, .. } => (*weight, *scales, PackedFloatFormat::Nvfp4),
            Self::Mxfp8 { weight, scales } => (*weight, *scales, PackedFloatFormat::Mxfp8),
        };
        if input.ndim() != 2 || input.size() == 0 || !matches!(weight.ndim(), 2 | 3) {
            return Err(OperationError::InvalidInput(
                "original projection requires activation rows and rank-two or selected rank-three weights",
            ));
        }
        let rows = input.shape()[0];
        let per_row = weight.ndim() == 3;
        if per_row && weight.shape()[0] != rows {
            return Err(OperationError::InvalidInput(
                "selected expert count differs from activation rows",
            ));
        }
        let decoded = dequantize_block_scaled(weight, scales, format, DType::Float32, stream)?;
        if decoded.shape().last() != input.shape().last() {
            return Err(OperationError::InvalidInput(
                "original projection input width differs from decoded weights",
            ));
        }
        let mut nv_outer = None;
        if let Self::Nvfp4 {
            amax, denominator, ..
        } = self
        {
            let count = if per_row { rows } else { 1 };
            if amax.dtype() != DType::Float32
                || amax.shape() != [count]
                || denominator.dtype() != DType::Float32
                || denominator.size() != 1
            {
                return Err(OperationError::InvalidInput(
                    "NVFP4 outer metadata requires F32 per-expert amax and one denominator",
                ));
            }
            let valid_amax = B::LogicalAnd.apply(
                &U::Isfinite.apply(amax, stream)?,
                &B::GreaterEqual.apply(amax, &scalar(0.)?, stream)?,
                stream,
            )?;
            let valid_denominator = B::LogicalAnd.apply(
                &U::Isfinite.apply(denominator, stream)?,
                &B::Greater.apply(denominator, &scalar(0.)?, stream)?,
                stream,
            )?;
            let valid = B::LogicalAnd.apply(
                &R::All.apply(&valid_amax, None, false, stream)?,
                &R::All.apply(&valid_denominator, None, false, stream)?,
                stream,
            )?;
            context.evaluate(std::slice::from_ref(&valid))?;
            if !valid.data_bool()?[0] {
                return Err(OperationError::InvalidInput(
                    "invalid NVFP4 outer metadata values",
                ));
            }
            let denominator = indexing::reshape(denominator, &[], stream)?;
            nv_outer = Some((
                indexing::reshape(amax, &[count as i32, 1], stream)?,
                denominator,
            ));
        }
        let (activation, row_scale) = match format {
            PackedFloatFormat::Nvfp4 => {
                let quantized = nvfp4_mae(input, context)?;
                let (weight_amax, denominator) =
                    nv_outer.ok_or(OperationError::InvalidInput("missing NVFP4 outer scale"))?;
                // Pinned original GPU _row_scales: outer factors belong to
                // the GEMM epilogue, not the decoded F32 input operands.
                let reciprocal = U::Reciprocal.apply(
                    &B::Multiply.apply(&scalar(1536.)?, &denominator, stream)?,
                    stream,
                )?;
                let scale = B::Multiply.apply(
                    &B::Multiply.apply(&quantized.amax, &weight_amax, stream)?,
                    &reciprocal,
                    stream,
                )?;
                (quantized.block_decoded, Some(scale))
            }
            PackedFloatFormat::Mxfp8 => (mxfp8_round_up(input, context)?.decoded, None),
            PackedFloatFormat::Mxfp4 => unreachable!("original projection enum excludes MXFP4"),
        };
        let activation = if per_row {
            indexing::reshape(
                &activation,
                &[rows as i32, 1, input.shape()[1] as i32],
                stream,
            )?
        } else {
            activation
        };
        let transposed = U::MatrixTranspose.apply(&decoded, stream)?;
        let result = B::Matmul.apply(&activation, &transposed, stream)?;
        let width = weight.shape()[weight.ndim() - 2];
        let result = indexing::reshape(&result, &[rows as i32, width as i32], stream)?;
        let result = if let Some(scale) = row_scale {
            B::Multiply.apply(&result, &scale, stream)?
        } else {
            result
        };
        astype(&result, DType::BFloat16, stream)
    }
}

/// Decode native uint32-packed values and byte block scales to an explicitly
/// requested F32/F16/BF16 array. No outer scale is inferred or applied. For
/// original NVFP4 checkpoint weights, apply their separate `amax/denominator`
/// explicitly after F32 decoding; MLX's optional NVFP4 global-scale convention
/// is different and is deliberately not substituted here.
///
/// Inputs must be nonempty rank-two-or-higher arrays. Leading shapes and native
/// format/group compatibility are validated by MLX. Tensor work stays native;
/// output dtype conversion follows MLX's dequantization contract. This is a
/// logical storage decoder, not a claim of projection or backend equivalence.
pub fn dequantize_block_scaled(
    weight: &Array,
    scales: &Array,
    format: PackedFloatFormat,
    dtype: DType,
    stream: &Stream,
) -> OperationResult<Array> {
    if weight.ndim() < 2
        || weight.size() == 0
        || scales.size() == 0
        || weight.dtype() != DType::Uint32
        || scales.dtype() != DType::Uint8
        || !matches!(dtype, DType::Float32 | DType::Float16 | DType::BFloat16)
    {
        return Err(OperationError::InvalidInput(
            "packed floating decode requires nonempty uint32 weights, uint8 scales and F32/F16/BF16 output",
        ));
    }
    let (group_size, bits, mode) = match format {
        PackedFloatFormat::Nvfp4 => (16, 4, c"nvfp4"),
        PackedFloatFormat::Mxfp4 => (32, 4, c"mxfp4"),
        PackedFloatFormat::Mxfp8 => (32, 8, c"mxfp8"),
    };
    if weight
        .shape()
        .last()
        // Native computes width * 32 before dividing by bits.
        .and_then(|width| width.checked_mul(32))
        .is_none_or(|width| width > i32::MAX as usize)
        || scales
            .shape()
            .last()
            .and_then(|width| width.checked_mul(group_size as usize))
            .is_none_or(|width| width > i32::MAX as usize)
    {
        return Err(OperationError::InvalidInput(
            "packed decode metadata exceeds native dimension arithmetic",
        ));
    }
    let absent = sys::mlx_array {
        ctx: std::ptr::null_mut(),
    };
    let mut output = PendingArray::new();
    // SAFETY: borrowed live arrays/stream, fixed supported native format/group
    // metadata, checked expanded width and unique output. Native validates all
    // remaining shape compatibility; RAII reclaims an untransferred error result.
    let status = unsafe {
        sys::mlx_dequantize(
            &mut output.raw,
            weight.as_raw(),
            scales.as_raw(),
            absent,
            sys::mlx_optional_int {
                value: group_size,
                has_value: true,
            },
            sys::mlx_optional_int {
                value: bits,
                has_value: true,
            },
            mode.as_ptr(),
            absent,
            sys::mlx_optional_dtype {
                value: dtype as sys::mlx_dtype,
                has_value: true,
            },
            stream.as_raw(),
        )
    };
    output.finish(status)
}

/// Owned row-major block-scaled activation arrays. All numerical storage is
/// MLX-owned. Scale bytes are E4M3FN bit patterns, packed bytes put the first
/// element in the low nibble. Logical blocks have 16 values.
pub struct Nvfp4Activations {
    packed: Array,
    scale_bytes: Array,
    scales: Array,
    amax: Array,
    decoded: Array,
    block_decoded: Array,
}

/// Original-model MXFP8 activation arrays with logical row-major scales.
/// Values are stored as E4M3FN bytes, not a native MLX float8 dtype.
pub struct Mxfp8Activations {
    value_bytes: Array,
    scale_bytes: Array,
    values: Array,
    decoded: Array,
}

impl Mxfp8Activations {
    /// E4M3FN value bytes, same shape as the input.
    pub fn value_bytes(&self) -> &Array {
        &self.value_bytes
    }
    /// UE8M0 exponent bytes, shape `[rows, width / 32]`.
    pub fn scale_bytes(&self) -> &Array {
        &self.scale_bytes
    }
    /// Exact F32 interpretations of the E4M3FN values before block scaling.
    pub fn values(&self) -> &Array {
        &self.values
    }
    /// F32 decoded quantized activations, same shape as the input.
    pub fn decoded(&self) -> &Array {
        &self.decoded
    }
}

/// MXFP8 activation rule from the pinned original Inkling kernel: per-32
/// amax/448 scales rounded *up* to powers of two with exponent bytes in
/// `[0,254]`, and saturating nearest-even E4M3FN conversion. This deliberately
/// does not use the different floor(max-exponent) OCP emulation convention.
///
/// Requires nonempty rank-two F32/BF16 rows divisible by 32. Reads one reduced
/// Boolean to reject nonfinite values. Tensor arithmetic, bit views, rounding
/// and packing remain native MLX graphs; no activation array is copied out.
/// Logical scale layout, not GPU swizzling, is returned. Weight/projection and
/// extreme-subnormal/backend qualification are separate acceptance gates.
pub fn mxfp8_round_up(
    input: &Array,
    context: &ExecutionContext,
) -> OperationResult<Mxfp8Activations> {
    if input.ndim() != 2
        || input.size() == 0
        || !input.shape()[1].is_multiple_of(32)
        || !matches!(input.dtype(), DType::Float32 | DType::BFloat16)
    {
        return Err(OperationError::InvalidInput(
            "MXFP8 activations require nonempty F32/BF16 rows with width divisible by 32",
        ));
    }
    let stream = context.stream();
    let rows = input.shape()[0] as i32;
    let width = input.shape()[1] as i32;
    let x = astype(input, DType::Float32, stream)?;
    let finite = R::All.apply(&U::Isfinite.apply(&x, stream)?, None, false, stream)?;
    context.evaluate(std::slice::from_ref(&finite))?;
    if !finite.data_bool()?[0] {
        return Err(OperationError::InvalidInput(
            "MXFP8 activations must be finite",
        ));
    }
    let blocks = indexing::reshape(&x, &[rows, width / 32, 32], stream)?;
    let amax = R::Max.apply(&U::Abs.apply(&blocks, stream)?, Some(&[2]), true, stream)?;
    let raw_scale = B::Multiply.apply(&amax, &scalar(1. / 448.)?, stream)?;
    let integer = |value| Array::from_u32_slice(&[value], &[]).map_err(OperationError::from);
    let bits = super::native::bitcast_32(&raw_scale, DType::Uint32, stream)?;
    let rounded_bits = B::BitwiseAnd.apply(
        &B::Add.apply(&bits, &integer(0x007fffff)?, stream)?,
        &integer(0x7f800000)?,
        stream,
    )?;
    let exponent = B::RightShift.apply(&rounded_bits, &integer(23)?, stream)?;
    let minimum = scalar(2f32.powi(-127))?;
    let exponent = indexing::select(
        &B::LessEqual.apply(&raw_scale, &minimum, stream)?,
        &integer(0)?,
        &B::Minimum.apply(&exponent, &integer(254)?, stream)?,
        stream,
    )?;
    let scale_bits = B::LeftShift.apply(&exponent, &integer(23)?, stream)?;
    let scale = B::Maximum.apply(
        &super::native::bitcast_32(&scale_bits, DType::Float32, stream)?,
        &minimum,
        stream,
    )?;
    let inverse = indexing::select(
        &B::Equal.apply(&exponent, &integer(0)?, stream)?,
        &scalar(2f32.powi(127))?,
        &U::Reciprocal.apply(&scale, stream)?,
        stream,
    )?;
    let scaled = B::Multiply.apply(&blocks, &inverse, stream)?;
    let bounded = B::Minimum.apply(
        &B::Maximum.apply(&scaled, &scalar(-448.)?, stream)?,
        &scalar(448.)?,
        stream,
    )?;
    let (magnitude, codes) = nearest(&U::Abs.apply(&bounded, stream)?, &e4m3_values(), stream)?;
    let sign = B::RightShift.apply(
        &super::native::bitcast_32(&bounded, DType::Uint32, stream)?,
        &integer(31)?,
        stream,
    )?;
    let signed = indexing::select(
        &B::NotEqual.apply(&sign, &integer(0)?, stream)?,
        &U::Negative.apply(&magnitude, stream)?,
        &magnitude,
        stream,
    )?;
    let bytes = B::BitwiseOr.apply(
        &codes,
        &B::LeftShift.apply(&sign, &integer(7)?, stream)?,
        stream,
    )?;
    let decoded = B::Multiply.apply(&signed, &scale, stream)?;
    Ok(Mxfp8Activations {
        value_bytes: astype(
            &indexing::reshape(&bytes, &[rows, width], stream)?,
            DType::Uint8,
            stream,
        )?,
        scale_bytes: astype(
            &indexing::reshape(&exponent, &[rows, width / 32], stream)?,
            DType::Uint8,
            stream,
        )?,
        values: indexing::reshape(&signed, &[rows, width], stream)?,
        decoded: indexing::reshape(&decoded, &[rows, width], stream)?,
    })
}

impl Nvfp4Activations {
    /// Two E2M1 elements per byte, shape `[rows, width / 2]`.
    pub fn packed(&self) -> &Array {
        &self.packed
    }
    /// E4M3FN scale bit patterns, shape `[rows, width / 16]`.
    pub fn scale_bytes(&self) -> &Array {
        &self.scale_bytes
    }
    /// Exact F32 interpretations of the E4M3FN scales.
    pub fn scales(&self) -> &Array {
        &self.scales
    }
    /// Per-row amax, shape `[rows, 1]`.
    pub fn amax(&self) -> &Array {
        &self.amax
    }
    /// F32 decoded quantized activation, shape equal to the input.
    pub fn decoded(&self) -> &Array {
        &self.decoded
    }
}

fn scalar(value: f32) -> OperationResult<Array> {
    Ok(Array::from_f32(value)?)
}

// Order even encodings first so native argmin's first-index tie rule implements
// round-to-nearest-even. Values are nonnegative and bounded by these formats.
fn nearest(input: &Array, values: &[f32], stream: &Stream) -> OperationResult<(Array, Array)> {
    let order: Vec<_> = (0..values.len())
        .step_by(2)
        .chain((1..values.len()).step_by(2))
        .collect();
    let table_values: Vec<_> = order.iter().map(|&i| values[i]).collect();
    let table_codes: Vec<_> = order.iter().map(|&i| i as u32).collect();
    let count = values.len() as i32;
    let table = Array::from_f32_slice(&table_values, &[count])?;
    let codes = Array::from_u32_slice(&table_codes, &[count])?;
    let column = indexing::reshape(input, &[-1, 1], stream)?;
    let distance = U::Abs.apply(&B::Subtract.apply(&column, &table, stream)?, stream)?;
    let selected = indexing::argmin(&distance, Some(-1), false, stream)?;
    let rounded = indexing::take(&table, &selected, None, stream)?;
    let code = indexing::take(&codes, &selected, None, stream)?;
    let shape: Vec<_> = input.shape().iter().map(|&n| n as i32).collect();
    Ok((
        indexing::reshape(&rounded, &shape, stream)?,
        indexing::reshape(&code, &shape, stream)?,
    ))
}

fn e4m3_values() -> Vec<f32> {
    (0..127)
        .map(|code| {
            let exponent = code >> 3;
            let mantissa = code & 7;
            if exponent == 0 {
                mantissa as f32 * 2f32.powi(-9)
            } else {
                (1. + mantissa as f32 / 8.) * 2f32.powi(exponent - 7)
            }
        })
        .collect()
}

struct Candidate {
    decoded: Array,
    block_decoded: Array,
    codes: Array,
    scales: Array,
    scale_codes: Array,
}

fn candidate(
    blocks: &Array,
    scale_input: &Array,
    decode_scale: &Array,
    amax: &Array,
    stream: &Stream,
) -> OperationResult<Candidate> {
    let (scales, scale_codes) = nearest(scale_input, &e4m3_values(), stream)?;
    let factor = U::Reciprocal.apply(&B::Multiply.apply(decode_scale, &scales, stream)?, stream)?;
    let nonzero = B::NotEqual.apply(&scales, &scalar(0.)?, stream)?;
    let scaled = indexing::select(
        &nonzero,
        &B::Multiply.apply(blocks, &factor, stream)?,
        &scalar(0.)?,
        stream,
    )?;
    let magnitude = U::Abs.apply(&scaled, stream)?;
    let (rounded, magnitude_codes) =
        nearest(&magnitude, &[0., 0.5, 1., 1.5, 2., 3., 4., 6.], stream)?;
    let signed = B::Multiply.apply(&U::Sign.apply(&scaled, stream)?, &rounded, stream)?;
    let negative = astype(
        &B::Less.apply(&scaled, &scalar(0.)?, stream)?,
        DType::Uint32,
        stream,
    )?;
    let codes = B::Add.apply(
        &magnitude_codes,
        &B::Multiply.apply(&negative, &Array::from_u32_slice(&[8], &[])?, stream)?,
        stream,
    )?;
    let decoded = B::Divide.apply(
        &B::Multiply.apply(&B::Multiply.apply(&signed, &scales, stream)?, amax, stream)?,
        &scalar(1536.)?,
        stream,
    )?;
    Ok(Candidate {
        decoded,
        block_decoded: B::Multiply.apply(&signed, &scales, stream)?,
        codes,
        scales,
        scale_codes,
    })
}

/// Original NVFP4 activation composition: per-token amax, 16-element blocks,
/// nearest E2M1/E4M3FN and strict MAE comparison (ties select the six scale).
/// Accepts nonempty rank-two F32/BF16 arrays whose width is divisible by 16.
///
/// Reads one reduced Boolean to reject nonfinite inputs or overflowing scale
/// intermediates; never materializes activation values. Output graphs remain
/// MLX-owned. Layout is logical row-major, not Blackwell-swizzled. No original
/// weight transform, projection accumulator or model compatibility is implied.
pub fn nvfp4_mae(input: &Array, context: &ExecutionContext) -> OperationResult<Nvfp4Activations> {
    if input.ndim() != 2
        || input.size() == 0
        || !input.shape()[1].is_multiple_of(16)
        || !matches!(input.dtype(), DType::Float32 | DType::BFloat16)
    {
        return Err(OperationError::InvalidInput(
            "NVFP4 activations require nonempty F32/BF16 rows with width divisible by 16",
        ));
    }
    let stream = context.stream();
    let rows = input.shape()[0] as i32;
    let width = input.shape()[1] as i32;
    let x = astype(input, DType::Float32, stream)?;
    let blocks = indexing::reshape(&x, &[rows, width / 16, 16], stream)?;
    let absolute = U::Abs.apply(&blocks, stream)?;
    let amax = R::Max.apply(&absolute, Some(&[1, 2]), true, stream)?;
    let nonzero = B::NotEqual.apply(&amax, &scalar(0.)?, stream)?;
    let safe_amax = indexing::select(&nonzero, &amax, &scalar(1.)?, stream)?;
    let encode = B::Divide.apply(&scalar(1536.)?, &safe_amax, stream)?;
    let finite = B::LogicalAnd.apply(
        &R::All.apply(&U::Isfinite.apply(&x, stream)?, None, false, stream)?,
        &R::All.apply(&U::Isfinite.apply(&encode, stream)?, None, false, stream)?,
        stream,
    )?;
    context.evaluate(std::slice::from_ref(&finite))?;
    if !finite.data_bool()?[0] {
        return Err(OperationError::InvalidInput(
            "NVFP4 activations or scale intermediates are nonfinite",
        ));
    }
    let block_max = R::Max.apply(&absolute, Some(&[2]), true, stream)?;
    let scale6 = B::Multiply.apply(
        &B::Divide.apply(&block_max, &scalar(6.)?, stream)?,
        &encode,
        stream,
    )?;
    let scale4 = B::Multiply.apply(&scale6, &scalar(1.5)?, stream)?;
    let decode_scale = U::Reciprocal.apply(&encode, stream)?;
    let six = candidate(&blocks, &scale6, &decode_scale, &amax, stream)?;
    let four = candidate(&blocks, &scale4, &decode_scale, &amax, stream)?;
    let error = |decoded: &Array| {
        R::Sum.apply(
            &U::Abs.apply(&B::Subtract.apply(decoded, &blocks, stream)?, stream)?,
            Some(&[2]),
            true,
            stream,
        )
    };
    let choose_four = B::Less.apply(&error(&four.decoded)?, &error(&six.decoded)?, stream)?;
    let codes = indexing::reshape(
        &indexing::select(&choose_four, &four.codes, &six.codes, stream)?,
        &[rows, width],
        stream,
    )?;
    let low = indexing::slice(&codes, &[0, 0], &[rows, width], &[1, 2], stream)?;
    let high = indexing::slice(&codes, &[0, 1], &[rows, width], &[1, 2], stream)?;
    let packed = B::BitwiseOr.apply(
        &low,
        &B::LeftShift.apply(&high, &Array::from_u32_slice(&[4], &[])?, stream)?,
        stream,
    )?;
    let scale_codes = indexing::select(&choose_four, &four.scale_codes, &six.scale_codes, stream)?;
    let scales = indexing::select(&choose_four, &four.scales, &six.scales, stream)?;
    // The original projection reference decodes block values first, then
    // multiplies by amax/1536. Preserve the quantizer's separate MAE arithmetic
    // above: reassociating these F32 products changes projection rounding.
    let block_decoded = indexing::select(
        &choose_four,
        &four.block_decoded,
        &six.block_decoded,
        stream,
    )?;
    let decoded = B::Multiply.apply(
        &block_decoded,
        &B::Divide.apply(&amax, &scalar(1536.)?, stream)?,
        stream,
    )?;
    Ok(Nvfp4Activations {
        packed: astype(&packed, DType::Uint8, stream)?,
        scale_bytes: astype(
            &indexing::reshape(&scale_codes, &[rows, width / 16], stream)?,
            DType::Uint8,
            stream,
        )?,
        scales: indexing::reshape(&scales, &[rows, width / 16], stream)?,
        amax: indexing::reshape(&amax, &[rows, 1], stream)?,
        decoded: indexing::reshape(&decoded, &[rows, width], stream)?,
        block_decoded: indexing::reshape(&block_decoded, &[rows, width], stream)?,
    })
}
