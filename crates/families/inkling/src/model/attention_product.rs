//! BF16 attention content with explicit native F32 accumulation and one BF16 cast.
//!
//! The pinned macOS BF16 GEMM can round an exact product midpoint differently
//! for matrix versus single-query geometry. The original eager equation uses
//! BF16 operands and BF16 output; F32 accumulation preserves that contract for
//! the independently frozen attention fixtures without reproducing CPU SIMD order.
use super::*;

pub(super) fn bf16_attention_product(
    probabilities: &Array,
    values: &Array,
    stream: &Stream,
) -> Result<Array> {
    if probabilities.dtype() != DType::BFloat16
        || values.dtype() != DType::BFloat16
        || probabilities.ndim() < 2
        || values.ndim() < 2
        || probabilities.size() == 0
        || values.size() == 0
        || probabilities.shape().last() != values.shape().get(values.ndim() - 2)
    {
        return Err("attention product requires nonempty compatible BF16 matrices".into());
    }
    let probabilities = mlx_ffi::ops::astype(probabilities, DType::Float32, stream)?;
    let values = mlx_ffi::ops::astype(values, DType::Float32, stream)?;
    let product = mlx_ffi::ops::native::Binary::Matmul.apply(&probabilities, &values, stream)?;
    Ok(mlx_ffi::ops::astype(&product, DType::BFloat16, stream)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[derive(serde::Deserialize)]
    struct Fixture {
        cases: Vec<Case>,
    }
    #[derive(serde::Deserialize)]
    struct Case {
        name: String,
        probability_shape: Vec<i32>,
        value_shape: Vec<i32>,
        probabilities: Vec<f32>,
        values: Vec<f32>,
        expected_shape: Vec<usize>,
        expected: Vec<f32>,
    }
    #[test]
    fn attention_product_preserves_original_midpoints_and_dyadic_sums() -> Result<()> {
        let fixture: Fixture = serde_json::from_str(include_str!(
            "../../tests/fixtures/inkling-original-attention-product.json"
        ))?;
        for kind in [mlx_ffi::DeviceType::Cpu, mlx_ffi::DeviceType::Gpu] {
            let device = mlx_ffi::Device::new(kind, 0)?;
            if !device.is_available()? {
                continue;
            }
            let context = mlx_ffi::execution::ExecutionContext::for_device(&device)?;
            let stream = context.stream();
            for case in &fixture.cases {
                let probabilities =
                    Array::from_f32_slice(&case.probabilities, &case.probability_shape)?;
                let probabilities = mlx_ffi::ops::astype(&probabilities, DType::BFloat16, stream)?;
                let values = Array::from_f32_slice(&case.values, &case.value_shape)?;
                let values = mlx_ffi::ops::astype(&values, DType::BFloat16, stream)?;
                let result = bf16_attention_product(&probabilities, &values, stream)?;
                assert_eq!(result.shape(), case.expected_shape, "{}", case.name);
                assert_eq!(result.dtype(), DType::BFloat16);
                let result = mlx_ffi::ops::astype(&result, DType::Float32, stream)?;
                assert_eq!(
                    mlx_ffi::ops::to_vec_f32(&result, stream)?,
                    case.expected,
                    "{kind:?} {}",
                    case.name
                );
                let f32_input = mlx_ffi::ops::astype(&probabilities, DType::Float32, stream)?;
                assert!(bf16_attention_product(&f32_input, &values, stream).is_err());
                let wrong = mlx_ffi::ops::astype(
                    &Array::from_f32_slice(&[1.; 18], &[2, 9, 1])?,
                    DType::BFloat16,
                    stream,
                )?;
                assert!(bf16_attention_product(&probabilities, &wrong, stream).is_err());
            }
            eprintln!(
                "original attention product {kind:?}:{} independent cases, exact BF16 outputs",
                fixture.cases.len()
            );
        }
        Ok(())
    }
}
