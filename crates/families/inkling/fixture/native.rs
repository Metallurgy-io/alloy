//! Worker-local native matrices; packed experts stay compressed on device.
use crate::{Result, checkpoint::Checkpoint};
use mlx_ffi::{Array, DType, Stream, bindings as sys, ops};
thread_local! {static LAST_NATIVE_ERROR:std::cell::RefCell<Option<String>>=const{std::cell::RefCell::new(None)};}

pub(crate) fn call(f: impl FnOnce(&mut sys::mlx_array) -> i32) -> Result<Array> {
    initialize_errors();
    let mut raw = sys::mlx_array {
        ctx: std::ptr::null_mut(),
    };
    let status = f(&mut raw);
    if status != 0 {
        if !raw.ctx.is_null() {
            // SAFETY: this error-path handle is uniquely owned and not published.
            unsafe { sys::mlx_array_free(raw) };
        }
        let detail = LAST_NATIVE_ERROR.with(|error| error.borrow_mut().take());
        return Err(format!(
            "native MLX status {status}: {}",
            detail.as_deref().unwrap_or("no native diagnostic")
        )
        .into());
    }
    Ok(Array::from_raw(raw)?)
}

fn initialize_errors() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    unsafe extern "C" fn report(
        message: *const std::os::raw::c_char,
        _data: *mut std::os::raw::c_void,
    ) {
        if message.is_null() {
            return;
        }
        // SAFETY: mlx-c supplies a valid nul-terminated message for this callback.
        let message = unsafe { std::ffi::CStr::from_ptr(message) }.to_string_lossy();
        LAST_NATIVE_ERROR.with(|slot| {
            if let Ok(mut slot) = slot.try_borrow_mut() {
                *slot = Some(message.into_owned());
            }
        });
    }
    ONCE.call_once(|| {
        // SAFETY: callback is static, never panics, and retains no borrowed data.
        // Status-returning C calls then propagate through call instead of the
        // default mlx-c handler exiting the entire daemon process.
        unsafe { sys::mlx_set_error_handler(Some(report), std::ptr::null_mut(), None) };
    });
}

/// Explicit-stream tensor algebra. Activations remain native until final logits
/// or an explicit verification boundary are read back.
pub(crate) struct TensorOps<'a>(pub &'a Stream);
impl TensorOps<'_> {
    pub fn f32(&self, a: &Array) -> Result<Array> {
        cast(a, DType::Float32, self.0)
    }
    pub fn bf16(&self, a: &Array) -> Result<Array> {
        cast(a, DType::BFloat16, self.0)
    }
    pub fn scalar(&self, x: f32) -> Result<Array> {
        Ok(Array::from_f32(x)?)
    }
    pub fn reshape(&self, a: &Array, shape: &[usize]) -> Result<Array> {
        let dims: Vec<i32> = shape
            .iter()
            .map(|&n| i32::try_from(n))
            .collect::<std::result::Result<_, _>>()?;
        if shape.iter().try_fold(1usize, |a, &b| a.checked_mul(b)) != Some(a.size()) {
            return Err("reshape element mismatch".into());
        }
        // SAFETY: checked product/rank dimensions, borrowed live handles.
        call(|out| unsafe {
            sys::mlx_reshape(out, a.as_raw(), dims.as_ptr(), dims.len(), self.0.as_raw())
        })
    }
    pub fn transpose(&self, a: &Array, axes: &[i32]) -> Result<Array> {
        let mut sorted = axes.to_vec();
        sorted.sort_unstable();
        if sorted != (0..i32::try_from(a.ndim())?).collect::<Vec<_>>() {
            return Err("invalid transpose axes".into());
        }
        // SAFETY: permutation checked against rank.
        call(|out| unsafe {
            sys::mlx_transpose_axes(out, a.as_raw(), axes.as_ptr(), axes.len(), self.0.as_raw())
        })
    }
    pub fn take(&self, a: &Array, indices: &Array, axis: i32) -> Result<Array> {
        // SAFETY: internal callers construct in-range indices from validated dimensions/routing.
        call(|out| unsafe {
            sys::mlx_take_axis(out, a.as_raw(), indices.as_raw(), axis, self.0.as_raw())
        })
    }
    pub fn slice(&self, a: &Array, start: &[i32], stop: &[i32], strides: &[i32]) -> Result<Array> {
        if start.len() != a.ndim() || stop.len() != a.ndim() || strides.len() != a.ndim() {
            return Err("slice rank mismatch".into());
        }
        // SAFETY: dimension arrays live through call; native validates index ranges.
        call(|out| unsafe {
            sys::mlx_slice(
                out,
                a.as_raw(),
                start.as_ptr(),
                start.len(),
                stop.as_ptr(),
                stop.len(),
                strides.as_ptr(),
                strides.len(),
                self.0.as_raw(),
            )
        })
    }
    pub fn concat(&self, arrays: &[Array], axis: i32) -> Result<Array> {
        let v = mlx_ffi::VectorArray::from_arrays(arrays)?;
        // SAFETY: owned vector retains all borrowed arrays through call.
        call(|out| unsafe { sys::mlx_concatenate_axis(out, v.as_raw(), axis, self.0.as_raw()) })
    }
    pub fn add(&self, a: &Array, b: &Array) -> Result<Array> {
        // SAFETY: borrowed handles; MLX validates broadcasting and types.
        call(|out| unsafe { sys::mlx_add(out, a.as_raw(), b.as_raw(), self.0.as_raw()) })
    }
    pub fn sub(&self, a: &Array, b: &Array) -> Result<Array> {
        // SAFETY: borrowed handles; MLX validates broadcasting and types.
        call(|out| unsafe { sys::mlx_subtract(out, a.as_raw(), b.as_raw(), self.0.as_raw()) })
    }
    pub fn mul(&self, a: &Array, b: &Array) -> Result<Array> {
        // SAFETY: borrowed handles; MLX validates broadcasting and types.
        call(|out| unsafe { sys::mlx_multiply(out, a.as_raw(), b.as_raw(), self.0.as_raw()) })
    }
    pub fn div(&self, a: &Array, b: &Array) -> Result<Array> {
        // SAFETY: borrowed handles; MLX validates broadcasting and types.
        call(|out| unsafe { sys::mlx_divide(out, a.as_raw(), b.as_raw(), self.0.as_raw()) })
    }
    pub fn scale(&self, a: &Array, x: f32) -> Result<Array> {
        self.mul(a, &self.scalar(x)?)
    }
    pub fn matmul(&self, a: &Array, b: &Array) -> Result<Array> {
        // SAFETY: borrowed live operands; native validates matrix shapes.
        call(|out| unsafe { sys::mlx_matmul(out, a.as_raw(), b.as_raw(), self.0.as_raw()) })
    }
    pub fn sum(&self, a: &Array, axis: i32, keep: bool) -> Result<Array> {
        // SAFETY: axis is a constant checked by internal callers against known tensor layout.
        call(|out| unsafe { sys::mlx_sum_axis(out, a.as_raw(), axis, keep, self.0.as_raw()) })
    }
    pub fn mean(&self, a: &Array, axis: i32, keep: bool) -> Result<Array> {
        // SAFETY: axis is a constant checked by internal callers against known tensor layout.
        call(|out| unsafe { sys::mlx_mean_axis(out, a.as_raw(), axis, keep, self.0.as_raw()) })
    }
    pub fn sqrt(&self, a: &Array) -> Result<Array> {
        // SAFETY: borrowed live operand.
        call(|out| unsafe { sys::mlx_sqrt(out, a.as_raw(), self.0.as_raw()) })
    }
    pub fn tanh(&self, a: &Array) -> Result<Array> {
        // SAFETY: borrowed live operand.
        call(|out| unsafe { sys::mlx_tanh(out, a.as_raw(), self.0.as_raw()) })
    }
    pub fn sigmoid(&self, a: &Array) -> Result<Array> {
        // SAFETY: borrowed live operand.
        call(|out| unsafe { sys::mlx_sigmoid(out, a.as_raw(), self.0.as_raw()) })
    }
    pub fn minimum(&self, a: &Array, b: &Array) -> Result<Array> {
        // SAFETY: borrowed live operands.
        call(|out| unsafe { sys::mlx_minimum(out, a.as_raw(), b.as_raw(), self.0.as_raw()) })
    }
    pub fn softmax(&self, a: &Array, axis: i32) -> Result<Array> {
        // SAFETY: internal callers pass an existing axis; native validates it.
        call(|out| unsafe { sys::mlx_softmax_axis(out, a.as_raw(), axis, true, self.0.as_raw()) })
    }
    pub fn norm(&self, a: &Array, weight: Option<&Array>, eps: f32) -> Result<Array> {
        let x = self.f32(a)?;
        let var = self.mean(&self.mul(&x, &x)?, -1, true)?;
        // The pinned CPU Transformers reference evaluates FP32 rsqrt as
        // reciprocal(sqrt(x)). Metal rsqrt uses a different rounding at a
        // BF16 midpoint; preserve the reference's two FP32 roundings.
        let inv = self.div(
            &self.scalar(1.)?,
            &self.sqrt(&self.add(&var, &self.scalar(eps)?)?)?,
        )?;
        let n = self.mul(&x, &inv)?;
        if let Some(w) = weight {
            self.mul(&n, &self.f32(w)?)
        } else {
            Ok(n)
        }
    }
    pub fn clip(&self, a: &Array, threshold: f32) -> Result<Array> {
        let x = self.f32(a)?;
        let l2 = self.sqrt(&self.sum(&self.mul(&x, &x)?, -1, true)?)?;
        let scale = self.minimum(
            &self.div(
                &self.scalar(threshold)?,
                &self.add(&l2, &self.scalar(1e-6)?)?,
            )?,
            &self.scalar(1.)?,
        )?;
        self.bf16(&self.mul(&x, &scale)?)
    }
    pub fn row(&self, a: &Array, index: usize) -> Result<Array> {
        if a.ndim() != 2 || index >= a.shape()[0] {
            return Err("row index out of bounds".into());
        }
        let index = Array::from_u32_slice(&[u32::try_from(index)?], &[1])?;
        self.reshape(&self.take(a, &index, 0)?, &[a.shape()[1]])
    }
    pub fn linear(&self, x: &Array, w: &Array) -> Result<Array> {
        if w.ndim() != 2 || x.shape().last() != w.shape().get(1) {
            return Err("linear dimensions mismatch".into());
        }
        let x = cast(x, w.dtype(), self.0)?;
        if w.dtype() == DType::BFloat16 {
            cpu_order_bf16_linear(&x, w, self.0)
        } else {
            self.matmul(&x, &self.transpose(w, &[1, 0])?)
        }
    }
}

pub fn cast(a: &Array, dtype: DType, s: &Stream) -> Result<Array> {
    // SAFETY: borrowed live array and stream; result ownership is handled by call.
    call(|out| unsafe { sys::mlx_astype(out, a.as_raw(), dtype as u32, s.as_raw()) })
}

pub fn upload(bytes: &[u8], shape: &[usize], dtype: DType) -> Result<Array> {
    initialize_errors();
    let dims: Vec<i32> = shape
        .iter()
        .map(|&x| i32::try_from(x))
        .collect::<std::result::Result<_, _>>()?;
    let size = shape
        .iter()
        .try_fold(1usize, |a, &b| a.checked_mul(b))
        .ok_or("upload shape overflow")?;
    let width = match dtype {
        DType::Uint8 => 1,
        DType::BFloat16 => 2,
        DType::Float32 | DType::Uint32 => 4,
        _ => return Err("unsupported upload dtype".into()),
    };
    if size.checked_mul(width) != Some(bytes.len()) {
        return Err("upload byte count mismatch".into());
    }
    // SAFETY: exact validated payload size and representable dimensions; constructor copies bytes.
    Ok(Array::from_raw(unsafe {
        sys::mlx_array_new_data(
            bytes.as_ptr().cast(),
            dims.as_ptr(),
            i32::try_from(dims.len())?,
            dtype as u32,
        )
    })?)
}

pub fn tensor(cp: &mut Checkpoint, name: &str, s: &Stream) -> Result<Array> {
    tensor_with_cancel(cp, name, s, &mut || false)
}
pub fn tensor_with_cancel(
    cp: &mut Checkpoint,
    name: &str,
    s: &Stream,
    cancelled: &mut dyn FnMut() -> bool,
) -> Result<Array> {
    let info = cp.info(name)?.clone();
    let bytes = cp.bytes_with_cancel(name, 2 * 1024 * 1024 * 1024, cancelled)?;
    let dtype = match info.dtype.as_str() {
        "BF16" => DType::BFloat16,
        "F32" => DType::Float32,
        "U8" | "F8_E4M3" => DType::Uint8,
        _ => return Err("unsupported tensor dtype".into()),
    };
    let a = upload(&bytes, &info.shape, dtype)?;
    if info.dtype == "F8_E4M3" {
        // SAFETY: FP8 storage bytes and live stream; the native conversion validates shape/type.
        call(|out| unsafe { sys::mlx_from_fp8(out, a.as_raw(), DType::Float32 as u32, s.as_raw()) })
    } else {
        Ok(a)
    }
}

pub fn vector(cp: &mut Checkpoint, name: &str, s: &Stream) -> Result<Vec<f32>> {
    Ok(ops::to_vec_f32(
        &cast(&tensor(cp, name, s)?, DType::Float32, s)?,
        s,
    )?)
}

/// Independent Metal implementation of the no_bfdot reduction in pinned
/// PyTorch d0f2af8... ReducedPrecisionFloatGemvFastPathKernel.cpp. The worker-local
/// cache owns only kernel metadata; input tensors never enter static storage.
struct CpuOrderKernel {
    inputs: sys::mlx_vector_string,
    outputs: sys::mlx_vector_string,
    kernel: sys::mlx_fast_metal_kernel,
    _source: std::ffi::CString,
}
impl Drop for CpuOrderKernel {
    fn drop(&mut self) {
        // SAFETY: non-null handles are uniquely owned and released once on worker teardown.
        unsafe {
            if !self.kernel.ctx.is_null() {
                sys::mlx_fast_metal_kernel_free(self.kernel);
            }
            if !self.inputs.ctx.is_null() {
                sys::mlx_vector_string_free(self.inputs);
            }
            if !self.outputs.ctx.is_null() {
                sys::mlx_vector_string_free(self.outputs);
            }
        }
    }
}
struct CpuOrderConfig(sys::mlx_fast_metal_kernel_config);
impl Drop for CpuOrderConfig {
    fn drop(&mut self) {
        // SAFETY: uniquely owned config, including partial construction error paths.
        if !self.0.ctx.is_null() {
            // SAFETY: this non-null config has unique ownership.
            unsafe { sys::mlx_fast_metal_kernel_config_free(self.0) };
        }
    }
}
thread_local! {static CPU_ORDER_KERNEL:std::cell::RefCell<Option<CpuOrderKernel>>=const{std::cell::RefCell::new(None)};}
fn kernel_error(context: &str) -> Box<dyn std::error::Error + Send + Sync> {
    let detail = LAST_NATIVE_ERROR.with(|slot| slot.borrow_mut().take());
    format!(
        "{context}: {}",
        detail.as_deref().unwrap_or("no native diagnostic")
    )
    .into()
}
fn new_cpu_order_kernel() -> Result<CpuOrderKernel> {
    let source = std::ffi::CString::new(
        r#"
uint gid=thread_position_in_grid.x;
if(gid>=N)return;
uint row=gid%R;uint batch=gid/R;
uint x_offset=(XB==1?0:batch)*K;uint w_offset=(WB==1?0:batch)*R*K+row*K;
float4 sums[8];for(int i=0;i<8;++i)sums[i]=float4(0);
int aligned=K&~31;
for(int base=0;base<aligned;base+=32){
  for(int pair=0;pair<4;++pair){
    int i=base+pair*8;
    float4 a=float4(float(x[x_offset+i]),float(x[x_offset+i+1]),float(x[x_offset+i+2]),float(x[x_offset+i+3]));
    float4 b=float4(float(w[w_offset+i]),float(w[w_offset+i+1]),float(w[w_offset+i+2]),float(w[w_offset+i+3]));
    sums[2*pair]=fma(a,b,sums[2*pair]);
    a=float4(float(x[x_offset+i+4]),float(x[x_offset+i+5]),float(x[x_offset+i+6]),float(x[x_offset+i+7]));
    b=float4(float(w[w_offset+i+4]),float(w[w_offset+i+5]),float(w[w_offset+i+6]),float(w[w_offset+i+7]));
    sums[2*pair+1]=fma(a,b,sums[2*pair+1]);
  }
}
for(int offset=4;offset>0;offset/=2)for(int i=0;i<offset;++i)sums[i]=sums[i]+sums[i+offset];
float total=(sums[0].x+sums[0].y)+(sums[0].z+sums[0].w);
float4 tail=float4(0);
int vec_aligned=K&~7;
for(int i=aligned;i<vec_aligned;i+=8){
  float4 a=float4(float(x[x_offset+i]),float(x[x_offset+i+1]),float(x[x_offset+i+2]),float(x[x_offset+i+3]));
  float4 b=float4(float(w[w_offset+i]),float(w[w_offset+i+1]),float(w[w_offset+i+2]),float(w[w_offset+i+3]));
  tail=fma(a,b,tail);
  a=float4(float(x[x_offset+i+4]),float(x[x_offset+i+5]),float(x[x_offset+i+6]),float(x[x_offset+i+7]));
  b=float4(float(w[w_offset+i+4]),float(w[w_offset+i+5]),float(w[w_offset+i+6]),float(w[w_offset+i+7]));
  tail=fma(a,b,tail);
}
total=total+((tail.x+tail.y)+(tail.z+tail.w));
for(int i=vec_aligned;i<K;++i)total=total+float(x[x_offset+i])*float(w[w_offset+i]);
out[gid]=total;
"#,
    )?;

    let mut input_names = [c"x".as_ptr(), c"w".as_ptr()];
    let mut output_names = [c"out".as_ptr()];
    // SAFETY: static name strings and copied pointer arrays are valid through construction.
    let mut state = unsafe {
        CpuOrderKernel {
            inputs: sys::mlx_vector_string_new_data(input_names.as_mut_ptr(), 2),
            outputs: sys::mlx_vector_string_new_data(output_names.as_mut_ptr(), 1),
            kernel: sys::mlx_fast_metal_kernel {
                ctx: std::ptr::null_mut(),
            },
            _source: source,
        }
    };
    if state.inputs.ctx.is_null() || state.outputs.ctx.is_null() {
        return Err(kernel_error("CPU-order name allocation"));
    }
    // SAFETY: owned names/source remain valid for the full cached kernel lifetime.
    state.kernel = unsafe {
        sys::mlx_fast_metal_kernel_new(
            c"inkling_torch_cpu_bf16_dot_v2".as_ptr(),
            state.inputs,
            state.outputs,
            state._source.as_ptr(),
            c"#pragma clang fp reassociate(off)\n#pragma clang fp contract(off)\n".as_ptr(),
            true,
            false,
        )
    };
    if state.kernel.ctx.is_null() {
        return Err(kernel_error("CPU-order kernel construction"));
    }
    Ok(state)
}
/// Common matrix projection or selected expert banks. All products, F32
/// accumulators and BF16 outputs remain native on the worker's Metal stream.
pub(crate) fn cpu_order_bf16_linear(x: &Array, w: &Array, s: &Stream) -> Result<Array> {
    initialize_errors();
    if x.dtype() != DType::BFloat16
        || w.dtype() != DType::BFloat16
        || x.ndim() == 0
        || !matches!(w.ndim(), 2 | 3)
    {
        return Err("CPU-order BF16 projection dtype/rank".into());
    }
    let k = *w.shape().last().ok_or("weight rank")?;
    if k == 0
        || x.shape().last() != Some(&k)
        || w.size() > i32::MAX as usize
        || x.size() > i32::MAX as usize
    {
        return Err("CPU-order BF16 projection dimensions".into());
    }
    let rows = w.shape()[w.ndim() - 2];
    let xb = x.size() / k;
    let (wb, batches, shape) = if w.ndim() == 2 {
        let mut shape = x.shape().to_vec();
        *shape.last_mut().ok_or("input rank")? = rows;
        (1, xb, shape)
    } else {
        let wb = w.shape()[0];
        if !(xb == 1 || xb == wb) {
            return Err("selected expert input geometry".into());
        }
        (wb, wb, vec![wb, 1, rows])
    };
    if rows == 0 || batches == 0 {
        return Err("empty BF16 projection".into());
    }
    let total = rows
        .checked_mul(batches)
        .ok_or("projection output overflow")?;
    let dimensions: Vec<i32> = shape
        .iter()
        .map(|&v| i32::try_from(v))
        .collect::<std::result::Result<_, _>>()?;
    let r = i32::try_from(rows)?;
    let k = i32::try_from(k)?;
    let n = i32::try_from(total)?;
    let wb = i32::try_from(wb)?;
    let xb = i32::try_from(xb)?;
    CPU_ORDER_KERNEL.with(|slot| -> Result<Array> {
        let mut slot = slot.borrow_mut();
        if slot.is_none() {
            *slot = Some(new_cpu_order_kernel()?);
        }
        let state = slot.as_ref().ok_or("missing CPU-order kernel")?;
        // SAFETY: fresh uniquely owned configuration, null checked before use.
        let config = CpuOrderConfig(unsafe { sys::mlx_fast_metal_kernel_config_new() });
        if config.0.ctx.is_null() {
            return Err(kernel_error("CPU-order config allocation"));
        }
        // SAFETY: checked dimensions and retained configuration; every status checked.
        let statuses = unsafe {
            [
                sys::mlx_fast_metal_kernel_config_add_output_arg(
                    config.0,
                    dimensions.as_ptr(),
                    dimensions.len(),
                    DType::Float32 as u32,
                ),
                sys::mlx_fast_metal_kernel_config_set_grid(config.0, n, 1, 1),
                sys::mlx_fast_metal_kernel_config_set_thread_group(config.0, 128, 1, 1),
                sys::mlx_fast_metal_kernel_config_add_template_arg_int(config.0, c"R".as_ptr(), r),
                sys::mlx_fast_metal_kernel_config_add_template_arg_int(config.0, c"K".as_ptr(), k),
                sys::mlx_fast_metal_kernel_config_add_template_arg_int(config.0, c"N".as_ptr(), n),
                sys::mlx_fast_metal_kernel_config_add_template_arg_int(
                    config.0,
                    c"WB".as_ptr(),
                    wb,
                ),
                sys::mlx_fast_metal_kernel_config_add_template_arg_int(
                    config.0,
                    c"XB".as_ptr(),
                    xb,
                ),
            ]
        };
        if statuses.iter().any(|&v| v != 0) {
            return Err(kernel_error("CPU-order kernel configuration"));
        }
        let inputs = mlx_ffi::VectorArray::from_arrays(&[x.clone(), w.clone()])?;
        let mut outputs = sys::mlx_vector_array {
            ctx: std::ptr::null_mut(),
        };
        // SAFETY: validated owned arguments stay live through native graph construction.
        let status = unsafe {
            sys::mlx_fast_metal_kernel_apply(
                &mut outputs,
                state.kernel,
                inputs.as_raw(),
                config.0,
                s.as_raw(),
            )
        };
        if status != 0 {
            if !outputs.ctx.is_null() {
                // SAFETY: failed output has unique ownership and has not been adopted.
                unsafe { sys::mlx_vector_array_free(outputs) };
            }
            return Err(kernel_error("CPU-order kernel apply"));
        }
        let output = mlx_ffi::VectorArray::from_raw(outputs)?.get(0)?;
        cast(&output, DType::BFloat16, s)
    })
}

#[cfg(all(test, target_os = "macos", target_arch = "aarch64"))]
mod cpu_projection_tests {
    use super::*;
    fn tensor_record(mut value: &serde_json::Value) -> Result<&serde_json::Value> {
        while let Some(values) = value.as_array() {
            value = values.first().ok_or("empty tensor tuple")?;
        }
        if value.get("values").is_none() {
            return Err("missing independent tensor record".into());
        }
        Ok(value)
    }
    #[test]
    fn source_order_bf16_tail_fixtures() -> Result<()> {
        use sha2::{Digest, Sha256};
        let reference: serde_json::Value =
            serde_json::from_str(include_str!("../tests/fixtures/bf16-linear-reference.json"))?;
        assert_eq!(
            reference["torch_commit"],
            "d0f2af8b66b20da4baa50644c0cd3f887a2eae2e"
        );
        assert_eq!(
            format!(
                "{:x}",
                Sha256::digest(include_bytes!(
                    "../tests/fixtures/bf16-linear-reference.safetensors"
                ))
            ),
            reference["weights_sha256"]
                .as_str()
                .ok_or("fixture weights hash")?
        );
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/bf16-linear-reference.safetensors");
        let mut cp = Checkpoint::open(&path)?;
        let device = mlx_ffi::Device::new(mlx_ffi::DeviceType::Gpu, 0)?;
        let stream = Stream::new(&device)?;
        for case in reference["cases"].as_array().ok_or("linear cases")? {
            let weight = tensor(
                &mut cp,
                case["weight_tensor"].as_str().ok_or("weight name")?,
                &stream,
            )?;
            let inputs = case["inputs"].as_array().ok_or("inputs")?;
            let op = TensorOps(&stream);
            let flat: Vec<f32> = inputs
                .iter()
                .flat_map(|row| {
                    row.as_array()
                        .unwrap()
                        .iter()
                        .map(|v| v.as_f64().unwrap() as f32)
                })
                .collect();
            let k = case["columns"].as_u64().ok_or("column count")? as usize;
            let r = case["rows"].as_u64().ok_or("row count")? as usize;
            let batched = op.bf16(&Array::from_f32_slice(&flat, &[4, k as i32])?)?;
            let expected_batch: Vec<f32> = case["full_output"]
                .as_array()
                .ok_or("full outputs")?
                .iter()
                .flat_map(|row| {
                    row.as_array()
                        .unwrap()
                        .iter()
                        .map(|v| v.as_f64().unwrap() as f32)
                })
                .collect();
            let actual = cpu_order_bf16_linear(&batched, &weight, &stream)?;
            assert_eq!(
                mlx_ffi::ops::to_vec_f32(&op.f32(&actual)?, &stream)?,
                expected_batch,
                "shared matrix batched K={k}"
            );
            let bank = op.reshape(&weight, &[1, r, k])?;
            let banks = op.concat(&[bank.clone(), bank.clone(), bank.clone(), bank], 0)?;
            let routed = op.reshape(&batched, &[4, 1, k])?;
            let actual = cpu_order_bf16_linear(&routed, &banks, &stream)?;
            assert_eq!(
                mlx_ffi::ops::to_vec_f32(&op.f32(&actual)?, &stream)?,
                expected_batch,
                "selected matrix per-route inputs K={k}"
            );
            let common = op.reshape(
                &op.slice(&batched, &[0, 0], &[1, k as i32], &[1, 1])?,
                &[1, 1, k],
            )?;
            let actual = cpu_order_bf16_linear(&common, &banks, &stream)?;
            assert_eq!(
                mlx_ffi::ops::to_vec_f32(&op.f32(&actual)?, &stream)?,
                expected_batch[..r].repeat(4),
                "selected matrices common input K={k}"
            );
            for (position, input) in inputs.iter().enumerate() {
                let values: Vec<f32> = input
                    .as_array()
                    .ok_or("input row")?
                    .iter()
                    .map(|v| v.as_f64().unwrap() as f32)
                    .collect();
                let x = cast(
                    &Array::from_f32_slice(&values, &[values.len() as i32])?,
                    DType::BFloat16,
                    &stream,
                )?;
                let actual = cpu_order_bf16_linear(&x, &weight, &stream)?;
                let actual =
                    mlx_ffi::ops::to_vec_f32(&cast(&actual, DType::Float32, &stream)?, &stream)?;
                let expected: Vec<f32> = case["per_token_output"][position]
                    .as_array()
                    .ok_or("linear expected")?
                    .iter()
                    .map(|v| v.as_f64().unwrap() as f32)
                    .collect();
                assert_eq!(
                    actual, expected,
                    "K={} position={position}",
                    case["columns"]
                );
            }
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires original frozen checkpoint and independent component preinputs; bounded Metal primitive"]
    fn source_order_bf16_original_q_and_o_projection() -> Result<()> {
        let reference: serde_json::Value = serde_json::from_slice(&std::fs::read(std::env::var(
            "ALLOY_INKLING_COMPONENT_REFERENCE",
        )?)?)?;
        assert_eq!(
            reference["source_checkpoint_sha256"],
            "65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1"
        );
        assert_eq!(
            reference["transformers_revision"],
            "4d486205a390655c6e9706e7ad2ecb70c6433a6e"
        );
        let path = std::path::PathBuf::from(std::env::var("ALLOY_INKLING_ARTIFACT")?)
            .join("model-00001-of-00001.safetensors");
        let device = mlx_ffi::Device::new(mlx_ffi::DeviceType::Gpu, 0)?;
        let stream = Stream::new(&device)?;
        let mut cp = Checkpoint::open(&path)?;
        for (name, original) in [("q_proj.linear", "wq_du"), ("o_proj.linear", "wo_ud")] {
            let key = format!("model.language_model.layers.0.self_attn.{name}");
            let w = tensor(
                &mut cp,
                &format!("model.llm.layers.0.attn.{original}.weight"),
                &stream,
            )?;
            w.eval()?;
            for position in 0..4 {
                let input = tensor_record(&reference["cached"][format!("{key}.input")][position])?;
                let values: Vec<f32> = input["values"]
                    .as_array()
                    .ok_or("projection input")?
                    .iter()
                    .map(|x| x.as_f64().unwrap() as f32)
                    .collect();
                let x = cast(
                    &Array::from_f32_slice(&values, &[values.len() as i32])?,
                    DType::BFloat16,
                    &stream,
                )?;
                let expected = tensor_record(&reference["cached"][&key][position])?["values"]
                    .as_array()
                    .ok_or("projection output")?;
                let start = std::time::Instant::now();
                let actual = cpu_order_bf16_linear(&x, &w, &stream)?;
                let actual =
                    mlx_ffi::ops::to_vec_f32(&cast(&actual, DType::Float32, &stream)?, &stream)
                        .map_err(|error| {
                            format!(
                                "{error}; {:?}",
                                LAST_NATIVE_ERROR.with(|x| x.borrow_mut().take())
                            )
                        })?;
                assert_eq!(actual.len(), expected.len());
                let mut changed = 0;
                let mut max = 0f32;
                for (i, (&a, b)) in actual.iter().zip(expected).enumerate() {
                    let b = b.as_f64().unwrap() as f32;
                    if a != b {
                        changed += 1;
                        max = max.max((a - b).abs());
                        if changed <= 3 {
                            eprintln!(
                                "{name} position={position} index={i} actual={a} expected={b}"
                            );
                        }
                    }
                }
                eprintln!(
                    "source_order projection={name} position={position} changed={changed} max_abs={max} elapsed={:?}",
                    start.elapsed()
                );
                assert_eq!(
                    changed, 0,
                    "source-compatible BF16 projection must match every independent output"
                );
            }
        }
        Ok(())
    }
}

thread_local! {static CPU_ORDER_RMS_KERNEL:std::cell::RefCell<Option<CpuOrderKernel>>=const{std::cell::RefCell::new(None)};}
fn new_rms_order_kernel() -> Result<CpuOrderKernel> {
    // Source reduction schedule: pinned PyTorch d0f2af8... SumKernel.cpp
    // multi_row_sum/vectorized_inner_sum (DEFAULT ARM, four F32 lanes).
    let source = std::ffi::CString::new(
        r#"
uint row=thread_position_in_grid.x;
if(row>=ROWS)return;
uint base=row*H;
float4 acc[4][8];
for(int level=0;level<4;++level)for(int r=0;r<8;++r)acc[level][r]=float4(0);
int vec_size=H/4;int size=vec_size/8;int step=1<<P;int mask=step-1;int i=0;
while(i+step<=size){
  for(int j=0;j<step;++j,++i){
    for(int r=0;r<8;++r){
      uint k=base+i*32+r*4;
      float4 v=float4(x[k],x[k+1],x[k+2],x[k+3]);
      float4 squared=v*v;
      acc[0][r]=acc[0][r]+squared;
    }
  }
  for(int level=1;level<4;++level){
    for(int r=0;r<8;++r){acc[level][r]=acc[level][r]+acc[level-1][r];acc[level-1][r]=float4(0);}
    if((i&(mask<<(level*P)))!=0)break;
  }
}
for(;i<size;++i){
  for(int r=0;r<8;++r){
    uint k=base+i*32+r*4;
    float4 v=float4(x[k],x[k+1],x[k+2],x[k+3]);
    float4 squared=v*v;
    acc[0][r]=acc[0][r]+squared;
  }
}
for(int level=1;level<4;++level)for(int r=0;r<8;++r)acc[0][r]=acc[0][r]+acc[level][r];
i=size*8;
for(;i+2<=vec_size;i+=2){
  for(int h=0;h<2;++h){
    uint k=base+(i+h)*4;
    float4 v=float4(x[k],x[k+1],x[k+2],x[k+3]);
    float4 squared=v*v;
    acc[0][h]=acc[0][h]+squared;
  }
}
for(int r=2;r<8;r+=2)for(int h=0;h<2;++h)acc[0][h]=acc[0][h]+acc[0][r+h];
float total=0;
for(int k=i*4;k<H;++k){float v=x[base+k];float squared=v*v;total=total+squared;}
for(int h=0;h<2;++h){
  total=total+acc[0][h].x;total=total+acc[0][h].y;
  total=total+acc[0][h].z;total=total+acc[0][h].w;
}
out[row]=total/float(H);
"#,
    )?;
    let mut input_names = [c"x".as_ptr()];
    let mut output_names = [c"out".as_ptr()];
    // SAFETY: static names copied into uniquely owned native vectors.
    let mut state = unsafe {
        CpuOrderKernel {
            inputs: sys::mlx_vector_string_new_data(input_names.as_mut_ptr(), 1),
            outputs: sys::mlx_vector_string_new_data(output_names.as_mut_ptr(), 1),
            kernel: sys::mlx_fast_metal_kernel {
                ctx: std::ptr::null_mut(),
            },
            _source: source,
        }
    };
    if state.inputs.ctx.is_null() || state.outputs.ctx.is_null() {
        return Err(kernel_error("RMS kernel name allocation"));
    }
    // SAFETY: owned names/source/header remain valid through kernel construction and cache lifetime.
    state.kernel = unsafe {
        sys::mlx_fast_metal_kernel_new(
            c"inkling_torch_cpu_mean_square".as_ptr(),
            state.inputs,
            state.outputs,
            state._source.as_ptr(),
            c"#pragma clang fp reassociate(off)\n#pragma clang fp contract(off)\n".as_ptr(),
            true,
            false,
        )
    };
    if state.kernel.ctx.is_null() {
        return Err(kernel_error("RMS kernel construction"));
    }
    Ok(state)
}
/// F32 square, pinned source sum schedule, then F32 division. The last
/// dimension is reduced with keepdims; native arrays remain on Metal.
pub(crate) fn source_order_mean_square(x: &Array, s: &Stream) -> Result<Array> {
    initialize_errors();
    let h = *x.shape().last().ok_or("RMS input rank")?;
    if x.dtype() != DType::Float32 || h == 0 || x.size() == 0 || x.size() > i32::MAX as usize {
        return Err("RMS input dimensions/dtype".into());
    }
    let rows = x.size() / h;
    let h = i32::try_from(h)?;
    let rows = i32::try_from(rows)?;
    let ilp_rows = h as usize / 32;
    let ceil_log2 = if ilp_rows <= 1 {
        0
    } else {
        usize::BITS - (ilp_rows - 1).leading_zeros()
    };
    let power = 4.max(ceil_log2 / 4);
    if power > 6 {
        return Err("RMS cascade shift overflow".into());
    }
    let mut shape = x.shape().to_vec();
    *shape.last_mut().ok_or("RMS input rank")? = 1;
    let dimensions: Vec<i32> = shape
        .iter()
        .map(|&v| i32::try_from(v))
        .collect::<std::result::Result<_, _>>()?;
    CPU_ORDER_RMS_KERNEL.with(|slot| -> Result<Array> {
        let mut slot = slot.borrow_mut();
        if slot.is_none() {
            *slot = Some(new_rms_order_kernel()?);
        }
        let state = slot.as_ref().ok_or("missing RMS kernel")?;
        // SAFETY: uniquely owned configuration checked for null before use.
        let config = CpuOrderConfig(unsafe { sys::mlx_fast_metal_kernel_config_new() });
        if config.0.ctx.is_null() {
            return Err(kernel_error("RMS config allocation"));
        }
        // SAFETY: all dimensions/grid/shift bounds validated before configuring the owned handle.
        let statuses = unsafe {
            [
                sys::mlx_fast_metal_kernel_config_add_output_arg(
                    config.0,
                    dimensions.as_ptr(),
                    dimensions.len(),
                    DType::Float32 as u32,
                ),
                sys::mlx_fast_metal_kernel_config_set_grid(config.0, rows, 1, 1),
                sys::mlx_fast_metal_kernel_config_set_thread_group(config.0, 32, 1, 1),
                sys::mlx_fast_metal_kernel_config_add_template_arg_int(config.0, c"H".as_ptr(), h),
                sys::mlx_fast_metal_kernel_config_add_template_arg_int(
                    config.0,
                    c"ROWS".as_ptr(),
                    rows,
                ),
                sys::mlx_fast_metal_kernel_config_add_template_arg_int(
                    config.0,
                    c"P".as_ptr(),
                    power as i32,
                ),
            ]
        };
        if statuses.iter().any(|&v| v != 0) {
            return Err(kernel_error("RMS configuration"));
        }
        let inputs = mlx_ffi::VectorArray::from_arrays(std::slice::from_ref(x))?;
        let mut outputs = sys::mlx_vector_array {
            ctx: std::ptr::null_mut(),
        };
        // SAFETY: validated live inputs and owned kernel/config retained through graph construction.
        let status = unsafe {
            sys::mlx_fast_metal_kernel_apply(
                &mut outputs,
                state.kernel,
                inputs.as_raw(),
                config.0,
                s.as_raw(),
            )
        };
        if status != 0 {
            if !outputs.ctx.is_null() {
                // SAFETY: uniquely owned unadopted error-path output.
                unsafe { sys::mlx_vector_array_free(outputs) };
            }
            return Err(kernel_error("RMS kernel apply"));
        }
        Ok(mlx_ffi::VectorArray::from_raw(outputs)?.get(0)?)
    })
}

#[cfg(all(test, target_os = "macos", target_arch = "aarch64"))]
mod rms_source_order_tests {
    use super::*;
    #[test]
    fn source_order_mean_square_matches_independent_cpu_rows() -> Result<()> {
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../tests/fixtures/rms-reference.json"))?;
        assert_eq!(
            fixture["torch_commit"],
            "d0f2af8b66b20da4baa50644c0cd3f887a2eae2e"
        );
        let device = mlx_ffi::Device::new(mlx_ffi::DeviceType::Gpu, 0)?;
        let stream = Stream::new(&device)?;
        let op = TensorOps(&stream);
        for case in fixture["cases"].as_array().ok_or("RMS cases")? {
            let raw = &case["raw_states"];
            let shape: Vec<i32> = raw["shape"]
                .as_array()
                .ok_or("RMS shape")?
                .iter()
                .map(|v| i32::try_from(v.as_u64().unwrap()))
                .collect::<std::result::Result<_, _>>()?;
            let values: Vec<f32> = raw["values"]
                .as_array()
                .ok_or("RMS values")?
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();
            let x = Array::from_f32_slice(&values, &shape)?;
            let mean = source_order_mean_square(&x, &stream)?;
            let actual = mlx_ffi::ops::to_vec_f32(&mean, &stream).map_err(|error| {
                format!(
                    "{error}; {:?}",
                    LAST_NATIVE_ERROR.with(|x| x.borrow_mut().take())
                )
            })?;
            let expected: Vec<f32> = case["mean_square"]["values"]
                .as_array()
                .ok_or("expected mean")?
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();
            assert_eq!(actual, expected, "source-order RMS mean {}", case["label"]);
            let inverse = op.div(
                &op.scalar(1.)?,
                &op.sqrt(&op.add(&mean, &op.scalar(1e-6)?)?)?,
            )?;
            let actual = mlx_ffi::ops::to_vec_f32(&inverse, &stream)?;
            let expected: Vec<f32> = case["inverse_rms"]["values"]
                .as_array()
                .ok_or("expected inverse")?
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();
            assert_eq!(
                actual, expected,
                "existing inverse after source-order mean {}",
                case["label"]
            );
            let actual = mlx_ffi::ops::to_vec_f32(&op.mul(&x, &inverse)?, &stream)?;
            let expected: Vec<f32> = case["normalized_states"]["values"]
                .as_array()
                .ok_or("expected normalized states")?
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();
            assert_eq!(
                actual, expected,
                "normalized source-order RMS {}",
                case["label"]
            );
        }
        Ok(())
    }
}
