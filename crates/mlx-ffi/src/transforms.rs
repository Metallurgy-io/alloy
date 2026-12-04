//! Native transformations over worker-local closures and MLX-owned arrays.
//! Operations inside the supplied closure select streams. Differentiation
//! follows those graphs; it does not change process-wide placement defaults.
use crate::{Array, Closure, Error, Result, VectorArray, bindings as sys, check};

/// Vectorize the public native MLX callable over requested axes.
/// `-1` in `in_axes` means an unmapped input (native C++ convention). Empty
/// input and output axes together request MLX's default axis-zero inference.
/// Native validates axis counts, mapped sizes and operation vmap support.
pub fn vmap(function: &Closure, in_axes: &[i32], out_axes: &[i32]) -> Result<Closure> {
    let mut output = Closure {
        raw: sys::mlx_closure {
            ctx: std::ptr::null_mut(),
        },
    };
    // SAFETY: unique owned output; borrowed live function and readable slices.
    // Native vmap copies axes and retains the source callback payload.
    check(unsafe {
        sys::mlx_alloy_vmap(
            &mut output.raw,
            function.as_raw(),
            in_axes.as_ptr(),
            in_axes.len(),
            out_axes.as_ptr(),
            out_axes.len(),
        )
    })?;
    if output.raw.ctx.is_null() {
        return Err(Error::NullHandle);
    }
    Ok(output)
}

/// Native recomputation checkpoint for reverse-mode differentiation.
/// Retains the source callback independently of its Rust handle; checkpoint
/// evaluation and transformation behavior remains the upstream MLX contract.
pub fn checkpoint(function: &Closure) -> Result<Closure> {
    let mut output = Closure {
        raw: sys::mlx_closure {
            ctx: std::ptr::null_mut(),
        },
    };
    // SAFETY: unique owned output and borrowed live native function.
    check(unsafe { sys::mlx_checkpoint(&mut output.raw, function.as_raw()) })?;
    if output.raw.ctx.is_null() {
        return Err(Error::NullHandle);
    }
    Ok(output)
}

/// Owned transformed callable computing all values and gradients of the first
/// scalar output. Auxiliary outputs are returned with stop-gradient semantics.
/// Like native closures, this handle stays on its owning worker thread.
///
/// ```compile_fail
/// let source = mlx_ffi::Closure::wrap_fn(|inputs| inputs.to_vec()).unwrap();
/// let gradient = mlx_ffi::transforms::value_and_grad(&source, &[0]).unwrap();
/// std::thread::spawn(move || drop(gradient));
/// ```
pub struct ValueAndGrad {
    raw: sys::mlx_closure_value_and_grad,
}

/// Construct native value-and-gradient computation for selected input indices.
/// Native validation may be deferred until application. Negative indices are
/// normalized at application; gradients follow sorted normalized input order.
pub fn value_and_grad(function: &Closure, argnums: &[i32]) -> Result<ValueAndGrad> {
    let mut output = ValueAndGrad {
        raw: sys::mlx_closure_value_and_grad {
            ctx: std::ptr::null_mut(),
        },
    };
    // SAFETY: owned output target, borrowed live function and readable indices.
    // Native std::function retains the source callback's shared payload.
    check(unsafe {
        sys::mlx_value_and_grad(
            &mut output.raw,
            function.as_raw(),
            argnums.as_ptr(),
            argnums.len(),
        )
    })?;
    if output.raw.ctx.is_null() {
        return Err(Error::NullHandle);
    }
    Ok(output)
}

impl ValueAndGrad {
    /// Construct owned lazy values and gradients for these input arrays.
    /// The first function output must be scalar, as required by native MLX.
    pub fn apply(&self, inputs: &[Array]) -> Result<Differential> {
        let inputs = VectorArray::from_arrays(inputs)?;
        let mut values = VectorArray::from_arrays(&[])?;
        let mut derivatives = VectorArray::from_arrays(&[])?;
        // SAFETY: live borrowed callable/inputs and distinct owned outputs.
        check(unsafe {
            sys::mlx_closure_value_and_grad_apply(
                &mut values.raw,
                &mut derivatives.raw,
                self.raw,
                inputs.as_raw(),
            )
        })?;
        Ok(Differential {
            values: values.to_arrays()?,
            derivatives: derivatives.to_arrays()?,
        })
    }
}

impl Drop for ValueAndGrad {
    fn drop(&mut self) {
        if !self.raw.ctx.is_null() {
            // SAFETY: uniquely owned native transformed callable.
            unsafe { sys::mlx_closure_value_and_grad_free(self.raw) };
        }
    }
}

/// Owned gradient-only composition over native value-and-gradient evaluation.
pub struct Gradient(ValueAndGrad);

/// Construct a native gradient function; auxiliary values are discarded.
/// Input-index semantics are identical to [`value_and_grad`].
pub fn grad(function: &Closure, argnums: &[i32]) -> Result<Gradient> {
    value_and_grad(function, argnums).map(Gradient)
}

impl Gradient {
    /// Return owned gradient arrays in sorted normalized input-index order.
    pub fn apply(&self, inputs: &[Array]) -> Result<Vec<Array>> {
        Ok(self.0.apply(inputs)?.derivatives)
    }
}

/// Owned lazy values and derivatives. The returned arrays retain their graph
/// dependencies independently of the input handles and the Rust closure.
pub struct Differential {
    /// Function outputs in the original output order.
    pub values: Vec<Array>,
    /// JVPs in output order, or VJPs in primal-input order.
    pub derivatives: Vec<Array>,
}

/// Evaluate a function and construct its Jacobian-vector product in MLX.
/// Tangents match primal count and shape. Native dtype and transformation
/// validation applies; callback panics return errors at the shared boundary.
pub fn jvp(function: &Closure, primals: &[Array], tangents: &[Array]) -> Result<Differential> {
    differentiate(function, primals, tangents, true)
}

/// Evaluate a function and construct its vector-Jacobian product in MLX.
/// Cotangents match differentiable outputs; native stop-gradient rules apply.
/// Broadcasting gradients and dtype conversions remain native operations.
pub fn vjp(function: &Closure, primals: &[Array], cotangents: &[Array]) -> Result<Differential> {
    differentiate(function, primals, cotangents, false)
}

fn differentiate(
    function: &Closure,
    primals: &[Array],
    vectors: &[Array],
    forward: bool,
) -> Result<Differential> {
    let primals = VectorArray::from_arrays(primals)?;
    let vectors = VectorArray::from_arrays(vectors)?;
    // Start with owned empty vectors so both outputs are cleaned even when
    // native construction or adoption of a later result fails partway.
    let mut values = VectorArray::from_arrays(&[])?;
    let mut derivatives = VectorArray::from_arrays(&[])?;
    // SAFETY: distinct, owned output slots; borrowed live function and vectors.
    // Native validates primal/vector counts and shapes before graph operations.
    let status = unsafe {
        if forward {
            sys::mlx_jvp(
                &mut values.raw,
                &mut derivatives.raw,
                function.as_raw(),
                primals.as_raw(),
                vectors.as_raw(),
            )
        } else {
            sys::mlx_vjp(
                &mut values.raw,
                &mut derivatives.raw,
                function.as_raw(),
                primals.as_raw(),
                vectors.as_raw(),
            )
        }
    };
    check(status)?;
    Ok(Differential {
        values: values.to_arrays()?,
        derivatives: derivatives.to_arrays()?,
    })
}
