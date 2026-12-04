//! Dtype-general MLX operations. Numerical work, promotion, broadcasting and
//! backend dispatch remain native. Legacy model-specific F32 helpers retain
//! their stricter contracts in the parent module.
//!
//! `Unary::Sort` and `Unary::Argsort` select the C++ no-axis overloads, which
//! flatten the input. They do not select Python's default last-axis overload.
use super::{OperationError, OperationResult, PendingArray};
use crate::{Array, DType, Stream, bindings as sys};

macro_rules! reduction_operations {
    ($($variant:ident => ($all:ident,$axes:ident) = $name:literal),* $(,)?) => {
        /// Dtype-general reductions with native accumulation and output types.
        #[derive(Debug,Clone,Copy,PartialEq,Eq)]
        pub enum Reduction {
            $(#[doc=concat!("Native `",$name,"` reduction.")] $variant),*
        }
        impl Reduction {
            /// Every reduction exposed by this interface.
            pub const ALL: &'static [Self]=&[$(Self::$variant),*];
            /// Upstream operation name.
            pub fn name(self)->&'static str {match self {$(Self::$variant=>$name),*}}
            /// Resolve an upstream operation name.
            pub fn from_name(name:&str)->Option<Self> {Self::ALL.iter().copied().find(|op|op.name()==name)}
            /// Build an owned lazy reduction. `None` reduces all axes;
            /// `Some(&[])` selects the native empty-axis form. Negative axes
            /// and keepdims retain MLX semantics. No host reduction or cast.
            pub fn apply(self,input:&Array,axes:Option<&[i32]>,keepdims:bool,stream:&Stream)->OperationResult<Array> {
                let mut out=PendingArray::new();
                // SAFETY: borrowed live input/stream, readable optional axes
                // and unique output. Native validates axes and dtype.
                let status=unsafe {match (self,axes) {
                    $((Self::$variant,None)=>sys::$all(&mut out.raw,input.as_raw(),keepdims,stream.as_raw()),
                    (Self::$variant,Some(axes))=>sys::$axes(&mut out.raw,input.as_raw(),axes.as_ptr(),axes.len(),keepdims,stream.as_raw())),*
                }};
                out.finish(status)
            }
        }
    };
}

reduction_operations! {
    All => (mlx_all,mlx_all_axes) = "all",
    Any => (mlx_any,mlx_any_axes) = "any",
    Sum => (mlx_sum,mlx_sum_axes) = "sum",
    Prod => (mlx_prod,mlx_prod_axes) = "prod",
    Min => (mlx_min,mlx_min_axes) = "min",
    Max => (mlx_max,mlx_max_axes) = "max",
    Mean => (mlx_mean,mlx_mean_axes) = "mean",
    Median => (mlx_median,mlx_median_axes) = "median",
    Logsumexp => (mlx_logsumexp,mlx_logsumexp_axes) = "logsumexp",
}

/// Return a native row-contiguous array without changing its dtype.
/// MLX may retain or copy storage; no allocation-reuse guarantee is implied.
pub fn contiguous(input: &Array, stream: &Stream) -> OperationResult<Array> {
    let mut output = PendingArray::new();
    // SAFETY: live borrowed input/stream; a uniquely owned output target.
    let status =
        unsafe { sys::mlx_contiguous(&mut output.raw, input.as_raw(), false, stream.as_raw()) };
    output.finish(status)
}

/// Reinterpret F32/I32/U32 elements as another one of those 32-bit types,
/// preserving shape and bit patterns. This is an owned native graph view,
/// not a numerical cast or a borrowed host pointer. MLX handles strided input
/// storage. Size-changing and other dtype views are outside this subset.
pub fn bitcast_32(input: &Array, dtype: DType, stream: &Stream) -> OperationResult<Array> {
    let supported = |dtype| matches!(dtype, DType::Float32 | DType::Int32 | DType::Uint32);
    if !supported(input.dtype()) || !supported(dtype) {
        return Err(OperationError::InvalidInput(
            "bitcast_32 requires F32/I32/U32 types",
        ));
    }
    let mut output = PendingArray::new();
    // SAFETY: live borrowed array/stream, equal-sized native dtypes and unique
    // output. Native graph ownership retains input storage without a Rust view.
    let status = unsafe {
        sys::mlx_view(
            &mut output.raw,
            input.as_raw(),
            dtype as sys::mlx_dtype,
            stream.as_raw(),
        )
    };
    output.finish(status)
}

/// Native softmax, preserving explicit precision policy and dtype behavior.
/// `None` selects the C++ all-axis overload; it does not select Python's last
/// axis default. `Some(&[])` selects native empty-axis semantics.
pub fn softmax(
    input: &Array,
    axes: Option<&[i32]>,
    precise: bool,
    stream: &Stream,
) -> OperationResult<Array> {
    if input.size() != 0
        && let Some(axes) = axes
    {
        let rank = input.ndim() as i64;
        for &axis in axes {
            let normalized = if axis < 0 {
                i64::from(axis) + rank
            } else {
                i64::from(axis)
            };
            if normalized < 0 || normalized >= rank {
                return Err(OperationError::InvalidInput(
                    "softmax axis is out of bounds",
                ));
            }
        }
    }
    let mut output = PendingArray::new();
    // SAFETY: live handles, owned output and readable optional axes. On
    // nonempty input every axis is checked before native's fast-path shape
    // lookup (which precedes general reduction validation). Empty input returns
    // before those lookups natively and retains upstream's permissive behavior.
    let status = unsafe {
        match axes {
            None => sys::mlx_softmax(&mut output.raw, input.as_raw(), precise, stream.as_raw()),
            Some(axes) => sys::mlx_softmax_axes(
                &mut output.raw,
                input.as_raw(),
                axes.as_ptr(),
                axes.len(),
                precise,
                stream.as_raw(),
            ),
        }
    };
    output.finish(status)
}

/// Elementwise native addition with MLX dtype promotion and broadcasting.
///
/// Borrow inputs on `stream` and return an owned lazy graph. Native invalid
/// shape/dtype/backend failures return errors; there is no host fallback.
pub fn add(a: &Array, b: &Array, stream: &Stream) -> OperationResult<Array> {
    let mut output = PendingArray::new();
    // SAFETY: borrowed live handles and a uniquely owned output target.
    let status = unsafe { sys::mlx_add(&mut output.raw, a.as_raw(), b.as_raw(), stream.as_raw()) };
    output.finish(status)
}

macro_rules! unary_operations {
    ($($variant:ident => $ffi:ident = $name:literal),* $(,)?) => {
        /// Native unary operations, including their upstream default-axis forms.
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum Unary {
            $(#[doc = concat!("MLX `", $name, "` with native shape/dtype semantics.")]
              $variant),*
        }
        impl Unary {
            /// Every operation exposed by this typed interface.
            pub const ALL: &'static [Self] = &[$(Self::$variant),*];
            /// The upstream operation name.
            pub fn name(self) -> &'static str { match self { $(Self::$variant => $name),* } }
            /// Resolve a documented upstream operation name.
            pub fn from_name(name: &str) -> Option<Self> {
                Self::ALL.iter().copied().find(|op| op.name() == name)
            }
            /// Build a lazy graph on the supplied stream. MLX owns dtype,
            /// output shape, transformation rules and backend dispatch.
            pub fn apply(self, input: &Array, stream: &Stream) -> OperationResult<Array> {
                let mut output = PendingArray::new();
                // SAFETY: borrowed live input/stream; output is uniquely owned.
                let status = unsafe { match self {
                    $(Self::$variant => sys::$ffi(&mut output.raw, input.as_raw(), stream.as_raw())),*
                }};
                output.finish(status)
            }
        }
    };
}

macro_rules! binary_operations {
    ($($variant:ident => $ffi:ident = $name:literal),* $(,)?) => {
        /// Native binary operations with upstream promotion and broadcasting.
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum Binary {
            $(#[doc = concat!("MLX `", $name, "` with native shape/dtype semantics.")]
              $variant),*
        }
        impl Binary {
            /// Every operation exposed by this typed interface.
            pub const ALL: &'static [Self] = &[$(Self::$variant),*];
            /// The upstream operation name.
            pub fn name(self) -> &'static str { match self { $(Self::$variant => $name),* } }
            /// Resolve a documented upstream operation name.
            pub fn from_name(name: &str) -> Option<Self> {
                Self::ALL.iter().copied().find(|op| op.name() == name)
            }
            /// Build an owned lazy graph using MLX's promotion, broadcasting,
            /// operation-specific shape checks and native transformation rules.
            pub fn apply(self, a: &Array, b: &Array, stream: &Stream) -> OperationResult<Array> {
                let mut output = PendingArray::new();
                // SAFETY: borrowed live inputs/stream; output is uniquely owned.
                let status = unsafe { match self {
                    $(Self::$variant => sys::$ffi(&mut output.raw, a.as_raw(), b.as_raw(), stream.as_raw())),*
                }};
                output.finish(status)
            }
        }
    };
}

unary_operations! {
    Abs => mlx_abs = "abs",
    Arccos => mlx_arccos = "arccos",
    Arccosh => mlx_arccosh = "arccosh",
    Arcsin => mlx_arcsin = "arcsin",
    Arcsinh => mlx_arcsinh = "arcsinh",
    Arctan => mlx_arctan = "arctan",
    Arctanh => mlx_arctanh = "arctanh",
    Argsort => mlx_argsort = "argsort",
    Atleast1d => mlx_atleast_1d = "atleast_1d",
    Atleast2d => mlx_atleast_2d = "atleast_2d",
    Atleast3d => mlx_atleast_3d = "atleast_3d",
    BitwiseInvert => mlx_bitwise_invert = "bitwise_invert",
    Ceil => mlx_ceil = "ceil",
    Copy => mlx_copy = "copy",
    Cos => mlx_cos = "cos",
    Cosh => mlx_cosh = "cosh",
    Degrees => mlx_degrees = "degrees",
    Erf => mlx_erf = "erf",
    Erfinv => mlx_erfinv = "erfinv",
    Exp => mlx_exp = "exp",
    Expm1 => mlx_expm1 = "expm1",
    Flip => mlx_flip = "flip",
    Floor => mlx_floor = "floor",
    Imag => mlx_imag = "imag",
    Isfinite => mlx_isfinite = "isfinite",
    Isinf => mlx_isinf = "isinf",
    Isnan => mlx_isnan = "isnan",
    Isneginf => mlx_isneginf = "isneginf",
    Isposinf => mlx_isposinf = "isposinf",
    Log => mlx_log = "log",
    Log10 => mlx_log10 = "log10",
    Log1p => mlx_log1p = "log1p",
    Log2 => mlx_log2 = "log2",
    MatrixTranspose => mlx_matrix_transpose = "matrix_transpose",
    Negative => mlx_negative = "negative",
    Positive => mlx_positive = "positive",
    Radians => mlx_radians = "radians",
    Real => mlx_real = "real",
    Reciprocal => mlx_reciprocal = "reciprocal",
    Rsqrt => mlx_rsqrt = "rsqrt",
    Sigmoid => mlx_sigmoid = "sigmoid",
    Sign => mlx_sign = "sign",
    Sin => mlx_sin = "sin",
    Sinh => mlx_sinh = "sinh",
    Sort => mlx_sort = "sort",
    Sqrt => mlx_sqrt = "sqrt",
    Square => mlx_square = "square",
    Squeeze => mlx_squeeze = "squeeze",
    StopGradient => mlx_stop_gradient = "stop_gradient",
    Tan => mlx_tan = "tan",
    Tanh => mlx_tanh = "tanh",
    Trace => mlx_trace = "trace",
    Trunc => mlx_trunc = "trunc",
    ZerosLike => mlx_zeros_like = "zeros_like",
    LogicalNot => mlx_logical_not = "logical_not",
}

binary_operations! {
    Add => mlx_add = "add",
    Arctan2 => mlx_arctan2 = "arctan2",
    BitwiseAnd => mlx_bitwise_and = "bitwise_and",
    BitwiseOr => mlx_bitwise_or = "bitwise_or",
    BitwiseXor => mlx_bitwise_xor = "bitwise_xor",
    Divide => mlx_divide = "divide",
    Equal => mlx_equal = "equal",
    FloorDivide => mlx_floor_divide = "floor_divide",
    Greater => mlx_greater = "greater",
    GreaterEqual => mlx_greater_equal = "greater_equal",
    Inner => mlx_inner = "inner",
    Kron => mlx_kron = "kron",
    LeftShift => mlx_left_shift = "left_shift",
    Less => mlx_less = "less",
    LessEqual => mlx_less_equal = "less_equal",
    Logaddexp => mlx_logaddexp = "logaddexp",
    LogicalAnd => mlx_logical_and = "logical_and",
    LogicalOr => mlx_logical_or = "logical_or",
    LogicalXor => mlx_logical_xor = "logical_xor",
    Matmul => mlx_matmul = "matmul",
    Maximum => mlx_maximum = "maximum",
    Minimum => mlx_minimum = "minimum",
    Multiply => mlx_multiply = "multiply",
    NotEqual => mlx_not_equal = "not_equal",
    Power => mlx_power = "power",
    Remainder => mlx_remainder = "remainder",
    RightShift => mlx_right_shift = "right_shift",
    Subtract => mlx_subtract = "subtract",
}
