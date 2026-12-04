//! Explicit copied and borrowed host interoperability without dtype conversion.
use crate::{Array, DType, Result, Stream, ops};

mod sealed {
    pub trait Sealed {}
}

/// Exact F16 storage bits, without an integer-to-float conversion.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct F16Bits(pub u16);
/// Exact BF16 storage bits, without an integer-to-float conversion.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bf16Bits(pub u16);

/// Sealed correspondence between a host element and one native dtype.
/// Implementations preserve exact storage and never infer numerical casts.
pub trait HostElement: sealed::Sealed + Copy {
    /// Native storage dtype.
    const DTYPE: DType;
    /// Copy a correctly shaped host slice into native owned storage.
    fn copied_array(values: &[Self], shape: &[i32]) -> Result<Array>;
    /// Borrow evaluated row-contiguous native storage of this exact dtype.
    fn borrowed(array: &Array) -> Result<&[Self]>;
}

macro_rules! primitive {
    ($ty:ty,$dtype:ident,$create:ident,$read:ident) => {
        impl sealed::Sealed for $ty {}
        impl HostElement for $ty {
            const DTYPE: DType = DType::$dtype;
            fn copied_array(values: &[Self], shape: &[i32]) -> Result<Array> {
                Array::$create(values, shape)
            }
            fn borrowed(array: &Array) -> Result<&[Self]> {
                array.$read()
            }
        }
    };
}
primitive!(bool, Bool, from_bool_slice, data_bool);
primitive!(u8, Uint8, from_u8_slice, data_u8);
primitive!(u16, Uint16, from_u16_slice, data_u16);
primitive!(u32, Uint32, from_u32_slice, data_u32);
primitive!(u64, Uint64, from_u64_slice, data_u64);
primitive!(i8, Int8, from_i8_slice, data_i8);
primitive!(i16, Int16, from_i16_slice, data_i16);
primitive!(i32, Int32, from_i32_slice, data_i32);
primitive!(i64, Int64, from_i64_slice, data_i64);
primitive!(f32, Float32, from_f32_slice, data_f32);
primitive!(f64, Float64, from_f64_slice, data_f64);
primitive!([f32; 2], Complex64, from_complex64_slice, data_complex64);

macro_rules! half_bits {
    ($ty:ident,$dtype:ident,$create:ident,$read:ident) => {
        impl sealed::Sealed for $ty {}
        impl HostElement for $ty {
            const DTYPE: DType = DType::$dtype;
            fn copied_array(values: &[Self], shape: &[i32]) -> Result<Array> {
                // SAFETY: repr(transparent) u16 wrapper, same element count
                // and lifetime; no numerical interpretation or mutation.
                let bits = unsafe {
                    std::slice::from_raw_parts(values.as_ptr().cast::<u16>(), values.len())
                };
                Array::$create(bits, shape)
            }
            fn borrowed(array: &Array) -> Result<&[Self]> {
                let bits = array.$read()?;
                // SAFETY: repr(transparent) u16 wrapper permits all bit
                // patterns; the returned borrow retains the array lifetime.
                Ok(unsafe { std::slice::from_raw_parts(bits.as_ptr().cast::<Self>(), bits.len()) })
            }
        }
    };
}
half_bits!(F16Bits, Float16, from_f16_bits, data_f16_bits);
half_bits!(Bf16Bits, BFloat16, from_bf16_bits, data_bf16_bits);

/// Explicit synchronous copy from typed host values into a native owned array.
pub fn from_slice<T: HostElement>(values: &[T], shape: &[i32]) -> Result<Array> {
    T::copied_array(values, shape)
}

/// Borrow exact evaluated contiguous storage. Does not evaluate or copy.
/// A wrong dtype, unevaluated graph or strided layout returns a typed error.
///
/// ```compile_fail
/// let values={
///     let a=mlx_ffi::interop::from_slice(&[1.0f64],&[1]).unwrap();
///     mlx_ffi::interop::borrow::<f64>(&a).unwrap()
/// };
/// println!("{}",values[0]);
/// ```
pub fn borrow<T: HostElement>(array: &Array) -> Result<&[T]> {
    T::borrowed(array)
}

/// Explicit copied readback through the caller's stream. Materializes a native
/// contiguous array, evaluates/synchronizes, then copies exact typed storage.
/// No dtype conversion or silent processor fallback is performed.
pub fn copy_to_host<T: HostElement>(
    array: &Array,
    stream: &Stream,
) -> ops::OperationResult<Vec<T>> {
    if array.dtype() != T::DTYPE {
        return Err(crate::Error::DTypeMismatch.into());
    }
    let array = ops::native::contiguous(array, stream)?;
    array.eval()?;
    stream.synchronize()?;
    let values = T::borrowed(&array)?;
    let mut output = Vec::new();
    output
        .try_reserve_exact(values.len())
        .map_err(|_| ops::OperationError::AllocationFailed("typed host readback"))?;
    output.extend_from_slice(values);
    Ok(output)
}
