//! Safe wrappers for MLX distributed groups and collectives.
//!
//! Group initialization, capability queries, and collective operations delegate
//! directly to MLX without silent CPU fallbacks or synthetic results.
use crate::ops::{OperationError, OperationResult, PendingArray};
use crate::{Array, DType, Error, Stream, bindings as sys};
use std::ffi::CStr;
use std::marker::PhantomData;
use std::os::raw::{c_int, c_void};
use std::ptr;

/// Owned handle to an MLX distributed communication group.
pub struct Group {
    raw: sys::mlx_distributed_group,
    _not_send_sync: PhantomData<*mut c_void>,
}

impl Drop for Group {
    fn drop(&mut self) {
        if !self.raw.ctx.is_null() {
            // SAFETY: this handle exclusively owns the native distributed group.
            unsafe {
                sys::mlx_distributed_group_free(self.raw);
            }
        }
    }
}

/// Query whether a named MLX distributed backend (such as `"any"`, `"ring"`,
/// `"mpi"`, `"nccl"`, or `"jaccl"`) is available on this host.
pub fn is_available(backend: &CStr) -> OperationResult<bool> {
    let mut available = false;
    // SAFETY: `available` is a valid out-pointer and `backend` is NUL-terminated.
    let status =
        unsafe { sys::mlx_alloy_distributed_is_available(&mut available, backend.as_ptr()) };
    if status != 0 {
        return Err(OperationError::Mlx(Error::Status(status)));
    }
    Ok(available)
}

/// Clear any cached MLX distributed backend groups.
pub fn clear_backends() -> OperationResult<()> {
    // SAFETY: calls MLX's thread-safe backend cache reset.
    let status = unsafe { sys::mlx_distributed_clear_backends() };
    if status != 0 {
        return Err(OperationError::Mlx(Error::Status(status)));
    }
    Ok(())
}

impl Group {
    /// Initialize an MLX distributed group.
    ///
    /// Pass `backend = None` to use MLX's default `"any"` backend selection.
    /// When `strict` is `true`, MLX fails if the requested backend cannot form
    /// a distributed group; when `false`, MLX returns a single-rank local group.
    pub fn init(strict: bool, backend: Option<&CStr>) -> OperationResult<Self> {
        let mut raw = sys::mlx_distributed_group {
            ctx: ptr::null_mut(),
        };
        let bk = backend.unwrap_or(c"any");
        // SAFETY: `raw` is a valid out-pointer and `bk` is NUL-terminated.
        let status = unsafe { sys::mlx_distributed_init(&mut raw, strict, bk.as_ptr()) };
        if status != 0 {
            if !raw.ctx.is_null() {
                // SAFETY: free any partial handle written before failure.
                unsafe { sys::mlx_distributed_group_free(raw) };
            }
            return Err(OperationError::Mlx(Error::Status(status)));
        }
        if raw.ctx.is_null() {
            return Err(OperationError::Mlx(Error::NullHandle));
        }
        Ok(Self {
            raw,
            _not_send_sync: PhantomData,
        })
    }

    /// Return the rank of the current process within this group.
    pub fn rank(&self) -> OperationResult<i32> {
        let mut rank: c_int = 0;
        // SAFETY: `rank` is a valid out-pointer and `self.raw` is a live group.
        let status = unsafe { sys::mlx_distributed_group_get_rank(&mut rank, self.raw) };
        if status != 0 {
            return Err(OperationError::Mlx(Error::Status(status)));
        }
        Ok(rank)
    }

    /// Return the number of processes in this group.
    pub fn size(&self) -> OperationResult<i32> {
        let mut size: c_int = 0;
        // SAFETY: `size` is a valid out-pointer and `self.raw` is a live group.
        let status = unsafe { sys::mlx_distributed_group_get_size(&mut size, self.raw) };
        if status != 0 {
            return Err(OperationError::Mlx(Error::Status(status)));
        }
        Ok(size)
    }

    /// Split this group into sub-groups by `color` and `key`.
    pub fn split(&self, color: i32, key: i32) -> OperationResult<Self> {
        let mut raw = sys::mlx_distributed_group {
            ctx: ptr::null_mut(),
        };
        // SAFETY: `raw` is a valid out-pointer and `self.raw` is a live group.
        let status = unsafe { sys::mlx_distributed_group_split(&mut raw, self.raw, color, key) };
        if status != 0 {
            if !raw.ctx.is_null() {
                // SAFETY: free any partial handle written before failure.
                unsafe { sys::mlx_distributed_group_free(raw) };
            }
            return Err(OperationError::Mlx(Error::Status(status)));
        }
        if raw.ctx.is_null() {
            return Err(OperationError::Mlx(Error::NullHandle));
        }
        Ok(Self {
            raw,
            _not_send_sync: PhantomData,
        })
    }

    /// Borrow the raw `mlx_distributed_group` handle.
    pub fn as_raw(&self) -> sys::mlx_distributed_group {
        self.raw
    }
}

/// Gather and concatenate `input` across all ranks in `group`.
pub fn all_gather(input: &Array, group: &Group, stream: &Stream) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live input, group, and stream; unique output slot.
    let status = unsafe {
        sys::mlx_distributed_all_gather(
            &mut out.raw,
            input.as_raw(),
            group.as_raw(),
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// Elementwise maximum reduction across all ranks in `group`.
pub fn all_max(input: &Array, group: &Group, stream: &Stream) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live input, group, and stream; unique output slot.
    let status = unsafe {
        sys::mlx_distributed_all_max(
            &mut out.raw,
            input.as_raw(),
            group.as_raw(),
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// Elementwise minimum reduction across all ranks in `group`.
pub fn all_min(input: &Array, group: &Group, stream: &Stream) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live input, group, and stream; unique output slot.
    let status = unsafe {
        sys::mlx_distributed_all_min(
            &mut out.raw,
            input.as_raw(),
            group.as_raw(),
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// Elementwise sum reduction across all ranks in `group`.
pub fn all_sum(input: &Array, group: &Group, stream: &Stream) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live input, group, and stream; unique output slot.
    let status = unsafe {
        sys::mlx_distributed_all_sum(
            &mut out.raw,
            input.as_raw(),
            group.as_raw(),
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// Sum-reduce and scatter `input` along the first axis across all ranks in `group`.
pub fn sum_scatter(input: &Array, group: &Group, stream: &Stream) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live input, group, and stream; unique output slot.
    let status = unsafe {
        sys::mlx_distributed_sum_scatter(
            &mut out.raw,
            input.as_raw(),
            group.as_raw(),
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// Send `input` to rank `dst` in `group`, returning a dependency-tracked array.
pub fn send(input: &Array, dst: i32, group: &Group, stream: &Stream) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live input, group, and stream; unique output slot.
    let status = unsafe {
        sys::mlx_distributed_send(
            &mut out.raw,
            input.as_raw(),
            dst,
            group.as_raw(),
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// Receive an array of `shape` and `dtype` from rank `src` in `group`.
pub fn recv(
    shape: &[i32],
    dtype: DType,
    src: i32,
    group: &Group,
    stream: &Stream,
) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: readable shape slice, borrowed live group and stream, unique output slot.
    let status = unsafe {
        sys::mlx_distributed_recv(
            &mut out.raw,
            shape.as_ptr(),
            shape.len(),
            dtype as u32,
            src,
            group.as_raw(),
            stream.as_raw(),
        )
    };
    out.finish(status)
}

/// Receive an array with the same shape and dtype as `like` from rank `src` in `group`.
pub fn recv_like(like: &Array, src: i32, group: &Group, stream: &Stream) -> OperationResult<Array> {
    let mut out = PendingArray::new();
    // SAFETY: borrowed live array, group, and stream; unique output slot.
    let status = unsafe {
        sys::mlx_distributed_recv_like(
            &mut out.raw,
            like.as_raw(),
            src,
            group.as_raw(),
            stream.as_raw(),
        )
    };
    out.finish(status)
}
