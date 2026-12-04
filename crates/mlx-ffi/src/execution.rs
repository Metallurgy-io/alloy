//! Shared execution ownership. Placement follows MLX; contexts never mutate defaults.
use crate::{
    Array, Device, DeviceType, Error, Result, Stream, VectorArray, bindings as sys, check,
};

/// Native distributed backends. Availability does not establish a usable group
/// or verify networking, topology, rank discovery, or collective operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DistributedBackend {
    /// MPI backend compiled and available to MLX.
    Mpi,
    /// Native socket ring backend.
    Ring,
    /// Apple JACCL backend.
    Jaccl,
    /// NVIDIA NCCL backend.
    Nccl,
}

impl DistributedBackend {
    /// Query MLX's native backend availability without initializing a group.
    pub fn is_available(self) -> Result<bool> {
        let name = match self {
            Self::Mpi => c"mpi",
            Self::Ring => c"ring",
            Self::Jaccl => c"jaccl",
            Self::Nccl => c"nccl",
        };
        let mut available = false;
        // SAFETY: static backend name and a valid output slot; this status-bearing
        // adapter distinguishes native exceptions from a legitimate false result.
        check(unsafe { sys::mlx_alloy_distributed_is_available(&mut available, name.as_ptr()) })?;
        Ok(available)
    }
}

/// Owned inspection metadata for a worker context. Arrays and streams remain
/// on their owner thread; this metadata contains no native resource handles.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecutionInfo {
    /// Version reported by the linked native MLX library, not a Rust constant.
    pub mlx_version: String,
    /// Native macOS deployment baseline selected when building this crate.
    /// None on non-macOS targets; this is build metadata, not the running OS.
    pub macos_deployment_target: Option<String>,
    /// Whether this build includes upstream CPU FP8 F64 kernels. Metal does
    /// not support F64; this does not promise other F64 operations are present.
    pub cpu_fp8_f64_compiled: bool,
    /// Actual device of this context's stream.
    pub device_kind: DeviceType,
    /// Actual device index of this context's stream.
    pub device_index: i32,
    /// Native index of this context's resolved stream.
    pub stream_index: i32,
    /// Availability of native CPU device zero.
    pub cpu_available: bool,
    /// Availability of native GPU device zero (Metal on this macOS host).
    pub gpu_available: bool,
    /// Native distributed availability queries; collective verification is separate.
    pub distributed: Vec<(DistributedBackend, bool)>,
}

/// Query the linked MLX runtime version with owned native string cleanup.
pub fn runtime_version() -> Result<String> {
    struct NativeString(sys::mlx_string);
    impl Drop for NativeString {
        fn drop(&mut self) {
            if !self.0.ctx.is_null() {
                // SAFETY: this guard uniquely owns the populated string handle.
                unsafe {
                    sys::mlx_string_free(self.0);
                }
            }
        }
    }
    let mut output = NativeString(sys::mlx_string {
        ctx: std::ptr::null_mut(),
    });
    // SAFETY: writable owned output slot; native setter initializes empty handles.
    check(unsafe { sys::mlx_version(&mut output.0) })?;
    // SAFETY: status-checked native string remains live in output.
    let data = unsafe { sys::mlx_string_data(output.0) };
    if data.is_null() {
        return Err(Error::NullHandle);
    }
    // SAFETY: native string is NUL-terminated and live until the owned copy exists.
    Ok(unsafe { std::ffi::CStr::from_ptr(data) }
        .to_string_lossy()
        .into_owned())
}

/// Thread-affine stream owner for graph construction and evaluation boundaries.
///
/// ```compile_fail
/// let context = mlx_ffi::execution::ExecutionContext::mlx_default().unwrap();
/// std::thread::spawn(move || drop(context));
/// ```
pub struct ExecutionContext {
    stream: Stream,
}

impl ExecutionContext {
    /// Resolve MLX's current default device and its default stream.
    pub fn mlx_default() -> Result<Self> {
        let device = Device::get_default()?;
        Self::for_device(&device)
    }

    /// Explicit diagnostic/API override using this device's default stream.
    /// Rejects unavailable devices without changing defaults or falling back.
    pub fn for_device(device: &Device) -> Result<Self> {
        let index = device.index()?;
        if index < 0 || !device.is_available()? {
            return Err(Error::UnavailableDevice {
                kind: device.kind()?,
                index,
            });
        }
        Ok(Self {
            stream: Stream::get_default(device)?,
        })
    }

    /// Adopt an explicitly selected stream without changing process defaults.
    pub fn from_stream(stream: Stream) -> Self {
        Self { stream }
    }

    /// Stream to pass to MLX operations when constructing this worker's graphs.
    pub fn stream(&self) -> &Stream {
        &self.stream
    }

    /// Actual device associated with the context's stream.
    pub fn device(&self) -> Result<Device> {
        self.stream.device()
    }

    /// Inspect the actual resolved runtime, stream, and native availability.
    /// This does not promise that every operation or dtype works on a backend.
    pub fn inspect(&self) -> Result<ExecutionInfo> {
        let device = self.device()?;
        let mut stream_index = 0;
        // SAFETY: valid borrowed stream and writable integer output.
        check(unsafe { sys::mlx_stream_get_index(&mut stream_index, self.stream.as_raw()) })?;
        let distributed = [
            DistributedBackend::Mpi,
            DistributedBackend::Ring,
            DistributedBackend::Jaccl,
            DistributedBackend::Nccl,
        ]
        .into_iter()
        .map(|backend| backend.is_available().map(|available| (backend, available)))
        .collect::<Result<Vec<_>>>()?;
        Ok(ExecutionInfo {
            mlx_version: runtime_version()?,
            macos_deployment_target: option_env!("ALLOY_MLX_MACOS_DEPLOYMENT_TARGET")
                .map(str::to_owned),
            cpu_fp8_f64_compiled: !cfg!(target_os = "macos")
                || option_env!("ALLOY_MLX_MACOS_DEPLOYMENT_TARGET")
                    .and_then(|version| version.split('.').next()?.parse::<u32>().ok())
                    .is_some_and(|major| major >= 15),
            device_kind: device.kind()?,
            device_index: device.index()?,
            stream_index,
            cpu_available: Device::new(DeviceType::Cpu, 0)?.is_available()?,
            gpu_available: Device::new(DeviceType::Gpu, 0)?.is_available()?,
            distributed,
        })
    }

    /// Evaluate an output/state set together. MLX follows graph dependencies.
    pub fn evaluate(&self, arrays: &[Array]) -> Result<()> {
        let outputs = VectorArray::from_arrays(arrays)?;
        // SAFETY: vector owns valid array handles throughout the synchronous call.
        check(unsafe { sys::mlx_eval(outputs.as_raw()) })
    }

    /// Enqueue evaluation and retain roots until outstanding work is drained.
    pub fn evaluate_async(&self, arrays: &[Array]) -> Result<PendingEvaluation<'_>> {
        let outputs = VectorArray::from_arrays(arrays)?;
        // SAFETY: roots remain owned by the returned guard.
        check(unsafe { sys::mlx_async_eval(outputs.as_raw()) })?;
        Ok(PendingEvaluation {
            context: self,
            outputs,
            drained: false,
        })
    }
}

/// Evaluation roots retained with a borrow of the worker context.
///
/// ```compile_fail
/// let pending;
/// {
///     let context = mlx_ffi::execution::ExecutionContext::mlx_default().unwrap();
///     pending = context.evaluate_async(&[]).unwrap();
/// }
/// drop(pending); // the owner context must outlive pending work
/// ```
#[must_use = "wait for evaluation or drop the guard to drain its roots"]
pub struct PendingEvaluation<'a> {
    context: &'a ExecutionContext,
    outputs: VectorArray,
    drained: bool,
}

impl PendingEvaluation<'_> {
    /// Wait for all output dependencies, including work on other streams.
    pub fn wait(mut self) -> Result<()> {
        // SAFETY: roots are live and evaluation waits for their dependencies.
        let result = check(unsafe { sys::mlx_eval(self.outputs.as_raw()) });
        self.drained = result.is_ok();
        result
    }
}

impl Drop for PendingEvaluation<'_> {
    fn drop(&mut self) {
        if self.drained {
            return;
        }
        // Drain roots rather than only the context stream: graphs may span streams.
        let _ = self.context;
        // SAFETY: roots are still owned during destruction.
        let _ = unsafe { sys::mlx_eval(self.outputs.as_raw()) };
    }
}
