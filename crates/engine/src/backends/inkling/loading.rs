use super::architecture::*;
use super::artifact::*;
use super::backend::*;
use crate::{
    error::{EngineError, MemoryLimitReason},
    family::{
        AutoregressiveModel, BufferMemoryUsage, CacheAllocationRequest, ExecutionControl,
        FamilyCache, LoadedModel, ModelInstanceId, ModelLoadRequest, PrefillOutput, TokenLogits,
    },
    registry::FamilyRegistration,
    runtime::RuntimeBackend,
    types::{ArtifactId, CacheMode, CacheRepresentationId, Capabilities},
};
use std::{any::Any, rc::Rc};

impl MlxBackend {
    pub(super) fn load_inkling(
        &self,
        request: ModelLoadRequest<'_>,
        data: &ArtifactData,
    ) -> Result<Box<dyn LoadedModel>, EngineError> {
        let control = request.control();
        control.check_cancelled()?;
        self.ensure_load_budget(&request, data, "Inkling load")?;
        if self.execution != Qwen3Execution::MlxMetal {
            return Err(EngineError::unsupported("Inkling device", "requires Metal"));
        }
        self.verify_artifact(request.artifact(), control)?;
        let context = Rc::new(
            mlx_ffi::execution::ExecutionContext::mlx_default()
                .map_err(|e| execution_error("Inkling MLX context", e.to_string()))?,
        );
        let device = context
            .device()
            .map_err(|e| execution_error("Inkling MLX device", e.to_string()))?;
        if !device
            .is_available()
            .map_err(|e| execution_error("Inkling MLX device", e.to_string()))?
        {
            return Err(EngineError::unsupported(
                "Inkling MLX device",
                "unavailable",
            ));
        }
        let loaded = inkling::model::Model::load_streamed(
            &data.specification.directory,
            Rc::clone(&context),
            &mut || control.check_cancelled().is_err(),
        );
        control.check_cancelled()?;
        let model = Rc::new(loaded.map_err(|e| execution_error("load Inkling", e.to_string()))?);
        // Unlike dense loaders, the streamed loader retains its file.
        // Recheck the startup watch after the read, before publishing it.
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        self.verify_artifact(request.artifact(), control)?;
        let bytes = model
            .weight_buffer_bytes()
            .map_err(|e| execution_error("measure Inkling weights", e.to_string()))?;
        if bytes > request.limits().max_resident_bytes() {
            return Err(EngineError::MemoryLimitExceeded {
                operation: "Inkling resident weights",
                required_bytes: bytes,
                available_bytes: request.limits().max_resident_bytes(),
                reason: MemoryLimitReason::BufferLimit,
            });
        }
        Ok(Box::new(InklingLoaded {
            model,
            context,
            artifact: request.artifact().id().clone(),
            instance: ModelInstanceId::new(),
            registration: self.registration.clone(),
            capabilities: self.registration.capabilities().clone(),
            memory: BufferMemoryUsage::new(bytes, bytes)?,
            max_prefill: self.limits.prefill_chunk_tokens.get(),
        }))
    }
}
struct InklingLoaded {
    model: Rc<inkling::model::Model>,
    context: Rc<mlx_ffi::execution::ExecutionContext>,
    artifact: ArtifactId,
    instance: ModelInstanceId,
    registration: FamilyRegistration,
    capabilities: Capabilities,
    memory: BufferMemoryUsage,
    max_prefill: usize,
}
impl LoadedModel for InklingLoaded {
    fn instance_id(&self) -> &ModelInstanceId {
        &self.instance
    }
    fn artifact_id(&self) -> &ArtifactId {
        &self.artifact
    }
    fn registration(&self) -> &FamilyRegistration {
        &self.registration
    }
    fn capabilities(&self) -> &Capabilities {
        &self.capabilities
    }
    fn memory_usage(&self) -> Result<BufferMemoryUsage, EngineError> {
        Ok(self.memory)
    }
    fn autoregressive(&mut self) -> Option<&mut dyn AutoregressiveModel> {
        Some(self)
    }
}
struct InklingCache {
    inner: inkling::model::Cache,
    owner: ModelInstanceId,
    mode: CacheMode,
}
impl FamilyCache for InklingCache {
    fn owner(&self) -> &ModelInstanceId {
        &self.owner
    }
    fn representation(&self) -> &CacheRepresentationId {
        &self.mode.representation
    }
    fn mode(&self) -> &CacheMode {
        &self.mode
    }
    fn len(&self) -> usize {
        self.inner.len()
    }
    fn retained_tokens(&self) -> usize {
        self.inner.len()
    }
    fn capacity_tokens(&self) -> usize {
        self.inner.capacity()
    }
    fn memory_usage(&self) -> Result<BufferMemoryUsage, EngineError> {
        let n = self
            .inner
            .buffer_bytes()
            .map_err(|e| execution_error("measure Inkling cache", e.to_string()))?;
        BufferMemoryUsage::new(n, n)
    }
    fn supports_truncation(&self) -> bool {
        false
    }
    fn reset(&mut self) -> Result<(), EngineError> {
        self.inner.reset();
        Ok(())
    }
    fn truncate(&mut self, _: usize) -> Result<(), EngineError> {
        Err(EngineError::unsupported(
            "Inkling truncation",
            "loop convolution state requires reset and rebuild",
        ))
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}
impl InklingLoaded {
    fn forward(
        &self,
        tokens: &[u32],
        cache: &mut dyn FamilyCache,
        control: &ExecutionControl,
    ) -> Result<TokenLogits, EngineError> {
        control.check_cancelled()?;
        if cache.owner() != &self.instance
            || cache.mode() != &family_cache_mode(BackendFamily::Inkling)?
        {
            return Err(EngineError::invalid_request(
                "Inkling cache",
                "foreign owner or representation",
            ));
        }
        let cache = cache
            .as_any_mut()
            .downcast_mut::<InklingCache>()
            .ok_or_else(|| EngineError::invalid_request("Inkling cache", "wrong cache type"))?;
        if tokens.is_empty()
            || tokens.len() > self.max_prefill
            || tokens.len() > cache.inner.capacity() - cache.inner.len()
        {
            return Err(EngineError::invalid_request(
                "Inkling tokens",
                "empty, oversized chunk or full cache",
            ));
        }
        let logits = match self.model.prefill_array_with_cancel(
            tokens,
            &mut cache.inner,
            self.context.stream(),
            &mut || control.check_cancelled().is_err(),
        ) {
            Ok(values) => values,
            Err(e) => {
                cache.inner.reset();
                control.check_cancelled()?;
                return Err(execution_error("Inkling forward", e.to_string()));
            }
        };
        if let Err(e) = control.check_cancelled() {
            cache.inner.reset();
            return Err(e);
        }
        TokenLogits::from_native(logits, Rc::clone(&self.context))
    }
}
impl AutoregressiveModel for InklingLoaded {
    fn vocabulary_size(&self) -> usize {
        self.model.config().text_config.unpadded_vocab_size
    }
    fn allocate_cache(
        &mut self,
        request: &CacheAllocationRequest,
        control: &ExecutionControl,
    ) -> Result<Box<dyn FamilyCache>, EngineError> {
        control.check_cancelled()?;
        if request.mode() != &family_cache_mode(BackendFamily::Inkling)?
            || request.capacity_tokens() > self.capabilities.context_limit_tokens
        {
            return Err(EngineError::invalid_request(
                "Inkling cache",
                "unsupported mode or capacity",
            ));
        }
        let bound = self
            .model
            .config()
            .cache_bound(request.capacity_tokens())
            .map_err(|e| execution_error("Inkling cache plan", e.to_string()))?;
        if bound > request.max_cache_bytes() {
            return Err(EngineError::MemoryLimitExceeded {
                operation: "Inkling cache",
                required_bytes: bound,
                available_bytes: request.max_cache_bytes(),
                reason: MemoryLimitReason::BufferLimit,
            });
        }
        let inner = self
            .model
            .new_cache(request.capacity_tokens())
            .map_err(|e| execution_error("Inkling cache", e.to_string()))?;
        Ok(Box::new(InklingCache {
            inner,
            owner: self.instance.clone(),
            mode: request.mode().clone(),
        }))
    }
    fn prefill(
        &mut self,
        tokens: &[u32],
        cache: &mut dyn FamilyCache,
        control: &ExecutionControl,
    ) -> Result<PrefillOutput, EngineError> {
        PrefillOutput::new(tokens.len(), self.forward(tokens, cache, control)?)
    }
    fn decode(
        &mut self,
        token: u32,
        cache: &mut dyn FamilyCache,
        control: &ExecutionControl,
    ) -> Result<TokenLogits, EngineError> {
        if cache.len() == 0 {
            return Err(EngineError::invalid_request(
                "Inkling decode",
                "prefill first",
            ));
        }
        self.forward(&[token], cache, control)
    }
}
