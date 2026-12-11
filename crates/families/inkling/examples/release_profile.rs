//! Bounded profiling for Inkling original-quantized prefill, decode, and memory.
//! A failing native payload comparison returns a nonzero exit status. This checks
//! the selected checkpoint/chunk/device, not a universal allocator or RSS bound.
//!
//! Usage:
//! `ALLOY_INKLING_ORIGINAL_REFERENCE_DIR=... cargo run --release --locked -p inkling --example release_profile`
//! `ALLOY_INKLING_PROFILE_CHUNK` selects 1..=8 (default 2, the engine limit).
//! `ALLOY_INKLING_PROFILE_CPU=1` explicitly selects CPU instead of Metal.
//! `ALLOY_INKLING_PROFILE_PROMPT_TOKENS` (1..=8), `ALLOY_INKLING_PROFILE_DECODE_TOKENS`
//! (1..=4), and `ALLOY_INKLING_PROFILE_CAPACITY` bound the selected request.
//! `ALLOY_INKLING_PROFILE_MEMORY_LIMIT_BYTES` sets MLX's allocation guideline;
//! external monitoring is required for a process RSS or wall-time limit.

use inkling::{checkpoint::Checkpoint, config::Config, model::Model};
use mlx_ffi::{
    Device, DeviceType,
    execution::ExecutionContext,
    memory,
    ops::{
        indexing,
        sampling::{Mode, Sampler},
    },
};
use std::{path::PathBuf, rc::Rc, time::Instant};

fn count(name: &str, default: usize, maximum: usize) -> inkling::Result<usize> {
    let value = match std::env::var(name) {
        Ok(value) => value.parse()?,
        Err(std::env::VarError::NotPresent) => default,
        Err(error) => return Err(error.into()),
    };
    if value == 0 || value > maximum {
        return Err(format!("{name} must be in 1..={maximum}").into());
    }
    Ok(value)
}

fn greedy_token(
    logits: &mlx_ffi::Array,
    sampler: &mut Sampler,
    context: &ExecutionContext,
) -> inkling::Result<u32> {
    let shape = logits.shape();
    let vocab = i32::try_from(*shape.last().ok_or("scalar logits")?)?;
    let row = indexing::reshape(logits, &[vocab], context.stream())?;
    Ok(sampler
        .prepare(&row, Mode::Greedy, None, context)?
        .commit()?)
}

fn main() -> inkling::Result<()> {
    let dir = PathBuf::from(
        std::env::var("ALLOY_INKLING_ORIGINAL_REFERENCE_DIR")
            .expect("set ALLOY_INKLING_ORIGINAL_REFERENCE_DIR"),
    );
    let device_kind = if std::env::var_os("ALLOY_INKLING_PROFILE_CPU").is_some() {
        DeviceType::Cpu
    } else {
        DeviceType::Gpu
    };
    let device = Device::new(device_kind, 0)?;
    let context = Rc::new(ExecutionContext::for_device(&device)?);
    if !device.is_available()? {
        return Err("requested profiling device is unavailable".into());
    }
    let chunk_size = std::env::var("ALLOY_INKLING_PROFILE_CHUNK")
        .map(|value| value.parse::<usize>())
        .unwrap_or(Ok(2))?;
    if !(1..=8).contains(&chunk_size) {
        return Err("profile chunk must be in 1..=8".into());
    }
    let config = Config::from_json(&std::fs::read(dir.join("config.json"))?)?;
    let prompt_len = count("ALLOY_INKLING_PROFILE_PROMPT_TOKENS", 8, 8)?;
    let decode_len = count("ALLOY_INKLING_PROFILE_DECODE_TOKENS", 4, 4)?;
    let capacity = count(
        "ALLOY_INKLING_PROFILE_CAPACITY",
        prompt_len + decode_len,
        config.text_config.model_max_length,
    )?;
    if capacity < prompt_len + decode_len {
        return Err("profile capacity is smaller than prompt plus decode".into());
    }
    if let Ok(value) = std::env::var("ALLOY_INKLING_PROFILE_MEMORY_LIMIT_BYTES") {
        memory::set_memory_limit_bytes(value.parse()?)?;
    }
    let inventory =
        Checkpoint::open(&dir.join("model-00001-of-00001.safetensors"))?.validate_model(&config)?;
    context.stream().synchronize()?;
    memory::clear_cache()?;
    let load_baseline = memory::active_memory_bytes()?;
    memory::reset_peak_memory()?;
    let load_start = Instant::now();
    let model = Model::load_original_with_cancel(&dir, context.clone(), &mut || false)?;
    let load_elapsed = load_start.elapsed();
    let weight_bytes = model.weight_buffer_bytes()?;
    context.stream().synchronize()?;
    let load_peak_bytes = memory::peak_memory_bytes()?.saturating_sub(load_baseline) as u64;

    let prompt: Vec<u32> = (1..=prompt_len as u32).collect();
    let decode_tokens: Vec<u32> = (9..9 + decode_len as u32).collect();
    let mut cache = model.new_cache(capacity)?;

    let mut sampler = Sampler::new(0)?;

    // Warmup one step on a throwaway cache so Metal shader compilation is separated from steady-state.
    {
        let mut warm = model.new_cache(2)?;
        let out = model.sequence_array_with_cancel(
            &[1, 2],
            &mut warm,
            context.stream(),
            &mut || false,
            &[1],
        )?;
        let _ = greedy_token(&out, &mut sampler, &context)?;
    }
    context.stream().synchronize()?;
    memory::clear_cache()?;
    let execution_baseline = memory::active_memory_bytes()?;
    memory::reset_peak_memory()?;

    let prefill_start = Instant::now();
    let mut first_token = 0;
    for chunk in prompt.chunks(chunk_size) {
        let prefill_logits =
            model.prefill_array_with_cancel(chunk, &mut cache, context.stream(), &mut || false)?;
        first_token = greedy_token(&prefill_logits, &mut sampler, &context)?;
    }
    let prefill_elapsed = prefill_start.elapsed();

    let mut decode_latencies_ms = Vec::with_capacity(decode_tokens.len());
    let mut last_token = first_token;
    for &tok in &decode_tokens {
        let step_start = Instant::now();
        let logits = model.sequence_array_with_cancel(
            &[tok],
            &mut cache,
            context.stream(),
            &mut || false,
            &[0],
        )?;
        last_token = greedy_token(&logits, &mut sampler, &context)?;
        decode_latencies_ms.push(step_start.elapsed().as_secs_f64() * 1000.0);
    }

    context.stream().synchronize()?;
    let cache_bytes = cache.buffer_bytes()?;
    let mem = memory::snapshot()?;
    let execution_peak_bytes = mem.peak_bytes.saturating_sub(execution_baseline) as u64;
    let workspace = config.sequence_workspace_payload_plan(cache.capacity(), chunk_size)?;
    let cache_allowance = config.cache_bound(cache.capacity())?;
    let execution_allowance = workspace
        .total_bytes
        .checked_add(cache_allowance)
        .ok_or("execution allowance overflow")?;
    let reservation_passed = weight_bytes <= inventory.resident_payload_allowance
        && load_peak_bytes <= inventory.loading_payload_allowance
        && execution_peak_bytes <= execution_allowance;
    let prefill_tok_s = prompt.len() as f64 / prefill_elapsed.as_secs_f64();
    let mean_decode_ms = decode_latencies_ms.iter().sum::<f64>() / decode_latencies_ms.len() as f64;

    println!(
        "{}",
        serde_json::json!({
            "device": format!("{device_kind:?}"),
            "chunk_size": chunk_size,
            "capacity": capacity,
            "applications": config.execution_layers().len(),
            "resident_payload_allowance": inventory.resident_payload_allowance,
            "loading_payload_allowance": inventory.loading_payload_allowance,
            "load_peak_bytes": load_peak_bytes,
            "execution_baseline_bytes": execution_baseline,
            "execution_peak_bytes": execution_peak_bytes,
            "workspace_payload_allowance": workspace.total_bytes,
            "cache_payload_allowance": cache_allowance,
            "execution_payload_allowance": execution_allowance,
            "reservation_passed": reservation_passed,
            "load_ms": load_elapsed.as_secs_f64() * 1000.0,
            "weight_buffer_bytes": weight_bytes,
            "cache_buffer_bytes": cache_bytes,
            "prefill_tokens": prompt.len(),
            "first_token_latency_ms": prefill_elapsed.as_secs_f64() * 1000.0,
            "prefill_tokens_per_sec": prefill_tok_s,
            "decode_steps": decode_tokens.len(),
            "decode_latencies_ms": decode_latencies_ms,
            "mean_decode_ms": mean_decode_ms,
            "last_sampled_token": last_token,
            "mlx_active_bytes": mem.active_bytes,
            "mlx_peak_bytes": mem.peak_bytes,
            "mlx_cache_bytes": mem.cache_bytes,
        })
    );
    if !reservation_passed {
        return Err("observed native payload exceeds Inkling reservation".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_accepts_prefill_vector_and_sequence_row() -> inkling::Result<()> {
        let device = Device::new(DeviceType::Cpu, 0)?;
        let context = ExecutionContext::for_device(&device)?;
        let mut sampler = Sampler::new(0)?;
        for shape in [vec![3], vec![1, 3]] {
            let logits = mlx_ffi::Array::from_f32_slice(&[1.0, 5.0, 2.0], &shape)?;
            assert_eq!(greedy_token(&logits, &mut sampler, &context)?, 1);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires explicit original-format checkpoint, serial allocator measurement"]
    fn native_peak_fits_reservation() -> inkling::Result<()> {
        main()
    }
}
