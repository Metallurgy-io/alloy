//! Metadata fixtures are from thinkingmachines/Inkling-2-Mini revision
//! fcd43a4241eb71e9f56f5f4d4bb125438cc613d9 (Apache-2.0). They contain no weights.
use inkling::{
    Result,
    checkpoint::{Checkpoint, ExpertFormat, TensorInfo, validate_inventory},
    config::Config,
};
use std::{
    collections::BTreeMap,
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

fn config() -> Config {
    Config::from_json(include_bytes!("fixtures/original_config.json")).unwrap()
}
fn inventory() -> BTreeMap<String, TensorInfo> {
    serde_json::from_slice(include_bytes!("fixtures/original_checkpoint_header.json")).unwrap()
}

#[test]
fn original_text_and_vision_metadata_matches_complete_contract() -> Result<()> {
    let plan = validate_inventory(&config(), &inventory())?;
    assert_eq!(plan.tensors.len(), 1244);
    assert_eq!(plan.text_payload_bytes, 18_889_358_496);
    assert_eq!(plan.vision_payload_bytes, 636_512_256);
    assert_eq!(plan.source_payload_bytes, 19_525_870_752);
    assert_eq!(plan.expert_formats.len(), 24);
    assert_eq!(&plan.expert_formats[..20], &[ExpertFormat::Nvfp4; 20]);
    assert_eq!(&plan.expert_formats[20..], &[ExpertFormat::Mxfp8; 4]);
    assert_eq!(
        plan.source_payload_bytes,
        plan.text_payload_bytes + plan.vision_payload_bytes
    );
    assert!(plan.vision_payload_bytes > 500_000_000);
    assert!(plan.resident_payload_allowance > plan.source_payload_bytes);
    assert!(
        plan.resident_payload_allowance < 20_000_000_000,
        "resident_payload_allowance should reflect actual text F32 casts without expanding all BF16 or vision: got {}",
        plan.resident_payload_allowance
    );
    assert!(plan.loading_payload_allowance > plan.resident_payload_allowance);
    let (resident, peak) = plan.streamed_allowances()?;
    assert!(resident > 3_000_000_000 && resident < 5_000_000_000);
    assert_eq!(
        peak - resident,
        plan.loading_payload_allowance - plan.resident_payload_allowance
    );
    assert_eq!(plan.largest_tensor_bytes, 201024 * 2304 * 2);
    Ok(())
}

#[test]
fn missing_extra_mismatched_and_mixed_expert_tensors_are_rejected() {
    let c = config();
    for name in [
        "model.llm.embed_norm.weight",
        "model.visual.proj_out.weight",
        "model.llm.layers.6.controllers.k.down_weight",
    ] {
        let mut tensors = inventory();
        tensors.remove(name);
        assert!(
            validate_inventory(&c, &tensors).is_err(),
            "accepted missing {name}"
        );
    }
    let mut tensors = inventory();
    let old = tensors.remove("model.visual.backbone.ln_pre.bias").unwrap();
    tensors.insert("unexpected".into(), old);
    assert!(validate_inventory(&c, &tensors).is_err());
    for name in [
        "model.llm.embed.weight",
        "model.llm.layers.5.attn.k_sconv.weight_proj",
        "model.llm.layers.0.mlp.experts.w13_weight_scale",
        "model.visual.backbone.layers.0.self_attn.q_proj.weight",
    ] {
        let mut tensors = inventory();
        tensors.get_mut(name).unwrap().shape[0] += 1;
        assert!(
            validate_inventory(&c, &tensors).is_err(),
            "accepted wrong shape {name}"
        );
    }
    let mut tensors = inventory();
    tensors
        .get_mut("model.llm.layers.20.mlp.experts.w2_weight")
        .unwrap()
        .dtype = "U8".into();
    assert!(validate_inventory(&c, &tensors).is_err());
    let mut tensors = inventory();
    tensors
        .get_mut("model.llm.layers.0.mlp.experts.w13_weight")
        .unwrap()
        .dtype = "F32".into();
    assert!(validate_inventory(&c, &tensors).is_err());
}

#[test]
fn configuration_and_resource_plans_reject_overflow_and_invalid_boundaries() {
    let c = config();
    assert_eq!(c.execution_layers().len(), 48);
    let one_embedding = c.sequence_embedding_workspace_bound(1).unwrap();
    let chunk_embedding = c.sequence_embedding_workspace_bound(32).unwrap();
    assert!(one_embedding >= (c.text_config.hidden_size * 8) as u64);
    assert!(chunk_embedding >= one_embedding * 16);
    assert!(c.sequence_embedding_workspace_bound(0).is_err());
    assert!(
        c.sequence_embedding_workspace_bound(c.text_config.model_max_length + 1)
            .is_err()
    );
    let small = c.cache_payload_plan(32).unwrap();
    let large = c.cache_payload_plan(2048).unwrap();
    assert!(large.kv_bytes > small.kv_bytes);
    assert_eq!(small.convolution_bytes, large.convolution_bytes);
    assert_eq!(
        small.total_bytes,
        small.kv_bytes + small.convolution_bytes + small.container_bytes
    );
    let work = c.workspace_payload_plan(32).unwrap();
    assert_eq!(
        work.total_bytes,
        work.block_state_bytes
            + work.projection_bytes
            + work.routed_expert_bytes
            + work.attention_bytes
            + work.logits_bytes
    );
    // Every repeated physical application retains an independent transaction
    // cache: published + chunk-progress + staged + chronological view, K + V, BF16;
    // convolution uses F32. Chunk rollback must retain the published state.
    let t = &c.text_config;
    let mut expected_kv = 0u64;
    let mut expected_conv = 0u64;
    for layer in c.execution_layers() {
        let width = if t.local_layer_ids.contains(&layer) {
            t.swa_num_key_value_heads * t.swa_head_dim
        } else {
            t.num_key_value_heads * t.head_dim
        };
        expected_kv += (33 * width * 2 * 4 * 2) as u64;
        expected_conv += ((2 * width + 2 * t.hidden_size) * t.sconv_kernel_size * 3 * 4) as u64;
    }
    assert_eq!(small.kv_bytes, expected_kv);
    assert_eq!(small.convolution_bytes, expected_conv);
    let selected = t.num_experts_per_tok * 3 * t.hidden_size * t.intermediate_size;
    let kernel_outputs = t.num_experts_per_tok * (2 * t.intermediate_size + t.hidden_size);
    let routed = t.num_experts_per_tok * (3 * t.intermediate_size + t.hidden_size);
    assert_eq!(
        work.routed_expert_bytes,
        (selected * 14 + kernel_outputs * 6 + (routed * 2 + t.n_routed_experts * 4) * 4) as u64
    );
    assert!(
        work.projection_bytes
            >= (((t.num_attention_heads * t.head_dim)
                .max(t.swa_num_attention_heads * t.swa_head_dim)
                + t.hidden_size)
                * 6) as u64
    );
    assert!(work.logits_bytes >= (t.vocab_size * 6) as u64);
    let heads = t.num_attention_heads.max(t.swa_num_attention_heads);
    let q = (t.num_attention_heads * t.head_dim).max(t.swa_num_attention_heads * t.swa_head_dim);
    let expected_attention = (33 * heads * 8 * 4
        + 33 * q * 12
        + heads * t.rel_extent.max(t.sliding_window_size) * 12) as u64;
    assert_eq!(work.attention_bytes, expected_attention);
    assert!(c.workspace_payload_plan(2048).unwrap().attention_bytes > work.attention_bytes);
    // Whole-context planning must never masquerade as a qualified 36GiB run.
    assert!(c.workspace_bound().unwrap() > 36 * 1024 * 1024 * 1024);
    assert!(c.cache_bound(0).is_err());
    assert!(c.cache_bound(usize::MAX).is_err());
    assert!(c.workspace_payload_plan(0).is_err());
    assert!(c.workspace_payload_plan(usize::MAX).is_err());
    let mut bad = c.clone();
    bad.text_config.hidden_size = usize::MAX;
    assert!(bad.validate().is_err());
    let mut bad = c.clone();
    bad.text_config.q_bias = true;
    assert!(bad.validate().is_err());
    let mut bad = c.clone();
    bad.text_config.attn_res_normalize_values = false;
    assert!(bad.validate().is_err());
    let mut bad = c.clone();
    bad.text_config.n_shared_experts = 1;
    assert!(bad.validate().is_err());
    let mut bad = c.clone();
    bad.text_config.intermediate_size = i32::MAX as usize;
    bad.text_config.hidden_size = i32::MAX as usize;
    assert!(bad.validate().is_err());
    let mut bad = c.clone();
    bad.text_config.loop_config.num_passes = i32::MAX as usize;
    assert!(bad.validate().is_err());
    let mut bad = c.clone();
    bad.text_config.loop_config.core_start = 0;
    assert!(bad.validate().is_err());
    let mut bad = c.clone();
    bad.text_config.local_layer_ids.push(0);
    assert!(bad.validate().is_err());
    let mut bad = c.clone();
    bad.vision_config.mlp_ratio = f64::NAN;
    assert!(bad.validate().is_err());
    let mut bad = c;
    bad.vision_config.text_hidden_size += 1;
    assert!(bad.validate().is_err());
}

struct Scratch(PathBuf);
impl Scratch {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let root = std::env::temp_dir().join(format!(
            "inkling-checkpoint-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&root).unwrap();
        Self(root)
    }
    fn write(&self, name: &str, header: &str, payload: &[u8]) -> PathBuf {
        let path = self.0.join(name);
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header.as_bytes());
        bytes.extend(payload);
        fs::write(&path, bytes).unwrap();
        path
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn checkpoint_bytes_are_bounded_and_truncation_is_detected() -> Result<()> {
    let dir = Scratch::new();
    let path = dir.write(
        "valid.safetensors",
        r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#,
        &[0, 1, 2, 3, 4, 5, 6, 7],
    );
    let mut cp = Checkpoint::open(&path)?;
    assert!(cp.bytes("a", 7).is_err());
    assert_eq!(cp.bytes("a", 8)?, [0, 1, 2, 3, 4, 5, 6, 7]);
    assert!(cp.bytes_with_cancel("a", 8, &mut || true).is_err());
    assert!(cp.bytes("absent", 100).is_err());
    let len = fs::metadata(&path)?.len();
    fs::OpenOptions::new()
        .write(true)
        .open(&path)?
        .set_len(len - 1)?;
    assert!(cp.bytes("a", 8).is_err());
    assert!(Checkpoint::open(&path).is_err());
    Ok(())
}

#[test]
fn malformed_headers_duplicates_gaps_overlap_and_unindexed_bytes_are_rejected() {
    let dir = Scratch::new();
    let headers = [
        r#"{}"#,
        r#"{"a":{"dtype":"F32","shape":[0],"data_offsets":[0,0]}}"#,
        r#"{"a":{"dtype":"F32","shape":[18446744073709551615,2],"data_offsets":[0,8]}}"#,
        r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[8,0]}}"#,
        r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#,
        r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}}"#,
        r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
        r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#,
        r#"{"a":{"dtype":"F32","dtype":"BF16","shape":[4],"data_offsets":[0,8]}}"#,
        r#"{"__metadata__":{"x":1},"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#,
    ];
    for (i, header) in headers.iter().enumerate() {
        let p = dir.write(&format!("{i}.safetensors"), header, &[0; 8]);
        assert!(Checkpoint::open(&p).is_err(), "accepted {header}");
    }
    let p = dir.0.join("short");
    fs::write(&p, [1, 2, 3]).unwrap();
    assert!(Checkpoint::open(&p).is_err());
    let p = dir.0.join("huge");
    fs::write(&p, u64::MAX.to_le_bytes()).unwrap();
    assert!(Checkpoint::open(&p).is_err());
}

#[test]
fn sequence_workspace_charges_lazy_applications_and_quantizer_tables() {
    let c = config();
    let single = c.sequence_workspace_payload_plan(32, 1).unwrap();
    let chunk = c.sequence_workspace_payload_plan(32, 8).unwrap();
    let wider_context = c.sequence_workspace_payload_plan(64, 8).unwrap();
    let scalar = c.workspace_payload_plan(32).unwrap();
    assert_eq!(
        single.routed_expert_bytes,
        scalar.routed_expert_bytes + c.text_config.n_routed_experts as u64 * 64
    );
    assert_eq!(chunk.routed_expert_bytes, single.routed_expert_bytes * 8);
    assert_eq!(chunk.projection_bytes, single.projection_bytes * 8);
    let t = &c.text_config;
    let quantizer_elements = 8 * t.num_experts_per_tok * (t.hidden_size + t.intermediate_size);
    assert_eq!(
        chunk.quantizer_bytes,
        quantizer_elements as u64 * (4 * 256 * 4)
    );
    assert_eq!(
        chunk.embedding_bytes,
        c.sequence_embedding_workspace_bound(8).unwrap()
    );
    assert_eq!(chunk.logits_bytes, scalar.logits_bytes * 8);
    assert_eq!(
        chunk.total_bytes,
        chunk.embedding_bytes
            + chunk.block_state_bytes
            + chunk.projection_bytes
            + chunk.routed_expert_bytes
            + chunk.quantizer_bytes
            + chunk.attention_bytes
            + chunk.convolution_bytes
            + chunk.logits_bytes
    );
    assert!(single.total_bytes > scalar.total_bytes);
    assert!(chunk.total_bytes > single.total_bytes);
    assert!(wider_context.attention_bytes > chunk.attention_bytes);
    assert_eq!(wider_context.routed_expert_bytes, chunk.routed_expert_bytes);
    assert_eq!(wider_context.quantizer_bytes, chunk.quantizer_bytes);
    assert!(chunk.convolution_bytes > single.convolution_bytes);
    let mut large_gate = c.clone();
    large_gate.text_config.loop_config.gate_rank = c.text_config.hidden_size * 4;
    let large_gate = large_gate.sequence_workspace_payload_plan(32, 8).unwrap();
    assert!(large_gate.projection_bytes > chunk.projection_bytes);
    assert_eq!(large_gate.quantizer_bytes, chunk.quantizer_bytes);
    let mut repeated = c.clone();
    repeated.text_config.loop_config.num_passes += 1;
    let repeated = repeated.sequence_workspace_payload_plan(32, 8).unwrap();
    assert_eq!(repeated.routed_expert_bytes, chunk.routed_expert_bytes);
    assert_eq!(repeated.quantizer_bytes, chunk.quantizer_bytes);
    assert_eq!(repeated.attention_bytes, chunk.attention_bytes);
    assert_eq!(repeated.convolution_bytes, chunk.convolution_bytes);
    for (capacity, tokens) in [(0, 0), (32, 0), (32, 33), (usize::MAX, 1), (32, usize::MAX)] {
        assert!(c.sequence_workspace_payload_plan(capacity, tokens).is_err());
    }
    let mut huge = c;
    huge.text_config.model_max_length = i32::MAX as usize;
    assert!(huge.validate().is_ok());
    assert!(
        huge.sequence_workspace_payload_plan(i32::MAX as usize, i32::MAX as usize)
            .is_err()
    );
}

#[test]
fn streamed_workspace_bounds_only_evaluated_expert_batches() {
    let c = config();
    let a = c.streamed_workspace_payload_plan(64, 8).unwrap();
    let b = c.streamed_workspace_payload_plan(64, 32).unwrap();
    let full = c.sequence_workspace_payload_plan(64, 32).unwrap();
    assert_eq!(a.quantizer_bytes, b.quantizer_bytes);
    assert!(a.routed_expert_bytes < b.routed_expert_bytes);
    assert!(b.routed_expert_bytes < full.routed_expert_bytes);
    assert_eq!(b.attention_bytes, full.attention_bytes);
    assert_eq!(b.projection_bytes, full.projection_bytes);
    assert!(b.total_bytes > a.total_bytes);
}
