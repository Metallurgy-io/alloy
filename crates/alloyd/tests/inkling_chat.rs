//! First real Inkling behavior through the maintained daemon RPC service.
//! The ignored test requires the original, hash-verified frozen checkpoint;
//! it never substitutes a synthetic engine or a converted checkpoint.
use alloyd::{BootRequest, DaemonService, RpcRequest};
use engine::{
    memory_guard::MemoryGuardConfig,
    tiered_kv::{HotCacheLimit, TieredKvConfig},
};
use harness_core::{HardwareTier, TelemetryClient, telemetry::TelemetryTransport};
use serde_json::{Value, json};
use std::{path::PathBuf, sync::Arc, time::Instant};

const PROFILE: &str = "inkling-2-mini";
struct Offline;
impl TelemetryTransport for Offline {
    fn post_json(&self, _: &str, _: &str) -> Result<(), String> {
        Err("offline qualification".into())
    }
}

#[test]
#[ignore = "requires trusted frozen ALLOY_INKLING_ARTIFACT, native Metal, and qualified memory bounds"]
fn inkling_native_daemon_chat_and_history() {
    let artifact = PathBuf::from(
        std::env::var_os("ALLOY_INKLING_ARTIFACT")
            .expect("set ALLOY_INKLING_ARTIFACT to the original frozen snapshot"),
    );
    // Record the policy inputs alongside a real session attempt. The system's
    // free-memory percentage is not the engine's admission budget.
    let host = engine::platform::discover_host_memory_snapshot()
        .expect("observe host memory before Inkling qualification");
    let usage = engine::memory_guard::usage_bytes(0, host);
    let ceiling =
        engine::memory_guard::ceiling_breakdown(MemoryGuardConfig::balanced(), host, usage)
            .expect("compute balanced memory ceiling");
    eprintln!(
        "Inkling qualification memory snapshot: {host:?}; usage={usage}; ceiling={ceiling:?}"
    );
    let started = Instant::now();
    let boot = alloyd::boot::boot_native_for_qualification(
        BootRequest {
            artifact_dir: artifact,
            profile_id: PROFILE.into(),
            corpus_models_json: None,
            memory_guard: MemoryGuardConfig::balanced(),
            admission_budget_override_bytes: None,
            prefer_metal: true,
            tools_enabled: false,
            tiered_kv: TieredKvConfig::new(None, HotCacheLimit::Bytes(0)),
        },
        Some(2048),
    )
    .expect("frozen Inkling qualification boot");
    eprintln!(
        "Inkling qualification boot prepared in {:?}",
        started.elapsed()
    );
    let root = tempfile::tempdir().unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(root.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
    }
    let service = DaemonService::open(
        root.path().join("sessions.sqlite"),
        boot.engine,
        Arc::new(TelemetryClient::with_transport(
            "test",
            HardwareTier::Unknown,
            "https://127.0.0.1:1",
            Box::new(Offline),
        )),
        512,
        0,
        0,
    )
    .unwrap();
    let rpc = |method: &str, params: Value| -> Vec<Value> {
        let request: RpcRequest = serde_json::from_value(json!({"jsonrpc":"2.0", "id":1,
            "api_version":alloyd::API_VERSION, "method":method, "params":params}))
        .unwrap();
        let mut bytes = Vec::new();
        service.handle(request, &mut bytes).unwrap();
        std::str::from_utf8(&bytes)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    };
    let created = rpc("session.create", json!({"profile":PROFILE}));
    assert_eq!(created.len(), 1, "{created:?}");
    assert!(created[0].get("error").is_none(), "{created:?}");
    let session = created[0]["result"]["session_id"]
        .as_str()
        .expect("created session");
    for (question, expected) in [
        ("Calculate 2 + 2. Reply with only the result.", "4"),
        (
            "Double your previous answer. Reply with only the result.",
            "8",
        ),
    ] {
        let started = Instant::now();
        let events = rpc(
            "session.send",
            json!({"session_id":session,"content":question}),
        );
        eprintln!(
            "Inkling session.send {:?}: {}",
            started.elapsed(),
            serde_json::to_string(&events).unwrap()
        );
        assert!(
            events.iter().all(|event| event.get("error").is_none()
                && event["params"]["event"] != "request_failed"),
            "{events:?}"
        );
        assert_eq!(events.last().unwrap()["result"]["ok"], true, "{events:?}");
        assert!(
            events
                .iter()
                .any(|event| event["params"]["event"] == "generation_completed"
                    && event["params"]["body"]["finish_reason"] == "end_of_sequence"),
            "successful complete model turn required: {events:?}"
        );
        let deltas: Vec<_> = events
            .iter()
            .filter(|event| event["params"]["event"] == "text_delta")
            .collect();
        assert!(
            !deltas.is_empty(),
            "answer must traverse streaming events: {events:?}"
        );
        let text: String = deltas
            .iter()
            .map(|event| {
                event["params"]["body"]["text"]
                    .as_str()
                    .expect("text delta")
            })
            .collect();
        let final_text = events.last().unwrap()["result"]["assistant_text"]
            .as_str()
            .expect("final answer");
        assert_eq!(text, final_text, "stream and terminal answer must agree");
        assert_eq!(
            text.trim(),
            expected,
            "history-dependent answer mismatch: {events:?}"
        );
    }
}
