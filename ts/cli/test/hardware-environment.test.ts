import test from "node:test";
import assert from "node:assert/strict";
import { detectHardwareEnvironment, hardwareEnvironment } from "./hardware-environment.js";
import { PowerMetricsCollector } from "../src/powermetrics.js";
import { GpuMetricsCollector } from "../src/gpu-metrics.js";

test("only an explicit virtual Mac hardware identity excludes physical telemetry acceptance", () => {
  const identify = (model: string) => detectHardwareEnvironment({ platform: "darwin", architecture: "arm64", readModel: () => model });
  assert.equal(identify("VirtualMac2,1\n").kind, "virtual");
  assert.match(String(identify("VirtualMac2,1").physicalTelemetrySkip), /physical Mac/);
  for (const model of ["Mac14,6", "MacBookPro18,3", "UnknownFutureMac", "VirtualMac2,1 unexpected"]) {
    assert.equal(identify(model).kind, "physical");
    assert.equal(identify(model).physicalTelemetrySkip, false);
  }
  for (const model of ["", "\n", "VirtualMac2,1\u0000", "x".repeat(129)]) assert.throws(() => identify(model), /hardware model/);
  assert.throws(() => detectHardwareEnvironment({ platform: "darwin", architecture: "arm64", readModel: () => { throw new Error("sysctl failed"); } }), /sysctl failed/);
  assert.equal(detectHardwareEnvironment({ platform: "linux", architecture: "arm64", readModel: () => { throw new Error("must not run"); } }).kind, "unsupported");
});

test("macOS VM real native collectors report unavailable counters as null without elevation", {
  skip: hardwareEnvironment.kind !== "virtual" ? "Requires a positively identified macOS VM." : false,
  timeout: 10_000,
}, async (t) => {
  assert.notEqual(process.geteuid!(), 0);
  const power = await new PowerMetricsCollector({ enabled: true, intervalMs: 1000 }).sample(t.signal);
  assert.equal(power.status, "unavailable", power.error ?? "VM unexpectedly returned physical power counters");
  assert.equal(power.source, "ioreport");
  assert.match(power.error ?? "", /No supported IOReport energy or performance-state channels were found/);
  for (const key of ["cpu_power_mw", "gpu_power_mw", "ane_power_mw", "gpu_active_percent", "gpu_frequency_mhz", "sampled_at_unix_ms"] as const) {
    assert.equal(power[key], null, `${key} must not manufacture a VM measurement`);
  }
  assert.deepEqual(power.cpu_clusters, []);
  const gpu = await new GpuMetricsCollector().sample(t.signal);
  assert.equal(gpu.status, "unavailable", gpu.error ?? "VM unexpectedly returned physical GPU counters");
  assert.equal(gpu.source, "ioreg");
  assert.equal(gpu.utilization_percent, null);
  assert.equal(gpu.sampled_at_unix_ms, null);
  assert.match(gpu.error ?? "", /valid device utilization counter/);
  t.diagnostic(JSON.stringify({ model: hardwareEnvironment.model, power_status: power.status, power_error: power.error, gpu_status: gpu.status, gpu_error: gpu.error }));
});
