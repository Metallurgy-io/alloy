import { execFileSync } from "node:child_process";

export type HardwareEnvironment = {
  kind: "physical" | "virtual" | "unsupported";
  model: string | null;
  physicalTelemetrySkip: string | false;
};

/** Identify a VM from its actual hardware model, never from CI flags or failed samples. */
export function detectHardwareEnvironment(options: {
  platform?: string;
  architecture?: string;
  readModel?: () => string;
} = {}): HardwareEnvironment {
  const platform = options.platform ?? process.platform;
  const architecture = options.architecture ?? process.arch;
  if (platform !== "darwin" || architecture !== "arm64") {
    return { kind: "unsupported", model: null, physicalTelemetrySkip: "Physical telemetry requires Apple Silicon macOS." };
  }
  const readModel = options.readModel ?? (() => execFileSync("/usr/sbin/sysctl", ["-n", "hw.model"], {
    encoding: "utf8", timeout: 2000, maxBuffer: 4096,
  }));
  const model = readModel().trim();
  if (!model || model.length > 128 || /[\x00-\x1f\x7f]/.test(model)) {
    throw new Error("Cannot establish a valid macOS hardware model for telemetry acceptance.");
  }
  if (/^VirtualMac\d+,\d+$/.test(model)) {
    return { kind: "virtual", model,
      physicalTelemetrySkip: `${model} is a macOS VM: physical IOReport/GPU counters require a physical Mac; real VM unavailability is checked separately.` };
  }
  // Unknown models retain strict acceptance. Missing counters never classify a VM.
  return { kind: "physical", model, physicalTelemetrySkip: false };
}

export const hardwareEnvironment = detectHardwareEnvironment();
