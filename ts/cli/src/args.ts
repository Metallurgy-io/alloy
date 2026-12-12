export type CliArgs = {
  command: "chat" | "monitor" | "setup" | "launch" | "doctor";
  forceSetup: boolean;
  profile?: string;
  hub?: string;
  socket?: string;
  db?: string;
  artifact?: string;
  alloydBin?: string;
  corpusModels?: string;
  toolsConfig?: string;
  message?: string;
  resume?: string;
  help: boolean;
  version: boolean;
  once: boolean;
  json: boolean;
  intervalMs: number;
  /** Accepted for older commands; monitor hardware sampling is always enabled. */
  powermetrics: boolean;
  download: boolean;
};

export function parseArgv(argv: string[]): CliArgs {
  const args = argv.slice(2);
  let i = 0;
  const commands = ["chat", "monitor", "setup", "doctor"] as const;
  const command = commands.find((name) => name === args[0]) ?? "launch";
  if (command !== "launch") i = 1;

  const out: CliArgs = {
    command,
    forceSetup: command === "setup",
    help: false,
    version: false,
    once: false,
    json: false,
    intervalMs: 1000,
    powermetrics: false,
    download: false,
  };

  for (; i < args.length; i++) {
    const a = args[i]!;
    const need = (): string => {
      const value = args[++i];
      if (value === undefined) {
        throw new Error(`${a} requires a value`);
      }
      return value;
    };
    const monitorOnly = (): void => {
      if (command !== "monitor") {
        throw new Error(`${a} is only valid with alloy monitor`);
      }
    };

    switch (a) {
      case "-h":
      case "--help":
        out.help = true;
        break;
      case "-V":
      case "--version":
        out.version = true;
        break;
      case "--setup":
        out.forceSetup = true;
        break;
      case "--hf":
        out.hub = need();
        break;
      case "--profile":
        out.profile = need();
        break;
      case "--socket":
        out.socket = need();
        break;
      case "--db":
        out.db = need();
        break;
      case "--artifact":
        out.artifact = need();
        break;
      case "--alloyd-bin":
        out.alloydBin = need();
        break;
      case "--tools-config":
        if (command !== "launch") throw new Error("--tools-config is only valid with alloy");
        out.toolsConfig = need();
        if (!out.toolsConfig.trim()) throw new Error("--tools-config requires a nonempty path");
        break;
      case "--corpus-models":
        out.corpusModels = need();
        break;
      case "--download":
        out.download = true;
        break;
      case "-m":
      case "--message":
        out.message = need();
        break;
      case "--resume":
        out.resume = need();
        break;
      case "--once":
        monitorOnly();
        out.once = true;
        break;
      case "--json":
        if (command !== "monitor" && command !== "doctor") throw new Error("--json is only valid with alloy monitor or alloy doctor");
        out.json = true;
        break;
      case "--interval": {
        monitorOnly();
        const value = need();
        const interval = Number(value);
        if (!/^[0-9]+$/.test(value) || !Number.isSafeInteger(interval) || interval < 500 || interval > 60_000) {
          throw new Error("--interval must be an integer from 500 to 60000 milliseconds");
        }
        out.intervalMs = interval;
        break;
      }
      case "--powermetrics":
        monitorOnly();
        out.powermetrics = true;
        break;
      default:
        throw new Error(`unknown argument: ${a}`);
    }
  }

  if (command === "monitor") {
    if (out.forceSetup || out.message !== undefined || out.resume !== undefined ||
        out.profile !== undefined || out.db !== undefined || out.artifact !== undefined ||
        out.alloydBin !== undefined || out.corpusModels !== undefined || out.download) {
      throw new Error("alloy monitor accepts --socket, --once, --json, --interval, and --powermetrics; chat/setup options do not apply");
    }
  }

  if (out.forceSetup && out.toolsConfig) throw new Error("--tools-config requires interactive startup");
  if (out.forceSetup) {
    if (command !== "launch" && command !== "chat" && command !== "setup") throw new Error("--setup is a standalone command; use alloy setup");
    out.command = "setup";
  }
  if (out.hub !== undefined && (!out.hub.trim() || !["setup", "launch"].includes(out.command) || out.profile || out.corpusModels)) {
    throw new Error("--hf requires owner/model[@revision] with setup or launch and cannot override --profile or --corpus-models");
  }
  if (out.download && out.command !== "setup" && out.command !== "launch") {
    throw new Error("--download is only valid with alloy setup or alloy");
  }
  if (["setup", "doctor"].includes(out.command) && (out.message !== undefined || out.resume !== undefined)) {
    throw new Error(`${out.command} does not send chat messages or resume sessions; run alloy chat separately`);
  }

  return out;
}
