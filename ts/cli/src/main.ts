import { LaunchDisplay } from "./terminal.js";
import { parseArgv, type CliArgs } from "./args.js";
import {
  defaultSettings,
  loadSettings,
  normalizeSettingsPaths,
  type AlloySettings,
} from "./settings.js";
import { runSetup, SetupCancelledError, type SetupPartial } from "./setup.js";
import { ensureDaemon, probeDaemon, resolveDaemonLaunch, startDaemon } from "./daemon.js";
import { runChat } from "./chat.js";
import { runMonitor } from "./monitor.js";
import { runDoctor } from "./doctor.js";
import { MODELS, inspectModel, modelFor } from "./model.js";
import { cliVersion } from "./version.js";

function printHelp(): void {
  console.log(`Get started:
  alloy                         guided setup and interactive chat in this terminal
  alloy setup                   configure a verified local model, then exit
  alloy setup --download        fetch the saved model (default Qwen3 4B)
  alloy setup --artifact PATH   configure an existing model directory
  alloy doctor [--json]          read-only configuration and startup readiness
  alloy --setup                 alias for alloy setup

Setup/start options:
  --hf OWNER/MODEL[@REV]        resolve Hugging Face weights, add --download to fetch
  --profile NAME                select a pinned model by name

Models:
${MODELS.map(model => "  " + model.profile).join("\n")}

Daemon options:
  --tools-config PATH           explicit tool/policy/plugin configuration for alloy
  --artifact PATH               existing model, or destination with --download
  --download                    explicitly download the selected model
  --socket PATH --db PATH       override saved daemon paths
  --alloyd-bin PATH             use a specific daemon executable
  --corpus-models PATH          use an explicit corpus pin file

General options:
  -h, --help                   show this help
  -V, --version                show the installed CLI version
  ALLOY_CONFIG_DIR             settings and default socket/database directory
                               (default: ~/.alloy)

Usage: alloy [-m TEXT] [--profile NAME] [--socket PATH] [--resume ID]
  alloy           start or reuse alloyd and open interactive chat
  alloy -m TEXT   one-shot message
  alloy chat ...  connect to an existing daemon

Usage: alloy monitor [--socket PATH] [--interval MS] [--powermetrics]
  alloy monitor                 live read-only host and Alloy dashboard
  alloy monitor --once --json   capture one JSON snapshot
  alloy monitor --json          continuous newline-delimited JSON
  --interval MS                 refresh interval, 500–60000 ms (default 1000)
  --powermetrics                compatibility alias; native hardware is sampled by default
  q / Ctrl+C                    exit the live dashboard

The monitor remains useful when alloyd is offline. Redirected text output takes
one snapshot; --json streams until interrupted unless --once is also supplied.`);
}

function applyOverrides(
  settings: AlloySettings,
  args: ReturnType<typeof parseArgv>,
): AlloySettings {
  let next = settings;
  if (args.profile) next = { ...next, profile: args.profile };
  if (args.socket) next = { ...next, socket: args.socket };
  if (args.db) next = { ...next, db: args.db };
  if (args.artifact) next = { ...next, artifact: args.artifact };
  if (args.alloydBin) next = { ...next, alloyd_bin: args.alloydBin };
  if (args.corpusModels) next = { ...next, corpus_models: args.corpusModels };
  return next;
}

function setupOverrides(args: CliArgs): SetupPartial {
  const partial: SetupPartial = {};
  if (args.profile !== undefined) partial.profile = args.profile;
  if (args.socket !== undefined) partial.socket = args.socket;
  if (args.db !== undefined) partial.db = args.db;
  if (args.artifact !== undefined) partial.artifact = args.artifact;
  if (args.alloydBin !== undefined) partial.alloyd_bin = args.alloydBin;
  if (args.corpusModels !== undefined) partial.corpus_models = args.corpusModels;
  return partial;
}

export type CliDependencies = {
  loadSettings: typeof loadSettings;
  runSetup: typeof runSetup;
  inspectModel: typeof inspectModel;
  probeDaemon: typeof probeDaemon;
  resolveDaemonLaunch: typeof resolveDaemonLaunch;
  startDaemon: typeof startDaemon;
  runDoctor: typeof runDoctor;
  runMonitor: typeof runMonitor;
  ensureDaemon: typeof ensureDaemon;
  runChat: typeof runChat;
};

/** Explicit command boundaries keep setup/start out of read-only monitoring. */
export async function runCli(argv: string[], overrides: Partial<CliDependencies> = {}): Promise<number> {
  const dependencies: CliDependencies = { loadSettings, runSetup, inspectModel, probeDaemon, resolveDaemonLaunch, startDaemon, runDoctor, runMonitor, ensureDaemon, runChat, ...overrides };
  let args;
  try {
    args = parseArgv(argv);
  } catch (error) {
    console.error(error instanceof Error ? error.message : String(error));
    return 1;
  }

  if (args.help) {
    printHelp();
    return 0;
  }
  if (args.version) {
    console.log(`alloy ${cliVersion()}`);
    return 0;
  }

  const compact = Boolean(args.message === undefined && process.stdin.isTTY && process.stdout.isTTY && process.stderr.isTTY);
  if (args.command === "setup") {
    await dependencies.runSetup(setupOverrides(args), undefined, { ...(args.hub && { hub: args.hub }), download: args.download, choose: true, compact });
    console.error("Setup complete. Run alloy for chat.");
    return 0;
  }

  let settings = defaultSettings();
  let configurationError: string | undefined;
  try {
    settings = dependencies.loadSettings() ?? settings;
  } catch (error) {
    configurationError = error instanceof Error ? error.message : String(error);
  }
  settings = normalizeSettingsPaths(applyOverrides(settings, args));
  const readinessOptions = configurationError === undefined ? {} : { configurationError };

  if (args.command === "monitor") {
    return dependencies.runMonitor(settings, args, readinessOptions);
  }
  if (args.command === "doctor") {
    return dependencies.runDoctor(settings, { ...readinessOptions, json: args.json });
  }
  if (configurationError !== undefined) throw new Error(configurationError);
  if (args.command === "launch") {
    const definition = modelFor(settings.profile, settings.corpus_models);
    const current = await dependencies.probeDaemon(settings.socket);
    const active = current.daemon_status?.loaded_profile;
    const firstRun = compact && !settings.model_selected && !args.resume && !args.profile
      && !args.artifact && !args.download && !args.hub && !args.socket;
    if (current.status === "ready" && firstRun) {
      const selected = await dependencies.runSetup(setupOverrides(args), undefined, { compact });
      if (selected.profile !== (active ?? settings.profile)) {
        throw new Error("Model saved. Exit the other Alloy chat and reopen Alloy to load your selection.");
      }
      settings = selected;
    }
    if (current.status === "ready" && (args.hub || (active && active !== settings.profile))) {
      throw new Error("Exit the running chat before switching models.");
    }
    let reuse = false;
    if (current.status !== "ready") {
      if (!current.can_start) throw new Error(`${current.error ?? "The selected socket is unavailable"}. Run alloy doctor before starting another daemon.`);
      const launch = await dependencies.resolveDaemonLaunch(settings);
      if (launch.kind === "unavailable") throw new Error(`${launch.error}. Run alloy doctor to check startup prerequisites.`);
      // On an unchanged saved selection the daemon authenticates frozen
      // weights before listening. Keep preflight and guided repair here.
      // Legacy Qwen3 4B can use external pins, so retain its full CLI check.
      const overrides = setupOverrides(args);
      reuse = !!settings.model_selected && !!settings.artifact &&
        settings.profile !== "qwen3-4b-4bit" && !args.download && !args.hub &&
        !Object.keys(overrides).length &&
        (await dependencies.inspectModel(settings.artifact, { definition })).ok;
      if (!reuse) {
        settings = await dependencies.runSetup(overrides, undefined, { ...(args.hub && { hub: args.hub }), download: args.download, compact, ...(args.message !== undefined && { interactive: false }) });
      }
    }
    let invalidWeights = false;
    const launchChat = () => {
      const display = compact ? new LaunchDisplay() : undefined;
      return dependencies.startDaemon(settings, {
        ...(display && { log: display.log, output: display.diagnostics, errorOutput: display.diagnostics }),
        ...(args.toolsConfig === undefined ? {} : { toolsConfig: args.toolsConfig }),
        onInvalidWeights: () => { invalidWeights = true; },
        onReady: (signal) => dependencies.runChat(settings, args, { signal }),
      });
    };
    const code = await launchChat();
    if (!reuse || !invalidWeights || !compact || code === 130 || code === 143) return code;
    // The native hash check rejected a structurally valid saved artifact.
    // Offer full repair once, after the failed daemon has released its socket.
    settings = await dependencies.runSetup({}, undefined, { compact });
    return launchChat();
  }
  try {
    await dependencies.ensureDaemon(settings);
  } catch (error) {
    console.error(error instanceof Error ? error.message : String(error));
    return 1;
  }
  return dependencies.runChat(settings, args);
}

export async function main(): Promise<void> {
  try { process.exitCode = await runCli(process.argv); }
  catch (error) {
    console.error(error instanceof Error ? error.message : String(error));
    process.exitCode = error instanceof SetupCancelledError ? error.exitCode : 1;
  }
}
