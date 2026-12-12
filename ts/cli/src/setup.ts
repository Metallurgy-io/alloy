import { pick, type Choice } from "./picker.js";
import { randomUUID } from "node:crypto";
import { isDeepStrictEqual } from "node:util";
import { browseHub, codingBudget, resolveHub, sizeLabel } from "./hub.js";
import fs from "node:fs";
import path from "node:path";
import { resolveDaemonLaunch } from "./daemon.js";
import os from "node:os";
import readline from "node:readline/promises";
import {
  alloyHome,
  defaultSettings,
  loadSettings,
  normalizeSettingsPaths,
  resolveSettingsPath,
  saveSettings,
  settingsPath,
  validateSettings,
  type AlloySettings,
} from "./settings.js";
import { accent, StatusLine } from "./terminal.js";
import {
  MODELS,
  requiresPackage,
  modelFor,
  discoverModels,
  downloadModel,
  inspectModel,
} from "./model.js";

export type SetupPartial = Partial<
  Pick<
    AlloySettings,
    "profile" | "socket" | "db" | "artifact" | "alloyd_bin" | "corpus_models"
  >
>;
export type SetupOptions = {
  download?: boolean;
  choose?: boolean;
  hub?: string;
  compact?: boolean;
  interactive?: boolean;
  signal?: AbortSignal;
  report?: (message: string) => void;
  ask?: (prompt: string) => Promise<string>;
  inspect?: typeof inspectModel;
  discover?: typeof discoverModels;
  install?: typeof downloadModel;
};

export class SetupCancelledError extends Error {
  constructor(readonly exitCode = 130) {
    super("Setup cancelled; existing settings were not changed.");
    this.name = "SetupCancelledError";
  }
}

// Catalog presence is advisory. Only alloyd can validate the build, host and model.
async function packagedProfiles(
  settings: AlloySettings,
): Promise<Set<string> | undefined> {
  const plan = await resolveDaemonLaunch(settings);
  if (plan.kind !== "binary") return undefined;
  try {
    const file = path.join(
      path.dirname(fs.realpathSync(plan.command)),
      "qualification",
      "catalog.json",
    );
    if (fs.statSync(file).size > 1024 * 1024) return new Set();
    const catalog = JSON.parse(fs.readFileSync(file, "utf8"));
    return new Set(Object.keys(catalog.profiles));
  } catch {
    return undefined;
  }
}

/** Configure a pinned model without launching chat or the daemon. */
export async function runSetup(
  partial: SetupPartial = {},
  home = os.homedir(),
  options: SetupOptions = {},
): Promise<AlloySettings> {
  const status = options.compact ? new StatusLine(process.stderr) : undefined;
  const write =
    options.report ??
    ((message: string) => {
      console.error(message);
    });
  const report = (message: string): void => {
    status?.clear();
    write(message);
  };
  const inspect = options.inspect ?? inspectModel;
  const discover = options.discover ?? discoverModels;
  const install = options.install ?? downloadModel;
  const interactive =
    options.interactive ?? Boolean(process.stdin.isTTY && process.stderr.isTTY);
  const controller = new AbortController();
  let cancelCode = 130;
  const cancel = (): void => {
    controller.abort();
  };
  const terminate = (): void => {
    cancelCode = 143;
    cancel();
  };
  const signal = controller.signal;
  let input: readline.Interface | undefined;
  let closingInput = false;
  let saved = false;
  const filePath = settingsPath(home);
  const snapshot = () =>
    fs.existsSync(filePath) ? fs.readFileSync(filePath, "utf8") : undefined;
  const original = snapshot();
  let existing: AlloySettings | null = null;
  try {
    existing = loadSettings(home);
  } catch (error) {
    report(error instanceof Error ? error.message : String(error));
    report(
      "Setup will save a repaired configuration only after the selected model passes verification.",
    );
  }
  const base = validateSettings({
    ...(existing ?? defaultSettings(home)),
    ...partial,
  });
  const restore =
    !options.hub &&
    !(
      options.choose &&
      interactive &&
      !partial.profile &&
      !partial.artifact &&
      !options.download
    );
  let definition = restore
    ? modelFor(base.profile, base.corpus_models)
    : MODELS[0]!;
  let hubBytes = 0;
  const library = existing?.artifact
    ? path.dirname(resolveSettingsPath(existing.artifact, home))
    : undefined;
  const budget = codingBudget(os.totalmem());
  const selected = normalizeSettingsPaths(base, home);
  if (
    selected.corpus_models !== null &&
    !fs.statSync(selected.corpus_models, { throwIfNoEntry: false })?.isFile()
  ) {
    if (partial.corpus_models)
      throw new Error(
        `Corpus pin file is missing: ${selected.corpus_models}. Supply a readable --corpus-models PATH.`,
      );
    report(
      `Saved corpus pin file is missing: ${selected.corpus_models}. Using the bundled pins for the same starter model.`,
    );
    selected.corpus_models = null;
  }
  options.signal?.addEventListener("abort", cancel, { once: true });
  if (options.signal?.aborted) cancel();
  process.on("SIGINT", cancel);
  process.on("SIGTERM", terminate);
  let lastProgress = "";
  let lastProgressAt = 0;
  const displayName = (): string =>
    definition.profile.startsWith("hf-")
      ? definition.repository
      : definition.profile;
  const progress: NonNullable<
    NonNullable<Parameters<typeof inspectModel>[1]>["onProgress"]
  > = (event) => {
    const key = `${event.phase}:${event.file ?? ""}`;
    if (key === lastProgress && Date.now() - lastProgressAt < 1000) return;
    lastProgress = key;
    lastProgressAt = Date.now();
    if (status) {
      const amount = event.bytes
        ? ` · ${Math.round(event.bytes / 1024 ** 2)} MiB`
        : "";
      status.show(
        `  ${event.phase === "download" ? "Downloading" : "Verifying"}  ${displayName()}  ${event.completedFiles}/${event.totalFiles}${amount}`,
      );
      return;
    }
    report(
      `[model] ${event.phase}${event.file ? ` ${event.file}` : ""}${event.bytes ? ` · ${(event.bytes / 1024 ** 2).toFixed(0)} MiB` : ""}`,
    );
  };
  const check = async (candidate: string): Promise<string | null> => {
    signal.throwIfAborted();
    if (!status) report(`Verifying pinned model: ${candidate}`);
    const result = await inspect(candidate, {
      verifyHashes: true,
      signal,
      definition,
      onProgress: progress,
    });
    signal.throwIfAborted();
    if (result.ok && result.verified) return result.path;
    report(
      `Model is not ready: ${result.errors.slice(0, 3).join("; ") || "pinned runtime files were not verified"}`,
    );
    return null;
  };
  const download = async (): Promise<string> => {
    report(
      `Downloading ${definition.repository} at ${definition.revision}. Model weights may require several GB.`,
    );
    const root = process.env.ALLOY_MODELS_ROOT;
    const destination = partial.artifact
      ? resolveSettingsPath(partial.artifact, home)
      : root
        ? path.resolve(root, "alloy-" + definition.profile)
        : undefined;
    if (hubBytes) {
      let parent = path.dirname(
        destination ?? path.join(home, ".alloy", "models", definition.profile),
      );
      while (!fs.existsSync(parent) && parent !== path.dirname(parent))
        parent = path.dirname(parent);
      const disk = fs.statfsSync(parent);
      const required = hubBytes + 1024 ** 3;
      if (disk.bavail * disk.bsize < required)
        throw new Error(
          `Insufficient disk space. Set ALLOY_MODELS_ROOT to a volume with at least ${sizeLabel(required)} free.`,
        );
    }
    const result = await install(destination, {
      home,
      signal,
      definition,
      onProgress: progress,
    });
    signal.throwIfAborted();
    if (!result.ok || !result.verified)
      throw new Error(
        `Model installation did not complete: ${result.errors.join("; ")}`,
      );
    return result.path;
  };
  const ask = async (prompt: string): Promise<string> => {
    signal.throwIfAborted();
    status?.clear();
    if (options.ask) return options.ask(prompt);
    if (!input) {
      input = readline.createInterface({
        input: process.stdin,
        output: process.stderr,
        terminal: true,
      });
      input.on("SIGINT", cancel);
      input.once("close", () => {
        if (!closingInput) cancel();
      });
    }
    return input.question(prompt, { signal });
  };
  try {
    signal.throwIfAborted();
    if (options.hub) {
      const hub = await resolveHub(options.hub, signal);
      definition = hub.definition;
      hubBytes = hub.bytes;
    }
    const choose =
      !options.hub &&
      interactive &&
      !partial.profile &&
      !partial.artifact &&
      !options.download &&
      (options.choose || !existing?.model_selected);
    const packaged =
      choose ||
      definition.profile.startsWith("hf-") ||
      requiresPackage(definition.profile)
        ? await packagedProfiles(selected)
        : undefined;
    const needsBuild = (id: string): boolean =>
      id.startsWith("hf-qwen4-") ||
      (packaged !== undefined && !packaged.has(id));
    if (choose) {
      const visual =
        options.compact &&
        !options.ask &&
        process.stdin.isTTY &&
        process.env.TERM !== "dumb";
      if (!visual) {
        report(
          "\n  " +
            accent("◆ ALLOY") +
            "    Choose a model    ·    " +
            sizeLabel(os.totalmem()) +
            " system memory",
        );
        report(
          `  Planning estimate   ${sizeLabel(budget.weights)} for weights   ·   remainder for apps and runtime\n`,
        );
        report(
          "  " +
            accent("H") +
            "   Search Hugging Face or enter owner/model@revision",
        );
      } else status?.show("  ◢◤  Looking for local models…");
      const rows: {
        row: string;
        priority: number;
        choice: Choice;
        model: typeof definition;
      }[] = [];
      // Keep previously downloaded Hub revisions selectable offline, even
      // after switching back to a bundled profile.
      const libraryModels = [...MODELS];
      const manifests = path.join(alloyHome(home), "manifests");
      if (fs.existsSync(manifests)) {
        for (const entry of fs.readdirSync(manifests, { withFileTypes: true })) {
          if (!entry.isFile() || !/^hf-qwen3-[a-f0-9]{40}\.json$/.test(entry.name))
            continue;
          const id = entry.name.slice(0, -5);
          if (existing?.profile === id) continue;
          try {
            const file = path.join(manifests, entry.name);
            if (fs.statSync(file).size > 1024 * 1024) continue;
            libraryModels.push(modelFor(id, file));
          } catch {
            // A damaged unrelated pin must not prevent model selection.
          }
        }
      }
      for (const model of libraryModels) {
        const current = existing?.profile === model.profile;
        const found = await discover({
          home,
          library,
          definition: model,
          configured: current && existing ? existing.artifact : "",
          signal,
        });
        const source = found.some((item) => item.ok) ? "local" : "fetch";
        if (model.profile.startsWith("hf-") && source !== "local") continue;
        const label = needsBuild(model.profile) ? "  ·  chat unavailable" : "";
        const local = found.find((item) => item.ok);
        const weight = model.files.reduce(
          (sum, file) =>
            sum +
            (file.path.endsWith(".safetensors")
              ? (file.bytes ??
                (local
                  ? (fs.statSync(path.join(local.path, file.path), {
                      throwIfNoEntry: false,
                    })?.size ?? 0)
                  : 0))
              : 0),
          0,
        );
        const size = weight ? "  " + sizeLabel(weight) : "";
        const narrow = (process.stderr.columns || 80) < 58;
        const row = `${narrow ? model.profile : model.profile.padEnd(34)} ${source}${size}${label}${current ? " · saved" : ""}`;
        const priority =
          (current ? -16 : 0) +
          (needsBuild(model.profile) ? 8 : 0) +
          (weight > budget.weights ? 1 : 0) +
          (source === "local" ? 0 : 4);
        rows.push({
          model,
          choice: {
            id: model.profile,
            title: model.repository.split("/")[1]!,
            repo: model.repository,
            saved: current,
            local: source === "local",
            textOnly: !packaged && requiresPackage(model.profile),
            chatUnavailable: needsBuild(model.profile),
            bytes: weight,
          },
          row: row + (weight > budget.weights ? " · over estimate" : ""),
          priority,
        });
      }
      rows.sort((a, b) => a.priority - b.priority);
      const visible = Math.max(3, (process.stderr.rows || 20) - 12);
      const labels = rows.map(
        ({ row }, i) => `  ${accent(String(i + 1).padStart(2))}  ${row}`,
      );
      const extra = labels.slice(visible);
      const choices = rows.map((r) => r.choice);
      if (existing?.profile.startsWith("hf-") && existing.corpus_models) {
        const repo = modelFor(
          existing.profile,
          existing.corpus_models,
        ).repository;
        choices.unshift({
          id: "s",
          title: repo.split("/")[1]!,
          repo,
          local: fs.existsSync(existing.artifact),
          saved: true,
          chatUnavailable: needsBuild(existing.profile),
          bytes: 0,
        });
      }
      status?.clear();
      if (!visual) {
        labels.slice(0, visible).forEach(report);
        if (extra.length)
          report(
            "\n   " + accent("A") + `  Show ${extra.length} more profiles`,
          );
        if (existing?.profile.startsWith("hf-"))
          report("   S  Keep saved Hub model");
        report("\n  Fetch · enter a path or explicitly request a download.");
      }
      while (true) {
        if (visual && input) {
          closingInput = true;
          input.close();
          input = undefined;
          closingInput = false;
        }
        const answer = visual
          ? await pick(choices, os.totalmem(), signal)
          : (await ask("\n  Model number or name · q to cancel  › ")).trim();
        if (/^(q|quit|cancel)$/i.test(answer)) throw new SetupCancelledError();
        if (answer.toLowerCase() === "a") {
          extra.forEach(report);
          continue;
        }
        if (
          answer.toLowerCase() === "s" &&
          existing?.profile.startsWith("hf-")
        ) {
          definition = modelFor(existing.profile, existing.corpus_models);
          break;
        }
        if (/^h$/i.test(answer) || answer.includes("/")) {
          const query = /^h$/i.test(answer)
            ? await ask("  Search or owner/model@revision  › ")
            : answer;
          try {
            const hub = await browseHub(query, ask, report, signal);
            if (!hub) continue;
            if (hub.bytes > budget.weights)
              report(
                "  Exceeds the estimated weight budget with room for apps.",
              );
            if (needsBuild(hub.definition.profile)) {
              const reason = hub.definition.profile.startsWith("hf-qwen4-")
                ? "Qwen4 chat is not enabled in this build"
                : "This build has not passed agent checks for this model";
              if (
                (
                  await ask(
                    `  ${reason}. Type prepare to download without enabling chat or Enter to go back  › `,
                  )
                ).trim() !== "prepare"
              )
                continue;
            }
            definition = hub.definition;
            hubBytes = hub.bytes;
            break;
          } catch (error) {
            signal.throwIfAborted();
            report(error instanceof Error ? error.message : String(error));
            continue;
          }
        }
        const choice = rows.find(
          ({ model }, i) =>
            answer === String(i + 1) || answer === model.profile,
        )?.model;
        if (choice) {
          report("  Selected  " + choice.profile);
          if (needsBuild(choice.profile)) {
            const action = await ask(
              `  ${choice.profile} has not passed agent checks on this build. Type prepare to verify or download weights without enabling chat, or Enter to go back  › `,
            );
            if (/^(q|quit|cancel)$/i.test(action.trim()))
              throw new SetupCancelledError();
            if (action.trim() !== "prepare") continue;
          }
          definition = choice;
          break;
        }
        report("  Choose one of the listed models.");
      }
    }
    if (existing && existing.profile !== definition.profile) {
      if (!partial.artifact) selected.artifact = "";
      if (!partial.corpus_models) selected.corpus_models = null;
    }
    selected.profile = definition.profile;
    if (
      choose ||
      partial.profile ||
      partial.artifact ||
      options.download ||
      options.hub
    )
      selected.model_selected = true;
    if (!status) report(`Alloy setup · ${definition.profile}`);
    let artifact: string | null = null;
    const attempted = new Set<string>();
    if (options.download) artifact = await download();
    else if (selected.artifact) {
      attempted.add(selected.artifact);
      artifact = await check(selected.artifact);
      if (artifact === null && partial.artifact)
        throw new Error(
          "The supplied --artifact is not a verified starter model. Choose a complete local artifact or run alloy setup --download.",
        );
    }
    if (artifact === null && !partial.artifact) {
      const candidates = await discover({
        home,
        library,
        definition,
        signal,
        configured: selected.artifact,
      });
      for (const candidate of candidates) {
        signal.throwIfAborted();
        if (!candidate.ok || attempted.has(candidate.path)) continue;
        attempted.add(candidate.path);
        artifact = await check(candidate.path);
        if (artifact !== null) break;
      }
    }
    while (artifact === null) {
      if (!interactive)
        throw new Error(
          "No verified model is configured. Run alloy in a terminal for guided setup, alloy setup --artifact PATH, or alloy setup --download.",
        );
      const answer = (await ask(`  Directory, download or cancel  › `)).trim();
      signal.throwIfAborted();
      if (/^(cancel|quit|q)$/i.test(answer)) throw new SetupCancelledError();
      if (/^(download|d)$/i.test(answer)) artifact = await download();
      else if (answer) {
        const candidate = resolveSettingsPath(answer, home);
        validateSettings({ ...selected, artifact: candidate });
        artifact = await check(candidate);
      } else
        report(
          "Choose an existing model directory or type download; no download starts automatically.",
        );
    }
    if (definition.profile.startsWith("hf-qwen3-")) {
      const folder = path.join(alloyHome(home), "manifests");
      fs.mkdirSync(folder, { recursive: true, mode: 0o700 });
      const file = path.join(folder, definition.profile + ".json");
      const pins = {
        profiles: [{ id: definition.profile, artifact: definition }],
      };
      if (!fs.existsSync(file)) {
        const temp = path.join(folder, randomUUID() + ".tmp");
        try {
          fs.writeFileSync(temp, JSON.stringify(pins), {
            flag: "wx",
            mode: 0o600,
          });
          fs.linkSync(temp, file);
        } catch (error) {
          if ((error as NodeJS.ErrnoException).code !== "EEXIST") throw error;
        } finally {
          fs.rmSync(temp, { force: true });
        }
      }
      if (!isDeepStrictEqual(JSON.parse(fs.readFileSync(file, "utf8")), pins))
        throw new Error(
          "Existing Hub pins disagree with the selected revision.",
        );
      selected.corpus_models = file;
    }
    const settings = validateSettings({ ...selected, artifact });
    signal.throwIfAborted();
    if (needsBuild(definition.profile)) {
      report(
        `Verified ${definition.repository} at ${artifact}. Chat unavailable on this build. Saved model unchanged.`,
      );
      if (!options.choose)
        throw new Error("Run alloy setup to select a chat model.");
      return settings;
    }
    if (JSON.stringify(settings) !== JSON.stringify(existing)) {
      fs.mkdirSync(path.dirname(filePath), { recursive: true, mode: 0o700 });
      const lock = filePath + ".lock";
      const fd = fs.openSync(lock, "wx", 0o600);
      try {
        if (snapshot() !== original)
          throw new Error(
            "Settings changed during setup. Restart Alloy to use the latest selection.",
          );
        saveSettings(settings, home);
      } finally {
        fs.closeSync(fd);
        fs.unlinkSync(lock);
      }
      saved = true;
      report(
        status
          ? `  ✓ Saved ${displayName()}`
          : `Saved configuration: ${settingsPath(home)}`,
      );
    } else if (!status) report(`Configuration ready: ${settingsPath(home)}`);
    if (!status) report(`Pinned runtime files verified · ${settings.artifact}`);
    return settings;
  } catch (error) {
    if (!saved && (signal.aborted || error instanceof SetupCancelledError))
      throw new SetupCancelledError(cancelCode);
    throw error;
  } finally {
    status?.clear();
    closingInput = true;
    input?.close();
    process.off("SIGINT", cancel);
    process.off("SIGTERM", terminate);
    options.signal?.removeEventListener("abort", cancel);
  }
}
