import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { runSetup, SetupCancelledError, type SetupOptions } from "../src/setup.js";
import { defaultSettings, loadSettings, saveSettings, settingsPath } from "../src/settings.js";

function options(): SetupOptions {
  return { interactive: false, report: () => {}, discover: async () => [],
    inspect: async (directory, flags) => {
      assert.equal(flags?.verifyHashes, true, "setup must verify pinned bytes before saving");
      return { ok: true, path: path.resolve(directory), errors: [], verified: true };
    },
    install: async () => { throw new Error("unexpected download"); },
  };
}

test("setup preserves existing valid paths and saves only after full model verification", async (t) => {
  const testHome = fs.mkdtempSync(path.join(os.tmpdir(), "alloy-setup-"));
  t.after(() => fs.rmSync(testHome, { recursive: true, force: true }));
  const previous = { ...defaultSettings(testHome), artifact: "/existing/model", socket: "/custom/alloy.sock", db: "/custom/sessions.sqlite", alloyd_bin: "/custom/alloyd" };
  saveSettings(previous, testHome);
  const result = await runSetup({ artifact: "~/models/qwen" }, testHome, options());
  assert.equal(result.artifact, path.join(testHome, "models/qwen"));
  assert.equal(result.socket, previous.socket);
  assert.equal(result.db, previous.db);
  assert.equal(result.alloyd_bin, previous.alloyd_bin);
  assert.deepEqual(loadSettings(testHome), result);
  assert.equal(fs.statSync(settingsPath(testHome)).mode & 0o777, 0o600);
});

test("failed or incomplete verification cannot overwrite an existing configuration", async (t) => {
  const testHome = fs.mkdtempSync(path.join(os.tmpdir(), "alloy-setup-failure-"));
  t.after(() => fs.rmSync(testHome, { recursive: true, force: true }));
  saveSettings({ ...defaultSettings(testHome), artifact: "/previous/model" }, testHome);
  const before = fs.readFileSync(settingsPath(testHome), "utf8");
  for (const ok of [false, true]) {
    await assert.rejects(runSetup({ artifact: "/broken/model" }, testHome, { ...options(),
      inspect: async (directory) => ({ ok, path: directory, errors: ["missing weights"], verified: false }),
    }), /not a verified starter model/);
    assert.equal(fs.readFileSync(settingsPath(testHome), "utf8"), before);
  }
});

test("first-run discovery reuses an existing verified model without downloading", async (t) => {
  const testHome = fs.mkdtempSync(path.join(os.tmpdir(), "alloy-setup-discovery-"));
  t.after(() => fs.rmSync(testHome, { recursive: true, force: true }));
  let verified = 0;
  const result = await runSetup({}, testHome, { ...options(),
    discover: async () => [{ ok: true, path: "/existing/corpus/model", errors: [], verified: false }],
    inspect: async (directory, flags) => {
      assert.equal(flags?.verifyHashes, true);
      verified++;
      return { ok: true, path: directory, errors: [], verified: true };
    },
  });
  assert.equal(result.artifact, "/existing/corpus/model");
  assert.equal(verified, 1);
});

test("unconfigured noninteractive setup exits with a specific action and writes nothing", async (t) => {
  const testHome = fs.mkdtempSync(path.join(os.tmpdir(), "alloy-setup-empty-"));
  t.after(() => fs.rmSync(testHome, { recursive: true, force: true }));
  await assert.rejects(runSetup({}, testHome, options()), /alloy setup --download/);
  assert.equal(fs.existsSync(settingsPath(testHome)), false);
});

test("only an explicit download choice installs a model; failed installs preserve settings", async (t) => {
  const testHome = fs.mkdtempSync(path.join(os.tmpdir(), "alloy-setup-install-"));
  t.after(() => fs.rmSync(testHome, { recursive: true, force: true }));
  let installed = 0;
  const result = await runSetup({}, testHome, { ...options(), interactive: true, ask: async (prompt) => prompt.includes("Model number") ? "2" : "download",
    install: async (_destination, flags) => {
      installed++;
      assert.equal(flags?.home, testHome);
      assert.equal(flags?.definition?.profile, "llama-3.1-8b-4bit");
      return { ok: true, path: path.join(testHome, "models/verified"), errors: [], verified: true };
    },
  });
  assert.equal(installed, 1);
  const before = fs.readFileSync(settingsPath(testHome), "utf8");
  await assert.rejects(runSetup({}, testHome, { ...options(), download: true,
    install: async () => { throw new Error("hash mismatch"); },
  }), /hash mismatch/);
  assert.equal(fs.readFileSync(settingsPath(testHome), "utf8"), before);
  assert.equal(loadSettings(testHome)?.artifact, result.artifact);
});

test("cancelled verification preserves configuration and releases signal handlers", async (t) => {
  const testHome = fs.mkdtempSync(path.join(os.tmpdir(), "alloy-setup-cancel-"));
  t.after(() => fs.rmSync(testHome, { recursive: true, force: true }));
  const before = [process.listenerCount("SIGINT"), process.listenerCount("SIGTERM")];
  const controller = new AbortController();
  await assert.rejects(runSetup({ artifact: "/candidate" }, testHome, { ...options(), signal: controller.signal,
    inspect: async (directory) => {
      controller.abort();
      return { ok: true, path: directory, errors: [], verified: true };
    },
  }), SetupCancelledError);
  assert.equal(fs.existsSync(settingsPath(testHome)), false);
  assert.deepEqual([process.listenerCount("SIGINT"), process.listenerCount("SIGTERM")], before);
});

test("migrate implicit Qwen once, verify the new selection, and reuse it without prompting", async (t) => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "alloy-picker-"));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  saveSettings({ ...defaultSettings(root), artifact: "/old/qwen" }, root);
  const selected = "llama-3.1-8b-8bit";
  const seen: string[] = [];
  let questions = 0;
  const opts: SetupOptions = {
    ...options(), interactive: true, ask: async () => { questions++; return selected; },
    discover: async flags => {
      seen.push(flags!.definition!.profile);
      return flags?.definition?.profile === selected ? [{ path: "/local/llama", ok: true, verified: false, errors: [] }] : [];
    },
    inspect: async (directory, flags) => {
      assert.equal(directory, "/local/llama");
      assert.equal(flags?.definition?.profile, selected);
      assert.equal(flags?.verifyHashes, true);
      return { path: directory, ok: true, verified: true, errors: [] };
    },
  };
  const first = await runSetup({}, root, opts);
  assert.equal(first.profile, selected);
  assert.equal(new Set(seen).size, 17);
  assert.deepEqual(await runSetup({}, root, opts), first);
  assert.equal(questions, 1);
  await assert.rejects(runSetup({}, root, { ...opts, choose: true, ask: async () => "q" }), SetupCancelledError);
  assert.deepEqual(loadSettings(root), first);
});

test("local text chat uses the selected native family pins and persists the profile", async (t) => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), "alloy-prepare-"));
  t.after(() => fs.rmSync(root, { recursive: true, force: true }));
  const current = { ...defaultSettings(root), artifact: "/old/qwen" };
  saveSettings(current, root);
  const answers = ["smollm3-3b-4bit", "download"];
  const verified = await runSetup({}, root, {
    ...options(), interactive: true, choose: true, ask: async () => answers.shift() ?? "cancel",
    install: async (_destination, flags) => {
      assert.equal(flags?.definition?.repository, "mlx-community/SmolLM3-3B-4bit");
      return { path: "/new/smollm", ok: true, verified: true, errors: [] };
    },
  });
  assert.equal(verified.profile, "smollm3-3b-4bit");
  assert.deepEqual(loadSettings(root), verified);
});

test("a downloaded Hub profile reopens offline after manifest key reordering", async (t) => {
  const home = fs.mkdtempSync(path.join(os.tmpdir(), "alloy-hub-restore-"));
  t.after(() => fs.rmSync(home, { recursive: true, force: true }));
  const { STARTER_MODEL } = await import("../src/model.js");
  const profile = "hf-qwen3-" + STARTER_MODEL.revision;
  const folder = path.join(path.dirname(settingsPath(home)), "manifests");
  fs.mkdirSync(folder, { recursive: true });
  const file = path.join(folder, profile + ".json");
  const artifact = { profile, revision: STARTER_MODEL.revision, repository: STARTER_MODEL.repository, files: STARTER_MODEL.files, sha256: STARTER_MODEL.sha256 };
  fs.writeFileSync(file, JSON.stringify({ profiles: [{ id: profile, artifact }] }, null, 2));
  saveSettings({ ...defaultSettings(home), profile, corpus_models: file, artifact: "/hub/model" }, home);
  assert.equal((await runSetup({}, home, options())).profile, profile);
  await runSetup({ profile: STARTER_MODEL.profile, artifact: "/hub/other" }, home, options());
  let prompts = 0;
  const restored = await runSetup({}, home, {
    ...options(), interactive: true, choose: true,
    ask: async () => { assert.equal(++prompts, 1); return profile; },
    discover: async (flags) => flags?.definition?.profile === profile
      ? [{ ok: true, path: "/hub/model", errors: [], verified: false }] : [],
  });
  assert.equal(restored.profile, profile);
  assert.equal(restored.artifact, "/hub/model");
  assert.equal(restored.corpus_models, file);
});
