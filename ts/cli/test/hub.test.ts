import assert from "node:assert/strict";
import test from "node:test";
import { createHash } from "node:crypto";
import { codingBudget, resolveHub, searchHub } from "../src/hub.js";
import { parseArgv } from "../src/args.js";

const signal = new AbortController().signal;
const sha = "1".repeat(40);
function hub(type = "qwen3", corrupt = false) {
  const config = JSON.stringify({ model_type: type, architectures: [type === "qwen4_moe" ? "Qwen4MoeForConditionalGeneration" : "Qwen3ForCausalLM"],
    hidden_size: 4096, num_hidden_layers: 36, quantization: { bits: 4, group_size: 64 } });
  const blobId = createHash("sha1").update(`blob ${config.length}\0`).update(config).digest("hex");
  return (async (input) => {
    if (String(input).includes("/api/models/")) return Response.json({ sha, siblings: [
      { rfilename: "config.json", size: config.length, blobId: corrupt ? "bad" : blobId },
      ...["tokenizer.json","model.safetensors","unsafe.py","../model.safetensors"].map(rfilename => ({ rfilename, size: 100, lfs: { sha256: "f".repeat(64) } })),
    ] });
    assert.equal(input, `https://huggingface.co/example/model/resolve/${sha}/config.json`);
    return new Response(config);
  }) as typeof fetch;
}

test("Hub resolution pins commits, authenticates Git blobs and limits runtime inputs", async () => {
  const { definition } = await resolveHub("example/model@branch", signal, hub());
  assert.equal(definition.profile, "hf-qwen3-" + sha);
  assert.deepEqual(definition.files.map(pin => pin.path), ["config.json", "model.safetensors", "tokenizer.json"]);
  await assert.rejects(resolveHub("example/model", signal, hub("qwen3", true)), /Invalid Hub object/);
  await assert.rejects(resolveHub("example/model", signal, hub("other")), /dense Qwen3/);
  await assert.rejects(resolveHub("example/../model", signal, hub()), /owner/);
  assert.equal((await resolveHub("example/model", signal, hub("qwen4_moe"))).definition.profile, "hf-qwen4-" + sha);
});

test("search filters incompatible repositories and terminal controls", async () => {
  const results = await searchHub("Qwen", signal, async () => Response.json(
    ["test/Qwen-4bit","test/Embedding-4bit","test/\x1b[2J4bit"].map(id => ({id,tags:["mlx","qwen3","safetensors"]}))));
  assert.deepEqual(results, ["test/Qwen-4bit"]);
  for (const gib of [8, 16, 36, 64, 128]) {
    assert.equal(codingBudget(gib * 1024 ** 3).weights, gib / 2 * 1024 ** 3);
  }
  assert.throws(() => parseArgv(["node","alloy","--hf","x/y","--profile","other"]), /cannot override/);
});
