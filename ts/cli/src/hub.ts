import { createHash } from "node:crypto";
import { MODELS, type PinnedModel } from "./model.js";

const repository = /^[a-zA-Z0-9_-][a-zA-Z0-9_.-]*\/[a-zA-Z0-9_-][a-zA-Z0-9_.-]*$/;
const origin = "https://huggingface.co";
const allowed = /^(?:config\.json|tokenizer(?:_config)?\.json|generation_config\.json|special_tokens_map\.json|added_tokens\.json|vocab\.json|merges\.txt|model(?:-\d+-of-\d+)?\.safetensors|model\.safetensors\.index\.json)$/;
type Transport = typeof fetch;

async function read(url: string, signal: AbortSignal, transport: Transport): Promise<Buffer> {
  const response = await transport(origin + url, { signal: AbortSignal.any([signal, AbortSignal.timeout(30000)]) });
  if (!response.ok || !response.body) throw new Error(`Hugging Face returned HTTP ${response.status}. Check the public repository and revision.`);
  const chunks: Buffer[] = [];
  let size = 0;
  for await (const chunk of response.body) {
    size += chunk.byteLength;
    if (size > 16 * 1024 ** 2) throw new Error("Hugging Face metadata exceeds 16 MiB.");
    chunks.push(Buffer.from(chunk));
  }
  return Buffer.concat(chunks);
}

export async function searchHub(query: string, signal: AbortSignal, transport: Transport = fetch): Promise<string[]> {
  const params = new URLSearchParams({ search: query, ...(!/inkling/i.test(query) && { filter: "mlx" }), sort: "downloads", limit: "100" });
  const rows = JSON.parse((await read("/api/models?" + params, signal, transport)).toString());
  if (!Array.isArray(rows)) throw new Error("Invalid Hugging Face response.");
  return rows.filter(row => typeof row?.id === "string" && repository.test(row.id) && !row.gated && !row.private
    && Array.isArray(row.tags) && row.tags.includes("safetensors")
    && (row.tags.includes("qwen4_moe") || /qwen4/i.test(row.id) || MODELS.some(model => model.repository === row.id)
      || (row.tags.includes("qwen3") && /4bit/i.test(row.id) && !/embedding|aligner|asr|reranker/i.test(row.id))))
    .slice(0, 12).map(row => row.id);
}

/** Resolve a mutable ref once. Git blobs use the Git object ID, LFS objects
 * publish their SHA-256 directly. No repository code is fetched or executed. */
export async function resolveHub(source: string, signal: AbortSignal, transport: Transport = fetch) {
  const [repo, ref = "main", ...extra] = source.split("@");
  if (!repo || !repository.test(repo) || extra.length || !/^[\w.-]+$/.test(ref) || ref === "." || ref === "..") {
    throw new Error("Use owner/model or owner/model@revision.");
  }
  const info = JSON.parse((await read(`/api/models/${repo}/revision/${ref}?blobs=true`, signal, transport)).toString());
  const revision = info.sha;
  if (!/^[a-f0-9]{40}$/.test(revision) || !Array.isArray(info.siblings) || info.gated || info.private) {
    throw new Error("A public repository with a resolved commit is required.");
  }
  const registered = MODELS.find(model => model.repository === repo && model.revision === revision);
  if (registered) {
    const bytes = registered.files.reduce((sum, pin) => sum + (info.siblings.find((file: { rfilename: string }) => file.rfilename === pin.path)?.size ?? 0), 0);
    return { definition: registered, bytes: Number(bytes) };
  }
  const files: { path: string; sha256: string }[] = [];
  let bytes = 0;
  let configChecked = false;
  let qwen4 = false;
  for (const entry of info.siblings) {
    const name = entry.rfilename;
    if (typeof name !== "string" || !allowed.test(name)) continue;
    if (!Number.isSafeInteger(entry.size) || entry.size <= 0 || files.length >= 64 || files.some(f => f.path === name)) {
      throw new Error("Invalid model file list.");
    }
    bytes += entry.size;
    if (bytes > 40 * 1024 ** 3) throw new Error("Model exceeds the 40 GiB download limit.");
    let sha256 = entry.lfs?.sha256;
    if (!sha256 || name === "config.json") {
      if (name.endsWith(".safetensors") || entry.size > 16 * 1024 ** 2) throw new Error("Missing LFS digest.");
      const data = await read(`/${repo}/resolve/${revision}/${name}`, signal, transport);
      const git = createHash("sha1").update(`blob ${data.length}\0`).update(data).digest("hex");
      const digest = createHash("sha256").update(data).digest("hex");
      if (data.length !== entry.size || (sha256 ? digest !== sha256 : git !== entry.blobId)) throw new Error(`Invalid Hub object: ${name}`);
      sha256 = digest;
      if (name === "config.json") {
        const config = JSON.parse(data.toString());
        const quant = config.quantization ?? config.quantization_config;
        qwen4 = config.model_type === "qwen4_moe" && config.architectures?.[0] === "Qwen4MoeForConditionalGeneration";
        if (!qwen4 && (config.model_type !== "qwen3" || config.architectures?.[0] !== "Qwen3ForCausalLM"
            || quant?.bits !== 4 || quant.group_size !== 64 || (quant.mode ?? "affine") !== "affine"
            || !Number.isSafeInteger(config.hidden_size) || config.hidden_size > 4096 || !Number.isSafeInteger(config.num_hidden_layers) || config.num_hidden_layers > 36)) {
          throw new Error("Choose a dense Qwen3 MLX 4-bit, group-64 checkpoint up to 8B. Other architectures need their native profile.");
        }
        configChecked = true;
      }
    }
    if (!/^[a-f0-9]{64}$/.test(sha256)) throw new Error("Invalid LFS digest.");
    files.push({ path: name, sha256 });
  }
  if (!configChecked || !files.some(f => f.path === "tokenizer.json") || !files.some(f => f.path.endsWith(".safetensors"))) {
    throw new Error("Incomplete MLX model. Expected config, tokenizer and safetensors.");
  }
  const hash = createHash("sha256");
  for (const pin of files.sort((a,b) => Buffer.compare(Buffer.from(a.path), Buffer.from(b.path)))) {
    hash.update(pin.path).update("\0").update(pin.sha256).update("\0");
  }
  const definition: PinnedModel = { profile: (qwen4 ? "hf-qwen4-" : "hf-qwen3-") + revision, revision, repository: repo, files, sha256: hash.digest("hex") };
  return { definition, bytes };
}

const GiB = 1024 ** 3;

/** Planning allowance only. Runtime admission uses the daemon's live guard. */
export function codingBudget(memory: number) {
  const apps = Math.max(8 * GiB, Math.ceil(memory / 3 / GiB) * GiB);
  const runtime = 4 * GiB;
  return { apps, runtime, weights: Math.max(0, memory - apps - runtime) };
}

export function sizeLabel(bytes: number): string {
  return bytes < GiB ? Math.ceil(bytes / 1024 ** 2) + " MiB" : (bytes / GiB).toFixed(1) + " GiB";
}

export async function browseHub(
  query: string,
  ask: (prompt: string) => Promise<string>,
  report: (message: string) => void,
  signal: AbortSignal,
  transport: Transport = fetch,
): Promise<{ definition: PinnedModel; bytes: number } | undefined> {
  let source = query.trim();
  if (!source) return;
  if (!source.includes("/")) {
    const results = await searchHub(source, signal, transport);
    if (!results.length) {
      report("  No matching MLX models. Try a public owner/model directly.");
      return;
    }
    results.forEach((id, i) => report(`  ${String(i + 1).padStart(2)}   ${id}`));
    const number = (await ask("  Result number · Enter to go back  › ")).trim();
    if (!number) return;
    const id = results.find((_, index) => String(index + 1) === number);
    if (!id) throw new Error("Choose a listed result.");
    source = id;
  }
  const known = MODELS.find(model => model.repository === source);
  if (known) report("  Using the revision pinned by Alloy for this native profile.");
  const result = await resolveHub(known ? source + "@" + known.revision : source, signal, transport);
  report(`  ${result.definition.repository}  ·  ${result.definition.revision.slice(0, 12)}  ·  ${sizeLabel(result.bytes)}`);
  return result;
}
