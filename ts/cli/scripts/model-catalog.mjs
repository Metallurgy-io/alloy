// Regenerate the installed, network-independent CLI catalog from alloyd's pins.
import fs from "node:fs";
import { createHash } from "node:crypto";
import { pathToFileURL } from "node:url";

const read = path => fs.readFileSync(new URL("../../../" + path, import.meta.url), "utf8");

export function catalog() {
  const native = read("crates/alloyd/src/boot.rs");
  const registry = native.slice(native.indexOf("pub fn validate_profile"), native.indexOf("unsupported native profile"));
  const ids = [...registry.matchAll(/"([a-z0-9.-]+)"/g)].map(match => match[1]);
  const corpus = JSON.parse(read("bench/corpus/models.json")).profiles;
  const profiles = corpus.filter(p => p.id === "qwen3-4b-4bit" || p.id.startsWith("llama-"))
    .map(({ id, family, artifact }) => ({ id, family, artifact }));
  const frozen = native.slice(native.indexOf("fn load_expected_hashes("));
  for (const [, id, file] of frozen.matchAll(/"([^"]+)"\s*=>\s*Some\(include_bytes!\(\s*"\.\.\/\.\.\/([^"]+)"/g)) {
    const fixture = JSON.parse(read("crates/" + file));
    if (fixture.id !== id) throw new Error("Profile mismatch: " + id);
    const { repository, revision, files } = fixture.artifact;
    const hash = createHash("sha256");
    for (const pin of [...files].sort((a,b) => Buffer.compare(Buffer.from(a.path), Buffer.from(b.path)))) {
      hash.update(pin.path).update("\0").update(pin.sha256).update("\0");
    }
    profiles.push({ id, artifact: { repository, revision, sha256: hash.digest("hex"), files } });
  }
  if (!ids.length || ids.sort().join() !== profiles.map(p => p.id).sort().join()) throw new Error("Native profile registry drift");
  return { schema_version: 1, profiles };
}

if (pathToFileURL(process.argv[1]).href === import.meta.url) {
  fs.writeFileSync(new URL("../models/starter-model.json", import.meta.url), JSON.stringify(catalog(), null, 2) + "\n");
}
