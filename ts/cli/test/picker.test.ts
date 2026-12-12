import test from "node:test";
import assert from "node:assert/strict";
import { pickerLines, type Choice } from "../src/picker.js";
import { plain } from "../src/ui.js";

const item: Choice = {
  id: "test",
  title: "Local model",
  repo: "sample/model",
  bytes: 1024 ** 3,
  saved: true,
  local: true,
  chatUnavailable: true,
};
test("model picker keeps model state, compatibility and navigation visible", () => {
  for (const [columns, height] of [
    [100, 28],
    [80, 24],
    [46, 16],
    [36, 12],
  ] as const) {
    const lines = pickerLines(
      {
        items: [item],
        query: "",
        index: 0,
        online: false,
        library: true,
        note: "",
        memory: 16 * 1024 ** 3,
      },
      columns,
      height,
    ).map(plain);
    assert.ok(lines.length <= height);
    assert.ok(lines.every((line) => line.length <= columns));
    assert.match(lines.join("\n"), /Local model/);
    assert.match(lines.join("\n"), /agent checks|Agent checks/);
    assert.match(lines.join("\n"), /Esc/);
  }
});
test("sidebar stays aligned alongside library shortcuts", () => {
  const rows = pickerLines(
    {
      items: [{ ...item, chatUnavailable: false }],
      query: "",
      index: 0,
      online: false,
      library: false,
      note: "",
      memory: 16 * 1024 ** 3,
    },
    100,
    28,
  ).map(plain);
  assert.equal(
    rows
      .find((line) => line.includes("Saved selection"))
      ?.indexOf("Saved selection"),
    rows
      .find((line) => line.includes("Chat available"))
      ?.indexOf("Chat available"),
  );
});

import { cells, fit, clip } from "../src/ui.js";
test("terminal cell clipping preserves combined accents, emoji and double-width text", () => {
  assert.equal(cells("e\u0301界👩‍💻"), 5);
  assert.equal(fit("界界界", 4), "界… ");
  assert.equal(clip("ab👩‍💻", 2, true), "👩‍💻");
});
