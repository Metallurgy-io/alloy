import { emitKeypressEvents, type Key } from "node:readline";
import { searchHub, sizeLabel } from "./hub.js";
import {
  clean,
  fit,
  key,
  mark,
  meter,
  plain,
  paint as p,
  Surface,
  type Tone,
} from "./ui.js";

export type Choice = {
  id: string;
  title: string;
  repo: string;
  local: boolean;
  chatUnavailable: boolean;
  textOnly?: boolean;
  saved: boolean;
  bytes: number;
};
type View = {
  items: Choice[];
  query: string;
  index: number;
  online: boolean;
  library: boolean;
  note: string;
  memory: number;
};

export function pickerLines(
  v: View,
  columns: number,
  height: number,
): string[] {
  const width = Math.min(columns - 4, 112);
  if (width < 30 || height < 10)
    return [p(" Resize terminal · Esc to quit", "gold")];
  const pad = p(" ".repeat(Math.floor((columns - width) / 2)));
  const wide = width >= 82 && height >= 18;
  const right = wide ? 32 : 0;
  const left = width - right;
  const compact = height < 17;
  const count = Math.max(1, height - (compact ? 8 : wide ? 12 : 13));
  const start = Math.max(
    0,
    Math.min(v.index - Math.floor(count / 2), v.items.length - count),
  );
  const selected = v.items[v.index];
  const title = v.online
    ? "Hugging Face"
    : v.library
      ? "Installed models"
      : "Choose a model";
  const total = v.items.length;
  const position = total ? v.index + 1 + " / " + total : "0 results";
  const lines: string[] = [];
  const row = (line = "") => lines.push(pad + line);
  if (!compact) row();
  row(
    mark() +
      p(fit("   /   " + title, width - 11 - position.length), "muted") +
      p(position, "gold"),
  );
  if (!compact) row();
  const mode = v.online ? " HUB " : v.library ? " LOCAL " : " ALL ";
  row(
    p(mode, "ink", v.online ? "blue" : "gold", true) +
      p(
        "  " +
          fit(
            v.query
              ? v.query.slice(-(width - 10)) + "▏"
              : v.online
                ? "Search or paste owner/model@revision"
                : "Type to filter models…",
            width - mode.length - 2,
          ),
        v.query ? "text" : "muted",
        "raised",
      ),
  );
  if (!compact) row();
  const label = (s: string) => p(fit(s, left - 1), "muted");
  const tag = left >= 54 ? 14 : 0;
  const state = left >= 44 ? 10 : 0;
  const name = left - 5 - tag - state;
  const head = label(
    "    " +
      fit(v.online ? "REPOSITORY" : "MODEL", name) +
      (state ? "SOURCE    " : "") +
      (tag ? "ACCESS" : ""),
  );
  row(head + (wide ? p("  SELECTED MODEL", "muted") : ""));
  const detail: string[] = [];
  const info = (s: string, t: Tone = "text", bold = false) =>
    detail.push(p("  " + fit(s, 27) + "  ", t, "panel", bold));
  if (selected) {
    info("");
    info(
      selected.title.replace(/^Meta-/, "").replace("-Instruct", ""),
      "text",
      true,
    );
    info(selected.repo.split("/")[0]!, "blue");
    info("");
    info(
      v.online
        ? "Inspect before download"
        : selected.chatUnavailable
          ? "Chat unavailable"
          : selected.textOnly
            ? "Local chat · no tools"
            : "Chat available",
      v.online ? "blue" : selected.chatUnavailable ? "gold" : "mint",
    );
    info(
      selected.saved
        ? "Saved selection"
        : selected.local
          ? "Found on disk"
          : "Download or use a path",
      "muted",
    );
    info("");
    info("WEIGHT ESTIMATE", "muted");
    info(
      selected.bytes
        ? sizeLabel(selected.bytes) + " / " + sizeLabel(v.memory / 2)
        : "Size unavailable",
      "text",
    );
    detail.push(
      p("  ", "text", "panel") +
        meter(selected.bytes / (v.memory / 2), 27) +
        p("  ", "text", "panel"),
    );
    info(
      selected.bytes > v.memory / 2
        ? "Above planning budget"
        : "Budget: 50% of memory",
      "muted",
    );
    info("");
    info(sizeLabel(v.memory) + " system memory", "muted");
  }
  for (let j = 0; j < count; j++) {
    const i = start + j;
    const item = v.items[i];
    const active = i === v.index;
    const bg = active ? "raised" : "ink";
    let line = p(" ".repeat(left - 1));
    if (item) {
      line =
        p(active ? "▌ › " : "    ", active ? "gold" : "muted", bg, true) +
        p(
          fit(item.title + (item.saved ? "  *" : ""), name),
          active ? "gold" : "text",
          bg,
          active,
        ) +
        (state
          ? p(
              fit(v.online ? "Hub" : item.local ? "Local" : "Fetch", state),
              item.local ? "mint" : "muted",
              bg,
            )
          : "") +
        (tag
          ? p(
              fit(
                v.online
                  ? "Inspect"
                  : item.chatUnavailable
                    ? "No chat"
                    : item.textOnly
                      ? "Text chat"
                      : "Chat",
                tag,
              ),
              item.chatUnavailable ? "muted" : "blue",
              bg,
            )
          : "");
    } else if (!j)
      line = label("  " + (v.note || "No matches. Ctrl F to search Hub."));
    row(
      line +
        p(" ".repeat(Math.max(0, left - 1 - plain(line).length))) +
        (wide
          ? p("  ") + (detail[j] ?? p(" ".repeat(31), "text", "panel"))
          : ""),
    );
  }
  const reason = "This build has not passed agent checks for this model.";
  if (compact) {
    row(
      p(
        fit(
          selected?.chatUnavailable
            ? " Agent checks pending · no chat"
            : selected?.local
              ? " Installed · Enter to use"
              : " Enter to inspect",
          width,
        ),
        "gold",
        "panel",
      ),
    );
  } else {
    row();
    row(
      p(
        fit("  " + (v.note || selected?.repo || title), width),
        "blue",
        "panel",
      ),
    );
    row(
      p(
        fit(
          "  " +
            (v.online
              ? "Enter to resolve a revision"
              : selected?.chatUnavailable
                ? reason
                : selected?.local
                  ? "Verify local files and start chat"
                  : "Choose a directory or confirm download"),
          width,
        ),
        "muted",
        "panel",
      ),
    );
    if (!wide)
      row(
        p(
          fit(
            "  " +
              (selected?.bytes
                ? sizeLabel(selected.bytes) + " weights    "
                : "") +
              sizeLabel(v.memory / 2) +
              " weight budget",
            width,
          ),
          "muted",
          "panel",
        ),
      );
  }
  row();
  row(
    width >= 63
      ? key("↑↓", "Navigate") +
          key("Enter", v.online ? "Search / use" : "Select") +
          key("Tab", v.online ? "All" : v.library ? "Hub" : "Installed") +
          (width >= 81 ? key("Ctrl F", "Hub") : "") +
          key("Esc", "Back")
      : p(
          fit(
            " ↑↓ Move  ↵ Use  Tab " +
              (v.online ? "All" : v.library ? "Hub" : "Disk") +
              "  Esc Back",
            width,
          ),
          "muted",
        ),
  );
  return lines;
}

export async function pick(
  items: Choice[],
  memory: number,
  signal: AbortSignal,
): Promise<string> {
  signal.throwIfAborted();
  const input = process.stdin;
  const surface = new Surface(process.stderr);
  const wasRaw = input.isRaw;
  const paused = input.readableFlowing !== true;
  const state: View = {
    items,
    index: 0,
    online: false,
    library: false,
    query: "",
    note: "",
    memory,
  };
  let pending: AbortController | undefined;
  const draw = () =>
    surface.draw(
      pickerLines(
        state,
        process.stderr.columns || 80,
        process.stderr.rows || 24,
      ),
    );
  const resize = () => {
    surface.invalidate();
    draw();
  };
  const reset = () => {
    pending?.abort();
    pending = undefined;
    state.note = "";
    state.index = 0;
    const q = state.query.toLowerCase();
    state.items = state.online
      ? []
      : items.filter(
          (item) =>
            (!state.library || item.local) &&
            [item.title, item.repo, item.id].some((s) =>
              s.toLowerCase().includes(q),
            ),
        );
    if (state.online) state.note = "Enter a search term or repository";
    draw();
  };
  emitKeypressEvents(input);
  let resolve!: (s: string) => void;
  const promise = new Promise<string>((done) => {
    resolve = done;
  });
  const cancel = () => resolve("q");
  const press = (text: string | undefined, k: Key) => {
    if (k.ctrl && (k.name === "c" || k.name === "d")) return cancel();
    if (k.name === "escape") {
      if (!state.query) return cancel();
      state.query = "";
      return reset();
    }
    if (k.name === "tab") {
      const step =
        (state.online ? 2 : state.library ? 1 : 0) + (k.shift ? 2 : 1);
      state.online = step % 3 === 2;
      state.library = step % 3 === 1;
      return reset();
    }
    if (k.name === "backspace") {
      state.query = state.query.slice(0, -1);
      return reset();
    }
    if (k.ctrl && k.name === "f") {
      state.online = true;
      state.library = false;
      return reset();
    }
    if (k.name === "return" || k.name === "enter") {
      if (state.query.includes("/")) return resolve(state.query);
      const item = state.items[state.index];
      if (item) return resolve(item.id);
      if (!state.online || !state.query.trim() || pending) return;
      const request = new AbortController();
      pending = request;
      state.note = "Searching Hugging Face…";
      draw();
      void searchHub(state.query, AbortSignal.any([request.signal, signal]))
        .then((results) => {
          if (request.signal.aborted) return;
          state.items = results.map((repo) => ({
            id: repo,
            title: repo.split("/")[1]!,
            repo,
            bytes: 0,
            saved: false,
            chatUnavailable: false,
            local: false,
          }));
          state.note = results.length ? "" : "No compatible results";
        })
        .catch((error) => {
          if (!request.signal.aborted) state.note = clean(String(error));
        })
        .finally(() => {
          if (!request.signal.aborted) {
            pending = undefined;
            draw();
          }
        });
      return;
    }
    if (k.name === "up" || k.name === "down") {
      state.index = Math.max(
        0,
        Math.min(
          state.items.length - 1,
          state.index + (k.name === "up" ? -1 : 1),
        ),
      );
      draw();
    } else if (
      text &&
      !k.ctrl &&
      !k.meta &&
      /^[ -~]+$/.test(text) &&
      state.query.length < 140
    ) {
      state.query += text;
      reset();
    }
  };
  try {
    surface.open();
    input.setRawMode(true);
    input.resume();
    input.on("keypress", press);
    input.once("end", cancel);
    signal.addEventListener("abort", cancel, { once: true });
    process.stderr.on("resize", resize);
    draw();
    return await promise;
  } finally {
    pending?.abort();
    input.off("keypress", press);
    input.off("end", cancel);
    signal.removeEventListener("abort", cancel);
    process.stderr.off("resize", resize);
    input.setRawMode(Boolean(wasRaw));
    if (paused) input.pause();
    surface.close();
  }
}
