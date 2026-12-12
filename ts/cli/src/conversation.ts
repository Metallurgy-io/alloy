import type { Interface, Key } from "node:readline";
import { basename } from "node:path";
import {
  brand,
  cells,
  clip,
  graphemes,
  clean,
  fit,
  key,
  mark,
  paint as p,
  plain,
  Surface,
} from "./ui.js";

type Entry = { role: "You" | "Alloy" | "Commands"; text: string };

function wrap(text: string, width: number): string[] {
  const lines: string[] = [];
  for (let line of text.split("\n")) {
    line = clean(line);
    while (cells(line) > width) {
      const boundary = clip(line, width).length;
      const space = line.lastIndexOf(" ", boundary);
      const cut = space > boundary / 2 ? space : boundary;
      lines.push(line.slice(0, cut));
      line = line.slice(cut + (cut === space ? 1 : 0));
    }
    lines.push(line);
  }
  return lines;
}
function messageLines(entry: Entry, w: number): string[] {
  const user = entry.role === "You";
  const result = [
    user
      ? p("  ›  You", "gold", "ink", true)
      : p("  ◆  " + entry.role, "mint", "ink", true),
  ];
  let code = false;
  for (const line of wrap(entry.text, w - 6)) {
    if (line.startsWith("```")) {
      code = !code;
      result.push(
        p("    ") +
          p(
            fit(code ? "  " + (line.slice(3) || "code") : "", w - 4),
            "blue",
            "raised",
          ),
      );
    } else if (code || user) {
      result.push(
        p("    ") + p(fit(" " + line, w - 4), code ? "blue" : "text", "panel"),
      );
    } else {
      result.push(
        p("     ") +
          line
            .split(/(\x60[^\x60]+\x60|\*\*[^*]+\*\*)/)
            .map((part) =>
              part.startsWith("`") && part.endsWith("`") && part.length > 1
                ? p(part.slice(1, -1), "gold", "panel")
                : part.startsWith("**") &&
                    part.endsWith("**") &&
                    part.length > 4
                  ? p(part.slice(2, -2), "text", "ink", true)
                  : p(part),
            )
            .join(""),
      );
    }
  }
  return [...result, ""];
}

/** A terminal-local viewport. Readline still owns editing, history and IME input. */
export class Conversation {
  private surface = new Surface(process.stderr);
  private entries: Entry[] = [];
  private scroll = 0;
  private tick?: NodeJS.Timeout;
  private started = 0;
  private writing = false;
  private pending = false;
  private closed = false;
  private readonly folder = clean(basename(process.cwd()));
  constructor(
    private line: Interface,
    private model: string,
    private session: string,
    private resumed: boolean,
  ) {
    this.surface.open();
    process.stderr.on("resize", this.resize);
    process.stdin.on("keypress", this.press);
    this.draw();
  }
  private resize = () => {
    this.surface.invalidate();
    this.draw();
  };
  private press = (_: unknown, k: Key) => {
    if (k?.name === "pageup" || k?.name === "pagedown") {
      this.scroll = Math.max(
        0,
        this.scroll +
          (k.name === "pageup" ? 1 : -1) *
            Math.max(1, process.stderr.rows - 12),
      );
    }
    this.schedule();
  };
  private schedule() {
    if (this.pending) return;
    this.pending = true;
    setImmediate(() => {
      this.pending = false;
      if (!this.closed) this.draw();
    });
  }
  help() {
    this.entries.push({
      role: "Commands",
      text: "/clear    Clear the visible transcript\n/exit     Close this chat\n↑ ↓       Recall prompts\nPgUp/Dn   Scroll messages\n\nRun alloy setup after exiting to switch models.",
    });
    this.scroll = 0;
    this.draw();
  }
  clear() {
    this.entries = [];
    this.scroll = 0;
    this.draw();
  }
  begin(content: string) {
    this.entries.push({ role: "You", text: clean(content) });
    this.scroll = 0;
    this.started = Date.now();
    this.writing = false;
    this.tick = setInterval(() => this.draw(), 160);
    this.tick.unref();
    this.draw();
  }
  append(text: string) {
    if (!this.writing) {
      this.entries.push({ role: "Alloy", text: "" });
      this.writing = true;
    }
    this.entries.at(-1)!.text += text;
    this.schedule();
  }
  finish() {
    clearInterval(this.tick);
    this.started = 0;
    this.writing = false;
    this.schedule();
  }
  close() {
    this.closed = true;
    process.stderr.off("resize", this.resize);
    process.stdin.off("keypress", this.press);
    clearInterval(this.tick);
    this.surface.close();
    // Preserve the conversation in normal terminal scrollback.
    for (const entry of this.entries) {
      if (entry.role !== "Commands")
        process.stderr.write("\n" + entry.role + "\n" + entry.text + "\n");
    }
  }
  private draw() {
    if (this.closed) return;
    const { columns, rows } = process.stderr;
    if (columns < 26 || rows < 9) {
      this.surface.draw([p(" Enlarge terminal", "gold")]);
      return;
    }
    const w = Math.min(108, columns - 4);
    const pad = p(" ".repeat(Math.floor((columns - w) / 2)));
    const lines: string[] = [];
    const row = (s = "") => lines.push(pad + s);
    const tight = rows < 16;
    const center = (s: string) =>
      row(
        p(" ".repeat(Math.max(0, Math.floor((w - plain(s).length) / 2)))) + s,
      );
    const status = this.started
      ? this.writing
        ? "Streaming"
        : "Waiting"
      : "Ready";
    const badge = p(
      " ● " + status + " ",
      this.started ? "gold" : "mint",
      "panel",
      true,
    );
    if (!tight) row();
    row(
      mark() +
        p(
          fit(
            w > 43 ? "   /   " + this.folder : "",
            w - 11 - plain(badge).length,
          ),
          "muted",
        ) +
        badge,
    );
    row(p("─".repeat(w), "edge"));
    const feet = tight ? 4 : 6;
    const available = rows - lines.length - feet;
    if (!this.entries.length) {
      const logo = w >= 46 && available >= 10;
      const blanks = Math.max(0, Math.floor((available - (logo ? 9 : 3)) / 2));
      for (let i = 0; i < blanks; i++) row();
      if (logo) {
        brand.forEach((s, i) =>
          center(p(s, i < 2 ? "gold" : "coral", "ink", true)),
        );
        row();
      }
      center(
        p(fit(this.model, Math.min(w, this.model.length)), "text", "ink", true),
      );
      if (available >= 4)
        center(
          p(
            fit(
              (this.resumed ? "Resumed  ·  " : "Local session  ·  ") +
                this.session,
              Math.min(w, (this.resumed ? 12 : 18) + this.session.length),
            ),
            "muted",
          ),
        );
    } else {
      const body: string[] = [];
      for (
        let i = this.entries.length - 1;
        i >= 0 && body.length <= available + this.scroll;
        i--
      ) {
        const block = messageLines(this.entries[i]!, w);
        body.unshift(...block.slice(-(available + this.scroll + 1)));
      }
      this.scroll = Math.min(this.scroll, Math.max(0, body.length - available));
      const end = body.length - this.scroll;
      body.slice(Math.max(0, end - available), end).forEach(row);
    }
    while (lines.length < rows - feet) row();
    const elapsed = Date.now() - this.started;
    const spin = "◐◓◑◒"[Math.floor(elapsed / 160) % 4];
    const info = this.scroll
      ? "↑  Scrollback   ·   PgDn to return"
      : this.started
        ? spin +
          "  " +
          (this.writing ? "Responding" : "Waiting for response") +
          "   " +
          Math.floor(elapsed / 1000) +
          "s"
        : this.entries.length
          ? this.model
          : "";
    row(p(fit("  " + info, w), this.started ? "gold" : "muted"));
    if (!tight)
      row(p("▎", "gold", "panel") + p(" ".repeat(w - 1), "text", "panel"));
    const draft = this.line.line || "";
    const cursor = this.line.cursor || 0;
    const width = w - 7;
    const before = clip(clean(draft.slice(0, cursor)), width, true);
    const after = clean(draft.slice(cursor));
    const caret = graphemes(after)[0] || " ";
    const placeholder = this.started ? "Draft the next message…" : "Ask Alloy…";
    row(
      p("▎ ›  ", "gold", "panel", true) +
        p(before, "text", "panel") +
        p(caret, "ink", "gold") +
        p(
          fit(
            draft ? after.slice(caret.length) : " " + placeholder,
            w - 5 - cells(before) - cells(caret),
          ),
          draft ? "text" : "muted",
          "panel",
        ),
    );
    if (!tight)
      row(p("▎", "gold", "panel") + p(" ".repeat(w - 1), "text", "panel"));
    row();
    const hints =
      w > 64
        ? key("Enter", "Send") +
          key("↑↓", "History") +
          key("/help", "Commands") +
          key("Ctrl C", "Exit")
        : p(fit(" ↵ Send   /help   ^C Exit", w), "muted");
    const room = w - plain(hints).length;
    row(
      hints +
        (room > this.session.length + 3
          ? p(this.session.padStart(room), "muted")
          : ""),
    );
    this.surface.draw(lines);
  }
}
