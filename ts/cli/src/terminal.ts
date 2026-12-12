import { Conversation } from "./conversation.js";
import type { Interface } from "node:readline";
import { Writable } from "node:stream";
import { escapeTerminalControls } from "./render.js";

/** Keep child output off the interactive terminal, including late telemetry.
 * Retain a bounded diagnostic tail for startup and unexpected exit failures. */
export class LaunchDisplay {
  private tail = "";
  readonly diagnostics = new Writable({
    write: (chunk, _encoding, done) => {
      this.tail = (this.tail + chunk.toString()).slice(-8192);
      done();
    },
  });

  constructor(private readonly screen: Writable = process.stderr) {}

  readonly log = (message: string): void => {
    if (message.startsWith("Already running:")) return;
    if (message.startsWith("Starting "))
      this.screen.write("  Starting Alloy…\n");
    else if (message.startsWith("Building "))
      this.screen.write("  Building Alloy… This may take several minutes.\n");
    else {
      const tail = this.tail.trim();
      if (tail && !message.includes(tail))
        this.screen.write(escapeTerminalControls(tail) + "\n");
      this.screen.write(escapeTerminalControls(message) + "\n");
    }
  };
}

export function accent(text: string): string {
  return process.env.NO_COLOR !== undefined || process.env.TERM === "dumb"
    ? text
    : `\x1b[1;36m${text}\x1b[0m`;
}

/** A single transient line. Never wrap a progress update into scrollback. */
export class StatusLine {
  private visible = false;
  constructor(private readonly screen: Writable & { columns?: number }) {}
  show(text: string): void {
    const width = this.screen.columns || 80;
    if (process.env.TERM === "dumb") {
      if (!this.visible) this.screen.write(text + "\n");
    } else {
      this.screen.write(
        "\r\x1b[2K" + accent(text.slice(0, Math.max(0, width - 1))),
      );
    }
    this.visible = true;
  }
  clear(): void {
    if (this.visible && process.env.TERM !== "dumb")
      this.screen.write("\r\x1b[2K");
    this.visible = false;
  }
}

/** Readline continues editing drafts during generation. Only echo at a prompt. */
export class EditorOutput extends Writable {
  muted = false;
  viewport = false;
  constructor(private readonly screen: Writable & { columns?: number }) {
    super();
  }
  get columns(): number {
    return this.muted ? Infinity : this.screen.columns || 80;
  }
  override _write(chunk: Buffer, _: BufferEncoding, done: () => void): void {
    if (!this.muted && !this.viewport) this.screen.write(chunk);
    done();
  }
}

export class ChatDisplay {
  readonly editor: EditorOutput;
  viewport: Conversation | undefined;
  private readonly status: StatusLine;
  private timer?: NodeJS.Timeout;
  private answering = false;
  readonly prompt = accent("  You  › ");
  constructor(private readonly screen: Writable & { columns?: number }) {
    this.editor = new EditorOutput(screen);
    this.status = new StatusLine(screen);
  }
  readonly resize = (): void => {
    if (!this.editor.muted) this.editor.emit("resize");
  };
  open(
    profile: string,
    session: string,
    resumed: boolean,
    line?: Interface,
  ): void {
    if (
      line &&
      this.screen === process.stderr &&
      process.env.TERM !== "dumb" &&
      process.stderr.columns &&
      process.stderr.rows
    ) {
      this.editor.viewport = true;
      this.viewport = new Conversation(
        line,
        escapeTerminalControls(profile),
        escapeTerminalControls(session),
        resumed,
      );
      return;
    }
    const rule = "─".repeat(Math.min(64, (this.screen.columns || 80) - 1));
    this.screen.write(
      `\n  ${accent("◆ ALLOY")}    ${escapeTerminalControls(profile)}    ${resumed ? "Resumed " : ""}${escapeTerminalControls(session)}\n`,
    );
    this.screen.write(
      `  Enter send   ·   Ctrl+C exit   ·   /help commands\n${rule}\n`,
    );
    this.screen.on("resize", this.resize);
  }
  begin(content: string): void {
    if (this.viewport) {
      this.viewport.begin(content);
      return;
    }
    this.editor.muted = true;
    this.answering = false;
    const start = Date.now();
    const update = (): void =>
      this.status.show(
        `  ◆ Alloy   Waiting · ${Math.floor((Date.now() - start) / 1000)}s`,
      );
    update();
    this.timer = setInterval(update, 1000);
    this.timer.unref();
  }
  stop(): void {
    clearInterval(this.timer);
    this.status.clear();
  }
  answer(): void {
    this.stop();
    if (!this.answering) this.screen.write("\n" + accent("  ◆ Alloy") + "\n");
    this.answering = true;
  }
  leaveViewport(): void {
    this.viewport?.close();
    this.viewport = undefined;
    this.editor.viewport = false;
  }
  interrupt(): void {
    this.leaveViewport();
    this.stop();
    if (this.answering) this.screen.write("\n");
    this.answering = false;
  }
  close(): void {
    this.leaveViewport();
    this.stop();
    this.screen.off("resize", this.resize);
    this.screen.write("\n");
  }
}
