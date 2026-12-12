import { stripVTControlCharacters } from "node:util";
import { escapeTerminalControls } from "./render.js";

export const palette = {
  ink: "101419",
  panel: "191f27",
  raised: "242e39",
  edge: "384451",
  text: "ebeff5",
  muted: "9aaaba",
  gold: "ffb064",
  coral: "f58060",
  mint: "79dfbd",
  blue: "9bbafa",
};
export type Tone = keyof typeof palette;
export function paint(
  s: string,
  fg: Tone = "text",
  bg: Tone = "ink",
  bold = false,
): string {
  if (process.env.NO_COLOR !== undefined || process.env.TERM === "dumb")
    return s;
  const rgb = (key: Tone) =>
    palette[key]
      .match(/../g)!
      .map((x) => parseInt(x, 16))
      .join(";");
  return (
    "\x1b[" +
    (bold ? "1;" : "") +
    "38;2;" +
    rgb(fg) +
    ";48;2;" +
    rgb(bg) +
    "m" +
    s +
    "\x1b[0m"
  );
}
export function clean(s: string): string {
  return escapeTerminalControls(s).replaceAll("\n", " ");
}
export function fit(s: string, n: number): string {
  const size = Math.max(0, n);
  return s.length <= size
    ? s.padEnd(size)
    : size
      ? s.slice(0, size - 1) + "…"
      : "";
}
export function plain(s: string): string {
  return stripVTControlCharacters(s);
}
export const brand = [
  "    ▄█▄    ██     ██      ▄████▄  ██   ██",
  "   ██ ██   ██     ██     ██    ██  ██ ██ ",
  "  ██▄▄▄██  ██     ██     ██    ██   ███  ",
  " ██     ██ ██████ ██████  ▀████▀    ███  ",
];
export const mark = () =>
  paint(" ◢◤", "coral") +
  paint("◢◤ ", "gold") +
  paint("ALLOY", "text", "ink", true);
export const key = (k: string, action: string) =>
  paint(" " + k + " ", "text", "raised", true) +
  paint(" " + action + "  ", "muted");
export function meter(fraction: number, width: number): string {
  const n = Math.round(Math.max(0, Math.min(1, fraction)) * width);
  return (
    paint("━".repeat(n), fraction > 1 ? "coral" : "mint", "panel") +
    paint("─".repeat(width - n), "edge", "panel")
  );
}
// Redraw only changed rows. Never let a full-width last row trigger scrolling.
export class Surface {
  private previous: string[] = [];
  constructor(readonly screen: NodeJS.WriteStream) {}
  open(): void {
    this.previous = [];
    this.screen.write("\x1b[?1049h\x1b[?25l\x1b[2J");
  }
  close(): void {
    this.screen.write("\x1b[0m\x1b[?25h\x1b[?1049l");
  }
  draw(lines: string[]): void {
    const { columns = 80, rows = 24 } = this.screen;
    const visible = lines.slice(0, rows);
    let out = "";
    for (let i = 0; i < rows; i++) {
      const line = visible[i] ?? "";
      if (this.previous[i] === line) continue;
      const n = plain(line).length;
      out +=
        "\x1b[" +
        (i + 1) +
        ";1H" +
        (n > columns
          ? paint(fit(plain(line), columns))
          : line + paint(" ".repeat(columns - n)));
    }
    this.previous = Array.from({ length: rows }, (_, i) => visible[i] ?? "");
    if (out) this.screen.write(out);
  }
  invalidate(): void {
    this.previous = [];
  }
}
