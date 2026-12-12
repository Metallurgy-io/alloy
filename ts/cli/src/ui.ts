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
const segments = new Intl.Segmenter(undefined, { granularity: "grapheme" });
export function graphemes(value: string): string[] {
  return /^[ -~]*$/.test(value)
    ? value.split("")
    : Array.from(segments.segment(value), (s) => s.segment);
}
function span(cluster: string): number {
  if (/^[\p{Mark}\p{Cf}]+$/u.test(cluster)) return 0;
  return /[\p{Emoji_Presentation}\uFE0F\u1100-\u115f\u2329\u232a\u2e80-\ua4cf\uac00-\ud7a3\uf900-\ufaff\ufe10-\ufe19\ufe30-\ufe6f\uff01-\uff60\uffe0-\uffe6\u{20000}-\u{3fffd}]/u.test(
    cluster,
  )
    ? 2
    : 1;
}
export function cells(value: string): number {
  if (/^[ -~]*$/.test(value)) return value.length;
  return graphemes(value).reduce((n, g) => n + span(g), 0);
}
export function clip(value: string, n: number, tail = false): string {
  const units = graphemes(value);
  if (tail) units.reverse();
  let used = 0,
    count = 0;
  for (const g of units) {
    used += span(g);
    if (used > n) break;
    count++;
  }
  const result = units.slice(0, count);
  return (tail ? result.reverse() : result).join("");
}
export function fit(s: string, n: number): string {
  if (n <= 0) return "";
  const value = cells(s) <= n ? s : clip(s, n - 1) + "…";
  return value + " ".repeat(n - cells(value));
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
      const n = cells(plain(line));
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
