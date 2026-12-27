import { useNarrow } from "../../components/ui";
import type { ReactNode } from "react";
import { Rich } from "../../components/ui";

/** A paragraph of lesson text with $math$, **bold**, *italic* and `code`. */
export const P = ({ t, last }: { t: string; last?: boolean }) => (
  <p style={last ? { marginBottom: 0 } : undefined}><Rich text={t} /></p>
);

export const Pill = ({ on, children, onClick }: { on: boolean; children: ReactNode; onClick: () => void }) => (
  <button className={"pill" + (on ? " rv-active" : "")} onClick={onClick}>{children}</button>
);

/** Labelled slider. `label` may contain $math$. */
export function Range({
  label, value, min, max, step = 1, onChange, show,
}: { label: string; value: number; min: number; max: number; step?: number; onChange: (v: number) => void; show?: string }) {
  return (
    <label className="grow" dir="ltr" style={{ display: "block", minWidth: 180 }}>
      <span className="small muted"><Rich text={label} /> = <b>{show ?? value}</b></span>
      <input type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(+e.target.value)} />
    </label>
  );
}

export const Small = ({ t }: { t: string }) => <p className="small muted" style={{ marginBottom: 0 }}><Rich text={t} /></p>;

/** Deterministic hash used to seed illustrative numbers. */
export const hashStr = (s: string) => {
  let h = 2166136261;
  for (const c of s) { h ^= c.charCodeAt(0); h = Math.imul(h, 16777619); }
  return h >>> 0;
};

export const SENT = ["A", "cute", "teddy bear", "is", "reading", "."];

export const fmtSI = (x: number) => {
  const u = ["", "K", "M", "B", "T", "P"];
  let i = 0, v = x;
  while (v >= 1000 && i < u.length - 1) { v /= 1000; i++; }
  return (v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(1) : v.toFixed(2)) + u[i];
};
export const sci = (x: number) => {
  const e = Math.floor(Math.log10(x));
  return `${(x / Math.pow(10, e)).toFixed(1)}\\times10^{${e}}`;
};

/** Boolean grid as a small SVG heatmap (filled = allowed). */
export function MaskGrid({ m, cell = 18, labels, colLabels, hi }: { m: boolean[][]; cell?: number; labels?: string[]; colLabels?: string[]; hi?: number }) {
  const cl = colLabels ?? labels;
  const narrow = useNarrow();
  if (narrow) cell = Math.min(cell, Math.floor(270 / m[0].length));
  const n = m.length, maxLen = Math.max(0, ...(cl ?? []).map((x) => x.length));
  const rowLen = Math.max(0, ...(labels ?? []).map((x) => x.length));
  const lx = labels ? Math.max(24, rowLen * 7.5 + 12) : 0;
  const rot = !!cl && maxLen * 7 > cell;
  const ly = cl ? (rot ? 14 + maxLen * 6 : 22) : 0;
  const rpad = rot ? maxLen * 5 : 2;
  return (
    <svg role="img" aria-label={`Attention mask, ${n} rows by ${m[0].length} columns: a filled cell means the row token may read the column token`} className="sq" viewBox={`0 0 ${lx + m[0].length * cell + rpad} ${ly + n * cell + 2}`} width="100%" style={{ direction: "ltr" }}>
      {cl?.map((c, j) => rot
        ? <text key={"c" + j} x={lx + j * cell + cell / 2} y={ly - 5} textAnchor="start" fontSize="12" fill="var(--muted)" transform={`rotate(-50 ${lx + j * cell + cell / 2} ${ly - 5})`}>{c}</text>
        : <text key={"c" + j} x={lx + j * cell + cell / 2} y={14} textAnchor="middle" fontSize="12" fill="var(--muted)">{c}</text>)}
      {labels?.map((r, i) => <text key={"r" + i} x={lx - 5} y={ly + i * cell + cell / 2 + 4} textAnchor="end" fontSize="12" fill="var(--muted)">{r}</text>)}
      {m.map((row, i) => row.map((v, j) => (
        <rect key={i + "-" + j} x={lx + j * cell + 1} y={ly + i * cell + 1} width={cell - 2} height={cell - 2} rx={2}
          fill={v ? (hi === i ? "var(--accent2)" : "var(--accent)") : "var(--panel)"} stroke="var(--axis)" strokeWidth={0.6} opacity={v ? 0.9 : 1} />
      )))}
    </svg>
  );
}
