import katex from "katex";
import "katex/dist/katex.min.css";
import { useMemo, useState, useSyncExternalStore, type ReactNode, useLayoutEffect, useRef } from "react";
import { ui, useI18n, type L } from "../i18n";

export function Tex({ children, block = false }: { children: string; block?: boolean }) {
  const html = useMemo(
    () => katex.renderToString(children, { displayMode: block, throwOnError: false }),
    [children, block],
  );
  const ref = useRef<HTMLSpanElement>(null);
  // a formula that is a little too wide for its column shrinks to fit; a much wider one then scrolls
  useLayoutEffect(() => {
    const el = ref.current?.querySelector<HTMLElement>(".katex-display");
    if (!el) return;
    const fit = () => {
      el.style.fontSize = "";
      const room = el.clientWidth / el.scrollWidth;
      if (room < 1) el.style.fontSize = parseFloat(getComputedStyle(el).fontSize) * Math.max(0.8, room) + "px";
    };
    fit();
    document.fonts?.ready.then(fit);
    const ro = new ResizeObserver(fit);
    ro.observe(ref.current!);
    return () => ro.disconnect();
  }, [html]);
  return <span ref={ref} className={block ? "tex-block" : "tex"} dir="ltr" dangerouslySetInnerHTML={{ __html: html }} />;
}

/** Short formulas side by side; on a narrow screen they go under each other. */
export function TexRow({ children }: { children: string[] }) {
  return <div className="tex-row" dir="ltr">{children.map((x) => <Tex key={x} block>{x}</Tex>)}</div>;
}


const PHONE = "(max-width: 600px)";
/** True on phone-wide screens, for diagrams that need a different layout there. */
export function useNarrow() {
  return useSyncExternalStore(
    (on) => { const m = matchMedia(PHONE); m.addEventListener("change", on); return () => m.removeEventListener("change", on); },
    () => matchMedia(PHONE).matches,
  );
}

/** Text passthrough (kept so call sites can wrap text that may mix scripts). */
export function Bidi({ text }: { text: string }) {
  return <>{text}</>;
}

/** Renders text with $inline math$ and `code` segments. */
export function Rich({ text }: { text: string }) {
  const parts = text.split(/(\$[^$]+\$|`[^`]+`|\*\*[^*]+\*\*|\*[^*\s][^*]*\*)/g);
  return (
    <>
      {parts.map((p, i) =>
        p.startsWith("$") ? (
          <Tex key={i}>{p.slice(1, -1)}</Tex>
        ) : p.startsWith("**") ? (
          <b key={i}><Bidi text={p.slice(2, -2)} /></b>
        ) : p.startsWith("*") && p.length > 2 ? (
          <i key={i}><Bidi text={p.slice(1, -1)} /></i>
        ) : p.startsWith("`") ? (
          <code key={i} dir="ltr">{p.slice(1, -1)}</code>
        ) : (
          <span key={i}><Bidi text={p} /></span>
        ),
      )}
    </>
  );
}

export interface WalkStep {
  text: L;
}

/** Step-by-step walkthrough: the diagram is a pure function of the step index. */
export function Walkthrough({
  steps,
  render,
}: {
  steps: WalkStep[];
  render: (i: number) => ReactNode;
}) {
  const { t } = useI18n();
  const [i, setI] = useState(0);
  return (
    <section className="walk card">
      <div className="walk-viz">{render(i)}</div>
      <div className="walk-text" aria-live="polite">
        <div className="walk-count">
          {t(ui.step)} {i + 1} / {steps.length}
        </div>
        <p>
          <Rich text={t(steps[i].text)} />
        </p>
      </div>
      <div className="walk-nav">
        <button className="btn" disabled={i === 0} onClick={() => setI(i - 1)}>
          {t(ui.prev)}
        </button>
        <div className="dots">
          {steps.map((_, k) => (
            <button key={k} className={"dot" + (k === i ? " on" : "")} aria-label={`${t(ui.step)} ${k + 1}`} onClick={() => setI(k)} />
          ))}
        </div>
        <button className="btn primary" disabled={i === steps.length - 1} onClick={() => setI(i + 1)}>
          {t(ui.next)}
        </button>
      </div>
    </section>
  );
}

export function Card({ title, children, note }: { title?: L; children: ReactNode; note?: L }) {
  const { t } = useI18n();
  return (
    <section className="card">
      {title && <h3><Rich text={t(title)} /></h3>}
      {children}
      {note && <p className="muted small"><Rich text={t(note)} /></p>}
    </section>
  );
}

/** Isometric cube drawn with three polygons. x,y are the screen position of the top vertex. */
export function IsoBox({
  x, y, w = 60, h = 24, d = 60, color = "var(--accent)", label, labelColor = "var(--ink)",
}: {
  x: number; y: number; w?: number; h?: number; d?: number; color?: string; label?: string; labelColor?: string;
}) {
  const c = 0.866; // cos 30
  const s = 0.5;
  const top = [[x, y], [x + w * c, y + w * s], [x + w * c - d * c, y + w * s + d * s], [x - d * c, y + d * s]];
  const left = [[x - d * c, y + d * s], [x + w * c - d * c, y + w * s + d * s], [x + w * c - d * c, y + w * s + d * s + h], [x - d * c, y + d * s + h]];
  const right = [[x + w * c, y + w * s], [x + w * c - d * c, y + w * s + d * s], [x + w * c - d * c, y + w * s + d * s + h], [x + w * c, y + w * s + h]];
  const pts = (a: number[][]) => a.map((p) => p.join(",")).join(" ");
  const cx = x + (w * c - d * c) / 2; // centre of the top face
  return (
    <g className="iso">
      <polygon points={pts(left)} fill={color} style={{ filter: "brightness(0.82)" }} />
      <polygon points={pts(right)} fill={color} style={{ filter: "brightness(0.68)" }} />
      <polygon points={pts(top)} fill={color} />
      {label && (
        <text x={cx} y={y + (w * s + d * s) / 2 + 4} textAnchor="middle" fontSize="12" fill={labelColor} fontWeight={600}>
          {label}
        </text>
      )}
    </g>
  );
}

export const l = (en: string): L => ({ en });

/** Numeric matrix with optional row/column labels and a heat background (values assumed in 0..1 when heat is set). */
export function MatrixTable({
  m, rows, cols, heat = false, digits = 2, caption,
}: {
  m: number[][]; rows?: string[]; cols?: string[]; heat?: boolean; digits?: number; caption?: string;
}) {
  return (
    <div style={{ overflowX: "auto" }}>
      {caption && <div className="small muted" dir="ltr"><Rich text={caption} /></div>}
      <table className="mat">
        {cols && (
          <thead>
            <tr>
              {rows && <th />}
              {cols.map((c, j) => <th key={j}>{c}</th>)}
            </tr>
          </thead>
        )}
        <tbody>
          {m.map((r, i) => (
            <tr key={i}>
              {rows && <th>{rows[i]}</th>}
              {r.map((v, j) => (
                <td key={j} style={heat ? { background: `color-mix(in srgb, var(--accent) ${Math.round(Math.max(0, Math.min(1, v)) * 70)}%, transparent)` } : undefined}>
                  {v === -Infinity ? "-inf" : v.toFixed(digits)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** Horizontal-axis bar chart. With `log`, bar height follows log10(value) between `min` and `max` (for gradient norms). */
export function BarChart({
  values, labels, height: h0 = 150, log = false, min = 1e-12, max = 1e2, highlight, color = "var(--accent)", unit,
}: {
  values: number[]; labels?: string[]; height?: number; log?: boolean; min?: number; max?: number; highlight?: number; color?: string; unit?: string;
}) {
  const height = Math.max(h0, 140);
  const narrow = useNarrow();
  const w = values.length <= 6 ? 320 : narrow ? 330 : Math.max(520, values.length * 22);
  const maxLab = Math.max(0, ...(labels ?? []).map((x) => x.length));
  const rot = !!labels && values.length <= 24 && maxLab * 6.2 > (w - 20) / values.length;
  const lp = rot ? Math.min(60, maxLab * 4) : 0;
  const top = 14, bottom = rot ? 22 + maxLab * 4.6 : 22;
  const scale = (v: number) => {
    if (log) {
      const lo = Math.log10(min), hi = Math.log10(max);
      return Math.max(0, Math.min(1, (Math.log10(Math.max(v, min)) - lo) / (hi - lo)));
    }
    return Math.max(0, Math.min(1, v / (max || 1)));
  };
  const bw = (w - 20) / values.length;
  // a log chart is unreadable without its scale: label every third power of ten
  const ticks: number[] = [];
  if (log) for (let e = Math.ceil(Math.log10(min)); e <= Math.log10(max); e += 3) ticks.push(e);
  const axis = log ? 40 : 0;
  return (
    <svg role="img" aria-label={labels && values.length <= 12 ? "Bar chart: " + values.map((v, i) => `${labels[i]} ${+v.toPrecision(2)}`).join(", ") : `Bar chart of ${values.length} values`} viewBox={`${-lp - axis} 0 ${w + lp + axis} ${height + top + bottom}`} width="100%" style={{ maxWidth: (w + lp + axis) * 1.15, direction: "ltr" }}>
      {ticks.map((e) => {
        const y = top + height - scale(Math.pow(10, e)) * height;
        return (
          <g key={e}>
            <line x1={10} x2={w - 10} y1={y} y2={y} stroke="var(--axis)" opacity={0.4} />
            <text x={6 - lp} y={y + 4} textAnchor="end" fontSize="12" fill="var(--muted)">10<tspan dy={-5} fontSize="9">{e}</tspan></text>
          </g>
        );
      })}
      <line x1={10} x2={w - 10} y1={top + height} y2={top + height} stroke="var(--axis)" />
      {values.map((v, i) => {
        const hh = scale(v) * height;
        return (
          <g key={i}>
            <rect x={10 + i * bw + 1} y={top + height - hh} width={Math.max(1, bw - 2)} height={hh} rx={2} fill={i === highlight ? "var(--accent2)" : color} opacity={0.9}>
              <title>{(labels?.[i] ?? String(i)) + ": " + (v >= 1e-3 && v < 1e4 ? v.toPrecision(3) : v.toExponential(1)) + (unit ?? "")}</title>
            </rect>
            {labels && values.length <= 24 && (
              <text x={10 + i * bw + bw / 2} y={top + height + 14} textAnchor={rot ? "end" : "middle"} fontSize="12" fill="var(--muted)" transform={rot ? `rotate(-45 ${10 + i * bw + bw / 2} ${top + height + 14})` : undefined}>{labels[i]}</text>
            )}
          </g>
        );
      })}
    </svg>
  );
}

/** Colour-mapped matrix in SVG. diverging: values in [-1,1], blue-negative / orange-positive; otherwise [0,1]. */
export function Heatmap({
  m, cell = 10, diverging = false, rowLabels, colLabels, w: width, blocked,
}: {
  m: number[][]; cell?: number; diverging?: boolean; rowLabels?: string[]; colLabels?: string[]; w?: number;
  /** cells that take no part (for example masked future positions); drawn grey, not as value 0 */
  blocked?: (i: number, j: number) => boolean;
}) {
  const rows = m.length, cols = m[0].length;
  const cw = width ? width / cols : cell, ch = cell;
  const lx = rowLabels ? Math.max(70, Math.max(...rowLabels.map((x) => x.length)) * 7.5 + 12) : 0, ly = colLabels ? 18 : 0;
  const color = (v: number) =>
    diverging
      ? `color-mix(in srgb, ${v >= 0 ? "var(--accent)" : "var(--accent2)"} ${Math.round(Math.min(1, Math.abs(v)) * 100)}%, var(--panel))`
      : `color-mix(in srgb, var(--accent) ${Math.round(Math.max(0, Math.min(1, v)) * 100)}%, var(--panel))`;
  return (
    <svg role="img" aria-label={`Grid of ${rows} rows by ${cols} columns` + (rowLabels && rows <= 12 ? `, rows: ${rowLabels.join(", ")}` : "")} className={lx + cols * cw > 1.6 * (ly + rows * ch) ? undefined : "sq"} viewBox={`0 0 ${lx + cols * cw} ${ly + rows * ch}`} width="100%" style={{ maxWidth: lx + cols * cw, direction: "ltr" }}>
      {colLabels?.map((c, j) => <text key={j} x={lx + j * cw + cw / 2} y={12} textAnchor="middle" fontSize="12" fill="var(--muted)">{c}</text>)}
      {rowLabels?.map((r, i) => <text key={i} x={lx - 6} y={ly + i * ch + ch / 2 + 4} textAnchor="end" fontSize="12" fill="var(--muted)">{r}</text>)}
      {m.map((row, i) => row.map((v, j) => (
        <rect key={i + "-" + j} x={lx + j * cw} y={ly + i * ch} width={cw} height={ch} fill={blocked?.(i, j) ? "var(--axis)" : color(v)}>
          <title>{blocked?.(i, j) ? "blocked" : v.toFixed(3)}</title>
        </rect>
      )))}
    </svg>
  );
}

/** Simple line plot of one or more series (x = index). */
export function LinePlot({
  series, height: h0 = 140, width: w0 = 520, yMin, yMax, xLabel, yLabel, colors,
}: {
  series: number[][]; height?: number; width?: number; yMin?: number; yMax?: number; xLabel?: string; yLabel?: string; colors?: string[];
}) {
  const narrow = useNarrow();
  const width = narrow ? Math.min(w0, 330) : w0;
  const height = Math.max(h0, 230);
  const all = series.flat();
  const lo = yMin ?? Math.min(...all), hi = yMax ?? Math.max(...all);
  const n = Math.max(...series.map((s) => s.length));
  const X = (i: number) => 36 + (i / Math.max(1, n - 1)) * (width - 46);
  const Y = (v: number) => 22 + (1 - (v - lo) / (hi - lo || 1)) * (height - 42);
  const cols = colors ?? ["var(--accent)", "var(--accent2)", "var(--accent3)"];
  return (
    <>
    <svg role="img" aria-label={"Line chart" + (yLabel ? ` of ${yLabel}` : "") + (xLabel ? `, x axis: ${xLabel}` : "")} viewBox={`0 0 ${width} ${height}`} width="100%" style={{ maxWidth: width, direction: "ltr" }}>
      <line x1={36} x2={width - 10} y1={Y(lo)} y2={Y(lo)} stroke="var(--axis)" />
      <line x1={36} x2={36} y1={22} y2={Y(lo)} stroke="var(--axis)" />
      <text x={32} y={Y(hi) + 4} textAnchor="end" fontSize="12" fill="var(--muted)">{hi.toPrecision(2)}</text>
      <text x={32} y={Y(lo) + 4} textAnchor="end" fontSize="12" fill="var(--muted)">{lo.toPrecision(2)}</text>
      <line x1={36} x2={width - 10} y1={Y((lo + hi) / 2)} y2={Y((lo + hi) / 2)} stroke="var(--axis)" strokeDasharray="3 4" opacity={0.6} />
      <text x={32} y={Y((lo + hi) / 2) + 4} textAnchor="end" fontSize="12" fill="var(--muted)">{((lo + hi) / 2).toPrecision(2)}</text>
      {series.map((s, k) => (
        <polyline key={k} fill="none" stroke={cols[k % cols.length]} strokeWidth={3} points={s.map((v, i) => `${X(i)},${Y(v)}`).join(" ")} />
      ))}
      {yLabel && <text x={4} y={11} fontSize="12" fill="var(--muted)">{yLabel}</text>}
    </svg>
    {xLabel && <div className="small muted" style={{ textAlign: "center" }}>{xLabel}</div>}
    </>
  );
}
