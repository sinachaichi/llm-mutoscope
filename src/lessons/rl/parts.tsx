import type { ReactNode } from "react";

/** A token or label drawn as a rounded chip. Chips wrap, so they can never overlap. */
export const Chip = ({ children, tone, dim }: { children: ReactNode; tone?: "a" | "b" | "c"; dim?: boolean }) => {
  const c = tone === "b" ? "var(--accent2)" : tone === "c" ? "var(--accent3)" : tone === "a" ? "var(--accent)" : "var(--axis)";
  return (
    <span style={{ display: "inline-block", border: `1.5px solid ${c}`, background: `color-mix(in srgb, ${c} ${tone ? 18 : 0}%, var(--panel))`, borderRadius: 8, padding: "4px 10px", opacity: dim ? 0.3 : 1, transition: "all .3s" }}>
      {children}
    </span>
  );
};

export const Flow = ({ children }: { children: ReactNode }) => (
  <div dir="ltr" style={{ display: "flex", flexWrap: "wrap", gap: 8, alignItems: "center", justifyContent: "center", margin: "8px 0" }}>{children}</div>
);

export const Stack = ({ children }: { children: ReactNode }) => (
  <div dir="ltr" style={{ display: "flex", flexDirection: "column", gap: 16, width: "100%", alignItems: "center", padding: "8px 4px" }}>{children}</div>
);

/** One labelled horizontal bar, value in 0..1 of the track. */
export const Bar = ({ label, frac, text, tone = "var(--accent)", w = 170 }: { label: ReactNode; frac: number; text: string; tone?: string; w?: number }) => (
  <div dir="ltr" style={{ display: "flex", alignItems: "center", gap: 8, margin: "5px 0", width: "100%" }}>
    <span className="small" style={{ flex: `0 1 ${w}px`, minWidth: 0 }}>{label}</span>
    <div style={{ flex: 1, minWidth: 60, height: 16, background: "var(--bg)", borderRadius: 4, border: "1px solid var(--line)" }}>
      <div style={{ width: `${Math.max(0, Math.min(1, frac)) * 100}%`, height: "100%", background: tone, borderRadius: 3, transition: "width .3s" }} />
    </div>
    <span className="small muted" style={{ width: 74, flex: "none", textAlign: "right", whiteSpace: "nowrap" }}>{text}</span>
  </div>
);

export const Table = ({ head, rows }: { head: string[]; rows: ReactNode[][] }) => (
  <div style={{ overflowX: "auto" }}>
    <table className="mat" dir="ltr" style={{ width: "100%" }}>
      <thead><tr>{head.map((h, i) => <th key={i}>{h}</th>)}</tr></thead>
      <tbody>{rows.map((r, i) => <tr key={i}>{r.map((c, j) => (j === 0 ? <th key={j} style={{ textAlign: "start" }}>{c}</th> : <td key={j}>{c}</td>))}</tr>)}</tbody>
    </table>
  </div>
);
