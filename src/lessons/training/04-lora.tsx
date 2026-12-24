import { useMemo, useState } from "react";
import { Card, Heatmap, Rich, Tex } from "../../components/ui";
import { mulberry32 } from "../../lib/nn";
import { frobenius, fullParams, loraParams, lowRank } from "../../lib/train";
import { fmtSI, P, Pill, Range, Small } from "../llms/kit";

/* ---------- parameter count ---------- */
const DIMS = [1024, 4096, 8192];
function Count() {
  const [d, setD] = useState(4096);
  const [r, setR] = useState(16);
  const full = fullParams(d, d), lora = loraParams(d, d, r);
  const s = 120 + 30 * Math.log2(d / 1024); // side of the square, grows with d
  const t = Math.max(5, (r / d) * s * 10);
  const box = (x: number, w: number, h: number, fill: string, label: string) => (
    <g>
      <rect x={x} y={110 - h / 2} width={w} height={h} rx={3} fill={fill} stroke="var(--axis)" />
      <text x={x + w / 2} y={110 + h / 2 + 16} textAnchor="middle" fontSize="12" fill="var(--muted)">{label}</text>
    </g>
  );
  return (
    <Card title={{ en: "Try it: a big update built from two thin matrices" }} note={{ en: "One weight matrix of a layer. The thickness of B and A is drawn larger than scale so it can be seen." }}>
      <P t="The pretrained model already knows a lot; tuning only nudges it. **LoRA** (low-rank adaptation) freezes the original weights $W_0$ and learns only a correction written as the product of two thin matrices of **rank** $r$:" />
      <Tex block>{"W=\\underbrace{W_0}_{\\text{frozen}}+\\underbrace{B\\,A}_{\\text{trained}},\\qquad B\\in\\mathbb{R}^{d\\times r},\\;A\\in\\mathbb{R}^{r\\times d}"}</Tex>
      <svg viewBox="0 0 600 240" width="100%" style={{ direction: "ltr" }}>
        {box(20, s, s, "var(--panel)", "W₀ (d × d), frozen")}
        <text x={232} y={115} textAnchor="middle" fontSize="20" fill="var(--muted)">+</text>
        {box(265, t, s, "var(--accent)", "B (d × r)")}
        <text x={355} y={115} textAnchor="middle" fontSize="18" fill="var(--muted)">×</text>
        {box(385, s, t, "var(--accent)", "A (r × d)")}
      </svg>
      <div className="row">
        <div className="row" style={{ gap: 6 }}>{DIMS.map((x) => <Pill key={x} on={d === x} onClick={() => setD(x)}>d = {x}</Pill>)}</div>
        <Range label="rank $r$" value={r} min={1} max={128} onChange={setR} />
      </div>
      <p style={{ marginBottom: 0 }}><Rich text={`Full update: $d^2$ = **${fmtSI(full)}** numbers. LoRA: $2dr$ = **${fmtSI(lora)}**, which is **${((100 * lora) / full).toFixed(1)}%**.`} /></p>
    </Card>
  );
}

/* ---------- how much does rank capture ---------- */
const N = 12;
function target() {
  const r = mulberry32(11);
  const vec = () => Array.from({ length: N }, () => r() * 2 - 1);
  const parts = [[0.9, vec(), vec()], [0.5, vec(), vec()], [0.25, vec(), vec()]] as [number, number[], number[]][];
  return Array.from({ length: N }, (_, i) => Array.from({ length: N }, (_, j) => parts.reduce((s, [w, u, v]) => s + w * u[i] * v[j], 0) + (r() - 0.5) * 0.12));
}
function Approx() {
  const [r, setR] = useState(1);
  const T = useMemo(target, []);
  const A = useMemo(() => (r === 0 ? T.map((x) => x.map(() => 0)) : lowRank(T, r)), [T, r]);
  const scale = Math.max(...T.flat().map(Math.abs));
  const norm = (m: number[][]) => m.map((x) => x.map((v) => v / scale));
  const err = frobenius(A.map((x, i) => x.map((v, j) => v - T[i][j]))) / frobenius(T);
  return (
    <Card title={{ en: "Try it: how much can a low rank capture?" }} note={{ en: "A made-up 12 × 12 update that is mostly three patterns plus noise (illustrative). The best approximation of each rank is computed exactly." }}>
      <P t="The bet behind LoRA is that the needed change has a **simple structure**: a few patterns explain most of it. When that is true, a small rank is enough." />
      <div className="row" dir="ltr" style={{ justifyContent: "center", alignItems: "flex-start", gap: 24 }}>
        <div><div className="small muted">change the task needs</div><Heatmap m={norm(T)} cell={16} diverging /></div>
        <div><div className="small muted">best B × A of rank {r}</div><Heatmap m={norm(A)} cell={16} diverging /></div>
      </div>
      <Range label="rank $r$" value={r} min={0} max={6} onChange={setR} />
      <Small t={`Share still missing (relative error): ${(err * 100).toFixed(0)}%.`} />
    </Card>
  );
}

/* ---------- swapping adapters ---------- */
const ADAPTERS = ["spam detection", "sentiment", "translation"];
function Swap() {
  const [i, setI] = useState(0);
  const colors = ["var(--accent)", "var(--accent2)", "var(--accent3)"];
  return (
    <Card title={{ en: "Try it: one base model, many small adapters" }}>
      <P t="Because $W_0$ never changes, each task only needs to store its own $B$ and $A$. Switching task means swapping these small matrices." />
      <div className="row" style={{ gap: 6 }}>{ADAPTERS.map((a, k) => <Pill key={a} on={i === k} onClick={() => setI(k)}>{a}</Pill>)}</div>
      <svg viewBox="0 0 520 110" width="100%" style={{ direction: "ltr" }}>
        <rect x={20} y={15} width={220} height={80} rx={8} fill="var(--panel)" stroke="var(--axis)" />
        <text x={130} y={60} textAnchor="middle" fontSize="12" fill="var(--ink)">W₀ (shared, stored once)</text>
        <text x={265} y={60} textAnchor="middle" fontSize="18" fill="var(--muted)">+</text>
        {ADAPTERS.map((a, k) => (
          <g key={a} opacity={i === k ? 1 : 0.25}>
            <rect x={300} y={8 + k * 33} width={190} height={28} rx={6} fill={colors[k]} />
            <text x={395} y={27 + k * 33} textAnchor="middle" fontSize="12" fill="#fff">B, A for {a}</text>
          </g>
        ))}
      </svg>
      <Small t="The first LoRA paper adapted the matrices inside self-attention. The current advice is to include the feed-forward matrices too, where most of the parameters are. Other parameter-efficient methods include prefix tuning and adapters. A single general assistant usually does not use per-task weights: it is one model trained on everything." />
    </Card>
  );
}

export function Lora04() {
  return (
    <>
      <Count />
      <Approx />
      <Swap />
    </>
  );
}
