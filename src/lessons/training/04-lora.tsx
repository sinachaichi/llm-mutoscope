import { useMemo, useState } from "react";
import { Card, Heatmap, Tex, TexRow } from "../../components/ui";
import { mulberry32 } from "../../lib/nn";
import { frobenius, fullParams, loraParams, lowRank } from "../../lib/train";
import { fmtSI, P, Range, Small } from "../llms/kit";
import { Chip, Flow, Stack } from "../rl/parts";

/* ---------- parameter count ---------- */
function Count() {
  const d = 4096;
  const box = (x: number, w: number, h: number, fill: string, label: string) => (
    <g>
      <rect x={x} y={70 - h / 2} width={w} height={h} rx={3} fill={fill} stroke="var(--axis)" />
      <text x={x + w / 2} y={142} textAnchor="middle" fontSize="12" fill="var(--muted)">{label}</text>
    </g>
  );
  return (
    <Card title={{ en: "A big update built from two thin matrices" }} note={{ en: "One square weight matrix with d = 4096. The thickness of B and A is drawn larger than scale so it can be seen." }}>
      <P t="The pretrained model already knows a lot; tuning only nudges it. **LoRA** (low-rank adaptation) freezes the original weights $W_0$ and learns only a correction written as the product of two thin matrices of **rank** $r$:" />
      <TexRow>{["W=\\underbrace{W_0}_{\\text{frozen}}+\\underbrace{B\\,A}_{\\text{trained}}", "B\\in\\mathbb{R}^{d\\times r},\\;A\\in\\mathbb{R}^{r\\times d}"]}</TexRow>
      <svg role="img" aria-label="A large square matrix, plus a tall thin matrix times a wide thin matrix" viewBox="0 0 330 150" width="100%" style={{ direction: "ltr" }}>
        {box(8, 110, 110, "var(--panel)", "W₀ (d × d)")}
        <text x={134} y={76} textAnchor="middle" fontSize="20" fill="var(--muted)">+</text>
        {box(160, 16, 110, "var(--accent)", "B (d × r)")}
        <text x={193} y={76} textAnchor="middle" fontSize="18" fill="var(--muted)">×</text>
        {box(212, 110, 16, "var(--accent)", "A (r × d)")}
      </svg>
      <table className="mat" dir="ltr" style={{ width: "100%" }}>
        <thead><tr><th>rank <Tex>r</Tex></th><th>full update <Tex>{"d^2"}</Tex></th><th>LoRA <Tex>{"2dr"}</Tex></th><th>share</th></tr></thead>
        <tbody>
          {[8, 16, 64].map((r) => <tr key={r}><td>{r}</td><td>{fmtSI(fullParams(d, d))}</td><td>{fmtSI(loraParams(d, d, r))}</td><td><b>{((100 * loraParams(d, d, r)) / fullParams(d, d)).toFixed(1)}%</b></td></tr>)}
        </tbody>
      </table>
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
  return (
    <Card title={{ en: "One base model, many small adapters" }}>
      <P t="Because $W_0$ never changes, each task only needs to store its own $B$ and $A$. Switching task means swapping these small matrices." />
      <Stack>
        <Flow><Chip>W₀: shared, stored once</Chip></Flow>
        <div className="small muted">+ one of</div>
        <Flow>{ADAPTERS.map((a, k) => <Chip key={a} tone={(["a", "b", "c"] as const)[k]}>B, A for {a}</Chip>)}</Flow>
      </Stack>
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
