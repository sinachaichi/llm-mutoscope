import { useMemo, useState } from "react";
import { Card, Tex } from "../../components/ui";
import { bestNForBudget, chinchillaOptimal, lossAtBudget, TOY_LM, trainFlops } from "../../lib/llm";
import { P, Pill, Range, Small, fmtSI } from "./kit";
import { Rich } from "../../components/ui";

/* ---------- what a language model is ---------- */
function LanguageModel() {
  const sent = ["[BOS]", "the", "teddy", "bear", "is", "reading", ".", "[EOS]"];
  const [upto, setUpto] = useState(7);
  const rows = sent.slice(1).map((w, i) => {
    const p = TOY_LM[sent[i]].find((x) => x[0] === w)![1];
    return { w, ctx: sent[i], p };
  });
  const prod = rows.slice(0, upto).reduce((s, r) => s * r.p, 1);
  return (
    <Card title={{ en: "Try it: a probability for a whole sentence" }} note={{ en: "Next-token probabilities come from a tiny hand-made model (illustrative). The multiplication is exact." }}>
      <Range label="tokens counted" value={upto} min={1} max={rows.length} onChange={setUpto} />
      <div style={{ overflowX: "auto", marginTop: 8 }}>
        <table className="mat" dir="ltr" style={{ width: "100%" }}>
          <thead><tr><th style={{ textAlign: "start" }}>token</th><th style={{ textAlign: "start" }}>after</th><th>probability</th></tr></thead>
          <tbody>
            {rows.map((r, i) => (
              <tr key={i} style={{ opacity: i < upto ? 1 : 0.3 }}><td style={{ textAlign: "start" }}>{r.w}</td><td style={{ textAlign: "start" }}>{r.ctx}</td><td>{r.p.toFixed(2)}</td></tr>
            ))}
          </tbody>
        </table>
      </div>
      <p style={{ marginTop: 10, marginBottom: 0 }}><Rich text={`Probability of the first ${upto} token${upto > 1 ? "s" : ""}: $${rows.slice(0, upto).map((r) => r.p.toFixed(2)).join("\\times")}=${prod.toFixed(3)}$`} /></p>
    </Card>
  );
}

/* ---------- power laws ---------- */
const KAPLAN = { N: { c: 8.8e13, a: 0.076 }, D: { c: 5.4e13, a: 0.095 } };
function PowerLaw() {
  const [k, setK] = useState<"N" | "D">("N");
  const { c, a } = KAPLAN[k];
  const lo = k === "N" ? 6 : 7, hi = k === "N" ? 11 : 12;
  const pts = Array.from({ length: 51 }, (_, i) => { const x = lo + ((hi - lo) * i) / 50; return [x, Math.log10(Math.pow(c / Math.pow(10, x), a))] as const; });
  const w = 520, h = 200, px = 46, py = 14;
  const ys = pts.map((p) => p[1]), y0 = Math.min(...ys) - 0.02, y1 = Math.max(...ys) + 0.02;
  const X = (x: number) => px + ((x - lo) / (hi - lo)) * (w - px - 10), Y = (y: number) => py + (1 - (y - y0) / (y1 - y0)) * (h - py - 28);
  const factor = Math.pow(10, -a);
  return (
    <Card title={{ en: "Try it: more is predictably better" }} note={{ en: "Fits from Kaplan et al. (2020) for a decoder-only Transformer, with the loss measured in nats. The point is the straight line on log-log axes, not the exact values." }}>
      <div className="row" style={{ gap: 8, marginBottom: 8 }}>
        <Pill on={k === "N"} onClick={() => setK("N")}>more parameters</Pill>
        <Pill on={k === "D"} onClick={() => setK("D")}>more training tokens</Pill>
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} width="100%" style={{ maxWidth: w, direction: "ltr" }}>
        <line x1={px} x2={w - 10} y1={Y(y0)} y2={Y(y0)} stroke="var(--axis)" /><line x1={px} x2={px} y1={py} y2={Y(y0)} stroke="var(--axis)" />
        <polyline fill="none" stroke="var(--accent)" strokeWidth={2.5} points={pts.map((p) => `${X(p[0])},${Y(p[1])}`).join(" ")} />
        {Array.from({ length: hi - lo + 1 }, (_, i) => lo + i).map((x) => <text key={x} x={X(x)} y={h - 12} textAnchor="middle" fontSize="12" fill="var(--muted)">1e{x}</text>)}
        <text x={w / 2} y={h - 1} textAnchor="middle" fontSize="12" fill="var(--muted)">{k === "N" ? "parameters" : "tokens"} (log scale)</text>
        {[y0 + 0.02, y1 - 0.02].map((y, i) => <text key={i} x={px - 4} y={Y(y) + 3} textAnchor="end" fontSize="12" fill="var(--muted)">{Math.pow(10, y).toFixed(2)}</text>)}
        <text x={4} y={10} fontSize="12" fill="var(--muted)">loss (log)</text>
      </svg>
      <p style={{ marginBottom: 0 }}><Rich text={`Each time ${k === "N" ? "the parameters" : "the data"} grow ten times, the loss is multiplied by $10^{-${a}}\\approx${factor.toFixed(2)}$, a drop of about ${((1 - factor) * 100).toFixed(0)}%, every time and for as far as the experiments reach.`} /></p>
    </Card>
  );
}

/* ---------- FLOPs vs FLOPS ---------- */
const HW: [string, number][] = [["smartphone", 1e12], ["computer", 1e14], ["supercomputer", 1e18]];
function Hardware() {
  const [e, setE] = useState(25);
  const C = Math.pow(10, e);
  const fmt = (s: number) => (s < 120 ? `${s.toFixed(0)} s` : s < 7200 ? `${(s / 60).toFixed(0)} min` : s < 172800 ? `${(s / 3600).toFixed(0)} hours` : s < 86400 * 730 ? `${(s / 86400).toFixed(0)} days` : `${(s / 86400 / 365).toLocaleString("en-US", { maximumFractionDigits: 0 })} years`);
  return (
    <Card title={{ en: "Two similar words: FLOPs and FLOPS" }} note={{ en: "Ideal time at peak speed. Real training reaches only a fraction of peak and spreads the work over very many machines." }}>
      <P t="**FLOPs** (small s) counts operations: it measures how much work a training run needs. **FLOPS** (capital S, also written FLOP/s) is operations per second: it measures how fast a machine is. Work divided by speed is time." />
      <Range label="training compute $C$ in FLOPs, $10^x$ with $x$" value={e} min={18} max={27} step={0.5} onChange={setE} />
      <div style={{ overflowX: "auto", marginTop: 8 }}>
        <table className="mat" dir="ltr" style={{ width: "100%" }}>
          <thead><tr><th style={{ textAlign: "start" }}>machine</th><th>speed (FLOPS)</th><th>time for 1e{e} FLOPs</th></tr></thead>
          <tbody>{HW.map(([n, f]) => <tr key={n}><td style={{ textAlign: "start" }}>{n}</td><td>1e{Math.log10(f)}</td><td><b>{fmt(C / f)}</b></td></tr>)}</tbody>
        </table>
      </div>
      <Small t="Training a large language model takes on the order of $10^{25}$ FLOPs." />
    </Card>
  );
}

/* ---------- compute budget ---------- */
function Budget() {
  const [e, setE] = useState(23);
  const [off, setOff] = useState(0);
  const C = Math.pow(10, e);
  const rule = chinchillaOptimal(C);
  const best = useMemo(() => bestNForBudget(C), [C]);
  const lo = Math.log10(rule.N) - 1.3, hi = Math.log10(rule.N) + 1.3;
  const Nsel = Math.pow(10, Math.log10(rule.N) + off);
  const pts = useMemo(() => Array.from({ length: 80 }, (_, i) => { const x = lo + ((hi - lo) * i) / 79; return [x, lossAtBudget(C, Math.pow(10, x))] as const; }), [C, lo, hi]);
  const w = 520, h = 210, px = 40, py = 14;
  const y0 = Math.min(...pts.map((p) => p[1])) - 0.02, y1 = Math.min(Math.max(...pts.map((p) => p[1])), y0 + 0.9);
  const X = (x: number) => px + ((x - lo) / (hi - lo)) * (w - px - 10), Y = (y: number) => py + (1 - (Math.min(y, y1) - y0) / (y1 - y0)) * (h - py - 30);
  const Dsel = C / (6 * Nsel);
  return (
    <Card title={{ en: "Try it: spend a fixed budget well" }} note={{ en: "Curve: the parametric loss fit of Hoffmann et al. (2022), with $C=6ND$. Its bottom is flat, so sizes near the optimum lose very little; the paper's headline rule of about 20 tokens per parameter is marked." }}>
      <P t="With a fixed compute budget $C$, a bigger model means fewer training tokens, because $C\approx 6ND$ for $N$ parameters and $D$ tokens. So how should the budget be split? Choose the model size and read the loss it ends up with." />
      <div className="row">
        <Range label="budget $C=10^x$ FLOPs, $x$" value={e} min={20} max={26} step={0.5} onChange={(v) => { setE(v); setOff(0); }} />
        <Range label="model size relative to the 20x rule, in orders of magnitude" value={off} min={-1.2} max={1.2} step={0.05} onChange={setOff} show={(off >= 0 ? "+" : "") + off.toFixed(2)} />
      </div>
      <svg viewBox={`0 0 ${w} ${h}`} width="100%" style={{ maxWidth: w, direction: "ltr", marginTop: 6 }}>
        <line x1={px} x2={w - 10} y1={Y(y0)} y2={Y(y0)} stroke="var(--axis)" />
        <polyline fill="none" stroke="var(--accent)" strokeWidth={2.5} points={pts.map((p) => `${X(p[0])},${Y(p[1])}`).join(" ")} />
        <line x1={X(Math.log10(rule.N))} x2={X(Math.log10(rule.N))} y1={py} y2={Y(y0)} stroke="var(--accent2)" strokeDasharray="4 3" />
        <text x={X(Math.log10(rule.N)) + 4} y={py + 10} fontSize="12" fill="var(--accent2)">20 tokens per parameter</text>
        <circle cx={X(Math.log10(Nsel))} cy={Y(lossAtBudget(C, Nsel))} r={6} fill="var(--accent)" stroke="var(--bg)" strokeWidth={2} />
        <text x={w / 2} y={h - 4} textAnchor="middle" fontSize="12" fill="var(--muted)">model size N (log scale): bigger model, fewer tokens →</text>
        <text x={4} y={10} fontSize="12" fill="var(--muted)">loss</text>
      </svg>
      <div style={{ overflowX: "auto" }}>
        <table className="mat" dir="ltr" style={{ width: "100%" }}>
          <thead><tr><th /><th><Rich text="parameters $N$" /></th><th><Rich text="tokens $D$" /></th><th>tokens per parameter</th><th>loss</th></tr></thead>
          <tbody>
            <tr><th style={{ textAlign: "start" }}>your choice</th><td>{fmtSI(Nsel)}</td><td>{fmtSI(Dsel)}</td><td>{(Dsel / Nsel).toFixed(0)}</td><td><b>{lossAtBudget(C, Nsel).toFixed(3)}</b></td></tr>
            <tr><th style={{ textAlign: "start" }}>20x rule</th><td>{fmtSI(rule.N)}</td><td>{fmtSI(rule.D)}</td><td>20</td><td>{lossAtBudget(C, rule.N).toFixed(3)}</td></tr>
            <tr><th style={{ textAlign: "start" }}>fit minimum</th><td>{fmtSI(best.N)}</td><td>{fmtSI(best.D)}</td><td>{(best.D / best.N).toFixed(0)}</td><td>{best.loss.toFixed(3)}</td></tr>
          </tbody>
        </table>
      </div>
      <Small t="Drag far to the right of the minimum: a huge model starved of tokens, the situation of most models at the time of the paper. Far to the left: a small model trained on far more data than it can use." />
    </Card>
  );
}

/* ---------- Chinchilla table ---------- */
const TABLE: [number, number, number][] = [
  [400e6, 1.92e19, 8.0e9], [1e9, 1.21e20, 20.2e9], [10e9, 1.23e22, 205.1e9], [67e9, 5.76e23, 1.5e12],
  [175e9, 3.85e24, 3.7e12], [280e9, 9.9e24, 5.9e12], [520e9, 3.43e25, 11e12], [1e12, 1.27e26, 21.2e12], [10e12, 1.3e28, 216.2e12],
];
function ChinchillaTable() {
  return (
    <Card title={{ en: "The table behind the rule" }} note={{ en: "Compute-optimal training runs reported by Hoffmann et al. (2022). The last two columns are computed here." }}>
      <div style={{ overflowX: "auto" }}>
        <table className="mat" dir="ltr" style={{ width: "100%" }}>
          <thead><tr><th>parameters</th><th>FLOPs</th><th>tokens</th><th>tokens / parameters</th><th><Rich text="$6ND$ / FLOPs" /></th></tr></thead>
          <tbody>
            {TABLE.map(([N, F, D], i) => (
              <tr key={i}><td>{fmtSI(N)}</td><td>{F.toExponential(2)}</td><td>{fmtSI(D)}</td><td><b>{(D / N).toFixed(1)}</b></td><td>{(trainFlops(N, D) / F).toFixed(2)}</td></tr>
            ))}
          </tbody>
        </table>
      </div>
      <Small t="Whatever the size, the best runs use roughly twenty tokens per parameter, and $6ND$ reproduces the compute. The same study found that the large models of its day were *undertrained*: too big for the number of tokens they had seen. A model four times smaller trained on four times more data with the same compute did better." />
    </Card>
  );
}

/* ---------- from decoder to LLM backbone ---------- */
function Backbone() {
  const [stage, setStage] = useState(0);
  const box = (label: string, off?: boolean, hot?: boolean) => (
    <div style={{ border: "1px solid " + (hot ? "var(--accent)" : "var(--line)"), background: hot ? "color-mix(in srgb, var(--accent) 14%, var(--panel))" : "var(--panel)", borderRadius: 8, padding: "6px 12px", textDecoration: off ? "line-through" : undefined, opacity: off ? 0.35 : 1, textAlign: "center" }}>{label}</div>
  );
  return (
    <Card title={{ en: "Try it: from a decoder to an LLM block" }}>
      <div className="row" style={{ gap: 8, marginBottom: 10 }}>
        <Pill on={stage === 0} onClick={() => setStage(0)}>original decoder block</Pill>
        <Pill on={stage === 1} onClick={() => setStage(1)}>remove the encoder link</Pill>
      </div>
      <div style={{ display: "grid", gap: 6, maxWidth: 420 }}>
        {box("feed-forward network", false, stage === 1)}
        {box("cross-attention to the encoder", stage === 1)}
        {box("causal multi-head self-attention", false, stage === 1)}
      </div>
      <Small t={stage === 0 ? "The decoder of the original Transformer: three sub-layers, one of which reads the encoder output." : "Without an encoder there is nothing to cross-attend to. What is left, repeated many times, is the backbone of an LLM: causal attention, where tokens communicate, and a feed-forward network, where most of the computation and the parameters are."} />
    </Card>
  );
}

export function Scaling02() {
  return (
    <>
      <Card>
        <P t="A **language model** is a model that gives a probability to a sequence of tokens. It does so one token at a time: the probability of a whole sentence is the product of the probability of each token given the ones before it." />
        <Tex block>{"P(x_1,\\dots,x_n)=\\prod_{t=1}^{n}P(x_t\\mid x_1,\\dots,x_{t-1})"}</Tex>
      </Card>
      <LanguageModel />
      <Card>
        <P t="A **large** language model is one that is large in three ways at once: the number of parameters (billions or more), the amount of training data (hundreds of billions of tokens, today tens of trillions), and the compute needed to train it (a lot of GPUs). These three are linked, and the link is what this lesson is about." last />
      </Card>
      <Backbone />
      <PowerLaw />
      <Hardware />
      <Budget />
      <ChinchillaTable />
      <Card>
        <P t="Two caveats. The budget above is for *training*; a model that will answer very many requests also costs money every time it runs, which is a reason not to make it larger than needed. And these laws were measured on dense models; designs that depart from them, such as the next lesson's, are usually checked with small experiments of their own." last />
      </Card>
    </>
  );
}
