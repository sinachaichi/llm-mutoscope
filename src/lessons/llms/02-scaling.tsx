import { useMemo, useState } from "react";
import { Card, Tex, useNarrow } from "../../components/ui";
import { bestNForBudget, chinchillaOptimal, lossAtBudget, TOY_LM, trainFlops } from "../../lib/llm";
import { P, Range, Small, fmtSI } from "./kit";
import { Rich } from "../../components/ui";

/* ---------- what a language model is ---------- */
function LanguageModel() {
  const sent = ["[BOS]", "the", "teddy", "bear", "is", "reading", ".", "[EOS]"];
  let prod = 1;
  const rows = sent.slice(1).map((w, i) => {
    const p = TOY_LM[sent[i]].find((x) => x[0] === w)![1];
    prod *= p;
    return { w, ctx: sent[i], p, prod };
  });
  return (
    <Card title={{ en: "A probability for a whole sentence" }} note={{ en: "Next-token probabilities come from a tiny hand-made model (illustrative). The multiplication is exact. The last line is the probability of the whole sentence." }}>
      <table className="mat" dir="ltr" style={{ width: "100%" }}>
        <thead><tr><th style={{ textAlign: "start" }}>token</th><th style={{ textAlign: "start" }}>after</th><th>probability</th><th>product so far</th></tr></thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i}><td style={{ textAlign: "start" }}>{r.w}</td><td style={{ textAlign: "start" }}>{r.ctx}</td><td>{r.p.toFixed(2)}</td><td>{r.prod.toFixed(3)}</td></tr>
          ))}
        </tbody>
      </table>
    </Card>
  );
}

/* ---------- power laws ---------- */
const KAPLAN = { N: { c: 8.8e13, a: 0.076 }, D: { c: 5.4e13, a: 0.095 } };
function LawPlot({ k }: { k: "N" | "D" }) {
  const { c, a } = KAPLAN[k];
  const lo = k === "N" ? 6 : 7, hi = k === "N" ? 11 : 12;
  const pts = Array.from({ length: 51 }, (_, i) => { const x = lo + ((hi - lo) * i) / 50; return [x, Math.log10(Math.pow(c / Math.pow(10, x), a))] as const; });
  const w = 330, h = 210, px = 40, py = 16;
  const ys = pts.map((p) => p[1]), y0 = Math.min(...ys) - 0.02, y1 = Math.max(...ys) + 0.02;
  const X = (x: number) => px + ((x - lo) / (hi - lo)) * (w - px - 16), Y = (y: number) => py + (1 - (y - y0) / (y1 - y0)) * (h - py - 44);
  const factor = Math.pow(10, -a);
  return (
    <div style={{ flex: "1 1 260px", maxWidth: w }}>
      <b>{k === "N" ? "More parameters" : "More training tokens"}</b>
      <svg role="img" aria-label={`Loss falls along a straight line on log scales as ${k === "N" ? "parameters" : "training tokens"} grow`} viewBox={`0 0 ${w} ${h}`} width="100%" style={{ maxWidth: w, direction: "ltr" }}>
        <line x1={px} x2={w - 10} y1={Y(y0)} y2={Y(y0)} stroke="var(--axis)" /><line x1={px} x2={px} y1={py} y2={Y(y0)} stroke="var(--axis)" />
        <polyline fill="none" stroke="var(--accent)" strokeWidth={2.5} points={pts.map((p) => `${X(p[0])},${Y(p[1])}`).join(" ")} />
        {Array.from({ length: hi - lo + 1 }, (_, i) => lo + i).map((x) => <text key={x} x={X(x)} y={h - 20} textAnchor="middle" fontSize="12" fill="var(--muted)">1e{x}</text>)}
        <text x={w / 2} y={h - 3} textAnchor="middle" fontSize="12" fill="var(--muted)">{k === "N" ? "parameters" : "tokens"} (log scale)</text>
        {[y0 + 0.02, y1 - 0.02].map((y, i) => <text key={i} x={px - 4} y={Y(y) + 3} textAnchor="end" fontSize="12" fill="var(--muted)">{Math.pow(10, y).toFixed(2)}</text>)}
        <text x={4} y={11} fontSize="12" fill="var(--muted)">loss (log)</text>
      </svg>
      <p className="small" style={{ marginBottom: 0 }}><Rich text={`Ten times more multiplies the loss by $10^{-${a}}\\approx${factor.toFixed(2)}$: about ${((1 - factor) * 100).toFixed(0)}% less, every time, as far as the experiments reach.`} /></p>
    </div>
  );
}
function PowerLaw() {
  return (
    <Card title={{ en: "More is predictably better" }} note={{ en: "Fits from Kaplan et al. (2020) for a decoder-only Transformer, with the loss measured in nats. The point is the straight line on log-log axes, not the exact values. Each line holds when the other quantity is large enough not to be the limit; the parameter count leaves out the embedding table." }}>
      <div className="row" style={{ justifyContent: "center", alignItems: "flex-start", gap: 20 }}>
        <LawPlot k="N" />
        <LawPlot k="D" />
      </div>
    </Card>
  );
}

/* ---------- FLOPs vs FLOPS ---------- */
const HW: [string, number][] = [["smartphone", 1e12], ["gaming GPU", 1e14], ["supercomputer", 1e18]];
function Hardware() {
  const times = ["300,000 years", "3,000 years", "4 months"];
  return (
    <Card title={{ en: "Two similar words: FLOPs and FLOPS" }} note={{ en: "Ideal time at peak speed. Real training reaches only a fraction of peak and spreads the work over very many machines." }}>
      <P t="**FLOPs** (small s) counts operations: it measures how much work a training run needs. **FLOPS** (capital S, also written FLOP/s) is operations per second: it measures how fast a machine is. Work divided by speed is time. Training a large language model takes on the order of $10^{25}$ FLOPs:" />
      <table className="mat" dir="ltr" style={{ width: "100%" }}>
        <thead><tr><th style={{ textAlign: "start" }}>machine</th><th>speed (FLOPS)</th><th><Tex>{"10^{25}"}</Tex> FLOPs take</th></tr></thead>
        <tbody>{HW.map(([n, f], i) => <tr key={n}><td style={{ textAlign: "start" }}>{n}</td><td><Tex>{`10^{${Math.log10(f)}}`}</Tex></td><td><b>{times[i]}</b></td></tr>)}</tbody>
      </table>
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
  const narrow = useNarrow();
  const w = narrow ? 330 : 520, h = 210, px = 40, py = 14;
  const y0 = Math.min(...pts.map((p) => p[1])) - 0.02, y1 = Math.min(Math.max(...pts.map((p) => p[1])), y0 + 0.9);
  const X = (x: number) => px + ((x - lo) / (hi - lo)) * (w - px - 10), Y = (y: number) => py + (1 - (Math.min(y, y1) - y0) / (y1 - y0)) * (h - py - 30);
  const Dsel = C / (6 * Nsel);
  return (
    <Card title={{ en: "Try it: spend a fixed budget well" }} note={{ en: "Curve: the parametric loss fit of Hoffmann et al. (2022), with $C=6ND$. Its bottom is flat, so sizes near the optimum lose very little; the paper's headline rule of about 20 tokens per parameter is marked. A later re-analysis (Besiroglu et al., 2024) found that this fit was off, and that a corrected one agrees with the paper's other methods, so read the exact minimum as rough." }}>
      <P t="With a fixed compute budget $C$, a bigger model means fewer training tokens, because $C\approx 6ND$ for $N$ parameters and $D$ tokens. So how should the budget be split? Choose the model size and read the loss it ends up with." />
      <div className="row">
        <Range label="budget $C=10^x$ FLOPs, $x$" value={e} min={20} max={26} step={0.5} onChange={(v) => { setE(v); setOff(0); }} />
        <Range label="model size relative to the 20x rule, in orders of magnitude" value={off} min={-1.2} max={1.2} step={0.05} onChange={setOff} show={(off >= 0 ? "+" : "") + off.toFixed(2)} />
      </div>
      <svg role="img" aria-label="Loss against model size for a fixed budget: a curve with one minimum" viewBox={`0 0 ${w} ${h}`} width="100%" style={{ maxWidth: w, direction: "ltr", marginTop: 6 }}>
        <line x1={px} x2={w - 10} y1={Y(y0)} y2={Y(y0)} stroke="var(--axis)" />
        <polyline fill="none" stroke="var(--accent)" strokeWidth={2.5} points={pts.map((p) => `${X(p[0])},${Y(p[1])}`).join(" ")} />
        <line x1={X(Math.log10(rule.N))} x2={X(Math.log10(rule.N))} y1={py} y2={Y(y0)} stroke="var(--accent2)" strokeDasharray="4 3" />
        <text x={X(Math.log10(rule.N)) + 4} y={py + 10} fontSize="12" fill="var(--accent2)">20 tokens per parameter</text>
        <circle cx={X(Math.log10(Nsel))} cy={Y(lossAtBudget(C, Nsel))} r={6} fill="var(--accent)" stroke="var(--bg)" strokeWidth={2} />
        <text x={w / 2} y={h - 4} textAnchor="middle" fontSize="12" fill="var(--muted)">{narrow ? "model size N (log scale) →" : "model size N (log scale): bigger model, fewer tokens →"}</text>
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
    <Card title={{ en: "The table behind the rule" }} note={{ en: "Estimated compute-optimal settings from Table 3 of Hoffmann et al. (2022): projections, not training runs. The last two columns are computed here." }}>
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
      <Small t="Whatever the size, the estimate comes out at roughly twenty tokens per parameter, and $6ND$ reproduces the compute. The estimates were fitted to more than 400 smaller training runs, the largest with about 16 billion parameters. The same study found that the large models of its day were *undertrained*: too big for the number of tokens they had seen. A model four times smaller trained on four times more data with the same compute did better." />
    </Card>
  );
}

/* ---------- from decoder to LLM backbone ---------- */
function Backbone() {
  const box = (label: string, off?: boolean, hot?: boolean) => (
    <div style={{ border: "1px solid " + (hot ? "var(--accent)" : "var(--line)"), background: hot ? "color-mix(in srgb, var(--accent) 14%, var(--panel))" : "var(--panel)", borderRadius: 8, padding: "6px 10px", textDecoration: off ? "line-through" : undefined, opacity: off ? 0.4 : 1, textAlign: "center" }}>{label}</div>
  );
  const column = (title: string, llm: boolean) => (
    <div style={{ flex: "1 1 220px", display: "grid", gap: 6, alignContent: "start" }}>
      <b className="small">{title}</b>
      {box("feed-forward network", false, llm)}
      {box("cross-attention to the encoder", llm)}
      {box("causal multi-head self-attention", false, llm)}
    </div>
  );
  return (
    <Card title={{ en: "From a decoder to an LLM block" }}>
      <div className="row" style={{ alignItems: "flex-start", gap: 20, marginBottom: 8 }}>
        {column("original decoder block", false)}
        {column("LLM block", true)}
      </div>
      <Small t="The decoder of the original Transformer has three sub-layers, one of which reads the encoder output. Without an encoder there is nothing to cross-attend to. What is left, repeated many times, is the backbone of an LLM: causal attention, where tokens communicate, and a feed-forward network, where most of the computation and the parameters are." />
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
