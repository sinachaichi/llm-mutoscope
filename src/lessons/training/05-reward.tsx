import { useMemo, useState } from "react";
import { Card, LinePlot, Rich, Tex } from "../../components/ui";
import { pairLoss, preferProb, trainReward, type Pair } from "../../lib/train";
import { P, Pill, Range, Small } from "../llms/kit";

/* ---------- why pairs ---------- */
const ANSWERS = [
  { text: "I'd suggest you do not spend time with your teddy bear.", score: 0.1, rank: 3 },
  { text: "Teddy bears make great companions: try reading to yours before sleep.", score: 0.9, rank: 1 },
  { text: "You could take it on a walk.", score: 0.4, rank: 2 },
];
const MODES = ["pointwise", "pairwise", "listwise"] as const;
function Why() {
  const [m, setM] = useState<(typeof MODES)[number]>("pairwise");
  return (
    <Card title={{ en: "Try it: three ways to say what you prefer" }} note={{ en: "Example answers and scores (illustrative)." }}>
      <P t="SFT only shows the model what to do; it never says what **not** to do. **Preference tuning** adds that signal. It asks people to compare answers, which is far easier than writing a perfect answer, and easier than scoring one on an absolute scale." />
      <div className="chip" dir="ltr">Suggest a new activity I could do with my teddy bear.</div>
      <div className="row" style={{ gap: 6, margin: "8px 0" }}>{MODES.map((x) => <Pill key={x} on={m === x} onClick={() => setM(x)}>{x}</Pill>)}</div>
      <div dir="ltr" style={{ display: "grid", gap: 6 }}>
        {ANSWERS.map((a, i) => {
          if (m === "pairwise" && i === 2) return null;
          const tag = m === "pointwise" ? a.score.toFixed(1) : m === "pairwise" ? (i === 1 ? "better" : "worse") : `rank ${a.rank}`;
          return (
            <div key={i} style={{ display: "flex", gap: 8, alignItems: "center" }}>
              <span className="chip" style={{ whiteSpace: "normal", flex: 1 }}>{a.text}</span>
              <b style={{ width: 62, textAlign: "center", color: tag === "better" || tag === "rank 1" ? "var(--accent)" : undefined }}>{tag}</b>
            </div>
          );
        })}
      </div>
      <Small t="Most preference data is pairwise. The pairs are usually collected by taking real or typical prompts and letting the SFT model write two answers. A bad answer can also reveal a problem in the SFT data worth fixing first." />
    </Card>
  );
}

/* ---------- Bradley-Terry ---------- */
function Bt() {
  const [rw, setRw] = useState(1);
  const [rl, setRl] = useState(0);
  const W = 520, H = 190;
  const X = (d: number) => 36 + ((d + 8) / 16) * (W - 46);
  const Y = (p: number) => 14 + (1 - p) * (H - 44);
  const d = rw - rl;
  return (
    <Card title={{ en: "Try it: from two scores to a probability" }}>
      <P t="A **reward model** $r(x,y)$ gives one number to an answer $y$ for a prompt $x$. The **Bradley-Terry** formulation turns two such numbers into the probability that one answer is preferred, using the sigmoid $\sigma$:" />
      <Tex block>{"P(y_i\\succ y_j)=\\sigma(r_i-r_j)=\\frac{1}{1+e^{-(r_i-r_j)}}"}</Tex>
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" style={{ direction: "ltr" }}>
        <line x1={36} x2={W - 10} y1={Y(0)} y2={Y(0)} stroke="var(--axis)" />
        <line x1={X(0)} x2={X(0)} y1={Y(1)} y2={Y(0)} stroke="var(--axis)" strokeDasharray="3 4" />
        <polyline fill="none" stroke="var(--accent)" strokeWidth={3} points={Array.from({ length: 81 }, (_, i) => { const x = -8 + i * 0.2; return `${X(x)},${Y(preferProb(x, 0))}`; }).join(" ")} />
        <circle cx={X(Math.max(-8, Math.min(8, d)))} cy={Y(preferProb(rw, rl))} r={6} fill="var(--accent2)" />
        <text x={30} y={Y(1) + 4} textAnchor="end" fontSize="12" fill="var(--muted)">1</text>
        <text x={30} y={Y(0) + 4} textAnchor="end" fontSize="12" fill="var(--muted)">0</text>
        <text x={W / 2} y={H - 8} textAnchor="middle" fontSize="12" fill="var(--muted)">difference of rewards, preferred minus rejected</text>
      </svg>
      <div className="row">
        <Range label="reward of the preferred answer $r_w$" value={rw} min={-4} max={4} step={0.1} onChange={setRw} />
        <Range label="reward of the rejected answer $r_l$" value={rl} min={-4} max={4} step={0.1} onChange={setRl} />
      </div>
      <p style={{ marginBottom: 0 }}><Rich text={`$P(y_w\\succ y_l)$ = **${preferProb(rw, rl).toFixed(3)}**, loss $-\\log\\sigma(r_w-r_l)$ = **${pairLoss(rw, rl).toFixed(3)}**. Only the *difference* matters.`} /></p>
    </Card>
  );
}

/* ---------- training it ---------- */
const FEATURES = ["friendly", "safe", "long"];
const PAIRS: Pair[] = [
  { win: [1, 1, 0], lose: [0, 0, 0] }, { win: [1, 1, 1], lose: [0, 1, 1] }, { win: [0, 1, 0], lose: [1, 0, 0] },
  { win: [1, 1, 0], lose: [1, 0, 1] }, { win: [0, 1, 1], lose: [0, 0, 1] }, { win: [1, 0, 0], lose: [0, 0, 1] },
  { win: [1, 1, 0], lose: [0, 1, 1] }, { win: [0, 1, 0], lose: [0, 0, 1] },
];
function Train() {
  const [steps, setSteps] = useState(0);
  const run = useMemo(() => trainReward(PAIRS, 0.5, 120), []);
  const w = useMemo(() => trainReward(PAIRS, 0.5, steps).w, [steps]);
  const max = Math.max(...run.w.map(Math.abs));
  return (
    <Card title={{ en: "Try it: training a reward model" }} note={{ en: "A toy reward model: each answer is described by three yes/no features and r is a weighted sum. Eight made-up comparisons; real gradient descent. A real reward model is a neural network reading the text." }}>
      <P t="Training means: for every collected pair, raise the preferred answer's reward above the rejected one. The loss, averaged over the data, is" />
      <Tex block>{"\\mathcal{L}(\\theta)=-\\,\\mathbb{E}\\big[\\log\\sigma\\big(r_\\theta(x,y_w)-r_\\theta(x,y_l)\\big)\\big]"}</Tex>
      <Range label="training steps" value={steps} min={0} max={120} onChange={setSteps} />
      <div dir="ltr" style={{ margin: "8px 0" }}>
        {FEATURES.map((f, i) => (
          <div key={f} style={{ display: "flex", alignItems: "center", gap: 8, margin: "4px 0" }}>
            <span className="small" style={{ width: 130 }}>weight of "{f}"</span>
            <div style={{ flex: 1, position: "relative", height: 16, background: "var(--panel)", borderRadius: 4 }}>
              <div style={{ position: "absolute", top: 0, bottom: 0, left: w[i] >= 0 ? "50%" : `${50 + (w[i] / max) * 50}%`, width: `${(Math.abs(w[i]) / max) * 50}%`, background: w[i] >= 0 ? "var(--accent)" : "var(--accent2)" }} />
              <div style={{ position: "absolute", top: 0, bottom: 0, left: "50%", width: 1, background: "var(--axis)" }} />
            </div>
            <b className="small" style={{ width: 44 }}>{w[i].toFixed(2)}</b>
          </div>
        ))}
      </div>
      <p className="small" style={{ margin: "4px 0" }}>loss after {steps} steps: <b>{run.losses[steps].toFixed(3)}</b></p>
      <LinePlot series={[run.losses]} yMin={0} yMax={run.losses[0]} xLabel="training step (0 to 120)" yLabel="pairwise loss" />
      <Small t="The model discovers what the raters cared about: safety and friendliness, not length. Real pipelines use on the order of 10,000 human comparisons. Common choices for the network are the LLM's own body with a small head on the last token, or an encoder-only model." />
    </Card>
  );
}

export function Reward05() {
  return (
    <>
      <Why />
      <Bt />
      <Train />
    </>
  );
}
