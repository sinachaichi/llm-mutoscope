import { useState } from "react";
import { Card, l, Rich, Tex, Walkthrough } from "../../components/ui";
import { dpoLoss, dpoReward, expectation, kl, klOptimum } from "../../lib/train";
import { P, Range, Small } from "../llms/kit";

/* ---------- RLHF pipeline ---------- */
function Pipe({ i }: { i: number }) {
  const box = (x: number, y: number, w: number, text: string, on: boolean, frozen = false) => (
    <g opacity={on ? 1 : 0.25}>
      <rect x={x} y={y} width={w} height={36} rx={8} fill={frozen ? "var(--panel)" : "var(--accent)"} stroke="var(--axis)" strokeDasharray={frozen ? "4 3" : undefined} />
      <text x={x + w / 2} y={y + 23} textAnchor="middle" fontSize="12" fill={frozen ? "var(--ink)" : "#fff"}>{text}</text>
    </g>
  );
  const arrow = (x: number, y: number, on: boolean, ch = "→") => <text x={x} y={y} textAnchor="middle" fontSize="18" fill="var(--muted)" opacity={on ? 1 : 0.25}>{ch}</text>;
  return (
    <svg viewBox="0 0 600 176" width="100%" style={{ direction: "ltr" }}>
      {box(10, 14, 150, "human comparisons", i === 0, true)}
      {arrow(180, 38, i === 0)}
      {box(200, 14, 150, "reward model", i === 0 || i === 2, i > 0)}
      {box(10, 108, 90, "prompt", i > 0, true)}
      {arrow(118, 132, i > 0)}
      {box(136, 108, 120, "LLM (from SFT)", i > 0, i < 3)}
      {arrow(274, 132, i > 0)}
      {box(292, 108, 100, "answer", i > 0, true)}
      <path d="M 342 108 L 290 56" stroke="var(--axis)" fill="none" opacity={i >= 2 ? 1 : 0.15} />
      {arrow(372, 38, i >= 2)}
      {box(392, 14, 90, "score", i >= 2, true)}
      <path d="M 437 50 C 420 185, 240 190, 196 148" stroke="var(--accent)" strokeWidth={2} fill="none" opacity={i === 3 ? 1 : 0.1} />
      {i === 3 && <text x={470} y={140} textAnchor="middle" fontSize="12" fill="var(--accent)">update the weights</text>}
    </svg>
  );
}

/* ---------- reward vs staying close ---------- */
const CANDS = ["\"No.\"", "a gentle, helpful answer", "a long flattering answer", "\"Sure, wash it!\""];
const REF = [0.45, 0.4, 0.05, 0.1];
const RM = [1.0, 2.0, 3.0, 0.0];
const TRUE = [1.0, 2.0, 0.5, -1.0];
function Leash() {
  const [beta, setBeta] = useState(2);
  const p = klOptimum(REF, RM, beta);
  return (
    <Card title={{ en: "Try it: how far should the model be allowed to move?" }} note={{ en: "Four possible answers with made-up reference probabilities and scores (illustrative). For each β the best policy for this objective is computed exactly." }}>
      <P t="The second RLHF stage pushes the model to get high rewards **without straying far** from the reference model (the SFT model it started from). $\beta$ sets the price of straying:" />
      <Tex block>{"\\max_{\\pi}\\;\\underbrace{\\mathbb{E}_{y\\sim\\pi}\\big[r(x,y)\\big]}_{\\text{reward}}-\\beta\\,\\underbrace{\\mathrm{KL}\\big(\\pi\\,\\|\\,\\pi_{\\text{ref}}\\big)}_{\\text{distance from the start}}"}</Tex>
      <P t="The catch: the reward model is imperfect. Here it loves the flattering answer more than people actually do." />
      <div dir="ltr">
        {CANDS.map((c, i) => (
          <div key={c} style={{ display: "flex", alignItems: "center", gap: 8, margin: "5px 0", flexWrap: "wrap" }}>
            <span className="small" style={{ width: 170 }}>{c}</span>
            <div style={{ flex: 1, minWidth: 120, position: "relative", height: 16 }}>
              <div style={{ position: "absolute", inset: 0, width: `${REF[i] * 100}%`, border: "1px dashed var(--axis)", borderRadius: 4 }} />
              <div style={{ position: "absolute", top: 3, bottom: 3, left: 0, width: `${p[i] * 100}%`, background: i === 2 ? "var(--accent2)" : "var(--accent)", borderRadius: 3 }} />
            </div>
            <span className="small muted" style={{ width: 150 }}>model {RM[i].toFixed(1)} · true {TRUE[i].toFixed(1)}</span>
          </div>
        ))}
      </div>
      <Range label="price of moving $\beta$" value={beta} min={0.2} max={6} step={0.1} onChange={setBeta} />
      <p style={{ marginBottom: 0 }}><Rich text={`Reward-model score **${expectation(p, RM).toFixed(2)}**, true quality **${expectation(p, TRUE).toFixed(2)}**, distance $\\mathrm{KL}$ = **${kl(p, REF).toFixed(2)}**.`} /></p>
      <Small t="Lower $\beta$ too far and the score keeps rising while true quality falls: the model has learned to please the judge. This is **reward hacking**. The dashed outlines are the reference model. This stage typically uses about 100,000 scored examples, far more than the reward model needed." />
    </Card>
  );
}

/* ---------- DPO ---------- */
function Dpo() {
  const [pw, setPw] = useState(0.1);
  const [pl, setPl] = useState(0.1);
  const ref = 0.1, beta = 1;
  return (
    <Card title={{ en: "Try it: DPO, preference tuning without a reward model" }} note={{ en: "Reference probability 0.1 for both answers and β = 1 (illustrative); the loss is computed exactly." }}>
      <P t="Reinforcement learning is delicate. **Direct preference optimization (DPO)** rewrites the goal as ordinary supervised learning. It takes the Bradley-Terry loss and uses as reward how much more likely the model makes an answer than the reference does:" />
      <Tex block>{"r_\\theta(x,y)=\\beta\\log\\frac{\\pi_\\theta(y\\mid x)}{\\pi_{\\text{ref}}(y\\mid x)}"}</Tex>
      <Tex block>{"\\mathcal{L}_{\\text{DPO}}=-\\,\\mathbb{E}\\Big[\\log\\sigma\\big(r_\\theta(x,y_w)-r_\\theta(x,y_l)\\big)\\Big]"}</Tex>
      <div className="row">
        <Range label="model's probability of the preferred answer" value={pw} min={0.01} max={0.6} step={0.01} onChange={setPw} />
        <Range label="model's probability of the rejected answer" value={pl} min={0.01} max={0.6} step={0.01} onChange={setPl} />
      </div>
      <p style={{ marginBottom: 0 }}><Rich text={`$r_w$ = **${dpoReward(pw, ref, beta).toFixed(2)}**, $r_l$ = **${dpoReward(pl, ref, beta).toFixed(2)}**, loss = **${dpoLoss(pw, ref, pl, ref, beta).toFixed(3)}**.`} /></p>
      <Small t="The loss falls when the preferred answer becomes more likely than under the reference, and when the rejected one becomes less likely." />
    </Card>
  );
}

function Compare() {
  const rows = [
    ["stages", "reward model, then RL", "one supervised training"],
    ["extra models", "reward model, value model", "only the reference model"],
    ["answers it learns from", "written by the model during training (on-policy)", "fixed, collected beforehand (off-policy)"],
    ["cost and care", "heavier, more settings to tune", "simpler"],
  ];
  return (
    <Card title={{ en: "RLHF or DPO?" }}>
      <div style={{ overflowX: "auto" }}>
        <table className="mat" dir="ltr" style={{ width: "100%" }}>
          <thead><tr><th /><th>RLHF</th><th>DPO</th></tr></thead>
          <tbody>{rows.map(([a, b, c]) => <tr key={a}><th style={{ textAlign: "start" }}>{a}</th><td>{b}</td><td>{c}</td></tr>)}</tbody>
        </table>
      </div>
      <Small t="After either one, the washer question gets a friendlier answer: “It's better not to. Your teddy could get hurt! A gentle hand wash is safer.”" />
    </Card>
  );
}

export function Alignment06() {
  return (
    <>
      <Walkthrough
        steps={[
          { text: l("**RLHF**, reinforcement learning from human feedback. **Stage 1:** human comparisons train the reward model (the previous lesson).") },
          { text: l("**Stage 2:** the LLM, starting from the SFT model, writes its own answer to a prompt.") },
          { text: l("The reward model, now **frozen**, scores that answer.") },
          { text: l("The score is used to update the **LLM's** weights: good answers become more likely, bad ones less. How exactly the gradient is computed is the subject of the reinforcement learning session.") },
        ]}
        render={(i) => <Pipe i={i} />}
      />
      <Leash />
      <Dpo />
      <Compare />
    </>
  );
}
