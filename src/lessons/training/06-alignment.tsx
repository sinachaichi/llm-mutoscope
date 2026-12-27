import { useState } from "react";
import { Card, l, Rich, Tex, Walkthrough } from "../../components/ui";
import { Chip, Flow, Stack } from "../rl/parts";
import { dpoLoss, expectation, kl, klOptimum } from "../../lib/train";
import { P, Range, Small } from "../llms/kit";

/* ---------- RLHF pipeline ---------- */
/* Top to bottom, so every arrow has a clear start and end, on any screen width. */
function Pipe({ i }: { i: number }) {
  const down = (label: string, on: boolean) => <div className="small muted" style={{ opacity: on ? 1 : 0.25 }}>↓ {label}</div>;
  return (
    <Stack>
      <Flow>
        <Chip dim={i > 0}>human comparisons</Chip>
        <span style={{ opacity: i > 0 ? 0.25 : 1 }}>→ train →</span>
        <Chip tone="a" dim={i === 1}>reward model{i >= 2 ? " (frozen)" : ""}</Chip>
      </Flow>
      <div style={{ borderTop: "1px dashed var(--line)", width: "100%" }} />
      <Flow>
        <Chip dim={i === 0}>prompt</Chip>
        <span style={{ opacity: i === 0 ? 0.25 : 1 }}>→</span>
        <Chip tone="b" dim={i === 0}>LLM (from SFT)</Chip>
      </Flow>
      {down("writes", i > 0)}
      <Flow><Chip dim={i === 0}>answer</Chip></Flow>
      {down("read by the reward model", i >= 2)}
      <Flow><Chip tone="a" dim={i < 2}>score</Chip></Flow>
      {down("used to update the LLM's weights", i === 3)}
    </Stack>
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
      <Small t="Lower $\beta$ too far and the score keeps rising while true quality falls: the model has learned to please the judge. This is **reward hacking**. The dashed outlines are the reference model. This stage usually runs over tens of thousands of prompts or more, and the reward model scores every answer." />
    </Card>
  );
}

/* ---------- DPO ---------- */
const DPO_CASES: [string, number, number][] = [
  ["unchanged from the reference", 0.1, 0.1],
  ["prefers the preferred answer", 0.3, 0.05],
  ["prefers the rejected answer", 0.05, 0.3],
];
function Dpo() {
  const ref = 0.1, beta = 1;
  return (
    <Card title={{ en: "DPO: preference tuning without a reward model" }} note={{ en: "Reference probability 0.1 for both answers and β = 1 (illustrative); rewards and loss are computed exactly." }}>
      <P t="Reinforcement learning is delicate. **Direct preference optimization (DPO)** rewrites the goal as ordinary supervised learning. It takes the Bradley-Terry loss and uses as reward how much more likely the model makes an answer than the reference does:" />
      <Tex block>{"r_\\theta(x,y)=\\beta\\log\\frac{\\pi_\\theta(y\\mid x)}{\\pi_{\\text{ref}}(y\\mid x)}"}</Tex>
      <Tex block>{"\\mathcal{L}_{\\text{DPO}}=-\\,\\mathbb{E}\\Big[\\log\\sigma\\big(r_\\theta(x,y_w)-r_\\theta(x,y_l)\\big)\\Big]"}</Tex>
      <div style={{ overflowX: "auto" }}>
        <table className="mat" dir="ltr" style={{ width: "100%" }}>
          <thead><tr><th style={{ textAlign: "start" }}>the model …</th><th><Tex>{"\\pi_\\theta(y_w)"}</Tex></th><th><Tex>{"\\pi_\\theta(y_l)"}</Tex></th><th>loss</th></tr></thead>
          <tbody>{DPO_CASES.map(([name, pw, pl]) => <tr key={name}><th style={{ textAlign: "start" }}>{name}</th><td>{pw}</td><td>{pl}</td><td><b>{dpoLoss(pw, ref, pl, ref, beta).toFixed(3)}</b></td></tr>)}</tbody>
        </table>
      </div>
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
