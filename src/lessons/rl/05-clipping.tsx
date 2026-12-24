import { useState } from "react";
import { Card, l, LinePlot, Rich, Tex, Walkthrough } from "../../components/ui";
import { clippedObjective, reuseBatch } from "../../lib/rl";
import { P, Pill, Range, Small } from "../llms/kit";
import { Chip, Flow, Stack } from "./parts";

function ClipPlot() {
  const [sign, setSign] = useState(1);
  const [eps, setEps] = useState(0.2);
  const [rho, setRho] = useState(1.6);
  const X = (r: number) => 50 + (r / 2) * 440;
  const Y = (v: number) => (sign > 0 ? 210 - (v / 2) * 180 : 40 - (v / 2) * 180);
  const pts = Array.from({ length: 201 }, (_, i) => i / 100).map((r) => `${X(r)},${Y(clippedObjective(r, sign, eps))}`).join(" ");
  const edge = sign > 0 ? 1 + eps : 1 - eps;
  const flat = sign > 0 ? rho >= edge : rho <= edge;
  return (
    <Card title={{ en: "Try it: clipping the ratio" }} note={{ en: "The advantage is taken as +1 or −1 to keep the picture simple." }}>
      <Tex block>{"J=\\mathbb{E}_t\\Big[\\min\\big(\\rho_t A_t,\\;\\mathrm{clip}(\\rho_t,1-\\epsilon,1+\\epsilon)\\,A_t\\big)\\Big]\\qquad\\rho_t=\\frac{\\pi_\\theta(y_t\\mid\\cdot)}{\\pi_{\\text{old}}(y_t\\mid\\cdot)}"}</Tex>
      <div className="row" dir="ltr">
        <Pill on={sign > 0} onClick={() => { setSign(1); setRho(1.6); }}>good token (A = +1)</Pill>
        <Pill on={sign < 0} onClick={() => { setSign(-1); setRho(0.4); }}>bad token (A = −1)</Pill>
      </div>
      <svg viewBox="0 0 520 250" width="100%" style={{ direction: "ltr" }}>
        <line x1={50} x2={500} y1={Y(0)} y2={Y(0)} stroke="var(--axis)" />
        <line x1={50} x2={50} y1={20} y2={225} stroke="var(--axis)" />
        {[0, 1, 2].map((v) => <text key={v} x={X(v)} y={243} textAnchor="middle" fontSize="12" fill="var(--muted)">{v}</text>)}
        <line x1={X(1)} x2={X(1)} y1={20} y2={225} stroke="var(--axis)" strokeDasharray="3 4" />
        <line x1={X(edge)} x2={X(edge)} y1={20} y2={225} stroke="var(--accent2)" strokeDasharray="5 4" />
        <polyline points={pts} fill="none" stroke="var(--accent)" strokeWidth={3} />
        <circle cx={X(rho)} cy={Y(clippedObjective(rho, sign, eps))} r={7} fill="var(--accent2)" />
        <text x={512} y={243} textAnchor="end" fontSize="13" fill="var(--ink)">ρ</text>
        <text x={40} y={16} fontSize="13" fill="var(--ink)">J</text>
      </svg>
      <div className="row">
        <Range label="ratio $\rho$" value={rho} min={0} max={2} step={0.05} onChange={setRho} />
        <Range label="clip width $\epsilon$" value={eps} min={0.05} max={0.5} step={0.05} onChange={setEps} />
      </div>
      <p style={{ marginBottom: 0 }}><Rich text={flat ? "**Flat region:** the gradient is zero, so there is no reward for moving even further." : "**Sloped region:** the gradient still pushes the ratio " + (sign > 0 ? "up." : "down.")} /></p>
    </Card>
  );
}

function Reuse() {
  const [n, setN] = useState(30);
  const free = reuseBatch(0.2, 1, null, 40, 0.3).slice(0, n + 1);
  const clip = reuseBatch(0.2, 1, 0.2, 40, 0.3).slice(0, n + 1);
  return (
    <Card title={{ en: "Try it: many updates on one batch" }} note={{ en: "One lucky token with old probability 0.2 and advantage +1, updated again and again (computed with a two-token policy)." }}>
      <div className="row small" dir="ltr" style={{ marginBottom: 10 }}>
        <Chip tone="a">no clipping: {(free.at(-1)! * 100).toFixed(0)}%</Chip>
        <Chip tone="b">clipped, ε = 0.2: {(clip.at(-1)! * 100).toFixed(0)}%</Chip>
      </div>
      <LinePlot series={[free, clip]} yMin={0} yMax={1} xLabel="updates on the same batch" yLabel="probability of the token" />
      <Range label="number of updates" value={n} min={5} max={40} step={1} onChange={setN} />
      <Small t="Without a limit, one sample can drag the policy very far. With clipping, the probability stops near $1.2\times$ its old value." />
    </Card>
  );
}

function Three({ i }: { i: number }) {
  return (
    <Stack>
      <Flow><Chip tone="c">π_ref: the starting (SFT) model, never changes</Chip></Flow>
      <div className="small muted">↓</div>
      <Flow><Chip tone={i === 1 ? "b" : undefined} dim={i < 1}>π_old: wrote this batch</Chip></Flow>
      <div className="small muted">↓ several updates</div>
      <Flow><Chip tone="a" dim={i < 2}>π_θ: the policy being trained</Chip></Flow>
      <div className="small" style={{ visibility: i >= 3 ? "visible" : "hidden" }}>↺ generate a new batch: π_θ becomes the next π_old</div>
    </Stack>
  );
}

export function Clipping05() {
  return (
    <>
      <Card>
        <P t="Now the second PPO idea: **do not move too far from before**. There are two tools, and methods use one or both." last />
      </Card>
      <ClipPlot />
      <Reuse />
      <Walkthrough
        steps={[
          { text: l("Three policies are in play. $\\pi_{\\text{ref}}$ is where training started. It stays frozen.") },
          { text: l("$\\pi_{\\text{old}}$ generates a batch of answers.") },
          { text: l("$\\pi_\\theta$ is updated several times on that batch. Clipping keeps it near $\\pi_{\\text{old}}$: a limit **per iteration**.") },
          { text: l("Then a new batch is generated and the cycle repeats. Small steps can still add up, so a second limit is tied to $\\pi_{\\text{ref}}$.") },
        ]}
        render={(i) => <Three i={i} />}
      />
      <Card title={{ en: "The KL penalty" }}>
        <P t="The **Kullback-Leibler divergence** measures how different two distributions are:" />
        <Tex block>{"\\mathrm{KL}(P\\,\\|\\,Q)=\\sum_i p_i\\log\\frac{p_i}{q_i}"}</Tex>
        <P t="Subtracting it keeps the policy near the model we started with:" />
        <Tex block>{"J(\\theta)=\\mathbb{E}_t\\Big[\\rho_t A_t-\\beta\\,\\mathrm{KL}\\big(\\pi_\\theta(\\cdot\\mid s_t)\\,\\|\\,\\pi_{\\text{ref}}(\\cdot\\mid s_t)\\big)\\Big]"}</Tex>
        <Small t="This is the same $\beta$ as in DPO, where the reward is $\beta\log(\pi_\theta/\pi_{\text{ref}})$. A large $\beta$ means a small move away from the reference already counts for a lot, so the model has little reason to go further. Some implementations put the penalty inside the advantage instead of the objective." />
      </Card>
      <Card title={{ en: "The catch" }}>
        <Flow>
          <Chip tone="a">policy</Chip><Chip>reference (frozen)</Chip><Chip>reward model (frozen)</Chip><Chip tone="b">value model, also trained</Chip>
        </Flow>
        <Small t="PPO handles noise, credit and step size. But training and hosting a value model next to the policy is a lot of work." />
      </Card>
    </>
  );
}
