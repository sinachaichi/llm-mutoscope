import { useState } from "react";
import { Card, LinePlot, Rich, Tex, useNarrow } from "../../components/ui";
import { clippedObjective, reuseBatch } from "../../lib/rl";
import { P, Pill, Range, Small } from "../llms/kit";
import { Chip, Stack } from "./parts";

function ClipPlot() {
  const [sign, setSign] = useState(1);
  const [eps, setEps] = useState(0.2);
  const [rho, setRho] = useState(1.6);
  const W = useNarrow() ? 330 : 520;
  const X = (r: number) => 50 + (r / 2) * (W - 80);
  const Y = (v: number) => (sign > 0 ? 210 - (v / 2) * 180 : 40 - (v / 2) * 180);
  const pts = Array.from({ length: 201 }, (_, i) => i / 100).map((r) => `${X(r)},${Y(clippedObjective(r, sign, eps))}`).join(" ");
  const edge = sign > 0 ? 1 + eps : 1 - eps;
  const flat = sign > 0 ? rho >= edge : rho <= edge;
  return (
    <Card title={{ en: "Try it: clipping the ratio" }} note={{ en: "The advantage is taken as +1 or −1 to keep the picture simple." }}>
      <Tex block>{"\\begin{aligned}J&=\\mathbb{E}_t\\big[\\min\\big(\\rho_t A_t,\\\\&\\qquad\\quad\\mathrm{clip}(\\rho_t,1-\\epsilon,1+\\epsilon)\\,A_t\\big)\\big]\\\\\\rho_t&=\\frac{\\pi_\\theta(y_t\\mid\\cdot)}{\\pi_{\\text{old}}(y_t\\mid\\cdot)}\\end{aligned}"}</Tex>
      <div className="row" dir="ltr">
        <Pill on={sign > 0} onClick={() => { setSign(1); setRho(1.6); }}>good token (A = +1)</Pill>
        <Pill on={sign < 0} onClick={() => { setSign(-1); setRho(0.4); }}>bad token (A = −1)</Pill>
      </div>
      <svg role="img" aria-label="The clipped objective against the probability ratio: a straight line that turns flat past the clip edge" viewBox={`0 0 ${W} 250`} width="100%" style={{ direction: "ltr" }}>
        <line x1={50} x2={W - 20} y1={Y(0)} y2={Y(0)} stroke="var(--axis)" />
        <line x1={50} x2={50} y1={20} y2={225} stroke="var(--axis)" />
        {[0, 1, 2].map((v) => <text key={v} x={X(v)} y={243} textAnchor="middle" fontSize="12" fill="var(--muted)">{v}</text>)}
        <line x1={X(1)} x2={X(1)} y1={20} y2={225} stroke="var(--axis)" strokeDasharray="3 4" />
        <line x1={X(edge)} x2={X(edge)} y1={20} y2={225} stroke="var(--accent2)" strokeDasharray="5 4" />
        <polyline points={pts} fill="none" stroke="var(--accent)" strokeWidth={3} />
        <circle cx={X(rho)} cy={Y(clippedObjective(rho, sign, eps))} r={7} fill="var(--accent2)" />
        <text x={W - 8} y={243} textAnchor="end" fontSize="13" fill="var(--ink)">ρ</text>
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
  const free = reuseBatch(0.2, 1, null, 40, 0.3);
  const clip = reuseBatch(0.2, 1, 0.2, 40, 0.3);
  return (
    <Card title={{ en: "Many updates on one batch" }} note={{ en: "One lucky token with old probability 0.2 and advantage +1, updated again and again (computed with a two-token policy)." }}>
      <div className="row small" dir="ltr" style={{ marginBottom: 10 }}>
        <Chip tone="a">no clipping: {(free.at(-1)! * 100).toFixed(0)}%</Chip>
        <Chip tone="b">clipped, ε = 0.2: {(clip.at(-1)! * 100).toFixed(0)}%</Chip>
      </div>
      <LinePlot series={[free, clip]} yMin={0} yMax={1} xLabel="updates on the same batch (0 to 40)" yLabel="probability of the token" />
      <Small t="Without a limit, one sample can drag the policy very far. With clipping, the probability stops near $1.2\times$ its old value." />
    </Card>
  );
}

function Three() {
  return (
    <Stack>
      <Chip tone="c"><Rich text="$\pi_{\text{ref}}$: the starting (SFT) model, never changes" /></Chip>
      <div className="small muted">↓</div>
      <Chip tone="b"><Rich text="$\pi_{\text{old}}$: wrote this batch" /></Chip>
      <div className="small muted">↓ several updates</div>
      <Chip tone="a"><Rich text="$\pi_\theta$: the policy being trained" /></Chip>
      <div className="small"><Rich text="↺ generate a new batch: $\pi_\theta$ becomes the next $\pi_{\text{old}}$" /></div>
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
      <Card title={{ en: "Three policies" }}>
        <P t={"Three policies are in play. $\\pi_{\\text{ref}}$ is where training started. It stays frozen."} />
        <Three />
        <P t={"$\\pi_\\theta$ is updated several times on that batch. Clipping removes any gain from moving far from $\\pi_{\\text{old}}$: a soft limit **per iteration**, not a hard wall."} />
        <P t={"Then a new batch is generated and the cycle repeats. Small steps can still add up, so a second limit is tied to $\\pi_{\\text{ref}}$."} />
      </Card>
      <Card title={{ en: "The KL penalty" }}>
        <P t="The **Kullback-Leibler divergence** measures how different two distributions are:" />
        <Tex block>{"\\mathrm{KL}(P\\,\\|\\,Q)=\\sum_i p_i\\log\\frac{p_i}{q_i}"}</Tex>
        <P t="Subtracting it keeps the policy near the model we started with:" />
        <Tex block>{"J(\\theta)=\\mathbb{E}_t\\Big[\\rho_t A_t-\\beta\\,\\mathrm{KL}\\big(\\pi_\\theta(\\cdot\\mid s_t)\\,\\|\\,\\pi_{\\text{ref}}(\\cdot\\mid s_t)\\big)\\Big]"}</Tex>
        <Small t="This is the same $\beta$ as in DPO, where the reward is $\beta\log(\pi_\theta/\pi_{\text{ref}})$. A large $\beta$ means a small move away from the reference already counts for a lot, so the model has little reason to go further. Some implementations put the penalty inside the advantage instead of the objective." />
      </Card>
      <Card title={{ en: "The catch" }}>
        <P t="PPO keeps four models at hand: the **policy** being trained, a frozen **reference**, a frozen **reward model** and a **value model**, which is trained too." />
        <Small t="PPO handles noise, credit and step size. But training and hosting a value model next to the policy is a lot of work." />
      </Card>
    </>
  );
}
