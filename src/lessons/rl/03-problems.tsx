import { useState } from "react";
import { Card, Rich } from "../../components/ui";
import { baselineToy } from "../../lib/rl";
import { P, Range, Small } from "../llms/kit";
import { Chip, Stack, Table } from "./parts";

function Baseline() {
  const [b, setB] = useState(0);
  const t = baselineToy(101, 100, b);
  const arrow = (g: number, name: string, tone: string) => (
    <div style={{ display: "flex", alignItems: "center", gap: 8, margin: "8px 0" }} dir="ltr">
      <span className="small" style={{ width: 92, flex: "none" }}>{name}</span>
      <div style={{ flex: 1, position: "relative", height: 18, minWidth: 80 }}>
        <div style={{ position: "absolute", left: "50%", top: 0, bottom: 0, borderLeft: "1px solid var(--axis)" }} />
        <div style={{ position: "absolute", top: 3, height: 12, borderRadius: 3, background: tone, left: `${50 + Math.min(0, g / 101) * 50}%`, width: `${Math.max(0.6, Math.abs(g / 101) * 50)}%` }} />
      </div>
      <span className="small muted" style={{ width: 58, flex: "none", textAlign: "right" }}>{g.toFixed(2)}</span>
    </div>
  );
  return (
    <Card title={{ en: "Problem 1: noisy gradients" }}>
      <P t="Two answers, each with probability 0.5. The good one earns 101, the bad one 100. One sample gives one gradient $g=(R-b)\,\nabla_\theta\log\pi_\theta(y)$, where $b$ is a **baseline** and $\nabla\log\pi$ is $+0.5$ (good) or $-0.5$ (bad)." />
      {arrow(t.gGood, "if good", "var(--accent)")}
      {arrow(t.gBad, "if bad", "var(--accent2)")}
      <Range label="baseline $b$" value={b} min={0} max={101} step={0.5} onChange={setB} />
      <p style={{ marginBottom: 0 }}><Rich text={`Average gradient **${t.mean.toFixed(2)}**, variance **${t.variance.toFixed(1)}**.`} /></p>
      <Small t="The average never changes, but the noise around it does. With $b=100.5$, the expected reward, both samples give $+0.25$: each step now points the right way." />
    </Card>
  );
}

const STEPS = [
  { s: "Teddy climbs out of the box.", ok: false },
  { s: "Teddy walks to the kitchen.", ok: false },
  { s: "Answer: Kitchen.", ok: true },
];
function Credit() {
  return (
    <Stack>
      <Chip>Teddy is in a sealed box. The box moves to the kitchen. Where is Teddy?</Chip>
      {STEPS.map((x) => (
        <Chip key={x.s} tone={x.ok ? "a" : "b"}>
          {x.s} {x.ok ? "✓ right" : "✗ wrong"} · pushed up
        </Chip>
      ))}
    </Stack>
  );
}

export function Problems03() {
  return (
    <>
      <Card>
        <P t="Plain REINFORCE works on paper, but training a large model with it runs into three problems." last />
      </Card>
      <Baseline />
      <Card title={{ en: "Problem 2: who deserves the credit?" }}>
        <P t="The reward judges the whole answer. Yet not every part of a correct answer is good:" />
        <Credit />
        <P t="The final answer is right, so REINFORCE makes **every** token more likely. But the first two steps are wrong: Teddy stayed in the box the whole time. We are lacking **token-level credit**." last />
      </Card>
      <Card title={{ en: "Problem 3: nothing limits how far a step goes" }}>
        <P t="Even from a good starting model (after SFT), one huge update can do damage:" />
        <Table head={["risk", "what happens"]} rows={[
          ["regression", "abilities learned earlier get lost"],
          ["reward hacking", "the model games an imperfect reward model instead of getting better"],
        ]} />
        <Small t="We need a way to measure how far the new policy has moved, and to hold it back." />
      </Card>
      <Card title={{ en: "Summary" }}>
        <ol style={{ marginTop: 0 }}>
          <li>noisy gradients</li>
          <li>no token-level credit</li>
          <li>no limit on the size of a step</li>
        </ol>
        <Small t="The next lessons solve these one by one." />
      </Card>
    </>
  );
}
