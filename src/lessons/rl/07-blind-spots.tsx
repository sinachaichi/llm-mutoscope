import { useState } from "react";
import { Card, l, Rich, Tex, Walkthrough } from "../../components/ui";
import { advantages } from "../../lib/train";
import { tokenWeights, type LengthRule } from "../../lib/rl";
import { P, Pill, Range, Small } from "../llms/kit";
import { Bar, Chip, Flow, Stack, Table } from "./parts";

const RULES: { id: LengthRule; name: string; tex: string }[] = [
  { id: "grpo", name: "GRPO", tex: "\\frac1G\\sum_{i=1}^{G}\\frac{1}{|o_i|}\\sum_{t=1}^{|o_i|}" },
  { id: "drgrpo", name: "Dr. GRPO", tex: "\\frac1G\\sum_{i=1}^{G}\\sum_{t=1}^{|o_i|}" },
  { id: "dapo", name: "DAPO", tex: "\\frac{1}{\\sum_{i=1}^{G}|o_i|}\\sum_{i=1}^{G}\\sum_{t=1}^{|o_i|}" },
];
function Length() {
  const [rule, setRule] = useState<LengthRule>("grpo");
  const [n, setN] = useState(800);
  const lens = [200, 200, n];
  const adv = advantages([1, 0, 0]);
  const w = tokenWeights(lens, rule);
  const push = w.map((x, i) => x * adv[i]);
  const max = Math.max(...tokenWeights([200, 200, 100], rule)) * Math.max(...adv.map(Math.abs));
  return (
    <Card title={{ en: "Try it: why answers keep getting longer" }} note={{ en: "A group of three: one correct answer of 200 tokens, a wrong one of 200 tokens and a second wrong one whose length you choose." }}>
      <P t="During RL training, researchers saw answers grow longer and longer, even after accuracy stopped improving. Look at how hard **each token** is pushed:" />
      <div className="row" dir="ltr">{RULES.map((r) => <Pill key={r.id} on={rule === r.id} onClick={() => setRule(r.id)}>{r.name}</Pill>)}</div>
      <Tex block>{RULES.find((r) => r.id === rule)!.tex}</Tex>
      {["correct, 200 tokens", "wrong, 200 tokens", `wrong, ${n} tokens`].map((name, i) => (
        <Bar key={i} label={name} frac={Math.abs(push[i]) / max} tone={push[i] > 0 ? "var(--accent)" : "var(--accent2)"} text={(push[i] > 0 ? "up " : "down ") + (Math.abs(push[i]) / Math.abs(push[1])).toFixed(2)} />
      ))}
      <Range label="length of the second wrong answer" value={n} min={100} max={2000} step={100} onChange={setN} />
      <p style={{ marginBottom: 0 }}><Rich text={rule === "grpo" ? "With $1/|o_i|$, the tokens of a **long** wrong answer are pushed down **less** than those of a short one. If the model cannot solve a problem, a long wrong answer is the safer bet." : "Every token now gets the same weight, so being long no longer softens the penalty."} /></p>
      <Small t="Bar numbers are relative to the push on a token of the 200-token wrong answer." />
    </Card>
  );
}

const TABLE = [
  ["Teddy stays in the box", "The box moves to the kitchen", "Kitchen"],
  ["Teddy climbs out of the box", "Teddy walks to the kitchen", "Kitchen"],
  ["Teddy stays in the box", "The box stays in the room", "Room"],
  ["Teddy climbs out of the box", "Teddy stays in the room", "Room"],
];
const GOOD = [[true, true, true], [false, false, true], [true, false, false], [false, false, false]];
function CreditGrid({ i }: { i: number }) {
  return (
    <Stack>
      <div className="small" style={{ width: "100%" }}>
      <Table head={["#", "step 1", "step 2", "answer"]} rows={TABLE.map((row, k) => [
        `O${k + 1}`,
        ...row.map((s, j) => {
          const good = i === 2 ? GOOD[k][j] : GOOD[k][2];
          return <Chip key={j} tone={i === 0 ? undefined : good ? "a" : "b"}>{s}{i === 0 ? "" : good ? " ✓" : " ✗"}</Chip>;
        }),
      ])} />
      </div>
    </Stack>
  );
}

export function BlindSpots07() {
  return (
    <>
      <Length />
      <Card title={{ en: "Two more adjustments" }}>
        <Table head={["problem", "cause", "idea"]} rows={[
          ["bias by difficulty", "the spread of rewards differs from prompt to prompt, and we divide by it", "drop the division by std"],
          ["little diversity", "a rare token (say probability 0.001) may only grow by a small factor per batch", "use a wider upper bound"],
        ]} />
        <Tex block>{"\\mathrm{clip}(\\rho,\\,1-\\epsilon,\\,1+\\epsilon)\\;\\;\\longrightarrow\\;\\;\\mathrm{clip}(\\rho,\\,1-\\epsilon_{\\text{low}},\\,1+\\epsilon_{\\text{high}})"}</Tex>
      </Card>
      <Card title={{ en: "The bigger blind spot: credit" }}>
        <P t="GRPO needs no value model, but it gave up token-level credit. Four answers to the Teddy question:" last />
      </Card>
      <Walkthrough
        steps={[
          { text: l("Four sampled answers, each with two reasoning steps.") },
          { text: l("With a checker, only the final answer counts. **Every token** of an output gets the same advantage, including wrong steps in O2 and good steps in O3.") },
          { text: l("This is what is really right and wrong. The signal is **noisy** locally, and good steps are only learned **slowly**, on average over many groups.") },
        ]}
        render={(i) => <CreditGrid i={i} />}
      />
      <Card title={{ en: "Label every step instead?" }}>
        <Flow>
          <Chip>step-level labels needed</Chip><Chip>a step can be half wrong</Chip><Chip>another model to train</Chip>
        </Flow>
        <Small t="Judging each step (**process supervision**) is expensive, and it brings back the extra model we wanted to get rid of. The next lesson takes another road." />
      </Card>
    </>
  );
}
