import { useState } from "react";
import { Card, Rich, Tex } from "../../components/ui";
import { advantages } from "../../lib/train";
import { tokenWeights, type LengthRule } from "../../lib/rl";
import { P, Pill, Range, Small } from "../llms/kit";
import { Bar, Chip, Table } from "./parts";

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
function CreditGrid({ truth }: { truth: boolean }) {
  return (
    <div className="small">
      <Table head={["#", "step 1", "step 2", "answer"]} rows={TABLE.map((row, k) => [
        `O${k + 1}`,
        ...row.map((s, j) => {
          const good = truth ? GOOD[k][j] : GOOD[k][2];
          return <Chip key={j} tone={good ? "a" : "b"}>{s}{good ? " ✓" : " ✗"}</Chip>;
        }),
      ])} />
    </div>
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
        <Tex block>{"\\begin{gathered}\\mathrm{clip}(\\rho,\\,1-\\epsilon,\\,1+\\epsilon)\\\\\\downarrow\\\\\\mathrm{clip}(\\rho,\\,1-\\epsilon_{\\text{low}},\\,1+\\epsilon_{\\text{high}})\\end{gathered}"}</Tex>
      </Card>
      <Card title={{ en: "The bigger blind spot: credit" }}>
        <P t="GRPO needs no value model, but it gave up token-level credit. Four answers to the Teddy question, each with two reasoning steps:" />
        <b className="small">what a checker tells the model</b>
        <CreditGrid truth={false} />
        <P t="Only the final answer counts. **Every token** of an output gets the same advantage, including wrong steps in O2 and good steps in O3." />
        <b className="small">what is really right and wrong</b>
        <CreditGrid truth />
        <P t="The signal is **noisy** locally, and good steps are only learned **slowly**, on average over many groups." last />
      </Card>
      <Card title={{ en: "Label every step instead?" }}>
        <P t="Judging each step (**process supervision**) is expensive: it needs step-level labels, a step can be half wrong, and it brings back the extra model we wanted to get rid of. The next lesson takes another road." last />
      </Card>
    </>
  );
}
