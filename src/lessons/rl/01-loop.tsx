import { useState } from "react";
import { Card, l, Rich, Tex, Walkthrough } from "../../components/ui";
import { P, Pill, Small } from "../llms/kit";
import { Chip, Flow, Stack, Table } from "./parts";

function Loop({ i }: { i: number }) {
  const llm = i > 0;
  return (
    <Stack>
      <Chip tone="a">{llm ? "policy: the LLM" : "policy (inside the agent)"} <Tex>{"\\pi_\\theta"}</Tex></Chip>
      <div className="small">↓ picks an <b>action</b>{llm ? ": the next token" : ""}</div>
      <Flow>
        <Chip>{llm ? "the text grows by one token" : "environment"}</Chip>
      </Flow>
      <div className="small">↓ which gives a new <b>state</b>{llm ? ": the input so far" : ""} (and back to the top)</div>
      <Flow>
        {["Teddy", "is", "in", "the", "box"].map((t, k) => <Chip key={t} dim={i < 2} tone={k === 4 && i === 2 ? "b" : undefined}>{t}</Chip>)}
      </Flow>
      <div style={{ opacity: i === 3 ? 1 : 0.25 }}><Chip tone="c">reward for the finished answer: +1</Chip></div>
    </Stack>
  );
}

const CASES = [
  { id: "math", q: "What is 2026 − 2020?", answers: ["6", "4", "Six years old!"], check: [1, 0, 0] },
  { id: "code", q: "Write add(a, b).", answers: ["return a + b", "return a - b", "return a * b"], check: [1, 0, 0] },
];
function Checker() {
  const [c, setC] = useState(0);
  const [a, setA] = useState(0);
  const k = CASES[c];
  const got = k.check[a];
  return (
    <Card title={{ en: "Try it: a reward that needs no human" }} note={{ en: "These checkers are exact string or test-case checks. A real math checker also accepts equivalent forms, which is why the third math answer is scored 0 here." }}>
      <P t="When a task has a checkable answer, a program can hand out the reward. This is **RL with verifiable rewards (RLVR)**." />
      <div className="row" dir="ltr">{CASES.map((x, i) => <Pill key={x.id} on={c === i} onClick={() => { setC(i); setA(0); }}>{x.id}</Pill>)}</div>
      <p><b dir="ltr">{k.q}</b></p>
      <div className="row" dir="ltr">{k.answers.map((x, i) => <Pill key={x} on={a === i} onClick={() => setA(i)}><code>{x}</code></Pill>)}</div>
      <p style={{ marginBottom: 0 }}><Rich text={`${c === 0 ? "Compare with 6" : "Run the test `add(2, 3) == 5`"}: reward $r$ = **${got}**.`} /></p>
    </Card>
  );
}

export function Loop01() {
  return (
    <>
      <Walkthrough
        steps={[
          { text: l("**Reinforcement learning (RL)**: an agent sees a **state**, takes an **action**, and collects a **reward**. The rule it uses to choose is its **policy**.") },
          { text: l("For an LLM, the policy is the model itself: $\\pi_\\theta(\\cdot\\mid\\text{state})$ is the probability of each next token.") },
          { text: l("The state is the input so far, and an action is one token. Writing an answer is a chain of such actions, called a **trajectory**.") },
          { text: l("Rewards for single tokens are hard to define, so usually one reward judges the whole answer. Then the action can be seen as the full response $y$ to a prompt $x$, with probability $\\pi_\\theta(y\\mid x)$.") },
        ]}
        render={(i) => <Loop i={i} />}
      />
      <Card title={{ en: "Where the reward comes from" }}>
        <Table head={["", "subjective", "verifiable"]} rows={[
          ["is there a right answer?", "no: tone, helpfulness", "yes: math, code"],
          ["who scores", "a frozen reward model, trained on human comparisons", "a program: the solution or the tests"],
          ["name", "RL from human feedback (RLHF)", "RL with verifiable rewards (RLVR)"],
          ["typical use", "preference tuning", "reasoning"],
        ]} />
        <Small t="Either way the goal is the same: change the weights so that the model produces more high-reward answers." />
      </Card>
      <Checker />
      <Card title={{ en: "Careful: the letters change from paper to paper" }}>
        <Table head={["symbol", "can mean", "in these lessons"]} rows={[
          [<Tex>r</Tex>, "a reward, or a ratio of probabilities", <span><Tex>r</Tex> is a reward, <Tex>{"\\rho"}</Tex> is a ratio</span>],
          [<Tex>{"L"}</Tex>, "a loss to minimise, or an objective to maximise", <span><Tex>J</Tex> is maximised, <Tex>{"\\mathcal L"}</Tex> is minimised</span>],
          ["“old” or “reference” policy", "the last batch's policy, or the starting model", <span><Tex>{"\\pi_{\\text{old}}"}</Tex> and <Tex>{"\\pi_{\\text{ref}}"}</Tex> are different things</span>],
        ]} />
      </Card>
    </>
  );
}
