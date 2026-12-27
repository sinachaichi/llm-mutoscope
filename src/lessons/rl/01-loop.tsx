import { Card, Rich, Tex } from "../../components/ui";
import { P, Small } from "../llms/kit";
import { Chip, Flow, Stack, Table } from "./parts";

function Loop() {
  return (
    <Stack>
      <Chip tone="a">policy: the LLM <Tex>{"\\pi_\\theta"}</Tex></Chip>
      <div className="small">↓ picks an <b>action</b>: the next token</div>
      <Chip>the text grows by one token</Chip>
      <div className="small">↓ which gives a new <b>state</b>: the input so far (and back to the top)</div>
      <Flow>{["Teddy", "is", "in", "the", "box"].map((t) => <Chip key={t}>{t}</Chip>)}</Flow>
      <Chip tone="c">reward for the finished answer: +1</Chip>
    </Stack>
  );
}

const CASES = [
  { id: "math", q: "What is 2026 − 2020?", answers: ["6", "4", "Six years old!"], check: [1, 0, 0] },
  { id: "code", q: "Write add(a, b).", answers: ["return a + b", "return a - b", "return a * b"], check: [1, 0, 0] },
];
function Checker() {
  return (
    <Card title={{ en: "A reward that needs no human" }} note={{ en: "These checkers are exact string or test-case checks, which is why “Six years old!” scores 0. A real math checker would also accept equivalent forms like this one and score it 1." }}>
      <P t="When a task has a checkable answer, a program can hand out the reward. This is **RL with verifiable rewards (RLVR)**." />
      <Table head={["task", "check", "answer", "reward"]} rows={CASES.flatMap((k) => k.answers.map((a, i) => [
        i === 0 ? k.q : "",
        i === 0 ? <Rich text={k.id === "math" ? "compare with 6" : "run `add(2, 3) == 5`"} /> : "",
        <code>{a}</code>,
        k.check[i],
      ]))} />
    </Card>
  );
}

export function Loop01() {
  return (
    <>
      <Card title={{ en: "The loop" }}>
        <P t={"**Reinforcement learning (RL)**: an agent sees a **state**, takes an **action**, and collects a **reward**. The rule it uses to choose is its **policy**."} />
        <P t={"For an LLM, the policy is the model itself: $\\pi_\\theta(\\cdot\\mid\\text{state})$ is the probability of each next token."} />
        <P t={"The state is the input so far, and an action is one token. Writing an answer is a chain of such actions, called a **trajectory**."} />
        <Loop />
        <P t={"Rewards for single tokens are hard to define, so usually one reward judges the whole answer. Then the action can be seen as the full response $y$ to a prompt $x$, with probability $\\pi_\\theta(y\\mid x)$."} />
      </Card>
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
