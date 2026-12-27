import { useRef, useState } from "react";
import { Card, Rich, Tex } from "../../components/ui";
import { softmax } from "../../lib/math";
import { sampleIndex } from "../../lib/llm";
import { mulberry32 } from "../../lib/nn";
import { reinforceStep } from "../../lib/rl";
import { P, Small } from "../llms/kit";
import { Bar, Chip, Flow, Stack } from "./parts";

const LINES = [
  "J(\\theta)=\\mathbb{E}_{\\tau\\sim\\pi_\\theta}\\big[R(\\tau)\\big]=\\sum_\\tau R(\\tau)\\,\\pi_\\theta(\\tau)",
  "\\nabla_\\theta J=\\sum_\\tau R(\\tau)\\,\\nabla_\\theta\\pi_\\theta(\\tau)",
  "\\nabla_\\theta\\pi_\\theta=\\pi_\\theta\\,\\nabla_\\theta\\log\\pi_\\theta",
  "\\nabla_\\theta J=\\mathbb{E}_{\\tau\\sim\\pi_\\theta}\\big[R(\\tau)\\,\\nabla_\\theta\\log\\pi_\\theta(\\tau)\\big]",
];
const ANSWERS = ["Kitchen", "Box", "Bedroom", "Banana"];
const REWARD = [1, 0.3, -0.5, -1];
function Reinforce() {
  const rng = useRef(mulberry32(7));
  const [st, setSt] = useState({ z: [0, 0, 0, 0], n: 0, last: -1 });
  const p = softmax(st.z);
  const run = (k: number) => {
    let { z, n, last } = st;
    for (let t = 0; t < k; t++) {
      last = sampleIndex(softmax(z), rng.current());
      z = reinforceStep(z, last, REWARD[last], 0.4);
      n++;
    }
    setSt({ z, n, last });
  };
  return (
    <Card title={{ en: "Try it: REINFORCE on four possible answers" }} note={{ en: "A toy policy with one adjustable number per answer. The prompt, the rewards and the learning rate 0.4 are made up; sampling and updates are computed exactly." }}>
      <P t="Prompt: *The box with Teddy moves to the kitchen. Where is Teddy?* Press the button and watch the policy move." />
      {ANSWERS.map((a, i) => (
        <Bar key={a} w={150} label={<span>{st.last === i ? "▶ " : ""}{a} <span className="muted">R = {REWARD[i]}</span></span>} frac={p[i]} text={`${(p[i] * 100).toFixed(0)}%`} tone={REWARD[i] > 0 ? "var(--accent)" : "var(--accent2)"} />
      ))}
      <div className="row" dir="ltr">
        <button className="btn primary" onClick={() => run(1)}>sample and update</button>
        <button className="btn" onClick={() => run(20)}>20 times</button>
        <button className="btn" onClick={() => { rng.current = mulberry32(7); setSt({ z: [0, 0, 0, 0], n: 0, last: -1 }); }}>reset</button>
        <span className="small muted">updates: {st.n}{st.last >= 0 ? `, last sample: ${ANSWERS[st.last]}` : ""}</span>
      </div>
      <Small t="A positive reward pushes the sampled answer up and the others down; a negative reward does the opposite. Repeat, and probability flows to the best answers." />
    </Card>
  );
}

function Cost() {
  const words = ["The", "bear", "is", "in", "the", "box"];
  return (
    <Stack>
      <div className="small"><b>Writing an answer</b>: one pass per token, each waiting for the one before</div>
      <Flow>{words.map((w, k) => <Chip key={k} tone="b">pass {k + 1}: {w}</Chip>)}</Flow>
      <div className="small"><b>Scoring a finished answer</b>: all tokens in one pass</div>
      <div style={{ border: "2px solid var(--accent)", borderRadius: 12, padding: 10, maxWidth: "100%" }}>
        <Flow>{words.map((w, k) => <Chip key={k} tone="a">{w}</Chip>)}</Flow>
      </div>
    </Stack>
  );
}

export function PolicyGradient02() {
  return (
    <>
      <Card title={{ en: "The policy gradient, in four lines" }}>
        {LINES.map((x, k) => (
          <div key={x} style={{ marginBottom: 12 }}>
            <P t={["The goal: find weights $\\theta$ that maximise the **expected reward** $J(\\theta)$, where $\\tau$ is a trajectory written by the model.", "To climb, we need the **gradient**: the direction of steepest increase. The reward does not depend on $\\theta$, only the policy does.", "A trick from calculus: since $\\nabla\\log f=\\nabla f/f$, the gradient of the policy can be rewritten with a logarithm.", "Put it back and it is an expectation again, so it can be **estimated by sampling**. Positive reward: make that answer more likely. Negative: less likely."][k]} last />
            <Tex block>{x}</Tex>
          </div>
        ))}
      </Card>
      <Card title={{ en: "REINFORCE: the algorithm in four steps" }}>
        <Tex block>{"\\begin{aligned}y&\\sim\\pi_\\theta(\\cdot\\mid x)\\\\R&=R(x,y)\\\\g&=R\\,\\nabla_\\theta\\log\\pi_\\theta(y\\mid x)\\\\\\theta&\\leftarrow\\theta+\\alpha g\\end{aligned}"}</Tex>
        <Small t="Sample an answer, score it, compute the gradient, take a step **up**. In practice the expectation runs over many prompts $x$ and, for each, over responses $y$. Unlike pretraining or SFT, the targets are written by the model itself (**on-policy**)." />
      </Card>
      <Reinforce />
      <Card title={{ en: "Writing is slow, scoring is fast" }}>
        <P t="Generating is slow: each new token needs all the earlier ones, so it takes one more pass through the model and nothing can be skipped ahead. Real answers have thousands of tokens." />
        <Cost />
        <P t="Once the answer exists, masked self-attention gives the probability of every token **in parallel**. Scoring is cheap, writing is expensive." last />
      </Card>
      <Card title={{ en: "Reusing a batch: importance sampling" }}>
        <P t="Because writing is expensive, we generate a batch once with the current policy, freeze a copy of it as $\pi_{\text{old}}$, and update several times on the same batch. To stay mathematically correct, each term is reweighted:" />
        <Tex block>{"\\mathbb{E}_{\\tau\\sim\\pi_\\theta}\\big[R(\\tau)\\big]=\\mathbb{E}_{\\tau\\sim\\pi_{\\text{old}}}\\Big[\\underbrace{\\tfrac{\\pi_\\theta(\\tau)}{\\pi_{\\text{old}}(\\tau)}}_{\\rho}\\,R(\\tau)\\Big]"}</Tex>
        <p style={{ marginBottom: 0 }}><Rich text="$\rho$ is the **importance sampling ratio**: above 1 if the current policy likes this answer more than the policy that wrote it, below 1 if less." /></p>
      </Card>
    </>
  );
}
