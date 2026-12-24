import { useState } from "react";
import { Card, Tex } from "../../components/ui";
import { P, Pill, Small } from "../llms/kit";

const PROMPT = ["Can", "I", "put", "my", "teddy", "bear", "in", "the", "washer", "?"];
const ANSWER = ["No", ",", "it", "might", "get", "damaged", "."];

function LossMask() {
  const [sft, setSft] = useState(true);
  return (
    <Card title={{ en: "Try it: which tokens are graded?" }}>
      <P t="**Supervised fine-tuning (SFT)** changes the model's behaviour by training it further on pairs of an input and the output we want. The objective is still next-token prediction, with one change: the loss counts **only the answer**. The prompt is what a user will give, so there is no point in learning to guess it." />
      <div className="row" style={{ gap: 6 }}>
        <Pill on={!sft} onClick={() => setSft(false)}>pretraining</Pill>
        <Pill on={sft} onClick={() => setSft(true)}>SFT</Pill>
      </div>
      <div className="chips" dir="ltr" style={{ margin: "10px 0" }}>
        {[...PROMPT, ...ANSWER].map((t, i) => {
          const graded = !sft || i >= PROMPT.length;
          return <span key={i} className="chip" style={{ background: graded ? "color-mix(in srgb, var(--accent) 35%, transparent)" : undefined, opacity: graded ? 1 : 0.55, borderColor: i < PROMPT.length ? "var(--accent2)" : "var(--accent)" }}>{t}</span>;
        })}
      </div>
      <Tex block>{sft ? "\\mathcal{L}=-\\frac{1}{|y|}\\sum_{t=1}^{|y|}\\log p_\\theta\\big(y_t\\mid x,\\,y_{<t}\\big)" : "\\mathcal{L}=-\\frac{1}{T}\\sum_{t=1}^{T}\\log p_\\theta\\big(x_t\\mid x_{<t}\\big)"}</Tex>
      <Small t="Blue border: prompt $x$. Orange border: answer $y$. Filled tokens contribute to the loss." />
    </Card>
  );
}

const DATA = [
  { task: "instructions", q: "Write a short story about a teddy bear who likes to read poetry.", a: "Once upon a time, a bear named Teddy stumbled upon some verses …" },
  { task: "explanations", q: "Explain why a teddy bear is a great friend.", a: "A teddy bear provides comfort and companionship …" },
  { task: "a narrow style", q: "Write a poem about rain.", a: "(every answer in the one style you want the model to copy)" },
];
function Pairs() {
  const [i, setI] = useState(0);
  return (
    <Card title={{ en: "The training pairs" }}>
      <P t="For a general assistant the pairs are instructions with good responses; this is called **instruction tuning**, and it needs up to millions of pairs across many tasks. A narrow use may need only hundreds or thousands. Either way it is far smaller than pretraining, and the quality matters much more: the model copies what it is shown." />
      <div className="row" style={{ gap: 6 }}>{DATA.map((d, k) => <Pill key={k} on={i === k} onClick={() => setI(k)}>{d.task}</Pill>)}</div>
      <div dir="ltr" style={{ display: "grid", gap: 6, marginTop: 10 }}>
        <div className="chip" style={{ justifySelf: "start", whiteSpace: "normal" }}>{DATA[i].q}</div>
        <div className="chip new" style={{ justifySelf: "end", whiteSpace: "normal" }}>{DATA[i].a}</div>
      </div>
    </Card>
  );
}

function Before() {
  const [sft, setSft] = useState(false);
  return (
    <Card title={{ en: "Try it: before and after SFT" }} note={{ en: "Example answers (illustrative)." }}>
      <div className="row" style={{ gap: 6 }}>
        <Pill on={!sft} onClick={() => setSft(false)}>pretrained only</Pill>
        <Pill on={sft} onClick={() => setSft(true)}>pretrained + SFT</Pill>
      </div>
      <div dir="ltr" style={{ display: "grid", gap: 6, marginTop: 10, minHeight: 90 }}>
        <div className="chip" style={{ justifySelf: "start" }}>Can I put my teddy bear in the washer?</div>
        <div className="chip new" style={{ justifySelf: "end", whiteSpace: "normal" }}>{sft ? "No, it might get damaged. Try hand washing instead." : "Teddy bears are often made of materials like polyester and cotton …"}</div>
      </div>
      <Small t="SFT has its own difficulties: it needs very good data, the result is sensitive to which kinds of prompts were over-represented, it is hard to evaluate how well it generalises, and training all the weights is expensive." />
    </Card>
  );
}

export function Sft03() {
  return (
    <>
      <LossMask />
      <Pairs />
      <Before />
    </>
  );
}
