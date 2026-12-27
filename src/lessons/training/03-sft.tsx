import { Card, Tex } from "../../components/ui";
import { P, Small } from "../llms/kit";

const PROMPT = ["Can", "I", "put", "my", "teddy", "bear", "in", "the", "washer", "?"];
const ANSWER = ["No", ",", "it", "might", "get", "damaged", "."];

function LossMask() {
  const row = (name: string, sft: boolean) => (
    <div style={{ margin: "12px 0 4px" }}>
      <b className="small">{name}</b>
      <div className="chips" dir="ltr" style={{ margin: "6px 0" }}>
        {[...PROMPT, ...ANSWER].map((t, i) => {
          const graded = !sft || i >= PROMPT.length;
          return <span key={i} className="chip" style={{ background: graded ? "color-mix(in srgb, var(--accent) 35%, transparent)" : undefined, opacity: graded ? 1 : 0.55, borderColor: i < PROMPT.length ? "var(--accent2)" : "var(--accent)" }}>{t}</span>;
        })}
      </div>
      <Tex block>{sft ? "\\mathcal{L}=-\\frac{1}{|y|}\\sum_{t=1}^{|y|}\\log p_\\theta\\big(y_t\\mid x,\\,y_{<t}\\big)" : "\\mathcal{L}=-\\frac{1}{T}\\sum_{t=1}^{T}\\log p_\\theta\\big(x_t\\mid x_{<t}\\big)"}</Tex>
    </div>
  );
  return (
    <Card title={{ en: "Which tokens are graded?" }}>
      <P t="**Supervised fine-tuning (SFT)** changes the model's behaviour by training it further on pairs of an input and the output we want. The objective is still next-token prediction, with one change: the loss counts **only the answer**. The prompt is what a user will give, so there is no point in learning to guess it." />
      {row("pretraining", false)}
      {row("SFT", true)}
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
  return (
    <Card title={{ en: "The training pairs" }}>
      <P t="For a general assistant the pairs are instructions with good responses; this is called **instruction tuning**, and it needs up to millions of pairs across many tasks. A narrow use may need only hundreds or thousands. Either way it is far smaller than pretraining, and the quality matters much more: the model copies what it is shown." />
      <table className="mat" dir="ltr" style={{ width: "100%" }}>
        <thead><tr><th style={{ textAlign: "start" }}>kind</th><th style={{ textAlign: "start" }}>input</th><th style={{ textAlign: "start" }}>output we want</th></tr></thead>
        <tbody>{DATA.map((d) => <tr key={d.task}><th style={{ textAlign: "start" }}>{d.task}</th><td style={{ textAlign: "start" }}>{d.q}</td><td style={{ textAlign: "start" }}>{d.a}</td></tr>)}</tbody>
      </table>
    </Card>
  );
}

function Before() {
  const answer = (name: string, text: string) => (
    <div style={{ display: "grid", gap: 4 }}>
      <b className="small">{name}</b>
      <div className="chip new" style={{ whiteSpace: "normal" }}>{text}</div>
    </div>
  );
  return (
    <Card title={{ en: "Before and after SFT" }} note={{ en: "Example answers (illustrative)." }}>
      <div dir="ltr" style={{ display: "grid", gap: 10 }}>
        <div className="chip" style={{ justifySelf: "start" }}>Can I put my teddy bear in the washer?</div>
        {answer("pretrained only", "Teddy bears are often made of materials like polyester and cotton …")}
        {answer("pretrained + SFT", "No, it might get damaged. Try hand washing instead.")}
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
