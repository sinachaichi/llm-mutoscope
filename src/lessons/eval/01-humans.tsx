import { useState } from "react";
import { Card, Tex } from "../../components/ui";
import { kappa } from "../../lib/eval";
import { P, Small } from "../llms/kit";
import { Bar, Chip, Flow, Table } from "../rl/parts";

const Y = true, N = false;

function Raters() {
  const [a, setA] = useState([Y, Y, Y, Y, Y, Y, Y, Y, Y, N]);
  const [b, setB] = useState([Y, Y, Y, Y, Y, Y, Y, Y, N, Y]);
  const r = kappa(a, b);
  const row = (name: string, v: boolean[], set: (x: boolean[]) => void) => (
    <div style={{ margin: "8px 0" }}>
      <div className="small muted">{name}</div>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(5, 1fr)", gap: 6 }} dir="ltr">
        {v.map((x, i) => (
          <button key={i} className={"pill" + (x ? " rv-active" : "")} style={{ padding: "4px 0" }} aria-label={`${name}, answer ${i + 1}: ${x ? "good" : "bad"}`} onClick={() => set(v.map((y, j) => (j === i ? !y : y)))}>
            {x ? "✓" : "✗"}
          </button>
        ))}
      </div>
    </div>
  );
  return (
    <Card title={{ en: "Try it: two people rate the same ten answers" }} note={{ en: "Click a mark to flip it. ✓ means “useful”, ✗ means “not useful”." }}>
      {row("rater 1", a, setA)}
      {row("rater 2", b, setB)}
      <Bar label="observed agreement" frac={r.po} text={r.po.toFixed(2)} />
      <Bar label="expected by chance" frac={r.pe} text={r.pe.toFixed(2)} tone="var(--accent2)" />
      <Bar label="kappa" frac={r.kappa} text={r.kappa.toFixed(2)} tone="var(--accent3)" />
      <Small t="At the start the raters agree on 8 of 10, which sounds good. But both say ✓ almost always, so chance alone would give even more. Kappa below 0 means **worse than chance**." />
    </Card>
  );
}

export function Humans01() {
  return (
    <>
      <Card title={{ en: "Is the model doing well?" }}>
        <P t="“Well” can mean three things. All three matter, and here we look mostly at **quality**." />
        <Table head={["view", "examples"]} rows={[
          ["quality", "correct, relevant, safe"],
          ["reliability", "consistent, recovers from failures, holds up when inputs change"],
          ["product", "the user gets what they came for, and comes back"],
        ]} />
      </Card>
      <Card title={{ en: "Why it is hard" }}>
        <P t="The tasks are very different, one answer has many sides (correct, relevant, tone, style, safety), and for most prompts **many different answers are fine**:" />
        <Flow><Chip tone="b">“Write a one-sentence bedtime story about a teddy bear.”</Chip></Flow>
        <Flow><Chip tone="c">Teddy waved at the moon until the moon waved back. ✓</Chip><Chip tone="c">A little bear crossed the pillow mountains to find his button. ✓</Chip></Flow>
        <P t="The simplest idea is to let **people** rate every output. That is slow, expensive, and people disagree: is “a teddy bear is almost always a sweet gift” a useful answer to “what should I get?”" last />
      </Card>
      <Card title={{ en: "Agreement beyond chance" }}>
        <P t="**Cohen's kappa** asks how much better the raters agree than two people guessing with the same habits:" />
        <Tex block>{"\\kappa=\\frac{p_o-p_e}{1-p_e}"}</Tex>
        <Small t="$p_o$: share of items where they agree. $p_e$: the agreement expected by chance. For two raters who say yes with rates $a$ and $b$: $p_e=ab+(1-a)(1-b)$." />
      </Card>
      <Raters />
    </>
  );
}
