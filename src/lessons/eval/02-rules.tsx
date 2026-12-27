import { useState } from "react";
import { Card, Tex, TexRow } from "../../components/ui";
import { bleu, passAtK, rouge1 } from "../../lib/eval";
import { P, Range, Small } from "../llms/kit";
import { Bar, Chip, Flow, Table } from "../rl/parts";

const REF = "A plush teddy bear can comfort a child during bedtime.";
const CANDIDATES: [string, string][] = [
  ["near copy", "A plush teddy bear can comfort a child at bedtime."],
  ["paraphrase", "Soft stuffed bears often help kids feel safe as they fall asleep."],
  ["wrong meaning", "A plush teddy bear can never comfort a child during bedtime."],
];

function PassAtK() {
  const [c, setC] = useState(2);
  const [k, setK] = useState(1);
  return (
    <Card title={{ en: "Try it: more attempts, more chances" }}>
      <P t="We sampled 10 solutions to one problem, and $c$ of them pass the tests." />
      <div className="row">
        <Range label="correct $c$" value={c} min={0} max={10} onChange={setC} />
        <Range label="attempts $k$" value={k} min={1} max={10} onChange={setK} />
      </div>
      <Bar label="pass@k" w={70} frac={passAtK(10, c, k)} text={passAtK(10, c, k).toFixed(2)} />
      <Tex block>{"\\text{pass@}k=1-\\frac{\\binom{10-c}{k}}{\\binom{10}{k}}"}</Tex>
      <Small t="**Pass@1** matters when the user sees one answer. **Pass@k** matters when answers are cheap to check, or when we can afford to wait for several. A related score, **cons@k**, takes the majority answer of $k$ attempts and checks that one." />
    </Card>
  );
}

export function Rules02() {
  return (
    <>
      <Card>
        <P t="People are slow. So we ask them **once** for good answers or checks, and then compare every new output by rule, as often as we like." last />
      </Card>
      <Card title={{ en: "When a program can check the answer" }}>
        <Table head={["task", "check"]} rows={[
          ["coding: find the second biggest bear", "run the test cases"],
          ["maths: born 2020, how old in 2026?", "compare the final number with 6"],
        ]} />
      </Card>
      <PassAtK />
      <Card title={{ en: "When the answer is free text" }}>
        <P t="Compare the words with a **reference** written by a person." />
        <Table head={["metric", "idea"]} rows={[
          ["BLEU", "which share of the output's word runs are in the reference (precision), with a penalty if too short"],
          ["ROUGE", "which share of the reference is covered by the output (recall); several variants"],
          ["METEOR", "precision and recall together, with a penalty for scrambled order"],
        ]} />
        <TexRow>{[
          "\\text{BLEU}=\\text{BP}\\cdot\\exp\\Big(\\tfrac1N\\sum_{n=1}^{N}\\log p_n\\Big)",
          "\\text{BP}=\\min\\big(1,\\,e^{1-n_{ref}/n_{pred}}\\big)",
        ]}</TexRow>
        <Small t="$p_n$: share of the output's runs of $n$ words that appear in the reference." />
      </Card>
      <Card title={{ en: "Where word overlap fails" }} note={{ en: "Scores are computed here with runs of up to 2 words for BLEU and single words for ROUGE." }}>
        <Flow><Chip tone="b">reference: {REF}</Chip></Flow>
        <Table head={["output", "BLEU", "ROUGE-1"]} rows={CANDIDATES.map(([name, t]) => [
          <span key={name}><b>{name}</b>: {t}</span>, bleu(t, REF).toFixed(2), rouge1(t, REF).toFixed(2),
        ])} />
        <P t="The good paraphrase scores near zero, and the sentence that says the **opposite** scores high. These metrics also follow human ratings only loosely, and still need people to write references." last />
      </Card>
    </>
  );
}
