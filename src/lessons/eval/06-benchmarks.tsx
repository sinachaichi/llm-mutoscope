import { useState } from "react";
import { Card, Tex } from "../../components/ui";
import { answerValue } from "../../lib/eval";
import { P, Range, Small } from "../llms/kit";
import { Bar, Table } from "../rl/parts";

const INDEX: [string, string, number][] = [
  ["General", "AA-Omniscience", 15], ["General", "HLE-Diamond", 10],
  ["Knowledge work", "AA-Briefcase", 15], ["Knowledge work", "AutomationBench-AA", 5], ["Knowledge work", "GDP.pdf", 5],
  ["Coding", "FrontierCode 2.0", 15], ["Coding", "Terminal-Bench 4.0", 10],
  ["Science", "Terminal-Bench-Science", 15], ["Science", "CritPt v2", 10],
];
const TONE: Record<string, string> = { General: "var(--accent)", "Knowledge work": "var(--accent2)", Coding: "var(--accent3)", Science: "var(--muted)" };

function Abstain() {
  const [p, setP] = useState(0.3);
  const v = answerValue(p);
  return (
    <Card title={{ en: "Try it: answer, or say “I don't know”?" }}>
      <P t="AA-Omniscience gives $+1$ for a correct answer, $-1$ for a wrong one and $0$ for not answering. A model that is right with chance $p$ expects:" />
      <Tex block>{"p\\cdot(+1)+(1-p)\\cdot(-1)=2p-1"}</Tex>
      <div className="row"><Range label="chance of being right $p$" value={p} min={0} max={1} step={0.05} onChange={setP} show={p.toFixed(2)} /></div>
      <Bar label="points if it answers" frac={Math.abs(v)} text={(v > 0 ? "+" : "") + v.toFixed(2)} tone={v < 0 ? "var(--accent2)" : "var(--accent3)"} />
      <Small t={v > 0 ? "Answering pays." : v < 0 ? "Better to say “I don't know”. Guessing loses points, so this benchmark punishes hallucination." : "Even odds: both choices are worth the same."} />
    </Card>
  );
}

export function Benchmarks06() {
  return (
    <>
      <Card title={{ en: "A benchmark" }}>
        <P t="A **benchmark** is a fixed set of tasks with a fixed way to grade them, so different models can be compared. Some sites combine several into one number." />
        <Small t="The example below is the Artificial Analysis Intelligence Index, version 5.0.1 (November 2026). The bars are the weight of each benchmark." />
        {INDEX.map(([g, n, w]) => <Bar key={n} w={190} label={<>{n} <span className="muted">· {g}</span></>} frac={w / 15} text={`${w}%`} tone={TONE[g]} />)}
      </Card>
      <Card title={{ en: "General knowledge: AA-Omniscience" }}>
        <P t="6,000 questions over 42 topics, no tools. Each has a short answer, and a judge model compares the output with it." />
        <Table head={["output for “which header file defines ckd_add?”", "points"]} rows={[
          ["stdckdint.h (correct)", "+1"], ["stdint.h (wrong)", "−1"], ["I don't know", "0"],
        ]} />
      </Card>
      <Abstain />
      <Card title={{ en: "Knowledge work, coding, science" }}>
        <Table head={["benchmark", "task", "graded by"]} rows={[
          ["AA-Briefcase", "long office jobs with many files, contradictions included", "judge model: rubric checks and pairwise comparison"],
          ["Terminal-Bench 4.0", "66 hard tasks in a command line", "hidden tests"],
          ["Terminal-Bench-Science", "70 research tasks, such as computing an asteroid's orbit", "hidden tests"],
        ]} />
        <Small t="In the two Terminal-Bench sets the agent has up to 8 hours per task, inside a container (an isolated computer), with internet access." />
      </Card>
    </>
  );
}
