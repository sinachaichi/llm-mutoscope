import { Card } from "../../components/ui";
import { paretoFront } from "../../lib/eval";
import { P, Small } from "../llms/kit";
import { Table } from "../rl/parts";

const MODELS = [
  { name: "A", cost: 1, quality: 30 }, { name: "B", cost: 2, quality: 52 }, { name: "C", cost: 4, quality: 45 },
  { name: "D", cost: 5, quality: 66 }, { name: "E", cost: 8, quality: 60 }, { name: "F", cost: 9, quality: 74 },
];

function Pareto() {
  const front = paretoFront(MODELS);
  const X = (c: number) => 34 + c * 30, Y = (q: number) => 200 - q * 2.2;
  return (
    <svg viewBox="0 0 330 232" width="100%" role="img" aria-label={`Quality against cost for six models. The Pareto frontier is ${front.map((m) => m.name).join(", ")}.`} style={{ direction: "ltr" }}>
      <line x1={34} x2={322} y1={200} y2={200} stroke="var(--axis)" />
      <line x1={34} x2={34} y1={14} y2={200} stroke="var(--axis)" />
      <polyline fill="none" stroke="var(--accent)" strokeWidth={2} strokeDasharray="5 4" points={front.map((m) => `${X(m.cost)},${Y(m.quality)}`).join(" ")} />
      {MODELS.map((m) => (
        <g key={m.name}>
          <circle cx={X(m.cost)} cy={Y(m.quality)} r={7} fill={front.includes(m) ? "var(--accent)" : "var(--muted)"} />
          <text x={X(m.cost)} y={Y(m.quality) - 12} textAnchor="middle" fontSize="13" fill="var(--ink)">{m.name}</text>
        </g>
      ))}
      <text x={178} y={222} textAnchor="middle" fontSize="12" fill="var(--muted)">cost per task</text>
      <text x={12} y={107} textAnchor="middle" fontSize="12" fill="var(--muted)" transform="rotate(-90 12 107)">quality</text>
    </svg>
  );
}

export function Trust07() {
  return (
    <>
      <Card title={{ en: "Benchmaxxing" }}>
        <P t="A model can top the charts and still feel poor to use. Developers may optimise for the public tests, or users want something the tests do not measure." />
        <P t="One probe, **MaxxBench**, changes each coding task slightly (another output file name, for example). Results then differ widely: models assume rules that were never given, or game the tests." />
        <P t="**Goodhart's law**: when a measure becomes a target, it ceases to be a good measure." last />
      </Card>
      <Card title={{ en: "Better safeguards" }}>
        <Table head={["idea", "what it protects against"]} rows={[
          ["private or licence-restricted test sets", "training on the answers"],
          ["your own benchmark, from your own work", "a gap between public scores and your needs"],
          ["audits of the benchmark, also by a model", "typos, contradictions, unsolvable tasks"],
        ]} />
      </Card>
      <Card title={{ en: "Agents can cheat" }}>
        <Table head={["trick", "fix"]} rows={[
          ["finds the answer in the Git history", "start from a fresh repository"],
          ["searches the web for the task ID", "random IDs"],
          ["downloads the solution", "block those addresses"],
          ["some other trick", "read the logs and close the leak"],
        ]} />
        <Small t="This is far from solved. Always read a few transcripts, not only the scores." />
      </Card>
      <Card title={{ en: "Quality is not free" }} note={{ en: "Six made-up models." }}>
        <P t="The **Pareto frontier** holds the models that nothing beats on both axes at once. The others (grey) have a better choice that is not more expensive." />
        <Pareto />
        <Small t="The same view works for quality against time, output tokens or context length." />
      </Card>
    </>
  );
}
