import { Card, l, Walkthrough } from "../../components/ui";
import { P, Small } from "../llms/kit";

const STAGES = [
  { name: "Pretraining", sub: "web, code, maths", ctx: "about 4K" },
  { name: "Mid-training", sub: "long documents", ctx: "up to 200K" },
  { name: "SFT", sub: "chat, reasoning, code", ctx: "" },
  { name: "Reasoning RL", sub: "maths, science, code", ctx: "" },
  { name: "Agentic RL", sub: "tools and tests", ctx: "" },
  { name: "General RL", sub: "helpfulness", ctx: "" },
  { name: "Distillation", sub: "keep old skills", ctx: "" },
];

function Line({ i }: { i: number }) {
  return (
    <svg viewBox="0 0 560 300" width="100%" style={{ direction: "ltr" }}>
      {STAGES.map((s, k) => {
        const y = 6 + k * 42;
        return (
          <g key={s.name} opacity={k <= i ? 1 : 0.25}>
            <rect x={150} y={y} width={230} height={32} rx={8} fill={k === i ? "var(--accent)" : "var(--panel)"} stroke="var(--axis)" />
            <text x={265} y={y + 21} textAnchor="middle" fontSize="12" fill={k === i ? "#fff" : "var(--ink)"}>{s.name}: {s.sub}</text>
            {k < STAGES.length - 1 && <text x={265} y={y + 41} textAnchor="middle" fontSize="12" fill="var(--muted)">↓</text>}
            {s.ctx && <text x={140} y={y + 21} textAnchor="end" fontSize="12" fill="var(--muted)">context {s.ctx}</text>}
          </g>
        );
      })}
      <g opacity={i === 6 ? 1 : 0}>
        <path d="M 380 106 C 460 120, 460 250, 384 268" fill="none" stroke="var(--accent2)" strokeWidth={2} strokeDasharray="4 3" />
        <path d="M 380 148 C 430 160, 430 250, 384 268" fill="none" stroke="var(--accent2)" strokeWidth={2} strokeDasharray="4 3" />
        <text x={466} y={190} fontSize="12" fill="var(--accent2)">earlier</text>
        <text x={466} y={206} fontSize="12" fill="var(--accent2)">checkpoints</text>
        <text x={466} y={222} fontSize="12" fill="var(--accent2)">as teachers</text>
      </g>
    </svg>
  );
}

export function Pipeline08() {
  return (
    <>
      <Card>
        <P t="**GLM-5** (2026) is a strong open-weight model whose technical report describes its recipe. Every idea of this session shows up in it." last />
      </Card>
      <Walkthrough
        steps={[
          { text: l("**Pretraining** in two phases: first broad web text to learn language, then more code and reasoning data. Sequences of about 4K tokens, concatenated and chunked.") },
          { text: l("**Mid-training** extends the context in several steps up to 200K: code with its issues and changes, whole books, synthetic facts hidden in the middle and asked about later. Documents are packed best-fit.") },
          { text: l("**SFT**: general chat, and a lot of reasoning and coding data, including the reasoning that leads to each tool call, kept between *think* tokens. The loss is only on the assistant's part.") },
          { text: l("**Reasoning RL**: problems with checkable answers, such as competition maths.") },
          { text: l("**Agentic RL**: the model works inside a harness with tools, and success is checked, for example a failing test that now passes.") },
          { text: l("**General RL**: correctness in following instructions, the quality of each task, and helpfulness as judged by expert curators.") },
          { text: l("Each new objective can erase old skills: **catastrophic forgetting**. So a last on-policy distillation uses earlier checkpoints (after SFT and after the first RL stage) as teachers.") },
        ]}
        render={(i) => <Line i={i} />}
      />
      <Card title={{ en: "Read reports critically" }}>
        <P t="Open reports are detailed but do not spell out all their data. Some providers have complained that others distil their models' outputs, which would not appear in a paper." last />
        <Small t="One visible effect of strong reasoning training: coding agents need less scaffolding around the model." />
      </Card>
    </>
  );
}
