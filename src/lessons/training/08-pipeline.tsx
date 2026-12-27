import { Card, Rich } from "../../components/ui";
import { P, Small } from "../llms/kit";

const STAGES = [
  "**Pretraining** in two phases: first broad web text to learn language, then more code and reasoning data. Sequences of about 4K tokens, concatenated and chunked.",
  "**Mid-training** extends the context in several steps up to 200K: code with its issues and changes, whole books, synthetic facts hidden in the middle and asked about later. Documents are packed best-fit.",
  "**SFT**: general chat, and a lot of reasoning and coding data, including the reasoning that leads to each tool call, kept between *think* tokens. The loss is only on the assistant's part.",
  "**Reasoning RL**: problems with checkable answers, such as competition maths.",
  "**Agentic RL**: the model works inside a harness with tools, and success is checked, for example a failing test that now passes.",
  "**General RL**: correctness in following instructions, the quality of each task, and helpfulness as judged by expert curators.",
  "Each new objective can erase old skills: **catastrophic forgetting**. So a last on-policy distillation uses earlier checkpoints (after SFT and after the first RL stage) as teachers.",
];

export function Pipeline08() {
  return (
    <>
      <Card>
        <P t="**GLM-5** (2026) is a strong open-weight model whose technical report describes its recipe. Every idea of this session shows up in it." last />
      </Card>
      <Card title={{ en: "The recipe, stage by stage" }}>
        <ol style={{ margin: 0, paddingInlineStart: 22, display: "grid", gap: 10 }}>
          {STAGES.map((s) => <li key={s}><Rich text={s} /></li>)}
        </ol>
      </Card>
      <Card title={{ en: "Read reports critically" }}>
        <P t="Open reports are detailed but do not spell out all their data. Some providers have complained that others distil their models' outputs, which would not appear in a paper." last />
        <Small t="One visible effect of strong reasoning training: coding agents need less scaffolding around the model." />
      </Card>
    </>
  );
}
