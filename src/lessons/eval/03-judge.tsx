import { Card } from "../../components/ui";
import { P, Small } from "../llms/kit";
import { Chip, Flow, Stack, Table } from "../rl/parts";

const PROMPT = `Evaluate how relevant the model's answer is to the user's prompt.
Prompt: {prompt}
Model Response: {model_response}
Return:
- Rationale (1-2 sentences)
- Score: 1 if mostly relevant, 0 if mostly irrelevant.`;

const SCHEMA = `class Response:
    rationale: str
    score: Literal[0, 1]`;

const Code = ({ t }: { t: string }) => <pre dir="ltr" style={{ overflowX: "auto", fontSize: ".82rem", whiteSpace: "pre-wrap" }}><code>{t}</code></pre>;

export function Judge03() {
  return (
    <>
      <Card>
        <P t="Word overlap cannot read meaning. A language model can, so we ask one to grade: **LLM-as-a-Judge**." />
        <Stack>
          <Flow><Chip tone="b">prompt</Chip><Chip tone="b">model's answer</Chip><Chip tone="b">criteria</Chip></Flow>
          <div className="small muted">↓</div>
          <Chip tone="a">judge model</Chip>
          <div className="small muted">↓</div>
          <Flow><Chip tone="c">rationale: “direct explanation, on topic”</Chip><Chip tone="c">score: PASS</Chip></Flow>
        </Stack>
      </Card>
      <Card title={{ en: "Why it helps" }}>
        <ul style={{ marginBottom: 0 }}>
          <li>No reference answer is needed.</li>
          <li>Different wording is not punished.</li>
          <li>The same setup works for many tasks: change the criteria.</li>
          <li>The <b>reason</b> for a score can be read and checked.</li>
        </ul>
      </Card>
      <Card title={{ en: "What the judge is told" }}>
        <Code t={PROMPT} />
        <P t="A program must read the result, so the output format is forced with the provider's **structured output**: describe the shape and pass it with the call." />
        <Code t={SCHEMA} />
      </Card>
      <Card title={{ en: "A judge must be tested too" }}>
        <Table head={["step", "what to do"]} rows={[
          ["1. label", "people grade a set of outputs"],
          ["2. baseline", "run a first judge prompt and compare with the labels"],
          ["3. improve", "study where they disagree, change the prompt, run again"],
          ["4. use", "keep the prompt that agrees best"],
        ]} />
        <Small t="Ratings by people do not disappear. The workflow changes from “people rate everything” to “people rate a sample that checks the judge”." />
      </Card>
      <Card title={{ en: "Does a decision need text?" }}>
        <Small t="A newer line of work asks whether a model that only has to decide needs to write at all, and builds “decision models” for that." />
      </Card>
    </>
  );
}
