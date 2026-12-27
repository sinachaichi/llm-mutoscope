import { Card } from "../../components/ui";
import { P, Small } from "../llms/kit";
import { Chip, Flow, Table } from "../rl/parts";

export function Bias04() {
  return (
    <>
      <Card>
        <P t="A judge is a model, and it has habits that have nothing to do with quality." last />
      </Card>
      <Card title={{ en: "Position bias: the first one wins" }}>
        <Flow><Chip tone="a">A first</Chip><Chip>B second</Chip><span>→ judge picks</span><Chip tone="c">A</Chip></Flow>
        <Flow><Chip tone="a">B first</Chip><Chip>A second</Chip><span>→ judge picks</span><Chip tone="b">B</Chip></Flow>
        <P t="Same two answers, different winner. **Remedy**: ask in both orders and average (or change how the model encodes positions)." last />
      </Card>
      <Card title={{ en: "Verbosity bias: longer looks better" }}>
        <Flow><Chip tone="c">short and correct</Chip><Chip tone="b">long, mostly filler ← picked</Chip></Flow>
        <P t="**Remedy**: say in the guidelines that length is not quality, and show examples (few-shot)." last />
      </Card>
      <Card title={{ en: "Self-enhancement bias: it likes itself" }}>
        <Flow><Chip tone="c">excellent answer by a person</Chip><Chip tone="b">answer by the judge's own model ← picked</Chip></Flow>
        <P t="**Remedy**: do not let a model judge its own outputs." last />
      </Card>
      <Card title={{ en: "Good habits" }}>
        <Table head={["habit", "why"]} rows={[
          ["yes or no, not a 1 to 10 scale", "an easier and steadier decision"],
          ["reason first, then score", "the score follows from the reasoning"],
          ["compare with human labels", "shows how far to trust the judge"],
          ["make runs repeatable", "low temperature, or take the majority of several runs"],
        ]} />
        <Small t="The other habit is the remedies above: check for position, verbosity and self-enhancement bias." />
      </Card>
    </>
  );
}
