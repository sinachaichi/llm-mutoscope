import { Card } from "../../components/ui";
import { P, Small } from "../llms/kit";
import { Chip, Flow, Table } from "../rl/parts";
import { Tokens } from "./tokens";

export function Gap08() {
  return (
    <>
      <Card title={{ en: "A weaker training signal" }}>
        <Tokens label="autoregressive: every position is a target in one pass" t={["The", "teddy", "bear", "is", "reading"]} hot={[0, 1, 2, 3, 4]} />
        <Tokens label="diffusion: only the masked positions are" t={["The", "teddy", "_", "_", "reading"]} hot={[2, 3]} />
        <P t="With the same compute, AR models end up better. How much better is hard to say: the two losses (cross-entropy and ELBO) measure different things. Plotted naively, diffusion seems to need about 16 times more compute. Scoring its tokens **one by one in the order it would commit them** makes the comparison fairer, and the gap then looks much smaller." last />
      </Card>
      <Card title={{ en: "The best of both" }}>
        <P t="Diffusion writes many tokens fast; AR models write them better. **Speculative decoding** (session 5) combines them: a diffusion model drafts a whole block at once, and the AR model checks it in one pass." />
        <Flow><Chip tone="b">diffusion draft: “is cute and smart”</Chip><span>→</span><Chip tone="a">AR model verifies</Chip><span>→</span><Chip tone="c">output follows the AR model</Chip></Flow>
        <Small t="The result has the AR model's distribution, and arrives much faster." />
      </Card>
      <Card title={{ en: "Where things stand" }}>
        <Table head={["strengths", "open problems"]} rows={[
          ["much faster, up to about 10 times in vendors' reports", "training costs much more"],
          ["can fill in the middle of a text, useful for code", "methods made for AR models, such as post-training, must be adapted"],
          ["speed helps coding agents, which wait on the model", "combining both ways well"],
        ]} />
      </Card>
    </>
  );
}
