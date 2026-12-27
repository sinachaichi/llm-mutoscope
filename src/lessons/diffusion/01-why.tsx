import { Card } from "../../components/ui";
import { P, Small } from "../llms/kit";
import { Chip, Flow, Table } from "../rl/parts";
import { Tokens } from "./tokens";

export function WhyDiffusion01() {
  return (
    <>
      <Card title={{ en: "One token at a time" }}>
        <P t="Every text model so far writes the **next token**, adds it to the input and repeats. This is **autoregressive** (AR) generation. A text of $N$ tokens needs $N$ passes through the model." />
        <Tokens label="pass 1" t={["A"]} hot={[0]} />
        <Tokens label="pass 2" t={["A", "teddy"]} hot={[1]} />
        <Tokens label="pass 3" t={["A", "teddy", "bear"]} hot={[2]} />
      </Card>
      <Card title={{ en: "Three limits" }}>
        <Table head={["limit", "why"]} rows={[
          ["slow", "the passes must happen one after another"],
          ["left to right", "a word cannot be written with the words after it already in view"],
          ["errors travel", "a bad early token stays, and everything after builds on it"],
        ]} />
      </Card>
      <Card title={{ en: "Another way: from a draft to the final text" }}>
        <P t="Preparing a speech, we do not write it word by word. We sketch the whole thing and then improve it." />
        <Flow><Chip>rough outline: intro, topic, end</Chip><span>→</span><Chip tone="a">better draft</Chip><span>→</span><Chip tone="c">final speech</Chip></Flow>
        <P t="**Diffusion** models work like this: they start from noise and clean it up over a few steps, with the **whole** output in view." last />
        <Small t="The network looks like the encoder-only models of session 2, where every position sees every other. What changes is how it is trained and used: to write text, not only to describe it." />
      </Card>
    </>
  );
}
