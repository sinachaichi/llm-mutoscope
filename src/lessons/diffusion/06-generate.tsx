import { Card } from "../../components/ui";
import { P, Small } from "../llms/kit";
import { Table } from "../rl/parts";
import { Tokens } from "./tokens";

export function Generate06() {
  return (
    <>
      <Card title={{ en: "Generating: coarse to fine" }}>
        <P t="Start with **only masks**. At each step the model guesses every masked position, we **commit** (keep) some guesses and mask the rest again. Green marks what was just committed." />
        <Tokens label="start" t={["_", "_", "_", "_", "_", "_"]} />
        <Tokens label="step 1" t={["A", "_", "_", "is", "_", "[EOS]"]} hot={[0, 3, 5]} />
        <Tokens label="step 2" t={["A", "_", "bear", "is", "reading", "[EOS]"]} hot={[2, 4]} />
        <Tokens label="step 3" t={["A", "cute", "bear", "is", "reading", "[EOS]"]} hot={[1]} />
        <Small t="Three passes for six tokens. The number of steps is chosen by us, not by the length of the text." />
      </Card>
      <Card title={{ en: "Is this just BERT?" }}>
        <Table head={["", "BERT (session 2)", "masked diffusion"]} rows={[
          ["goal", "a representation of the text", "writing text"],
          ["share masked in training", "fixed, 15%", "drawn anew, from 0 to 100%"],
          ["passes when used", "one", "many, step by step"],
        ]} />
      </Card>
      <Card title={{ en: "Too few steps: guesses that clash" }}>
        <P t="Positions filled in the same step are chosen independently. Each can be fine alone and wrong together:" />
        <Tokens t={["The", "teddy", "bears", "is", "reading"]} hot={[2, 3]} />
        <P t="The fix is **remasking**: allow a committed token to be masked and predicted again. But which one?" />
        <Table head={["method", "what it masks again", "weakness"]} rows={[
          ["ReMDM", "some committed tokens, chosen without looking", "may remove a good word and keep the clash"],
          ["ReMDM-conf", "the tokens that had the lowest probability when chosen", "the context has changed since then"],
          ["PRISM", "the tokens that are unlikely given the current context", "the model is fine-tuned to judge this"],
        ]} />
      </Card>
    </>
  );
}
