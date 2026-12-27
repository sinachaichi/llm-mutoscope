import { Card, Tex } from "../../components/ui";
import { P, Small } from "../llms/kit";
import { Table } from "../rl/parts";
import { Tokens } from "./tokens";

export function Training05() {
  return (
    <>
      <Card title={{ en: "Training: fill the blanks" }}>
        <Tokens label="1. take a clean text" t={["A", "teddy", "bear", "is", "reading", "."]} />
        <Tokens label="2. draw a noise level t and mask that share of tokens" t={["A", "_", "bear", "is", "_", "."]} />
        <Tokens label="3. predict the masked tokens, all at once" t={["A", "teddy", "bear", "is", "reading", "."]} hot={[1, 4]} />
        <Tex block>{"\\mathcal L(\\theta)=-\\,\\mathbb E\\Big[\\frac1t\\sum_{i:\\,x_t^i=\\text{[MASK]}}\\log\\pi_\\theta\\big(x_0^i\\mid x_t,t\\big)\\Big]"}</Tex>
        <Small t="$x_0$: clean text. $x_t$: masked text. $\pi_\theta$: the model's probabilities. The factor $1/t$ weighs a text with few masks and one with many on a similar scale." />
      </Card>
      <Card title={{ en: "Where that loss comes from" }}>
        <P t="What we really want is to make real text probable: **maximise** $\log p_\theta(x_0)$. That needs a sum over every possible noisy path, which is too large. So we work with a lower bound, the **ELBO** (evidence lower bound):" />
        <Tex block>{"\\log p_\\theta(x_0)\\ge\\mathbb E_{q}\\Big[\\log\\frac{p_\\theta(x_{0:T})}{q(x_{1:T}\\mid x_0)}\\Big]"}</Tex>
        <Table head={["step", "what happens"]} rows={[
          ["1. bound", "Jensen's inequality turns the hard sum into this average over noising paths q"],
          ["2. expand", "the bound splits into one term per step, each a KL divergence (a distance between two distributions)"],
          ["3. simplify", "with masking, a token that is already visible is known for certain, so only masked positions remain"],
          ["4. result", "each KL becomes “how likely is the right token”, the loss above"],
        ]} />
        <Small t="The end result is the cross-entropy we know, counted only on the masked positions." />
      </Card>
    </>
  );
}
