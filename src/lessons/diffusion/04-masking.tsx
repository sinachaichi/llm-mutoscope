import { useState } from "react";
import { Card, Tex } from "../../components/ui";
import { maskAt } from "../../lib/diffusion";
import { P, Range, Small } from "../llms/kit";
import { Table } from "../rl/parts";
import { Tokens } from "./tokens";

const TEXT = ["[BOS]", "A", "teddy", "bear", "is", "reading", "[EOS]"];
const DRAWS = [0.93, 0.81, 0.62, 0.33, 0.21, 0.07, 0.48]; // one random draw per token, fixed here

function Noise() {
  const [t, setT] = useState(0);
  const m = maskAt(DRAWS, t);
  return (
    <Card title={{ en: "Try it: turn up the noise" }} note={{ en: "The random draw of each token is fixed here, so the slider always masks in the same order." }}>
      <div className="row"><Range label="noise level $t$" value={t} min={0} max={1} step={0.05} onChange={setT} show={t.toFixed(2)} /></div>
      <Tokens t={TEXT.map((w, i) => (m[i] ? "_" : w))} />
      <Small t={`${m.filter(Boolean).length} of ${TEXT.length} tokens are masked. A masked token never comes back while the noise grows.`} />
    </Card>
  );
}

export function Masking04() {
  return (
    <>
      <Card title={{ en: "Noise for tokens" }}>
        <P t="**Discrete diffusion** stays with tokens. A table of probabilities, the **transition matrix**, says what each token may turn into at each step. The most used choice is the simplest: a token either stays, or becomes a special `[MASK]`." />
        <Table head={["from ↓ to →", "A", "bear", "[MASK]"]} rows={[
          ["A", "1 − β", "0", "β"],
          ["bear", "0", "1 − β", "β"],
          ["[MASK]", "0", "0", "1"],
        ]} />
        <Small t="The last row says that a mask stays a mask: an **absorbing state**. $\beta$ is the chance of being masked in one step." />
      </Card>
      <Card title={{ en: "Jumping to any step" }}>
        <P t="The chance that a token has survived all steps up to $t$ is the product of the single-step chances:" />
        <Tex block>{"\\alpha_t=\\prod_{k=1}^{t}(1-\\beta_k)"}</Tex>
        <P t="So we never simulate the steps one by one. We rescale $t$ to run from 0 (clean) to 1 (all noise) and set $\alpha_t=1-t$: each token is masked with probability $t$." last />
      </Card>
      <Noise />
    </>
  );
}
