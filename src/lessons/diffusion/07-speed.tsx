import { useState } from "react";
import { Card } from "../../components/ui";
import { blockMask } from "../../lib/diffusion";
import { MaskGrid, P, Range, Small } from "../llms/kit";
import { Bar, Chip, Flow, Table } from "../rl/parts";

function Blocks() {
  const [b, setB] = useState(4);
  return (
    <Card title={{ en: "Try it: block diffusion" }}>
      <P t="Do far-away words really need to see each other in both directions? Cut the text into **blocks**: diffusion inside a block, one block after another." />
      <div className="row"><Range label="block size" value={b} min={1} max={12} onChange={setB} /></div>
      <MaskGrid m={blockMask(12, b)} />
      <Small t={b === 1 ? "Block size 1 is ordinary left-to-right generation." : b === 12 ? "One block is pure diffusion: everything sees everything." : "Left to right between blocks, both directions inside a block. Past blocks do not change, so they can be cached."} />
    </Card>
  );
}

export function Speed07() {
  return (
    <>
      <Card title={{ en: "Which is faster?" }}>
        <P t="An AR model needs one pass per **output token**. A diffusion model needs $T$ passes, a number we choose. But its passes are heavier: each one processes **all** positions, prompt included." />
        <div className="small muted">passes for a 500-token answer, with an illustrative T = 20</div>
        <Bar label="autoregressive" w={120} frac={1} text="500" tone="var(--accent2)" />
        <Bar label="diffusion" w={120} frac={20 / 500} text="20" />
        <Table head={["case", "likely winner"]} rows={[
          ["long answer", "diffusion"],
          ["short answer, long prompt", "autoregressive: it reuses its KV cache, diffusion redoes the prompt at every step"],
        ]} />
      </Card>
      <Card title={{ en: "Do not redo the prompt" }}>
        <P t="The prompt's internal representation changes little from step to step. So **cache** it and reuse it for several steps. It is an approximation, and quality stays about the same." last />
      </Card>
      <Blocks />
      <Card title={{ en: "Fewer steps" }}>
        <Flow><Chip tone="a">teacher: many small steps</Chip><span>→ teaches →</span><Chip tone="c">student: one big step to the same place</Chip></Flow>
        <Small t="This is **distillation**: the student learns to reproduce the distribution the teacher reaches after several steps." />
      </Card>
    </>
  );
}
