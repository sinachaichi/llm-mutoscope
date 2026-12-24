import { useState } from "react";
import { Card, l, Tex, Walkthrough } from "../../components/ui";
import { P, Pill, Range, Small } from "../llms/kit";
import { Chip, Flow, Stack, Table } from "../rl/parts";

function Gpu({ i }: { i: number }) {
  const box = (title: string, lines: string[], on: boolean, tone: string) => (
    <div style={{ border: `2px solid ${tone}`, background: `color-mix(in srgb, ${tone} 14%, var(--panel))`, borderRadius: 12, padding: "10px 14px", opacity: on ? 1 : 0.2, textAlign: "center", transition: "opacity .3s" }}>
      <b>{title}</b>
      {lines.map((x) => <div key={x} className="small">{x}</div>)}
    </div>
  );
  return (
    <Stack>
      <div className="small muted">one GPU</div>
      {box("HBM: high bandwidth memory", ["off the chip", "about 100 GB", "big but slow"], i >= 1, "var(--accent2)")}
      <div className="small" style={{ opacity: i >= 3 ? 1 : 0.2 }}>↕ about 1 TB/s: the narrow door</div>
      <Flow>
        {box("SRAM", ["on the chip", "about 100 MB", "small but fast"], i >= 2, "var(--accent3)")}
        {box("compute units", ["thousands of cores", "about 1,000 TFLOPS"], i >= 0, "var(--accent)")}
      </Flow>
    </Stack>
  );
}

const SIZES = [1, 8, 70, 100, 400];
function Fits() {
  const [p, setP] = useState(100);
  const [bytes, setBytes] = useState(2);
  const gb = p * bytes;
  const n = Math.ceil(gb / 141);
  return (
    <Card title={{ en: "Try it: do the weights even fit?" }} note={{ en: "An NVIDIA H200 has 141 GB of memory. Only the weights are counted here." }}>
      <Tex block>{"\\text{memory}=\\text{number of parameters}\\times\\text{bytes per parameter}"}</Tex>
      <div className="row" dir="ltr">
        {SIZES.map((s) => <Pill key={s} on={p === s} onClick={() => setP(s)}>{s}B parameters</Pill>)}
      </div>
      <Range label="bytes per parameter (2 = 16-bit float)" value={bytes} min={1} max={4} step={1} onChange={setBytes} />
      <div dir="ltr" style={{ display: "flex", flexWrap: "wrap", gap: 6, margin: "10px 0" }}>
        {Array.from({ length: n }, (_, i) => {
          const fill = Math.min(1, gb / 141 - i);
          return (
            <div key={i} style={{ width: 46, height: 46, border: "1.5px solid var(--axis)", borderRadius: 8, display: "flex", alignItems: "flex-end", overflow: "hidden" }}>
              <div style={{ width: "100%", height: `${fill * 100}%`, background: n > 1 ? "var(--accent2)" : "var(--accent)" }} />
            </div>
          );
        })}
      </div>
      <p style={{ marginBottom: 0 }}><b>{gb} GB</b> of weights: {n === 1 ? "fits on one GPU." : `needs at least ${n} GPUs.`}</p>
    </Card>
  );
}

export function Fit01() {
  return (
    <>
      <Card>
        <P t="A model with billions of parameters is mostly **matrix multiplications**, and GPUs are built for those: every element of a product can be computed in parallel. This session asks two questions: how do we make the model **fit**, and how do we make it **fast**?" last />
      </Card>
      <Walkthrough
        steps={[
          { text: l("The **compute units** do the arithmetic. Their speed is counted in **FLOPS**, floating point operations per second.") },
          { text: l("**HBM** holds the weights and large intermediate results. It is the memory size in a GPU's datasheet.") },
          { text: l("**SRAM** sits right next to the compute units. It is far faster, but tiny.") },
          { text: l("Data must travel from HBM to SRAM to be used. That trip is often what makes a program slow.") },
        ]}
        render={(i) => <Gpu i={i} />}
      />
      <Fits />
      <Card title={{ en: "Two words that look alike" }}>
        <Table head={["", "FLOPs", "FLOPS (or FLOP/s)"]} rows={[
          ["means", "a number of operations", "operations per second"],
          ["measures", "how much work a job is", "how fast a machine is"],
          ["example", <Tex>{"\\sim 10^{25}\\ \\text{to train an LLM}"}</Tex>, <Tex>{"\\sim 10^{12}\\ \\text{for a phone}"}</Tex>],
        ]} />
        <Small t="Lowercase $s$ is a plural. Capital $S$ is “per second”." />
      </Card>
      <Card title={{ en: "Training needs even more" }}>
        <Flow><Chip tone="a">weights</Chip><Chip tone="b">activations</Chip><Chip tone="b">gradients</Chip><Chip tone="b">optimizer state</Chip></Flow>
        <Small t="Weights are only the start. Training also keeps activations (they grow with sequence length and batch size), gradients, and the optimizer's own numbers." />
      </Card>
    </>
  );
}
