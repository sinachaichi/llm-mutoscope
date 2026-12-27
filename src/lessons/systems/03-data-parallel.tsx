import { useState } from "react";
import { Card } from "../../components/ui";
import { trainingMemory } from "../../lib/systems";
import { P, Pill, Range, Small } from "../llms/kit";
import { Chip, Stack } from "../rl/parts";

function Dp() {
  return (
    <Stack>
      <Chip tone="c">one batch of data, divided into three parts</Chip>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(3, minmax(0, 1fr))", gap: 6, width: "100%", maxWidth: 440, textAlign: "center" }}>
        {[1, 2, 3].map((g) => (
          <div key={g} className="small" style={{ border: "1.5px solid var(--axis)", borderRadius: 10, padding: "8px 2px", display: "flex", flexDirection: "column", alignItems: "center", gap: 8 }}>
            <b>GPU {g}</b>
            <Chip tone="c">part {g}</Chip>
            <Chip tone="a">model</Chip>
            <Chip tone="b">grad {g}</Chip>
          </div>
        ))}
      </div>
      <Chip tone="b">⇄ average the gradients</Chip>
    </Stack>
  );
}

const COLORS = { optimizer: "var(--accent3)", gradients: "var(--accent)", parameters: "var(--accent2)" };
function Zero() {
  const [z, setZ] = useState<0 | 1 | 2 | 3>(0);
  const [n, setN] = useState(8);
  const m = trainingMemory(100, 2, n, z);
  const keys = ["optimizer", "gradients", "parameters"] as const;
  const total = keys.reduce((s, k) => s + m[k], 0);
  return (
    <Card title={{ en: "Try it: ZeRO, stop storing copies" }} note={{ en: "A 100-billion-parameter model in 16-bit numbers, with the Adam optimizer (two extra numbers per parameter, assumed 16-bit too). Activations are not counted." }}>
      <P t="With plain data parallelism, every GPU holds **everything**. **ZeRO** (Zero Redundancy Optimizer) splits the copies across the GPUs, one kind at a time:" />
      <div className="row" dir="ltr">
        {(["no sharding", "ZeRO-1", "ZeRO-2", "ZeRO-3"] as const).map((name, k) => <Pill key={name} on={z === k} onClick={() => setZ(k as 0 | 1 | 2 | 3)}>{name}</Pill>)}
      </div>
      <Range label="number of GPUs" value={n} min={2} max={64} step={2} onChange={setN} />
      <div dir="ltr" style={{ display: "flex", height: 34, borderRadius: 8, overflow: "hidden", border: "1px solid var(--line)", margin: "10px 0 6px" }}>
        {keys.map((k) => <div key={k} style={{ width: `${(m[k] / 800) * 100}%`, background: COLORS[k], transition: "width .3s" }} />)}
      </div>
      <div className="row small" dir="ltr">
        {keys.map((k) => (
          <span key={k}><span style={{ display: "inline-block", width: 10, height: 10, borderRadius: 3, background: COLORS[k], marginInlineEnd: 5 }} />{k} {m[k].toFixed(0)} GB</span>
        ))}
      </div>
      <p style={{ marginBottom: 0 }}>Per GPU: <b>{total.toFixed(0)} GB</b></p>
      <Small t="The price is **communication**: with ZeRO-3 a GPU must fetch the parameters it does not hold before it can use them." />
    </Card>
  );
}

export function DataParallel03() {
  return (
    <>
      <Card>
        <P t="One GPU is not enough, so we use many. The first way is to split the **data**: this is **data parallelism (DP)**." last />
      </Card>
      <Card title={{ en: "Split the data" }}>
        <Dp />
        <P t="Every GPU gets its own **copy of the model**, and the batch is divided among them. Each runs its own forward and backward pass, producing its own gradient (grad). The GPUs then **communicate** to combine the gradients, so every copy updates the same way and all copies stay identical." last />
      </Card>
      <Zero />
      <Card title={{ en: "Is this model parallelism?" }}>
        <P t="No. In ZeRO only the storage is shared out: each GPU still computes the whole model on its data. Splitting the **computation** of the model is a different idea, and the next lesson." last />
      </Card>
    </>
  );
}
