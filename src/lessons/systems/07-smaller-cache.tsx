import { useState } from "react";
import { Card, l, Rich, Tex, Walkthrough } from "../../components/ui";
import { kvBytes, latentBytes } from "../../lib/systems";
import { P, Pill, Range, Small } from "../llms/kit";
import { Bar, Chip, Flow, Stack } from "../rl/parts";

const H = 24;
function Size() {
  const [g, setG] = useState(8);
  const [n, setN] = useState(32000);
  const full = kvBytes(32, H, 128, n);
  const gqa = kvBytes(32, g, 128, n);
  const mla = latentBytes(32, 512, n);
  const gb = (x: number) => `${(x / 1e9).toFixed(2)} GB`;
  return (
    <Card title={{ en: "Try it: how big is one conversation's cache?" }} note={{ en: "A made-up model: 32 layers, 24 query heads of size 128, 16-bit numbers, and a latent vector of 512 numbers." }}>
      <Tex block>{"\\text{bytes}=2\\times\\text{layers}\\times G\\times d_{\\text{head}}\\times\\text{tokens}\\times 2"}</Tex>
      <div className="row" dir="ltr">
        {[{ g: H, name: "MHA (G = 24)" }, { g: 8, name: "GQA (G = 8)" }, { g: 2, name: "GQA (G = 2)" }, { g: 1, name: "MQA (G = 1)" }].map((o) => <Pill key={o.g} on={g === o.g} onClick={() => setG(o.g)}>{o.name}</Pill>)}
      </div>
      <Range label="tokens in the conversation" value={n} min={1000} max={128000} step={1000} onChange={setN} />
      <Bar label="one key/value head per query head" frac={1} text={gb(full)} tone="var(--axis)" />
      <Bar label={`${g} key/value head${g > 1 ? "s" : ""}`} frac={gqa / full} text={gb(gqa)} />
      <Bar label="latent attention (MLA)" frac={mla / full} text={gb(mla)} tone="var(--accent3)" />
      <p style={{ marginBottom: 0 }}><Rich text={`Sharing heads saves **${((1 - gqa / full) * 100).toFixed(0)}%**.`} /></p>
      <Small t="One key/value head for all (**MQA**) saves the most but usually loses quality. Grouped-query attention is the middle way; in practice $G$ is chosen by experiments." />
    </Card>
  );
}

function Latent({ i }: { i: number }) {
  return (
    <Stack>
      <Chip>token vector of “teddy bear”</Chip>
      <div className="small muted">↓ one shared compression</div>
      <Chip tone="c">short latent vector: the only thing stored</Chip>
      <div className="small muted" style={{ visibility: i >= 1 ? "visible" : "hidden" }}>↓ expand again when needed</div>
      <div style={{ visibility: i >= 1 ? "visible" : "hidden" }}><Flow><Chip tone="a">keys for all heads</Chip><Chip tone="b">values for all heads</Chip></Flow></div>
    </Stack>
  );
}

export function SmallerCache07() {
  return (
    <>
      <Card>
        <P t="Blocks fix the waste. Two more ideas shrink the cache itself: **fewer** vectors and **shorter** vectors." last />
      </Card>
      <Size />
      <Walkthrough
        steps={[
          { text: l("**Multi-head latent attention (MLA)** compresses each token into one short vector with a matrix shared by keys and values.") },
          { text: l("Other trained matrices rebuild the keys and values of every head from it. Like LoRA, it writes a big matrix as two thin ones.") },
        ]}
        render={(i) => <Latent i={i} />}
      />
      <Card title={{ en: "So far: making the cache fit" }}>
        <Flow><Chip tone="a">fragmented → PagedAttention</Chip><Chip tone="b">too many vectors → GQA</Chip><Chip tone="c">too long → MLA</Chip></Flow>
      </Card>
    </>
  );
}
