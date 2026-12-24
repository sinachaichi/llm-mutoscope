import { useState } from "react";
import { Card, l, Rich, Tex, Walkthrough } from "../../components/ui";
import { latency, roofline } from "../../lib/systems";
import { P, Range, Small } from "../llms/kit";
import { Chip, Flow, Stack } from "../rl/parts";

function Latency() {
  const [prompt, setPrompt] = useState(2000);
  const [out, setOut] = useState(200);
  const q = 0.2, per = 0.0002, tpot = 0.02;
  const r = latency(q, prompt, out, per, tpot);
  const parts = [
    { name: "queue", v: q, c: "var(--axis)" },
    { name: "prefill", v: prompt * per, c: "var(--accent3)" },
    { name: "decoding", v: (out - 1) * tpot, c: "var(--accent)" },
  ];
  return (
    <Card title={{ en: "Try it: where does the waiting go?" }} note={{ en: "Illustrative speeds: 0.2 s in the queue, 0.2 ms per prompt token, 20 ms per output token." }}>
      <Tex block>{"T_{\\text{request}}=T_{\\text{queue}}+T_{\\text{prefill}}+(O-1)\\,T_{\\text{per output token}}"}</Tex>
      <div dir="ltr" style={{ display: "flex", height: 34, borderRadius: 8, overflow: "hidden", border: "1px solid var(--line)" }}>
        {parts.map((p) => <div key={p.name} style={{ width: `${(p.v / r.ttlt) * 100}%`, background: p.c }} />)}
      </div>
      <div className="row small" dir="ltr">
        {parts.map((p) => <span key={p.name}><span style={{ display: "inline-block", width: 10, height: 10, borderRadius: 3, background: p.c, marginInlineEnd: 5 }} />{p.name} {p.v.toFixed(2)} s</span>)}
      </div>
      <div className="row">
        <Range label="prompt tokens" value={prompt} min={10} max={10000} step={10} onChange={setPrompt} />
        <Range label="output tokens $O$" value={out} min={10} max={10000} step={10} onChange={setOut} />
      </div>
      <p style={{ marginBottom: 0 }}><Rich text={`Time to first token **${r.ttft.toFixed(2)} s**, time to last token **${r.ttlt.toFixed(1)} s**.`} /></p>
      <Small t="Try 10,000 prompt tokens with 10 output tokens, then the reverse. The prompt is processed **in parallel**; the output comes **one token at a time**. That is also why providers charge more for output tokens." />
    </Card>
  );
}

const PEAK = 1979, BW = 4.8;
function Roof() {
  const [e, setE] = useState(1);
  const I = Math.pow(10, e);
  const v = roofline(I, PEAK, BW);
  const ridge = PEAK / BW;
  const X = (x: number) => 50 + (Math.log10(x) / 4) * 450;
  const Y = (y: number) => 200 - (Math.log10(y) / 3.5) * 175;
  return (
    <Card title={{ en: "Try it: the roofline" }} note={{ en: "Peak compute 1,979 TFLOPS (16-bit) and bandwidth 4.8 TB/s, from the H200 datasheet. Both axes are logarithmic." }}>
      <P t="**Arithmetic intensity** $I$ is the work done per byte moved. The speed you get is limited by the memory or by the compute, whichever is lower:" />
      <Tex block>{"\\text{speed}=\\min\\big(\\text{peak compute},\\;I\\times\\text{bandwidth}\\big)"}</Tex>
      <svg viewBox="0 0 520 250" width="100%" style={{ direction: "ltr" }}>
        <line x1={50} x2={500} y1={200} y2={200} stroke="var(--axis)" />
        <line x1={50} x2={50} y1={15} y2={200} stroke="var(--axis)" />
        {[1, 10, 100, 1000, 10000].map((t) => <text key={t} x={X(t)} y={218} textAnchor="middle" fontSize="12" fill="var(--muted)">{t.toLocaleString("en-US")}</text>)}
        {[1, 10, 100, 1000].map((t) => <text key={t} x={44} y={Y(t) + 4} textAnchor="end" fontSize="12" fill="var(--muted)">{t}</text>)}
        <line x1={X(ridge)} x2={X(ridge)} y1={Y(PEAK)} y2={200} stroke="var(--axis)" strokeDasharray="4 4" />
        <polyline fill="none" stroke="var(--accent)" strokeWidth={3} points={`${X(1)},${Y(BW)} ${X(ridge)},${Y(PEAK)} ${X(10000)},${Y(PEAK)}`} />
        <circle cx={X(ridge)} cy={Y(PEAK)} r={4} fill="var(--accent)" />
        <circle cx={X(I)} cy={Y(v)} r={8} fill="var(--accent2)" />
        <text x={270} y={240} textAnchor="middle" fontSize="12" fill="var(--muted)">work per byte moved (FLOPs/byte)</text>
        <text x={56} y={14} fontSize="12" fill="var(--muted)">TFLOPS</text>
        <text x={X(ridge) - 10} y={180} textAnchor="end" fontSize="13" fill="var(--ink)">memory bound</text>
        <text x={X(ridge) + 10} y={180} fontSize="13" fill="var(--ink)">compute bound</text>
      </svg>
      <Range label="intensity $I$" value={e} min={0} max={4} step={0.05} onChange={setE} show={Math.round(I).toLocaleString("en-US")} />
      <p style={{ marginBottom: 0 }}><Rich text={`**${v.toFixed(0)} TFLOPS**, ${I < ridge ? "**memory bound**: the compute units are waiting for data." : "**compute bound**: the chip is working flat out."} The ridge point is at about ${ridge.toFixed(0)} FLOPs/byte.`} /></p>
    </Card>
  );
}

function Phases({ i }: { i: number }) {
  return (
    <Stack>
      <div className="small"><b>prefill</b>: the whole prompt at once</div>
      <Flow>{["A", "cute", "teddy", "bear", "is"].map((w) => <Chip key={w} tone={i === 0 ? "c" : undefined}>{w}</Chip>)}</Flow>
      <div className="small"><b>decoding</b>: one new token per pass</div>
      <Flow>{["reading", "a", "book"].map((w, k) => <Chip key={w} tone={i === 1 && k === 0 ? "a" : undefined} dim={i < 1}>{w}</Chip>)}</Flow>
      <Chip tone={i === 0 ? "c" : "a"}>{i === 0 ? "lots of work per byte: compute bound" : "load all the weights for one token: memory bound"}</Chip>
    </Stack>
  );
}

export function Latency05() {
  return (
    <>
      <Card title={{ en: "Three numbers to watch" }}>
        <Flow><Chip tone="c">TTFT: time to first token</Chip><Chip tone="a">TPOT: time per output token</Chip><Chip>TTLT: time to last token</Chip></Flow>
        <Small t="Now we move from training to **serving**. TTFT and TPOT show how healthy a system is. TTLT also depends on how long the model chooses to answer." />
      </Card>
      <Latency />
      <Roof />
      <Walkthrough
        steps={[
          { text: l("**Prefill** processes all prompt tokens together. With a fused attention such as FlashAttention it should be limited by compute.") },
          { text: l("**Decoding** makes one token at a time: the weights are read from memory for very little arithmetic. It is limited by **memory**.") },
        ]}
        render={(i) => <Phases i={i} />}
      />
    </>
  );
}
