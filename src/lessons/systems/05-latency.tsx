import { useState } from "react";
import { Card, Rich, Tex, useNarrow } from "../../components/ui";
import { latency, roofline } from "../../lib/systems";
import { P, Range, Small } from "../llms/kit";
import { Chip, Flow } from "../rl/parts";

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
      <Tex block>{"\\begin{aligned}T_{\\text{request}}&=T_{\\text{queue}}+T_{\\text{prefill}}\\\\&\\quad+(O-1)\\,T_{\\text{per output token}}\\end{aligned}"}</Tex>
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

// H200 SXM: the datasheet's 1,979 TFLOPS (16-bit) is "with sparsity"; dense peak is half of it
const PEAK = 990, BW = 4.8;
function Roof() {
  const [e, setE] = useState(1);
  const I = Math.pow(10, e);
  const v = roofline(I, PEAK, BW);
  const ridge = PEAK / BW;
  const narrow = useNarrow();
  const W = narrow ? 330 : 520;
  const X = (x: number) => 50 + (Math.log10(x) / 4) * (W - 70);
  const Y = (y: number) => 200 - (Math.log10(y) / 3.5) * 175;
  return (
    <Card title={{ en: "Try it: the roofline" }} note={{ en: "Peak compute about 990 TFLOPS (16-bit, dense: half of the 1,979 that the H200 datasheet lists with sparsity) and bandwidth 4.8 TB/s. Both axes are logarithmic." }}>
      <P t="**Arithmetic intensity** $I$ is the work done per byte moved. The speed you get is limited by the memory or by the compute, whichever is lower:" />
      <Tex block>{"\\text{speed}=\\min\\big(\\text{peak compute},\\;I\\times\\text{bandwidth}\\big)"}</Tex>
      <svg role="img" aria-label="Roofline: speed rises with work per byte moved until it reaches the peak compute" viewBox={`0 0 ${W} 250`} width="100%" style={{ direction: "ltr" }}>
        <line x1={50} x2={W - 20} y1={200} y2={200} stroke="var(--axis)" />
        <line x1={50} x2={50} y1={15} y2={200} stroke="var(--axis)" />
        {[1, 10, 100, 1000, 10000].map((t) => <text key={t} x={X(t)} y={218} textAnchor="middle" fontSize="12" fill="var(--muted)">{t.toLocaleString("en-US")}</text>)}
        {[1, 10, 100, 1000].map((t) => <text key={t} x={44} y={Y(t) + 4} textAnchor="end" fontSize="12" fill="var(--muted)">{t}</text>)}
        <line x1={X(ridge)} x2={X(ridge)} y1={Y(PEAK)} y2={200} stroke="var(--axis)" strokeDasharray="4 4" />
        <polyline fill="none" stroke="var(--accent)" strokeWidth={3} points={`${X(1)},${Y(BW)} ${X(ridge)},${Y(PEAK)} ${X(10000)},${Y(PEAK)}`} />
        <circle cx={X(ridge)} cy={Y(PEAK)} r={4} fill="var(--accent)" />
        <circle cx={X(I)} cy={Y(v)} r={8} fill="var(--accent2)" />
        <text x={W / 2} y={240} textAnchor="middle" fontSize="12" fill="var(--muted)">work per byte moved (FLOPs/byte)</text>
        <text x={56} y={14} fontSize="12" fill="var(--muted)">TFLOPS</text>
        <text x={X(ridge) - 10} y={180} textAnchor="end" fontSize="13" fill="var(--ink)">memory bound</text>
        <text x={X(ridge) + 10} y={180} fontSize="13" fill="var(--ink)">compute bound</text>
      </svg>
      <Range label="intensity $I$" value={e} min={0} max={4} step={0.05} onChange={setE} show={Math.round(I).toLocaleString("en-US")} />
      <p style={{ marginBottom: 0 }}><Rich text={`**${v.toFixed(0)} TFLOPS**, ${I < ridge ? "**memory bound**: the compute units are waiting for data." : "**compute bound**: the chip is working flat out."} The ridge point is at about ${ridge.toFixed(0)} FLOPs/byte.`} /></p>
    </Card>
  );
}

function Phases() {
  const phase = (name: string, words: string[], tone: "a" | "c", bound: string) => (
    <div style={{ flex: "1 1 240px", textAlign: "center" }}>
      <div className="small"><b>{name}</b></div>
      <Flow>{words.map((w) => <Chip key={w} tone={tone}>{w}</Chip>)}</Flow>
      <div className="small muted">{bound}</div>
    </div>
  );
  return (
    <div className="row" style={{ alignItems: "flex-start", margin: "8px 0" }}>
      {phase("prefill: the whole prompt at once", ["A", "cute", "teddy", "bear", "is"], "c", "lots of work per byte: compute bound")}
      {phase("decoding: one new token per pass", ["reading"], "a", "all the weights are read for one token: memory bound")}
    </div>
  );
}

export function Latency05() {
  return (
    <>
      <Card title={{ en: "Three numbers to watch" }}>
        <P t="Now we move from training to **serving**." />
        <ul style={{ marginTop: 0 }}>
          <li><b>TTFT</b>: time to first token</li>
          <li><b>TPOT</b>: time per output token</li>
          <li><b>TTLT</b>: time to last token</li>
        </ul>
        <Small t="TTFT and TPOT show how healthy a system is. TTLT also depends on how long the model chooses to answer." />
      </Card>
      <Latency />
      <Roof />
      <Card title={{ en: "Prefill and decoding" }}>
        <Phases />
        <P t="**Prefill** processes all prompt tokens together. With a fused attention such as FlashAttention it should be limited by compute. **Decoding** makes one token at a time: the weights are read from memory for very little arithmetic. For one request at a time it is limited by **memory**; a large batch shares each weight read and moves towards the compute limit." last />
      </Card>
    </>
  );
}
