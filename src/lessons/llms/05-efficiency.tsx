import { useState } from "react";
import { Card, Rich, Tex } from "../../components/ui";
import { causalMask, countTrue, fullMask, kvBytes, windowGlobalMask, windowMask } from "../../lib/llm";
import { layerNorm } from "../../lib/math";
import { rmsNorm } from "../../lib/llm";
import { MaskGrid, P, Pill, Range, Small } from "./kit";

/* ---------- which pairs are computed ---------- */
function Masks() {
  const [k, setK] = useState<"full" | "causal" | "window" | "global">("window");
  const [w, setW] = useState(4);
  const n = 16;
  const m = k === "full" ? fullMask(n) : k === "causal" ? causalMask(n) : k === "window" ? windowMask(n, w) : windowGlobalMask(n, w, [0]);
  const c = countTrue(m);
  return (
    <Card title={{ en: "Try it: who reads whom" }} note={{ en: "Row: the token that reads. Column: the token it may read. 16 tokens." }}>
      <div className="row" style={{ gap: 8, marginBottom: 8 }}>
        <Pill on={k === "full"} onClick={() => setK("full")}>everyone reads everyone</Pill>
        <Pill on={k === "causal"} onClick={() => setK("causal")}>causal</Pill>
        <Pill on={k === "window"} onClick={() => setK("window")}>causal sliding window</Pill>
        <Pill on={k === "global"} onClick={() => setK("global")}>window + global token</Pill>
      </div>
      {(k === "window" || k === "global") && <Range label="window width" value={w} min={2} max={8} onChange={setW} />}
      <div style={{ marginTop: 8 }}><MaskGrid m={m} cell={24} labels={Array.from({ length: n }, (_, i) => (k === "global" && i === 0 ? "CLS" : String(i)))} /></div>
      <p style={{ marginTop: 8, marginBottom: 0 }}><Rich text={`Pairs computed: **${c}** of $${n}\\times${n}=${n * n}$ (**${((c / (n * n)) * 100).toFixed(0)}%**). Cost grows with the number of pairs: for a window of width $w$ it is about $n\\,w$ instead of $n^2$.`} /></p>
      <Small t={k === "global" ? "A few global tokens, such as the classification token, still see everything and are seen by everything, so information can cross the whole text in two hops." : "Nearby tokens are usually the most relevant, so the far-away pairs are dropped. Whether that costs anything is the next question."} />
    </Card>
  );
}

function Reach() {
  const [L, setL] = useState(3);
  const [w, setW] = useState(3);
  const n = 24, last = n - 1;
  const m = windowMask(n, w);
  const sets: Set<number>[] = [new Set([last])];
  for (let l = 1; l <= L; l++) sets.push(new Set([...sets[l - 1]].flatMap((a) => m[a].flatMap((v, j) => (v ? [j] : [])))));
  const cell = 14;
  return (
    <Card title={{ en: "Try it: limited windows, long reach" }} note={{ en: "Highlighted: the tokens whose information can reach the last token, layer by layer from the top." }}>
      <P t="A sliding window may look like the recurrent networks' weakness all over again, but the model has many layers stacked. A token reads its neighbours in the first layer, and those neighbours have already read theirs, so information travels further with each layer, like the receptive field of a convolutional network." />
      <div className="row"><Range label="layers" value={L} min={1} max={8} onChange={setL} /><Range label="window width $w$" value={w} min={2} max={6} onChange={setW} /></div>
      <svg viewBox={`0 0 ${n * cell + 70} ${(L + 1) * (cell + 4) + 6}`} width="100%" style={{ maxWidth: n * cell + 70, direction: "ltr", marginTop: 8 }}>
        {sets.map((s, l) => (
          <g key={l}>
            <text x={62} y={l * (cell + 4) + cell - 2} textAnchor="end" fontSize="12" fill="var(--muted)">{l === 0 ? "output" : l === L ? "input" : `layer ${L - l + 1}`}</text>
            {Array.from({ length: n }, (_, j) => <rect key={j} x={70 + j * cell} y={l * (cell + 4)} width={cell - 2} height={cell} rx={2} fill={s.has(j) ? (l === 0 ? "var(--accent2)" : "var(--accent)") : "var(--panel)"} stroke="var(--axis)" strokeWidth={0.6} />)}
          </g>
        ))}
      </svg>
      <p style={{ marginTop: 8, marginBottom: 0 }}><Rich text={`The last token can use information from up to **${Math.min(last, L * (w - 1))}** tokens back: $${L}\\times(${w}-1)=${L * (w - 1)}$.`} /></p>
    </Card>
  );
}

/* ---------- keys and values, and sharing them ---------- */
function Stored() {
  const [t, setT] = useState(5);
  const toks = ["A", "cute", "teddy", "bear", "is", "reading", "a", "book"];
  return (
    <Card title={{ en: "Try it: what is kept while generating" }} note={{ en: "While the model writes, each new token's query is compared with the keys of all earlier tokens." }}>
      <P t="When a model writes one token after another, every new token has to look at all the tokens before it. The **keys** and **values** of those earlier tokens never change, so they are computed once and stored instead of being recomputed at every step. The **query** is used once, by the current token, and then discarded. That is why only keys and values take memory." />
      <Range label="tokens generated so far" value={t} min={1} max={8} onChange={setT} />
      <div className="chips" dir="ltr" style={{ margin: "8px 0", alignItems: "flex-start" }}>
        {toks.slice(0, t).map((w, i) => (
          <div key={i} style={{ display: "grid", gap: 3, textAlign: "center" }}>
            <span className={"chip" + (i === t - 1 ? " new" : "")}>{w}</span>
            <span className="small" style={{ background: "color-mix(in srgb, var(--accent2) 24%, transparent)", borderRadius: 4 }}>key</span>
            <span className="small" style={{ background: "color-mix(in srgb, var(--accent) 24%, transparent)", borderRadius: 4 }}>value</span>
            {i === t - 1 && <span className="small" style={{ background: "var(--ink)", color: "var(--bg)", borderRadius: 4 }}>query</span>}
          </div>
        ))}
      </div>
      <Small t={`Stored now: **${t}** keys and **${t}** values (per head and per layer). Every token added makes the store one column longer.`} />
    </Card>
  );
}

const GROUPINGS: Record<string, { name: string; g: number; note: string }> = {
  mha: { name: "multi-head (MHA)", g: 8, note: "every query head has its own key and value head" },
  gqa: { name: "grouped-query (GQA)", g: 2, note: "queries are split into groups; each group shares one key and one value head" },
  mqa: { name: "multi-query (MQA)", g: 1, note: "all query heads share a single key and value head" },
};
function Sharing() {
  const [k, setK] = useState<keyof typeof GROUPINGS>("gqa");
  const [ctx, setCtx] = useState(13);
  const { g, note } = GROUPINGS[k];
  const h = 8, X = (i: number, c: number) => 30 + (i * 360) / (c - 1 || 1);
  const Xg = (j: number) => { const m = Array.from({ length: h }, (_, i) => i).filter((i) => Math.floor((i * g) / h) === j); return m.reduce((a, i) => a + X(i, h), 0) / m.length; };
  const tokens = Math.pow(2, ctx);
  const cfg = { layers: 32, dHead: 128, tokens, bytes: 2 };
  const gib = (x: number) => x / 1024 ** 3;
  const sizes = { mha: gib(kvBytes({ ...cfg, kvHeads: 32 })), gqa: gib(kvBytes({ ...cfg, kvHeads: 8 })), mqa: gib(kvBytes({ ...cfg, kvHeads: 1 })) };
  const mx = Math.max(...Object.values(sizes));
  return (
    <Card title={{ en: "Try it: share the keys and values" }} note={{ en: "Diagram: 8 query heads, schematic. Memory: a model with 32 layers, 32 query heads, 128 numbers per head, 16-bit numbers; GQA with 8 key/value heads." }}>
      <P t="Multi-head attention gives every head its own query, key and value projections, so every head stores its own keys and values. People noticed that the *queries* need not be shared but the *keys and values* can be: fewer of them means less memory to store, and little quality lost." />
      <div className="row" style={{ gap: 8, marginBottom: 6 }}>{(Object.keys(GROUPINGS) as (keyof typeof GROUPINGS)[]).map((x) => <Pill key={x} on={k === x} onClick={() => setK(x)}>{GROUPINGS[x].name}</Pill>)}</div>
      <svg viewBox="0 0 420 120" width="100%" style={{ maxWidth: 420, direction: "ltr" }}>
        {Array.from({ length: h }, (_, i) => { const j = Math.floor((i * g) / h); return <line key={"l" + i} x1={X(i, h)} y1={30} x2={Xg(j)} y2={88} stroke="var(--muted)" opacity={0.6} />; })}
        {Array.from({ length: h }, (_, i) => <circle key={"q" + i} cx={X(i, h)} cy={26} r={9} fill="var(--accent)" />)}
        {Array.from({ length: g }, (_, j) => <rect key={"k" + j} x={Xg(j) - 18} y={86} width={36} height={22} rx={5} fill="var(--accent2)" />)}
        <text x={4} y={14} fontSize="12" fill="var(--muted)">query heads</text>
        <text x={4} y={118} fontSize="12" fill="var(--muted)">key + value heads: {g}</text>
      </svg>
      <Small t={note} />
      <div className="small muted" dir="ltr" style={{ marginTop: 12 }}>memory for stored keys and values of one sequence, 32 layers, context {tokens.toLocaleString("en-US")} tokens</div>
      <Range label="context length, $2^x$ tokens with $x$" value={ctx} min={10} max={17} onChange={setCtx} />
      <div dir="ltr" style={{ marginTop: 6 }}>
        {(["mha", "gqa", "mqa"] as const).map((x) => (
          <div key={x} style={{ display: "grid", gridTemplateColumns: "110px 1fr 90px", gap: 8, alignItems: "center", margin: "3px 0" }}>
            <span className="small">{x.toUpperCase()} ({x === "mha" ? 32 : x === "gqa" ? 8 : 1} heads)</span>
            <div style={{ background: "var(--axis)", opacity: 1, borderRadius: 4, height: 12 }}><div style={{ width: `${(sizes[x] / mx) * 100}%`, background: x === k ? "var(--accent)" : "var(--muted)", height: 12, borderRadius: 4, minWidth: 2 }} /></div>
            <span className="small">{sizes[x] < 1 ? sizes[x].toFixed(2) : sizes[x].toFixed(1)} GiB</span>
          </div>
        ))}
      </div>
    </Card>
  );
}

/* ---------- normalisation ---------- */
function Placement() {
  const [pre, setPre] = useState(true);
  const box = (x: number, y: number, label: string, hot = false) => (
    <g key={label + y}><rect x={x} y={y} width={92} height={26} rx={6} fill={hot ? "color-mix(in srgb, var(--accent) 22%, var(--panel))" : "var(--panel)"} stroke="var(--axis)" /><text x={x + 46} y={y + 17} textAnchor="middle" fontSize="12" fill="var(--ink)">{label}</text></g>
  );
  return (
    <Card title={{ en: "Try it: where the normalisation sits" }}>
      <P t="The original Transformer adds the sub-layer's output to its input and then normalises the sum (**post-norm**). But a residual connection exists so that the input can pass through untouched and gradients can flow back along it, and post-norm puts the normalisation right on that path. Moving the normalisation before the sub-layer (**pre-norm**) leaves the path clean." />
      <div className="row" style={{ gap: 8, marginBottom: 6 }}><Pill on={!pre} onClick={() => setPre(false)}>post-norm</Pill><Pill on={pre} onClick={() => setPre(true)}>pre-norm</Pill></div>
      <svg viewBox="0 0 440 170" width="100%" style={{ maxWidth: 440, direction: "ltr" }}>
        <defs><marker id="arr" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto"><path d="M0,0 L6,3 L0,6 z" fill="var(--muted)" /></marker></defs>
        {pre ? (
          <>
            {box(80, 70, "normalise")}{box(210, 70, "sub-layer", true)}
            <line x1={20} y1={83} x2={80} y2={83} stroke="var(--muted)" markerEnd="url(#arr)" /><line x1={172} y1={83} x2={210} y2={83} stroke="var(--muted)" markerEnd="url(#arr)" />
            <line x1={302} y1={83} x2={338} y2={83} stroke="var(--muted)" markerEnd="url(#arr)" />
            <circle cx={350} cy={83} r={12} fill="var(--panel)" stroke="var(--accent)" strokeWidth={2} /><text x={350} y={88} textAnchor="middle" fontSize="15" fill="var(--ink)">+</text>
            <path d="M40,83 V30 H350 V71" fill="none" stroke="var(--accent)" strokeWidth={3} markerEnd="url(#arr)" />
            <line x1={362} y1={83} x2={425} y2={83} stroke="var(--muted)" markerEnd="url(#arr)" />
            <text x={60} y={22} fontSize="12" fill="var(--accent)">clean residual path: x goes straight to the sum</text>
          </>
        ) : (
          <>
            {box(80, 70, "sub-layer", true)}
            <line x1={20} y1={83} x2={80} y2={83} stroke="var(--muted)" markerEnd="url(#arr)" /><line x1={172} y1={83} x2={228} y2={83} stroke="var(--muted)" markerEnd="url(#arr)" />
            <circle cx={240} cy={83} r={12} fill="var(--panel)" stroke="var(--axis)" strokeWidth={2} /><text x={240} y={88} textAnchor="middle" fontSize="15" fill="var(--ink)">+</text>
            <path d="M40,83 V30 H240 V71" fill="none" stroke="var(--muted)" strokeWidth={2} markerEnd="url(#arr)" />
            <line x1={252} y1={83} x2={290} y2={83} stroke="var(--muted)" markerEnd="url(#arr)" />{box(290, 70, "normalise")}
            <line x1={382} y1={83} x2={425} y2={83} stroke="var(--muted)" markerEnd="url(#arr)" />
            <text x={10} y={22} fontSize="12" fill="var(--muted)">the sum is normalised, so the path is not clean</text>
          </>
        )}
        <text x={4} y={124} fontSize="12" fill="var(--muted)">x</text><text x={420} y={124} textAnchor="end" fontSize="12" fill="var(--muted)">output</text>
      </svg>
    </Card>
  );
}

function NormVsRms() {
  const [x, setX] = useState([3, 4, 5, 8]);
  const mean = x.reduce((s, v) => s + v, 0) / x.length;
  const ln = layerNorm(x), rn = rmsNorm(x);
  return (
    <Card title={{ en: "Try it: LayerNorm and RMSNorm" }} note={{ en: "Learned scale and bias set to 1 and 0 to keep the picture simple." }}>
      <Tex block>{"\\mathrm{LN}(x)=\\gamma\\odot\\frac{x-\\mu}{\\sigma}+\\beta\\qquad\\mathrm{RMSNorm}(x)=\\gamma\\odot\\frac{x}{\\mathrm{RMS}(x)},\\quad \\mathrm{RMS}(x)=\\sqrt{\\tfrac1d\\textstyle\\sum_i x_i^2}"}</Tex>
      <div className="row" style={{ marginTop: 6 }}>{x.map((v, i) => <Range key={i} label={`$x_${i + 1}$`} value={v} min={-6} max={10} step={0.5} onChange={(nv) => setX(x.map((o, j) => (j === i ? nv : o)))} />)}</div>
      <div style={{ overflowX: "auto", marginTop: 6 }}>
        <table className="mat" dir="ltr" style={{ width: "100%" }}>
          <thead><tr><th style={{ textAlign: "start" }} /><th>1</th><th>2</th><th>3</th><th>4</th></tr></thead>
          <tbody>
            <tr><th style={{ textAlign: "start" }}>input (mean {mean.toFixed(2)})</th>{x.map((v, i) => <td key={i}>{v}</td>)}</tr>
            <tr><th style={{ textAlign: "start" }}>LayerNorm</th>{ln.map((v, i) => <td key={i}>{v.toFixed(2)}</td>)}</tr>
            <tr><th style={{ textAlign: "start" }}>RMSNorm</th>{rn.map((v, i) => <td key={i}>{v.toFixed(2)}</td>)}</tr>
          </tbody>
        </table>
      </div>
      <Small t="LayerNorm re-centres (subtracts the mean) and rescales. RMSNorm only rescales, so it is cheaper and has one learned factor fewer, and works just as well in practice. When the mean is zero the two give the same result: set the inputs to 3, -3, 4, -4 to check." />
    </Card>
  );
}

function Summary() {
  const rows: [string, string, string][] = [
    ["Position", "sinusoids added to the input", "rotations of query and key (RoPE)"],
    ["Which tokens attend", "all of them, in every layer", "often a local sliding window in many layers"],
    ["Keys and values", "one set per head (MHA)", "shared across groups of heads (GQA)"],
    ["Normalisation", "post-norm with LayerNorm", "pre-norm with RMSNorm"],
  ];
  return (
    <Card title={{ en: "Then and now" }}>
      <div style={{ overflowX: "auto" }}>
        <table className="mat" style={{ width: "100%" }}>
          <thead><tr><th /><th>Original Transformer</th><th>Typical today</th></tr></thead>
          <tbody>{rows.map((r, i) => <tr key={i}><th style={{ textAlign: "start" }}>{r[0]}</th><td style={{ textAlign: "start" }}>{r[1]}</td><td style={{ textAlign: "start" }}>{r[2]}</td></tr>)}</tbody>
        </table>
      </div>
    </Card>
  );
}

export function Efficiency05() {
  return (
    <>
      <Card>
        <P t="Besides position, a few other pieces of the original block were reworked, for two reasons: attention gets expensive on long inputs, and very deep models are hard to train. This lesson goes through the changes that are in most models today." last />
      </Card>
      <Masks />
      <Reach />
      <Stored />
      <Sharing />
      <Placement />
      <NormVsRms />
      <Summary />
    </>
  );
}
