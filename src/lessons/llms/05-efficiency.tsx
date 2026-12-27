import { Fragment, useState } from "react";
import { Card, Rich, Tex, TexRow, useNarrow } from "../../components/ui";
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
      <Small t={k === "global" ? "This pattern comes from encoder models, so the window looks both ways. A few global tokens, such as the classification token, see everything and are seen by everything, so information can cross the whole text in two hops." : "Nearby tokens are usually the most relevant, so the far-away pairs are dropped. Whether that costs anything is the next question."} />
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
  const cell = useNarrow() ? 9 : 14;
  return (
    <Card title={{ en: "Try it: limited windows, long reach" }} note={{ en: "Highlighted: the tokens whose information can reach the last token, layer by layer from the top." }}>
      <P t="A sliding window may look like the recurrent networks' weakness all over again, but the model has many layers stacked. A token reads its neighbours in the first layer, and those neighbours have already read theirs, so information travels further with each layer, like the receptive field of a convolutional network." />
      <div className="row"><Range label="layers" value={L} min={1} max={8} onChange={setL} /><Range label="window width $w$" value={w} min={2} max={6} onChange={setW} /></div>
      <svg role="img" aria-label={`${L} layers with window ${w}: the last token can use information from up to ${Math.min(last, L * (w - 1))} tokens back`} viewBox={`0 0 ${n * cell + 70} ${(L + 1) * (cell + 4) + 6}`} width="100%" style={{ maxWidth: n * cell + 70, direction: "ltr", marginTop: 8 }}>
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
  const t = 5;
  const toks = ["A", "cute", "teddy", "bear", "is", "reading", "a", "book"];
  return (
    <Card title={{ en: "What is kept while generating" }} note={{ en: "While the model writes, each new token's query is compared with the keys of all earlier tokens." }}>
      <P t="When a model writes one token after another, every new token has to look at all the tokens before it. The **keys** and **values** of those earlier tokens never change, so they are computed once and stored instead of being recomputed at every step. The **query** is used once, by the current token, and then discarded. That is why only keys and values take memory." />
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
      <Small t={`After ${t} tokens, ${t} keys and ${t} values are stored (per head and per layer). Every token added makes the store one column longer.`} />
    </Card>
  );
}

const GROUPINGS = [
  { id: "mha", name: "multi-head (MHA)", g: 8, kvHeads: 32, note: "every query head has its own key and value head" },
  { id: "gqa", name: "grouped-query (GQA)", g: 2, kvHeads: 8, note: "each group of query heads shares one key and value head" },
  { id: "mqa", name: "multi-query (MQA)", g: 1, kvHeads: 1, note: "all query heads share a single key and value head" },
];
function HeadDiagram({ g }: { g: number }) {
  const h = 8, X = (i: number) => 14 + i * 24;
  const Xg = (j: number) => { const m = Array.from({ length: h }, (_, i) => i).filter((i) => Math.floor((i * g) / h) === j); return m.reduce((a, i) => a + X(i), 0) / m.length; };
  return (
    <svg role="img" aria-label={`8 query heads connected to ${g} key and value ${g === 1 ? "head" : "heads"}`} viewBox="0 0 196 92" width="100%" style={{ maxWidth: 220, direction: "ltr" }}>
      {Array.from({ length: h }, (_, i) => <line key={"l" + i} x1={X(i)} y1={18} x2={Xg(Math.floor((i * g) / h))} y2={66} stroke="var(--muted)" opacity={0.6} />)}
      {Array.from({ length: h }, (_, i) => <circle key={"q" + i} cx={X(i)} cy={14} r={8} fill="var(--accent)" />)}
      {Array.from({ length: g }, (_, j) => <rect key={"k" + j} x={Xg(j) - 11} y={64} width={22} height={20} rx={4} fill="var(--accent2)" />)}
    </svg>
  );
}
function Sharing() {
  const gib = (x: number) => x / 1024 ** 3;
  const size = (kvHeads: number) => gib(kvBytes({ layers: 32, dHead: 128, tokens: 8192, bytes: 2, kvHeads }));
  const mx = size(32);
  return (
    <Card title={{ en: "Share the keys and values" }} note={{ en: "Diagrams: 8 query heads (circles) and their key and value heads (boxes), schematic. Memory: 32 layers, 32 query heads, 128 numbers per head, 16-bit numbers; GQA with 8 key/value heads." }}>
      <P t="Multi-head attention gives every head its own query, key and value projections, so every head stores its own keys and values. People noticed that heads can share: each keeps its own *query*, but several can use the same *keys and values*. Fewer of them means less memory to store, usually for a small loss in quality." />
      <div className="row" style={{ justifyContent: "center", alignItems: "flex-start", gap: 20 }}>
        {GROUPINGS.map((x) => (
          <div key={x.id} style={{ flex: "1 1 190px", maxWidth: 240, textAlign: "center" }}>
            <b className="small">{x.name}</b>
            <HeadDiagram g={x.g} />
            <div className="small muted">{x.note}</div>
          </div>
        ))}
      </div>
      <div className="small muted" dir="ltr" style={{ marginTop: 14 }}>memory for the stored keys and values of one sequence of 8,192 tokens</div>
      <div dir="ltr" style={{ marginTop: 6 }}>
        {GROUPINGS.map((x) => (
          <div key={x.id} style={{ display: "grid", gridTemplateColumns: "100px 1fr 72px", gap: 8, alignItems: "center", margin: "3px 0" }}>
            <span className="small">{x.id.toUpperCase()} ({x.kvHeads})</span>
            <div style={{ background: "var(--axis)", borderRadius: 4, height: 12 }}><div style={{ width: `${(size(x.kvHeads) / mx) * 100}%`, background: "var(--accent)", height: 12, borderRadius: 4, minWidth: 2 }} /></div>
            <span className="small">{size(x.kvHeads) < 1 ? size(x.kvHeads).toFixed(2) : size(x.kvHeads).toFixed(1)} GiB</span>
          </div>
        ))}
      </div>
      <Small t="The number in brackets is the count of key and value heads. Memory is proportional to it, at any context length." />
    </Card>
  );
}

/* ---------- normalisation ---------- */
function NormFlow({ pre }: { pre: boolean }) {
  const box = (x: number, label: string, hot = false) => (
    <g><rect x={x} y={52} width={92} height={26} rx={6} fill={hot ? "color-mix(in srgb, var(--accent) 22%, var(--panel))" : "var(--panel)"} stroke="var(--axis)" /><text x={x + 46} y={69} textAnchor="middle" fontSize="12" fill="var(--ink)">{label}</text></g>
  );
  const head = `norm-${pre ? "pre" : "post"}`;
  const line = (x1: number, x2: number) => <line x1={x1} y1={65} x2={x2} y2={65} stroke="var(--muted)" markerEnd={`url(#${head})`} />;
  const sum = (x: number) => <><circle cx={x} cy={65} r={12} fill="var(--panel)" stroke={pre ? "var(--accent)" : "var(--axis)"} strokeWidth={2} /><text x={x} y={70} textAnchor="middle" fontSize="15" fill="var(--ink)">+</text></>;
  return (
    <svg role="img" aria-label={pre ? "Pre-norm: x is normalised before the sub-layer, and also goes straight to the sum" : "Post-norm: the sub-layer output is added to x, then the sum is normalised"} viewBox="0 0 360 100" width="100%" style={{ maxWidth: 360, direction: "ltr" }}>
      <defs><marker id={head} markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto"><path d="M0,0 L6,3 L0,6 z" fill="var(--muted)" /></marker></defs>
      {pre ? (
        <>
          {line(8, 46)}{box(46, "normalise")}{line(138, 162)}{box(162, "sub-layer", true)}{line(254, 278)}{sum(292)}{line(304, 350)}
          <path d="M22,65 V24 H292 V51" fill="none" stroke="var(--accent)" strokeWidth={3} markerEnd={`url(#${head})`} />
        </>
      ) : (
        <>
          {line(8, 46)}{box(46, "sub-layer", true)}{line(138, 172)}{sum(186)}{line(198, 226)}{box(226, "normalise")}{line(318, 350)}
          <path d="M22,65 V24 H186 V51" fill="none" stroke="var(--muted)" strokeWidth={2} markerEnd={`url(#${head})`} />
        </>
      )}
      <text x={6} y={94} fontSize="12" fill="var(--muted)">x</text><text x={354} y={94} textAnchor="end" fontSize="12" fill="var(--muted)">output</text>
    </svg>
  );
}
function Placement() {
  return (
    <Card title={{ en: "Where the normalisation sits" }}>
      <P t="The original Transformer adds the sub-layer's output to its input and then normalises the sum (**post-norm**). But a residual connection exists so that the input can pass through untouched and gradients can flow back along it, and post-norm puts the normalisation right on that path. Moving the normalisation before the sub-layer (**pre-norm**) leaves the path clean." />
      <div className="row" style={{ justifyContent: "center", gap: 24 }}>
        <div style={{ flex: "1 1 280px", maxWidth: 360 }}><b className="small">post-norm: the sum is normalised</b><NormFlow pre={false} /></div>
        <div style={{ flex: "1 1 280px", maxWidth: 360 }}><b className="small">pre-norm: x goes straight to the sum</b><NormFlow pre /></div>
      </div>
    </Card>
  );
}

function NormVsRms() {
  const rows = [[3, 4, 5, 8], [3, -3, 4, -4]].map((x) => ({ x, ln: layerNorm(x), rn: rmsNorm(x) }));
  const cells = (v: number[]) => v.map((n, i) => <td key={i}>{Number.isInteger(n) ? n : n.toFixed(2)}</td>);
  return (
    <Card title={{ en: "LayerNorm and RMSNorm" }} note={{ en: "Learned scale and bias set to 1 and 0 to keep the picture simple." }}>
      <Tex block>{"\\mathrm{LN}(x)=\\gamma\\odot\\frac{x-\\mu}{\\sigma}+\\beta"}</Tex>
      <TexRow>{["\\mathrm{RMSNorm}(x)=\\gamma\\odot\\frac{x}{\\mathrm{RMS}(x)}", "\\mathrm{RMS}(x)=\\sqrt{\\tfrac1d\\textstyle\\sum_i x_i^2}"]}</TexRow>
      <table className="mat" dir="ltr" style={{ width: "100%" }}>
        <tbody>
          {rows.map((r, k) => (
            <Fragment key={k}>
              <tr><th style={{ textAlign: "start" }}>input {k + 1}</th>{cells(r.x)}</tr>
              <tr><th style={{ textAlign: "start" }}>LayerNorm</th>{cells(r.ln)}</tr>
              <tr><th style={{ textAlign: "start" }}>RMSNorm</th>{cells(r.rn)}</tr>
            </Fragment>
          ))}
        </tbody>
      </table>
      <Small t="LayerNorm re-centres (subtracts the mean) and rescales. RMSNorm only rescales, so it is cheaper and has one learned factor fewer, and works just as well in practice. The second input has mean zero, so there the two give the same result." />
    </Card>
  );
}

function Summary() {
  const rows: [string, string, string][] = [
    ["Position", "sinusoids added to the input", "rotations of query and key (RoPE)"],
    ["Which tokens attend", "all of them, in every layer", "in some models, a local sliding window in many layers"],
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
        <P t="Besides position, a few other pieces of the original block were reworked, for two reasons: attention gets expensive on long inputs, and very deep models are hard to train. This lesson goes through changes that are common today, some in most models and some in only a few." last />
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
