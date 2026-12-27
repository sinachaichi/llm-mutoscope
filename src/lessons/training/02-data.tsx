import { useMemo, useState } from "react";
import { Card, Rich, Tex, useNarrow } from "../../components/ui";
import { bestFit, concatChunk, packStats, resample, type Seg } from "../../lib/train";
import { P, Range, Small } from "../llms/kit";

/* ---------- data mixture ---------- */
const SOURCES = [
  { name: "web pages", what: "general language and common facts, filtered hard by heuristics and classifiers", color: "var(--accent)" },
  { name: "reference sites", what: "curated knowledge such as Wikipedia, plus rarer facts collected with more care", color: "var(--accent2)" },
  { name: "code", what: "repositories such as GitHub; code is at the base of agents and tool use", color: "var(--accent3)" },
  { name: "maths and science", what: "papers and worked problems, which show step-by-step reasoning", color: "var(--muted)" },
  { name: "other languages", what: "curated text for languages and niches that are rare on the open web", color: "var(--axis)" },
];
function Mixture() {
  return (
    <Card title={{ en: "What goes into the pretraining corpus" }}>
      <P t="Modern models are pretrained on **trillions** of tokens, sometimes tens of trillions: GLM-5, an open-weight model, reports about 28 trillion. Much work goes into *which* tokens. A common method is to train several small models on different mixtures and scale up the best one. When good data runs short, repeating it helps too, up to about four passes." />
      <ul style={{ margin: 0, paddingInlineStart: 20 }}>
        {SOURCES.map((s) => <li key={s.name}><b>{s.name}:</b> {s.what}.</li>)}
      </ul>
    </Card>
  );
}

/* ---------- model collapse ---------- */
const NAMES = ["the", "bear", "reads", "poetry", "softly", "beneath", "a", "quince", "tree", "eloquently"];
const RAW = [30, 22, 14, 10, 8, 6, 4, 3, 2, 1];
const P0 = RAW.map((x) => x / RAW.reduce((a, b) => a + b, 0));
function Collapse() {
  const narrow = useNarrow();
  const [g, setG] = useState(0);
  const [n, setN] = useState(60);
  const hist = useMemo(() => resample(P0, n, 25, 7), [n]);
  const p = hist[g];
  return (
    <Card title={{ en: "Try it: a model trained on a model's output" }} note={{ en: "A language of ten words. Each generation samples a finite dataset from the previous one and uses the observed frequencies as its new model: exact, with a fixed random seed." }}>
      <P t="The first LLMs learned mostly from text written by people. Today much of the web is machine-written. Even a **perfect** model, sampled a finite number of times, misses some rare things; the next model never sees them and cannot produce them again. Real models are also imperfect, and have favourite phrases that become more frequent than in human writing. This slow loss of variety is called **model collapse**." />
      <div dir="ltr" style={{ display: "flex", gap: 4, alignItems: "flex-end", height: 130 }}>
        {p.map((x, i) => (
          <div key={i} style={{ flex: 1, height: "100%", display: "flex", flexDirection: "column", justifyContent: "flex-end", position: "relative" }}>
            <div style={{ height: `${P0[i] * 250}%`, border: "1px dashed var(--axis)", borderRadius: 3, position: "absolute", bottom: 0, left: 0, right: 0 }} />
            <div style={{ height: `${Math.min(100, x * 250)}%`, background: "var(--accent)", borderRadius: 3 }} />
          </div>
        ))}
      </div>
      <div dir="ltr" style={{ display: "flex", gap: 4, marginTop: 3 }}>{NAMES.map((w, i) => <span key={i} className="small" style={{ flex: 1, minWidth: 0, textAlign: "center", fontSize: ".68rem", ...(narrow ? { writingMode: "vertical-rl", transform: "rotate(180deg)", textAlign: "end" } : {}), textDecoration: p[i] === 0 ? "line-through" : undefined, opacity: p[i] === 0 ? 0.45 : 1 }}>{w}</span>)}</div>
      <div className="row">
        <Range label="generation" value={g} min={0} max={25} onChange={setG} />
        <Range label="samples per generation" value={n} min={20} max={500} step={20} onChange={setN} />
      </div>
      <Small t={`Words still alive: ${p.filter((x) => x > 0).length} of 10. Dashed outlines are the original human distribution. The usual defences are filtering with heuristics and classifiers, and sorting data into quality buckets.`} />
    </Card>
  );
}

/* ---------- mid-training and long context ---------- */
function LongContext() {
  const W = 330;
  const X = (a: number) => (Math.log10(a) / Math.log10(200)) * (W - 30);
  const rows: [string, number, string][] = [
    ["angles seen while pretraining (4K tokens)", 4, "var(--accent2)"],
    ["angles needed to read 128K tokens", 128, "var(--accent)"],
    ["the same 128K tokens, frequencies interpolated", 4, "var(--accent3)"],
  ];
  return (
    <Card title={{ en: "Why long inputs need extra training" }} note={{ en: "One rotation frequency, θ = 1 per thousand tokens (illustrative); bar length is the largest angle, on a log scale. Methods such as YaRN treat the different frequencies differently; this shows only the basic idea of interpolation." }}>
      <P t="**Mid-training** continues next-token prediction on better, more task-focused data. One of its jobs is **long context**. Pretraining uses short sequences (a few thousand tokens) to be efficient, so the model has only ever seen the rotations that short sequences produce. Ask it to read 128K tokens and the slowly turning pairs of dimensions, which tell far positions apart, reach angles it never saw." />
      <Tex block>{"\\text{angle between positions } m \\text{ and } n=\\theta\\,(n-m)"}</Tex>
      <div dir="ltr">
        {rows.map(([label, angle, color]) => (
          <div key={label} style={{ margin: "8px 0" }}>
            <div className="small muted">{label}</div>
            <div style={{ height: 14, width: `${(X(angle) / X(200)) * 100}%`, background: color, borderRadius: 4 }} />
          </div>
        ))}
      </div>
      <Small t="Interpolation slows the rotations so that long distances fall back into the familiar range. The model is then trained a while on long sequences with these frequencies (moving from short to long, a form of curriculum learning), and the same frequencies are used afterwards. It is still hard: attention cost grows with the square of the length, and good data where a late token truly depends on an early one is rare." />
    </Card>
  );
}

/* ---------- packing ---------- */
const DOCS = [11, 7, 14, 5, 9, 3, 12, 6, 4, 8];
const COLORS = ["#d9822b", "#3d7ea6", "#6a994e", "#a4508b", "#c8553d", "#7a6ff0", "#2a9d8f", "#b08900", "#8d6a5a", "#5f7d8c"];
const CTX = 20;
function Rows({ rows }: { rows: Seg[][] }) {
  const narrow = useNarrow();
  const W = narrow ? 330 : 520, H = 26, u = (W - 20) / CTX;
  return (
    <svg role="img" aria-label="Documents placed into training sequences of equal length" viewBox={`0 0 ${W} ${rows.length * H + 4}`} width="100%" style={{ direction: "ltr" }}>
      {rows.map((r, i) => {
        let x = 0;
        return (
          <g key={i}>
            {r.map((s, k) => {
              const left = 10 + x * u;
              x += s.len;
              return (
                <g key={k}>
                  <rect x={left} y={i * H + 2} width={s.len * u - 2} height={H - 6} rx={4} fill={COLORS[s.doc]} />
                  {s.len >= 3 && <text x={left + (s.len * u) / 2} y={i * H + 16} textAnchor="middle" fontSize="12" fill="#fff">{`doc ${s.doc + 1}`}</text>}
                </g>
              );
            })}
            {x < CTX && <rect x={10 + x * u} y={i * H + 2} width={(CTX - x) * u - 2} height={H - 6} rx={4} fill="none" stroke="var(--axis)" strokeDasharray="3 3" />}
          </g>
        );
      })}
    </svg>
  );
}
function Packing() {
  const ways = [
    { name: "concatenate and chunk", rows: concatChunk(DOCS, CTX) },
    { name: "best-fit packing", rows: bestFit(DOCS, CTX) },
  ];
  return (
    <Card title={{ en: "Fitting documents into training sequences" }} note={{ en: "Ten documents, context length 20 tokens (real models use thousands). The packing is computed, not drawn by hand." }}>
      <P t="Documents have all sizes; the training sequences have one. Pretraining simply **concatenates and chunks**: glue documents end to end, separated by end-of-sequence tokens, and cut every $N$ tokens. For long-context training a cut would break exactly the long-range links we want to teach, so documents are **packed** whole (best fit) and the leftover space is padded." />
      {ways.map(({ name, rows }) => {
        const s = packStats(rows, CTX);
        return (
          <div key={name} style={{ marginTop: 12 }}>
            <b className="small">{name}</b>
            <Rows rows={rows} />
            <p className="small" style={{ margin: 0 }}><Rich text={`${rows.length} sequences, **${s.cut}** documents cut apart, **${s.padding}** wasted token slots (padding).`} /></p>
          </div>
        );
      })}
    </Card>
  );
}

/* ---------- what comes out ---------- */
function Outcome() {
  return (
    <Card title={{ en: "What pretraining gives, and what it does not" }}>
      <P t="After these stages the model knows language, code and a great deal of facts, at a cost of millions of dollars. Its knowledge stops at the **knowledge cutoff**, the date of the newest training data, and is hard to edit afterwards. And it only **continues** text:" />
      <div dir="ltr" style={{ display: "grid", gap: 6 }}>
        <div className="chip" style={{ justifySelf: "start" }}>Can I put my teddy bear in the washer?</div>
        <div className="chip new" style={{ justifySelf: "end", whiteSpace: "normal" }}>Teddy bears are often made of materials like polyester and cotton, with plastic eyes and …</div>
      </div>
      <Small t="Not an answer: the sort of sentence that often follows such a question on the web." />
    </Card>
  );
}

export function Data02() {
  return (
    <>
      <Mixture />
      <Collapse />
      <LongContext />
      <Packing />
      <Outcome />
    </>
  );
}
