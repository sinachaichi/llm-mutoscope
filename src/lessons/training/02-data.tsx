import { useMemo, useState } from "react";
import { Card, Rich, Tex } from "../../components/ui";
import { bestFit, concatChunk, packStats, resample, type Seg } from "../../lib/train";
import { P, Pill, Range, Small } from "../llms/kit";

/* ---------- data mixture ---------- */
const SOURCES = [
  { name: "web pages", what: "general language and common facts, filtered hard by heuristics and classifiers", color: "var(--accent)" },
  { name: "reference sites", what: "curated knowledge such as Wikipedia, plus rarer facts collected with more care", color: "var(--accent2)" },
  { name: "code", what: "repositories such as GitHub; code is at the base of agents and tool use", color: "var(--accent3)" },
  { name: "maths and science", what: "papers and worked problems, which show step-by-step reasoning", color: "var(--muted)" },
  { name: "other languages", what: "curated text for languages and niches that are rare on the open web", color: "var(--axis)" },
];
function Mixture() {
  const [i, setI] = useState(0);
  return (
    <Card title={{ en: "What goes into the pretraining corpus" }}>
      <P t="Modern models are pretrained on **trillions** of tokens, sometimes tens of trillions: GLM-5, an open-weight model, reports about 30 trillion. Much work goes into *which* tokens. A common method is to train several small models on different mixtures and scale up the best one. When good data runs short, repeating it helps too, up to about four passes." />
      <div className="row" style={{ gap: 6 }}>
        {SOURCES.map((s, k) => (
          <button key={s.name} className={"pill" + (i === k ? " rv-active" : "")} onClick={() => setI(k)}>
            <span style={{ display: "inline-block", width: 10, height: 10, borderRadius: 2, background: s.color, marginInlineEnd: 6 }} />{s.name}
          </button>
        ))}
      </div>
      <p style={{ marginBottom: 0 }}><b>{SOURCES[i].name}:</b> {SOURCES[i].what}.</p>
    </Card>
  );
}

/* ---------- model collapse ---------- */
const NAMES = ["the", "bear", "reads", "poetry", "softly", "beneath", "a", "quince", "tree", "eloquently"];
const RAW = [30, 22, 14, 10, 8, 6, 4, 3, 2, 1];
const P0 = RAW.map((x) => x / RAW.reduce((a, b) => a + b, 0));
function Collapse() {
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
      <div dir="ltr" style={{ display: "flex", gap: 4 }}>{NAMES.map((w, i) => <span key={i} className="small" style={{ flex: 1, textAlign: "center", fontSize: ".68rem", textDecoration: p[i] === 0 ? "line-through" : undefined, opacity: p[i] === 0 ? 0.45 : 1 }}>{w}</span>)}</div>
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
  const [len, setLen] = useState(128);
  const [interp, setInterp] = useState(false);
  const train = 4, theta = 1;
  const factor = interp ? train / len : 1;
  const maxAngle = len * theta * factor;
  const W = 520;
  const X = (a: number) => 10 + (Math.log10(Math.max(a, 1)) / Math.log10(200)) * (W - 20);
  return (
    <Card title={{ en: "Try it: why long inputs need extra training" }} note={{ en: "One rotation frequency, θ = 1 per thousand tokens (illustrative). Methods such as YaRN treat the different frequencies differently; this shows only the basic idea of interpolation." }}>
      <P t="**Mid-training** continues next-token prediction on better, more task-focused data. One of its jobs is **long context**. Pretraining uses short sequences (a few thousand tokens) to be efficient, so the model has only ever seen the rotations that short sequences produce. Ask it to read 128K tokens and it meets position differences whose angles it never saw." />
      <Tex block>{"\\text{angle between positions } m \\text{ and } n=\\theta\\,(n-m)"}</Tex>
      <svg viewBox={`0 0 ${W} 84`} width="100%" style={{ direction: "ltr" }}>
        <rect x={X(1)} y={22} width={X(train) - X(1)} height={20} fill="var(--accent2)" opacity={0.5} />
        <rect x={X(1)} y={46} width={Math.max(2, X(maxAngle) - X(1))} height={20} fill={maxAngle > train ? "var(--accent)" : "var(--accent3)"} />
        <text x={X(train) + 6} y={37} fontSize="12" fill="var(--muted)">angles seen while pretraining (4K)</text>
        <text x={X(maxAngle) > W / 2 ? X(maxAngle) - 6 : X(maxAngle) + 6} y={61} textAnchor={X(maxAngle) > W / 2 ? "end" : "start"} fontSize="12" fill="var(--ink)">angles needed at {len}K</text>
        <text x={10} y={80} fontSize="12" fill="var(--muted)">largest angle (log scale) →</text>
      </svg>
      <div className="row">
        <Range label="input length (thousand tokens)" value={len} min={4} max={200} step={4} onChange={setLen} show={`${len}K`} />
        <Pill on={interp} onClick={() => setInterp(!interp)}>interpolate the frequencies</Pill>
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
  const W = 520, H = 26, u = (W - 20) / CTX;
  return (
    <svg viewBox={`0 0 ${W} ${rows.length * H + 4}`} width="100%" style={{ direction: "ltr" }}>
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
  const [best, setBest] = useState(false);
  const rows = best ? bestFit(DOCS, CTX) : concatChunk(DOCS, CTX);
  const s = packStats(rows, CTX);
  return (
    <Card title={{ en: "Try it: fitting documents into training sequences" }} note={{ en: "Ten documents, context length 20 tokens (real models use thousands). The packing is computed, not drawn by hand." }}>
      <P t="Documents have all sizes; the training sequences have one. Pretraining simply **concatenates and chunks**: glue documents end to end, separated by end-of-sequence tokens, and cut every $N$ tokens. For long-context training a cut would break exactly the long-range links we want to teach, so documents are **packed** whole (best fit) and the leftover space is padded." />
      <div className="row" style={{ gap: 6, marginBottom: 8 }}>
        <Pill on={!best} onClick={() => setBest(false)}>concatenate and chunk</Pill>
        <Pill on={best} onClick={() => setBest(true)}>best-fit packing</Pill>
      </div>
      <Rows rows={rows} />
      <p className="small" style={{ marginBottom: 0 }}><Rich text={`${rows.length} sequences, **${s.cut}** documents cut apart, **${s.padding}** wasted token slots (padding).`} /></p>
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
