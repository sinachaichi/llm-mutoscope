import { useMemo, useState } from "react";
import { Card, BarChart, Heatmap, LinePlot, MatrixTable, Rich } from "../components/ui";
import { attention } from "../lib/math";
import { randMat } from "../lib/nn";
import { encodeWord, learn } from "../lib/bpe";
import { mulberry32 } from "../lib/nn";

/* ---------- shared sample text ---------- */
export const SENTENCES = [
  "the cat sat on the mat",
  "the dog sat on the rug",
  "a cat saw a dog",
  "the dog saw the cat",
  "a cute teddy bear is reading",
  "the teddy bear sat on the mat",
  "a dog is reading",
  "the cat is cute",
];
const ALL = SENTENCES.join(" ");

const Pill = ({ on, children, onClick }: { on: boolean; children: React.ReactNode; onClick: () => void }) => (
  <button className={"pill" + (on ? " rv-active" : "")} onClick={onClick}>{children}</button>
);

/* ---------- lesson 1: why cut at all? ---------- */
export function WhyCut() {
  const [unit, setUnit] = useState<"sentence" | "word" | "bpe">("sentence");
  const merges = useMemo(() => learn(ALL, 20).merges, []);
  const counts = useMemo(() => {
    const m = new Map<string, number>();
    const bump = (k: string) => m.set(k, (m.get(k) ?? 0) + 1);
    for (const s of SENTENCES) {
      if (unit === "sentence") bump(s);
      else if (unit === "word") s.split(" ").forEach(bump);
      else s.split(" ").forEach((w) => encodeWord(w, merges).forEach(bump));
    }
    return [...m.entries()].sort((a, b) => b[1] - a[1]);
  }, [unit, merges]);
  const total = counts.reduce((a, [, c]) => a + c, 0);
  const once = counts.filter(([, c]) => c === 1).length;
  const top = counts.slice(0, 10);
  return (
    <Card title={{ en: "Try it: what is worth numbering?" }} note={{ en: "Eight tiny sentences. A unit is only useful to the model if it shows up many times, because that is how it learns what it means." }}>
      <div className="row" style={{ gap: 8, marginBottom: 10 }}>
        <Pill on={unit === "sentence"} onClick={() => setUnit("sentence")}>whole sentence</Pill>
        <Pill on={unit === "word"} onClick={() => setUnit("word")}>word</Pill>
        <Pill on={unit === "bpe"} onClick={() => setUnit("bpe")}>subword (BPE)</Pill>
      </div>
      <div className="small muted" dir="ltr">{counts.length} different units in {total} occurrences. Seen only once: <b>{once}</b> of {counts.length}.</div>
      <BarChart values={top.map((x) => x[1])} labels={top.map((x) => (x[0].length > 9 ? x[0].slice(0, 8) + "…" : x[0]))} max={Math.max(2, top[0]?.[1] ?? 2) * 1.15} height={110} />
      <div className="small muted">How many times each of the most common units appears.</div>
    </Card>
  );
}

/* ---------- lesson 1: the cost of a cut ---------- */
export function CostExplorer() {
  const [k, setK] = useState(0);
  const { merges } = useMemo(() => learn(ALL, 40), []);
  const stat = (m: number) => {
    const used = merges.slice(0, m);
    const vocab = new Set<string>();
    let n = 0;
    for (const w of ALL.split(" ")) { const t = encodeWord(w, used); n += t.length; t.forEach((x) => vocab.add(x)); }
    return { n, V: vocab.size };
  };
  const curve = useMemo(() => merges.map((_, i) => stat(i)), [merges]);
  const cur = curve[Math.min(k, curve.length - 1)];
  const first = SENTENCES[4].split(" ").flatMap((w) => encodeWord(w, merges.slice(0, k)));
  const g = first.length, cell = Math.max(4, Math.min(16, 200 / g));
  const n0 = curve[0].n, V0 = curve[0].V, Vmax = Math.max(...curve.map((c) => c.V));
  return (
    <Card title={{ en: "Try it: what a cut costs" }} note={{ en: "Same eight sentences, cut with more and more BPE merges. Real counts, not a sketch." }}>
      <label className="small muted" dir="ltr">merges: {k} (more merges = bigger vocabulary, shorter sequences)</label>
      <input type="range" min={0} max={merges.length - 1} value={Math.min(k, merges.length - 1)} onChange={(e) => setK(+e.target.value)} />
      <div className="row" style={{ marginTop: 10, alignItems: "flex-start", gap: 18 }}>
        <div className="grow">
          <div className="small muted" dir="ltr">tokens in "a cute teddy bear is reading": {g}</div>
          <div className="chips" dir="ltr" style={{ margin: "6px 0 10px" }}>{first.map((x, i) => <span key={i} className="chip">{x}</span>)}</div>
          <div className="small muted" dir="ltr">every token is compared with every other: <Rich text={`$${g}\\times ${g}=${g * g}$`} /> pairs</div>
          <svg width={g * cell + 2} height={g * cell + 2} style={{ direction: "ltr", marginTop: 6 }}>
            {Array.from({ length: g * g }, (_, i) => (
              <rect key={i} x={(i % g) * cell + 1} y={Math.floor(i / g) * cell + 1} width={cell - 1} height={cell - 1} fill="var(--accent)" opacity={0.85} />
            ))}
          </svg>
        </div>
        <div className="grow" dir="ltr">
          <table className="mat" style={{ width: "100%" }}>
            <tbody>
              <tr><th style={{ textAlign: "start" }}>vocabulary size V</th><td>{cur.V}</td><td className="muted small">rows in the embedding table</td></tr>
              <tr><th style={{ textAlign: "start" }}>tokens in the whole text</th><td>{cur.n}</td><td className="muted small">{(cur.n / n0 * 100).toFixed(0)}% of the character-level length</td></tr>
              <tr><th style={{ textAlign: "start" }}>pairs to compare (rough)</th><td>{(cur.n * cur.n).toLocaleString()}</td><td className="muted small">grows with the square</td></tr>
            </tbody>
          </table>
          <LinePlot series={[curve.map((c) => c.n / n0), curve.map((c) => c.V / Vmax)]} yMin={0} yMax={1} width={360} height={130} xLabel="merges  (orange: sequence length, blue: vocabulary size)" colors={["var(--accent)", "var(--accent2)"]} />
          <div className="small muted">At 0 merges the vocabulary is just {V0} characters.</div>
        </div>
      </div>
    </Card>
  );
}

/* ---------- lesson 1: bytes ---------- */
export function ByteView() {
  const [text, setText] = useState("café 🐻 naïve");
  const chars = [...text];
  const enc = new TextEncoder();
  const total = enc.encode(text).length;
  return (
    <Card title={{ en: "Try it: every text is just bytes" }} note={{ en: "Byte-level tokenizers start from these numbers (0 to 255), so no text can ever be unknown." }}>
      <input type="text" value={text} onChange={(e) => setText(e.target.value)} dir="ltr" />
      <div className="chips" dir="ltr" style={{ marginTop: 10 }}>
        {chars.map((c, i) => {
          const b = [...enc.encode(c)];
          return (
            <span key={i} className="chip" style={{ display: "inline-flex", flexDirection: "column", alignItems: "center", gap: 2 }}>
              <span style={{ fontSize: "1.15rem" }}>{c === " " ? "␣" : c}</span>
              <span className="small muted">{b.length} byte{b.length > 1 ? "s" : ""}</span>
              <span className="small" style={{ fontFamily: "ui-monospace, monospace" }}>{b.join(" ")}</span>
            </span>
          );
        })}
      </div>
      <div className="small muted" dir="ltr" style={{ marginTop: 8 }}>{chars.length} characters, {total} bytes.</div>
    </Card>
  );
}

/* ---------- lesson 2: a fixed table cannot see context ---------- */
const hashStr = (s: string) => { let h = 2166136261; for (const c of s) { h ^= c.charCodeAt(0); h = Math.imul(h, 16777619); } return h >>> 0; };
const vec = (w: string) => { const r = mulberry32(hashStr(w)); return [0, 1, 2].map(() => +(r() * 2 - 1).toFixed(2)); };
const EXAMPLES = {
  bank: { title: "One word, two meanings", a: "we sat on the river bank", b: "she went to the bank to pay" },
  order: { title: "Same words, different meaning", a: "the child hugs the teddy bear", b: "the teddy bear hugs the child" },
} as const;
export function ContextFree() {
  const [ex, setEx] = useState<keyof typeof EXAMPLES>("bank");
  const [word, setWord] = useState<string | null>(null);
  const { a, b } = EXAMPLES[ex];
  const mean = (s: string) => { const vs = s.split(" ").map(vec); return [0, 1, 2].map((d) => +(vs.reduce((x, v) => x + v[d], 0) / vs.length).toFixed(3)); };
  const row = (s: string) => (
    <div className="chips" dir="ltr" style={{ alignItems: "flex-start", margin: "6px 0 14px" }}>
      {s.split(" ").map((w, i) => (
        <span key={i} onClick={() => setWord(w)} className="chip" style={{ display: "inline-flex", flexDirection: "column", alignItems: "center", cursor: "pointer", borderColor: w === word || (ex === "bank" && w === "bank") ? "var(--accent)" : undefined }}>
          <span>{w}</span><span className="small muted" style={{ fontFamily: "ui-monospace, monospace" }}>[{vec(w).join(", ")}]</span>
        </span>
      ))}
    </div>
  );
  return (
    <Card title={{ en: "Try it: what a fixed table cannot see" }} note={{ en: "Vectors here are fixed random numbers per word (illustrative): that is exactly what a lookup table is." }}>
      <div className="row" style={{ gap: 8 }}>
        <Pill on={ex === "bank"} onClick={() => setEx("bank")}>one word, two meanings</Pill>
        <Pill on={ex === "order"} onClick={() => setEx("order")}>same words, different order</Pill>
      </div>
      {row(a)}
      {row(b)}
      {ex === "bank" ? (
        <p className="small muted">"bank" gets the identical vector [{vec("bank").join(", ")}] on the river and in the shop. The table has no way to tell them apart.</p>
      ) : (
        <p className="small muted" dir="ltr">Average of the vectors: sentence 1 → [{mean(a).join(", ")}], sentence 2 → [{mean(b).join(", ")}]. <b>Identical</b>: the lookup keeps no trace of the order.</p>
      )}
    </Card>
  );
}

/* ---------- lesson 4: attention versus recurrence cost ---------- */
export function CostGrid() {
  const [n, setN] = useState(8);
  const cell = Math.max(5, Math.min(18, 220 / n));
  return (
    <Card title={{ en: "Try it: how the cost grows with length" }}>
      <label className="small muted" dir="ltr">sequence length <Rich text={`$n=${n}$`} /></label>
      <input type="range" min={2} max={24} value={n} onChange={(e) => setN(+e.target.value)} />
      <div className="row" style={{ gap: 24, alignItems: "flex-start", marginTop: 10 }} dir="ltr">
        <div>
          <div className="small muted">attention: every token looks at every token, <Rich text={`$n\\times n=${n * n}$`} /> scores, all computed at once</div>
          <svg width={n * cell + 2} height={n * cell + 2} style={{ marginTop: 6 }}>
            {Array.from({ length: n * n }, (_, i) => <rect key={i} x={(i % n) * cell + 1} y={Math.floor(i / n) * cell + 1} width={cell - 1} height={cell - 1} fill="var(--accent2)" opacity={0.85} />)}
          </svg>
        </div>
        <div>
          <div className="small muted">recurrence: <b>{n}</b> steps, one after another (each waits for the previous)</div>
          <svg width={Math.min(360, n * 22 + 4)} height={36} style={{ marginTop: 6 }}>
            {Array.from({ length: n }, (_, i) => <g key={i}><rect x={i * 22 + 2} y={6} width={18} height={22} rx={4} fill="var(--accent)" opacity={0.85} />{i < n - 1 && <line x1={i * 22 + 20} x2={i * 22 + 24} y1={17} y2={17} stroke="var(--muted)" />}</g>)}
          </svg>
          <div className="small muted" style={{ marginTop: 10 }}>Double n: attention work ×4 but still one parallel step; recurrence work ×2 but twice as many steps in a row.</div>
        </div>
      </div>
    </Card>
  );
}

/* ---------- lesson 1: the model sees ids, not letters ---------- */
export function LetterBlind() {
  const [word, setWord] = useState("teddy bear");
  const { merges } = useMemo(() => learn(ALL, 25), []);
  const idOf = useMemo(() => {
    const m = new Map<string, number>();
    return (x: string) => { if (!m.has(x)) m.set(x, 100 + m.size * 7 + (hashStr(x) % 7)); return m.get(x)!; };
  }, []);
  const toks = word.trim().split(/\s+/).filter(Boolean).flatMap((w) => encodeWord(w, merges));
  const letters = [...word.replace(/\s+/g, "")].length;
  return (
    <Card title={{ en: "Try it: what the model actually receives" }} note={{ en: "Pieces come from a tokenizer trained on our eight sentences; ids are made up (illustrative). A real tokenizer is trained once, then frozen." }}>
      <input type="text" value={word} onChange={(e) => setWord(e.target.value)} dir="ltr" />
      <div className="small muted" dir="ltr" style={{ marginTop: 10 }}>what you see: {letters} letters</div>
      <div className="chips" dir="ltr" style={{ margin: "4px 0 10px" }}>{[...word.replace(/\s+/g, "")].map((c, i) => <span key={i} className="chip">{c}</span>)}</div>
      <div className="small muted" dir="ltr">what the model gets: {toks.length} token ids, nothing else</div>
      <div className="chips" dir="ltr" style={{ margin: "4px 0 10px" }}>
        {toks.map((x, i) => <span key={i} className="chip new" style={{ display: "inline-flex", flexDirection: "column", alignItems: "center" }}><span style={{ fontFamily: "ui-monospace, monospace" }}>{idOf(x)}</span><span className="small muted">{x.replace("_", "")}</span></span>)}
      </div>
      <div className="small muted">The letters inside a piece are invisible to the model, which is one reason letter-counting questions are hard for it.</div>
    </Card>
  );
}

/* ---------- lesson 1: special tokens and padding (no attention needed) ---------- */
const BATCH = [["What", "a", "cute", "teddy bear", "!"], ["Hello", "!"], ["A", "cute", "teddy bear", "is", "reading", "."]];
export function BatchPadding() {
  const [on, setOn] = useState(true);
  const L = Math.max(...BATCH.map((s) => s.length)) + 2;
  const rows = BATCH.map((s) => ["[BOS]", ...s, "[EOS]"].concat(Array(L - s.length - 2).fill("[PAD]")));
  const real = rows.flat().filter((x) => x !== "[PAD]").length;
  const cell = (x: string, i: number) => {
    const special = x.startsWith("[");
    const pad = x === "[PAD]";
    return (
      <span key={i} className="chip" style={{ minWidth: 64, textAlign: "center", opacity: pad ? (on ? 0.55 : 0) : 1, borderStyle: pad ? "dashed" : "solid", borderColor: special && !pad ? "var(--accent2)" : undefined, background: special && !pad ? "color-mix(in srgb, var(--accent2) 14%, transparent)" : undefined }}>{x}</span>
    );
  };
  return (
    <Card title={{ en: "Try it: a batch must be a rectangle" }} note={{ en: "Three sentences of different length become one table with $B=3$ rows and $L=%L%$ columns; special tokens are highlighted.".replace("%L%", String(L)) }}>
      <label dir="ltr" className="small"><input type="checkbox" checked={on} onChange={(e) => setOn(e.target.checked)} /> show [PAD] cells</label>
      <div dir="ltr" style={{ margin: "10px 0" }}>
        {rows.map((r, i) => <div key={i} className="chips" style={{ marginBottom: 6 }}>{r.map(cell)}</div>)}
      </div>
      <div className="small muted" dir="ltr">{real} real tokens in {rows.length * L} cells: {(100 * (1 - real / (rows.length * L))).toFixed(0)}% of the table is padding. [BOS] / [EOS] mark where a sequence starts and ends; [PAD] only fills the gaps.</div>
    </Card>
  );
}

/* ---------- lesson 4: the padding (key) mask ---------- */
const hashVec = (w: string): number[] => {
  let h = 7;
  for (const ch of w) h = (h * 31 + ch.charCodeAt(0)) | 0;
  return randMat(1, 4, mulberry32(h), 1)[0];
};
export function PaddingMask() {
  const [sel, setSel] = useState(1);
  const [mask, setMask] = useState(false);
  const L = Math.max(...BATCH.map((s) => s.length)) + 2;
  const padded = BATCH.map((s) => ["[BOS]", ...s, "[EOS]"].concat(Array(L - s.length - 2).fill("[PAD]")));
  const toks = padded[sel];
  const X = toks.map((w) => (w === "[PAD]" ? [0, 0, 0, 0] : hashVec(w)));
  const keep = toks.map((w) => w !== "[PAD]");
  const r = attention(X, X, X, false, mask ? keep : undefined);
  const leak = r.weights.map((row, i) => (keep[i] ? row.reduce((s, x, j) => s + (keep[j] ? 0 : x), 0) : 0));
  const short = (x: string) => (x === "[PAD]" ? "PAD" : x === "[BOS]" ? "BOS" : x === "[EOS]" ? "EOS" : x.slice(0, 4));
  return (
    <Card title={{ en: "Try it: ignoring padding" }} note={{ en: "Vectors are hash-seeded random numbers (illustrative); the attention computation is the real one." }}>
      <p className="small muted" style={{ marginTop: 0 }}><Rich text={"Padded positions carry no information, so no real token should look at them. Add $-\\infty$ to their scores before the softmax: their weight becomes exactly 0."} /></p>
      <div className="row" dir="ltr" style={{ marginBottom: 8 }}>
        {BATCH.map((_, i) => <Pill key={i} on={i === sel} onClick={() => setSel(i)}>sequence {i + 1}</Pill>)}
        <label><input type="checkbox" checked={mask} onChange={(e) => setMask(e.target.checked)} /> mask [PAD] keys</label>
      </div>
      <div className="row" style={{ alignItems: "flex-start" }}>
        <div>
          <div className="small muted" dir="ltr">attention weights (rows = queries, columns = keys)</div>
          <Heatmap m={r.weights} cell={26} rowLabels={toks} colLabels={toks.map(short)} />
        </div>
        <div>
          <div className="small muted" dir="ltr">total weight a real token puts on [PAD]</div>
          <MatrixTable m={leak.map((x) => [x])} rows={toks.map((x, i) => (keep[i] ? x : "—"))} cols={["PAD weight"]} digits={3} />
        </div>
      </div>
      <p className="small muted"><Rich text={"Without the mask a real token spends part of its attention on padding, even though [PAD] is a zero vector (a score of 0 still gets weight $e^0$ in the softmax). With it, that weight is exactly 0."} /></p>
    </Card>
  );
}
