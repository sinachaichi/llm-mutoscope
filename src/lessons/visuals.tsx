import { useMemo, useState } from "react";
import { Card, Heatmap, LinePlot, Rich, useNarrow } from "../components/ui";
import { attention } from "../lib/math";
import { randMat } from "../lib/nn";
import { encodeWord, learn, vocabSize } from "../lib/bpe";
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

/* ---------- lesson 1: why cut at all? ---------- */
export function WhyCut() {
  const merges = useMemo(() => learn(ALL, 20).merges, []);
  const rows = ([
    ["whole sentence", (x: string) => [x]],
    ["word", (x: string) => x.split(" ")],
    ["subword (BPE)", (x: string) => x.split(" ").flatMap((w) => encodeWord(w, merges))],
  ] as const).map(([name, cut]) => {
    const m = new Map<string, number>();
    SENTENCES.flatMap(cut).forEach((u) => m.set(u, (m.get(u) ?? 0) + 1));
    const counts = [...m.values()];
    return { name, units: counts.length, total: counts.reduce((a, c) => a + c, 0), once: counts.filter((c) => c === 1).length };
  });
  return (
    <Card title={{ en: "What is worth numbering?" }} note={{ en: "Counted on eight tiny sentences, such as \"the cat sat on the mat\". A unit is only useful to the model if it shows up many times, because that is how it learns what it means." }}>
      <table className="mat" dir="ltr" style={{ width: "100%" }}>
        <thead><tr><th>unit</th><th>different units</th><th>occurrences</th><th>seen only once</th></tr></thead>
        <tbody>
          {rows.map((r) => <tr key={r.name}><th style={{ textAlign: "start" }}>{r.name}</th><td>{r.units}</td><td>{r.total}</td><td>{r.once}</td></tr>)}
        </tbody>
      </table>
    </Card>
  );
}

/* ---------- lesson 1: the cost of a cut ---------- */
export function CostExplorer() {
  const [k, setK] = useState(0);
  const { merges } = useMemo(() => learn(ALL, 40), []);
  const stat = (m: number) => {
    const used = merges.slice(0, m);
    let n = 0;
    for (const w of ALL.split(" ")) n += encodeWord(w, used).length;
    return { n, V: vocabSize(ALL, m) };
  };
  const curve = useMemo(() => merges.map((_, i) => stat(i)), [merges]);
  const cur = curve[Math.min(k, curve.length - 1)];
  const first = SENTENCES[4].split(" ").flatMap((w) => encodeWord(w, merges.slice(0, k)));
  const g = first.length;
  const n0 = curve[0].n, V0 = curve[0].V, Vmax = Math.max(...curve.map((c) => c.V));
  return (
    <Card title={{ en: "Try it: what a cut costs" }} note={{ en: "Same eight sentences, cut with more and more BPE merges. Real counts, not a sketch." }}>
      <label className="small muted" dir="ltr">merges: {k} (more merges = bigger vocabulary, shorter sequences)</label>
      <input type="range" aria-label="number of merges" min={0} max={merges.length - 1} value={Math.min(k, merges.length - 1)} onChange={(e) => setK(+e.target.value)} />
      <div className="row" style={{ marginTop: 10, alignItems: "flex-start", gap: 18 }}>
        <div className="grow">
          <div className="small muted" dir="ltr">tokens in "a cute teddy bear is reading": {g}</div>
          <div className="chips" dir="ltr" style={{ margin: "6px 0 10px" }}>{first.map((x, i) => <span key={i} className="chip">{x}</span>)}</div>
          <div className="small muted" dir="ltr">comparing every token with every other: at most <Rich text={`$${g}\\times ${g}=${g * g}$`} /> pairs</div>
        </div>
        <div className="grow" dir="ltr">
          <table className="mat" style={{ width: "100%" }}>
            <tbody>
              <tr><th style={{ textAlign: "start" }}>vocabulary size V</th><td>{cur.V}</td><td className="muted small">rows in the embedding table</td></tr>
              <tr><th style={{ textAlign: "start" }}>tokens in the whole text</th><td>{cur.n}</td><td className="muted small">{(cur.n / n0 * 100).toFixed(0)}% of the character-level length</td></tr>
              <tr><th style={{ textAlign: "start" }}>pairs to compare (rough)</th><td>{(cur.n * cur.n).toLocaleString()}</td><td className="muted small">grows with the square</td></tr>
            </tbody>
          </table>
          <LinePlot series={[curve.map((c) => c.n / n0), curve.map((c) => c.V / Vmax)]} yMin={0} yMax={1} width={520} height={130} xLabel="merges → (orange: sequence length, blue: vocabulary size)" colors={["var(--accent)", "var(--accent2)"]} />
          <div className="small muted">At 0 merges the vocabulary is just {V0} symbols: the characters and the end-of-word mark.</div>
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
      <input type="text" aria-label="text to cut" value={text} onChange={(e) => setText(e.target.value)} dir="ltr" />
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
  const { bank, order } = EXAMPLES;
  const mean = (x: string) => { const vs = x.split(" ").map(vec); return [0, 1, 2].map((d) => +(vs.reduce((t, v) => t + v[d], 0) / vs.length).toFixed(3)); };
  const row = (x: string, mark?: string) => (
    <div className="chips" dir="ltr" style={{ alignItems: "flex-start", margin: "6px 0 10px" }}>
      {x.split(" ").map((w, i) => (
        <span key={i} className="chip" style={{ display: "inline-flex", flexDirection: "column", alignItems: "center", borderColor: w === mark ? "var(--accent)" : undefined }}>
          <span>{w}</span>{vec(w).map((v, d) => <span key={d} className="small muted" style={{ fontFamily: "ui-monospace, monospace" }}>{v}</span>)}
        </span>
      ))}
    </div>
  );
  return (
    <Card title={{ en: "What a fixed table cannot see" }} note={{ en: "Vectors here are fixed random numbers per word (illustrative): that is exactly what a lookup table is." }}>
      <h3>{bank.title}</h3>
      {row(bank.a, "bank")}
      {row(bank.b, "bank")}
      <p className="small muted">"bank" gets the identical vector on the river and in the shop. The table has no way to tell them apart.</p>
      <h3 style={{ marginTop: 18 }}>{order.title}</h3>
      {row(order.a)}
      {row(order.b)}
      <p className="small muted" dir="ltr">Average of the vectors: sentence 1 → [{mean(order.a).join(", ")}], sentence 2 → [{mean(order.b).join(", ")}]. <b>Identical</b>: the lookup keeps the order, but averaging the vectors throws it away.</p>
    </Card>
  );
}

/* ---------- lesson 1: the model sees ids, not letters ---------- */
export function LetterBlind() {
  const word = "teddy bear";
  const merges = useMemo(() => learn(ALL, 25).merges, []);
  const toks = word.split(" ").flatMap((w) => encodeWord(w, merges));
  const letters = [...word.replace(/\s+/g, "")];
  return (
    <Card title={{ en: "What the model actually receives" }} note={{ en: "Pieces come from a tokenizer trained on our eight sentences; ids are made up (illustrative). A real tokenizer is trained once, then frozen." }}>
      <div className="small muted" dir="ltr">what you see: the {letters.length} letters of "{word}"</div>
      <div className="chips" dir="ltr" style={{ margin: "4px 0 10px" }}>{letters.map((c, i) => <span key={i} className="chip">{c}</span>)}</div>
      <div className="small muted" dir="ltr">what the model gets: {toks.length} token ids, nothing else</div>
      <div className="chips" dir="ltr" style={{ margin: "4px 0 10px" }}>
        {toks.map((x, i) => <span key={i} className="chip new" style={{ display: "inline-flex", flexDirection: "column", alignItems: "center" }}><span style={{ fontFamily: "ui-monospace, monospace" }}>{100 + (hashStr(x) % 900)}</span><span className="small muted">{x}</span></span>)}
      </div>
      <div className="small muted">The letters inside a piece are invisible to the model, which is one reason letter-counting questions are hard for it. (<code>_</code> marks the end of a word.)</div>
    </Card>
  );
}

/* ---------- lesson 1: special tokens and padding (no attention needed) ---------- */
const BATCH = [["What", "a", "cute", "teddy bear", "!"], ["Hello", "!"], ["A", "cute", "teddy bear", "is", "reading", "."]];
export function BatchPadding() {
  const narrow = useNarrow();
  const L = Math.max(...BATCH.map((s) => s.length)) + 2;
  const rows = BATCH.map((s) => ["[BOS]", ...s, "[EOS]"].concat(Array(L - s.length - 2).fill("[PAD]")));
  const real = rows.flat().filter((x) => x !== "[PAD]").length;
  const cell = (x: string, i: number) => {
    const special = x.startsWith("[");
    const pad = x === "[PAD]";
    return (
      <span key={i} className="chip" style={{ textAlign: "center", padding: "2px 4px", opacity: pad ? 0.55 : 1, borderStyle: pad ? "dashed" : "solid", borderColor: special && !pad ? "var(--accent2)" : undefined, background: special && !pad ? "color-mix(in srgb, var(--accent2) 14%, transparent)" : undefined }}>{x}</span>
    );
  };
  return (
    <Card title={{ en: "A batch must be a rectangle" }} note={{ en: "Three sentences of different length become one table: $B=3$ sequences, each of length $L=%L%$; special tokens are highlighted.".replace("%L%", String(L)) }}>
      <div dir="ltr" style={{ margin: "10px 0", display: "grid", gap: 4, ...(narrow ? { gridAutoFlow: "column", gridTemplateColumns: `repeat(${rows.length}, minmax(0, 1fr))`, gridTemplateRows: `repeat(${L}, auto)` } : { gridTemplateColumns: `repeat(${L}, minmax(0, 1fr))`, alignItems: "stretch" }) }}>
        {rows.flatMap((r, i) => r.map((x, k) => cell(x, i * L + k)))}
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
  const L = Math.max(...BATCH.map((s) => s.length)) + 2;
  const toks = ["[BOS]", ...BATCH[1], "[EOS]"].concat(Array(L - BATCH[1].length - 2).fill("[PAD]"));
  const X = toks.map((w) => (w === "[PAD]" ? [0, 0, 0, 0] : hashVec(w)));
  const keep = toks.map((w) => w !== "[PAD]");
  const open = attention(X, X, X, false), masked = attention(X, X, X, false, keep);
  const leak = open.weights[1].reduce((s, x, j) => s + (keep[j] ? 0 : x), 0);
  const names = toks.map((w) => w.replace(/[[\]]/g, ""));
  const map = (title: string, m: number[][]) => (
    <div>
      <div className="small muted" dir="ltr">{title}</div>
      <Heatmap m={m} cell={30} rowLabels={names} colLabels={names.map((w) => (w === "PAD" ? "pad" : w.slice(0, 3)))} />
    </div>
  );
  return (
    <Card title={{ en: "Ignoring padding" }} note={{ en: "One padded sentence from the batch. Vectors are random numbers (illustrative); the attention computation is the real one." }}>
      <p className="small muted" style={{ marginTop: 0 }}><Rich text={"Padded positions carry no information, so no real token should look at them. Add $-\\infty$ to their scores before the softmax: their weight becomes exactly 0."} /></p>
      <div className="row" style={{ justifyContent: "center", alignItems: "flex-start", gap: 20 }}>
        {map("without the mask", open.weights)}
        {map("with the mask", masked.weights)}
      </div>
      <p className="small muted"><Rich text={`Rows are queries, columns are keys. Without the mask, the token "Hello" puts **${(leak * 100).toFixed(0)}%** of its attention on padding, although [PAD] is a zero vector: a score of 0 still gets weight $e^0$ in the softmax. With the mask that share is 0.`} /></p>
    </Card>
  );
}
