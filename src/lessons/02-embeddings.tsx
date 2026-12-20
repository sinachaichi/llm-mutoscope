import { useMemo, useRef, useState } from "react";
import { ContextFree } from "./visuals";
import { Card, LinePlot, MatrixTable, Rich, Walkthrough, l, type WalkStep, Bidi } from "../components/ui";
import { ui, useI18n } from "../i18n";
import { cosine, type Vec } from "../lib/math";
import { mulberry32 } from "../lib/nn";
import { cbowExample, epoch, initW2V, makePairs, meanLoss, probs, type W2V } from "../lib/w2v";
import { W2V_GROUPS, W2V_IDS, W2V_SEED, W2V_WORDS } from "../lib/w2vDemo";

/* ================= 1. one-hot ================= */
function OneHot() {
  const { t } = useI18n();
  const V = ["cat", "dog", "mat", "sat"];
  const I = V.map((_, i) => V.map((_, j) => (i === j ? 1 : 0)));
  return (
    <Card title={l("The naive start: one-hot vectors")}>
      <p>
        <Rich text={t(l(
          "The simplest way to feed a token to a network is a **one-hot** vector of size $V$ (the vocabulary size): all zeros, with a 1 at the token's id. It has two problems. It is huge and sparse ($V$ is tens of thousands or more). And it carries no similarity: for any two different tokens $\\cos(e_i, e_j)=0$, so \"cat\" is exactly as far from \"dog\" as from \"sat\"."))} />
      </p>
      <MatrixTable m={I} rows={V} cols={V} digits={0} caption="pairwise dot products of one-hot vectors = identity" />
      <p style={{ marginBottom: 0 }}>
        <Rich text={t(l(
          "The fix is a **learned embedding**: a dense vector of a few hundred dimensions per token, trained so that useful similarities appear as geometry."))} />
      </p>
    </Card>
  );
}

/* ================= 2. the lookup ================= */
const VOCAB = ["the", "cat", "sat", "dog", "mat", "on"];
const E: number[][] = [
  [0.1, -0.2, 0.0, 0.3],
  [0.8, 0.5, -0.4, 0.1],
  [-0.3, 0.7, 0.6, -0.5],
  [0.7, 0.6, -0.3, 0.2],
  [0.2, -0.6, 0.5, 0.4],
  [-0.1, 0.0, 0.2, -0.7],
];
const SENT = [0, 1, 2];

const cell = (v: number): React.CSSProperties => ({
  background: `color-mix(in srgb, ${v >= 0 ? "var(--accent)" : "var(--accent2)"} ${Math.round(Math.abs(v) * 75)}%, transparent)`,
});

function Table({ rows, labels, hl, title }: { rows: number[][]; labels: string[]; hl?: number[]; title: string }) {
  return (
    <div>
      <div className="small muted" dir="ltr">{title}</div>
      <table className="mat emb">
        <tbody>
          {rows.map((r, i) => (
            <tr key={i}>
              <th className={hl?.includes(i) ? "hl" : ""}>{labels[i]}</th>
              {r.map((v, j) => <td key={j} className={hl?.includes(i) ? "hl" : ""} style={cell(v)}>{v.toFixed(1)}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Viz({ i }: { i: number }) {
  const ids = SENT;
  const X = ids.map((id) => E[id]);
  return (
    <div className="row" style={{ justifyContent: "center", gap: 28, padding: 8 }}>
      <div>
        <div className="small muted" dir="ltr">text → ids</div>
        <div className="chips" style={{ flexDirection: "column", alignItems: "stretch" }}>
          {ids.map((id, k) => (
            <span key={k} className="chip new">{VOCAB[id]} → {id}</span>
          ))}
        </div>
      </div>
      {i >= 1 && <Table rows={E} labels={VOCAB.map((w, k) => `${k} ${w}`)} hl={ids} title={`E  (V=${VOCAB.length} × d=4)`} />}
      {i >= 1 && <Table rows={X} labels={ids.map((id) => VOCAB[id])} title={`X = E[ids]  (n=${ids.length} × d=4)`} />}
      {i >= 2 && (
        <div style={{ alignSelf: "center" }} dir="ltr" className="small">
          <div className="muted">one-hot × E</div>
          {ids.map((id, k) => (
            <div key={k} className="chip" style={{ margin: 2 }}>
              [{VOCAB.map((_, j) => (j === id ? 1 : 0)).join(",")}] · E = E[{id}]
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

const steps: WalkStep[] = [
  { text: l("The tokenizer gave us integer ids. An id by itself carries no meaning: id 7 is not \"more\" than id 3.") },
  { text: l("The model owns an **embedding table** $E \\in \\mathbb{R}^{V \\times d}$ with one row per vocabulary entry. Looking up row `id` gives a $d$-dimensional vector. The sentence becomes a matrix $X \\in \\mathbb{R}^{n \\times d}$. In the Transformer, $d$ is called $d_{\\text{model}}$.") },
  { text: l("Lookup is the same as multiplying a one-hot vector by $E$. Frameworks implement it as indexing because the multiplication would waste time on zeros.") },
  { text: l("$E$ is just a parameter matrix: it starts random and is trained by gradient descent. Two ways to train it: jointly with the rest of the model (what Transformers do), or on its own with a proxy task (word2vec, next).") },
];

/* ================= 3. word2vec ================= */
const SENTENCE = ["A", "cute", "teddy bear", "is", "reading"];

function Arch() {
  const nIn = 6, nHid = 2, nOut = 6;
  const yIn = (i: number) => 28 + i * 30, yH = (i: number) => 88 + i * 50, yOut = (i: number) => 28 + i * 30;
  return (
    <svg viewBox="0 0 520 230" width="100%" style={{ maxWidth: 520 }}>
      {Array.from({ length: nIn }).flatMap((_, i) => Array.from({ length: nHid }).map((_, j) => <line key={`a${i}${j}`} x1={90} y1={yIn(i)} x2={250} y2={yH(j)} stroke="var(--line)" />))}
      {Array.from({ length: nHid }).flatMap((_, j) => Array.from({ length: nOut }).map((_, k) => <line key={`b${j}${k}`} x1={250} y1={yH(j)} x2={410} y2={yOut(k)} stroke="var(--line)" />))}
      {Array.from({ length: nIn }).map((_, i) => <circle key={i} cx={90} cy={yIn(i)} r={9} fill={i === 0 ? "var(--accent)" : "var(--panel)"} stroke="var(--ink)" />)}
      {Array.from({ length: nHid }).map((_, j) => <circle key={j} cx={250} cy={yH(j)} r={11} fill="var(--accent2)" stroke="var(--ink)" />)}
      {Array.from({ length: nOut }).map((_, k) => <circle key={k} cx={410} cy={yOut(k)} r={9} fill="var(--panel)" stroke="var(--ink)" style={{ opacity: 0.4 + (k === 1 ? 0.6 : 0) }} />)}
      <text x={90} y={14} textAnchor="middle" fontSize="11" fill="var(--ink)">input: one-hot (V)</text>
      <text x={250} y={74} textAnchor="middle" fontSize="11" fill="var(--ink)">hidden (d) = embedding</text>
      <text x={410} y={14} textAnchor="middle" fontSize="11" fill="var(--ink)">output: softmax (V)</text>
      <foreignObject x={110} y={198} width={120} height={28}><div style={{ textAlign: "center", fontSize: 12, color: "var(--muted)" }}><Rich text={"$W_{in}\\ (V\\times d)$"} /></div></foreignObject>
      <foreignObject x={270} y={198} width={120} height={28}><div style={{ textAlign: "center", fontSize: 12, color: "var(--muted)" }}><Rich text={"$W_{out}\\ (d\\times V)$"} /></div></foreignObject>
    </svg>
  );
}

function Pairs() {
  const { t } = useI18n();
  const [center, setCenter] = useState(2);
  const [win, setWin] = useState(2);
  const [mode, setMode] = useState<"skip" | "cbow">("skip");
  const ids = SENTENCE.map((_, i) => i);
  const skip = makePairs([ids], win).filter(([c]) => c === center);
  const cb = cbowExample(ids, center, win);
  return (
    <Card title={l("Try it: the two proxy tasks")}>
      <p className="small muted"><Rich text={t(l("Click a word to make it the centre. The window is how many words on each side count as context."))} /></p>
      <div className="chips" style={{ marginBottom: 10 }}>
        {SENTENCE.map((w, i) => {
          const isC = i === center, inCtx = i !== center && Math.abs(i - center) <= win;
          return (
            <button key={i} className="chip" onClick={() => setCenter(i)} style={{ cursor: "pointer", ...(isC ? { borderColor: "var(--accent)", background: "color-mix(in srgb, var(--accent) 25%, transparent)" } : inCtx ? { borderColor: "var(--accent2)", background: "color-mix(in srgb, var(--accent2) 18%, transparent)" } : { opacity: 0.55 }) }}>{w}</button>
          );
        })}
      </div>
      <div className="row" dir="ltr" style={{ marginBottom: 8 }}>
        <label>window = {win} <input type="range" min={1} max={3} value={win} onChange={(e) => setWin(+e.target.value)} style={{ width: 120 }} /></label>
        <button className="pill" onClick={() => setMode("skip")} style={mode === "skip" ? { borderColor: "var(--accent)" } : undefined}>skip-gram</button>
        <button className="pill" onClick={() => setMode("cbow")} style={mode === "cbow" ? { borderColor: "var(--accent)" } : undefined}>CBOW</button>
      </div>
      {mode === "skip" ? (
        <>
          <p><Rich text={t(l("**Skip-gram**: the centre word predicts each context word, one training pair per context word."))} /></p>
          <div className="chips">{skip.map(([c, o], k) => <span key={k} className="chip new">{SENTENCE[c]} → {SENTENCE[o]}</span>)}</div>
        </>
      ) : (
        <>
          <p><Rich text={t(l("**CBOW** (continuous bag of words): the context words together predict the centre word. Their embeddings are averaged, so word order inside the window is ignored."))} /></p>
          <div className="chips"><span className="chip new">{"{" + cb.context.map((i) => SENTENCE[i]).join(", ") + "}"} → {SENTENCE[cb.center]}</span></div>
        </>
      )}
    </Card>
  );
}

const GROUP_COLOR = ["var(--accent)", "var(--accent2)", "var(--accent3)", "var(--muted)", "var(--bad)"];
const GROUP_NAME = ["animals", "verbs", "places", "function words", "chased"];

function Train() {
  const { t } = useI18n();
  const pairs = useMemo(() => makePairs(W2V_IDS, 2), []);
  const model = useRef<W2V>(initW2V(W2V_WORDS.length, 2, W2V_SEED));
  const rnd = useRef(mulberry32(W2V_SEED));
  const [losses, setLosses] = useState<number[]>([meanLoss(model.current, pairs)]);
  const [, bump] = useState(0);
  const run = (n: number) => {
    const ls = [...losses];
    for (let e = 0; e < n; e++) { epoch(model.current, pairs, 0.02, rnd.current); ls.push(meanLoss(model.current, pairs)); }
    setLosses(ls);
    bump((x) => x + 1);
  };
  const reset = () => {
    model.current = initW2V(W2V_WORDS.length, 2, W2V_SEED);
    rnd.current = mulberry32(W2V_SEED);
    setLosses([meanLoss(model.current, pairs)]);
  };
  const W = model.current.Win;
  const xs = W.map((v) => v[0]), ys = W.map((v) => v[1]);
  const [x0, x1, y0, y1] = [Math.min(...xs) - 0.5, Math.max(...xs) + 0.5, Math.min(...ys) - 0.5, Math.max(...ys) + 0.5];
  const sx = (x: number) => 20 + ((x - x0) / (x1 - x0)) * 440, sy = (y: number) => 14 + (1 - (y - y0) / (y1 - y0)) * 250;
  const cat = W2V_WORDS.indexOf("cat");
  const p = probs(model.current, cat);
  const top = p.map((v, i) => ({ w: W2V_WORDS[i], v })).sort((a, b) => b.v - a.v).slice(0, 4);
  return (
    <Card
      title={l("Try it: train word2vec in your browser")}
      note={l("Real skip-gram with a full softmax and exact gradients, embedding size $d=2$ so it can be drawn, 33 tiny sentences, window 2, learning rate 0.02, fixed seed. Nothing here is hand-placed.")}
    >
      <div className="row" dir="ltr" style={{ marginBottom: 8 }}>
        <button className="btn primary" onClick={() => run(5)}>train 5 epochs</button>
        <button className="btn" onClick={() => run(55)}>train 55 more</button>
        <button className="btn" onClick={reset}>reset</button>
        <span className="small muted">epochs: {losses.length - 1}</span>
      </div>
      <div className="row" style={{ alignItems: "flex-start" }}>
        <svg viewBox="0 0 480 280" width="100%" style={{ maxWidth: 480, background: "var(--bg)", border: "1px solid var(--line)", borderRadius: 10 }}>
          {W2V_WORDS.map((w, i) => (
            <g key={w}>
              <circle cx={sx(W[i][0])} cy={sy(W[i][1])} r={5} fill={GROUP_COLOR[W2V_GROUPS[w]]} />
              <text x={sx(W[i][0]) + 7} y={sy(W[i][1]) + 4 + (W2V_GROUPS[w] === 0 ? (["cat", "dog", "mouse"].indexOf(w) - 1) * 10 : W2V_GROUPS[w] === 1 ? (["sat", "slept", "ran"].indexOf(w) - 1) * 10 : W2V_GROUPS[w] === 2 ? (["mat", "rug", "sofa"].indexOf(w) - 1) * 10 : 0)} fontSize="11" fill="var(--ink)">{w}</text>
            </g>
          ))}
        </svg>
        <div className="grow">
          <div className="small muted" dir="ltr">mean loss per pair (−log p)</div>
          <LinePlot series={[losses]} height={120} width={300} yMin={0} />
          <div className="small muted" dir="ltr" style={{ marginTop: 8 }}>P(context | centre = "cat"), top 4:</div>
          <div className="chips">{top.map((x) => <span key={x.w} className="chip">{x.w} {x.v.toFixed(2)}</span>)}</div>
        </div>
      </div>
      <div className="row small muted" dir="ltr" style={{ marginTop: 8 }}>
        {GROUP_NAME.map((g, i) => <span key={g}><span style={{ color: GROUP_COLOR[i] }}>●</span> {g}</span>)}
      </div>
      <p className="small muted"><Rich text={t(l("Train and watch: the loss falls, and words that appear in the same contexts (cat, dog, mouse; mat, rug, sofa; sat, slept, ran) land on top of each other. Nobody told the model these groups exist. It only learned to predict neighbours, and the geometry is a by-product. That is the **distributional hypothesis**. The loss cannot reach 0 because several different words are valid neighbours of the same centre word."))} /></p>
    </Card>
  );
}

const w2vSteps: WalkStep[] = [
  { text: l("**Idea.** Train a small network on a *proxy task* over billions of words of text, and keep only its first layer. Nobody cares about the task itself; the useful by-product is the embedding table.") },
  { text: l("**Architecture** (skip-gram). Input: the one-hot vector $x_c\\in\\mathbb{R}^V$ of the centre word. Hidden layer of size $d$ with no nonlinearity: $h = W_{in}^\\top x_c$, which is just row $c$ of $W_{in}\\in\\mathbb{R}^{V\\times d}$. Output: scores $z = W_{out}^\\top h\\in\\mathbb{R}^V$ and $p=\\text{softmax}(z)$, the predicted distribution over context words.") },
  { text: l("**Loss.** For a true context word $o$ the loss is $-\\log p_o$ (cross-entropy with a one-hot target), averaged over all pairs. It is small only if the model puts probability on the words that really appear near $c$.") },
  { text: l("**Gradient.** For softmax followed by cross-entropy, $\\partial L/\\partial z = p - y$ where $y$ is the one-hot target. Then $\\partial L/\\partial W_{out}=h\\,(p-y)^\\top$ and $\\partial L/\\partial h = W_{out}(p-y)$, which updates row $c$ of $W_{in}$. A unit test checks these formulas against finite differences.") },
  { text: l("**Why it works.** Two words that occur in the same contexts must produce similar output distributions $p$. With the same $W_{out}$ for both, that forces their hidden vectors $h$ to be close. Similar context, similar embedding.") },
  { text: l("**Cost note.** A full softmax touches all $V$ outputs for every pair. Real word2vec replaces it with negative sampling or a hierarchical softmax (Mikolov et al., 2013b) to stay fast.") },
];

/* ================= 4. geometry playground (hand-placed vectors) ================= */
const WORDS: Record<string, Vec> = {
  man: [2, 1], woman: [2, 3], king: [5, 1.2], queen: [5.2, 3.0],
  cat: [-3, 2], dog: [-3.5, 1], kitten: [-2.5, 3], puppy: [-3.2, 2.8],
  car: [0, -4], truck: [1, -4.5], bus: [-0.5, -5],
};
const names = Object.keys(WORDS);
const sx = (x: number) => 40 + ((x + 6) / 13) * 520;
const sy = (y: number) => 20 + ((6 - y) / 12) * 300;

function Playground() {
  const { t } = useI18n();
  const [a, setA] = useState("cat");
  const [b, setB] = useState("dog");
  const [p, setP] = useState(["king", "man", "woman"]);
  const target = WORDS[p[0]].map((v, i) => v - WORDS[p[1]][i] + WORDS[p[2]][i]);
  const ranked = names.filter((n) => !p.includes(n)).map((n) => ({ n, c: cosine(WORDS[n], target) })).sort((x, y) => y.c - x.c);
  const sel = (v: string, f: (s: string) => void) => (
    <select value={v} onChange={(e) => f(e.target.value)} className="pill" dir="ltr">{names.map((n) => <option key={n}>{n}</option>)}</select>
  );
  return (
    <Card title={l("Try it: cosine similarity and analogies")} note={l(`These 2D points are hand placed (${t(ui.illustrative)}) so you can play with the geometry. Unlike the trained demo above, they are not learned. Real embeddings have hundreds to thousands of dimensions.`)}>
      <svg viewBox="0 0 600 340" width="100%" style={{ maxWidth: 600 }}>
        <line x1={sx(-6)} x2={sx(7)} y1={sy(0)} y2={sy(0)} stroke="var(--line)" />
        <line x1={sx(0)} x2={sx(0)} y1={sy(-6)} y2={sy(6)} stroke="var(--line)" />
        {[a, b].map((n, k) => (
          <line key={n + k} x1={sx(0)} y1={sy(0)} x2={sx(WORDS[n][0])} y2={sy(WORDS[n][1])} stroke={k ? "var(--accent2)" : "var(--accent)"} strokeWidth={2.5} />
        ))}
        {names.map((n) => (
          <g key={n} className="pt" onClick={() => setA(n)}>
            <circle cx={sx(WORDS[n][0])} cy={sy(WORDS[n][1])} r={5} fill={n === a ? "var(--accent)" : n === b ? "var(--accent2)" : "var(--muted)"} />
            <text x={sx(WORDS[n][0]) + 8} y={sy(WORDS[n][1]) + 4} fontSize="12" fill="var(--ink)">{n}</text>
          </g>
        ))}
      </svg>
      <div className="row">
        {sel(a, setA)} {sel(b, setB)}
        <span dir="ltr">cos(<b>{a}</b>, <b>{b}</b>) = <b>{cosine(WORDS[a], WORDS[b]).toFixed(3)}</b></span>
      </div>
      <p className="small muted"><Rich text={t(l("Cosine similarity compares direction, not length: 1 means same direction, 0 orthogonal, -1 opposite. Click a point to set the first word."))} /></p>
      <h3 style={{ marginTop: 18 }}><Bidi text={t(l("Analogy arithmetic"))} /></h3>
      <div className="row" dir="ltr">
        {sel(p[0], (v) => setP([v, p[1], p[2]]))} − {sel(p[1], (v) => setP([p[0], v, p[2]]))} + {sel(p[2], (v) => setP([p[0], p[1], v]))}
        <span>→ nearest: <b>{ranked[0].n}</b> (cos {ranked[0].c.toFixed(3)}), then {ranked[1].n} ({ranked[1].c.toFixed(3)})</span>
      </div>
      <p className="small muted"><Rich text={t(l("The famous king − man + woman ≈ queen works here because we placed the points so. In real embeddings it is approximate, and the standard demo excludes the input words from the search, otherwise the nearest vector is often one of them."))} /></p>
    </Card>
  );
}

/* ================= lesson ================= */
export function Embeddings() {
  const { t } = useI18n();
  return (
    <>
      <Card>
        <p><Rich text={t(l("A network needs numbers, and the tokenizer gave us integer ids. This lesson is about what to turn those ids into. The answer, the **embedding**, is the first layer of every language model, and understanding how it can be learned prepares the ground for everything after."))} /></p>
      </Card>
      <OneHot />
      <Walkthrough steps={steps} render={(i) => <Viz i={i} />} />
      <Card title={l("word2vec: learning E with a proxy task")} note={l("Mikolov et al., 2013, \"Efficient Estimation of Word Representations in Vector Space\".")}>
        <Walkthrough steps={w2vSteps} render={() => <Arch />} />
      </Card>
      <Pairs />
      <Train />
      <Playground />
      <ContextFree />
      <Card title={l("The limit that motivates everything after")}>
        <p><Rich text={t(l("An embedding table is a **static** lookup: one fixed vector per token, whatever the context. Making vectors depend on context is the job of the next two lessons: first recurrent networks, then attention."))} /></p>
      </Card>
    </>
  );
}
