import { useMemo, useRef, useState } from "react";
import { ContextFree } from "./visuals";
import { Card, LinePlot, Rich, Walkthrough, l, useNarrow, type WalkStep, Bidi } from "../components/ui";
import { ui, useI18n } from "../i18n";
import { cosine, type Vec } from "../lib/math";
import { mulberry32 } from "../lib/nn";
import { cbowExample, epoch, initW2V, makePairs, meanLoss, probs, type W2V } from "../lib/w2v";
import { W2V_GROUPS, W2V_IDS, W2V_SEED, W2V_WORDS } from "../lib/w2vDemo";

/* ================= 1. one-hot ================= */
function OneHot() {
  const { t } = useI18n();
  return (
    <Card title={l("The naive start: one-hot vectors")}>
      <p>
        <Rich text={t(l(
          "The simplest way to feed a token to a network is a **one-hot** vector of size $V$ (the vocabulary size): all zeros, with a 1 at the token's id. It has two problems. It is huge and sparse ($V$ is tens of thousands or more). And it carries no similarity: for any two different tokens $\\cos(e_i, e_j)=0$, so \"cat\" is exactly as far from \"dog\" as from \"sat\"."))} />
      </p>
      <p style={{ marginBottom: 0 }}>
        <Rich text={t(l(
          "The fix is a **learned embedding**: a dense vector of hundreds to thousands of numbers per token, trained so that useful similarities appear as geometry."))} />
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

const AV = ["A", "cute", "teddy bear", "is", "reading", "."];
const A_C = 2, A_O = 1; // centre word "teddy bear", true context word "cute"
const A_MODEL = initW2V(AV.length, 2, 7);

/** Same-context words end up close: a tiny real training run (seeded). */
const SIM = (() => {
  const m = initW2V(6, 2, 3), r = mulberry32(1);
  const pairs: [number, number][] = [[0, 2], [0, 3], [1, 2], [1, 3], [4, 2], [4, 5]];
  const before = [0, 1, 4].map((k) => [...m.Win[k]]);
  for (let e = 0; e < 200; e++) epoch(m, pairs, 0.1, r);
  return { before, after: [0, 1, 4].map((k) => [...m.Win[k]]) };
})();

const Cap = ({ x, y, w = 600, t, c = "var(--muted)" }: { x: number; y: number; w?: number; t: string; c?: string }) => (
  <foreignObject x={x - w / 2} y={y} width={w} height={40} style={{ overflow: "visible" }}><div style={{ textAlign: "center", fontSize: 13, color: c }}><Rich text={t} /></div></foreignObject>
);

function SimilarContexts() {
  const names = ["cat", "dog", "mat"], col = ["var(--accent)", "var(--accent2)", "var(--accent3)"];
  const all = [...SIM.before, ...SIM.after].flat();
  const lim = Math.max(...all.map(Math.abs)) * 1.15;
  const X = (v: number) => 150 + (v / lim) * 120, Y = (v: number) => 130 - (v / lim) * 100;
  const narrow = useNarrow();
  const [dx, dy] = narrow ? [0, 250] : [330, 0]; // where the second panel goes
  return (
    <svg role="img" aria-label="Positions of cat, dog and mat before and after training: cat and dog end up close together" viewBox={narrow ? "0 0 300 540" : "0 0 640 260"} width="100%" style={{ direction: "ltr" }}>
      <rect x={20} y={20} width={260} height={220} rx={10} fill="var(--panel)" stroke="var(--axis)" />
      <text x={150} y={14} textAnchor="middle" fontSize="12" fill="var(--muted)">before training</text>
      <rect x={20 + dx} y={20 + dy} width={260} height={220} rx={10} fill="var(--panel)" stroke="var(--axis)" />
      <text x={150 + dx} y={14 + dy} textAnchor="middle" fontSize="12" fill="var(--muted)">after training</text>
      {[0, 1, 2].map((k) => (
        <g key={k}>
          <circle cx={X(SIM.before[k][0])} cy={Y(SIM.before[k][1])} r={7} fill={col[k]} />
          <text x={X(SIM.before[k][0]) + 10} y={Y(SIM.before[k][1]) + 4} fontSize="13" fontWeight={600} fill={col[k]} stroke="var(--panel)" strokeWidth={3} paintOrder="stroke">{names[k]}</text>
          <circle cx={X(SIM.after[k][0]) + dx} cy={Y(SIM.after[k][1]) + dy} r={7} fill={col[k]} />
          <text x={X(SIM.after[k][0]) + dx + 10} y={Y(SIM.after[k][1]) + dy + 4 + (k === 1 ? 19 : 0)} fontSize="13" fontWeight={600} fill={col[k]} stroke="var(--panel)" strokeWidth={3} paintOrder="stroke">{names[k]}</text>
        </g>
      ))}
      {!narrow && (
        <>
          <path d="M290 130 H340" stroke="var(--muted)" strokeWidth={2} markerEnd="url(#sarr)" />
          <defs><marker id="sarr" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto"><path d="M0,0 L6,3 L0,6 z" fill="var(--muted)" /></marker></defs>
          <text x={315} y={122} textAnchor="middle" fontSize="11" fill="var(--muted)">train</text>
        </>
      )}
      {narrow ? (
        <>
          <text x={150} y={512} textAnchor="middle" fontSize="12" fill="var(--muted)">cat and dog share both neighbour words</text>
          <text x={150} y={530} textAnchor="middle" fontSize="12" fill="var(--muted)">(the, sat); mat shares only one</text>
        </>
      ) : (
        <text x={320} y={254} textAnchor="middle" fontSize="12" fill="var(--muted)">cat and dog share both neighbour words (the, sat); mat shares only one</text>
      )}
    </svg>
  );
}

function Arch({ i }: { i: number }) {
  const narrow = useNarrow();
  if (i === 4) return <SimilarContexts />;
  const m = A_MODEL, V = AV.length, d = 2;
  const h = m.Win[A_C], p = probs(m, A_C);
  const dz = p.map((x, k) => x - (k === A_O ? 1 : 0));
  const [W, xIn, xH, xOut, barX, barW] = narrow ? [360, 82, 150, 222, 84, 24] : [680, 130, 290, 450, 112, 60];
  const mid = W / 2;
  const yIn = (k: number) => 44 + k * 38, yH = (k: number) => 110 + k * 70, yOut = yIn;
  const sampled = new Set([A_O, 0, 5]);
  const bar = (v: number, max: number) => Math.min(barW, (Math.abs(v) / max) * barW);
  return (
    <svg role="img" aria-label="Skip-gram network: a one-hot input, a small hidden layer and one output per word" viewBox={`0 0 ${W} 300`} width="100%" style={{ direction: "ltr" }}>
      {Array.from({ length: V }).flatMap((_, k) => Array.from({ length: d }).map((_, j) => (
        <line key={`a${k}${j}`} x1={xIn} y1={yIn(k)} x2={xH} y2={yH(j)} stroke={i >= 1 && k === A_C ? "var(--accent)" : "var(--axis)"} strokeWidth={i >= 1 && k === A_C ? 2.5 : 1} opacity={i >= 1 && k !== A_C ? 0.2 : 0.8} />
      )))}
      {Array.from({ length: d }).flatMap((_, j) => Array.from({ length: V }).map((_, k) => (
        <line key={`b${j}${k}`} x1={xH} y1={yH(j)} x2={xOut} y2={yOut(k)} stroke={i === 2 && k === A_O ? "var(--accent2)" : "var(--axis)"} strokeWidth={i === 2 && k === A_O ? 2.5 : 1} opacity={i === 2 && k !== A_O ? 0.2 : i === 5 && !sampled.has(k) ? 0.12 : 0.8} />
      )))}
      {AV.map((w, k) => (
        <g key={"in" + k}>
          <circle cx={xIn} cy={yIn(k)} r={11} fill={k === A_C ? "var(--accent)" : "var(--panel)"} stroke="var(--ink)" />
          <text x={xIn - 17} y={yIn(k) + 4} textAnchor="end" fontSize="12" fill="var(--ink)" fontWeight={k === A_C ? 700 : 400}>{w}</text>
          {i === 0 && <text x={xIn} y={yIn(k) + 4} textAnchor="middle" fontSize="11" fill={k === A_C ? "#fff" : "var(--muted)"}>{k === A_C ? 1 : 0}</text>}
        </g>
      ))}
      {Array.from({ length: d }).map((_, j) => (
        <g key={"h" + j}>
          <circle cx={xH} cy={yH(j)} r={19} fill="var(--accent2)" stroke="var(--ink)" />
          {i >= 1 && <text x={xH} y={yH(j) + 4} textAnchor="middle" fontSize="11" fontWeight={700} fill="#fff">{h[j].toFixed(2)}</text>}
        </g>
      ))}
      {AV.map((w, k) => {
        const isT = k === A_O;
        const faded = (i === 2 && !isT) || (i === 5 && !sampled.has(k));
        return (
          <g key={"o" + k} opacity={faded ? 0.3 : 1}>
            <circle cx={xOut} cy={yOut(k)} r={11} fill={isT && i >= 2 ? "var(--accent2)" : "var(--panel)"} stroke="var(--ink)" />
            <text x={xOut + 17} y={yOut(k) + 4} fontSize="12" fill="var(--ink)" fontWeight={isT ? 700 : 400}>{w}</text>
            {(i === 1 || i === 2) && <g><rect x={xOut + barX} y={yOut(k) - 6} width={bar(p[k], 0.4)} height={12} rx={3} fill="var(--accent)" /><text x={xOut + barX + 4 + bar(p[k], 0.4)} y={yOut(k) + 4} fontSize="11" fill="var(--muted)">{p[k].toFixed(2)}</text></g>}
            {i === 3 && <g><rect x={xOut + barX} y={yOut(k) - 6} width={bar(dz[k], 1)} height={12} rx={3} fill={dz[k] > 0 ? "var(--bad)" : "var(--accent3)"} /><text x={xOut + barX + 4 + bar(dz[k], 1)} y={yOut(k) + 4} fontSize="11" fill="var(--muted)">{(dz[k] > 0 ? "+" : "") + dz[k].toFixed(2)}</text></g>}
            {i === 5 && sampled.has(k) && <text x={xOut + barX} y={yOut(k) + 4} fontSize="11" fill="var(--accent3)">{isT ? "target" : "negative"}</text>}
          </g>
        );
      })}
      <Cap x={xIn} y={0} w={narrow ? 76 : 160} t={narrow ? "one-hot" : "input: one-hot ($V$)"} />
      <Cap x={xH} y={0} w={narrow ? 80 : 190} t={narrow ? "embedding" : "hidden ($d$) = embedding"} />
      <Cap x={xOut} y={0} w={narrow ? 70 : 120} t={narrow ? "output" : "output ($V$)"} />
      <foreignObject x={(xIn + xH) / 2 - 40} y={232} width={80} height={28}><div style={{ textAlign: "center", fontSize: 12, color: "var(--muted)" }}><Rich text={"$W_{in}$"} /></div></foreignObject>
      <foreignObject x={(xH + xOut) / 2 - 40} y={232} width={80} height={28}><div style={{ textAlign: "center", fontSize: 12, color: "var(--muted)" }}><Rich text={"$W_{out}$"} /></div></foreignObject>
      {i === 1 && <Cap x={mid} y={258} w={W} t={"row of $W_{in}$ gives $h$, then $p=\\text{softmax}(W_{out}^{\\top}h)$"} />}
      {i === 2 && <Cap x={mid} y={258} w={W} c="var(--ink)" t={`loss $=-\\log p_{\\text{cute}}=${(-Math.log(p[A_O])).toFixed(2)}$`} />}
      {i === 3 && <Cap x={mid} y={258} w={W} t="bars show $p-y$: red outputs are pushed down, the green one up" />}
      {i === 5 && <Cap x={mid} y={258} w={W} t="negative sampling: update 3 outputs instead of all $V$" />}
    </svg>
  );
}

function Pairs() {
  const { t } = useI18n();
  const center = 2, win = 2;
  const ids = SENTENCE.map((_, i) => i);
  const skip = makePairs([ids], win).filter(([c]) => c === center);
  const cb = cbowExample(ids, center, win);
  return (
    <Card title={l("The two proxy tasks")}>
      <p className="small muted"><Rich text={t(l("The centre word is **teddy bear** and the window is 2: two words on each side count as context."))} /></p>
      <div className="chips" style={{ marginBottom: 10 }}>
        {SENTENCE.map((w, i) => (
          <span key={i} className="chip" style={i === center ? { borderColor: "var(--accent)", background: "color-mix(in srgb, var(--accent) 25%, transparent)" } : { borderColor: "var(--accent2)", background: "color-mix(in srgb, var(--accent2) 18%, transparent)" }}>{w}</span>
        ))}
      </div>
      <p><Rich text={t(l("**Skip-gram**: the centre word predicts each context word, one training pair per context word."))} /></p>
      <div className="chips">{skip.map(([c, o], k) => <span key={k} className="chip new">{SENTENCE[c]} → {SENTENCE[o]}</span>)}</div>
      <p><Rich text={t(l("**CBOW** (continuous bag of words): the context words together predict the centre word. Their embeddings are averaged, so word order inside the window is ignored."))} /></p>
      <div className="chips"><span className="chip new">{"{" + cb.context.map((i) => SENTENCE[i]).join(", ") + "}"} → {SENTENCE[cb.center]}</span></div>
    </Card>
  );
}

const GROUP_COLOR = ["var(--accent)", "var(--accent2)", "var(--accent3)", "var(--muted)", "var(--bad)"];
const GROUP_NAME = ["animals", "verbs", "places", "function words", "chased"];

/** Greedy label placement: try spots around each point, nearest first, and keep the first that touches no other label or point. */
function placeLabels(pts: { w: string; x: number; y: number }[], W: number, H: number) {
  const CH = 14, boxes: { x0: number; y0: number; x1: number; y1: number }[] = [];
  const dots = pts.map((p) => ({ x0: p.x - 6, y0: p.y - 6, x1: p.x + 6, y1: p.y + 6 }));
  const hit = (a: { x0: number; y0: number; x1: number; y1: number }, b: { x0: number; y0: number; x1: number; y1: number }) => a.x0 < b.x1 && a.x1 > b.x0 && a.y0 < b.y1 && a.y1 > b.y0;
  const crowd = (p: { x: number; y: number }) => pts.filter((q) => Math.hypot(q.x - p.x, q.y - p.y) < 40).length;
  return [...pts].sort((a, b) => crowd(b) - crowd(a)).map((p) => {
    const tw = p.w.length * 7.4;
    const cands: [number, number][] = [[8, 4], [-8 - tw, 4], [-tw / 2, -9], [-tw / 2, 19]];
    for (const r of [16, 30, 46]) for (let k = 0; k < 12; k++) { const t = (k / 12) * 2 * Math.PI; cands.push([r * Math.cos(t) - (Math.cos(t) < -0.3 ? tw : Math.cos(t) < 0.3 ? tw / 2 : 0), r * Math.sin(t) + 4]); }
    let best = cands[0], bi = 0;
    for (let i = 0; i < cands.length; i++) {
      const [dx, dy] = cands[i], x = p.x + dx, y = p.y + dy;
      const bx = { x0: x, y0: y - CH + 3, x1: x + tw, y1: y + 3 };
      if (bx.x0 < 2 || bx.x1 > W - 2 || bx.y0 < 2 || bx.y1 > H - 2) continue;
      if (boxes.some((o) => hit(bx, o)) || dots.some((d) => hit(bx, d))) continue;
      best = cands[i]; bi = i; break;
    }
    const lx = p.x + best[0], ly = p.y + best[1];
    boxes.push({ x0: lx, y0: ly - CH + 3, x1: lx + tw, y1: ly + 3 });
    return { w: p.w, x: p.x, y: p.y, lx, ly, tw, leader: bi >= 4 };
  });
}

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
  const narrow = useNarrow();
  const PW = narrow ? 330 : 480;
  const sx = (x: number) => 20 + ((x - x0) / (x1 - x0)) * (PW - 40), sy = (y: number) => 14 + (1 - (y - y0) / (y1 - y0)) * 250;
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
        <svg role="img" aria-label="Words as points in two dimensions, moved by training" viewBox={`0 0 ${PW} 280`} width="100%" style={{ maxWidth: PW, background: "var(--bg)", border: "1px solid var(--line)", borderRadius: 10 }}>
          {placeLabels(W2V_WORDS.map((w, i) => ({ w, x: sx(W[i][0]), y: sy(W[i][1]) })), PW, 280).map((q) => (
            <g key={q.w}>
              <text x={q.lx} y={q.ly} fontSize="12" fontWeight={600} fill={GROUP_COLOR[W2V_GROUPS[q.w]]} stroke="var(--bg)" strokeWidth={3} paintOrder="stroke">{q.w}</text>
            </g>
          ))}
          {W2V_WORDS.map((w, i) => <circle key={w} cx={sx(W[i][0])} cy={sy(W[i][1])} r={5} fill={GROUP_COLOR[W2V_GROUPS[w]]} stroke="var(--bg)" strokeWidth={1} />)}
        </svg>
        <div className="grow">
          <div className="small muted" dir="ltr">mean loss per pair (−log p): {losses[losses.length - 1].toFixed(2)}</div>
          {losses.length > 1 && <LinePlot series={[losses]} height={120} width={520} yMin={0} xLabel="epochs →" />}
          <div className="small muted" dir="ltr" style={{ marginTop: 8 }}>P(context | centre = "cat"), top 4:</div>
          <div className="chips">{top.map((x) => <span key={x.w} className="chip">{x.w} {x.v.toFixed(2)}</span>)}</div>
        </div>
      </div>
      <div className="row small muted" dir="ltr" style={{ marginTop: 8 }}>
        {GROUP_NAME.map((g, i) => <span key={g}><span style={{ color: GROUP_COLOR[i] }}>●</span> {g}</span>)}
      </div>
      <p className="small muted"><Rich text={t(l("Train and watch: the loss falls, and words that appear in the same contexts (cat, dog, mouse; mat, rug, sofa; sat, slept, ran) land on top of each other. Nobody told the model these groups exist. It only learned to predict neighbours, and the geometry is a by-product. It works because of the **distributional hypothesis**: words with similar meanings tend to appear in similar contexts. The loss cannot reach 0 because several different words are valid neighbours of the same centre word."))} /></p>
    </Card>
  );
}

const w2vSteps: WalkStep[] = [
  { text: l("**Idea.** Train a small network on a *proxy task* over billions of words of text, and keep only its first layer. Nobody cares about the task itself; the useful by-product is the embedding table.") },
  { text: l("**Architecture** (skip-gram). Input: the one-hot vector $x_c\\in\\mathbb{R}^V$ of the centre word. Hidden layer of size $d$ with no nonlinearity: $h = W_{in}^\\top x_c$, which is just row $c$ of $W_{in}\\in\\mathbb{R}^{V\\times d}$. Output: scores $z = W_{out}^\\top h\\in\\mathbb{R}^V$ and $p=\\text{softmax}(z)$, the predicted distribution over context words.") },
  { text: l("**Loss.** For a true context word $o$ the loss is $-\\log p_o$ (cross-entropy with a one-hot target), averaged over all pairs. It is small only if the model puts probability on the words that really appear near $c$.") },
  { text: l("**Gradient.** For softmax followed by cross-entropy, $\\partial L/\\partial z = p - y$ where $y$ is the one-hot target. Then $\\partial L/\\partial W_{out}=h\\,(p-y)^\\top$ and $\\partial L/\\partial h = W_{out}(p-y)$, which updates row $c$ of $W_{in}$. A unit test checks these formulas against finite differences.") },
  { text: l("**Why it works.** Two words that occur in the same contexts must produce similar output distributions $p$. With the same $W_{out}$ for both, that forces their hidden vectors $h$ to be close. Similar context, similar embedding.") },
  { text: l("**Cost note.** A full softmax touches all $V$ outputs for every pair. Real word2vec replaces it to stay fast (Mikolov et al., 2013b). Negative sampling, for example, only asks a few yes/no questions: is this the true context word, or one of a handful of random ones?") },
];

/* ================= 4. geometry playground (hand-placed vectors) ================= */
const WORDS: Record<string, Vec> = {
  man: [2, 1], woman: [2, 3], king: [5, 1.2], queen: [5.2, 3.0],
  cat: [-3, 2], dog: [-3.5, 1], kitten: [-2.5, 3], puppy: [-3.2, 2.8],
  car: [0, -4], truck: [1, -4.5], bus: [-0.5, -5],
};
const names = Object.keys(WORDS);
const sy = (y: number) => 20 + ((6 - y) / 12) * 300;

function Playground() {
  const { t } = useI18n();
  const [a, setA] = useState("cat");
  const [b, setB] = useState("dog");
  const [p, setP] = useState(["king", "man", "woman"]);
  const narrow = useNarrow();
  const PW = narrow ? 330 : 600;
  const sx = (x: number) => (narrow ? 24 : 40) + ((x + 6) / 13) * (PW - (narrow ? 44 : 80));
  const target = WORDS[p[0]].map((v, i) => v - WORDS[p[1]][i] + WORDS[p[2]][i]);
  const ranked = names.filter((n) => !p.includes(n)).map((n) => ({ n, c: cosine(WORDS[n], target) })).sort((x, y) => y.c - x.c);
  const sel = (v: string, f: (s: string) => void) => (
    <select aria-label="word" value={v} onChange={(e) => f(e.target.value)} className="pill" dir="ltr">{names.map((n) => <option key={n}>{n}</option>)}</select>
  );
  return (
    <Card title={l("Try it: cosine similarity and analogies")} note={l(`These 2D points are hand placed (${t(ui.illustrative)}) so you can play with the geometry. Unlike the trained demo above, they are not learned. Real embeddings have hundreds to thousands of dimensions.`)}>
      <svg role="group" aria-label="Words as points in two dimensions. The menus below choose the words" viewBox={`0 0 ${PW} 340`} width="100%" style={{ maxWidth: PW }}>
        <line x1={sx(-6)} x2={sx(7)} y1={sy(0)} y2={sy(0)} stroke="var(--axis)" />
        <line x1={sx(0)} x2={sx(0)} y1={sy(-6)} y2={sy(6)} stroke="var(--axis)" />
        {[a, b].map((n, k) => (
          <line key={n + k} x1={sx(0)} y1={sy(0)} x2={sx(WORDS[n][0])} y2={sy(WORDS[n][1])} stroke={k ? "var(--accent2)" : "var(--accent)"} strokeWidth={2.5} />
        ))}
        {names.map((n) => <circle key={n} cx={sx(WORDS[n][0])} cy={sy(WORDS[n][1])} r={5.5} fill={n === a ? "var(--accent)" : n === b ? "var(--accent2)" : "var(--muted)"} />)}
        {placeLabels(names.map((n) => ({ w: n, x: sx(WORDS[n][0]), y: sy(WORDS[n][1]) })), PW, 340).map((q) => (
          <g key={q.w} className="pt" onClick={() => setA(q.w)}>
            <text x={q.lx} y={q.ly} fontSize="13" fontWeight={q.w === a || q.w === b ? 700 : 500} fill="var(--ink)" stroke="var(--bg)" strokeWidth={3} paintOrder="stroke">{q.w}</text>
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
        <Walkthrough steps={w2vSteps} render={(i) => <Arch i={i} />} />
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
