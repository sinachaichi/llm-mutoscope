import { useMemo, useState } from "react";
import { CostGrid, PaddingMask } from "./visuals";
import { BarChart, Card, MatrixTable, Rich, Tex, Walkthrough, l, type WalkStep, Bidi } from "../components/ui";
import { ui, useI18n } from "../i18n";
import { attention, softmax } from "../lib/math";
import { softmaxJacobianNorm } from "../lib/nn";

const TOK = ["the", "cat", "sat", "down"];
// Illustrative projections (real ones are x W^Q, x W^K, x W^V with learned W).
const Q = [[1.8, 0.2, 0.0], [1.0, 2.0, 0.1], [0.1, 2.2, 1.0], [0.0, 0.6, 2.0]];
const K = [[1.7, 0.1, 0.0], [0.6, 2.0, 0.0], [0.0, 0.9, 1.8], [0.1, 0.2, 1.9]];
const V = [[0.9, 0.1, 0.0], [0.2, 0.8, 0.1], [0.1, 0.3, 0.9], [0.0, 0.1, 0.5]];
const R = attention(Q, K, V);
const D = ["d1", "d2", "d3"];
const NN = TOK.map((w) => w);

const px = (i: number) => 70 + i * 120;

function Chain({ full }: { full: boolean }) {
  const pairs: [number, number][] = [];
  for (let i = 0; i < 4; i++) for (let j = i + 1; j < 4; j++) if (full || j === i + 1) pairs.push([i, j]);
  return (
    <svg viewBox="0 0 540 170" width="100%" style={{ maxWidth: 540 }}>
      {pairs.map(([i, j], k) => {
        const d = px(j) - px(i);
        const h = full ? 18 + (j - i) * 22 : 0;
        return full ? (
          <path key={k} d={`M ${px(i)} 90 Q ${(px(i) + px(j)) / 2} ${90 - h * 2} ${px(j)} 90`} fill="none" stroke="var(--accent)" strokeWidth={1.6} opacity={0.75} />
        ) : (
          <g key={k}>
            <line x1={px(i) + 24} x2={px(j) - 28} y1={90} y2={90} stroke="var(--accent)" strokeWidth={2.2} />
            <polygon points={`${px(j) - 28},85 ${px(j) - 20},90 ${px(j) - 28},95`} fill="var(--accent)" />
            <title>{d}</title>
          </g>
        );
      })}
      {TOK.map((w, i) => (
        <g key={w}>
          <circle cx={px(i)} cy={90} r={24} fill="var(--panel)" stroke="var(--ink)" />
          <text x={px(i)} y={94} textAnchor="middle" fontSize="13" fill="var(--ink)">{w}</text>
        </g>
      ))}
      <text x={270} y={150} textAnchor="middle" fontSize="12" fill="var(--muted)">
        {full ? "every token reads every token directly (1 hop)" : "RNN: 'the' reaches 'down' only after 3 sequential steps"}
      </text>
    </svg>
  );
}

function Viz({ i }: { i: number }) {
  if (i === 0) return <Chain full={false} />;
  if (i === 1) return <Chain full />;
  return (
    <div className="row" style={{ justifyContent: "center", gap: 24, padding: 8 }}>
      {i === 2 && (
        <>
          <MatrixTable m={Q} rows={TOK} cols={D} caption="$Q$ (what I look for)" />
          <MatrixTable m={K} rows={TOK} cols={D} caption="$K$ (what I offer)" />
          <MatrixTable m={V} rows={TOK} cols={D} caption="$V$ (what I give)" />
        </>
      )}
      {i === 3 && <MatrixTable m={R.scores} rows={TOK} cols={NN} caption={"$S=QK^\\top$"} />}
      {i === 4 && <MatrixTable m={R.scaled} rows={TOK} cols={NN} caption={"$S/\\sqrt{3}$ (here $d_k=3$)"} />}
      {i === 5 && <MatrixTable m={R.weights} rows={TOK} cols={NN} heat caption={"$A=\\text{softmax}(S/\\sqrt{d_k})$, each row sums to 1"} />}
      {i === 6 && (
        <>
          <MatrixTable m={R.weights} rows={TOK} cols={NN} heat caption="$A$" />
          <div style={{ alignSelf: "center" }}>×</div>
          <MatrixTable m={V} rows={TOK} cols={D} caption="$V$" />
          <div style={{ alignSelf: "center" }}>=</div>
          <MatrixTable m={R.output} rows={TOK} cols={D} caption="$AV$ (new token vectors)" />
        </>
      )}
    </div>
  );
}

const steps: WalkStep[] = [
  { text: l("Before transformers, RNNs and LSTMs read tokens one after another and squeezed the past into one hidden state. Information from far away has to survive many steps, and the steps cannot run in parallel.") },
  { text: l("**Self-attention** lets every token look at every other token directly, in one step, and all positions are computed in parallel as matrix products.") },
  { text: l("Each token vector $x_i$ is projected three ways with learned matrices: a **query** $q_i=x_iW^Q$ (what I am looking for), a **key** $k_i=x_iW^K$ (what I advertise) and a **value** $v_i=x_iW^V$ (what I contribute if chosen). For example, the query of \"teddy bear\" asks what describes it best, and the key of \"cute\" answers well, so \"cute\" gets a large weight. Here $d_k=3$.") },
  { text: l("Compatibility scores: $S = QK^\\top$. Entry $(i,j)$ is the dot product of the query of token $i$ with the key of token $j$. Bigger means token $i$ finds token $j$ more relevant. (A dot product needs vectors of the same size, which is why queries and keys must have the same dimension.)") },
  { text: l("Scale by $1/\\sqrt{d_k}$. Without it, dot products grow with the dimension and softmax saturates (see the experiment below).") },
  { text: l("Softmax on each row turns scores into **attention weights**: non-negative and summing to 1. Row \"sat\" shows where that token looks.") },
  { text: l("Multiply the weights by $V$: each output row is a weighted average of the value rows. Token vectors have now absorbed information from the tokens they attended to. In one formula, $\\text{softmax}(QK^\\top/\\sqrt{d_k})\\,V$.") },
];

function mulberry32(a: number) {
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function scalingExperiment(dk: number, scale: boolean) {
  const rnd = mulberry32(42);
  const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd());
  const trials = 300, keys = 8;
  let varSum = 0, cnt = 0, maxSum = 0, jacSum = 0;
  for (let t = 0; t < trials; t++) {
    const q = Array.from({ length: dk }, gauss);
    const scores: number[] = [];
    for (let j = 0; j < keys; j++) {
      let s = 0;
      for (let d = 0; d < dk; d++) s += q[d] * gauss();
      s = scale ? s / Math.sqrt(dk) : s;
      scores.push(s);
      varSum += s * s;
      cnt++;
    }
    maxSum += Math.max(...softmax(scores));
    jacSum += softmaxJacobianNorm(scores);
  }
  return { variance: varSum / cnt, maxWeight: maxSum / trials, jac: jacSum / trials };
}


function SoftLookup() {
  const { t } = useI18n();
  const [beta, setBeta] = useState(1);
  const row = R.scores[2].map((x) => (beta * x) / Math.sqrt(3));
  const w = softmax(row);
  const out = [0, 1, 2].map((d) => w.reduce((s, a, j) => s + a * V[j][d], 0));
  return (
    <Card title={l("Attention as a soft dictionary lookup")}>
      <p>
        <Rich text={t(l(
          "A dictionary returns the value whose key **equals** the query. Attention returns a **blend** of all values, weighted by how well each key **matches** the query. The sharpness knob $\\beta$ multiplies the scores before softmax (here for the query \"sat\"): large $\\beta$ approaches a hard lookup of the best key, $\\beta\\to0$ approaches a plain average of all values."))} />
      </p>
      <label dir="ltr" className="small muted">β = {beta.toFixed(2)}</label>
      <input type="range" min={-2} max={4} step={0.05} value={Math.log2(beta)} onChange={(e) => setBeta(Math.pow(2, +e.target.value))} />
      <div className="row" style={{ alignItems: "flex-start" }}>
        <div className="grow"><BarChart values={w} labels={TOK} min={0} max={1} height={90} /></div>
        <div dir="ltr" className="small"><div className="muted"><Rich text={"output $=\\sum_j w_j v_j$"} /></div><div className="chips">{out.map((x, i) => <span key={i} className="chip new">{x.toFixed(2)}</span>)}</div></div>
      </div>
      <p className="small muted"><Rich text={t(l("The scaling $1/\\sqrt{d_k}$ is a fixed choice of this sharpness that keeps scores in a sane range at initialisation. Because everything is differentiable, the model can learn the projections $W^Q, W^K$ that make the *right* keys match."))} /></p>
    </Card>
  );
}

function Shapes() {
  const rows: [string, string, string][] = [
    ["$X$", "$n\\times d_{\\text{model}}$", "token vectors (embeddings + positions)"],
    ["$W^Q,\\ W^K$", "$d_{\\text{model}}\\times d_k$", "learned projections"],
    ["$W^V$", "$d_{\\text{model}}\\times d_v$", "learned projection"],
    ["$Q=XW^Q,\\ K=XW^K$", "$n\\times d_k$", "one query and one key per token"],
    ["$V=XW^V$", "$n\\times d_v$", "one value per token"],
    ["$S=QK^\\top$", "$n\\times n$", "score of every (query, key) pair"],
    ["$A=\\text{softmax}(S/\\sqrt{d_k})$", "$n\\times n$", "each row sums to 1"],
    ["$AV$", "$n\\times d_v$", "new vector per token"],
  ];
  return (
    <Card title={l("Shapes: the bookkeeping of one attention head")} note={l("In the original Transformer $d_k=d_v=64$ and $d_{\\text{model}}=512$ (with 8 heads).")}>
      <table className="mat" style={{ width: "100%" }}>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i}><th style={{ textAlign: "start" }}><Rich text={r[0]} /></th><td dir="ltr"><Rich text={r[1]} /></td><td style={{ textAlign: "start" }}><Bidi text={r[2]} /></td></tr>
          ))}
        </tbody>
      </table>
    </Card>
  );
}

function Playground() {
  const { t } = useI18n();
  const [qi, setQi] = useState(2);
  const [causal, setCausal] = useState(false);
  const [dk, setDk] = useState(64);
  const [scale, setScale] = useState(true);
  const r = useMemo(() => attention(Q, K, V, causal), [causal]);
  const exp = useMemo(() => scalingExperiment(dk, scale), [dk, scale]);
  return (
    <>
      <Card title={l("Try it: who looks at whom?")} note={l(`Q, K, V are ${t(ui.illustrative)}.`)}>
        <div className="row">
          <span><Bidi text={t(l("Query token:"))} /></span>
          {TOK.map((w, i) => <button key={w} className={"pill" + (qi === i ? " on" : "")} style={qi === i ? { borderColor: "var(--accent)" } : {}} onClick={() => setQi(i)}>{w}</button>)}
          <label><input type="checkbox" checked={causal} onChange={(e) => setCausal(e.target.checked)} /> <Bidi text={t(l("causal mask (decoder)"))} /></label>
        </div>
        <svg viewBox="0 0 520 140" width="100%" style={{ maxWidth: 520, marginTop: 10 }}>
          {TOK.map((w, j) => {
            const v = r.weights[qi][j];
            return (
              <g key={w}>
                <rect x={30 + j * 120} y={110 - v * 95} width={70} height={v * 95} fill="var(--accent)" rx={4} />
                <text x={65 + j * 120} y={128} textAnchor="middle" fontSize="12" fill="var(--ink)">{w}</text>
                <text x={65 + j * 120} y={104 - v * 95} textAnchor="middle" fontSize="12" fill="var(--ink)">{v.toFixed(2)}</text>
              </g>
            );
          })}
        </svg>
        <MatrixTable m={r.weights} rows={TOK} cols={NN} heat caption={causal ? "A with causal mask" : "A"} />
        <p className="small muted"><Rich text={t(l("With the causal mask, scores for future positions are set to -inf before softmax, so their weight is exactly 0. A decoder needs this so token $i$ cannot peek at the answer while predicting token $i+1$."))} /></p>
      </Card>
      <Card title={l("Break it: remove the $1/\\sqrt{d_k}$ scaling")} note={l("Simulation: q and k entries are independent N(0,1), 8 keys, 300 trials, fixed seed. This is the assumption used in the original paper's footnote.")}>
        <div className="row">
          <div className="grow">
            <label dir="ltr" className="small muted"><Rich text={`$d_k=${dk}$`} /></label>
            <input type="range" min={0} max={5} value={[1, 4, 16, 64, 256, 1024].indexOf(dk)} onChange={(e) => setDk([1, 4, 16, 64, 256, 1024][+e.target.value])} />
          </div>
          <label><input type="checkbox" checked={scale} onChange={(e) => setScale(e.target.checked)} /> <Rich text={t(l("divide by $\\sqrt{d_k}$"))} /></label>
        </div>
        <p dir="ltr" style={{ marginBottom: 2 }}>Var(score) ≈ <b>{exp.variance.toFixed(2)}</b></p>
        <p dir="ltr" style={{ marginTop: 0 }}>mean max attention weight over 8 keys ≈ <b>{exp.maxWeight.toFixed(2)}</b> <span className="muted">(uniform would be 0.125)</span></p>
        <p dir="ltr" style={{ marginTop: 0 }}><Rich text={"mean $\\lVert\\partial\\,\\text{softmax}/\\partial S\\rVert_F$"} /> ≈ <b>{exp.jac.toExponential(1)}</b> <span className="muted">(gradient that can flow back through softmax)</span></p>
        <p className="small muted"><Rich text={t(l("Unscaled, the variance grows like $d_k$, softmax becomes nearly one-hot, and gradients through it become tiny. Scaling keeps the variance near 1 for any $d_k$."))} /></p>
      </Card>
    </>
  );
}

export function Attention() {
  const { t } = useI18n();
  return (
    <>
      <Card>
        <p><Rich text={t(l("Embeddings give each token a fixed vector. Attention updates each vector by mixing in information from other tokens, with mixing weights computed from the content itself. Stacking this gives context-dependent representations. One thing it does not do by itself: because every token connects directly to every other, the order of the tokens is invisible to it. The next lesson shows how position is put back."))} /></p>
        <Tex block>{"\\text{Attention}(Q,K,V)=\\text{softmax}\\!\\left(\\frac{QK^\\top}{\\sqrt{d_k}}\\right)V"}</Tex>
      </Card>
      <Walkthrough steps={steps} render={(i) => <Viz i={i} />} />
      <Shapes />
      <SoftLookup />
      <Playground />
      <PaddingMask />
      <CostGrid />
      <Card title={l("Cost: attention versus recurrence")} note={l("Per layer, from Vaswani et al. (2017), Table 1. n = sequence length, d = representation dimension.")}>
        <table className="mat" style={{ width: "100%" }} dir="ltr">
          <thead><tr><th /><th>compute</th><th>sequential ops</th><th>max path length</th></tr></thead>
          <tbody>
            <tr><th>self-attention</th><td>O(n² · d)</td><td>O(1)</td><td>O(1)</td></tr>
            <tr><th>recurrent</th><td>O(n · d²)</td><td>O(n)</td><td>O(n)</td></tr>
          </tbody>
        </table>
        <p><Rich text={t(l("Read it as a trade. Attention pays $n^2$ for the score matrix $S$ (time **and** memory), but every token sees every other in one hop and all positions are computed in parallel. Recurrence is cheaper in $n$ but needs $n$ sequential steps and a path of length $n$ between distant tokens. When $n<d$, attention is also cheaper in compute. For very long contexts the $n^2$ term dominates, which is why FlashAttention and other tricks (session 5) exist."))} /></p>
      </Card>
    </>
  );
}
