import { useMemo, useState } from "react";
import { BarChart, Card, Heatmap, Rich, Walkthrough, l, type WalkStep, Bidi } from "../components/ui";
import { useI18n } from "../i18n";
import { softmax } from "../lib/math";
import { rnnGradientNorms } from "../lib/nn";

const SRC = ["A", "cute", "teddy bear", "is", "reading"];

/* ---------- unrolled RNN ---------- */
function Unrolled({ i }: { i: number }) {
  const px = (k: number) => 60 + k * 100;
  const done = Math.min(i, SRC.length);
  return (
    <svg viewBox="0 0 560 200" width="100%" style={{ maxWidth: 560 }}>
      <defs>
        <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="var(--accent)" /></marker>
      </defs>
      {SRC.map((w, k) => {
        const on = k < done;
        return (
          <g key={k} opacity={on || i === 0 ? 1 : 0.35}>
            {k > 0 && <line x1={px(k - 1) + 26} y1={90} x2={px(k) - 28} y2={90} stroke="var(--accent)" strokeWidth={2} markerEnd="url(#arr)" opacity={on ? 1 : 0.4} />}
            <rect x={px(k) - 26} y={66} width={52} height={48} rx={10} fill={k === done - 1 ? "color-mix(in srgb, var(--accent) 30%, var(--panel))" : "var(--panel)"} stroke="var(--ink)" />
            <text x={px(k)} y={95} textAnchor="middle" fontSize="12" fill="var(--ink)">h{k + 1}</text>
            <line x1={px(k)} y1={150} x2={px(k)} y2={116} stroke="var(--muted)" markerEnd="url(#arr)" />
            <text x={px(k)} y={168} textAnchor="middle" fontSize="12" fill="var(--ink)">{w}</text>
            <text x={px(k)} y={184} textAnchor="middle" fontSize="12" fill="var(--muted)">x{k + 1}</text>
          </g>
        );
      })}
      <text x={20} y={95} textAnchor="middle" fontSize="12" fill="var(--muted)">h0=0</text>
      <text x={280} y={30} textAnchor="middle" fontSize="12" fill="var(--accent)">{i === 0 ? "the same weights at every step" : `sequential steps done: ${done} of ${SRC.length}`}</text>
    </svg>
  );
}

const rnnSteps: WalkStep[] = [
  { text: l("A **recurrent neural network** keeps a hidden state $h_t$ that summarises everything read so far: $h_t=\\tanh(W_h h_{t-1}+W_x x_t+b)$, starting from $h_0=0$. The same weights $W_h, W_x$ are reused at every position, so the model handles any length.") },
  { text: l("Read \"A\": $h_1$ is computed from $h_0$ and $x_1$.") },
  { text: l("Read \"cute\": $h_2$ needs $h_1$, so it cannot start before step 1 has finished.") },
  { text: l("\"teddy bear\": $h_3$ now depends (indirectly) on $x_1, x_2, x_3$ through a chain of matrix products and $\\tanh$s.") },
  { text: l("\"is\": the chain keeps growing. Computation is **inherently sequential**: $n$ tokens need $n$ steps in a row, which uses parallel hardware (GPUs) poorly.") },
  { text: l("\"reading\": $h_5$ is a fixed-size vector that must hold the whole prefix. Depending on the task it is used differently: classification reads the last state, tagging reads every $h_t$, and generation feeds each output back as the next input.") },
];

/* ---------- vanishing gradients ---------- */
function Vanishing() {
  const { t } = useI18n();
  const [s, setS] = useState(0.8);
  const T = 30;
  const g = useMemo(() => rnnGradientNorms(T, s, 1), [s]);
  return (
    <Card
      title={l("Break it: how far back can a gradient reach?")}
      note={l("Real computation: a 16-unit tanh RNN with random inputs, fixed seed. W is rescaled so its largest singular value is s. The bars are the actual spectral norm of the product of Jacobians. Log scale.")}
    >
      <p>
        <Rich text={t(l(
          "To learn a dependency between token $T-k$ and the loss at step $T$, the gradient must flow back through $k$ steps. By the chain rule $\\frac{\\partial h_T}{\\partial h_{T-k}}=\\prod_{j=T-k+1}^{T}\\text{diag}(1-h_j^2)\\,W_h$, a product of $k$ matrices. Each factor has norm at most $s=\\|W_h\\|_2$, because $\\tanh'\\le 1$. So the product is bounded by $s^k$."))} />
      </p>
      <div className="row" dir="ltr">
        <label className="grow"><Rich text={"$s=\\lVert W_h\\rVert$"} /> = <b>{s.toFixed(2)}</b><input type="range" min={0.5} max={1.5} step={0.05} value={s} onChange={(e) => setS(+e.target.value)} /></label>
      </div>
      <BarChart values={g} labels={g.map((_, i) => String(i + 1))} log min={1e-12} max={1e3} height={150} />
      <p className="small muted" dir="ltr"><Rich text={`$k$ = steps back (x axis). $\\lVert\\partial h_T/\\partial h_{T-k}\\rVert$: $k=5$ → ${g[4].toExponential(1)}, $k=10$ → ${g[9].toExponential(1)}, $k=20$ → ${g[19].toExponential(1)}, $k=29$ → ${g[28].toExponential(1)}`} /></p>
      <p className="small muted"><Rich text={t(l("With $s<1$ the bound $s^k$ forces the signal from far back to vanish exponentially: this is the **vanishing gradient problem**. In language it appears as the long-range dependency problem: in \"My teddy bear is so cute. It is 3 feet tall.\" the word \"It\" refers back to the bear, and a hidden state that has been rewritten many times may no longer carry that information. With $s>1$ the bound says nothing, and gradients can **explode** along some directions (not guaranteed: $\\tanh$ saturation limits growth, and the random $W_h$ here has spectral radius below its norm). Either way there is a narrow regime where long-range credit assignment works. Compare with attention: the path between any two tokens has length 1."))} /></p>
    </Card>
  );
}

/* ---------- LSTM ---------- */
function Lstm() {
  const { t } = useI18n();
  const [f, setF] = useState(0.95);
  const K = 30;
  const direct = Array.from({ length: K }, (_, i) => Math.pow(f, i + 1));
  return (
    <Card title={l("LSTM: an additive memory path")} note={l("Hochreiter & Schmidhuber, 1997.")}>
      <p>
        <Rich text={t(l(
          "The LSTM keeps a separate **cell state** $c_t$ and controls it with gates (each $\\sigma(\\cdot)\\in(0,1)$, computed from $h_{t-1}$ and $x_t$): forget $f_t$, input $i_t$, output $o_t$, plus a candidate $g_t=\\tanh(\\cdot)$."))} />
      </p>
      <div dir="ltr" className="tex-block" style={{ textAlign: "center" }}>
        <Rich text={"$c_t = f_t\\odot c_{t-1} + i_t\\odot g_t \\qquad h_t = o_t\\odot\\tanh(c_t)$"} />
      </div>
      <p>
        <Rich text={t(l(
          "The key line is the first: the cell state is updated by **addition**, so along that path $\\partial c_t/\\partial c_{t-1}=\\text{diag}(f_t)$. If the forget gate stays near 1, the gradient along the cell path survives many steps. Slide the forget gate:"))} />
      </p>
      <div className="row" dir="ltr"><label className="grow">f = <b>{f.toFixed(2)}</b> (constant, per unit)<input type="range" min={0.5} max={1} step={0.01} value={f} onChange={(e) => setF(+e.target.value)} /></label></div>
      <BarChart values={direct} labels={direct.map((_, i) => String(i + 1))} min={0} max={1} height={110} color="var(--accent3)" />
      <p className="small muted"><Rich text={t(l("The bars show $f^k$, the direct cell-path gradient after $k$ steps. This is a simplification: gradients also flow through the gates and through $h$, and the gates are learned and input-dependent, so $f_t$ is not constant. LSTMs **reduce** vanishing gradients but do not remove the sequential bottleneck: step $t$ still waits for step $t-1$."))} /></p>
    </Card>
  );
}

/* ---------- pros/cons table ---------- */
function Summary() {
  const { t } = useI18n();
  const rows: [string, string, string][] = [
    ["word2vec (e.g. CBOW, skip-gram)", "Very simple, yet powerful. Intuitive embeddings.", "Word order does not count. Embeddings are not context aware."],
    ["RNN (e.g. vanilla RNN, LSTM)", "Word order matters. State-of-the-art results at the time.", "Vanishing gradient problem. Slow (sequential) computation."],
  ];
  return (
    <Card title={l("Where we stand")}>
      <table className="mat" style={{ width: "100%" }}>
        <thead><tr><th /><th><Bidi text={t(l("Pros"))} /></th><th><Bidi text={t(l("Cons"))} /></th></tr></thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i}>
              <th><Bidi text={r[0]} /></th>
              <td style={{ textAlign: "start" }}><Bidi text={r[1]} /></td>
              <td style={{ textAlign: "start" }}><Bidi text={r[2]} /></td>
            </tr>
          ))}
        </tbody>
      </table>
    </Card>
  );
}

/* ---------- seq2seq bottleneck and Bahdanau attention ---------- */
const TGT = ["Un", "ours en peluche", "mignon", "lit", "[EOS]"];
// Hand-set raw alignment scores, illustrative. Rows = target tokens, columns = SRC tokens. Softmax turns them into weights.
const RAW = [
  [3.0, 0.2, 0.6, 0.0, 0.0],
  [0.4, 0.8, 3.2, 0.2, 0.1],
  [0.2, 3.3, 0.9, 0.0, 0.0],
  [0.0, 0.1, 0.4, 1.8, 2.6],
  [0.0, 0.0, 0.1, 0.5, 1.0],
];
const ALIGN = RAW.map((r) => softmax(r));

function Seq2Seq({ i }: { i: number }) {
  if (i === 0) {
    return (
      <svg viewBox="0 0 700 200" width="100%" style={{ maxWidth: 700 }}>
        {SRC.map((w, k) => (
          <g key={k}><rect x={10 + k * 84} y={70} width={78} height={34} rx={8} fill="var(--panel)" stroke="var(--ink)" /><text x={49 + k * 84} y={91} textAnchor="middle" fontSize="12" fill="var(--ink)">{w}</text></g>
        ))}
        <rect x={440} y={62} width={44} height={50} rx={8} fill="color-mix(in srgb, var(--bad) 28%, var(--panel))" stroke="var(--bad)" />
        <text x={462} y={92} textAnchor="middle" fontSize="12" fill="var(--ink)">c</text>
        <text x={462} y={52} textAnchor="middle" fontSize="12" fill="var(--bad)">one fixed vector</text>
        <text x={540} y={70} fontSize="12" fill="var(--ink)">decoder:</text>
        {TGT.map((w, k) => <text key={k} x={540} y={90 + k * 16} fontSize="12" fill="var(--muted)">{w}</text>)}
        <text x={235} y={140} textAnchor="middle" fontSize="12" fill="var(--muted)">everything about the source must fit through c</text>
      </svg>
    );
  }
  const m = i === 1 ? [ALIGN[2]] : ALIGN;
  return (
    <div className="row" style={{ justifyContent: "center", alignItems: "flex-start", gap: 20 }}>
      <div>
        <div className="small muted" dir="ltr">α (rows: target tokens, columns: source tokens)</div>
        <Heatmap m={m} cell={34} rowLabels={i === 1 ? [TGT[2]] : TGT} colLabels={SRC.map((w) => w.slice(0, 6))} />
      </div>
      {i === 1 && <div dir="ltr" className="small"><div className="chips">{ALIGN[2].map((a, j) => <span key={j} className="chip">{SRC[j]} {a.toFixed(2)}</span>)}</div></div>}
    </div>
  );
}

const s2sSteps: WalkStep[] = [
  { text: l("**The bottleneck.** In a sequence-to-sequence model an encoder RNN reads the source and the decoder RNN generates the target. In the basic design the decoder only sees the encoder's **final** hidden state, one fixed-size vector. Long sentences do not fit; the decoder cannot \"remember\" what the input said.") },
  { text: l("**Attention** (Bahdanau et al., 2014). Keep **all** encoder states $h_1..h_n$. For each output word $i$, score every source position against the decoder state $s_{i-1}$: $e_{ij}=a(s_{i-1},h_j)$, then $\\alpha_{ij}=\\text{softmax}_j(e_{ij})$ and the context $c_i=\\sum_j\\alpha_{ij}h_j$. Here for \"mignon\" (cute): most of the weight is on \"cute\".") },
  { text: l("Doing this for every output word gives an **alignment matrix**. Note the reordering: English \"cute teddy bear\" becomes French \"ours en peluche mignon\", so the alignment is not monotonic, and a fixed left-to-right memory would struggle. Each output word gets its own context vector $c_i$ instead of sharing one. (Numbers here are hand-set to illustrate; in a real model they are computed from learned states.)") },
  { text: l("**The leap.** The scoring function $a$ was a small neural network in Bahdanau et al. (additive attention, with a bidirectional RNN encoder). But attention was still bolted onto RNNs. The 2017 paper asked: if attention gives direct access to every position, do we need the recurrence at all? \"Attention Is All You Need\" says no. That is the next lesson.") },
];

export function Rnn() {
  const { t } = useI18n();
  return (
    <>
      <Card>
        <p><Rich text={t(l("Embeddings are context free and ignore order. To model a sentence we need something that reads tokens **in order** and lets earlier words influence how later ones are represented. Before Transformers that something was the recurrent neural network. Knowing exactly where it breaks is what makes attention feel inevitable instead of magical."))} /></p>
        <p style={{ marginBottom: 0 }}><Rich text={t(l("RNNs were used for three kinds of task: **classification** (one label for the whole text, e.g. sentiment), **multi-classification / tagging** (one label per token, e.g. named entities) and **generation** (text out, e.g. translation)."))} /></p>
      </Card>
      <Walkthrough steps={rnnSteps} render={(i) => <Unrolled i={i} />} />
      <Vanishing />
      <Lstm />
      <Summary />
      <Walkthrough steps={s2sSteps} render={(i) => <Seq2Seq i={i} />} />
    </>
  );
}
