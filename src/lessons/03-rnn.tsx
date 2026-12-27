import { useMemo, useState } from "react";
import { BarChart, Card, Heatmap, Rich, Walkthrough, l, useNarrow, type WalkStep, Bidi } from "../components/ui";
import { useI18n } from "../i18n";
import { softmax } from "../lib/math";
import { rnnGradientNorms } from "../lib/nn";
import { Chip, Flow, Stack } from "./rl/parts";

const SRC = ["A", "cute", "teddy bear", "is", "reading"];

/* ---------- unrolled RNN ---------- */
const DONE = [0, 1, 2, 5];

/* A row on wide screens, a column on phones: the same boxes, never cut off. */
function Unrolled({ i }: { i: number }) {
  const narrow = useNarrow();
  const done = DONE[i];
  const at = (k: number): [number, number] => (narrow ? [150, 66 + k * 62] : [80 + k * 100, 90]);
  const [W, H] = narrow ? [320, 360] : [560, 200];
  return (
    <svg role="img" aria-label="A recurrent network unrolled over the tokens: each hidden state feeds the next" viewBox={`0 0 ${W} ${H}`} width="100%" style={{ maxWidth: W }}>
      <defs>
        <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="var(--accent)" /></marker>
      </defs>
      {SRC.map((w, k) => {
        const on = k < done, [x, y] = at(k);
        return (
          <g key={k} opacity={on || i === 0 ? 1 : 0.35}>
            {k > 0 && (narrow
              ? <line x1={x} y1={y - 42} x2={x} y2={y - 23} stroke="var(--accent)" strokeWidth={2} markerEnd="url(#arr)" />
              : <line x1={x - 74} y1={y} x2={x - 28} y2={y} stroke="var(--accent)" strokeWidth={2} markerEnd="url(#arr)" />)}
            <rect x={x - 26} y={y - 20} width={52} height={40} rx={10} fill={k === done - 1 ? "color-mix(in srgb, var(--accent) 30%, var(--panel))" : "var(--panel)"} stroke="var(--ink)" />
            <text x={x} y={y + 4} textAnchor="middle" fontSize="12" fill="var(--ink)">h{k + 1}</text>
            {narrow ? (
              <>
                <line x1={x - 56} y1={y} x2={x - 29} y2={y} stroke="var(--muted)" markerEnd="url(#arr)" />
                <text x={x - 60} y={y + 4} textAnchor="end" fontSize="12" fill="var(--ink)">{w}</text>
                <text x={x + 36} y={y + 4} fontSize="12" fill="var(--muted)">x{k + 1}</text>
              </>
            ) : (
              <>
                <line x1={x} y1={150} x2={x} y2={112} stroke="var(--muted)" markerEnd="url(#arr)" />
                <text x={x} y={168} textAnchor="middle" fontSize="12" fill="var(--ink)">{w}</text>
                <text x={x} y={184} textAnchor="middle" fontSize="12" fill="var(--muted)">x{k + 1}</text>
              </>
            )}
          </g>
        );
      })}
      {narrow
        ? <><text x={150} y={14} textAnchor="middle" fontSize="12" fill="var(--muted)">h₀ = 0</text><line x1={150} y1={19} x2={150} y2={43} stroke="var(--accent)" strokeWidth={2} markerEnd="url(#arr)" /></>
        : <><text x={22} y={94} textAnchor="middle" fontSize="12" fill="var(--muted)">h₀ = 0</text><line x1={42} y1={90} x2={52} y2={90} stroke="var(--accent)" strokeWidth={2} markerEnd="url(#arr)" /></>}
      <text x={W / 2} y={narrow ? H - 4 : 30} textAnchor="middle" fontSize="12" fill="var(--accent)">{i === 0 ? "the same weights at every step" : `sequential steps done: ${done} of ${SRC.length}`}</text>
    </svg>
  );
}

const rnnSteps: WalkStep[] = [
  { text: l("A **recurrent neural network** keeps a hidden state $h_t$ that summarises everything read so far: $h_t=\\tanh(W_h h_{t-1}+W_x x_t+b)$, starting from $h_0=0$. The same weights $W_h, W_x$ are reused at every position, so the model handles any length.") },
  { text: l("Read \"A\": $h_1$ is computed from $h_0$ and $x_1$.") },
  { text: l("Read \"cute\": $h_2$ needs $h_1$, so it cannot start before the first step has finished.") },
  { text: l("Read the rest, one token after another. Computation is **inherently sequential**: $n$ tokens need $n$ steps in a row, which uses parallel hardware (GPUs) poorly. $h_5$ is a fixed-size vector that must hold the whole prefix. Classification reads this last state, tagging reads every $h_t$, and generation feeds each output back as the next input.") },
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
          "The key line is the first: the cell state is updated by **addition**, so along that path $\\partial c_t/\\partial c_{t-1}=\\text{diag}(f_t)$, and after $k$ steps a constant gate $f$ leaves $f^k$ of the signal. With $f=0.95$, about 21% is left after 30 steps; with $f=0.5$, about one billionth. A gate that stays near 1 therefore carries the gradient a long way."))} />
      </p>
      <p className="small muted"><Rich text={t(l("This is a simplification: gradients also flow through the gates and through $h$, and the gates are learned and input-dependent, so $f_t$ is not constant. LSTMs **reduce** vanishing gradients but do not remove the sequential bottleneck: step $t$ still waits for step $t-1$."))} /></p>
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
      <Stack>
        <Flow>{SRC.map((w) => <Chip key={w}>{w}</Chip>)}</Flow>
        <div className="small muted">↓ the encoder reads them one by one</div>
        <Flow><Chip tone="a">one fixed vector c</Chip></Flow>
        <div className="small muted">↓ the decoder sees only c</div>
        <Flow>{TGT.map((w) => <Chip key={w} tone="b">{w}</Chip>)}</Flow>
      </Stack>
    );
  }
  const m = i === 1 ? [ALIGN[2]] : ALIGN;
  return (
    <div className="row" style={{ justifyContent: "center", alignItems: "flex-start", gap: 20 }}>
      <div>
        <div className="small muted" dir="ltr">α (rows: target tokens, columns: source tokens)</div>
        <Heatmap m={m} cell={46} rowLabels={i === 1 ? [TGT[2]] : TGT} colLabels={SRC.map((w) => (w === "teddy bear" ? "teddy" : w))} />
      </div>
      {i === 1 && <div dir="ltr" className="small"><div className="chips">{ALIGN[2].map((a, j) => <span key={j} className="chip">{SRC[j]} {a.toFixed(2)}</span>)}</div></div>}
    </div>
  );
}

const s2sSteps: WalkStep[] = [
  { text: l("**The bottleneck.** In a sequence-to-sequence model an encoder RNN reads the source and the decoder RNN generates the target. In the basic design the decoder only sees the encoder's **final** hidden state, one fixed-size vector. Long sentences do not fit; the decoder cannot \"remember\" what the input said.") },
  { text: l("**Attention** (Bahdanau et al., 2014). Keep **all** encoder states $h_1..h_n$. For each output word $i$, score every source position against the decoder state $s_{i-1}$: $e_{ij}=a(s_{i-1},h_j)$, then $\\alpha_{ij}=\\text{softmax}_j(e_{ij})$ and the context $c_i=\\sum_j\\alpha_{ij}h_j$. Here for \"mignon\" (cute): most of the weight is on \"cute\".") },
  { text: l("Doing this for every output word gives an **alignment matrix**. Note the reordering: English \"cute teddy bear\" becomes French \"ours en peluche mignon\", so the alignment is not monotonic, and a fixed left-to-right memory would struggle. Each output word gets its own context vector $c_i$ instead of sharing one. (Numbers here are hand-set to illustrate; in a real model they are computed from learned states.)") },
];

export function Rnn() {
  const { t } = useI18n();
  return (
    <>
      <Card>
        <p><Rich text={t(l("Embeddings are context free and ignore order. To model a sentence we need something that reads tokens **in order** and lets earlier words influence how later ones are represented. Before Transformers that something was the recurrent neural network. Knowing exactly where it breaks is what makes attention feel inevitable instead of magical."))} /></p>
        <p style={{ marginBottom: 0 }}><Rich text={t(l("RNNs were used for three kinds of task: **classification** (one label for the whole text, e.g. sentiment), **tagging** (one label per token, e.g. named entities) and **generation** (text out, e.g. translation)."))} /></p>
      </Card>
      <Walkthrough steps={rnnSteps} render={(i) => <Unrolled i={i} />} />
      <Vanishing />
      <Lstm />
      <Summary />
      <Walkthrough steps={s2sSteps} render={(i) => <Seq2Seq i={i} />} />
      <Card>
        <p style={{ marginBottom: 0 }}><Rich text={t(l("**The leap.** The scoring function $a$ was a small neural network in Bahdanau et al. (additive attention, with a bidirectional RNN encoder). But attention was still bolted onto RNNs. The 2017 paper asked: if attention gives direct access to every position, do we need the recurrence at all? *Attention Is All You Need* says no. That is the next lesson."))} /></p>
      </Card>
    </>
  );
}
