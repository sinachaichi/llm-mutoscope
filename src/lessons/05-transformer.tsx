import { useMemo, useState } from "react";
import { BarChart, Card, Heatmap, LinePlot, MatrixTable, Rich, Walkthrough, l, type WalkStep, Bidi } from "../components/ui";
import { ui, useI18n } from "../i18n";
import { demoModel, idOf } from "../lib/demoModel";
import { dot, layerNorm, positionalEncoding } from "../lib/math";
import { crossEntropy, dropout, embed, encoderLayer, initMHA, mha, mhaParamCount, mulberry32, paramCount, randMat, smoothTarget } from "../lib/nn";

/* =============== architecture diagram =============== */
interface Box { id: string; x: number; y: number; w?: number; label: string; kind?: "norm" | "attn" | "ffn" | "io" }
const BW = 190, BH = 28;
const EX = 125, DX = 445;
const boxes: Box[] = [
  { id: "enc_in", x: EX, y: 400, label: "Input embedding", kind: "io" },
  { id: "enc_pe", x: EX, y: 362, label: "+ positional encoding", kind: "io" },
  { id: "enc_attn", x: EX, y: 300, label: "Multi-head self-attention", kind: "attn" },
  { id: "enc_an1", x: EX, y: 264, label: "Add & Norm", kind: "norm" },
  { id: "enc_ffn", x: EX, y: 222, label: "Feed forward", kind: "ffn" },
  { id: "enc_an2", x: EX, y: 186, label: "Add & Norm", kind: "norm" },
  { id: "dec_in", x: DX, y: 400, label: "Output embedding (shifted right)", kind: "io", w: 230 },
  { id: "dec_pe", x: DX, y: 362, label: "+ positional encoding", kind: "io" },
  { id: "dec_mattn", x: DX, y: 300, label: "Masked multi-head self-attn", kind: "attn" },
  { id: "dec_an1", x: DX, y: 264, label: "Add & Norm", kind: "norm" },
  { id: "dec_cross", x: DX, y: 222, label: "Multi-head cross-attention", kind: "attn" },
  { id: "dec_an2", x: DX, y: 186, label: "Add & Norm", kind: "norm" },
  { id: "dec_ffn", x: DX, y: 144, label: "Feed forward", kind: "ffn" },
  { id: "dec_an3", x: DX, y: 108, label: "Add & Norm", kind: "norm" },
  { id: "dec_lin", x: DX, y: 66, label: "Linear", kind: "io" },
  { id: "dec_soft", x: DX, y: 30, label: "Softmax → P(next token)", kind: "io", w: 230 },
];
const HIGHLIGHT: string[][] = [
  [],
  ["enc_in"],
  ["enc_pe"],
  ["enc_attn"],
  ["enc_an1", "enc_an2", "dec_an1", "dec_an2", "dec_an3"],
  ["enc_ffn"],
  ["enc_stack"],
  ["dec_in", "dec_pe"],
  ["dec_mattn"],
  ["dec_cross", "link"],
  ["dec_ffn", "dec_an2", "dec_an3", "dec_stack"],
  ["dec_lin", "dec_soft"],
];

function Arch({ i }: { i: number }) {
  const hl = new Set(HIGHLIGHT[i]);
  const fill = (b: Box, on: boolean) =>
    on ? "color-mix(in srgb, var(--accent) 38%, var(--panel))" : b.kind === "attn" ? "color-mix(in srgb, var(--accent2) 14%, var(--panel))" : b.kind === "ffn" ? "color-mix(in srgb, var(--accent3) 14%, var(--panel))" : "var(--panel)";
  return (
    <svg viewBox="0 0 590 450" width="100%" style={{ maxWidth: 590 }}>
      <defs><marker id="arr2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="var(--muted)" /></marker></defs>
      <rect x={EX - 108} y={170} width={216} height={170} rx={12} fill="none" stroke={hl.has("enc_stack") ? "var(--accent)" : "var(--line)"} strokeDasharray="5 4" strokeWidth={hl.has("enc_stack") ? 3 : 1.5} />
      <text x={EX + 114} y={260} fontSize="12" fill="var(--muted)">N×</text>
      <rect x={DX - 120} y={92} width={240} height={248} rx={12} fill="none" stroke={hl.has("dec_stack") ? "var(--accent)" : "var(--line)"} strokeDasharray="5 4" strokeWidth={hl.has("dec_stack") ? 3 : 1.5} />
      <text x={DX + 126} y={216} fontSize="12" fill="var(--muted)">N×</text>
      <text x={DX} y={444} textAnchor="middle" fontSize="12" fill="var(--accent)" fontWeight={700}>DECODER</text>
      <text x={EX} y={444} textAnchor="middle" fontSize="12" fill="var(--accent)" fontWeight={700}>ENCODER</text>
      {i === 0 && <><rect x={EX - 112} y={176} width={224} height={250} rx={12} fill="var(--accent)" opacity={0.08} /><rect x={DX - 125} y={20} width={250} height={410} rx={12} fill="var(--accent2)" opacity={0.08} /></>}
      {/* vertical flow arrows */}
      {["enc", "dec"].map((p) => {
        const x = p === "enc" ? EX : DX;
        const ys = p === "enc" ? [400, 362, 300, 264, 222, 186] : [400, 362, 300, 264, 222, 186, 144, 108, 66, 30];
        return ys.slice(0, -1).map((y, k) => <line key={p + k} x1={x} y1={y} x2={x} y2={ys[k + 1] + BH} stroke="var(--muted)" markerEnd="url(#arr2)" />);
      })}
      {/* encoder -> cross attention */}
      <path d={`M ${EX + 95} 200 L 290 200 L 290 236 L ${DX - 95} 236`} fill="none" stroke={hl.has("link") ? "var(--accent)" : "var(--muted)"} strokeWidth={hl.has("link") ? 3 : 1.5} markerEnd="url(#arr2)" />
      <text x={290} y={192} textAnchor="middle" fontSize="10" fill="var(--muted)">K, V</text>
      {boxes.map((b) => {
        const w = b.w ?? BW, on = hl.has(b.id);
        return (
          <g key={b.id}>
            <rect x={b.x - w / 2} y={b.y} width={w} height={BH} rx={8} fill={fill(b, on)} stroke={on ? "var(--accent)" : "var(--ink)"} strokeWidth={on ? 2.5 : 1} />
            <text x={b.x} y={b.y + 18} textAnchor="middle" fontSize="10.5" fill="var(--ink)">{b.label}</text>
          </g>
        );
      })}
    </svg>
  );
}

const archSteps: WalkStep[] = [
  { text: l("**The task** here is translation: \"A cute teddy bear is reading.\" → \"Un ours en peluche mignon lit.\" The **encoder** turns the source into meaningful, context-aware embeddings. The **decoder** generates the target one token at a time, reading the encoder's output. The base model of the paper uses $N=6$ layers, $d_{\\text{model}}=512$, $h=8$ heads, $d_{ff}=2048$, $d_k=d_v=64$.") },
  { text: l("**Input.** Tokens become ids, then rows of the embedding table $E\\in\\mathbb{R}^{V\\times d_{\\text{model}}}$. The paper multiplies them by $\\sqrt{d_{\\text{model}}}$. Result: a matrix $n\\times d_{\\text{model}}$. ($V$ = vocabulary size, $n$ = number of tokens.)") },
  { text: l("**Positional encoding.** Attention treats its input as a *set*: it has no idea which token came first (the demo below proves it). So a position vector of the same size is **added** to each embedding. It can be learned or hard-coded; the paper uses fixed sinusoids.") },
  { text: l("**Multi-head self-attention.** Every source token attends to every source token, in $h$ heads in parallel, each with its own projections; heads are concatenated and mixed by $W^O$. Shape in and out: $n\\times d_{\\text{model}}$. In the encoder there is **no mask**: a token may look left and right.") },
  { text: l("**Add & Norm.** After each sub-layer: $\\text{LayerNorm}(x+\\text{Sublayer}(x))$. The addition is a **residual connection** (helps gradients flow), the normalisation keeps activation scale consistent across layers (faster, more stable training).") },
  { text: l("**Feed-forward network.** The same two-layer MLP applied to every position separately: $\\text{FFN}(x)=\\max(0,xW_1+b_1)W_2+b_2$, expanding $d_{\\text{model}}\\to d_{ff}\\to d_{\\text{model}}$. Attention mixes information *across* positions; the FFN transforms each position *on its own*.") },
  { text: l("**Stack.** Repeat the block $N$ times (each with its own weights). The encoder output is an $n_{src}\\times d_{\\text{model}}$ matrix of **context-aware embeddings**, one per source token. It is handed to every decoder layer.") },
  { text: l("**Decoder input.** The target generated so far, **shifted right**: it starts with `[BOS]`. Same recipe: embeddings + positional encoding.") },
  { text: l("**Masked self-attention.** The decoder must not see tokens it has not generated yet, so scores of future positions are set to $-\\infty$ (causal mask). In training the whole target is processed in **one parallel pass** with this mask; the mask makes it equivalent to predicting token by token.") },
  { text: l("**Cross-attention.** Queries come from the **decoder**, keys and values from the **encoder output**. The score matrix is $n_{tgt}\\times n_{src}$: each target position decides which source tokens matter. This is the Bahdanau alignment of the previous lesson, now inside every decoder layer.") },
  { text: l("**Finish the layer.** Decoder layer = masked self-attention, cross-attention, FFN, each followed by Add & Norm, repeated $N$ times.") },
  { text: l("**Output.** A linear layer maps each position from $d_{\\text{model}}$ to $V$ scores, and softmax turns them into a probability distribution over the vocabulary: a classification problem where each class is a token. (The paper ties this matrix to the embedding table.) The next token is chosen from it. This softmax does a different job from the softmax inside attention: there it spreads one token's weight over the other tokens, here it scores the whole vocabulary for the next token.") },
];

/* =============== positional encoding =============== */
function PositionalCard() {
  const { t } = useI18n();
  const [usePE, setUsePE] = useState(false);
  const D = 64, P = 40;
  const pe = useMemo(() => Array.from({ length: P }, (_, p) => positionalEncoding(p, D)), []);
  const offs = useMemo(() => Array.from({ length: 50 }, (_, k) => dot(positionalEncoding(0, D), positionalEncoding(k, D)) / D), []);
  const words = ["A", "cute", "teddy bear", "is"];
  const ids = words.map(idOf);
  const order = [0, 1, 2, 3], rev = [3, 2, 1, 0];
  const out = (ord: number[]) => encoderLayer(embed(demoModel, ord.map((i) => ids[i]), usePE), demoModel.enc[0]).out;
  const a = out(order), b = out(rev);
  // compare the vector of the word "cute" (index 1 in original order, index 2 in reversed order)
  const va = a[1], vb = b[2];
  const diff = Math.sqrt(va.reduce((s, x, j) => s + (x - vb[j]) ** 2, 0));
  return (
    <Card title={l("Positional encoding, and why it is needed")} note={l("Vaswani et al. (2017), section 3.5.")}>
      <p>
        <Rich text={t(l(
          "The paper's fixed encoding uses sines and cosines of geometrically spaced frequencies: $PE_{(pos,2i)}=\\sin\\!\\big(pos/10000^{2i/d_{\\text{model}}}\\big)$, $PE_{(pos,2i+1)}=\\cos\\!\\big(pos/10000^{2i/d_{\\text{model}}}\\big)$. Each pair of dimensions is a clock hand turning at its own speed: the first dimensions flip fast, the last ones barely move, so together they give every position a unique \"fingerprint\". Below: positions $0..39$ (rows) by the first 64 dimensions (columns)."))} />
      </p>
      <Heatmap m={pe} cell={9} w={560} diverging />
      <div className="small muted" dir="ltr">PE(pos, dim): orange = +1, blue = −1</div>
      <h3 style={{ marginTop: 18 }}><Bidi text={t(l("Relative position comes for free"))} /></h3>
      <p>
        <Rich text={t(l(
          "For each pair, moving from $pos$ to $pos+k$ is a **rotation** by an angle that depends only on $k$, so $PE_{pos+k}$ is a linear function of $PE_{pos}$ (the paper's motivation; checked numerically in a unit test). A consequence you can see: the dot product $PE_{pos}\\cdot PE_{pos+k}$ depends only on the offset $k$, and it falls as tokens get further apart (plot: $PE_0\\cdot PE_k/d$)."))} />
      </p>
      <LinePlot series={[offs]} height={130} width={520} yMin={-0.2} yMax={1} xLabel="offset k" />
      <h3 style={{ marginTop: 18 }}><Bidi text={t(l("Break it: remove positional encoding"))} /></h3>
      <p>
        <Rich text={t(l(
          "Feed the encoder \"A cute teddy bear is\" and then the **reversed** sentence. Compare the output vector for the word \"cute\" in both. Toggle the encoding:"))} />
      </p>
      <label dir="ltr"><input type="checkbox" checked={usePE} onChange={(e) => setUsePE(e.target.checked)} /> add positional encoding</label>
      <p dir="ltr" style={{ marginBottom: 2 }}><Rich text={"$\\lVert\\text{out}(\\text{cute})_{\\text{in order}}-\\text{out}(\\text{cute})_{\\text{reversed}}\\rVert$"} /> = <b>{diff.toExponential(2)}</b></p>
      <p className="small muted"><Rich text={t(l(`Without it the difference is ~0 (floating-point noise): the layer is permutation-equivariant, so shuffling the words only shuffles the outputs. The model sees a bag of tokens. With it, the same word gets a different vector depending on where it sits. (Random untrained encoder layer, ${t(ui.illustrative)}; the property itself is proved by a unit test for any weights.)`))} /></p>
      <p className="small muted"><Rich text={t(l("Learned positional embeddings are another option; the paper reports nearly identical results for the two. A learned table has a practical limit: it has no entry for positions beyond the longest sequence seen in training, whereas the sinusoids are defined for every position and may extrapolate to longer sequences."))} /></p>
    </Card>
  );
}

/* =============== multi-head =============== */
function HeadsCard() {
  const { t } = useI18n();
  const [h, setH] = useState(2);
  const words = ["A", "cute", "teddy bear", "is", "reading"];
  const X = embed(demoModel, words.map(idOf), true);
  const p = useMemo(() => initMHA(8, h, mulberry32(5)), [h]);
  const r = mha(X, X, p);
  const dk = 8 / h;
  return (
    <Card title={l("Multi-head attention")} note={l(`$d_{\\text{model}}=8$ here (the paper: 512). Weights are random and untrained (${t(ui.illustrative)}), so patterns carry no linguistic meaning; shapes and computation are real.`)}>
      <p>
        <Rich text={t(l(
          "Instead of one attention with $d_{\\text{model}}$-dimensional keys, run $h$ attentions in parallel, each in a **smaller subspace** $d_k=d_v=d_{\\text{model}}/h$ with its own $W^Q_i,W^K_i,W^V_i$. Concatenate the head outputs and mix them with $W^O$: $\\text{MultiHead}=\\text{Concat}(\\text{head}_1..\\text{head}_h)W^O$. Because each head is smaller, the **total cost and parameter count do not change** ($4d_{\\text{model}}^2$ weights), but the model can attend to different things in different subspaces at once, like multiple filters of a convolutional layer."))} />
      </p>
      <div className="row" dir="ltr" style={{ marginBottom: 8 }}>
        {[1, 2, 4, 8].map((x) => <button key={x} className="pill" onClick={() => setH(x)} style={x === h ? { borderColor: "var(--accent)", background: "color-mix(in srgb, var(--accent) 16%, transparent)" } : undefined}>h = {x}</button>)}
        <span className="small muted"><Rich text={`$d_k=d_v=${dk}$ · concat: $${r.concat.length}\\times ${r.concat[0].length}$ → $W^O$ → $${r.out.length}\\times ${r.out[0].length}$ · params: ${mhaParamCount(8, h)} ($=4\\cdot 8^2$)`} /></span>
      </div>
      <div className="row" style={{ alignItems: "flex-start" }}>
        {r.heads.map((hd, i) => (
          <div key={i}>
            <div className="small muted" dir="ltr">head {i + 1}</div>
            <Heatmap m={hd.weights} cell={22} rowLabels={words.map((w) => w.slice(0, 6))} colLabels={words.map((w) => w.slice(0, 4))} />
          </div>
        ))}
      </div>
      <p className="small muted"><Rich text={t(l("Different heads produce different attention patterns because they project into different subspaces. In a *trained* model heads often specialise, but not every head is interpretable and some are redundant: do not read too much into any single head."))} /></p>
    </Card>
  );
}

/* =============== residual + layer norm =============== */
function NormCard() {
  const { t } = useI18n();
  const [scale, setScale] = useState(1);
  const x = [0.5, -1.2, 0.3, 2.0, -0.4, 0.9, -0.7, 0.1];
  const f = randMat(1, 8, mulberry32(3), 1)[0].map((v) => v * scale);
  const sum = x.map((v, i) => v + f[i]);
  const y = layerNorm(sum);
  const stats = (v: number[]) => { const m = v.reduce((a, b) => a + b, 0) / v.length; return [m, v.reduce((a, b) => a + (b - m) ** 2, 0) / v.length]; };
  const [ms, vs] = stats(sum), [my, vy] = stats(y);
  return (
    <Card title={l("Residual connection and layer normalisation")}>
      <p>
        <Rich text={t(l(
          "**Residual** (from ResNet): $y=x+F(x)$. Its Jacobian is $I+\\partial F/\\partial x$, so even if $\\partial F/\\partial x$ is tiny, the gradient still has an identity path straight back to earlier layers. **LayerNorm** then normalises each token vector over its own $d_{\\text{model}}$ features: $\\text{LN}(z)=\\gamma\\odot\\frac{z-\\mu}{\\sqrt{\\sigma^2+\\epsilon}}+\\beta$, with learned $\\gamma,\\beta$ (initially 1 and 0). Because the statistics come from one token's features, not from the batch, it works for any batch size and sequence length."))} />
      </p>
      <div className="row" dir="ltr"><label className="grow">size of F(x): ×<b>{scale.toFixed(1)}</b><input type="range" min={0} max={8} step={0.1} value={scale} onChange={(e) => setScale(+e.target.value)} /></label></div>
      <div style={{ overflowX: "auto" }}>
        <MatrixTable m={[x, f, sum, y]} rows={["x", "F(x)", "x + F(x)", "LN(x + F(x))"]} cols={x.map((_, i) => "d" + (i + 1))} digits={2} />
      </div>
      <p dir="ltr" className="small muted">x+F(x): mean {ms.toFixed(2)}, var {vs.toFixed(2)} → LN output: mean {my.toFixed(2)}, var {vy.toFixed(2)}</p>
      <p className="small muted"><Rich text={t(l("However large the sub-layer output is, the output of LN has mean 0 and variance 1 (γ=1, β=0), so the scale of activations stays consistent from layer to layer. The vector F(x) is random here (illustrative)."))} /></p>
      <p className="small muted"><Rich text={t(l("Note: this is the original *post-LN* layout. Many modern LLMs normalise before each sub-layer (pre-LN) and often use RMSNorm; later sessions revisit this."))} /></p>
    </Card>
  );
}

/* =============== three kinds of attention =============== */
function KindsCard() {
  const { t } = useI18n();
  const rows: [string, string, string, string, string, string][] = [
    ["Encoder self-attention", "source", "source", "none (only [PAD] keys)", "$n_{src}\\times n_{src}$", "bidirectional context"],
    ["Decoder masked self-attention", "target so far", "target so far", "causal", "$n_{tgt}\\times n_{tgt}$", "can only look back"],
    ["Cross-attention", "decoder", "encoder output", "none (only [PAD] keys)", "$n_{tgt}\\times n_{src}$", "alignment to source"],
  ];
  return (
    <Card title={l("Three attention layers, one mechanism")}>
      <div style={{ overflowX: "auto" }}>
        <table className="mat" style={{ width: "100%" }}>
          <thead><tr><th /><th>Q from</th><th>K, V from</th><th>mask</th><th>score matrix</th></tr></thead>
          <tbody>
            {rows.map((r, i) => (
              <tr key={i}><th style={{ textAlign: "start" }}><Bidi text={r[0]} /></th><td>{r[1]}</td><td>{r[2]}</td><td><Bidi text={r[3]} /></td><td dir="ltr"><Rich text={r[4]} /></td></tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="small muted"><Rich text={t(l("All three call the same scaled dot-product function from the previous lesson; only the sources of Q, K, V and the mask differ."))} /></p>
    </Card>
  );
}

/* =============== parameters =============== */
function ParamsCard() {
  const { t } = useI18n();
  const base = paramCount({ V: 37000, dModel: 512, h: 8, dFF: 2048, N: 6 });
  const M = (x: number) => (x / 1e6).toFixed(2) + " M";
  const rows: [string, number][] = [
    ["Attention block ($4d^2$)", base.attn],
    ["FFN block ($2\\,d\\,d_{ff}$ + biases)", base.ffn],
    ["Encoder layer", base.encLayer],
    ["Decoder layer (2 attention + FFN)", base.decLayer],
    ["Embedding table ($V=37000$, tied)", base.emb],
    ["Total ($N=6$)", base.total],
  ];
  return (
    <Card title={l("Where the parameters live")} note={l("Counted from the paper's layout with the sizes of the base model; verified against a toy model whose weights we actually allocate (unit test).")}>
      <table className="mat" style={{ width: "100%" }}>
        <tbody>
          {rows.map((r, i) => <tr key={i}><th style={{ textAlign: "start" }}><Rich text={r[0]} /></th><td dir="ltr">{r[1].toLocaleString("en-US")}</td><td dir="ltr">{M(r[1])}</td></tr>)}
        </tbody>
      </table>
      <p><Rich text={t(l(`The FFN holds **${((base.ffn / (base.attn + base.ffn)) * 100).toFixed(0)}%** of an encoder layer's weights: attention is the famous part, but most parameters sit in the feed-forward blocks. The paper reports about 65 M parameters for the base model; our count from the stated sizes is ${M(base.total)}. We did not track down which implementation details account for the gap.`))} /></p>
    </Card>
  );
}

/* =============== dropout and label smoothing =============== */
function RegCard() {
  const { t } = useI18n();
  const [p, setP] = useState(0.1);
  const [seed, setSeed] = useState(1);
  const [eps, setEps] = useState(0.1);
  const V = 10, y = 3;
  const x = Array.from({ length: 12 }, () => 1);
  const dropped = dropout(x, p, mulberry32(seed));
  const q = smoothTarget(V, y, eps);
  const grid = Array.from({ length: 120 }, (_, i) => 0.005 + (i / 119) * 0.99);
  const loss = grid.map((py) => crossEntropy(q, q.map((_, k) => (k === y ? py : (1 - py) / (V - 1)))));
  const best = grid[loss.indexOf(Math.min(...loss))];
  return (
    <Card title={l("Regularisation: dropout and label smoothing")}>
      <h3>Dropout</h3>
      <p><Rich text={t(l("During training, randomly zero each unit with probability $p$ and scale the survivors by $1/(1-p)$ so the expected value is unchanged; at inference nothing is dropped. The paper applies it to each sub-layer's output (before Add & Norm) and to the sum of embeddings and positions, with $p=0.1$ for the base model."))} /></p>
      <div className="row" dir="ltr">
        <label className="grow">p = <b>{p.toFixed(2)}</b><input type="range" min={0} max={0.5} step={0.05} value={p} onChange={(e) => setP(+e.target.value)} /></label>
        <button className="pill" onClick={() => setSeed(seed + 1)}>resample mask</button>
      </div>
      <div className="chips" style={{ marginTop: 6 }}>{dropped.map((v, i) => <span key={i} className={"chip" + (v === 0 ? "" : " new")} style={v === 0 ? { opacity: 0.45 } : undefined}>{v.toFixed(2)}</span>)}</div>
      <p className="small muted" dir="ltr">12 inputs of 1.0 → kept values = {(1 / (1 - p)).toFixed(2)}; this sample's mean = {(dropped.reduce((a, b) => a + b, 0) / dropped.length).toFixed(2)} (expectation 1)</p>
      <h3 style={{ marginTop: 18 }}>Label smoothing</h3>
      <p><Rich text={t(l("Instead of the one-hot target, train against $q=(1-\\epsilon)\\,\\text{onehot}+\\epsilon/V$ (Szegedy et al.; the paper uses $\\epsilon=0.1$). Overconfidence is penalised: the loss is now **minimised** at $p_y=1-\\epsilon+\\epsilon/V$, not at 1. Drag $\\epsilon$ and watch the minimum move (rest of the mass spread evenly over the other tokens; $V=10$). The intuition: many continuations are valid (\"what a nice day\", \"what a nice class\", \"what a nice evening\"), so demanding 100% on one of them is too strict."))} /></p>
      <div className="row" dir="ltr"><label className="grow">ε = <b>{eps.toFixed(2)}</b><input type="range" min={0} max={0.4} step={0.01} value={eps} onChange={(e) => setEps(+e.target.value)} /></label></div>
      <div className="row" style={{ alignItems: "flex-start" }}>
        <div>
          <div className="small muted" dir="ltr">target q (class {y} is correct)</div>
          <BarChart values={q} labels={q.map((_, i) => String(i))} min={0} max={1} height={90} highlight={y} />
        </div>
        <div className="grow">
          <div className="small muted" dir="ltr"><Rich text={"cross-entropy vs model confidence $p_y$"} /></div>
          <LinePlot series={[loss]} height={110} width={300} xLabel="confidence in the correct token: 0 → 1" />
        </div>
      </div>
      <p dir="ltr" className="small muted"><Rich text={`minimum at $p_y\\approx ${best.toFixed(3)}$ (theory: $${(1 - eps + eps / V).toFixed(3)}$)`} /></p>
      <p className="small muted"><Rich text={t(l("The paper notes it hurts perplexity (the model learns to be less sure) but improves accuracy and BLEU."))} /></p>
    </Card>
  );
}

export function TransformerArch() {
  const { t } = useI18n();
  return (
    <>
      <Card>
        <p style={{ marginBottom: 0 }}><Rich text={t(l("We now have all the ingredients: tokens, embeddings, attention. The Transformer of *Attention Is All You Need* (Vaswani et al., 2017) assembles them into an encoder-decoder with **no recurrence at all**. Walk through it block by block, following the data and its shapes. Then open each block in the cards below."))} /></p>
      </Card>
      <Walkthrough steps={archSteps} render={(i) => <Arch i={i} />} />
      <PositionalCard />
      <HeadsCard />
      <KindsCard />
      <NormCard />
      <ParamsCard />
      <RegCard />
    </>
  );
}

