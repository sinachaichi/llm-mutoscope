import { useMemo, useState } from "react";
import { Card, Heatmap, LinePlot, Rich } from "../../components/ui";
import { alibiBias, alibiSlopes, rope, ropeScoreAtDistance } from "../../lib/llm";
import { dot, softmax } from "../../lib/math";
import { gaussian, mulberry32 } from "../../lib/nn";
import { P, Pill, Range, Small } from "./kit";

/* ---------- where position enters ---------- */
function Where() {
  const [inside, setInside] = useState(false);
  const layer = (n: number) => (
    <div key={n} style={{ border: "1px solid var(--line)", borderRadius: 8, padding: "6px 10px", background: "var(--panel)", display: "grid", gap: 4 }}>
      <div style={{ padding: "3px 8px", borderRadius: 6, background: inside ? "color-mix(in srgb, var(--accent) 22%, transparent)" : "transparent", border: "1px dashed " + (inside ? "var(--accent)" : "transparent") }}>attention{inside ? "  (scores know the distance)" : ""}</div>
      <div style={{ padding: "3px 8px", borderRadius: 6, background: !inside ? "color-mix(in srgb, var(--accent2) 18%, transparent)" : "transparent" }}>feed-forward{!inside ? "  (carries position it does not need)" : ""}</div>
    </div>
  );
  return (
    <Card title={{ en: "Try it: where does position information enter?" }}>
      <div className="row" style={{ gap: 8, marginBottom: 10 }}>
        <Pill on={!inside} onClick={() => setInside(false)}>added to the input (original Transformer)</Pill>
        <Pill on={inside} onClick={() => setInside(true)}>applied inside attention only</Pill>
      </div>
      <div style={{ display: "grid", gap: 6, maxWidth: 420 }} dir="ltr">
        {layer(2)}
        {layer(1)}
        <div style={{ padding: "6px 10px", borderRadius: 8, border: "1px solid var(--line)", background: !inside ? "color-mix(in srgb, var(--accent2) 18%, transparent)" : "var(--panel)", textAlign: "center" }}>token embedding{!inside ? " + position vector" : ""}</div>
      </div>
      <Small t={inside ? "The tokens enter the layers as plain embeddings. Position matters only where tokens are compared, in the attention scores, and nowhere else." : "The position vector is mixed into the embedding at the input, so every later layer carries it, including the feed-forward networks, which process each token alone and have no use for it."} />
    </Card>
  );
}

/* ---------- linear biases ---------- */
const N = 10;
function Biases() {
  const [slope, setSlope] = useState(0.5);
  const [q, setQ] = useState(9);
  const [on, setOn] = useState(true);
  const raw = useMemo(() => { const r = mulberry32(4); return Array.from({ length: N }, () => +(gaussian(r) * 0.6).toFixed(2)); }, []);
  const scores = raw.slice(0, q + 1);
  const plain = softmax(scores);
  const biased = softmax(scores.map((s, j) => s + (on ? alibiBias(q, j, slope) : 0)));
  const bias = Array.from({ length: N }, (_, i) => Array.from({ length: N }, (_, j) => (j <= i ? alibiBias(i, j, slope) : 0)));
  const maxb = Math.max(0.01, slope * (N - 1));
  return (
    <Card title={{ en: "Try it: a penalty that grows with distance" }} note={{ en: "Raw scores for the query are random numbers (illustrative). The bias and the softmax are exact." }}>
      <P t="Instead of changing the embeddings, add a number to each query-key score before the softmax, one that depends on how far apart the two tokens are. The T5 model **learns** one such number per distance, for each attention head. **ALiBi** uses a fixed rule: the penalty is $-m\,(i-j)$, linear in the distance, with a slope $m$ that differs from head to head, and it needs no training." />
      <div className="row">
        <Range label="slope $m$" value={slope} min={0} max={1.5} step={0.05} onChange={setSlope} />
        <Range label="query position $i$" value={q} min={1} max={N - 1} onChange={setQ} />
        <button className="pill" onClick={() => setOn(!on)}>{on ? "bias on" : "bias off"}</button>
      </div>
      <div className="row" style={{ alignItems: "flex-start", gap: 24, marginTop: 8 }}>
        <div>
          <div className="small muted">bias added to the score of query (row) and key (column)</div>
          <Heatmap m={bias.map((r) => r.map((v) => (v === 0 ? 0 : -v / maxb)))} cell={18} />
        </div>
        <div className="grow" dir="ltr">
          <div className="small muted">attention weights of query {q} over keys 0 to {q} (orange: with bias, grey: without)</div>
          <svg viewBox={`0 0 ${N * 30 + 10} 110`} width="100%" style={{ maxWidth: 360 }}>
            {plain.map((v, j) => <rect key={"a" + j} x={5 + j * 30} y={95 - v * 90 * 2} width={12} height={v * 90 * 2} fill="var(--muted)" opacity={0.8} />)}
            {biased.map((v, j) => <rect key={"b" + j} x={17 + j * 30} y={95 - v * 90 * 2} width={12} height={v * 90 * 2} fill="var(--accent)" />)}
            {plain.map((_, j) => <text key={"t" + j} x={17 + j * 30} y={107} textAnchor="middle" fontSize="12" fill="var(--muted)">{j}</text>)}
          </svg>
          <div className="small muted">weight on the {Math.min(2, q + 1)} nearest keys: {(biased.slice(-2).reduce((s, x) => s + x, 0)).toFixed(2)} with the bias, {(plain.slice(-2).reduce((s, x) => s + x, 0)).toFixed(2)} without</div>
        </div>
      </div>
      <Small t={`Head slopes for 8 heads: ${alibiSlopes(8).map((x) => x.toFixed(3)).join(", ")}. Heads with a small slope look far, heads with a large one look near.`} />
    </Card>
  );
}

/* ---------- rotation ---------- */
function Rotation() {
  const [m, setM] = useState(2);
  const [n, setN] = useState(6);
  const [theta, setTheta] = useState(0.25);
  const q0 = [Math.cos(0.5), Math.sin(0.5)], k0 = [Math.cos(1.1), Math.sin(1.1)];
  const qm = rope(q0, m * theta), kn = rope(k0, n * theta);
  const score = dot(qm, kn);
  const R = 80, cx = 100, cy = 100, pt = (v: number[]) => [cx + R * v[0], cy - R * v[1]];
  const [qx, qy] = pt(qm), [kx, ky] = pt(kn);
  return (
    <Card title={{ en: "Try it: rotate the query and the key by their positions" }} note={{ en: "Two-dimensional example with a fixed query and key before rotation (illustrative). Everything else is computed exactly." }}>
      <P t="**RoPE** (rotary position embedding) puts the position into the query and key themselves: the query at position $m$ is rotated by an angle proportional to $m$, the key at position $n$ by an angle proportional to $n$. Then the score $q_m\cdot k_n$ depends on the two *rotation angles* only through their difference, that is, through $n-m$." />
      <div className="row">
        <Range label="query position $m$" value={m} min={0} max={30} onChange={setM} />
        <Range label="key position $n$" value={n} min={0} max={30} onChange={setN} />
        <Range label="angle per position $\theta$ (radians)" value={theta} min={0.05} max={0.6} step={0.05} onChange={setTheta} />
      </div>
      <div className="row" style={{ alignItems: "center", gap: 24, marginTop: 8 }}>
        <svg className="sm" viewBox="0 0 200 200" width="200" style={{ direction: "ltr", flex: "none" }}>
          <circle cx={cx} cy={cy} r={R} fill="none" stroke="var(--axis)" />
          <line x1={cx - R} x2={cx + R} y1={cy} y2={cy} stroke="var(--axis)" /><line x1={cx} x2={cx} y1={cy - R} y2={cy + R} stroke="var(--axis)" />
          <line x1={cx} y1={cy} x2={qx} y2={qy} stroke="var(--accent)" strokeWidth={3} /><circle cx={qx} cy={qy} r={5} fill="var(--accent)" />
          <line x1={cx} y1={cy} x2={kx} y2={ky} stroke="var(--accent2)" strokeWidth={3} /><circle cx={kx} cy={ky} r={5} fill="var(--accent2)" />
          <text x={qx + 6} y={qy - 6} fontSize="12" fill="var(--accent)">q</text><text x={kx + 6} y={ky - 6} fontSize="12" fill="var(--accent2)">k</text>
        </svg>
        <div dir="ltr">
          <p style={{ margin: "2px 0" }}><Rich text={`$n-m=${n - m}$`} /></p>
          <p style={{ margin: "2px 0" }}><Rich text={`score $q_m\\cdot k_n=${score.toFixed(3)}$`} /></p>
          <button className="pill" onClick={() => { setM(Math.min(25, m + 5)); setN(Math.min(30, n + 5)); }}>move both 5 positions to the right</button>
          <div className="small muted" style={{ marginTop: 6 }}>The score does not change when both move together: only the distance counts.</div>
        </div>
      </div>
    </Card>
  );
}

/* ---------- many dimensions ---------- */
function Frequencies() {
  const [d, setD] = useState(32);
  const base = 10000;
  const thetas = Array.from({ length: d / 2 }, (_, i) => Math.pow(base, (-2 * i) / d));
  const series = useMemo(() => [Array.from({ length: 200 }, (_, r) => ropeScoreAtDistance(r, d))], [d]);
  return (
    <Card title={{ en: "Try it: many rotations at once" }} note={{ en: "Query and key set to the same unit vector in every 2-d block, so that only the rotation matters (an illustration of the decay, not a measurement on a trained model)." }}>
      <P t="A real query has $d$ dimensions, taken in blocks of two. Each block is rotated with its own speed $\theta_i=10000^{-2i/d}$: the first blocks turn fast, the last ones very slowly, like the second hand and the hour hand of a clock. Together they tell near from far." />
      <Range label="head dimension $d$" value={d} min={8} max={128} step={8} onChange={setD} />
      <div style={{ display: "grid", gap: 16, marginTop: 8 }}>
        <div dir="ltr">
          <div className="small muted">rotation speed of each block (radians per position, log scale)</div>
          {thetas.slice(0, 16).map((t, i) => (
            <div key={i} style={{ display: "flex", alignItems: "center", gap: 6, margin: "1px 0" }}>
              <span className="small" style={{ width: 60, whiteSpace: "nowrap" }}>block {i + 1}</span>
              <div style={{ background: "var(--accent)", height: 7, borderRadius: 3, width: `${Math.max(2, ((Math.log10(t) + 4.1) / 4.1) * 100)}%` }} />
              <span className="small muted" style={{ whiteSpace: "nowrap" }}>{t.toExponential(1)}</span>
            </div>
          ))}
        </div>
        <div>
          <div className="small muted">average of cos(distance x speed) over the blocks, against distance</div>
          <LinePlot series={series} yMin={-0.5} yMax={1} width={520} height={140} xLabel="distance between query and key" />
        </div>
      </div>
      <Small t="At distance 0 all blocks agree and the score is largest. As the distance grows the blocks fall out of step and the score tends to shrink, which matches the wish that nearby tokens matter more. Direct links to distant tokens are kept: they are only down-weighted, not cut." />
    </Card>
  );
}

export function Positions04() {
  return (
    <>
      <Card>
        <P t="Attention connects every token to every other one directly, and that is exactly why it forgets where the tokens are. Two fixes appeared in the original Transformer: a learned vector for each position, or fixed sines and cosines of different frequencies, both added to the token embeddings. Learned vectors cannot say anything about positions longer than the training sequences. The fixed formula works at any length, and the similarity of two of its position vectors depends only on how far apart they are, which is the property we want." />
        <P t="Still, two things were unsatisfying. The position is added once at the input and then carried through every layer, although only attention needs it. And what attention really needs is not *the* position of a token but the **relative** distance between the two tokens it compares. So people changed the attention itself." last />
      </Card>
      <Where />
      <Biases />
      <Rotation />
      <Frequencies />
      <Card>
        <P t="Today's default is RoPE. Nothing is learned, it works for positions it has never seen, and relative distance falls out of the algebra:" last />
        <p><Rich text="$q_m k_n^{\top}=x_m W_q\,R_{\Theta,\,n-m}\,W_k^{\top}x_n^{\top}$" /></p>
        <P t="where $R_{\Theta,\,n-m}$ is the rotation by the angle belonging to the distance $n-m$." last />
      </Card>
    </>
  );
}
