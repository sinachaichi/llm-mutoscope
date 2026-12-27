import { useMemo, useState } from "react";
import { Card, Heatmap, LinePlot, Rich } from "../../components/ui";
import { alibiBias, alibiSlopes, rope, ropeScoreAtDistance } from "../../lib/llm";
import { dot, softmax } from "../../lib/math";
import { gaussian, mulberry32 } from "../../lib/nn";
import { P, Range, Small } from "./kit";

/* ---------- where position enters ---------- */
function Where() {
  const part = (label: string, color?: string) => (
    <div style={{ padding: "3px 8px", borderRadius: 6, border: "1px solid " + (color ?? "var(--line)"), background: color ? `color-mix(in srgb, ${color} 20%, var(--panel))` : "var(--panel)" }}>{label}</div>
  );
  const column = (title: string, inside: boolean) => (
    <div style={{ flex: "1 1 240px", display: "grid", gap: 6, alignContent: "start" }} dir="ltr">
      <b className="small">{title}</b>
      {[2, 1].map((n) => (
        <div key={n} style={{ border: "1px solid var(--line)", borderRadius: 8, padding: 6, display: "grid", gap: 4 }}>
          {part(inside ? "attention: scores know the distance" : "attention", inside ? "var(--accent)" : undefined)}
          {part(inside ? "feed-forward" : "feed-forward: carries position too", inside ? undefined : "var(--accent2)")}
        </div>
      ))}
      {part(inside ? "token embedding" : "token embedding + position vector", inside ? undefined : "var(--accent2)")}
    </div>
  );
  return (
    <Card title={{ en: "Where does position information enter?" }}>
      <div className="row" style={{ alignItems: "flex-start", gap: 20 }}>
        {column("added to the input (original Transformer)", false)}
        {column("applied inside attention only", true)}
      </div>
      <Small t="On the left the position vector is mixed into the embedding at the input, so every later layer carries it, including the feed-forward networks, which process each token alone and mostly do not need it. On the right the tokens enter as plain embeddings, and position matters only where tokens are compared, in the attention scores." />
    </Card>
  );
}

/* ---------- linear biases ---------- */
const N = 10;
function Biases() {
  const [slope, setSlope] = useState(0.5);
  const [q, setQ] = useState(9);
  const raw = useMemo(() => { const r = mulberry32(4); return Array.from({ length: N }, () => +(gaussian(r) * 0.6).toFixed(2)); }, []);
  const scores = raw.slice(0, q + 1);
  const plain = softmax(scores);
  const biased = softmax(scores.map((s, j) => s + alibiBias(q, j, slope)));
  const bias = Array.from({ length: N }, (_, i) => Array.from({ length: N }, (_, j) => (j <= i ? alibiBias(i, j, slope) : 0)));
  const maxb = Math.max(0.01, slope * (N - 1));
  return (
    <Card title={{ en: "Try it: a penalty that grows with distance" }} note={{ en: "Raw scores for the query are random numbers (illustrative). The bias and the softmax are exact." }}>
      <P t="Instead of changing the embeddings, add a number to each query-key score before the softmax, one that depends on how far apart the two tokens are. The T5 model **learns** such numbers, one per head for each *range* of distances (near distances get their own, far ones share), and reuses them in every layer. **ALiBi** uses a fixed rule: the penalty is $-m\,(i-j)$, linear in the distance, with a slope $m$ that differs from head to head, and it needs no training." />
      <div className="row">
        <Range label="slope $m$" value={slope} min={0} max={1.5} step={0.05} onChange={setSlope} />
        <Range label="query position $i$" value={q} min={1} max={N - 1} onChange={setQ} />
      </div>
      <div className="row" style={{ alignItems: "flex-start", gap: 24, marginTop: 8 }}>
        <div>
          <div className="small muted">bias added to the score of query (row) and key (column)</div>
          <Heatmap m={bias.map((r) => r.map((v) => (v === 0 ? 0 : -v / maxb)))} cell={18} rowLabels={bias.map((_, i) => String(i))} colLabels={bias.map((_, i) => String(i))} blocked={(i, j) => j > i} />
          <div className="small muted">darker = larger penalty · grey = a later token, blocked</div>
        </div>
        <div className="grow" dir="ltr">
          <div className="small muted">attention weights of query {q} over keys 0 to {q} (orange: with bias, grey: without)</div>
          <svg role="img" aria-label="Bars for each position, without and with the distance penalty" viewBox={`0 0 ${N * 30 + 10} 110`} width="100%" style={{ maxWidth: 360 }}>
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
        <svg role="img" aria-label="A query arrow and a key arrow on a circle, each turned by an angle that grows with its position" className="sm" viewBox="0 0 200 200" width="200" style={{ direction: "ltr", flex: "none" }}>
          <circle cx={cx} cy={cy} r={R} fill="none" stroke="var(--axis)" />
          <line x1={cx - R} x2={cx + R} y1={cy} y2={cy} stroke="var(--axis)" /><line x1={cx} x2={cx} y1={cy - R} y2={cy + R} stroke="var(--axis)" />
          <line x1={cx} y1={cy} x2={qx} y2={qy} stroke="var(--accent)" strokeWidth={3} /><circle cx={qx} cy={qy} r={5} fill="var(--accent)" />
          <line x1={cx} y1={cy} x2={kx} y2={ky} stroke="var(--accent2)" strokeWidth={3} /><circle cx={kx} cy={ky} r={5} fill="var(--accent2)" />
          <text x={qx + 6} y={qy - 6} fontSize="12" fill="var(--accent)">q</text><text x={kx + 6} y={ky - 6} fontSize="12" fill="var(--accent2)">k</text>
        </svg>
        <div dir="ltr">
          <p style={{ margin: "2px 0" }}><Rich text={`$n-m=${n - m}$`} /></p>
          <p style={{ margin: "2px 0" }}><Rich text={`score $q_m\\cdot k_n=${score.toFixed(3)}$`} /></p>
          <button className="pill" disabled={Math.max(m, n) >= 30} onClick={() => { const step = Math.min(5, 30 - Math.max(m, n)); setM(m + step); setN(n + step); }}>move both up to 5 positions to the right</button>
          <div className="small muted" style={{ marginTop: 6 }}>The score does not change when both move together: only the distance counts.</div>
        </div>
      </div>
    </Card>
  );
}

/* ---------- many dimensions ---------- */
function Frequencies() {
  const series = useMemo(() => [Array.from({ length: 200 }, (_, r) => ropeScoreAtDistance(r, 64))], []);
  return (
    <Card title={{ en: "Many rotations at once" }} note={{ en: "Query and key set to the same unit vector in every 2-d block, so that only the rotation matters (an illustration of the decay, not a measurement on a trained model)." }}>
      <P t="A real query has $d$ dimensions, taken in blocks of two. Each block is rotated with its own speed $\theta_i=10000^{-2i/d}$: the first blocks turn fast, the last ones very slowly, like the second hand and the hour hand of a clock. With $d=64$ the first block turns by 1 radian per position and the last by about 0.0001. Together they tell near from far." />
      <div className="small muted">average of cos(distance × speed) over the blocks, against distance</div>
      <LinePlot series={series} yMin={-0.5} yMax={1} width={520} height={140} xLabel="distance between query and key, 0 to 199" />
      <Small t="At distance 0 all blocks agree and the score is largest. As the distance grows the blocks fall out of step and the score tends to shrink, which matches the wish that nearby tokens matter more. This is only the tendency of this toy: direct links to distant tokens are kept, and a trained model can still attend strongly to one." />
    </Card>
  );
}

export function Positions04() {
  return (
    <>
      <Card>
        <P t="Attention connects every token to every other one directly, and that is exactly why it forgets where the tokens are. Two fixes appeared in the original Transformer: a learned vector for each position, or fixed sines and cosines of different frequencies, both added to the token embeddings. Learned vectors cannot say anything about positions longer than the training sequences. The fixed formula is defined for any length (a trained model may still do badly on longer inputs than it has seen), and the similarity of two of its position vectors depends only on how far apart they are, which is the property we want." />
        <P t="Still, two things were unsatisfying. The position is added once at the input and then carried through every layer, although only attention needs it. And what attention really needs is not *the* position of a token but the **relative** distance between the two tokens it compares. So people changed the attention itself." last />
      </Card>
      <Where />
      <Biases />
      <Rotation />
      <Frequencies />
      <Card>
        <P t="Today's default is RoPE. Nothing is learned and the formula is defined for any position, although quality can drop past the trained length unless the model is adapted. Relative distance falls out of the algebra:" last />
        <p><Rich text="$q_m k_n^{\top}=x_m W^Q\,R_{\Theta,\,n-m}\,(W^K)^{\top}x_n^{\top}$" /></p>
        <P t="where $R_{\Theta,\,n-m}$ is the rotation by the angle belonging to the distance $n-m$." last />
      </Card>
    </>
  );
}
