import { useState } from "react";
import { Card } from "../../components/ui";
import { gaussian, nearest, noisy } from "../../lib/diffusion";
import { P, Range, Small } from "../llms/kit";
import { Chip, Flow, Table } from "../rl/parts";

const VOCAB: [string, number, number][] = [["teddy", 0.8, 0.7], ["bear", 0.9, 0.1], ["reading", -0.8, 0.6], ["cute", -0.1, 0.95], ["is", -0.7, -0.7]];
const POINTS = VOCAB.map((v) => [v[1], v[2]]);
const EPS = gaussian(2, 11);

function Rounding() {
  const [keep, setKeep] = useState(1);
  const p = noisy(POINTS[0], EPS, keep);
  const k = nearest(p, POINTS);
  const X = (v: number) => 160 + Math.max(-1.3, Math.min(1.3, v)) * 110, Y = (v: number) => 160 - Math.max(-1.3, Math.min(1.3, v)) * 110;
  return (
    <Card title={{ en: "Try it: noise on the word “teddy”" }} note={{ en: "A made-up vocabulary of five words with 2 numbers each. Real embeddings have hundreds or thousands." }}>
      <svg viewBox="0 0 320 320" width="100%" role="img" aria-label={`Noisy point rounds to the word ${VOCAB[k][0]}`}>
        <line x1={X(-1.3)} x2={X(1.3)} y1={160} y2={160} stroke="var(--axis)" />
        <line y1={Y(-1.3)} y2={Y(1.3)} x1={160} x2={160} stroke="var(--axis)" />
        <line x1={X(p[0])} y1={Y(p[1])} x2={X(POINTS[k][0])} y2={Y(POINTS[k][1])} stroke="var(--accent2)" strokeWidth={2} strokeDasharray="4 3" />
        {VOCAB.map(([w, x, y], i) => (
          <g key={w}>
            <circle cx={X(x)} cy={Y(y)} r={6} fill={i === k ? "var(--accent3)" : "var(--muted)"} />
            <text x={X(x)} y={Y(y) + 20} textAnchor="middle" fontSize="12" fill="var(--ink)">{w}</text>
          </g>
        ))}
        <circle cx={X(p[0])} cy={Y(p[1])} r={8} fill="var(--accent)" />
      </svg>
      <div className="row"><Range label="signal share $\bar\alpha_t$" value={keep} min={0} max={1} step={0.02} onChange={setKeep} show={keep.toFixed(2)} /></div>
      <P t={`The noisy point rounds to **${VOCAB[k][0]}**.`} last />
    </Card>
  );
}

export function Continuous03() {
  return (
    <>
      <Card title={{ en: "Text is not made of numbers" }}>
        <P t="We cannot add Gaussian noise to the word “teddy”. But we can add it to the word's **embedding**, its list of numbers. So: run diffusion on embeddings, then turn the result back into words." />
        <Flow><Chip tone="b">token</Chip><span>→ look up →</span><Chip tone="a">embedding</Chip><span>→ noise / denoise →</span><Chip tone="a">embedding</Chip><span>→ round to the nearest →</span><Chip tone="c">token</Chip></Flow>
      </Card>
      <Rounding />
      <Card title={{ en: "Why this struggles" }}>
        <Table head={["problem", "meaning"]} rows={[
          ["empty space", "most points in a large space are not near any word"],
          ["wrong target", "a small squared error can still round to the wrong word"],
          ["odd noise", "a slightly noisy picture is still a picture; a slightly noisy word is not a word"],
        ]} />
        <Small t="Fixes include **clamping** (snapping noisy points to real words during generation) and embedding whole sentences instead of single tokens. A cleaner question is: can we corrupt the **tokens themselves**?" />
      </Card>
    </>
  );
}
