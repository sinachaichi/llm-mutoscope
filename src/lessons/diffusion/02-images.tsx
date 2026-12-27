import { useState } from "react";
import { Card, Tex } from "../../components/ui";
import { gaussian, noisy } from "../../lib/diffusion";
import { P, Range, Small } from "../llms/kit";
import { Chip, Flow } from "../rl/parts";

const HEART = ["..........", "..##..##..", ".########.", ".########.", ".########.", "..######..", "...####...", "....##....", ".........."];
const X0 = HEART.join("").split("").map((c) => (c === "#" ? 1 : -1));
const EPS = gaussian(X0.length);

function Picture() {
  const [keep, setKeep] = useState(1);
  const x = noisy(X0, EPS, keep);
  return (
    <Card title={{ en: "Try it: add noise to a picture" }} note={{ en: "Each square is one number. The same fixed noise is used at every position of the slider." }}>
      <svg viewBox="0 0 220 198" width="100%" role="img" aria-label={`A 10 by 9 pixel heart with signal share ${keep.toFixed(2)}`}>
        {x.map((v, i) => (
          <rect key={i} x={(i % 10) * 22} y={Math.floor(i / 10) * 22} width={21} height={21} rx={3}
            fill={`color-mix(in srgb, var(--accent) ${Math.round(Math.max(0, Math.min(1, (v + 1) / 2)) * 100)}%, var(--bg))`} />
        ))}
      </svg>
      <div className="row"><Range label="signal share $\bar\alpha_t$" value={keep} min={0} max={1} step={0.02} onChange={setKeep} show={keep.toFixed(2)} /></div>
      <Tex block>{"x_t=\\sqrt{\\bar\\alpha_t}\\,x_0+\\sqrt{1-\\bar\\alpha_t}\\,\\epsilon,\\qquad\\epsilon\\sim\\mathcal N(0,I)"}</Tex>
      <Small t="At 1 we see the clean picture $x_0$. At 0 only noise is left." />
    </Card>
  );
}

export function Images02() {
  return (
    <>
      <Card title={{ en: "Where it comes from: images" }}>
        <P t="Today's image generators mostly use diffusion: **start from noise and remove it bit by bit**. Noise is easy to sample, it gives variety (each draw leads to another picture), and Gaussian noise has convenient maths." />
        <Flow><Chip tone="b">noise</Chip><span>→</span><Chip>model</Chip><span>→</span><Chip>less noise</Chip><span>→</span><Chip>model</Chip><span>→</span><Chip tone="c">clean image</Chip></Flow>
      </Card>
      <Card title={{ en: "Forward: ruin it on purpose" }}>
        <P t="The **forward process** is fixed by us. Each step mixes in a little Gaussian noise. $\beta_t$ says how much." />
        <Tex block>{"x_t=\\sqrt{1-\\beta_t}\\,x_{t-1}+\\sqrt{\\beta_t}\\,\\epsilon"}</Tex>
        <Small t="Doing many steps at once gives the formula below, where $\bar\alpha_t=\prod_{k\le t}(1-\beta_k)$ is the share of signal that is left." />
      </Card>
      <Picture />
      <Card title={{ en: "Reverse: learn to undo it" }}>
        <P t="A network $\epsilon_\theta$ looks at a noisy picture and the step number, and **predicts the noise** that was added. Training is simple: add known noise, ask the network to guess it, penalise the squared error." />
        <Tex block>{"\\mathcal L=\\mathbb E_{t,x_0,\\epsilon}\\,\\big\\lVert \\epsilon_\\theta(x_t,t)-\\epsilon\\big\\rVert^2"}</Tex>
        <Small t="This version is called DDPM. Score matching and flow matching are other ways to describe the same idea; the Stanford course CME 296 covers them." />
      </Card>
    </>
  );
}
