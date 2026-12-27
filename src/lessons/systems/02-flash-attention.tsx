import { useState } from "react";
import { Card, l, Rich, Walkthrough, TexRow } from "../../components/ui";
import { flashSoftmax } from "../../lib/systems";
import { P, Small } from "../llms/kit";
import { Chip, Flow, Stack, Table } from "../rl/parts";

const PLAIN = [
  { hbm: ["Q", "K", "V"], sram: [] as string[] },
  { hbm: ["Q", "K", "V"], sram: ["Q", "K"] },
  { hbm: ["Q", "K", "V", "S"], sram: [] },
  { hbm: ["Q", "K", "V", "S", "P"], sram: ["S"] },
  { hbm: ["Q", "K", "V", "S", "P", "O"], sram: ["P", "V"] },
];
function Plain({ i }: { i: number }) {
  return (
    <Stack>
      <div className="small"><b>HBM</b> (big, slow)</div>
      <Flow>{PLAIN[i].hbm.map((x) => <Chip key={x} tone={x === "S" || x === "P" ? "b" : undefined}>{x}</Chip>)}</Flow>
      <div className="small muted">↕</div>
      <div className="small"><b>SRAM</b> (small, fast)</div>
      <Flow>{PLAIN[i].sram.length ? PLAIN[i].sram.map((x) => <Chip key={x} tone="a">{x} blocks</Chip>) : <Chip dim>empty</Chip>}</Flow>
    </Stack>
  );
}

const S = [2, 1, 4];
const V = [10, 20, 30];
function Stream() {
  const [t, setT] = useState(1);
  const steps = flashSoftmax(S, V);
  const x = steps[t - 1];
  return (
    <Card title={{ en: "Try it: a softmax, one score at a time" }} note={{ en: "Three attention scores and three one-number values, chosen for the example." }}>
      <P t="We want $\mathrm{softmax}(s_1,s_2,s_3)\cdot v$ without ever holding the whole row. Keep a running numerator $N$, denominator $D$ and largest score so far $m$:" />
      <TexRow>{["m_t=\\max(m_{t-1},s_t)", "\\alpha_t=e^{\\,m_{t-1}-m_t}"]}</TexRow>
      <TexRow>{["N_t=\\alpha_t N_{t-1}+e^{\\,s_t-m_t}v_t", "D_t=\\alpha_t D_{t-1}+e^{\\,s_t-m_t}"]}</TexRow>
      <Flow>{S.map((s, k) => <Chip key={k} tone={k === t - 1 ? "a" : undefined} dim={k >= t}>s = {s}, v = {V[k]}</Chip>)}</Flow>
      <div className="row" dir="ltr" style={{ justifyContent: "center", marginBottom: 10 }}>
        <button className="btn" disabled={t === 1} onClick={() => setT(t - 1)}>back</button>
        <button className="btn primary" disabled={t === 3} onClick={() => setT(t + 1)}>next score</button>
      </div>
      <Table head={["m", "rescale α", "N", "D", "N / D"]} rows={[[x.m, t === 1 ? "none" : x.alpha.toFixed(3), x.n.toFixed(3), x.d.toFixed(3), x.out.toFixed(3)]]} />
      <Small t={t === 3 ? "All three seen: $N/D$ is **exactly** the ordinary softmax-weighted sum." : "Subtracting the maximum keeps $e^{(\\cdot)}$ from overflowing. When a new maximum appears, $\\alpha$ rescales what was summed before."} />
    </Card>
  );
}

const TILES_DONE = [0, 0, 1, 4];
function Tiles({ i }: { i: number }) {
  const done = TILES_DONE[i];
  return (
    <Stack>
      <div className="small">output O, filled block by block</div>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 44px)", gap: 6 }}>
        {[0, 1, 2, 3].map((k) => <div key={k} style={{ height: 34, borderRadius: 6, border: "1.5px solid var(--axis)", background: k < done ? "var(--accent)" : "transparent" }} />)}
      </div>
      {done < 4 ? (
        <>
          <Flow>{[`Q${done + 1}`, "K, V block", "N, D"].map((x) => <Chip key={x} tone="a">{x}</Chip>)}</Flow>
          <div className="small muted">in SRAM right now</div>
        </>
      ) : (
        <Chip>done: S and P were never written to HBM</Chip>
      )}
    </Stack>
  );
}

export function Flash02() {
  return (
    <>
      <Card title={{ en: "The expensive part of attention" }}>
        <TexRow>{["S=QK^{\\top}\\in\\mathbb{R}^{n\\times n}", "P=\\mathrm{softmax}(S)", "O=PV"]}</TexRow>
        <Small t="For $n=1{,}000$ tokens, $S$ already has a million entries, and a softmax needs a **whole row** before it can give any entry (the $1/\sqrt{d_k}$ scaling is left out here). So the usual way writes these large matrices to HBM and reads them back." />
      </Card>
      <Walkthrough
        steps={[
          { text: l("**Standard attention.** $Q$, $K$ and $V$ start in HBM.") },
          { text: l("Load blocks of $Q$ and $K$ into SRAM and multiply.") },
          { text: l("Write the whole score matrix $S$ back to HBM.") },
          { text: l("Read $S$ again, apply the softmax, and write $P$ to HBM.") },
          { text: l("Read $P$ and $V$, and write the output $O$. Many slow trips for matrices we do not even want to keep.") },
        ]}
        render={(i) => <Plain i={i} />}
      />
      <Stream />
      <Walkthrough
        steps={[
          { text: l("**FlashAttention** fuses the three operations. It loads one small **tile** of queries, keys and values into SRAM.") },
          { text: l("For each key/value block it updates $N$ and $D$ for those queries, as above.") },
          { text: l("When a row of blocks is finished, $N/D$ is a piece of the output. Only that is written back.") },
          { text: l("The same happens for the other rows. Far fewer reads and writes to HBM, and the $n\\times n$ matrix never exists.") },
        ]}
        render={(i) => <Tiles i={i} />}
      />
      <Card title={{ en: "Recompute instead of store" }}>
        <P t="Training needs $S$ and $P$ again in the backward pass. Rather than keeping them in HBM, FlashAttention **computes them again** in SRAM." />
        <Table head={["", "standard", "FlashAttention"]} rows={[
          ["work (GFLOPs)", "66.6", "75.2"],
          ["HBM reads and writes (GB)", "40.3", "4.4"],
          ["runtime (ms)", "41.7", "7.3"],
        ]} />
        <p style={{ marginBottom: 0 }}><Rich text="**More arithmetic, much less time.** The result is exact, not an approximation. Later versions tune the same idea to newer GPUs. (Measured by Dao et al., 2022, on an A100 GPU: GPT-2 medium, sequence length 1,024, head dimension 64, 16 heads, batch size 64, forward and backward pass.)" /></p>
      </Card>
    </>
  );
}
