import { useState } from "react";
import { Card } from "../../components/ui";
import { pipelineSchedule } from "../../lib/systems";
import { P, Range, Small } from "../llms/kit";
import { Chip, Table } from "../rl/parts";

function Pipeline() {
  const [b, setB] = useState(4);
  const D = 4;
  const s = pipelineSchedule(D, b);
  return (
    <Card title={{ en: "Try it: pipeline parallelism and its bubble" }} note={{ en: "Four GPUs, each holding a group of layers. Every forward or backward pass of one micro-batch is assumed to take one time step." }}>
      <P t="The batch is cut into **micro-batches** that move through the GPUs like an assembly line: forward down the layers, then backward. Empty cells are idle GPUs, the **bubble**." />
      <div dir="ltr">
        {Array.from({ length: D }, (_, d) => (
          <div key={d} style={{ display: "flex", alignItems: "center", gap: 6, marginBottom: 3 }}>
            <span className="small muted" style={{ width: 44, flex: "none" }}>GPU {d + 1}</span>
            <div style={{ flex: 1, display: "grid", gridTemplateColumns: `repeat(${s.span}, minmax(0, 1fr))`, gap: 2 }}>
              {Array.from({ length: s.span }, (_, t) => {
                const j = s.jobs.find((x) => x.device === d && x.t === t);
                return (
                  <div key={t} title={j ? `${j.pass === "F" ? "forward" : "backward"}, micro-batch ${j.batch + 1}` : "idle"}
                    style={{ height: 26, borderRadius: 4, background: j ? (j.pass === "F" ? "var(--accent)" : "var(--accent2)") : "var(--bg)", border: j ? "none" : "1px dashed var(--line)", color: "#fff", fontSize: 11, textAlign: "center", lineHeight: "26px", overflow: "hidden" }}>
                    {j && s.span <= 22 ? j.batch + 1 : ""}
                  </div>
                );
              })}
            </div>
          </div>
        ))}
      </div>
      <div className="row small" dir="ltr"><Chip tone="a">forward</Chip><Chip tone="b">backward</Chip><span className="muted">number = micro-batch, time runs →</span></div>
      <Range label="micro-batches" value={b} min={1} max={16} step={1} onChange={setB} />
      <p style={{ marginBottom: 0 }}>Each GPU is busy <b>{(s.utilization * 100).toFixed(0)}%</b> of the time.</p>
      <Small t="More micro-batches shrink the bubble. Activations must also be kept until the backward pass of their stage." />
    </Card>
  );
}

export function ModelParallel04() {
  return (
    <>
      <Card>
        <P t="**Model parallelism** splits the model's computation itself across GPUs. There are four common cuts: inside a layer (**tensor** parallelism), between layers (**pipeline**), along the sequence (**context**) and across experts (**expert**). The table at the end compares them with data parallelism." last />
      </Card>
      <Pipeline />
      <Card title={{ en: "Five dimensions, freely combined" }}>
        <Table head={["kind", "what is split", "what moves between GPUs"]} rows={[
          ["data", "the batch", "gradients"],
          ["tensor", "matrix operations inside a layer, for example attention heads", "partial outputs, to be combined"],
          ["pipeline", "the layers: each GPU owns a few", "activations, from one GPU to the next"],
          ["context", "the sequence: each GPU has the queries of some tokens, for very long inputs", "keys and values"],
          ["expert", "the experts of a MoE", "each token, to its expert and back"],
        ]} />
        <Small t="Why not split as much as possible? GPUs end up **idle** more often, **communication** costs grow, and GPUs are expensive to rent." />
      </Card>
    </>
  );
}
