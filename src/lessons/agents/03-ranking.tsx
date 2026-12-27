import { useState } from "react";
import { Card, Tex, TexRow } from "../../components/ui";
import { retrievalMetrics } from "../../lib/agents";
import { P, Range, Small } from "../llms/kit";
import { Bar, Chip, Flow } from "../rl/parts";

function Rerank() {
  const list = (title: string, ids: string[]) => (
    <div style={{ flex: "0 1 150px", display: "flex", flexDirection: "column", gap: 6, textAlign: "center" }}>
      <div className="small muted">{title}</div>
      {ids.map((c, k) => <Chip key={c} tone={c === "a" ? "c" : "a"}>{k + 1}. chunk {c}</Chip>)}
    </div>
  );
  return (
    <div className="row" style={{ justifyContent: "center", alignItems: "flex-start", margin: "8px 0" }}>
      {list("after retrieval", ["d", "b", "a", "c"])}
      {list("after re-ranking", ["a", "b", "c", "d"])}
    </div>
  );
}

function Metrics() {
  const [rel, setRel] = useState([false, true, true, false, false, true, false, false]);
  const [k, setK] = useState(4);
  const m = retrievalMetrics(rel, k);
  return (
    <Card title={{ en: "Try it: mark which results are relevant" }} note={{ en: "Click a rank to flip it between relevant and not. The line marks the top k." }}>
      <Flow>
        {rel.map((r, i) => (
          <span key={i} style={{ display: "inline-flex", alignItems: "center", gap: 8 }}>
            <button className={"pill" + (r ? " rv-active" : "")} style={{ opacity: i < k ? 1 : 0.45 }} onClick={() => setRel(rel.map((x, j) => (j === i ? !x : x)))}>
              {i + 1} {r ? "✓" : "✗"}
            </button>
            {i === k - 1 && <span style={{ width: 2, height: 30, background: "var(--accent2)" }} />}
          </span>
        ))}
      </Flow>
      <div className="row"><Range label="$k$" value={k} min={1} max={8} onChange={setK} /></div>
      <Bar label={<Tex>{"\\text{NDCG@}k"}</Tex>} w={110} frac={m.ndcg} text={m.ndcg.toFixed(2)} />
      <Bar label={<Tex>{"\\text{RR@}k"}</Tex>} w={110} frac={m.rr} text={m.rr.toFixed(2)} />
      <Bar label={<Tex>{"\\text{Recall@}k"}</Tex>} w={110} frac={m.recall} text={m.recall.toFixed(2)} />
      <Bar label={<Tex>{"\\text{Precision@}k"}</Tex>} w={110} frac={m.precision} text={m.precision.toFixed(2)} />
    </Card>
  );
}

export function Ranking03() {
  return (
    <>
      <Card>
        <P t="Step 2 takes the candidates and orders them with a stronger model, a **cross-encoder**. It reads the question and a chunk **together**, so it can compare them word by word. That is more accurate and much slower, which is why it only sees a small set." last />
      </Card>
      <Card title={{ en: "Re-ranking" }}>
        <P t="Candidate retrieval returned four chunks, roughly ordered. The re-ranker scores each pair of question and chunk on its own, and the chunks are sorted by the new scores. The best chunk moves to the top." />
        <Rerank />
      </Card>
      <Card title={{ en: "Is the retrieval any good?" }}>
        <P t="Take the top $k$ results and check which ones are really relevant. Let $\text{rel}_i$ be 1 if rank $i$ is relevant, else 0." />
        <TexRow>{["\\text{Precision@}k=\\frac{\\text{relevant in top }k}{k}", "\\text{Recall@}k=\\frac{\\text{relevant in top }k}{\\text{all relevant}}"]}</TexRow>
        <Tex block>{"\\text{RR@}k=\\frac{1}{\\text{rank of the first relevant result}}"}</Tex>
        <TexRow>{["\\text{DCG@}k=\\sum_{i=1}^{k}\\frac{\\text{rel}_i}{\\log_2(i+1)}", "\\text{NDCG@}k=\\frac{\\text{DCG@}k}{\\text{DCG@}k\\text{ of a perfect order}}"]}</TexRow>
        <Small t="If no relevant result is in the top $k$, $\text{RR@}k=0$. NDCG rewards relevant results that sit **high**; 1 means the order is perfect." />
      </Card>
      <Metrics />
      <Card title={{ en: "A special case: code" }}>
        <P t="Code is full of exact names. A plain text search such as `grep` (global regular expression print) lists every place a term occurs, with no embeddings at all. For example, `grep find_teddy_bear -r .` searches every file in a folder for that name." last />
      </Card>
    </>
  );
}
