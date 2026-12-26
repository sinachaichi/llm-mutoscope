import { useState } from "react";
import { Card, l, Tex, Walkthrough } from "../../components/ui";
import { bm25, hybrid } from "../../lib/agents";
import { P, Pill, Range, Small } from "../llms/kit";
import { Bar, Chip, Flow, Stack } from "../rl/parts";

const DOCS = [
  "Huggy likes to work downstairs.",
  "Where is Paris located?",
  "He was in a cuddly mood.",
  "Cuddly spends most days surrounded by books.",
];
const SEMANTIC = [0.35, 0.2, 0.45, 0.9]; // illustrative similarities

function Search() {
  const [mode, setMode] = useState<"semantic" | "keywords" | "hybrid">("semantic");
  const [alpha, setAlpha] = useState(0.5);
  const kw = bm25("Where is Cuddly?", DOCS);
  const s = mode === "semantic" ? SEMANTIC : mode === "keywords" ? kw : hybrid(SEMANTIC, kw, alpha);
  const max = Math.max(...s);
  const order = DOCS.map((_, i) => i).sort((a, b) => s[b] - s[a]);
  return (
    <Card title={{ en: "Try it: three ways to search for “Where is Cuddly?”" }} note={{ en: "BM25 scores are computed from the words. The meaning (semantic) similarities are made up to show the idea." }}>
      <div className="row">
        {(["semantic", "keywords", "hybrid"] as const).map((m) => <Pill key={m} on={m === mode} onClick={() => setMode(m)}>{m === "keywords" ? "keywords (BM25)" : m}</Pill>)}
      </div>
      {mode === "hybrid" && <div className="row"><Range label="weight of meaning $\alpha$" value={alpha} min={0} max={1} step={0.05} onChange={setAlpha} show={alpha.toFixed(2)} /></div>}
      <div style={{ marginTop: 10 }}>
        {order.map((i) => (
          <div key={i} style={{ marginBottom: 10 }}>
            <div className="small">{DOCS[i]}</div>
            <Bar label="score" w={50} frac={s[i] / max} text={s[i].toFixed(2)} tone={i === 3 ? "var(--accent3)" : "var(--accent)"} />
          </div>
        ))}
      </div>
      {mode === "keywords" && <Small t="BM25 puts the Paris sentence first, only because it shares the words *where* and *is*." />}
      {mode === "semantic" && <Small t="Embeddings match by meaning, so the sentence about Cuddly wins." />}
      {mode === "hybrid" && <Small t="Mixing both keeps the exact names that keywords catch and the meaning that embeddings catch. The mix here is a weighted sum of the two scores." />}
    </Card>
  );
}

function Hyde({ i }: { i: number }) {
  return (
    <Stack>
      <Chip tone="b">question: “Where is Cuddly?”</Chip>
      <div className="small muted">↓ an LLM writes a guess</div>
      <Chip tone="a" dim={i < 1}>fake document: “Cuddly is in…”</Chip>
      <div className="small muted">↓ embed the guess, not the question</div>
      <Chip tone="c" dim={i < 2}>find real chunks close to it</Chip>
    </Stack>
  );
}

export function Search02() {
  return (
    <>
      <Card>
        <P t="Retrieval runs in two steps. **Step 1, candidate retrieval**: quickly pull out everything that might be relevant (aim for high *recall*). **Step 2, ranking**: order those candidates carefully. This lesson is about step 1." last />
      </Card>
      <Card title={{ en: "Semantic search: two separate encoders" }}>
        <Flow><Chip tone="b">query</Chip><span>→</span><Chip>encoder</Chip><span>→</span><Chip tone="b">vector</Chip></Flow>
        <Flow><Chip tone="a">chunk</Chip><span>→</span><Chip>encoder</Chip><span>→</span><Chip tone="a">vector</Chip></Flow>
        <P t="This is a **bi-encoder**. Chunk vectors are computed once and stored. At question time we only encode the query and compare:" />
        <Tex block>{"\\text{similarity}=\\frac{q\\cdot c}{\\lVert q\\rVert\\,\\lVert c\\rVert}"}</Tex>
      </Card>
      <Card title={{ en: "Keyword search: BM25" }}>
        <P t="**BM25** gives points for every query word found in a chunk. Rare words are worth more, and long chunks are slightly penalised." />
        <Tex block>{"\\text{score}=\\sum_{w\\in q}\\text{IDF}(w)\\,\\frac{f_w\\,(k_1+1)}{f_w+k_1\\left(1-b+b\\,\\frac{|d|}{\\text{avgdl}}\\right)}"}</Tex>
        <Small t="$f_w$: times the word appears in the chunk $d$. $\text{IDF}(w)$: larger for rarer words. $\text{avgdl}$: average chunk length. Here $k_1=1.2$, $b=0.75$." />
      </Card>
      <Search />
      <Card title={{ en: "Problem: a question does not look like an answer" }}>
        <P t="**HyDE** (Hypothetical Document Embeddings) closes that gap." last />
      </Card>
      <Walkthrough
        steps={[
          { text: l("A short question and a long document are written very differently, so their embeddings may not be close.") },
          { text: l("Ask an LLM to write an imaginary answer. Its facts may be wrong; its **style** is that of a document.") },
          { text: l("Embed the imaginary answer and search with it.") },
        ]}
        render={(i) => <Hyde i={i} />}
      />
      <Card title={{ en: "Problem: a chunk alone loses its context" }}>
        <Flow><Chip>whole document + one chunk</Chip><span>→</span><Chip>LLM</Chip><span>→</span><Chip tone="b">short context</Chip></Flow>
        <Flow><Chip tone="b">short context</Chip><Chip tone="a">chunk</Chip><span>→ embed and index together</span></Flow>
        <P t="This is **contextual retrieval**. It calls a model once per chunk, but the whole document is the same for all its chunks, so **prompt caching** makes it cheap." last />
      </Card>
    </>
  );
}
