import { Card, Tex } from "../../components/ui";
import { bm25, hybrid } from "../../lib/agents";
import { P, Small } from "../llms/kit";
import { Chip, Flow, Stack, Table } from "../rl/parts";

const DOCS = [
  "Huggy likes to work downstairs.",
  "Where is Paris located?",
  "He was in a cuddly mood.",
  "Cuddly spends most days surrounded by books.",
];
const SEMANTIC = [0.35, 0.2, 0.45, 0.9]; // illustrative similarities

function Search() {
  const kw = bm25("Where is Cuddly?", DOCS);
  const scores = [kw, SEMANTIC, hybrid(SEMANTIC, kw, 0.5)];
  return (
    <Card title={{ en: "Three ways to search for “Where is Cuddly?”" }} note={{ en: "BM25 scores are computed from the words. The meaning similarities are made up to show the idea." }}>
      <Table head={["chunk", "keywords", "meaning", "hybrid"]} rows={DOCS.map((d, i) => [
        d,
        ...scores.map((s, j) => (s[i] === Math.max(...s) ? <b key={j} style={{ color: "var(--accent)" }}>{s[i].toFixed(2)}</b> : s[i].toFixed(2))),
      ])} />
      <P t="The best score of each column is in colour. BM25 puts the Paris sentence first, only because it shares the words *where* and *is*. Embeddings match by meaning, so the sentence about Cuddly wins." />
      <P t="**Hybrid** search mixes both, to keep the exact names that keywords catch and the meaning that embeddings catch. Here each list of scores is first divided by its largest value, and then the two are averaged." last />
    </Card>
  );
}

function Hyde() {
  return (
    <Stack>
      <Chip tone="b">question: “Where is Cuddly?”</Chip>
      <div className="small muted">↓ an LLM writes a guess</div>
      <Chip tone="a">fake document: “Cuddly is in…”</Chip>
      <div className="small muted">↓ embed the guess, not the question</div>
      <Chip tone="c">find real chunks close to it</Chip>
    </Stack>
  );
}

export function Search02() {
  return (
    <>
      <Card>
        <P t="Retrieval runs in two steps. **Step 1, candidate retrieval**: quickly pull out everything that might be relevant (aim for high *recall*). **Step 2, ranking**: order those candidates carefully. This lesson is about step 1." last />
      </Card>
      <Card title={{ en: "Semantic search: encode each side on its own" }}>
        <Flow><Chip tone="b">query</Chip><span>→</span><Chip>encoder</Chip><span>→</span><Chip tone="b">vector</Chip></Flow>
        <Flow><Chip tone="a">chunk</Chip><span>→</span><Chip>encoder</Chip><span>→</span><Chip tone="a">vector</Chip></Flow>
        <P t="This is a **bi-encoder**: question and chunk never see each other, and often one shared encoder handles both. Chunk vectors are computed once and stored. At question time we only encode the query and compare:" />
        <Tex block>{"\\text{similarity}=\\frac{q\\cdot c}{\\lVert q\\rVert\\,\\lVert c\\rVert}"}</Tex>
        <Small t="A high score means “about the same thing”, not “agrees with”. “The bear is new” and “the bear is not new” can score almost the same." />
      </Card>
      <Card title={{ en: "Keyword search: BM25" }}>
        <P t="**BM25** gives points for every query word found in a chunk. Rare words are worth more, and long chunks are slightly penalised." />
        <Tex block>{"\\text{score}=\\sum_{w\\in q}\\text{IDF}(w)\\,\\frac{f_w\\,(k_1+1)}{f_w+k_1\\left(1-b+b\\,\\frac{|d|}{\\text{avgdl}}\\right)}"}</Tex>
        <Small t="$f_w$: times the word appears in the chunk $d$. $\text{IDF}(w)$: larger for rarer words. $\text{avgdl}$: average chunk length. Here $k_1=1.2$, $b=0.75$." />
      </Card>
      <Search />
      <Card title={{ en: "Problem: a question does not look like an answer" }}>
        <P t="A short question and a long document are written very differently, so their embeddings may not be close. **HyDE** (Hypothetical Document Embeddings) closes that gap: ask an LLM to write an imaginary answer, then search with the embedding of that answer. Its facts may be wrong; what counts is that its **style** is that of a document." />
        <Hyde />
      </Card>
      <Card title={{ en: "Problem: a chunk alone loses its context" }}>
        <Flow><Chip>whole document + one chunk</Chip><span>→</span><Chip>LLM</Chip><span>→</span><Chip tone="b">short context</Chip></Flow>
        <Flow><Chip tone="b">short context</Chip><Chip tone="a">chunk</Chip><span>→ embed and index together</span></Flow>
        <P t="This is **contextual retrieval**. It calls a model once per chunk, but the whole document is the same for all its chunks, so the provider can reuse its work on that shared text (**prompt caching**), which makes it cheap." last />
      </Card>
    </>
  );
}
