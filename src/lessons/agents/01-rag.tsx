import { useState } from "react";
import { Card, l, Walkthrough } from "../../components/ui";
import { chunk } from "../../lib/agents";
import { P, Range, Small } from "../llms/kit";
import { Chip, Flow, Stack, Table } from "../rl/parts";

function Pipeline({ i }: { i: number }) {
  return (
    <Stack>
      <Flow>
        <Chip tone="b">question: “Where is Cuddly?”</Chip>
        <span>→</span>
        <Chip tone={i === 1 ? "a" : undefined} dim={i < 1}>knowledge base</Chip>
      </Flow>
      <div className="small muted">↓</div>
      <Flow>
        <Chip tone="c" dim={i < 1}>found: “Cuddly spends most days surrounded by books.”</Chip>
      </Flow>
      <div className="small muted">↓</div>
      <Flow>
        <Chip tone={i === 2 ? "a" : undefined} dim={i < 2}>prompt = found text + question</Chip>
      </Flow>
      <div className="small muted">↓</div>
      <Flow>
        <Chip dim={i < 3}>LLM</Chip>
        <span style={{ opacity: i < 3 ? 0.3 : 1 }}>→</span>
        <Chip tone="c" dim={i < 3}>“Cuddly is surrounded by books.”</Chip>
      </Flow>
    </Stack>
  );
}

const DOC = "Cuddly is a small brown teddy bear who lives on the second floor of the house and spends most days surrounded by books reading poems until the sun goes down".split(" ");
const TONE = ["a", "b", "c"] as const;

function Chunks() {
  const [size, setSize] = useState(10);
  const [ov, setOv] = useState(3);
  const o = Math.min(ov, size - 1);
  const parts = chunk(DOC, size, o);
  return (
    <Card title={{ en: "Try it: cut a document into chunks" }} note={{ en: "Real systems count tokens, not words, and use chunks of a few hundred. A third setting, not shown here, is the length of the list of numbers that stands for each chunk: more numbers can hold more detail but cost more to store and compare." }}>
      <div className="row">
        <Range label="chunk size (words)" value={size} min={6} max={16} onChange={setSize} />
        <Range label="overlap (words)" value={o} min={0} max={5} onChange={setOv} />
      </div>
      {parts.map((p, k) => (
        <div key={k} style={{ margin: "8px 0" }}><Chip tone={TONE[k % 3]}><b>{k + 1}.</b> {p.join(" ")}</Chip></div>
      ))}
      <Small t={`${parts.length} chunks. Small chunks are precise but lose the surrounding context. Overlap keeps a sentence that falls on a border readable in at least one chunk, at the price of storing words twice.`} />
    </Card>
  );
}

export function WhyRag01() {
  return (
    <>
      <Card title={{ en: "What a plain LLM cannot do" }}>
        <Table head={["limit", "what it means"]} rows={[
          ["knowledge", "it only knows what was in the training data, up to a cutoff date"],
          ["actions", "it can write text, but it cannot order a teddy bear"],
          ["context size", "the context window is large but not endless"],
          ["distraction", "useless text in the prompt makes answers worse"],
          ["price", "you pay for every input and output token"],
        ]} />
        <P t="Asked about something it never learned, a model may still answer, confidently and wrongly (a **hallucination**). Giving it the facts in the prompt helps, but putting **everything** there is not a good answer. We want to put in **only the pieces that matter**. That is **Retrieval-Augmented Generation (RAG)**." last />
      </Card>
      <Walkthrough
        steps={[
          { text: l("A question arrives. The model alone would not know where Cuddly is.") },
          { text: l("**Retrieve**: search a knowledge base for text that looks relevant.") },
          { text: l("**Augment**: put the found text into the prompt, next to the question.") },
          { text: l("**Generate**: the model answers from what is now in front of it.") },
        ]}
        render={(i) => <Pipeline i={i} />}
      />
      <Card title={{ en: "Before any search: build the knowledge base" }}>
        <Flow>
          <Chip>1. collect documents</Chip><span>→</span><Chip tone="a">2. divide into chunks</Chip><span>→</span><Chip tone="b">3. embed each chunk</Chip>
        </Flow>
        <P t="An **embedding** is a list of numbers for a chunk, made by a model trained for this job. Texts with similar meaning get lists that point in similar directions." last />
      </Card>
      <Chunks />
    </>
  );
}
