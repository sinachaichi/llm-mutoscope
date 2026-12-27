import { useState } from "react";
import { Card, Rich, Tex } from "../../components/ui";
import { Chip, Flow, Stack } from "../rl/parts";
import { bitsPerByte, crossEntropy } from "../../lib/train";
import { P, Range, Small } from "../llms/kit";

/* ---------- two-step paradigm ---------- */
const TASKS = ["spam detection", "sentiment", "translation"];
function Paradigm() {
  return (
    <Card title={{ en: "Pretrain once, then tune" }}>
      <P t="**The old way:** for each task, collect data and train a model from scratch. Nothing learned about language in one model helps the next." />
      <Flow>{TASKS.map((t) => <Chip key={t}>data: {t} → its own model</Chip>)}</Flow>
      <P t="**Today:** first **pretrain** one large model on a huge amount of text and code, only to learn the patterns of language. Then **tune** it for each use. This is *transfer learning*, and the rest of this session is about these two stages." />
      <Stack>
        <Flow><Chip>very large corpus</Chip><span>→</span><Chip tone="a">1. pretrained model</Chip></Flow>
        <div className="small muted">↓</div>
        <Flow>{TASKS.map((t) => <Chip key={t} tone="b">2. tune: {t}</Chip>)}</Flow>
      </Stack>
    </Card>
  );
}

/* ---------- teacher forcing ---------- */
const TOKENS = ["[BOS]", "A", "teddy", "bear", "is", "reading"];
const TARGETS = ["A", "teddy", "bear", "is", "reading", "poetry"];
const PROBS = [0.12, 0.04, 0.71, 0.33, 0.09, 0.06];

function Teacher() {
  const [t, setT] = useState(2);
  const loss = crossEntropy(PROBS);
  return (
    <Card title={{ en: "Try it: one sentence, six training examples" }} note={{ en: "The probabilities given to the correct tokens are made up (illustrative). The loss is computed from them exactly." }}>
      <P t="The model reads the text and, at **every** position, tries to predict the next token. Thanks to the causal mask, position $t$ sees only the tokens up to itself, so all positions can be trained **at once**, in one pass. The input of each step is always the true text, not what the model would have written: this is called **teacher forcing**." />
      <div dir="ltr" style={{ overflowX: "auto" }}>
        <table className="mat" style={{ width: "100%" }}>
          <tbody>
            <tr><th style={{ textAlign: "start" }}>input</th>{TOKENS.map((w, k) => <td key={k} style={{ background: k <= t ? "color-mix(in srgb, var(--accent2) 30%, transparent)" : undefined, opacity: k <= t ? 1 : 0.35 }}>{w}</td>)}</tr>
            <tr><th style={{ textAlign: "start" }}>target</th>{TARGETS.map((w, k) => <td key={k} style={{ background: k === t ? "color-mix(in srgb, var(--accent) 45%, transparent)" : undefined, opacity: k === t ? 1 : 0.35 }}>{w}</td>)}</tr>
            <tr><th style={{ textAlign: "start" }}><Rich text="$p$(target)" /></th>{PROBS.map((p, k) => <td key={k} style={{ opacity: k === t ? 1 : 0.6 }}>{p.toFixed(2)}</td>)}</tr>
            <tr><th style={{ textAlign: "start" }}><Rich text="$-\ln p$" /></th>{PROBS.map((p, k) => <td key={k} style={{ fontWeight: k === t ? 700 : 400 }}>{(-Math.log(p)).toFixed(2)}</td>)}</tr>
          </tbody>
        </table>
      </div>
      <Range label="position $t$" value={t} min={0} max={5} onChange={setT} />
      <Tex block>{`\\mathcal{L}_{\\text{CE}}=-\\frac1T\\sum_{t=1}^{T}\\log p_\\theta\\big(x_t\\mid x_{<t}\\big)=${loss.toFixed(2)}`}</Tex>
      <Small t="Why this formula: we want the parameters $\theta$ under which the training text is most probable. That probability is a product over positions; taking the logarithm turns it into a sum, the minus sign turns maximising into minimising, and dividing by $T$ keeps long and short texts comparable." />
    </Card>
  );
}

/* ---------- bits per byte ---------- */
const TEXT = "A teddy bear is reading Persian poetry.";
const BYTES = new TextEncoder().encode(TEXT).length;
const TOTAL_NATS = 30;
function Bpb() {
  return (
    <Card title={{ en: "Comparing models with different tokenizers" }} note={{ en: "Two models give the whole sentence the same total probability (illustrative) and only cut it differently." }}>
      <P t="Cross-entropy is an average **per token**, so it depends on the tokenizer: the same sentence cut into more pieces gives a smaller number for each piece, without the model being any better. **Bits per byte** divides by the number of bytes $B$ of the raw text instead, which no tokenizer can change:" />
      <Tex block>{"\\text{BPB}=\\mathcal{L}_{\\text{CE}}\\times\\frac{1}{\\ln 2}\\times\\frac{T}{B}"}</Tex>
      <table className="mat" dir="ltr" style={{ width: "100%" }}>
        <thead><tr><th>tokens <Tex>T</Tex></th><th>cross-entropy per token (nats)</th><th>bits per byte (<Tex>{`B=${BYTES}`}</Tex>)</th></tr></thead>
        <tbody>
          {[9, 15].map((T) => <tr key={T}><td>{T}</td><td>{(TOTAL_NATS / T).toFixed(2)}</td><td><b>{bitsPerByte(TOTAL_NATS / T, T, BYTES).toFixed(2)}</b></td></tr>)}
        </tbody>
      </table>
    </Card>
  );
}

export function Pretraining01() {
  return (
    <>
      <Paradigm />
      <Teacher />
      <Bpb />
    </>
  );
}
