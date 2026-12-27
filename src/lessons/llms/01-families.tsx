import { Card } from "../../components/ui";
import { causalMask, fullMask } from "../../lib/llm";
import { MaskGrid, P } from "./kit";

const W = ["A", "cute", "teddy", "bear", "is", "reading"];
const TGT = ["BOS", "Un", "ours", "mignon", "lit"];

function Families() {
  const families = [
    { head: "Encoder only", flow: "text in, one meaningful vector per token out", use: "Understand a text, then predict something about it: a label for the whole text, or a label per token. Example: BERT (2018).", masks: [["self-attention: everyone reads everyone", fullMask(6), W]] as const },
    { head: "Decoder only", flow: "text in, the next token out, repeated", use: "Generate text. Every task is phrased as text to continue. Example: GPT, and today's chat models.", masks: [["causal self-attention: each token reads itself and the tokens before it", causalMask(6), W]] as const },
    { head: "Encoder and decoder", flow: "source in, target out", use: "Turn one text into another, for example a translation. Example: the original Transformer.", masks: [["encoder self-attention (source)", fullMask(6), W], ["decoder self-attention (target)", causalMask(5), TGT], ["cross-attention: target reads source", Array.from({ length: 5 }, () => new Array(6).fill(true)), TGT]] as const },
  ];
  return (
    <Card title={{ en: "Three ways to use the Transformer" }} note={{ en: "A filled square means the token on the row may read the token on the column. This is the same attention you know, with a different mask." }}>
      {families.map((f) => (
        <div key={f.head} style={{ marginBottom: 18 }}>
          <b>{f.head}.</b> <span className="muted">{f.flow}.</span>
          <div className="small" style={{ margin: "4px 0 8px" }}>{f.use}</div>
          <div className="row" style={{ alignItems: "flex-start", gap: 24 }}>
            {f.masks.map(([name, m, labels]) => <div key={name}><div className="small muted">{name}</div><MaskGrid m={m} labels={[...labels]} cell={26} /></div>)}
          </div>
        </div>
      ))}
    </Card>
  );
}

function WhatItSees() {
  const i = 3; // the word to guess
  const hidden = { borderColor: "var(--bad)", background: "color-mix(in srgb, var(--bad) 14%, transparent)" };
  return (
    <Card title={{ en: "What each model can use to guess a word" }} note={{ en: "The word to guess is \"bear\". A bidirectional model reads both sides; a causal one has only what came before." }}>
      <div className="small muted" dir="ltr">Encoder (masked language modelling): the word is hidden, everything else is visible</div>
      <div className="chips" dir="ltr" style={{ margin: "4px 0 12px" }}>
        {W.map((w, j) => (j === i ? <span key={j} className="chip" style={hidden}>[MASK]</span> : <span key={j} className="chip new">{w}</span>))}
      </div>
      <div className="small muted" dir="ltr">Decoder (next-token prediction): only the words before it</div>
      <div className="chips" dir="ltr" style={{ margin: "4px 0 6px" }}>
        {W.map((w, j) => j < i ? <span key={j} className="chip new">{w}</span> : j === i
          ? <span key={j} className="chip" style={hidden}>?</span>
          : <span key={j} className="chip" style={{ opacity: 0.3, borderStyle: "dashed" }}>{w}</span>)}
      </div>
    </Card>
  );
}

function PreTrain() {
  const pairs = [
    { a: "Oh, my teddy bear is so cute.", b: "I take it everywhere with me.", y: "follows" },
    { a: "Oh, my teddy bear is so cute.", b: "The stock market closed higher today.", y: "does not follow" },
  ];
  return (
    <Card title={{ en: "Two training games for an encoder" }}>
      <P t="Labelled examples, such as translation pairs or rated reviews, are expensive and scarce, while plain text is plentiful. So BERT is first trained on plain text with two *proxy tasks*: games whose answers are already in the text, whose only purpose is to force the model to learn how language is put together. Nobody needs the answers; the point is what the model has to learn to give them." />
      <div className="small muted" dir="ltr" style={{ marginTop: 10 }}>1. Masked language modelling: hide some words, predict them</div>
      <div className="chips" dir="ltr" style={{ margin: "4px 0 6px" }}>
        {["[CLS]", "A", "[MASK]", "teddy", "bear", "is", "[MASK]", "."].map((x, j) => <span key={j} className={"chip" + (x === "[MASK]" ? "" : " new")} style={x === "[MASK]" ? { borderColor: "var(--bad)" } : undefined}>{x}</span>)}
      </div>
      <div className="small muted" dir="ltr">target: cute (position 3), reading (position 7)</div>
      <div className="small muted" dir="ltr" style={{ marginTop: 14 }}>2. Next sentence prediction: do these two sentences follow each other? The answer is read from the <b>[CLS]</b> vector.</div>
      {pairs.map((p) => (
        <div key={p.b} style={{ marginTop: 8 }}>
          <div className="chips" dir="ltr">
            <span className="chip new">[CLS]</span><span className="chip">{p.a}</span><span className="chip new">[SEP]</span><span className="chip">{p.b}</span>
          </div>
          <div className="small" dir="ltr" style={{ marginTop: 2 }}>→ the second sentence <b>{p.y}</b></div>
        </div>
      ))}
    </Card>
  );
}

function Adapt() {
  const toks = ["[CLS]", "What", "a", "cute", "bear", "!"];
  const job = (title: string, used: number[], result: React.ReactNode) => (
    <div style={{ marginBottom: 14 }}>
      <div className="small muted" dir="ltr">{title}</div>
      <div className="chips" dir="ltr" style={{ margin: "4px 0" }}>
        {toks.map((x, j) => <span key={j} className={"chip" + (used.includes(j) ? " new" : "")}>{x}</span>)}
      </div>
      <div className="small" dir="ltr">{result}</div>
    </div>
  );
  return (
    <Card title={{ en: "The same kind of model, three jobs" }}>
      <p className="small muted">An encoder gives one output vector per token; the highlighted ones feed a small classifier head.</p>
      {job("Encoder: sentiment of the text", [0], <>[CLS] vector → <b>positive</b> or negative (one label for the whole text)</>)}
      {job("Encoder: a label per word", [1, 2, 3, 4, 5], <>each word vector → exclamation, adjective, noun, … (one label per word)</>)}
      <div className="small muted" dir="ltr">Decoder: ask in words</div>
      <div className="chips" dir="ltr" style={{ margin: "4px 0" }}><span className="chip">Is this sentence positive or negative?</span><span className="chip">What a cute bear!</span><span className="chip new">→ positive</span></div>
      <div className="small" dir="ltr">No classifier head: the answer is just more text, generated token by token.</div>
      <div style={{ overflowX: "auto", marginTop: 14 }}>
        <table className="mat" style={{ width: "100%" }}>
          <thead><tr><th /><th>Encoder only</th><th>Decoder only</th></tr></thead>
          <tbody>
            <tr><th style={{ textAlign: "start" }}>Strength</th><td style={{ textAlign: "start" }}>Strong understanding; reads both directions; a small amount of labelled data is enough</td><td style={{ textAlign: "start" }}>One model for many tasks with no new output layer; often a prompt is enough (to follow requests well it is still tuned on instructions)</td></tr>
            <tr><th style={{ textAlign: "start" }}>Limitation</th><td style={{ textAlign: "start" }}>A fine-tuning step for every task; no obvious way to generate text</td><td style={{ textAlign: "start" }}>Each token reads only the left</td></tr>
          </tbody>
        </table>
      </div>
    </Card>
  );
}

export function Families01() {
  return (
    <>
      <Card>
        <P t="The Transformer of the previous session was designed for one job, translation, and it has two halves. The **encoder** reads the whole source text and builds a meaningful vector for every token. The **decoder** writes the translation one token at a time, looking at what it has written so far and at the encoder's vectors." />
        <P t="Translation worked so well that people asked the obvious question: can either half be used on its own, for other jobs? Both turned out to work, and they became two families of models. Today one of them dominates." last />
      </Card>
      <Families />
      <WhatItSees />
      <PreTrain />
      <Adapt />
      <Card>
        <P t="Both paradigms were tried at scale. The encoder-decoder design has to treat the input specially, which is natural for translation and awkward for open-ended generation, where it is not clear what the input should even be. The decoder-only design treats everything the same: a text to continue. It is simpler, it can express any task as text to text, and it became the main choice for generating text. Encoder models are still widely used for search, ranking and classification. The rest of this session is about decoder-only models." last />
      </Card>
    </>
  );
}
