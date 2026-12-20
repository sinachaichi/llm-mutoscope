import { useState } from "react";
import { Card } from "../../components/ui";
import { causalMask, fullMask } from "../../lib/llm";
import { MaskGrid, P, Pill, Small } from "./kit";

const W = ["A", "cute", "teddy", "bear", "is", "reading"];
const TGT = ["BOS", "Un", "ours", "mignon", "lit"];

function Families() {
  const [k, setK] = useState<"enc" | "dec" | "both">("enc");
  const info = {
    enc: { head: "Encoder only", flow: "text in, one meaningful vector per token out", ex: "BERT (2018)", use: "Understand a text, then predict something about it: a label for the whole text, or a label per token." },
    dec: { head: "Decoder only", flow: "text in, the next token out, repeated", ex: "GPT, and today's chat models", use: "Generate text. Every task is phrased as text to continue." },
    both: { head: "Encoder and decoder", flow: "source in, target out", ex: "the original Transformer", use: "Turn one text into another, for example a translation." },
  }[k];
  return (
    <Card title={{ en: "Try it: three ways to use the Transformer" }} note={{ en: "A filled square means the token on the row may read the token on the column. This is the same attention you know, with a different mask." }}>
      <div className="row" style={{ gap: 8, marginBottom: 10 }}>
        <Pill on={k === "enc"} onClick={() => setK("enc")}>encoder only</Pill>
        <Pill on={k === "dec"} onClick={() => setK("dec")}>decoder only</Pill>
        <Pill on={k === "both"} onClick={() => setK("both")}>encoder + decoder</Pill>
      </div>
      <div className="row" style={{ alignItems: "flex-start", gap: 24 }}>
        {k === "enc" && <div><div className="small muted">self-attention in the encoder: everyone reads everyone</div><MaskGrid m={fullMask(6)} labels={W} cell={24} /></div>}
        {k === "dec" && <div><div className="small muted">causal self-attention: each token reads itself and the tokens before it</div><MaskGrid m={causalMask(6)} labels={W} cell={24} /></div>}
        {k === "both" && (
          <>
            <div><div className="small muted">encoder self-attention (source)</div><MaskGrid m={fullMask(6)} labels={W} cell={20} /></div>
            <div><div className="small muted">decoder self-attention (target)</div><MaskGrid m={causalMask(5)} labels={TGT} cell={20} /></div>
            <div><div className="small muted">cross-attention: target reads source</div><MaskGrid m={Array.from({ length: 5 }, () => new Array(6).fill(true))} labels={TGT} cell={20} /></div>
          </>
        )}
      </div>
      <div style={{ marginTop: 12 }}>
        <b>{info.head}.</b> <span className="muted">{info.flow}.</span>
        <div className="small" style={{ marginTop: 4 }}>{info.use} Example: {info.ex}.</div>
      </div>
    </Card>
  );
}

function WhatItSees() {
  const [i, setI] = useState(3);
  return (
    <Card title={{ en: "Try it: what each model can use to guess a word" }} note={{ en: "Click the word to guess. A bidirectional model reads both sides; a causal one has only what came before." }}>
      <div className="chips" dir="ltr" style={{ marginBottom: 12 }}>
        {W.map((w, j) => <button key={j} className={"chip" + (j === i ? " new" : "")} style={{ cursor: "pointer" }} onClick={() => setI(j)}>{w}</button>)}
      </div>
      <div className="small muted" dir="ltr">Encoder (masked language modelling): the word is hidden, everything else is visible</div>
      <div className="chips" dir="ltr" style={{ margin: "4px 0 12px" }}>
        {W.map((w, j) => j === i
          ? <span key={j} className="chip" style={{ borderColor: "var(--bad)", background: "color-mix(in srgb, var(--bad) 14%, transparent)" }}>[MASK]</span>
          : <span key={j} className="chip new">{w}</span>)}
      </div>
      <div className="small muted" dir="ltr">Decoder (next-token prediction): only the words before it</div>
      <div className="chips" dir="ltr" style={{ margin: "4px 0 6px" }}>
        {W.map((w, j) => j < i ? <span key={j} className="chip new">{w}</span> : j === i
          ? <span key={j} className="chip" style={{ borderColor: "var(--bad)", background: "color-mix(in srgb, var(--bad) 14%, transparent)" }}>?</span>
          : <span key={j} className="chip" style={{ opacity: 0.3, borderStyle: "dashed" }}>{w}</span>)}
      </div>
      <Small t={`Visible to the encoder: **${W.length - 1}** words. Visible to the decoder: **${i}** word${i === 1 ? "" : "s"}.`} />
    </Card>
  );
}

function PreTrain() {
  const [s, setS] = useState(0);
  const pairs = [
    { a: "Oh, my teddy bear is so cute.", b: "I take it everywhere with me.", y: "follows" },
    { a: "Oh, my teddy bear is so cute.", b: "The stock market closed higher today.", y: "does not follow" },
  ];
  return (
    <Card title={{ en: "Two training games for an encoder" }}>
      <P t="An encoder cannot be trained on translation pairs alone, so BERT is first trained on plain text with two *proxy tasks*: games whose answers are already in the text, whose only purpose is to force the model to learn how language is put together. Nobody needs the answers; the point is what the model has to learn to give them." />
      <div className="small muted" dir="ltr" style={{ marginTop: 10 }}>1. Masked language modelling: hide some words, predict them</div>
      <div className="chips" dir="ltr" style={{ margin: "4px 0 6px" }}>
        {["[CLS]", "A", "[MASK]", "teddy", "bear", "is", "[MASK]", "."].map((x, j) => <span key={j} className={"chip" + (x === "[MASK]" ? "" : " new")} style={x === "[MASK]" ? { borderColor: "var(--bad)" } : undefined}>{x}</span>)}
      </div>
      <div className="small muted" dir="ltr">target: cute (position 3), reading (position 7)</div>
      <div className="small muted" dir="ltr" style={{ marginTop: 14 }}>2. Next sentence prediction: do these two sentences follow each other?</div>
      <div className="row" style={{ gap: 8, margin: "6px 0" }}>
        <Pill on={s === 0} onClick={() => setS(0)}>pair 1</Pill>
        <Pill on={s === 1} onClick={() => setS(1)}>pair 2</Pill>
      </div>
      <div className="chips" dir="ltr">
        <span className="chip new">[CLS]</span><span className="chip">{pairs[s].a}</span><span className="chip new">[SEP]</span><span className="chip">{pairs[s].b}</span>
      </div>
      <div className="small" dir="ltr" style={{ marginTop: 6 }}>answer read from the <b>[CLS]</b> vector: the second sentence <b>{pairs[s].y}</b>.</div>
    </Card>
  );
}

function Adapt() {
  const [t, setT] = useState<"sent" | "tag" | "prompt">("sent");
  const toks = ["[CLS]", "What", "a", "cute", "bear", "!"];
  const used = t === "sent" ? [0] : t === "tag" ? [1, 2, 3, 4, 5] : [];
  return (
    <Card title={{ en: "Try it: the same model, three jobs" }}>
      <div className="row" style={{ gap: 8, marginBottom: 10 }}>
        <Pill on={t === "sent"} onClick={() => setT("sent")}>encoder: sentiment of the text</Pill>
        <Pill on={t === "tag"} onClick={() => setT("tag")}>encoder: a label per word</Pill>
        <Pill on={t === "prompt"} onClick={() => setT("prompt")}>decoder: ask in words</Pill>
      </div>
      {t !== "prompt" ? (
        <>
          <div className="chips" dir="ltr" style={{ marginBottom: 6 }}>
            {toks.map((x, j) => <span key={j} className={"chip" + (used.includes(j) ? " new" : "")}>{x}</span>)}
          </div>
          <div className="small muted" dir="ltr">each token has one output vector after the encoder; highlighted ones feed the small classifier head</div>
          <div className="small" dir="ltr" style={{ marginTop: 8 }}>
            {t === "sent" ? <>[CLS] vector → <b>positive</b> / negative (one label for the whole text)</> : <>each word vector → <b>exclamation</b>? <b>adjective</b>? <b>noun</b>? (one label per word)</>}
          </div>
        </>
      ) : (
        <>
          <div className="chips" dir="ltr"><span className="chip">Is this sentence positive or negative?</span><span className="chip">What a cute bear!</span><span className="chip new">→ positive</span></div>
          <div className="small muted" dir="ltr" style={{ marginTop: 6 }}>no classifier head: the answer is just more text, generated token by token</div>
        </>
      )}
      <div style={{ overflowX: "auto", marginTop: 14 }}>
        <table className="mat" style={{ width: "100%" }}>
          <thead><tr><th /><th>Encoder only</th><th>Decoder only</th></tr></thead>
          <tbody>
            <tr><th style={{ textAlign: "start" }}>Strength</th><td style={{ textAlign: "start" }}>Strong understanding; reads both directions; a small amount of labelled data is enough</td><td style={{ textAlign: "start" }}>One model for every task, no fine-tuning needed (it can still help)</td></tr>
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
        <P t="Both paradigms were tried at scale. The encoder-decoder design has to treat the input specially, which is natural for translation and awkward for open-ended generation, where it is not clear what the input should even be. The decoder-only design treats everything the same: a text to continue. It is simpler, it can express any task as text to text, and it is the one that stayed. The rest of this session is about it." last />
      </Card>
    </>
  );
}
