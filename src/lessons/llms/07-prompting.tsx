import { useMemo, useState } from "react";
import { Card, LinePlot, Rich } from "../../components/ui";
import { majorityCorrect } from "../../lib/llm";
import { mulberry32 } from "../../lib/nn";
import { P, Range, Small } from "./kit";

/* ---------- the context window ---------- */
function Window() {
  const words = "The teddy bear is reading a thick book about trains and then falls asleep on the sofa while the rain taps the window".split(" ");
  const cap = 8, out = words.length - cap;
  return (
    <Card title={{ en: "A window of limited size" }} note={{ en: "A window of 8 words, to make the picture readable. Real windows hold thousands to millions of tokens." }}>
      <P t="A model reads and writes inside a **context window**: the most tokens it can look at in one go, prompt and answer together. Anything beyond the window is not seen." />
      <div className="chips" dir="ltr" style={{ margin: "8px 0" }}>
        {words.map((w, i) => <span key={i} className="chip" style={i >= out ? undefined : { opacity: 0.3, textDecoration: "line-through" }}>{w}</span>)}
      </div>
      <Small t={`Visible to the model: the last **${cap}** tokens. The first ${out} have fallen out of the window, so the model can no longer use them.`} />
    </Card>
  );
}

/* ---------- in-context learning ---------- */
const EXAMPLES: [string, string][] = [["great film", "positive"], ["waste of time", "negative"], ["a joy to watch", "positive"], ["dull and slow", "negative"]];
function InContext() {
  const prompt = (name: string, n: number) => (
    <div style={{ flex: "1 1 260px" }}>
      <b className="small">{name}</b>
      <div dir="ltr" style={{ fontFamily: "ui-monospace, monospace", fontSize: ".8rem", background: "var(--panel)", border: "1px solid var(--line)", borderRadius: 8, padding: 10, lineHeight: 1.7 }}>
        <div>Label the sentiment of the review.</div>
        {EXAMPLES.slice(0, n).map(([a, b], i) => <div key={i} style={{ color: "var(--accent2)" }}>Review: {a} → {b}</div>)}
        <div>Review: not bad at all →<span style={{ color: "var(--accent)" }}> ?</span></div>
      </div>
    </div>
  );
  return (
    <Card title={{ en: "Teach by showing" }} note={{ en: "Only the prompt changes; the model's weights stay exactly the same." }}>
      <P t="A trained model can be steered purely by what is written in its prompt. A task can be described (the **instruction**), shown (**examples**), or both. Giving none is *zero-shot*, one is *one-shot*, several is *few-shot*." />
      <div className="row" style={{ alignItems: "flex-start" }}>
        {prompt("zero-shot", 0)}
        {prompt("one-shot", 1)}
        {prompt("few-shot", 4)}
      </div>
      <Small t="Examples show the format of the answer and the kind of judgement wanted. They also cost context: every example is tokens the window must hold." />
    </Card>
  );
}

/* ---------- chain of thought ---------- */
function Chain() {
  const box = (name: string, answer: React.ReactNode) => (
    <div style={{ flex: "1 1 240px", background: "var(--panel)", border: "1px solid var(--line)", borderRadius: 8, padding: 10, lineHeight: 1.7 }} dir="ltr">
      <b className="small">{name}</b>
      <div style={{ color: "var(--accent2)" }}>{answer}</div>
    </div>
  );
  return (
    <Card title={{ en: "Let the model write its reasoning" }} note={{ en: "A worked example (illustrative wording; the arithmetic is exact)." }}>
      <P t="A model produces one token at a time, and each token takes the same amount of computation. A hard question answered in a single token has to be solved in one pass. If the model first writes the intermediate steps, those steps become part of its input for later tokens, and the answer can build on them. This is **chain of thought**." />
      <p><b>Question:</b> A shop has 23 apples, sells 9, then receives 2 boxes of 6. How many now?</p>
      <div className="row" style={{ alignItems: "stretch" }}>
        {box("answer directly", <>Answer: <b>?</b> (all the work must happen before this single token)</>)}
        {box("think step by step", <>23 − 9 = 14. Two boxes of 6 is 12. 14 + 12 = <b>26</b>.</>)}
      </div>
      <Small t="Training can reward such reasoning directly, which is the topic of a later session." />
    </Card>
  );
}

/* ---------- self-consistency ---------- */
function Consistency() {
  const [p, setP] = useState(0.6);
  const [seed, setSeed] = useState(1);
  const ks = [1, 3, 5, 7, 9, 11, 15, 21];
  const curve = useMemo(() => [Array.from({ length: 21 }, (_, i) => majorityCorrect(p, 2 * i + 1))], [p]);
  const k = 9;
  const run = useMemo(() => { const r = mulberry32(seed * 31); return Array.from({ length: k }, () => r() < p); }, [seed, p]);
  const votes = run.filter(Boolean).length;
  return (
    <Card title={{ en: "Try it: ask several times, take the majority" }} note={{ en: "Assumes that samples are independent and that every wrong sample gives the same wrong answer. Real samples are not fully independent, which lowers the gain; real wrong answers often differ, which raises it." }}>
      <P t="Sampling gives a different chain each time, and some end wrongly. If the same question is answered $k$ times and the most common final answer is taken, a model that is right more often than wrong becomes right much more often: this is **self-consistency**." />
      <div className="row">
        <Range label="chance one sample is right $p$" value={p} min={0.3} max={0.9} step={0.05} onChange={setP} />
        <button className="pill" onClick={() => setSeed(seed + 1)}>sample {k} answers</button>
      </div>
      <div className="chips" dir="ltr" style={{ margin: "8px 0" }}>
        {run.map((ok, i) => <span key={i} className="chip" style={{ background: ok ? "color-mix(in srgb, var(--accent) 35%, transparent)" : "color-mix(in srgb, var(--accent2) 30%, transparent)" }}>{ok ? "right" : "wrong"}</span>)}
      </div>
      <p style={{ margin: "0 0 8px" }}><Rich text={`${votes} of ${k} right, so the majority is **${votes * 2 > k ? "right" : "wrong"}**.`} /></p>
      <div className="small muted" dir="ltr"><Rich text="chance the majority is right, against the number of samples $k$ (1, 3, 5, …, 41)" /></div>
      <LinePlot series={curve} yMin={0} yMax={1} width={520} height={140} xLabel="number of samples k (odd numbers, 1 to 41)" />
      <Small t={`With $p=${p.toFixed(2)}$: ${ks.slice(0, 5).map((x) => `$k=${x}$: ${(majorityCorrect(p, x) * 100).toFixed(0)}%`).join(", ")}. Here, if $p<0.5$, more samples make things worse, because all wrong samples vote for one answer. When wrong answers differ, the right one can win with less than half: 40% right against six different wrong answers at 10% each.`} />
    </Card>
  );
}

export function Prompting07() {
  return (
    <>
      <Card>
        <P t="Once a model is trained, the way to use it is the prompt. This lesson covers what the model can see, how to steer it with text alone, and how to get more reliable answers by spending more tokens." last />
      </Card>
      <Window />
      <InContext />
      <Chain />
      <Consistency />
    </>
  );
}
