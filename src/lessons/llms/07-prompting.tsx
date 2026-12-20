import { useMemo, useState } from "react";
import { Card, LinePlot, Rich } from "../../components/ui";
import { majorityCorrect } from "../../lib/llm";
import { mulberry32 } from "../../lib/nn";
import { P, Pill, Range, Small } from "./kit";

/* ---------- the context window ---------- */
function Window() {
  const [len, setLen] = useState(12);
  const words = "The teddy bear is reading a thick book about trains and then falls asleep on the sofa while the rain taps the window".split(" ");
  const cap = 8;
  const shown = words.slice(0, len);
  const kept = shown.slice(Math.max(0, len - cap));
  return (
    <Card title={{ en: "Try it: a window of limited size" }} note={{ en: "A window of 8 words, to make the picture readable. Real windows hold thousands to millions of tokens." }}>
      <P t="A model reads and writes inside a **context window**: the most tokens it can look at in one go, prompt and answer together. Anything beyond the window is not seen." />
      <Range label="tokens so far" value={len} min={1} max={words.length} onChange={setLen} />
      <div className="chips" dir="ltr" style={{ margin: "8px 0" }}>
        {shown.map((w, i) => <span key={i} className="chip" style={{ opacity: i >= len - cap ? 1 : 0.25, textDecoration: i >= len - cap ? undefined : "line-through" }}>{w}</span>)}
      </div>
      <Small t={`Visible to the model: **${kept.length}** tokens. ${len > cap ? `The first ${len - cap} have fallen out of the window, so the model can no longer use them.` : "Everything still fits."}`} />
    </Card>
  );
}

/* ---------- in-context learning ---------- */
const EXAMPLES: [string, string][] = [["great film", "positive"], ["waste of time", "negative"], ["a joy to watch", "positive"], ["dull and slow", "negative"]];
function InContext() {
  const [shots, setShots] = useState<0 | 1 | 4>(1);
  const n = shots;
  const head = "Label the sentiment of the review.";
  return (
    <Card title={{ en: "Try it: teach by showing" }} note={{ en: "Only the prompt changes; the model's weights stay exactly the same." }}>
      <P t="A trained model can be steered purely by what is written in its prompt. A task can be described (the **instruction**), shown (**examples**), or both. Giving none is *zero-shot*, one is *one-shot*, several is *few-shot*." />
      <div className="row" style={{ gap: 8, marginBottom: 8 }}>
        <Pill on={shots === 0} onClick={() => setShots(0)}>zero-shot</Pill>
        <Pill on={shots === 1} onClick={() => setShots(1)}>one-shot</Pill>
        <Pill on={shots === 4} onClick={() => setShots(4)}>few-shot</Pill>
      </div>
      <div dir="ltr" style={{ fontFamily: "ui-monospace, monospace", fontSize: ".85rem", background: "var(--panel)", border: "1px solid var(--line)", borderRadius: 8, padding: 10, lineHeight: 1.7 }}>
        <div>{head}</div>
        {EXAMPLES.slice(0, n).map(([a, b], i) => <div key={i} style={{ color: "var(--accent2)" }}>Review: {a} → {b}</div>)}
        <div>Review: not bad at all →<span style={{ color: "var(--accent)" }}> ?</span></div>
      </div>
      <Small t="Examples show the format of the answer and the kind of judgement wanted. They also cost context: every example is tokens the window must hold." />
    </Card>
  );
}

/* ---------- chain of thought ---------- */
function Chain() {
  const [cot, setCot] = useState(false);
  return (
    <Card title={{ en: "Try it: let the model write its reasoning" }} note={{ en: "A worked example (illustrative wording; the arithmetic is exact)." }}>
      <P t="A model produces one token at a time, and each token takes the same amount of computation. A hard question answered in a single token has to be solved in one pass. If the model first writes the intermediate steps, those steps become part of its input for later tokens, and the answer can build on them. This is **chain of thought**." />
      <div className="row" style={{ gap: 8, marginBottom: 8 }}>
        <Pill on={!cot} onClick={() => setCot(false)}>answer directly</Pill>
        <Pill on={cot} onClick={() => setCot(true)}>think step by step</Pill>
      </div>
      <div dir="ltr" style={{ background: "var(--panel)", border: "1px solid var(--line)", borderRadius: 8, padding: 10, lineHeight: 1.7 }}>
        <div><b>Question:</b> A shop has 23 apples, sells 9, then receives 2 boxes of 6. How many now?</div>
        {cot ? (
          <div style={{ color: "var(--accent2)" }}>23 − 9 = 14. Two boxes of 6 is 12. 14 + 12 = <b>26</b>.</div>
        ) : (
          <div style={{ color: "var(--accent2)" }}>Answer: <b>?</b> (all the work must happen before this single token)</div>
        )}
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
    <Card title={{ en: "Try it: ask several times, take the majority" }} note={{ en: "Assumes the answers are independent, which real samples from one model are not fully; the gain is therefore an upper estimate." }}>
      <P t="Sampling gives a different chain each time, and some end wrongly. If the same question is answered $k$ times and the most common final answer is taken, a model that is right more often than wrong becomes right much more often: this is **self-consistency**." />
      <div className="row">
        <Range label="chance one sample is right $p$" value={p} min={0.3} max={0.9} step={0.05} onChange={setP} />
        <button className="pill" onClick={() => setSeed(seed + 1)}>sample {k} answers</button>
      </div>
      <div className="chips" dir="ltr" style={{ margin: "8px 0" }}>
        {run.map((ok, i) => <span key={i} className="chip" style={{ background: ok ? "color-mix(in srgb, var(--accent2) 35%, transparent)" : "color-mix(in srgb, var(--accent) 30%, transparent)" }}>{ok ? "right" : "wrong"}</span>)}
      </div>
      <p style={{ margin: "0 0 8px" }}><Rich text={`${votes} of ${k} right, so the majority is **${votes * 2 > k ? "right" : "wrong"}**.`} /></p>
      <div className="small muted" dir="ltr"><Rich text="chance the majority is right, against the number of samples $k$ (1, 3, 5, …, 41)" /></div>
      <LinePlot series={curve} yMin={0} yMax={1} width={520} height={140} xLabel="samples (every second step)" />
      <Small t={`With $p=${p.toFixed(2)}$: ${ks.slice(0, 5).map((x) => `$k=${x}$: ${(majorityCorrect(p, x) * 100).toFixed(0)}%`).join(", ")}. If $p<0.5$ more samples make things worse, because the majority then agrees on the wrong answer.`} />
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
