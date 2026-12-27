import { useMemo, useState } from "react";
import { Card, Rich, Tex } from "../../components/ui";
import {
  beamSearch, entropy, greedyDecode, jointProb, maskAndRenormalise, sampleIndex, softmaxT, sumInOrder, TOY_LM, topK, topP,
} from "../../lib/llm";
import { softmax } from "../../lib/math";
import { gaussian, mulberry32 } from "../../lib/nn";
import { P, Range, Small } from "./kit";

/* ---------- greedy and beam ---------- */
function GreedyBeam() {
  const [k, setK] = useState(2);
  const g = greedyDecode(TOY_LM);
  const b = beamSearch(TOY_LM, k);
  const show = (t: string[]) => t.filter((x) => x !== "[BOS]").join(" ");
  return (
    <Card title={{ en: "Try it: the best word now, or the best sentence?" }} note={{ en: "A tiny hand-made model where the next-token probabilities depend on the previous token (illustrative). The products are exact." }}>
      <P t="The final layer gives a probability for every token of the vocabulary. The simplest rule, **greedy decoding**, takes the most probable one, again and again. It is fast and deterministic, but the best word now can lead to a poor sentence: what we would like to maximise is the *joint* probability of the whole sequence. **Beam search** gets closer by keeping the $k$ most probable partial sequences at every step instead of one." />
      <Range label="beam width $k$" value={k} min={1} max={4} onChange={setK} />
      <div style={{ overflowX: "auto", marginTop: 8 }}>
        <table className="mat" dir="ltr" style={{ width: "100%" }}>
          <thead><tr><th style={{ textAlign: "start" }}>method</th><th style={{ textAlign: "start" }}>sequence</th><th>joint probability</th></tr></thead>
          <tbody>
            <tr><th style={{ textAlign: "start" }}>greedy</th><td style={{ textAlign: "start" }}>{show(g.tokens)}</td><td>{jointProb(g).toFixed(3)}</td></tr>
            <tr><th style={{ textAlign: "start" }}><Rich text={`beam, $k=${k}$`} /></th><td style={{ textAlign: "start" }}>{show(b.best.tokens)}</td><td><b>{jointProb(b.best).toFixed(3)}</b></td></tr>
          </tbody>
        </table>
      </div>
      <details style={{ marginTop: 8 }}>
        <summary className="small">show the {k} path{k > 1 ? "s" : ""} kept at each step</summary>
        <div dir="ltr" className="small" style={{ marginTop: 6 }}>
          {b.trace.map((hs, i) => (
            <div key={i} style={{ marginBottom: 6 }}><b>step {i}</b>{hs.map((h, j) => <div key={j} className="muted">&nbsp;&nbsp;{show(h.tokens) || "(start)"}{"  "}({jointProb(h).toFixed(3)})</div>)}</div>
          ))}
        </div>
      </details>
      <Small t="Both methods are deterministic: ask twice and the answer is the same. Note also that without correcting for length, a product of probabilities favours shorter sequences, which is why practical beam search adds a length correction." />
    </Card>
  );
}

/* ---------- sampling ---------- */
const WORDS = ["cute", "reading", "sleeping", "big", "soft", "red", "angry", "a", "the", "purple"];
const LOGITS = [3.0, 2.5, 2.0, 1.6, 1.4, 0.5, 0, -0.5, -1, -2];
function Sampling() {
  const [T, setT] = useState(1);
  const [k, setK] = useState(10);
  const [p, setP] = useState(1);
  const [counts, setCounts] = useState<number[]>(new Array(10).fill(0));
  const [seed, setSeed] = useState(1);
  const p0 = softmaxT(LOGITS, 1), pT = softmaxT(LOGITS, T);
  const fin = topP(topK(pT, k), p);
  const draw = (n: number) => {
    const r = mulberry32(seed * 7919);
    const c = counts.slice();
    for (let i = 0; i < n; i++) c[sampleIndex(fin, r())]++;
    setCounts(c); setSeed(seed + 1);
  };
  const total = counts.reduce((a, b) => a + b, 0);
  const row = (label: string, v: number[], color: string) => (
    <div dir="ltr" style={{ margin: "6px 0" }}>
      <div className="small muted"><Rich text={label} /></div>
      <div style={{ display: "flex", gap: 4, alignItems: "flex-end", height: 70 }}>
        {v.map((x, i) => <div key={i} title={`${WORDS[i]} ${x.toFixed(3)}`} style={{ flex: 1, background: color, height: `${Math.max(1, x * 100)}%`, borderRadius: 3, opacity: x === 0 ? 0.15 : 1 }} />)}
      </div>
    </div>
  );
  return (
    <Card title={{ en: "Try it: sampling the next word" }} note={{ en: "Scores for ten candidate words after \"The teddy bear is …\" are made up (illustrative). Everything else is exact." }}>
      <P t="Always taking the top choice makes a chatbot answer the same way every time. The alternative is to **sample**: draw the next token at random according to the probabilities. Two filters keep the unlikely tail out. Top-$k$ keeps the $k$ most probable tokens; top-$p$ keeps the smallest set of tokens whose probabilities add up to $p$. And the **temperature** $T$ reshapes the distribution itself before any of that:" />
      <Tex block>{"\\text{softmax}_T(z)_i=\\dfrac{e^{z_i/T}}{\\sum_j e^{z_j/T}}"}</Tex>
      <div className="row">
        <Range label="temperature $T$" value={T} min={0.1} max={3} step={0.05} onChange={(v) => { setT(v); setCounts(new Array(10).fill(0)); }} />
        <Range label="top-$k$ cutoff $k$" value={k} min={1} max={10} onChange={(v) => { setK(v); setCounts(new Array(10).fill(0)); }} />
        <Range label="top-$p$ threshold $p$" value={p} min={0.1} max={1} step={0.05} onChange={(v) => { setP(v); setCounts(new Array(10).fill(0)); }} />
      </div>
      {row("with $T=1$, no filters", p0, "var(--muted)")}
      {row(`after temperature $T=${T}$`, pT, "var(--accent2)")}
      {row("after top-k and top-p, renormalised: the distribution we sample from", fin, "var(--accent)")}
      <div className="chips" dir="ltr" style={{ margin: "2px 0 8px" }}>{WORDS.map((w, i) => <span key={i} className="chip" style={{ flex: 1, textAlign: "center", padding: "2px 2px", fontSize: ".7rem" }}>{w}</span>)}</div>
      <div className="row" style={{ gap: 8 }}>
        <button className="pill" onClick={() => draw(1)}>draw 1</button>
        <button className="pill" onClick={() => draw(200)}>draw 200</button>
        <button className="pill" onClick={() => setCounts(new Array(10).fill(0))}>clear</button>
        <span className="small muted">entropy of the sampling distribution: {entropy(fin).toFixed(2)} bits (0 means fully deterministic)</span>
      </div>
      {total > 0 && (
        <div dir="ltr" className="small" style={{ marginTop: 8 }}>drawn so far ({total}): {WORDS.map((w, i) => counts[i] ? `${w} ${counts[i]}` : null).filter(Boolean).join(", ")}</div>
      )}
      <Small t="Low temperature: the top word takes almost everything, close to greedy. High temperature: the distribution flattens toward uniform. So determinism is a dial, not a switch." />
    </Card>
  );
}

/* ---------- determinism ---------- */
function Determinism() {
  const data = useMemo(() => { const r = mulberry32(3); return Array.from({ length: 5000 }, () => gaussian(r) * Math.pow(10, Math.floor(r() * 8) - 4)); }, []);
  const fwd = sumInOrder(data), rev = sumInOrder([...data].reverse());
  const pair = (xs: number[]): number => (xs.length === 1 ? xs[0] : pair([...Array.from({ length: Math.floor(xs.length / 2) }, (_, i) => xs[2 * i] + xs[2 * i + 1]), ...(xs.length % 2 ? [xs[xs.length - 1]] : [])]));
  const tree = pair(data);
  return (
    <Card title={{ en: "Why temperature 0 is still not always the same" }} note={{ en: "5000 numbers of very different sizes (seeded random). Same numbers, same sum, three orders of addition." }}>
      <P t="With temperature near 0 the model should be fully deterministic: the weights are fixed and every operation is fixed. In practice, answers can still differ between runs. The reason is not the model but the arithmetic. Computers store numbers with limited precision, so addition is **not associative**: $(a+b)+c$ and $a+(b+c)$ can differ. A serving system batches your request with others, which can change the order in which numbers are added inside the matrix operations, and the tiny differences can occasionally tip an argmax." />
      <div dir="ltr" className="small" style={{ fontFamily: "ui-monospace, monospace", lineHeight: 1.8 }}>
        <div>(1e16 + 1) - 1e16 = <b>{(1e16 + 1) - 1e16}</b></div>
        <div>(1e16 - 1e16) + 1 = <b>{(1e16 - 1e16) + 1}</b></div>
        <div style={{ marginTop: 8 }}>sum of 5000 numbers, front to back: <b>{fwd}</b></div>
        <div>sum of the same numbers, back to front: <b>{rev}</b></div>
        <div>sum in pairs (a tree): <b>{tree}</b></div>
      </div>
      <Small t="The first pair is the extreme case: a small number added to a huge one disappears, unless the huge one is removed first. The three long sums show the same effect at a smaller scale." />
    </Card>
  );
}

/* ---------- guided decoding ---------- */
const VOC = ["{", "}", "\"name\"", "\"age\"", ":", ",", "\"Teddy\"", "\"Bear\"", "4", "10", "the", "road"];
const ALLOWED: string[][] = [["{"], ["\"name\""], [":"], ["\"Teddy\"", "\"Bear\""], [","], ["\"age\""], [":"], ["4", "10"], ["}"]];
const raw = ALLOWED.map((al, s) => {
  const r = mulberry32(50 + s);
  return softmax(VOC.map((v) => (al.includes(v) ? 1.6 : 0) + gaussian(r) * 0.9));
});
function Guided() {
  const [s, setS] = useState(3);
  const allowed = VOC.map((v) => ALLOWED[s].includes(v));
  const g = maskAndRenormalise(raw[s], allowed);
  const validMass = raw[s].reduce((a, x, i) => a + (allowed[i] ? x : 0), 0);
  const prefix = ALLOWED.slice(0, s).map((a, i) => { const gi = maskAndRenormalise(raw[i], VOC.map((v) => a.includes(v))); return VOC[gi.indexOf(Math.max(...gi))]; });
  const allValid = ALLOWED.reduce((a, al, i) => a * raw[i].reduce((t, x, j) => t + (al.includes(VOC[j]) ? x : 0), 1 - 1), 1);
  return (
    <Card title={{ en: "Try it: forcing valid JSON" }} note={{ en: "Token probabilities at each step are made up (illustrative), leaning towards the right tokens as a good model would. The masking is exact." }}>
      <P t="Sometimes the output must follow a format, for example JSON that a program will parse. Asking nicely works most of the time but not always, and one wrong token breaks the parse. **Guided decoding** enforces the format: at each step, a grammar says which tokens are allowed next, the others get probability 0, and the rest are renormalised. Only an output cut off by a length limit can still be incomplete." />
      <Range label="step" value={s} min={0} max={ALLOWED.length - 1} onChange={setS} />
      <div className="chips" dir="ltr" style={{ margin: "8px 0" }}>
        {prefix.map((t, i) => <span key={i} className="chip new">{t}</span>)}<span className="chip" style={{ borderStyle: "dashed" }}>?</span>
      </div>
      <div style={{ overflowX: "auto" }}>
        <table className="mat" dir="ltr" style={{ width: "100%" }}>
          <thead><tr><th style={{ textAlign: "start" }}>token</th><th>allowed here</th><th>model probability</th><th>after guiding</th></tr></thead>
          <tbody>
            {VOC.map((v, i) => (
              <tr key={i} style={{ opacity: allowed[i] ? 1 : 0.5 }}><td style={{ textAlign: "start", fontFamily: "ui-monospace, monospace" }}>{v}</td><td>{allowed[i] ? "yes" : "no"}</td><td>{raw[s][i].toFixed(2)}</td><td><b>{g[i].toFixed(2)}</b></td></tr>
            ))}
          </tbody>
        </table>
      </div>
      <p style={{ marginTop: 8, marginBottom: 0 }}><Rich text={`Chance that this step alone breaks the format without guiding: **${((1 - validMass) * 100).toFixed(0)}%**. Over all ${ALLOWED.length} steps, the chance the whole output is valid is only **${(allValid * 100).toFixed(0)}%**; with guiding it is **100%**. Valid means the format is right; the values inside can still be wrong.`} /></p>
    </Card>
  );
}

export function Decoding06() {
  return (
    <>
      <Card>
        <P t="A decoder-only model writes **autoregressively**: it starts from the prompt (or only a `[BOS]` start token), computes a probability for every token of the vocabulary, picks one, appends it to the input, and repeats until it produces `[EOS]`. The decoder layers and the final linear and softmax layers are the same as before; the new question is only *how to pick the next token from the distribution*." last />
      </Card>
      <GreedyBeam />
      <Sampling />
      <Determinism />
      <Guided />
    </>
  );
}
