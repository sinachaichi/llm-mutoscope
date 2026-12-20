import { useMemo, useState } from "react";
import { BarChart, Card, Heatmap, Rich, Walkthrough, l, type WalkStep } from "../components/ui";
import { ui, useI18n } from "../i18n";
import { SRC_WORDS, TGT_WORDS, VOCAB, demoModel, idOf } from "../lib/demoModel";
import { embed, forward } from "../lib/nn";

const SRC_TOK = ["[BOS]", ...SRC_WORDS, "[EOS]"];
const TGT_IN = ["[BOS]", ...TGT_WORDS];
const TGT_OUT = [...TGT_WORDS, "[EOS]"];
const src = SRC_TOK.map(idOf);
const tgtIn = TGT_IN.map(idOf);
const FW = forward(demoModel, src, tgtIn);
const FW1 = forward(demoModel, src, [idOf("[BOS]")]);
const X0 = embed(demoModel, src, true);
const SHORT: Record<string, string> = { "ours en peluche": "ours" };
const short = (w: string) => SHORT[w] ?? (w.length > 6 ? w.slice(0, 5) + "…" : w);
const norm = (m: number[][]) => { const mx = Math.max(...m.flat().map(Math.abs)) || 1; return m.map((r) => r.map((v) => v / mx)); };
const D = demoModel.cfg.dModel;

function Viz({ i }: { i: number }) {
  const lastDec = demoModel.cfg.N - 1;
  const box = (title: string, el: React.ReactNode) => (
    <div><div className="small muted" dir="ltr" style={{ marginBottom: 4 }}>{title}</div>{el}</div>
  );
  if (i === 0)
    return (
      <div style={{ padding: 8 }}>
        <div className="small muted" dir="ltr">source text → tokens (with [BOS] / [EOS]) → ids</div>
        <div className="chips" style={{ marginTop: 6 }}>{SRC_TOK.map((w, k) => <span key={k} className="chip new">{w}<span className="muted"> · {src[k]}</span></span>)}</div>
        <p className="small muted" dir="ltr" style={{ marginBottom: 0 }}><Rich text={`shape: $(${SRC_TOK.length},)$, integers in $[0, V)$ with $V=${VOCAB.length}$ in this toy vocabulary`} /></p>
      </div>
    );
  if (i === 1)
    return box(`encoder input = √d_model · E[ids] + PE      shape (${SRC_TOK.length}, ${D})`, <Heatmap m={norm(X0)} cell={26} diverging rowLabels={SRC_TOK.map(short)} colLabels={Array.from({ length: D }, (_, k) => "d" + (k + 1))} />);
  if (i === 2)
    return (
      <div className="row" style={{ alignItems: "flex-start", justifyContent: "center", gap: 24 }}>
        {box(`self-attention weights, layer 1, head 1   (${SRC_TOK.length}, ${SRC_TOK.length})`, <Heatmap m={FW.encAttn[0][0].weights} cell={24} rowLabels={SRC_TOK.map(short)} colLabels={SRC_TOK.map((w) => short(w).slice(0, 3))} />)}
      </div>
    );
  if (i === 3)
    return box(`encoder output: context-aware embeddings    (${FW.encOut.length}, ${D})`, <Heatmap m={norm(FW.encOut)} cell={26} diverging rowLabels={SRC_TOK.map(short)} colLabels={Array.from({ length: D }, (_, k) => "d" + (k + 1))} />);
  if (i === 4)
    return (
      <div style={{ padding: 8, width: "100%" }}>
        <div className="small muted" dir="ltr">decoder input: [BOS] only → P(first token), softmax over V = {VOCAB.length}</div>
        <BarChart values={FW1.probs[0]} labels={VOCAB.map((w) => short(w))} min={0} max={Math.max(...FW1.probs[0]) * 1.2} height={100} />
        <p className="small muted" style={{ marginBottom: 0 }}>{`The weights are random, so this distribution means nothing (${ui.illustrative.en}). What is real: it is a vector of V probabilities summing to ${FW1.probs[0].reduce((a, b) => a + b).toFixed(2)}.`}</p>
      </div>
    );
  if (i === 5)
    return (
      <div className="row" style={{ alignItems: "flex-start", justifyContent: "center", gap: 24 }}>
        {box(`cross-attention, last layer, head 1   (${TGT_IN.length} tgt × ${SRC_TOK.length} src)`, <Heatmap m={FW.decCross[lastDec][0].weights} cell={24} rowLabels={TGT_IN.map(short)} colLabels={SRC_TOK.map((w) => short(w).slice(0, 3))} />)}
        {box(`output probabilities   (${FW.probs.length} × V=${VOCAB.length}), colour = p / max`, <Heatmap m={FW.probs.map((r) => { const mx = Math.max(...FW.probs.flat()); return r.map((v) => v / mx); })} cell={22} rowLabels={TGT_IN.map(short)} colLabels={VOCAB.map((w) => short(w).slice(0, 2))} />)}
      </div>
    );
  return (
    <div style={{ overflowX: "auto", width: "100%" }}>
      <table className="mat" style={{ width: "100%" }} dir="ltr">
        <thead><tr><th style={{ textAlign: "start" }}>tensor</th><th>toy shape</th><th>base model</th></tr></thead>
        <tbody>
          {[
            ["token ids (source)", `(${src.length},)`, "$(n_{src},)$"],
            ...FW.trace.slice(0, 2).map((t) => [t.name, `(${t.shape.join(", ")})`, "$(n_{src},512)$"]),
            ["token ids (target, shifted right)", `(${tgtIn.length},)`, "$(n_{tgt},)$"],
            ...FW.trace.slice(2).map((t, k) => [t.name, `(${t.shape.join(", ")})`, ["$(n_{tgt},512)$", "$(n_{tgt},512)$", "$(n_{tgt},37000)$", "$(n_{tgt},37000)$"][k] ?? ""]),
          ].map((r, k) => <tr key={k}><td style={{ textAlign: "start" }}>{r[0]}</td><td>{r[1]}</td><td><Rich text={r[2]} /></td></tr>)}
        </tbody>
      </table>
    </div>
  );
}

const steps: WalkStep[] = [
  { text: l("We run the example end to end on a **tiny encoder-decoder with random weights** ($V=13$, $d_{\\text{model}}=8$, $h=2$, $d_{ff}=16$, $N=2$). Every shape and every computation below is real; only the weight values are meaningless because nothing is trained. **Step 1, tokenise:** add `[BOS]` and `[EOS]` and map tokens to ids.") },
  { text: l("**Step 2, embed + position.** Look up each id in $E$, scale by $\\sqrt{d_{\\text{model}}}$ and add the sinusoidal position vector. The sentence is now one matrix of shape $(n_{src}, d_{\\text{model}})$, which is what the encoder consumes.") },
  { text: l("**Step 3, encoder layers.** Each layer: self-attention (heatmap: how much each source token reads from each other; rows sum to 1), Add & Norm, FFN, Add & Norm. Shapes never change: $(n_{src}, d_{\\text{model}})\\to(n_{src}, d_{\\text{model}})$.") },
  { text: l("**Step 4, encoder output.** After $N$ layers each source token has a vector that has absorbed information from the whole sentence. The encoder is done; it runs **once** per source sentence, and its output is reused at every decoding step.") },
  { text: l("**Step 5, start decoding.** Feed the decoder `[BOS]`. After masked self-attention, cross-attention to the encoder output, FFN and the final linear + softmax we get a distribution over the vocabulary for the **first** target token. For example, it looks like $[0.001, 0.0003,\\dots,0.4,\\dots,0.002]$ with the highest mass on \"Un\".") },
  { text: l("**Step 6, the full target at once.** Feeding `[BOS] Un ours en peluche mignon lit .` gives one distribution per position in a single pass: the output at position $j$ predicts token $j+1$. Left: cross-attention from each target position to the source. Right: the output probabilities.") },
  { text: l("**Shape bookkeeping.** Everything that flows through the model, from this run (toy) and for the paper's base model. Learn to read this table: most Transformer bugs are shape bugs.") },
];

/* =============== training vs inference =============== */
function Causality() {
  const { t } = useI18n();
  const [j, setJ] = useState(3);
  const changed = useMemo(() => {
    const alt = [...tgtIn];
    alt[j] = tgtIn[j] === 3 ? 4 : 3; // replace with a different real token
    const r2 = forward(demoModel, src, alt);
    return FW.logits.map((row, i) => row.some((v, k) => Math.abs(v - r2.logits[i][k]) > 1e-9));
  }, [j]);
  return (
    <Card title={l("Training: all positions in one pass (teacher forcing)")}>
      <p>
        <Rich text={t(l(
          "In training we know the true target, so the decoder gets the target **shifted right** as input and is asked to predict the target itself, at every position at once: input `[BOS] Un ours …`, labels `Un ours … [EOS]`. The loss is the average cross-entropy over positions (with label smoothing). This is called **teacher forcing**: the decoder is always fed the true previous tokens, not its own guesses."))} />
      </p>
      <div style={{ overflowX: "auto" }}>
        <table className="mat" dir="ltr">
          <thead><tr><th>position</th>{TGT_IN.map((_, k) => <th key={k}>{k}</th>)}</tr></thead>
          <tbody>
            <tr><th>input</th>{TGT_IN.map((w, k) => <td key={k}>{w}</td>)}</tr>
            <tr><th>label</th>{TGT_OUT.map((w, k) => <td key={k} style={{ background: "color-mix(in srgb, var(--accent) 16%, transparent)" }}>{w}</td>)}</tr>
          </tbody>
        </table>
      </div>
      <p style={{ marginTop: 14 }}><Rich text={t(l("Why is this legal? Because of the causal mask. Pick a decoder input position and replace its token; the table shows which output rows (logits) change in the real forward pass above."))} /></p>
      <div className="row" dir="ltr" style={{ marginBottom: 8 }}>
        {TGT_IN.map((w, k) => <button key={k} className="pill" onClick={() => setJ(k)} style={k === j ? { borderColor: "var(--accent)", background: "color-mix(in srgb, var(--accent) 16%, transparent)" } : undefined}>change input {k}: {short(w)}</button>)}
      </div>
      <div style={{ overflowX: "auto" }}>
        <table className="mat" dir="ltr">
          <thead><tr><th>output row</th>{changed.map((_, k) => <th key={k}>{k}</th>)}</tr></thead>
          <tbody><tr><th>changed?</th>{changed.map((c, k) => <td key={k} style={{ background: c ? "color-mix(in srgb, var(--bad) 24%, transparent)" : "color-mix(in srgb, var(--good) 18%, transparent)" }}>{c ? "yes" : "no"}</td>)}</tr></tbody>
        </table>
      </div>
      <p className="small muted"><Rich text={t(l("Only rows $\\ge j$ change: output $i$ depends on inputs $0..i$ and on the source, never on later inputs. So one parallel pass equals $m$ separate next-token predictions. (A unit test proves this for the whole model.)"))} /></p>
    </Card>
  );
}

// Illustrative next-token distributions for the walkthrough of inference. Not computed by a model.
const DEC: { dist: [string, number][] }[] = [
  { dist: [["Un", 0.62], ["mignon", 0.12], ["ours en peluche", 0.1], ["lit", 0.06], ["[EOS]", 0.04]] },
  { dist: [["ours en peluche", 0.7], ["mignon", 0.12], ["Un", 0.06], ["lit", 0.05], [".", 0.03]] },
  { dist: [["mignon", 0.66], ["lit", 0.14], [".", 0.08], ["[EOS]", 0.05], ["Un", 0.03]] },
  { dist: [["lit", 0.74], ["mignon", 0.08], [".", 0.07], ["[EOS]", 0.05], ["A", 0.02]] },
  { dist: [[".", 0.58], ["[EOS]", 0.3], ["lit", 0.04], ["Un", 0.02], ["is", 0.01]] },
  { dist: [["[EOS]", 0.91], [".", 0.03], ["lit", 0.02], ["Un", 0.01], ["mignon", 0.01]] },
];

function Inference() {
  const { t } = useI18n();
  const [k, setK] = useState(0);
  const generated = DEC.slice(0, k).map((d) => d.dist[0][0]);
  const cur = DEC[Math.min(k, DEC.length - 1)];
  const finished = k >= DEC.length;
  return (
    <Card
      title={l("Inference: one token at a time")}
      note={l(`The probabilities below are ${t(ui.illustrative)} written by hand to show the loop; they are not produced by the random toy model.`)}
    >
      <p>
        <Rich text={t(l(
          "At inference there is no target to feed. The decoder starts from `[BOS]`, produces a distribution, **one token is chosen**, appended to the decoder input, and the decoder runs again. It stops when `[EOS]` is produced. The encoder output is computed once and reused; the decoder runs once per generated token. Here the choice is greedy (highest probability); other rules (sampling, temperature) come in session 2."))} />
      </p>
      <div className="small muted" dir="ltr">encoder: runs once</div>
      <div className="small muted" dir="ltr" style={{ marginTop: 6 }}>decoder input so far (run #{Math.min(k + 1, DEC.length)}):</div>
      <div className="chips"><span className="chip">[BOS]</span>{generated.map((w, i) => <span key={i} className="chip new">{w}</span>)}</div>
      {!finished ? (
        <>
          <div className="small muted" dir="ltr" style={{ marginTop: 10 }}>P(next token):</div>
          <BarChart values={cur.dist.map((d) => d[1])} labels={cur.dist.map((d) => short(d[0]))} min={0} max={1} height={80} highlight={0} />
          <p dir="ltr" className="small">greedy pick → <b>{cur.dist[0][0]}</b></p>
        </>
      ) : (
        <p dir="ltr"><b>[EOS]</b> → stop. Output: {generated.slice(0, -1).join(" ")}</p>
      )}
      <div className="row" dir="ltr">
        <button className="btn primary" disabled={finished} onClick={() => setK(k + 1)}>generate next token</button>
        <button className="btn" onClick={() => setK(0)}>reset</button>
      </div>
      <p className="small muted"><Rich text={t(l("Note the cost: the decoder re-reads the whole prefix at every step. Real systems avoid recomputing the keys and values of earlier positions by caching them (the KV cache, session 5; not covered in this lecture)."))} /></p>
    </Card>
  );
}

export function EndToEnd() {
  const { t } = useI18n();
  return (
    <>
      <Card>
        <p style={{ marginBottom: 0 }}><Rich text={t(l("Now stitch every piece together on one example: translate \"A cute teddy bear is reading.\" into French. Follow the data from raw text to a next-token distribution, then see how training and inference use the same network differently."))} /></p>
      </Card>
      <Walkthrough steps={steps} render={(i) => <Viz i={i} />} />
      <Causality />
      <Inference />
    </>
  );
}
