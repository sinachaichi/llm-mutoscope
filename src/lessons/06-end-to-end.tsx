import { Fragment, useMemo, useState } from "react";
import { BarChart, Card, Rich, Walkthrough, l, type WalkStep } from "../components/ui";
import { ui, useI18n } from "../i18n";
import { SRC_WORDS, TGT_WORDS, VOCAB, demoModel, idOf } from "../lib/demoModel";
import { forward } from "../lib/nn";

const SRC_TOK = ["[BOS]", ...SRC_WORDS, "[EOS]"];
const TGT_IN = ["[BOS]", ...TGT_WORDS];
const TGT_OUT = [...TGT_WORDS, "[EOS]"];
const src = SRC_TOK.map(idOf);
const tgtIn = TGT_IN.map(idOf);
const FW = forward(demoModel, src, tgtIn);
const short = (w: string) => (w === "ours en peluche" ? "ours" : w);
const D = demoModel.cfg.dModel;

/** An empty matrix: it shows the shape only, because the toy weights are random and the values mean nothing. */
function Shape({ title, rows, cols, colNote }: { title: string; rows: string[]; cols: number; colNote: string }) {
  return (
    <div dir="ltr" style={{ width: "100%", maxWidth: 420, margin: "0 auto" }}>
      <div className="small muted" style={{ marginBottom: 6 }}>{title}</div>
      <div style={{ display: "grid", gridTemplateColumns: `max-content repeat(${cols}, minmax(0, 24px))`, gap: 2, alignItems: "center", justifyContent: "center" }}>
        {rows.map((row, i) => (
          <Fragment key={i}>
            <span className="small" style={{ paddingRight: 6, textAlign: "right" }}>{row}</span>
            {Array.from({ length: cols }, (_, j) => <span key={j} style={{ height: 18, border: "1px solid var(--accent2)", borderRadius: 3, background: "color-mix(in srgb, var(--accent2) 12%, var(--panel))" }} />)}
          </Fragment>
        ))}
      </div>
      <div className="small muted" style={{ marginTop: 4, textAlign: "center" }}>{colNote}</div>
    </div>
  );
}

function Viz({ i }: { i: number }) {
  const n = SRC_TOK.length, m = TGT_IN.length, V = VOCAB.length;
  const rows = SRC_TOK.map(short), tgt = TGT_IN.map(short);
  if (i === 0)
    return (
      <div style={{ padding: 8 }}>
        <div className="small muted" dir="ltr">source text → tokens (with [BOS] / [EOS]) → ids</div>
        <div className="chips" style={{ marginTop: 6 }}>{SRC_TOK.map((w, k) => <span key={k} className="chip new">{w}<span className="muted"> · {src[k]}</span></span>)}</div>
        <p className="small muted" dir="ltr" style={{ marginBottom: 0 }}><Rich text={`shape: $(${n},)$, integers in $[0, V)$ with $V=${V}$ in this toy vocabulary`} /></p>
      </div>
    );
  if (i === 1) return <Shape title={`encoder input: one row per token, shape (${n}, ${D})`} rows={rows} cols={D} colNote={`${D} numbers per token`} />;
  if (i === 2) return <Shape title={`self-attention weights, one head, shape (${n}, ${n})`} rows={rows} cols={n} colNote="one column per source token" />;
  if (i === 3) return <Shape title={`encoder output, shape (${FW.encOut.length}, ${D})`} rows={rows} cols={D} colNote={`${D} numbers per token, now informed by the whole sentence`} />;
  if (i === 4) return <Shape title={`P(first token), shape (1, ${V})`} rows={["[BOS]"]} cols={V} colNote={`one probability per vocabulary token (${V}), summing to 1`} />;
  if (i === 5)
    return (
      <div style={{ display: "flex", flexDirection: "column", gap: 18, width: "100%", padding: "8px 0" }}>
        <Shape title={`cross-attention, one head: ${m} target rows × ${n} source columns`} rows={tgt} cols={n} colNote="one column per source token" />
        <Shape title={`output probabilities: shape (${m}, ${V})`} rows={tgt} cols={V} colNote="one column per vocabulary token" />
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
  { text: l("We run the example end to end on a **tiny encoder-decoder with random weights** ($V=13$, $d_{\\text{model}}=8$, $h=2$, $d_{ff}=16$, $N=2$). Every shape below is real. The weights are random, so the figures show shapes, not values. **Step 1, tokenise:** add `[BOS]` and `[EOS]` and map tokens to ids.") },
  { text: l("**Step 2, embed + position.** Look up each id in $E$, scale by $\\sqrt{d_{\\text{model}}}$ and add the sinusoidal position vector. The sentence is now one matrix of shape $(n_{src}, d_{\\text{model}})$, which is what the encoder consumes.") },
  { text: l("**Step 3, encoder layers.** Each layer: self-attention (an $n\\times n$ matrix says how much each source token reads from each other one; rows sum to 1), Add & Norm, FFN, Add & Norm. Shapes never change: $(n_{src}, d_{\\text{model}})\\to(n_{src}, d_{\\text{model}})$.") },
  { text: l("**Step 4, encoder output.** After $N$ layers each source token has a vector that has absorbed information from the whole sentence. The encoder is done; it runs **once** per source sentence, and its output is reused at every decoding step.") },
  { text: l("**Step 5, start decoding.** Feed the decoder `[BOS]`. After masked self-attention, cross-attention to the encoder output, FFN and the final linear + softmax we get a distribution over the vocabulary for the **first** target token. A trained model would give something like $[0.001, 0.0003,\\dots,0.4,\\dots,0.002]$, with the highest value on \"Un\". The toy model is untrained, so only the shape is shown.") },
  { text: l("**Step 6, the full target at once.** Feeding `[BOS] Un ours en peluche mignon lit .` gives one distribution per position in a single pass: the output at position $j$ predicts token $j+1$. The first grid is cross-attention from each target position to the source, the second the output probabilities.") },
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
          <tbody><tr><th>changed?</th>{changed.map((c, k) => <td key={k} style={{ background: c ? "color-mix(in srgb, var(--accent2) 24%, transparent)" : "transparent" }}>{c ? "yes" : "no"}</td>)}</tr></tbody>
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
      note={l(`The probabilities are ${t(ui.illustrative)}, written by hand to show the loop; they are not produced by the random toy model.`)}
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
          <p dir="ltr" className="small">greedy pick → <b>{cur.dist[0][0]}</b> <span className="muted">(top 5 tokens shown, illustrative)</span></p>
        </>
      ) : (
        <p dir="ltr"><b>[EOS]</b> → stop. Output: {generated.slice(0, -1).join(" ")}</p>
      )}
      <div className="row" dir="ltr">
        <button className="btn primary" disabled={finished} onClick={() => setK(k + 1)}>generate next token</button>
        <button className="btn" onClick={() => setK(0)}>reset</button>
      </div>
      <p className="small muted"><Rich text={t(l("Note the cost: the decoder re-reads the whole prefix at every step. Real systems avoid recomputing the keys and values of earlier positions by caching them (the KV cache, explained in the LLM Systems session)."))} /></p>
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
