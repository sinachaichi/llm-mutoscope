import { useState } from "react";
import { Card, l, Rich, Tex, Walkthrough } from "../../components/ui";
import { bitsPerByte, crossEntropy } from "../../lib/train";
import { P, Range, Small } from "../llms/kit";

/* ---------- two-step paradigm ---------- */
const TASKS = ["spam detection", "sentiment", "translation"];
function Paradigm({ i }: { i: number }) {
  const box = (x: number, y: number, w: number, text: string, fill: string, ink = "var(--ink)") => (
    <g>
      <rect x={x} y={y} width={w} height={34} rx={8} fill={fill} stroke="var(--axis)" />
      <text x={x + w / 2} y={y + 22} textAnchor="middle" fontSize="12" fill={ink}>{text}</text>
    </g>
  );
  return (
    <svg viewBox="0 0 600 180" width="100%" style={{ direction: "ltr" }}>
      {i === 0 && TASKS.map((t, k) => (
        <g key={t}>
          {box(40, 12 + k * 56, 150, `data: ${t}`, "var(--panel)")}
          <text x={230} y={34 + k * 56} textAnchor="middle" fontSize="16" fill="var(--muted)">→</text>
          {box(270, 12 + k * 56, 150, `model ${k + 1}`, "var(--accent)", "#fff")}
        </g>
      ))}
      {i > 0 && (
        <g>
          {box(10, 68, 130, "very large corpus", "var(--panel)")}
          <text x={160} y={90} textAnchor="middle" fontSize="16" fill="var(--muted)">→</text>
          {box(180, 68, 150, "1. pretrained model", "var(--accent)", "#fff")}
          {TASKS.map((t, k) => (
            <g key={t} opacity={i > 1 ? 1 : 0.2}>
              <line x1={330} y1={85} x2={430} y2={29 + k * 56} stroke="var(--axis)" />
              {box(430, 12 + k * 56, 160, `2. tune: ${t}`, "var(--panel)")}
            </g>
          ))}
        </g>
      )}
    </svg>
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
  const [T, setT] = useState(9);
  const ce = TOTAL_NATS / T;
  const bar = (label: string, v: number, max: number, color: string, text: string) => (
    <div style={{ margin: "8px 0" }}>
      <div className="small muted"><Rich text={label} /> = <b>{text}</b></div>
      <div style={{ height: 14, width: `${(v / max) * 100}%`, background: color, borderRadius: 4 }} />
    </div>
  );
  return (
    <Card title={{ en: "Try it: comparing models with different tokenizers" }} note={{ en: "Assume two models give the whole sentence the same total probability (illustrative) and only cut it differently." }}>
      <P t="Cross-entropy is an average **per token**, so it depends on the tokenizer: the same sentence cut into more pieces gives a smaller number for each piece, without the model being any better. **Bits per byte** divides by the number of bytes of the raw text instead, which no tokenizer can change:" />
      <Tex block>{"\\text{BPB}=\\mathcal{L}_{\\text{CE}}\\times\\frac{1}{\\ln 2}\\times\\frac{T}{B}"}</Tex>
      <Range label="tokens $T$ this tokenizer produces" value={T} min={7} max={BYTES} onChange={setT} />
      <div dir="ltr">
        {bar("cross-entropy per token (nats)", ce, TOTAL_NATS / 7, "var(--accent2)", ce.toFixed(2))}
        {bar(`bits per byte ($B=${BYTES}$)`, bitsPerByte(ce, T, BYTES), TOTAL_NATS / 7, "var(--accent)", bitsPerByte(ce, T, BYTES).toFixed(2))}
      </div>
    </Card>
  );
}

export function Pretraining01() {
  return (
    <>
      <Walkthrough
        steps={[
          { text: l("**The old way:** for each task, collect data and train a model from scratch. Nothing learned about language in one model helps the next.") },
          { text: l("**First, pretrain:** train one large model on a huge amount of text and code, only to learn the patterns of language.") },
          { text: l("**Then tune:** start from the pretrained model and adapt it to each use. This is *transfer learning*. The rest of this session is about these two stages.") },
        ]}
        render={(i) => <Paradigm i={i} />}
      />
      <Teacher />
      <Bpb />
    </>
  );
}
