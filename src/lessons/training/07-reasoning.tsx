import { useMemo, useState } from "react";
import { Card, LinePlot, Rich, Tex } from "../../components/ui";
import { advantages, groupTraining } from "../../lib/train";
import { P, Pill, Range, Small } from "../llms/kit";

/* ---------- reasoning output ---------- */
function Chain() {
  const [think, setThink] = useState(false);
  const [show, setShow] = useState(false);
  return (
    <Card title={{ en: "Try it: answering with a reasoning chain" }} note={{ en: "Example output (illustrative), with 2026 as the current year." }}>
      <P t="Here **reasoning** means solving a problem, not recalling a fact. Asking for the steps first (chain of thought) helps, but we want the model to do it **by itself**. A reasoning model writes a chain between special tokens, then the answer. The chain is ordinary output: you pay for those tokens even when a product hides them." />
      <div className="row" style={{ gap: 6 }}>
        <Pill on={!think} onClick={() => setThink(false)}>direct answer</Pill>
        <Pill on={think} onClick={() => setThink(true)}>reasoning model</Pill>
        {think && <Pill on={show} onClick={() => setShow(!show)}>show the hidden chain</Pill>}
      </div>
      <div dir="ltr" style={{ display: "grid", gap: 6, marginTop: 10 }}>
        <div className="chip" style={{ justifySelf: "start" }}>My bear was born in 2020. How old is it?</div>
        {think && <div className="chip" style={{ justifySelf: "end", whiteSpace: "normal", borderStyle: "dashed", opacity: show ? 1 : 0.55 }}>{show ? "<think> The current year is 2026. The bear was born in 2020. 2026 − 2020 = 6. </think>" : "<think> … </think>  (hidden, still billed)"}</div>}
        <div className="chip new" style={{ justifySelf: "end" }}>{think ? "It is 6 years old." : "7."}</div>
      </div>
      <Small t="Providers often hide the full chain: it can contain private information from the conversation, and others could train their models on it." />
    </Card>
  );
}

/* ---------- group advantages ---------- */
const ANS = ["5", "7", "6", "12"];
const RIGHT = [false, false, true, false];
function Group() {
  const [g, setG] = useState([true, false, false, true, false, false]);
  const rewards = g.map((x) => (x ? 1 : 0));
  const adv = advantages(rewards);
  return (
    <Card title={{ en: "Try it: graded against its own group" }} note={{ en: "Click an answer to flip whether it is correct. Advantages are computed exactly." }}>
      <P t="For maths and code, no reward model is needed: the reward is **verifiable**. Compare with the known result, or run the tests (the reward can also require that a reasoning chain is present). **GRPO** (group relative policy optimization) asks for a group of answers to the same question and scores each one against the group:" />
      <Tex block>{"A_i=\\frac{r_i-\\text{mean}(r_1,\\dots,r_G)}{\\text{std}(r_1,\\dots,r_G)}"}</Tex>
      <div dir="ltr" style={{ display: "flex", gap: 6, justifyContent: "center", alignItems: "stretch" }}>
        {g.map((ok, i) => (
          <button key={i} className="pill" style={{ flex: 1, maxWidth: 80, padding: "4px 2px" }} onClick={() => setG(g.map((x, k) => (k === i ? !x : x)))}>
            <div className="small">answer {i + 1}</div>
            <b>{ok ? "✓" : "✗"}</b>
            <div style={{ height: 60, position: "relative" }}>
              <div style={{ position: "absolute", left: "30%", right: "30%", top: adv[i] >= 0 ? `${50 - Math.min(1, adv[i] / 2.3) * 50}%` : "50%", height: `${Math.min(1, Math.abs(adv[i]) / 2.3) * 50}%`, background: adv[i] >= 0 ? "var(--accent)" : "var(--accent2)" }} />
              <div style={{ position: "absolute", left: 0, right: 0, top: "50%", height: 1, background: "var(--axis)" }} />
            </div>
            <div className="small">{adv[i] >= 0 ? "+" : ""}{adv[i].toFixed(2)}</div>
          </button>
        ))}
      </div>
      <Small t="Positive advantage: make such answers more likely. Negative: less likely. If every answer is right, or every one is wrong, all advantages are zero and there is nothing to learn from this question. As in RLHF, a penalty keeps the model from drifting far from where it started." />
    </Card>
  );
}

/* ---------- training run ---------- */
function Run() {
  const [step, setStep] = useState(0);
  const run = useMemo(() => groupTraining([1, 1.2, 0, -0.2], RIGHT, { group: 8, steps: 60, lr: 0.3, seed: 4 }), []);
  const p = run.history[step];
  return (
    <Card title={{ en: "Try it: watch the right answer win" }} note={{ en: "A toy policy over four possible answers to “2026 − 2020”, trained with sampled groups of 8 and the advantages above. No penalty term here." }}>
      <Range label="training step" value={step} min={0} max={60} onChange={setStep} />
      <div dir="ltr" style={{ margin: "8px 0" }}>
        {ANS.map((a, i) => (
          <div key={a} style={{ display: "flex", alignItems: "center", gap: 8, margin: "4px 0" }}>
            <span className="small" style={{ width: 70 }}>"{a}" {RIGHT[i] ? "✓" : ""}</span>
            <div style={{ flex: 1, height: 16 }}><div style={{ width: `${p[i] * 100}%`, height: "100%", background: RIGHT[i] ? "var(--accent)" : "var(--muted)", borderRadius: 4 }} /></div>
            <b className="small" style={{ width: 44 }}>{(p[i] * 100).toFixed(0)}%</b>
          </div>
        ))}
      </div>
      <LinePlot series={[run.history.map((h) => h[2])]} yMin={0} yMax={1} xLabel="training step" yLabel="probability of the correct answer" />
      <Small t="DeepSeek-R1, the first open model to describe this recipe in detail (January 2025), reports that both performance and the length of the reasoning chains grow during this stage." />
    </Card>
  );
}

/* ---------- on-policy distillation ---------- */
const WORDS = ["f'(x)", "=", "6x", "+", "3", "so", "15"];
const STUDENT = [0.9, 0.95, 0.85, 0.9, 0.2, 0.7, 0.35];
const TEACHER = [0.9, 0.95, 0.9, 0.9, 0.01, 0.6, 0.02];
const BETTER = ["", "", "", "", "2", "", "14"];
function Distill() {
  const [mode, setMode] = useState<"sft" | "rl" | "opd">("rl");
  const rows = {
    sft: { who: "written by someone else", signal: "every token, but not the model's own text (off-policy)" },
    rl: { who: "written by the model", signal: "one number for the whole answer (sparse)" },
    opd: { who: "written by the model (the student)", signal: "a teacher judges every token (dense)" },
  }[mode];
  return (
    <Card title={{ en: "Try it: where does the learning signal come from?" }} note={{ en: "The student solves the derivative of 3x² + 2x − 5 at x = 2 and makes a mistake. Token probabilities are made up (illustrative)." }}>
      <P t="GRPO's signal is coarse: the whole answer is right or wrong. SFT grades every token, but on text the model did not write. **On-policy distillation** takes both strengths: the student writes, and a teacher model is asked, token by token, what it would have written." />
      <div className="row" style={{ gap: 6 }}>
        <Pill on={mode === "sft"} onClick={() => setMode("sft")}>SFT</Pill>
        <Pill on={mode === "rl"} onClick={() => setMode("rl")}>RL (GRPO)</Pill>
        <Pill on={mode === "opd"} onClick={() => setMode("opd")}>on-policy distillation</Pill>
      </div>
      <p className="small" style={{ margin: "8px 0" }}><Rich text={`**Text:** ${rows.who}. **Signal:** ${rows.signal}.`} /></p>
      <div className="chips" dir="ltr" style={{ justifyContent: "center", alignItems: "flex-end" }}>
        {(mode === "sft" ? ["f'(x)", "=", "6x", "+", "2", "so", "14"] : WORDS).map((w, i) => {
          const gap = Math.abs(STUDENT[i] - TEACHER[i]);
          const shade = mode === "opd" ? Math.round(Math.min(1, gap / 0.35) * 70) : mode === "rl" ? 40 : 30;
          return (
            <span key={i} className="chip" style={{ textAlign: "center", background: `color-mix(in srgb, ${mode === "rl" ? "var(--accent2)" : "var(--accent)"} ${shade}%, transparent)` }}>
              {w}{mode === "opd" && BETTER[i] && <div className="small muted">teacher: {BETTER[i]}</div>}
            </span>
          );
        })}
        {mode === "rl" && <b className="chip">✗ reward 0</b>}
      </div>
      <Small t="The teacher may be a stronger model, several specialists (one for maths, one for engineering), or the same model that was shown the reference solution: **self-distillation**." />
    </Card>
  );
}

export function Reasoning07() {
  return (
    <>
      <Chain />
      <Group />
      <Run />
      <Distill />
    </>
  );
}
