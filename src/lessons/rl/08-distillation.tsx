import { useMemo, useState } from "react";
import { Card, l, Rich, Tex, Walkthrough } from "../../components/ui";
import { BINS, bestStudent, bump, forwardKl, reverseKl, TEACHER } from "../../lib/rl";
import { P, Range, Small } from "../llms/kit";
import { Chip, Flow, Stack, Table } from "./parts";

function Fit() {
  const best = useMemo(() => ({ f: bestStudent(forwardKl), r: bestStudent(reverseKl) }), []);
  const [mean, setMean] = useState(10);
  const [width, setWidth] = useState(3);
  const s = bump(mean, width);
  const max = Math.max(...TEACHER, ...s);
  const set = (b: { mean: number; width: number }) => { setMean(b.mean); setWidth(b.width); };
  return (
    <Card title={{ en: "Try it: two directions of KL" }} note={{ en: "Teacher: two peaks over 21 possible tokens. Student: allowed only one bump. Both curves are made up; the losses and the best fits are computed." }}>
      <Tex block>{"\\underbrace{\\mathrm{KL}(T\\,\\|\\,S)=\\sum_i t_i\\log\\frac{t_i}{s_i}}_{\\text{forward}}\\qquad\\underbrace{\\mathrm{KL}(S\\,\\|\\,T)=\\sum_i s_i\\log\\frac{s_i}{t_i}}_{\\text{reverse}}"}</Tex>
      <svg viewBox={`0 0 ${BINS * 26} 190`} width="100%" style={{ direction: "ltr" }}>
        {TEACHER.map((t, i) => (
          <g key={i}>
            <rect x={i * 26 + 3} y={175 - (t / max) * 160} width={20} height={(t / max) * 160} fill="var(--accent)" opacity={0.45} rx={2} />
            <rect x={i * 26 + 8} y={175 - (s[i] / max) * 160} width={10} height={(s[i] / max) * 160} fill="var(--accent2)" rx={2} />
          </g>
        ))}
        <line x1={0} x2={BINS * 26} y1={176} y2={176} stroke="var(--axis)" />
      </svg>
      <div className="row small" dir="ltr"><Chip tone="a">teacher</Chip><Chip tone="b">student</Chip></div>
      <div className="row">
        <Range label="student center" value={mean} min={0} max={BINS - 1} step={0.5} onChange={setMean} />
        <Range label="student width" value={width} min={1} max={8} step={0.1} onChange={setWidth} show={width.toFixed(1)} />
      </div>
      <p><Rich text={`Forward KL **${forwardKl(s).toFixed(2)}**, reverse KL **${reverseKl(s).toFixed(2)}**.`} /></p>
      <div className="row" dir="ltr">
        <button className="btn" onClick={() => set(best.f)}>best forward fit</button>
        <button className="btn primary" onClick={() => set(best.r)}>best reverse fit</button>
      </div>
      <Small t="Forward KL spreads the student to cover both peaks. **Reverse KL** punishes the student for putting probability where the teacher puts little, so it settles on one peak: it is **mode seeking**." />
    </Card>
  );
}

const TOKENS = ["Teddy", "climbs", "out.", "Teddy", "walks", "to", "the", "kitchen."];
const BAD = [1, 2];
function Teacher({ i }: { i: number }) {
  return (
    <Stack>
      <div className="small">student writes</div>
      <Flow>{TOKENS.map((t, k) => <Chip key={k} dim={k > [0, 1, 7][Math.min(i, 2)]} tone={BAD.includes(k) && i >= 1 ? "b" : i >= 2 ? "a" : undefined}>{t}</Chip>)}</Flow>
      <div className="small muted">↑ at each token the teacher answers: does this make sense to me?</div>
      <Chip tone="c">teacher (a stronger model)</Chip>
    </Stack>
  );
}

function Self() {
  return (
    <Card title={{ en: "No stronger model? Give yourself a hint" }}>
      <Flow>
        <Chip>prompt</Chip><span>→</span><Chip tone="b">student</Chip>
      </Flow>
      <Flow>
        <Chip>prompt</Chip><Chip tone="c">+ hint: the full answer</Chip><span>→</span><Chip tone="a">same model, as teacher</Chip>
      </Flow>
      <Small t="Scoring a finished answer takes one pass, so the teacher can be given extra text in its input. The model with the hint then teaches the model without it. This is **on-policy self-distillation**." />
    </Card>
  );
}

export function Distill08() {
  return (
    <>
      <Card title={{ en: "A wish list" }}>
        <Table head={["we want", "how"]} rows={[
          ["to train on the model's own answers", "on-policy, as before"],
          ["a signal on every token", "a next-token loss"],
          ["no extra training", "use a strong model that already exists"],
        ]} />
        <P t="Next-token learning from a stronger model is **distillation**. Doing it on the student's own answers is **on-policy distillation**." last />
      </Card>
      <Fit />
      <Walkthrough
        steps={[
          { text: l("The **student** writes an answer to the Teddy question. The teacher agrees that starting with `Teddy` is fine.") },
          { text: l("`climbs` is very unlikely for the teacher: that token is penalised, right where the answer goes wrong.") },
          { text: l("The rest is barely penalised, even `walks`: once the context says Teddy climbed out, walking is a natural next word.") },
        ]}
        render={(i) => <Teacher i={i} />}
      />
      <Card title={{ en: "Strengths and limits" }}>
        <Table head={["strengths", "limits"]} rows={[
          ["dense signal, one per token", "a teacher is needed"],
          ["compute-efficient", "performance is bounded by the teacher"],
          ["no reward model, so nothing to hack", "the teacher may not cover every domain"],
        ]} />
        <Small t="With several domains, a different expert teacher can be used for each (**multi-teacher** distillation)." />
      </Card>
      <Self />
      <Card title={{ en: "The whole session in one table" }}>
        <Table head={["method", "noise", "token credit", "step size", "extra training"]} rows={[
          ["REINFORCE", "high", "none", "unlimited", "none"],
          ["PPO", "value baseline", "yes", "clip, KL", "value model"],
          ["GRPO", "group baseline", "none", "clip, KL", "none"],
          ["on-policy distillation", "teacher signal", "yes", "bounded by teacher", "none"],
        ]} />
        <Small t="PPO, GRPO and REINFORCE can also use a reward model, trained beforehand." />
      </Card>
    </>
  );
}
