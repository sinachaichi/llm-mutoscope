import { useState } from "react";
import { Card, l, Rich, Tex, Walkthrough } from "../../components/ui";
import { speculative } from "../../lib/systems";
import { P, Range, Small } from "../llms/kit";
import { Chip, Flow, Stack, Table } from "../rl/parts";

const WORDS = ["is", "cute", "and", "smart"];
function Verify({ i }: { i: number }) {
  return (
    <Stack>
      <div className="small">draft model: small and fast, one token at a time</div>
      <Flow>{WORDS.map((w, k) => <Chip key={w} tone="c" dim={i === 0 && k > 0}>{w}</Chip>)}</Flow>
      <div className="small muted" style={{ visibility: i >= 2 ? "visible" : "hidden" }}>↓ all checked in one pass by the target model</div>
      <div style={{ visibility: i >= 2 ? "visible" : "hidden" }}>
        <Flow>{WORDS.map((w, k) => <Chip key={w} tone={k < 2 ? "a" : "b"} dim={i >= 3 && k > 2}>{w} {k < 2 ? "✓" : k === 2 ? "✗" : ""}</Chip>)}</Flow>
      </div>
      <div style={{ visibility: i >= 3 ? "visible" : "hidden" }}><Chip tone="a">resample here, then continue: “is cute so …”</Chip></div>
    </Stack>
  );
}

const TOK = ["cute", "soft", "big"];
const TARGET = [0.6, 0.3, 0.1];
const START = [0.2, 0.3, 0.5];
function Exact() {
  const [a, setA] = useState(0);
  const draft = START.map((d, i) => d * (1 - a) + TARGET[i] * a);
  const r = speculative(draft, TARGET);
  const bar = (v: number, tone: string, base = 0) => <div style={{ position: "absolute", top: 0, bottom: 0, left: `${base * 100}%`, width: `${v * 100}%`, background: tone }} />;
  return (
    <Card title={{ en: "Try it: the output follows the target exactly" }} note={{ en: "Made-up probabilities for three tokens; the result of the rule is computed exactly." }}>
      <P t="For a drafted token $x$: accept it with probability $\min\big(1,\tfrac{T(x)}{D(x)}\big)$. If rejected, sample from what the draft under-served:" />
      <Tex block>{"P_{\\text{reject}}(x)\\propto\\max\\big(0,\\,T(x)-D(x)\\big)"}</Tex>
      {TOK.map((t, i) => (
        <div key={t} dir="ltr" style={{ margin: "10px 0" }}>
          <div className="small"><b>{t}</b>: draft {draft[i].toFixed(2)}, target {TARGET[i].toFixed(2)}, result {r.output[i].toFixed(2)}</div>
          <div style={{ position: "relative", height: 8, background: "var(--bg)", marginBottom: 3 }}>{bar(draft[i], "var(--accent3)")}</div>
          <div style={{ position: "relative", height: 14, background: "var(--bg)" }}>
            {bar(r.accepted[i], "var(--accent)")}
            {bar(r.rejected[i], "var(--accent2)", r.accepted[i])}
            <div style={{ position: "absolute", top: -3, bottom: -3, left: `calc(${TARGET[i] * 100}% - 1px)`, width: 2, background: "var(--ink)" }} />
          </div>
        </div>
      ))}
      <div className="row small" dir="ltr"><Chip tone="c">draft (thin bar)</Chip><Chip tone="a">from accepted drafts</Chip><Chip tone="b">from resampling</Chip><Chip>black mark: target</Chip></div>
      <Range label="how well the draft imitates the target" value={a} min={0} max={1} step={0.05} onChange={setA} show={a.toFixed(2)} />
      <p style={{ marginBottom: 0 }}><Rich text={`Accepted **${(r.acceptRate * 100).toFixed(0)}%** of the time. The result always equals the target.`} /></p>
    </Card>
  );
}

export function Speculative08() {
  return (
    <>
      <Card>
        <P t="Generating tokens one by one is slow, but **checking** finished tokens is fast, because it happens in parallel. **Speculative decoding** puts these two facts together." last />
      </Card>
      <Walkthrough
        steps={[
          { text: l("A small **draft** model writes the next token…") },
          { text: l("…and a few more.") },
          { text: l("The big **target** model reads them all at once and judges each: keep it, or not.") },
          { text: l("At the first rejection, a replacement is sampled and everything drafted after it is thrown away. Accepted tokens cost only one target pass together. If **all** are accepted, that pass also gives one extra token for free.") },
        ]}
        render={(i) => <Verify i={i} />}
      />
      <Exact />
      <Card title={{ en: "Why it equals the target" }}>
        <P t="Add the two ways a token $x$ can come out: drafted and accepted, or produced after a rejection:" />
        <Tex block>{"\\begin{aligned}P(x)&=\\underbrace{\\min\\big(D(x),T(x)\\big)}_{\\text{accepted}}\\\\&\\quad+\\underbrace{\\max\\big(0,\\,T(x)-D(x)\\big)}_{\\text{after a rejection}}\\\\&=T(x)\\end{aligned}"}</Tex>
        <Small t="The second term is exact because the chance of rejecting, $1-\sum_x\min(D,T)$, equals $\sum_x\max(0,T-D)$, which cancels the normalisation." />
      </Card>
      <Card title={{ en: "A draft model that agrees more" }}>
        <Table head={["method", "idea"]} rows={[
          ["knowledge distillation", "train the small model to copy the big one's next-token probabilities"],
          ["multi-token prediction (MTP)", "one model with extra heads that predict tokens t+2, t+3, … as the draft; the first head verifies"],
        ]} />
        <Small t="It pays off when the draft is much faster than the target **and** rarely rejected." />
      </Card>
      <Card title={{ en: "The session on one page" }}>
        <Table head={["method", "helps it fit", "helps it be fast"]} rows={[
          ["FlashAttention", "no n × n matrix", "fewer HBM trips"],
          ["data and model parallelism, ZeRO", "spread over GPUs", "work in parallel"],
          ["KV cache", "costs memory", "no repeated work"],
          ["PagedAttention, GQA, MLA", "smaller, tidier cache", "more requests together"],
          ["speculative decoding, MTP", "", "several tokens per pass"],
        ]} />
      </Card>
    </>
  );
}
