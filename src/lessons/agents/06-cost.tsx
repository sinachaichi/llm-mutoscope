import { useState } from "react";
import { Card } from "../../components/ui";
import { promptCost, type PromptPart } from "../../lib/agents";
import { P, Pill, Small } from "../llms/kit";
import { Bar, Chip, Flow, Stack } from "../rl/parts";

const ORDERS = [
  ["prompt", "tools", "context"],
  ["prompt", "context", "tools"],
  ["tools", "context", "prompt"],
] as const;
const NAME = { prompt: "user prompt", tools: "tool definitions", context: "user context" };
const SHORT = { prompt: "prompt", tools: "tools", context: "context" };
const TOKENS = { prompt: 50, tools: 3000, context: 500 };

function Order() {
  const [o, setO] = useState(0);
  const [other, setOther] = useState(false);
  const d = 10;
  const same = { prompt: false, context: !other, tools: true };
  const parts: PromptPart[] = ORDERS[o].map((n) => ({ name: n, tokens: TOKENS[n], same: same[n] }));
  const r = promptCost(parts, d);
  return (
    <Card title={{ en: "Try it: order the parts of the prompt" }} note={{ en: "Token counts are made up. “Cost” is counted in new input tokens, with a cached token costing a tenth of a new one." }}>
      <div className="row">
        {ORDERS.map((x, i) => <Pill key={i} on={i === o} onClick={() => setO(i)}>{x.map((n) => SHORT[n]).join(" → ")}</Pill>)}
      </div>
      <div className="row" style={{ marginTop: 8 }}>
        <span className="small muted">next request comes from:</span>
        <Pill on={!other} onClick={() => setOther(false)}>the same user</Pill>
        <Pill on={other} onClick={() => setOther(true)}>another user</Pill>
      </div>
      <Flow>
        {parts.map((p, i) => {
          const hit = parts.slice(0, i + 1).every((x) => x.same);
          return <Chip key={p.name} tone={hit ? "c" : "b"}>{NAME[p.name as keyof typeof NAME]} · {p.tokens} · {hit ? "cached" : "new"}</Chip>;
        })}
      </Flow>
      <Bar label="without cache" frac={1} text={`${r.total}`} tone="var(--accent2)" />
      <Bar label="with cache" frac={r.cost / r.total} text={`${Math.round(r.cost)}`} />
    </Card>
  );
}

function Prefix() {
  return (
    <Stack>
      <div className="small muted">request 1: all new</div>
      <Flow><Chip tone="b">tools</Chip><Chip tone="b">context</Chip><Chip tone="b">question A</Chip></Flow>
      <div className="small muted">request 2: the shared start is cached</div>
      <Flow><Chip tone="c">tools · cached</Chip><Chip tone="c">context · cached</Chip><Chip tone="b">question B · new</Chip></Flow>
    </Stack>
  );
}

export function Cost06() {
  return (
    <>
      <Card>
        <P t="Tool definitions are tokens, and they are sent with **every** request. Providers can **cache** text they have just processed and often charge a tenth of the price for it, or less. The catch: they can only reuse the **unchanged beginning** of a prompt. The cache also expires after a short time, and some providers charge extra to write to it." last />
      </Card>
      <Card title={{ en: "Only the start can be reused" }}>
        <Prefix />
        <P t="The first request is processed in full. The second one starts the same way, so that shared start is read from the cache. From the first difference on, everything is new again, even text that was seen before." last />
      </Card>
      <Order />
      <Card title={{ en: "Rule of thumb" }}>
        <Small t="**Put the fixed parts first**: tool definitions, then user context (date, place), then the user's question." />
      </Card>
    </>
  );
}
