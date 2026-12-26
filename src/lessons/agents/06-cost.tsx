import { useState } from "react";
import { Card, l, Walkthrough } from "../../components/ui";
import { promptCost, type PromptPart } from "../../lib/agents";
import { P, Pill, Range, Small } from "../llms/kit";
import { Bar, Chip, Flow, Stack } from "../rl/parts";

const ORDERS = [
  ["prompt", "tools", "context"],
  ["prompt", "context", "tools"],
  ["tools", "context", "prompt"],
] as const;
const NAME = { prompt: "user prompt", tools: "tool definitions", context: "user context" };
const TOKENS = { prompt: 50, tools: 3000, context: 500 };

function Order() {
  const [o, setO] = useState(0);
  const [other, setOther] = useState(false);
  const [d, setD] = useState(10);
  const same = { prompt: false, context: !other, tools: true };
  const parts: PromptPart[] = ORDERS[o].map((n) => ({ name: n, tokens: TOKENS[n], same: same[n] }));
  const r = promptCost(parts, d);
  return (
    <Card title={{ en: "Try it: order the parts of the prompt" }} note={{ en: "Token counts are made up. “Cost” is counted in new input tokens: a cached token costs 1/discount of a new one." }}>
      <div className="row">
        {ORDERS.map((x, i) => <Pill key={i} on={i === o} onClick={() => setO(i)}>{x.map((n) => NAME[n].split(" ").pop()).join(" → ")}</Pill>)}
      </div>
      <div className="row" style={{ marginTop: 8 }}>
        <span className="small muted">next request comes from:</span>
        <Pill on={!other} onClick={() => setOther(false)}>the same user</Pill>
        <Pill on={other} onClick={() => setOther(true)}>another user</Pill>
      </div>
      <div className="row"><Range label="cache discount" value={d} min={10} max={40} onChange={setD} show={`${d}×`} /></div>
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

function Prefix({ i }: { i: number }) {
  return (
    <Stack>
      <div className="small muted">request 1</div>
      <Flow><Chip tone="a">tools</Chip><Chip tone="a">context</Chip><Chip tone="a">question A</Chip></Flow>
      <div className="small muted">request 2</div>
      <Flow>
        <Chip tone={i > 0 ? "c" : "a"}>tools</Chip>
        <Chip tone={i > 0 ? "c" : "a"}>context</Chip>
        <Chip tone={i > 1 ? "b" : "a"}>question B</Chip>
      </Flow>
    </Stack>
  );
}

export function Cost06() {
  return (
    <>
      <Card>
        <P t="Tool definitions are tokens, and they are sent with **every** request. Providers can **cache** text they have just processed and charge 10 to 40 times less for it. The catch: they can only reuse the **unchanged beginning** of a prompt." last />
      </Card>
      <Walkthrough
        steps={[
          { text: l("The first request is all new and is processed in full.") },
          { text: l("The second request starts the same way. That shared start is read from the cache.") },
          { text: l("From the first difference on, everything is new again, even text that was seen before.") },
        ]}
        render={(i) => <Prefix i={i} />}
      />
      <Order />
      <Card title={{ en: "Rule of thumb" }}>
        <Small t="**Put the fixed parts first**: tool definitions, then user context (date, place), then the user's question." />
      </Card>
    </>
  );
}
