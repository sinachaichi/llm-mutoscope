import { useState } from "react";
import { Card, l, Rich, Walkthrough } from "../../components/ui";
import { cacheSlots } from "../../lib/systems";
import { P, Range, Small } from "../llms/kit";
import { Bar, Chip, Flow, Stack } from "../rl/parts";

const WORDS = ["A", "cute", "teddy bear", "is"];
function Cache({ i }: { i: number }) {
  return (
    <Stack>
      <div className="small">query of the newest token</div>
      <Chip tone="b">q of “{WORDS[i]}”</Chip>
      <div className="small muted">attends to</div>
      <div className="small">cached keys and values</div>
      <Flow>{WORDS.map((w, k) => <Chip key={w} tone={k === i ? "c" : k < i ? "a" : undefined} dim={k > i}>k, v of “{w}”{k === i ? " (new)" : ""}</Chip>)}</Flow>
    </Stack>
  );
}

const REQS = [{ prompt: 12, output: 6 }, { prompt: 20, output: 30 }, { prompt: 8, output: 3 }];
const COL = ["var(--accent)", "var(--accent2)", "var(--accent3)"];
function Paged() {
  const [max, setMax] = useState(64);
  const [b, setB] = useState(16);
  const c = cacheSlots(REQS, max, b);
  const row = (name: string, len: (r: (typeof REQS)[number]) => number) => (
    <div style={{ margin: "12px 0" }} dir="ltr">
      <div className="small muted">{name}</div>
      <div style={{ display: "flex", flexWrap: "wrap", gap: 2 }}>
        {REQS.flatMap((r, k) => Array.from({ length: len(r) }, (_, j) => (
          <div key={k + "-" + j} style={{ width: 8, height: 16, borderRadius: 2, border: `1px solid ${COL[k]}`, background: j < r.prompt + r.output ? COL[k] : "transparent" }} />
        )))}
      </div>
    </div>
  );
  return (
    <Card title={{ en: "Try it: reserve everything, or hand out blocks" }} note={{ en: "Three requests (prompt and actual answer lengths are made up). One cell is the cache of one token; filled = really used." }}>
      <P t="A provider does not know how long an answer will be. The simple way **reserves the maximum** for every request." />
      {row("reserved for the longest possible answer", (r) => r.prompt + max)}
      {row(`blocks of ${b} tokens, given out as needed`, (r) => Math.ceil((r.prompt + r.output) / b) * b)}
      <div className="row">
        <Range label="maximum answer length" value={max} min={32} max={128} step={8} onChange={setMax} />
        <Range label="block size $B$" value={b} min={1} max={32} step={1} onChange={setB} />
      </div>
      <Bar label="memory used well, reserved" frac={c.used / c.reserved} text={`${((c.used / c.reserved) * 100).toFixed(0)}%`} tone="var(--accent2)" />
      <Bar label="memory used well, blocks" frac={c.used / c.paged} text={`${((c.used / c.paged) * 100).toFixed(0)}%`} />
      <Small t="**PagedAttention** keeps a lookup table that says where each block of a request lives, so blocks need not be next to each other. Small $B$: less waste but a bigger table. Large $B$: the waste returns. A typical value is $B=16$." />
    </Card>
  );
}

export function KvCache06() {
  return (
    <>
      <Card>
        <P t="While decoding, each new token attends to all earlier ones. Their keys and values do not change, so we **keep them** instead of computing them again. This is the **KV cache**." last />
      </Card>
      <Walkthrough
        steps={[
          { text: l("First token: compute its key and value and put them in the cache.") },
          { text: l("Next token: only **its** key and value are new. The old ones are read from the cache.") },
          { text: l("The new query attends to everything cached.") },
          { text: l("The cache grows by one entry per token, per layer. It saves work but costs memory.") },
        ]}
        render={(i) => <Cache i={i} />}
      />
      <Card title={{ en: "Caching you can see on a price list" }}>
        <p style={{ marginBottom: 0 }}><Rich text="Providers can also keep the cache of text they have already processed, such as earlier turns of a chat or a system prompt. Such **cached input** often costs a tenth of the price of new input, or less." /></p>
      </Card>
      <Paged />
    </>
  );
}
