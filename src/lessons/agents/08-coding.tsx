import { useState } from "react";
import { Card } from "../../components/ui";
import { compact, type Message, type Strategy } from "../../lib/agents";
import { P, Pill, Range, Small } from "../llms/kit";
import { Bar, Chip, Flow, Table } from "../rl/parts";

const HISTORY: (Message & { text: string })[] = [
  { kind: "goal", text: "goal: fix the failing test", tokens: 400 },
  { kind: "talk", text: "plan", tokens: 500 },
  { kind: "tool", text: "search results", tokens: 3000 },
  { kind: "tool", text: "file contents", tokens: 6000 },
  { kind: "talk", text: "found the bug", tokens: 300 },
  { kind: "tool", text: "test log", tokens: 4000 },
  { kind: "talk", text: "edit the file", tokens: 700 },
  { kind: "tool", text: "new test log", tokens: 1500 },
];
const LIMIT = 16400;
const MODES: [Strategy, string][] = [["none", "nothing"], ["deletion", "deletion"], ["window", "sliding window"], ["summary", "summarization"]];
const SAY: Record<Strategy, string> = {
  none: "The window is almost full. The next tool result will not fit.",
  deletion: "Old tool outputs are removed. The talk survives, but a file must be read again if it is needed.",
  window: "Only the newest messages stay. Simple, but here even the **goal** is gone.",
  summary: "Older messages become one short note: current progress, constraints, remaining work, references.",
};

function Compaction() {
  const [s, setS] = useState<Strategy>("none");
  const [keep, setKeep] = useState(3);
  const r = compact(HISTORY, s, keep);
  return (
    <Card title={{ en: "Try it: make room in the context window" }} note={{ en: "An illustrative session of a coding agent with a small window of 16,400 tokens." }}>
      <div className="row">{MODES.map(([m, n]) => <Pill key={m} on={m === s} onClick={() => setS(m)}>{n}</Pill>)}</div>
      {s !== "none" && <div className="row"><Range label="newest messages always kept" value={keep} min={1} max={6} onChange={setKeep} /></div>}
      <Flow>
        {r.note > 0 && <Chip tone="c">summary note · {r.note}</Chip>}
        {HISTORY.map((m, i) => (
          <Chip key={i} tone={r.kept[i] ? (m.kind === "tool" ? "b" : "a") : undefined} dim={!r.kept[i]}>{m.text} · {m.tokens}</Chip>
        ))}
      </Flow>
      <Bar label="window used" w={90} frac={r.tokens / LIMIT} text={r.tokens.toLocaleString("en-US")} tone={r.tokens / LIMIT > 0.9 ? "var(--accent2)" : "var(--accent)"} />
      <Small t={SAY[s]} />
    </Card>
  );
}

export function Coding08() {
  return (
    <>
      <Card title={{ en: "The window fills up" }}>
        <P t="An agent adds a plan, a call and a result at every step. Long tasks fill the context window, so the harness must **compact** it." last />
      </Card>
      <Compaction />
      <Card title={{ en: "Memory: what stays" }}>
        <Table head={["kind", "where it lives", "example"]} rows={[
          ["short term", "the context window of this conversation", "“Who is next door?” → “Teddy.”"],
          ["long term", "outside the model, found again by RAG or a memory tool", "weeks later: “Gift ideas?” → “A teddy bear!”"],
        ]} />
      </Card>
      <Card title={{ en: "A coding agent" }}>
        <Flow><Chip tone="b">your task</Chip><span>→</span><Chip tone="a">model in a loop</Chip><span>⇄</span><Chip tone="c">read, search, edit, run</Chip></Flow>
        <Table head={["piece", "purpose"]} rows={[
          ["permissions", "you approve risky actions, or some are auto-approved"],
          ["agentic retrieval", "the agent searches the code itself, step by step, often with grep"],
          [<code key="a">AGENTS.md</code>, "a file in the project that says how the agent should behave there"],
          ["skills", "saved recipes (prompt or procedure), loaded when a task needs them"],
        ]} />
        <Small t="Examples: Claude Code, Codex, Cursor, Antigravity, and open ones such as Pi and Hermes Agent. A related use is **computer use**: the agent looks at the screen and operates the mouse and keyboard." />
      </Card>
      <Card title={{ en: "More than one agent" }}>
        <div className="small muted">Subagents: each gets one task and reports back. They do not talk to each other.</div>
        <Flow><Chip tone="a">main agent</Chip><span>→</span><Chip>subagent 1</Chip><Chip>subagent 2</Chip><Chip>subagent 3</Chip></Flow>
        <div className="small muted" style={{ marginTop: 12 }}>Agent team: the helpers are teammates that can message each other.</div>
        <Flow><Chip tone="a">lead</Chip><span>⇄</span><Chip tone="b">teammate 1</Chip><span>⇄</span><Chip tone="b">teammate 2</Chip></Flow>
      </Card>
      <Card title={{ en: "Power cuts both ways" }}>
        <P t="An agent that can run code and use the network can do impressive work, and can also do real damage when it goes wrong. Limit what it may touch, review important actions, and keep logs." last />
      </Card>
    </>
  );
}
