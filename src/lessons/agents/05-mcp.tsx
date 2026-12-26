import { useState } from "react";
import { Card, l, Walkthrough } from "../../components/ui";
import { connectors } from "../../lib/agents";
import { P, Range, Small } from "../llms/kit";
import { Bar, Chip, Flow, Stack, Table } from "../rl/parts";

const TOOLS = ["set_temperature", "my_position", "order_food", "get_drive", "list_files", "get_weather", "search", "resolve_id", "play_music", "get_time", "calculate", "find_teddy_bear", "get_doc", "fetch_data"];

function Router({ i }: { i: number }) {
  const pick = ["my_position", "find_teddy_bear"];
  return (
    <Stack>
      <Chip tone="b">“Find a bear near me!”</Chip>
      <Flow>{TOOLS.map((t) => <Chip key={t} tone={i > 0 && pick.includes(t) ? "c" : undefined} dim={i > 0 && !pick.includes(t)}><code>{t}</code></Chip>)}</Flow>
      <div className="small muted">↓</div>
      <Chip tone="a" dim={i < 2}>LLM sees only the selected tools</Chip>
    </Stack>
  );
}

function Count() {
  const [a, setA] = useState(4);
  const [t, setT] = useState(5);
  const c = connectors(a, t);
  const max = connectors(10, 10).direct;
  return (
    <Card title={{ en: "Try it: how many connectors must be written?" }}>
      <div className="row">
        <Range label="AI apps $N$" value={a} min={1} max={10} onChange={setA} />
        <Range label="tools $M$" value={t} min={1} max={10} onChange={setT} />
      </div>
      <Bar label="each app wires each tool" frac={c.direct / max} text={`${c.direct}`} tone="var(--accent2)" />
      <Bar label="one shared protocol" frac={c.shared / max} text={`${c.shared}`} />
      <Small t="Without a standard you write $N\times M$ connectors. With one, $N+M$: each app speaks the protocol once, each tool offers it once." />
    </Card>
  );
}

export function Mcp05() {
  return (
    <>
      <Card title={{ en: "Many tools cause conflicts" }}>
        <Table head={["request", "two tools that both look right"]} rows={[
          ["“Show me my teddy bear's morning routine.”", <><code>get_drive</code> and <code>get_doc</code> do nearly the same. A harmless clash.</>],
          ["“Can you find me my teddy bear?”", <><code>list_files</code> returns a picture, <code>find_teddy_bear</code> finds the real bear. A real problem.</>],
        ]} />
        <P t="Even without any clash, a very long list of tools fills the context and performance drops." last />
      </Card>
      <Walkthrough
        steps={[
          { text: l("A model given every tool must pick from all of them.") },
          { text: l("A small **router** first selects the likely tools, using the question and what it knows: the conversation, memory, user profile, settings.") },
          { text: l("Only those descriptions go to the main model. Less confusion, fewer tokens.") },
        ]}
        render={(i) => <Router i={i} />}
      />
      <Card title={{ en: "Model Context Protocol (MCP)" }}>
        <P t="Every app writing its own version of every tool is wasted work. **MCP** is a standard way to connect tools and data to LLM apps." last />
      </Card>
      <Count />
      <Card title={{ en: "Who is who" }}>
        <Flow>
          <Chip tone="b">MCP host (the AI app, for the user)</Chip><span>contains</span><Chip tone="a">MCP client</Chip><span>⇄</span><Chip tone="c">MCP server</Chip>
        </Flow>
        <Table head={["a server offers", "example: a book provider"]} rows={[
          ["tools (functions)", "find a title, recommend a book"],
          ["prompts (ready templates)", "“recommend by my taste”"],
          ["resources (data)", "personal collection, top books"],
        ]} />
      </Card>
    </>
  );
}
