import { Card, Rich } from "../../components/ui";
import { P } from "../llms/kit";
import { Chip, Flow, Stack, Table } from "../rl/parts";

const TOOLS = ["set_temperature", "my_position", "order_food", "get_drive", "list_files", "get_weather", "search", "resolve_id", "play_music", "get_time", "calculate", "find_teddy_bear", "get_doc", "fetch_data"];

function Router() {
  const pick = ["my_position", "find_teddy_bear"];
  return (
    <Stack>
      <Chip tone="b">“Find a bear near me!”</Chip>
      <Flow>{TOOLS.map((t) => <Chip key={t} tone={pick.includes(t) ? "c" : undefined} dim={!pick.includes(t)}><code>{t}</code></Chip>)}</Flow>
      <div className="small muted">↓</div>
      <Chip tone="a">the LLM sees only the selected tools</Chip>
    </Stack>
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
      <Card title={{ en: "A router picks the tools first" }}>
        <P t="A model given every tool must pick from all of them. A small **router** first selects the likely tools, using the question and what it knows: the conversation, memory, user profile, settings." />
        <Router />
        <P t="Only those descriptions go to the main model. Less confusion, fewer tokens." last />
      </Card>
      <Card title={{ en: "Model Context Protocol (MCP)" }}>
        <P t="Every app writing its own version of every tool is wasted work. **MCP** is a standard way to connect tools and data to LLM apps. With $N$ apps and $M$ tools, the number of connectors to write is:" />
        <ul style={{ margin: 0 }}>
          <li><Rich text="without a shared protocol: $N \times M$" /></li>
          <li><Rich text="with a shared protocol: $N + M$, since each app speaks the protocol once and each tool offers it once" /></li>
        </ul>
      </Card>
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
