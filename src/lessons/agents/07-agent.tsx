import { Card, l, Walkthrough } from "../../components/ui";
import { P, Small } from "../llms/kit";
import { Chip, Flow, Stack, Table } from "../rl/parts";

const TRACE: [string, "a" | "b" | "c", string][] = [
  ["input", "b", "My teddy bear is cold. Please do something."],
  ["observe", "a", "The room may be cold, but its temperature is unknown."],
  ["plan", "a", "Find the room temperature."],
  ["act", "c", "get_current_room_temperature()"],
  ["observe", "a", "65°F, about 5°F below average."],
  ["plan", "a", "Raise it by 5°F."],
  ["act", "c", "increase_temperature(value=5)"],
  ["observe", "a", "Thermostat is at 70°F. That should be enough."],
  ["output", "b", "It is now 70°F. Your teddy bear should soon feel warmer."],
];

function Trace({ i }: { i: number }) {
  return (
    <Stack>
      <div style={{ width: "100%", display: "flex", flexDirection: "column", gap: 6 }}>
        {TRACE.map(([k, tone, text], j) => (
          <div key={j} style={{ display: "flex", gap: 8, alignItems: "center", opacity: j <= i ? 1 : 0.15, transition: "opacity .3s" }}>
            <span className="small muted" style={{ width: 62, flex: "none" }}>{k}</span>
            <Chip tone={tone}>{k === "act" ? <code style={{ overflowWrap: "anywhere" }}>{text}</code> : text}</Chip>
          </div>
        ))}
      </div>
    </Stack>
  );
}

export function Agent07() {
  return (
    <>
      <Card title={{ en: "Agent = model + harness" }}>
        <div style={{ border: "2px dashed var(--axis)", borderRadius: 12, padding: 14, textAlign: "center" }}>
          <div className="small muted">harness</div>
          <Flow><Chip>tools</Chip><Chip>loop of actions</Chip><Chip>compaction</Chip><Chip>memory</Chip><Chip>prompts</Chip><Chip>guardrails</Chip></Flow>
          <Chip tone="a"><b>model</b></Chip>
        </div>
        <P t="The **harness** is all the code around the model that lets it work towards a goal over many steps." last />
      </Card>
      <Card title={{ en: "The loop: ReAct = Reason + Act" }}>
        <Flow><Chip tone="b">input</Chip><span>→</span><Chip tone="a">observe</Chip><span>→</span><Chip tone="a">plan</Chip><span>→</span><Chip tone="c">act</Chip><span>↺ repeat, then</span><Chip tone="b">output</Chip></Flow>
        <Small t="**Observe**: sum up what is known. **Plan**: decide what to do next. **Act**: call a tool or search documents. The input can be a user message or an event, such as a sensor crossing a limit." />
      </Card>
      <Walkthrough
        steps={[
          "A request arrives.",
          "**Observe**: what is known, and what is missing?",
          "**Plan**: get the missing fact.",
          "**Act**: call a tool.",
          "**Observe** the result. The loop starts again.",
          "**Plan** the fix.",
          "**Act**.",
          "**Observe**: the goal looks reached, so the loop can stop.",
          "**Output**. From outside, all of this looks like one “thermostat agent”.",
        ].map((t) => ({ text: l(t) }))}
        render={(i) => <Trace i={i} />}
      />
      <Card title={{ en: "Many agents talking: A2A" }}>
        <Flow><Chip tone="a">occupancy agent</Chip><span>⇄</span><Chip tone="b">thermostat agent</Chip><span>⇄</span><Chip tone="c">air quality agent</Chip></Flow>
        <Flow><Chip tone="a">energy management agent</Chip><span>⇄</span><Chip tone="b">thermostat agent</Chip></Flow>
        <P t="**Agent2Agent (A2A)** is a standard for agents to find and ask each other. MCP connects a model to **tools**; A2A connects **agents** to agents." />
        <Table head={["part", "what it holds"]} rows={[
          [<code key="s">AgentSkill</code>, "one thing the agent can do: id, description, examples"],
          [<code key="c">AgentCard</code>, "its public profile: name, address, version, list of skills"],
          [<code key="e">AgentExecutor</code>, "the code that runs or cancels a task"],
        ]} />
      </Card>
    </>
  );
}
