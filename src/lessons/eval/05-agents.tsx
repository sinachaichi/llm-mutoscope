import { Card } from "../../components/ui";
import { P, Small } from "../llms/kit";
import { Chip, Flow, Table } from "../rl/parts";

export function AgentEval05() {
  return (
    <>
      <Card>
        <P t="An agent goes round its loop many times, and every tool step can break. So we find **which part** failed. A tool step has three parts:" />
        <Flow><Chip tone="a">1. choose the call</Chip><span>→</span><Chip tone="b">2. run the tool</Chip><span>→</span><Chip tone="c">3. write the answer</Chip></Flow>
      </Card>
      <Card title={{ en: "1. The call is wrong" }}>
        <Table head={["symptom", "likely cause → remedy"]} rows={[
          ["answers without using a tool", "router missed it → retrain the router. Model does not know the tool → fine-tune or improve the tool's description"],
          [<>invents a tool: <code>find_bear()</code></>, "weak model → upgrade. Illogical names → change the API. Unclear instructions → rewrite them"],
          [<>wrong tool: <code>send_message()</code> to ask for a bear</>, "router or model choice → retrain, or improve the description"],
          [<>wrong argument: location <code>(0, 0)</code></>, "the value is not available → add a helper tool or put it in the context"],
        ]} />
      </Card>
      <Card title={{ en: "2. The tool fails" }}>
        <Table head={["symptom", "remedy"]} rows={[
          ["returns a wrong value or an error", "fix the tool"],
          ["returns nothing, and the model then invents an answer", "always return something meaningful, even an empty result"],
        ]} />
      </Card>
      <Card title={{ en: "3. The answer is wrong" }}>
        <Flow><Chip tone="b">tool: found “Teddy”</Chip><span>→</span><Chip>answer: “Didn't find any bear!”</Chip></Flow>
        <Table head={["cause", "remedy"]} rows={[
          ["weak grounding (not sticking to the given facts)", "a better model for this step"],
          ["the tool output floods the context", "return less"],
          ["the output is hard to read", "give it a clear, descriptive format"],
        ]} />
        <Small t="Fixing agents takes patience: the fault can be in the model, in the context, in the design of the tool or in the tool itself." />
      </Card>
      <Card title={{ en: "How long a task can agents finish?" }}>
        <P t="The **X% time horizon**: the length of the tasks, measured in the time a human expert needs, that an agent completes with X% success. It has been growing steadily." />
        <Small t="Example: a 50% time horizon of 2 hours means the agent succeeds half of the time on tasks an expert does in 2 hours." />
      </Card>
    </>
  );
}
