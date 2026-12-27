import { Card, l, Walkthrough } from "../../components/ui";
import { P, Small } from "../llms/kit";
import { Chip, Flow, Stack, Table } from "../rl/parts";

function Call({ i }: { i: number }) {
  return (
    <Stack>
      <Flow><Chip tone="b">“Find a bear near me!”</Chip><Chip dim={i > 0}>+ list of functions</Chip><Chip dim={i > 0}>+ your location: (37.42, -122.17)</Chip></Flow>
      <div className="small muted">↓ LLM</div>
      <Chip tone="a" dim={i < 1}><code>find_teddy_bear(location=(37.42, -122.17))</code></Chip>
      <div className="small muted">↓ your program runs it</div>
      <Chip tone="c" dim={i < 2}><code>{'{"name": "Teddy", "distance_meters": 4.0}'}</code></Chip>
      <div className="small muted">↓ LLM reads the result</div>
      <Chip tone="b" dim={i < 3}>“A happy Teddy is in the room next door!”</Chip>
    </Stack>
  );
}

const CODE = `def find_teddy_bear(location: tuple[float, float]) -> TeddyBearInfo:
    """
    Finds the nearest teddy bear to the given GPS coordinates.

    Parameters:
        location: (latitude, longitude) of the user.

    Returns:
        TeddyBearInfo: name, distance, mood, message.
    """
    ...`;

export function Tools04() {
  return (
    <>
      <Card>
        <P t="RAG can only give the model **text that already exists**. To find a bear near you, something must read your position and ask a live inventory. That needs a **tool**: a function the model can ask to have run." />
        <Table head={["setup", "“Find a bear near me!”"]} rows={[
          ["LLM alone", "Sorry, I don't know."],
          ["LLM + RAG", "Not sure, but check at the library. (an old note)"],
          ["LLM + tools", "A happy Teddy is in the room next door!"],
        ]} />
      </Card>
      <Walkthrough
        steps={[
          { text: l("The prompt holds the question **and a description of the available functions**, plus facts your program knows, such as the user's location.") },
          { text: l("**1.** The model does not run anything. It writes which function to call, with which arguments.") },
          { text: l("**2.** Your program makes the call to the backend and gets data back.") },
          { text: l("**3.** The data goes back to the model, which writes the answer.") },
        ]}
        render={(i) => <Call i={i} />}
      />
      <Card title={{ en: "What the model is shown about a function" }}>
        <pre dir="ltr" style={{ overflowX: "auto", fontSize: ".82rem" }}><code>{CODE}</code></pre>
        <Small t="A descriptive name, typed arguments and a clear description. The body can be any backend call; the model never needs to see it." />
      </Card>
      <Card title={{ en: "Teaching a model to use a tool" }}>
        <Table head={["method", "how"]} rows={[
          ["fine-tuning (SFT)", "train on examples of both parts: question → function call, and history + result → answer"],
          ["prompting", "add a detailed explanation of how and when to use the function"],
        ]} />
        <P t="A good explanation can be written by a strong reasoning model: give it pairs of **question and expected answer**, compare with what actually happens (a wrong city, “the backend returned nothing”), and let it improve the text." last />
      </Card>
    </>
  );
}
