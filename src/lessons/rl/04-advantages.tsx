import { Card, l, Rich, Tex, Walkthrough } from "../../components/ui";
import { tokenAdvantages } from "../../lib/rl";
import { P, Small } from "../llms/kit";
import { Chip, Flow, Stack, Table } from "./parts";

const TOKENS = ["In", "the", "box", "."];
const VALUES = [0.6, 0.7, 0.95, 1];

function Values({ i }: { i: number }) {
  return (
    <Stack>
      <Flow>
        {["Teddy", "is", "in", "a", "box.", "Where", "is", "Teddy?"].map((t, k) => <Chip key={k}>{t}</Chip>)}
      </Flow>
      <div className="small muted">↓ the model writes</div>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(4, minmax(56px, 90px))", gap: 8, alignItems: "end" }}>
        {TOKENS.map((t, k) => {
          const on = k < i;
          return (
            <div key={t} style={{ textAlign: "center", opacity: on ? 1 : 0.2 }}>
              <div className="small">{on ? VALUES[k].toFixed(2) : "?"}</div>
              <div style={{ height: 130, display: "flex", alignItems: "flex-end", justifyContent: "center" }}>
                <div style={{ width: 34, height: on ? `${VALUES[k] * 100}%` : 4, background: k === 2 && i >= 3 ? "var(--accent2)" : "var(--accent)", borderRadius: 4, transition: "height .4s" }} />
              </div>
              <Chip tone={k === 2 && i >= 3 ? "b" : "a"}>{t}</Chip>
            </div>
          );
        })}
      </div>
      <div className="small muted">bar = expected final reward after this token</div>
    </Stack>
  );
}

function Advantage() {
  const adv = tokenAdvantages(0.5, VALUES);
  return (
    <Card title={{ en: "The advantage of each token" }} note={{ en: "The values are illustrative, including the 0.50 before the first answer token. The real computation is more refined than a single difference." }}>
      <P t="An **advantage** asks: compared with what we expected, how much better did things get? In its simplest form, it is the value with the token minus the value without it:" />
      <Tex block>{"A(x,y_{<t},y_t)\\;\\approx\\;V(x,y_{\\le t})-V(x,y_{<t})"}</Tex>
      <Table head={["token", "value before", "value after", "advantage"]} rows={TOKENS.map((t, k) => [<code>{t}</code>, (k === 0 ? 0.5 : VALUES[k - 1]).toFixed(2), VALUES[k].toFixed(2), "+" + adv[k].toFixed(2)])} />
      <Small t="The token `box` carries the answer, so it gets the largest share of the credit. That is exactly the token-level signal that was missing." />
    </Card>
  );
}

export function Advantages04() {
  return (
    <>
      <Card>
        <P t="**PPO**, Proximal Policy Optimization, combines two ideas on top of plain policy gradients: it learns from **advantages** instead of raw rewards (an idea that is older than PPO), and it does **not let the policy move too far**. This lesson covers the first idea, the next one the second." last />
      </Card>
      <Walkthrough
        steps={[
          { text: l("A prompt, and the answer the model writes. The final answer is correct and earns a reward of $+1$.") },
          { text: l("A **value function** looks at a partial answer and predicts the final reward, if the model kept sampling from here. After `In`: 0.60.") },
          { text: l("After `In the`: 0.70. A small step up.") },
          { text: l("After `In the box`: 0.95. A big jump: this token is what made the answer right.") },
          { text: l("The final `.` brings it to 1.00.") },
        ]}
        render={(i) => <Values i={i} />}
      />
      <Advantage />
      <Card title={{ en: "Where the value function comes from" }}>
        <Tex block>{"V^\\pi(x,y_{<t})=\\mathbb{E}_\\pi\\big[R_{\\text{future}}\\;\\big|\\;x,\\,y_{<t}\\big]"}</Tex>
        <Flow>
          <Chip>shared model body</Chip>
          <span>→</span>
          <Chip tone="a">policy head: next token</Chip>
          <Chip tone="c">value head: one number</Chip>
        </Flow>
        <Small t="It is trained **together with** the policy: it must predict the rewards of the policy as it is now. Its label is the reward of the finished answer." />
      </Card>
      <Card title={{ en: "Good to know" }}>
        <P t="A token can also help later, by setting up good next tokens. **Generalized advantage estimation (GAE)** also looks at how future values turn out and passes part of that credit back." />
        <p style={{ marginBottom: 0 }}><Rich text="So the objective changes from $\mathbb{E}_t[R_t]$ to $\mathbb{E}_t[\rho_t(\theta)\,A_t]$: advantages, reweighted because the batch was written by $\pi_{\text{old}}$." /></p>
      </Card>
    </>
  );
}
