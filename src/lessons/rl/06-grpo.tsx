import { useState } from "react";
import { Card, l, Rich, Tex, Walkthrough } from "../../components/ui";
import { advantages } from "../../lib/train";
import { P, Pill, Small } from "../llms/kit";
import { Chip, Stack, Table } from "./parts";

const OUT = ["Kitchen", "Room", "Kitchen", "Garden"];
const R = [1, 0, 1, 0];
function Group({ i }: { i: number }) {
  const adv = advantages(R);
  return (
    <Stack>
      <Chip>prompt: the box with Teddy moves to the kitchen. Where is Teddy?</Chip>
      <div className="small muted">↓ sample G = 4 answers at temperature &gt; 0</div>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(105px, 1fr))", gap: 8, width: "100%", maxWidth: 520, textAlign: "center" }}>
        {OUT.map((o, k) => (
          <div key={k} style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <Chip tone={i >= 3 ? (adv[k] > 0 ? "a" : "b") : undefined} dim={i < 1}>{o}</Chip>
            <span className="small" style={{ visibility: i >= 2 ? "visible" : "hidden" }}>reward {R[k]}</span>
            <span className="small" style={{ visibility: i >= 3 ? "visible" : "hidden" }}><b>A = {adv[k] > 0 ? "+" : ""}{adv[k].toFixed(2)}</b></span>
            <span className="small" style={{ visibility: i >= 4 ? "visible" : "hidden" }}>{adv[k] > 0 ? "more likely ↑" : "less likely ↓"}</span>
          </div>
        ))}
      </div>
    </Stack>
  );
}

function Play() {
  const [ok, setOk] = useState([true, false, false, false]);
  const r = ok.map((x) => (x ? 1 : 0));
  const adv = advantages(r);
  const mean = r.reduce<number>((s, x) => s + x, 0) / r.length;
  return (
    <Card title={{ en: "Try it: the group is the baseline" }}>
      <P t="Mark which of the four answers are correct:" />
      <div className="row" dir="ltr">{ok.map((x, i) => <Pill key={i} on={x} onClick={() => setOk(ok.map((y, j) => (j === i ? !y : y)))}>answer {i + 1} {x ? "✓" : "✗"}</Pill>)}</div>
      <Tex block>{"\\hat A_i=\\frac{R(q,o_i)-\\mathrm{mean}\\big(R(q,o_1),\\dots,R(q,o_G)\\big)}{\\mathrm{std}\\big(R(q,o_1),\\dots,R(q,o_G)\\big)}"}</Tex>
      <Table head={["", "1", "2", "3", "4"]} rows={[["reward", ...r], ["advantage", ...adv.map((a) => (a > 0 ? "+" : "") + a.toFixed(2))]]} />
      <p style={{ marginBottom: 0 }}><Rich text={`Group mean **${mean.toFixed(2)}**.${adv.every((a) => a === 0) ? " All answers are equal, so this prompt teaches nothing." : mean <= 0.25 ? " A rare success gets a large push." : ""}`} /></p>
    </Card>
  );
}

export function Grpo06() {
  return (
    <>
      <Card>
        <P t="**GRPO**, Group Relative Policy Optimization, keeps the advantages and the limits of PPO, but drops the value model. To know what reward to expect for a prompt, it simply **asks the model several times**." last />
      </Card>
      <Walkthrough
        steps={[
          { text: l("Take one prompt.") },
          { text: l("The model writes a **group** of $G$ answers. Randomness in sampling makes them differ.") },
          { text: l("Each answer gets a reward, from a checker or from a reward model.") },
          { text: l("Subtract the group mean and divide by the standard deviation: that is the **advantage** of each answer.") },
          { text: l("Update the policy: above-average answers become more likely, below-average ones less.") },
        ]}
        render={(i) => <Group i={i} />}
      />
      <Play />
      <Card title={{ en: "The full objective" }}>
        <Tex block>{"J=\\mathbb{E}\\Big[\\frac1G\\sum_{i=1}^{G}\\frac{1}{|o_i|}\\sum_{t=1}^{|o_i|}\\Big\\{\\underbrace{\\min\\big(\\rho_{i,t}\\hat A_i,\\;\\mathrm{clip}(\\rho_{i,t},1-\\epsilon,1+\\epsilon)\\hat A_i\\big)}_{\\text{stay near }\\pi_{\\text{old}}}-\\underbrace{\\beta\\,\\mathrm{KL}\\big(\\pi_\\theta\\|\\pi_{\\text{ref}}\\big)}_{\\text{stay near }\\pi_{\\text{ref}}}\\Big\\}\\Big]"}</Tex>
        <Small t="$G$ answers per prompt, $|o_i|$ tokens in answer $i$. Every token of an answer usually shares the same advantage $\hat A_i$." />
      </Card>
      <Card title={{ en: "PPO next to GRPO" }}>
        <Table head={["", "PPO", "GRPO"]} rows={[
          ["answers per prompt", "one", "a group of G"],
          ["advantage", "per token, from a value function", "per answer, from the group"],
          ["KL penalty", "often inside the advantage", "often in the objective"],
          ["ratio and clipping", "yes", "yes"],
          ["models being trained", "policy and value model", "policy only"],
          ["frozen models", "reference, reward model", "reference, reward model (optional)"],
        ]} />
      </Card>
    </>
  );
}
