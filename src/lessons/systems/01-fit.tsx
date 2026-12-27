import { Card, Tex } from "../../components/ui";
import { P, Small } from "../llms/kit";
import { Flow, Stack, Table } from "../rl/parts";

function Gpu() {
  const box = (title: string, lines: string[], tone: string) => (
    <div style={{ border: `2px solid ${tone}`, background: `color-mix(in srgb, ${tone} 14%, var(--panel))`, borderRadius: 12, padding: "10px 14px", textAlign: "center" }}>
      <b>{title}</b>
      {lines.map((x) => <div key={x} className="small">{x}</div>)}
    </div>
  );
  return (
    <Stack>
      <div className="small muted">one GPU</div>
      {box("HBM: high bandwidth memory", ["beside the compute chip", "about 100 GB", "big but slower"], "var(--accent2)")}
      <div className="small">↕ a few TB/s: the narrow door</div>
      <Flow>
        {box("SRAM", ["on the chip", "about 100 MB", "small but fast"], "var(--accent3)")}
        {box("compute units", ["thousands of cores", "about 1,000 TFLOPS"], "var(--accent)")}
      </Flow>
    </Stack>
  );
}

const SIZES = [1, 8, 70, 100, 400];
function Fits() {
  const gpus = (gb: number) => Math.ceil(gb / 141);
  return (
    <Card title={{ en: "Do the weights even fit?" }} note={{ en: "An NVIDIA H200 has 141 GB of memory. Only the weights are counted here." }}>
      <Tex block>{"\\text{memory}=\\text{parameters}\\times\\text{bytes per parameter}"}</Tex>
      <Table head={["parameters", "16-bit (2 bytes)", "GPUs", "8-bit (1 byte)", "GPUs"]} rows={SIZES.map((p) => [`${p}B`, `${2 * p} GB`, gpus(2 * p), `${p} GB`, gpus(p)])} />
      <Small t="Storing each weight in fewer bits is called **quantization**. 8-bit weights need half the memory of 16-bit ones, and careful methods lose little or no quality." />
    </Card>
  );
}

export function Fit01() {
  return (
    <>
      <Card>
        <P t="A model with billions of parameters is mostly **matrix multiplications**, and GPUs are built for those: every element of a product can be computed in parallel. This session asks two questions: how do we make the model **fit**, and how do we make it **fast**?" last />
      </Card>
      <Card title={{ en: "Inside a GPU" }}>
        <Gpu />
        <P t={"The **compute units** do the arithmetic. Their speed is counted in **FLOPS**, floating point operations per second."} />
        <P t={"**HBM** holds the weights and large intermediate results. It is the memory size in a GPU's datasheet."} />
        <P t={"**SRAM** sits right next to the compute units. It is far faster, but tiny."} />
        <P t={"Data must travel from HBM to SRAM to be used. That trip is often what makes a program slow."} last />
      </Card>
      <Fits />
      <Card title={{ en: "Two words that look alike" }}>
        <P t="**FLOPs** (small s) is a number of operations: how much work a job is, about $10^{25}$ to train a large model. **FLOPS** (capital S, or FLOP/s) is operations per second: how fast a machine is." last />
      </Card>
      <Card title={{ en: "Training needs even more" }}>
        <P t="The weights are only the start. Training also keeps:" />
        <ul style={{ margin: 0 }}>
          <li>activations, which grow with sequence length and batch size</li>
          <li>gradients</li>
          <li>the optimizer's own numbers</li>
        </ul>
      </Card>
    </>
  );
}
