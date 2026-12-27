import { Card, Tex } from "../../components/ui";
import { kvBytes, latentBytes } from "../../lib/systems";
import { P, Small } from "../llms/kit";
import { Bar, Chip, Flow, Stack } from "../rl/parts";

const H = 24;
function Size() {
  const n = 32000;
  const full = kvBytes(32, H, 128, n);
  const gb = (x: number) => `${(x / 1e9).toFixed(2)} GB`;
  const rows: [string, number, string][] = [
    ["MHA, 24 key/value heads", full, "var(--axis)"],
    ["GQA, 8 heads", kvBytes(32, 8, 128, n), "var(--accent)"],
    ["GQA, 2 heads", kvBytes(32, 2, 128, n), "var(--accent)"],
    ["MQA, 1 head", kvBytes(32, 1, 128, n), "var(--accent)"],
    ["latent attention (MLA)", latentBytes(32, 512, n), "var(--accent3)"],
  ];
  return (
    <Card title={{ en: "How big is one conversation's cache?" }} note={{ en: "A made-up model and a conversation of 32,000 tokens: 32 layers, 24 query heads of size 128, 16-bit numbers, and a latent vector of 512 numbers." }}>
      <Tex block>{"\\text{bytes}=2\\times L\\times G\\times d_{\\text{head}}\\times n\\times 2"}</Tex>
      <P t="$L$ layers, $G$ key/value heads of size $d_{\text{head}}$, $n$ tokens. The first 2 counts keys and values, the last one the bytes per number." />
      {rows.map(([name, bytes, tone]) => <Bar key={name} w={150} label={name} frac={bytes / full} text={gb(bytes)} tone={tone} />)}
      <Small t="One key/value head for all (**MQA**) saves the most but usually loses quality. Grouped-query attention is the middle way; in practice $G$ is chosen by experiments." />
    </Card>
  );
}

function Latent() {
  return (
    <Stack>
      <Chip>token vector of “teddy bear”</Chip>
      <div className="small muted">↓ one shared compression</div>
      <Chip tone="c">short latent vector: almost all that is stored</Chip>
      <div className="small muted">↓ expand again when needed</div>
      <Flow><Chip tone="a">keys for all heads</Chip><Chip tone="b">values for all heads</Chip></Flow>
    </Stack>
  );
}

export function SmallerCache07() {
  return (
    <>
      <Card>
        <P t="Blocks fix the waste. Two more ideas shrink the cache itself: **fewer** vectors and **shorter** vectors." last />
      </Card>
      <Size />
      <Card title={{ en: "Multi-head latent attention" }}>
        <Latent />
        <P t={"**Multi-head latent attention (MLA)** compresses each token into one short vector with a matrix shared by keys and values."} />
        <P t={"Other trained matrices rebuild the keys and values of every head from it. Like LoRA, it writes a big matrix as two thin ones. (DeepSeek-V2 also stores a small separate key that carries the position.)"} last />
      </Card>
      <Card title={{ en: "So far: making the cache fit" }}>
        <ul style={{ margin: 0 }}>
          <li>fragmented memory → PagedAttention</li>
          <li>too many vectors → GQA</li>
          <li>vectors too long → MLA</li>
        </ul>
      </Card>
    </>
  );
}
