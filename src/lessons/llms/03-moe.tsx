import { useMemo, useState } from "react";
import { Card, LinePlot, Rich, Tex } from "../../components/ui";
import { auxLoss, moeOutput, route, routingDynamics } from "../../lib/llm";
import { softmax } from "../../lib/math";
import { gaussian, mulberry32 } from "../../lib/nn";
import { MaskGrid, P, Pill, Range, SENT, Small, hashStr } from "./kit";

const N_EXP = 8;
const EXP_COLORS = ["#d98a3d", "#4f86a6", "#6a9a5b", "#b5547a", "#8c6bb1", "#c9a227", "#3f9c97", "#a0603c"];

const tokenLogits = (tok: string, n = N_EXP) => { const r = mulberry32(hashStr(tok)); return Array.from({ length: n }, () => +(gaussian(r) * 1.4).toFixed(2)); };
const tokenVec = (tok: string) => { const r = mulberry32(hashStr(tok + "v")); return [+(r() * 2 - 1).toFixed(2), +(r() * 2 - 1).toFixed(2)]; };
const EXPERTS = Array.from({ length: N_EXP }, (_, i) => {
  const r = mulberry32(1000 + i), W = [[0, 0], [0, 0]].map(() => [+(r() * 2 - 1).toFixed(1), +(r() * 2 - 1).toFixed(1)]);
  return (x: number[]) => [W[0][0] * x[0] + W[0][1] * x[1], W[1][0] * x[0] + W[1][1] * x[1]];
});
const v2 = (v: number[]) => `[${v.map((x) => x.toFixed(2)).join(", ")}]`;

/* ---------- the gate ---------- */
function Router() {
  const [tok, setTok] = useState(2);
  const [dense, setDense] = useState(false);
  const [k, setK] = useState(2);
  const kk = dense ? N_EXP : k;
  const x = tokenVec(SENT[tok]);
  const r = route(tokenLogits(SENT[tok]), kk, !dense);
  const y = moeOutput(x, r, EXPERTS);
  const order = r.probs.map((_, i) => i);
  const grid = SENT.map((t) => { const rr = route(tokenLogits(t), dense ? N_EXP : k); return Array.from({ length: N_EXP }, (_, j) => rr.chosen.includes(j)); });
  return (
    <Card title={{ en: "Try it: a router chooses the experts for each token" }} note={{ en: "Router scores and expert weights are fixed random numbers (illustrative). The routing, the weights and the sum are computed exactly." }}>
      <div className="chips" dir="ltr" style={{ marginBottom: 10 }}>
        {SENT.map((w, i) => <button key={i} className={"chip" + (i === tok ? " new" : "")} style={{ cursor: "pointer" }} onClick={() => setTok(i)}>{w}</button>)}
      </div>
      <div className="row" style={{ gap: 8, marginBottom: 8 }}>
        <Pill on={dense} onClick={() => setDense(true)}>dense: weight all 8 experts</Pill>
        <Pill on={!dense} onClick={() => setDense(false)}>sparse: top-k only</Pill>
        {!dense && <Range label="$k$" value={k} min={1} max={4} onChange={setK} />}
      </div>
      <div dir="ltr">
        {order.map((i) => {
          const on = r.chosen.includes(i);
          return (
            <div key={i} style={{ display: "flex", alignItems: "center", gap: 8, margin: "3px 0", opacity: on ? 1 : 0.35 }}>
              <span className="small" style={{ width: 70 }}>expert {i + 1}</span>
              <div style={{ flex: 1, background: "var(--axis)", opacity: 1, borderRadius: 4, height: 12 }}><div style={{ width: `${r.probs[i] * 100}%`, background: EXP_COLORS[i], height: 12, borderRadius: 4 }} /></div>
              <span className="small" style={{ width: 190, whiteSpace: "nowrap" }}>gate {r.probs[i].toFixed(2)}{on ? ` → weight ${r.weights[r.chosen.indexOf(i)].toFixed(2)}` : " (not run)"}</span>
            </div>
          );
        })}
      </div>
      <p style={{ marginTop: 10, marginBottom: 4 }}><Rich text={`Output $\\hat y=\\sum_{i}w_i\\,E_i(x)$ over the ${dense ? "8" : k} expert${dense || k > 1 ? "s" : ""} that run, where the weights $w_i$ are their gates rescaled to add to 1. For $x=${v2(x)}$: $\\hat y=${v2(y)}$.`} /></p>
      <Small t={`Experts that run: **${r.chosen.length} of ${N_EXP}**, so the expert layer does about ${Math.round((r.chosen.length / N_EXP) * 100)}% of the work of running all of them, while holding all ${N_EXP} experts' parameters.`} />
      <div className="small muted" dir="ltr" style={{ margin: "14px 0 4px" }}>The router decides for every token separately (dark = this expert runs for this token)</div>
      <MaskGrid m={grid} labels={SENT} colLabels={Array.from({ length: N_EXP }, (_, i) => String(i + 1))} cell={32} hi={tok} />
      <div className="small muted" dir="ltr">rows: tokens; columns: experts 1 to 8</div>
    </Card>
  );
}

/* ---------- balance ---------- */
function Balance() {
  const [skew, setSkew] = useState(2);
  const T = 32, N = 4;
  const probs = useMemo(() => {
    const r = mulberry32(21);
    return Array.from({ length: T }, () => Array.from({ length: N }, () => gaussian(r) * 0.8));
  }, []);
  const P4 = probs.map((row) => softmax(row.map((z, i) => z + (i === 0 ? skew : 0))));
  const a = auxLoss(P4);
  const bar = (v: number, c: string) => <div style={{ width: `${v * 100}%`, background: c, height: 12, borderRadius: 4, minWidth: 2 }} />;
  return (
    <Card title={{ en: "Try it: measuring how balanced the router is" }} note={{ en: "32 tokens, 4 experts. The router's scores are random plus a bonus for expert 1 that you control." }}>
      <Range label="bonus for expert 1 in the router scores" value={skew} min={0} max={5} step={0.25} onChange={setSkew} />
      <div dir="ltr" style={{ marginTop: 8 }}>
        {[0, 1, 2, 3].map((i) => (
          <div key={i} style={{ display: "grid", gridTemplateColumns: "70px 1fr 1fr", gap: 8, alignItems: "center", margin: "4px 0" }}>
            <span className="small">expert {i + 1}</span>
            <div><div className="small muted">fraction of tokens sent: {a.f[i].toFixed(2)}</div>{bar(a.f[i], EXP_COLORS[i])}</div>
            <div><div className="small muted">average router probability: {a.P[i].toFixed(2)}</div>{bar(a.P[i], EXP_COLORS[i] + "99")}</div>
          </div>
        ))}
      </div>
      <p style={{ marginTop: 10, marginBottom: 4 }}><Rich text={`$N\\sum_i f_i P_i=${a.loss.toFixed(2)}$ (perfectly balanced: $1$, everything on one expert: $${N}$)`} /></p>
    </Card>
  );
}

function Collapse() {
  const [lambda, setLambda] = useState(0);
  const [seed, setSeed] = useState(5);
  const hist = useMemo(() => routingDynamics({ N: 4, T: 64, steps: 150, gain: 3, eta: 0.1, lambda, seed }), [lambda, seed]);
  const last = hist[hist.length - 1];
  return (
    <Card title={{ en: "Try it: routing collapse, and the push-back" }} note={{ en: "A stylised model, not a real training run: an expert that is used gets trained and improves, and the router learns to prefer better experts. Strength of the balancing loss: the slider." }}>
      <div className="row">
        <Range label="balancing loss strength $\alpha$" value={lambda} min={0} max={3} step={0.25} onChange={setLambda} />
        <button className="pill" onClick={() => setSeed(seed + 1)}>another run</button>
      </div>
      <LinePlot series={[0, 1, 2, 3].map((e) => hist.map((h) => h[e]))} yMin={0} yMax={1} width={520} height={170} xLabel="training steps" yLabel="share of tokens" colors={EXP_COLORS.slice(0, 4)} />
      <Small t={`Final shares: ${last.map((x, i) => `expert ${i + 1}: **${(x * 100).toFixed(0)}%**`).join(", ")}. ${Math.max(...last) > 0.8 ? "One expert does almost everything: the model behaves like a much smaller one." : "The experts share the work."}`} />
    </Card>
  );
}

/* ---------- trends ---------- */
const DESIGNS: [string, number, number, number][] = [
  ["2024 style", 8, 2, 0],
  ["larger", 64, 6, 2],
  ["recent", 256, 8, 1],
  ["recent", 384, 8, 1],
];
function Trends() {
  return (
    <Card title={{ en: "Recent designs" }} note={{ en: "Assuming equal-sized experts. The last two rows follow the order of magnitude of recent large open models." }}>
      <table className="mat" dir="ltr" style={{ width: "100%" }}>
        <thead><tr><th style={{ textAlign: "start" }}>design</th><th>routed experts</th><th>chosen per token</th><th>shared</th><th>experts that run</th></tr></thead>
        <tbody>
          {DESIGNS.map(([name, N, k, s]) => <tr key={N}><th style={{ textAlign: "start" }}>{name}</th><td>{N}</td><td>{k}</td><td>{s}</td><td>{(((k + s) / (N + s)) * 100).toFixed(1)}%</td></tr>)}
        </tbody>
      </table>
      <Small t="More, smaller experts give the router finer choices, so each can specialise more. A shared expert runs for every token and holds what every token needs, so the routed experts do not each have to relearn it." />
    </Card>
  );
}

export function Moe03() {
  return (
    <>
      <Card>
        <P t="The previous lesson showed that, given enough data and compute, a bigger model is a better model. But a bigger model also does more arithmetic for every token it reads or writes. Does a token really need *all* the parameters? Think of a room of specialists: a maths question does not have to be put to everyone. (The picture is loose: real experts do not usually sort themselves neatly by topic.)" />
        <P t="That is the idea of a **mixture of experts** (MoE), older than LLMs. There are several **experts**, and a small network called the **router** (or gate) looks at the input and decides which experts to use and how much to trust each. In a *dense* MoE every expert still runs, just with different weights, so nothing is saved. In a *sparse* MoE only the top $k$ experts run and the rest are ignored; that is the kind used in LLMs. The output is the weighted sum of the chosen experts' outputs." last />
      </Card>
      <Router />
      <Card>
        <P t="Where does this go in a Transformer? Attention is where tokens communicate with each other; the feed-forward network is where the computation on each token happens and where most of the parameters are. So the feed-forward network is replaced by a router plus several feed-forward experts. And the choice is made **for each token on its own**: in the grid above, the tokens of one sentence go to different experts." last />
      </Card>
      <Balance />
      <Card>
        <P t="The router learns by backpropagation like everything else, and that creates a trap. Experts that happen to be chosen early get trained, get better, and so get chosen even more; the others never improve. This is **routing collapse**: the same few experts take most tokens, and the model's effective size is far below its parameter count. The remedy is an auxiliary loss that rewards using all the experts:" last />
        <Tex block>{"\\text{loss}_{\\text{aux}}=\\alpha\\cdot N\\cdot\\sum_{i=1}^{N}f_i\\,P_i"}</Tex>
        <P t="Here $f_i$ is the fraction of tokens sent to expert $i$, and $P_i$ the average probability the router gave it. The loss is smallest when both are uniform, as the cards above show. Choosing an expert is not differentiable, so $f_i$ is treated as a constant and the gradient flows through $P_i$ only." last />
      </Card>
      <Collapse />
      <Trends />
    </>
  );
}
