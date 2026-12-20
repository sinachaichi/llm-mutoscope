/**
 * Maths behind session 2 (large language models): scaling, mixture of experts, position encodings,
 * attention variants, normalisation, decoding and prompting. Everything here is tested in llm.test.ts.
 */
import { dot, softmax, type Mat, type Vec } from "./math";
import { gaussian, mulberry32 } from "./nn";

/* ------------------------------------------------------------------ scaling */

/** Training compute in FLOPs for a dense model with N parameters trained on D tokens: C ≈ 6·N·D. */
export const trainFlops = (N: number, D: number) => 6 * N * D;

/** Chinchilla rule of thumb: D ≈ 20·N tokens, so with C = 6·N·D the compute-optimal size is N = sqrt(C/120). */
export function chinchillaOptimal(C: number) {
  const N = Math.sqrt(C / 120);
  return { N, D: 20 * N };
}

/** Parametric loss fit from Hoffmann et al. 2022 (approach 3): L(N, D) = E + A/N^a + B/D^b. */
export const CHINCHILLA_FIT = { E: 1.69, A: 406.4, B: 410.7, a: 0.34, b: 0.28 };
export const fitLoss = (N: number, D: number) => {
  const { E, A, B, a, b } = CHINCHILLA_FIT;
  return E + A / Math.pow(N, a) + B / Math.pow(D, b);
};
/** Loss of a model of size N trained with exactly budget C (the tokens follow from C = 6 N D). */
export const lossAtBudget = (C: number, N: number) => fitLoss(N, C / (6 * N));

/** Model size that minimises the fitted loss at budget C (grid search over log N). */
export function bestNForBudget(C: number) {
  let best = { N: 1, loss: Infinity };
  for (let e = 6; e <= 14; e += 0.01) {
    const N = Math.pow(10, e);
    if (6 * N > C) break;
    const loss = lossAtBudget(C, N);
    if (loss < best.loss) best = { N, loss };
  }
  return { ...best, D: C / (6 * best.N) };
}

/* ----------------------------------------------------------- mixture of experts */

export interface Routing { probs: Vec; chosen: number[]; weights: Vec }

/** Router: softmax over expert logits, keep the top-k experts and (optionally) renormalise their weights. */
export function route(logits: Vec, k: number, renormalise = true): Routing {
  const probs = softmax(logits);
  const chosen = probs.map((p, i) => [p, i] as const).sort((a, b) => b[0] - a[0]).slice(0, k).map((x) => x[1]);
  const s = chosen.reduce((t, i) => t + probs[i], 0);
  return { probs, chosen, weights: chosen.map((i) => (renormalise ? probs[i] / s : probs[i])) };
}

/** Sparse MoE output: weighted sum of only the chosen experts' outputs. */
export function moeOutput(x: Vec, r: Routing, experts: ((x: Vec) => Vec)[]): Vec {
  const out = new Array(x.length).fill(0);
  r.chosen.forEach((e, j) => experts[e](x).forEach((v, d) => (out[d] += r.weights[j] * v)));
  return out;
}

/** Switch-Transformer load-balancing loss: alpha · N · Σ_i f_i · P_i (top-1 assignments). */
export function auxLoss(routerProbs: Mat, alpha = 1) {
  const T = routerProbs.length, N = routerProbs[0].length;
  const f = new Array(N).fill(0), P = new Array(N).fill(0);
  for (const p of routerProbs) {
    f[p.indexOf(Math.max(...p))] += 1 / T;
    p.forEach((x, i) => (P[i] += x / T));
  }
  return { f, P, loss: alpha * N * f.reduce((s, fi, i) => s + fi * P[i], 0) };
}

/**
 * A stylised picture of routing collapse (NOT a real training run): experts that get chosen improve a little,
 * the router likes better experts, so the same experts get chosen again. `lambda` adds a push-back proportional
 * to how over-used an expert was in the previous step, as the load-balancing loss does.
 * Returns, for every step, the fraction of tokens sent to each expert.
 */
export function routingDynamics(o: { N: number; T: number; steps: number; gain: number; eta: number; lambda: number; seed: number }): number[][] {
  const rnd = mulberry32(o.seed), q = new Array(o.N).fill(0), logit = new Array(o.N).fill(0);
  const hist: number[][] = [];
  let f = new Array(o.N).fill(1 / o.N);
  for (let s = 0; s < o.steps; s++) {
    const counts = new Array(o.N).fill(0);
    for (let t = 0; t < o.T; t++) {
      let best = 0, bv = -Infinity;
      for (let i = 0; i < o.N; i++) { const v = logit[i] + gaussian(rnd); if (v > bv) { bv = v; best = i; } }
      counts[best]++;
    }
    f = counts.map((c) => c / o.T);
    hist.push(f);
    f.forEach((fi, i) => (q[i] += o.eta * fi));                      // used experts get trained, so they improve
    const qbar = q.reduce((a, b) => a + b, 0) / o.N;
    for (let i = 0; i < o.N; i++) logit[i] += 0.05 * o.gain * (q[i] - qbar) - o.lambda * (f[i] - 1 / o.N); // router follows quality; balancing loss pushes back
  }
  return hist;
}

/* ------------------------------------------------------------ position encoding */

/** Rotary position embedding: rotate each 2-d block (v[2i], v[2i+1]) by angle pos·theta_i, theta_i = base^(-2i/d). */
export function rope(v: Vec, pos: number, base = 10000): Vec {
  const d = v.length, out = new Array(d);
  for (let i = 0; i < d / 2; i++) {
    const ang = pos * Math.pow(base, (-2 * i) / d), c = Math.cos(ang), s = Math.sin(ang);
    out[2 * i] = v[2 * i] * c - v[2 * i + 1] * s;
    out[2 * i + 1] = v[2 * i] * s + v[2 * i + 1] * c;
  }
  return out;
}

/** With q = k = (1,0) in every block, the RoPE score at distance r is the average of cos(r·theta_i). */
export function ropeScoreAtDistance(r: number, d: number, base = 10000) {
  let s = 0;
  for (let i = 0; i < d / 2; i++) s += Math.cos(r * Math.pow(base, (-2 * i) / d));
  return s / (d / 2);
}

/** ALiBi head slopes for H heads (a geometric sequence 2^(-8/H), 2^(-16/H), ...). */
export const alibiSlopes = (H: number) => Array.from({ length: H }, (_, h) => Math.pow(2, (-8 * (h + 1)) / H));
/** ALiBi bias added to the score of query i and key j (j <= i): -slope · (i - j). */
export const alibiBias = (i: number, j: number, slope: number) => -slope * (i - j);

/* ------------------------------------------------------------ attention variants */

/** Boolean matrix: entry [i][j] is true when query i may attend to key j. */
export const causalMask = (n: number) => Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => j <= i));
export const fullMask = (n: number) => Array.from({ length: n }, () => new Array(n).fill(true));
export const windowMask = (n: number, w: number, causal = true) =>
  Array.from({ length: n }, (_, i) => Array.from({ length: n }, (_, j) => (causal ? j <= i && i - j < w : Math.abs(i - j) < w)));
/** Sliding window plus a few global positions that see and are seen by everyone (Longformer style). */
export const windowGlobalMask = (n: number, w: number, globals: number[]) =>
  windowMask(n, w, false).map((row, i) => row.map((v, j) => v || globals.includes(i) || globals.includes(j)));
export const countTrue = (m: boolean[][]) => m.reduce((s, r) => s + r.filter(Boolean).length, 0);
/** How far back a token can see after `layers` stacked causal sliding-window layers of width w. */
export const reachBack = (layers: number, w: number) => layers * (w - 1);

/** Size of the stored keys and values for one sequence: 2 · layers · kvHeads · dHead · tokens · bytes. */
export const kvBytes = (o: { layers: number; kvHeads: number; dHead: number; tokens: number; bytes: number }) =>
  2 * o.layers * o.kvHeads * o.dHead * o.tokens * o.bytes;

/* ------------------------------------------------------------------ normalisation */

export function rmsNorm(x: Vec, eps = 1e-6): Vec {
  const ms = x.reduce((s, v) => s + v * v, 0) / x.length;
  const k = 1 / Math.sqrt(ms + eps);
  return x.map((v) => v * k);
}

/* ------------------------------------------------------------------ decoding */

export const softmaxT = (logits: Vec, T: number): Vec => softmax(logits.map((z) => z / T));

/** Keep the k most probable tokens and renormalise. */
export function topK(p: Vec, k: number): Vec {
  const keep = new Set(p.map((x, i) => [x, i] as const).sort((a, b) => b[0] - a[0]).slice(0, k).map((x) => x[1]));
  const s = p.reduce((t, x, i) => t + (keep.has(i) ? x : 0), 0);
  return p.map((x, i) => (keep.has(i) ? x / s : 0));
}
/** Keep the smallest set of most probable tokens whose cumulative probability reaches `cut`, renormalise. */
export function topP(p: Vec, cut: number): Vec {
  const order = p.map((x, i) => [x, i] as const).sort((a, b) => b[0] - a[0]);
  const keep = new Set<number>();
  let c = 0;
  for (const [x, i] of order) { keep.add(i); c += x; if (c >= cut - 1e-12) break; }
  const s = p.reduce((t, x, i) => t + (keep.has(i) ? x : 0), 0);
  return p.map((x, i) => (keep.has(i) ? x / s : 0));
}
export function sampleIndex(p: Vec, u: number): number {
  let c = 0;
  for (let i = 0; i < p.length; i++) { c += p[i]; if (u < c) return i; }
  return p.length - 1;
}
export const entropy = (p: Vec) => -p.reduce((s, x) => (x > 0 ? s + x * Math.log2(x) : s), 0);

/** A toy language model: the next-token distribution depends only on the previous token (illustrative numbers). */
export type ToyLM = Record<string, [string, number][]>;
export const TOY_LM: ToyLM = {
  "[BOS]": [["a", 0.5], ["the", 0.4], ["one", 0.1]],
  a: [["cute", 0.4], ["teddy", 0.3], ["kitten", 0.3]],
  the: [["teddy", 0.9], ["cute", 0.1]],
  one: [["[EOS]", 1]],
  cute: [["teddy", 0.4], ["bear", 0.3], ["kitten", 0.3]],
  teddy: [["bear", 1]],
  kitten: [["is", 0.6], [".", 0.4]],
  bear: [["is", 0.6], [".", 0.4]],
  is: [["reading", 0.5], ["cute", 0.3], [".", 0.2]],
  reading: [[".", 1]],
  ".": [["[EOS]", 1]],
};

export interface Hyp { tokens: string[]; logp: number; done: boolean }
export const jointProb = (h: Hyp) => Math.exp(h.logp);

export function greedyDecode(lm: ToyLM, maxLen = 10): Hyp {
  let h: Hyp = { tokens: ["[BOS]"], logp: 0, done: false };
  while (!h.done && h.tokens.length < maxLen) {
    const [tok, p] = [...lm[h.tokens[h.tokens.length - 1]]].sort((a, b) => b[1] - a[1])[0];
    h = { tokens: [...h.tokens, tok], logp: h.logp + Math.log(p), done: tok === "[EOS]" };
  }
  return h;
}

/** Beam search: keep the k best partial sequences by joint probability at every step. */
export function beamSearch(lm: ToyLM, k: number, maxLen = 10) {
  let beams: Hyp[] = [{ tokens: ["[BOS]"], logp: 0, done: false }];
  const trace: Hyp[][] = [beams];
  for (let step = 0; step < maxLen; step++) {
    if (beams.every((b) => b.done)) break;
    const cand: Hyp[] = [];
    for (const b of beams) {
      if (b.done) { cand.push(b); continue; }
      for (const [tok, p] of lm[b.tokens[b.tokens.length - 1]]) cand.push({ tokens: [...b.tokens, tok], logp: b.logp + Math.log(p), done: tok === "[EOS]" });
    }
    beams = cand.sort((a, b) => b.logp - a.logp).slice(0, k);
    trace.push(beams);
  }
  return { best: beams[0], trace };
}

/** Floating-point addition is not associative: the order of a sum can change its result. */
export const sumInOrder = (xs: number[]) => xs.reduce((s, x) => s + x, 0);

/** Guided decoding: zero out the tokens the grammar does not allow, then renormalise. */
export function maskAndRenormalise(p: Vec, allowed: boolean[]): Vec {
  const s = p.reduce((t, x, i) => t + (allowed[i] ? x : 0), 0);
  return p.map((x, i) => (allowed[i] ? x / s : 0));
}

/** P(a strict majority of k independent samples is correct) when each is correct with probability p (k odd). */
export function majorityCorrect(p: number, k: number): number {
  const C = (n: number, r: number) => { let c = 1; for (let i = 1; i <= r; i++) c = (c * (n - r + i)) / i; return c; };
  let s = 0;
  for (let j = Math.floor(k / 2) + 1; j <= k; j++) s += C(k, j) * Math.pow(p, j) * Math.pow(1 - p, k - j);
  return s;
}

export { dot };
