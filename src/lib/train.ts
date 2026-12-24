// Maths for session 3 (LLM training). Everything here is exact; toy inputs live in the lessons.
import { softmax } from "./math";
import { mulberry32 } from "./nn";
import { sampleIndex } from "./llm";

/* ---------- pretraining ---------- */
/** Mean negative log-likelihood (nats) of the probabilities given to the target tokens. */
export const crossEntropy = (targetProbs: number[]) =>
  -targetProbs.reduce((s, p) => s + Math.log(p), 0) / targetProbs.length;
export const bitsPerByte = (ce: number, tokens: number, bytes: number) => (ce * tokens) / (bytes * Math.LN2);

/* ---------- batching documents ---------- */
export interface Seg { doc: number; len: number }

/** Concatenate all documents and cut every `ctx` tokens. */
export function concatChunk(lens: number[], ctx: number): Seg[][] {
  const rows: Seg[][] = [];
  let room = 0;
  lens.forEach((len, doc) => {
    let left = len;
    while (left > 0) {
      if (room === 0) { rows.push([]); room = ctx; }
      const take = Math.min(left, room);
      rows[rows.length - 1].push({ doc, len: take });
      left -= take; room -= take;
    }
  });
  return rows;
}

/** Best-fit (longest first) packing: documents are never cut, leftover space is padding. Every length must be <= ctx. */
export function bestFit(lens: number[], ctx: number): Seg[][] {
  const rows: Seg[][] = [], room: number[] = [];
  lens.map((len, doc) => ({ doc, len })).sort((a, b) => b.len - a.len).forEach((d) => {
    let best = -1;
    room.forEach((r, i) => { if (r >= d.len && (best < 0 || r < room[best])) best = i; });
    if (best < 0) { rows.push([]); room.push(ctx); best = rows.length - 1; }
    rows[best].push(d); room[best] -= d.len;
  });
  return rows;
}

export function packStats(rows: Seg[][], ctx: number) {
  const used = rows.reduce((s, r) => s + r.reduce((t, x) => t + x.len, 0), 0);
  const count: Record<number, number> = {};
  rows.forEach((r) => r.forEach((x) => { count[x.doc] = (count[x.doc] ?? 0) + 1; }));
  return { padding: rows.length * ctx - used, cut: Object.values(count).filter((c) => c > 1).length };
}

/* ---------- model collapse ---------- */
/** Each generation "trains" on n samples of the previous one: the new distribution is the sample frequencies. */
export function resample(p0: number[], n: number, generations: number, seed: number): number[][] {
  const r = mulberry32(seed);
  const out = [p0];
  for (let g = 0; g < generations; g++) {
    const prev = out[out.length - 1];
    const c = new Array(prev.length).fill(0);
    for (let i = 0; i < n; i++) c[sampleIndex(prev, r())]++;
    out.push(c.map((x) => x / n));
  }
  return out;
}

/* ---------- LoRA ---------- */
export const fullParams = (dOut: number, dIn: number) => dOut * dIn;
export const loraParams = (dOut: number, dIn: number, r: number) => r * (dOut + dIn);

/** Best rank-r approximation by repeated power iteration (singular value decomposition, one direction at a time). */
export function lowRank(m: number[][], r: number): number[][] {
  const rows = m.length, cols = m[0].length;
  const res = m.map((x) => x.slice());
  const out = m.map((x) => x.map(() => 0));
  for (let k = 0; k < r; k++) {
    let v = Array.from({ length: cols }, (_, j) => Math.sin(j * 1.7 + k + 1));
    let u = new Array(rows).fill(0);
    for (let it = 0; it < 200; it++) {
      u = res.map((row) => row.reduce((s, x, j) => s + x * v[j], 0));
      const w = v.map((_, j) => u.reduce((s, ui, i) => s + ui * res[i][j], 0));
      const n = Math.hypot(...w);
      if (n < 1e-12) return out;
      v = w.map((x) => x / n);
    }
    u = res.map((row) => row.reduce((s, x, j) => s + x * v[j], 0));
    for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) { out[i][j] += u[i] * v[j]; res[i][j] -= u[i] * v[j]; }
  }
  return out;
}
export const frobenius = (m: number[][]) => Math.hypot(...m.flat());

/* ---------- preferences ---------- */
export const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));
/** Bradley-Terry: probability that i is preferred over j. */
export const preferProb = (ri: number, rj: number) => sigmoid(ri - rj);
export const pairLoss = (rw: number, rl: number) => -Math.log(preferProb(rw, rl));

export interface Pair { win: number[]; lose: number[] }
const dotp = (a: number[], b: number[]) => a.reduce((s, x, i) => s + x * b[i], 0);

/** Gradient descent on the pairwise loss with a linear reward model r = w . features. */
export function trainReward(pairs: Pair[], lr: number, steps: number) {
  let w = new Array(pairs[0].win.length).fill(0);
  const losses: number[] = [];
  const loss = () => pairs.reduce((s, p) => s + pairLoss(dotp(w, p.win), dotp(w, p.lose)), 0) / pairs.length;
  losses.push(loss());
  for (let t = 0; t < steps; t++) {
    const g = new Array(w.length).fill(0);
    for (const p of pairs) {
      const c = preferProb(dotp(w, p.win), dotp(w, p.lose)) - 1;
      for (let i = 0; i < g.length; i++) g[i] += (c * (p.win[i] - p.lose[i])) / pairs.length;
    }
    w = w.map((x, i) => x - lr * g[i]);
    losses.push(loss());
  }
  return { w, losses };
}

/** Policy that maximises E[r] - beta * KL(policy || ref): ref(y) * exp(r(y)/beta), normalised. */
export function klOptimum(ref: number[], r: number[], beta: number) {
  return softmax(ref.map((p, i) => Math.log(p) + r[i] / beta));
}
export const kl = (p: number[], q: number[]) => p.reduce((s, x, i) => (x > 0 ? s + x * Math.log(x / q[i]) : s), 0);
export const expectation = (p: number[], v: number[]) => dotp(p, v);

export const dpoReward = (p: number, ref: number, beta: number) => beta * Math.log(p / ref);
export const dpoLoss = (pw: number, refW: number, pl: number, refL: number, beta: number) =>
  pairLoss(dpoReward(pw, refW, beta), dpoReward(pl, refL, beta));

/* ---------- reasoning ---------- */
/** Group-relative advantage: how much better than the group, in standard deviations (0 if all equal). */
export function advantages(rewards: number[]) {
  const mean = rewards.reduce((s, x) => s + x, 0) / rewards.length;
  const std = Math.sqrt(rewards.reduce((s, x) => s + (x - mean) ** 2, 0) / rewards.length);
  return rewards.map((x) => (std > 0 ? (x - mean) / std : 0));
}

/**
 * Toy GRPO-style training over a fixed set of possible answers: sample a group, reward the correct ones,
 * move the logits along advantage * grad log pi. (No KL term or clipping here.)
 */
export function groupTraining(start: number[], correct: boolean[], o: { group: number; steps: number; lr: number; seed: number }) {
  const r = mulberry32(o.seed);
  let z = start.slice();
  const history = [softmax(z)];
  let last: { picks: number[]; rewards: number[]; adv: number[] }[] = [];
  for (let t = 0; t < o.steps; t++) {
    const p = softmax(z);
    const picks = Array.from({ length: o.group }, () => sampleIndex(p, r()));
    const rewards = picks.map((i) => (correct[i] ? 1 : 0));
    const adv = advantages(rewards);
    last = [...last, { picks, rewards, adv }];
    const g = z.map(() => 0);
    picks.forEach((i, k) => { for (let j = 0; j < g.length; j++) g[j] += (adv[k] * ((i === j ? 1 : 0) - p[j])) / o.group; });
    z = z.map((x, j) => x + o.lr * g[j]);
    history.push(softmax(z));
  }
  return { history, rounds: last };
}
