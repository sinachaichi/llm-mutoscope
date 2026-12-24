import { softmax } from "./math";
import { kl } from "./train";

/** One REINFORCE step on a softmax policy: z + lr * reward * grad log pi(picked). */
export function reinforceStep(z: number[], picked: number, reward: number, lr: number) {
  const p = softmax(z);
  return z.map((x, j) => x + lr * reward * ((j === picked ? 1 : 0) - p[j]));
}

/**
 * The two-answer example: each answer has probability sigma(theta) = 0.5, so grad log pi is +0.5 or -0.5.
 * Returns both possible gradient samples with baseline b, their mean and variance.
 */
export function baselineToy(good: number, bad: number, b: number) {
  const gGood = (good - b) * 0.5, gBad = (bad - b) * -0.5;
  const mean = (gGood + gBad) / 2;
  return { gGood, gBad, mean, variance: ((gGood - mean) ** 2 + (gBad - mean) ** 2) / 2 };
}

/** Simplest token advantage: value after the token minus value before it. */
export const tokenAdvantages = (start: number, values: number[]) =>
  values.map((v, i) => v - (i === 0 ? start : values[i - 1]));

const clamp = (x: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, x));

/** PPO clipped objective for one action: min(rho A, clip(rho, 1 - low, 1 + high) A). */
export const clippedObjective = (rho: number, adv: number, low: number, high = low) =>
  Math.min(rho * adv, clamp(rho, 1 - low, 1 + high) * adv);

/**
 * Repeated gradient ascent on one stored action (two-action policy, p = sigma(theta)).
 * With eps = null the ratio is not clipped. Returns the probability after every update.
 */
export function reuseBatch(p0: number, adv: number, eps: number | null, steps: number, lr: number) {
  let theta = Math.log(p0 / (1 - p0));
  const out = [p0];
  for (let t = 0; t < steps; t++) {
    const p = 1 / (1 + Math.exp(-theta));
    const rho = p / p0;
    const flat = eps !== null && (adv > 0 ? rho >= 1 + eps : rho <= 1 - eps);
    if (!flat) theta += lr * adv * ((p * (1 - p)) / p0);
    out.push(1 / (1 + Math.exp(-theta)));
  }
  return out;
}

export type LengthRule = "grpo" | "drgrpo" | "dapo";

/** Weight put on every single token of each response in a group with the given lengths. */
export function tokenWeights(lengths: number[], rule: LengthRule) {
  const G = lengths.length;
  const total = lengths.reduce((s, x) => s + x, 0);
  return lengths.map((n) => (rule === "grpo" ? 1 / (G * n) : rule === "drgrpo" ? 1 / G : 1 / total));
}

/* ---------- distillation: fitting a one-bump student to a two-bump teacher ---------- */
export const BINS = 21;
export function bump(mean: number, width: number, n = BINS) {
  const raw = Array.from({ length: n }, (_, i) => Math.exp(-((i - mean) ** 2) / (2 * width * width)) + 1e-6);
  const s = raw.reduce((a, b) => a + b, 0);
  return raw.map((x) => x / s);
}
export const TEACHER = bump(5, 1.5).map((x, i) => 0.65 * x + 0.35 * bump(15, 1.5)[i]);

export const forwardKl = (s: number[]) => kl(TEACHER, s);
export const reverseKl = (s: number[]) => kl(s, TEACHER);

/** Grid search for the student bump that minimises the given loss. */
export function bestStudent(loss: (s: number[]) => number) {
  let best = { mean: 0, width: 1, value: Infinity };
  for (let m = 0; m <= (BINS - 1) * 2; m++) {
    for (let w = 10; w <= 80; w++) {
      const value = loss(bump(m / 2, w / 10));
      if (value < best.value) best = { mean: m / 2, width: w / 10, value };
    }
  }
  return best;
}
