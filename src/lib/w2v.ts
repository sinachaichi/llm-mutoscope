/**
 * Skip-gram word2vec with a full softmax output layer (Mikolov et al., 2013):
 * one-hot (size V) -> hidden layer (size d, the embedding) -> softmax over V.
 * Real implementation with exact gradients; used both by the lesson and by the tests.
 */
import { gaussian, mulberry32 } from "./nn";
import { softmax, type Mat, type Vec } from "./math";

export interface W2V { V: number; d: number; Win: Mat; Wout: Mat } // Win: V x d (embeddings), Wout: d x V

export function initW2V(V: number, d: number, seed: number): W2V {
  const rnd = mulberry32(seed);
  const g = () => gaussian(rnd);
  return {
    V, d,
    Win: Array.from({ length: V }, () => Array.from({ length: d }, () => g() * 0.5)),
    Wout: Array.from({ length: d }, () => Array.from({ length: V }, () => g() * 0.5)),
  };
}

/** Skip-gram training pairs (center, context) for every word within `window` positions. */
export function makePairs(sentences: number[][], window: number): [number, number][] {
  const out: [number, number][] = [];
  for (const s of sentences)
    for (let i = 0; i < s.length; i++)
      for (let j = Math.max(0, i - window); j <= Math.min(s.length - 1, i + window); j++)
        if (j !== i) out.push([s[i], s[j]]);
  return out;
}
/** CBOW example for position i: the set of context words (whose vectors would be averaged) predicts the centre word. */
export function cbowExample(sentence: number[], i: number, window: number): { context: number[]; center: number } {
  const context: number[] = [];
  for (let j = Math.max(0, i - window); j <= Math.min(sentence.length - 1, i + window); j++) if (j !== i) context.push(sentence[j]);
  return { context, center: sentence[i] };
}

export function probs(m: W2V, c: number): Vec {
  const h = m.Win[c];
  return softmax(Array.from({ length: m.V }, (_, k) => h.reduce((s, x, i) => s + x * m.Wout[i][k], 0)));
}
export const pairLoss = (m: W2V, c: number, o: number) => -Math.log(probs(m, c)[o]);
export const meanLoss = (m: W2V, pairs: [number, number][]) => pairs.reduce((s, [c, o]) => s + pairLoss(m, c, o), 0) / pairs.length;

/** Gradients of -log p(o | c): dz = p - onehot(o); dWout = h dz^T; dh = Wout dz. */
export function gradients(m: W2V, c: number, o: number) {
  const p = probs(m, c);
  const dz = p.map((x, k) => x - (k === o ? 1 : 0));
  const h = m.Win[c];
  const dWout: Mat = h.map((hi) => dz.map((z) => hi * z));
  const dh: Vec = m.Wout.map((row) => row.reduce((s, w, k) => s + w * dz[k], 0));
  return { dWout, dh };
}

/** One SGD pass over all pairs (in a fixed shuffled order per epoch). Returns mean loss before the pass. */
export function epoch(m: W2V, pairs: [number, number][], lr: number, rnd: () => number): number {
  const loss = meanLoss(m, pairs);
  const order = pairs.map((_, i) => i).sort(() => rnd() - 0.5);
  for (const i of order) {
    const [c, o] = pairs[i];
    const { dWout, dh } = gradients(m, c, o);
    for (let a = 0; a < m.d; a++) {
      for (let k = 0; k < m.V; k++) m.Wout[a][k] -= lr * dWout[a][k];
      m.Win[c][a] -= lr * dh[a];
    }
  }
  return loss;
}
